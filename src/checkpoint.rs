//! Phase-C checkpointing: save/resume a full `teen3` run **without any new
//! dependency** (ARCHITECTURE.md §11; format + hook contract recorded in the
//! §13 Phase-C addendum).
//!
//! # Format (`TEENCPT1`, format version 1)
//!
//! A flat, self-describing binary file: an 8-byte magic `TEENCPT1`, a `u32`
//! format version, a section table (`u32` id + `u64` byte length per entry)
//! and the concatenated section payloads. Payload encodings (little-endian):
//!
//! * integers → `u64` LE (bools are 0/1, `usize` is range-checked on load),
//! * `f32` → the exact 4-byte IEEE bit pattern (`f32::to_bits`, LE), so every
//!   float round-trips **bit-identically**,
//! * byte strings → `u64` length + raw bytes.
//!
//! Sections (unknown ids or duplicate ids are load errors):
//!
//! | id | name | payload |
//! |----|------|---------|
//! | 10 `cfg`    | config/provenance tag (fixed-order 32×u64 field array, f32 fields as bit patterns; `TAG_FIELDS` documents the order for diagnostics) |
//! | 11 `meta`   | engine-side topology: m_node, bias, base_decay, dissonance (harmonized with the backend's live D), cooldown, freq |
//! | 12 `tens`   | N×N structural tensors (W, T, M_edge, age) + B×N states (S, S_old, S_free, S_clamped) + dissonance D |
//! | 13 `xs`     | full-state extras (R, last_inputs, syn_salt) — present **iff** the checkpoint is resumable |
//! | 14 `corpus` | corpus bytes + per-stream cursors |
//! | 15 `run`    | trainer counters + the per-step loss trace |
//!
//! # Full resume vs snapshot export (§13 hook)
//!
//! * **Full (resumable):** a backend implementing [`CheckpointIo`]
//!   (only the CPU reference backend) exports its complete tensor state —
//!   including state NOT reachable through the §7 `read_*` accessors (R,
//!   last_inputs, syn_salt); see [`FullBackendState`].
//! * **Snapshot (not resumable):** captured from the §7 `read_*` accessors
//!   alone (e.g. `--backend gpu`); useful for inspection/parity artifacts.
//!   The `xs` section is absent and [`resume_cpu_trainer`] refuses with a
//!   clear error.
//!
//! ## What is deliberately NOT serialized
//!
//! `I_time` and scratch GEMM buffers (`dot`, `s_next`, `DW/DT`, `G1..G4`) are
//! recomputed every step; `W_eff` is rebuilt exactly (`W_eff = W ⊙ M_edge`,
//! invariant 4), so restoring them would be redundant.
//!
//! ## Determinism contract of a resume
//!
//! The CPU cycle consumes only checkpoint-carried state: the full tensor set
//! (incl. R, backend D, synaptogenesis syn_salt), engine metadata (incl.
//! freq + cooldowns), sampler corpus + cursors, and the step/evolve counters
//! that drive scheduling (`stats.steps % topology_period`, `% reset_every`).
//! Hash decisions (mitosis splitmix64, synaptogenesis splitmix32 with the
//! monotone salt) are pure functions of restored values, so
//! save→load→continue reproduces the uninterrupted loss trace **bit-for-bit**
//! (asserted in `tests/checkpoint.rs`).
//!
//! The format carries **no checksum** in v1: truncation is caught by the
//! section length table; silent bit flips inside a payload are not detected
//! (documented limitation).

use crate::backend::{Backend, MatrixSnapshot, StateSnapshot};
use crate::config::SimConfig;
use crate::data::ByteSampler;
use crate::engine::{Trainer, TrainerStats};
use crate::topology::Topology;
use anyhow::{bail, Context, Result};
use std::io::{Read, Write};
use std::path::Path;

/// Magic bytes of every TEEN checkpoint.
pub const MAGIC: &[u8; 8] = b"TEENCPT1";
/// On-disk format version for the section layout documented above.
pub const FORMAT_VERSION: u32 = 1;

const S_CFG: u32 = 10;
const S_META: u32 = 11;
const S_TENS: u32 = 12;
const S_XS: u32 = 13;
const S_CORPUS: u32 = 14;
const S_RUN: u32 = 15;

// ---------------------------------------------------------------------------
// Payload primitives (little-endian, hand-rolled; NO serde/bincode)
// ---------------------------------------------------------------------------

fn put_u64(out: &mut Vec<u8>, x: u64) {
    out.extend_from_slice(&x.to_le_bytes());
}
fn put_f32_v(out: &mut Vec<u8>, xs: &[f32]) {
    put_u64(out, xs.len() as u64);
    for &x in xs {
        out.extend_from_slice(&x.to_bits().to_le_bytes());
    }
}
fn put_u64_v(out: &mut Vec<u8>, xs: &[u64]) {
    put_u64(out, xs.len() as u64);
    for x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
}
fn put_bytes(out: &mut Vec<u8>, xs: &[u8]) {
    put_u64(out, xs.len() as u64);
    out.extend_from_slice(xs);
}

/// Bounds-checked little-endian cursor over a payload slice.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn take(&mut self, k: usize) -> Result<&'a [u8]> {
        let Some(end) = self.pos.checked_add(k) else {
            bail!("checkpoint payload length overflow");
        };
        if end > self.buf.len() {
            bail!(
                "truncated checkpoint payload: need {k} byte(s) at offset {}, file has {} left",
                self.pos,
                self.buf.len() - self.pos
            );
        }
        let out = &self.buf[self.pos..end];
        self.pos = end;
        Ok(out)
    }
    fn u32_le(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }
    fn usize_len(&mut self, what: &str) -> Result<usize> {
        let v = self.u64()?;
        usize::try_from(v).map_err(|_| anyhow::anyhow!("{what}: length {v} exceeds usize"))
    }
    fn f32_vec(&mut self) -> Result<Vec<f32>> {
        let count = self.usize_len("f32 array")?;
        let b = self.take(count * 4)?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_bits(u32::from_le_bytes(c.try_into().unwrap())))
            .collect())
    }
    fn u64_vec(&mut self) -> Result<Vec<u64>> {
        let count = self.usize_len("u64 array")?;
        let b = self.take(count * 8)?;
        Ok(b.chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }
    fn byte_vec(&mut self) -> Result<Vec<u8>> {
        let count = self.usize_len("byte array")?;
        Ok(self.take(count)?.to_vec())
    }
}

// ---------------------------------------------------------------------------
// Config tag (self-describing provenance)
// ---------------------------------------------------------------------------

/// Field names in the on-disk tag order [`ConfigTag::capture`] writes;
/// used for human-readable mismatch diagnostics on `--load`.
pub const TAG_FIELDS: [&str; 32] = [
    // integer/flag-valued fields (first 15)
    "n_max",
    "n_init",
    "batch",
    "seed",
    "k_free",
    "k_clamp",
    "topology_period",
    "reset_every",
    "corpus_len",
    "split_cooldown",
    "age_max",
    "k_split",
    "refractory_is_current",
    "mask_input_readout",
    "has_full_state",
    // f32-valued fields stored as exact bit patterns (last 17)
    "eta",
    "beta",
    "lambda",
    "temperature",
    "reset_fraction",
    "theta_split",
    "mitosis_decay_sigma",
    "decay_min",
    "decay_max",
    "theta_corr",
    "p_syn",
    "weak_w",
    "weak_t",
    "init_anchor_edge_p",
    "init_hidden_edge_p",
    "init_w_sigma",
    "freq_init",
];
const F_CORPUS_LEN: usize = 8;
const F_HAS_FULL_STATE: usize = 14;

/// The self-describing configuration/provenance tag of the `cfg` section:
/// 32 `u64` slots in the [`TAG_FIELDS`] order; f32 fields carry `to_bits()`
/// so even a NaN/−0 difference between writer and reader counts as a mismatch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConfigTag {
    /// Fixed-order field array; see [`TAG_FIELDS`].
    pub fields: [u64; 32],
}

fn tag_values(cfg: &SimConfig, corpus_len: usize, resumable: bool) -> [u64; 32] {
    let e = &cfg.evolve;
    [
        cfg.n_max as u64,
        cfg.n_init as u64,
        cfg.batch as u64,
        cfg.seed,
        cfg.k_free as u64,
        cfg.k_clamp as u64,
        cfg.topology_period as u64,
        cfg.reset_every as u64,
        corpus_len as u64,
        e.split_cooldown as u64,
        e.age_max as u64,
        e.k_split as u64,
        (cfg.refractory_mode == crate::backend::RefractoryMode::Current) as u64,
        cfg.mask_input_readout as u64,
        resumable as u64,
        cfg.eta.to_bits() as u64,
        cfg.beta.to_bits() as u64,
        cfg.lambda.to_bits() as u64,
        cfg.temperature.to_bits() as u64,
        cfg.reset_fraction.to_bits() as u64,
        e.theta_split.to_bits() as u64,
        e.mitosis_decay_sigma.to_bits() as u64,
        e.decay_min.to_bits() as u64,
        e.decay_max.to_bits() as u64,
        e.theta_corr.to_bits() as u64,
        e.p_syn.to_bits() as u64,
        e.weak_w.to_bits() as u64,
        e.weak_t.to_bits() as u64,
        cfg.init_anchor_edge_p.to_bits() as u64,
        cfg.init_hidden_edge_p.to_bits() as u64,
        cfg.init_w_sigma.to_bits() as u64,
        cfg.freq_init.to_bits() as u64,
    ]
}

impl ConfigTag {
    /// Captures the tag for a run with the given corpus length.
    pub fn capture(cfg: &SimConfig, corpus_len: usize, resumable: bool) -> Self {
        Self {
            fields: tag_values(cfg, corpus_len, resumable),
        }
    }

    /// Verifies the tag against the target configuration (bit-exact on the
    /// f32 fields). Corpus length and `has_full_state` are file properties
    /// describing the file itself and are not compared against the run.
    pub fn assert_matches(&self, cfg: &SimConfig) -> Result<()> {
        let corpus_len = self.fields[F_CORPUS_LEN] as usize;
        let resumable = self.fields[F_HAS_FULL_STATE] == 1;
        let expected = tag_values(cfg, corpus_len, resumable);
        let mut bad: Vec<String> = Vec::new();
        for (i, (&have, &want)) in self.fields.iter().zip(expected.iter()).enumerate() {
            if i == F_CORPUS_LEN || i == F_HAS_FULL_STATE {
                continue;
            }
            if have != want {
                bad.push(format!(
                    "{} (checkpoint {:#018x} != run {:#018x})",
                    TAG_FIELDS[i], have, want
                ));
                if bad.len() >= 6 {
                    break;
                }
            }
        }
        if !bad.is_empty() {
            bail!(
                "--load: checkpoint was written with a different configuration: {}",
                bad.join("; ")
            );
        }
        Ok(())
    }

    /// True when the file carries the resumable full-state extras.
    pub fn resumable(&self) -> bool {
        self.fields[F_HAS_FULL_STATE] == 1
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + self.fields.len() * 8);
        out.extend_from_slice(&(self.fields.len() as u32).to_le_bytes());
        for f in self.fields {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Backend full-state (the §13 CheckpointIo payload)
// ---------------------------------------------------------------------------

/// The complete mutable backend state a resumable (CPU) checkpoint must carry.
///
/// This deliberately includes state NOT exposed by the §7 trait's `read_*`
/// debug accessors: the per-stream refractory `R`, the per-stream
/// `last_inputs` (refractory mode `Previous` inside `infer_step`) and the
/// monotone synaptogenesis `syn_salt`. Omitting any of those would make a
/// resumed run diverge at the next refractory charge / evolve call, so a
/// *resumable* checkpoint must carry all three (`r`/`last_inputs` empty, salt
/// 0 ⇒ a snapshot-only export).
#[derive(Clone, Debug, Default)]
pub struct FullBackendState {
    /// N×N structural tensors (row-major flat, `[i*N + j]`, §3 layout).
    pub w: Vec<f32>,
    pub t: Vec<f32>,
    pub m_edge: Vec<f32>,
    pub age: Vec<f32>,
    /// B×N live state tensors.
    pub s: Vec<f32>,
    pub s_old: Vec<f32>,
    pub s_free: Vec<f32>,
    pub s_clamped: Vec<f32>,
    /// Per-node dissonance accumulator, **backend truth** at save time.
    pub d: Vec<f32>,
    /// B×256 refractory accumulator (empty for snapshot-only exports).
    pub r: Vec<f32>,
    /// Per-stream last input bytes (empty for snapshot-only exports).
    pub last_inputs: Vec<u8>,
    /// Monotone synaptogenesis hash salt (next evolve uses salt+1).
    pub syn_salt: u64,
}

/// Opt-in backend extension for full-state checkpoint I/O (ARCHITECTURE.md
/// §13 addendum). The §7 binding trait signatures are unchanged; this is a
/// separate trait that the CPU reference backend implements and `Backend`
/// exposes through the defaulted [`Backend::as_checkpoint_io`] hook (returns
/// `None` unless the backend opts in, e.g. the GPU backend).
pub trait CheckpointIo {
    /// Exports the complete mutable backend state (bit-exact clones).
    fn snapshot_full_state(&mut self) -> Result<FullBackendState>;
    /// Restores a previously exported state (sizes must match the backend's
    /// `n_max`/batch). `W_eff` is rebuilt, as after every structural mutation.
    fn restore_full_state(&mut self, st: &FullBackendState) -> Result<()>;
}

/// Source of the N×N / B×N tensors for [`save`]:
/// * [`TensSource::Full`] — an already-exported [`FullBackendState`]
///   (resumable, via [`CheckpointIo`]);
/// * [`TensSource::Read`] — captured through the §7 `read_*` accessors only
///   (snapshot, NOT resumable; the fallback for backends without
///   [`CheckpointIo`], e.g. the GPU backend's upload-based design).
pub enum TensSource<'a> {
    Full(&'a FullBackendState),
    Read(&'a mut dyn Backend),
}

fn validate_state(st: &FullBackendState, n: usize, b: usize, resumable: bool) -> Result<()> {
    let mm = n * n;
    let ms = b * n;
    for (name, have, want) in [
        ("W", st.w.len(), mm),
        ("T", st.t.len(), mm),
        ("M_edge", st.m_edge.len(), mm),
        ("age", st.age.len(), mm),
        ("S", st.s.len(), ms),
        ("S_old", st.s_old.len(), ms),
        ("S_free", st.s_free.len(), ms),
        ("S_clamped", st.s_clamped.len(), ms),
        ("D", st.d.len(), n),
    ] {
        if have != want {
            bail!("checkpoint state {name}: length {have} != {want} (n_max={n}, batch={b})");
        }
    }
    if resumable {
        if st.r.len() != b * 256 {
            bail!(
                "checkpoint state R: length {} != {} (batch={b})",
                st.r.len(),
                b * 256
            );
        }
        if st.last_inputs.len() != b {
            bail!("checkpoint state last_inputs: length {} != {b}", st.last_inputs.len());
        }
    } else {
        anyhow::ensure!(
            st.r.is_empty() && st.last_inputs.is_empty() && st.syn_salt == 0,
            "a snapshot checkpoint must not carry R/last_inputs/syn_salt"
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Save / load
// ---------------------------------------------------------------------------

/// The engine `Topology` dissonance written into the `meta` section is
/// harmonized with the *backend's* live `D` accumulator (the engine's mirror
/// is refreshed only at evolve boundaries and may be stale at an arbitrary
/// save point); on resume the same value lands on both sides.
///
/// Returns the number of bytes written.
pub fn save(
    path: &Path,
    cfg: &SimConfig,
    topo: &Topology,
    tens: TensSource<'_>,
    corpus: &[u8],
    cursors: &[usize],
    stats: &TrainerStats,
    loss_trace: &[f32],
) -> Result<u64> {
    let (n, b) = (cfg.n_max, cfg.batch);
    let resumable = matches!(tens, TensSource::Full(_));

    // Normalize to a FullBackendState (the Read path pulls through §7 only).
    let st: FullBackendState = match tens {
        TensSource::Full(st) => FullBackendState {
            w: st.w.clone(),
            t: st.t.clone(),
            m_edge: st.m_edge.clone(),
            age: st.age.clone(),
            s: st.s.clone(),
            s_old: st.s_old.clone(),
            s_free: st.s_free.clone(),
            s_clamped: st.s_clamped.clone(),
            d: st.d.clone(),
            r: st.r.clone(),
            last_inputs: st.last_inputs.clone(),
            syn_salt: st.syn_salt,
        },
        TensSource::Read(be) => FullBackendState {
            w: be.read_matrix(MatrixSnapshot::W)?,
            t: be.read_matrix(MatrixSnapshot::T)?,
            m_edge: be.read_matrix(MatrixSnapshot::MEdge)?,
            age: be.read_matrix(MatrixSnapshot::Age)?,
            s: be.read_states(StateSnapshot::Live)?,
            s_old: be.read_states(StateSnapshot::Old)?,
            s_free: be.read_states(StateSnapshot::Free)?,
            s_clamped: be.read_states(StateSnapshot::Clamped)?,
            d: be.read_dissonance()?,
            r: Vec::new(),
            last_inputs: Vec::new(),
            syn_salt: 0,
        },
    };
    validate_state(&st, n, b, resumable)?;

    anyhow::ensure!(!corpus.is_empty(), "checkpoint: corpus must be non-empty");
    anyhow::ensure!(
        cursors.len() == b,
        "checkpoint: {} cursors != batch {b}",
        cursors.len()
    );
    for (i, &c) in cursors.iter().enumerate() {
        anyhow::ensure!(c < corpus.len(), "checkpoint: cursor {i} ({c}) out of corpus bounds");
    }

    // ---- section payloads ----
    let tag = ConfigTag::capture(cfg, corpus.len(), resumable);
    let cfg_sec = tag.encode();

    let mut meta = Vec::new();
    put_u64(&mut meta, n as u64);
    put_f32_v(&mut meta, &topo.m_node);
    put_f32_v(&mut meta, &topo.bias);
    put_f32_v(&mut meta, &topo.base_decay);
    put_f32_v(&mut meta, &st.d); // harmonized with the backend truth
    put_u64_v(
        &mut meta,
        &topo.cooldown.iter().map(|&c| c as u64).collect::<Vec<_>>(),
    );
    put_f32_v(&mut meta, &topo.freq);
    let meta_sec = meta;

    let mut tens_sec = Vec::new();
    put_u64(&mut tens_sec, n as u64);
    for m in [&st.w, &st.t, &st.m_edge, &st.age] {
        put_f32_v(&mut tens_sec, m);
    }
    put_u64(&mut tens_sec, b as u64);
    for s in [&st.s, &st.s_old, &st.s_free, &st.s_clamped] {
        put_f32_v(&mut tens_sec, s);
    }
    put_f32_v(&mut tens_sec, &st.d);
    let tens_sec = tens_sec;

    let mut xs = Vec::new(); // present iff resumable
    if resumable {
        put_f32_v(&mut xs, &st.r);
        put_bytes(&mut xs, &st.last_inputs);
        put_u64(&mut xs, st.syn_salt);
    }
    let xs_sec = xs;

    let mut corpus_sec = Vec::new();
    put_bytes(&mut corpus_sec, corpus);
    put_u64_v(
        &mut corpus_sec,
        &cursors.iter().map(|&c| c as u64).collect::<Vec<_>>(),
    );
    let corpus_sec = corpus_sec;

    let mut run = Vec::new();
    put_u64(&mut run, stats.steps as u64);
    put_u64(&mut run, stats.evolve_calls as u64);
    put_u64(&mut run, stats.mitoses as u64);
    put_u64(&mut run, stats.bridges as u64);
    put_u64(&mut run, stats.pruned_edges as u64);
    put_u64(&mut run, stats.killed_nodes as u64);
    put_u64(&mut run, stats.resets_issued as u64);
    put_f32_v(&mut run, loss_trace);
    let run_sec = run;

    // ---- table + file ----
    let visible: Vec<(u32, &[u8])> = [
        (S_CFG, cfg_sec.as_slice()),
        (S_META, meta_sec.as_slice()),
        (S_TENS, tens_sec.as_slice()),
        (S_XS, xs_sec.as_slice()),
        (S_CORPUS, corpus_sec.as_slice()),
        (S_RUN, run_sec.as_slice()),
    ]
    .into_iter()
    .filter(|(id, body)| *id != S_XS || !body.is_empty())
    .collect();

    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&(visible.len() as u32).to_le_bytes());
    for (id, body) in &visible {
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    }
    for (_, body) in &visible {
        out.extend_from_slice(body);
    }

    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir)
                .with_context(|| format!("creating checkpoint directory {}", dir.display()))?;
        }
    }
    let mut f = std::fs::File::create(path)
        .with_context(|| format!("creating checkpoint {}", path.display()))?;
    let bytes = out.len() as u64;
    f.write_all(&out)
        .with_context(|| format!("writing checkpoint {}", path.display()))?;
    f.sync_all().ok(); // optional durability; failures are not fatal here
    Ok(bytes)
}

/// Convenience over a running trainer: picks the full-resume path when the
/// backend supports [`CheckpointIo`] (CPU), otherwise the §7 read-only
/// snapshot path. Returns `(bytes_written, resumable)`.
pub fn save_from_trainer<B: Backend>(path: &Path, trainer: &mut Trainer<B>) -> Result<(u64, bool)> {
    let cfg = trainer.config().clone();
    let topo = trainer.topology().clone();
    let cursors: Vec<usize> = (0..cfg.batch).map(|b| trainer.sampler().cursor(b)).collect();
    let corpus = trainer.sampler().corpus().to_vec();
    let stats = trainer.stats;
    let loss_trace = trainer.loss_trace.clone();

    match trainer.backend_mut().as_checkpoint_io() {
        Some(io) => {
            let st = io.snapshot_full_state()?;
            let bytes = save(
                path,
                &cfg,
                &topo,
                TensSource::Full(&st),
                &corpus,
                &cursors,
                &stats,
                &loss_trace,
            )?;
            Ok((bytes, true))
        }
        None => {
            let bytes = save(
                path,
                &cfg,
                &topo,
                TensSource::Read(trainer.backend_mut()),
                &corpus,
                &cursors,
                &stats,
                &loss_trace,
            )?;
            Ok((bytes, false))
        }
    }
}

/// A loaded checkpoint (see [`load`]).
#[derive(Debug)]
pub struct Checkpoint {
    pub tag: ConfigTag,
    /// `true` iff the `xs` extras section is present (CPU full-state file).
    pub resumable: bool,
    pub topo: Topology,
    pub backend: FullBackendState,
    pub corpus: Vec<u8>,
    pub cursors: Vec<usize>,
    pub stats: TrainerStats,
    pub loss_trace: Vec<f32>,
}

impl Checkpoint {
    /// Trainer step counter at save time (scheduling reference point).
    pub fn steps(&self) -> usize {
        self.stats.steps
    }
}

fn usize_from(v: u64, what: &str) -> Result<usize> {
    usize::try_from(v).map_err(|_| anyhow::anyhow!("{what}: {v} exceeds usize"))
}

/// Loads and structurally validates a checkpoint file (magic, version,
/// section table, section lengths, cross-section size coherence). The
/// config-coherence check against a *target* run is separate
/// ([`ConfigTag::assert_matches`] via [`resume_cpu_trainer`]).
pub fn load(path: &Path) -> Result<Checkpoint> {
    let mut raw = Vec::new();
    std::fs::File::open(path)
        .with_context(|| format!("opening checkpoint {}", path.display()))?
        .read_to_end(&mut raw)
        .with_context(|| format!("reading checkpoint {}", path.display()))?;

    let mut rd = Reader::new(&raw);
    let magic_ok = raw.len() >= MAGIC.len() && rd.take(MAGIC.len())? == MAGIC;
    if !magic_ok {
        bail!("not a TEEN checkpoint (bad magic): {}", path.display());
    }
    let version = rd.u32_le()?;
    if version != FORMAT_VERSION {
        bail!(
            "unsupported checkpoint format version {version} (this build reads {FORMAT_VERSION})"
        );
    }
    let count = rd.u32_le()? as usize;
    if count > 4096 {
        bail!("implausible checkpoint section count {count}");
    }
    let mut table: Vec<(u32, u64)> = Vec::with_capacity(count);
    for _ in 0..count {
        let id = rd.u32_le()?;
        let len = rd.u64()?;
        table.push((id, len));
    }
    let mut got: Vec<(u32, Vec<u8>)> = Vec::with_capacity(count);
    for &(id, len) in &table {
        if len > usize::MAX as u64 {
            bail!("section id {id}: byte length {len} exceeds platform usize");
        }
        let body = rd.take(len as usize)?.to_vec();
        if got.iter().any(|(i, _)| *i == id) {
            bail!("duplicate checkpoint section id {id}");
        }
        got.push((id, body));
    }
    let missing = |id: u32| -> Result<Vec<u8>> {
        got.iter()
            .find(|(i, _)| *i == id)
            .map(|(_, b)| b.clone())
            .ok_or_else(|| anyhow::anyhow!("checkpoint is missing section id {id}"))
    };
    let cfg_b = missing(S_CFG)?;
    let meta_b = missing(S_META)?;
    let tens_b = missing(S_TENS)?;
    let xs_b: Option<Vec<u8>> = got
        .iter()
        .find(|(i, _)| *i == S_XS)
        .filter(|(_, b)| !b.is_empty())
        .map(|(_, b)| b.clone());
    let corpus_b = missing(S_CORPUS)?;
    let run_b = missing(S_RUN)?;

    // cfg tag (field count declared on file; the full 32 fields are read + the
    // payload boundary checked)
    let mut rt = Reader::new(&cfg_b);
    let nf = rt.u32_le()? as usize;
    if nf != 32 {
        bail!("checkpoint config tag has {nf} fields, expected {}", TAG_FIELDS.len());
    }
    let mut fields = [0u64; 32];
    for slot in fields.iter_mut() {
        *slot = rt.u64()?;
    }
    if rt.pos != cfg_b.len() {
        bail!("checkpoint config tag has trailing bytes");
    }
    let tag = ConfigTag { fields };
    let resumable = tag.resumable();
    if resumable != xs_b.is_some() {
        bail!(
            "inconsistent checkpoint: has_full_state={} but the xs extras section is {}",
            if resumable { "1" } else { "0" },
            if xs_b.is_some() { "present" } else { "missing" }
        );
    }

    // meta (topology)
    let mut rm = Reader::new(&meta_b);
    let n_meta = usize_from(rm.u64()?, "meta n")?;
    if n_meta != tag.fields[0] as usize {
        bail!("meta section n ({n_meta}) != tag n_max ({})", tag.fields[0]);
    }
    let m_node = rm.f32_vec()?;
    let bias = rm.f32_vec()?;
    let base_decay = rm.f32_vec()?;
    let dissonance = rm.f32_vec()?;
    let cooldown_u = rm.u64_vec()?;
    let freq = rm.f32_vec()?;
    for (name, v, want) in [
        ("m_node", m_node.len(), n_meta),
        ("bias", bias.len(), n_meta),
        ("base_decay", base_decay.len(), n_meta),
        ("dissonance", dissonance.len(), n_meta),
        ("cooldown", cooldown_u.len(), n_meta),
        ("freq", freq.len(), 256),
    ] {
        if v != want {
            bail!("meta.{name}: length {v} != {want}");
        }
    }
    let mut cooldown = vec![0u32; cooldown_u.len()];
    for (dst, &src) in cooldown.iter_mut().zip(cooldown_u.iter()) {
        *dst = u32::try_from(src).map_err(|_| anyhow::anyhow!("cooldown {src} exceeds u32"))?;
    }
    let topo = Topology {
        m_node,
        bias,
        base_decay,
        dissonance,
        cooldown,
        freq: freq
            .try_into()
            .map_err(|_| anyhow::anyhow!("freq must be [f32; 256]"))?,
    };

    // tensors
    let mut rb = Reader::new(&tens_b);
    let n_tens = usize_from(rb.u64()?, "tens n")?;
    if n_tens != tag.fields[0] as usize {
        bail!("tens section n ({n_tens}) != tag n_max ({})", tag.fields[0]);
    }
    let w = rb.f32_vec()?;
    let t = rb.f32_vec()?;
    let m_edge = rb.f32_vec()?;
    let age = rb.f32_vec()?;
    let b_tens = usize_from(rb.u64()?, "tens batch")?;
    if b_tens != tag.fields[2] as usize {
        bail!("tens section batch ({b_tens}) != tag batch ({})", tag.fields[2]);
    }
    let s = rb.f32_vec()?;
    let s_old = rb.f32_vec()?;
    let s_free = rb.f32_vec()?;
    let s_clamped = rb.f32_vec()?;
    let d = rb.f32_vec()?;
    let n = n_tens;
    let b = b_tens;
    let mut backend = FullBackendState {
        w,
        t,
        m_edge,
        age,
        s,
        s_old,
        s_free,
        s_clamped,
        d,
        r: Vec::new(),
        last_inputs: Vec::new(),
        syn_salt: 0,
    };
    if resumable {
        let xs_buf = xs_b.context("resumable checkpoint has no xs section")?;
        let mut rx = Reader::new(xs_buf.as_slice());
        backend.r = rx.f32_vec()?;
        backend.last_inputs = rx.byte_vec()?;
        backend.syn_salt = rx.u64()?;
        if rx.pos != rx.buf.len() {
            bail!("checkpoint xs section has trailing bytes");
        }
    }
    validate_state(&backend, n, b, resumable)?;

    // corpus + cursors
    let mut rc = Reader::new(&corpus_b);
    let corpus = rc.byte_vec()?;
    if corpus.is_empty() {
        bail!("checkpoint corpus is empty");
    }
    let cursors_u = rc.u64_vec()?;
    if cursors_u.len() != b {
        bail!("checkpoint cursors: {} != batch {b}", cursors_u.len());
    }
    if rc.pos != rc.buf.len() {
        bail!("checkpoint corpus section has trailing bytes");
    }
    let mut cursors = Vec::with_capacity(cursors_u.len());
    for (i, &c) in cursors_u.iter().enumerate() {
        let c = usize_from(c, "cursor")?;
        anyhow::ensure!(c < corpus.len(), "checkpoint cursor {i} ({c}) out of corpus bounds");
        cursors.push(c);
    }

    // run bookkeeping
    let mut rr = Reader::new(&run_b);
    let mut cnt = [0u64; 7];
    for slot in cnt.iter_mut() {
        *slot = rr.u64()?;
    }
    let loss_trace = rr.f32_vec()?;
    if rr.pos != rr.buf.len() {
        bail!("checkpoint run section has trailing bytes");
    }
    let mut si = [0usize; 7];
    for (dst, &src) in si.iter_mut().zip(cnt.iter()) {
        *dst = usize_from(src, "trainer counter")?;
    }
    let stats = TrainerStats {
        steps: si[0],
        evolve_calls: si[1],
        mitoses: si[2],
        bridges: si[3],
        pruned_edges: si[4],
        killed_nodes: si[5],
        resets_issued: si[6],
    };

    Ok(Checkpoint {
        tag,
        resumable,
        topo,
        backend,
        corpus,
        cursors,
        stats,
        loss_trace,
    })
}

/// Zeroed [`Topology`] of the given size (a pure allocation placeholder for
/// `CpuBackend::build`, whose §4-init output is fully overwritten by
/// [`CheckpointIo::restore_full_state`] on resume; `freq` starts at the
/// configured 1e-3 default and is likewise overwritten via `sync_topo`).
pub fn empty_topology(n: usize) -> Topology {
    Topology {
        m_node: vec![0.0; n],
        bias: vec![0.0; n],
        base_decay: vec![0.0; n],
        dissonance: vec![0.0; n],
        cooldown: vec![0; n],
        freq: [1e-3; 256],
    }
}

/// Rebuilds a resuming trainer from a loaded checkpoint (the CLI
/// `train --load …` path). Only CPU-written (`resumable`) checkpoints can be
/// resumed; the CPU backend's full state is restored through the §13
/// [`CheckpointIo`] hook, then the restored engine `Topology` is pushed down
/// with `sync_topo` so metadata (m_node, bias, decay, **freq**, D) is
/// consistent on both sides.
///
/// Returns a `Trainer` over `Box<dyn Backend>` — the CLI shape — with
/// `stats` + `loss_trace` restored so step- and evolve-scheduling
/// (`stats.steps % topology_period`, `% reset_every`) continues exactly where
/// the saved run stopped.
pub fn resume_cpu_trainer(cfg: SimConfig, cp: Checkpoint) -> Result<Trainer<Box<dyn Backend>>> {
    cp.tag
        .assert_matches(&cfg)
        .context("cannot resume from checkpoint (config mismatch)")?;
    anyhow::ensure!(
        cp.resumable,
        "cannot resume: the checkpoint is a snapshot-only export (written from a backend \
         without full-state I/O, e.g. --backend gpu); resume requires a CPU-written \
         checkpoint (train --backend cpu --save <path>)"
    );
    let n = cfg.n_max;
    anyhow::ensure!(cp.topo.m_node.len() == n, "checkpoint n_max != config n_max");
    anyhow::ensure!(cp.cursors.len() == cfg.batch, "checkpoint cursors != batch");

    // Allocate + run §4 init; its tensors are fully overwritten by the
    // restore below (the backend's own freq mirror starts at the 1e-3
    // default and is pushed down by the `sync_topo` afterwards).
    let mut backend =
        crate::backend::cpu::CpuBackend::build(&cfg, &empty_topology(n), cfg.seed)
            .context("building the CPU backend for resume")?;
    {
        let io = backend
            .as_checkpoint_io()
            .expect("CPU reference backend implements CheckpointIo");
        io.restore_full_state(&cp.backend)?;
    }

    let sampler = ByteSampler::with_offsets(cp.corpus, &cp.cursors);
    let mut trainer: Trainer<Box<dyn Backend>> =
        Trainer::new(cfg, Box::new(backend) as Box<dyn Backend>, cp.topo, sampler)?;
    trainer.stats = cp.stats;
    trainer.loss_trace = cp.loss_trace;
    let topo = trainer.topology().clone();
    trainer.backend_mut().sync_topo(&topo)?;
    Ok(trainer)
}
