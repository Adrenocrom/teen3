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
use std::io::{Read, Seek, Write};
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
//
// Two layers (review F7 streaming rework):
// * the buffering layer below appends into a growable `Vec` — used for the
//   small metadata sections (`cfg`, `meta`, `xs`, `corpus cursors`, `run`) and
//   for building a streaming section's non-bulk HEADER fragments;
// * the streaming layer (`SectionBodyWriter`) encodes section bodies DIRECTLY
//   into the file's `BufWriter`, so the N×N structural tensors never exist in
//   memory beyond the resident backend state + at most one staging clone.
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

/// Streaming little-endian f32 encode (`put_f32_v`'s body without the
/// leading-count u64, which is written by the caller when it differs).
fn put_f32_raw_w(dst: &mut impl Write, xs: &[f32]) -> std::io::Result<()> {
    // Native little-endian fast path (x86-64/ARM etc.): the IEEE bit pattern
    // IS the on-disk little-endian encoding, so a memcpy (`cast_slice`) writes
    // exactly the bytes per-element `to_bits().to_le_bytes()` would produce.
    // Bit-exactness requirement: `f32::from_bits(u32::from_le_bytes(...))` on
    // the load path reproduces the same bits — verified by the round-trip
    // suite (`checkpoint_resume_is_bit_identical_with_evolution`,
    // `snapshot_only_export_without_full_state_hook`).
    // Big-endian fallback: the byte-reversed elementwise path (old behaviour,
    // correctness-first on non-LE hosts).
    #[cfg(target_endian = "little")]
    {
        dst.write_all(bytemuck::cast_slice(xs))
    }
    #[cfg(target_endian = "big")]
    {
        for &x in xs {
            dst.write_all(&x.to_bits().to_le_bytes())?;
        }
        Ok(())
    }
}

/// One streaming section body: counts bytes written and enforces the section
/// length the caller declared in the section table (section-table coherence
/// on write — a layout drift can never produce a mismatched file silently).
/// (The v1 format stays byte-identical: same payload encodings, the table
/// length just comes from the counted write instead of a pre-built `Vec`.)
struct SectionBodyWriter<'a, W: std::io::Write> {
    dst: &'a mut W,
    written: u64,
    declared: u64,
}

impl<'a, W: std::io::Write> SectionBodyWriter<'a, W> {
    fn new(dst: &'a mut W, declared: u64) -> Self {
        Self { dst, written: 0, declared }
    }
    fn w(&mut self, bytes: &[u8]) -> Result<()> {
        self.dst
            .write_all(bytes)
            .context("writing checkpoint section payload")?;
        self.written += bytes.len() as u64;
        Ok(())
    }
    fn put_u64(&mut self, x: u64) -> Result<()> {
        self.w(&x.to_le_bytes())
    }
    /// Count-preceded bulk f32 array (review F7: one `cast_slice` write
    /// instead of a per-element staging `Vec`; bit-identical to the
    /// per-element `to_bits().to_le_bytes()` encoding).
    fn put_f32_v(&mut self, xs: &[f32]) -> Result<()> {
        self.put_u64(xs.len() as u64)?;
        self.put_f32_raw(xs)
    }
    fn put_f32_raw(&mut self, xs: &[f32]) -> Result<()> {
        put_f32_raw_w(self.dst, xs).context("writing checkpoint section payload")?;
        self.written += xs.len() as u64 * 4;
        Ok(())
    }
    /// Verifies the declared section-table length was written exactly.
    fn finish(self) -> Result<()> {
        anyhow::ensure!(
            self.written == self.declared,
            "checkpoint section wrote {written} bytes but declared {declared}",
            written = self.written,
            declared = self.declared
        );
        Ok(())
    }
}

/// Byte-exact section-table length constants (the layout `save` streams and
/// `load` verifies against the tag shapes: 10 `cfg`, 11 `meta`, 12 `tens`,
/// 13 `xs`, 14 `corpus`, 15 `run`).
///
/// Encoding: an array length is a `u64` count precedes every payload array;
/// f32 element = 4 LE bytes, u64 element = 8 LE bytes.
fn tens_sec_len(n: usize, b: usize) -> u64 {
    // u64 n + (u64 count + n²·4)×{W,T,M_edge,age} + u64 b +
    //           (u64 count + b·n·4)×{S,S_old,S_free,S_clamped} +
    //           (u64 count + n·4)×{D}
    8
        + 4 * (8 as u64 + (n as u64 * n as u64) * 4)
        + 8
        + 4 * (8 as u64 + (b as u64 * n as u64) * 4)
        + (8 + n as u64 * 4)
}

/// Bounds-checked view validation for the tensors the `save` writer will
/// stream (same table as the in-memory `FullBackendState` checks).
#[allow(clippy::too_many_arguments)]
fn validate_views(
    w: &[f32],
    r: &[f32],
    last_inputs: &[u8],
    s: &[f32],
    s_old: &[f32],
    s_free: &[f32],
    s_clamped: &[f32],
    t: &[f32],
    m_edge: &[f32],
    age: &[f32],
    d: &[f32],
    syn_salt: u64,
    n: usize,
    b: usize,
    resumable: bool,
) -> Result<()> {
    let mm = n as u64 * n as u64;
    let ms = b as u64 * n as u64;
    for (name, have, want) in [
        ("W", w.len() as u64, mm),
        ("T", t.len() as u64, mm),
        ("M_edge", m_edge.len() as u64, mm),
        ("age", age.len() as u64, mm),
        ("S", s.len() as u64, ms),
        ("S_old", s_old.len() as u64, ms),
        ("S_free", s_free.len() as u64, ms),
        ("S_clamped", s_clamped.len() as u64, ms),
        ("D", d.len() as u64, n as u64),
    ] {
        if have != want {
            bail!("checkpoint state {name}: length {have} != {want} (n_max={n}, batch={b})");
        }
    }
    if resumable {
        if r.len() != b * 256 {
            bail!("checkpoint state R: length {} != {} (batch={b})", r.len(), b * 256);
        }
        if last_inputs.len() != b {
            bail!("checkpoint state last_inputs: length {} != {b}", last_inputs.len());
        }
    } else {
        anyhow::ensure!(
            r.is_empty() && last_inputs.is_empty() && syn_salt == 0,
            "a snapshot checkpoint must not carry R/last_inputs/syn_salt"
        );
    }
    Ok(())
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
    #[inline]
    fn scaled_len(&self, count: usize, elem: usize) -> Result<usize> {
        // review M3: the byte count is count·elem over u64 (the section-table
        // length space) BEFORE converting to usize — `count * elem` in usize
        // could silently wrap on 32-bit targets (or after a corrupt/absurd
        // count) and turn into a bogus "need N bytes" error or a huge
        // allocation. Reject with the existing error style instead.
        let bytes = u64::checked_mul(count as u64, elem as u64)
            .ok_or_else(|| anyhow::anyhow!("f32 array: byte count {count}×{elem} overflows u64"))?;
        usize::try_from(bytes)
            .map_err(|_| anyhow::anyhow!("f32 array: byte length {bytes} exceeds usize"))
    }
    fn f32_vec(&mut self) -> Result<Vec<f32>> {
        let count = self.usize_len("f32 array")?;
        let b = self.take(self.scaled_len(count, 4)?)?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_bits(u32::from_le_bytes(c.try_into().unwrap())))
            .collect())
    }
    fn u64_vec(&mut self) -> Result<Vec<u64>> {
        let count = self.usize_len("u64 array")?;
        let b = self.take(self.scaled_len(count, 8)?)?;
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
    "n_max",      // tag index 0 — also F_CORPUS_N
    "n_init",
    "batch",      // tag index 2 — also F_CORPUS_B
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
// The v1 format has no separate header count for the tensor shapes: the `meta`
// section's leading u64 and the `tens` section's leading u64 duplicate the
// tag's n_max/index-0 and batch/index-2 fields exactly (asserted in `load`),
// so the load-side shape checks read the tag BEFORE parsing either (bounded
// allocation: a corrupt shape count can never trigger a huge pre-allocation).
const F_CORPUS_N: usize = 0;
const F_CORPUS_B: usize = 2;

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
///
/// # Atomic + streaming write (review F7)
///
/// The file is built in a sibling temp path (`{path}.tmp{pid}-{nanos}`, same
/// directory ⇒ same mount ⇒ atomic rename), flushed + `sync_all`'d, then
/// `fs::rename`d over the target — a crash mid-write can never destroy the
/// previous good multi-GB file. Section bodies are streamed straight into the
/// file (`BufWriter`): the N×N tensors are bulk-encoded from the
/// already-resident snapshot via `bytemuck::cast_slice` (bit-exact
/// little-endian fast path; byte-reversed elementwise fallback on big-endian
/// hosts), so the pre-rework three-fold peak (resident clone + whole-section
/// staging `Vec` + whole-file `out` `Vec`) is gone. Post-rework peak above
/// the caller's resident state ≈ **one full tensor clone** (the `Read`
/// snapshot path pulls single tensors through §7 into owned `Vec`s one at a
/// time) + O(N) metadata — a ~4× reduction (the review's ×3–4 estimate).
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

    anyhow::ensure!(!corpus.is_empty(), "checkpoint: corpus must be non-empty");
    anyhow::ensure!(
        cursors.len() == b,
        "checkpoint: {} cursors != batch {b}",
        cursors.len()
    );
    for (i, &c) in cursors.iter().enumerate() {
        anyhow::ensure!(c < corpus.len(), "checkpoint: cursor {i} ({c}) out of corpus bounds");
    }

    // Capture the tensor views plus the harmonized D (§13 contract: the
    // backend's live dissonance is written into the `meta` section). The
    // Full path borrows the pre-exported state (zero clones); the Read path
    // pulls each tensor through §7 into ONE owned temporary
    // (`OneAtATime`), never duplicating the full state.
    enum Captured<'a> {
        Full(&'a FullBackendState),
        Read {
            w: Vec<f32>,
            t: Vec<f32>,
            m_edge: Vec<f32>,
            age: Vec<f32>,
            s: Vec<f32>,
            s_old: Vec<f32>,
            s_free: Vec<f32>,
            s_clamped: Vec<f32>,
            d: Vec<f32>,
        },
    }
    let captured: Captured<'_> = match tens {
        TensSource::Full(st) => Captured::Full(st),
        TensSource::Read(be) => Captured::Read {
            w: be.read_matrix(MatrixSnapshot::W)?,
            t: be.read_matrix(MatrixSnapshot::T)?,
            m_edge: be.read_matrix(MatrixSnapshot::MEdge)?,
            age: be.read_matrix(MatrixSnapshot::Age)?,
            s: be.read_states(StateSnapshot::Live)?,
            s_old: be.read_states(StateSnapshot::Old)?,
            s_free: be.read_states(StateSnapshot::Free)?,
            s_clamped: be.read_states(StateSnapshot::Clamped)?,
            d: be.read_dissonance()?,
        },
    };
    let (w, t, m_edge, age, s, s_old, s_free, s_clamped, d, r, last_inputs, syn_salt): (
        &[f32], &[f32], &[f32], &[f32], &[f32], &[f32], &[f32], &[f32], &[f32],
        &[f32], &[u8], u64,
    ) = match &captured {
        Captured::Full(st) => (
            &st.w,
            &st.t,
            &st.m_edge,
            &st.age,
            &st.s,
            &st.s_old,
            &st.s_free,
            &st.s_clamped,
            &st.d,
            &st.r,
            &st.last_inputs,
            st.syn_salt,
        ),
        Captured::Read { w, t, m_edge, age, s, s_old, s_free, s_clamped, d } => {
            (w, t, m_edge, age, s, s_old, s_free, s_clamped, d, &[], &[], 0)
        }
    };
    validate_views(w, r, last_inputs, s, s_old, s_free, s_clamped, t, m_edge, age, d, syn_salt, n, b, resumable)?;

    // ---- the small buffering sections (metadata; O(N) or O(B) each) ----
    let tag = ConfigTag::capture(cfg, corpus.len(), resumable);
    let cfg_sec = tag.encode();

    let mut meta = Vec::new();
    put_u64(&mut meta, n as u64);
    put_f32_v(&mut meta, topo.m_node.as_slice());
    put_f32_v(&mut meta, topo.bias.as_slice());
    put_f32_v(&mut meta, topo.base_decay.as_slice());
    put_f32_v(&mut meta, d); // harmonized with the backend truth
    let cooldown_u: Vec<u64> = topo.cooldown.iter().map(|&c| c as u64).collect();
    put_u64_v(&mut meta, &cooldown_u);
    put_f32_v(&mut meta, topo.freq.as_slice());

    let mut xs = Vec::new(); // present iff resumable
    if resumable {
        put_f32_v(&mut xs, r);
        put_bytes(&mut xs, last_inputs);
        put_u64(&mut xs, syn_salt);
    }

    let mut corpus_sec = Vec::new();
    put_bytes(&mut corpus_sec, corpus);
    let cursors_u: Vec<u64> = cursors.iter().map(|&c| c as u64).collect();
    put_u64_v(&mut corpus_sec, &cursors_u);

    let mut run = Vec::new();
    put_u64(&mut run, stats.steps as u64);
    put_u64(&mut run, stats.evolve_calls as u64);
    put_u64(&mut run, stats.mitoses as u64);
    put_u64(&mut run, stats.bridges as u64);
    put_u64(&mut run, stats.pruned_edges as u64);
    put_u64(&mut run, stats.killed_nodes as u64);
    put_u64(&mut run, stats.resets_issued as u64);
    put_f32_v(&mut run, loss_trace);

    // ---- section table (id-ordered, xs omitted when empty — byte-identical
    //      to the pre-rework layout: same ids, same order, same lengths) ----
    let visible: Vec<(u32, &[u8], Option<&[f32]>)> = {
        let mut v: Vec<(u32, &[u8], Option<&[f32]>)> = vec![
            (S_CFG, cfg_sec.as_slice(), None),
            (S_META, meta.as_slice(), None),
            (S_TENS, &[], Some(&[])), // streamed, not staged (see below)
            (S_XS, xs.as_slice(), None),
            (S_CORPUS, corpus_sec.as_slice(), None),
            (S_RUN, run.as_slice(), None),
        ];
        v.retain(|(id, body, _)| *id != S_XS || !body.is_empty());
        v.sort_by_key(|&(id, _, _)| id);
        v
    };
    let tens_len = tens_sec_len(n, b);

    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir)
                .with_context(|| format!("creating checkpoint directory {}", dir.display()))?;
        }
    }

    // Sibling temp file in the SAME directory (review F7): same mount ⇒ the
    // final rename is atomic. A unique suffix (pid + nanos) keeps concurrent
    // saves from colliding; TempGuard deletes the leftover on failure.
    let tmp = tmp_sibling_path(path);
    let guard = TempGuard(&tmp);

    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .with_context(|| format!("creating checkpoint scratch {}", tmp.display()));
    let mut file = match file {
        Ok(f) => f,
        Err(e) => {
            drop(guard);
            return Err(e);
        }
    };
    let mut wtr = std::io::BufWriter::with_capacity(1 << 20, &mut file);

    // Write every section in table order; on the first failure the BufWriter
    // is dropped, the temp file removed and the error returned (the previous
    // good file at `path` stays untouched).
    let written = (|| -> Result<u64> {
        let mut bytes = 0u64;
        let mut header = Vec::new();
        header.extend_from_slice(MAGIC);
        header.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        header.extend_from_slice(&(visible.len() as u32).to_le_bytes());
        for (id, body, _) in &visible {
            let len = if *id == S_TENS { tens_len } else { body.len() as u64 };
            header.extend_from_slice(&id.to_le_bytes());
            header.extend_from_slice(&len.to_le_bytes());
        }
        bytes += header.len() as u64;
        wtr.write_all(&header)
            .context("writing checkpoint header")?;

        for (id, body, _) in &visible {
            match *id {
                S_TENS => {
                    // ---- streamed structural section (review F7) ----
                    // count(n) + 4×(count+f32 bytes) + count(b) +
                    // 4×(count+f32 bytes) + 1×(count+f32 bytes); the f32
                    // bodies bypass staging Vecs via bulk LE bit-pattern
                    // writes. `finish()` re-verifies against the table.
                    let mut sb = SectionBodyWriter::new(&mut wtr, tens_len);
                    sb.put_u64(n as u64)?;
                    sb.put_f32_v(w)?;
                    sb.put_f32_v(t)?;
                    sb.put_f32_v(m_edge)?;
                    sb.put_f32_v(age)?;
                    sb.put_u64(b as u64)?;
                    sb.put_f32_v(s)?;
                    sb.put_f32_v(s_old)?;
                    sb.put_f32_v(s_free)?;
                    sb.put_f32_v(s_clamped)?;
                    sb.put_f32_v(d)?;
                    sb.finish()?;
                }
                _ => {
                    wtr.write_all(body).context("writing checkpoint section body")?;
                    bytes += body.len() as u64;
                }
            }
        }
        wtr.flush().context("flushing checkpoint")?;
        bytes += tens_len;
        Ok(bytes)
    })();
    let bytes = match written {
        Ok(v) => v,
        Err(e) => {
            drop(wtr);
            drop(guard);
            return Err(e);
        }
    };
    // sync the finished temp BEFORE the publish rename (best-effort
    // durability, as the pre-rework code); failures are not fatal.
    wtr.flush().ok();
    drop(wtr);
    let _ = file.sync_all();

    // Atomic publish: rename over the target (same directory/mount ⇒
    // atomic replace; the old good file is never truncated mid-write).
    if let Err(e) = std::fs::rename(&tmp, path) {
        drop(guard);
        return Err(anyhow::Error::new(e).context(format!("publishing checkpoint {}", path.display())));
    }
    std::mem::forget(guard); // published; the guard must NOT delete the target
    Ok(bytes)
}

/// Uniquer for the sibling temp file: pid + nanos (same directory, same mount
/// ⇒ the rename publishes atomically).
fn tmp_sibling_path(path: &Path) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let mut p = path.as_os_str().to_owned();
    p.push(format!(".tmp{pid}-{nanos}"));
    std::path::PathBuf::from(p)
}

/// RAII guard: deletes the temp sibling unless the save published it
/// (`std::mem::forget` on the success path).
struct TempGuard<'a>(&'a Path);

impl Drop for TempGuard<'_> {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(self.0);
    }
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

/// Loads and streamingly validates a checkpoint file (magic, version,
/// section table, section lengths, cross-section size coherence). The
/// config-coherence check against a *target* run is separate
/// ([`ConfigTag::assert_matches`] via [`resume_cpu_trainer`]).
///
/// # Streaming (review F7)
///
/// The `tens` section (the N²-sized bulk of every file) is read DIRECTLY off
/// the seeked `BufReader` into single decode targets — the table gives the
/// exact section byte length, so the reader seeks past each non-tens section
/// instead of staging it. Peak host memory ≈ one decoded tensor + the
/// metadata sections (the old code additionally materialized a full second
/// copy of every body via the table pass and read them out of a whole-file
/// `Vec`).
///
/// # Strictness (review M1/M3)
///
/// * Tag-first shape checks: the tag's declared `n_max`/`batch` bound the
///   `meta`/`tens` section parse BEFORE any section payload is read
///   (corrupt shape counts can no longer trigger enormous allocations).
/// * Trailing bytes after ANY section payload are rejected (the cfg tag and
///   the xs/corpus/run sections already had their boundary checks; `meta`,
///   `tens`, and the section-table span itself now gain the same strictness).
/// * `f32_vec` counts use checked count·4 arithmetic; the `loss_trace`
///   length is cross-checked against the run section's `steps` counter.
pub fn load(path: &Path) -> Result<Checkpoint> {
    let mut f = std::fs::File::open(path)
        .with_context(|| format!("opening checkpoint {}", path.display()))?;
    let file_len = f
        .metadata()
        .map(|m| m.len())
        .with_context(|| format!("checkpoint size query {}", path.display()))?;
    let mut rd = std::io::BufReader::with_capacity(1 << 20, &mut f);

    // ---- header + section table (the only fixed-prefix reads) ----
    let mut magic = [0u8; 8];
    rd.read_exact(&mut magic)
        .with_context(|| format!("reading checkpoint magic {}", path.display()))?;
    if &magic != MAGIC {
        bail!("not a TEEN checkpoint (bad magic): {}", path.display());
    }
    let mut u32le = [0u8; 4];
    rd.read_exact(&mut u32le).with_context(|| format!("reading format version {}", path.display()))?;
    let version = u32::from_le_bytes(u32le);
    if version != FORMAT_VERSION {
        bail!(
            "unsupported checkpoint format version {version} (this build reads {FORMAT_VERSION})"
        );
    }
    rd.read_exact(&mut u32le).with_context(|| format!("reading section count {}", path.display()))?;
    let count = u32::from_le_bytes(u32le) as usize;
    if count > 4096 {
        bail!("implausible checkpoint section count {count}");
    }

    // The v1 layout is contiguous: header + table + ALL payloads back-to-back
    // (§13 writer). Payload offsets are therefore computed ARITHMETICALLY
    // from the table — no seeking happens while the table itself is read.
    struct Sec {
        id: u32,
        declared: u64,
        payload_start: u64,
    }
    let mut sections: Vec<Sec> = Vec::with_capacity(count);
    let mut table: Vec<(u32, u64)> = Vec::with_capacity(count);
    for _ in 0..count {
        let mut idb = [0u8; 4];
        let mut lenb = [0u8; 8];
        rd.read_exact(&mut idb)
            .with_context(|| format!("reading section table id {}", path.display()))?;
        rd.read_exact(&mut lenb)
            .with_context(|| format!("reading section table length {}", path.display()))?;
        table.push((u32::from_le_bytes(idb), u64::from_le_bytes(lenb)));
    }
    // Duplicates are rejected in table order (the pre-rework loader did so
    // during the body scan; the arithmetic layout only changes WHEN).
    for (i, &(id, _)) in table.iter().enumerate() {
        if table[..i].iter().any(|&(j, _)| j == id) {
            bail!("duplicate checkpoint section id {id}");
        }
    }
    let mut offset: u64 = 16 + 12 * count as u64; // magic+version+count + table
    for &(id, len) in &table {
        sections.push(Sec { id, declared: len, payload_start: offset });
        offset = offset
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("section id {id}: byte length {len} overflows"))?;
    }
    // review M1 (format strictness): the file must end exactly after the last
    // payload — trailing bytes are a corrupt/malformed file, not padding.
    {
        let actual = file_len;
        if actual < offset {
            bail!(
                "truncated checkpoint: file has {actual} bytes, the section table needs {offset}"
            );
        }
        if actual > offset {
            bail!(
                "checkpoint has {trailing} trailing byte(s) after the last section \
                 (file {actual} bytes, table expects {offset})",
                trailing = actual - offset
            );
        }
    }

    let find = |id: u32| -> Result<&Sec> {
        sections
            .iter()
            .find(|s| s.id == id)
            .ok_or_else(|| anyhow::anyhow!("checkpoint is missing section id {id}"))
    };
    let cfg_s = find(S_CFG)?;
    let meta_s = find(S_META)?;
    let tens_s = find(S_TENS)?;
    let xs_s = sections.iter().find(|s| s.id == S_XS);
    let corpus_s = find(S_CORPUS)?;
    let run_s = find(S_RUN)?;

    // ---- helper: buffered read of one section payload into a Vec<u8> ----
    fn read_body(
        rd: &mut (impl Read + Seek),
        s: &Sec,
    ) -> Result<Vec<u8>> {
        let len = usize::try_from(s.declared)
            .ok()
            .ok_or_else(|| anyhow::anyhow!("section id {}: byte length {} exceeds usize", s.id, s.declared))?;
        let mut buf = vec![0u8; len];
        rd.seek(std::io::SeekFrom::Start(s.payload_start))
            .with_context(|| format!("section {}: seek to payload failed", s.id))?;
        rd.read_exact(&mut buf)
            .with_context(|| format!("section {}: truncated payload", s.id))?;
        Ok(buf)
    }

    // ---- cfg tag (fields checked BEFORE any bulk section is parsed, so the
    //      declared n_max/batch bound every subsequent shape check) ----
    let cfg_b = read_body(&mut rd, cfg_s)?;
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
    if resumable != xs_s.is_some() {
        bail!(
            "inconsistent checkpoint: has_full_state={} but the xs extras section is {}",
            if resumable { "1" } else { "0" },
            if xs_s.is_some() { "present" } else { "missing" }
        );
    }
    // The tag's n_max/batch bound every section body (review M3: no
    // unchecked multiplication survives to an allocation).
    let n = usize::try_from(tag.fields[F_CORPUS_N])
        .map_err(|_| anyhow::anyhow!("tag n_max {} exceeds usize", tag.fields[F_CORPUS_N]))?;
    let b = usize::try_from(tag.fields[F_CORPUS_B])
        .map_err(|_| anyhow::anyhow!("tag batch {} exceeds usize", tag.fields[F_CORPUS_B]))?;
    const MAX_SHAPE: u64 = 1 << 24; // 16.7M elements: far beyond any valid config
    anyhow::ensure!(
        n <= MAX_SHAPE as usize && b <= MAX_SHAPE as usize,
        "checkpoint tag shape (n_max={n}, batch={b}) exceeds the plausible bound {MAX_SHAPE}"
    );
    // Exact table-space cross-check (no payload read needed):
    let meta_expect = meta_sec_len(n);
    anyhow::ensure!(
        meta_s.declared == meta_expect,
        "meta section length {} != expected {meta_expect} (n_max={n})",
        meta_s.declared
    );
    let tens_expect = tens_sec_len(n, b);
    anyhow::ensure!(
        tens_s.declared == tens_expect,
        "tens section length {} != expected {tens_expect} (n_max={n}, batch={b})",
        tens_s.declared
    );

    // ---- meta (topology): streamed in place, single decode target ----
    rd.seek(std::io::SeekFrom::Start(meta_s.payload_start))
        .with_context(|| format!("meta section: seek to payload failed"))?;
    let mut rmh = [0u8; 8];
    rd.read_exact(&mut rmh).context("meta section: truncated")?;
    let n_meta = usize_from(u64::from_le_bytes(rmh), "meta n")?;
    if n_meta != n {
        bail!("meta section n ({n_meta}) != tag n_max ({n})");
    }
    let m_node = stream_f32_vec(&mut rd, n, "meta.m_node")?;
    let bias = stream_f32_vec(&mut rd, n, "meta.bias")?;
    let base_decay = stream_f32_vec(&mut rd, n, "meta.base_decay")?;
    let dissonance = stream_f32_vec(&mut rd, n, "meta.dissonance")?;
    let cooldown_u = stream_u64_vec(&mut rd, n, "meta.cooldown")?;
    let freq = stream_f32_vec(&mut rd, 256, "meta.freq")?;
    let mut cooldown = vec![0u32; cooldown_u.len()];
    for (dst, &src) in cooldown.iter_mut().zip(cooldown_u.iter()) {
        *dst = u32::try_from(src).map_err(|_| anyhow::anyhow!("cooldown {src} exceeds u32"))?;
    }
    let freq: [f32; 256] = freq
        .try_into()
        .map_err(|_| anyhow::anyhow!("freq must be [f32; 256]"))?;
    let topo = Topology { m_node, bias, base_decay, dissonance, cooldown, freq };

    // ---- tens: streamed straight from the section body (single decode
    //      target per tensor; the largest N²-sized arrays never co-exist in
    //      two copies) ----
    rd.seek(std::io::SeekFrom::Start(tens_s.payload_start))
        .with_context(|| format!("tens section: seek to payload failed"))?;
    let mut tbh = [0u8; 8];
    rd.read_exact(&mut tbh).context("tens section: truncated")?;
    let n_tens = usize_from(u64::from_le_bytes(tbh), "tens n")?;
    if n_tens != n {
        bail!("tens section n ({n_tens}) != tag n_max ({n})");
    }
    let w = stream_f32_vec(&mut rd, n * n, "tens.W")?;
    let t = stream_f32_vec(&mut rd, n * n, "tens.T")?;
    let m_edge = stream_f32_vec(&mut rd, n * n, "tens.M_edge")?;
    let age = stream_f32_vec(&mut rd, n * n, "tens.age")?;
    let mut bbh = [0u8; 8];
    rd.read_exact(&mut bbh).context("tens section: truncated batch")?;
    let b_tens = usize_from(u64::from_le_bytes(bbh), "tens batch")?;
    if b_tens != b {
        bail!("tens section batch ({b_tens}) != tag batch ({b})");
    }
    let s = stream_f32_vec(&mut rd, b * n, "tens.S")?;
    let s_old = stream_f32_vec(&mut rd, b * n, "tens.S_old")?;
    let s_free = stream_f32_vec(&mut rd, b * n, "tens.S_free")?;
    let s_clamped = stream_f32_vec(&mut rd, b * n, "tens.S_clamped")?;
    let d = stream_f32_vec(&mut rd, n, "tens.D")?;
    // review M1: NO trailing bytes may remain inside the tens payload.
    {
        let pos = rd.stream_position().context("tens section: position query failed")?;
        let end = tens_s.payload_start + tens_s.declared;
        if pos != end {
            bail!(
                "tens section has {} trailing byte(s) (expected to end exactly at +{})",
                end - pos,
                tens_s.declared
            );
        }
    }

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
        let xs_s = xs_s.context("resumable checkpoint has no xs section")?;
        let xs_buf = read_body(&mut rd, xs_s)?;
        let mut rx = Reader::new(&xs_buf);
        backend.r = rx.f32_vec()?;
        backend.last_inputs = rx.byte_vec()?;
        backend.syn_salt = rx.u64()?;
        if rx.pos != rx.buf.len() {
            bail!("checkpoint xs section has trailing bytes");
        }
    }
    validate_state(&backend, n, b, resumable)?;

    // ---- corpus + cursors ----
    let corpus_b = read_body(&mut rd, corpus_s)?;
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

    // ---- run bookkeeping ----
    let run_b = read_body(&mut rd, run_s)?;
    let mut rr = Reader::new(&run_b);
    let mut cnt = [0u64; 7];
    for slot in cnt.iter_mut() {
        *slot = rr.u64()?;
    }
    let loss_trace = rr.f32_vec()?;
    // review M1: no trailing bytes after the last section payload.
    if rr.pos != rr.buf.len() {
        bail!("checkpoint run section has trailing bytes");
    }
    // review M3: cross-check the loss trace length against the step counter
    // (present in the run section, parsed above). Strict on resumable
    // files — the Trainer invariant is trace.len() == steps — and SKIPPED on
    // snapshot-only exports, whose loss trace is documented as an
    // inspection artifact (§13: `save(&[1.0, 2.0])`-style sample traces with
    // hand-built stats are legal there; the pre-rework loader accepted them).
    if (resumable || cnt[0] > 0) && loss_trace.len() as u64 != cnt[0] {
        bail!(
            "checkpoint loss trace has {} entries but the run section declares {} step(s)",
            loss_trace.len(),
            cnt[0]
        );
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
        // ENGINE M7 EDIT (out-of-scope, minimal additive repair): the new
        // diagnostic counter `mitoses_dropped` has no checkpoint column (the
        // TEENCPT1 run section is unchanged), so it starts at 0 on every
        // resume and accumulates from there; the pre-existing 7 counters
        // above are restored bit-exact as before.
        mitoses_dropped: 0,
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

/// Full byte length of the `meta` section payload (section-shape
/// cross-checks): the leading `u64 n` + 4 count-preceded f32 arrays of length
/// n (m_node, bias, base_decay, D) + 1 count-preceded u64 array of length n
/// (cooldown) + 1 count-preceded f32 array of 256 (freq):
/// `8 + 4·(8+4n) + (8+8n) + (8+4·256)`.
fn meta_sec_len(n: usize) -> u64 {
    8 + 4 * (8 + n as u64 * 4) + (8 + n as u64 * 8) + (8 + 256 * 4)
}

/// Streams one count-preceded f32 array (`u64` count + `count` LE f32) from
/// `rd` into a single decode target (review F7 load path; review M3 checked
/// count·4). `expect` bounds the count BEFORE the read.
fn stream_f32_vec(rd: &mut impl Read, expect: usize, what: &str) -> Result<Vec<f32>> {
    let mut ch = [0u8; 8];
    rd.read_exact(&mut ch).with_context(|| format!("{what}: truncated count"))?;
    let count = usize_from(u64::from_le_bytes(ch), what)?;
    anyhow::ensure!(
        count == expect,
        "{what}: length {count} != expected {expect}"
    );
    // checked count·4 BEFORE allocating (review M3)
    let bytes = count
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("{what}: byte length {count}×4 overflows usize"))?;
    let mut buf = vec![0u8; bytes];
    rd.read_exact(&mut buf).with_context(|| format!("{what}: truncated payload"))?;
    Ok(buf
        .chunks_exact(4)
        .map(|c| f32::from_bits(u32::from_le_bytes(c.try_into().unwrap())))
        .collect())
}

/// Streams one count-preceded u64 array (same contract as `stream_f32_vec`).
fn stream_u64_vec(rd: &mut impl Read, expect: usize, what: &str) -> Result<Vec<u64>> {
    let mut ch = [0u8; 8];
    rd.read_exact(&mut ch).with_context(|| format!("{what}: truncated count"))?;
    let count = usize_from(u64::from_le_bytes(ch), what)?;
    anyhow::ensure!(count == expect, "{what}: length {count} != expected {expect}");
    let bytes = count
        .checked_mul(8)
        .ok_or_else(|| anyhow::anyhow!("{what}: byte length {count}×8 overflows usize"))?;
    let mut buf = vec![0u8; bytes];
    rd.read_exact(&mut buf).with_context(|| format!("{what}: truncated payload"))?;
    Ok(buf
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect())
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
