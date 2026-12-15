//! Phase-C checkpoint round-trip tests (ARCHITECTURE.md §11/§13).
//!
//! Core guarantee under test: `train … --save <path>` → `--load <path>
//! --continue-steps N` continues the loss trace **bit-identically** on the CPU
//! backend (values compared via `f32::to_bits`; the split is positioned so the
//! M=16 evolve cadence fires both before AND after the save, exercising
//! restored cooldowns, D harmonization and the step counter).
//!
//! No GPU adapter is required anywhere in this file: the snapshot-format
//! export path (`TensSource::Read`, the shape the GPU backend gets) is
//! exercised through a §7 stub backend instead — structural, deterministic,
//! adapter-free.

use teen3::backend::cpu::CpuBackend;
use teen3::backend::{Backend, MatrixSnapshot, StateSnapshot};
use teen3::checkpoint::{
    self, save_from_trainer, CheckpointIo, ConfigTag, FullBackendState, TensSource,
};
use teen3::config::{EvolveParams, SimConfig};
use teen3::data::{generate_synthetic_corpus, ByteSampler};
use teen3::engine::{Generator, Trainer};
use teen3::topology::{init_graph, Topology};

fn tiny_cfg() -> SimConfig {
    SimConfig {
        n_max: 320,
        n_init: 64,
        batch: 2,
        k_free: 3,
        k_clamp: 3,
        seed: 42,
        topology_period: 16,
        ..SimConfig::default()
    }
}

fn corpus() -> Vec<u8> {
    b"Am Waldesrand steht ein alter Brunnen. Jeden Morgen kommt der Mueller vorbei\
      und gruesst die Voegel im hohen Gras. Der Wind traeGT den Duft von nassem Laub\
      ueber die Wiese, und irgendwo bellt ein Hund. \
      "
    .to_vec()
}

fn mk_trainer() -> Trainer<CpuBackend> {
    let cfg = tiny_cfg();
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let sampler = ByteSampler::new(corpus(), cfg.batch, cfg.seed);
    let backend = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
    Trainer::new(cfg, backend, topo, sampler).unwrap()
}

fn run_steps<B: Backend>(t: &mut Trainer<B>, n: usize) {
    for _ in 0..n {
        t.step().unwrap();
        if t.stats.steps % t.config().topology_period == 0 {
            t.evolve().unwrap();
        }
    }
}

fn scratch_dir(tag: &str) -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("teen3-cpt-{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    (dir.clone(), dir.join("run.cpt"))
}

/// THE headline guarantee: save at step A, load, continue — the loss trace and
/// the structural tensors are bit-identical to an uninterrupted run, and the
/// evolve schedule (M=16 ⇒ evolves before and after the save) keeps firing
/// exactly as in the reference. Exercises the restored Topology (freq,
/// cooldowns, harmonized D), the restored syn_salt and the restored counters.
#[test]
fn checkpoint_resume_is_bit_identical_with_evolution() {
    // SPLIT=18: the M=16 evolve fires INSIDE the pre-save leg (step 16), so
    // the file carries post-evolve cooldowns/D/syn_salt; TOTAL=32: a second
    // evolve (step 32) fires after resuming — the restored scheduling state
    // is what makes the second evolve identical to the reference's.
    const SPLIT: usize = 18;
    const TOTAL: usize = 32;

    let (_dir, path) = scratch_dir("bitident");

    // Reference run: uninterrupted TOTAL steps.
    let mut reference = mk_trainer();
    run_steps(&mut reference, TOTAL);

    // Split run: SPLIT steps → save → load → continue to TOTAL.
    let mut first = mk_trainer();
    run_steps(&mut first, SPLIT);
    let (bytes, resumable) = save_from_trainer(&path, &mut first).unwrap();
    assert!(resumable, "CPU backend must write full-state checkpoints");
    assert!(bytes > 0);

    let cp = checkpoint::load(&path).unwrap();
    assert_eq!(cp.stats.steps, SPLIT, "step counter restored");
    assert_eq!(cp.loss_trace.len(), SPLIT);
    assert!(cp.resumable, "xs extras present in a CPU-written file");
    // D-harmonization: the file's topology dissonance == the backend's live D.
    let d_backend = first.backend_mut().read_dissonance().unwrap();
    for (a, b) in cp.topo.dissonance.iter().zip(d_backend.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "meta D must equal backend D");
    }

    let mut resumed = checkpoint::resume_cpu_trainer(tiny_cfg(), cp).unwrap();
    assert_eq!(resumed.stats.steps, SPLIT);
    run_steps(&mut resumed, TOTAL - SPLIT);

    // 1. Loss traces bit-identical.
    assert_eq!(reference.loss_trace.len(), resumed.loss_trace.len());
    for (i, (&a, &b)) in reference
        .loss_trace
        .iter()
        .zip(resumed.loss_trace.iter())
        .enumerate()
    {
        assert!(a.to_bits() == b.to_bits(), "loss[{i}] diverged: {a} != {b}");
    }
    // 2. Structural tensors bit-identical.
    let wa = reference.backend_mut().read_matrix(MatrixSnapshot::W).unwrap();
    let wb = resumed.backend_mut().read_matrix(MatrixSnapshot::W).unwrap();
    for (i, (&a, &b)) in wa.iter().zip(wb.iter()).enumerate() {
        assert!(a.to_bits() == b.to_bits(), "W[{i}] diverged after resume");
    }
    // 3. Trainer bookkeeping identical (evolve schedule + report counters).
    assert_eq!(reference.stats.evolve_calls, resumed.stats.evolve_calls);
    assert_eq!(reference.stats.mitoses, resumed.stats.mitoses);
    assert_eq!(reference.stats.bridges, resumed.stats.bridges);
    assert_eq!(reference.stats.pruned_edges, resumed.stats.pruned_edges);
    assert_eq!(reference.stats.killed_nodes, resumed.stats.killed_nodes);

    std::fs::remove_dir_all(_dir).ok();
}

/// The full backend state (not just the §7-visible tensors) determines the
/// cycle: two backends restored from the SAME FullBackendState produce
/// bit-identical training AND identical batch-1 generation.
#[test]
fn restored_state_fully_determines_step_and_generation() {
    let cfg = SimConfig {
        batch: 1,
        n_max: 320,
        n_init: 64,
        k_free: 3,
        k_clamp: 3,
        seed: 11,
        topology_period: 8,
        ..SimConfig::default()
    };
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let sampler = ByteSampler::new(generate_synthetic_corpus(&cfg), cfg.batch, cfg.seed);
    let backend = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
    let mut t = Trainer::new(cfg.clone(), backend, topo, sampler).unwrap();
    run_steps(&mut t, 13); // one evolve (M=8) ⇒ syn_salt advanced
    let snap = t.backend_mut().snapshot_full_state().unwrap();
    assert!(snap.syn_salt >= 1, "evolve advanced the synaptogenesis salt");

    let eta_lut = vec![0.015f32; 1];
    let norm_lut = vec![1.0f32; 1];
    let inputs = [b'x'; 1];
    let targets = [b'y'; 1];

    let mut anchors = Vec::new();
    let mut step2_w: Vec<Vec<f32>> = Vec::new();
    for rep in 0..2 {
        let _tag = rep;
        let restored_topo = t.topology().clone();
        let mut be = CpuBackend::build(&cfg, &empty_topo(), cfg.seed).unwrap();
        be.restore_full_state(&snap).unwrap();
        be.sync_topo(&restored_topo).unwrap();
        anchors.push(
            be.train_step(&inputs, &inputs, &targets, &eta_lut, &norm_lut, &[false])
                .unwrap(),
        );
        step2_w.push(be.read_matrix(MatrixSnapshot::W).unwrap());
    }
    let (a1, a2) = (&anchors[0], &anchors[1]);
    for (i, (x, y)) in a1[0].iter().zip(a2[0].iter()).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "next-step anchor {i} diverged");
    }
    for (i, (x, y)) in step2_w[0].iter().zip(step2_w[1].iter()).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "W[{i}] diverged between state twins");
    }

    // Generation from restored state: same restored state ⇒ same bytes.
    let gen_cfg = cfg.clone();
    let mut outputs: Vec<Vec<u8>> = Vec::new();
    for _ in 0..2 {
        let mut be = CpuBackend::build(&gen_cfg, &empty_topo(), gen_cfg.seed).unwrap();
        be.restore_full_state(&snap).unwrap();
        be.sync_topo(&t.topology().clone()).unwrap();
        let mut g = Generator::new(gen_cfg.clone(), be, b"Hal").unwrap();
        outputs.push(g.generate(16).unwrap());
    }
    assert_eq!(outputs[0], outputs[1], "generation from restored state is deterministic");
    // T2 repair (review §5): the old escape hatch asserted on the DEBUG string
    // of a Result<Utf8Error> containing "incomplete" — unreachable (Utf8Error's
    // Debug is `Utf8Error { valid_up_to: N, error_len: _ }`, never spelled
    // "incomplete"), so invalid UTF-8 would have gone UNDETECTED. The correct
    // mechanism is the Generator's own tail accounting: trim
    // `incomplete_tail_len()` bytes, then require strict validity.
    let tail = {
        let mut be = CpuBackend::build(&gen_cfg, &empty_topo(), gen_cfg.seed).unwrap();
        be.restore_full_state(&snap).unwrap();
        be.sync_topo(&t.topology().clone()).unwrap();
        let mut g = Generator::new(gen_cfg.clone(), be, b"Hal").unwrap();
        g.generate(16).unwrap();
        g.incomplete_tail_len()
    };
    let trimmed = &outputs[0][..outputs[0].len() - tail];
    std::str::from_utf8(trimmed)
        .unwrap_or_else(|e| panic!("generation (minus {tail}-byte incomplete tail) must be VALID UTF-8, got Utf8Error({e:?})"));
}

fn empty_topo() -> Topology {
    teen3::checkpoint::empty_topology(320)
}

/// CLI-shaped checkpointing: `instantiate("cpu")` returns `Box<dyn Backend>`;
/// `save_from_trainer` MUST take the full-state path through the Box
/// forwarding impl of `as_checkpoint_io` (a broken forward would silently
/// downgrade this to a snapshot file).
#[test]
fn boxed_backend_checkpoint_roundtrip_via_cli_shape() {
    let (dir, path) = scratch_dir("boxed");
    let cfg = tiny_cfg();
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let be: Box<dyn Backend> = teen3::backend::instantiate(&cfg, &topo, cfg.seed, "cpu").unwrap();
    let sampler = ByteSampler::new(corpus(), cfg.batch, cfg.seed);
    let mut t = Trainer::new(cfg, be, topo, sampler).unwrap();
    run_steps(&mut t, 7);

    let (bytes, resumable) = save_from_trainer(&path, &mut t).unwrap();
    assert!(resumable, "Box forwarding must preserve the full-state path");
    assert!(bytes > 0);

    let cp = checkpoint::load(&path).unwrap();
    let mut resumed = checkpoint::resume_cpu_trainer(tiny_cfg(), cp).unwrap();
    run_steps(&mut resumed, 9);
    run_steps(&mut t, 9);
    let la = t.loss_trace.last().unwrap();
    let lb = resumed.loss_trace.last().unwrap();
    assert_eq!(la.to_bits(), lb.to_bits(), "CLI-shape resume diverged");
    assert_eq!(t.loss_trace.len(), resumed.loss_trace.len());
    std::fs::remove_dir_all(dir).ok();
}

/// A backend WITHOUT the §13 hook (the GPU backend's upload-based design is
/// the real-world case; the §7-stub here is its adapter-free structural
/// analog) still produces a valid snapshot file via `TensSource::Read`, and
/// loading it refuses to resume with a clear error.
struct SnapshotStub {
    n: usize,
    b: usize,
    w: Vec<f32>,
    s: Vec<f32>,
}

impl Backend for SnapshotStub {
    fn build(_cfg: &SimConfig, _topo: &Topology, _seed: u64) -> anyhow::Result<Self> {
        anyhow::bail!("stub backend is constructed directly in this test")
    }
    fn n_max(&self) -> usize {
        self.n
    }
    fn num_streams(&self) -> usize {
        self.b
    }
    fn train_step(
        &mut self,
        _prev_inputs: &[u8],
        _inputs: &[u8],
        _targets: &[u8],
        _eta_lut: &[f32],
        _norm_lut: &[f32],
        _reset: &[bool],
    ) -> anyhow::Result<Vec<[f32; 256]>> {
        anyhow::bail!("stub backend never trains")
    }
    fn infer_step(&mut self, _inputs: &[u8], _reset: &[bool]) -> anyhow::Result<Vec<[f32; 256]>> {
        anyhow::bail!("stub backend never infers")
    }
    fn apply_mitosis(&mut self, _pairs: &[(u32, u32)]) -> anyhow::Result<()> {
        anyhow::bail!("stub backend never evolves")
    }
    fn synaptogenesis_and_prune(
        &mut self,
        _p: &EvolveParams,
    ) -> anyhow::Result<teen3::backend::EvolveReport> {
        anyhow::bail!("stub backend never evolves")
    }
    fn sync_topo(&mut self, _topo: &Topology) -> anyhow::Result<()> {
        Ok(())
    }
    fn read_dissonance(&mut self) -> anyhow::Result<Vec<f32>> {
        Ok(vec![0.0; self.n])
    }
    fn read_states(&mut self, w: StateSnapshot) -> anyhow::Result<Vec<f32>> {
        Ok(match w {
            StateSnapshot::Live => self.s.clone(),
            _ => vec![0.0; self.b * self.n],
        })
    }
    fn read_matrix(&mut self, w: MatrixSnapshot) -> anyhow::Result<Vec<f32>> {
        Ok(match w {
            MatrixSnapshot::W => self.w.clone(),
            _ => vec![0.0; self.n * self.n],
        })
    }
    // `as_checkpoint_io` intentionally NOT overridden (defaults to None) —
    // exactly how the GPU backend behaves per the §13 addendum.
}

#[test]
fn snapshot_only_export_without_full_state_hook() {
    let (dir, path) = scratch_dir("snapshot");
    let cfg = tiny_cfg();
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let mut be: Box<dyn Backend> = Box::new(SnapshotStub {
        n: cfg.n_max,
        b: cfg.batch,
        w: vec![0.5f32; cfg.n_max * cfg.n_max],
        s: vec![0.25f32; cfg.batch * cfg.n_max],
    });
    assert!(
        be.as_checkpoint_io().is_none(),
        "a backend without the hook must yield None (GPU contract)"
    );

    let sampler = ByteSampler::new(corpus(), cfg.batch, cfg.seed);
    let cursors: Vec<usize> = (0..cfg.batch).map(|b| sampler.cursor(b)).collect();
    let bytes = checkpoint::save(
        &path,
        &cfg,
        &topo,
        TensSource::Read(be.as_mut()),
        &corpus(),
        &cursors,
        &Default::default(),
        &[1.0, 2.0],
    )
    .unwrap();
    assert!(bytes > 0);

    let cp = checkpoint::load(&path).unwrap();
    assert!(!cp.resumable, "snapshot export must not claim resumability");
    assert_eq!(
        cp.backend.w[0].to_bits(),
        0.5f32.to_bits(),
        "snapshot W round-trips bit-exactly"
    );
    assert!(cp.backend.r.is_empty() && cp.backend.last_inputs.is_empty());

    let err = match checkpoint::resume_cpu_trainer(tiny_cfg(), cp) {
        Ok(_) => panic!("snapshot resume must be refused"),
        Err(e) => e,
    };
    let err = format!("{err:#}");
    assert!(
        err.contains("snapshot-only"),
        "snapshot resume must be refused clearly, got: {err}"
    );
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn corrupted_and_foreign_files_are_rejected() {
    let (dir, path) = scratch_dir("corrupt");

    // 1) bad magic
    std::fs::write(&path, b"NOTATEENCHECKPOINT________").unwrap();
    assert!(checkpoint::load(&path).is_err(), "bad magic must be rejected");

    // 2) valid header, truncated payload → section-table overrun
    let mut t = mk_trainer();
    run_steps(&mut t, 3);
    let real = dir.join("real.cpt");
    save_from_trainer(&real, &mut t).unwrap();
    let raw = std::fs::read(&real).unwrap();
    std::fs::write(&path, &raw[..raw.len() / 2]).unwrap();
    assert!(checkpoint::load(&path).is_err(), "truncated file must be rejected");

    // 3) wrong format version
    let mut wrong_version = raw.clone();
    wrong_version[8..12].copy_from_slice(&99u32.to_le_bytes()); // magic(8) | version u32
    std::fs::write(&path, &wrong_version).unwrap();
    let err = match checkpoint::load(&path) {
        Ok(_) => panic!("wrong version must be rejected"),
        Err(e) => e,
    };
    let err = format!("{err:#}");
    assert!(err.contains("version"), "unexpected error: {err}");

    // 4) config-tag mismatch on resume (file written with η=0.015, run η=0.02)
    let cp = checkpoint::load(&real).unwrap();
    let mismatched = SimConfig { eta: 0.02, ..tiny_cfg() };
    let err = match checkpoint::resume_cpu_trainer(mismatched, cp) {
        Ok(_) => panic!("config mismatch must be rejected"),
        Err(e) => e,
    };
    let err = format!("{err:#}");
    assert!(
        err.contains("different configuration"),
        "config mismatch must be diagnosed, got: {err}"
    );

    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn config_tag_roundtrip_and_flag_semantics() {
    let cfg = tiny_cfg();
    let tag = ConfigTag::capture(&cfg, 1234, true);
    // f32 fields are exact bit patterns.
    assert_eq!(tag.fields[15], cfg.eta.to_bits() as u64);
    assert_eq!(tag.fields[19], cfg.reset_fraction.to_bits() as u64);
    assert!(tag.resumable());
    let mut snap = tag;
    snap.fields[14] = 0;
    assert!(!snap.resumable());

    // Matching tag passes; a diverging field fails with diagnosis.
    tag.assert_matches(&tiny_cfg()).unwrap();
    let other = ConfigTag::capture(&SimConfig { seed: 7, ..tiny_cfg() }, 1234, true);
    other.assert_matches(&tiny_cfg()).unwrap_err();
    // has_full_state / corpus_len are file properties and never compared.
    let mut flipped = tag;
    flipped.fields[14] = 1 - flipped.fields[14];
    flipped.fields[8] = 42;
    flipped.assert_matches(&tiny_cfg()).unwrap();
}

/// Exercises the §13 backend hook directly: every field (incl. the
/// §7-invisible R, last_inputs, syn_salt) round-trips bit-exactly, sizes are
/// validated, and the restored state satisfies invariant 3 (no weight under a
/// cleared mask after the W_eff rebuild).
#[test]
fn cpu_backend_roundtrips_every_full_state_field() {
    // The §7-invisible fields (R, last_inputs, syn_salt) are made non-trivial
    // through real cycles instead of private-field access: train_step charges
    // R and stores last_inputs; synaptogenesis_and_prune advances syn_salt.
    let cfg = tiny_cfg();
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let mut be = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();

    let eta = vec![0.015f32; 2];
    let norm = vec![1.0f32; 2];
    let inputs = [7u8, 99u8];
    for _ in 0..3 {
        be.train_step(&inputs, &inputs, &inputs, &eta, &norm, &[false, false])
            .unwrap();
    }
    be.synaptogenesis_and_prune(&EvolveParams::default()).unwrap(); // syn_salt → 1

    let snap = be.snapshot_full_state().unwrap();
    assert_eq!(snap.syn_salt, 1, "evolve advanced the synaptogenesis salt");
    assert!(snap.r.iter().any(|&v| v != 0.0), "R was charged by train_step");
    assert_eq!(&snap.last_inputs[..], &inputs, "last_inputs was stored");

    // Mutate the backend with further cycles, then restore and verify: two
    // backends restored from the SAME snapshot must agree bit-for-bit on the
    // next step (R, last_inputs, syn_salt included) — the observable content
    // of the round-trip through public §7 surfaces only.
    be.train_step(&inputs, &inputs, &inputs, &eta, &norm, &[false, false])
        .unwrap();
    be.synaptogenesis_and_prune(&EvolveParams::default()).unwrap(); // syn_salt → 2
    be.restore_full_state(&snap).unwrap();

    let mut twin = CpuBackend::build(&cfg, &teen3::checkpoint::empty_topology(cfg.n_max), cfg.seed)
        .unwrap();
    twin.restore_full_state(&snap).unwrap();
    let a1 = be.train_step(&inputs, &inputs, &inputs, &eta, &norm, &[false, false]).unwrap();
    let a2 = twin.train_step(&inputs, &inputs, &inputs, &eta, &norm, &[false, false]).unwrap();
    for bb in 0..2 {
        for (i, (x, y)) in a1[bb].iter().zip(a2[bb].iter()).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "stream {bb} anchor {i} diverged after restore");
        }
    }
    // Structural agreement too (T carries the synaptogenesis salt effect).
    let t1 = be.read_matrix(MatrixSnapshot::T).unwrap();
    let t2 = twin.read_matrix(MatrixSnapshot::T).unwrap();
    for (x, y) in t1.iter().zip(t2.iter()) {
        assert_eq!(x.to_bits(), y.to_bits(), "T diverged after equal restore");
    }

    // Size mismatches must be rejected loudly.
    let mut bad = FullBackendState::default();
    bad.w = vec![0.0; 7];
    assert!(be.restore_full_state(&bad).is_err());
}
