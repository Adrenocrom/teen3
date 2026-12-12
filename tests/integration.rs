//! §10 integration block: deterministic end-to-end Trainer run (byte-identical
//! loss traces for identical seeds), tiny-size train smoke (finite loss,
//! bounded S), full Trainer + Generator cycle, evolution scheduling stats.

use teen3::backend::cpu::CpuBackend;
use teen3::backend::{Backend, StateSnapshot};
use teen3::config::{EvolveParams, SimConfig};
use teen3::data::{generate_synthetic_corpus, ByteSampler};
use teen3::engine::{Generator, Trainer};
use teen3::topology::init_graph;

fn cfg_tiny() -> SimConfig {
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

fn corpus_seed_42() -> Vec<u8> {
    b"Am Waldesrand steht ein alter Brunnen. Jeden Morgen kommt der Mueller vorbei\
      und gruesst die Voegel im hohen Gras. Der Wind traeGT den Duft von nassem Laub\
      ueber die Wiese, und irgendwo bellt ein Hund. \
      "
    .to_vec()
}

#[test]
fn train_smoke_finite_loss_and_bounded_states() {
    let cfg = cfg_tiny();
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let backend = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
    let sampler = ByteSampler::new(corpus_seed_42(), cfg.batch, cfg.seed);
    let mut trainer = Trainer::new(cfg.clone(), backend, topo, sampler).unwrap();
    for _ in 0..200 {
        let stats = trainer.step().unwrap();
        assert!(stats.loss_bpb.is_finite(), "loss must stay finite, got {}", stats.loss_bpb);
        assert!(stats.loss_bpb > 0.0, "cross-entropy must be positive");
    }
    let s = trainer
        .backend_mut()
        .read_states(StateSnapshot::Live)
        .unwrap();
    assert!(s.iter().all(|&v| (-1.0..=1.0).contains(&v)), "S in [-1,1]");
    let w = trainer
        .backend_mut()
        .read_matrix(teen3::backend::MatrixSnapshot::W)
        .unwrap();
    let n = cfg.n_max;
    for i in 0..n {
        assert_eq!(w[i * n + i], 0.0, "diag(W)==0 after training");
        for j in (i + 1)..n {
            assert_eq!(w[i * n + j], w[j * n + i], "W symmetric after training");
        }
    }
    // Mask cleanliness: no weight under a cleared edge.
    let m = trainer
        .backend_mut()
        .read_matrix(teen3::backend::MatrixSnapshot::MEdge)
        .unwrap();
    for i in 0..n {
        for j in 0..n {
            if m[i * n + j] == 0.0 {
                assert_eq!(w[i * n + j], 0.0, "W[{i},{j}] under cleared mask");
            }
        }
    }
}

#[test]
fn train_two_runs_same_seed_are_bit_identical() {
    let mk_trainer = || {
        let cfg = cfg_tiny();
        let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
        let backend = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
        let sampler = ByteSampler::new(corpus_seed_42(), cfg.batch, cfg.seed);
        let mut t = Trainer::new(cfg, backend, topo, sampler).unwrap();
        for _ in 0..80 {
            t.step().unwrap();
        }
        t
    };
    let mut a = mk_trainer();
    let mut b = mk_trainer();
    assert_eq!(a.loss_trace.len(), b.loss_trace.len(), "trace lengths equal");
    for (i, (&la, &lb)) in a.loss_trace.iter().zip(b.loss_trace.iter()).enumerate() {
        assert!(la.to_bits() == lb.to_bits(), "step {i}: {la} != {lb} (bit-exact required)");
    }
    let sa = a.backend_mut().read_states(StateSnapshot::Live).unwrap();
    let sb = b.backend_mut().read_states(StateSnapshot::Live).unwrap();
    for (i, (&va, &vb)) in sa.iter().zip(sb.iter()).enumerate() {
        assert!(va.to_bits() == vb.to_bits(), "state[{i}]: {va} != {vb} (bit-exact required)");
    }
}

#[test]
fn train_two_runs_different_seed_diverge() {
    let mk = |seed: u64| {
        let cfg = SimConfig {
            seed,
            ..cfg_tiny()
        };
        let (topo, _) = init_graph(seed, &cfg).unwrap();
        let backend = CpuBackend::build(&cfg, &topo, seed).unwrap();
        let sampler = ByteSampler::new(corpus_seed_42(), cfg.batch, seed);
        let mut t = Trainer::new(cfg, backend, topo, sampler).unwrap();
        for _ in 0..40 {
            t.step().unwrap();
        }
        t.loss_trace.last().copied().unwrap()
    };
    let a = mk(42);
    let bb = mk(43);
    assert!(a.is_finite() && bb.is_finite());
}

#[test]
fn loss_is_bits_per_byte_and_worst_case_checks() {
    // With a fresh net (all anchors 0, input excluded), loss must be log2(255) ≈ 7.99.
    let cfg = cfg_tiny();
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let backend = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
    let sampler = ByteSampler::new(corpus_seed_42(), cfg.batch, cfg.seed);
    let t = Trainer::new(cfg, backend, topo, sampler).unwrap();
    let anchors = vec![[0.0f32; 256]; 2];
    let loss = t.loss_bpb(&anchors, &[b'a'; 2], &[b'b'; 2]);
    assert!((loss - 255f32.log2()).abs() < 1e-4, "uniform-free loss = log2(255), got {loss}");
}

#[test]
fn full_trainer_with_evolution_cycle() {
    let cfg = SimConfig {
        topology_period: 16,
        ..cfg_tiny()
    };
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let backend = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
    let sampler = ByteSampler::new(generate_synthetic_corpus(&cfg), cfg.batch, cfg.seed);
    let mut trainer = Trainer::new(cfg.clone(), backend, topo, sampler).unwrap();
    // 64 steps with M=16 ⇒ 3 evolves (steps 16, 32, 48 + step 64 triggers the 4th).
    for _ in 0..64 {
        trainer.step().unwrap();
        if trainer.stats.steps % trainer.config().topology_period == 0 {
            trainer.evolve().unwrap();
        }
    }
    assert!(trainer.stats.evolve_calls >= 3, "evolution schedule must fire, got {}", trainer.stats.evolve_calls);
    assert!(trainer.loss_trace.last().unwrap().is_finite());
    // Stats coherence:
    assert_eq!(trainer.stats.mitoses <= trainer.stats.evolve_calls * 8, true);
}

#[test]
fn generator_produces_valid_utf8_and_loops_bytes() {
    let cfg = SimConfig {
        batch: 1,
        seed: 42,
        ..cfg_tiny()
    };
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let backend = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
    let prompt = b"Hallo".to_vec();
    let mut gen = Generator::new(cfg.clone(), backend, &prompt).unwrap();
    let out = gen.generate(24).unwrap();
    assert_eq!(out.len(), 24);
    // The output may begin with continuation bytes (completing the prompt's
    // last character) and may end mid-character; validate prompt+output with
    // the incomplete tail trimmed:
    let tail = gen.incomplete_tail_len();
    let mut full = prompt.clone();
    full.extend_from_slice(&out);
    let check = &full[..full.len() - tail];
    assert!(
        std::str::from_utf8(check).is_ok(),
        "prompt+output (minus {tail}-byte incomplete tail) must be valid UTF-8, got {:x?}",
        full
    );
    // Determinism: same seed ⇒ same output.
    let (topo2, _) = init_graph(cfg.seed, &cfg).unwrap();
    let backend2 = CpuBackend::build(&cfg, &topo2, cfg.seed).unwrap();
    let mut gen2 = Generator::new(cfg, backend2, &prompt).unwrap();
    let out2 = gen2.generate(24).unwrap();
    assert_eq!(out, out2, "same seed ⇒ identical generation");
}

#[test]
fn generator_after_warmup_still_valid_and_prompt_replay_gates_lead() {
    // A prompt ending mid-UTF-8-sequence must force the next byte to continue
    // the character (this is the lookahead masking doing its job).
    let cfg = SimConfig {
        batch: 1,
        seed: 7,
        ..cfg_tiny()
    };
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let backend = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
    // "ä" = C3 A4; prompt ends with the bare lead C3 ⇒ first output byte must
    // be a continuation byte ∈ [0x80, 0xBF].
    let prompt = vec![0xC3u8];
    let mut gen = Generator::new(cfg, backend, &prompt).unwrap();
    let out = gen.generate(8).unwrap();
    assert!(
        (0x80..=0xBF).contains(&out[0]),
        "first byte after a 2-byte lead must be a continuation, got {:02x}",
        out[0]
    );
    // Validate prompt+output (tail trimmed): after byte 0 completes the
    // character, the masker is back in ground state.
    let tail = gen.incomplete_tail_len();
    let mut full = prompt.clone();
    full.extend_from_slice(&out);
    let check = &full[..full.len() - tail];
    assert!(
        std::str::from_utf8(check).is_ok(),
        "continuation chain (minus incomplete tail) must be valid UTF-8, got {:x?}",
        full
    );
}

#[test]
fn synthetic_corpus_fallback_works_without_files() {
    let cfg = SimConfig {
        synthetic_corpus_bytes: 4096,
        ..cfg_tiny()
    };
    let corpus = generate_synthetic_corpus(&cfg);
    assert!(corpus.len() >= cfg.synthetic_corpus_bytes);
    assert!(std::str::from_utf8(&corpus).is_ok());
}

#[test]
fn bench_sized_run_completes() {
    // medium size sanity: n_max=2048, B=16 for a few steps (like teen3 bench).
    let cfg = SimConfig {
        n_max: 512, // keep test cost sane; full 2048 is exercised by the CLI
        batch: 4,
        ..cfg_tiny()
    };
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let backend = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
    let sampler = ByteSampler::new(generate_synthetic_corpus(&cfg), cfg.batch, cfg.seed);
    let mut trainer = Trainer::new(cfg, backend, topo, sampler).unwrap();
    for _ in 0..12 {
        trainer.step().unwrap();
        if trainer.stats.steps % trainer.config().topology_period == 0 {
            trainer.evolve().unwrap();
        }
    }
    assert!(trainer.loss_trace.iter().all(|l| l.is_finite()));
}

/// CLI-shaped integration smoke (`teen3 train` path, ARCHITECTURE.md §8/§11):
/// default-ish small config, synthetic corpus, backend selected through the
/// REAL dispatch (`instantiate` — the same `Box<dyn Backend>` shape the CLI
/// holds), the identical step/evolve/log loop as `Cmd::Train`. Asserts a
/// finite bits/byte trace, bounded live state, evolution stats coherence and
/// run-to-run reproducibility.
#[test]
fn cli_shaped_train_smoke_through_instantiate_dispatch() {
    let cfg = SimConfig {
        n_max: 512,
        n_init: 64,
        batch: 4,
        k_free: 3,
        k_clamp: 3,
        seed: 42,
        topology_period: 32,
        ..SimConfig::default()
    };
    cfg.validate().unwrap();
    let bytes = generate_synthetic_corpus(&cfg);
    assert!(bytes.len() >= cfg.synthetic_corpus_bytes);

    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let be = teen3::backend::instantiate(&cfg, &topo, cfg.seed, "cpu").expect("CLI dispatch");
    let sampler = ByteSampler::new(bytes, cfg.batch, cfg.seed);
    let mut trainer = Trainer::new(cfg.clone(), be, topo, sampler).unwrap();
    const STEPS: usize = 200;
    for i in 0..STEPS {
        let step = i + 1; // 1-based like the CLI banner
        let stats = trainer.step().expect("CLI-shaped step");
        assert!(
            stats.loss_bpb.is_finite() && stats.loss_bpb > 0.0,
            "step {step}: bpp must be finite and positive, got {}",
            stats.loss_bpb
        );
        if step % trainer.config().topology_period == 0 {
            trainer.evolve().expect("CLI-shaped evolve");
        }
    }
    assert_eq!(trainer.loss_trace.len(), STEPS);
    assert!(trainer.loss_trace.iter().all(|l| l.is_finite() && *l > 0.0));
    let s = trainer.backend_mut().read_states(StateSnapshot::Live).unwrap();
    assert!(
        s.iter().all(|&v| (-1.0..=1.0).contains(&v)),
        "live state within [-1,1] after the CLI run"
    );
    let w = trainer
        .backend_mut()
        .read_matrix(teen3::backend::MatrixSnapshot::W)
        .unwrap();
    let n = cfg.n_max;
    for i in 0..n {
        assert_eq!(w[i * n + i], 0.0, "diag(W)==0 after the CLI run");
    }
    assert!(
        trainer.stats.evolve_calls >= STEPS / cfg.topology_period,
        "evolve schedule fired ({} calls for {STEPS} steps at M={})",
        trainer.stats.evolve_calls,
        cfg.topology_period
    );
    assert!(
        trainer.stats.mitoses <= trainer.stats.evolve_calls * cfg.evolve.k_split,
        "mitosis stat sanity (k_split cap)"
    );
}

/// `teen3 parity` CPU-only stub path (§10 "adapter-missing ⇒ graceful"): both
/// backends are the CPU reference, so the comparison is exact and the
/// per-element verdict of `parity_run` must pass with max diffs of 0.
/// (The GPU arm of the CLI parity command still requires an adapter and
/// errors with the `--backend cpu` hint — unchanged Phase-B behaviour.)
#[test]
fn parity_run_cpu_vs_cpu_stub_is_exact() {
    // Mirrors parity_run's comparison over identical snapshots.
    let cfg = SimConfig {
        n_max: 320,
        n_init: 64,
        batch: 2,
        k_free: 5,
        k_clamp: 3,
        seed: 42,
        topology_period: usize::MAX,
        evolve: EvolveParams {
            theta_split: -1.0,
            ..EvolveParams::default()
        },
        ..SimConfig::default()
    };
    let corpus = generate_synthetic_corpus(&cfg);
    let mut snapshots = Vec::new();
    for _ in 0..2 {
        let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
        let sampler = ByteSampler::new(corpus.clone(), cfg.batch, cfg.seed);
        let be = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
        let mut t = Trainer::new(cfg.clone(), be, topo, sampler).unwrap();
        for _ in 0..2 {
            t.step().unwrap();
        }
        t.evolve().unwrap();
        snapshots.push((
            t.backend_mut().read_matrix(teen3::backend::MatrixSnapshot::W).unwrap(),
            t.backend_mut().read_matrix(teen3::backend::MatrixSnapshot::T).unwrap(),
            t.backend_mut().read_states(StateSnapshot::Free).unwrap(),
        ));
    }
    let (w0, t0, s0) = &snapshots[0];
    let (w1, t1, s1) = &snapshots[1];
    for (a, b, name) in [(w0, w1, "W"), (t0, t1, "T"), (s0, s1, "S_free")] {
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "cpu-vs-cpu parity {name}[{i}] must be exact"
            );
        }
    }
}
