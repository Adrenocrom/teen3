//! Phase B GPU tests: adapter-less machines SKIP gracefully (never fail);
#![recursion_limit = "512"]
//! with an adapter they verify CPU↔GPU parity, determinism and the §3
//! invariants on GPU-resident tensors.
//!
//! # Parity horizon rationale (documented in IMPL_NOTES.md, Phase B)
//!
//! The §5 cycle contains discontinuous decisions (the §5-step-7 nudge branch
//! `S_free > 0`). The relaxation map itself is contractive
//! (dS⁺/dS = −λ·sech², λ ≤ 0.16), so f32 transcendental noise (GPU vs libm
//! tanh differ by ≤ ~2 ulp, ≈ 1e-9 absolute here) normally stays sub-ulp
//! across iterations. The exception: a state resting within ~2 ulp of exactly
//! 0 flips the nudge branch, injecting a ±(β = 0.1) jump that the Hebbian
//! update amplifies into W by ≈ κ²·0.1·|S| per affected cell, growing roughly
//! 3× per step (positive weight feedback). Measured (seed 42, tiny config):
//!
//! | horizon          | max abs diff (W/T/S_free) |
//! |------------------|---------------------------|
//! | 1 step + evolve  | 3.7e-9 (W), 7.5e-9 (S)    |
//! | 3 steps          | 5.9e-4                    |
//! | 12 steps         | ~2e-2–3e-2 (chaotic)      |
//!
//! The binding tolerance (abs/rel ≤ 2e-3, the contract's "parity after
//! single steps") is verified at short horizons; the 12-step horizon asserts
//! the DOCUMENTED bounded drift instead.
//!
//! (CON = contract; tolerances follow ARCHITECTURE.md §10.)

use teen3::backend::cpu::CpuBackend;
use teen3::backend::gpu::GpuBackend;
use teen3::backend::{Backend, MatrixSnapshot, StateSnapshot};
use teen3::config::SimConfig;
use teen3::data::ByteSampler;
use teen3::engine::Trainer;
use teen3::topology::init_graph;

extern crate teen3;
/// Shared §10 invariant helper (tests/common/mod.rs) — declared via #[path] so
/// the module name matches the other suites (`common`).
#[path = "common/mod.rs"]
mod common;

/// Contract tolerance (abs/rel ≤ 2e-3, §10).
const ABS_TOL: f32 = 2e-3;
const REL_TOL: f32 = 2e-3;
/// Documented chaotic-drift bound for the 12-step horizon (see module docs).
const DRIFT_TOL_12: f32 = 5e-2;

fn parity_cfg() -> SimConfig {
    SimConfig {
        n_max: 320,
        n_init: 64,
        batch: 2,
        k_free: 5,
        k_clamp: 3,
        seed: 42,
        topology_period: usize::MAX, // no auto-evolve; parity forces its own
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

/// Adapter probe: `None` ⇒ skip this test (adapter-less machine/CI).
fn gpu_or_skip() -> Option<GpuBackend> {
    let cfg = parity_cfg();
    let (topo, _) = init_graph(cfg.seed, &cfg).ok()?;
    GpuBackend::build(&cfg, &topo, cfg.seed).ok()
}

fn run_backend<B: Backend>(be: B, steps: usize, evolve_at: Option<usize>) -> Trainer<B> {
    let cfg = parity_cfg();
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let sampler = ByteSampler::new(corpus(), cfg.batch, cfg.seed);
    let mut trainer = Trainer::new(cfg, be, topo, sampler).unwrap();
    for i in 0..steps {
        trainer.step().unwrap();
        if Some(i + 1) == evolve_at {
            trainer.evolve().unwrap();
        }
    }
    trainer
}

fn max_diffs(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len(), "snapshot lengths must match");
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let abs = (x - y).abs();
        max_abs = max_abs.max(abs);
        if y.abs() > 1e-4 {
            max_rel = max_rel.max(abs / y.abs());
        }
    }
    (max_abs, max_rel)
}

/// Per-element tolerance verdict (contract semantics): an element is within
/// tolerance iff `abs ≤ 2e-3` OR (|expected| > 1e-4 AND `rel ≤ 2e-3`) —
/// elements ≤ 1e-4 in magnitude are judged on absolute difference alone.
fn within_contract(a: &[f32], b: &[f32]) -> bool {
    a.iter()
        .zip(b.iter())
        .all(|(&x, &y)| {
            let abs = (x - y).abs();
            abs <= ABS_TOL || (y.abs() > 1e-4 && abs / y.abs() <= REL_TOL)
        })
}

fn report(name: &str, max_abs: f32, max_rel: f32, tol: f32) {
    println!(
        "parity[{name}]: max abs diff {max_abs:.3e}, max rel diff {max_rel:.3e} (tol {tol:.1e})"
    );
}

/// Full-snapshot comparison between two trainers, returning (abs, rel).
fn trainer_diffs<B1: Backend, B2: Backend>(
    a: &mut Trainer<B1>,
    b: &mut Trainer<B2>,
) -> ((f32, f32), (f32, f32), (f32, f32)) {
    let w = (
        a.backend_mut().read_matrix(MatrixSnapshot::W).unwrap(),
        b.backend_mut().read_matrix(MatrixSnapshot::W).unwrap(),
    );
    let t = (
        a.backend_mut().read_matrix(MatrixSnapshot::T).unwrap(),
        b.backend_mut().read_matrix(MatrixSnapshot::T).unwrap(),
    );
    let sf = (
        a.backend_mut().read_states(StateSnapshot::Free).unwrap(),
        b.backend_mut().read_states(StateSnapshot::Free).unwrap(),
    );
    (max_diffs(&w.0, &w.1), max_diffs(&t.0, &t.1), max_diffs(&sf.0, &sf.1))
}

/// THE contract check (§10): single train step + forced evolve, compared at
/// the binding 2e-3 tolerances. M_edge masks must agree EXACTLY (all
/// structural decisions are hash/upload-identical).
#[test]
fn parity_single_step_plus_evolve() {
    let Some(gpu) = gpu_or_skip() else {
        eprintln!("skipping: no WebGPU adapter found — use --backend cpu");
        return;
    };
    let cpu = {
        let cfg = parity_cfg();
        let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
        CpuBackend::build(&cfg, &topo, cfg.seed).unwrap()
    };
    let mut t_cpu = run_backend(cpu, 1, Some(1));
    let mut t_gpu = run_backend(gpu, 1, Some(1));

    // Structural decisions must be IDENTICAL (hash gates + shared splitmix):
    let m_cpu = t_cpu.backend_mut().read_matrix(MatrixSnapshot::MEdge).unwrap();
    let m_gpu = t_gpu.backend_mut().read_matrix(MatrixSnapshot::MEdge).unwrap();
    let diverged = m_cpu
        .iter()
        .zip(m_gpu.iter())
        .filter(|(&a, &b)| (a - b).abs() > 0.5)
        .count();
    assert_eq!(
        diverged, 0,
        "M_edge masks must agree EXACTLY after an evolve (hash-gate contract)"
    );

    let ((wa, wr), (ta, tr), (sa, sr)) = trainer_diffs(&mut t_cpu, &mut t_gpu);
    report("1 step + evolve", wa.max(ta).max(sa), wr.max(tr).max(sr), ABS_TOL);
    // Per-element contract verdict across W, T and S_free:
    let wc = t_cpu.backend_mut().read_matrix(MatrixSnapshot::W).unwrap();
    let wg = t_gpu.backend_mut().read_matrix(MatrixSnapshot::W).unwrap();
    assert!(within_contract(&wc, &wg), "W parity violated ({wa:.3e}/{wr:.3e})");
    let tc = t_cpu.backend_mut().read_matrix(MatrixSnapshot::T).unwrap();
    let tg = t_gpu.backend_mut().read_matrix(MatrixSnapshot::T).unwrap();
    assert!(within_contract(&tc, &tg), "T parity violated ({ta:.3e}/{tr:.3e})");
    let sc = t_cpu.backend_mut().read_states(StateSnapshot::Free).unwrap();
    let sg = t_gpu.backend_mut().read_states(StateSnapshot::Free).unwrap();
    assert!(within_contract(&sc, &sg), "S_free parity violated ({sa:.3e}/{sr:.3e})");
}

#[test]
fn parity_three_steps_within_contract_tolerance() {
    let Some(gpu) = gpu_or_skip() else {
        eprintln!("skipping: no WebGPU adapter found — use --backend cpu");
        return;
    };
    let cpu = {
        let cfg = parity_cfg();
        let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
        CpuBackend::build(&cfg, &topo, cfg.seed).unwrap()
    };
    let mut t_cpu = run_backend(cpu, 3, None);
    let mut t_gpu = run_backend(gpu, 3, None);
    let ((wa, wr), (ta, tr), (sa, sr)) = trainer_diffs(&mut t_cpu, &mut t_gpu);
    report("3 steps", wa.max(ta).max(sa), wr.max(tr).max(sr), ABS_TOL);
    // Per-element verdict (abs ≤ 2e-3 OR rel ≤ 2e-3 for |v| > 1e-4):
    let wc = t_cpu.backend_mut().read_matrix(MatrixSnapshot::W).unwrap();
    let wg = t_gpu.backend_mut().read_matrix(MatrixSnapshot::W).unwrap();
    assert!(within_contract(&wc, &wg), "W 3-step parity violated ({wa:.3e}/{wr:.3e})");
    let tc = t_cpu.backend_mut().read_matrix(MatrixSnapshot::T).unwrap();
    let tg = t_gpu.backend_mut().read_matrix(MatrixSnapshot::T).unwrap();
    assert!(within_contract(&tc, &tg), "T 3-step parity violated ({ta:.3e}/{tr:.3e})");
}

/// Multi-step behaviour: NOT contract-gated (documented chaotic drift — see
/// module docs); asserts the drift stays bounded and the GPU determinism
/// (same-seed bit-identity) still holds.
#[test]
fn gpu_drift_after_12_steps_is_bounded_and_deterministic() {
    let Some(gpu) = gpu_or_skip() else {
        eprintln!("skipping: no WebGPU adapter found — use --backend cpu");
        return;
    };
    let cpu = {
        let cfg = parity_cfg();
        let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
        CpuBackend::build(&cfg, &topo, cfg.seed).unwrap()
    };
    let mut t_cpu = run_backend(cpu, 12, None);
    let mut t_gpu = run_backend(gpu, 12, None);
    let ((wa, wr), (ta, _tr), (sa, _sr)) = trainer_diffs(&mut t_cpu, &mut t_gpu);
    let drift = wa.max(ta).max(sa);
    report("12 steps (documented drift)", drift, wr, DRIFT_TOL_12);
    assert!(
        drift <= DRIFT_TOL_12,
        "drift beyond the documented bound: {drift:.3e} > {DRIFT_TOL_12:.1e}"
    );
    // Determinism within the GPU backend (bit-identical same-seed rerun):
    let mut t_gpu2 = run_backend(gpu_or_skip().unwrap(), 12, None);
    let sa = t_gpu.backend_mut().read_states(StateSnapshot::Free).unwrap();
    let sb = t_gpu2.backend_mut().read_states(StateSnapshot::Free).unwrap();
    for (i, (&x, &y)) in sa.iter().zip(sb.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "GPU same-seed rerun must be bit-identical (idx {i})"
        );
    }
}

#[test]
fn gpu_invariants_hold_after_steps_and_evolve() {
    let Some(gpu) = gpu_or_skip() else {
        eprintln!("skipping: no WebGPU adapter found — use --backend cpu");
        return;
    };
    let cfg = parity_cfg();
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let sampler = ByteSampler::new(corpus(), cfg.batch, cfg.seed);
    let mut trainer = Trainer::new(cfg, gpu, topo, sampler).unwrap();
    for i in 0..10 {
        trainer.step().unwrap();
        if i == 6 {
            trainer.evolve().unwrap();
        }
    }
    let topo_now = trainer.topology().clone();
    common::check_invariants(trainer.backend_mut(), &topo_now)
        .expect("§3 invariants must hold on GPU tensors");
}

#[test]
fn gpu_generate_is_utf8_valid() {
    // Generator smoke through the GPU backend (batch 1 config override).
    let Some(be) = (|| {
        let mut cfg = parity_cfg();
        cfg.batch = 1;
        let (topo, _) = init_graph(cfg.seed, &cfg).ok()?;
        GpuBackend::build(&cfg, &topo, cfg.seed).ok()
    })() else {
        eprintln!("skipping: no WebGPU adapter found — use --backend cpu");
        return;
    };
    let cfg = {
        let mut c = parity_cfg();
        c.batch = 1;
        c
    };
    let mut gen = teen3::engine::Generator::new(cfg, be, b"Hallo").unwrap();
    let out = gen.generate(32).unwrap();
    assert_eq!(out.len(), 32);
    // Valid UTF-8 up to the possibly-incomplete tail:
    let tail = gen.incomplete_tail_len();
    let check = &out[..out.len() - tail];
    std::str::from_utf8(check).expect("GPU generation must produce valid UTF-8 (tail-trimmed)");
}

/// CLI-parity equivalence: replicates `teen3 parity --steps 2` exactly (the
/// CLI's deterministic config incl. θ_split = −1 so the forced evolve always
/// splits) and applies the same per-element verdict.
#[test]
fn parity_cli_config_two_steps_plus_forced_evolve() {
    let cfg = SimConfig {
        n_max: 320,
        n_init: 64,
        batch: 2,
        seed: 42,
        k_free: 5,
        k_clamp: 3,
        // parity's "never auto-evolve" sentinel must stay u32-representable
        // (the review's F11 validate() contract rejects topology_period >
        // u32::MAX; the CLI parity command itself uses `u32::MAX as usize`).
        topology_period: u32::MAX as usize,
        evolve: teen3::config::EvolveParams {
            theta_split: -1.0,
            ..Default::default()
        },
        ..SimConfig::default()
    };
    let corpus = teen3::data::generate_synthetic_corpus(&cfg);
    let mut snapshots = Vec::new();
    for name in ["cpu", "gpu"] {
        let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
        let sampler = ByteSampler::new(corpus.clone(), cfg.batch, cfg.seed);
        let be: Box<dyn Backend> = match name {
            "cpu" => Box::new(
                CpuBackend::build(&cfg, &topo, cfg.seed)
                    .expect("cpu backend must always build"),
            ),
            _ => match GpuBackend::build(&cfg, &topo, cfg.seed) {
                Ok(b) => Box::new(b),
                // adapter-less host: nothing to compare — skip quietly
                Err(_) => {
                    eprintln!("skipping: no WebGPU adapter found — use --backend cpu");
                    return;
                }
            },
        };
        let mut trainer = Trainer::new(cfg.clone(), be, topo, sampler).unwrap();
        for _ in 0..2 {
            trainer.step().unwrap();
        }
        // Forced evolve in the CLI-parity config: mitosis (θ_split = −1) +
        // synaptogenesis + pruning always execute on the GPU kernels.
        trainer.evolve().unwrap();
        snapshots.push((
            trainer.backend_mut().read_matrix(MatrixSnapshot::W).unwrap(),
            trainer.backend_mut().read_matrix(MatrixSnapshot::T).unwrap(),
            trainer.backend_mut().read_states(StateSnapshot::Free).unwrap(),
        ));
    }
    let (w0, t0, s0) = &snapshots[0];
    let (w1, t1, s1) = &snapshots[1];
    for (a, b, name) in [(w0, w1, "W"), (t0, t1, "T"), (s0, s1, "S_free")] {
        let (abs, rel) = max_diffs(a, b);
        println!("cli-parity[{name}]: abs {abs:.3e} rel {rel:.3e}");
        assert!(
            within_contract(a, b),
            "CLI parity {name} violated (abs {abs:.3e}, rel {rel:.3e})"
        );
    }
}
