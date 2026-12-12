//! CLI (ARCHITECTURE.md §8): `teen3 train` / `teen3 generate` / `teen3 bench` /
//! `teen3 parity`. Thin wrapper over the library; all heavy lifting is in
//! `engine.rs` + the backend trait (`backend::cpu`, `backend::gpu`).

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use teen3::backend::{instantiate, Backend, MatrixSnapshot, StateSnapshot};
use teen3::checkpoint::save_from_trainer;
use teen3::config::SimConfig;
use teen3::data::{load_or_generate, ByteSampler};
use teen3::engine::{Generator, Trainer};
use teen3::topology::init_graph;

#[derive(Parser)]
#[command(
    name = "teen3",
    version,
    about = "TEEN-UTF8 — topological energy-equilibrium network (byte-level UTF-8 language model)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Train the network on a (byte) corpus and report bits/byte.
    Train {
        /// Resume the run from a CPU-written checkpoint (`TEENCPT1`) instead
        /// of re-initializing.
        #[arg(long, conflicts_with = "corpus")]
        load: Option<PathBuf>,
        /// How many CONTINUATION steps to run after a `--load` resume (the
        /// step counter of the saved run is preserved; scheduling such as
        /// evolve/reset timers continues from it).
        #[arg(long, requires = "load", default_value_t = 0)]
        continue_steps: usize,
        /// Corpus file; omitted ⇒ deterministic synthetic demo corpus.
        #[arg(long)]
        corpus: Option<PathBuf>,
        /// Training steps.
        #[arg(long, default_value_t = 256)]
        steps: usize,
        /// Parallel streams B.
        #[arg(long, default_value_t = 16)]
        batch: usize,
        /// Capacity N (256 anchors + hidden slots).
        #[arg(long, default_value_t = 2048)]
        n_max: usize,
        /// Hidden nodes at init.
        #[arg(long, default_value_t = 64)]
        n_init: usize,
        /// Global seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Backend: cpu | gpu | auto (auto = GPU with CPU fallback).
        #[arg(long, default_value = "cpu")]
        backend: String,
        /// Report loss every K steps.
        #[arg(long, default_value_t = 32)]
        log_every: usize,
        /// Learning rate η.
        #[arg(long, default_value_t = 0.015)]
        eta: f32,
        /// Write a resumable checkpoint after the final step (`train
        /// --backend cpu` only; `gpu`/`auto` write snapshot-format files
        /// without the full-state extras, which cannot be resumed).
        #[arg(long)]
        save: Option<PathBuf>,
        /// Additionally checkpoint every K steps (0 = off; same rules as
        /// `--save`; only meaningful together with `--steps > K`).
        #[arg(long, default_value_t = 0)]
        save_every: usize,
    },
    /// Free-run generation from a prompt (text, file, or hex).
    Generate {
        /// Number of bytes to sample.
        #[arg(long, default_value_t = 128)]
        bytes: usize,
        /// UTF-8 text prompt; encoded to bytes as-is (a Rust `str` is UTF-8,
        /// so `as_bytes()` is byte-exact).
        #[arg(long, conflicts_with_all = ["prompt_file", "prompt_hex"])]
        prompt: Option<String>,
        /// File whose raw bytes are the prompt (binary-safe byte-exact
        /// prefix; may contain lone continuation/lead bytes or invalid
        /// UTF-8, which is legal for this engine).
        #[arg(long, conflicts_with_all = ["prompt", "prompt_hex"])]
        prompt_file: Option<PathBuf>,
        /// Prompt bytes as hex (e.g. "48 61 6c 6c 6f").
        #[arg(long)]
        prompt_hex: Option<String>,
        /// Sampling temperature.
        #[arg(long, default_value_t = 1.0)]
        temperature: f32,
        /// Global seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Backend: cpu | gpu | auto (auto = GPU with CPU fallback).
        #[arg(long, default_value = "cpu")]
        backend: String,
    },
    /// Quick benchmark over synthetic data (graceful no-adapter error on gpu).
    Bench {
        /// Steps to time.
        #[arg(long, default_value_t = 64)]
        steps: usize,
        /// Parallel streams B.
        #[arg(long, default_value_t = 16)]
        batch: usize,
        /// Capacity N.
        #[arg(long, default_value_t = 2048)]
        n_max: usize,
        /// Backend: cpu | gpu | auto | both (both = CPU + GPU comparison).
        #[arg(long, default_value = "cpu")]
        backend: String,
        /// Global seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /** Also run a larger configuration if resources allow (n_max×2). */
        #[arg(long, default_value_t = false)]
        large: bool,
    },
    /// CPU↔GPU parity sweep: identical deterministic run on both backends,
    /// compares W / T / S_free (per-element: abs ≤ 2e-3 OR rel ≤ 2e-3 for
    /// |expected| > 1e-4). Exits NONZERO on mismatch; a missing GPU adapter
    /// aborts with the `--backend cpu` hint. NOTE: longer horizons drift
    /// chaotically (nudge knife-edge; IMPL_NOTES Phase B) — keep --steps
    /// small, the default horizon measures ~4e-4.
    Parity {
        /// Training/evolve steps on each side.
        #[arg(long, default_value_t = 2)]
        steps: usize,
        /// Capacity N (kept small for cheap N×N readbacks).
        #[arg(long, default_value_t = 320)]
        n_max: usize,
        /// Hidden nodes at init.
        #[arg(long, default_value_t = 64)]
        n_init: usize,
        /// Batch B.
        #[arg(long, default_value_t = 2)]
        batch: usize,
        /// Global seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Force an evolve (mitosis + synaptogenesis/prune) after the train
        /// steps, with θ_split = −1 so every live hidden is a split candidate
        /// (the structural GPU paths are then always exercised).
        #[arg(long, default_value_t = true)]
        evolve: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Train {
            load,
            continue_steps,
            corpus,
            steps,
            batch,
            n_max,
            n_init,
            seed,
            backend,
            log_every,
            eta,
            save,
            save_every,
        } => {
            let cfg = SimConfig {
                batch,
                n_max,
                n_init,
                seed,
                eta,
                ..SimConfig::default()
            };
            cfg.validate().context("invalid config")?;
            anyhow::ensure!(
                save_every == 0 || save.is_some(),
                "--save-every K requires --save <path>"
            );
            anyhow::ensure!(
                continue_steps == 0 || load.is_some(),
                "--continue-steps requires --load"
            );
            if (save.is_some() || save_every > 0) && backend != "cpu" {
                eprintln!(
                    "teen3: warning: --save on backend '{backend}' writes a SNAPSHOT-ONLY \
                     checkpoint (§7 reads; no full-state extras) that cannot be resumed \
                     — pass --backend cpu for a resumable file"
                );
            }

            // Fresh and resumed runs share the identical step loop below; only
            // corpus/topology/backend initialization differs.
            let (trainer, steps_remaining): (
                std::result::Result<Trainer<Box<dyn Backend>>, anyhow::Error>,
                usize,
            ) = if let Some(path) = &load {
                let cp = teen3::checkpoint::load(path)
                    .with_context(|| format!("loading checkpoint {}", path.display()))?;
                let t = teen3::checkpoint::resume_cpu_trainer(cfg, cp)
                    .with_context(|| format!("resuming from checkpoint {}", path.display()))?;
                (Ok(t), continue_steps)
            } else {
                let bytes = load_or_generate(corpus.as_deref(), &cfg)?;
                println!(
                    "teen3: {} corpus bytes, backend={}, n_max={}, batch={}, seed={}",
                    bytes.len(),
                    backend,
                    cfg.n_max,
                    cfg.batch,
                    cfg.seed
                );
                let (topo, _) = init_graph(cfg.seed, &cfg)?;
                let sampler = ByteSampler::new(bytes, cfg.batch, cfg.seed);
                let be = instantiate(&cfg, &topo, cfg.seed, &backend)?;
                (Trainer::new(cfg, be, topo, sampler), steps)
            };
            let mut trainer = trainer?;
            if load.is_some() {
                println!(
                    "teen3: resumed at step {} ({} loss entries), running {} more step(s)",
                    trainer.stats.steps,
                    trainer.loss_trace.len(),
                    steps_remaining
                );
            }
            for i in 0..steps_remaining {
                let step = trainer.stats.steps + i + 1; // 1-based global step no.
                let stats = trainer.step()?;
                if log_every == 0 || step % log_every == 0 || i == 0 {
                    println!("step {:>6}  loss {:8.4} bpp", step, stats.loss_bpb);
                }
                if step % trainer.config().topology_period == 0 {
                    let m = trainer.evolve()?;
                    if m > 0 {
                        println!("evolve: {} mitosis pairs", m);
                    }
                }
                if save_every > 0 && trainer.stats.steps % save_every == 0 {
                    if let Some(path) = &save {
                        let (bytes, _) = save_from_trainer(path, &mut trainer)?;
                        println!("checkpoint: {} bytes -> {}", bytes, path.display());
                    }
                }
            }
            if let Some(path) = &save {
                let (bytes, resumable) = save_from_trainer(path, &mut trainer)?;
                println!(
                    "checkpoint: {} bytes -> {} ({})",
                    bytes,
                    path.display(),
                    if resumable { "full-state" } else { "snapshot-only" }
                );
            }
            let last = trainer.loss_trace.last().copied().unwrap_or(f32::NAN);
            let s = &trainer.stats;
            println!(
                "done: final loss {:.4} bpp | steps={} evolves={} mitoses={} bridges={} pruned={} killed={}",
                last, s.steps, s.evolve_calls, s.mitoses, s.bridges, s.pruned_edges, s.killed_nodes
            );
        }
        Cmd::Generate {
            bytes,
            prompt,
            prompt_file,
            prompt_hex,
            temperature,
            seed,
            backend,
        } => {
            let cfg = SimConfig {
                batch: 1,
                seed,
                temperature,
                ..SimConfig::default()
            };
            cfg.validate()?;
            let prompt = parse_prompt(prompt, prompt_file, prompt_hex)?;
            let (topo, _) = init_graph(cfg.seed, &cfg)?;
            let be = instantiate(&cfg, &topo, cfg.seed, &backend)?;
            let mut gen = Generator::new(cfg, be, &prompt)?;
            let out = gen.generate(bytes)?;
            print!("{}", String::from_utf8_lossy(&out));
            println!();
        }
        Cmd::Bench {
            steps,
            batch,
            n_max,
            backend,
            seed,
            large,
        } => {
            let mut targets: Vec<String> = Vec::new();
            match backend.as_str() {
                "both" => {
                    targets.push("cpu".to_string());
                    targets.push("gpu".to_string());
                }
                other => targets.push(other.to_string()),
            }
            for be_name in &targets {
                let cfg = SimConfig {
                    batch,
                    n_max,
                    seed,
                    ..SimConfig::default()
                };
                cfg.validate()?;
                let bytes = load_or_generate(None, &cfg)?;
                let (topo, _) = init_graph(cfg.seed, &cfg)?;
                let sampler = ByteSampler::new(bytes, cfg.batch, cfg.seed);
                let be = match instantiate(&cfg, &topo, cfg.seed, be_name) {
                    Ok(be) => be,
                    Err(e) => {
                        // graceful no-adapter path (e.g. bench --backend gpu)
                        let msg = format!("{e:#}");
                        if msg.contains("no WebGPU adapter") {
                            eprintln!("bench: backend '{be_name}' unavailable: {msg}");
                            continue;
                        }
                        return Err(e.context(format!("bench backend '{be_name}'")));
                    }
                };
                let mut trainer = Trainer::new(cfg, be, topo, sampler)?;
                let t0 = std::time::Instant::now();
                for _ in 0..steps {
                    trainer.step()?;
                    if trainer.stats.steps % trainer.config().topology_period == 0 {
                        trainer.evolve()?;
                    }
                }
                let d = t0.elapsed().as_secs_f64();
                let steps_per_sec = steps as f64 / d.max(1e-9);
                println!(
                    "bench: backend={be_name} n_max={n_max} batch={batch} {steps} steps \
                     in {d:.3}s = {steps_per_sec:.2} steps/s ({:.2} ms/step), final loss {:.3} bpp",
                    d * 1000.0 / steps.max(1) as f64,
                    trainer.loss_trace.last().copied().unwrap_or(f32::NAN),
                );
                if large && be_name == "gpu" {
                    // Optional larger config (only when explicitly requested;
                    // keeps the default bench cheap on constrained machines).
                    let cfg = SimConfig {
                        n_max: n_max * 2,
                        batch,
                        seed,
                        ..SimConfig::default()
                    };
                    let bytes = load_or_generate(None, &cfg)?;
                    let (topo, _) = init_graph(cfg.seed, &cfg)?;
                    let sampler = ByteSampler::new(bytes, cfg.batch, cfg.seed);
                    let be = instantiate(&cfg, &topo, cfg.seed, be_name)
                        .context("large-config bench backend")?;
                    let mut trainer = Trainer::new(cfg, be, topo, sampler)?;
                    let t0 = std::time::Instant::now();
                    for _ in 0..steps {
                        trainer.step()?;
                        if trainer.stats.steps % trainer.config().topology_period == 0 {
                            trainer.evolve()?;
                        }
                    }
                    let d = t0.elapsed().as_secs_f64();
                    println!(
                        "bench: backend={be_name} (large n_max={}) {steps} steps in {d:.3}s = {:.2} steps/s",
                        n_max * 2,
                        steps as f64 / d.max(1e-9),
                    );
                }
            }
        }
        Cmd::Parity {
            steps,
            n_max,
            n_init,
            batch,
            seed,
            evolve,
        } => {
            let exit = parity_run(steps, n_max, n_init, batch, seed, evolve)?;
            // main returns Result — a mismatch must surface as a non-zero
            // exit; encode it as an error (context prints the reason).
            if !exit.passed {
                anyhow::bail!(
                    "PARITY FAILED: max abs diff {:.3e}, max rel diff {:.3e} (tolerance abs 2e-3, rel 2e-3 for |v|>1e-4)",
                    exit.max_abs,
                    exit.max_rel
                );
            }
            println!(
                "parity OK: max abs diff {:.3e}, max rel diff {:.3e} (tolerance abs 2e-3, rel 2e-3 for |v|>1e-4)",
                exit.max_abs,
                exit.max_rel
            );
        }
    }
    Ok(())
}

/// Resolves the `teen3 generate` prompt from at most one source (ARCHITECTURE
/// §8): UTF-8 text (encoded to bytes as-is), a binary-safe file read, or hex
/// (e.g. "48 65 75 74 65" = "Heute", whitespace/commas stripped, even-length).
/// No source given ⇒ the default prompt b"Heute ". The prompt is allowed to
/// end mid-UTF-8-sequence (§6 prompt-lead gating continues it), so no UTF-8
/// validation is performed here.
fn parse_prompt(
    text: Option<String>,
    file: Option<PathBuf>,
    hex: Option<String>,
) -> Result<Vec<u8>> {
    // clap already makes the three flags mutually exclusive; this is the
    // defensive standalone check so the function is safe on its own.
    let n_given = text.is_some() as u8 + file.is_some() as u8 + hex.is_some() as u8;
    anyhow::ensure!(
        n_given <= 1,
        "only one prompt source allowed: --prompt, --prompt-file or --prompt-hex"
    );
    let prompt = match (text, file, hex) {
        (Some(text), _, _) => text.as_bytes().to_vec(),
        (_, Some(path), _) => std::fs::read(&path)
            .with_context(|| format!("reading --prompt-file {}", path.display()))?,
        (_, _, Some(hex)) => {
            // Preserve the exact hex prompt parsing of --prompt-hex: strip
            // whitespace/commas, then parse pairs of hex digits.
            let cleaned: String = hex.chars().filter(|c| !c.is_whitespace() && *c != ',').collect();
            anyhow::ensure!(cleaned.len() % 2 == 0, "prompt_hex must be even-length hex");
            let mut out = Vec::new();
            for i in (0..cleaned.len()).step_by(2) {
                out.push(u8::from_str_radix(&cleaned[i..i + 2], 16)?);
            }
            out
        }
        _ => b"Heute ".to_vec(),
    };
    anyhow::ensure!(!prompt.is_empty(), "prompt must be non-empty");
    Ok(prompt)
}

/// Outcome of the CPU↔GPU comparison.
struct ParityOutcome {
    passed: bool,
    max_abs: f32,
    max_rel: f32,
}

/// Runs the SAME deterministic schedule (train steps → forced evolve) on the
/// CPU and GPU backends with identical configs/seeds, then compares W, T and
/// S_free with the per-element contract verdict (abs ≤ 2e-3 OR rel ≤ 2e-3 for
/// |expected| > 1e-4). Documented caveat: longer horizons drift chaotically
/// (the §5 nudge knife-edge; IMPL_NOTES Phase B) — the default horizon
/// measures ≤ ~4e-4 on this machine's config.
fn parity_run(
    steps: usize,
    n_max: usize,
    n_init: usize,
    batch: usize,
    seed: u64,
    evolve: bool,
) -> Result<ParityOutcome> {
    let cfg = SimConfig {
        n_max,
        n_init,
        batch,
        seed,
        // parity uses K=5/3 to exercise both relax loops at modest dispatch
        // counts, and θ_split=−1 so the forced evolve ALWAYS performs mitosis
        // (deterministic: top-k of D over all live hiddens with cooldown 0).
        k_free: 5,
        k_clamp: 3,
        topology_period: usize::MAX, // no auto-evolves; parity forces its own
        evolve: teen3::config::EvolveParams {
            theta_split: -1.0,
            ..Default::default()
        },
        ..SimConfig::default()
    };
    let corpus = teen3::data::generate_synthetic_corpus(&cfg);
    let mut outcomes = Vec::new();

    for backend_name in ["cpu", "gpu"] {
        let (topo, _) = init_graph(seed, &cfg)?;
        let sampler = ByteSampler::new(corpus.clone(), batch, seed);
        let be = instantiate(&cfg, &topo, seed, backend_name)?;
        let mut trainer = Trainer::new(cfg.clone(), be, topo, sampler)?;
        for _ in 0..steps {
            trainer.step()?;
        }
        if evolve {
            trainer.evolve()?;
        }
        let w = trainer.backend_mut().read_matrix(MatrixSnapshot::W)?;
        let t = trainer.backend_mut().read_matrix(MatrixSnapshot::T)?;
        let sf = trainer.backend_mut().read_states(StateSnapshot::Free)?;
        outcomes.push((w, t, sf));
    }
    let (w_cpu, t_cpu, sf_cpu) = &outcomes[0];
    let (w_gpu, t_gpu, sf_gpu) = &outcomes[1];

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut passed = true;
    for (a, b) in [(w_cpu, w_gpu), (t_cpu, t_gpu), (sf_cpu, sf_gpu)] {
        anyhow::ensure!(a.len() == b.len(), "parity snapshot sizes differ");
        for (&x, &y) in a.iter().zip(b.iter()) {
            let abs = (x - y).abs();
            max_abs = max_abs.max(abs);
            if y.abs() > 1e-4 {
                max_rel = max_rel.max(abs / y.abs());
            }
            // Per-element contract verdict.
            if !(abs <= 2e-3 || (y.abs() > 1e-4 && abs / y.abs() <= 2e-3)) {
                passed = false;
            }
        }
    }
    Ok(ParityOutcome { passed, max_abs, max_rel })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Empty prompt (e.g. an empty --prompt-file) must be rejected with the
    /// documented message.
    #[test]
    fn empty_prompt_rejected() {
        let e = parse_prompt(Some(String::new()), None, None)
            .err()
            .expect("empty text prompt must error");
        assert!(e.to_string().contains("prompt must be non-empty"));
        // Same rule for text given via hex (empty string is even-length!).
        let e = parse_prompt(None, None, Some(String::new()))
            .err()
            .expect("empty hex prompt must error");
        assert!(e.to_string().contains("prompt must be non-empty"));
    }

    /// --prompt text: Rust str bytes are UTF-8, so the encoding is byte-exact
    /// ("äöü" → C3 A4 | C3 B6 | C3 BC).
    #[test]
    fn text_prompt_utf8_bytes() {
        let p = parse_prompt(Some("äöü".to_string()), None, None).expect("valid prompt");
        assert_eq!(p, [0xC3, 0xA4, 0xC3, 0xB6, 0xC3, 0xBC]);
    }

    /// --prompt-hex keeps the original parsing: whitespace/commas stripped,
    /// pairs of hex digits.
    #[test]
    fn hex_prompt_matches_original_parsing() {
        let p = parse_prompt(None, None, Some("48 65 75 74 65".to_string()))
            .expect("valid prompt");
        assert_eq!(p, b"Heute");
        // Odd length is rejected with the original message.
        let e = parse_prompt(None, None, Some("48 65 7".to_string()))
            .err()
            .expect("odd-length hex must error");
        assert!(e.to_string().contains("prompt_hex must be even-length hex"));
        // Commas are accepted separators (unchanged behaviour).
        let p = parse_prompt(None, None, Some("48,65".to_string())).expect("valid prompt");
        assert_eq!(p, b"He");
    }

    /// text and hex modes are equivalent for the same byte string.
    #[test]
    fn text_and_hex_prompts_are_equivalent() {
        let text = parse_prompt(Some("Heute ".to_string()), None, None).expect("valid prompt");
        let hex = parse_prompt(None, None, Some("48 65 75 74 65 20".to_string()))
            .expect("valid prompt");
        assert_eq!(text, hex);
        assert_eq!(text, b"Heute ");
    }

    /// ---8<--- unique-temp-file helper (nanos timestamp + pid) shared by the
    /// file-mode tests below.
    fn unique_temp_path(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock before 1970")
            .as_nanos();
        std::env::temp_dir().join(format!(
            "teen3_prompt_test_{}_{}_{}.tmp",
            tag,
            std::process::id(),
            nanos
        ))
    }

    /// --prompt-file reads raw bytes — binary-safe byte-exact prefix, payload
    /// [0x48, 0x80, 0xC3] is intentionally invalid/mid-character UTF-8 (legal
    /// for the engine, see `Utf8Masker` prompt-lead gating).
    #[test]
    fn file_prompt_reads_raw_bytes() {
        let path = unique_temp_path("roundtrip");
        std::fs::write(&path, [0x48u8, 0x80, 0xC3]).expect("write temp prompt file");
        let p = parse_prompt(None, Some(path.clone()), None).expect("valid prompt");
        assert_eq!(p, [0x48u8, 0x80, 0xC3]);
        std::fs::remove_file(&path).expect("cleanup temp prompt file");
    }

    /// An unreadable --prompt-file yields a clear, path-carrying error.
    #[test]
    fn file_prompt_unreadable_path_is_a_clear_error() {
        let path = PathBuf::from("/nonexistent-dir-teen3/prompt.bin");
        let e = parse_prompt(None, Some(path.clone()), None)
            .err()
            .expect("missing file must error");
        let msg = format!("{e:#}"); // full anyhow chain, contains the context
        assert!(msg.contains("reading --prompt-file"), "missing context: {msg}");
        assert!(msg.contains(path.to_string_lossy().as_ref()), "missing path: {msg}");
    }

    /// Two prompt sources are rejected defensively (clap already conflicts).
    #[test]
    fn two_prompt_sources_rejected() {
        let e = parse_prompt(Some("Heute".to_string()), None, Some("48".to_string()))
            .err()
            .expect("two sources must error");
        assert!(e.to_string().contains("only one prompt source allowed"));
        // And all three together too.
        let e = parse_prompt(
            Some("x".to_string()),
            Some(PathBuf::from("y")),
            Some("48".to_string()),
        )
        .err()
        .expect("three sources must error");
        assert!(e.to_string().contains("only one prompt source allowed"));
    }

    /// No source given ⇒ the unchanged default prompt b"Heute ".
    #[test]
    fn no_source_defaults_to_heute_prompt() {
        let p = parse_prompt(None, None, None).expect("valid prompt");
        assert_eq!(p, b"Heute ");
    }
}
