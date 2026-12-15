//! Engine: `Trainer` and `Generator` loops (ARCHITECTURE.md §8).
//!
//! The engine owns the CPU-resident `Topology` (freq, dissonance, cooldown,
//! m_node, base_decay) and drives the backend through the binding trait:
//!
//! * eta_lut[b] = η / sqrt(freq[target_b] + 0.01)
//! * norm_lut[b] = 1 / sqrt(freq[target_b] + 0.05)
//! * freq[c] ← 0.999·f + 0.001 on each target byte
//! * loss = mean_b −log2 P(targets_b | inputs_b) in **bits/byte**, softmax over
//!   the returned FREE anchors with the input anchor excluded
//!   (`mask_input_readout`, documented deviation)
//! * evolve every `M = topology_period` steps: dissonance → mitosis candidates
//!   (top-k hidden with D > θ_split, cooldown == 0, m_node == 1) →
//!   `apply_mitosis` + metadata mutation (child decay mutation, cooldown 500,
//!   D reset) → `synaptogenesis_and_prune` → engine cooldown tick
//!   (`C ← max(0, C − M)`).

use crate::backend::Backend;
use crate::config::SimConfig;
use crate::data::ByteSampler;
use crate::readout::{softmax_weights, Utf8Masker};
use crate::topology::{init_graph, Topology};
use anyhow::Result;
use rand::SeedableRng;

/// Probability floor for the bits/byte loss: structurally excluded targets
/// (self-transitions under `mask_input_readout`) are reported at this sentinel
/// instead of +∞ (−log2 p with p = ε³ ≈ 33.22 bpp; documented in IMPL_NOTES.md).
const LOSS_PROB_FLOOR: f32 = 1e-10;

/// Statistics of one trainer step.
#[derive(Clone, Copy, Debug)]
pub struct StepStats {
    /// Cross-entropy of the batch in bits/byte (mean over streams).
    pub loss_bpb: f32,
}

/// Cumulative counters of the trainer.
#[derive(Clone, Copy, Debug, Default)]
pub struct TrainerStats {
    pub steps: usize,
    pub evolve_calls: usize,
    pub mitoses: usize,
    pub bridges: usize,
    pub pruned_edges: usize,
    pub killed_nodes: usize,
    pub resets_issued: usize,
    /// review M7: mitoses whose parent candidates were dropped because the
    /// free-slot list (engine slots with `m_node == 0`) ran out — previously
    /// this truncation was silent. Diagnostic for growth pressure: a
    /// persistently rising counter means the growth budget is starved of
    /// slots (kill/re-kills should be rare after review F5).
    pub mitoses_dropped: usize,
}

/// The training loop.
pub struct Trainer<B: Backend> {
    cfg: SimConfig,
    backend: B,
    topo: Topology,
    sampler: ByteSampler,
    pub stats: TrainerStats,
    /// Per-step loss trace (bits/byte), for tests/parity.
    pub loss_trace: Vec<f32>,
}

impl<B: Backend> Trainer<B> {
    /// Builds the backend (§4 init runs inside) and consumes `topo`/`sampler`
    /// from the caller.
    pub fn new(cfg: SimConfig, backend: B, topo: Topology, sampler: ByteSampler) -> Result<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            backend,
            topo,
            sampler,
            stats: TrainerStats::default(),
            loss_trace: Vec::new(),
        })
    }

    /// Deterministic one-shot constructor: init_graph-derived topology +
    /// corpus-resolved sampler.
    ///
    /// review M8: no own `validate()` call — `init_graph` (its first
    /// statement) validates the very same config before any RNG work, and
    /// `Trainer::new` below re-validates; the duplicated call added nothing
    /// (validation is side-effect-free) and is the only one removed here.
    /// `Trainer::new` keeps its own check: it is public and the validation
    /// entry point for callers that build `topo`/`backend` themselves.
    pub fn from_config(cfg: SimConfig, corpus: Vec<u8>) -> Result<Self> {
        let (topo, _) = init_graph(cfg.seed, &cfg)?;
        let sampler = ByteSampler::new(corpus, cfg.batch, cfg.seed);
        let backend = B::build(&cfg, &topo, cfg.seed)?;
        Trainer::new(cfg, backend, topo, sampler)
    }

    pub fn config(&self) -> &SimConfig {
        &self.cfg
    }

    pub fn topology(&self) -> &Topology {
        &self.topo
    }

    /// Mutable topology access — used by tests to fabricate dissonance/cooldown
    /// scenarios (evolution micro-tests). Not part of the trainer's normal API.
    #[doc(hidden)]
    pub fn topology_mut_for_test(&mut self) -> &mut Topology {
        &mut self.topo
    }

    pub fn sampler(&self) -> &ByteSampler {
        &self.sampler
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Frequency-normalized LUTs for the current batch (§8).
    fn compute_luts(&self, targets: &[u8]) -> (Vec<f32>, Vec<f32>) {
        let eta_lut = targets
            .iter()
            .map(|&t| self.cfg.eta / (self.topo.freq[t as usize] + 0.01).sqrt())
            .collect();
        let norm_lut = targets
            .iter()
            .map(|&t| 1.0 / (self.topo.freq[t as usize] + 0.05).sqrt())
            .collect();
        (eta_lut, norm_lut)
    }

    /// Loss in bits/byte from FREE anchors: softmax over masked logits
    /// (temperature + input-anchor exclusion), then −log2 P(target).
    /// Probabilities are clamped into [`LOSS_PROB_FLOOR`, 1]: with
    /// `mask_input_readout` a self-transition (target == input) is structurally
    /// excluded and would have p == 0 exactly (cross-entropy +∞); it is
    /// reported at the floor instead (≈33.22 bpp sentinel, see IMPL_NOTES.md).
    pub fn loss_bpb(&self, anchors: &[[f32; 256]], targets: &[u8], inputs: &[u8]) -> f32 {
        let mut logits: Vec<f32> = Vec::with_capacity(256);
        let b = anchors.len();
        let mut acc = 0.0f32;
        for bb in 0..b {
            logits.clear();
            logits.extend_from_slice(&anchors[bb]);
            if self.cfg.mask_input_readout {
                logits[inputs[bb] as usize] = f32::NEG_INFINITY;
            }
            let t = self.cfg.temperature;
            let weights = softmax_weights(&logits, t);
            let total: f32 = weights.iter().sum();
            let target = targets[bb] as usize;
            let p_t = if total > 0.0 && total.is_finite() {
                (weights[target] / total).clamp(LOSS_PROB_FLOOR, 1.0)
            } else {
                LOSS_PROB_FLOOR
            };
            acc -= p_t.log2();
        }
        acc / b as f32
    }

    /// One training step: sample batch → LUTs → train_step → loss + freq
    /// update → cursor advance.
    pub fn step(&mut self) -> Result<StepStats> {
        let b = self.cfg.batch;
        let inputs = self.sampler.inputs();
        let targets = self.sampler.targets();
        let prev_inputs = self.sampler.prev_inputs();
        let (eta_lut, norm_lut) = self.compute_luts(&targets);

        let reset = if self.stats.steps % self.cfg.reset_every == 0 && self.stats.steps > 0 {
            self.sampler.reset_flags(self.stats.steps, &self.cfg)
        } else {
            vec![false; b]
        };
        let n_reset = reset.iter().filter(|&&r| r).count();
        self.stats.resets_issued += n_reset;

        let anchors = self.backend.train_step(
            &prev_inputs,
            &inputs,
            &targets,
            &eta_lut,
            &norm_lut,
            &reset,
        )?;

        let loss = self.loss_bpb(&anchors, &targets, &inputs);
        self.loss_trace.push(loss);

        // freq[c] ← 0.999·f + 0.001 on each target byte (v2.1 §3 Schritt 4).
        for bb in 0..b {
            let c = targets[bb] as usize;
            self.topo.freq[c] = 0.999 * self.topo.freq[c] + 0.001;
        }

        self.sampler.advance(1);
        self.stats.steps += 1;
        Ok(StepStats { loss_bpb: loss })
    }

    /// Topological evolution (every M steps). Returns the number of mitoses.
    pub fn evolve(&mut self) -> Result<usize> {
        let p = self.cfg.evolve.clone();

        // Refresh engine-side dissonance from the backend.
        let d = self.backend.read_dissonance()?;
        self.topo.dissonance.copy_from_slice(&d);

        // ---- mitosis candidate selection (top-k among eligible hiddens) ----
        let mut candidates: Vec<usize> = (256..self.cfg.n_max)
            .filter(|&i| {
                self.topo.m_node[i] == 1.0 && self.topo.cooldown[i] == 0 && self.topo.dissonance[i] > p.theta_split
            })
            .collect();
        candidates.sort_by(|&a, &b| {
            self.topo.dissonance[b]
                .partial_cmp(&self.topo.dissonance[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        candidates.truncate(p.k_split);

        let mut pairs: Vec<(u32, u32)> = Vec::new();
        if !candidates.is_empty() {
            // Children = first free slots (m_node == 0), ≥ 256 (anchors never die).
            let free: Vec<usize> = (256..self.cfg.n_max)
                .filter(|&i| self.topo.m_node[i] == 0.0)
                .collect();
            let mut fit = free.iter();
            for &parent in &candidates {
                // review M7: free-slot exhaustion is no longer silent —
                // remaining candidates are counted in `mitoses_dropped`.
                let Some(&child) = fit.next() else {
                    self.stats.mitoses_dropped += candidates.len() - pairs.len();
                    break;
                };
                pairs.push((parent as u32, child as u32));
                // Metadata mutation (v2.1 §4.1):
                // deterministic N(0, σ) via splitmix64 (Phase B parity).
                let h = crate::backend::cpu::splitmix64(0x7711_0000_0000_0000u64 | ((parent as u64) << 12));
                let uniform01 = ((h >> 11) as f64) * 2f64.powi(-53);
                // Box–Muller on two uniforms from two different salts.
                let h2 = crate::backend::cpu::splitmix64(0x7722_0000_0000_0000u64 | ((parent as u64) << 12));
                let uniform02 = ((h2 >> 11) as f64) * 2f64.powi(-53);
                let gauss = (-2.0 * uniform01.max(1e-12).ln()).sqrt() * (std::f64::consts::TAU * uniform02).cos();
                let mutated = (self.topo.base_decay[parent] as f64 + gauss * p.mitosis_decay_sigma as f64)
                    .clamp(p.decay_min as f64, p.decay_max as f64) as f32;
                self.topo.base_decay[child] = mutated;
                self.topo.m_node[child] = 1.0;
                self.topo.cooldown[parent] = p.split_cooldown;
                self.topo.cooldown[child] = p.split_cooldown;
                self.topo.dissonance[parent] = 0.0;
                self.topo.dissonance[child] = 0.0;
            }
            self.backend.apply_mitosis(&pairs)?;
            self.backend.sync_topo(&self.topo)?;
            self.stats.mitoses += pairs.len();
        }

        // ---- synaptogenesis + pruning ----
        let report = self.backend.synaptogenesis_and_prune(&p)?;

        // review F5: the prune sweep killed isolated hidden nodes by mutating
        // the backend's OWN m_node mirror (topo_ops::isolated_fixpoint /
        // WGSL k_iso_apply) and zeroed each killed node's dissonance (cpu.rs
        // post-kill reset; GPU k_iso_apply `ia_d[i] = 0.0`). Mirror EXACTLY
        // these two things into the engine topology BEFORE the final
        // sync_topo — the engine's stale m_node == 1.0 previously resurrected
        // zombied slots on every sync (growth-capacity leak + re-kill churn +
        // dropped post-kill resets). Nothing else is mutated backend-side
        // (base_decay / bias / cooldown remain engine-authored) — mirrored
        // here only what isolated_fixpoint + the k_iso_apply kernel write.
        // Backends that report killed counts without ids (GPU today) keep the
        // pre-F5 behavior for their slots until id readback lands there.
        for &i in &report.killed_ids {
            self.topo.m_node[i] = 0.0;
            self.topo.dissonance[i] = 0.0;
        }

        // Engine-side cooldown tick every evolution: C ← max(0, C − M).
        // review F11: saturating u32 conversion — `topology_period` is usize
        // but cooldown counters are u32; the old `as u32` silently TRUNCATED
        // over-u32 values (usize::MAX → u32::MAX), turning the tick into
        // "cooldown ≈ u32::MAX − M" instead of a no-op. validate() now
        // REJECTS topology_period > u32::MAX, so every validated path hits
        // the try_from Ok arm; the saturating arm is a defensive no-panic
        // net that also gives over-range periods the sane reading ("absorb
        // the whole counter") instead of a wrong truncated tick if such a
        // config ever bypasses validate() (e.g. a hand-built Trainer behind
        // a future non-validating constructor). The CLI parity helper's
        // usize::MAX "never auto-evolve" sentinel must be expressed as
        // `u32::MAX as usize` by its owner (main.rs/tests, not this file).
        let period = u32::try_from(self.cfg.topology_period).unwrap_or(u32::MAX);
        for c in self.topo.cooldown.iter_mut() {
            *c = c.saturating_sub(period);
        }

        // Propagate the backend's structural evolution back into the engine
        // mirror: read dissonance again if mitosis happened or nodes were
        // killed this call, and sync the metadata down so the backend's
        // m_node/bias/decay mirror matches post-prune reality, now INCLUDING
        // the mirrored kills above (review F5).
        if pairs.len() + report.killed_nodes > 0 {
            let d2 = self.backend.read_dissonance()?;
            self.topo.dissonance.copy_from_slice(&d2);
            // Re-assert the post-kill D resets AFTER the re-read: the copy
            // above should already carry 0.0 for killed nodes (the backend
            // zeroed them), but re-applying keeps the F5 mirror independent
            // of backend read-order and correct even if a backend defers its
            // resets to the next read.
            for &i in &report.killed_ids {
                self.topo.dissonance[i] = 0.0;
            }
        }
        // sync the engine metadata down (review F5, corrected comment: the
        // backend DID mutate its own tensor masks and its m_node mirror for
        // pruned/killed nodes; the engine consumes the killed ids above and
        // mirrors those deaths, so pushing its topology now propagates a
        // consistent post-evolve state instead of resurrecting zombied slots
        // — metadata authority stays with the engine).
        self.backend.sync_topo(&self.topo)?;

        self.stats.evolve_calls += 1;
        self.stats.bridges += report.bridges;
        self.stats.pruned_edges += report.pruned_edges;
        // Kill accounting stays count-only (review F5): ids are consumed
        // above for the mirror; the count is no longer inflated by re-kills
        // because killed slots now leave the engine's m_node at 0.0 and can
        // never host a revived-but-empty node that the next evolve would
        // kill a second time.
        self.stats.killed_nodes += report.killed_nodes;
        Ok(pairs.len())
    }

    /// Convenience: `steps` training steps, evolving automatically every M.
    pub fn train(&mut self, steps: usize) -> Result<f32> {
        for _ in 0..steps {
            self.step()?;
            if self.stats.steps % self.cfg.topology_period == 0 {
                self.evolve()?;
            }
        }
        Ok(self.loss_trace.last().copied().unwrap_or(f32::NAN))
    }
}

/// The generation loop (B = 1): infer_step → mask → temperature softmax →
/// sample → byte becomes the next input.
pub struct Generator<B: Backend> {
    cfg: SimConfig,
    backend: B,
    masker: Utf8Masker,
    rng: rand_chacha::ChaCha20Rng,
    input: u8,
    out: Vec<u8>,
}

impl<B: Backend> Generator<B> {
    pub fn new(cfg: SimConfig, backend: B, prompt: &[u8]) -> Result<Self> {
        cfg.validate()?;
        anyhow::ensure!(!prompt.is_empty(), "prompt must be non-empty");
        anyhow::ensure!(
            backend.num_streams() == 1,
            "Generator requires a batch-1 backend (got {})",
            backend.num_streams()
        );
        let mut masker = Utf8Masker::new();
        // Replay the prompt through the masker so multi-byte sequences at the
        // prompt tail gate the first generated byte (if the prompt itself is
        // broken UTF-8, the masker resynchronizes; generation continues).
        for &byte in prompt {
            masker.feed(byte);
        }
        let rng = rand_chacha::ChaCha20Rng::seed_from_u64(cfg.seed ^ 0x6E_EE_5EED_5A1_7E5Du64);
        let last = *prompt.last().unwrap();
        Ok(Self {
            cfg,
            backend,
            masker,
            rng,
            input: last,
            out: Vec::new(),
        })
    }

    /// Generates `n` bytes, returning them (valid UTF-8 sequence-wise; every
    /// byte satisfied the current mask when accepted).
    ///
    /// review F4: state is cleared ONCE before the first sample and then
    /// CARRIED across steps (`reset = [false; 1]` thereafter). The old code
    /// passed `reset = [true; 1]` on EVERY call, wiping S/S_old/R each cycle —
    /// the gated memory shift was a no-op, `S_old @ T` contributed nothing and
    /// the refractory history never accumulated, reducing generation to a
    /// per-byte Markov sampler over the trained W/T that was never actually
    /// read. `reset = true` on the very first sample only guarantees a
    /// deterministic (stateless-prompt-free) starting point; every later step
    /// conditions on the full evolved state, so generation now exercises the
    /// same dynamics as training inference.
    pub fn generate(&mut self, n: usize) -> Result<Vec<u8>> {
        for step in 0..n {
            let reset = [step == 0; 1];
            let anchors = {
                let inputs = [self.input];
                let a = self.backend.infer_step(&inputs, &reset)?;
                a[0]
            };
            let byte = self.masker.sample(&anchors, self.input, &self.cfg, &mut self.rng);
            self.out.push(byte);
            self.input = byte;
        }
        Ok(self.out.clone())
    }

    pub fn output(&self) -> &[u8] {
        &self.out
    }

    /// Number of trailing bytes of `output()` that belong to an incomplete
    /// UTF-8 character (the stream stopped mid-character; the lookahead mask
    /// only constrains the *next* byte). Trim before `str::from_utf8`.
    pub fn incomplete_tail_len(&self) -> usize {
        self.masker.incomplete_tail_len()
    }
}

#[cfg(test)]
mod unit {
    use super::*;
    use crate::backend::cpu::CpuBackend;

    fn cfg_tiny() -> SimConfig {
        SimConfig {
            n_max: 320,
            n_init: 64,
            batch: 2,
            k_free: 3,
            k_clamp: 3,
            seed: 42,
            topology_period: 8,
            ..SimConfig::default()
        }
    }

    fn tiny_trainer(corpus: &[u8]) -> Trainer<CpuBackend> {
        let cfg = cfg_tiny();
        let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
        let sampler = ByteSampler::new(corpus.to_vec(), cfg.batch, cfg.seed);
        let backend = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
        Trainer::new(cfg, backend, topo, sampler).unwrap()
    }

    #[test]
    fn luts_follow_the_formulas() {
        let corpus = vec![65u8; 16];
        let t = tiny_trainer(&corpus);
        let targets = vec![3u8, 200u8];
        let (eta, norm) = t.compute_luts(&targets);
        assert!((eta[0] - t.config().eta / (0.001f32 + 0.01).sqrt()).abs() < 1e-6);
        assert!((norm[1] - 1.0 / (0.001f32 + 0.05).sqrt()).abs() < 1e-6);
    }

    #[test]
    fn loss_bpb_known_distribution() {
        let corpus = vec![65u8; 16];
        let t = tiny_trainer(&corpus);
        // Uniform anchors (all zeros), input 0x41 excluded ⇒ 255 non-inf logits:
        let anchors = [[0.0f32; 256], [0.0f32; 256]];
        let loss = t.loss_bpb(&anchors, &[0x42u8, 0x42], &[0x41u8, 0x43]);
        assert!((loss - 255f32.log2()).abs() < 1e-4, "uniform ⇒ log2(255) bpp, got {loss}");
    }

    #[test]
    fn loss_bpb_input_target_collision_floors_at_sentinel() {
        // Documented deviation (IMPL_NOTES.md): with mask_input_readout=true the
        // clamped input anchor is excluded, so a self-transition (target ==
        // input) has exactly zero probability. The loss reports the
        // LOSS_PROB_FLOOR sentinel (−log2(1e-10) ≈ 33.22 bpp) instead of +∞.
        let corpus = vec![65u8; 16];
        let t = tiny_trainer(&corpus);
        let anchors = [[0.0f32; 256], [0.0f32; 256]];
        let loss = t.loss_bpb(&anchors, &[0x41u8; 2], &[0x41u8; 2]);
        assert!(
            (loss - (-1e-10f32.log2())).abs() < 1e-3,
            "self-transition ⇒ sentinel bpp, got {loss}"
        );
    }
}
