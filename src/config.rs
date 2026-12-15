//! Configuration structs (ARCHITECTURE.md §2/§8): `SimConfig` + `EvolveParams`.
//!
//! Defaults follow ARCHITECTURE.md §8: n_max=2048, batch=16, seed 42, and the
//! v2.1/v3.0 hyperparameters (η=0.015, β=0.1, λ=0.15, θ_split=4.0, cooldown=500, M=64).

use crate::backend::RefractoryMode;
use anyhow::{bail, Result};

/// Topological-evolution hyperparameters (v2.1 §4 / v3.0 §4).
#[derive(Clone, Debug)]
pub struct EvolveParams {
    /// Split threshold θ_split (v2.1: 4.0).
    pub theta_split: f32,
    /// Max mitoses per evolve call k_split (v3.0: 8).
    pub k_split: usize,
    /// Time-scale mutation noise σ (v2.1: 0.2).
    pub mitosis_decay_sigma: f32,
    /// base_decay clip lower bound (v2.1: 0.1).
    pub decay_min: f32,
    /// base_decay clip upper bound (v2.1: 0.98).
    pub decay_max: f32,
    /// Cooldown assigned to parent+child after a split (v2.1: 500).
    pub split_cooldown: u32,
    /// Synaptogenesis correlation threshold θ_corr (v3.0: 0.5).
    pub theta_corr: f32,
    /// Synaptogenesis activation probability p_syn (v3.0: 0.01).
    pub p_syn: f32,
    /// Edge pruning age threshold (v3.0: 250).
    pub age_max: u32,
    /// "Weak" weight threshold (v3.0: 0.005).
    pub weak_w: f32,
    /// "Weak" time-trace threshold (v3.0: 0.005).
    pub weak_t: f32,
}

impl Default for EvolveParams {
    fn default() -> Self {
        Self {
            theta_split: 4.0,
            k_split: 8,
            mitosis_decay_sigma: 0.2,
            decay_min: 0.1,
            decay_max: 0.98,
            split_cooldown: 500,
            theta_corr: 0.5,
            p_syn: 0.01,
            age_max: 250,
            weak_w: 0.005,
            weak_t: 0.005,
        }
    }
}

/// All model hyperparameters and flags.
#[derive(Clone, Debug)]
pub struct SimConfig {
    /// Capacity N (includes the first A = 256 byte anchors).
    pub n_max: usize,
    /// Hidden nodes alive at init (ids 256..256+n_init; v2.1: 64).
    pub n_init: usize,
    /// Batch B (parallel text streams, v3.0).
    pub batch: usize,
    /// Global seed for init / TBPTT resets / evolution noise / sampling.
    pub seed: u64,
    /// FREE relaxation iterations K_free (v3.0 default 12).
    pub k_free: usize,
    /// Clamped relaxation iterations K_clamp (v3.0 default 6).
    pub k_clamp: usize,
    /// Damping λ.
    pub lambda: f32,
    /// Nudging β.
    pub beta: f32,
    /// Base learning rate η.
    pub eta: f32,
    /// Softmax temperature for readout (loss and generation).
    pub temperature: f32,
    /// Exclude the clamped input anchor from loss/generation readout
    /// (documented deviation, ARCHITECTURE.md §11).
    pub mask_input_readout: bool,
    /// Which byte the refractory charge keys on (default `Current`;
    /// `Previous` is the v2.1-literal mode — documented deviation).
    pub refractory_mode: RefractoryMode,
    /// TBPTT state-reset period (v3.0: 2048).
    pub reset_every: usize,
    /// Fraction of streams reset per reset event (v3.0: ~10%).
    pub reset_fraction: f32,
    /// Topological evolution period M (v3.0: 64).
    pub topology_period: usize,
    /// Init edge probability anchor↔hidden (v2.0/v2.1: 0.10).
    pub init_anchor_edge_p: f32,
    /// Init edge probability hidden↔hidden (documented addition: 0.02).
    pub init_hidden_edge_p: f32,
    /// Init weight σ (v2.0: 0.05).
    pub init_w_sigma: f32,
    /// Initial target-byte frequency (v2.1: 1e-3).
    pub freq_init: f32,
    /// Size of the deterministic synthetic fallback corpus in bytes.
    pub synthetic_corpus_bytes: usize,
    /// Topological-evolution hyperparameters.
    pub evolve: EvolveParams,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            n_max: 2048,
            n_init: 64,
            batch: 16,
            seed: 42,
            k_free: 12,
            k_clamp: 6,
            lambda: 0.15,
            beta: 0.1,
            eta: 0.015,
            temperature: 1.0,
            mask_input_readout: true,
            refractory_mode: RefractoryMode::Current,
            reset_every: 2048,
            reset_fraction: 0.10,
            topology_period: 64,
            init_anchor_edge_p: 0.10,
            init_hidden_edge_p: 0.02,
            init_w_sigma: 0.05,
            freq_init: 1e-3,
            synthetic_corpus_bytes: 8192,
            evolve: EvolveParams::default(),
        }
    }
}

impl SimConfig {
    /// Validates cross-field invariants; called by the engine, backends and CLI.
    ///
    /// review F11 additions: decay clip bounds (the gated memory shift
    /// multiplies live states by α_eff built from `decay_min`/`decay_max`, so
    /// an unbounded decay_max breaks the S ∈ [−1,1] binding invariant),
    /// `freq_init ∈ (0,1]` (else the η/normalization LUTs sqrt a negative
    /// number → NaN poisons the whole run), NaN rejection for the evolution
    /// thresholds (NaN θ_split silently kills evolution: every candidate
    /// filter is false), and a u32-representability bound on
    /// `topology_period` (cooldowns and the evolve tick are u32).
    pub fn validate(&self) -> Result<()> {
        if self.n_init == 0 {
            bail!("n_init must be >= 1");
        }
        if self.n_max < 256 + self.n_init {
            bail!(
                "n_max ({}) must be >= 256 + n_init ({})",
                self.n_max,
                self.n_init
            );
        }
        if self.batch == 0 {
            bail!("batch must be >= 1");
        }
        if self.k_free == 0 || self.k_clamp == 0 {
            bail!("k_free and k_clamp must be >= 1");
        }
        if !(self.temperature > 0.0) {
            bail!("temperature must be > 0");
        }
        if !(self.lambda > 0.0) {
            bail!("lambda must be > 0");
        }
        if !(self.beta > 0.0 && self.beta < 1.0) {
            bail!("beta must be in (0, 1)");
        }
        if !(self.eta > 0.0) {
            bail!("eta must be > 0");
        }
        for (name, p) in [
            ("init_anchor_edge_p", self.init_anchor_edge_p),
            ("init_hidden_edge_p", self.init_hidden_edge_p),
            ("reset_fraction", self.reset_fraction),
            ("p_syn", self.evolve.p_syn),
        ] {
            if !(0.0..=1.0).contains(&p) {
                bail!("{name} must be in [0, 1]");
            }
        }
        if self.reset_every == 0 {
            bail!("reset_every must be >= 1");
        }
        if self.topology_period == 0 {
            bail!("topology_period must be >= 1");
        }
        // review F11: the cooldown tick is u32 math engine-side; a period
        // beyond u32::MAX cannot round-trip a saturation tick sensibly.
        // (usize::MAX configs — e.g. the CLI parity helper's "never
        // auto-evolve" sentinel — must be expressed as u32::MAX instead.)
        if u32::try_from(self.topology_period).is_err() {
            bail!(
                "topology_period ({}) must be <= {} (u32::MAX; cooldown counters are u32)",
                self.topology_period,
                u32::MAX
            );
        }
        // review F11: both clip bounds live in [0, 1] and are ordered. The
        // gated memory shift builds α_eff = α + (1−α)·s²·0.5 from these
        // bounds; decay_max > 1 would multiply states by α_eff > 1 and break
        // the S ∈ [−1, 1] binding invariant. is_finite() is explicit because
        // NaN/∞ comparisons are never true — a bare `< 0.0 || > 1.0` range
        // check would let NaN slip through both arms.
        if !self.evolve.decay_min.is_finite() || self.evolve.decay_min < 0.0 || self.evolve.decay_min > 1.0 {
            bail!("evolve.decay_min must be in [0, 1]");
        }
        if !self.evolve.decay_max.is_finite() || self.evolve.decay_max < 0.0 || self.evolve.decay_max > 1.0 {
            bail!("evolve.decay_max must be in [0, 1]");
        }
        if !(self.evolve.decay_min < self.evolve.decay_max) {
            bail!("evolve.decay_min must be < decay_max");
        }
        // review F11: freq_init seeds the per-byte frequency table that the
        // η/normalization LUTs divide by (freq + 0.01 / + 0.05 under a
        // square root) — freq_init < 0 makes that square root NaN and
        // poisons training. is_finite() is explicit for the same
        // comparison-always-false reason as above (NaN would otherwise slip
        // both range arms and poison the LUTs); 0 is excluded because a
        // frequency can only grow above 0 after a byte's first use, and the
        // spec range is (0, 1].
        if !self.freq_init.is_finite() || self.freq_init <= 0.0 || self.freq_init > 1.0 {
            bail!("freq_init must be in (0, 1]");
        }
        // review F11: NaN thresholds compare false everywhere. θ_split /
        // θ_corr NaN silently stops evolution (no candidate ever passes the
        // filter); weak_w/weak_t NaN silently stops weak-edge aging; σ NaN
        // poisons the mitosis decay mutation into NaN.
        for (name, v) in [
            ("evolve.theta_split", self.evolve.theta_split),
            ("evolve.theta_corr", self.evolve.theta_corr),
            ("evolve.weak_w", self.evolve.weak_w),
            ("evolve.weak_t", self.evolve.weak_t),
        ] {
            if v.is_nan() {
                bail!("{name} must not be NaN");
            }
        }
        // review F11: NaN σ poisons the mitosis decay mutation into NaN
        // (spread of the child's base_decay). Only NaN is rejected — σ = 0.
        // (deterministic no-noise split) stays legal, negative σ is not
        // covered by the review list and is left unvalidated.
        if self.evolve.mitosis_decay_sigma.is_nan() {
            bail!("evolve.mitosis_decay_sigma must not be NaN");
        }
        Ok(())
    }
}
