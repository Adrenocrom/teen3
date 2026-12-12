//! Topology (CPU-resident node metadata) + the shared deterministic graph init
//! builder (ARCHITECTURE.md §4). `init_graph` is used by BOTH backends so init
//! is bit-identical between CPU and (later) GPU.

use crate::config::SimConfig;
use anyhow::Result;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

/// CPU-resident node metadata. Engine-owned; pushed to the backend via
/// `Backend::sync_topo`.
#[derive(Clone, Debug, PartialEq)]
pub struct Topology {
    /// Node kill/alive mask m_node ∈ {0,1} (f32), length N. Anchors are
    /// permanently alive; v3.0 virtual growth wakes slots via this mask.
    pub m_node: Vec<f32>,
    /// Resting potentials (always 0.0 — spec has no bias learning rule).
    pub bias: Vec<f32>,
    /// Base memory decay α_i ∈ [0.1, 0.98] (hidden only; anchors unused).
    pub base_decay: Vec<f32>,
    /// Accumulated normalized dissonance per node.
    pub dissonance: Vec<f32>,
    /// Mitosis cooldown counter per node.
    pub cooldown: Vec<u32>,
    /// Target-byte running frequency (v2.1: f ← 0.999·f + 0.001), init 1e-3.
    pub freq: [f32; 256],
}

/// Initial dense tensors produced by §4 `init_graph`; uploaded by the backend
/// constructor. Row-major flat arrays of shape N×N, index `[i*N + j]`.
#[derive(Clone, Debug)]
pub struct GraphInit {
    pub w: Vec<f32>,
    pub t: Vec<f32>,
    pub m_edge: Vec<f32>,
    pub age: Vec<f32>,
}

impl GraphInit {
    fn zeros(n: usize) -> Self {
        Self {
            w: vec![0.0; n * n],
            t: vec![0.0; n * n],
            m_edge: vec![0.0; n * n],
            age: vec![0.0; n * n],
        }
    }

    #[inline]
    fn set_edge(&mut self, n: usize, i: usize, j: usize, wv: f32) {
        debug_assert!(i != j);
        self.w[i * n + j] = wv;
        self.w[j * n + i] = wv;
        self.m_edge[i * n + j] = 1.0;
        self.m_edge[j * n + i] = 1.0;
    }
}

/// Shared graph init (ARCHITECTURE.md §4), deterministic in `seed`:
/// - nodes 0..255 = byte anchors (m_node = 1, bias 0);
/// - hidden 256..256+n_init alive with base_decay log-spaced in [0.1, 0.9] (v2.0 §3);
/// - anchor↔hidden edges with prob `init_anchor_edge_p` (0.10), w ~ N(0, 0.05²);
/// - hidden↔hidden edges with prob `init_hidden_edge_p` (0.02, documented addition);
/// - everything else (T, age, S, S_old, S_free, S_clamped, R, D, cooldown) starts at 0.
pub fn init_graph(seed: u64, cfg: &SimConfig) -> Result<(Topology, GraphInit)> {
    cfg.validate()?;
    let n = cfg.n_max;
    let mut topo = Topology {
        m_node: vec![0.0; n],
        bias: vec![0.0; n],
        base_decay: vec![0.0; n],
        dissonance: vec![0.0; n],
        cooldown: vec![0; n],
        freq: [cfg.freq_init; 256],
    };
    for m in topo.m_node.iter_mut().take(256) {
        *m = 1.0;
    }
    // Log-spaced decays in [0.1, 0.9] (v2.0 §3.2) — pure arithmetic, no RNG.
    let lo = 0.1f64.ln();
    let span = 0.9f64.ln() - lo;
    let denom = (cfg.n_init - 1).max(1) as f64;
    for k in 0..cfg.n_init {
        let x = k as f64 / denom;
        topo.base_decay[256 + k] = (lo + x * span).exp() as f32;
        topo.m_node[256 + k] = 1.0;
    }

    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let mut g = GraphInit::zeros(n);
    let sigma_f = cfg.init_w_sigma as f64;

    // Standard-normal draws without the `rand_distr` dependency: Box–Muller
    // (deterministic, bit-stable). `spare` caches the second value of the pair.
    struct NormalDraw {
        spare: Option<f64>,
    }
    impl NormalDraw {
        fn draw(&mut self, rng: &mut ChaCha20Rng) -> f64 {
            if let Some(s) = self.spare.take() {
                return s;
            }
            let u1: f64 = rng.gen::<f64>().max(f64::MIN_POSITIVE);
            let u2: f64 = rng.gen::<f64>();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = std::f64::consts::TAU * u2;
            self.spare = Some(r * theta.sin());
            r * theta.cos()
        }
    }
    let mut normal = NormalDraw { spare: None };

    // anchor↔hidden (v2.0 §3): for a in 0..256, h in 256..256+n_init, p = init_anchor_edge_p.
    for aidx in 0..256usize {
        for k in 0..cfg.n_init {
            if rng.gen::<f32>() < cfg.init_anchor_edge_p {
                let wv = (sigma_f * normal.draw(&mut rng)) as f32;
                g.set_edge(n, aidx, 256 + k, wv);
            }
        }
    }
    // hidden↔hidden (documented 0.02 density addition, ARCHITECTURE.md §11).
    for i in 0..cfg.n_init {
        for j in (i + 1)..cfg.n_init {
            if rng.gen::<f32>() < cfg.init_hidden_edge_p {
                let wv = (sigma_f * normal.draw(&mut rng)) as f32;
                g.set_edge(n, 256 + i, 256 + j, wv);
            }
        }
    }
    Ok((topo, g))
}
