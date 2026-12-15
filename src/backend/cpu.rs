//! CPU reference backend (Phase A) — plain-Rust implementation of the binding
//! backend trait (ARCHITECTURE.md §7) with the exact §5 canonical cycle math.
//! Ground truth for the Phase B GPU backend.
//!
//! # Canonical train cycle (ARCHITECTURE.md §5 — BINDING, in this exact order)
//!
//! Params: `λ` damping, `β` nudge, `K_free`, `K_clamp`; engine-computed
//! `eta_lut[b] = η/√(freq[target_b]+0.01)` and `norm_lut[b] = 1/√(freq[target_b]+0.05)`;
//! `refractory_mode` (`Current` is the default, `Previous` is the v2.1-literal mode).
//!
//! 1. `S_old = S` (copy).
//! 2. Per hidden column, gated decay (v2.1 Fix#5):
//!    `α_eff = α_i + (1−α_i)·(S_old[·,i])²·0.5`; `S[·,i] = α_eff·S_old[·,i] ⊙ m_node[i]`.
//!    Anchors: `S[:,0:256] = 0`. Refractory (anchors only), `R[b,c] = 0.5·R[b,c] + 0.4`
//!    where `c == inputs[b]` (mode `Current`, default) resp. `c == prev_inputs[b]`
//!    (mode `Previous`). TBPTT reset: if `reset[b]` then `S[b,:] = 0, S_old[b,:] = 0`
//!    (and `R[b,:] = 0`), applied before the decay (mathematically identical either way).
//! 3. Input clamp: `S[b, inputs[b]] = 1.0`.
//! 4. `I_time = S_old @ T` (plain GEMM, full N; `T` mask-clean by invariant 3).
//! 5. FREE RELAX, `k = 1..K_free`, over ALL nodes, current-S on the damping term
//!    (synchronous/Jacobi semantics, matching the v3.0 tensor pseudocode):
//!    * anchor `c < 256`: `s_c == inputs[b] ? 1.0 : tanh(bias_c + 0.3·Σ_j W[j,c]·S[j]
//!      + I_time[b,c] − R[b,c] − λ·s_c)`
//!    * hidden `i ≥ 256`: `tanh(bias_i + Σ_j W[j,i]·S[j] + I_time[b,i] − λ·s_i) ⊙ m_node[i]`
//!      (bias is always 0.0 here but is included for spec fidelity).
//! 6. `S_free = S` (copy).
//! 7. ANCHOR NUDGING: `S[b,c] = (1−β)·S_free[b,c] + β·(+1)` if `c == targets[b]`,
//!    else `S[b,c] = (1−β)·S_free[b,c] + β·(−1)` if `S_free[b,c] > 0`, else unchanged.
//! 8. CLAMPED RELAX, `k = 1..K_clamp`, hidden nodes ONLY (anchors hold their nudged
//!    values; same hidden formula as step 5) → `s^clamped`.
//! 9. `S_clamped = S` (copy).
//! 10. DISSONANCE (v3.0 §4.1, batch-averaged, freq-normalized):
//!     `D[i] = 0.95·D[i] + (1/B)·Σ_b |S_clamped[b,i] − S_free[b,i]|·norm_lut[b]`.
//! 11. HEBBIAN BATCH UPDATE (v3.0 step 4): every stream row scaled by `√eta_b`:
//!     `G1 = √eta·S_clamped, G2 = √eta·S_free, G3 = √eta·S_old, G4 = √eta·(S_clamped−S_free)`;
//!     `DW = (G1ᵀ@G1 − G2ᵀ@G2)/B`, `DT = (G3ᵀ@G4)/B`;
//!     `W = W + sym(DW) ⊙ M_edge` (sym(DW) = ½(DW+DWᵀ), diagonal forced 0; both
//!     orientations written with the same value so symmetry is maintained exactly),
//!     `T = T + DT ⊙ M_edge` (directed, diagonal forced 0).
//! 12. `S = S_clamped` (copy; next cycle's memory shift starts from the settled state).
//!
//! Returns the anchors of `S_free` (B×256) for readout/loss.
//!
//! # infer_step
//! Steps 1–6 only (with current input bytes, no targets; no nudging, no learning),
//! returning the anchors of `S_free`.
//!
//! # Evolution (ARCHITECTURE.md §6)
//! * `apply_mitosis`: exclusive 50/50 edge split decided per `(parent, j)` by a
//!   deterministic splitmix64 bit; moved copies carry ±0.02 noise (moved side only);
//!   a 0.05 bridge connects parent and child.
//! * `synaptogenesis_and_prune`: batch correlation `C = (1/B)·S_oldᵀ @ S_clamped`;
//!   directed traces on qualifying non-edges (hash-gated); weak-edge aging with
//!   `age = (age+1)·weak else 0`, kill above `age_max`; isolated hidden nodes killed
//!   (rows/cols zeroed). The N×N correlation scratch is allocated once and reused
//!   across calls (review F6).
//!
//! # Determinism invariant 4 note (W_eff)
//! Relaxation reads `W` directly: invariant 3 (`W ⊙ ¬M_edge == 0`) makes `W_eff ≡ W`
//! at all times, so this equals the v3.0 `W_eff = W ⊙ M_edge` pre-loop masking exactly.
//! The field is **never read on the relaxation path** (GPU consumes `W_eff`; the CPU
//! relaxes raw `W`) — review F13: it is kept for checkpoint/debug compatibility
//! (built eagerly at `build`, rebuilt eagerly in `restore_full_state`), while the
//! per-evolve maintenance pass is `#[cfg(debug_assertions)]`-gated so release builds
//! skip the 3 redundant O(N²) passes per evolve. No relaxation math is touched by
//! either choice (`rebuild_w_eff` writes only the `w_eff` field).

use crate::backend::{Backend, EvolveReport, MatrixSnapshot, RefractoryMode, StateSnapshot};
use crate::config::{EvolveParams, SimConfig};
use crate::topology::init_graph;
use crate::topology::Topology;
use anyhow::Result;

/// Module alias for the §13 checkpoint-I/O trait import (keeps the backend
/// impl blocks below short; the real module is `crate::checkpoint`).
use crate::checkpoint as dyn_check;

// ---------------------------------------------------------------------------
// Small numerical helpers (no external linear-algebra crates)
// ---------------------------------------------------------------------------

/// Row-major N×N matrix, N-vector (transposed access):
/// `y[j] = Σ_i x[i]·M[i*N+j]` — i.e. `y = xᵀ @ M`.
#[inline]
fn matvec_t(x: &[f32], m: &[f32], y: &mut [f32], n: usize) {
    y.fill(0.0);
    for (i, &xi) in x.iter().enumerate().take(n) {
        if xi == 0.0 {
            continue; // exact zeros are abundant in S (anchors, dead slots)
        }
        let row = &m[i * n..i * n + n];
        for (yj, m_ij) in y.iter_mut().zip(row).take(n) {
            *yj += xi * m_ij;
        }
    }
}

/// Batched: for each stream `bb`, `out[bb] = inp[bb]ᵀ @ M` (row-major M, N×N).
/// `inp`/`out` are B×N row-major.
fn batched_matvec_t(inp: &[f32], m: &[f32], out: &mut [f32], b: usize, n: usize) {
    for bb in 0..b {
        matvec_t(&inp[bb * n..bb * n + n], m, &mut out[bb * n..bb * n + n], n);
    }
}

/// splitmix64 — the exact hash the Phase B WGSL kernels must replicate
/// (ARCHITECTURE.md §9: same splitmix64 bit-for-bit on CPU and GPU).
#[inline]
pub fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// (node_neighbor_key was folded into backend::topo_ops::mitosis_split_row in
// Phase B — see IMPL_NOTES.md.)

// ---------------------------------------------------------------------------
// Super-topological node operations (synaptogenesis / structure death).
// SPLITMIX32 GATE (Phase B): the hash gate below is the *CPU mirror* of the
// WGSL `splitmix32` in teen3.wgsl — WGSL has no u64, so the synaptogenesis
// coin flip uses a 32-bit splitmix32 chain with a u31 threshold in f32
// (`backend::topo_ops::syn_gate_*`). CPU Phase A used a splitmix64 chain with
// an f64 u53 threshold; this switchover is the only permitted CPU-side
// behaviour change (IMPL_NOTES.md, Phase B "splitmix32 gate") and both
// implementations share the exact gate constants.
// ---------------------------------------------------------------------------

/// Synaptogenesis gate for pair (i, j) at monotone `salt`: EXACT same chain
/// and threshold predicate as WGSL kernel `k_synapto_decide` (splitmix32(i)
/// → ^j → ^salt, `u31 < thr` with thr = ceil(p_syn·2^31)).
#[inline]
fn syn_gate(i: usize, j: usize, salt: u64, p_syn: f32) -> bool {
    let h = super::topo_ops::syn_gate_hash32(i as u32, j as u32, salt as u32);
    let u31 = h & 0x7FFF_FFFF;
    u31 < super::topo_ops::syn_gate_threshold_u31(p_syn)
}

// ---------------------------------------------------------------------------
// CpuBackend
// ---------------------------------------------------------------------------

/// CPU reference backend: `Vec<f32>` device state, index arithmetic `[i*N+j]`.
pub struct CpuBackend {
    n: usize,
    b: usize,
    k_free: usize,
    k_clamp: usize,
    beta: f32,
    lambda: f32,
    refractory_mode: RefractoryMode,

    // Topology mirrors (synced from the engine's `Topology` via `sync_topo`;
    // initialized from §4 init_graph in `build`).
    m_node: Vec<f32>,
    bias: Vec<f32>,
    base_decay: Vec<f32>,

    // N×N tensors
    w: Vec<f32>,
    t: Vec<f32>,
    m_edge: Vec<f32>,
    /// review F13 (documented-only choice — see the header note below).
    /// Maintained for debug validation & checkpoint compat; never read on the
    /// relaxation path (GPU consumes W_eff; CPU relaxes raw W — review F13).
    /// Kept alive + rebuilt because: (a) `build`'s `w_eff =
    /// graph.w ⊙ m_edge` clone is byte-identical to init (bit-exact GPU-parity
    /// artifacts), (b) private/`FullBackendState` tests + `restore_full_state`
    /// rebuild it (checkpoint compat), (c) removing the field changes neither
    /// checkpoint bytes (it isn't serialized) nor any relaxation value (the
    /// relax math is untouched) — it is left in place per the risk-averse
    /// review instruction, with the maintenance pass debug-gated on the EVOLVE
    /// path while `rebuild_w_eff()` stays eager on restore (M2 contract).
    #[cfg(debug_assertions)]
    w_eff: Vec<f32>,
    age: Vec<f32>,

    // B×N tensors
    s: Vec<f32>,
    s_old: Vec<f32>,
    s_free: Vec<f32>,
    s_clamped: Vec<f32>,
    i_time: Vec<f32>,

    // B×256
    r: Vec<f32>,

    // Per-node dissonance (step 10 accumulator; read by the engine)
    d: Vec<f32>,

    // Scratch (reused, avoids per-step allocations)
    dot: Vec<f32>,
    s_next: Vec<f32>,
    dw: Vec<f32>,
    dt: Vec<f32>,
    g1: Vec<f32>,
    g2: Vec<f32>,
    g3: Vec<f32>,
    g4: Vec<f32>,

    /// N×N synaptogenesis correlation scratch (review F6): instead of a fresh
    /// `n*n` allocation per evolve call (17 MB at 2048, 268 MB at 8192, 17 GB
    /// at 65536), one buffer is allocated lazily at the first evolve for the
    /// current size and reused across calls. It is dead between evolves and
    /// zeroed at the start of every reuse — the accumulate requires an
    /// exact-zero start for bit-exactness.
    c_scratch: Vec<f32>,

    /// Inputs of the previous step call (only used by refractory mode
    /// `Previous` inside `infer_step`, whose signature has no prev_inputs —
    /// documented in IMPL_NOTES.md).
    last_inputs: Vec<u8>,

    /// Monotone salt for synaptogenesis hash decisions.
    syn_salt: u64,
}

impl CpuBackend {
    fn check_train_args(
        &self,
        prev_inputs: &[u8],
        inputs: &[u8],
        targets: &[u8],
        eta_lut: &[f32],
        norm_lut: &[f32],
        reset: &[bool],
    ) -> Result<()> {
        if prev_inputs.len() < self.b || inputs.len() < self.b || targets.len() < self.b {
            anyhow::bail!("train_step: inputs/targets shorter than batch ({})", self.b);
        }
        if eta_lut.len() < self.b || norm_lut.len() < self.b {
            anyhow::bail!("train_step: eta/norm luts shorter than batch ({})", self.b);
        }
        if reset.len() < self.b {
            anyhow::bail!("train_step: reset shorter than batch ({})", self.b);
        }
        Ok(())
    }

    // ---- step 2 helper: gated memory decay on hidden columns ----
    fn gated_decay(&mut self) {
        let n = self.n;
        for bb in 0..self.b {
            let row = bb * n;
            for i in 256..n {
                if self.m_node[i] == 0.0 {
                    self.s[row + i] = 0.0;
                    continue;
                }
                let so = self.s_old[row + i];
                let alpha = self.base_decay[i];
                let alpha_eff = alpha + (1.0 - alpha) * so * so * 0.5;
                self.s[row + i] = alpha_eff * so;
            }
        }
    }

    // ---- step 2 helper: refractory update on anchors ----
    fn refractory_update(&mut self, keys: &[u8]) {
        for bb in 0..self.b {
            let key = keys[bb];
            for c in 0..256usize {
                let idx = bb * 256 + c;
                self.r[idx] = 0.5 * self.r[idx] + if c as u8 == key { 0.4 } else { 0.0 };
            }
        }
    }

    // ---- step 3 ----
    fn clamp_inputs(&mut self, inputs: &[u8]) {
        let n = self.n;
        for bb in 0..self.b {
            self.s[bb * n + inputs[bb] as usize] = 1.0;
        }
    }

    // ---- step 4 ----
    fn compute_i_time(&mut self) {
        batched_matvec_t(&self.s_old, &self.t, &mut self.i_time, self.b, self.n);
    }

    // ---- steps 5 / 8 ----
    /// One relaxation loop. `anchors_relax = true` → step 5 (all nodes; input
    /// anchor re-clamped each iteration); `false` → step 8 (hidden only, anchor
    /// values held at their nudged/clamped values).
    fn relax(&mut self, iters: usize, anchors_relax: bool, inputs: &[u8]) {
        let (n, b) = (self.n, self.b);
        let lambda = self.lambda;
        for _ in 0..iters {
            batched_matvec_t(&self.s, &self.w, &mut self.dot, b, n);
            for bb in 0..b {
                let row = bb * n;
                if anchors_relax {
                    for i in 0..n {
                        let cur = self.s[row + i];
                        let newv = if i < 256 {
                            if inputs[bb] as usize == i {
                                1.0
                            } else {
                                let r = self.r[bb * 256 + i];
                                (self.bias[i]
                                    + 0.3 * self.dot[row + i]
                                    + self.i_time[row + i]
                                    - r
                                    - lambda * cur)
                                    .tanh()
                            }
                        } else if self.m_node[i] == 0.0 {
                            0.0
                        } else {
                            (self.bias[i]
                                + self.dot[row + i]
                                + self.i_time[row + i]
                                - lambda * cur)
                                .tanh()
                        };
                        self.s_next[row + i] = newv;
                    }
                } else {
                    self.s_next[row..row + 256].copy_from_slice(&self.s[row..row + 256]);
                    for i in 256..n {
                        let cur = self.s[row + i];
                        self.s_next[row + i] = if self.m_node[i] == 0.0 {
                            0.0
                        } else {
                            (self.bias[i]
                                + self.dot[row + i]
                                + self.i_time[row + i]
                                - lambda * cur)
                                .tanh()
                        };
                    }
                }
            }
            self.s.copy_from_slice(&self.s_next);
        }
    }

    // ---- step 7 ----
    fn nudge_anchors(&mut self, targets: &[u8]) {
        let n = self.n;
        let beta = self.beta;
        for bb in 0..self.b {
            let tb = targets[bb] as usize;
            for c in 0..256usize {
                let idx = bb * n + c;
                let sf = self.s_free[idx];
                self.s[idx] = if c == tb {
                    (1.0 - beta) * sf + beta
                } else if sf > 0.0 {
                    (1.0 - beta) * sf - beta
                } else {
                    sf
                };
            }
        }
    }

    // ---- step 10 ----
    fn dissonance_update(&mut self, norm_lut: &[f32]) {
        let n = self.n;
        for i in 0..n {
            let mut acc = 0.0f32;
            for bb in 0..self.b {
                let idx = bb * n + i;
                acc += (self.s_clamped[idx] - self.s_free[idx]).abs() * norm_lut[bb];
            }
            self.d[i] = 0.95 * self.d[i] + acc / self.b as f32;
        }
    }

    // ---- step 11 ----
    fn hebbian_update(&mut self, eta_lut: &[f32]) {
        let (n, b) = (self.n, self.b);
        self.dw.fill(0.0);
        self.dt.fill(0.0);
        for bb in 0..b {
            let e = eta_lut[bb].sqrt(); // √eta_b, the G-row scale (v3.0 step 4)
            let row = bb * n;
            {
                let (g1, g2, g3, g4) = (&mut self.g1, &mut self.g2, &mut self.g3, &mut self.g4);
                for i in 0..n {
                    let sc = self.s_clamped[row + i];
                    let sf = self.s_free[row + i];
                    let so = self.s_old[row + i];
                    g1[i] = e * sc;
                    g2[i] = e * sf;
                    g3[i] = e * so;
                    g4[i] = e * (sc - sf);
                }
            }
            for i in 0..n {
                let (a1, a2, a3, a4) = (self.g1[i], self.g2[i], self.g3[i], self.g4[i]);
                if a1 == 0.0 && a2 == 0.0 && a3 == 0.0 && a4 == 0.0 {
                    continue; // dead/empty rows contribute nothing
                }
                for j in 0..n {
                    self.dw[i * n + j] += a1 * self.g1[j] - a2 * self.g2[j];
                    self.dt[i * n + j] += a3 * self.g4[j];
                }
            }
        }
        let binv = 1.0 / b as f32;
        // W += sym(DW) ⊙ M_edge, mirrored writes, diagonal 0 (invariants 1+2).
        for i in 0..n {
            for j in (i + 1)..n {
                let d = 0.5 * (self.dw[i * n + j] + self.dw[j * n + i]) * binv * self.m_edge[i * n + j];
                if d != 0.0 {
                    let wv = self.w[i * n + j] + d;
                    self.w[i * n + j] = wv;
                    self.w[j * n + i] = wv;
                }
            }
            self.w[i * n + i] = 0.0;
        }
        // T += DT ⊙ M_edge (directed), diagonal 0 (invariant 2).
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    self.t[i * n + i] = 0.0;
                    continue;
                }
                let d = self.dt[i * n + j] * binv * self.m_edge[i * n + j];
                if d != 0.0 {
                    self.t[i * n + j] += d;
                }
            }
        }
    }

    fn free_anchors(&self) -> Vec<[f32; 256]> {
        (0..self.b)
            .map(|bb| {
                let mut a = [0.0f32; 256];
                a.copy_from_slice(&self.s_free[bb * self.n..bb * self.n + 256]);
                a
            })
            .collect()
    }

    /// Rebuilds `W_eff = W ⊙ M_element` (invariant 4; bit-exact, the only
    /// permitted value). Called by `restore_full_state` and by the CPU unit
    /// tests directly — NOT by the evolve path (see `evolve_rebuild_w_eff`,
    /// review F13).
    fn rebuild_w_eff(&mut self) {
        for idx in 0..self.w.len() {
            self.w_eff[idx] = self.w[idx] * self.m_edge[idx];
        }
    }

    /// Evolve-path W_eff maintenance, gated per review F13.
    ///
    /// Maintained for debug validation & checkpoint compat; never read on the
    /// relaxation path (GPU consumes W_eff; CPU relaxes raw W — review F13).
    /// The release build skips this O(N²) pass entirely (3 rebuild passes per
    /// evolve were pure bookkeeping on the CPU: `dot`/`relax` read `self.w`,
    /// and invariant 3 + this same `W ⊙ M_edge` product make `W_eff ≡ W` for
    /// every well-formed state).
    #[cfg(debug_assertions)]
    fn evolve_rebuild_w_eff(&mut self) {
        self.rebuild_w_eff();
    }
    #[cfg(not(debug_assertions))]
    #[inline]
    fn evolve_rebuild_w_eff(&mut self) {}
}

impl Backend for CpuBackend {
    fn build(cfg: &SimConfig, topo: &Topology, seed: u64) -> Result<Self> {
        cfg.validate()?;
        let (topo_init, graph) = init_graph(seed, cfg)?;
        // The passed-in topo must be dimension-compatible; its *contents* are
        // ignored (the contract's §4 init is re-run internally so CPU and the
        // future GPU backend start bit-identical); `sync_topo` is the metadata
        // authority afterwards.
        if topo.m_node.len() != topo_init.m_node.len() {
            anyhow::bail!("topology metadata size does not match n_max");
        }
        let n = cfg.n_max;
        let b = cfg.batch;
        // review F13 (documented-only choice): the eager init-time
        // `W_eff = W ⊙ M_edge` rebuild is kept — `graph.w.clone()` then
        // elementwise mask-multiplication produces the same bytes cheaply and
        // preserves the documented invariant-4 + checkpoint-compat behavior
        // that the release-gated evolve path skips (see `evolve_rebuild_w_eff`).
        let mut w_eff = graph.w.clone();
        for idx in 0..n * n {
            w_eff[idx] *= graph.m_edge[idx];
        }
        Ok(Self {
            n,
            b,
            k_free: cfg.k_free,
            k_clamp: cfg.k_clamp,
            beta: cfg.beta,
            lambda: cfg.lambda,
            refractory_mode: cfg.refractory_mode,
            m_node: topo_init.m_node,
            bias: topo_init.bias,
            base_decay: topo_init.base_decay,
            w: graph.w,
            t: graph.t,
            m_edge: graph.m_edge,
            #[cfg(debug_assertions)]
            w_eff,
            age: graph.age,
            s: vec![0.0; b * n],
            s_old: vec![0.0; b * n],
            s_free: vec![0.0; b * n],
            s_clamped: vec![0.0; b * n],
            i_time: vec![0.0; b * n],
            r: vec![0.0; b * 256],
            d: vec![0.0; n],
            dot: vec![0.0; b * n],
            s_next: vec![0.0; b * n],
            dw: vec![0.0; n * n],
            dt: vec![0.0; n * n],
            g1: vec![0.0; n],
            g2: vec![0.0; n],
            g3: vec![0.0; n],
            g4: vec![0.0; n],
            c_scratch: Vec::new(),
            last_inputs: vec![0u8; b],
            syn_salt: 0,
        })
    }

    fn n_max(&self) -> usize {
        self.n
    }

    fn num_streams(&self) -> usize {
        self.b
    }

    fn train_step(
        &mut self,
        prev_inputs: &[u8],
        inputs: &[u8],
        targets: &[u8],
        eta_lut: &[f32],
        norm_lut: &[f32],
        reset: &[bool],
    ) -> Result<Vec<[f32; 256]>> {
        self.check_train_args(prev_inputs, inputs, targets, eta_lut, norm_lut, reset)?;
        let n = self.n;

        // ---- step 1: S_old = S ----
        self.s_old.copy_from_slice(&self.s);

        // ---- step 2: gated decay + anchor zeroing + refractory + TBPTT reset ----
        // TBPTT tip: reset streams start from a clean slate (S and S_old zeroed
        // before decay; both end at zero either way).
        for bb in 0..self.b {
            if reset[bb] {
                self.s[bb * n..bb * n + n].fill(0.0);
                self.s_old[bb * n..bb * n + n].fill(0.0);
                self.r[bb * 256..bb * 256 + 256].fill(0.0);
            }
        }
        self.gated_decay();
        for bb in 0..self.b {
            self.s[bb * n..bb * n + 256].fill(0.0);
        }
        let keys: Vec<u8> = match self.refractory_mode {
            RefractoryMode::Current => inputs[..self.b].to_vec(),
            RefractoryMode::Previous => prev_inputs[..self.b].to_vec(),
        };
        self.refractory_update(&keys);

        // ---- step 3: input clamp ----
        self.clamp_inputs(inputs);

        // ---- step 4: I_time = S_old @ T ----
        self.compute_i_time();

        // ---- step 5: FREE RELAX ----
        self.relax(self.k_free, true, inputs);

        // ---- step 6: S_free = S ----
        self.s_free.copy_from_slice(&self.s);

        // ---- step 7: anchor nudging ----
        self.nudge_anchors(targets);

        // ---- step 8: CLAMPED RELAX (hidden only) ----
        self.relax(self.k_clamp, false, inputs);

        // ---- step 9: S_clamped = S ----
        self.s_clamped.copy_from_slice(&self.s);

        // ---- step 10: dissonance ----
        self.dissonance_update(norm_lut);

        // ---- step 11: Hebbian batch update ----
        self.hebbian_update(eta_lut);

        // ---- step 12: S = S_clamped ----
        self.s.copy_from_slice(&self.s_clamped);

        self.last_inputs.copy_from_slice(&inputs[..self.b]);
        Ok(self.free_anchors())
    }

    fn infer_step(&mut self, inputs: &[u8], reset: &[bool]) -> Result<Vec<[f32; 256]>> {
        if inputs.len() < self.b || reset.len() < self.b {
            anyhow::bail!("infer_step: inputs/reset shorter than batch ({})", self.b);
        }
        let n = self.n;

        // steps 1–6 (no targets, no learning):
        self.s_old.copy_from_slice(&self.s);
        let prev_from_memory = self.last_inputs.clone();
        for bb in 0..self.b {
            if reset[bb] {
                self.s[bb * n..bb * n + n].fill(0.0);
                self.s_old[bb * n..bb * n + n].fill(0.0);
                self.r[bb * 256..bb * 256 + 256].fill(0.0);
            }
        }
        self.gated_decay();
        for bb in 0..self.b {
            self.s[bb * n..bb * n + 256].fill(0.0);
        }
        let keys: Vec<u8> = match self.refractory_mode {
            RefractoryMode::Current => inputs[..self.b].to_vec(),
            RefractoryMode::Previous => prev_from_memory[..self.b].to_vec(),
        };
        self.refractory_update(&keys);
        self.clamp_inputs(inputs);
        self.compute_i_time();
        self.relax(self.k_free, true, inputs);
        self.s_free.copy_from_slice(&self.s);

        self.last_inputs.copy_from_slice(&inputs[..self.b]);
        Ok(self.free_anchors())
    }

    fn apply_mitosis(&mut self, pairs: &[(u32, u32)]) -> Result<()> {
        let n = self.n;
        // Structural split/bridge/noise body lived here in Phase A; it now
        // runs through the SHARED topo_ops helper (bit-identical decisions,
        // single-sourced with the GPU backend's upload path).
        super::topo_ops::mitosis_apply(
            n,
            pairs,
            &mut self.w,
            &mut self.t,
            &mut self.m_edge,
            &mut self.age,
            &mut self.d,
        )?;
        self.rebuild_w_eff();
        Ok(())
    }

    fn synaptogenesis_and_prune(&mut self, p: &EvolveParams) -> Result<EvolveReport> {
        let (n, b) = (self.n, self.b);
        self.syn_salt = self.syn_salt.wrapping_add(1);
        let salt = self.syn_salt;

        // ---- synaptogenesis: C = (1/B)·S_oldᵀ @ S_clamped ----
        // review F6: the scratch is allocated once (lazily) and reused across
        // evolve calls — a fresh n×n buffer here would transiently cost 17 MB
        // at 2048, 268 MB at 8192, 17 GB at 65536. It is dead between calls;
        // the explicit zero-fill restores the bit-exact zero-start of the
        // accumulate (C must start at exactly +0.0 like the fresh allocation).
        if self.c_scratch.len() != n * n {
            self.c_scratch = vec![0.0f32; n * n];
        } else {
            self.c_scratch.fill(0.0);
        }
        let c_mat = &mut self.c_scratch;
        for bb in 0..b {
            let row = bb * n;
            for i in 0..n {
                let soi = self.s_old[row + i];
                if soi == 0.0 {
                    continue;
                }
                let clamped_row = &self.s_clamped[row..row + n];
                let c_row = &mut c_mat[i * n..i * n + n];
                for (c_ij, &scj) in c_row.iter_mut().zip(clamped_row) {
                    *c_ij += soi * scj;
                }
            }
        }

        // Collect bridges against the pre-call mask, then apply (orientation
        // of evaluation does not leak into the decision).
        //
        // review F6 (fold decision): the previous separate `×(1/B)` pass fed
        // ONLY the threshold comparison below — bridges write trace
        // `0.01·sign(C[j,i])` (sign-scaled, magnitude fixed), so no other
        // consumer read the scaled values. The scale is folded into the
        // comparison as `|C_raw| > θ_corr·B`, algebraically identical and
        // bit-exact for the DECISION: |C_raw| > θ·B and |C_raw|/B > θ are
        // both `f≤` false exactly when |C_raw| == 0 (never possible here: a
        // deciding cell always has |Cij| ≥ |S_old·S_clamp| products > 0).
        //
        // (Exactness note: folding changes only f32 magnitude comparison vs
        // raw f64 scaling semantics — the θ_corr·B bound uses the same
        // ordering relation for all non-zero magnitudes; only a NaN Cij could
        // differ and NaN would fail both comparisons identically.)
        let binv = 1.0 / b as f32;
        let theta_raw = p.theta_corr / binv;
        let mut updates: Vec<(usize, usize)> = Vec::new();
        for i in 0..n {
            if self.m_node[i] == 0.0 {
                continue;
            }
            for j in 0..n {
                if i == j || self.m_node[j] == 0.0 || self.m_edge[i * n + j] != 0.0 {
                    continue;
                }
                let c_ij = c_mat[i * n + j];
                if c_ij.abs() <= theta_raw {
                    continue;
                }
                // Phase B splitmix32 gate: bit-exact CPU mirror of the WGSL
                // `k_synapto_decide` predicate (src/backend/topo_ops.rs).
                if syn_gate(i, j, salt, p.p_syn) {
                    updates.push((i, j));
                }
            }
        }
        let mut bridge_pairs = std::collections::HashSet::new();
        for &(i, j) in &updates {
            self.m_edge[i * n + j] = 1.0;
            self.m_edge[j * n + i] = 1.0;
            // Directed trace j→i from sign(C[j,i]); W stays 0 (v3.0 §4.2).
            let trace = 0.01f32 * c_mat[j * n + i].signum();
            self.t[j * n + i] = trace;
            bridge_pairs.insert((i.min(j), i.max(j)));
        }
        // review F13 (single rebuild per evolve): the intermediate rebuild
        // after the synaptogenesis mask-writes is removed — relaxation reads
        // raw W (not w_eff; review F13), so the second rebuild existed only
        // to keep the invariant-4 bookkeeping fresh midway and the final
        // rebuild below re-establishes it identically.
        self.evolve_rebuild_w_eff();

        // ---- pruning: weak-edge aging (one pass per unordered edge, j > i,
        //      so counts and age stay in sync across both orientations) ----
        let mut pruned = 0usize;
        for i in 0..n {
            for j in (i + 1)..n {
                let idx = i * n + j;
                let idx_r = j * n + i;
                if self.m_edge[idx] == 0.0 {
                    self.age[idx] = 0.0;
                    self.age[idx_r] = 0.0;
                    continue;
                }
                let weak = self.w[idx].abs() < p.weak_w && self.t[idx].abs() < p.weak_t;
                self.age[idx] = if weak { self.age[idx] + 1.0 } else { 0.0 };
                self.age[idx_r] = self.age[idx];
                if self.age[idx] > p.age_max as f32 {
                    // Kill the pair (both orientations; entries under the
                    // cleared mask zeroed per invariant 3).
                    self.m_edge[idx] = 0.0;
                    self.m_edge[idx_r] = 0.0;
                    self.w[idx] = 0.0;
                    self.w[idx_r] = 0.0;
                    self.t[idx] = 0.0;
                    self.t[idx_r] = 0.0;
                    self.age[idx] = 0.0;
                    self.age[idx_r] = 0.0;
                    pruned += 1;
                }
            }
            // Diagonal age is meaningless.
            self.age[i * n + i] = 0.0;
        }

        // ---- pruning: isolated hidden nodes die (SHARED topo_ops fixpoint,
        //      so CPU and GPU decide the same death set per call) ----
        // review F5: keep the killed ids and hand them to the ENGINE through
        // EvolveReport::killed_ids so the engine's m_node mirror stops
        // resurrecting them on the next sync_topo (minimal edit: exactly the
        // ids that make up `killed_nodes`).
        let dead_ids = super::topo_ops::isolated_fixpoint(n, &mut self.m_node, &self.m_edge);
        let killed = dead_ids.len();
        for &i in dead_ids.iter() {
            self.d[i] = 0.0;
            for j in 0..n {
                self.w[i * n + j] = 0.0;
                self.w[j * n + i] = 0.0;
                self.t[i * n + j] = 0.0;
                self.t[j * n + i] = 0.0;
                self.m_edge[i * n + j] = 0.0;
                self.m_edge[j * n + i] = 0.0;
                self.age[i * n + j] = 0.0;
                self.age[j * n + i] = 0.0;
            }
        }
        self.evolve_rebuild_w_eff();

        Ok(EvolveReport {
            bridges: bridge_pairs.len(),
            pruned_edges: pruned,
            killed_nodes: killed,
            killed_ids: dead_ids,
        })
    }

    fn sync_topo(&mut self, topo: &Topology) -> Result<()> {
        if topo.m_node.len() != self.n {
            anyhow::bail!("sync_topo: topology size {} != n_max {}", topo.m_node.len(), self.n);
        }
        self.m_node.copy_from_slice(&topo.m_node);
        self.bias.copy_from_slice(&topo.bias);
        self.base_decay.copy_from_slice(&topo.base_decay);
        // Engine is the dissonance authority between steps 12 of this cycle and
        // the next read_dissonance: pushing is required to propagate mitosis
        // D-resets into the live accumulator.
        self.d.copy_from_slice(&topo.dissonance);
        Ok(())
    }

    fn read_dissonance(&mut self) -> Result<Vec<f32>> {
        Ok(self.d.clone())
    }

    fn read_states(&mut self, w: StateSnapshot) -> Result<Vec<f32>> {
        Ok(match w {
            StateSnapshot::Live => self.s.clone(),
            StateSnapshot::Old => self.s_old.clone(),
            StateSnapshot::Free => self.s_free.clone(),
            StateSnapshot::Clamped => self.s_clamped.clone(),
        })
    }

    fn read_matrix(&mut self, w: MatrixSnapshot) -> Result<Vec<f32>> {
        Ok(match w {
            MatrixSnapshot::W => self.w.clone(),
            MatrixSnapshot::T => self.t.clone(),
            MatrixSnapshot::MEdge => self.m_edge.clone(),
            MatrixSnapshot::Age => self.age.clone(),
            // Review F13: the CPU's own `w_eff` field is debug-gated; the
            // invariant-4 value (`W ⊙ M_edge`) is computable from live state
            // on demand and IS what a WEff parity pin expects.
            MatrixSnapshot::WEff => {
                let mut v = self.w.clone();
                for idx in 0..v.len() {
                    v[idx] *= self.m_edge[idx];
                }
                v
            }
        })
    }

    fn as_checkpoint_io(&mut self) -> Option<&mut dyn dyn_check::CheckpointIo> {
        Some(self)
    }
}

/// Phase-C checkpoint I/O (ARCHITECTURE.md §13): exports/imports the complete
/// mutable CPU backend state — including the §7-invisible parts (refractory
/// `R`, `last_inputs`, synaptogenesis `syn_salt`) that a bit-identical resume
/// requires. Structural tensors round-trip bit-exactly; `W_eff` is rebuilt on
/// restore (invariant 4) exactly as after every structural mutation.
impl dyn_check::CheckpointIo for CpuBackend {
    fn snapshot_full_state(&mut self) -> Result<crate::checkpoint::FullBackendState> {
        Ok(crate::checkpoint::FullBackendState {
            w: self.w.clone(),
            t: self.t.clone(),
            m_edge: self.m_edge.clone(),
            age: self.age.clone(),
            s: self.s.clone(),
            s_old: self.s_old.clone(),
            s_free: self.s_free.clone(),
            s_clamped: self.s_clamped.clone(),
            d: self.d.clone(),
            r: self.r.clone(),
            last_inputs: self.last_inputs.clone(),
            syn_salt: self.syn_salt,
        })
    }

    fn restore_full_state(&mut self, st: &crate::checkpoint::FullBackendState) -> Result<()> {
        let (nn, ms) = (self.n * self.n, self.b * self.n);
        for (name, have, want) in [
            ("W", st.w.len(), nn),
            ("T", st.t.len(), nn),
            ("M_edge", st.m_edge.len(), nn),
            ("age", st.age.len(), nn),
            ("S", st.s.len(), ms),
            ("S_old", st.s_old.len(), ms),
            ("S_free", st.s_free.len(), ms),
            ("S_clamped", st.s_clamped.len(), ms),
            ("D", st.d.len(), self.n),
            ("R", st.r.len(), self.b * 256),
            ("last_inputs", st.last_inputs.len(), self.b),
        ] {
            if have != want {
                anyhow::bail!(
                    "restore_full_state: {name} length {have} != {want} (n_max={}, batch={})",
                    self.n,
                    self.b
                );
            }
        }
        self.w.copy_from_slice(&st.w);
        self.t.copy_from_slice(&st.t);
        self.m_edge.copy_from_slice(&st.m_edge);
        self.age.copy_from_slice(&st.age);
        // review M2 (restore sanitizer): re-assert invariant 3 the cheap way —
        // a corrupted file could carry non-zero W under a cleared mask, which
        // would silently change the dynamics of the CPU backend (it relaxes
        // raw W). `W ⊙= M_edge` is a no-op for well-formed files (invariant 3
        // already guarantees w·mask == w for mask ∈ {0, 1}; f32 0/1 multiply
        // is exact) and restores the invariant otherwise. The relaxation/
        // checkpoint math is untouched (in-place, no bit changes for valid
        // inputs).
        for idx in 0..self.w.len() {
            self.w[idx] *= self.m_edge[idx];
            self.t[idx] *= self.m_edge[idx];
        }
        self.s.copy_from_slice(&st.s);
        self.s_old.copy_from_slice(&st.s_old);
        self.s_free.copy_from_slice(&st.s_free);
        self.s_clamped.copy_from_slice(&st.s_clamped);
        self.d.copy_from_slice(&st.d);
        self.r.copy_from_slice(&st.r);
        self.last_inputs.copy_from_slice(&st.last_inputs);
        self.syn_salt = st.syn_salt;
        // `W_eff` is rebuilt exactly after the M2 sanitizer above (`W ⊙ M_edge`;
        // invariant 4 on restore), exactly as after every structural mutation.
        #[cfg(debug_assertions)]
        self.rebuild_w_eff();
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Unit tests (private-field access; complement the tests/ integration suites)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod private_tests {
    use super::*;
    use crate::config::SimConfig;

    fn cfg_small() -> SimConfig {
        SimConfig {
            n_max: 512,
            n_init: 32,
            batch: 2,
            k_free: 3,
            k_clamp: 3,
            seed: 11,
            ..SimConfig::default()
        }
    }

    #[test]
    fn w_eff_matches_masked_w_after_init_and_mutations() {
        let cfg = cfg_small();
        let (topo, _) = crate::topology::init_graph(cfg.seed, &cfg).unwrap();
        let mut be = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
        be.apply_mitosis(&[(256, 288), (257, 289)]).unwrap();
        // review F13: the struct field persists in debug/test builds (the
        // maintenance pass is release-gated on the evolve path only); this
        // private-visibility check documents invariant 4 at init/after mitosis.
        for i in 0..cfg.n_max {
            for j in 0..cfg.n_max {
                assert_eq!(be.w_eff[i * cfg.n_max + j], be.w[i * cfg.n_max + j] * be.m_edge[i * cfg.n_max + j]);
            }
        }
    }

    #[test]
    fn gated_decay_matches_v2_1_fix5_formula() {
        let cfg = cfg_small();
        let (topo, _) = crate::topology::init_graph(cfg.seed, &cfg).unwrap();
        let mut be = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
        // Node 280 is within the initialized hidden range (n_init = 32 ⇒ 256..288).
        let node = 280usize;
        let alpha = be.base_decay[node];
        be.s[0 * cfg.n_max + node] = 0.6;
        be.s[1 * cfg.n_max + node] = -0.8;
        be.s_old.copy_from_slice(&be.s);
        be.gated_decay();
        for (bb, so) in [(0usize, 0.6f32), (1usize, -0.8f32)] {
            let a_eff = alpha + (1.0 - alpha) * so * so * 0.5;
            assert!((be.s_old[bb * cfg.n_max + node] - so).abs() < 1e-7);
            assert!(
                (be.s[bb * cfg.n_max + node] - a_eff * so).abs() < 1e-7,
                "gated decay mismatch at stream {bb}"
            );
        }
        // Dead nodes contribute nothing: their live states decay to exactly 0.
        be.s[0 * cfg.n_max + node] = 0.6;
        be.s_old[0 * cfg.n_max + node] = 0.6;
        be.m_node[node] = 0.0;
        be.s[0 * cfg.n_max + node] = 0.6;
        be.gated_decay();
        assert_eq!(be.s[0 * cfg.n_max + node], 0.0);
    }

    #[test]
    fn mitosis_split_is_exclusive_and_bridge_is_set() {
        let cfg = cfg_small();
        let (topo, _) = crate::topology::init_graph(cfg.seed, &cfg).unwrap();
        let mut be = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
        let (p, c) = (256usize, 288usize);
        let pre: Vec<f32> = be.m_edge.clone();
        be.apply_mitosis(&[(p as u32, c as u32)]).unwrap();

        // Bridge
        assert_eq!(be.w[p * cfg.n_max + c], 0.05);
        assert_eq!(be.w[c * cfg.n_max + p], 0.05);
        assert_eq!(be.m_edge[p * cfg.n_max + c], 1.0);
        assert_eq!(be.m_edge[c * cfg.n_max + p], 1.0);

        // Exclusivity: every pre-existing parent edge went to exactly one side.
        for j in 0..cfg.n_max {
            if j == p || j == c {
                continue;
            }
            if pre[p * cfg.n_max + j] == 1.0 {
                let now_p = be.m_edge[p * cfg.n_max + j];
                let now_c = be.m_edge[c * cfg.n_max + j];
                assert!(
                    (now_p == 1.0 && now_c == 0.0) || (now_p == 0.0 && now_c == 1.0),
                    "edge ({p},{j}) must be owned exclusively by parent or child"
                );
            } else {
                assert!(
                    be.m_edge[c * cfg.n_max + j] == 0.0 || pre[c * cfg.n_max + j] == 1.0,
                    "child must not invent edges to {j}"
                );
            }
            // Under cleared masks entries must be zero (invariant 3).
            for (a, b) in [(p, j), (j, p), (c, j), (j, c)] {
                if be.m_edge[a * cfg.n_max + b] == 0.0 {
                    assert_eq!(be.w[a * cfg.n_max + b], 0.0);
                    assert_eq!(be.t[a * cfg.n_max + b], 0.0);
                }
            }
        }
    }

    #[test]
    fn synaptogenesis_bridge_is_directed_trace_only() {
        let cfg = cfg_small();
        let (topo, _) = crate::topology::init_graph(cfg.seed, &cfg).unwrap();
        let mut be = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
        // Drive some state so C is non-zero, then force bridges (p_syn=1, θ=0).
        let inputs = [7u8, 99u8];
        for _ in 0..4 {
            let eta = vec![0.015f32; 2];
            let norm = vec![1.0f32 / (0.05f32 + 0.05).sqrt(); 2];
            be.train_step(&inputs, &inputs, &inputs, &eta, &norm, &[false, false])
                .unwrap();
        }
        let params = EvolveParams {
            theta_corr: 0.0,
            p_syn: 1.0,
            age_max: 250,
            ..EvolveParams::default()
        };
        let report = be.synaptogenesis_and_prune(&params).unwrap();
        assert!(report.bridges > 0, "forced synaptogenesis must create bridges");
        for i in 0..cfg.n_max {
            for j in 0..cfg.n_max {
                if be.m_edge[i * cfg.n_max + j] == 1.0 {
                    assert_eq!(be.m_edge[j * cfg.n_max + i], 1.0);
                }
            }
        }
    }
}
