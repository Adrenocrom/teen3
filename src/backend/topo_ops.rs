//! Shared deterministic topology-op helpers used by BOTH backends (Phase B).
//!
//! WGSL has no 64-bit integers, so GPU-resident hash decisions need a 32-bit
//! mirror of the CPU's splitmix64 logic. Two contracts live here:
//!
//! 1. **Synaptogenesis hash gate** (§6, both backends).
//!    CPU (Phase A): `h = splitmix64(splitmix64((i<<32)|j) ^ salt)`,
//!    `u = ((h >> 11) as f64) · 2^-53`, pass iff `u < p_syn` (f64 compare).
//!    GPU (Phase B): 3-round splitmix32 chain
//!    `x = splitmix32(i); x = splitmix32(x ^ j); x = splitmix32(x ^ salt)`,
//!    `u31 = x & 0x7FFF_FFFF`, pass iff `u31 < threshold` with
//!    `threshold = ceil(p_syn · 2^31)` (f32-safely: `(p_syn * 2f32.powi(31)).ceil()`),
//!    clamped to `≤ 2^31 − 1` on degenerate p_syn > 1.
//!    **This is a deliberate, deterministic deviation**: the gate predicate
//!    `splitmix64(...)&1 == 0` for default p_syn would not be implementable as
//!    a stable threshold in WGSL f32, and the two backends must agree on the
//!    *same* rule. Phase B therefore switches the CPU backend to the same
//!    32-bit gate (splitmix32-chain + u31 threshold) so CPU and GPU accept the
//!    byte-identical (i, j, salt) set. `default p_syn = 0.01` still accepts
//!    ~1% of pairs (measured rate deviates by < 1% relative from the 64-bit
//!    gate). Recorded in IMPL_NOTES.md Phase B; the only permitted CPU-side
//!    behaviour change.
//!
//! 2. **Mitosis split decisions** (§6, CPU-decided, GPU-uploaded).
//!    The exclusive 50/50 edge split with ±0.02 move noise is evaluated per
//!    `(parent, j)` with the *full 64-bit* splitmix64 in Rust
//!    (`splitmix64((parent<<32)|j)`: bit 0 = ownership, bit 1 = noise sign).
//!    No WGSL port exists — structural results are *uploaded* to the GPU
//!    buffers by [`GpuBackend::apply_mitosis`] (W, T, M_edge, age affected
//!    ranges via `queue.write_buffer`). Documented in IMPL_NOTES.md Phase B as
//!    the "kernels must be per-step GPU, structural ops upload" design choice.
//!
//! Both backends share [`mitosis_split_row`] and [`isolated_fixpoint`] so the
//! structural code paths stay single-sourced (bit-identical decisions).

/// splitmix32 — the 32-bit mirror used by the synaptogenesis hash gate on
/// BOTH backends (WGSL `fn splitmix32`, src/backend/shaders/teen3.wgsl).
#[inline]
pub fn splitmix32(x: u32) -> u32 {
    let mut z = x.wrapping_add(0x9E37_79B9);
    z = (z ^ (z >> 16)).wrapping_mul(0x85EB_CA6B);
    z = (z ^ (z >> 13)).wrapping_mul(0xC2B2_AE35);
    z ^ (z >> 16)
}

/// Hash chain for an (i, j, salt) synaptogenesis gate — bit-exact mirror of
/// the WGSL `k_synapto_decide` chain:
/// `x = splitmix32(i); x = splitmix32(x ^ j); x = splitmix32(x ^ salt)`.
#[inline]
pub fn syn_gate_hash32(i: u32, j: u32, salt: u32) -> u32 {
    let x = splitmix32(i);
    let x = splitmix32(x ^ j);
    splitmix32(x ^ salt)
}

/// u31 gate threshold for the `u31 = h & 0x7FFF_FFFF < threshold` predicate.
#[inline]
pub fn syn_gate_threshold_u31(p_syn: f32) -> u32 {
    let t = (p_syn * 2f32.powi(31)).ceil();
    (t.max(0.0) as u64).min(0x7FFF_FFFF) as u32
}

/// Row `parent` of the §6 mitosis edge split (CPU-decided, u64 hash):
/// returns per `j ∉ {parent, child}` the child-ownership flag (bit 0) and
/// move-noise sign (bit 1: true ⇒ +0.02) for pre-existing edges. Structural
/// application is backend-specific (CPU in-place; GPU buffer uploads).
pub struct SplitRow {
    pub child_receives: Vec<bool>,
    pub positive_noise: Vec<bool>,
}

/// Evaluate hash decisions for all neighbours of `(parent, child)` — the
/// decision logic used by the CPU backend; the GPU backend uploads the results
/// (which were produced by *this* function, not a WGSL port).
pub fn mitosis_split_row(n: usize, parent: usize, child: usize, m_edge: &[f32]) -> SplitRow {
    debug_assert!(parent < (1u64 << 32) as usize && child < (1u64 << 32) as usize);
    let mut child_receives = vec![false; n];
    let mut positive_noise = vec![true; n];
    let key = |a: usize, b: usize| -> u64 { ((a as u64) << 32) | (b as u64) };
    for j in 0..n {
        if j == parent || j == child {
            continue;
        }
        if m_edge[parent * n + j] == 0.0 {
            continue;
        }
        let h = crate::backend::cpu::splitmix64(key(parent, j));
        child_receives[j] = (h & 1) == 1;
        positive_noise[j] = (h >> 1) & 1 == 1;
    }
    SplitRow { child_receives, positive_noise }
}

/// Applies the §6 mitosis edge re-parenting (bridge + split + ±0.02 move
/// noise) DIRECTLY on flat N×N tensors — the single structural body shared by
/// the CPU backend (which holds the tensors in RAM anyway) and the GPU backend
/// (which uploads the mutated tensors afterwards). Bit-identical decisions via
/// [`mitosis_split_row`]. `m_node` is not touched here (metadata stays
/// engine-side); the D echo (D[parent] = D[child] = 0) is applied like on the
/// CPU backend.
pub fn mitosis_apply(
    n: usize,
    pairs: &[(u32, u32)],
    w: &mut [f32],
    t: &mut [f32],
    m_edge: &mut [f32],
    age: &mut [f32],
    d: &mut [f32],
) -> anyhow::Result<()> {
    // review M15: documented engine invariant — one call never splits the same
    // parent (or uses the same child) twice; mitosis_split_row hashes row
    // `parent` against the PRE-CALL mask, so a duplicated parent would apply
    // the second split to already-re-parented edges (silently different
    // structure than the engine's top-k assumption). Pinned debug-side; the
    // engine cannot produce duplicates (it appends distinct candidates and
    // pops distinct free slots).
    debug_assert!(
        {
            let mut seen = std::collections::HashSet::new();
            pairs.iter().all(|&(p, _)| seen.insert(p))
        },
        "mitosis_apply: duplicate parent in one call (engine invariant)"
    );
    for &(pu, cu) in pairs {
        let (p, c) = (pu as usize, cu as usize);
        if p == c || p < 256 || c < 256 || p >= n || c >= n {
            anyhow::bail!(
                "apply_mitosis: invalid pair ({pu}, {cu}) (need distinct hidden ids < n_max)"
            );
        }
        let row = mitosis_split_row(n, p, c, m_edge);
        for j in 0..n {
            if !row.child_receives[j] {
                continue;
            }
            // Child receives the edge (exclusive: parent's side is cleared);
            // ±0.02 noise on the moved side only (bit 1 of the same hash).
            let noise = if row.positive_noise[j] { 0.02 } else { -0.02 };
            let wpj = w[p * n + j];
            let tpj = t[p * n + j];
            let tjp = t[j * n + p];
            let wc = wpj + noise;
            w[c * n + j] = wc;
            w[j * n + c] = wc;
            t[c * n + j] = tpj + noise;
            t[j * n + c] = tjp;
            age[c * n + j] = 0.0;
            age[j * n + c] = 0.0;
            w[p * n + j] = 0.0;
            w[j * n + p] = 0.0;
            t[p * n + j] = 0.0;
            t[j * n + p] = 0.0;
            m_edge[p * n + j] = 0.0;
            m_edge[j * n + p] = 0.0;
            m_edge[c * n + j] = 1.0;
            m_edge[j * n + c] = 1.0;
        }
        // Bridge parent ↔ child.
        m_edge[p * n + c] = 1.0;
        m_edge[c * n + p] = 1.0;
        w[p * n + c] = 0.05;
        w[c * n + p] = 0.05;
        // review M15 (documented, NOT changed): after the split, the
        // parent-side entries under the CLEARED mask (m_edge[p,j] == 0 with
        // j now owned by the child) can retain their pre-move `age` values —
        // masked-out dead weight that no relaxation ever reads. The next
        // prune sweep zeroes them unconditionally (`m_edge[idx] == 0.0 ⇒
        // age = 0` both orientations), so leaving them here keeps the §6
        // structural sequence bit-identical on both backends (the GPU k_mit
        // upload path has the same behaviour).
        age[p * n + c] = 0.0;
        age[c * n + p] = 0.0;
        d[p] = 0.0;
        d[c] = 0.0;
    }
    Ok(())
}

/// §6 isolated-hidden fixpoint: returns the (ordered, deterministic) list of
/// currently-live hidden nodes with an empty M_edge row, applying the kill
/// iteratively (node i's death cannot isolate another live node: a killed node
/// has empty rows and contributes no M_edge entry that could keep another
/// node alive; the mask zeros make the fixpoint equal to the single-pass fix,
/// but iterating is cheap and keeps multi-slot cascades exact for future
/// variants). Shared so CPU + GPU agree on WHICH nodes died per call.
pub fn isolated_fixpoint(n: usize, topo_meta_mask: &mut Vec<f32>, m_edge: &[f32]) -> Vec<usize> {
    let mut dead: Vec<usize> = Vec::new();
    let mut alive = topo_meta_mask.clone();
    loop {
        let mut killed_this_round: Vec<usize> = Vec::new();
        for i in 256..n {
            if alive[i] == 0.0 {
                continue;
            }
            let isolated = (0..n).all(|j| j == i || m_edge[i * n + j] == 0.0);
            if isolated {
                killed_this_round.push(i);
            }
        }
        if killed_this_round.is_empty() {
            break;
        }
        for i in killed_this_round {
            if alive[i] == 1.0 {
                alive[i] = 0.0;
                dead.push(i);
            }
        }
    }
    *topo_meta_mask = alive;
    dead
}
