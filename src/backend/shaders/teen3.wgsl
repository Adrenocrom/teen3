// ============================================================================
// teen3.wgsl — TEEN-UTF8 GPU compute kernels (Phase B, wgpu 24 / WGSL).
//
// One module, 19 entry points (23 dispatch slots in gpu.rs — the tiled GEMM
// and the copy kernel each serve several slots via the uniform `mode` flag or
// the attached buffers). Loaded via `include_str!` from backend/gpu.rs;
// parse+validate is also run through naga at build time so WGSL errors
// surface as anyhow diagnostics (and as a plain unit test on adapter-less
// machines).
//
// Conventions
// -----------
// * All state matrices are f32 storage buffers, flat row-major, index
//   `[i*N + j]` for N×N tensors and `[b*N + i]` for B×N tensors — exactly the
//   CPU backend's layout (ARCHITECTURE.md §3).
// * Every entry point takes a 64-byte uniform `Sim` block at binding 0, bound
//   with a DYNAMIC offset into a 23×256-byte params buffer (NUM_KERNELS = 23
//   dispatch slots; WebGPU fixes the uniform offset alignment at 256, so only
//   the first 64 bytes of each slot carry the Sim payload — the rest is
//   padding).
// * `node_meta` [0..N) = m_node, [N..2N) = bias (pinned 0.0, spec has no bias
//   learning rule), [2N..3N) = base_decay.
// * Byte-packed input buffers: inputs8/prev8/targets8 hold one u8 per stream
//   packed little-endian into u32 words (4 bytes per word — the Rust packer
//   `pack_bytes`/`pack_bits` in gpu.rs matches exactly; 8 bytes per word
//   would be WRONG and silently break parity, so do not "fix" the kernel
//   extraction to match a stale comment). reset32 holds one bit per stream.
// * W_eff invariant (review F1): `W_eff == W` at every write site — kept
//   incrementally by `k_hebb_apply_w` (Hebbian writes) and `k_prune` (kill
//   zero sites), with a full `k_w_eff` rebuild as the authority after every
//   structural mutation (evolve path after prune/kill — review F2 guarantees
//   its uniform slot is STAGED — and after the mitosis patch uploads). With
//   invariant 3 (`W ⊙ ¬M_edge == 0`) this is well-defined for every
//   well-formed state.
// * ALL storage bindings are declared `read_write` so ONE shared bind-group
//   layout covers every entry point; kernels that only read a buffer simply
//   never store to it. This sacrifices the read-only fast path in exchange
//   for a single pipeline-layout/pipeline-cache shared by all entry points
//   (documented in IMPL_NOTES.md Phase B).
// * WGSL has no u64: deterministic decisions that the CPU makes with
//   splitmix64 (mitosis split) stay CPU-side (the structural tensors are read
//   back in ONE batched submit and patched in Rust through the SHARED
//   `topo_ops::mitosis_apply` — the per-pair split decisions are sequential
//   in the mask state, so one concurrent device dispatch cannot reproduce
//   them bit-exactly); the synaptogenesis gate uses
//   a 32-bit splitmix32 chain mirrored bit-exactly in `backend::topo_ops`
//   (documented in IMPL_NOTES.md Phase B).
// * GEMM kernels are classic 16×16 tiled, 256 threads per workgroup
//   (16×16), workgroup-memory staging, bounds-checked loads/stores; element
//   activation/lifetime math is separate kernels (never fused into the GEMM).
//   The K-reduction accumulates strictly in ascending k order so the f32
//   summation order matches the CPU's (reduction-order difference is
//   therefore zero; only transcendental ulp differences remain, covered by
//   the 2e-3 parity tolerance).
// ============================================================================

struct Sim {
    n: u32,        // N = n_max (including the 256 byte anchors)
    b: u32,        // B = batch (number of streams)
    iters: u32,    // kernel-dependent iteration/loop count (K, B, ...)
    mode: u32,     // kernel-dependent mode flag
    f0: f32,       // kernel-dependent scalar (lambda/beta/1B/theta/thresholds)
    f1: f32,       // kernel-dependent scalar (weak_t / ...)
    f2: f32,       // kernel-dependent scalar
    f3: f32,       // kernel-dependent scalar
    i0: u32,       // kernel-dependent int (e.g. synaptogenesis salt / pair count)
    i1: u32,       // kernel-dependent int (e.g. synaptogenesis u31 threshold)
    i2: u32,
    i3: u32,       // kernel-dependent int (e.g. age_max)
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
};

@group(0) @binding(0) var<uniform> sim: Sim;

const TILE: u32 = 16u;

/// signum for finite f32: sign BIT decides (matches Rust's `f32::signum`,
/// which maps +0.0 → +1.0 and −0.0 → −1.0).
fn sgn31(x: f32) -> f32 {
    return select(1.0, -1.0, (bitcast<u32>(x) >> 31u) == 1u);
}

/// TEEN tanh — parity-grade hyperbolic tangent (WGSL side).
///
/// Rust's `f32::tanh` (libm tanhf, Phase A ground truth, UNTOUCHED) vs the
/// compiler's WGSL `tanh` (naga lowers it via `exp`, which catastrophically
/// cancels for small |x|: tanh(±1e-8-args) comes back with ±1e-7 noise, and
/// the §5 nudge branch `S_free > 0` amplifies such noise into ±0.1 jumps —
/// see IMPL_NOTES.md Phase B "tanh parity"). This implementation:
///   * |x| == 0      → ±0.0 preserved exactly (the CPU's tanhf(±0) = ±0);
///   * |x| < 0.35    → odd-power Taylor series of tanh (Horner in x², terms
///     through x¹³): truncation ≈ 2e-10 at 0.35 and effectively exact for
///     tiny arguments, so exact-cancellation dots stay exactly zero on both
///     sides and near-zero states agree to ~1 ulp;
///   * 0.35 ≤ |x| < 9.011 → cancellation-free `1 − 2/(exp(2x)+1)`
///     (exp(2x) ≥ 2 here, so no cancellation);
///   * |x| ≥ 9.011   → ±1.0 exactly (2·exp(−18.022) < 0.5 ulp of 1.0, so
///     correctly-rounded tanhf returns exactly ±1 there too).
/// The relaxation map is contractive (dS⁺/dS = −λ·sech² ∈ (−0.16, 0)), so
/// sub-ulp tanh noise shrinks per iteration unless it flips a branch
/// decision; with this formulation branch flips need S_free within ~2 ulp of
/// exactly zero (measured ≈ 1e-4 probability per 320-node run — IMPL_NOTES).
fn teen3_tanh(x: f32) -> f32 {
    let ax = abs(x);
    if (ax == 0.0) { return x; }
    if (ax >= 9.011) {
        return select(-1.0, 1.0, x > 0.0);
    }
    if (ax < 0.35) {
        // tanh(x) = x · Σ_k c_k·s^k (odd powers via s = x²), Horner:
        // 1 − s/3 + 2s²/15 − 17s³/315 + 62s⁴/2835
        //   − 1382s⁵/155925 + 21844s⁶/6081075
        var p = 21844.0 / 6081075.0;
        p = p * x * x - 1382.0 / 155925.0;
        p = p * x * x + 62.0 / 2835.0;
        p = p * x * x - 17.0 / 315.0;
        p = p * x * x + 2.0 / 15.0;
        p = p * x * x - 1.0 / 3.0;
        p = p * x * x + 1.0;
        return x * p;
    }
    let e = exp(2.0 * x);
    return 1.0 - 2.0 / (e + 1.0);
}

/// 32-bit splitmix32 — bit-exact mirror of `backend::topo_ops::splitmix32`
/// (WGSL has no u64; IMPL_NOTES.md Phase B).
fn splitmix32(x0: u32) -> u32 {
    var z = x0 + 0x9E3779B9u;
    z = (z ^ (z >> 16u)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13u)) * 0xC2B2AE35u;
    return z ^ (z >> 16u);
}

// ---------------------------------------------------------------------------
// k_mem_shift — §5 step 1+2: S_old = S; gated hidden decay (v2.1 Fix#5);
// anchor zeroing; refractory update (mode Current/Previous); TBPTT reset.
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> ms_s: array<f32>;       // B×N (in+out)
@group(0) @binding(2) var<storage, read_write> ms_sold: array<f32>;    // B×N (out)
@group(0) @binding(3) var<storage, read_write> ms_r: array<f32>;       // B×256 (in+out)
@group(0) @binding(4) var<storage, read_write> ms_meta: array<f32>;    // node_meta (3N)
@group(0) @binding(5) var<storage, read_write> ms_in: array<u32>;      // packed inputs
@group(0) @binding(6) var<storage, read_write> ms_prev: array<u32>;    // packed prev inputs
@group(0) @binding(7) var<storage, read_write> ms_reset: array<u32>;   // packed reset bits

@compute @workgroup_size(256)
fn k_mem_shift(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sim.n;
    let idx = gid.x;
    let bb = gid.y;
    if (idx >= n) || (bb >= sim.b) { return; }
    let brow = bb * n;
    let rflag = ((ms_reset[bb >> 5u] >> (bb & 31u)) & 1u) == 1u;
    // step 1: S_old = S (reset streams contribute 0 exactly like the CPU).
    let so_raw = ms_s[brow + idx];
    let so = select(so_raw, 0.0, rflag);
    ms_sold[brow + idx] = so;
    if (idx < 256u) {
        // anchors: unconditionally zeroed each cycle (CPU step 2).
        ms_s[brow + idx] = 0.0;
        // refractory on R: TBPTT reset zeroes first, then the charge happens
        // for EVERY stream (the CPU zeroes R then unconditionally charges).
        let ridx = bb * 256u + idx;
        let rold = select(ms_r[ridx], 0.0, rflag);
        let key = select(
            ((ms_prev[bb >> 2u] >> ((bb & 3u) << 3u)) & 0xFFu),
            ((ms_in[bb >> 2u] >> ((bb & 3u) << 3u)) & 0xFFu),
            sim.mode == 0u);
        let add = select(0.0, 0.4, idx == key);
        ms_r[ridx] = 0.5 * rold + add;
    } else {
        // gated decay on hidden columns ⊙ m_node (dead slots → 0 exactly).
        let alpha = ms_meta[2u * n + idx];
        let alive = ms_meta[idx];
        let a_eff = alpha + (1.0 - alpha) * so * so * 0.5;
        ms_s[brow + idx] = alive * (a_eff * so);
    }
}

// ---------------------------------------------------------------------------
// k_clamp_in — §5 step 3: S[b, inputs[b]] = 1.0.
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> ci_s: array<f32>;
@group(0) @binding(2) var<storage, read_write> ci_in: array<u32>;

@compute @workgroup_size(256)
fn k_clamp_in(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bb = gid.x;
    if (bb >= sim.b) { return; }
    let key = ((ci_in[bb >> 2u] >> ((bb & 3u) << 3u)) & 0xFFu);
    ci_s[bb * sim.n + key] = 1.0;
}

// ---------------------------------------------------------------------------
// k_gemm — tiled 16×16 GEMM, 256 threads/workgroup.
//   mode 0: C[row,col] = Σ_k A[row,k]·B[k,col]   rows=B, kk=N, cols=N
//           → I_time = S_old @ T ; dot = S @ W_eff. Scale f0 (1.0).
//   mode 1: C[i,j] = f0 · Σ_k A[k,i]·B[k,j]      rows=N, kk=B, cols=N
//           → DT = G3ᵀ @ G4 and C = (1/B)·S_oldᵀ @ S_clamped.
//   The K-reduction accumulates strictly in ascending k order, so the f32
//   summation order matches the CPU's.
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> gm_a: array<f32>;
@group(0) @binding(2) var<storage, read_write> gm_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> gm_c: array<f32>;

var<workgroup> gm_ta: array<f32, 256u>;
var<workgroup> gm_tb: array<f32, 256u>;

@compute @workgroup_size(16, 16)
fn k_gemm(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let cols = sim.n;
    let mode = sim.mode;
    // mode 0: C[b,i] = Σ_k A[b,k]·B[k,i]  (A = B×N state: a_idx = ar*kk+ak)
    // mode 1: C[i,j] = Σ_k A[k,i]·B[k,j]  (A read transposed from a B×N
    //         stream matrix: a_idx = ak*cols+ar; B is N×N here)
    let rows = select(cols, sim.b, mode == 0u);   // mode 0: rows = B, kk = N;   mode 1: rows = N, kk = B
    let kk = select(sim.b, cols, mode == 0u);
    let row = gid.y;
    let col = gid.x;
    let row0 = gid.y - lid.y;
    let col0 = gid.x - lid.x;
    var acc: f32 = 0.0;
    for (var k0: u32 = 0u; k0 < kk; k0 = k0 + TILE) {
        // A tile: thread (x,y) loads A[(row0+x), (k0+y)] (mode 0) or the
        // transposed A[(k0+y), (row0+x)] (mode 1). Same flat workgroup slot.
        let ar = row0 + lid.x;
        let ak = k0 + lid.y;
        let a_ok = (ar < rows) && (ak < kk);
        let a_idx = select(0u, select(ak * cols + ar, ar * kk + ak, mode == 0u), a_ok);
        gm_ta[lid.x * TILE + lid.y] = select(0.0, gm_a[a_idx], a_ok);
        // B tile: thread (x,y) loads B[(k0+x), (col0+y)].
        let bk = k0 + lid.x;
        let bc = col0 + lid.y;
        let b_ok = (bk < kk) && (bc < cols);
        let b_idx = select(0u, bk * cols + bc, b_ok);
        gm_tb[lid.x * TILE + lid.y] = select(0.0, gm_b[b_idx], b_ok);
        workgroupBarrier();
        for (var k: u32 = 0u; k < TILE; k = k + 1u) {
            // A element [row, k] lives at gm_ta[lid.y*TILE + k] in BOTH modes.
            acc = acc + gm_ta[lid.y * TILE + k] * gm_tb[k * TILE + lid.x];
        }
        workgroupBarrier();
    }
    if (row < rows) && (col < cols) {
        gm_c[row * cols + col] = acc * sim.f0;
    }
}

// ---------------------------------------------------------------------------
// k_free_act — §5 step 5 activation (all nodes), one Jacobi iteration.
//   anchor:      s==inputs ? 1.0 : tanh(bias + 0.3·dot + I_time − R − λ·s)
//   hidden:      tanh(bias + dot + I_time − λ·s) ⊙ m_node
//   In-place on S (each thread touches only its own element) and writes both
//   S and S_free (so step 6's copy is implicit in the final iteration:
//   documented in IMPL_NOTES.md Phase B).
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> fa_s: array<f32>;
@group(0) @binding(2) var<storage, read_write> fa_dot: array<f32>;
@group(0) @binding(3) var<storage, read_write> fa_it: array<f32>;
@group(0) @binding(4) var<storage, read_write> fa_r: array<f32>;
@group(0) @binding(5) var<storage, read_write> fa_meta: array<f32>;
@group(0) @binding(6) var<storage, read_write> fa_in: array<u32>;
@group(0) @binding(7) var<storage, read_write> fa_sfree: array<f32>;

@compute @workgroup_size(256)
fn k_free_act(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sim.n;
    let idx = gid.x;
    let bb = gid.y;
    if (idx >= n) || (bb >= sim.b) { return; }
    let brow = bb * n;
    let lam = sim.f0;
    if (idx < 256u) {
        let cur = fa_s[brow + idx];
        let key = ((fa_in[bb >> 2u] >> ((bb & 3u) << 3u)) & 0xFFu);
        var nv: f32;
        if (idx == key) {
            nv = 1.0;
        } else {
            let r = fa_r[bb * 256u + idx];
            // node_meta: [0..N) m_node, [N..2N) bias — anchors use BIAS here.
            nv = teen3_tanh(fa_meta[n + idx] + 0.3 * fa_dot[brow + idx] + fa_it[brow + idx] - r - lam * cur);
        }
        fa_s[brow + idx] = nv;
        fa_sfree[brow + idx] = nv;
    } else {
        let cur = fa_s[brow + idx];
        // node_meta: [0..N) m_node, [N..2N) bias, [2N..3N) base_decay.
        let nv = teen3_tanh(fa_meta[n + idx] + fa_dot[brow + idx] + fa_it[brow + idx] - lam * cur)
            * fa_meta[idx];
        fa_s[brow + idx] = nv;
        fa_sfree[brow + idx] = nv;
    }
}

// ---------------------------------------------------------------------------
// k_clamp_relax_act — §5 step 8 activation, hidden nodes ONLY, anchors held
// (untouched; the clamped input anchor stays exactly 1.0 from step 3 and the
// nudged anchors hold their nudged values — CPU parity by non-touch).
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> cr_s: array<f32>;
@group(0) @binding(2) var<storage, read_write> cr_dot: array<f32>;
@group(0) @binding(3) var<storage, read_write> cr_it: array<f32>;
@group(0) @binding(4) var<storage, read_write> cr_meta: array<f32>;

@compute @workgroup_size(256)
fn k_clamp_relax_act(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sim.n;
    let idx = gid.x;
    let bb = gid.y;
    if (idx >= n) || (bb >= sim.b) { return; }
    if (idx < 256u) { return; }
    let brow = bb * n;
    let nv = teen3_tanh(cr_meta[n + idx] + cr_dot[brow + idx] + cr_it[brow + idx] - sim.f0 * cr_s[brow + idx])
        * cr_meta[idx];
    cr_s[brow + idx] = nv;
}

// ---------------------------------------------------------------------------
// k_nudge — §5 step 7: anchor nudging towards the target byte.
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> nu_s: array<f32>;
@group(0) @binding(2) var<storage, read_write> nu_sfree: array<f32>;
@group(0) @binding(3) var<storage, read_write> nu_tgt: array<u32>;

@compute @workgroup_size(256)
fn k_nudge(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let bb = gid.y;
    if (idx >= 256u) || (bb >= sim.b) { return; }
    let sf = nu_sfree[bb * sim.n + idx];
    let beta = sim.f0;
    let tgt = ((nu_tgt[bb >> 2u] >> ((bb & 3u) << 3u)) & 0xFFu);
    let base = (1.0 - beta) * sf;
    var nv = sf;
    if (idx == tgt) {
        nv = base + beta;
    } else {
        if (sf > 0.0) { nv = base - beta; }
    }
    nu_s[bb * sim.n + idx] = nv;
}

// ---------------------------------------------------------------------------
// k_build_g — §5 step 11 row preparation:
//   G1 = √eta·S_clamped, G2 = √eta·S_free, G3 = √eta·S_old, G4 = √eta·ΔS.
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> bg_sc: array<f32>;
@group(0) @binding(2) var<storage, read_write> bg_sf: array<f32>;
@group(0) @binding(3) var<storage, read_write> bg_so: array<f32>;
@group(0) @binding(4) var<storage, read_write> bg_eta: array<f32>;   // B
@group(0) @binding(5) var<storage, read_write> bg_g1: array<f32>;
@group(0) @binding(6) var<storage, read_write> bg_g2: array<f32>;
@group(0) @binding(7) var<storage, read_write> bg_g3: array<f32>;
@group(0) @binding(8) var<storage, read_write> bg_g4: array<f32>;

@compute @workgroup_size(256)
fn k_build_g(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sim.n;
    let idx = gid.x;
    let bb = gid.y;
    if (idx >= n) || (bb >= sim.b) { return; }
    let idx1 = bb * n + idx;
    let e = sqrt(bg_eta[bb]);
    let sc = bg_sc[idx1];
    let sf = bg_sf[idx1];
    let so = bg_so[idx1];
    bg_g1[idx1] = e * sc;
    bg_g2[idx1] = e * sf;
    bg_g3[idx1] = e * so;
    bg_g4[idx1] = e * (sc - sf);
}

// ---------------------------------------------------------------------------
// k_hebb_dw — §5 step 11: DW = G1ᵀ@G1 − G2ᵀ@G2 (K = B reduction, ascending k;
// all four operand tiles staged so the CPU's per-k expression
// acc += a1·b1 − a2·b2 — i.e. G1[b,i]·G1[b,j] − G2[b,i]·G2[b,j] — is
// preserved exactly, including cancellation order).
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> hd_g1: array<f32>;
@group(0) @binding(2) var<storage, read_write> hd_g2: array<f32>;
@group(0) @binding(3) var<storage, read_write> hd_dw: array<f32>;

var<workgroup> hd_ta1: array<f32, 256u>;   // G1 A-tile:  G1[(k0+y), (i0+x)]
var<workgroup> hd_ta2: array<f32, 256u>;   // G2 A-tile:  G2[(k0+y), (i0+x)]
var<workgroup> hd_tb1: array<f32, 256u>;   // G1 B-tile:  G1[(k0+x), (j0+y)]
var<workgroup> hd_tb2: array<f32, 256u>;   // G2 B-tile:  G2[(k0+x), (j0+y)]

@compute @workgroup_size(16, 16)
fn k_hebb_dw(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n = sim.n;
    let kk = sim.b;
    let row = gid.y;
    let col = gid.x;
    let row0 = gid.y - lid.y;
    let col0 = gid.x - lid.x;
    var acc: f32 = 0.0;
    for (var k0: u32 = 0u; k0 < kk; k0 = k0 + TILE) {
        let ar = row0 + lid.x;
        let ak = k0 + lid.y;
        let a_ok = (ak < kk) && (ar < n);
        let a_idx = select(0u, ak * n + ar, a_ok);
        hd_ta1[lid.x * TILE + lid.y] = select(0.0, hd_g1[a_idx], a_ok);
        hd_ta2[lid.x * TILE + lid.y] = select(0.0, hd_g2[a_idx], a_ok);
        let bk = k0 + lid.x;
        let bc = col0 + lid.y;
        let b_ok = (bk < kk) && (bc < n);
        let b_idx = select(0u, bk * n + bc, b_ok);
        hd_tb1[lid.x * TILE + lid.y] = select(0.0, hd_g1[b_idx], b_ok);
        hd_tb2[lid.x * TILE + lid.y] = select(0.0, hd_g2[b_idx], b_ok);
        workgroupBarrier();
        for (var k: u32 = 0u; k < TILE; k = k + 1u) {
            let a1 = hd_ta1[lid.y * TILE + k];   // G1[b, i]
            let a2 = hd_ta2[lid.y * TILE + k];   // G2[b, i]
            let b1 = hd_tb1[k * TILE + lid.x];   // G1[b, j]
            let b2 = hd_tb2[k * TILE + lid.x];   // G2[b, j]
            acc = acc + (a1 * b1 - a2 * b2);
        }
        workgroupBarrier();
    }
    if (row < n) && (col < n) {
        hd_dw[row * n + col] = acc;
    }
}

// ---------------------------------------------------------------------------
// k_hebb_apply_w — §5 step 11: W += sym(DW)⊙M_edge, both orientations,
// diagonal forced 0 (i<j ownership avoids write races; invariant 1).
// W_eff is maintained INCREMENTALLY here (review F1): every masked-in write
// of W writes the same value to BOTH orientations of W_eff, at exactly the
// site/order where W is written. Invariant: W_eff == W everywhere (with
// invariant 3 — W ⊙ ¬M_edge == 0 — this equals W_eff = W ⊙ M_edge at all
// times); the evolve path additionally runs a full `k_w_eff` rebuild
// (belt-and-braces).
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> hw_w: array<f32>;
@group(0) @binding(2) var<storage, read_write> hw_dw: array<f32>;
@group(0) @binding(3) var<storage, read_write> hw_m: array<f32>;
@group(0) @binding(4) var<storage, read_write> hw_we: array<f32>;   // W_eff (F1)

@compute @workgroup_size(16, 16)
fn k_hebb_apply_w(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sim.n;
    let j = gid.x;
    let i = gid.y;
    if (i >= n) || (j >= n) { return; }
    if (i == j) {
        hw_w[i * n + j] = 0.0;
        // review F1: W_eff mirrors W (diag forced 0 as well).
        hw_we[i * n + j] = 0.0;
        return;
    }
    if (j < i) { return; }
    let idx = i * n + j;
    let binv = sim.f0;
    let d = 0.5 * (hw_dw[idx] + hw_dw[j * n + i]) * binv * hw_m[idx];
    if (d != 0.0) {
        let wv = hw_w[idx] + d;
        hw_w[idx] = wv;
        hw_w[j * n + i] = wv;
        // review F1: W_eff gets the SAME value at BOTH orientations, exactly
        // where/when W is written (W_eff is symmetric like W, diag 0).
        hw_we[idx] = wv;
        hw_we[j * n + i] = wv;
    }
}

// ---------------------------------------------------------------------------
// k_hebb_apply_t — §5 step 11: T += DT⊙M_edge (directed; diagonal forced 0).
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> ht_t: array<f32>;
@group(0) @binding(2) var<storage, read_write> ht_dt: array<f32>;
@group(0) @binding(3) var<storage, read_write> ht_m: array<f32>;

@compute @workgroup_size(16, 16)
fn k_hebb_apply_t(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sim.n;
    let j = gid.x;
    let i = gid.y;
    if (i >= n) || (j >= n) { return; }
    let id = i * n + j;
    if (i == j) {
        ht_t[id] = 0.0;
        return;
    }
    let d = ht_dt[id] * sim.f0 * ht_m[id];
    if (d != 0.0) {
        ht_t[id] = ht_t[id] + d;
    }
}

// ---------------------------------------------------------------------------
// k_dissonance — §5 step 10: D[i] = 0.95·D[i] + (1/B)·Σ_b |ΔS|·norm_lut[b].
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> di_sc: array<f32>;
@group(0) @binding(2) var<storage, read_write> di_sf: array<f32>;
@group(0) @binding(3) var<storage, read_write> di_norm: array<f32>;   // B
@group(0) @binding(4) var<storage, read_write> di_d: array<f32>;      // N

@compute @workgroup_size(256)
fn k_dissonance(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sim.n;
    let i = gid.x;
    if (i >= n) { return; }
    let bcount = sim.iters;
    var acc: f32 = 0.0;
    for (var bb: u32 = 0u; bb < bcount; bb = bb + 1u) {
        let idx = bb * n + i;
        acc = acc + abs(di_sc[idx] - di_sf[idx]) * di_norm[bb];
    }
    di_d[i] = 0.95 * di_d[i] + acc / f32(bcount);
}

// ---------------------------------------------------------------------------
// k_synapto_decide — §6 synaptogenesis decision pass (against the PRE-call
// mask): |C[i,j]| > θ_corr ∧ M_edge==0 ∧ live pair ∧ i≠j ∧ splitmix32 hash
// gate (u31 < threshold, mirror of backend::topo_ops).
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> sd_c: array<f32>;
@group(0) @binding(2) var<storage, read_write> sd_m: array<f32>;
@group(0) @binding(3) var<storage, read_write> sd_meta: array<f32>;
@group(0) @binding(4) var<storage, read_write> sd_dec: array<u32>;  // N×N

@compute @workgroup_size(16, 16)
fn k_synapto_decide(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sim.n;
    let j = gid.x;
    let i = gid.y;
    if (i >= n) || (j >= n) { return; }
    var dec: u32 = 0u;
    if (i != j) && (sd_meta[i] == 1.0) && (sd_meta[j] == 1.0) && (sd_m[i * n + j] == 0.0) {
        let cij = sd_c[i * n + j];
        if (abs(cij) > sim.f0) {
            var x: u32 = splitmix32(i);
            x = splitmix32(x ^ j);
            x = splitmix32(x ^ sim.i0);
            let u31 = x & 0x7FFFFFFFu;
            if (u31 < sim.i1) { dec = 1u; }
        }
    }
    sd_dec[i * n + j] = dec;
}

// ---------------------------------------------------------------------------
// k_synapto_apply — §6 bridge application (batch, decisions pre-computed so
// both orientations use the pre-call mask exactly like the CPU): per
// unordered pair, M_edge both orientations 1, directed traces
// T[j,i] = 0.01·sign(C[j,i]) per decided orientation; W stays 0.
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> sa_c: array<f32>;
@group(0) @binding(2) var<storage, read_write> sa_dec: array<u32>;
@group(0) @binding(3) var<storage, read_write> sa_m: array<f32>;
@group(0) @binding(4) var<storage, read_write> sa_t: array<f32>;
@group(0) @binding(5) var<storage, read_write> sa_cnt: array<atomic<u32>>;

@compute @workgroup_size(16, 16)
fn k_synapto_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sim.n;
    let j = gid.x;
    let i = gid.y;
    if (i >= n) || (j >= n) || (i >= j) { return; }
    let d1 = sa_dec[i * n + j];
    let d2 = sa_dec[j * n + i];
    if (d1 == 1u) || (d2 == 1u) {
        sa_m[i * n + j] = 1.0;
        sa_m[j * n + i] = 1.0;
        if (d1 == 1u) {
            sa_t[j * n + i] = 0.01 * sgn31(sa_c[j * n + i]);
        }
        if (d2 == 1u) {
            sa_t[i * n + j] = 0.01 * sgn31(sa_c[i * n + j]);
        }
        atomicAdd(&sa_cnt[0], 1u);
    }
}

// ---------------------------------------------------------------------------
// k_prune — §6 age pruning: weak = |W|<weak_w ∧ |T|<weak_t ∧ M_edge==1 (i<j
// orientation only); age = (age+1)·weak else 0 (mirrored to both
// orientations); kill above age_max (mask cleared, W/T/age zeroed both
// orientations, counted once per unordered pair). W_eff is zeroed at the
// same kill sites as W (review F1 incremental maintenance; the full
// `k_w_eff` rebuild follows later in the same evolve encoder anyway).
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> pr_w: array<f32>;
@group(0) @binding(2) var<storage, read_write> pr_t: array<f32>;
@group(0) @binding(3) var<storage, read_write> pr_m: array<f32>;
@group(0) @binding(4) var<storage, read_write> pr_age: array<f32>;
@group(0) @binding(5) var<storage, read_write> pr_cnt: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> pr_we: array<f32>;   // W_eff (F1)

@compute @workgroup_size(16, 16)
fn k_prune(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sim.n;
    let j = gid.x;
    let i = gid.y;
    if (i >= n) || (j >= n) { return; }
    if (i == j) {
        pr_age[i * n + i] = 0.0;
        return;
    }
    if (j < i) { return; }
    let idx = i * n + j;
    let idxr = j * n + i;
    if (pr_m[idx] == 0.0) {
        pr_age[idx] = 0.0;
        pr_age[idxr] = 0.0;
        return;
    }
    let weak = (abs(pr_w[idx]) < sim.f0) && (abs(pr_t[idx]) < sim.f1);
    var age = pr_age[idx] + 1.0;
    if (weak == false) { age = 0.0; }
    pr_age[idx] = age;
    pr_age[idxr] = age;
    if (age > f32(sim.i3)) {
        pr_m[idx] = 0.0;
        pr_m[idxr] = 0.0;
        pr_w[idx] = 0.0;
        pr_w[idxr] = 0.0;
        pr_t[idx] = 0.0;
        pr_t[idxr] = 0.0;
        pr_age[idx] = 0.0;
        pr_age[idxr] = 0.0;
        // review F1: W_eff dies together with W, both orientations.
        pr_we[idx] = 0.0;
        pr_we[idxr] = 0.0;
        atomicAdd(&pr_cnt[1], 1u);
    }
}

// ---------------------------------------------------------------------------
// k_iso_decide — §6 isolated-hidden detection (fixpoint pass; see
// IMPL_NOTES.md Phase B for the CPU-sweep vs GPU-fixpoint deviation note).
// Decision semantics are the CPU's short-circuiting `.all()` exactly: the
// verdict depends only on whether ANY live edge entry exists in the row
// (`j == i || m_edge[i*n+j] == 0.0` for all j). review F12: a full-row OR
// accumulation (no divergent `break`; WGSL-safe) yields the identical result
// while reading every column unconditionally.
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> is_m: array<f32>;
@group(0) @binding(2) var<storage, read_write> is_meta: array<f32>;
@group(0) @binding(3) var<storage, read_write> is_dec: array<u32>;   // N

@compute @workgroup_size(256)
fn k_iso_decide(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sim.n;
    let i = gid.x;
    if (i >= n) { return; }
    var dec: u32 = 0u;
    if (i >= 256u) && (i < n) && (is_meta[i] == 1.0) {
        // review F12: row-OR scan (parity-identical to the CPU's `.all()`
        // predicate; no early exit / no cross-lane break in WGSL).
        var any_alive = false;
        for (var j: u32 = 0u; j < n; j = j + 1u) {
            if ((j != i) && (is_m[i * n + j] != 0.0)) { any_alive = true; }
        }
        if (any_alive == false) { dec = 1u; }
    }
    is_dec[i] = dec;
}

// ---------------------------------------------------------------------------
// k_iso_apply — §6 isolated-hidden kill: m_node=0, D=0, rows/cols of
// W/T/M_edge/age zeroed both orientations, counted once per node. The
// row/column double-write at the four (i,i) corner cells writes the SAME
// value 0.0 twice (M12: benign single-valued overlap — no atomicity issue,
// the value written is identical). `W_eff` is corrected by the `k_w_eff`
// rebuild that always follows this kernel in the same evolve encoder
// (review F2 staging; the row+col write pattern would need a 9th storage
// binding, beyond WebGPU's portable max of 8 — hence the rebuild here).
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> ia_dec: array<u32>;
@group(0) @binding(2) var<storage, read_write> ia_meta: array<f32>;
@group(0) @binding(3) var<storage, read_write> ia_d: array<f32>;
@group(0) @binding(4) var<storage, read_write> ia_w: array<f32>;
@group(0) @binding(5) var<storage, read_write> ia_t: array<f32>;
@group(0) @binding(6) var<storage, read_write> ia_m: array<f32>;
@group(0) @binding(7) var<storage, read_write> ia_age: array<f32>;
@group(0) @binding(8) var<storage, read_write> ia_cnt: array<atomic<u32>>;

@compute @workgroup_size(256)
fn k_iso_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sim.n;
    let i = gid.x;
    if (i >= n) { return; }
    if (ia_dec[i] != 1u) { return; }
    ia_meta[i] = 0.0;
    ia_d[i] = 0.0;
    for (var j: u32 = 0u; j < n; j = j + 1u) {
        ia_w[i * n + j] = 0.0;
        ia_w[j * n + i] = 0.0;
        ia_t[i * n + j] = 0.0;
        ia_t[j * n + i] = 0.0;
        ia_m[i * n + j] = 0.0;
        ia_m[j * n + i] = 0.0;
        ia_age[i * n + j] = 0.0;
        ia_age[j * n + i] = 0.0;
    }
    atomicAdd(&ia_cnt[2], 1u);
}

// ---------------------------------------------------------------------------
// k_w_eff — W_eff = W ⊙ M_edge (full rebuild: after init and after every
// mutation — the authority on top of the incremental F1 maintenance inside
// k_hebb_apply_w / k_prune, and the direct consequence of the mitosis
// uploads; note the SIM.slice must be STAGED before dispatch (uniform n≠0),
// which the evolve path guarantees via `stage_sim(Kernel::WEff, ...)` —
// review F2).
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> we_w: array<f32>;
@group(0) @binding(2) var<storage, read_write> we_m: array<f32>;
@group(0) @binding(3) var<storage, read_write> we_out: array<f32>;

@compute @workgroup_size(16, 16)
fn k_w_eff(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sim.n;
    let j = gid.x;
    let i = gid.y;
    if (i >= n) || (j >= n) { return; }
    let id = i * n + j;
    we_out[id] = we_w[id] * we_m[id];
}

// ---------------------------------------------------------------------------
// k_copy — elementwise copy (used for §5 steps 9/12: S_clamped = S, and as
// the u32 staging-block upload target of the mitosis decision bits).
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> cp_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> cp_dst: array<f32>;

@compute @workgroup_size(256)
fn k_copy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sim.n;
    let j = gid.x;
    let i = gid.y;
    if (i >= sim.b) || (j >= n) { return; }
    cp_dst[i * n + j] = cp_src[i * n + j];
}

// ---------------------------------------------------------------------------
// k_readout_gather — packs the first 256 (anchor) entries of S_free into a
// B×256 u32 buffer (f32 bit patterns) for one cheap CPU readback per step.
// ---------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> rg_sf: array<f32>;
@group(0) @binding(2) var<storage, read_write> rg_out: array<u32>;   // B×256

@compute @workgroup_size(256)
fn k_readout_gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let bb = gid.y;
    if (idx >= 256u) || (bb >= sim.b) { return; }
    rg_out[bb * 256u + idx] = bitcast<u32>(rg_sf[bb * sim.n + idx]);
}
