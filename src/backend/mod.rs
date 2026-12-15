//! Backend trait contract (ARCHITECTURE.md §7 — binding; Phase B binds to exactly these
//! signatures) plus the GPU dispatch shim. Phase A ships only `backend::cpu`.

pub mod cpu;
pub mod gpu;
pub mod topo_ops;

use crate::config::SimConfig;
use crate::topology::Topology;

/// Refractory charge keying, ARCHITECTURE.md §5 step 2 (`Current` is the default;
/// `Previous` is the v2.1-literal mode — documented deviation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefractoryMode {
    Current,
    Previous,
}

/// Which live state tensor `read_states` returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateSnapshot {
    Live,
    Old,
    Free,
    Clamped,
}

/// Which N×N matrix `read_matrix` returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixSnapshot {
    W,
    T,
    MEdge,
    Age,
    /// `W_eff` (review F1 parity pin: must equal `W ⊙ M_edge` at every
    /// point in time, on the GPU by incremental maintenance + the evolve-path
    /// rebuild). The CPU backend never reads `W_eff` on the relaxation path
    /// (review F13) and its field is debug-gated, so the CPU arm mirrors the
    /// masked W (bit-exact same value; in release builds the CPU's own
    /// `w_eff` buffer is stale-by-design and NOT returned).
    WEff,
}

/// Result of a `synaptogenesis_and_prune` sweep (ARCHITECTURE.md §6).
///
/// Note: `Copy` was dropped with review F5 (the additive `killed_ids` Vec);
/// no consumer relied on value-copying the report.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EvolveReport {
    /// New synaptogenesis bridges created.
    pub bridges: usize,
    /// Edges killed by age pruning (both orientations counted once, i>j).
    pub pruned_edges: usize,
    /// Hidden nodes killed (isolated) by pruning.
    pub killed_nodes: usize,
    /// Node ids behind [`Self::killed_nodes`] (review F5). The backend's
    /// prune sweep mutates its OWN `m_node` mirror (topo_ops::isolated_fixpoint
    /// / WGSL `k_iso_apply`) and zeroes killed nodes' dissonance; the engine
    /// mirrors EXACTLY these deaths into its `Topology` before the final
    /// `sync_topo` so pushed metadata stops resurrecting zombied slots
    /// (growth-capacity leak + per-evolve re-kill inflation).
    /// Empty from backends that cannot report ids yet (GPU id-readback
    /// pending) — engine behavior for those is unchanged until ids land.
    pub killed_ids: Vec<usize>,
}

/// Backend contract (binding for Phase B).
pub trait Backend: Send {
    /// Constructor runs the §4 `topology::init_graph` internally and uploads
    /// everything (graphs + freshly zeroed state tensors).
    fn build(cfg: &SimConfig, topo: &Topology, seed: u64) -> anyhow::Result<Self>
    where
        Self: Sized;

    fn n_max(&self) -> usize;
    fn num_streams(&self) -> usize;

    /// One full 12-step canonical cycle (ARCHITECTURE.md §5).
    /// `prev_inputs`: b_{t-1} per stream (refractory `Previous` mode + bookkeeping),
    /// `inputs`: b_t, `targets`: b_{t+1}, `eta_lut[b] = η/sqrt(freq[t]+0.01)`,
    /// `norm_lut[b] = 1/sqrt(freq[t]+0.05)`, `reset[b]`: TBPTT tip reset.
    /// Returns the anchors (first 256 entries) of S_free, B rows.
    fn train_step(
        &mut self,
        prev_inputs: &[u8],
        inputs: &[u8],
        targets: &[u8],
        eta_lut: &[f32],
        norm_lut: &[f32],
        reset: &[bool],
    ) -> anyhow::Result<Vec<[f32; 256]>>;

    /// Inference-only cycle: §5 steps 1–6 (state stays free; no nudging, no learning).
    fn infer_step(&mut self, inputs: &[u8], reset: &[bool]) -> anyhow::Result<Vec<[f32; 256]>>;

    /// Mitosis edge re-parenting (§6); metadata (cooldown/D/decay mutation) is done
    /// engine-side in `Topology`, then synced back with `sync_topo`.
    fn apply_mitosis(&mut self, pairs: &[(u32, u32)]) -> anyhow::Result<()>;

    /// Synaptogenesis + age pruning sweep (§6); also `age += 1` bookkeeping here.
    /// Returns counts so the engine can refresh its `Topology` and `sync_topo`.
    fn synaptogenesis_and_prune(&mut self, p: &crate::config::EvolveParams)
        -> anyhow::Result<EvolveReport>;

    /// Push updated CPU-resident node metadata into the backend.
    fn sync_topo(&mut self, topo: &Topology) -> anyhow::Result<()>;

    /// Pull the live dissonance vector (N) for engine-side candidate selection.
    fn read_dissonance(&mut self) -> anyhow::Result<Vec<f32>>;

    // ---- debug / parity (cheap: used by tests and once per evolve) ----
    /// Read a state tensor (B×N flattened, row-major).
    fn read_states(&mut self, w: StateSnapshot) -> anyhow::Result<Vec<f32>>;
    /// Read an N×N matrix (flattened, row-major).
    fn read_matrix(&mut self, w: MatrixSnapshot) -> anyhow::Result<Vec<f32>>;

    // ---- Phase-C checkpoint hook (ARCHITECTURE.md §13; defaulted, opt-in) ----
    /// Full-state checkpoint I/O for `train --save/--load` (§13). Returns
    /// `None` for backends that cannot serialize *resumable* state (e.g. the
    /// GPU backend, whose buffers go through upload-based structural ops);
    /// such backends still get snapshot-format checkpoints written through
    /// the `read_*` accessors above. The §7 trait contract is unchanged.
    fn as_checkpoint_io(&mut self) -> Option<&mut dyn crate::checkpoint::CheckpointIo> {
        None
    }
}

/// Instantiate a backend by name.
///
/// * `"cpu"` — the reference backend (Phase A, bit-exact ground truth).
/// * `"gpu"` — WebGPU backend (Phase B); requires a usable adapter, otherwise
///   returns the structured "no adapter" error (main.rs prints the
///   `--backend cpu` hint).
/// * `"auto"` — try GPU first; on any adapter/acquire failure fall back to CPU
///   with an `eprintln!` warning (never fails the run).
pub fn instantiate(
    cfg: &SimConfig,
    topo: &Topology,
    seed: u64,
    backend: &str,
) -> anyhow::Result<Box<dyn Backend>> {
    match backend {
        "cpu" => Ok(Box::new(cpu::CpuBackend::build(cfg, topo, seed)?)),
        "gpu" => Ok(Box::new(gpu::GpuBackend::build(cfg, topo, seed)?)),
        "auto" => match gpu::GpuBackend::build(cfg, topo, seed) {
            Ok(g) => Ok(Box::new(g)),
            Err(e) => {
                eprintln!("teen3: GPU backend unavailable ({e:#}); falling back to CPU backend");
                Ok(Box::new(cpu::CpuBackend::build(cfg, topo, seed)?))
            }
        },
        other => Err(anyhow::anyhow!(
            "unknown backend '{other}' (expected cpu|gpu|auto)"
        )),
    }
}

/// Forwarding impl so `Trainer<Box<dyn Backend>>` / `Generator<Box<dyn Backend>>`
/// work for the CLI (dispatch stays a virtual call; Phase B adds one match arm
/// in [`instantiate`], nothing else changes).
impl Backend for Box<dyn Backend> {
    fn build(_cfg: &SimConfig, _topo: &Topology, _seed: u64) -> anyhow::Result<Self>
    where
        Self: Sized,
    {
        anyhow::bail!(
            "build() on Box<dyn Backend> is not supported — use backend::instantiate() to pick a concrete backend"
        )
    }
    fn n_max(&self) -> usize {
        (**self).n_max()
    }
    fn num_streams(&self) -> usize {
        (**self).num_streams()
    }
    fn train_step(
        &mut self,
        prev_inputs: &[u8],
        inputs: &[u8],
        targets: &[u8],
        eta_lut: &[f32],
        norm_lut: &[f32],
        reset: &[bool],
    ) -> anyhow::Result<Vec<[f32; 256]>> {
        (**self).train_step(prev_inputs, inputs, targets, eta_lut, norm_lut, reset)
    }
    fn infer_step(&mut self, inputs: &[u8], reset: &[bool]) -> anyhow::Result<Vec<[f32; 256]>> {
        (**self).infer_step(inputs, reset)
    }
    fn apply_mitosis(&mut self, pairs: &[(u32, u32)]) -> anyhow::Result<()> {
        (**self).apply_mitosis(pairs)
    }
    fn synaptogenesis_and_prune(
        &mut self,
        p: &crate::config::EvolveParams,
    ) -> anyhow::Result<EvolveReport> {
        (**self).synaptogenesis_and_prune(p)
    }
    fn sync_topo(&mut self, topo: &Topology) -> anyhow::Result<()> {
        (**self).sync_topo(topo)
    }
    fn read_dissonance(&mut self) -> anyhow::Result<Vec<f32>> {
        (**self).read_dissonance()
    }
    fn read_states(&mut self, w: StateSnapshot) -> anyhow::Result<Vec<f32>> {
        (**self).read_states(w)
    }
    fn read_matrix(&mut self, w: MatrixSnapshot) -> anyhow::Result<Vec<f32>> {
        (**self).read_matrix(w)
    }
    fn as_checkpoint_io(&mut self) -> Option<&mut dyn crate::checkpoint::CheckpointIo> {
        (**self).as_checkpoint_io()
    }
}

#[cfg(test)]
mod contract_tests {
    /// The splitmix32 chain in `topo_ops` must be the *bit-exact* mirror of
    /// the WGSL `fn splitmix32` (src/backend/shaders/teen3.wgsl) — the Phase B
    /// synaptogenesis contract. WGSL has no u64, hence 32-bit.
    ///
    /// The second (inline, expansion-style) implementation in `expect_eq`
    /// spells the three rounds out without helper-call indirection; a
    /// regression editing either side shows up as a mismatch.
    #[test]
    fn splitmix32_gate_matches_wgsl_chain() {
        for i in [0u32, 1, 42, 255, 256, 0xDEAD_BEEF, 0xFFFF_FFFF] {
            for j in [0u32, 7, 1000, 0x1234_5678] {
                for salt in [0u32, 1, 3, 0x9E37_79B9] {
                    let chain = super::topo_ops::syn_gate_hash32(i, j, salt) & 0x7FFF_FFFF;
                    expect_eq(chain, i, j, salt);
                }
            }
        }
    }

    // Expansion-form reference: three splitmix32 rounds over (i, ^j, ^salt).
    fn expect_eq(chain: u32, i: u32, j: u32, salt: u32) {
        fn sm32(z0: u32) -> u32 {
            let mut z = z0.wrapping_add(0x9E37_79B9);
            z = (z ^ (z >> 16)).wrapping_mul(0x85EB_CA6B);
            z = (z ^ (z >> 13)).wrapping_mul(0xC2B2_AE35);
            z ^ (z >> 16)
        }
        let z = sm32(sm32(sm32(i) ^ j) ^ salt) & 0x7FFF_FFFF;
        assert_eq!(chain, z, "i={i} j={j} salt={salt}");
    }

    /// The WGSL module must be naga-parseable AND naga-validate (all 19 entry
    /// points) — this runs WITHOUT any GPU adapter, so WGSL syntax/type errors
    /// fail the test suite even on adapter-less CI machines (where the GPU
    /// runtime tests skip gracefully). Mirrors the build-time check in
    /// `gpu::validate_wgsl_module`.
    #[test]
    fn wgsl_module_validates() {
        crate::backend::gpu::validate_wgsl_module().unwrap();
    }
}
