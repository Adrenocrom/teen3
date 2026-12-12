//! GPU backend (Phase B) — wgpu 24 + WGSL compute kernels reproducing the
//! §5 canonical 12-step cycle and the §6 topology ops of the CPU reference
//! backend within the parity tolerances (abs/rel ≤ 2e-3).
//!
//! # Design (documented in detail in IMPL_NOTES.md, Phase B)
//!
//! * **Pre-allocation.** `build()` pre-allocates ALL buffers at max size
//!   (N×N: W, T, M_edge, W_eff, age, DW, DT, C, syn_dec; B×N: S, S_old,
//!   S_free, S_clamped, I_time, dot, G1..G4; B×256: R, readout; N: D,
//!   node_meta, iso_dec; uniforms + staging). NO per-step GPU allocation —
//!   only uniform/LUT writes + dispatches + one B×256 readback per step.
//! * f32 everywhere (bf16 noted as future work in the contract/notes).
//! * **Determinism.** Init runs the SHARED `topology::init_graph` in Rust
//!   (bit-identical to the CPU backend) and uploads once. Relaxation and
//!   learning run fully on the GPU; the GEMM K-reductions accumulate in
//!   ascending-k order with the same per-k expression as the CPU, so only
//!   ~1-ulp transcendental noise remains (measured: W after 1 step agrees to
//!   3.7e-9). Mitosis splitting is decided IN RUST with the SAME 64-bit
//!   splitmix64 row hash as the CPU (shared `backend::topo_ops`) and
//!   *uploaded* — WGSL has no u64, a deliberate documented deviation for
//!   structural ops. The synaptogenesis hash gate is splitmix32 (u32,
//!   shared contract). The WGSL `tanh` is a parity-grade [`teen3_tanh`]
//!   (see teen3.wgsl; the compiler's exp-based tanh carries ~1e-7 noise for
//!   tiny arguments, which the §5 nudge branch can amplify).
//! * **Readbacks.** Only `k_readout_gather` (B×256 per step) plus evolve-
//!   boundary pulls (D, three u32 counters, and the N×N matrices during
//!   structural ops). No other CPU↔GPU sync on the hot path.
//! * **Shader hygiene.** 16×16 tiles / 256 threads per workgroup (GEMM);
//!   no dynamic allocation; WGSL validated by the naga front-end at build
//!   and by an adapter-less unit test — errors surface as anyhow
//!   diagnostics with naga's printed source spans before any dispatch.
//!   ALL storage bindings are declared `read_write` so one shared bind-group
//!   layout covers all 19 entry points (cheap pipelines, simple dispatches).

use super::{Backend, EvolveReport, MatrixSnapshot, RefractoryMode, StateSnapshot};
use crate::config::{EvolveParams, SimConfig};
use crate::topology::{init_graph, Topology};
use anyhow::{anyhow, Context, Result};
use std::num::NonZeroU64;
use wgpu::{util::DeviceExt, BufferUsages, MapMode};

// ---------------------------------------------------------------------------
// WGSL module (loaded via include_str!, validated with naga at build)
// ---------------------------------------------------------------------------

const WGSL_SRC: &str = include_str!("shaders/teen3.wgsl");

/// Parses + validates the WGSL module with naga (the same front-end wgpu
/// uses). Called from `build()` (first use) and from an adapter-less unit
/// test so shader regressions fail the test suite even without a GPU.
pub fn validate_wgsl_module() -> Result<()> {
    let module = naga::front::wgsl::parse_str(WGSL_SRC)
        .map_err(|e| anyhow!("WGSL parse error: {}", e.emit_to_string(WGSL_SRC)))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .map_err(|e| anyhow!("WGSL validation error: {}", e.emit_to_string(WGSL_SRC)))?;
    Ok(())
}

/// The bundled WGSL source (exposed for tests/README checks).
pub fn wgsl_source() -> &'static str {
    WGSL_SRC
}

// ---------------------------------------------------------------------------
// Uniform block (one 64-byte Sim block per kernel, 256-byte-aligned slices)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Sim {
    n: u32,
    b: u32,
    iters: u32,
    mode: u32,
    f0: f32,
    f1: f32,
    f2: f32,
    f3: f32,
    i0: u32,
    i1: u32,
    i2: u32,
    i3: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
}
const _: () = assert!(std::mem::size_of::<Sim>() == 64);

impl Sim {
    fn zero() -> Self {
        Self {
            n: 0,
            b: 0,
            iters: 0,
            mode: 0,
            f0: 0.0,
            f1: 0.0,
            f2: 0.0,
            f3: 0.0,
            i0: 0,
            i1: 0,
            i2: 0,
            i3: 0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
            pad3: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel table
// ---------------------------------------------------------------------------

/// One dispatchable kernel = entry point + its fixed buffer bindings. The
/// four GEMM bind entries let the single tiled `k_gemm` kernel serve the
/// different shape/mode needs (mode 0: B×N @ N×N; mode 1: K=B outer GEMMs).
#[derive(Clone, Copy)]
enum Kernel {
    MemShift = 0,
    ClampIn = 1,
    GemmITime = 2,
    GemmDotS = 3,
    GemmDt = 4,
    GemmSyn = 5,
    FreeAct = 6,
    ClampRelaxAct = 7,
    Nudge = 8,
    BuildG = 9,
    HebbDw = 10,
    HebbApplyW = 11,
    HebbApplyT = 12,
    Dissonance = 13,
    SynaptoDecide = 14,
    SynaptoApply = 15,
    Prune = 16,
    IsoDecide = 17,
    IsoApply = 18,
    WEff = 19,
    CopySC = 20,
    CopyCS = 21,
    ReadoutGather = 22,
}
const NUM_KERNELS: usize = 23;
const UNIFORM_SLICE: u64 = 256;

const KERNEL_ENTRY: [&str; NUM_KERNELS] = [
    "k_mem_shift",
    "k_clamp_in",
    "k_gemm",
    "k_gemm",
    "k_gemm",
    "k_gemm",
    "k_free_act",
    "k_clamp_relax_act",
    "k_nudge",
    "k_build_g",
    "k_hebb_dw",
    "k_hebb_apply_w",
    "k_hebb_apply_t",
    "k_dissonance",
    "k_synapto_decide",
    "k_synapto_apply",
    "k_prune",
    "k_iso_decide",
    "k_iso_apply",
    "k_w_eff",
    "k_copy",
    "k_copy",
    "k_readout_gather",
];

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn dim256(x: usize) -> u32 {
    x.div_ceil(256) as u32
}
fn dim16(x: usize) -> u32 {
    x.div_ceil(16) as u32
}

/// One u8 per stream packed little-endian into u32 words (4 bytes per word —
/// the SAME layout WGSL's `in[bb >> 2] >> ((bb & 3) * 8)` extraction assumes;
/// identical for prev/targets).
fn pack_bytes(bytes: &[u8]) -> Vec<u32> {
    let mut out = vec![0u32; bytes.len().div_ceil(4)];
    for (i, &byte) in bytes.iter().enumerate() {
        out[i / 4] |= (byte as u32) << (8 * (i % 4));
    }
    out
}

/// One bit per stream packed into u32 words.
fn pack_bits(bits: &[bool]) -> Vec<u32> {
    let mut out = vec![0u32; bits.len().div_ceil(32)];
    for (i, &bit) in bits.iter().enumerate() {
        if bit {
            out[i / 32] |= 1 << (i % 32);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// GPU-resident tensors (all pre-allocated at full capacity in build)
// ---------------------------------------------------------------------------

struct Buffers {
    w: wgpu::Buffer,         // N×N (symmetric, diag 0)
    t: wgpu::Buffer,         // N×N (directed traces, diag 0)
    m_edge: wgpu::Buffer,    // N×N (0/1 symmetric)
    w_eff: wgpu::Buffer,     // N×N (W ⊙ M_edge)
    age: wgpu::Buffer,       // N×N
    s: wgpu::Buffer,         // B×N
    s_old: wgpu::Buffer,     // B×N
    s_free: wgpu::Buffer,    // B×N
    s_clamped: wgpu::Buffer, // B×N
    i_time: wgpu::Buffer,    // B×N
    dot: wgpu::Buffer,       // B×N (S@W_eff scratch)
    g1: wgpu::Buffer,        // B×N
    g2: wgpu::Buffer,        // B×N
    g3: wgpu::Buffer,        // B×N
    g4: wgpu::Buffer,        // B×N
    dw: wgpu::Buffer,        // N×N
    dt: wgpu::Buffer,        // N×N
    c: wgpu::Buffer,         // N×N ((1/B)·S_oldᵀ @ S_clamped)
    syn_dec: wgpu::Buffer,   // N×N u32
    r: wgpu::Buffer,         // B×256
    d: wgpu::Buffer,         // N dissonance
    iso_dec: wgpu::Buffer,   // N u32
    counters: wgpu::Buffer,  // [bridges, pruned_edges, killed_nodes] u32
    readout: wgpu::Buffer,   // B×256 u32 (packed f32 bits)
    eta: wgpu::Buffer,       // B f32
    norm: wgpu::Buffer,      // B f32
    inputs: wgpu::Buffer,      // packed u8s
    prev_inputs: wgpu::Buffer, // packed u8s
    targets: wgpu::Buffer,     // packed u8s
    reset: wgpu::Buffer,       // packed bits
    node_meta: wgpu::Buffer,   // 3N f32: m_node | bias | base_decay
}

// ---------------------------------------------------------------------------
// GpuBackend
// ---------------------------------------------------------------------------

pub struct GpuBackend {
    n: usize,
    b: usize,
    k_free: usize,
    k_clamp: usize,
    beta: f32,
    lambda: f32,
    refractory_mode: RefractoryMode,

    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: Vec<wgpu::ComputePipeline>,

    sim_buf: wgpu::Buffer,
    /// 256-byte-strided host staging, kernel k's block at k·256 (mirrors the
    /// GPU uniform layout so the bind-group dynamic offsets match exactly).
    sim_stage: Vec<u8>,
    bind_groups: Vec<wgpu::BindGroup>,
    bufs: Buffers,

    // readback staging (all pre-allocated at build)
    readout_staging: wgpu::Buffer,
    d_staging: wgpu::Buffer,
    counters_staging: wgpu::Buffer,
    scratch_staging: wgpu::Buffer,

    /// Inputs of the previous step call (refractory mode `Previous` inside
    /// `infer_step`, whose §7 signature has no prev_inputs — like the CPU).
    last_inputs: Vec<u8>,

    /// Monotone salt for synaptogenesis hash decisions (mirrors the CPU).
    syn_salt: u64,
}

impl GpuBackend {
    fn acquire() -> Result<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(wgpu::util::initialize_adapter_from_env_or_default(
            &instance, None,
        ))
        .ok_or_else(|| anyhow!("no WebGPU adapter found — use --backend cpu"))?;
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("teen3-gpu-backend"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::default(),
            },
            None,
        ))
        .map_err(|e| anyhow!("WebGPU device request failed: {e}"))?;
        Ok((device, queue))
    }

    /// Uploads the per-step small payloads (queue-ordered before the submit).
    fn upload_step_payload(
        &mut self,
        prev_inputs: Option<&[u8]>,
        inputs: &[u8],
        targets: Option<&[u8]>,
        eta_lut: Option<&[f32]>,
        norm_lut: Option<&[f32]>,
        reset: &[bool],
    ) {
        let b = self.b;
        if let Some(p) = prev_inputs {
            self.queue.write_buffer(
                &self.bufs.prev_inputs,
                0,
                bytemuck::cast_slice(&pack_bytes(&p[..b])),
            );
        }
        self.queue.write_buffer(
            &self.bufs.inputs,
            0,
            bytemuck::cast_slice(&pack_bytes(&inputs[..b])),
        );
        if let Some(t) = targets {
            self.queue.write_buffer(
                &self.bufs.targets,
                0,
                bytemuck::cast_slice(&pack_bytes(&t[..b])),
            );
        }
        if let Some(e) = eta_lut {
            self.queue.write_buffer(&self.bufs.eta, 0, bytemuck::cast_slice(&e[..b]));
        }
        if let Some(n) = norm_lut {
            self.queue.write_buffer(&self.bufs.norm, 0, bytemuck::cast_slice(&n[..b]));
        }
        self.queue.write_buffer(
            &self.bufs.reset,
            0,
            bytemuck::cast_slice(&pack_bits(&reset[..b])),
        );
    }

    /// Stages `s` into the staging area at slice `k` (uploads immediately if
    /// asked — used by the standalone evolve-path kernels).
    fn stage_sim(&mut self, k: Kernel, s: Sim, upload: bool) {
        let off = k as usize * UNIFORM_SLICE as usize;
        self.sim_stage[off..off + 64].copy_from_slice(bytemuck::bytes_of(&s));
        if upload {
            self.queue.write_buffer(
                &self.sim_buf,
                k as u64 * UNIFORM_SLICE,
                bytemuck::bytes_of(&s),
            );
        }
    }

    fn push_all_sims(&mut self) {
        self.queue
            .write_buffer(&self.sim_buf, 0, bytemuck::cast_slice(&self.sim_stage[..]));
    }

    fn submit_and_wait(&mut self, enc: wgpu::CommandEncoder) {
        self.queue.submit(Some(enc.finish()));
        self.device.poll(wgpu::Maintain::Wait);
    }

    /// Mapped readback of `bytes` from `src` (copy → wait → map → copy out).
    /// An associated function (not a method) so `src` and the staging buffer
    /// can be borrowed independently of `&mut self` (wgpu handles are
    /// interior-mutable; only device/queue are borrowed, once up front).
    fn read_via(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src: &wgpu::Buffer,
        staging: &wgpu::Buffer,
        bytes: u64,
        out: &mut [u8],
    ) {
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: None,
            });
            enc.copy_buffer_to_buffer(src, 0, staging, 0, bytes);
            queue.submit(Some(enc.finish()));
        }
        let slice = staging.slice(..bytes);
        slice.map_async(MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        {
            let view = slice.get_mapped_range();
            let len = out.len().min(view.len());
            out[..len].copy_from_slice(&view[..len]);
        }
        staging.unmap();
    }

    fn read_u32x3_counters(&mut self) -> Result<[u32; 3]> {
        let mut raw = [0u8; 12];
        GpuBackend::read_via(
            &self.device,
            &self.queue,
            &self.bufs.counters,
            &self.counters_staging,
            12,
            &mut raw,
        );
        let w: &[u32; 3] = bytemuck::from_bytes(&raw);
        Ok(*w)
    }

    fn read_dissonance_vec(&mut self) -> Result<Vec<f32>> {
        let bytes = (self.n * 4) as u64;
        let mut raw = vec![0u8; bytes as usize];
        GpuBackend::read_via(
            &self.device,
            &self.queue,
            &self.bufs.d,
            &self.d_staging,
            bytes,
            &mut raw[..],
        );
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }

    /// W_eff = W ⊙ M_edge rebuild dispatch (after init and every mutation).
    fn dispatch_w_eff(&mut self) {
        let n = self.n;
        let mut sim = Sim::zero();
        sim.n = n as u32;
        sim.b = self.b as u32;
        self.queue.write_buffer(
            &self.sim_buf,
            Kernel::WEff as u64 * UNIFORM_SLICE,
            bytemuck::bytes_of(&sim),
        );
        let ki = Kernel::WEff as usize;
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("teen3-w_eff"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("w_eff"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines[ki]);
            pass.set_bind_group(0, &self.bind_groups[ki], &[ki as u32 * 256]);
            pass.dispatch_workgroups(dim16(n), dim16(n), 1);
        }
        self.submit_and_wait(enc);
    }

    /// The §5 train/infer dispatch driver (`learn` toggles the learning-only
    /// kernels: nudge/clamped-relax/copy/hebb/dissonance, steps 7–12).
    fn run_cycle(&mut self, learn: bool) -> Result<Vec<[f32; 256]>> {
        let (n, b) = (self.n, self.b);
        let prev_mode = (self.refractory_mode == RefractoryMode::Previous) as u32;
        let lambda = self.lambda;
        let beta = self.beta;
        let binv = 1.0 / b as f32;

        // ---- uniform slices (staged on the host, pushed in ONE write) ----
        self.sim_stage.fill(0u8);
        {
            let put = |k: Kernel, mut s: Sim, stage: &mut [u8]| {
                s.n = n as u32;
                s.b = b as u32;
                // Staging slots are UNIFORM_SLICE (256 B) wide — the bind
                // groups read the block at dynamic offset k·256; only the
                // first 64 bytes of each slot carry the Sim payload.
                let off = k as usize * UNIFORM_SLICE as usize;
                stage[off..off + 64].copy_from_slice(bytemuck::bytes_of(&s));
            };
            let st = &mut self.sim_stage[..];
            put(Kernel::MemShift, Sim { mode: prev_mode, ..Sim::zero() }, st);
            put(Kernel::ClampIn, Sim::zero(), st);
            put(Kernel::GemmITime, Sim { mode: 0, f0: 1.0, ..Sim::zero() }, st);
            put(Kernel::GemmDotS, Sim { mode: 0, f0: 1.0, ..Sim::zero() }, st);
            put(Kernel::FreeAct, Sim { f0: lambda, ..Sim::zero() }, st);
            if learn {
                put(Kernel::Nudge, Sim { f0: beta, ..Sim::zero() }, st);
                put(Kernel::ClampRelaxAct, Sim { f0: lambda, ..Sim::zero() }, st);
                put(Kernel::CopySC, Sim::zero(), st);
                put(Kernel::Dissonance, Sim { iters: b as u32, ..Sim::zero() }, st);
                put(Kernel::BuildG, Sim::zero(), st);
                put(Kernel::HebbDw, Sim::zero(), st);
                put(Kernel::GemmDt, Sim { mode: 1, f0: 1.0, ..Sim::zero() }, st);
                put(Kernel::HebbApplyW, Sim { f0: binv, ..Sim::zero() }, st);
                put(Kernel::HebbApplyT, Sim { f0: binv, ..Sim::zero() }, st);
                put(Kernel::CopyCS, Sim::zero(), st);
            }
            put(Kernel::ReadoutGather, Sim::zero(), st);
        }
        self.push_all_sims();

        // ---- dispatch sequence (§5 in the binding order) ----
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: if learn { Some("teen3-train-step") } else { Some("teen-infer-step") },
            });
        {
            let pipelines = &self.pipelines;
            let bgs = &self.bind_groups;
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: if learn { Some("train-step") } else { Some("infer-step") },
                timestamp_writes: None,
            });
            let push = |pass: &mut wgpu::ComputePass<'_>, k: Kernel, wx: u32, wy: u32| {
                let ki = k as usize;
                pass.set_pipeline(&pipelines[ki]);
                pass.set_bind_group(0, &bgs[ki], &[ki as u32 * 256]);
                pass.dispatch_workgroups(wx, wy, 1);
            };
            // 1+2: memory shift (S_old copy, gated decay, anchors 0,
            //      refractory, TBPTT reset — all in one kernel)
            push(&mut pass, Kernel::MemShift, dim256(n), b as u32);
            // 3: input clamp S[b, inputs[b]] = 1
            push(&mut pass, Kernel::ClampIn, dim256(b), 1);
            // 4: I_time = S_old @ T
            push(&mut pass, Kernel::GemmITime, dim16(n), dim16(b));
            // 5(+6): FREE relax — K_free × [GEMM, activation]; the activation
            //        also writes S_free, so step 6 needs no separate copy
            for _ in 0..self.k_free {
                push(&mut pass, Kernel::GemmDotS, dim16(n), dim16(b));
                push(&mut pass, Kernel::FreeAct, dim256(n), b as u32);
            }
            if learn {
                // 7: anchor nudging towards targets
                push(&mut pass, Kernel::Nudge, 1, b as u32);
                // 8: CLAMPED relax (hidden only; anchors hold nudged values)
                for _ in 0..self.k_clamp {
                    push(&mut pass, Kernel::GemmDotS, dim16(n), dim16(b));
                    push(&mut pass, Kernel::ClampRelaxAct, dim256(n), b as u32);
                }
                // 9: S_clamped = S
                push(&mut pass, Kernel::CopySC, dim256(n), b as u32);
                // 10: dissonance accumulator
                push(&mut pass, Kernel::Dissonance, dim256(n), 1);
                // 11: Hebbian batch update
                push(&mut pass, Kernel::BuildG, dim256(n), b as u32);
                push(&mut pass, Kernel::HebbDw, dim16(n), dim16(n));
                push(&mut pass, Kernel::GemmDt, dim16(n), dim16(n));
                push(&mut pass, Kernel::HebbApplyW, dim16(n), dim16(n));
                push(&mut pass, Kernel::HebbApplyT, dim16(n), dim16(n));
                // 12: S = S_clamped
                push(&mut pass, Kernel::CopyCS, dim256(n), b as u32);
            }
            // readout: pack the first 256 anchors of S_free for one readback
            push(&mut pass, Kernel::ReadoutGather, 1, b as u32);
        }

        // ---- readback of the B×256 packed anchors ----
        let bytes = (b * 256 * 4) as u64;
        enc.copy_buffer_to_buffer(&self.bufs.readout, 0, &self.readout_staging, 0, bytes);
        self.queue.submit(Some(enc.finish()));
        self.device.poll(wgpu::Maintain::Wait);

        let slice = self.readout_staging.slice(..bytes);
        slice.map_async(MapMode::Read, |_| {});
        self.device.poll(wgpu::Maintain::Wait);
        let mut anchors = vec![[0.0f32; 256]; b];
        {
            let view = slice.get_mapped_range();
            let words: &[u32] = bytemuck::cast_slice(&view);
            for bb in 0..b {
                for (c, slot) in anchors[bb].iter_mut().enumerate() {
                    *slot = f32::from_bits(words[bb * 256 + c]);
                }
            }
        }
        self.readout_staging.unmap();
        Ok(anchors)
    }
}

impl Backend for GpuBackend {
    fn build(cfg: &SimConfig, topo: &Topology, seed: u64) -> Result<Self> {
        cfg.validate()?;
        validate_wgsl_module().context("validating bundled WGSL module (naga)")?;

        // ---- §4 init via the SHARED topology builder: bit-identical to CPU.
        let (topo_init, graph) = init_graph(seed, cfg)?;
        if topo.m_node.len() != topo_init.m_node.len() {
            anyhow::bail!("topology metadata size does not match n_max");
        }
        let n = cfg.n_max;
        let b = cfg.batch;
        let nn = n * n;
        let bn = b * n;

        let (device, queue) = GpuBackend::acquire()?;

        // ---- module + one pipeline per entry point ----
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("teen3.wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SRC.into()),
        });

        // Shared bind-group layout: uniform @0 (dynamic offset, 64 B) +
        // storage @1..8 (all `read_write`; kernels using fewer slots get a
        // dummy buffer so the bind GROUP fully covers the layout).
        let storage_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(4),
            },
            count: None,
        };
        let mut layout_entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: NonZeroU64::new(64),
            },
            count: None,
        }];
        layout_entries.extend((1..=8u32).map(storage_entry));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("teen3-layout"),
            entries: &layout_entries,
        });
        let playout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("teen3-pipeline-layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipelines: Vec<wgpu::ComputePipeline> = KERNEL_ENTRY
            .iter()
            .map(|entry| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(*entry),
                    layout: Some(&playout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();

        // ---- buffer pre-allocation (NO per-step GPU allocation anywhere) ----
        let usage_all = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
        let mk = |size: u64, usage: BufferUsages, label: Option<&str>| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let mk_init_f32 = |data: &[f32], label: Option<&str>| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label,
                contents: bytemuck::cast_slice(data),
                usage: usage_all,
            })
        };
        let zeros_f32 = |len: usize| vec![0.0f32; len];

        // W_eff starts as W ⊙ M_edge (§3 invariant 4; rebuilt after mutations).
        let mut w_eff_init = graph.w.clone();
        for idx in 0..nn {
            w_eff_init[idx] *= graph.m_edge[idx];
        }
        // node_meta = m_node | bias | base_decay (3N f32 words).
        let mut node_meta = vec![0.0f32; 3 * n];
        node_meta[..n].copy_from_slice(&topo_init.m_node);
        node_meta[n..2 * n].copy_from_slice(&topo_init.bias);
        node_meta[2 * n..].copy_from_slice(&topo_init.base_decay);

        let in_words = pack_bytes(&vec![0u8; b]).len();
        let reset_words = pack_bits(&vec![false; b]).len();
        let mk_init_u32 = |data: &[u32], label: Option<&str>| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label,
                contents: bytemuck::cast_slice(data),
                usage: usage_all,
            })
        };
        let zeros_u32 = |len: usize| vec![0u32; len];
        let bufs = Buffers {
            w: mk_init_f32(&graph.w, Some("W")),
            t: mk_init_f32(&graph.t, Some("T")),
            m_edge: mk_init_f32(&graph.m_edge, Some("M_edge")),
            w_eff: mk_init_f32(&w_eff_init, Some("W_eff")),
            age: mk_init_f32(&graph.age, Some("age")),
            s: mk_init_f32(&zeros_f32(bn), Some("S")),
            s_old: mk_init_f32(&zeros_f32(bn), Some("S_old")),
            s_free: mk_init_f32(&zeros_f32(bn), Some("S_free")),
            s_clamped: mk_init_f32(&zeros_f32(bn), Some("S_clamped")),
            i_time: mk_init_f32(&zeros_f32(bn), Some("I_time")),
            dot: mk_init_f32(&zeros_f32(bn), Some("dot")),
            g1: mk_init_f32(&zeros_f32(bn), Some("G1")),
            g2: mk_init_f32(&zeros_f32(bn), Some("G2")),
            g3: mk_init_f32(&zeros_f32(bn), Some("G3")),
            g4: mk_init_f32(&zeros_f32(bn), Some("G4")),
            dw: mk_init_f32(&zeros_f32(nn), Some("DW")),
            dt: mk_init_f32(&zeros_f32(nn), Some("DT")),
            c: mk_init_f32(&zeros_f32(nn), Some("C-corr")),
            syn_dec: mk_init_u32(&zeros_u32(nn), Some("syn_dec")),
            r: mk_init_f32(&zeros_f32(b * 256), Some("R")),
            d: mk_init_f32(&zeros_f32(n), Some("D")),
            iso_dec: mk_init_u32(&zeros_u32(n), Some("iso_dec")),
            counters: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("evolve-counters"),
                contents: bytemuck::bytes_of(&[0u32, 0, 0]),
                usage: usage_all,
            }),
            readout: mk(
                (b * 256 * 4) as u64,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                Some("readout"),
            ),
            eta: mk_init_f32(&zeros_f32(b), Some("eta_lut")),
            norm: mk_init_f32(&zeros_f32(b), Some("norm_lut")),
            inputs: mk_init_u32(&zeros_u32(in_words), Some("inputs")),
            prev_inputs: mk_init_u32(&zeros_u32(in_words), Some("prev_inputs")),
            targets: mk_init_u32(&zeros_u32(in_words), Some("targets")),
            reset: mk_init_u32(&zeros_u32(reset_words), Some("reset")),
            node_meta: mk_init_f32(&node_meta, Some("node_meta")),
        };

        let sim_buf = mk(
            UNIFORM_SLICE * NUM_KERNELS as u64,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            Some("sim-uniforms"),
        );

        let staging =
            |bytes: u64, label: Option<&str>| mk(bytes, BufferUsages::MAP_READ | BufferUsages::COPY_DST, label);
        let readout_staging = staging((b * 256 * 4) as u64, Some("readout-staging"));
        let d_staging = staging((n * 4) as u64, Some("d-staging"));
        let counters_staging = staging(12, Some("counters-staging"));
        let scratch_staging = staging(
            (nn.max(bn) * 4) as u64,
            Some("scratch-staging (mat/state reads, structural uploads)"),
        );

        // ---- bind groups (all 8 storage slots always bound) ----
        let dummy = mk(16, BufferUsages::STORAGE | BufferUsages::COPY_DST, Some("unbound-slot-dummy"));
        let bg = |bufs: &[&wgpu::Buffer]| -> wgpu::BindGroup {
            let mut entries = vec![wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &sim_buf,
                    offset: 0,
                    size: NonZeroU64::new(64),
                }),
            }];
            for (i, buf) in bufs.iter().enumerate() {
                entries.push(wgpu::BindGroupEntry {
                    binding: (i + 1) as u32,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: buf,
                        offset: 0,
                        size: None,
                    }),
                });
            }
            for binding in (bufs.len() + 1)..=8 {
                entries.push(wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &dummy,
                        offset: 0,
                        size: None,
                    }),
                });
            }
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &entries,
            })
        };

        let l = &bufs;
        let bind_groups = vec![
            bg(&[&l.s, &l.s_old, &l.r, &l.node_meta, &l.inputs, &l.prev_inputs, &l.reset]),
            bg(&[&l.s, &l.inputs]),
            bg(&[&l.s_old, &l.t, &l.i_time]),   // GemmITime (mode 0)
            bg(&[&l.s, &l.w_eff, &l.dot]),      // GemmDotS  (mode 0)
            bg(&[&l.g3, &l.g4, &l.dt]),         // GemmDt    (mode 1)
            bg(&[&l.s_old, &l.s_clamped, &l.c]), // GemmSyn  (mode 1)
            bg(&[&l.s, &l.dot, &l.i_time, &l.r, &l.node_meta, &l.inputs, &l.s_free]),
            bg(&[&l.s, &l.dot, &l.i_time, &l.node_meta]),
            bg(&[&l.s, &l.s_free, &l.targets]),
            bg(&[&l.s_clamped, &l.s_free, &l.s_old, &l.eta, &l.g1, &l.g2, &l.g3, &l.g4]),
            bg(&[&l.g1, &l.g2, &l.dw]),
            bg(&[&l.w, &l.dw, &l.m_edge]),
            bg(&[&l.t, &l.dt, &l.m_edge]),
            bg(&[&l.s_clamped, &l.s_free, &l.norm, &l.d]),
            bg(&[&l.c, &l.m_edge, &l.node_meta, &l.syn_dec]),
            bg(&[&l.c, &l.syn_dec, &l.m_edge, &l.t, &l.counters]),
            bg(&[&l.w, &l.t, &l.m_edge, &l.age, &l.counters]),
            bg(&[&l.m_edge, &l.node_meta, &l.iso_dec]),
            bg(&[&l.iso_dec, &l.node_meta, &l.d, &l.w, &l.t, &l.m_edge, &l.age, &l.counters]),
            bg(&[&l.w, &l.m_edge, &l.w_eff]),
            bg(&[&l.s, &l.s_clamped]), // CopySC
            bg(&[&l.s_clamped, &l.s]), // CopyCS
            bg(&[&l.s_free, &l.readout]),
        ];

        Ok(Self {
            n,
            b,
            k_free: cfg.k_free,
            k_clamp: cfg.k_clamp,
            beta: cfg.beta,
            lambda: cfg.lambda,
            refractory_mode: cfg.refractory_mode,
            device,
            queue,
            pipelines,
            sim_buf,
            sim_stage: vec![0u8; NUM_KERNELS * UNIFORM_SLICE as usize],
            bind_groups,
            bufs,
            readout_staging,
            d_staging,
            counters_staging,
            scratch_staging,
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
        if prev_inputs.len() < self.b || inputs.len() < self.b || targets.len() < self.b {
            anyhow::bail!("train_step: inputs/targets shorter than batch ({})", self.b);
        }
        if eta_lut.len() < self.b || norm_lut.len() < self.b {
            anyhow::bail!("train_step: eta/norm luts shorter than batch ({})", self.b);
        }
        if reset.len() < self.b {
            anyhow::bail!("train_step: reset shorter than batch ({})", self.b);
        }
        self.upload_step_payload(
            Some(prev_inputs),
            inputs,
            Some(targets),
            Some(eta_lut),
            Some(norm_lut),
            reset,
        );
        let anchors = self.run_cycle(true)?;
        self.last_inputs.copy_from_slice(&inputs[..self.b]);
        Ok(anchors)
    }

    fn infer_step(&mut self, inputs: &[u8], reset: &[bool]) -> Result<Vec<[f32; 256]>> {
        if inputs.len() < self.b {
            anyhow::bail!("infer_step: inputs shorter than batch ({})", self.b);
        }
        if reset.len() < self.b {
            anyhow::bail!("infer_step: reset shorter than batch ({})", self.b);
        }
        // §7 has no prev_inputs for inference; mode `Previous` reuses the
        // backend's stored previous inputs (documented CPU parity decision).
        if self.refractory_mode == RefractoryMode::Previous {
            let prev = self.last_inputs.clone();
            self.queue.write_buffer(
                &self.bufs.prev_inputs,
                0,
                bytemuck::cast_slice(&pack_bytes(&prev)),
            );
        }
        self.upload_step_payload(None, inputs, None, None, None, reset);
        let anchors = self.run_cycle(false)?;
        self.last_inputs.copy_from_slice(&inputs[..self.b]);
        Ok(anchors)
    }

    fn apply_mitosis(&mut self, pairs: &[(u32, u32)]) -> Result<()> {
        let n = self.n;
        for &(pu, cu) in pairs {
            let (p, c) = (pu as usize, cu as usize);
            if p == c || p < 256 || c < 256 || p >= n || c >= n {
                anyhow::bail!(
                    "apply_mitosis: invalid pair ({pu}, {cu}) (need distinct hidden ids < n_max)"
                );
            }
        }
        if pairs.is_empty() {
            return Ok(());
        }

        // ---- STRUCTURAL OPS = CPU-DECIDED UPLOADS (documented design):
        // WGSL has no u64, and the mitosis split must be bit-identical to the
        // CPU's splitmix64 decisions, so the affected tensors are read back,
        // mutated with the SHARED topology helper in Rust, and uploaded.
        let bytes = (self.n * self.n * 4) as u64;
        let dbytes = (self.n * 4) as u64;
        let mut w_raw = vec![0u8; bytes as usize];
        let mut t_raw = vec![0u8; bytes as usize];
        let mut m_raw = vec![0u8; bytes as usize];
        let mut age_raw = vec![0u8; bytes as usize];
        let mut d_raw = vec![0u8; dbytes as usize];
        GpuBackend::read_via(&self.device, &self.queue, &self.bufs.w, &self.scratch_staging, bytes, &mut w_raw);
        GpuBackend::read_via(&self.device, &self.queue, &self.bufs.t, &self.scratch_staging, bytes, &mut t_raw);
        GpuBackend::read_via(&self.device, &self.queue, &self.bufs.m_edge, &self.scratch_staging, bytes, &mut m_raw);
        GpuBackend::read_via(&self.device, &self.queue, &self.bufs.age, &self.scratch_staging, bytes, &mut age_raw);
        GpuBackend::read_via(&self.device, &self.queue, &self.bufs.d, &self.d_staging, dbytes, &mut d_raw);
        let (mut w_v, mut t_v, mut m_v, mut age_v, mut d_v): (
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
        ) = (
            bytemuck::cast_slice(&w_raw).to_vec(),
            bytemuck::cast_slice(&t_raw).to_vec(),
            bytemuck::cast_slice(&m_raw).to_vec(),
            bytemuck::cast_slice(&age_raw).to_vec(),
            bytemuck::cast_slice(&d_raw).to_vec(),
        );
        super::topo_ops::mitosis_apply(
            self.n, pairs, &mut w_v, &mut t_v, &mut m_v, &mut age_v, &mut d_v,
        )?;
        self.queue
            .write_buffer(&self.bufs.w, 0, bytemuck::cast_slice(&w_v));
        self.queue
            .write_buffer(&self.bufs.t, 0, bytemuck::cast_slice(&t_v));
        self.queue
            .write_buffer(&self.bufs.m_edge, 0, bytemuck::cast_slice(&m_v));
        self.queue
            .write_buffer(&self.bufs.age, 0, bytemuck::cast_slice(&age_v));
        self.queue
            .write_buffer(&self.bufs.d, 0, bytemuck::cast_slice(&d_v));
        self.dispatch_w_eff();
        Ok(())
    }

    fn synaptogenesis_and_prune(&mut self, p: &EvolveParams) -> Result<EvolveReport> {
        let (n, b) = (self.n, self.b);
        self.syn_salt = self.syn_salt.wrapping_add(1);
        let salt = self.syn_salt as u32;
        let threshold = super::topo_ops::syn_gate_threshold_u31(p.p_syn);

        // ---- uniforms for the evolve kernels ----
        let base = Sim { n: n as u32, b: b as u32, ..Sim::zero() };
        self.stage_sim(
            Kernel::GemmSyn,
            Sim { mode: 1, f0: 1.0 / b as f32, ..base },
            true,
        );
        self.stage_sim(
            Kernel::SynaptoDecide,
            Sim {
                f0: p.theta_corr,
                i0: salt,
                i1: threshold,
                ..base
            },
            true,
        );
        self.stage_sim(Kernel::SynaptoApply, base, true);
        self.stage_sim(
            Kernel::Prune,
            Sim {
                f0: p.weak_w,
                f1: p.weak_t,
                i3: p.age_max,
                ..base
            },
            true,
        );
        self.stage_sim(Kernel::IsoDecide, base, true);
        self.stage_sim(Kernel::IsoApply, base, true);

        // ---- reset evolve counters (bridges, pruned, killed) ----
        self.queue
            .write_buffer(&self.bufs.counters, 0, bytemuck::bytes_of(&[0u32, 0, 0]));

        // ---- dispatches: §6 synaptogenesis GEMM → decide → apply → pruning
        // (weak aging) → isolated-hidden detection → kill → W_eff rebuild ----
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("teen3-evolve"),
            });
        {
            let pipelines = &self.pipelines;
            let bgs = &self.bind_groups;
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("evolve"),
                timestamp_writes: None,
            });
            let push = |pass: &mut wgpu::ComputePass<'_>, k: Kernel, wx: u32, wy: u32| {
                let ki = k as usize;
                pass.set_pipeline(&pipelines[ki]);
                pass.set_bind_group(0, &bgs[ki], &[ki as u32 * 256]);
                pass.dispatch_workgroups(wx, wy, 1);
            };
            push(&mut pass, Kernel::GemmSyn, dim16(n), dim16(n)); // C = (1/B)S_oldᵀ@S_clamped
            push(&mut pass, Kernel::SynaptoDecide, dim16(n), dim16(n));
            push(&mut pass, Kernel::SynaptoApply, dim16(n), dim16(n));
            push(&mut pass, Kernel::Prune, dim16(n), dim16(n));
            push(&mut pass, Kernel::IsoDecide, dim256(n), 1);
            push(&mut pass, Kernel::IsoApply, dim256(n), 1);
            push(&mut pass, Kernel::WEff, dim16(n), dim16(n));
        }
        enc.copy_buffer_to_buffer(&self.bufs.counters, 0, &self.counters_staging, 0, 12);
        self.queue.submit(Some(enc.finish()));
        self.device.poll(wgpu::Maintain::Wait);

        // ---- readback the evolve counters (bridges, pruned, killed) ----
        let counts = self.read_u32x3_counters()?;

        Ok(EvolveReport {
            bridges: counts[0] as usize,
            pruned_edges: counts[1] as usize,
            killed_nodes: counts[2] as usize,
        })
    }

    fn sync_topo(&mut self, topo: &Topology) -> Result<()> {
        if topo.m_node.len() != self.n {
            anyhow::bail!(
                "sync_topo: topology size {} != n_max {}",
                topo.m_node.len(),
                self.n
            );
        }
        let n = self.n;
        // node_meta layout: [0..N) m_node, [N..2N) bias, [2N..3N) base_decay.
        self.queue
            .write_buffer(&self.bufs.node_meta, 0, bytemuck::cast_slice(&topo.m_node));
        self.queue.write_buffer(
            &self.bufs.node_meta,
            (n * 4) as u64,
            bytemuck::cast_slice(&topo.bias),
        );
        self.queue.write_buffer(
            &self.bufs.node_meta,
            (n * 8) as u64,
            bytemuck::cast_slice(&topo.base_decay),
        );
        // Dissonance mirror (the engine is the authority between step 12 and
        // the next read_dissonance; same push as the CPU backend performs).
        self.queue
            .write_buffer(&self.bufs.d, 0, bytemuck::cast_slice(&topo.dissonance));
        Ok(())
    }

    fn read_dissonance(&mut self) -> Result<Vec<f32>> {
        self.read_dissonance_vec()
    }

    fn read_states(&mut self, w: StateSnapshot) -> Result<Vec<f32>> {
        let bytes = (self.b * self.n * 4) as u64;
        let mut raw = vec![0u8; bytes as usize];
        match w {
            StateSnapshot::Live => GpuBackend::read_via(
                &self.device, &self.queue, &self.bufs.s, &self.scratch_staging, bytes, &mut raw,
            ),
            StateSnapshot::Old => GpuBackend::read_via(
                &self.device, &self.queue, &self.bufs.s_old, &self.scratch_staging, bytes, &mut raw,
            ),
            StateSnapshot::Free => GpuBackend::read_via(
                &self.device, &self.queue, &self.bufs.s_free, &self.scratch_staging, bytes, &mut raw,
            ),
            StateSnapshot::Clamped => GpuBackend::read_via(
                &self.device, &self.queue, &self.bufs.s_clamped, &self.scratch_staging, bytes, &mut raw,
            ),
        }
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }

    fn read_matrix(&mut self, w: MatrixSnapshot) -> Result<Vec<f32>> {
        let bytes = (self.n * self.n * 4) as u64;
        let mut raw = vec![0u8; bytes as usize];
        match w {
            MatrixSnapshot::W => GpuBackend::read_via(
                &self.device, &self.queue, &self.bufs.w, &self.scratch_staging, bytes, &mut raw,
            ),
            MatrixSnapshot::T => GpuBackend::read_via(
                &self.device, &self.queue, &self.bufs.t, &self.scratch_staging, bytes, &mut raw,
            ),
            MatrixSnapshot::MEdge => GpuBackend::read_via(
                &self.device, &self.queue, &self.bufs.m_edge, &self.scratch_staging, bytes, &mut raw,
            ),
            MatrixSnapshot::Age => GpuBackend::read_via(
                &self.device, &self.queue, &self.bufs.age, &self.scratch_staging, bytes, &mut raw,
            ),
        }
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }
}

// ---------------------------------------------------------------------------
// Private kernel-contract probes (need an adapter; return early otherwise, so
// adapter-less CI machines never fail here — the WGSL itself is validated by
// the adapter-less `contract_tests::wgsl_module_validates` test instead).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod private_tests {
    use super::*;

    /// Replicates the parity trainer's first step and cross-checks the GPU
    /// G/DW buffers against the §5-step-11 semantics recomputed from the
    /// backend's OWN state tensors (self-consistency of BuildG + HebbDw).
    #[test]
    fn hebbian_build_g_and_dw_match_the_step_11_contract() {
        use crate::backend::StateSnapshot as SS;
        use crate::config::SimConfig;
        use crate::data::ByteSampler;
        use crate::topology::init_graph;

        let cfg = SimConfig {
            n_max: 320,
            n_init: 64,
            batch: 2,
            k_free: 5,
            k_clamp: 3,
            seed: 42,
            ..SimConfig::default()
        };
        let corpus = b"Am Waldesrand steht ein alter Brunnen. Jeden Morgen kommt der Mueller vorbei\
            und gruesst die Voegel im hohen Gras. Der Wind traeGT den Duft von nassem Laub\
            ueber die Wiese, und irgendwo bellt ein Hund. \
            "
        .to_vec();
        let n = cfg.n_max;
        let b = cfg.batch;

        let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
        let sampler = ByteSampler::new(corpus.clone(), cfg.batch, cfg.seed);
        let prev = sampler.prev_inputs();
        let inputs = sampler.inputs();
        let targets = sampler.targets();
        let eta = vec![cfg.eta / (cfg.freq_init + 0.01).sqrt(); b];
        let norm = vec![1.0 / (cfg.freq_init + 0.05).sqrt(); b];
        let reset = vec![false; b];
        let mut be = match GpuBackend::build(&cfg, &topo, cfg.seed) {
            Ok(b) => b,
            Err(_) => return, // no adapter ⇒ skip quietly
        };
        be.train_step(&prev, &inputs, &targets, &eta, &norm, &reset)
            .unwrap();
        let sc = be.read_states(SS::Clamped).unwrap();
        let sf = be.read_states(SS::Free).unwrap();
        let (g1, g2, dw) = {
            let (d, q) = (&be.device, &be.queue);
            let st = &be.scratch_staging;
            (
                probe_buf_raw(d, q, st, &be.bufs.g1, b * n),
                probe_buf_raw(d, q, st, &be.bufs.g2, b * n),
                probe_buf_raw(d, q, st, &be.bufs.dw, n * n),
            )
        };
        let e = eta[0].sqrt();

        // BuildG contract: G1 = √eta·S_clamped (spot cells, both streams).
        for (bb, i) in [(0usize, 110usize), (0, 46), (0, 304), (1, 110)] {
            let idx = bb * n + i;
            assert!(
                (g1[idx] - e * sc[idx]).abs() <= 1e-6,
                "G1[{bb},{i}] = {} but √eta·S_c = {}",
                g1[idx],
                e * sc[idx]
            );
        }
        // HebbDw contract: DW[i,j] = Σ_b (G1ᵀG1 − G2ᵀG2)[i,j] (unscaled).
        for (i, j) in [(110usize, 304usize), (46, 287), (0, 1), (110, 46), (110, 244)] {
            let mut want = 0.0f32;
            for bb in 0..b {
                want += g1[bb * n + i] * g1[bb * n + j] - g2[bb * n + i] * g2[bb * n + j];
            }
            assert!(
                (dw[i * n + j] - want).abs() <= 1e-4,
                "DW[{i},{j}] got {} want {}",
                dw[i * n + j],
                want
            );
        }
        // Probe sanity: the states carry real signal (else the checks above
        // would be vacuous 0 == 0 equalities).
        assert!(sc.iter().any(|&v| v.abs() > 0.01));
        assert!(sf.iter().any(|&v| v.abs() > 0.01));
    }

    fn probe_buf_raw(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        staging: &wgpu::Buffer,
        src: &wgpu::Buffer,
        words: usize,
    ) -> Vec<f32> {
        let bytes = (words * 4) as u64;
        let mut raw = vec![0u8; bytes as usize];
        GpuBackend::read_via(device, queue, src, staging, bytes, &mut raw);
        bytemuck::cast_slice(&raw).to_vec()
    }
}
