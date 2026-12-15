# TEEN3-UTF8 (Rust + WebGPU) — Phase A (CPU reference) + Phase B (wgpu GPU)

Byte-level language model: a raumloser, selbstorganisierender Graph of 256 byte
anchors + hidden nodes, trained by local energy-equilibrium (Equilibrium
Propagation) with topological evolution (mitosis / synaptogenesis / pruning).
This repo implements the binding contract in `ARCHITECTURE.md`; the v1.0→v3.0
spec family (`spec_v_*.md`, German) is the conceptual background.

**Phase A:** complete CPU reference backend — the bit-exact ground truth.
**Phase B:** the WebGPU (wgpu 24) backend behind the dispatch plus parity +
bench tooling. **Phase C:** polish — docs, defaults audit, CLI-style
integration smoke and optional checkpointing (`train --save/--load`,
`TEENCPT1` format; see below). Both backends run the identical §5 12-step
cycle / §6 topology ops (see IMPL_NOTES.md for the exact parity behaviour and
the two documented structural decisions: splitmix32 gate, CPU-decided mitosis
uploads).

## Architecture overview

TEEN is a fixed-capacity byte-level sequence model: the first **N = n_max**
nodes of one graph are the 256 **byte anchors** (one per byte value; the
output layer state), the rest are hidden reservoir nodes with per-node memory
time constants. A training step runs the contract's 12-step relaxation
cycle — gated memory shift, input clamping, `S_old @ T` time projection,
K_free free-relax iterations (tanh + damping λ), anchor nudging toward the
target byte, K_clamp clamped-relax iterations, a frequency-normalized
dissonance accumulator and a batched Hebbian update on the symmetric weights
**W** and the directed time traces **T** — entirely over flat row-major f32
matrices. Every M = 64 steps the topology itself evolves engine-side
(mitosis splits overloaded hidden nodes 50/50 with hash-decided exclusivity,
synaptogenesis welds highly-correlated unconnected nodes with a small
directed trace, weak edges age out and isolated nodes die), all
deterministically hashed (splitmix64/splitmix32). For **WebGPU acceleration**
the same math is dispatched as WGSL compute kernels (single module,
`src/backend/shaders/teen3.wgsl`, 19 entry points incl. one 16×16-tiled GEMM
kernel with 4 mode bindings and separate elementwise activation kernels):
all N×N/B×N tensors live in device storage buffers, one B×256 readback per
step, structural mitosis results are decided CPU-side (splitmix64 needs u64,
which WGSL lacks) and uploaded — see the backend table and
ARCHITECTURE.md §12. (Dispatch-slot note: the GPU driver stages 23 slots —
`NUM_KERNELS = 23` — and the module declares 19+ distinct WGSL entry points;
`k_gemm` and `k_copy` are dispatched from several slots each, so slot count
≠ entry-point count; see IMPL_NOTES.md §4 for the full slot→entry map.)

## Quick start

```bash
# train on your own file (any byte stream; UTF-8 recommended)
teen3 train --corpus fabel.txt --steps 512 --batch 16

# train on the built-in deterministic synthetic corpus
teen3 train --steps 256 --seed 42

# same, on the GPU backend (wgpu; falls back to CPU if no adapter with auto)
teen3 train --backend gpu
teen3 train --backend auto        # GPU when available, CPU otherwise

# generate from a prompt — UTF-8 text (`--prompt`), raw-byte file
# (`--prompt-file`, binary-safe) or hex (`--prompt-hex`); one mode at a time
teen3 generate --bytes 200 --prompt "Heute " --seed 42
teen3 generate --bytes 200 --prompt-hex "48 65 75 74 65" --seed 42

# quick benchmark (synthetic corpus); both = CPU + GPU comparison
teen3 bench --steps 128 --batch 16 --n-max 2048 --backend both

# CPU↔GPU parity sweep (small horizon; exits nonzero on mismatch)
teen3 parity --steps 2

# checkpoint a long CPU run and resume later (bit-identical continuation)
teen3 train --corpus fabel.txt --steps 4096 --backend cpu --save run.cpt --save-every 512
teen3 train --load run.cpt --continue-steps 1024   # same flags as the saved run
```

### CLI reference

| verb | flags |
|---|---|
| `train` | `--load <file>` + `--continue-steps N` (resume a CPU checkpoint), `--corpus <file>` (optional), `--steps N` (256), `--batch B` (16), `--n-max N` (2048), `--n-init N` (64), `--seed S` (42), `--backend cpu\|gpu\|auto` (cpu), `--log-every K` (32), `--eta 0.015`, `--save <file>`, `--save-every K` (0) |
| `generate` | prompt modes: `--prompt "Heute "` (UTF-8 text, byte-exact), `--prompt-file <file>` (raw file bytes; binary-safe for byte-exact prefixes incl. mid-character cuts — the masker's prompt-lead gating continues them), `--prompt-hex "48 61 .."` (byte-exact manual control); mutually exclusive, default `Heute `; plus `--bytes N` (128), `--temperature T` (1.0), `--seed S` (42), `--backend …` |
| `bench` | `--steps N` (64), `--batch B` (16), `--n-max N` (2048), `--seed S`, `--backend cpu\|gpu\|auto\|both` (cpu), `--large` (also run n_max×2 when resources allow) |
| `parity` | `--steps N` (2; keep small — longer horizons drift chaotically, see IMPL_NOTES), `--n-max N` (320), `--n-init N` (64), `--batch B` (2), `--seed S` (42), `--evolve true\|false` (forced evolve after the steps so the structural paths are exercised) |

Hyperparameter defaults per ARCHITECTURE.md §8: η=0.015, β=0.1, λ=0.15,
K_free=12, K_clamp=6, θ_split=4.0, cooldown=500, M=64, TBPTT reset_every=2048
(~10% of streams), n_max=2048, batch=16, seed=42.

### Hyperparameter defaults audit (Phase C)

Every default in `config.rs` (and the CLI flags above) was cross-checked
against ARCHITECTURE.md §5/§6/§8/§9 and the spec family. **Verdict: 0 real
mismatches; the code was not changed.** Where two specs disagree, the
contract's declared basis decides: semantics follow **v3.0**, refined by
**v2.1's hardening fixes**. The two supersession cases are marked below.

| parameter | spec source | spec value | code default | doc (§8/§9) | status |
|---|---|---|---|---|---|
| η (eta) | v2.1 §5 / v3.0 ΔW | 0.015 | 0.015 | 0.015 | ✅ |
| β (nudge) | v2.1 §3-3 / ARCH §8 | 0.1 | 0.1 | 0.1 | ✅ |
| λ (damping) | v2.1 §5 / §5 cycle | 0.15 | 0.15 | 0.15 | ✅ |
| K_free | v3.0 §3-2 (v2.1: 15) | 12 | 12 | 12 | ✅ `v3.0 > v2.1` |
| K_clamp | v3.0 §3-3 (v2.1: 8) | 6 | 6 | 6 | ✅ `v3.0 > v2.1` |
| M (topology_period) | v3.0 §4 (v2.1: 32) | 64 | 64 | 64 | ✅ |
| θ_split | v2.1 §5 / ARCH §6 | 4.0 | 4.0 | 4.0 | ✅ |
| k_split | v3.0 §4.1-2 | 8 ("z. B. 8") | 8 | 8 | ✅ |
| split cooldown | v2.1 §4.1 / v3.0 §4.1 | 500 | 500 | 500 | ✅ |
| θ_corr | v3.0 §4.2 / v2.1 §4.2 | 0.5 | 0.5 | 0.5 | ✅ |
| p_syn | v3.0 §4.2 ("z. B. 1%") | 0.01 | 0.01 | 0.01 | ✅ |
| age_max | v3.0 §4.2 / v2.1 §4.2 | 250 | 250 | 250 | ✅ |
| weak_w / weak_t | v3.0 §4.2 / v2.1 §4.2 | 0.005 | 0.005 | 0.005 | ✅ |
| mitosis decay σ | v2.1 §4.1 (v2.0: 0.15) | 0.2 | 0.2 | 0.2 | ✅ `v2.1 > v2.0` |
| decay clip | v2.1 §2.1/§4.1 (v2.0: 0.05–0.95) | 0.1–0.98 | 0.1–0.98 | 0.1–0.98 | ✅ |
| TBPTT reset_every | v3.0 §5-3 | 2048 | 2048 | 2048 | ✅ |
| reset_fraction | v3.0 §5-3 | ~0.10 | 0.10 | ~10% | ✅ |
| n_init | v2.1 §5 | 64 | 64 | 64 | ✅ |
| init_anchor_edge_p | v2.0 §3-3 | 0.10 | 0.10 | 0.10 | ✅ |
| init_hidden_edge_p | documented addition (§11) | — | 0.02 | 0.02 | ✅ (rec. deviation) |
| init_w_sigma | v2.0 §3-3 | N(0, 0.05²) | 0.05 | 0.05² | ✅ |
| freq_init | v2.1 §2.1 f̃ ∈ (0,1] | 1e-3 (f ← 0.999f+0.001) | 1e-3 | 1e-3 | ✅ |
| temperature | v2.0 §4 (open) | T=1.0 chosen | 1.0 | 1.0 | ✅ (rec. decision) |
| mask_input_readout | documented deviation (§11) | — | true | true | ✅ (rec. deviation) |
| refractory_mode | documented deviation (§11) | — | Current | Current | ✅ (rec. deviation) |
| n_max / batch (CLI) | ARCH §8 | 2048 / 16 | 2048 / 16 | 2048 / 16 | ✅ (v3.0's 8k–65k/B≥256 are scaling *targets*, not defaults) |
| syn. trace τ_init | v3.0 §4.2 | 0.01·sign(C) | 0.01·sign(C) | — | ✅ (engine, not a knob) |

(Deviation rationale for `init_hidden_edge_p`, `mask_input_readout`,
`refractory_mode`, `temperature`: IMPL_NOTES.md, all pre-declared in
ARCHITECTURE.md §11/§12.)

## Backends

| backend | behaviour |
|---|---|
| `cpu` | Phase A reference (Vec-based, single-threaded, bit-exact determinism; full-state checkpoints) |
| `gpu` | wgpu 24 adapter (Vulkan/Metal/DX12/GL/WebGPU); clear `no WebGPU adapter found — use --backend cpu` error when none; snapshot-only checkpoints |
| `auto` | GPU first; on adapter failure falls back to CPU with an `eprintln!` warning (a **size-driven** failure — an adapter that cannot cover `4·n_max²` bytes per N×N tensor — reports the caps and the largest feasible n in the same warning, review F3/F14; `n_max > 65536` is refused up front, review F10) |
| `both` (bench only) | runs the benchmark on cpu and gpu in sequence |

The GPU backend pre-allocates ALL device buffers at build, dispatches the
§5 cycle as WGSL compute kernels (`src/backend/shaders/teen3.wgsl`, 19 entry
points — dispatched from 23 driver slots, see IMPL_NOTES.md §4; one
16×16-tiled GEMM kernel, separate elementwise activation
kernels), and reproduces CPU semantics within the §10 tolerances (abs/rel
≤ 2e-3; measured: 1-step parity 3.7e-9, see IMPL_NOTES.md "Parity" for the
documented chaotic multi-step drift). Mitosis topology mutations are decided
CPU-side with the same splitmix64 hash as the CPU backend and applied through
the shared `topo_ops::mitosis_apply` on tensors read back in ONE batched
encoder (one submit per mitosis — review F8; WGSL lacks u64 and the split
decisions are sequential in the mask state, so structural ops stay
CPU-side — documented deviation; relaxation and
learning run fully on the GPU).

## Checkpoints (Phase C)

`train --save <path>` writes a self-describing `TEENCPT1` file (magic +
format version + section table; payloads little-endian, f32 stored as exact
bit patterns). `train --load <path> --continue-steps N` resumes it; the
loss trace continues **bit-identically** (test-asserted). Rules:

* resumable files require `--backend cpu` (the GPU backend's state is
  upload-maintained; its `--save` files are snapshot-only — a warning is
  printed and `--load` refuses them with a clear message; combining
  `--load` with an explicit `--backend gpu|auto` is a hard CLI error —
  resume is CPU-only);
* `--load` restores corpus/cursors/seeds from the file; the CLI flags must
  still match the saved run's *configuration* (n_max/batch/seed/η/… —
  mismatches are diagnosed field-by-field; `--steps` is replaced by
  `--continue-steps`);
* strictness: trailing bytes after the last section are rejected, section
  lengths are cross-checked against the tag's shapes before any bulk parse,
  array lengths use checked arithmetic, and a resumable file's loss trace
  must have exactly `steps` entries; the restore sanitizes `W ⊙= M_edge`
  (a no-op for well-formed files — invariant 3 is re-asserted even for a
  corrupted one);
* atomic + streaming: save writes a sibling temp file and renames it over
  the target (a crash mid-write can never destroy the previous good file);
  tensors stream straight into/out of the buffered file, so save/load peak
  memory ≈ resident state + one tensor instead of ~3–4× resident;
* no checksum in v1: truncation is caught by the section table (and the
  exact-file-size check), silent in-file bit corruption is not (documented
  limitation).

## Layout

```
src/
  lib.rs, main.rs        thin binary over the library; clap CLI
  config.rs              SimConfig, EvolveParams, defaults + validation
  topology.rs            node metadata + shared deterministic init_graph (§4)
  data.rs                corpus loader / synthetic fallback; per-stream cursors
  readout.rs             softmax, inverse-CDF sampling, Utf8Masker (v2.0 §6 + E0/ED/F0/F4)
  engine.rs              Trainer (loss bpb, freq, LUTs, evolve scheduling) + Generator
  checkpoint.rs          Phase-C TEENCPT1 save/load + resume (atomic + streamed; §13)
  backend/mod.rs         binding trait (§7) + dispatch (cpu | gpu | auto)
  backend/cpu.rs         reference 12-step train_cycle / 6-step infer_cycle (§5)
  backend/gpu.rs         Phase B wgpu backend (§5/§6 on the device)
  backend/topo_ops.rs    shared splitmix32 gate + mitosis/isolation helpers
  backend/shaders/       teen3.wgsl (19+ entry points across 23 dispatch slots; include_str!-loaded)
tests/                   §10 suites: masker, invariants (incl. default-size + validate battery),
                         evolution micro, integration + CLI-shaped smoke, checkpoint round-trips,
                         gpu parity (skips on adapter-less hosts)
```

## Testing

Tests are the primary execution channel in this environment (no shell):

```bash
cargo test
```

Suites (104 total, all green): `tests/units.rs` (16: masker boundary battery
incl. E0/ED/F0/F4/C0/C1/F5–FF, softmax/sampling, init reproducibility, sampler
wrapping), `tests/invariants.rs` (15: §3 invariants 1–6 after init / steps /
forced evolve, refractory-mode divergence, TBPTT, splitmix purity, **the
shipped default config (n_max=2048, B=16) run live: invariants + 12 steps +
one full evolve**, the **M2 restore-sanitizer** corruption repair, and the
**F11 validate() negative battery**), `tests/evolution.rs` (8: exclusive
mitosis split + bridge, metadata/cooldown tick, k_split cap, forced
synaptogenesis, dead-edge aging + isolated-node death, **EvolveReport counts
against structural ground truth**), `tests/integration.rs` (13: train smoke
n_max=320/B=2/K=3 ×200 steps: finite bpp, S bounds, W symmetry, mask
cleanliness; **bit-identical loss traces for identical seeds**; **actual
divergence assertion for different seeds**; evolution schedule; generator
UTF-8 validity + seed determinism; **the F4 memory-participation regression
(reset-once vs always-reset inference)**; **the F5 no-re-kill regression
through `Trainer::evolve`**; a **CLI-shaped 200-step smoke through the real
`instantiate` dispatch**; a CPU-only `parity` stub-shape test),
`tests/checkpoint.rs` (7: **bit-identical save→load→continue across an evolve
boundary**, state-twin determinism incl. generation with **strict UTF-8
tail-trimmed validation**, CLI `Box<dyn Backend>` round-trip, snapshot-format
export for hook-less backends + resume refusal, corruption/foreign-file
rejection, tag semantics, full-state round-trip),
`tests/gpu_parity.rs` (6: contract parity at 1 step + forced evolve and 3
steps at 2e-3; identical M_edge masks; documented 12-step drift bound;
bit-identical same-seed GPU reruns; §3 invariants on GPU tensors; GPU UTF-8
generation. On machines **without a GPU adapter every GPU-dependent test
prints `skipping: no WebGPU adapter` and passes**) — the WGSL module itself is
still validated adapter-less through the naga-based
`backend::contract_tests::wgsl_module_validates` test so shader regressions
never slip through, plus 28 lib unit tests (masker/sampler/engine LUTs, GPU
kernel contract probes incl. the F1 `W_eff`-tracks-`W` pin and the F3/F10
scaling-limit math, splitmix32↔WGSL contract) and 10 bin unit tests
(prompt parsing incl. the F9 non-hex-Unicode clean-error regression).

The CPU backend additionally carries private-field unit tests (W_eff rebuild,
gated decay formula, exclusive split, directed-bridge semantics); the GPU
backend the kernel-contract probe (BuildG/HebbDw self-consistency,
adapter-gated) and the F1 pin (`W_eff == W ⊙ M_edge` after Hebbian updates
with NO evolve-path rebuild in between — the test that would have caught the
review's headline defect).

## Known limitations

* **f32, not bf16.** The specs' bf16 (v3.0 §5: Tensor-Core speed, half VRAM)
  is not implementable portably with wgpu 24 storage buffers (f32 is the
  universally-supported storage type; `shader-f16` is a separate feature and
  packed-bf16 arithmetic would change every kernel's accumulation semantics).
  Both backends keep f32; memory cost is therefore 4 bytes × (tensor count ×
  N² + …) — e.g. the default n_max=2048 config allocates 9 N²-class f32/u32
  tensors (W, T, M_edge, W_eff, age, DW, DT, C, syn_dec ≈ 161 MiB) on the
  GPU. Documented in §9/§12 as future work.
* **Single-step parity horizon.** CPU↔GPU parity is contract-verified only at
  the "parity after single steps" horizon (1 train step + forced evolve; 3
  steps), not over long runs: the §5 nudge knife-edge (`S_free > 0`) can
  amplify sub-ulp tanh/GEMM noise chaotically (~3×/step), so longer horizons
  are asserted only against a documented drift bound (12 steps ≤ 5e-2), never
  as parity. `teen3 parity` defaults to `--steps 2` and exits nonzero on
  mismatch.
* **Synaptogenesis gate is splitmix32.** WGSL has no 64-bit integers, so the
  synaptogenesis coin flip uses a 32-bit hash chain
  (`splitmix32(splitmix32(i) ^ j) ^ salt`, u31 threshold) instead of the
  Phase-A splitmix64+f64 formulation; **both backends share the same 32-bit
  gate** (the CPU switched in Phase B), so decisions stay identical — but the
  gate is not the spec-literal "hash < p" over 64 bits, and its acceptance
  statistics deviate < 1% relative at the default p_syn=0.01 (measured).
  Mitosis decisions remain 64-bit (they are CPU-decided; see below).
* **Mitosis is CPU-decided, GPU-applied.** The exclusive 50/50 edge split
  needs the 64-bit splitmix64 hash per (parent, j) for ownership AND the ±0.02
  move-noise sign; emulating u64 in WGSL would itself need bit-exact
  replication everywhere. So `apply_mitosis` runs the shared Rust body on
  read-back tensors and uploads the result (N×N readback + `queue.write_buffer`
  + one `k_w_eff` dispatch), once per M=64 steps. Relaxation,
  learning, synaptogenesis, pruning and dissonance are fully GPU per §12.
* **No GPU checkpoint resume.** GPU checkpoint files are snapshot-only
  (written through §7 `read_*`); resuming device state out of band would
  require context capture — use `--backend cpu` for resumable runs.
* `read_matrix` clones N×N f32 vecs — fine for tests/evolve cadence (per §7
  "debug / parity, cheap"); batched full-matrix reads are not on the hot path.
* The CPU backend is intentionally *correct-but-clear*, not optimized; §9's
  perf notes (tiled WGSL matmul, precomputed W_eff once per evolve) are
  already reflected structurally (W_eff field, reused scratch buffers).

## Phase B notes

`backend/mod.rs::instantiate` is the single dispatch point:

```rust
match backend {
    "cpu" => Ok(Box::new(cpu::CpuBackend::build(cfg, topo, seed)?)),
    "gpu" => Ok(Box::new(gpu::GpuBackend::build(cfg, topo, seed)?)),
    "auto" => match gpu::GpuBackend::build(cfg, topo, seed) {
        Ok(g) => Ok(Box::new(g)),
        Err(e) => eprintln-fallback to CPU,
    },
    ...
}
```

`Box<dyn Backend>` has a forwarding `Backend` impl, so `Trainer`/`Generator`
work unchanged over either backend (Phase C adds one forwarding arm for the
defaulted checkpoint hook). GPU/CPU parity follows §10 (rel/abs tolerance
2e-3); the mitosis split decisions are shared splitmix64; the synaptogenesis
hash gate is a shared splitmix32 contract (WGSL has no u64).

See `IMPL_NOTES.md` for the full Phase B section (kernel table, tanh-parity
strategy, pre-allocation/readback audit, wgpu-24 notes, measured parity), the
Phase A deviations from the specs, the Phase C section (defaults audit,
checkpoint format, determinism-contract summary) — and ARCHITECTURE.md §13
for the binding-record of the Phase-C decisions.
