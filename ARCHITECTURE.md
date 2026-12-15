# TEEN-UTF8 — Rust + WebGPU Implementation Architecture (binding contract)

Implementing the TEEN-UTF8 spec family **natively in Rust** with **WebGPU compute shaders
(wgpu)** instead of v3.0's PyTorch/JAX target. Semantics follow **v3.0 (tensorized, batched,
mask-based virtual growth)** with **v2.1's hardening fixes**; v2.0/v1.0 are the conceptual
background. A naive **CPU reference backend** is implemented first (Phase A) and serves as
ground truth; the **GPU backend** (Phase B) must reproduce it within tolerance.

Source specs (in repo root, German): `spec_v_1_0.md`, `spec_v_2_0.md`, `spec_v_2_1.md`,
`spec_v_3_0.md`.

---

## 1. Crate & deps

Single crate `teen3` with `lib.rs` + thin `main.rs` (clap CLI). Edition 2021.
Dependencies kept minimal: `clap`(derive), `rand`, `rand_chacha`, `anyhow`,
`bytemuck` (pod-cast bulk LE encoding of the checkpoint f32/u32 arrays —
present in the tree since Phase B), and (Phase B) `wgpu` + `pollster` +
`naga` (the WGSL front-end/validator the build-side shader check and the
adapter-less `wgsl_module_validates` test use; inside wgpu 24's validation
path). **No** ndarray/burn/tch/criterion/serde. WGSL shaders live in
`src/backend/shaders/*.wgsl`, loaded via `include_str!`.

## 2. Layout

```
src/
  lib.rs, main.rs
  config.rs        SimConfig, EvolveParams, all hyperparams + flags
  topology.rs      Topology (node metadata), shared graph init builder
  data.rs          byte corpus loader + per-stream cursor/next-batch sampler
  readout.rs       softmax, sampling, Utf8Masker (validation bitmask)
  engine.rs        Trainer + Generator loops (scheduling, loss, evolve trigger)
  backend/mod.rs   trait contract (below)
  backend/cpu.rs   reference implementation (Phase A)
  backend/gpu.rs   wgpu implementation (Phase B)
  backend/shaders/ (Phase B)
tests/             integration tests (also the only way we can "run" the binary: no shell)
ARCHITECTURE.md, IMPL_NOTES.md, README.md, Cargo.toml
```

## 3. Tensor state (identical for both backends)

Dimensions: `N = n_max` (includes the first `A = 256` byte anchors), `H = N-256` hidden slots,
`B = batch` streams. All matrices row-major flat, index `[i*N + j]` / `[b*N + i]`.

Device tensors (f32 unless noted):

| id | shape     | meaning |
|----|-----------|---------|
| W, T, W_eff, DW, DT, M_edge, age | N×N | symmetric weights W=Wᵀ, diagonal 0; directed time traces T (row=source/past, col=target/present); W_eff=W⊙M_edge; ΔW/ΔT accumulators; adjacency mask (f32 0/1, symmetric); age (f32) |
| S, S_old, S_free, S_clamped, I_time | B×N | live states, previous states, snapshots, `I_time = S_old @ T` |
| R | B×256 | per-stream refractory of anchors |

CPU-resident `Topology`: `m_node[N]` (0/1 f32), `bias[N]` (always 0.0 — spec has no bias
learning rule; documented deviation), `base_decay[N]`, `dissonance[N]`, `cooldown[N] (u32)`,
`freq[256]` (target-byte running frequency, init `1e-3`).

**Invariants (must hold at all times, enforced by every mutating op):**
1. `W[i,j] == W[j,i]` (symmetry, incl. after updates; update kernel writes/updates BOTH).
2. `diag(W) == diag(T) == 0`, `diag(M_edge) == 0`.
3. `M_edge` symmetric; `(W ⊙ ¬M_edge) == 0` and `(T ⊙ ¬M_edge) == 0`
   (entries *under* a cleared mask are zeroed).
4. `W_eff == W ⊙ M_edge` (rebuilt after init and after every topology mutation).
5. `S ∈ [-1,1]` always (tanh guarantees; clamped anchors too).
6. Dead nodes (`m_node==0`) contribute nothing: their W/T rows/cols are zero.

## 4. Shared graph init (`topology::init_graph(seed, cfg)`)

Deterministic via `rand_chacha(seed)`, used by BOTH backends so init is bit-identical:

- nodes 0..255 = anchors (`m_node=1`); hidden `256..256+n_init`: `m_node=1`,
  `base_decay` log-spaced in `[0.1, 0.9]` (v2.0 §3), bias 0.
- edges: anchor↔hidden each with prob `init_anchor_edge_p=0.10`, `w ~ N(0, 0.05²)`;
  hidden↔hidden each with prob `init_hidden_edge_p=0.02` (documented addition — spec only
  defines anchor↔hidden and synaptogenesis; a star graph alone cannot propagate energy
  between hiddens), `w ~ N(0, 0.05²)`. M_edge=1 for both orientations of every edge,
  W stored symmetric, T all 0, age 0.
- S=S_old=S_free=S_clamped=0, R=0, D=0, cooldown=0.

## 5. Canonical cycle math (BINDING — CPU and GPU must match)

Params: `λ` (damping), `β` (nudge), `K_free`, `K_clamp` (default 12 / 6 per v3.0),
`refractory_mode` (default `Current`), per-stream `eta_lut[b] = η / sqrt(freq[target_b]+0.01)`,
`norm_lut[b] = 1 / sqrt(freq[target_b]+0.05)` (computed CPU-side by engine).

`fn train_step(prev_inputs, inputs, targets, eta_lut, norm_lut, reset) -> Vec<[f32;256]>`:

```
 1. S_old = S                     (copy)
 2. for hidden i:                 α_eff = α_i + (1−α_i)·(S_old[·,i])²·0.5
                                  S[·,i] = α_eff·S_old[·,i] ⊙ m_node[i]        (v2.1 Fix#5)
    anchors: S[·,0:256] = 0
    refractory:  R[b,c] = 0.5·R[b,c] + 0.4·(c == inputs[b])        (mode Current, default)
                 R[b,c] = 0.5·R[b,c] + 0.4·(c == prev_inputs[b])   (mode Previous, v2.1-literal)
    reset flags: if reset[b]: S[b,:]=0, S_old[b,:]=0               (v3.0 TBPTT tip)
 3. input clamp: S[b, inputs[b]] = 1.0
 4. I_time = S_old @ T              (T is mask-clean by invariant 3)
 5. FREE RELAX, k = 1..K_free:      for node i, using current S (call it s_i):
      anchor i<256:   s_i==inputs[b] ? 1.0 : tanh(bias_i + 0.3·Σ_j W[j,i]·S[j] + I_time[b,i] − R[b,i] − λ·s_i)
      hidden i≥256:   tanh(bias_i + Σ_j W[j,i]·S[j] + I_time[b,i] − λ·s_i) ⊙ m_node[i]
      (v2.1 Fix#1/#3: 0.3 damps symmetric anchor feedback so τ dominates on the output side)
 6. S_free = S  (copy)
 7. ANCHOR NUDGING (targets, v3.0 step 3 / v2.1 step 3):
      S[b,c] = (1−β)·S_free[b,c] + β·(+1)  if c == targets[b]
      S[b,c] = (1−β)·S_free[b,c] + β·(−1)  else if S_free[b,c] > 0
 8. CLAMPED RELAX, k = 1..K_clamp:  hidden only, same hidden formula as (5) with anchors
      held at their nudged values.                       → S holds s^clamped
 9. S_clamped = S  (copy)
10. DISSONANCE (v3.0 4.1.1):  D[i] = 0.95·D[i] + (1/B)·Σ_b |S_clamped[b,i] − S_free[b,i]|·norm_lut[b]
11. HEBBIAN BATCH UPDATE (v3.0 step 4): scale rows by sqrt(eta_b):
      G1=sqrt(eta)·S_clamped, G2=sqrt(eta)·S_free, G3=sqrt(eta)·S_old, G4=(S_clamped−S_free)·sqrt(eta)
      DW = (G1ᵀ@G1 − G2ᵀ@G2)/B ;  DT = (G3ᵀ@G4)/B
      W = W + sym(DW)⊙M_edge   (sym(DW)=½(DW+DWᵀ), diagonal forced 0)
      T = T + DT⊙M_edge
12. S = S_clamped  (copy; next cycle's memory shift starts from settled state)
returns anchors of S_free (B×256) for readout/loss.
```

`fn infer_step(inputs, reset)`: steps 1–6 only (states stay free; no nudging/learning).

## 6. Topological evolution (every `M = topology_period` steps; default 64 — v3.0)

Engine reads `M_node` (kept CPU-side) and `read_dissonance()`, then:

**Mitosis (v3.0 4.1):** engine picks up to `k_split=8` parents i≥256 with
`D_i > θ_split (4.0)`, `cooldown==0`, `m_node==1` (topk of D). Children = first free slots
(`m_node==0`). Engine mutates metadata (child `base_decay = clip(parent + N(0,0.2), 0.1, 0.98)`,
cooldown 500 both, D 0 both) and calls `apply_mitosis(pairs)`:

```
 for (p, c):  for each j ∉ {p,c} (hash-splitmix bit r, deterministic):
     if M_edge[p,j]==1 && r:         # child receives the edge (exclusive 50/50, v2.1 Fix#4)
        W[c,j]=W[j,c]=W[p,j]±0.02 ; W[p,j]=W[j,p]=0 ; M_edge toggles follow
        T[c,j] = T[p,j]±0.02 ; T[p,j]=0 ; T[j,c]=T[j,p] ; T[j,p]=0
     elif M_edge[p,j]==1: parent keeps, break symmetry with small noise on moved side only
 bridge: M_edge[p,c]=M_edge[c,p]=1, W[p,c]=W[c,p]=0.05, age=0
 rebuild W_eff + resync topology buffers
```

**Engine cooldown tick:** every evolve `cooldown[i] = max(0, cooldown[i] - M)`.

**Synaptogenesis (v3.0 4.2):** `C = (1/B)·S_oldᵀ @ S_clamped` (fused in its GEMM);
where `|C[i,j]| > θ_corr(0.5) && M_edge[i,j]==0 && m_node[i]==m_node[j]==1 && i≠j` and
`hash(i,j,salt) < p_syn(0.01)`: `M_edge[i,j]=M_edge[j,i]=1`, `T[j,i] = 0.01·sign(C[j,i])`
(directed j→i; W stays 0). Rebuild W_eff.

**Pruning (v3.0 4.2):**
```
weak = (|W|<0.005) ∧ (|T|<0.005) ∧ (M_edge==1)
age  = (age+1)·weak else 0 ;  if age > age_max(250): M_edge=0 (both orientations) → zero W/T there
isolated hidden (empty M_edge row) → m_node=0, D=0, cooldown=0
rebuild W_eff
```
`synaptogenesis_and_prune` returns `EvolveReport { bridges, pruned_edges, killed_nodes }`.

## 7. Backend trait (BINDING — Phase B binds to exactly this)

```rust
pub enum RefractoryMode { Current, Previous }
pub enum StateSnapshot { Live, Old, Free, Clamped }
pub enum MatrixSnapshot { W, T, MEdge, Age }

pub trait Backend: Send {
    fn build(cfg: &SimConfig, topo: &Topology, seed: u64) -> anyhow::Result<Self> where Self: Sized;
    fn n_max(&self) -> usize;
    fn num_streams(&self) -> usize;

    fn train_step(&mut self, prev_inputs: &[u8], inputs: &[u8], targets: &[u8],
                  eta_lut: &[f32], norm_lut: &[f32], reset: &[bool])
                  -> anyhow::Result<Vec<[f32; 256]>>;
    fn infer_step(&mut self, inputs: &[u8], reset: &[bool]) -> anyhow::Result<Vec<[f32; 256]>>;

    fn apply_mitosis(&mut self, pairs: &[(u32, u32)]) -> anyhow::Result<()>;
    fn synaptogenesis_and_prune(&mut self, p: &EvolveParams) -> anyhow::Result<EvolveReport>;

    fn sync_topo(&mut self, topo: &Topology) -> anyhow::Result<()>;
    fn read_dissonance(&mut self) -> anyhow::Result<Vec<f32>>;

    // debug / parity (cheap: only used by tests & evolve every M steps)
    fn read_states(&mut self, w: StateSnapshot) -> anyhow::Result<Vec<f32>>;   // B×N
    fn read_matrix(&mut self, w: MatrixSnapshot) -> anyhow::Result<Vec<f32>>;  // N×N
}
```

Constructor runs §4 init internally and uploads everything. CPU metadata (freq, cooldown,
m_node) stays in `Topology`, which the **engine** owns; during evolve the engine refreshes
it from `read_dissonance`/`EvolveReport` and passes the updated `Topology` back via
`sync_topo`.

## 8. Engine & CLI

`Trainer`: steps the batch (per stream: `inputs_b = corpus[cursor_b]`, `targets_b =
corpus[cursor_b+1]`, wrap-around with per-stream start offsets), computes `eta_lut/norm_lut`
from `freq` (`freq[c target] ← 0.999·f + 0.001`), tracks loss in **bits/byte**:
`mean_b −log2 softmax_T(S_free anchors, mask input anchor)[targets_b]`, resets every
`reset_every=2048` steps ~10% of streams (hash-RNG), triggers evolution every `M` steps.
`Generator` (B=1): `infer_step` → mask (exclude current input anchor when
`mask_input_readout=true` + UTF-8 validity from `Utf8Masker`) → temperature softmax → sample
→ last byte becomes next input; `Utf8Masker` enforces valid UTF-8 (continuations after
`C2–F4` leads incl. the `E0/ED/F0/F4` boundary cases; `C0,C1,F5–FF` never emitted).

CLI (clap): `teen3 train --corpus <file> --steps N [--batch B] [--n-max N] [--seed S]
[--backend cpu|gpu|auto] ...`, `teen3 generate --bytes N [--prompt "text" | --prompt-file <file> | --prompt-hex ..]`, `teen3 bench
--steps N`, `teen3 parity` (Phase B). Defaults: `n_max=2048`, `batch=16`, seed 42,
v2.1/v3.0 hyperparams (η=0.015, β=0.1, λ=0.15, θ_split=4.0, cooldown=500, M=64).

## 9. Precision, perf notes

f32 everywhere in v1 of this implementation (WebGPU storage buffers support f32 universally;
the spec's bf16 maps to a future `shader-f16`/packed-bf16 path — documented, not blocking).
W_eff rebuilt once per init/evolve, not per step. Relaxation dominates: per step
`1×(S_old@T) + K_free×(S@W) + K_clamp×(S@W)` GEMMs of shape B×N×N + 2 small-K (B) N² GEMMs
for Hebbian + 1 fused for synaptogenesis. WGSL matmul = classic 16×16 tiled kernel
(256 threads/workgroup, workgroup memory staging); elementwise ops as dedicated kernels,
NOT fused into the GEMM. GPU RNG = splitmix64 on `(global_invocation_id, salt)`; the SAME
splitmix64 is implemented in Rust wherever the CPU must replicate a GPU hash decision
(split mask, synaptogenesis coin flips) — kept identical bit-for-bit.

## 10. Testing strategy (tests are the only execution channel — no shell here)

- unit: `Utf8Masker`, softmax, init reproducibility (same seed ⇒ identical arrays),
  invariant checks after init / steps / evolve.
- integration (tiny sizes: n_max=320, n_init=64, B=2, K=3): train N steps ⇒ bpp finite,
  S in bounds, invariants hold; `--backend cpu` path exercised end-to-end like the CLI.
- evolution micro-tests: forced mitosis pairs, pruning of an injected dead edge.
- Phase B adds: GPU-vs-CPU parity after single steps (rel. tol ≤ 2e-3, f32 reduction order
  differs), identical split decisions, structural invariants on GPU tensors, adapter-missing ⇒
  test SKIPS gracefully (never fails on machines without GPU).

## 11. Milestones / delegation

- **Phase A (subagent 1):** everything except `backend/gpu.rs` + WGSL; CLI runs with
  `--backend cpu` (gpu returns a clear `anyhow` error). cargo build + cargo test green.
- **Phase B (subagent 2):** `backend/gpu.rs` + WGSL kernels (mem-shift, clamp/scatter,
  I_time GEMM, relax loop, readout-gather, scaled copies, Hebbian GEMMs, sym+mask+add,
  dissonance, mitosis-split, synaptogenesis GEMM, prune, W_eff rebuild), adapter/backend
  selection with graceful CPU fallback, parity + bench, `teen3 bench` numbers in README.
- **Phase C (subagent 3):** polish: README, IMPL_NOTES finalizing, integration smoke,
  hyperparam defaults audit, optional checkpoint save/load if it stays cheap.

**Deviations from spec (recorded, flags default as noted):** readout/loss exclude the clamped
input anchor (`mask_input_readout=true`); refractory defaults to inhibiting the *current*
input byte (flag for v2.1-literal previous-byte mode); bias fixed 0; f32 instead of bf16;
hidden↔hidden init density 0.02 added for connectivity.

---

## 12. Phase B addendum (recorded contract deviations — do not edit §1–11)

* **Splitmix32 synaptogenesis gate (§6).** WGSL has no 64-bit integers, so the
  synaptogenesis coin flip uses a shared 32-bit chain
  `splitmix32(splitmix32(i) ^ j) ^ salt` with threshold `u31 < ceil(p_syn·2^31)`
  (f32-safe); the CPU backend switched to the SAME gate (mirrored in
  `backend::topo_ops`) so both backends accept the identical (i, j, salt) set.
  This documents §9's splitmix64-on-CPU note as realized: mitosis decisions
  remain 64-bit (below), the synaptogenesis gate is 32-bit shared.
* **Mitosis splitting: CPU-decided, GPU-uploaded (§6/§9).** mitosis-split is
  listed as a Phase-B kernel; its realization is the shared Rust body
  `topo_ops::mitosis_apply` (exact splitmix64 row hash as cpu.rs) whose result
  tensors are uploaded by `apply_mitosis` (N×N readback + `queue.write_buffer`
  + a `k_w_eff` rebuild dispatch). Rationale: no u64 in WGSL; structural ops
  run once per M=64 steps so upload cost is amortized. Relaxation/learning/
  synaptogenesis/pruning ARE fully GPU per §5/§6.
* **`teen3_tanh` (§5).** The WGSL builtin `tanh` (naga→`exp`) carries ~1e-7
  noise for tiny arguments, which the step-7 nudge branch can amplify beyond
  the §10 tolerance within a single step; the WGSL module ships a parity-grade
  piecewise `teen3_tanh` (series for |x|<0.35, cancellation-free exp form
  above, exact ±0/±1) that agrees with libm tanhf to ≤ ~2 ulp. CPU behavior
  is UNTOUCHED (`f32::tanh`). Measured 1-step CPU↔GPU parity: 3.7e-9 (W).
* **Parity horizon (§10).** The binding 2e-3 tolerance is verified at the
  "parity after single steps" horizon (1 train step + forced evolve; 3 steps),
  with the CLI defaulting to `--steps 2` and exiting nonzero on mismatch.
  Longer horizons drift chaotically (nudge knife-edge → Hebbian feedback,
  ~3×/step); the 12-step horizon is test-asserted only as a documented bound
  (≤ 5e-2), never as contract parity.
* **Isolated-hidden fixpoint (§6).** The GPU evolve runs one detect/kill pass
  per call (like the Phase A CPU sweep); a node that becomes isolated only
  after another node's death *within the same sweep* is reclaimed on the next
  evolve call. The CPU backend now uses the shared `topo_ops::isolated_fixpoint`
  helper (same single-pass behaviour, shared code).
* **f32-not-bf16 note unchanged** (§9): both backends keep f32; bf16 remains
  future work.

---

## 13. Phase C addendum (2026-12-12 — polish, checkpointing; §1–12 untouched)

* **Hyperparameter defaults audit (§8/§9 vs `config.rs` vs specs).** Every
  CLI/default value in `config.rs` was cross-checked against v2.0 §3 (init
  density/σ), v2.1 §3–§5 (cycle constants, decay clip, σ 0.2, cooldown 500,
  θ_split 4.0, η/β/λ) and v3.0 §3–§5 (K_free=12, K_clamp=6, M=64, k_split=8,
  θ_corr 0.5, p_syn 0.01, age 250, weak 0.005, TBPTT 2048·10%): **no
  mismatches; code unchanged.** Two spec-version supersessions are worth
  recording because they look like mismatches when reading only the older
  specs: (a) *K_free/K_clamp* — v2.1 recommends 15/8, the implementation
  baseline is v3.0 (§5 binding), which fixes **12/6** ("default 12 per
  v3.0"); (b) *decay mutation + clip* — v2.0 says `clip(α + N(0,0.15),
  0.05, 0.95)`, v2.1 supersedes with **`N(0,0.2)` clipped to `[0.1,0.98]`**.
  Both implemented values are the newer spec's, per the contract's basis
  ("v2.1's hardening fixes", "semantics follow v3.0"). `n_max=2048`/`batch=16`
  are the §8 binding CLI defaults, deliberately below v3.0's 8k–64k/B≥256
  *scaling targets* (those address the PyTorch/JAX reference hardware). The
  full audit table lives in README.md ("Hyperparameter defaults audit").
* **Optional checkpointing — implemented as the cheapest contract-compliant
  design (§11 "optional … if it stays cheap").** New `src/checkpoint.rs`
  (hand-rolled, **no new dependency**; Cargo.toml unchanged), format
  `TEENCPT1` v1: 8-byte magic + `u32` format version + section table
  (`u32` id, `u64` byte length) + concatenated payloads (10 `cfg` provenance
  tag, 11 `meta` = engine `Topology` with D harmonized to the backend's live
  accumulator, 12 `tens` = W/T/M_edge/age + S/S_old/S_free/S_clamped + D,
  13 `xs` = refractory R + `last_inputs` + `syn_salt` (resumable files
  only), 14 `corpus` + per-stream cursors, 15 `run` = trainer counters +
  loss trace; f32 as exact bit patterns, little-endian). CLI:
  `train --save <path>` (plus `--save-every K`); resume via
  `train --load <path> [--continue-steps N]`.
* **The §7 binding trait is UNCHANGED.** Checkpoint I/O is a separate opt-in
  trait (`checkpoint::CheckpointIo`) exposed through a *defaulted*
  `Backend::as_checkpoint_io()` hook that returns `None` unless a backend
  opts in — every §7 signature and all engine/backend math stay as-is.
* **CPU = resumable full-state; GPU = snapshot-only.** The CPU reference
  backend implements `CheckpointIo` and exports state NOT reachable via the
  §7 `read_*` accessors (R, `last_inputs`, `syn_salt`) — omitting any of
  those would desynchronize the next refractory charge / evolve call and
  break a bit-identical resume. The GPU backend does NOT implement the hook
  (device buffers are upload-maintained, §12) and receives snapshot files
  written from §7 reads only (`train --save --backend gpu` warns and writes
  a valid, non-resumable snapshot; `resume` refuses it with a clear error).
  This mirrors §12's structural-ops design: checkpointing follows each
  backend's state ownership.
* **Checkpoint determinism contract.** save → load → continue on the CPU
  backend reproduces the uninterrupted run **bit-for-bit** (f32 compared via
  `to_bits`), asserted in `tests/checkpoint.rs`
  (`checkpoint_resume_is_bit_identical_with_evolution`, the save point
  positioned so evolve calls fire on both sides). The file carries
  everything the cycle consumes: tensors (incl. R/D/syn_salt), engine
  `Topology` (freq/cooldown/m_node/decay), corpus + cursors and the counters
  that drive scheduling (`stats.steps % topology_period`, `% reset_every`).
  Not serialized (and why): `I_time`/scratch GEMM buffers are recomputed
  every step, `W_eff` is rebuilt exactly on restore (invariant 4).
* **Integration smoke + CPU-only parity path.** `tests/integration.rs`
  gained a CLI-shaped end-to-end train smoke through the *real* dispatch
  (`backend::instantiate`, `Box<dyn Backend>`, 200 steps, finite positive
  bpp, diag(W)==0, evolve-schedule checks) and a CPU-only `parity`
  stub-shape test asserting exact (0-diff) comparison behaviour; the `teen3
  parity` GPU arm is unchanged. Tests 73 → 82 (that round); the 2026-12-14
  review round (F6/F7/F9/F11/F13/M1–M6, default-size + validate-battery +
  F4/F5/F11 regressions, misleading-test repairs) brought the total to 101,
  and the GPU round (F1 pin + F3/F10 scaling-limit unit test + the TBPTT
  schedule regression) to 104.
  All green (GPU-dependent tests still skip gracefully without an adapter).
  CPU determinism and GPU parity are untouched: all Phase A + B suites pass
  with the same outcomes; this round additionally asserts the checkpoint
  atomic+streaming rework is byte-identical (the bit-identical-resume test
  is unchanged and passing) and adds the M2 restore sanitizer (a no-op for
  well-formed files, verified bit-exactly).

---

## 14. Review-round addendum (2026-12-14 — CPU/checkpoint/CLI hardening)

Binding-record of the review's CPU-side fixes (GPU/engine fixes are recorded
by their owners; IMPL_NOTES.md carries the factual summaries):

* **F6 (CPU evolve transient).** `CpuBackend::synaptogenesis_and_prune`
  reuses a lazily-allocated N² correlation scratch (`c_scratch`, dead between
  evolve calls, zero-filled per call — the accumulate requires the exact-zero
  start for bit-exactness). The separate `×(1/B)` scaling pass is FOLDED into
  the threshold comparison (`|C_raw| > θ_corr·B`; algebraically identical —
  bridges use `0.01·sign(C)`, magnitude-fixed, so no other consumer read the
  scaled values). Relaxation math untouched.
  **rebuild_w_eff decision: 2 → 1 gated pass per evolve** — the intermediate
  rebuild (after the synaptogenesis mask-writes) served only to keep the
  invariant-4 bookkeeping fresh midway; the final rebuild re-establishes it
  and relaxation reads raw W (not w_eff), so the intermediate pass was
  provably redundant.
* **F13 (CPU w_eff).** Documented-only + debug-gated hybrid: the field STAYS
  (built eagerly at `build` — byte-identical GPU-parity artifacts; rebuilt
  eagerly in `restore_full_state` — checkpoint compat + the M2 sanitizer
  contract), the per-evolve maintenance is `#[cfg(debug_assertions)]`
  ("maintained for debug validation & checkpoint compat; never read on the
  relaxation path (GPU consumes W_eff; CPU relaxes raw W)"). Checkpoint
  bytes and relaxation values are unchanged by either choice; the private
  invariant-4 test pins the field in debug/test builds.
* **F7 (checkpoints).** Atomic save = sibling temp (`{path}.tmp{pid}-{nanos}`,
  same directory/mount) + `sync_all` + `fs::rename`; streaming encode via
  `bytemuck::cast_slice` on little-endian hosts (per-element byte-reversed
  path kept behind `#[cfg(target_endian = "big")]`); streaming load through a
  seeked `BufReader`. M1: trailing bytes after the last section rejected;
  meta/tens lengths cross-checked against the tag BEFORE bulk parses.
  M2: `W ⊙= M_edge, T ⊙= M_edge` restore sanitizer (CPU backend).
  M3: checked count·elem arithmetic; loss-trace↔steps cross-check on
  resumable files (snapshot exports keep their inspection-artifact traces).
* **CLI.** F9 (`--prompt-hex` non-hex Unicode → clean error; pure
  `parse_prompt_hex` helper, byte-pair arithmetic decode), M4 (`--load`
  × non-CPU `--backend` → hard error), M5 (`generate` trims
  `incomplete_tail_len()` before `from_utf8_lossy`), M6 (bench `--large`
  validates + checked n_max·2 + no-adapter grace).
* **M15 (topo_ops).** `mitosis_apply` documents the stale-age-under-cleared-
  mask behaviour as masked-out dead weight zeroed by the next prune sweep;
  duplicate-parent invariant pinned with a `debug_assert`.
* **Test additions.** Default-size (2048/B=16) full-cycle invariants (live,
  ~17 s measured — not ignored); M2 corrupt-file repair; F9 regression at the
  parser level; F11 negative battery (5 messages); F4 regression
  (memory participation: always-reset vs carried-state inference diverge);
  F5 regression through `Trainer::evolve` (no resurrection, no re-kill);
  EvolveReport counts vs structural ground truth; the three misleading tests
  repaired to assert their named intent.

---

## 15. Review-round addendum (GPU — 2026-12-14, second wave)

The GPU round landed after a first implementation attempt was aborted
mid-flight; the shipped design supersedes the aborted attempt as follows:

* **F1 (stale `W_eff` — the GPU net stopped learning after step 1).**
  `k_hebb_apply_w` maintains `W_eff` INCREMENTALLY (bind-group slot 4 = the
  real `w_eff` buffer): every masked-in write of `W` writes the same value to
  both orientations of `W_eff`, diag forced 0; `k_prune` zeroes `W_eff` at
  its kill sites (slot 6). The evolve-path `k_w_eff` rebuild remains the
  authority (see F2). Pin: `w_eff_tracks_w_after_hebbian_updates_without_a_rebuild_f1`
  — `W_eff == W ⊙ M_edge` bit-exactly after 2 train steps with NO rebuild in
  between (this is the test class that would have caught the defect; the
  old tolerances masked it at 1-step/3-step horizons).
* **F2 (evolve-path `k_w_eff` no-op).** The `WEff` uniform slot is now
  STAGED in `synaptogenesis_and_prune` alongside the other six — the rebuild
  dispatch no longer reads `n = 0` from the zero-bombed staging area, so
  mitosis-free evolves restore `W_eff == W ⊙ M_edge` after prune/kill exactly
  like the CPU (`cpu.rs` rebuilds unconditionally).
* **F3/F10/F14 (scaling).** `acquire(n)` demands limits from the adapter
  (`max_buffer_size`, `max_storage_buffer_binding_size` raised to their
  adapter maxima — wgpu defaults capped N at 5793 for bindings / 8193 for
  buffers, making the documented 8192 target unreachable), fails LOUDLY with
  the byte math and the largest feasible n when the adapter cannot cover
  `4·n²` per tensor (so `--backend auto` prints a real diagnostic instead of
  silently falling back to a multi-minute CPU run), and refuses
  `n > 65536` up front (`N_MAX_INDEX_CEILING` — the flat u32 `i*n+j` space
  saturates at exactly 2³²−1; beyond it kernels wrap silently). Pure math
  pinned adapter-less: `scaling_limit_math_f3_f10`.
* **F8 (mitosis round-trips) — shipped as a batched readback, NOT the
  aborted device-patch kernel.** A first implementation added a
  `k_mitosis_patch` kernel replaying the split on device from pre-staged
  decision bits; it was removed as UNSOUND: `mitosis_split_row` decides each
  pair against the mask state as mutated by all EARLIER pairs of the same
  call (sequential dependency), so a single concurrent dispatch keyed on
  pre-call state cannot reproduce the CPU decisions bit-exactly — and
  per-pair device dispatches would reintroduce the round-trip cost being
  optimized away. Shipped instead: the four structural tensors + D are read
  back in ONE encoder (one submit/poll-wait instead of four) through a
  dedicated 4-slot 256-aligned staging buffer, patched by the SHARED
  `topo_ops::mitosis_apply` (bit-exact by construction), then uploaded.
  Host-side transients per call are unchanged; the device round-trips drop
  4 → 1 submit. Full patching (2·2N writes per pair per tensor) remains
  possible as a per-pair sequential kernel chain and is recorded as future
  work for the 8k rung.
* **F12 (k_iso_decide full-row scan).** Row-OR accumulation without `break`
  — result-identical to the CPU's short-circuiting `.all()` (verdict depends
  only on whether ANY live entry exists in the row), no divergent-exit
  hazard.
* **M11 (readback hygiene).** `read_via`/`read_mapped_slice` return
  `Result`: map errors are propagated (previously swallowed) and length
  mismatches are loud (previously silently truncated via
  `min(view.len())`, which could desynchronize CPU mirrors without a
  diagnostic). Mapped ranges carry an explicit 256-B-aligned offset so the
  batched mitosis slots share one staging buffer.
* **M12/M13 (comments).** The `k_iso_apply` row/column overlap is documented
  as a benign same-value double write; the WGSL header's "8 bytes per word"
  (it is 4) and the slot/entry-point counts were corrected, and the W_eff
  invariant is documented at the kernel.
* **MatrixSnapshot::WEff.** New readback variant for the F1 pin. The GPU
  returns its device `W_eff`; the CPU computes `W ⊙ M_edge` on demand (its
  own field is debug-gated, review F13 — the on-demand product is the
  invariant-4 value either way).
