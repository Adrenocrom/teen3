//! TEEN-UTF8 — Rust + WebGPU implementation (Phase A: CPU reference backend;
//! Phase B: wgpu GPU backend; Phase C: polish + optional checkpointing).
//!
//! See ARCHITECTURE.md (binding contract). Module map:
//! * [`config`] — `SimConfig`, `EvolveParams`, all hyperparameters.
//! * [`topology`] — CPU-resident node metadata + shared deterministic graph init.
//! * [`data`] — byte corpus loading (real file or deterministic synthetic fallback)
//!   and the per-stream cursor batch sampler.
//! * [`readout`] — temperature softmax, sampling, `Utf8Masker`.
//! * [`engine`] — `Trainer` (loss in bits/byte, frequency tracking, LUTs, evolution
//!   scheduling) and `Generator` (mask + sample loop).
//! * [`backend`] — binding backend trait; `backend::cpu` reference implementation,
//!   `backend::gpu` Phase B (wgpu 24 + WGSL kernels in `backend/shaders/`),
//!   `backend::topo_ops` shared deterministic structural-op helpers.
//! * [`checkpoint`] — Phase-C optional `train --save/--load` format (`TEENCPT1`);
//!   hand-rolled, self-describing, no new dependency (ARCHITECTURE.md §13).
//!
//! The raised recursion limit accommodates the wgpu 24 auto-trait (Send/Sync)
//! proof for the buffer-holding GPU backend struct (noted in IMPL_NOTES.md).

#![recursion_limit = "512"]

pub mod backend;
pub mod checkpoint;
pub mod config;
pub mod data;
pub mod engine;
pub mod readout;
pub mod topology;

/// Crate version (used by the CLI banner).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
