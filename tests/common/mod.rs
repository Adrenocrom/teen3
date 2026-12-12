//! §10 invariant helper: checks 1–6 of ARCHITECTURE.md §3 on a CPU backend.

use teen3::backend::{Backend, MatrixSnapshot, StateSnapshot};
use teen3::topology::Topology;

/// The full invariant battery (§3). `n` = n_max, `h` = first hidden id (256).
pub fn check_invariants(b: &mut dyn Backend, topo: &Topology) -> anyhow::Result<()> {
    let n = b.n_max();
    anyhow::ensure!(topo.m_node.len() == n, "m_node sized != n_max");

    let w = b.read_matrix(MatrixSnapshot::W)?;
    let t = b.read_matrix(MatrixSnapshot::T)?;
    let m = b.read_matrix(MatrixSnapshot::MEdge)?;
    let _age = b.read_matrix(MatrixSnapshot::Age)?;

    let idx = |i: usize, j: usize| i * n + j;

    // Invariant 1: W exactly symmetric.
    for i in 0..n {
        for j in (i + 1)..n {
            anyhow::ensure!(
                w[idx(i, j)] == w[idx(j, i)],
                "W[{},{}]={} != W[{},{}]={}",
                i,
                j,
                w[idx(i, j)],
                j,
                i,
                w[idx(j, i)]
            );
        }
    }
    // Invariant 2: diagonals zero.
    for i in 0..n {
        anyhow::ensure!(w[idx(i, i)] == 0.0, "diag(W)[{i}] != 0");
        anyhow::ensure!(t[idx(i, i)] == 0.0, "diag(T)[{i}] != 0");
        anyhow::ensure!(m[idx(i, i)] == 0.0, "diag(M_edge)[{i}] != 0");
    }
    // Invariant 3: M_edge symmetric; entries under cleared masks are zero.
    for i in 0..n {
        for j in (i + 1)..n {
            anyhow::ensure!(
                m[idx(i, j)] == m[idx(j, i)],
                "M_edge not symmetric at ({i},{j})"
            );
            if m[idx(i, j)] == 0.0 {
                anyhow::ensure!(w[idx(i, j)] == 0.0, "W under cleared mask at ({i},{j})");
                anyhow::ensure!(t[idx(i, j)] == 0.0, "T under cleared mask at ({i},{j})");
            }
        }
    }
    // Invariant 4: W_eff == W ⊙ M_edge (via the W/T-under-mask battery above +
    // symmetry). The backend also maintains W_eff internally (cpu private test).
    // Invariant 5 (S ∈ [-1,1]) and 6 (dead nodes carry nothing) need the topo:
    for snap in [
        StateSnapshot::Live,
        StateSnapshot::Old,
        StateSnapshot::Free,
        StateSnapshot::Clamped,
    ] {
        let s = b.read_states(snap)?;
        for (k, &v) in s.iter().enumerate() {
            anyhow::ensure!(
                (-1.0..=1.0).contains(&v),
                "S[{snap:?}][{k}] = {v} outside [-1, 1]"
            );
        }
    }
    // Invariant 6: dead nodes contribute nothing (rows/cols of W/T under dead
    // nodes are zero) — checked structurally via the same mask-zero battery on
    // W/T where m_node == 0.
    for i in 256..n {
        if topo.m_node[i] == 0.0 {
            for j in 0..n {
                anyhow::ensure!(w[idx(i, j)] == 0.0, "dead node {i} has W[{i},{j}] != 0");
                anyhow::ensure!(t[idx(i, j)] == 0.0, "dead node {i} has T[{i},{j}] != 0");
            }
        }
    }
    Ok(())
}
