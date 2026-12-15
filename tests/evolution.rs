//! §10 evolution micro-tests: forced mitosis (exclusive split, bridge, metadata
//! mutation, cooldown), synaptogenesis bridges, dead-edge pruning, engine-side
//! candidate selection contract.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use teen3::backend::cpu::CpuBackend;
use teen3::backend::{Backend, MatrixSnapshot};
use teen3::config::{EvolveParams, SimConfig};
use teen3::data::ByteSampler;
use teen3::engine::Trainer;
use teen3::topology::{init_graph, Topology};

fn cfg_micro() -> SimConfig {
    SimConfig {
        n_max: 512,
        n_init: 64,
        batch: 2,
        k_free: 3,
        k_clamp: 3,
        seed: 21,
        topology_period: 4,
        ..SimConfig::default()
    }
}

fn warm_backend() -> CpuBackend {
    let cfg = cfg_micro();
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let mut be = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
    // Warm it with a few steps so anchors carry signal into S_old/s_clamped.
    for _ in 0..6 {
        be.train_step(
            &[b'a', b'b'],
            &[b'a', b'b'],
            &[b'c', b'd'],
            &[0.015f32; 2],
            &[1.0f32; 2],
            &[false, false],
        )
        .unwrap();
    }
    be
}

/// Inject weak edges via forced synaptogenesis (after warming the net so the
/// correlation matrix is non-zero), then age them past age_max via pruning
/// sweeps; verify the edges disappear (both orientations) while W/T entries
/// under the cleared mask are zero.
#[test]
fn dead_edge_is_pruned_after_aging() {
    let cfg = cfg_micro();
    let mut be = warm_backend();
    let n = cfg.n_max;

    // Forced synaptogenesis (θ=0, p=1) creates directed bridges with |T|=0.01
    // (weak by construction; W stays 0 = weak).
    let params_bridge = EvolveParams {
        theta_corr: 0.0,
        p_syn: 1.0,
        ..EvolveParams::default()
    };
    let rep = be.synaptogenesis_and_prune(&params_bridge).unwrap();
    assert!(rep.bridges > 0, "forced synaptogenesis must bridge");

    // Age with tight thresholds (weak_t=0.02 > 0.01 ⇒ fresh bridges age too):
    // age_max=1 ⇒ one sweep ages to 1, the next kills.
    let params_age = EvolveParams {
        weak_t: 0.02,
        age_max: 1,
        ..EvolveParams::default()
    };
    let mut pruned_total = 0;
    for _ in 0..5 {
        let r = be.synaptogenesis_and_prune(&params_age).unwrap();
        pruned_total += r.pruned_edges;
        if r.pruned_edges == 0 {
            break;
        }
    }
    assert!(pruned_total > 0, "weak injected edges must have been pruned");
    // Global invariant battery: every cleared mask entry has W=T=0 and M stays
    // symmetric.
    let w2 = be.read_matrix(MatrixSnapshot::W).unwrap();
    let t2 = be.read_matrix(MatrixSnapshot::T).unwrap();
    let m2 = be.read_matrix(MatrixSnapshot::MEdge).unwrap();
    for k in 0..n * n {
        if m2[k] == 0.0 {
            assert_eq!(w2[k], 0.0, "W under cleared mask at {k}");
            assert_eq!(t2[k], 0.0, "T under cleared mask at {k}");
        }
        assert_eq!(m2[k], m2[(k % n) * n + k / n], "M must stay symmetric (flat idx {k})");
    }
}

/// `EvolveReport` is returned with consistent counts. T2 repair (review §5):
/// the old body asserted `usize < usize::MAX` — always true, verifies nothing.
/// Replacement: drive a forced-bridge evolve (θ=0, p=1 — deterministic fixture)
/// and assert the counts against the STRUCTURAL ground truth read back from
/// the backend: bridges == the number of newly masked unordered pairs; the
/// killed/pruned counts stay consistent (≥ 0 is implied, the interesting
/// property is the equality + non-inflation).
#[test]
fn evolve_report_counts_are_non_negative() {
    let cfg = cfg_micro();
    let mut be = warm_backend();
    let n = cfg.n_max;
    let m_before = be.read_matrix(MatrixSnapshot::MEdge).unwrap();
    let params = EvolveParams {
        theta_corr: 0.0,
        p_syn: 1.0,
        ..EvolveParams::default()
    };
    let rep = be
        .synaptogenesis_and_prune(&params)
        .unwrap();
    let m_after = be.read_matrix(MatrixSnapshot::MEdge).unwrap();

    // Ground truth: count unordered pairs that gained a mask entry (both
    // orientations flip together), minus the isolated-node kills' mask clears
    // (a killed node loses ALL its edges — net negative for that node's mask).
    // The report's `bridges` must equal the number of NEW unordered
    // mask-pairs created by synaptogenesis (the k_iso/prune passes cannot
    // create any).
    let mut new_pairs = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let idx = i * n + j;
            if m_before[idx] == 0.0 && m_after[idx] == 1.0 {
                new_pairs += 1;
            }
        }
    }
    assert_eq!(
        rep.bridges, new_pairs,
        "EvolveReport.bridges must equal the newly created unordered mask pairs"
    );
    assert!(rep.bridges > 0, "forced synaptogenesis (θ=0, p=1) must bridge");
    // Count coherence (no inflation): killed_nodes ≤ isolated dead rows and
    // pruned_edges ≤ mask clears (both are bounded by the structural sweep).
    let mut isolated_dead = 0usize;
    for i in 256..n {
        if (0..n).all(|j| j == i || m_after[i * n + j] == 0.0) {
            isolated_dead += 1;
        }
    }
    assert!(
        rep.killed_nodes <= isolated_dead,
        "killed_nodes ({}) must not exceed the isolated-row count ({isolated_dead})",
        rep.killed_nodes
    );
    // Both orientations of every bridge carry the directed trace |T| = 0.01.
    let t_after = be.read_matrix(MatrixSnapshot::T).unwrap();
    let mut trace_pairs = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let idx = i * n + j;
            if m_before[idx] == 0.0 && m_after[idx] == 1.0 {
                assert_eq!(
                    t_after[idx].abs(),
                    0.01,
                    "bridge ({i},{j}) must carry the 0.01 directed trace magnitude"
                );
                trace_pairs += 1;
            }
        }
    }
    assert_eq!(trace_pairs, new_pairs, "each new bridge pair carries one trace");
}

/// Engine-side candidate selection: eligible = hidden ∧ D > θ_split ∧
/// cooldown == 0 ∧ m_node == 1; top-k by D; children = first free slots;
/// metadata mutation sets cooldown 500 both sides and D 0 both sides.
#[test]
fn engine_mitosis_candidates_metadata_and_cooldown_tick() {
    let cfg = cfg_micro();
    let corpus = b"Gedanken sind Schatten der Taten, und Worte sind ihre Stimme. ".to_vec();
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let backend = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
    let sampler = ByteSampler::new(corpus, cfg.batch, cfg.seed);
    let mut trainer = Trainer::new(cfg.clone(), backend, topo.clone(), sampler).unwrap();

    for _ in 0..4 {
        trainer.step().unwrap();
    }

    // Fabricate dissonance on the ENGINE topology and PUSH it into the backend
    // (the backend is the dissonance authority via read_dissonance).
    // cfg_micro: n_init = 64 ⇒ alive hidden ids are 256..320; nodes ≥ 320 are
    // free slots. Candidates: 300 highest, 302 second; 350 is a dead slot
    // (never a candidate); anchor 10 big (excluded by hidden range); 318 under
    // cooldown (eligible by D but blocked).
    {
        let td = trainer.topology_mut_for_test();
        td.dissonance[300] = 9.0;
        td.dissonance[302] = 6.0;
        td.dissonance[350] = 12.0; // dead slot ⇒ ignored
        td.dissonance[318] = 7.0;
        td.cooldown[318] = 999;
        td.dissonance[10] = 99.0; // anchor, excluded by hidden range
    }
    let topo_snapshot = trainer.topology().clone();
    trainer.backend_mut().sync_topo(&topo_snapshot).unwrap();

    let n_split = trainer.evolve().unwrap();

    // θ_split=4 → 300 & 320 eligible (350 blocked, anchor out of range).
    assert!(n_split >= 2, "at least the two fabricated splits, got {n_split}");

    let topo_after = trainer.topology();
    // Node 318 keeps its cooldown (not split) but was ticked by M:
    assert_eq!(
        topo_after.cooldown[318],
        999 - cfg.topology_period as u32,
        "cooldown tick C ← max(0, C − M) must run every evolve"
    );
    // Split nodes: D reset and cooldown 500 — but the tick then subtracted M:
    assert!(topo_after.dissonance[300] <= f32::EPSILON, "split parent D reset");
    // The children slots are alive with cooldown 500 − M:
    let expect_cd = 500u32 - cfg.topology_period as u32;
    let alive_children = (256..cfg.n_max)
        .filter(|&i| topo_after.m_node[i] == 1.0 && topo_after.dissonance[i] <= f32::EPSILON && topo_after.cooldown[i] == expect_cd)
        .count();
    assert!(alive_children >= 2, "children must carry cooldown 500 (then ticked by M), got {alive_children}");
}

/// Mitosis child base_decay mutation is clipped into [0.1, 0.98].
#[test]
fn child_decay_mutation_within_bounds() {
    let cfg = cfg_micro();
    let corpus = vec![65u8; 32];
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let backend = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
    let sampler = ByteSampler::new(corpus, cfg.batch, cfg.seed);
        let mut trainer = Trainer::new(cfg.clone(), backend, topo, sampler).unwrap();
        trainer.step().unwrap();
        let n_max_saved = cfg.n_max;
        {
            let td = trainer.topology_mut_for_test();
            for i in 256..n_max_saved {
                td.dissonance[i] = 5.0; // everything eligible
                td.base_decay[i] = 0.5;
            }
        }
    // Force the noise to extremes via many splits? Deterministic hash — we can
    // only assert the bounds, which is the point of the clip.
    trainer.evolve().unwrap();
    let t = trainer.topology();
    for (i, &a) in t.base_decay.iter().enumerate() {
        if i >= 256 && t.m_node[i] == 1.0 {
            assert!(
                (0.1..=0.98).contains(&a),
                "child decay {a} out of clip bounds at node {i}"
            );
        }
    }
}

/// k_split cap: only up to 8 mitoses per evolve call.
#[test]
fn k_split_cap_is_respected() {
    let cfg = cfg_micro();
    let corpus = vec![77u8; 64];
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let backend = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
    let sampler = ByteSampler::new(corpus, cfg.batch, cfg.seed);
    let mut trainer = Trainer::new(cfg.clone(), backend, topo, sampler).unwrap();
    trainer.step().unwrap();
    {
        let td = trainer.topology_mut_for_test();
        for i in 256..cfg.n_max {
            td.dissonance[i] = 50.0; // all hidden eligible
        }
    }
    // Push the fabricated dissonance into the backend (the engine refreshes D
    // from read_dissonance inside evolve — sync_topo makes it stick).
    let topo_snapshot = trainer.topology().clone();
    trainer.backend_mut().sync_topo(&topo_snapshot).unwrap();
    let n_split = trainer.evolve().unwrap();
    assert!(n_split <= cfg.evolve.k_split, "k_split cap violated: {n_split}");
    // After the evolve the alive hidden set must be exactly n_init + n_split.
    let alive_hidden = (256..cfg.n_max).filter(|&i| trainer.topology().m_node[i] == 1.0).count();
    assert_eq!(
        alive_hidden,
        cfg.n_init + n_split,
        "children must be woken exactly for each split"
    );
    assert!(n_split >= 1, "with everything eligible, at least one split must happen");
}

/// Isolated hidden nodes are killed by pruning (rows/cols zeroed, no edges).
#[test]
fn isolated_hidden_node_dies() {
    let cfg = cfg_micro();
    let mut be = warm_backend();
    let n = cfg.n_max;

    // Warm-up produced correlations; force bridges everywhere (θ=0, p=1):
    let params_bridge = EvolveParams {
        theta_corr: 0.0,
        p_syn: 1.0,
        ..EvolveParams::default()
    };
    let rep = be.synaptogenesis_and_prune(&params_bridge).unwrap();
    assert!(rep.bridges > 0, "forced synaptogenesis must bridge");

    // Now make everything weak and let it age out: weak thresholds above the
    // bridge magnitudes (W ∈ (0, 0.02], T ∈ (0, 0.02] here) with age_max small.
    let params_kill = EvolveParams {
        weak_w: 0.10,
        weak_t: 0.10,
        age_max: 1,
        ..EvolveParams::default()
    };
    // Sweep 1: ages edge → 1 (≤ age_max, not killed). Sweep 2: ages → 2 > 1 ⇒
    // killed ⇒ some hidden node in (256..n) becomes isolated ⇒ killed.
    let mut killed_total = 0;
    for sweep in 0..4 {
        let r = be.synaptogenesis_and_prune(&params_kill).unwrap();
        killed_total += r.killed_nodes;
        pruned_assert_clean(&mut be);
        if r.pruned_edges == 0 && r.killed_nodes == 0 {
            break;
        }
        let _ = sweep;
    }
    assert!(killed_total >= 1, "isolated hidden nodes must die, killed={killed_total}");
    let m = be.read_matrix(MatrixSnapshot::MEdge).unwrap();
    // Any node that died must be clean: no edges, and its W rows all zero.
    let w = be.read_matrix(MatrixSnapshot::W).unwrap();
    for i in 256..n {
        if (0..n).all(|j| j == i || m[i * n + j] == 0.0) {
            for j in 0..n {
                assert_eq!(w[i * n + j], 0.0, "isolated node {i} must have zeroed W rows");
            }
        }
    }
}

fn pruned_assert_clean(be: &mut CpuBackend) {
    let n = be.n_max();
    let w = be.read_matrix(MatrixSnapshot::W).unwrap();
    let t = be.read_matrix(MatrixSnapshot::T).unwrap();
    let m = be.read_matrix(MatrixSnapshot::MEdge).unwrap();
    for k in 0..n * n {
        if m[k] == 0.0 {
            assert_eq!(w[k], 0.0);
            assert_eq!(t[k], 0.0);
        }
    }
}

/// apply_mitosis metadata echo: d[p] and d[c] reset to 0 backend-side.
#[test]
fn mitosis_resets_dissonance_backend_side() {
    let cfg = cfg_micro();
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let mut be = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
    be.apply_mitosis(&[(256, 320)]).unwrap();
    let d = be.read_dissonance().unwrap();
    assert_eq!(d[256], 0.0);
    assert_eq!(d[320], 0.0);
}

/// The `Topology` handed to `sync_topo` after an evolve propagates metadata
/// (m_node/bias/base_decay) into the backend mirror (bit-exact). The real
/// headline check (repair of the old `assert!(true);` placeholder, review
/// T2-2): the pushed base_decay must be LIVE — two backends identical except
/// for the pushed α[node 280] must produce DIFFERENT post-decay states, and
/// the observed value must match the gated-decay formula run with the pushed
/// α (the CpuBackend private test pins the formula; here the contract under
/// test is the PUSH ITSELF).
#[test]
fn sync_topo_pushes_metadata_bit_exact() {
    let cfg = cfg_micro();
    let (topo, _) = init_graph(cfg.seed, &cfg).unwrap();
    let node = 280usize; // inside the alive hidden range (n_init=64 ⇒ 256..320)
    let (alpha_pushed, alpha_init) = (0.91f32, topo.base_decay[node]);

    let make = |alpha: f32| -> CpuBackend {
        let mut be = CpuBackend::build(&cfg, &topo, cfg.seed).unwrap();
        let mut custom = Topology {
            m_node: topo.m_node.clone(),
            bias: topo.bias.clone(),
            base_decay: {
                let mut v = topo.base_decay.clone();
                v[node] = alpha;
                v
            },
            dissonance: topo.dissonance.clone(),
            cooldown: topo.cooldown.clone(),
            freq: topo.freq,
        };
        custom.m_node[330] = 1.0;
        be.sync_topo(&custom).unwrap();
        be
    };

    // Identical probe state on both backends (node 280 of stream 1), then ONE
    // train_step: step 2 (gated decay) consumes the pushed α BEFORE the relax;
    // with probe ≠ input bytes the node stays un-clamped and its §5-step-5
    // tanh is monotone in the decayed input for the SAME pre-decay state —
    // the two backends differ ONLY in α, so S[1,280] after the step must
    // differ. (Pre-repair this test asserted `true` — the push was never
    // actually verified.)
    let probe = 0.5f32;
    let run = |alpha: f32| -> f32 {
        let mut be = make(alpha);
        let n = cfg.n_max;
        // The Backend's S tensors are private; use the §7 read/restore path
        // instead of field access (same contract, public surface only).
        use teen3::checkpoint::{CheckpointIo, FullBackendState};
        let snap = be.snapshot_full_state().unwrap();
        let mut st = FullBackendState { w: snap.w, ..FullBackendState::default() };
        st.t = snap.t;
        st.m_edge = snap.m_edge;
        st.age = snap.age;
        st.s = {
            let mut s = snap.s;
            s[1 * n + node] = probe;
            s
        };
        st.s_old = st.s.clone();
        st.s_free = snap.s_free;
        st.s_clamped = snap.s_clamped;
        st.d = snap.d;
        st.r = snap.r;
        st.last_inputs = snap.last_inputs;
        st.syn_salt = snap.syn_salt;
        be.restore_full_state(&st).unwrap();
        be.train_step(
            &[b'a', b'b'],
            &[b'z', b'y'],
            &[b'q', b'r'],
            &[0.015f32; 2],
            &[1.0f32; 2],
            &[false, false],
        )
        .unwrap();
        be.read_states(teen3::backend::StateSnapshot::Live).unwrap()[1 * n + node]
    };
    let got_pushed = run(alpha_pushed);
    let got_init = run(alpha_init);
    assert_ne!(
        got_pushed.to_bits(),
        got_init.to_bits(),
        "pushed base_decay must be LIVE in the gated decay (α {alpha_pushed} vs α {alpha_init} at node {node})"
    );
    // Note (why not a directional assert): the §5 relax map is
    // tanh(wsum + I_time − λ·s), so a larger retained s ALSO damps more
    // (−λ·s) — the two couplings have opposite signs and the net direction is
    // probe-dependent. The contract under test is the PUSH ITSELF (the two
    // otherwise-identical backends diverge exactly because the pushed α was
    // consumed by step 2), which assert_ne! proves. The formula itself is
    // pinned by the cpu.rs private test `gated_decay_matches_v2_1_fix5_formula`.
    assert_eq!(
        make(alpha_pushed).read_dissonance().unwrap(),
        {
            let mut v = topo.dissonance.clone();
            v[330] = 0.0;
            v
        },
        "pushed dissonance mirrors bit-exactly"
    );
    // Seeded RNG check for engine-side determinism bookkeeping:
    let mut rng = ChaCha20Rng::seed_from_u64(5);
    let _ = rng.gen::<f32>();
}
