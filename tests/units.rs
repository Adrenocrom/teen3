//! §10 unit block: masker boundary cases, softmax, init reproducibility,
//! sampler determinism. (Masker also has in-module units in `src/readout.rs`.)

use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use teen3::config::SimConfig;
use teen3::readout::{normalize, sample_from, softmax_weights, Utf8Masker};
use teen3::topology::init_graph;

// ---------------------------------------------------------------------------
// Utf8Masker — boundary battery (E0 / ED / F0 / F4 + always-masked leads)
// ---------------------------------------------------------------------------

fn allowed(m: &[bool; 256], b: u8) -> bool {
    m[b as usize]
}

#[test]
fn masker_ground_state_mask() {
    let m = Utf8Masker::new().mask_next();
    for b in 0x00u8..=0x7F {
        assert!(allowed(&m, b));
    }
    for b in [0x80u8, 0xBF, 0xC0, 0xC1, 0xF5, 0xFA, 0xFE, 0xFF] {
        assert!(!allowed(&m, b), "{b:#04x} must be masked in ground state");
    }
    for b in [0xC2u8, 0x7F, 0xDF, 0xE0, 0xED, 0xF0, 0xF4] {
        assert!(allowed(&m, b), "{b:#04x} must be allowed in ground state");
    }
}

#[test]
fn masker_c2_requires_continuation_then_ground() {
    let mut mk = Utf8Masker::new();
    mk.feed(0xC2);
    let m = mk.mask_next();
    assert!((0x80u8..=0xBF).all(|b| allowed(&m, b)));
    assert!((0x00u8..=0x7F).all(|b| !allowed(&m, b)));
    assert!(!allowed(&m, 0xC2), "no nested lead");
    mk.feed(0xAE);
    assert_eq!(mk.mask_next()[0x41], true);
}

#[test]
fn masker_e0_a0_bf_only() {
    let mut mk = Utf8Masker::new();
    mk.feed(0xE0);
    let m = mk.mask_next();
    assert!(!allowed(&m, 0x7F) && !allowed(&m, 0x80) && !allowed(&m, 0x9F));
    assert!(allowed(&m, 0xA0) && allowed(&m, 0xBF) && !allowed(&m, 0xC0));
}

#[test]
fn masker_ed_80_9f_only() {
    let mut mk = Utf8Masker::new();
    mk.feed(0xED);
    let m = mk.mask_next();
    assert!(allowed(&m, 0x80) && allowed(&m, 0x9F));
    assert!(!allowed(&m, 0x7F) && !allowed(&m, 0xA0) && !allowed(&m, 0xBF));
}

#[test]
fn masker_f0_90_bf_only() {
    let mut mk = Utf8Masker::new();
    mk.feed(0xF0);
    let m = mk.mask_next();
    assert!(!allowed(&m, 0x80) && !allowed(&m, 0x8F));
    assert!(allowed(&m, 0x90) && allowed(&m, 0xBF));
}

#[test]
fn masker_f4_80_8f_only() {
    let mut mk = Utf8Masker::new();
    mk.feed(0xF4);
    let m = mk.mask_next();
    assert!(allowed(&m, 0x80) && allowed(&m, 0x8F));
    assert!(!allowed(&m, 0x90) && !allowed(&m, 0xBF));
    assert!(!allowed(&m, 0x41));
}

#[test]
fn masker_c0_c1_f5_ff_never_emitted() {
    for lead in [0xC0u8, 0xC1, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA, 0xFB, 0xFC, 0xFD, 0xFE, 0xFF] {
        // In ground state:
        let m = Utf8Masker::new().mask_next();
        assert!(!allowed(&m, lead), "{lead:#04x} must never be a lead");
        // And never accepted as a byte by the state machine (stays resynced):
        let mut mk = Utf8Masker::new();
        mk.feed(0xC2);
        mk.feed(0x80); // complete char, back to ground
        mk.feed(lead);
        let m = mk.mask_next();
        assert!(
            (0x00u8..=0x7F).all(|b| allowed(&m, b)) && !allowed(&m, 0x80),
            "after invalid lead {lead:#04x} the masker must be back in ground-like state"
        );
    }
}

#[test]
fn masker_full_sequences_produce_valid_utf8() {
    // "€" = E2 82 AC, "𝄞" = F0 9D 84 9E, "ä" = C3 A4, "ü" = C3 BC.
    let mut mk = Utf8Masker::new();
    for &b in &[0xE2u8, 0x82, 0xAC, 0xF0, 0x9D, 0x84, 0x9E, b'a', 0xC3, 0xA4, 0xC3, 0xBC] {
        let m = mk.mask_next();
        assert!(allowed(&m, b), "byte {b:#04x} should have been allowed here");
        mk.feed(b);
    }
    assert_eq!(mk.mask_next()[b'x' as usize], true, "ground state at the end");
}

#[test]
fn masker_lookahead_gates_after_partial_char() {
    let mut mk = Utf8Masker::new();
    mk.feed(0xE2); // start of €
    let m = mk.mask_next();
    assert!(!allowed(&m, b'a'), "ASCII must be masked mid-character");
    assert!((0xA0u8..=0xBF).all(|b| allowed(&m, b)) || (0x80u8..=0xBF).all(|b| allowed(&m, b)));
    mk.feed(0x81);
    let m = mk.mask_next();
    assert!((0x80u8..=0xBF).all(|b| allowed(&m, b)));
    assert!(!allowed(&m, b'z'));
}

#[test]
fn generation_through_masker_is_valid_utf8() {
    // Skewed distribution over German prose anchors; the mask must fix it.
    let cfg = SimConfig::default();
    let mut masker = Utf8Masker::new();
    let mut rng = ChaCha20Rng::seed_from_u64(1234);
    let mut out = Vec::new();
    let mut input = b'G';
    for _ in 0..512 {
        let anchors = [0.02f32; 256];
        let b = masker.sample(&anchors, input, &cfg, &mut rng);
        out.push(b);
        input = b;
    }
    // Trimming: the stream may end mid-character (lookahead gates the NEXT
    // byte, not the stop itself).
    let tail = masker.incomplete_tail_len();
    let check = &out[..out.len() - tail];
    assert!(
        std::str::from_utf8(check).is_ok(),
        "sampled bytes (minus {}-byte incomplete tail) must form valid UTF-8, got {:x?}...",
        tail,
        &check[..check.len().min(32)]
    );
    // Every multi-byte lead is followed by the right number of continuations
    // after trimming.
}

// ---------------------------------------------------------------------------
// Softmax / sampling
// ---------------------------------------------------------------------------

#[test]
fn softmax_temperature_extremes() {
    let mut logits = [0.0f32; 256];
    logits[3] = 2.0;
    logits[9] = 1.0;
    // T→0 (tiny): argmax wins.
    let w = softmax_weights(&logits, 1e-6);
    let p = normalize(&w);
    assert!(p[3] > 0.999, "low temperature must concentrate on the argmax");
    // T large: near-uniform.
    let w = softmax_weights(&logits, 1e6);
    let p = normalize(&w);
    let avg = 1.0 / 256.0;
    for (i, &pi) in p.iter().enumerate() {
        assert!((pi - avg).abs() < 1e-5, "hot softmax near-uniform, p[{i}]={pi}");
    }
    // Masked entries get exactly 0 weight even when their logit is huge.
    let mut logits = [10.0f32; 256];
    logits[7] = f32::NEG_INFINITY;
    let w = softmax_weights(&logits, 1.0);
    assert_eq!(w[7], 0.0);
    assert!(w[0] > 0.0);
}

#[test]
fn sample_from_is_proportional() {
    let mut probs = [0.0f32; 256];
    probs[10] = 0.9;
    probs[11] = 0.1;
    let mut rng = ChaCha20Rng::seed_from_u64(9);
    let (mut c10, mut c11) = (0usize, 0usize);
    for _ in 0..2000 {
        match sample_from(&probs, &mut rng) {
            10 => c10 += 1,
            11 => c11 += 1,
            other => panic!("sampled illegal index {other}"),
        }
    }
    assert!(c10 > 1600 && c10 < 1950, "c10={c10}");
    assert!(c11 > 50 && c11 < 400, "c11={c11}");
}

// ---------------------------------------------------------------------------
// Init reproducibility (same seed ⇒ identical arrays)
// ---------------------------------------------------------------------------

#[test]
fn init_graph_same_seed_bit_identical() {
    let cfg = SimConfig {
        n_max: 512,
        n_init: 64,
        seed: 5,
        ..SimConfig::default()
    };
    let (t1, g1) = init_graph(5, &cfg).unwrap();
    let (t2, g2) = init_graph(5, &cfg).unwrap();
    assert_eq!(t1, t2);
    assert_eq!(g1.w, g2.w);
    assert_eq!(g1.t, g2.t);
    assert_eq!(g1.m_edge, g2.m_edge);
    assert_eq!(g1.age, g2.age);
    // different seed ⇒ different W
    let (_, g3) = init_graph(6, &cfg).unwrap();
    assert_ne!(g1.w, g3.w);
}

#[test]
fn init_graph_decay_log_spaced_and_anchors_alive() {
    let cfg = SimConfig {
        n_max: 512,
        n_init: 33,
        seed: 5,
        ..SimConfig::default()
    };
    let (topo, g) = init_graph(5, &cfg).unwrap();
    for i in 0..256 {
        assert_eq!(topo.m_node[i], 1.0, "anchor {i} alive");
        assert_eq!(topo.bias[i], 0.0);
    }
    for k in 0..33 {
        assert_eq!(topo.m_node[256 + k], 1.0);
        assert!(
            (0.1..=0.9).contains(&topo.base_decay[256 + k]),
            "decay[256+{k}] = {} in [0.1, 0.9]",
            topo.base_decay[256 + k]
        );
    }
    for k in 33..(512 - 256) {
        assert_eq!(topo.m_node[256 + k], 0.0, "free slot must be asleep");
    }
    // W symmetric, diagonal zero, T zero, age zero, M_edge symmetric.
    let n = cfg.n_max;
    for i in 0..n {
        assert_eq!(g.w[i * n + i], 0.0);
        assert_eq!(g.t[i * n + i], 0.0);
        assert_eq!(g.m_edge[i * n + i], 0.0);
        for j in (i + 1)..n {
            assert_eq!(g.w[i * n + j], g.w[j * n + i]);
            assert_eq!(g.m_edge[i * n + j], g.m_edge[j * n + i]);
        }
    }
    let ones: f32 = g.m_edge.iter().sum();
    let density = ones / (n * (n - 1)) as f32;
    // Expected total density ≈ (n_init-256 rows…) — just bound it loosely:
    assert!(density > 0.0 && density < 0.5, "edge density {density}");
    // All non-zero weights are ~N(0, 0.05²): bounded by 6σ (Box–Muller tail).
    for &w in g.w.iter() {
        assert!(w.abs() < 6.0 * 0.05, "init weight {w} out of N(0, 0.05²) plausible range");
    }
    assert!(g.age.iter().all(|&a| a == 0.0));
}

#[test]
fn sampler_cursor_wrap_is_correct() {
    let corpus = (0..32u8).collect::<Vec<u8>>();
    let mut s = teen3::data::ByteSampler::with_offsets(corpus, &[0, 10, 31]);
    let first = s.inputs();
    assert_eq!(first[0], 0);
    assert_eq!(first[1], 10);
    assert_eq!(first[2], 31); // last byte of the corpus
    assert_eq!(s.targets()[2], 0, "target of the final corpus byte wraps to 0");
    s.advance(3);
    let now = s.inputs();
    assert_eq!(now[0], 3);
    assert_eq!(now[2], 2, "stream 2 wrapped 31 → 34 % 32 = 2");
    assert_eq!(s.targets()[2], 3);
    // prev_inputs read the bytes just consumed:
    assert_eq!(s.prev_inputs()[0], 2, "cursor 3 reads back to byte 2");
}

#[test]
fn sampler_new_is_deterministic_and_spread() {
    let corpus = (0..64u8).collect::<Vec<u8>>();
    let a = teen3::data::ByteSampler::new(corpus.clone(), 4, 9);
    let b = teen3::data::ByteSampler::new(corpus.clone(), 4, 9);
    assert_eq!(a.inputs(), b.inputs(), "same seed ⇒ same offsets");
    // Spread: offsets are monotonically non-decreasing across streams.
    let offs = a.inputs();
    for w in offs.windows(2) {
        assert!(w[0] <= w[1], "offsets must be non-decreasing, got {offs:?}");
    }
}
