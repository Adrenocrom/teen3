//! Readout: temperature softmax over the 256 anchor logits, sampling from the
//! masked distribution, and the `Utf8Masker` (v2.0 §6 UTF-8 validation bitmask,
//! extended with the v2.1-style E0/ED/F0/F4 boundary cases required by
//! ARCHITECTURE.md §8/§10).

use crate::config::SimConfig;

// ---------------------------------------------------------------------------
// Softmax / sampling
// ---------------------------------------------------------------------------

/// Numerically stable temperature softmax. Returns raw (unnormalized) exps;
/// `apply_logits_mask` pre-masks so masked entries get weight 0.
///
/// review M10a: checked access — no more take-then-index. `logits.len() < 256`
/// is a caller bug, so it is pinned by a `debug_assert!` (fires in debug
/// builds); in release the missing tail is treated as `-inf` (fully masked)
/// instead of panicking. All internal callers pass full 256-entry buffers;
/// the check exists because the function is `pub` and takes a slice.
pub fn softmax_weights(logits: &[f32], temperature: f32) -> [f32; 256] {
    debug_assert!(temperature > 0.0);
    debug_assert!(
        logits.len() >= 256,
        "softmax_weights: logits slice has {} entries, expected 256",
        logits.len()
    );
    let inv_t = 1.0 / temperature;
    // max for stability (masked entries are f32::NEG_INFINITY).
    let mut max = f32::NEG_INFINITY;
    for &l in logits.iter().take(256) {
        if l.is_finite() && l > max {
            max = l;
        }
    }
    if max == f32::NEG_INFINITY {
        // Fully masked (never happens with the byte-domain masker): uniform.
        return [1.0 / 256.0; 256];
    }
    let mut w = [0.0f32; 256];
    for (i, c) in w.iter_mut().enumerate() {
        // review M10a: bounds-checked read (was `logits[i]`).
        let l = logits.get(i).copied().unwrap_or(f32::NEG_INFINITY);
        *c = if l.is_finite() {
            (l * inv_t - max * inv_t).exp()
        } else {
            0.0
        };
    }
    w
}

/// Normalize `softmax_weights` output to a probability distribution.
pub fn normalize(weights: &[f32; 256]) -> [f32; 256] {
    let total: f32 = weights.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        return [1.0 / 256.0; 256];
    }
    let mut p = [0.0f32; 256];
    for (i, c) in p.iter_mut().enumerate() {
        *c = weights[i] / total;
    }
    p
}

/// Sample an index from a probability distribution with `rng` (deterministic
/// inverse-CDF using a single f32 draw in [0,1)).
///
/// review M10c: the tail fallback previously returned hard-coded byte 255 —
/// an ALWAYS-INVALID UTF-8 lead (its slot is masked by `Utf8Masker` in every
/// decoder phase), so triggering it would inject an illegal byte into an
/// otherwise gate-checked stream. It can be reached when f32 accumulation
/// rounds the total just below the uniform draw `u ∈ [0, 1)` (or when the
/// top masses underflowed to 0 through `exp`), i.e. exactly when the CDF is
/// numerically incomplete — not when the distribution puts its mass on
/// byte 255. Replacement (chosen): a deterministic scan for the FIRST
/// highest-probability byte, which is by construction a mass-bearing slot of
/// the given distribution (after `normalize`, at least one probability is > 0
/// whenever the weights sum is finite-positive); for the degenerate
/// all-zeros input it returns 0 (NUL — always-valid ASCII, and permitted in
/// the masker's ground phase), keeping the total order stable. No mask is
/// consulted inside this free function (none is in scope); the legality
/// argument for the reachable flow is that the distribution passed by
/// `Utf8Masker::sample` is already mask-filtered (illegal bytes carry
/// probability exactly 0), so the argmax of that distribution can never be a
/// masked byte — the fallback is legal-by-construction, not just "probably
/// legal".
pub fn sample_from(probs: &[f32; 256], rng: &mut impl rand::Rng) -> usize {
    let u: f32 = rng.gen::<f32>();
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u < acc {
            return i;
        }
    }
    // Rounding slack (review M10c): fall back to the highest-probability
    // (first-max) byte instead of the illegal hard-coded 255.
    let mut best = 0usize;
    let mut best_p = probs[0];
    for (i, &p) in probs.iter().enumerate().skip(1) {
        if p > best_p {
            best = i;
            best_p = p;
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Utf8Masker (v2.0 §6, hardened per ARCHITECTURE.md §8/§10)
// ---------------------------------------------------------------------------

/// Decoder state for multi-byte UTF-8 sequences (lookahead state machine).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Utf8Phase {
    /// No partial character pending; next byte may start any new sequence.
    Ground,
    /// Expect 1 more continuation (10xxxxxx) of the 2-byte lead given.
    Cont2 { lead: u8 },
    /// Expect 2 more continuations; `first` tells whether the 1st is pending.
    Cont3 { lead: u8, first: bool },
    /// Expect 3 more continuations; counts how many are still pending (3→1).
    Cont4 { lead: u8, remaining: u8 },
    /// Invalid lead seen (C0/C1/F5..FF): next byte may start any new sequence,
    /// but the bad lead is recorded for the masker's error flag.
    InvalidLead,
}

/// UTF-8 validation bitmask for generative readout (v2.0 §6 + §8 boundary cases).
///
/// `mask_next(allowed, phase)` maps a decoder state to the set of bytes that
/// may legally follow; `feed(phase, byte)` advances the state. Used with
/// [`Self::masked_logits`]/[`Self::sample`] for generation, and unit-tested on
/// every boundary class (ARCHITECTURE.md §10).
#[derive(Clone, Copy, Debug)]
pub struct Utf8Masker {
    phase: Utf8Phase,
    /// Counts bytes rejected so far (diagnostic only).
    pub masked_count: u64,
}

/// Bits of the mask: `mask[b]` is true iff byte `b` may be emitted next.
pub type ByteMask = [bool; 256];

#[inline]
fn valid_continuation(b: u8) -> bool {
    (0x80..=0xBF).contains(&b)
}

impl Utf8Masker {
    pub fn new() -> Self {
        Self {
            phase: Utf8Phase::Ground,
            masked_count: 0,
        }
    }

    /// Current decoder phase (for tests / prompt restoration after wrapping a
    /// pre-recorded masker run over the prompt).
    pub fn phase(&self) -> Utf8Phase {
        self.phase
    }

    /// Byte mask for what may legally follow the current partial character.
    pub fn mask_next(&self) -> ByteMask {
        let mut m = [false; 256];
        match self.phase {
            Utf8Phase::Ground | Utf8Phase::InvalidLead => {
                // Any *valid* lead may start a new character: ASCII 0x00..0x7F,
                // C2..DF (C0/C1 are overlong 2-byte leads — never valid),
                // E0..EF, F0..F4 (F5..FF are reserved/invalid leads).
                for b in 0x00..=0x7F {
                    m[b as usize] = true;
                }
                for b in 0xC2..=0xDF {
                    m[b as usize] = true;
                }
                for b in 0xE0..=0xEF {
                    m[b as usize] = true;
                }
                for b in 0xF0..=0xF4 {
                    m[b as usize] = true;
                }
            }
            Utf8Phase::Cont2 { lead } => {
                let lo = continuation_floor(lead);
                let hi = continuation_ceiling(lead);
                for b in lo..=hi {
                    m[b as usize] = true;
                }
            }
            Utf8Phase::Cont3 { lead, first } => {
                if first {
                    let lo = continuation_floor(lead);
                    let hi = continuation_ceiling(lead);
                    for b in lo..=hi {
                        m[b as usize] = true;
                    }
                } else {
                    // Interior/final continuation after E* or F* first byte.
                    for b in 0x80..=0xBF {
                        m[b as usize] = true;
                    }
                }
            }
            Utf8Phase::Cont4 { lead, remaining } => {
                if remaining == 3 {
                    let lo = continuation_floor(lead);
                    let hi = continuation_ceiling(lead);
                    for b in lo..=hi {
                        m[b as usize] = true;
                    }
                } else {
                    for b in 0x80..=0xBF {
                        m[b as usize] = true;
                    }
                }
            }
        }
        m
    }

    /// Advance the state machine with a byte (any byte; the caller decides what
    /// is allowed via `mask_next`).
    pub fn feed(&mut self, byte: u8) {
        self.phase = feed_phase(self.phase, byte);
    }

    /// Number of trailing bytes of the current (incomplete) character that a
    /// generated stream holds when stopped in this state. 0 in ground state;
    /// 1/2/3 for a lead/lead+1 cont/lead+2 cont pending completion. Use to trim
    /// generated buffers before `str::from_utf8` validation.
    pub fn incomplete_tail_len(&self) -> usize {
        match self.phase {
            Utf8Phase::Ground | Utf8Phase::InvalidLead => 0,
            Utf8Phase::Cont2 { .. } => 1,
            Utf8Phase::Cont3 { first: true, .. } => 1,
            Utf8Phase::Cont3 { first: false, .. } => 2,
            Utf8Phase::Cont4 { remaining: 3, .. } => 1,
            Utf8Phase::Cont4 { remaining: 2, .. } => 2,
            Utf8Phase::Cont4 { remaining: 1, .. } => 3,
            Utf8Phase::Cont4 { .. } => 3, // unreachable by construction (remaining ∈ {1,2,3})
        }
    }

    /// Convenience: mask logits and record the rejection count.
    ///
    /// review M10b — verified CORRECT for the engine's usage; documented, not
    /// "fixed". Facts (read against `masked_logits`, the engine's only
    /// caller): (1) `apply_mask` is NOT additive — it writes an exact
    /// assignment `*slot = f32::NEG_INFINITY`, so pre-masked slots (the
    /// input-anchor exclusion applied by `masked_logits`) are overwritten
    /// with the identical value: idempotent, no numerical double-mask and no
    /// within-call double increment (each slot is visited exactly once per
    /// call). (2) The counter therefore counts THIS mask's enforcement
    /// events: a slot already at −inf from the input-anchor exclusion can
    /// only be in the iterated set if `mask_next()` also disallows it — the
    /// UTF-8 mask would genuinely refuse that byte, so attributing it to
    /// `masked_count` is consistent with "bytes rejected by the UTF-8 mask",
    /// not a double count of the input-exclusion mechanism. Skipping the
    /// pre-masked slot instead would UNDER-count (hide a real UTF-8
    /// rejection because a different mechanism caught it first).
    pub fn apply_mask(&mut self, logits: &mut [f32]) {
        let m = self.mask_next();
        for (i, slot) in logits.iter_mut().enumerate().take(256) {
            if !m[i] {
                *slot = f32::NEG_INFINITY;
                self.masked_count += 1;
            }
        }
    }

    /// Convert an anchor-state slice (or any 256 logits) into masked logits:
    /// UTF-8 validity + optional exclusion of the clamped input anchor.
    pub fn masked_logits(
        &mut self,
        anchors: &[f32; 256],
        input_byte: u8,
        cfg: &SimConfig,
    ) -> [f32; 256] {
        let mut logits = *anchors;
        if cfg.mask_input_readout {
            logits[input_byte as usize] = f32::NEG_INFINITY;
        }
        self.apply_mask(&mut logits);
        logits
    }

    /// Full sampling step: mask → temperature-softmax → normalize → sample →
    /// feed the sampled byte into the state machine. Returns the byte.
    pub fn sample(
        &mut self,
        anchors: &[f32; 256],
        input_byte: u8,
        cfg: &SimConfig,
        rng: &mut impl rand::Rng,
    ) -> u8 {
        let logits = self.masked_logits(anchors, input_byte, cfg);
        let probs = normalize(&softmax_weights(&logits, cfg.temperature));
        let byte = sample_from(&probs, rng) as u8;
        self.feed(byte);
        byte
    }
}

impl Default for Utf8Masker {
    fn default() -> Self {
        Self::new()
    }
}

/// First legal continuation byte for a given lead (boundary narrowing):
/// E0 → A0..BF (rejects overlong), ED → 80..9F (rejects surrogates),
/// F0 → 90..BF (rejects overlong), F4 → 80..8F (keeps ≤ U+10FFFF).
/// Everything else in C2..DF / E1..EC,EE..EF / F1..F3 → 80..BF.
fn continuation_floor(lead: u8) -> u8 {
    match lead {
        0xE0 => 0xA0,
        0xED => 0x80,
        0xF0 => 0x90,
        _ => 0x80,
    }
}

fn continuation_ceiling(lead: u8) -> u8 {
    match lead {
        0xF4 => 0x8F, // > U+10FFFF forbidden
        0xED => 0x9F, // surrogates U+D800..DFFF forbidden
        _ => 0xBF,
    }
}

/// Pure transition function (testable without mutable state).
fn feed_phase(phase: Utf8Phase, byte: u8) -> Utf8Phase {
    match phase {
        Utf8Phase::Ground | Utf8Phase::InvalidLead => {
            if byte < 0x80 {
                Utf8Phase::Ground
            } else if (0xC2..=0xDF).contains(&byte) {
                Utf8Phase::Cont2 { lead: byte }
            } else if (0xE0..=0xEF).contains(&byte) {
                Utf8Phase::Cont3 { lead: byte, first: true }
            } else if (0xF0..=0xF4).contains(&byte) {
                Utf8Phase::Cont4 { lead: byte, remaining: 3 }
            } else {
                // C0, C1 (overlong 2-byte) and F5..FF (invalid leads).
                Utf8Phase::InvalidLead
            }
        }
        Utf8Phase::Cont2 { lead } => {
            if valid_continuation(byte) && (continuation_floor(lead)..=continuation_ceiling(lead)).contains(&byte) {
                Utf8Phase::Ground
            } else {
                // Restart decoding at the offending byte (resync behaviour).
                feed_phase(Utf8Phase::Ground, byte)
            }
        }
        Utf8Phase::Cont3 { lead, first } => {
            let ok = if first {
                valid_continuation(byte)
                    && (continuation_floor(lead)..=continuation_ceiling(lead)).contains(&byte)
            } else {
                valid_continuation(byte)
            };
            if ok {
                if first {
                    Utf8Phase::Cont3 { lead, first: false }
                } else {
                    Utf8Phase::Ground
                }
            } else {
                feed_phase(Utf8Phase::Ground, byte)
            }
        }
        Utf8Phase::Cont4 { lead, remaining } => {
            let ok = if remaining == 3 {
                valid_continuation(byte)
                    && (continuation_floor(lead)..=continuation_ceiling(lead)).contains(&byte)
            } else {
                valid_continuation(byte)
            };
            if ok {
                if remaining > 1 {
                    Utf8Phase::Cont4 { lead, remaining: remaining - 1 }
                } else {
                    Utf8Phase::Ground
                }
            } else {
                feed_phase(Utf8Phase::Ground, byte)
            }
        }
    }
}

#[cfg(test)]
mod unit {
    use super::*;
    use crate::config::SimConfig;
    use rand::SeedableRng;

    fn allowed(m: &ByteMask, b: u8) -> bool {
        m[b as usize]
    }

    #[test]
    fn ground_allows_ascii_and_valid_leads_only() {
        let m = Utf8Masker::new().mask_next();
        for b in 0x00u8..=0x7F {
            assert!(allowed(&m, b), "ASCII {b:#04x} must be allowed in ground state");
        }
        for b in [0xC0u8, 0xC1, 0xF5, 0xF6, 0xF7, 0xF8, 0xFE, 0xFF] {
            assert!(!allowed(&m, b), "invalid lead {b:#04x} must be masked");
        }
        for b in [0xC2u8, 0xDF, 0xE0, 0xEF, 0xF0, 0xF4] {
            assert!(allowed(&m, b), "lead {b:#04x} must be allowed in ground state");
        }
    }

    #[test]
    fn c2_lead_requires_continuation() {
        let mut mk = Utf8Masker::new();
        mk.feed(0xC2);
        let m = mk.mask_next();
        assert!(!allowed(&m, 0x41), "ASCII after a lead must be masked");
        assert!(allowed(&m, 0x80) && allowed(&m, 0xBF));
        assert_eq!(mk.phase(), Utf8Phase::Cont2 { lead: 0xC2 });
        mk.feed(0xA9); // ©
        assert_eq!(mk.phase(), Utf8Phase::Ground);
        let m = mk.mask_next();
        assert!(allowed(&m, 0x41), "ground state after complete char");
    }

    #[test]
    fn e0_boundary_a0_bf_only() {
        let mut mk = Utf8Masker::new();
        mk.feed(0xE0);
        let m = mk.mask_next();
        assert!(!allowed(&m, 0x80), "E0 + 80 would be overlong; must be masked");
        assert!(!allowed(&m, 0x9F), "E0 + 9F would be overlong; must be masked");
        assert!(allowed(&m, 0xA0));
        assert!(allowed(&m, 0xBF));
        mk.feed(0xA0);
        let m = mk.mask_next();
        assert!((0x80u8..=0xBF).all(|b| allowed(&m, b)));
    }

    #[test]
    fn ed_boundary_80_9f_only() {
        let mut mk = Utf8Masker::new();
        mk.feed(0xED);
        let m = mk.mask_next();
        assert!(!allowed(&m, 0xA0), "ED + A0 would be a surrogate; must be masked");
        assert!(!allowed(&m, 0xBF), "ED + BF would be a surrogate; must be masked");
        assert!(allowed(&m, 0x80));
        assert!(allowed(&m, 0x9F));
        mk.feed(0x86);
        assert_eq!(mk.phase(), Utf8Phase::Cont3 { lead: 0xED, first: false });
        mk.feed(0x8A); // final continuation ⇒ complete char U+2194..range
        assert_eq!(mk.phase(), Utf8Phase::Ground);
        // The resync path: an ASCII byte mid-continuation resets to ground.
        let mut mk = Utf8Masker::new();
        mk.feed(0xED);
        mk.feed(0x41); // invalid continuation anywhere ⇒ resync, then consume 'A'
        assert_eq!(mk.phase(), Utf8Phase::Ground);
    }

    #[test]
    fn f0_boundary_90_bf_only() {
        let mut mk = Utf8Masker::new();
        mk.feed(0xF0);
        let m = mk.mask_next();
        assert!(!allowed(&m, 0x80), "F0 + 80 would be overlong; must be masked");
        assert!(!allowed(&m, 0x8F), "F0 + 8F would be overlong; must be masked");
        assert!(allowed(&m, 0x90));
        assert!(allowed(&m, 0xBF));
    }

    #[test]
    fn f4_boundary_80_8f_only() {
        let mut mk = Utf8Masker::new();
        mk.feed(0xF4);
        let m = mk.mask_next();
        assert!(allowed(&m, 0x80));
        assert!(allowed(&m, 0x8F), "F4 8F = U+10FFFF is the last legal scalar");
        assert!(!allowed(&m, 0x90), "F4 + 90 would exceed U+10FFFF; must be masked");
        assert!(!allowed(&m, 0xBF), "F4 + BF would exceed U+10FFFF; must be masked");
    }

    #[test]
    fn full_three_byte_sequence_and_lookahead() {
        let mut mk = Utf8Masker::new();
        mk.feed(0xE2); // € lead
        assert_eq!(
            mk.phase(),
            Utf8Phase::Cont3 { lead: 0xE2, first: true }
        );
        let m = mk.mask_next();
        assert!(allowed(&m, 0x82));
        assert!(!allowed(&m, 0x41));
        mk.feed(0x82);
        assert_eq!(
            mk.phase(),
            Utf8Phase::Cont3 { lead: 0xE2, first: false }
        );
        let m = mk.mask_next();
        assert!((0x80u8..=0xBF).all(|b| allowed(&m, b)));
        mk.feed(0xAC); // € complete
        assert_eq!(mk.phase(), Utf8Phase::Ground);
    }

    #[test]
    fn four_byte_sequence_and_resync_on_invalid() {
        let mut mk = Utf8Masker::new();
        mk.feed(0xF3); // U+F000..U+FFFFF range lead
        mk.feed(0xB0);
        mk.feed(0x80);
        mk.feed(0x80);
        assert_eq!(mk.phase(), Utf8Phase::Ground);
        // Invalid lead C0 masks everything except valid leads, records phase.
        mk.feed(0xC0);
        assert_eq!(mk.phase(), Utf8Phase::InvalidLead);
        let m = mk.mask_next();
        assert!(!allowed(&m, 0x80));
        assert!(allowed(&m, 0x61));
        // Resync: an unexpected ASCII in mid-continuation restarts cleanly.
        let mut mk2 = Utf8Masker::new();
        mk2.feed(0xE2);
        mk2.feed(0x41);
        assert_eq!(mk2.phase(), Utf8Phase::Ground);
    }

    #[test]
    fn f5_ff_always_masked_as_leads() {
        for lead in [0xF5u8, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA, 0xFB, 0xFC, 0xFD, 0xFE, 0xFF] {
            let mut mk = Utf8Masker::new();
            mk.feed(0xC2);
            mk.feed(0x80);
            assert_eq!(mk.phase(), Utf8Phase::Ground);
            let m = mk.mask_next();
            assert!(!allowed(&m, lead), "lead {lead:#04x} must never be emitted");
        }
    }

    #[test]
    fn never_emits_bare_continuation_in_ground() {
        let m = Utf8Masker::new().mask_next();
        assert!((0x80u8..=0xBF).all(|b| !allowed(&m, b)));
    }

    #[test]
    fn sampling_fills_continuations_and_stays_valid() {
        // A skewed distribution that heavily favors German prose bytes.
        let cfg = SimConfig {
            temperature: 1.0,
            mask_input_readout: true,
            ..SimConfig::default()
        };
        let mut mk = Utf8Masker::new();
        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(7);
        let mut out: Vec<u8> = Vec::new();
        let mut input: u8 = b'H';
        for _ in 0..256 {
            let anchors = {
                let mut a = [0.0f32; 256];
                for (i, slot) in a.iter_mut().enumerate() {
                    *slot = if (i as u8) == input { 1.0 } else { 0.0 };
                }
                a
            };
            let logits = mk.masked_logits(&anchors, input, &cfg);
            let probs = normalize(&softmax_weights(&logits, cfg.temperature));
            let b = sample_from(&probs, &mut rng) as u8;
            out.push(b);
            mk.feed(b);
            input = b;
        }
        // The stream may legitimately END mid-character (lookahead gating only
        // constrains the NEXT byte); validate the trimmed prefix.
        let tail = mk.incomplete_tail_len();
        assert!(tail < 4);
        assert!(
            std::str::from_utf8(&out[..out.len() - tail]).is_ok(),
            "sampled sequence (minus the {tail}-byte incomplete tail) must be valid UTF-8, got {:x?}",
            out
        );
    }

    #[test]
    fn masked_logits_exclude_input_anchor() {
        let cfg = SimConfig::default(); // mask_input_readout = true
        let mut mk = Utf8Masker::new();
        let anchors = [1.0f32; 256];
        let logits = mk.masked_logits(&anchors, 0x41, &cfg);
        assert_eq!(logits[0x41], f32::NEG_INFINITY);
        // Ground state: C0/C1/F5+ still masked even at maximal logit.
        assert_eq!(logits[0xC0], f32::NEG_INFINITY);
        assert_eq!(logits[0xFF], f32::NEG_INFINITY);
        assert_eq!(logits[0x42], 1.0);
    }
}
