//! Byte corpus handling: file loading (or a deterministic, seeded synthetic
//! fallback so the crate runs without external files) and the per-stream batch
//! sampler — each stream keeps a private cursor + start offset and wraps around
//! (ARCHITECTURE.md §8: `inputs_b = corpus[cursor_b]`, `targets_b =
//! corpus[cursor_b+1]`, wrap-around with per-stream start offsets).

use crate::config::SimConfig;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

// ---------------------------------------------------------------------------
// Corpus loading (§8: real file, else deterministic synthetic demo corpus)
// ---------------------------------------------------------------------------

/// Load the corpus from `path` as bytes. Errors if the file cannot be read.
pub fn load_corpus_file(path: &std::path::Path) -> anyhow::Result<Vec<u8>> {
    let bytes = std::fs::read(path)
        .map_err(|e| anyhow::anyhow!("corpus '{}': {e}", path.display()))?;
    anyhow::ensure!(!bytes.is_empty(), "corpus '{}' is empty", path.display());
    Ok(bytes)
}

/// Deterministic synthetic demo corpus built from a seeded RNG: repeated,
/// structured sentences (repeating phrase skeletons with injected vocab words
/// drawn deterministically), valid UTF-8, several hundred unique byte 3-grams
/// so the network can learn *something* but the test stays tiny.
pub fn generate_synthetic_corpus(cfg: &SimConfig) -> Vec<u8> {
    let mut rng = ChaCha20Rng::seed_from_u64(cfg.seed ^ 0x5EED_C0DE_1A2B_3C4D);

    let vocab: Vec<&str> = vec![
        "Wald", "Fluss", "Sonne", "Mond", "Stein", "Baum", "Wolke", "Regen", "Wasser", "Feuer",
        "Erde", "Wind", "Nacht", "Tag", "Zug", "Haus", "Straße", "Kaffee", "Brot", "Wiese",
        "Meer", "Boot", "Berg", "Schnee", "Frühling", "Sommer", "Herbst", "Winter",
    ];
    let skeletons: Vec<&str> = vec![
        "{a} und {b} ruhen im {c}.",
        "Der {a} über dem {b} leuchtet hell.",
        "Morgen wandert der{c}e {a} zum {b}.",
        "Zwischen {a} und {b} liegt tiefer {c}.",
        "Wenn der {a} weht, zieht das {b} weiter.",
        "{a}, {b} und {c} — alles dreht sich still.",
        "Am {c} beginnt die Geschichte vom {a}.",
        "Kalter {b} über dem {a}, dann {c}.",
    ];

    let mut out = String::new();
    let mut i = 0usize;
    while out.len() < cfg.synthetic_corpus_bytes {
        let skel = skeletons[i % skeletons.len()];
        let a = vocab[(rng.gen::<usize>()) % vocab.len()];
        let b = vocab[(rng.gen::<usize>()) % vocab.len()];
        let c = vocab[(rng.gen::<usize>()) % vocab.len()];
        let line = skel
            .replace("{a}", a)
            .replace("{b}", b)
            .replace("{c}", c);
        out.push_str(&line);
        out.push('\n');
        i += 1;
    }
    out.into_bytes()
}

/// Corpus resolution per CLI/engine: explicit file if given (and loadable),
/// otherwise the deterministic synthetic fallback.
pub fn load_or_generate(corpus: Option<&std::path::Path>, cfg: &SimConfig) -> anyhow::Result<Vec<u8>> {
    match corpus {
        Some(path) => load_corpus_file(path),
        None => {
            let c = generate_synthetic_corpus(cfg);
            anyhow::ensure!(!c.is_empty(), "synthetic corpus generation produced no bytes");
            Ok(c)
        }
    }
}

// ---------------------------------------------------------------------------
// Per-stream cursor sampler
// ---------------------------------------------------------------------------

/// Per-stream cursors over a shared byte corpus.
///
/// Each stream `b` reads `inputs[b] = stream[b]` and `targets[b] = stream[b+1]`
/// (with wrap-around on the *corpus*, including between the final byte and the
/// byte of the next cycle). Cursors are advanced once per consumed byte. Each
/// stream starts at a distinct offset (deterministic RNG), so B streams cover
/// different regions of the corpus in lockstep.
#[derive(Clone, Debug)]
pub struct ByteSampler {
    corpus: Vec<u8>,
    /// Absolute position of each stream's next input byte within `corpus`.
    cursor: Vec<usize>,
    /// Total bytes consumed (streams advance in lockstep, so one counter
    /// covers all). Saturating; `usize` only ever grows via [`Self::advance`].
    /// review M9: `prev_inputs` is only defined once a byte HAS been read
    /// (the refractory `Previous` mode keys on it); before that there is no
    /// "previous byte", and the bare modulo wrap `corpus[len-1]` would hand
    /// the network a never-presented byte. See [`Self::prev_inputs`].
    steps: usize,
}

impl ByteSampler {
    /// Deterministic construction: stream `b` starts at a (b+1)-th-of-corpus
    /// spread offset with a seeded pseudo-random jitter.
    ///
    /// review M9 decision — documented panic instead of an error return: the
    /// assertion can only fire on genuine library misuse (empty corpus), and
    /// every internal path already guarantees non-emptiness (`data::load_corpus_file`/
    /// `load_or_generate` validate the file; `Trainer::from_config` receives a
    /// resolved corpus; the CLI rejects empty corpora). A `Result` here would
    /// ripple a breaking signature change through ~30 call sites across the
    /// engine/CLI/tests for an unproducible condition. The precondition is
    /// pinned by these explicit messages so a violation fails loudly and locally.
    pub fn new(corpus: Vec<u8>, batch: usize, seed: u64) -> Self {
        assert!(batch >= 1, "ByteSampler::new: batch must be >= 1, got {batch}");
        assert!(
            !corpus.is_empty(),
            "ByteSampler::new: corpus must be non-empty (resolve via data::load_or_generate or validate the file)"
        );
        let mut rng = ChaCha20Rng::seed_from_u64(seed ^ 0xC0FF_EEBE_BA11_0001);
        let len = corpus.len();
        let mut cursor = Vec::with_capacity(batch);
        for b in 0..batch {
            let base = (b as f64 / batch as f64) * len as f64;
            let jitter = if len > 4 {
                (rng.gen::<u64>() % (len / 4).max(1) as u64) as usize
            } else {
                0
            };
            cursor.push((base as usize + jitter) % len);
        }
        Self { corpus, cursor, steps: 0 }
    }

    /// Exact-offset constructor (used by tests and the checkpoint-resume
    /// path): stream `b` starts at `offset(b) % len`.
    ///
    /// review M9: history *before* these offsets is unknown to the sampler,
    /// so it conservatively marks the sampler as already consuming
    /// (`steps = usize::MAX` sentinel) and [`Self::prev_inputs`] always uses
    /// the modulo formula — resumed runs keep the bit-exact pre-save
    /// refractory `Previous` semantics instead of seeing the fresh-step
    /// neutral value. Fresh runs use [`Self::new`], where the step-0 neutral
    /// applies.
    pub fn with_offsets(corpus: Vec<u8>, offsets: &[usize]) -> Self {
        assert!(!offsets.is_empty(), "at least one stream");
        assert!(!corpus.is_empty(), "corpus must be non-empty");
        let len = corpus.len();
        let cursor = offsets.iter().map(|&o| o % len).collect();
        Self { corpus, cursor, steps: usize::MAX }
    }

    pub fn corpus_len(&self) -> usize {
        self.corpus.len()
    }

    /// The shared corpus bytes (checkpoint save; Phase C).
    pub fn corpus(&self) -> &[u8] {
        &self.corpus
    }

    pub fn cursor(&self, stream: usize) -> usize {
        self.cursor[stream]
    }

    /// Fetch `inputs[b] = corpus[cursor]` for every stream (advances nothing).
    pub fn inputs(&self) -> Vec<u8> {
        self.cursor
            .iter()
            .map(|&c| self.corpus[c])
            .collect()
    }

    /// Fetch `targets[b] = corpus[cursor + 1]` with wrap-around (advances nothing).
    pub fn targets(&self) -> Vec<u8> {
        self.cursor.iter().map(|&c| self.corpus[(c + 1) % self.corpus.len()]).collect()
    }

    /// Previous inputs `b_{t-1}` per stream (the byte each stream read in the
    /// preceding cycle; cursor position is already advanced past it, so it is
    /// `corpus[cursor-1]` with wrap-around). Used by refractory mode `Previous`.
    ///
    /// review M9: only consumed in `Previous` mode. On the *fresh* first step
    /// (`new`-constructed sampler, no byte consumed yet) there IS no previous
    /// byte — the modulo wrap would hand the network `corpus[len-1]`, a byte
    /// that was never presented to these streams. That first step now uses the
    /// defined neutral value `0u8` (NUL): it matches the backend's own
    /// initialization convention (CPU `last_inputs` and GPU `prev_inputs`
    /// buffers start zeroed, so the neutral equals what an uninitialized
    /// state already meant) and is a real, keyable byte. From step 1 on, the
    /// modulo semantics are unchanged. `with_offsets`-constructed samplers
    /// (tests, checkpoint resume) skip the neutral — their pre-offset history
    /// is unknown-by-design, so the modulo formula stays authoritative there.
    pub fn prev_inputs(&self) -> Vec<u8> {
        let len = self.corpus.len();
        if self.steps == 0 {
            return vec![0u8; self.cursor.len()];
        }
        self.cursor
            .iter()
            .map(|&c| self.corpus[(c + len - 1) % len])
            .collect()
    }

    /// Advance every stream by one byte (wrap-around).
    pub fn advance(&mut self, steps: usize) {
        let len = self.corpus.len();
        for c in self.cursor.iter_mut() {
            *c = (*c + steps) % len;
        }
        self.steps = self.steps.saturating_add(steps);
    }

    /// TBPTT reset flags: deterministic RNG; every `reset_every` steps a
    /// `reset_fraction` share of streams is flagged. Uses its own ChaCha20 RNG
    /// seeded from `seed` + step (not the corpus RNG), so batches stay
    /// replayable for a given step index.
    pub fn reset_flags(&self, step: usize, cfg: &SimConfig) -> Vec<bool> {
        let n_reset = ((self.cursor.len() as f32 * cfg.reset_fraction).ceil()) as usize;
        if n_reset == 0 {
            return vec![false; self.cursor.len()];
        }
        let mut rng = ChaCha20Rng::seed_from_u64(cfg.seed ^ (0x1_2F_9E_5C_00u64 + step as u64));
        let mut which: Vec<usize> = (0..self.cursor.len()).collect();
        // Deterministic partial Fisher-Yates: first n_reset picks, then sort
        // the picks for a canonical reset order.
        for i in 0..n_reset.min(which.len()) {
            let j = i + (rng.gen::<u64>() as usize) % (which.len() - i);
            which.swap(i, j);
        }
        which.truncate(n_reset);
        which.sort_unstable();
        let mut flags = vec![false; self.cursor.len()];
        for &i in &which {
            flags[i] = true;
        }
        flags
    }
}

#[cfg(test)]
mod unit {
    use super::*;

    fn small_cfg() -> SimConfig {
        SimConfig {
            batch: 4,
            seed: 7,
            ..SimConfig::default()
        }
    }

    #[test]
    fn synthetic_corpus_deterministic_and_utf8() {
        let cfg = small_cfg();
        let a = generate_synthetic_corpus(&cfg);
        let b = generate_synthetic_corpus(&cfg);
        assert_eq!(a, b, "same seed ⇒ identical corpus");
        assert!(!a.is_empty());
        assert!(std::str::from_utf8(&a).is_ok(), "synthetic corpus must be valid UTF-8");
        let cfg2 = SimConfig { seed: 8, ..small_cfg() };
        let c = generate_synthetic_corpus(&cfg2);
        assert_ne!(a, c, "different seed ⇒ different corpus");
    }

    #[test]
    fn input_target_pairs_are_consecutive_bytes_with_wrap() {
        let corpus = b"abcdefgh".to_vec();
        let mut s = ByteSampler::with_offsets(corpus, &[0, 2]);
        assert_eq!(s.inputs(), vec![b'a', b'c']);
        assert_eq!(s.targets(), vec![b'b', b'd']);
        s.advance(6);
        assert_eq!(s.inputs(), vec![b'g', b'a']); // 6, then 8 % 8 = 0 (wrap)
        assert_eq!(s.targets(), vec![b'h', b'b']);
        // Corpus-wide wrap property: target is always corpus[(cursor+1)%len].
        let corpus2 = (0..16u8).collect::<Vec<u8>>();
        let s2 = ByteSampler::with_offsets(corpus2, &[0, 15]);
        assert_eq!(s2.targets()[1], 0, "target of last byte wraps to the first");
    }

    #[test]
    fn prev_inputs_read_the_previous_byte() {
        let corpus = b"wxyz".to_vec();
        let mut s = ByteSampler::with_offsets(corpus, &[0]);
        assert_eq!(s.inputs(), vec![b'w']);
        s.advance(1);
        assert_eq!(s.inputs(), vec![b'x']);
        assert_eq!(s.prev_inputs(), vec![b'w'], "cursor-1 is the byte just read");
        s.advance(1);
        assert_eq!(s.inputs(), vec![b'y']);
        assert_eq!(s.prev_inputs(), vec![b'x']);
        // Wrap: from cursor 0 backwards lands on the last corpus byte.
        s.advance(2);
        assert_eq!(s.inputs(), vec![b'w']);
        assert_eq!(s.prev_inputs(), vec![b'z']);
    }

    #[test]
    fn reset_flags_deterministic_and_fractional() {
        let cfg = SimConfig { seed: 3, ..SimConfig::default() };
        let s = ByteSampler::new((0..=255u8).collect(), 32, 3);
        let f1 = s.reset_flags(0, &cfg);
        let f2 = s.reset_flags(0, &cfg);
        let f3 = s.reset_flags(1, &cfg);
        assert_eq!(f1, f2, "same step ⇒ same flags");
        assert_eq!(f1.iter().filter(|&&x| x).count(), 4, "~10% of 32 streams");
        // Different step ⇒ (typically) different picks; at minimum still ~10%.
        assert_eq!(f3.iter().filter(|&&x| x).count(), 4);
    }
}
