//! Philox4x32-10 counter-based pseudorandom number generator (pure safe Rust).
//!
//! Implementation follows the Random123 Philox4x32-10 specification of
//! Salmon, Moraes, Dror & Shaw (SC'11), using the canonical multipliers
//! `M0 = 0xD2511F53`, `M1 = 0xCD9E8D57` and key bumps
//! `W0 = 0x9E3779B9`, `W1 = 0xBB67AE85`. The round permutation is
//! cross-checked in the unit tests against the published Random123
//! `tests/kat_vectors` values for `philox4x32` with 10 rounds.
//!
//! Streams are counter based: a four-word counter
//! `[rep_lo, rep_hi, block, 0]` is paired with a two-word key derived from the
//! run seed and the delay level. Each block consumes `block = 0, 1, 2, ...`
//! and yields four 32-bit words. Because every replication owns its own
//! counter range, the stream for replication `rep` does not depend on which
//! thread (or in what order) evaluates it.

/// First Philox4x32 multiplier (Random123 `PHILOX_M4x32_0`).
pub const PHILOX_M0: u32 = 0xD251_1F53;
/// Second Philox4x32 multiplier (Random123 `PHILOX_M4x32_1`).
pub const PHILOX_M1: u32 = 0xCD9E_8D57;
/// First Philox4x32 key bump (Random123 `PHILOX_W32_0`).
pub const PHILOX_W0: u32 = 0x9E37_79B9;
/// Second Philox4x32 key bump (Random123 `PHILOX_W32_1`).
pub const PHILOX_W1: u32 = 0xBB67_AE85;
/// Number of rounds in the standard Philox4x32-10 generator.
pub const PHILOX_ROUNDS: usize = 10;
/// Scale factor `2^-53` used to convert the top 53 bits of a 64-bit word to a double.
const TWO_POW_NEG_53: f64 = 1.0 / 9_007_199_254_740_992.0;

/// Full 32x32 -> 64-bit product split into `(hi, lo)`.
#[inline]
pub fn mulhilo(a: u32, b: u32) -> (u32, u32) {
    let product = (a as u64) * (b as u64);
    ((product >> 32) as u32, product as u32)
}

/// One canonical Philox4x32 round.
#[inline]
pub fn philox4x32_round(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let (hi0, lo0) = mulhilo(PHILOX_M0, counter[0]);
    let (hi1, lo1) = mulhilo(PHILOX_M1, counter[2]);
    [
        hi1 ^ counter[1] ^ key[0],
        lo1,
        hi0 ^ counter[3] ^ key[1],
        lo0,
    ]
}

/// Philox4x32 with `rounds` rounds (canonical `rounds = 10`).
pub fn philox4x32(counter: [u32; 4], key: [u32; 2], rounds: usize) -> [u32; 4] {
    let mut c = counter;
    let mut k = key;
    for round in 0..rounds {
        if round > 0 {
            k[0] = k[0].wrapping_add(PHILOX_W0);
            k[1] = k[1].wrapping_add(PHILOX_W1);
        }
        c = philox4x32_round(c, k);
    }
    c
}

/// Philox4x32-10 bijection: 10 rounds with key bumps between rounds.
#[inline]
pub fn philox4x32_10(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    philox4x32(counter, key, PHILOX_ROUNDS)
}

/// SplitMix64 mixing step (used only to expand a single seed into key words).
#[inline]
pub fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Expand a 64-bit seed into the two 32-bit Philox key words.
pub fn key_from_seed(seed: u64) -> [u32; 2] {
    let mut state = seed;
    let first = splitmix64_next(&mut state);
    let second = splitmix64_next(&mut state);
    [(first >> 32) as u32, (second >> 32) as u32]
}

/// Derive the Philox key for one `(seed, delay)` level.
///
/// Mixing the IEEE-754 bit pattern of the delay into the seed makes each
/// delay level an independent stream that does not depend on the position of
/// the level in the caller's delay list. `-0.0` is normalized to `+0.0`.
pub fn stream_key(seed: u64, delay: f64) -> [u32; 2] {
    let bits = if delay == 0.0 { 0u64 } else { delay.to_bits() };
    let mixed = seed ^ bits.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    key_from_seed(mixed)
}

/// Counter-based stream for a single replication.
///
/// Philox yields four `u32` words per counter block. Double-precision uniforms
/// concatenate consecutive 32-bit words into a 64-bit word and take its top 53
/// bits, so each double consumes two 32-bit outputs.
#[derive(Debug, Clone)]
pub struct PhiloxRng {
    key: [u32; 2],
    rep_lo: u32,
    rep_hi: u32,
    block: u32,
    buffer: [u32; 4],
    index: usize,
}

impl PhiloxRng {
    /// Create the stream for replication `rep` under `key`.
    pub fn new(key: [u32; 2], rep: u64) -> Self {
        Self {
            key,
            rep_lo: rep as u32,
            rep_hi: (rep >> 32) as u32,
            block: 0,
            buffer: [0; 4],
            index: 4,
        }
    }

    /// Counter block currently held in the buffer (for diagnostics and tests).
    #[inline]
    pub fn current_block(&self) -> u32 {
        self.block
    }

    /// Next 32-bit word; refills by evaluating one Philox block when needed.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= 4 {
            self.buffer = philox4x32_10([self.rep_lo, self.rep_hi, self.block, 0], self.key);
            self.block = self.block.wrapping_add(1);
            self.index = 0;
        }
        let word = self.buffer[self.index];
        self.index += 1;
        word
    }

    /// Next 64-bit word assembled little-endian from two consecutive 32-bit words.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let lo = self.next_u32() as u64;
        let hi = self.next_u32() as u64;
        (hi << 32) | lo
    }

    /// Uniform double in `[0, 1)` with 53 random bits: `(word >> 11) * 2^-53`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * TWO_POW_NEG_53
    }

    /// Open-interval uniform double in `(0, 1)`:
    /// `((word >> 11) + 0.5) * 2^-53`, safe for `ln`.
    #[inline]
    pub fn next_f64_open(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) * TWO_POW_NEG_53
    }
}
