//! Linear-complexity test.
//!
//! Every bit position of the block is a lane: lane `xi` is the sequence of bit `xi` of block 0,
//! block 1, block 2, and so on. The Berlekamp–Massey algorithm finds the length `L` of the
//! shortest linear recurrence over GF(2) that generates the first `n` bits of each lane. For
//! random bits `L` is within a few bits of `n / 2`: it is `n / 2 - d` or less with probability
//! about `2^-2d`.
//!
//! A generator that is linear over GF(2) (Mersenne Twister, xorshift, LFSRs, the lowest bit of a
//! lagged Fibonacci generator) gives every lane a complexity at most the degree of its recurrence,
//! however many words the recurrence spans and however many bits it involves. Neither matters to
//! the test; it only needs `n` above about twice the degree. The histogram search finds such a
//! relation only when it involves at most `k` bits of one block.
//!
//! The p-value is the smallest two-sided p-value of a lane, corrected for the number of lanes.

use super::stats::smallest_corrected;
use super::{Outcome, Statistic};
use crate::common::{bit_value_in_block, Res};
use rayon::prelude::*;
use serde_json::json;

/// Shortest sequence the test accepts.
pub(crate) const MIN_LENGTH: usize = 64;

/// Length of the shortest linear recurrence over GF(2) that generates `seq` (the Berlekamp–Massey
/// algorithm, 64 bits at a time).
pub(crate) fn linear_complexity(seq: &[bool]) -> usize {
    let n = seq.len();
    // The sequence reversed, `r_k = s_{n-1-k}`, followed by zero words. With it the discrepancy
    // at step i, `s_i + c_1 s_{i-1} + ... + c_L s_{i-L}`, is the parity of `C & (r >> (n-1-i))`.
    let words = n / 64 + 3;
    let mut r = vec![0u64; words];
    for (t, &bit) in seq.iter().enumerate() {
        if bit {
            let k = n - 1 - t;
            r[k / 64] |= 1 << (k % 64);
        }
    }

    // Connection polynomials, coefficient j at bit j: the current one, the one before the last
    // length change, and scratch space. Their degree never exceeds n.
    let mut c = vec![0u64; words];
    let mut b = vec![0u64; words];
    let mut t = vec![0u64; words];
    c[0] = 1;
    b[0] = 1;
    // Current length, the degree bound of b, and the step of the last length change.
    let (mut l, mut b_degree, mut m) = (0usize, 0usize, -1i64);

    for i in 0..n {
        let (first, shift) = ((n - 1 - i) / 64, (n - 1 - i) % 64);
        let used = l / 64 + 1;
        let mut acc = 0u64;
        for (k, &ck) in c[..used].iter().enumerate() {
            let mut window = r[first + k] >> shift;
            if shift != 0 {
                window |= r[first + k + 1] << (64 - shift);
            }
            acc ^= ck & window;
        }
        if acc.count_ones().is_multiple_of(2) {
            continue;
        }

        let lengthen = 2 * l <= i;
        if lengthen {
            t[..used].copy_from_slice(&c[..used]);
        }
        // c += x^(i - m) b
        let distance = (i as i64 - m) as usize;
        let (word_shift, bit_shift) = (distance / 64, distance % 64);
        for k in 0..=b_degree / 64 {
            c[k + word_shift] ^= b[k] << bit_shift;
            if bit_shift != 0 {
                c[k + word_shift + 1] ^= b[k] >> (64 - bit_shift);
            }
        }
        if lengthen {
            // b takes the old c, whose degree is at most the old length.
            std::mem::swap(&mut b, &mut t);
            b_degree = l;
            l = i + 1 - l;
            m = i as i64;
        }
    }
    l
}

/// log2 of the probability that `n` random bits have linear complexity `l`: there are
/// `2^min(2n - 2l, 2l - 1)` such sequences for `1 <= l <= n`, and one for `l = 0`.
fn log2_probability(n: usize, l: usize) -> f64 {
    if l == 0 {
        -(n as f64)
    } else {
        (2 * (n - l)).min(2 * l - 1) as f64 - n as f64
    }
}

/// Sum of the probabilities of the complexities `ls`, which must move away from the most likely
/// complexity, so that the terms only shrink (each by a factor of 4).
fn tail(n: usize, ls: impl Iterator<Item = usize>) -> f64 {
    let mut sum = 0.0;
    for l in ls {
        let term = log2_probability(n, l).exp2();
        sum += term;
        if term <= sum * 1e-18 {
            break;
        }
    }
    sum
}

/// Two-sided p-value of linear complexity `l` for `n` random bits: twice the smaller of
/// `P(L <= l)` and `P(L >= l)`, exact.
pub(crate) fn complexity_p_value(n: usize, l: usize) -> f64 {
    // The most likely complexity, with probability 1/2.
    let mode = n.div_ceil(2);
    let lower = if l < mode {
        tail(n, (0..=l).rev())
    } else {
        1.0 - tail(n, l + 1..=n)
    };
    let upper = if l > mode {
        tail(n, l..=n)
    } else {
        1.0 - tail(n, (0..l).rev())
    };
    (2.0 * lower.min(upper)).min(1.0)
}

/// The first `n` bits of lane `bit`: bit `bit` of each of the first `n` blocks.
fn lane(data: &[u8], block_bytes: usize, bit: usize, n: usize) -> Vec<bool> {
    data.chunks_exact(block_bytes)
        .take(n)
        .map(|block| bit_value_in_block(bit, block))
        .collect()
}

pub(crate) fn linear_complexity_test(data: &[u8], block: usize, length: usize) -> Res<Outcome> {
    let block_bytes = block / 8;
    let n_blocks = data.len() / block_bytes;
    let n = length.min(n_blocks);
    if n < MIN_LENGTH {
        return Err(format!(
            "input has {n_blocks} blocks of {block} bits; the linear complexity of a lane needs \
             at least {MIN_LENGTH}"
        )
        .into());
    }

    let complexities: Vec<usize> = (0..block)
        .into_par_iter()
        .map(|bit| linear_complexity(&lane(data, block_bytes, bit, n)))
        .collect();
    let p_values: Vec<f64> = complexities
        .iter()
        .map(|&l| complexity_p_value(n, l))
        .collect();
    let (extreme, p_value) = smallest_corrected(&p_values);
    let lowest = *complexities.iter().min().unwrap();
    let highest = *complexities.iter().max().unwrap();
    let mode = n.div_ceil(2);
    let far: Vec<usize> = (0..block)
        .filter(|&bit| complexities[bit].abs_diff(mode) > 16)
        .collect();

    let mut setup = vec![
        format!("{block} lanes, one per bit of a {block}-bit block; {n} bits of each."),
        format!(
            "Linear complexity of a lane: lowest {lowest}, highest {highest}; for random bits \
             {mode} or within a few bits of it."
        ),
    ];
    if !far.is_empty() {
        let shown: Vec<String> = far
            .iter()
            .take(8)
            .map(|&bit| format!("x{bit} ({})", complexities[bit]))
            .collect();
        let more = match far.len() - shown.len() {
            0 => String::new(),
            rest => format!(" and {rest} more"),
        };
        setup.push(format!(
            "{} lanes are more than 16 bits away from {mode}: {}{more}.",
            far.len(),
            shown.join(", "),
        ));
    }

    Ok(Outcome {
        title: "Linear-complexity test",
        setup,
        statistics: vec![Statistic {
            name: "most extreme lane",
            description: format!(
                "x{extreme}, linear complexity {} against {mode} expected, corrected for {block} \
                 lanes",
                complexities[extreme]
            ),
            p_value,
        }],
        combination: "that of the most extreme lane, corrected for the number of lanes",
        p_value,
        json: json!({
            "bits-per-lane": n,
            "lanes": block,
            "expected": mode,
            "complexities": complexities,
            "extreme-lane": extreme,
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::*;

    const ALPHA: f64 = 1e-4;

    /// Berlekamp–Massey one bit at a time, as in the textbook.
    fn naive(s: &[bool]) -> usize {
        let n = s.len();
        let (mut c, mut b) = (vec![false; n + 1], vec![false; n + 1]);
        c[0] = true;
        b[0] = true;
        let (mut l, mut m) = (0usize, -1i64);
        for i in 0..n {
            let mut d = s[i];
            for j in 1..=l {
                d ^= c[j] && s[i - j];
            }
            if !d {
                continue;
            }
            let old = c.clone();
            let shift = (i as i64 - m) as usize;
            for j in 0..=n - shift {
                c[j + shift] ^= b[j];
            }
            if 2 * l <= i {
                l = i + 1 - l;
                m = i as i64;
                b = old;
            }
        }
        l
    }

    fn random_bits(n: usize, seed: u64) -> Vec<bool> {
        let mut rng = SmallRng::seed_from_u64(seed);
        (0..n).map(|_| rng.next_u32() & 1 == 1).collect()
    }

    #[test]
    fn test_known_complexities() {
        assert_eq!(linear_complexity(&[false; 100]), 0);
        assert_eq!(linear_complexity(&[true; 100]), 1);
        // n - 1 zeros and a one: no recurrence shorter than n generates it.
        let mut s = vec![false; 200];
        s[199] = true;
        assert_eq!(linear_complexity(&s), 200);
        // Alternating bits: s_i = s_{i-2}.
        let s: Vec<bool> = (0..130).map(|i| i % 2 == 0).collect();
        assert_eq!(linear_complexity(&s), 2);
    }

    #[test]
    fn test_matches_naive_algorithm() {
        for (seed, n) in [(1, 1), (2, 63), (3, 64), (4, 65), (5, 300), (6, 1000)] {
            let s = random_bits(n, seed);
            assert_eq!(linear_complexity(&s), naive(&s), "n = {n}");
        }
        // A sequence with a short recurrence that turns random halfway.
        let mut s = random_bits(500, 7);
        for i in 20..250 {
            s[i] = s[i - 7] ^ s[i - 20];
        }
        assert_eq!(linear_complexity(&s), naive(&s));
    }

    #[test]
    fn test_lfsr_complexity_is_its_degree() {
        // x^127 + x + 1 is primitive: the sequence has complexity 127 however long it is.
        let mut s = random_bits(127, 8);
        for i in 127..5000 {
            let next = s[i - 127] ^ s[i - 126];
            s.push(next);
        }
        assert_eq!(linear_complexity(&s), 127);
    }

    #[test]
    fn test_p_value_distribution() {
        // The probabilities of all complexities sum to 1.
        for n in [1, 2, 3, 10, 11, 64] {
            let total: f64 = (0..=n).map(|l| log2_probability(n, l).exp2()).sum();
            assert!((total - 1.0).abs() < 1e-12, "n = {n}: {total}");
        }
        // n = 10: P(L <= 3) = (1 + 2 + 8 + 32) / 1024, P(L >= 7) = (16 + 4 + 1 + 1/4... ) / 1024.
        let n = 10;
        let lower: f64 = (0..=3).map(|l| log2_probability(n, l).exp2()).sum();
        assert!((complexity_p_value(n, 3) - 2.0 * lower).abs() < 1e-15);
        let upper: f64 = (7..=10).map(|l| log2_probability(n, l).exp2()).sum();
        assert!((complexity_p_value(n, 7) - 2.0 * upper).abs() < 1e-15);
        assert_eq!(complexity_p_value(n, 5), 1.0);
        assert_eq!(complexity_p_value(100_000, 50_000), 1.0);
        // Far below n/2 the p-value is about 2^(2l - n).
        let p = complexity_p_value(100_000, 49_980);
        assert!(p < 1e-11 && p > 1e-13, "{p}");
        assert_eq!(complexity_p_value(100_000, 607), 0.0);
    }

    #[test]
    fn test_random_data_is_not_rejected() {
        for seed in 1..=5 {
            let mut data = vec![0u8; 16 * 5000];
            SmallRng::seed_from_u64(seed).fill_bytes(&mut data);
            let p = linear_complexity_test(&data, 128, 5000).unwrap().p_value;
            assert!(p >= ALPHA, "seed {seed}: p = {p}");
        }
    }

    /// 32-bit xorshift (Marsaglia's 13, 17, 5): linear over GF(2), degree 32.
    fn xorshift32(words: usize) -> Vec<u8> {
        let mut x = 2463534242u32;
        let mut out = Vec::with_capacity(4 * words);
        for _ in 0..words {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    #[test]
    fn test_linear_generator_is_rejected() {
        let data = xorshift32(4 * 2000);
        let outcome = linear_complexity_test(&data, 128, 2000).unwrap();
        assert!(outcome.p_value < 1e-100, "p = {}", outcome.p_value);
        // Every lane of the 128-bit block takes every fourth word, which keeps the degree.
        let complexities = outcome.json["complexities"].as_array().unwrap();
        assert!(complexities.iter().all(|l| l.as_u64().unwrap() <= 32));
    }

    #[test]
    fn test_short_input_is_an_error() {
        assert!(linear_complexity_test(&[0u8; 16 * 63], 128, 100_000).is_err());
        assert!(linear_complexity_test(&[0u8; 16 * 64], 128, 100_000).is_ok());
    }
}
