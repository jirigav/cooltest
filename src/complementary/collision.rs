//! Collision test.
//!
//! Cuts the data into values of `width` bits and counts collisions: values equal to one that came
//! earlier. For `n` uniformly random values out of `N = 2^width` about `n^2 / 2N` are expected.
//!
//! - **Too few** collisions: the values are drawn without replacement, as from a block cipher with
//!   a `width`-bit block in counter mode, which never repeats an output.
//! - **Too many**: the values take fewer than `N` values or some more often than others, as when
//!   one bit is a function of the others.
//!
//! Neither shows in a histogram of a few bits of a block. The p-value is two-sided.

use super::stats::{normal_two_sided, poisson_two_sided};
use super::{Outcome, Statistic};
use crate::common::Res;
use rayon::prelude::*;
use serde_json::json;

/// Widths the test accepts, in bits: whole bytes, up to 64.
pub(crate) fn valid_width(width: usize) -> bool {
    width.is_multiple_of(8) && (8..=64).contains(&width)
}

/// Above `n / N` of this, the count is compared with a normal distribution of the exact mean and
/// variance; below, with a Poisson distribution of the exact mean.
const SPARSE_LIMIT: f64 = 1.0 / 32.0;

/// Number of values equal to an earlier one.
fn count_collisions<T: Ord + Copy + Send>(mut values: Vec<T>) -> u64 {
    values.par_sort_unstable();
    values.windows(2).filter(|w| w[0] == w[1]).count() as u64
}

fn values(data: &[u8], width: usize) -> impl Iterator<Item = u64> + '_ {
    data.chunks_exact(width / 8)
        .map(|c| c.iter().fold(0u64, |v, &byte| v << 8 | u64::from(byte)))
}

/// `ln(1 + x) - x`, accurate for small `x`.
fn ln_1p_minus_x(x: f64) -> f64 {
    if x.abs() < 1e-2 {
        // -x^2/2 + x^3/3 - x^4/4 + ...
        let mut power = x * x;
        let mut sum = 0.0;
        for k in 2..20 {
            let term = power / k as f64;
            sum += if k % 2 == 0 { -term } else { term };
            power *= x;
        }
        sum
    } else {
        x.ln_1p() - x
    }
}

/// `e^x - 1 - x`, accurate for small `x`.
fn exp_m1_minus_x(x: f64) -> f64 {
    if x.abs() < 1e-2 {
        // x^2/2 + x^3/6 + ...
        let mut term = x * x / 2.0;
        let mut sum = 0.0;
        for k in 3..20 {
            sum += term;
            term *= x / k as f64;
        }
        sum
    } else {
        x.exp_m1() - x
    }
}

/// Exact mean and variance of the number of collisions among `n` uniformly random values out of
/// `space`.
///
/// Collisions are `n - N + E`, where `E` is the number of the `N = space` values that never
/// occur, so the variance is that of `E`. Both are written so that they keep their precision when
/// `n` is much smaller than `N`, where the textbook formulas subtract numbers of size `n` to get
/// a result of size `n^2 / 2N`.
pub(crate) fn collision_moments(n: f64, space: f64) -> (f64, f64) {
    let x = 1.0 / space;
    // n - N (1 - (1 - x)^n)
    let a = n * (-x).ln_1p();
    let mean = space * exp_m1_minus_x(a) + n * space * ln_1p_minus_x(-x);

    // With q1 = (1 - x)^n and q2 = (1 - 2x)^n,
    //   Var E = N (N - 1) q2 + N q1 - N^2 q1^2 = q2 (N (e^g - 1) - N^2 (e^d - 1)),
    // where g = n ln(1 + y), d = n ln(1 + xy) and y = x / (1 - 2x). The terms of size n cancel
    // in N g - N^2 d = n N^2 (x ln(1 + y) - ln(1 + xy)), which is summed as a series instead:
    //   x ln(1 + y) - ln(1 + xy) = sum over k >= 2 of (-1)^(k+1) y^k (x - x^k) / k.
    let y = x / (1.0 - 2.0 * x);
    let g = n * y.ln_1p();
    let d = n * (x * y).ln_1p();
    let mut series = 0.0;
    let (mut yk, mut xk) = (y * y, x * x);
    for k in 2..40 {
        let term = yk * (x - xk) / k as f64;
        series += if k % 2 == 0 { -term } else { term };
        yk *= y;
        xk *= x;
    }
    let bracket =
        space * exp_m1_minus_x(g) - space * space * exp_m1_minus_x(d) + n * space * space * series;
    let q2 = (n * (-2.0 * x).ln_1p()).exp();
    (mean, q2 * bracket)
}

pub(crate) fn collision_test(data: &[u8], width: usize) -> Res<Outcome> {
    if !valid_width(width) {
        return Err(format!("the width must be 8, 16, ..., 64 bits, not {width}").into());
    }
    let n = data.len() / (width / 8);
    let space = 2f64.powi(width as i32);
    if n < 2 {
        return Err(format!(
            "input is {} bytes, less than two {width}-bit values",
            data.len()
        )
        .into());
    }
    if n as f64 >= space {
        return Err(format!(
            "{n} values of {width} bits, more than the 2^{width} possible ones: nearly every \
             value repeats, so collisions say little; use a larger --width"
        )
        .into());
    }

    let collisions = if width <= 32 {
        count_collisions(values(data, width).map(|v| v as u32).collect())
    } else {
        count_collisions(values(data, width).collect())
    };
    let (mean, variance) = collision_moments(n as f64, space);
    let sparse = n as f64 <= space * SPARSE_LIMIT;
    let (p_value, method) = if sparse {
        (poisson_two_sided(collisions, mean), "Poisson".to_string())
    } else {
        let z = (collisions as f64 - mean) / variance.sqrt();
        (normal_two_sided(z), format!("normal, z = {z:.2}"))
    };

    Ok(Outcome {
        title: "Collision test",
        setup: vec![format!(
            "{n} values of {width} bits, out of 2^{width} possible."
        )],
        statistics: vec![Statistic {
            name: "collisions",
            description: format!(
                "{collisions} values equal to an earlier one, expected {mean:.1} ± {:.1} \
                 ({method}, two-sided)",
                variance.sqrt()
            ),
            p_value,
        }],
        combination: "the p-value of the collision count",
        p_value,
        json: json!({
            "values": n,
            "width": width,
            "collisions": collisions,
            "expected": mean,
            "standard-deviation": variance.sqrt(),
            "distribution": if sparse { "poisson" } else { "normal" },
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::*;

    const ALPHA: f64 = 1e-4;

    fn random_bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut dst = vec![0u8; n];
        SmallRng::seed_from_u64(seed).fill_bytes(&mut dst);
        dst
    }

    #[test]
    fn test_counts_collisions() {
        let data = [1, 2, 1, 3, 1, 2, 4, 5];
        assert_eq!(count_collisions(values(&data, 8).collect()), 3);
        assert_eq!(count_collisions(values(&data, 16).collect()), 1);
        let data = [1, 2, 1, 2, 1, 2, 4, 5];
        assert_eq!(count_collisions(values(&data, 16).collect()), 2);
    }

    #[test]
    fn test_moments_match_the_textbook_formulas() {
        // Two values out of four: one collision with probability 1/4.
        let (m, v) = collision_moments(2.0, 4.0);
        assert!(
            (m - 0.25).abs() < 1e-12 && (v - 0.1875).abs() < 1e-12,
            "{m} {v}"
        );
        // For a small space the direct formulas are precise enough to check against.
        for (n, space) in [
            (10.0, 256.0),
            (100.0, 256.0),
            (1000.0, 65536.0),
            (60000.0, 65536.0_f64),
        ] {
            let q1: f64 = (1.0 - 1.0 / space).powf(n);
            let q2: f64 = (1.0 - 2.0 / space).powf(n);
            let mean = n - space * (1.0 - q1);
            let variance = space * (space - 1.0) * q2 + space * q1 - space * space * q1 * q1;
            let (m, v) = collision_moments(n, space);
            assert!((m - mean).abs() < 1e-9 * mean, "n {n}: {m} != {mean}");
            assert!(
                (v - variance).abs() < 1e-6 * variance,
                "n {n}: {v} != {variance}"
            );
        }
        // Sparse: about n^2 / 2N, with a variance just below it.
        let (m, v) = collision_moments(1048576.0, 2f64.powi(32));
        assert!((m - 127.99).abs() < 0.01, "{m}");
        assert!(v < m && v > 0.99 * m, "{v}");
        let (m, v) = collision_moments(1e7, 2f64.powi(64));
        let expected = 1e14 / 2.0 / 2f64.powi(64);
        assert!((m - expected).abs() < 1e-6 * expected, "{m}");
        assert!((v - expected).abs() < 1e-3 * expected, "{v}");
    }

    #[test]
    fn test_random_data_is_not_rejected() {
        for seed in 1..=5 {
            let data = random_bytes(1 << 22, seed);
            for width in [24, 32, 64] {
                let p = collision_test(&data, width).unwrap().p_value;
                assert!(p >= ALPHA, "seed {seed}, width {width}: p = {p}");
            }
        }
    }

    #[test]
    fn test_permutation_is_rejected() {
        // A bijection of a counter: no 32-bit value ever repeats, against 128 collisions expected.
        let data: Vec<u8> = (0u32..1 << 20)
            .flat_map(|i| {
                let mut x = i.wrapping_mul(0x9E37_79B9);
                x ^= x >> 15;
                x.to_le_bytes()
            })
            .collect();
        let outcome = collision_test(&data, 32).unwrap();
        assert_eq!(outcome.json["collisions"], 0);
        assert!(outcome.p_value < 1e-50, "p = {}", outcome.p_value);
    }

    #[test]
    fn test_lost_entropy_is_rejected() {
        // Every word has even parity: half of the values never occur, collisions double.
        let mut data = random_bytes(1 << 22, 11);
        for word in data.chunks_exact_mut(4) {
            let parity = word.iter().map(|b| b.count_ones()).sum::<u32>() % 2;
            word[3] ^= parity as u8;
        }
        let outcome = collision_test(&data, 32).unwrap();
        assert!(outcome.p_value < 1e-20, "p = {}", outcome.p_value);
    }

    #[test]
    fn test_invalid_input_is_an_error() {
        let data = random_bytes(1 << 12, 1);
        assert!(collision_test(&data, 12).is_err());
        assert!(collision_test(&data, 72).is_err());
        // 4096 bytes are more 8-bit values than there are 8-bit values.
        assert!(collision_test(&data, 8).is_err());
        assert!(collision_test(&data[..1], 16).is_err());
        assert!(collision_test(&data, 16).is_ok());
    }
}
