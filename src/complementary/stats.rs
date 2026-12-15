//! Null distributions shared by the complementary tests.

use crate::common::p_value;
use statrs::distribution::{DiscreteCDF, Poisson};
use statrs::function::erf::erfc;

/// Two-sided p-value of a standard normal score.
pub(crate) fn normal_two_sided(z: f64) -> f64 {
    erfc(z.abs() / std::f64::consts::SQRT_2).min(1.0)
}

/// z-score and two-sided p-value of `ones` set bits among `bits` fair coin flips.
///
/// The p-value is from the normal approximation. The tests count millions to billions of bits,
/// where it is accurate (a fair coin has no skew), while the exact binomial tail of `p_value`
/// loses precision near the centre at that size.
pub(crate) fn fair_bits(bits: u64, ones: u64) -> (f64, f64) {
    let z = (ones as f64 - bits as f64 / 2.0) / (bits as f64 / 4.0).sqrt();
    (z, normal_two_sided(z))
}

/// One-sided p-value of at least `hits` successes in `trials` trials of probability `prob`
/// (exact binomial; precise in the tail, which is what decides the test).
pub(crate) fn binomial_greater(trials: u64, hits: u64, prob: f64) -> f64 {
    p_value(trials as usize, hits as usize, prob)
}

/// Two-sided p-value of `observed` for a Poisson variable of the given mean: twice the smaller
/// tail, each tail including `observed`.
pub(crate) fn poisson_two_sided(observed: u64, mean: f64) -> f64 {
    let poisson = Poisson::new(mean).expect("the mean of a Poisson distribution must be positive");
    let lower = poisson.cdf(observed);
    let upper = if observed == 0 {
        1.0
    } else {
        poisson.sf(observed - 1)
    };
    (2.0 * lower.min(upper)).min(1.0)
}

/// The smallest of `p_values` and its index, multiplied by the number of p-values (Bonferroni).
pub(crate) fn smallest_corrected(p_values: &[f64]) -> (usize, f64) {
    let (index, smallest) = p_values
        .iter()
        .copied()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("at least one p-value");
    (index, (smallest * p_values.len() as f64).min(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= b.abs() * 1e-9
    }

    #[test]
    fn test_normal_two_sided() {
        // 2 * (1 - Phi(z)) for z = 1, 1.96, 3.890591886 and 6.
        assert!(close(normal_two_sided(1.0), 0.31731050786291404));
        assert!(close(normal_two_sided(-1.959963984540054), 0.05));
        assert!(close(normal_two_sided(3.890591886413094), 1e-4));
        assert!(close(normal_two_sided(6.0), 1.973175290075396e-9));
        assert_eq!(normal_two_sided(0.0), 1.0);
    }

    #[test]
    fn test_fair_bits() {
        let (z, p) = fair_bits(100, 60);
        assert!(close(z, 2.0));
        assert!(close(p, 0.04550026389635842));
        let (z, p) = fair_bits(100, 40);
        assert!(close(z, -2.0));
        assert!(close(p, 0.04550026389635842));
        assert_eq!(fair_bits(100, 50).1, 1.0);
        // scipy.stats.binomtest(199999111, 400000000).pvalue = 0.9292011205494037.
        let p = fair_bits(400_000_000, 199_999_111).1;
        assert!((p - 0.9292011205494037).abs() < 1e-4, "{p}");
    }

    #[test]
    fn test_poisson_two_sided() {
        // 2 * min(P(X <= k), P(X >= k)) for X ~ Poisson(10).
        assert!(close(
            poisson_two_sided(20, 10.0),
            2.0 * 0.0034543419758567007
        ));
        assert!(close(
            poisson_two_sided(2, 10.0),
            2.0 * 0.0027693957155115775
        ));
        assert!(close(poisson_two_sided(0, 128.0), 2.0 * (-128.0_f64).exp()));
        assert_eq!(poisson_two_sided(10, 10.0), 1.0);
        // A tiny mean: no event is the expected outcome, one event is surprising.
        assert_eq!(poisson_two_sided(0, 1e-9), 1.0);
        assert!(close(
            poisson_two_sided(1, 1e-9),
            2.0 * -(-1e-9_f64).exp_m1()
        ));
    }

    #[test]
    fn test_smallest_corrected() {
        assert_eq!(smallest_corrected(&[0.5, 0.01, 0.2, 0.3]), (1, 0.04));
        assert_eq!(smallest_corrected(&[0.5, 0.9]), (0, 1.0));
    }
}
