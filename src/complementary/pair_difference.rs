//! Pair-difference test.
//!
//! Takes two outputs that are related by construction and looks at their difference
//! `D = y1 ^ y2`. In random data every bit of `D` is 1 with probability 1/2, independently.
//!
//! - **dense**: the number of set bits of `D` over all pairs. Catches a flip probability of
//!   1/2 ± ε spread over every output bit, too small for any single bit or bit set to show.
//! - **dense, per lane**: the same for every lane (word) of `D` on its own; the most extreme
//!   lane, corrected for the number of lanes. Catches the same bias when it sits in a few words.
//! - **sparse**: the number of lanes of `D` with at most 2 set bits. Catches a differential that
//!   holds with high probability, such as the word differences of reduced-round MD5.
//! - **sparse, per lane**: the same for every lane; the most extreme lane, corrected for the
//!   number of lanes.
//!
//! The p-value is 4 times the smallest of the four (Bonferroni).

use super::stats::{binomial_greater, fair_bits, smallest_corrected};
use super::{Outcome, Statistic};
use crate::common::Res;
use clap::ValueEnum;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;

/// Which two outputs form a pair.
#[derive(ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Pairing {
    /// The first and the second half of every block, as the two outputs of a block of SAC data
    /// (the output for an input and for the same input with one bit flipped).
    #[default]
    #[serde(rename = "halves")]
    Halves,
    /// Every block and the next one, as consecutive outputs for counter or low-Hamming-weight
    /// inputs.
    #[serde(rename = "consecutive")]
    Consecutive,
}

impl Pairing {
    fn describe(self, block: usize) -> String {
        match self {
            Pairing::Halves => format!("first against second half of each {block}-bit block"),
            Pairing::Consecutive => format!("each {block}-bit block against the next one"),
        }
    }
}

/// Lane widths the test accepts, in bits.
pub(crate) const LANE_WIDTHS: [usize; 4] = [8, 16, 32, 64];

/// A lane of the difference with at most this many set bits counts as sparse.
const SPARSE_WEIGHT: u32 = 2;

/// Pairs per parallel work item.
const PAIRS_PER_TASK: usize = 1 << 14;

/// Per-lane sums over the pairs.
struct Tally {
    /// Set bits of the difference.
    weight: Vec<u64>,
    /// Pairs whose difference has at most `SPARSE_WEIGHT` set bits.
    sparse: Vec<u64>,
}

impl Tally {
    fn new(lanes: usize) -> Tally {
        Tally {
            weight: vec![0; lanes],
            sparse: vec![0; lanes],
        }
    }

    fn add(&mut self, a: &[u8], b: &[u8], lane_bytes: usize) {
        for (j, (x, y)) in a
            .chunks_exact(lane_bytes)
            .zip(b.chunks_exact(lane_bytes))
            .enumerate()
        {
            let h: u32 = x.iter().zip(y).map(|(u, v)| (u ^ v).count_ones()).sum();
            self.weight[j] += u64::from(h);
            self.sparse[j] += u64::from(h <= SPARSE_WEIGHT);
        }
    }

    fn merge(mut self, other: Tally) -> Tally {
        for (a, b) in self.weight.iter_mut().zip(&other.weight) {
            *a += b;
        }
        for (a, b) in self.sparse.iter_mut().zip(&other.sparse) {
            *a += b;
        }
        self
    }
}

/// Probability that a uniformly random `lane`-bit word has at most `SPARSE_WEIGHT` set bits.
fn sparse_probability(lane: usize) -> f64 {
    let mut ways = 0.0;
    let mut binomial = 1.0;
    for i in 0..=SPARSE_WEIGHT as usize {
        ways += binomial;
        binomial = binomial * (lane - i) as f64 / (i + 1) as f64;
    }
    ways / 2f64.powi(lane as i32)
}

/// Sums the differences of all pairs of `data`, read as `block`-bit blocks.
fn tally(data: &[u8], block: usize, pairing: Pairing, lane: usize) -> Res<(usize, Tally)> {
    let block_bytes = block / 8;
    let n_blocks = data.len() / block_bytes;
    let output_bits = match pairing {
        Pairing::Halves => block / 2,
        Pairing::Consecutive => block,
    };
    if !LANE_WIDTHS.contains(&lane) {
        return Err(format!("the lane width must be one of {LANE_WIDTHS:?}, not {lane}").into());
    }
    if !output_bits.is_multiple_of(lane) {
        return Err(format!(
            "an output of {output_bits} bits ({}) is not a whole number of {lane}-bit lanes",
            pairing.describe(block)
        )
        .into());
    }
    let pairs = match pairing {
        Pairing::Halves => n_blocks,
        Pairing::Consecutive => n_blocks.saturating_sub(1),
    };
    if pairs == 0 {
        return Err(format!(
            "input is {} bytes, too short for a single pair ({})",
            data.len(),
            pairing.describe(block)
        )
        .into());
    }

    let lanes = output_bits / lane;
    let (lane_bytes, output_bytes) = (lane / 8, output_bits / 8);
    let tasks = pairs.div_ceil(PAIRS_PER_TASK);
    let tally = (0..tasks)
        .into_par_iter()
        .map(|task| {
            let mut t = Tally::new(lanes);
            let first = task * PAIRS_PER_TASK;
            for p in first..pairs.min(first + PAIRS_PER_TASK) {
                let start = p * block_bytes;
                let (a, b) = match pairing {
                    Pairing::Halves => data[start..start + block_bytes].split_at(output_bytes),
                    Pairing::Consecutive => (
                        &data[start..start + output_bytes],
                        &data[start + block_bytes..start + block_bytes + output_bytes],
                    ),
                };
                t.add(a, b, lane_bytes);
            }
            t
        })
        .reduce(|| Tally::new(lanes), Tally::merge);
    Ok((pairs, tally))
}

pub(crate) fn pair_difference(
    data: &[u8],
    block: usize,
    pairing: Pairing,
    lane: usize,
) -> Res<Outcome> {
    let (pairs, tally) = tally(data, block, pairing, lane)?;
    let lanes = tally.weight.len();
    let n = pairs as u64;
    let lane_bits = lane as u64;
    let lane_name = |j: usize| format!("lane {j} (bits x{}..x{})", j * lane, (j + 1) * lane - 1);

    // Dense: every bit of the difference is a fair coin.
    let total_weight: u64 = tally.weight.iter().sum();
    let total_bits = n * lane_bits * lanes as u64;
    let (z_dense, p_dense) = fair_bits(total_bits, total_weight);
    let lane_dense: Vec<(f64, f64)> = tally
        .weight
        .iter()
        .map(|&w| fair_bits(n * lane_bits, w))
        .collect();
    let lane_dense_p: Vec<f64> = lane_dense.iter().map(|d| d.1).collect();
    let (dense_lane, p_dense_lane) = smallest_corrected(&lane_dense_p);

    // Sparse: a lane of the difference has weight <= 2 with a tiny probability.
    let prob = sparse_probability(lane);
    let total_sparse: u64 = tally.sparse.iter().sum();
    let p_sparse = binomial_greater(n * lanes as u64, total_sparse, prob);
    let lane_sparse_p: Vec<f64> = tally
        .sparse
        .iter()
        .map(|&s| binomial_greater(n, s, prob))
        .collect();
    let (sparse_lane, p_sparse_lane) = smallest_corrected(&lane_sparse_p);

    let statistics = vec![
        Statistic {
            name: "dense",
            description: format!(
                "mean weight of the difference {:.4} of {} bits, expected {} (z = {z_dense:.2})",
                total_weight as f64 / n as f64,
                lane * lanes,
                lane * lanes / 2,
            ),
            p_value: p_dense,
        },
        Statistic {
            name: "dense, per lane",
            description: format!(
                "most extreme: {}, mean weight {:.4} of {lane} (z = {:.2}), corrected for {lanes} \
                 lanes",
                lane_name(dense_lane),
                tally.weight[dense_lane] as f64 / n as f64,
                lane_dense[dense_lane].0,
            ),
            p_value: p_dense_lane,
        },
        Statistic {
            name: "sparse",
            description: format!(
                "{total_sparse} lanes of weight <= {SPARSE_WEIGHT}, expected {:.3}",
                prob * (n * lanes as u64) as f64
            ),
            p_value: p_sparse,
        },
        Statistic {
            name: "sparse, per lane",
            description: format!(
                "most extreme: {}, {} of weight <= {SPARSE_WEIGHT}, expected {:.3}, corrected for \
                 {lanes} lanes",
                lane_name(sparse_lane),
                tally.sparse[sparse_lane],
                prob * n as f64,
            ),
            p_value: p_sparse_lane,
        },
    ];
    let smallest = statistics
        .iter()
        .map(|s| s.p_value)
        .fold(f64::INFINITY, f64::min);

    Ok(Outcome {
        title: "Pair-difference test",
        setup: vec![
            format!("{pairs} pairs: {}.", pairing.describe(block)),
            format!(
                "Difference of each pair: {} bits in {lanes} lanes of {lane} bits.",
                lane * lanes
            ),
        ],
        p_value: (4.0 * smallest).min(1.0),
        combination: "4 x the smallest of the four (Bonferroni)",
        statistics,
        json: json!({
            "pairs": pairs,
            "pairing": pairing,
            "lane-bits": lane,
            "lanes": lanes,
            "dense": {"weight": total_weight, "bits": total_bits, "z-score": z_dense,
                      "p-value": p_dense},
            "dense-lane": {"lane": dense_lane, "weights": tally.weight, "z-score":
                           lane_dense[dense_lane].0, "p-value": p_dense_lane},
            "sparse": {"count": total_sparse, "expected": prob * (n * lanes as u64) as f64,
                       "p-value": p_sparse},
            "sparse-lane": {"lane": sparse_lane, "counts": tally.sparse,
                            "expected": prob * n as f64, "p-value": p_sparse_lane},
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
    fn test_sparse_probability() {
        assert_eq!(sparse_probability(32), 529.0 / 2f64.powi(32));
        assert_eq!(sparse_probability(8), 37.0 / 256.0);
        assert_eq!(sparse_probability(64), 2081.0 / 2f64.powi(64));
    }

    #[test]
    fn test_tally_counts_the_right_pairs() {
        // Two 32-bit blocks: 0x00000000 0x00000003 and 0xffffffff 0x00000000.
        let data = [0, 0, 0, 0, 0, 0, 0, 3, 255, 255, 255, 255, 0, 0, 0, 0];
        let (pairs, t) = tally(&data, 64, Pairing::Halves, 32).unwrap();
        assert_eq!(pairs, 2);
        assert_eq!(t.weight, vec![2 + 32]);
        assert_eq!(t.sparse, vec![1]);

        // Four 32-bit blocks 00000000, 00000003, ffffffff, 00000000 and two 16-bit lanes. The
        // differences of consecutive blocks are 00000003, fffffffc and ffffffff.
        let (pairs, t) = tally(&data, 32, Pairing::Consecutive, 16).unwrap();
        assert_eq!(pairs, 3);
        assert_eq!(t.weight, vec![16 + 16, 2 + 14 + 16]);
        assert_eq!(t.sparse, vec![1, 1]);
    }

    #[test]
    fn test_invalid_shapes_are_errors() {
        let data = random_bytes(1024, 1);
        // 48-bit halves are not whole 32-bit lanes.
        assert!(pair_difference(&data, 96, Pairing::Halves, 32).is_err());
        assert!(pair_difference(&data, 96, Pairing::Halves, 16).is_ok());
        assert!(pair_difference(&data, 128, Pairing::Halves, 12).is_err());
        assert!(pair_difference(&data[..8], 128, Pairing::Halves, 32).is_err());
        assert!(pair_difference(&data[..16], 128, Pairing::Consecutive, 32).is_err());
    }

    #[test]
    fn test_random_data_is_not_rejected() {
        for seed in 1..=5 {
            let data = random_bytes(1 << 20, seed);
            for (block, pairing) in [(256, Pairing::Halves), (128, Pairing::Consecutive)] {
                let p = pair_difference(&data, block, pairing, 32).unwrap().p_value;
                assert!(p >= ALPHA, "seed {seed}, {pairing:?}: p = {p}");
            }
        }
    }

    /// SAC-like data in which the first `biased_bytes` bytes of the second half of each block
    /// differ from the first half in each bit with probability 0.48 instead of 0.5.
    fn dense_bias(blocks: usize, half_bytes: usize, biased_bytes: usize, seed: u64) -> Vec<u8> {
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut data = random_bytes(blocks * 2 * half_bytes, seed);
        for block in data.chunks_exact_mut(2 * half_bytes) {
            let (a, b) = block.split_at_mut(half_bytes);
            for (x, y) in a.iter().zip(b.iter_mut()).take(biased_bytes) {
                let mut flips = 0u8;
                for bit in 0..8 {
                    if rng.next_u32() % 100 < 48 {
                        flips |= 1 << bit;
                    }
                }
                *y = x ^ flips;
            }
        }
        data
    }

    #[test]
    fn test_dense_bias_is_rejected() {
        // The bias is in the first lane only: the per-lane statistic finds it.
        let data = dense_bias(1 << 13, 16, 4, 7);
        let outcome = pair_difference(&data, 256, Pairing::Halves, 32).unwrap();
        assert!(outcome.p_value < ALPHA, "p = {}", outcome.p_value);
        assert_eq!(outcome.json["dense-lane"]["lane"], 0);
        // Spread over all lanes, the pooled statistic finds it too.
        let data = dense_bias(1 << 13, 16, 16, 8);
        let outcome = pair_difference(&data, 256, Pairing::Halves, 32).unwrap();
        assert!(outcome.statistics[0].p_value < ALPHA);
    }

    #[test]
    fn test_sparse_differential_is_rejected() {
        // In one pair of 2000, lane 1 of the second output differs from the first in a single
        // bit, as with a high-probability differential of reduced-round MD5. Everything else is
        // random.
        let mut data = random_bytes(32 * 20000, 9);
        for block in data.chunks_exact_mut(32).step_by(2000) {
            let (a, b) = block.split_at_mut(16);
            b[4..8].copy_from_slice(&a[4..8]);
            b[4] ^= 0x80;
        }
        let outcome = pair_difference(&data, 256, Pairing::Halves, 32).unwrap();
        assert!(outcome.p_value < ALPHA, "p = {}", outcome.p_value);
        assert_eq!(outcome.json["sparse-lane"]["lane"], 1);
        assert_eq!(outcome.json["sparse"]["count"], 10);
    }
}
