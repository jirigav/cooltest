//! Complementary tests: each looks for a kind of structure that the histogram search cannot see.
//!
//! The histogram search tests a Boolean function of at most `k` bits of one block. Three kinds of
//! structure escape it, and each test here targets one of them:
//!
//! - [`pair_difference`]: a bias in the difference of two related outputs that is spread over
//!   all their bits (each bit flips with probability 1/2 ± ε), or a difference of a few bits that
//!   occurs far more often than chance allows.
//! - [`linear_complexity`]: a linear recurrence over GF(2) that spans more blocks or more bits than
//!   one `k`-bit histogram can hold, as in the Mersenne Twister.
//! - [`collision`]: a deficit or excess of repeated values, as from a permutation (a block cipher
//!   with a small block in counter mode) or from output that takes fewer values than it should.
//!
//! Each test computes a fixed, small set of statistics, so its p-value needs at most a small
//! Bonferroni correction and no held-out data.

mod collision;
mod linear_complexity;
mod pair_difference;
mod stats;

use crate::common::{load_data, statusln, Args, Res};
use crate::split::Split;
use clap::Subcommand;
use pair_difference::Pairing;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

/// The complementary tests, as `cooltest <FILE> complementary <TEST>` names them.
#[derive(Subcommand, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) enum ComplementaryTest {
    /// Compare pairs of related outputs bit by bit: the two halves of each block of SAC data, or
    /// consecutive blocks.
    ///
    /// For every pair (y1, y2) it takes D = y1 XOR y2 and tests whether its bits are fair coins,
    /// over all of D and per lane (word) of D, and whether lanes of D with at most 2 set bits
    /// are too frequent, over all of D and per lane. The p-value is 4 times the smallest of the
    /// four. Uses -b; the halves (or blocks, with --pairing consecutive) must be whole lanes.
    #[command(name = "pair-difference")]
    #[serde(rename = "pair-difference")]
    PairDifference {
        /// Which outputs form a pair.
        #[arg(long, value_enum, default_value_t = Pairing::Halves)]
        pairing: Pairing,

        /// Width of a lane of the difference, in bits: 8, 16, 32 or 64. Use the word size of the
        /// tested function.
        #[arg(long, default_value_t = 32, value_parser = parse_lane)]
        lane: usize,
    },

    /// Compute the linear complexity of every bit position of the block (Berlekamp-Massey).
    ///
    /// Lane xi is bit i of block 0, block 1, block 2, ... For random data its linear complexity
    /// is about half its length. A generator that is linear over GF(2) gives every lane at most
    /// the degree of its recurrence, which the test detects once --length exceeds about twice
    /// that degree. The p-value is that of the most extreme lane, times the number of lanes.
    /// Uses -b; the time grows with -b and with the square of --length.
    #[command(name = "linear-complexity")]
    #[serde(rename = "linear-complexity")]
    LinearComplexity {
        /// Bits of each lane to use (one per block), at most the number of blocks.
        #[arg(long, default_value_t = 100_000, value_parser = parse_length)]
        length: usize,
    },

    /// Count repeated values among all values of --width bits (a birthday test).
    ///
    /// Too few repeats show values drawn without replacement, such as a block cipher with a small
    /// block in counter mode; too many show values that are not uniform. Two-sided. Ignores -b.
    #[command(name = "collision")]
    #[serde(rename = "collision")]
    Collision {
        /// Size of a value in bits: 8, 16, ..., 64. There must be fewer values in the input than
        /// 2^width; about 2^(width/2) values or more give the test its power.
        #[arg(long, default_value_t = 32, value_parser = parse_width)]
        width: usize,
    },
}

fn parse_lane(s: &str) -> Result<usize, String> {
    let lane: usize = s.parse().map_err(|e| format!("{e}"))?;
    if !pair_difference::LANE_WIDTHS.contains(&lane) {
        return Err(format!(
            "the lane width must be one of {:?}",
            pair_difference::LANE_WIDTHS
        ));
    }
    Ok(lane)
}

fn parse_length(s: &str) -> Result<usize, String> {
    let length: usize = s.parse().map_err(|e| format!("{e}"))?;
    if length < linear_complexity::MIN_LENGTH {
        return Err(format!(
            "the length must be at least {}",
            linear_complexity::MIN_LENGTH
        ));
    }
    Ok(length)
}

fn parse_width(s: &str) -> Result<usize, String> {
    let width: usize = s.parse().map_err(|e| format!("{e}"))?;
    if !collision::valid_width(width) {
        return Err("the width must be a multiple of 8 from 8 to 64".to_string());
    }
    Ok(width)
}

/// One statistic of a test.
pub(crate) struct Statistic {
    pub(crate) name: &'static str,
    pub(crate) description: String,
    pub(crate) p_value: f64,
}

/// What a test found.
pub(crate) struct Outcome {
    pub(crate) title: &'static str,
    /// What the test looked at, one line each.
    pub(crate) setup: Vec<String>,
    pub(crate) statistics: Vec<Statistic>,
    /// How `p_value` is formed from the statistics.
    pub(crate) combination: &'static str,
    pub(crate) p_value: f64,
    /// Test-specific details for the JSON output.
    pub(crate) json: serde_json::Value,
}

/// Runs `test` on `data`, read as `block`-bit blocks where the test uses blocks.
pub(crate) fn run_test(data: &[u8], block: usize, test: &ComplementaryTest) -> Res<Outcome> {
    match test {
        ComplementaryTest::PairDifference { pairing, lane } => {
            pair_difference::pair_difference(data, block, *pairing, *lane)
        }
        ComplementaryTest::LinearComplexity { length } => {
            linear_complexity::linear_complexity_test(data, block, *length)
        }
        ComplementaryTest::Collision { width } => collision::collision_test(data, *width),
    }
}

/// Runs the complementary test `test` on the input of `args` and reports the outcome. Returns
/// whether the randomness hypothesis was rejected.
pub(crate) fn complementary(args: &Args, test: &ComplementaryTest) -> Res<bool> {
    if args.split != Split::Default {
        statusln!("--split is ignored by the complementary tests.");
    }
    let data = load_data(&args.data_source)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build()?;
    let start = Instant::now();
    // Errors come back from the pool as text: `Box<dyn Error>` cannot cross threads.
    let outcome = pool.install(|| run_test(&data, args.block, test).map_err(|e| e.to_string()))?;
    statusln!("{} finished in {:?}", outcome.title, start.elapsed());

    print_outcome(&outcome, args.alpha);
    if let Some(path) = &args.json {
        let output = json!({
            "args": args,
            "test": outcome.title,
            "result": if outcome.p_value >= args.alpha {"random"} else {"non-random"},
            "p-value": outcome.p_value,
            "statistics": outcome.statistics.iter().map(|s| json!({
                "name": s.name,
                "description": s.description,
                "p-value": s.p_value,
            })).collect::<Vec<_>>(),
            "details": outcome.json,
        });
        let mut file = File::create(path).map_err(|e| format!("failed to create '{path}': {e}"))?;
        file.write_all(serde_json::to_string_pretty(&output)?.as_bytes())
            .map_err(|e| format!("failed to write '{path}': {e}"))?;
    }
    Ok(outcome.p_value < args.alpha)
}

fn print_outcome(outcome: &Outcome, alpha: f64) {
    statusln!("{}", "-".repeat(80));
    statusln!("RESULTS ({}):\n", outcome.title);
    for line in &outcome.setup {
        statusln!("{line}");
    }
    statusln!();
    let width = outcome
        .statistics
        .iter()
        .map(|s| s.name.len())
        .max()
        .unwrap_or(0);
    for s in &outcome.statistics {
        statusln!(
            "{:<width$}  p = {:<8.1e} {}",
            s.name,
            s.p_value,
            s.description
        );
    }
    statusln!();
    statusln!("P-value: {:.0e} ({})", outcome.p_value, outcome.combination);
    if outcome.p_value >= alpha {
        statusln!(
            "As the p-value >= alpha {alpha:.0e}, the randomness hypothesis cannot be rejected."
        );
        statusln!(
            "= The {} found no statistically significant non-randomness.",
            outcome.title.to_lowercase()
        );
    } else {
        statusln!("As the p-value < alpha {alpha:.0e}, the randomness hypothesis is REJECTED.");
        statusln!("= Data is not random.");
    }
}
