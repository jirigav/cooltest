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

use crate::common::{
    detailln, is_detailed, load_data, new_spinner, parse_block_size, statusln, Common, Res,
};
use crate::results::{command_json, fmt_duration, fmt_size, p_is, print_verdict, write_json};
use clap::Subcommand;
pub(crate) use pair_difference::Pairing;
use serde::Serialize;
use serde_json::{json, Value};
use std::time::Instant;

/// A complementary test and its settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(tag = "test")]
pub(crate) enum ComplementaryTest {
    #[serde(rename = "pair-difference")]
    PairDifference { pairing: Pairing, lane: usize },
    #[serde(rename = "linear-complexity")]
    LinearComplexity { length: usize },
    #[serde(rename = "collision")]
    Collision { width: usize },
}

impl ComplementaryTest {
    pub(crate) fn title(self) -> &'static str {
        match self {
            ComplementaryTest::PairDifference { .. } => "Pair-difference test",
            ComplementaryTest::LinearComplexity { .. } => "Linear-complexity test",
            ComplementaryTest::Collision { .. } => "Collision test",
        }
    }
}

/// Default number of bits of each lane in the linear-complexity test.
pub(crate) const DEFAULT_LENGTH: usize = 100_000;
/// Default size of a value in the collision test, in bits.
pub(crate) const DEFAULT_WIDTH: usize = 32;

/// `cooltest complementary <TEST>`: the complementary tests and their options.
#[derive(Subcommand, Debug, Clone)]
#[command(subcommand_value_name = "TEST", subcommand_help_heading = "Tests")]
pub(crate) enum ComplementaryCommand {
    /// Compare pairs of related outputs bit by bit: the two halves of each block of SAC data, or
    /// consecutive blocks.
    ///
    /// For every pair (y1, y2) it takes D = y1 XOR y2 and tests whether its bits are fair coins,
    /// over all of D and per lane (word) of D, and whether lanes of D with at most 2 set bits
    /// are too frequent, over all of D and per lane. The p-value is 4 times the smallest of the
    /// four.
    #[command(name = "pair-difference")]
    PairDifference {
        /// Block size in bits: twice the output size with --pairing halves (SAC data), the
        /// output size with --pairing consecutive. The outputs must be whole lanes.
        #[arg(short, long, default_value_t = 128, value_parser = parse_block_size)]
        block: usize,

        /// Which outputs form a pair.
        #[arg(long, value_enum, default_value_t = Pairing::Halves)]
        pairing: Pairing,

        /// Width of a lane of the difference, in bits: 8, 16, 32 or 64. Use the word size of the
        /// tested function.
        #[arg(long, default_value_t = 32, value_parser = parse_lane)]
        lane: usize,

        #[command(flatten)]
        common: Common,
    },

    /// Compute the linear complexity of every bit position of the block (Berlekamp-Massey).
    ///
    /// Lane xi is bit i of block 0, block 1, block 2, ... For random data its linear complexity
    /// is about half its length. A generator that is linear over GF(2) gives every lane at most
    /// the degree of its recurrence, which the test detects once --length exceeds about twice
    /// that degree. The p-value is that of the most extreme lane, times the number of lanes.
    /// The time grows with -b and with the square of --length.
    #[command(name = "linear-complexity")]
    LinearComplexity {
        /// Block size in bits: one lane per bit of the block.
        #[arg(short, long, default_value_t = 128, value_parser = parse_block_size)]
        block: usize,

        /// Bits of each lane to use (one per block), at most the number of blocks.
        #[arg(long, default_value_t = DEFAULT_LENGTH, value_parser = parse_length)]
        length: usize,

        #[command(flatten)]
        common: Common,
    },

    /// Count repeated values among all values of --width bits (a birthday test).
    ///
    /// Too few repeats show values drawn without replacement, such as a block cipher with a small
    /// block in counter mode; too many show values that are not uniform. Two-sided.
    #[command(name = "collision")]
    Collision {
        /// Size of a value in bits: 8, 16, ..., 64. There must be fewer values in the input than
        /// 2^width; about 2^(width/2) values or more give the test its power.
        #[arg(long, default_value_t = DEFAULT_WIDTH, value_parser = parse_width)]
        width: usize,

        #[command(flatten)]
        common: Common,
    },
}

impl ComplementaryCommand {
    pub(crate) fn common(&self) -> &Common {
        match self {
            ComplementaryCommand::PairDifference { common, .. }
            | ComplementaryCommand::LinearComplexity { common, .. }
            | ComplementaryCommand::Collision { common, .. } => common,
        }
    }

    /// The test, and the block size it reads the data in (`None` for the collision test).
    fn test(&self) -> (ComplementaryTest, Option<usize>) {
        match *self {
            ComplementaryCommand::PairDifference {
                block,
                pairing,
                lane,
                ..
            } => (
                ComplementaryTest::PairDifference { pairing, lane },
                Some(block),
            ),
            ComplementaryCommand::LinearComplexity { block, length, .. } => {
                (ComplementaryTest::LinearComplexity { length }, Some(block))
            }
            ComplementaryCommand::Collision { width, .. } => {
                (ComplementaryTest::Collision { width }, None)
            }
        }
    }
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

/// Runs `test` on `data` on `threads` threads, reading the data as `block`-bit blocks where the
/// test uses blocks.
pub(crate) fn run_test(
    data: &[u8],
    block: usize,
    test: ComplementaryTest,
    threads: usize,
) -> Res<Outcome> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    // Errors come back from the pool as text: `Box<dyn Error>` cannot cross threads.
    let outcome = pool.install(|| {
        match test {
            ComplementaryTest::PairDifference { pairing, lane } => {
                pair_difference::pair_difference(data, block, pairing, lane)
            }
            ComplementaryTest::LinearComplexity { length } => {
                linear_complexity::linear_complexity_test(data, block, length)
            }
            ComplementaryTest::Collision { width } => collision::collision_test(data, width),
        }
        .map_err(|e| e.to_string())
    })?;
    Ok(outcome)
}

/// The JSON fields that describe an outcome.
pub(crate) fn outcome_json(outcome: &Outcome) -> Value {
    json!({
        "p-value": outcome.p_value,
        "statistics": outcome.statistics.iter().map(|s| json!({
            "name": s.name,
            "description": s.description,
            "p-value": s.p_value,
        })).collect::<Vec<_>>(),
        "details": outcome.json,
    })
}

/// Runs `cooltest complementary <TEST>` and reports the outcome. Returns whether the randomness
/// hypothesis was rejected.
pub(crate) fn complementary(command: &ComplementaryCommand) -> Res<bool> {
    let common = command.common();
    let (test, block) = command.test();
    let data = load_data(common.file())?;
    let start = Instant::now();
    let spinner = new_spinner(test.title());
    let outcome = run_test(&data, block.unwrap_or(8), test, common.threads);
    spinner.finish_and_clear();
    let outcome = outcome?;

    let rejected = outcome.p_value < common.alpha;
    statusln!(
        "{} of {} ({}):",
        outcome.title,
        common.file(),
        fmt_size(data.len())
    );
    for line in outcome_lines(&outcome, is_detailed()) {
        statusln!("{}", format!("  {line}").trim_end());
    }
    detailln!("  The test took {}.", fmt_duration(start.elapsed()));
    statusln!();
    print_verdict(outcome.p_value, common.alpha, false);

    let mut args = json!(common);
    if let Some(block) = block {
        args["block"] = json!(block);
    }
    if let (Some(args), Value::Object(settings)) = (args.as_object_mut(), json!(test)) {
        args.extend(settings.into_iter().filter(|(key, _)| key != "test"));
    }
    let mut fields = outcome_json(&outcome);
    fields["test"] = json!(outcome.title);
    write_json(
        common,
        &command_json("complementary", &args, rejected, fields),
    )?;
    Ok(rejected)
}

/// What the test looked at, a blank line, its statistics and, when it has several or
/// `combination` is set, how they form its p-value.
pub(crate) fn outcome_lines(outcome: &Outcome, combination: bool) -> Vec<String> {
    let mut lines = outcome.setup.clone();
    lines.push(String::new());
    let name_width = outcome
        .statistics
        .iter()
        .map(|s| s.name.len())
        .max()
        .unwrap_or(0);
    let p_values: Vec<String> = outcome.statistics.iter().map(|s| p_is(s.p_value)).collect();
    let p_width = p_values.iter().map(|p| p.len()).max().unwrap_or(0);
    for (s, p) in outcome.statistics.iter().zip(&p_values) {
        lines.push(format!(
            "{:<name_width$}  {p:<p_width$}  {}",
            s.name, s.description
        ));
    }
    if combination || outcome.statistics.len() > 1 {
        lines.push(format!(
            "The p-value is {}: {}.",
            outcome.combination,
            p_is(outcome.p_value)
        ));
    }
    lines
}
