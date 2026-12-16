//! Autotest, which runs when no command is given: a histogram search for each of several block
//! sizes, then the complementary tests, with alpha divided between all of them.

use crate::bottomup::{bottomup, Histogram};
use crate::common::{load_data, statusln, warn_if_underpowered, AutotestArgs, Res};
use crate::complementary::{
    outcome_json, print_outcome, run_test, ComplementaryTest, Outcome, Pairing, DEFAULT_LENGTH,
    DEFAULT_WIDTH,
};
use crate::results::{
    command_json, describe_count, evaluate_histogram, histogram_json, print_histogram,
    print_verdict, write_json, Evaluation,
};
use crate::split::{ln_correction, split_blocks, Split, DEFAULT_NO_SPLIT_MAX_K};
use serde_json::{json, Value};
use std::time::Instant;

const GB: usize = 1000000000;
const MB: usize = 1000000;

/// The error for -k, which only `cooltest search` takes.
const K_IS_CHOSEN: &str = "autotest chooses k for each block size itself; to search with one k, \
                           use `cooltest search -b <BLOCK> -k <K> <FILE>`";

/// Block sizes to sweep, paired with the histogram width to use for each.
///
/// `-b` acts as a floor rather than an exact choice: the ladder always reaches 512, and extends
/// past it when the user asked for a larger block.
fn configurations(block_size: usize, data_size: usize) -> Vec<(usize, usize)> {
    // A byte-value histogram. k = 8 over an 8-bit block already covers every bit of the block.
    let mut configs = vec![(8, 8)];

    let top = block_size.max(512);
    let mut bs = block_size.max(8);
    loop {
        let k = if data_size <= 10 * MB && bs < 128 {
            4
        } else if data_size < 2 * GB && bs < 256 {
            3
        } else {
            2
        };
        // Skip a block size already covered. A duplicate would consume a share of the Bonferroni
        // budget for a test that is no stronger than one already planned.
        if !configs.iter().any(|(b, _)| *b == bs) {
            configs.push((bs, k));
        }
        match bs.checked_mul(2) {
            Some(next) if next <= top => bs = next,
            _ => break,
        }
    }
    configs
}

/// The complementary tests autotest runs after the histogram searches, each with the block size
/// it reads the data in:
///
/// - the pair-difference test on the two halves of every block size of `configs` whose halves
///   are whole lanes, as SAC data have a block of twice the output size;
/// - the collision test on 32-bit values;
/// - the linear-complexity test with block size `block`.
fn complementary_plan(block: usize, configs: &[(usize, usize)]) -> Vec<(ComplementaryTest, usize)> {
    let mut plan = Vec::new();
    for &(block_size, _) in configs {
        let half = block_size / 2;
        if let Some(lane) = [32, 16, 8]
            .into_iter()
            .find(|&lane| half % lane == 0 && half > 0)
        {
            let test = ComplementaryTest::PairDifference {
                pairing: Pairing::Halves,
                lane,
            };
            plan.push((test, block_size));
        }
    }
    let width = DEFAULT_WIDTH;
    plan.push((ComplementaryTest::Collision { width }, block));
    let length = DEFAULT_LENGTH;
    plan.push((ComplementaryTest::LinearComplexity { length }, block));
    plan
}

/// Name of a complementary test of autotest, as the summary shows it.
fn complementary_name(test: ComplementaryTest, block: usize) -> String {
    match test {
        ComplementaryTest::PairDifference { lane, .. } => {
            format!("Pair-difference test, block size {block}, {lane}-bit lanes")
        }
        ComplementaryTest::LinearComplexity { .. } => {
            format!("Linear-complexity test, block size {block}")
        }
        ComplementaryTest::Collision { width } => format!("Collision test, {width}-bit values"),
    }
}

/// The collision test needs fewer values than 2^width, so on a very large input it reads only
/// the first 2^width - 1 of them.
fn collision_input(raw: &[u8], width: usize) -> &[u8] {
    let max_values = (1u128 << width) - 1;
    let max_bytes = (max_values * (width / 8) as u128).min(raw.len() as u128);
    &raw[..max_bytes as usize]
}

/// One test of autotest and what came of it.
struct Row {
    name: String,
    /// The test's p-value, or why it was not run.
    result: Result<f64, String>,
    /// What is needed to show the test in detail, when it ran.
    detail: Option<Detail>,
    json: Value,
}

enum Detail {
    Histogram { hist: Histogram, eval: Evaluation },
    Complementary(Outcome),
}

impl Row {
    fn not_run(name: String, why: String, json: Value) -> Row {
        Row {
            name,
            result: Err(why),
            detail: None,
            json,
        }
    }

    fn p_value(&self) -> Option<f64> {
        self.result.as_ref().ok().copied()
    }
}

/// Index of the row with the smallest p-value among `rows` that pass `filter`; the first on a
/// tie.
fn smallest(rows: &[Row], filter: impl Fn(&Row) -> bool) -> Option<usize> {
    (0..rows.len())
        .filter(|&i| rows[i].p_value().is_some() && filter(&rows[i]))
        .min_by(|&a, &b| {
            rows[a]
                .p_value()
                .unwrap()
                .total_cmp(&rows[b].p_value().unwrap())
        })
}

/// Runs autotest on the input file of `args`. Returns whether the randomness hypothesis was
/// rejected.
pub(crate) fn autotest(args: &AutotestArgs) -> Res<bool> {
    if args.k.is_some() {
        return Err(K_IS_CHOSEN.into());
    }
    let raw = load_data(args.common.file())?;
    let (rejected, _) = run_autotest(args, &raw)?;
    Ok(rejected)
}

/// Runs autotest on `raw`. Returns whether the randomness hypothesis was rejected, and every
/// test planned.
fn run_autotest(args: &AutotestArgs, raw: &[u8]) -> Res<(bool, Vec<Row>)> {
    let common = &args.common;
    let start = Instant::now();

    let configs = configurations(args.block, raw.len());
    let plan = if args.no_complementary {
        Vec::new()
    } else {
        complementary_plan(args.block, &configs)
    };
    let num_tests = configs.len() + plan.len();
    // Bonferroni over every test planned, not just those actually run. Stopping early on the
    // first rejection only makes the correction more conservative, never less.
    let corrected_alpha = common.alpha / (num_tests as f64);

    if args.split.split == Split::Default {
        statusln!(
            "--split default uses none for k <= {DEFAULT_NO_SPLIT_MAX_K} and golden for larger k."
        );
    }
    statusln!(
        "Running {} histogram searches and {} complementary tests, significance level adjusted \
         from {:.0e} to {:.0e}",
        configs.len(),
        plan.len(),
        common.alpha,
        corrected_alpha
    );

    let mut rows: Vec<Row> = Vec::new();
    let mut stopped = false;

    for &(block_size, k) in &configs {
        let name = format!("Histogram search, block size {block_size}, k = {k}");
        let mut entry = json!({"test": "histogram", "block": block_size, "k": k});
        if stopped {
            rows.push(Row::not_run(name, "not run".into(), entry));
            continue;
        }
        let split = args.split.split.resolve(k);
        let ln_corr = ln_correction(split, block_size, k);
        if split == Split::None {
            statusln!(
                "\nTesting block size {block_size}; k = {k} (no split, p-value corrected for {} \
                 functions) ...",
                describe_count(ln_corr)
            );
        } else {
            statusln!(
                "\nTesting block size {block_size}; k = {k} ({} split) ...",
                split.name()
            );
        }

        let halves = match split_blocks(raw, block_size, split, args.split.seed) {
            Ok(halves) => halves,
            Err(e) => {
                statusln!("Skipping block size {block_size}: {e}");
                rows.push(Row::not_run(name, format!("skipped: {e}"), entry));
                continue;
            }
        };
        warn_if_underpowered(halves.test().len(), corrected_alpha, k, ln_corr);

        let hist = bottomup(halves.search(), k, common.threads)?;
        let eval = evaluate_histogram(&hist, halves.test(), ln_corr);
        let p_value = eval.p_value;
        let fields = histogram_json(&hist, &eval, halves.test().len(), Some(split));
        extend(&mut entry, fields);
        rows.push(Row {
            name,
            result: Ok(p_value),
            detail: Some(Detail::Histogram { hist, eval }),
            json: entry,
        });
        stopped = report_p_value(p_value, corrected_alpha);
    }

    for &(test, block) in &plan {
        let name = complementary_name(test, block);
        let mut entry = json!(test);
        if !matches!(test, ComplementaryTest::Collision { .. }) {
            entry["block"] = json!(block);
        }
        if stopped {
            rows.push(Row::not_run(name, "not run".into(), entry));
            continue;
        }
        statusln!("\nRunning the {} ...", lowercase_first(&name));
        let data = match test {
            ComplementaryTest::Collision { width } => collision_input(raw, width),
            _ => raw,
        };
        let outcome = match run_test(data, block, test, common.threads) {
            Ok(outcome) => outcome,
            Err(e) => {
                statusln!("Skipping the {}: {e}", lowercase_first(&name));
                rows.push(Row::not_run(name, format!("skipped: {e}"), entry));
                continue;
            }
        };
        let p_value = outcome.p_value;
        extend(&mut entry, outcome_json(&outcome));
        rows.push(Row {
            name,
            result: Ok(p_value),
            detail: Some(Detail::Complementary(outcome)),
            json: entry,
        });
        stopped = report_p_value(p_value, corrected_alpha);
    }

    let tested = rows.iter().filter(|row| row.result.is_ok()).count();
    statusln!("\nFinished in {:?} ({tested} tests run)", start.elapsed());

    let best = smallest(&rows, |_| true).ok_or_else(|| {
        format!(
            "no test could be run: {} bytes is too small for every block size tried (smallest \
             needs {} bytes)",
            raw.len(),
            2 * configs.iter().map(|(b, _)| b / 8).min().unwrap_or(1)
        )
    })?;
    let p_value = rows[best].p_value().unwrap();
    let rejected = p_value < corrected_alpha;

    statusln!("{}", "-".repeat(80));
    statusln!("RESULTS:\n");
    statusln!("Smallest p-value: {}\n", rows[best].name);
    match &rows[best].detail {
        Some(Detail::Histogram { hist, eval }) => print_histogram(eval, hist),
        Some(Detail::Complementary(outcome)) => print_outcome(outcome),
        None => {}
    }
    statusln!(
        "\nAll tests (alpha {:.0e} divided by {num_tests} tests):",
        common.alpha
    );
    let width = rows.iter().map(|row| row.name.len()).max().unwrap_or(0);
    for row in &rows {
        match &row.result {
            Ok(p) => statusln!("  {:<width$}  p = {p:.0e}", row.name),
            Err(why) => statusln!("  {:<width$}  {why}", row.name),
        }
    }
    statusln!();
    print_verdict(p_value, corrected_alpha);

    let mut output = json!({
        "p-value": p_value,
        "alpha": common.alpha,
        "corrected-alpha": corrected_alpha,
        "tests": rows.iter().map(|row| &row.json).collect::<Vec<_>>(),
    });
    // The distinguisher of the best histogram search, for `cooltest evaluate-distinguisher`.
    if let Some(i) = smallest(&rows, |row| row.json["test"] == "histogram") {
        output["dis"] = rows[i].json["dis"].clone();
    }
    write_json(common, &command_json("autotest", args, rejected, output))?;
    Ok((rejected, rows))
}

/// Adds the fields of the JSON object `fields` to the JSON object `entry`.
fn extend(entry: &mut Value, fields: Value) {
    if let (Some(entry), Value::Object(fields)) = (entry.as_object_mut(), fields) {
        entry.extend(fields);
    }
}

fn lowercase_first(name: &str) -> String {
    let mut chars = name.chars();
    match chars.next() {
        Some(first) => first.to_lowercase().chain(chars).collect(),
        None => String::new(),
    }
}

/// Reports a test's p-value against the corrected alpha; returns whether autotest stops.
fn report_p_value(p_value: f64, corrected_alpha: f64) -> bool {
    if p_value < corrected_alpha {
        statusln!("Early stopping: p-value {p_value:.0e} < corrected alpha {corrected_alpha:.0e}");
        true
    } else {
        statusln!(
            "p-value: {p_value:.0e} >= corrected alpha {corrected_alpha:.0e} (not significant)"
        );
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block_sizes(configs: &[(usize, usize)]) -> Vec<usize> {
        configs.iter().map(|(b, _)| *b).collect()
    }

    #[test]
    fn test_default_configurations_unchanged() {
        // The default block size must keep producing exactly the ladder it always has, so that
        // autotest verdicts stay comparable with previously published runs.
        assert_eq!(
            configurations(128, 100 * MB),
            vec![(8, 8), (128, 3), (256, 2), (512, 2)]
        );
    }

    #[test]
    fn test_large_block_size_still_sweeps() {
        // Previously the `while bs <= 512` loop never ran for -b > 512, silently reducing autotest
        // to the single block-size-8 configuration.
        assert_eq!(block_sizes(&configurations(1024, 100 * MB)), vec![8, 1024]);
        assert_eq!(block_sizes(&configurations(4096, 100 * MB)), vec![8, 4096]);
    }

    #[test]
    fn test_block_size_eight_is_not_duplicated() {
        let configs = configurations(8, MB);
        assert_eq!(configs[0], (8, 8));
        assert_eq!(
            configs.iter().filter(|(b, _)| *b == 8).count(),
            1,
            "a duplicated block size wastes part of the Bonferroni budget"
        );
        assert_eq!(block_sizes(&configs), vec![8, 16, 32, 64, 128, 256, 512]);
    }

    #[test]
    fn test_k_shrinks_with_block_size_and_data_size() {
        // Small input: wider histograms are affordable for small blocks.
        let small = configurations(16, MB);
        assert_eq!(small.iter().find(|(b, _)| *b == 16).unwrap().1, 4);
        // Large input: k drops to keep the search tractable.
        let large = configurations(16, 3 * GB);
        assert_eq!(large.iter().find(|(b, _)| *b == 16).unwrap().1, 2);
    }

    #[test]
    fn test_complementary_plan() {
        let plan = |block| {
            complementary_plan(block, &configurations(block, 100 * MB))
                .into_iter()
                .map(|(test, block)| match test {
                    ComplementaryTest::PairDifference { lane, .. } => format!("pd {block} {lane}"),
                    ComplementaryTest::Collision { width } => format!("collision {width}"),
                    ComplementaryTest::LinearComplexity { .. } => format!("lc {block}"),
                })
                .collect::<Vec<_>>()
        };
        // Pair-difference on the halves of every block size but 8, whose halves are 4 bits.
        assert_eq!(
            plan(128),
            [
                "pd 128 32",
                "pd 256 32",
                "pd 512 32",
                "collision 32",
                "lc 128"
            ]
        );
        // The widest lane that divides the half block; none for 12-bit halves.
        assert_eq!(
            plan(24),
            [
                "pd 48 8",
                "pd 96 16",
                "pd 192 32",
                "pd 384 32",
                "collision 32",
                "lc 24"
            ]
        );
    }

    #[test]
    fn test_collision_input() {
        let raw = [0u8; 1000];
        assert_eq!(collision_input(&raw, 32).len(), 1000);
        assert_eq!(collision_input(&raw, 8).len(), 255);
        assert_eq!(collision_input(&raw, 16).len(), 1000);
    }

    fn autotest_args(extra: &[&str]) -> AutotestArgs {
        let args = ["cooltest", "unused.bin", "-q"]
            .into_iter()
            .chain(extra.iter().copied());
        <crate::common::Cli as clap::Parser>::try_parse_from(args)
            .unwrap()
            .autotest
    }

    #[test]
    fn test_autotest_random_data_passes() {
        let raw = crate::tests::random_bytes(1 << 18, 21);
        let (rejected, rows) = run_autotest(&autotest_args(&[]), &raw).unwrap();
        assert!(!rejected);
        // 4 histogram searches, pair-difference at 128, 256 and 512, collision, linear complexity.
        assert_eq!(rows.len(), 9);
        assert!(rows.iter().all(|row| row.result.is_ok()));

        let (rejected, rows) = run_autotest(&autotest_args(&["--no-complementary"]), &raw).unwrap();
        assert!(!rejected);
        assert_eq!(rows.len(), 4);
    }

    #[test]
    fn test_autotest_finds_a_linear_generator() {
        // xorshift64: every output bit is a linear function of the previous 64-bit state.
        let mut x: u64 = 88172645463325252;
        let mut raw = Vec::new();
        while raw.len() < 1 << 18 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            raw.extend_from_slice(&x.to_le_bytes());
        }
        let (rejected, _) = run_autotest(&autotest_args(&[]), &raw).unwrap();
        assert!(rejected);
    }

    #[test]
    fn test_autotest_stops_at_the_first_rejection() {
        let raw: Vec<u8> = (0..1u128 << 14).flat_map(|i| i.to_be_bytes()).collect();
        let (rejected, rows) = run_autotest(&autotest_args(&[]), &raw).unwrap();
        assert!(rejected);
        assert!(rows[0].result.is_ok());
        assert!(rows[1..].iter().all(|row| row.result.is_err()));
        assert_eq!(rows.len(), 9);
    }

    #[test]
    fn test_every_block_size_is_byte_aligned() {
        for start in [8, 16, 24, 128, 1024] {
            for (bs, k) in configurations(start, 100 * MB) {
                assert_eq!(bs % 8, 0, "block size {bs} is not a whole number of bytes");
                assert!(
                    (1..=bs).contains(&k),
                    "k = {k} is invalid for block size {bs}"
                );
            }
        }
    }
}
