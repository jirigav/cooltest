//! Autotest, which runs when no command is given: histogram searches for several block sizes,
//! then the complementary tests, with alpha divided between all of them. `--level` chooses how
//! many tests: each level runs the tests of the level before it first, then its own.

use crate::bottomup::{bottomup, Histogram};
use crate::common::{
    detailln, is_detailed, load_data, new_spinner, set_progress_label, statusln, underpowered,
    AutotestArgs, Res,
};
use crate::complementary::{
    outcome_json, outcome_lines, run_test, ComplementaryTest, Outcome, Pairing, DEFAULT_LENGTH,
    DEFAULT_WIDTH,
};
use crate::results::{
    command_json, describe_split, evaluate_histogram, fmt_duration, fmt_number, fmt_size,
    histogram_json, p_is, print_histogram, print_verdict, selected_counts, write_json, Evaluation,
};
use crate::split::{ln_correction, split_blocks, Split, DEFAULT_NO_SPLIT_MAX_K};
use clap::ValueEnum;
use serde::Serialize;
use serde_json::{json, Value};
use std::time::{Duration, Instant};

const GB: usize = 1000000000;
const MB: usize = 1000000;

/// The error for -k, which only `cooltest search` takes.
const K_IS_CHOSEN: &str = "autotest chooses k for each block size itself; to search with one k, \
                           use `cooltest search -b <BLOCK> -k <K> <FILE>`";

/// How many tests autotest runs. Each level runs every test of the level before it first, then
/// tests of its own; alpha is divided between all tests of the level.
#[derive(ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub(crate) enum Level {
    /// 9 tests; about 2 minutes for 1 GB on one thread
    #[default]
    #[serde(rename = "quick")]
    Quick,
    /// 40 tests; about 2 hours for 1 GB with -t 4
    #[serde(rename = "medium")]
    Medium,
    /// 50 tests; about 4.5 hours for 1 GB with -t 8
    #[serde(rename = "long")]
    Long,
}

impl Level {
    const ALL: [Level; 3] = [Level::Quick, Level::Medium, Level::Long];

    fn name(self) -> &'static str {
        match self {
            Level::Quick => "quick",
            Level::Medium => "medium",
            Level::Long => "long",
        }
    }
}

/// A test of autotest.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Test {
    /// A histogram search for a distinguisher of at most `k` bits of a `block`-bit block.
    Histogram { block: usize, k: usize },
    /// A complementary test that reads the data in `block`-bit blocks (the collision test reads
    /// values of its own width and ignores it).
    Complementary {
        test: ComplementaryTest,
        block: usize,
    },
}

/// Block sizes to sweep in quick, paired with the histogram width to use for each.
///
/// `-b` acts as a floor rather than an exact choice: the ladder always reaches 512, and extends
/// past it when the user asked for a larger block.
fn configurations(block_size: usize, data_size: usize) -> Vec<(usize, usize)> {
    // A byte-value histogram. k = 8 over an 8-bit block already covers every bit of the block.
    let mut configs = vec![(8, 8)];

    for bs in ladder(block_size, 512) {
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
    }
    configs
}

/// `block`, twice `block`, four times, ... up to `top`; only `block` when it is above `top`.
fn ladder(block: usize, top: usize) -> Vec<usize> {
    let top = block.max(top);
    let mut sizes = Vec::new();
    let mut bs = block.max(8);
    loop {
        sizes.push(bs);
        match bs.checked_mul(2) {
            Some(next) if next <= top => bs = next,
            _ => return sizes,
        }
    }
}

/// Block sizes that medium searches besides its ladder: 16, 32 and 64 bits, where the histograms
/// can be widest, and 320, 384 and 448 bits, the blocks of SAC data of 160-, 192- and 224-bit
/// functions such as SHA-1 and SHA-224.
const MEDIUM_BLOCKS: [usize; 6] = [16, 32, 64, 320, 384, 448];

/// Block sizes that long adds: 768 bits, the blocks of SAC data of 384-bit functions.
const LONG_BLOCKS: [usize; 1] = [768];

/// Block sizes of the histogram searches of `level` above quick, ascending.
fn block_sizes(level: Level, block: usize) -> Vec<usize> {
    let top = if level >= Level::Long { 1024 } else { 512 };
    let mut sizes = ladder(block, top);
    sizes.extend(MEDIUM_BLOCKS);
    if level >= Level::Long {
        sizes.extend(LONG_BLOCKS);
    }
    sizes.sort_unstable();
    sizes.dedup();
    // The byte histogram of quick already covers every function of an 8-bit block.
    sizes.retain(|&bs| bs > 8);
    sizes
}

/// Widest histogram that `level` searches in `block`-bit blocks. A search takes time in
/// proportion to C(block, k) / block, so the wider the block, the narrower the histogram. The
/// limits come from measured times for 1 GB: medium takes about 2 hours on 4 threads, 3/4
/// of it in the search of 256-bit blocks with k = 4, and long about 4.5 hours on 8 threads,
/// another 3 of them in 128-bit blocks with k = 5 and 320-bit blocks with k = 4.
fn widest_k(level: Level, block: usize) -> usize {
    let k = match level {
        Level::Quick => 3,
        Level::Medium => match block {
            0..=16 => 8,
            17..=32 => 5,
            33..=256 => 4,
            257..=2048 => 3,
            _ => 2,
        },
        Level::Long => match block {
            0..=16 => 8,
            17..=32 => 6,
            33..=128 => 5,
            129..=320 => 4,
            321..=2048 => 3,
            _ => 2,
        },
    };
    k.min(block)
}

/// Relative time of a search of `k`-bit histograms of `block`-bit blocks: the number of
/// `k`-subsets of the block per bit of the block, halved when only half the blocks are searched.
fn search_cost(block: usize, k: usize, split: Split) -> f64 {
    let subsets = (0..k).fold(1.0, |c, i| c * (block - i) as f64 / (i + 1) as f64);
    let searched = if split.resolve(k) == Split::None {
        1.0
    } else {
        0.5
    };
    subsets / block as f64 * searched
}

/// Lane width of the pair-difference test with `pairing` in `block`-bit blocks: the widest of
/// 32, 16 and 8 bits that divides each output, or `None` when no lane does.
fn pair_lane(pairing: Pairing, block: usize) -> Option<usize> {
    let output = match pairing {
        Pairing::Halves => block / 2,
        Pairing::Consecutive => block,
    };
    [32, 16, 8]
        .into_iter()
        .find(|&lane| output > 0 && output % lane == 0)
}

/// Every test of `level`, in the order autotest runs them, each with the level that adds it.
///
/// - Quick: the histogram searches of [`configurations`]; then the pair-difference test on the
///   halves of each of their block sizes, as SAC data have a block of twice the output size; the
///   collision test on 32-bit values; and the linear-complexity test with block size `block`.
/// - Medium: at each block size of [`block_sizes`], the histogram searches with k = 3 and with
///   the widest k of [`widest_k`]; the pair-difference test on the halves of the new block sizes
///   and on consecutive blocks of every block size; the collision test on 64-bit values; the
///   linear-complexity test on 10 times as many bits.
/// - Long: wider histograms and the block sizes 768 and 1024, with their pair-difference tests.
///
/// Above quick the complementary tests, which are fast, run before the searches, and the searches
/// run from the fastest to the slowest. `complementary: false` leaves out every complementary
/// test.
fn plan(
    level: Level,
    block: usize,
    data_size: usize,
    split: Split,
    complementary: bool,
) -> Vec<(Level, Test)> {
    let mut plan: Vec<(Level, Test)> = Vec::new();
    for stage in Level::ALL.into_iter().filter(|&stage| stage <= level) {
        let planned = |plan: &[(Level, Test)], test: &Test| plan.iter().any(|(_, t)| t == test);

        let mut searches = Vec::new();
        if stage == Level::Quick {
            searches.extend(
                configurations(block, data_size)
                    .into_iter()
                    .map(|(block, k)| Test::Histogram { block, k }),
            );
        } else {
            for bs in block_sizes(stage, block) {
                let widest = widest_k(stage, bs);
                for k in [3.min(widest), widest] {
                    let test = Test::Histogram { block: bs, k };
                    if !planned(&plan, &test) && !searches.contains(&test) {
                        searches.push(test);
                    }
                }
            }
            let cost = |test: &Test| match *test {
                Test::Histogram { block, k } => search_cost(block, k, split),
                Test::Complementary { .. } => 0.0,
            };
            searches.sort_by(|a, b| cost(a).total_cmp(&cost(b)));
        }

        let mut others = Vec::new();
        if complementary {
            let mut sizes: Vec<usize> = plan
                .iter()
                .map(|(_, test)| test)
                .chain(&searches)
                .filter_map(|test| match *test {
                    Test::Histogram { block, .. } => Some(block),
                    Test::Complementary { .. } => None,
                })
                .collect();
            sizes.sort_unstable();
            sizes.dedup();
            let pairings: &[Pairing] = if stage == Level::Quick {
                &[Pairing::Halves]
            } else {
                &[Pairing::Halves, Pairing::Consecutive]
            };
            let mut tests = Vec::new();
            for &pairing in pairings {
                for &bs in &sizes {
                    if let Some(lane) = pair_lane(pairing, bs) {
                        tests.push((ComplementaryTest::PairDifference { pairing, lane }, bs));
                    }
                }
            }
            let (width, length) = match stage {
                Level::Quick => (DEFAULT_WIDTH, DEFAULT_LENGTH),
                _ => (64, 10 * DEFAULT_LENGTH),
            };
            tests.push((ComplementaryTest::Collision { width }, block));
            tests.push((ComplementaryTest::LinearComplexity { length }, block));
            for (test, block) in tests {
                let test = Test::Complementary { test, block };
                if !planned(&plan, &test) && !others.contains(&test) {
                    others.push(test);
                }
            }
        }

        let tests = if stage == Level::Quick {
            [searches, others].concat()
        } else {
            [others, searches].concat()
        };
        plan.extend(tests.into_iter().map(|test| (stage, test)));
    }
    plan
}

/// Name of a test of autotest, as the summary shows it.
fn test_name(test: Test) -> String {
    match test {
        Test::Histogram { block, k } => format!("Histogram search, block size {block}, k = {k}"),
        Test::Complementary { test, block } => match test {
            ComplementaryTest::PairDifference {
                pairing: Pairing::Halves,
                lane,
            } => format!("Pair-difference test, block size {block}, {lane}-bit lanes"),
            ComplementaryTest::PairDifference {
                pairing: Pairing::Consecutive,
                lane,
            } => format!("Pair-difference test, consecutive {block}-bit blocks, {lane}-bit lanes"),
            ComplementaryTest::LinearComplexity { length } if length == DEFAULT_LENGTH => {
                format!("Linear-complexity test, block size {block}")
            }
            ComplementaryTest::LinearComplexity { length } => {
                format!("Linear-complexity test, block size {block}, {length}-bit lanes")
            }
            ComplementaryTest::Collision { width } => format!("Collision test, {width}-bit values"),
        },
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
    /// Warnings, printed under the test.
    notes: Vec<String>,
    /// How the test ran, printed under it with --detailed.
    details: Vec<String>,
    time: Duration,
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
            notes: Vec::new(),
            details: Vec::new(),
            time: Duration::ZERO,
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
    let (rejected, _) = run_autotest(args, &raw, &args_plan(args, raw.len()))?;
    Ok(rejected)
}

/// The plan of the level and options of `args`, for `data_size` bytes of data.
fn args_plan(args: &AutotestArgs, data_size: usize) -> Vec<(Level, Test)> {
    plan(
        args.level,
        args.block,
        data_size,
        args.split.split,
        !args.no_complementary,
    )
}

/// The JSON entry of `test` before it runs.
fn test_json(test: Test, level: Level) -> Value {
    let mut entry = match test {
        Test::Histogram { block, k } => json!({"test": "histogram", "block": block, "k": k}),
        Test::Complementary { test, block } => {
            let mut entry = json!(test);
            if !matches!(test, ComplementaryTest::Collision { .. }) {
                entry["block"] = json!(block);
            }
            entry
        }
    };
    entry["level"] = json!(level);
    entry
}

/// Runs the tests of `plan` on `raw`, printing each as it ends. Returns whether the randomness
/// hypothesis was rejected, and every test planned.
fn run_autotest(args: &AutotestArgs, raw: &[u8], plan: &[(Level, Test)]) -> Res<(bool, Vec<Row>)> {
    let common = &args.common;
    let start = Instant::now();

    let num_tests = plan.len();
    // Bonferroni over every test planned, not just those actually run. Stopping early on the
    // first rejection only makes the correction more conservative, never less.
    let corrected_alpha = common.alpha / (num_tests as f64);

    statusln!(
        "Autotest of {} ({}), level {}: {num_tests} tests at alpha {} / {num_tests} = {} each.",
        common.file(),
        fmt_size(raw.len()),
        args.level.name(),
        fmt_number(common.alpha),
        fmt_number(corrected_alpha)
    );
    if args.level != Level::Quick {
        // The help of the level: its number of tests and time.
        let help = args
            .level
            .to_possible_value()
            .and_then(|value| value.get_help().map(|help| help.to_string()))
            .unwrap_or_default();
        detailln!(
            "  Level {}: {help}. The tests of the levels before it run first.",
            args.level.name()
        );
    }
    if args.split.split == Split::Default {
        detailln!(
            "  --split default: no split for k up to {DEFAULT_NO_SPLIT_MAX_K}, golden above."
        );
    }

    let names: Vec<String> = plan.iter().map(|(_, test)| test_name(*test)).collect();
    let width = names.iter().map(|name| name.len()).max().unwrap_or(0);
    let mut rows: Vec<Row> = Vec::new();
    let mut stopped = false;
    let mut stage = None;
    for (&(level, test), name) in plan.iter().zip(names) {
        let entry = test_json(test, level);
        if stopped {
            rows.push(Row::not_run(name, "not run".into(), entry));
            continue;
        }
        if stage != Some(level) {
            statusln!();
            if args.level != Level::Quick {
                match level {
                    Level::Quick => statusln!("Tests of quick:"),
                    _ => statusln!("Added by {}:", level.name()),
                }
            }
            stage = Some(level);
        }
        let test_start = Instant::now();
        let mut row = match test {
            Test::Histogram { block, k } => {
                search_row(args, raw, block, k, corrected_alpha, name, entry)?
            }
            Test::Complementary { test, block } => {
                complementary_row(args, raw, test, block, name, entry)
            }
        };
        row.time = test_start.elapsed();
        print_row(&row, width, corrected_alpha);
        if !args.run_all && row.p_value().is_some_and(|p| p < corrected_alpha) {
            stopped = true;
        }
        rows.push(row);
    }

    let best = smallest(&rows, |_| true).ok_or_else(|| {
        let smallest_block = plan
            .iter()
            .filter_map(|(_, test)| match *test {
                Test::Histogram { block, .. } => Some(block),
                Test::Complementary { .. } => None,
            })
            .min()
            .unwrap_or(8);
        format!(
            "no test could be run: {} bytes is too small for every block size tried (smallest \
             needs {} bytes)",
            raw.len(),
            2 * smallest_block / 8
        )
    })?;
    let p_value = rows[best].p_value().unwrap();
    let rejected = p_value < corrected_alpha;

    let ran = rows.iter().filter(|row| row.result.is_ok()).count();
    let time = fmt_duration(start.elapsed());
    statusln!();
    if stopped {
        statusln!(
            "Stopped at the first rejection, after {ran} of {num_tests} tests, in {time}; \
             --run-all runs every test."
        );
    } else if ran == num_tests {
        statusln!("Ran all {num_tests} tests in {time}.");
    } else {
        statusln!(
            "Ran {ran} of {num_tests} tests in {time}; {} skipped.",
            num_tests - ran
        );
    }

    // The most significant test in detail when it rejects, and with --detailed also when not,
    // unless its details are already under its row.
    let row = &rows[best];
    match &row.detail {
        Some(Detail::Histogram { hist, eval }) if rejected || is_detailed() => {
            statusln!("\nMost significant: {}\n", row.name);
            print_histogram(eval, hist, is_detailed());
        }
        Some(Detail::Complementary(outcome)) if rejected && !is_detailed() => {
            statusln!("\nMost significant: {}", row.name);
            for line in outcome_lines(outcome, false) {
                statusln!("{}", format!("  {line}").trim_end());
            }
        }
        _ => {}
    }
    statusln!();
    print_verdict(p_value, corrected_alpha, !rejected);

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

/// Prints one test as it ends: its name and p-value, marked when it rejects the randomness
/// hypothesis, then its warnings, and with --detailed its time and how it ran.
fn print_row(row: &Row, width: usize, alpha: f64) {
    let result = match &row.result {
        Ok(p_value) => p_is(*p_value),
        Err(why) => why.clone(),
    };
    let mut line = format!("  {:<width$}  {result:<11}", row.name);
    if is_detailed() && row.result.is_ok() {
        line += &format!("  {:>9}", fmt_duration(row.time));
    }
    if row.p_value().is_some_and(|p| p < alpha) {
        line += "  NOT RANDOM";
    }
    statusln!("{}", line.trim_end());
    for note in &row.notes {
        statusln!("      {note}");
    }
    if is_detailed() {
        for line in &row.details {
            statusln!("      {line}");
        }
    }
}

/// Runs the histogram search of `k`-bit histograms of `block`-bit blocks.
fn search_row(
    args: &AutotestArgs,
    raw: &[u8],
    block: usize,
    k: usize,
    corrected_alpha: f64,
    name: String,
    mut entry: Value,
) -> Res<Row> {
    let split = args.split.split.resolve(k);
    let ln_corr = ln_correction(split, block, k);
    let halves = match split_blocks(raw, block, split, args.split.seed) {
        Ok(halves) => halves,
        Err(e) => return Ok(Row::not_run(name, format!("skipped: {e}"), entry)),
    };
    let notes = underpowered(halves.test().len(), corrected_alpha, k, ln_corr)
        .into_iter()
        .collect();

    set_progress_label(&name);
    let hist = bottomup(halves.search(), k, args.common.threads);
    set_progress_label("");
    let hist = hist?;
    let eval = evaluate_histogram(&hist, halves.test(), ln_corr);

    let mut details = vec![describe_split(&halves, split, args.split.seed, ln_corr)];
    if ln_corr > 0.0 {
        details[0] += &format!(" (uncorrected {})", p_is(eval.p_value_uncorrected));
    }
    let unused = raw.len() % (block / 8);
    if unused > 0 {
        details[0] += &format!("; the last {unused} bytes, less than a block, are not used");
    }
    let bits: Vec<String> = hist.bits.iter().map(|bit| format!("x{bit}")).collect();
    details.push(format!(
        "Distinguisher: {} of the {} values of bits {}, in {}",
        hist.best_division,
        eval.bins.len(),
        bits.join(" "),
        selected_counts(&eval, &hist)
    ));

    extend(
        &mut entry,
        histogram_json(&hist, &eval, halves.test().len(), Some(split)),
    );
    Ok(Row {
        name,
        result: Ok(eval.p_value),
        detail: Some(Detail::Histogram { hist, eval }),
        notes,
        details,
        time: Duration::ZERO,
        json: entry,
    })
}

/// Runs the complementary test `test`, reading the data in `block`-bit blocks.
fn complementary_row(
    args: &AutotestArgs,
    raw: &[u8],
    test: ComplementaryTest,
    block: usize,
    name: String,
    mut entry: Value,
) -> Row {
    let data = match test {
        ComplementaryTest::Collision { width } => collision_input(raw, width),
        _ => raw,
    };
    let spinner = new_spinner(&name);
    let outcome = run_test(data, block, test, args.common.threads);
    spinner.finish_and_clear();
    match outcome {
        Ok(outcome) => {
            extend(&mut entry, outcome_json(&outcome));
            let details = outcome_lines(&outcome, true)
                .into_iter()
                .filter(|line| !line.is_empty())
                .collect();
            Row {
                name,
                result: Ok(outcome.p_value),
                detail: Some(Detail::Complementary(outcome)),
                notes: Vec::new(),
                details,
                time: Duration::ZERO,
                json: entry,
            }
        }
        Err(e) => Row::not_run(name, format!("skipped: {e}"), entry),
    }
}

/// Adds the fields of the JSON object `fields` to the JSON object `entry`.
fn extend(entry: &mut Value, fields: Value) {
    if let (Some(entry), Value::Object(fields)) = (entry.as_object_mut(), fields) {
        entry.extend(fields);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sizes_of(configs: &[(usize, usize)]) -> Vec<usize> {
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
        assert_eq!(sizes_of(&configurations(1024, 100 * MB)), vec![8, 1024]);
        assert_eq!(sizes_of(&configurations(4096, 100 * MB)), vec![8, 4096]);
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
        assert_eq!(sizes_of(&configs), vec![8, 16, 32, 64, 128, 256, 512]);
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

    /// The plan of `level` as short names, in order: "h 128 3" for a histogram search, "pd 128 32"
    /// and "pdc 128 32" for the pair-difference test on halves and on consecutive blocks,
    /// "collision 32" and "lc 128 100000".
    fn plan_names(level: Level, block: usize) -> Vec<String> {
        plan(level, block, 100 * MB, Split::Default, true)
            .into_iter()
            .map(|(_, test)| match test {
                Test::Histogram { block, k } => format!("h {block} {k}"),
                Test::Complementary { test, block } => match test {
                    ComplementaryTest::PairDifference { pairing, lane } => match pairing {
                        Pairing::Halves => format!("pd {block} {lane}"),
                        Pairing::Consecutive => format!("pdc {block} {lane}"),
                    },
                    ComplementaryTest::Collision { width } => format!("collision {width}"),
                    ComplementaryTest::LinearComplexity { length } => {
                        format!("lc {block} {length}")
                    }
                },
            })
            .collect()
    }

    #[test]
    fn test_quick_plan() {
        // Pair-difference on the halves of every block size but 8, whose halves are 4 bits.
        assert_eq!(
            plan_names(Level::Quick, 128),
            [
                "h 8 8",
                "h 128 3",
                "h 256 2",
                "h 512 2",
                "pd 128 32",
                "pd 256 32",
                "pd 512 32",
                "collision 32",
                "lc 128 100000"
            ]
        );
        // The widest lane that divides the half block; none for 12-bit halves.
        assert_eq!(
            plan_names(Level::Quick, 24),
            [
                "h 8 8",
                "h 24 3",
                "h 48 3",
                "h 96 3",
                "h 192 3",
                "h 384 2",
                "pd 48 8",
                "pd 96 16",
                "pd 192 32",
                "pd 384 32",
                "collision 32",
                "lc 24 100000"
            ]
        );
        let no_complementary = plan(Level::Quick, 128, 100 * MB, Split::Default, false);
        assert_eq!(no_complementary.len(), 4);
    }

    #[test]
    fn test_medium_and_long_plans() {
        let quick = plan_names(Level::Quick, 128);
        let medium = plan_names(Level::Medium, 128);
        let long = plan_names(Level::Long, 128);
        // The counts in the help of --level.
        assert_eq!((quick.len(), medium.len(), long.len()), (9, 40, 50));
        // Each level runs the tests of the level before it first, and no test twice.
        assert_eq!(medium[..9], quick[..]);
        assert_eq!(long[..40], medium[..]);
        let mut unique = long.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), long.len());

        // Medium's complementary tests come first, then its searches from the fastest.
        assert_eq!(
            medium[9..],
            [
                "pd 16 8",
                "pd 32 16",
                "pd 64 32",
                "pd 320 32",
                "pd 384 32",
                "pd 448 32",
                "pdc 8 8",
                "pdc 16 16",
                "pdc 32 32",
                "pdc 64 32",
                "pdc 128 32",
                "pdc 256 32",
                "pdc 320 32",
                "pdc 384 32",
                "pdc 448 32",
                "pdc 512 32",
                "collision 64",
                "lc 128 1000000",
                "h 16 3",
                "h 32 3",
                "h 16 8",
                "h 64 3",
                "h 32 5",
                "h 64 4",
                "h 256 3",
                "h 320 3",
                "h 384 3",
                "h 448 3",
                "h 512 3",
                "h 128 4",
                "h 256 4",
            ]
        );
        assert_eq!(
            long[40..],
            [
                "pd 768 32",
                "pd 1024 32",
                "pdc 768 32",
                "pdc 1024 32",
                "h 32 6",
                "h 64 5",
                "h 768 3",
                "h 1024 3",
                "h 128 5",
                "h 320 4",
            ]
        );
    }

    #[test]
    fn test_plans_for_other_block_sizes() {
        for level in Level::ALL {
            for block in [8, 16, 24, 160, 224, 1024, 4096] {
                let planned = plan(level, block, 100 * MB, Split::Default, true);
                for (_, test) in &planned {
                    if let Test::Histogram { block, k } = *test {
                        assert!(
                            (1..=block).contains(&k) && block % 8 == 0,
                            "{level:?}: k = {k}, block size {block}"
                        );
                    }
                }
                assert!(planned.windows(2).all(|w| w[0].0 <= w[1].0));
            }
        }
        // -b names the output size: medium searches 160-bit blocks with k = 4.
        assert!(plan_names(Level::Medium, 160).contains(&"h 160 4".to_string()));
        // Blocks too large for a wider histogram add nothing above quick but their
        // complementary tests.
        let searches = |level| {
            plan(level, 1 << 14, 100 * MB, Split::Default, false)
                .into_iter()
                .filter(|(_, test)| matches!(test, Test::Histogram { block, .. } if *block > 1024))
                .count()
        };
        assert_eq!((searches(Level::Quick), searches(Level::Long)), (1, 1));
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
        let (rejected, rows) = run(&autotest_args(&[]), &raw);
        assert!(!rejected);
        // 4 histogram searches, pair-difference at 128, 256 and 512, collision, linear complexity.
        assert_eq!(rows.len(), 9);
        assert!(rows.iter().all(|row| row.result.is_ok()));

        let (rejected, rows) = run(&autotest_args(&["--no-complementary"]), &raw);
        assert!(!rejected);
        assert_eq!(rows.len(), 4);
    }

    /// Runs autotest with the plan of `args`.
    fn run(args: &AutotestArgs, raw: &[u8]) -> (bool, Vec<Row>) {
        run_autotest(args, raw, &args_plan(args, raw.len())).unwrap()
    }

    #[test]
    fn test_autotest_medium_runs_its_tests() {
        let raw = crate::tests::random_bytes(1 << 15, 22);
        let args = autotest_args(&["--level", "medium", "-t", "4"]);
        assert_eq!(args.level, Level::Medium);
        // Every test but medium's searches of blocks above 64 bits, which take minutes in a
        // debug build: they run as those of quick do.
        let mut plan = args_plan(&args, raw.len());
        assert_eq!(plan.len(), 40);
        plan.retain(|(level, test)| {
            *level == Level::Quick || !matches!(test, Test::Histogram { block, .. } if *block > 64)
        });
        let (rejected, rows) = run_autotest(&args, &raw, &plan).unwrap();
        assert!(!rejected);
        assert_eq!(rows.len(), plan.len());
        assert!(
            rows.iter().all(|row| row.result.is_ok()),
            "a test did not run"
        );
        assert_eq!(rows[8].json["level"], "quick");
        assert_eq!(rows[9].json["level"], "medium");
        assert_eq!(rows[9].json["test"], "pair-difference");
    }

    #[test]
    fn test_autotest_medium_stops_at_the_first_rejection() {
        let raw: Vec<u8> = (0..1u128 << 14).flat_map(|i| i.to_be_bytes()).collect();
        let (rejected, rows) = run(&autotest_args(&["--level", "medium"]), &raw);
        assert!(rejected);
        assert_eq!(rows.len(), 40);
        assert!(rows[1..].iter().all(|row| row.result.is_err()));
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
        let (rejected, _) = run(&autotest_args(&[]), &raw);
        assert!(rejected);
    }

    #[test]
    fn test_autotest_stops_at_the_first_rejection() {
        let raw: Vec<u8> = (0..1u128 << 14).flat_map(|i| i.to_be_bytes()).collect();
        let (rejected, rows) = run(&autotest_args(&[]), &raw);
        assert!(rejected);
        assert!(rows[0].result.is_ok());
        assert!(rows[1..].iter().all(|row| row.result.is_err()));
        assert_eq!(rows.len(), 9);
    }

    #[test]
    fn test_autotest_run_all_runs_every_test() {
        let raw: Vec<u8> = (0..1u128 << 14).flat_map(|i| i.to_be_bytes()).collect();
        let (rejected, rows) = run(&autotest_args(&["--run-all"]), &raw);
        assert!(rejected);
        assert_eq!(rows.len(), 9);
        assert!(
            rows.iter().all(|row| row.result.is_ok()),
            "a test did not run"
        );
        // A counter fails the histogram searches and the pair-difference tests at least.
        let rejecting = rows
            .iter()
            .filter(|row| row.p_value().unwrap() < 1e-4 / 9.0)
            .count();
        assert!(rejecting >= 7, "only {rejecting} tests reject a counter");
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
