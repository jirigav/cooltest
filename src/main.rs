mod autotest;
mod bitslice;
mod bottomup;
mod common;
mod complementary;
mod results;
mod split;
#[cfg(test)]
mod tests;

use crate::bottomup::bottomup;
use autotest::autotest;
use bottomup::Histogram;
use clap::Parser;
use common::{
    load_data, set_quiet, statusln, warn_if_underpowered, whole_blocks, Cli, Command, EvaluateArgs,
    Res, SearchArgs, SplitArgs,
};
use complementary::complementary;
use results::{describe_count, report_histogram};
use split::{ln_correction, split_blocks, Blocks, Split, DEFAULT_NO_SPLIT_MAX_K};
use std::fs;
use std::time::Instant;

/// Notes about settings that have no effect, and about a block size that makes the search slow.
fn check_settings(block: usize, split: &SplitArgs) {
    if split.seed != 0 && split.split != Split::Random {
        statusln!("--seed only affects --split random.");
    }
    if block > 600 {
        statusln!(
            "With block size {block}, the computation can take long time, consider using smaller \
             block size."
        );
    }
}

/// `cooltest search`: searches one part of the data for a distinguisher and evaluates it on the
/// other, as `--split` divides them. Returns whether the randomness hypothesis was rejected.
fn search(args: &SearchArgs) -> Res<bool> {
    if args.k > args.block {
        return Err(format!(
            "k = {} is larger than block size {}: a block does not have that many bits",
            args.k, args.block
        )
        .into());
    }
    check_settings(args.block, &args.split);
    let data = load_data(args.common.file())?;
    let split = args.split.split.resolve(args.k);
    if args.split.split == Split::Default && split != Split::None {
        statusln!(
            "--split default uses {} for k > {DEFAULT_NO_SPLIT_MAX_K}.",
            split.name()
        );
    }
    let halves = split_blocks(&data, args.block, split, args.split.seed)?;
    let ln_corr = ln_correction(split, args.block, args.k);
    if split == Split::None {
        let why = if args.split.split == Split::Default {
            format!(" (--split default for k <= {DEFAULT_NO_SPLIT_MAX_K})")
        } else {
            String::new()
        };
        statusln!(
            "No split{why}: the search and the test use all blocks; the p-value is corrected for \
             {} candidate functions.",
            describe_count(ln_corr)
        );
    }
    warn_if_underpowered(halves.test().len(), args.common.alpha, args.k, ln_corr);

    let start = Instant::now();
    let hist = bottomup(halves.search(), args.k, args.common.threads)?;
    statusln!("Search for distinguisher finished in {:?}", start.elapsed());

    report_histogram(
        "search",
        args,
        &args.common,
        &hist,
        halves.test(),
        Some(split),
        ln_corr,
    )
}

/// Reads a distinguisher from JSON: the output of `-j`, which holds it under `dis`, or the
/// distinguisher alone.
fn parse_distinguisher(json: &str) -> Res<Histogram> {
    let mut value: serde_json::Value = serde_json::from_str(json)?;
    if let Some(dis) = value.get_mut("dis") {
        value = dis.take();
    }
    let hist: Histogram = serde_json::from_value(value)?;
    hist.validate()?;
    Ok(hist)
}

fn read_distinguisher(path: &str) -> Res<Histogram> {
    let contents = fs::read_to_string(path).map_err(|e| format!("failed to read '{path}': {e}"))?;
    parse_distinguisher(&contents)
        .map_err(|e| format!("invalid distinguisher json in '{path}': {e}").into())
}

/// `cooltest evaluate-distinguisher`: evaluates a saved distinguisher on the whole input.
fn evaluate_distinguisher(args: &EvaluateArgs) -> Res<bool> {
    let hist = read_distinguisher(&args.distinguisher)?;
    let data = load_data(args.common.file())?;
    let testing = Blocks::all(whole_blocks(&data, hist.block_size)?, hist.block_size);
    warn_if_underpowered(testing.len(), args.common.alpha, hist.bits.len(), 0.0);
    statusln!(
        "The whole input file is used for evaluation. The p-value is only valid if this file is \
         disjoint from the data the distinguisher was trained on."
    );
    report_histogram(
        "evaluate-distinguisher",
        args,
        &args.common,
        &hist,
        testing,
        None,
        0.0,
    )
}

fn run(cli: &Cli) -> Res<bool> {
    match &cli.command {
        None => {
            check_settings(cli.autotest.block, &cli.autotest.split);
            autotest(&cli.autotest)
        }
        Some(Command::Search(args)) => search(args),
        Some(Command::EvaluateDistinguisher(args)) => evaluate_distinguisher(args),
        Some(Command::Complementary(test)) => complementary(test),
    }
}

fn main() {
    let cli = Cli::parse();
    set_quiet(cli.common().quiet);

    match run(&cli) {
        Ok(rejected) => {
            if rejected {
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("cooltest: error: {e}");
            std::process::exit(2);
        }
    }
}
