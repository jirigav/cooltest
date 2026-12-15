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
use crate::common::Args;
use autotest::autotest;
use bottomup::Histogram;
use clap::Parser;
use common::{
    load_data, set_quiet, statusln, validate_args, warn_if_underpowered, whole_blocks, Res,
    SubCommand,
};
use complementary::complementary;
use results::{describe_count, results};
use split::{ln_correction, split_blocks, Blocks, Split, DEFAULT_NO_SPLIT_MAX_K};
use std::fs;
use std::time::Instant;

/// Searches one part of the data for a distinguisher and evaluates it on the other, as
/// `args.split` divides them. Returns whether the randomness hypothesis was rejected.
fn run_bottomup(args: &Args) -> Res<bool> {
    let data = load_data(&args.data_source)?;
    let split = args.split.resolve(args.k);
    if args.split == Split::Default && split != Split::None {
        statusln!(
            "--split default uses {} for k > {DEFAULT_NO_SPLIT_MAX_K}.",
            split.name()
        );
    }
    let halves = split_blocks(&data, args.block, split, args.seed)?;
    let ln_corr = ln_correction(split, args.block, args.k);
    if split == Split::None {
        let why = if args.split == Split::Default {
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
    warn_if_underpowered(halves.test().len(), args.alpha, args.k, ln_corr);

    let start = Instant::now();
    let hist = bottomup(halves.search(), args.k, args.threads)?;
    statusln!("Search for distinguisher finished in {:?}", start.elapsed());

    results(&hist, halves.test(), args, Some(split), ln_corr)
}

fn run_evaluate(args: &mut Args, dis_path: &str) -> Res<bool> {
    let contents =
        fs::read_to_string(dis_path).map_err(|e| format!("failed to read '{dis_path}': {e}"))?;
    let hist: Histogram = serde_json::from_str(&contents)
        .map_err(|e| format!("invalid distinguisher json in '{dis_path}': {e}"))?;
    hist.validate()?;

    args.block = hist.block_size;
    args.k = hist.bits.len();

    let data = load_data(&args.data_source)?;
    let (testing_data, _) = whole_blocks(&data, hist.block_size, false)?;
    let testing = Blocks::all(testing_data, hist.block_size);
    warn_if_underpowered(testing.len(), args.alpha, hist.bits.len(), 0.0);
    if args.split != Split::Default {
        statusln!("--split is ignored by evaluate.");
    }
    statusln!(
        "The whole input file is used for evaluation. The p-value is only valid if this file is \
         disjoint from the data the distinguisher was trained on."
    );

    results(&hist, testing, args, None, 0.0)
}

fn run(mut args: Args) -> Res<bool> {
    validate_args(&args)?;

    statusln!("\n{args:?}\n");

    if args.seed != 0 && args.split != Split::Random {
        statusln!("--seed only affects --split random.");
    }

    let histogram_search = !matches!(args.subcommand, Some(SubCommand::Complementary { .. }));
    if args.block > 600 && histogram_search {
        statusln!(
            "With block size {}, the computation can take long time, consider using smaller block size.",
            args.block
        );
    }

    match args.subcommand.clone() {
        Some(SubCommand::Evaluate { dis_path }) => run_evaluate(&mut args, &dis_path),
        Some(SubCommand::Autotest {}) => autotest(args),
        Some(SubCommand::Complementary { test }) => complementary(&args, &test),
        None => run_bottomup(&args),
    }
}

fn main() {
    let args = Args::parse();
    set_quiet(args.quiet);

    match run(args) {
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
