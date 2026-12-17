use crate::autotest::Level;
use crate::complementary::ComplementaryCommand;
use crate::split::Split;
use clap::{Args, Parser, Subcommand};
use indicatif::{ProgressBar, ProgressStyle};
use serde::Serialize;
use std::error::Error;
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Duration;

#[cfg(not(feature = "scipy"))]
use binomtest::*;

#[cfg(feature = "scipy")]
use pyo3::prelude::*;

pub(crate) type Res<T> = Result<T, Box<dyn Error>>;

static QUIET: AtomicBool = AtomicBool::new(false);
static DETAILED: AtomicBool = AtomicBool::new(false);

/// Sets how much is printed: nothing with `quiet`, more with `detailed`.
pub(crate) fn set_output(quiet: bool, detailed: bool) {
    QUIET.store(quiet, Ordering::Relaxed);
    DETAILED.store(detailed && !quiet, Ordering::Relaxed);
}

pub(crate) fn is_quiet() -> bool {
    QUIET.load(Ordering::Relaxed)
}

/// Whether `--detailed` was given (and not `--quiet`).
pub(crate) fn is_detailed() -> bool {
    DETAILED.load(Ordering::Relaxed)
}

/// Prints a line to stdout, unless `--quiet`.
macro_rules! statusln {
    ($($arg:tt)*) => {
        if !$crate::common::is_quiet() {
            println!($($arg)*);
        }
    };
}
pub(crate) use statusln;

/// Prints a line to stdout only with `--detailed`.
macro_rules! detailln {
    ($($arg:tt)*) => {
        if $crate::common::is_detailed() {
            println!($($arg)*);
        }
    };
}
pub(crate) use detailln;

/// CoolTest tests whether the data in a file look random.
///
/// Without a command, CoolTest runs autotest: a histogram search for each of several block sizes,
/// then the complementary tests, with alpha divided between all of them; --level chooses how many
/// tests. The commands run one test with settings of your choice. The exit code is 0 when the
/// data pass, 1 when the randomness hypothesis is rejected and 2 on an error.
#[derive(Parser, Debug)]
#[command(
    version,
    args_conflicts_with_subcommands = true,
    subcommand_negates_reqs = true,
    arg_required_else_help = true
)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) command: Option<Command>,

    #[command(flatten)]
    pub(crate) autotest: AutotestArgs,
}

impl Cli {
    /// The options every command takes.
    pub(crate) fn common(&self) -> &Common {
        match &self.command {
            None => &self.autotest.common,
            Some(Command::Search(args)) => &args.common,
            Some(Command::EvaluateDistinguisher(args)) => &args.common,
            Some(Command::Complementary(test)) => test.common(),
        }
    }
}

#[derive(Subcommand, Debug)]
pub(crate) enum Command {
    /// Run one histogram search, with the block size and k of your choice.
    ///
    /// The search finds the Boolean function of at most k bits of a block whose output is the
    /// least random, and tests it as --split says: on blocks it did not see, or on the same
    /// blocks with the p-value corrected for the search.
    Search(SearchArgs),

    /// Evaluate one existing distinguisher, saved with -j, on new data.
    ///
    /// Nothing is searched: the distinguisher's block size and bits come from the JSON file, and
    /// the whole input file is used for the evaluation. The p-value is only valid if the file is
    /// disjoint from the data the distinguisher was found on.
    #[command(name = "evaluate-distinguisher")]
    EvaluateDistinguisher(EvaluateArgs),

    /// Run one complementary test, with options of your choice.
    ///
    /// The complementary tests look for structure the histogram search cannot see. Autotest runs
    /// each of them with its default options.
    #[command(subcommand)]
    Complementary(ComplementaryCommand),
}

/// Options every command takes.
#[derive(Args, Debug, Clone, Serialize)]
pub(crate) struct Common {
    /// File with the data to test.
    // An `Option` only so that the top level, where a command makes it unnecessary, can parse
    // without it; clap still requires it wherever it is shown.
    #[arg(required = true, value_name = "FILE")]
    pub(crate) file: Option<String>,

    /// Significance level.
    #[arg(short, long, default_value_t = 0.0001, value_parser = parse_alpha)]
    pub(crate) alpha: f64,

    /// Number of threads to run on. The result does not depend on the number of threads.
    #[arg(short, long, default_value_t = 1, value_parser = parse_threads)]
    pub(crate) threads: usize,

    /// Also write the result as JSON to this file.
    #[arg(short, long, value_name = "PATH")]
    pub(crate) json: Option<String>,

    /// Print nothing; only the exit code reports the result.
    #[arg(short, long)]
    pub(crate) quiet: bool,

    /// Also print how each test ran: the blocks it used, the distinguisher it found or every
    /// statistic it computed, and its time; and every row of a histogram.
    #[arg(long, conflicts_with = "quiet")]
    pub(crate) detailed: bool,
}

impl Common {
    pub(crate) fn file(&self) -> &str {
        self.file.as_deref().expect("clap requires FILE")
    }
}

/// How the histogram search divides the data.
#[derive(Args, Debug, Clone, Serialize)]
pub(crate) struct SplitArgs {
    /// How the blocks are divided between the distinguisher search and its test.
    #[arg(short, long, value_enum, default_value_t = Split::Default)]
    pub(crate) split: Split,

    /// Seed of --split random. The same seed always divides the same input the same way.
    #[arg(long, default_value_t = 0)]
    pub(crate) seed: u64,
}

/// Options of autotest, which runs when no command is given.
#[derive(Args, Debug, Clone, Serialize)]
pub(crate) struct AutotestArgs {
    /// How many tests to run. Each level runs the tests of the level before it first, then its
    /// own; alpha is divided between all of them.
    #[arg(short, long, value_enum, default_value_t = Level::Quick)]
    pub(crate) level: Level,

    /// Block size in bits of the histogram searches after the byte histogram, which continue
    /// with twice that, four times, ... up to 512 (1024 with --level long); the
    /// linear-complexity test uses it too. Set it to the output size of the tested function.
    #[arg(short, long, default_value_t = 128, value_parser = parse_block_size)]
    pub(crate) block: usize,

    #[command(flatten)]
    #[serde(flatten)]
    pub(crate) split: SplitArgs,

    /// Run only the histogram searches, as autotest did before it included the complementary
    /// tests.
    #[arg(long)]
    pub(crate) no_complementary: bool,

    /// Run every test, even after one rejects the randomness hypothesis. Without it, autotest
    /// stops at the first rejection.
    #[arg(long)]
    pub(crate) run_all: bool,

    /// Not an option of autotest, which chooses k for each block size; accepted only to point
    /// to `cooltest search`.
    #[arg(short, hide = true, value_name = "K")]
    #[serde(skip)]
    pub(crate) k: Option<String>,

    #[command(flatten)]
    #[serde(flatten)]
    pub(crate) common: Common,
}

/// Options of `cooltest search`.
#[derive(Args, Debug, Clone, Serialize)]
pub(crate) struct SearchArgs {
    /// Block size in bits, a multiple of 8.
    #[arg(short, long, default_value_t = 128, value_parser = parse_block_size)]
    pub(crate) block: usize,

    /// Number of bits in the histogram.
    #[arg(short, long, default_value_t = 3, value_parser = parse_k)]
    pub(crate) k: usize,

    #[command(flatten)]
    #[serde(flatten)]
    pub(crate) split: SplitArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub(crate) common: Common,
}

/// Options of `cooltest evaluate-distinguisher`.
#[derive(Args, Debug, Clone, Serialize)]
pub(crate) struct EvaluateArgs {
    /// JSON file with the distinguisher: the file written by -j, or only its "dis" part.
    #[arg(short, long, alias = "dis-path", value_name = "JSON")]
    pub(crate) distinguisher: String,

    #[command(flatten)]
    #[serde(flatten)]
    pub(crate) common: Common,
}

pub(crate) fn parse_block_size(s: &str) -> Result<usize, String> {
    let block: usize = s.parse().map_err(|e| format!("{e}"))?;
    if block == 0 {
        return Err("Block size must be positive".to_string());
    }
    if !block.is_multiple_of(8) {
        return Err("Block size must be divisible by 8".to_string());
    }
    Ok(block)
}

/// Upper bound on `k`. The search allocates `2^k` histogram bins per candidate, so anything near
/// this limit is already impractical
pub(crate) const MAX_K: usize = 20;

fn parse_k(s: &str) -> Result<usize, String> {
    let k: usize = s.parse().map_err(|e| format!("{e}"))?;
    if k == 0 {
        return Err("k must be at least 1".to_string());
    }
    if k > MAX_K {
        return Err(format!("k must be at most {MAX_K}, typical values are 1..=4").to_string());
    }
    Ok(k)
}

fn parse_threads(s: &str) -> Result<usize, String> {
    let threads: usize = s.parse().map_err(|e| format!("{e}"))?;
    if threads == 0 {
        return Err("the number of threads must be at least 1".to_string());
    }
    Ok(threads)
}

fn parse_alpha(s: &str) -> Result<f64, String> {
    let alpha: f64 = s.parse().map_err(|e| format!("{e}"))?;
    if !(alpha > 0.0 && alpha < 1.0) {
        return Err("Significance level must be in the open interval (0, 1)".to_string());
    }
    Ok(alpha)
}

pub(crate) fn bits_block_eval(bits: &[usize], block: &[u8]) -> usize {
    let mut result = 0;

    for (i, b) in bits.iter().enumerate() {
        if bit_value_in_block(*b, block) {
            result += 1 << i;
        }
    }
    result
}

pub(crate) fn bit_value_in_block(bit: usize, block: &[u8]) -> bool {
    let (byte_index, offset) = (bit / 8, 7 - (bit % 8));
    ((block[byte_index] >> offset) & 1) == 1
}

pub(crate) fn load_data(path: &str) -> Res<Vec<u8>> {
    fs::read(path).map_err(|e| format!("failed to read '{path}': {e}").into())
}

/// Truncates `raw` to a whole number of blocks; `split_blocks` divides them.
pub(crate) fn whole_blocks(raw: &[u8], block_size: usize) -> Res<&[u8]> {
    let block_bytes = block_size / 8;
    let n_blocks = raw.len() / block_bytes;
    if n_blocks < 2 {
        return Err(format!(
            "input is {} bytes, which is less than two {block_size}-bit blocks",
            raw.len()
        )
        .into());
    }
    Ok(&raw[..n_blocks * block_bytes])
}

/// Smallest number of testing blocks that could ever produce a p-value below `alpha`.
///
/// The most extreme outcome puts every block in the selected bin set, giving a p-value of `p^n`
/// (times `e^ln_factor` when the p-value is Bonferroni-corrected), where `p >= 2^-k` is the
/// probability of the selected bins, unknown before the search. Using the most favourable
/// `p = 2^-k` yields a lower bound on the required sample size.
pub(crate) fn min_blocks_for_alpha(alpha: f64, k: usize, ln_factor: f64) -> usize {
    (((1.0 / alpha).ln() + ln_factor) / (k as f64 * std::f64::consts::LN_2)).ceil() as usize
}

/// A warning when `testing_blocks` are too few for any p-value below `alpha`.
pub(crate) fn underpowered(
    testing_blocks: usize,
    alpha: f64,
    k: usize,
    ln_factor: f64,
) -> Option<String> {
    let needed = min_blocks_for_alpha(alpha, k, ln_factor);
    (testing_blocks < needed).then(|| {
        format!(
            "Warning: only {testing_blocks} blocks to test on; with fewer than {needed}, no \
             p-value can be below alpha, whatever the data."
        )
    })
}

/// What runs now, to name in the progress bars; empty outside autotest.
static PROGRESS_LABEL: Mutex<String> = Mutex::new(String::new());

/// Sets what the progress bars name before what they show.
pub(crate) fn set_progress_label(label: &str) {
    *PROGRESS_LABEL.lock().unwrap() = label.to_string();
}

/// A progress bar on stderr, shown only on a terminal and never with `--quiet`. It names
/// `what` it shows the progress of, after the label of [`set_progress_label`]; the name is cut to
/// fit the terminal, as a line that wraps would be cleared only in part.
pub(crate) fn new_progress_bar(total: u64, what: &str) -> ProgressBar {
    if is_quiet() {
        return ProgressBar::hidden();
    }
    let pb = ProgressBar::new(total);
    pb.set_style(
        ProgressStyle::with_template("{wide_msg} {bar:20.cyan/blue} {pos}/{len}, {eta} left")
            .unwrap()
            .progress_chars("#>-"),
    );
    let label = PROGRESS_LABEL.lock().unwrap();
    if label.is_empty() {
        pb.set_message(what.to_string());
    } else {
        pb.set_message(format!("{label}: {}", what.to_lowercase()));
    }
    pb
}

/// A spinner on stderr naming what runs, for a step without a progress bar. Shown only on a
/// terminal and never with `--quiet`.
pub(crate) fn new_spinner(message: &str) -> ProgressBar {
    if is_quiet() {
        return ProgressBar::hidden();
    }
    let spinner = ProgressBar::new_spinner();
    spinner.set_style(ProgressStyle::with_template("{wide_msg} {elapsed} {spinner}").unwrap());
    spinner.set_message(message.to_string());
    spinner.enable_steady_tick(Duration::from_millis(200));
    spinner
}

pub(crate) fn z_score(sample_size: usize, positive: usize, p: f64) -> f64 {
    ((positive as f64) - p * (sample_size as f64)) / f64::sqrt(p * (1.0 - p) * (sample_size as f64))
}

#[cfg(feature = "scipy")]
pub(crate) fn p_value(sample_size: usize, positive: usize, probability: f64) -> f64 {
    Python::with_gil(|py| {
        let scipy_stats = PyModule::import(py, "scipy.stats")
            .expect("SciPy not installed! Use `pip install scipy` to install the library.");
        let result: f64 = scipy_stats
            .getattr("binomtest")
            .expect("Scipy binomtest not found! Make sure that your version of SciPy is >=1.7.0.")
            .call1((positive, sample_size, probability, "greater"))
            .unwrap()
            .getattr("pvalue")
            .unwrap()
            .extract()
            .unwrap();
        result
    })
}

#[cfg(not(feature = "scipy"))]
pub(crate) fn p_value(sample_size: usize, positive: usize, probability: f64) -> f64 {
    binomial_test(
        positive as u64,
        sample_size as u64,
        probability,
        Alternative::Greater,
    )
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64) -> bool {
        (a - b).abs() <= f64::max(b.abs() * 1e-6, 1e-12)
    }

    /// Reference values from `scipy.stats.binomtest(k, n, p, "greater").pvalue`.
    #[test]
    fn test_p_value() {
        // Single trial, exact by hand.
        assert!(approx_eq(p_value(1, 1, 0.0), 0.0));
        assert!(approx_eq(p_value(1, 1, 1.0), 1.0));
        assert!(approx_eq(p_value(1, 1, 0.5), 0.5));
        assert!(approx_eq(p_value(1, 1, 0.25), 0.25));

        // Upper tail: observed well above expectation.
        assert!(approx_eq(p_value(1245, 872, 0.51), 1.581616064854676e-42));
        assert!(approx_eq(
            p_value(2228, 1993, 0.61),
            4.2305090286988354e-200
        ));
        assert!(approx_eq(p_value(711, 342, 0.2), 4.111347623990106e-63));
        assert!(approx_eq(p_value(2295, 1187, 0.02), 0.0));

        // Mid-range, where an error in scale or continuity would show up.
        assert!(approx_eq(p_value(1000, 520, 0.5), 0.10872414660207075));
        assert!(approx_eq(p_value(1000, 510, 0.5), 0.2739863729617383));
        assert!(approx_eq(p_value(64, 20, 0.25), 0.15605708100416849));
        assert!(approx_eq(p_value(200, 60, 0.25), 0.06247223105646413));
        assert!(approx_eq(p_value(10000, 2560, 0.25), 0.08496741896324542));

        // Lower tail: a two-sided test would call these extreme, a one-sided "greater" must not.
        assert!(approx_eq(p_value(8064, 675, 0.85), 1.0));
        assert!(approx_eq(p_value(3952, 3009, 0.87), 1.0));
        assert!(approx_eq(p_value(7716, 969, 0.76), 1.0));
        assert!(approx_eq(p_value(4231, 1225, 0.75), 1.0));
        assert!(approx_eq(p_value(5936, 4649, 0.97), 1.0));
        assert!(approx_eq(p_value(6395, 1774, 0.32), 0.9999999999999359));
    }

    #[test]
    fn test_z_score() {
        assert!(z_score(1, 1, 1.0).is_nan());
        assert_eq!(z_score(8852, 7609, 0.74), 25.649318571444642);
        assert_eq!(z_score(8838, 7708, 0.99), -111.35627996866052);
        assert_eq!(z_score(1040, 1037, 0.34), 44.73494199130066);
        assert_eq!(z_score(5204, 1855, 0.85), -99.71004790616179);
        assert_eq!(z_score(8878, 386, 0.19), -35.1917063646087);
        assert_eq!(z_score(8377, 1181, 0.49), -63.9013271819615);
        assert_eq!(z_score(9682, 2871, 0.11), 58.65959381857785);
        assert_eq!(z_score(6615, 343, 0.21), -31.579543090478786);
        assert_eq!(z_score(4997, 4918, 0.41), 82.52637218309836);
        assert_eq!(z_score(9609, 1609, 0.28), -24.57254813392147);
    }

    #[test]
    fn test_bit_value_in_block() {
        assert!(bit_value_in_block(0, &[2_u8.pow(7)]));
        assert!(!bit_value_in_block(0, &[2_u8.pow(6)]));
        assert!(bit_value_in_block(1, &[2_u8.pow(6)]));
        assert!(bit_value_in_block(2, &[2_u8.pow(5)]));
        assert!(bit_value_in_block(3, &[2_u8.pow(4)]));
        assert!(bit_value_in_block(4, &[2_u8.pow(3)]));
        assert!(bit_value_in_block(5, &[2_u8.pow(2)]));
        assert!(bit_value_in_block(6, &[2_u8.pow(1)]));
        assert!(bit_value_in_block(7, &[2_u8.pow(0)]));

        assert!(bit_value_in_block(8, &[0, 2_u8.pow(7)]));
        assert!(!bit_value_in_block(0, &[0, 2_u8.pow(7)]));
        assert!(!bit_value_in_block(8, &[0, 0]));

        assert!(bit_value_in_block(
            103,
            &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
        ));
    }

    #[test]
    fn test_whole_blocks() {
        let raw: Vec<u8> = (0..100).collect();
        assert_eq!(whole_blocks(&raw, 16).unwrap(), &raw[..]);

        // Trailing partial block is dropped rather than silently mis-parsed.
        assert_eq!(whole_blocks(&raw[..99], 16).unwrap(), &raw[..98]);

        // Fewer than two blocks is an error, not a panic.
        assert!(whole_blocks(&raw[..15], 128).is_err());
        assert!(whole_blocks(&[], 8).is_err());
    }

    fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("cooltest").chain(args.iter().copied()))
    }

    #[test]
    fn test_cli() {
        use clap::CommandFactory;
        Cli::command().debug_assert();

        // No command: autotest, with options before or after the file.
        let cli = parse(&["data.bin"]).unwrap();
        assert!(cli.command.is_none());
        assert_eq!(cli.common().file(), "data.bin");
        assert_eq!(cli.autotest.block, 128);
        let cli = parse(&["-t", "4", "data.bin", "-b", "64", "--no-complementary"]).unwrap();
        assert_eq!((cli.autotest.block, cli.common().threads), (64, 4));
        assert!(cli.autotest.no_complementary);
        // -k parses, so that autotest can point to `cooltest search`.
        assert!(parse(&["data.bin", "-k", "4"])
            .unwrap()
            .autotest
            .k
            .is_some());

        let cli = parse(&["search", "-k", "4", "data.bin", "-b", "64", "-s", "none"]).unwrap();
        let Some(Command::Search(args)) = &cli.command else {
            panic!("not a search: {cli:?}")
        };
        assert_eq!(
            (args.k, args.block, args.common.file()),
            (4, 64, "data.bin")
        );
        assert_eq!(args.split.split, Split::None);

        // The old name of -d still works.
        for flag in ["-d", "--distinguisher", "--dis-path"] {
            let cli = parse(&["evaluate-distinguisher", flag, "d.json", "data.bin"]).unwrap();
            let Some(Command::EvaluateDistinguisher(args)) = &cli.command else {
                panic!("not evaluate-distinguisher: {cli:?}")
            };
            assert_eq!(args.distinguisher, "d.json");
        }

        let cli = parse(&[
            "complementary",
            "collision",
            "data.bin",
            "--width",
            "16",
            "-q",
        ])
        .unwrap();
        assert!(cli.common().quiet);
        assert!(matches!(cli.command, Some(Command::Complementary(_))));

        // A file is required, a command goes before it, and every command takes only its own
        // options.
        assert!(parse(&[]).is_err());
        assert!(parse(&["search"]).is_err());
        assert!(parse(&["data.bin", "search"]).is_err());
        assert!(parse(&["evaluate-distinguisher", "data.bin"]).is_err());
        assert!(parse(&[
            "evaluate-distinguisher",
            "-d",
            "d.json",
            "data.bin",
            "-b",
            "64"
        ])
        .is_err());
        assert!(parse(&["complementary", "collision", "data.bin", "-b", "64"]).is_err());
        assert!(parse(&["complementary", "linear-complexity", "data.bin", "-k", "2"]).is_err());
        assert!(parse(&["search", "data.bin", "--no-complementary"]).is_err());

        // --run-all is an option of autotest; --detailed of every command, but not with -q.
        assert!(parse(&["data.bin", "--run-all"]).unwrap().autotest.run_all);
        assert!(parse(&["search", "data.bin", "--run-all"]).is_err());
        assert!(
            parse(&["search", "--detailed", "data.bin"])
                .unwrap()
                .common()
                .detailed
        );
        assert!(parse(&["data.bin", "--detailed", "-q"]).is_err());
    }

    #[test]
    fn test_arg_validation() {
        assert!(parse_block_size("0").is_err());
        assert!(parse_block_size("12").is_err());
        assert!(parse_block_size("128").is_ok());
        assert!(parse_k("0").is_err());
        assert!(parse_k("1").is_ok());
        assert!(parse_k("25").is_err());
        assert!(parse_alpha("0").is_err());
        assert!(parse_alpha("1").is_err());
        assert!(parse_alpha("0.0001").is_ok());
        assert!(parse_threads("0").is_err());
        assert!(parse_threads("1").is_ok());
        assert!(parse_threads("24").is_ok());
    }

    #[test]
    fn test_min_blocks_for_alpha() {
        assert_eq!(min_blocks_for_alpha(0.5, 1, 0.0), 1);
        assert_eq!(min_blocks_for_alpha(0.0001, 1, 0.0), 14);
        // A single bin of a 2-bit histogram has probability 1/4: 7 blocks suffice.
        assert_eq!(min_blocks_for_alpha(0.0001, 2, 0.0), 7);
        assert!(p_value(7, 7, 0.25) < 0.0001);
        // Without a split, the Bonferroni factor raises the bar: 81536 functions at b=128, k=2.
        assert_eq!(min_blocks_for_alpha(0.0001, 2, 81536f64.ln()), 15);
    }
}
