use crate::{
    bottomup::Histogram,
    common::{is_detailed, p_value, statusln, detailln, z_score, Common, Res},
    split::{bonferroni, Blocks, Halves, Split},
};
use serde::Serialize;
use serde_json::{json, Value};
use std::fs::File;
use std::io::Write;
use std::time::Duration;

/// Outcome of testing one distinguisher against held-out data.
pub(crate) struct Evaluation {
    /// Blocks falling in the bins the distinguisher selects.
    pub(crate) count: usize,
    /// Full histogram over all `2^k` bin values.
    pub(crate) bins: Vec<usize>,
    pub(crate) z_score: f64,
    /// The test's p-value: Bonferroni-corrected when the distinguisher was chosen on the same blocks.
    pub(crate) p_value: f64,
    /// p-value of the chosen distinguisher alone.
    pub(crate) p_value_uncorrected: f64,
    /// Natural log of the Bonferroni factor; 0 for a test on held-out blocks.
    pub(crate) ln_correction: f64,
}

/// Evaluates `hist` on the blocks `testing` under the null hypothesis of uniform blocks.
///
/// The distinguisher selects `best_division` of the `2^k` equiprobable bins, so a random block
/// lands in the selected set with probability `best_division / 2^k`, and the number of blocks that
/// do is exactly binomial under the null. When `testing` is also what the distinguisher was
/// chosen on, `ln_correction` is the log of the number of functions the search chose from, and the
/// p-value is multiplied by that number.
pub(crate) fn evaluate_histogram(
    hist: &Histogram,
    testing: Blocks,
    ln_correction: f64,
) -> Evaluation {
    let (count, bins) = hist.evaluate(testing);
    let samples = testing.len();
    let prob = 2.0_f64.powf(-(hist.bits.len() as f64)) * (hist.best_division as f64);
    let p_value_uncorrected = p_value(samples, count, prob);

    Evaluation {
        count,
        bins,
        z_score: z_score(samples, count, prob),
        p_value: bonferroni(p_value_uncorrected, ln_correction),
        p_value_uncorrected,
        ln_correction,
    }
}

/// The JSON fields that describe `hist` and its evaluation on `blocks` blocks. `split` is the
/// split the search used, `None` for a distinguisher evaluated on new data.
pub(crate) fn histogram_json(
    hist: &Histogram,
    eval: &Evaluation,
    blocks: usize,
    split: Option<Split>,
) -> Value {
    let mut output = json!({
        "dis": hist,
        "p-value": eval.p_value,
        "z-score": eval.z_score,
        "blocks": blocks,
        "positive": eval.count,
        "histogram": eval.bins,
    });
    if let Some(split) = split {
        output["split"] = json!(split);
    }
    if eval.ln_correction > 0.0 {
        output["p-value-uncorrected"] = json!(eval.p_value_uncorrected);
        output["bonferroni-factor-log10"] = json!(eval.ln_correction / std::f64::consts::LN_10);
    }
    output
}

/// The JSON output of a command: `command`, its arguments, the verdict, and `fields`.
pub(crate) fn command_json(
    command: &str,
    args: &impl Serialize,
    rejected: bool,
    fields: Value,
) -> Value {
    let mut output = json!({
        "command": command,
        "args": args,
        "result": if rejected { "non-random" } else { "random" },
    });
    if let (Some(output), Value::Object(fields)) = (output.as_object_mut(), fields) {
        output.extend(fields);
    }
    output
}

/// Writes `output` to the file of `-j`, if one was given.
pub(crate) fn write_json(common: &Common, output: &Value) -> Res<()> {
    if let Some(path) = &common.json {
        let mut file = File::create(path).map_err(|e| format!("failed to create '{path}': {e}"))?;
        file.write_all(serde_json::to_string_pretty(output)?.as_bytes())
            .map_err(|e| format!("failed to write '{path}': {e}"))?;
    }
    Ok(())
}

/// Reports the evaluation of one distinguisher, for `cooltest search` and `cooltest
/// evaluate-distinguisher`, and returns whether the randomness hypothesis was rejected.
pub(crate) fn report_histogram(
    command: &str,
    args: &impl Serialize,
    common: &Common,
    hist: &Histogram,
    testing: Blocks,
    split: Option<Split>,
    ln_correction: f64,
) -> Res<bool> {
    let eval = evaluate_histogram(hist, testing, ln_correction);
    let rejected = eval.p_value < common.alpha;
    statusln!();
    print_histogram(&eval, hist, is_detailed());
    statusln!();
    print_verdict(eval.p_value, common.alpha, false);
    let fields = histogram_json(hist, &eval, testing.len(), split);
    write_json(common, &command_json(command, args, rejected, fields))?;
    Ok(rejected)
}

/// Prints the verdict: whether `p_value` rejects the randomness hypothesis at `alpha`.
/// `smallest` says that the p-value is the smallest of several tests.
pub(crate) fn print_verdict(p_value: f64, alpha: f64, smallest: bool) {
    let (mut p, mut a) = (p_is(p_value), fmt_number(alpha));
    if p == format!("p = {a}") {
        // Rounded to two digits, they look the same: show three.
        p = format!("p = {p_value:.2e}");
        a = format!("{alpha:.2e}");
    }
    if p_value < alpha {
        statusln!("Result: NOT RANDOM ({p} < alpha {a}).");
    } else {
        let smallest = if smallest { "smallest " } else { "" };
        statusln!("Result: no significant non-randomness found ({smallest}{p} >= alpha {a}).");
    }
}

/// `p = 0.31`, `p = 3e-11`, or `p < 1e-300` for a p-value too small for a 64-bit float.
pub(crate) fn p_is(p_value: f64) -> String {
    if p_value == 0.0 {
        "p < 1e-300".to_string()
    } else {
        format!("p = {}", fmt_number(p_value))
    }
}

/// A p-value alone: `0.31`, `3e-11`, or `< 1e-300` for one too small for a 64-bit float.
fn p_value_text(p_value: f64) -> String {
    if p_value == 0.0 {
        "< 1e-300".to_string()
    } else {
        fmt_number(p_value)
    }
}

/// A probability to two significant digits: 0.31, 0.062, 0.003, then 3.2e-11; without trailing
/// zeros.
pub(crate) fn fmt_number(x: f64) -> String {
    if x >= 0.995 {
        return "1".to_string();
    }
    if x >= 0.001 {
        let decimals = (1 - x.log10().floor() as i32).max(1) as usize;
        let text = format!("{x:.decimals$}");
        return text.trim_end_matches('0').trim_end_matches('.').to_string();
    }
    let text = format!("{x:.1e}");
    match text.split_once('e') {
        Some((mantissa, exponent)) => format!("{}e{exponent}", mantissa.trim_end_matches(".0")),
        None => text,
    }
}

/// A duration to about two digits: 0.05 s, 4.6 s, 12 min 5 s, 2 h 1 min.
pub(crate) fn fmt_duration(duration: Duration) -> String {
    let secs = duration.as_secs_f64();
    match secs {
        s if s < 10.0 => format!("{s:.2} s"),
        s if s < 60.0 => format!("{s:.1} s"),
        s if s < 3600.0 => format!("{} min {} s", s as u64 / 60, s as u64 % 60),
        s => format!("{} h {} min", s as u64 / 3600, s as u64 % 3600 / 60),
    }
}

/// A file size: 5000 bytes, 8.0 MB, 100 MB, 1.0 GB.
pub(crate) fn fmt_size(bytes: usize) -> String {
    let (value, unit) = match bytes {
        b if b < 1_000_000 => return format!("{b} bytes"),
        b if b < 1_000_000_000 => (b as f64 / 1e6, "MB"),
        b => (b as f64 / 1e9, "GB"),
    };
    if value < 10.0 {
        format!("{value:.1} {unit}")
    } else {
        format!("{value:.0} {unit}")
    }
}

/// How a search used the blocks of `halves`: how many it searched and tested, and the correction
/// of the p-value when it tested the blocks it searched.
pub(crate) fn describe_split(
    halves: &Halves,
    split: Split,
    seed: u64,
    ln_correction: f64,
) -> String {
    let tested = halves.test().len();
    if split == Split::None {
        format!(
            "{tested} blocks, all searched and tested; p-value corrected for {} functions",
            describe_count(ln_correction)
        )
    } else {
        let searched = halves.search().len();
        let seed = if split == Split::Random {
            format!(", seed {seed}")
        } else {
            String::new()
        };
        format!(
            "{} blocks: {searched} searched, {tested} tested ({} split{seed})",
            searched + tested,
            split.name()
        )
    }
}

/// How many tested blocks have one of the values the distinguisher selects, against how many
/// are expected.
pub(crate) fn selected_counts(eval: &Evaluation, hist: &Histogram) -> String {
    let total: usize = eval.bins.iter().sum();
    let expected = total as f64 * hist.best_division as f64 / eval.bins.len() as f64;
    format!(
        "{} of {total} blocks, expected {expected:.0} (z = {:.1})",
        eval.count, eval.z_score
    )
}

/// Histograms with more values than this show only `HISTOGRAM_END_ROWS` at each end, unless
/// `--detailed`.
const HISTOGRAM_MAX_ROWS: usize = 16;
const HISTOGRAM_END_ROWS: usize = 6;

/// Prints the histogram of `hist` on the tested blocks, its z-score and its p-value. Each row
/// has a value of the bits, under their names, a bar for the number of blocks with it, and how
/// much more or less often than expected it occurs. Only the first and last rows of a long
/// histogram, unless `all_rows`.
pub(crate) fn print_histogram(eval: &Evaluation, hist: &Histogram, all_rows: bool) {
    const WIDTH: usize = 80;
    let bins = &eval.bins;
    statusln!("The test flagged bits: {} as correlated in the {}-bit blocks", hist.bits.iter().map(|bit| format!("x{bit}")).collect::<Vec<_>>().join(", "), hist.block_size);
    statusln!("Histogram:");
    detailln!("(The discovered Boolean function returns 1 for values before the separator and 0 for values after the separator.)");
    let names: Vec<String> = hist.bits.iter().map(|bit| format!("x{bit}")).collect();
    let names_line = names.join(" ");
    // Guards the bar scaling: an all-zero histogram would otherwise divide by zero.
    let max = (*bins.iter().max().unwrap_or(&0)).max(1);
    let avg: f64 = bins.iter().sum::<usize>() as f64 / bins.len() as f64;
    let deviations: Vec<String> = bins
        .iter()
        .map(|&count| {
            let deviation = if avg > 0.0 {
                (count as f64 / avg - 1.0) * 100.0
            } else {
                0.0
            };
            // A deviation that rounds to zero has no sign.
            if (deviation * 10.0).round() == 0.0 {
                "0.0%".to_string()
            } else {
                format!("{deviation:+.1}%")
            }
        })
        .collect();
    let deviation_width = deviations.iter().map(|d| d.len()).max().unwrap_or(0);
    // Each row: the bit values, " | ", the bar, a space and the deviation.
    let bar_width = WIDTH.saturating_sub(names_line.len() + 3 + 1 + deviation_width);
    let avg_len = (avg as usize) * bar_width / max;
    let separator = "—".repeat(WIDTH);

    let label = "vs expected";
    let gap = WIDTH.saturating_sub(names_line.len() + label.len()).max(1);
    statusln!("{names_line}{}{label}", " ".repeat(gap));

    let n_values = hist.sorted_indices.len();
    let shown: Vec<usize> = if all_rows || n_values <= HISTOGRAM_MAX_ROWS {
        (0..n_values).collect()
    } else {
        (0..HISTOGRAM_END_ROWS)
            .chain(n_values - HISTOGRAM_END_ROWS..n_values)
            .collect()
    };
    let mut previous: Option<usize> = None;
    for &i in &shown {
        // The separator goes before row `best_division`, which is never the first.
        if let Some(previous) = previous.filter(|&previous| previous + 1 != i) {
            if hist.best_division == previous + 1 {
                statusln!("{separator}");
            }
            let among = if (previous + 2..i).contains(&hist.best_division) {
                ", the separator among them"
            } else {
                ""
            };
            statusln!(
                "... {} more values{among} (--detailed shows all) ...",
                i - previous - 1
            );
        }
        if i == hist.best_division {
            statusln!("{separator}");
        }

        let ind = hist.sorted_indices[i];
        let value: Vec<String> = names
            .iter()
            .enumerate()
            .map(|(j, name)| format!("{:>width$}", (ind >> j) & 1, width = name.len()))
            .collect();
        let bar_len = bins[ind] * bar_width / max;
        let above_avg = bins[ind] as f64 > avg;
        let split = if above_avg {
            avg_len.saturating_sub(1).min(bar_len)
        } else {
            bar_len
        };
        let base: String = "∎".repeat(split);
        let red: String = "∎".repeat(bar_len - split);
        let bar = if above_avg && i < hist.best_division {
            format!("{base}\x1b[31m{red}\x1b[0m")
        } else {
            format!("{base}{red}")
        };
        // Padded by hand: the colour codes would count in a format width.
        statusln!(
            "{} | {bar}{} {:>deviation_width$}",
            value.join(" "),
            " ".repeat(bar_width - bar_len),
            deviations[ind]
        );
        previous = Some(i);
    }

    detailln!("\nZ-score: {}", eval.z_score);
    statusln!("P-value: {}", p_value_text(eval.p_value));
    if eval.ln_correction > 0.0 {
        statusln!(
            "(Bonferroni-corrected for {} functions of {}, since the distinguisher was chosen on \
             the same data; uncorrected p-value {})",
            describe_count(eval.ln_correction),
            match hist.bits.len() {
                1 => "1 bit".to_string(),
                k => format!("up to {k} bits"),
            },
            p_value_text(eval.p_value_uncorrected)
        );
    }
}

/// `e^ln_count`, written out in full when it fits, else as a power of ten.
pub(crate) fn describe_count(ln_count: f64) -> String {
    let log10 = ln_count / std::f64::consts::LN_10;
    if log10 < 15.0 {
        format!("{:.0}", ln_count.exp())
    } else {
        format!("10^{log10:.1}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_number_formats() {
        assert_eq!(fmt_number(1.0), "1");
        assert_eq!(fmt_number(0.996), "1");
        assert_eq!(fmt_number(0.5), "0.5");
        assert_eq!(fmt_number(0.312), "0.31");
        assert_eq!(fmt_number(0.0618), "0.062");
        assert_eq!(fmt_number(0.00304), "0.003");
        assert_eq!(fmt_number(1e-4), "1e-4");
        assert_eq!(fmt_number(1e-4 / 9.0), "1.1e-5");
        assert_eq!(fmt_number(2.71e-11), "2.7e-11");
        assert_eq!(p_is(0.0), "p < 1e-300");
        assert_eq!(p_is(0.05), "p = 0.05");

        assert_eq!(fmt_duration(Duration::from_millis(52)), "0.05 s");
        assert_eq!(fmt_duration(Duration::from_secs_f64(25.15)), "25.1 s");
        assert_eq!(fmt_duration(Duration::from_secs(725)), "12 min 5 s");
        assert_eq!(fmt_duration(Duration::from_secs(7257)), "2 h 0 min");

        assert_eq!(fmt_size(5000), "5000 bytes");
        assert_eq!(fmt_size(8_000_000), "8.0 MB");
        assert_eq!(fmt_size(100_000_000), "100 MB");
        assert_eq!(fmt_size(1_000_000_000), "1.0 GB");
    }
}
