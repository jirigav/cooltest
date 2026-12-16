use crate::{
    bottomup::Histogram,
    common::{p_value, status, statusln, z_score, Common, Res},
    split::{bonferroni, Blocks, Split},
};
use serde::Serialize;
use serde_json::{json, Value};
use std::fs::File;
use std::io::Write;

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
    statusln!("{}", "-".repeat(80));
    statusln!("RESULTS:\n");
    print_histogram(&eval, hist);
    print_verdict(eval.p_value, common.alpha);
    let fields = histogram_json(hist, &eval, testing.len(), split);
    write_json(common, &command_json(command, args, rejected, fields))?;
    Ok(rejected)
}

/// Prints whether the p-value rejects the randomness hypothesis at `alpha`.
pub(crate) fn print_verdict(p_value: f64, alpha: f64) {
    if p_value >= alpha {
        statusln!(
            "As the p-value >= alpha {alpha:.0e}, the randomness hypothesis cannot be rejected."
        );
        statusln!("= CoolTest could not find statistically significant non-randomness.");
    } else {
        statusln!("As the p-value < alpha {alpha:.0e}, the randomness hypothesis is REJECTED.");
        statusln!("= Data is not random.");
    }
}

/// Prints the histogram of `hist` on the tested blocks, its z-score and its p-value.
pub(crate) fn print_histogram(eval: &Evaluation, hist: &Histogram) {
    let bins = &eval.bins;
    statusln!("Histogram(the discovered Boolean function returns 1 for values before the separator and 0 for values after the separator.):\n");
    // Calculate prefix width: "x{N} " per bit + "| [" + 1 digit per bit + "] | "
    let bits_prefix = hist
        .bits
        .iter()
        .map(|b| format!("x{} ", b))
        .collect::<String>();
    let prefix_width: usize = bits_prefix.len() + hist.bits.len() + 7;
    let bar_width = 80_usize.saturating_sub(prefix_width);
    // Guards the bar scaling: an all-zero histogram would otherwise divide by zero.
    let max = (*bins.iter().max().unwrap_or(&0)).max(1);
    let avg: f64 = bins.iter().sum::<usize>() as f64 / bins.len() as f64;
    let avg_len = (avg as usize) * bar_width / max;

    for (i, ind) in hist.sorted_indices.iter().enumerate() {
        status!("{bits_prefix}| [");

        let mut j = *ind;
        for _ in 0..hist.bits.len() {
            status!("{}", j % 2);
            j /= 2;
        }
        status!("] | ");

        let bar_len = bins[*ind] * bar_width / max;
        let above_avg = bins[*ind] as f64 > avg;
        let split = if above_avg {
            avg_len.saturating_sub(1).min(bar_len)
        } else {
            bar_len
        };
        let base: String = "∎".repeat(split);
        let red: String = "∎".repeat(bar_len - split);
        if above_avg && i < hist.best_division {
            statusln!("{base}\x1b[31m{red}\x1b[0m");
        } else {
            statusln!("{base}{red}");
        }

        if i + 1 == hist.best_division {
            statusln!("{}", "—".repeat(80));
        }
    }

    statusln!("\nZ-score: {}", eval.z_score);
    statusln!("P-value: {:.0e}", eval.p_value);
    if eval.ln_correction > 0.0 {
        statusln!(
            "(Bonferroni-corrected for {} functions of {}, since the distinguisher was chosen on \
             the same data; uncorrected p-value {:.0e})",
            describe_count(eval.ln_correction),
            match hist.bits.len() {
                1 => "1 bit".to_string(),
                k => format!("up to {k} bits"),
            },
            eval.p_value_uncorrected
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
