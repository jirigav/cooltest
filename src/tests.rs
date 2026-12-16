//! End-to-end tests: search, evaluation, and serialisation together, on data whose answer is known
//! in advance.
//!
//! These are statistical assertions, not exact ones. They are calibrated so that a correct
//! implementation fails with probability well under 1e-3; a failure here means the tool's verdicts
//! have moved, not that a threshold needs nudging.

use crate::bottomup::{bottomup, Histogram};
use crate::common::whole_blocks;
use crate::results::evaluate_histogram;
use crate::split::{ln_correction, split_blocks, Blocks, Split};
use rand::prelude::*;

const ALPHA: f64 = 0.0001;
const DATA_LEN: usize = 1 << 20;

fn search_and_evaluate(
    raw: &[u8],
    block_size: usize,
    k: usize,
    threads: usize,
) -> (Histogram, f64) {
    let halves = split_blocks(raw, block_size, Split::Contiguous, 0).unwrap();
    let hist = bottomup(halves.search(), k, threads).unwrap();
    let p_value = evaluate_histogram(&hist, halves.test(), 0.0).p_value;
    (hist, p_value)
}

/// `n` reproducible pseudo-random bytes, for the unit tests of every module.
pub(crate) fn random_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut dst = vec![0u8; n];
    SmallRng::seed_from_u64(seed).fill_bytes(&mut dst);
    dst
}

/// Calibration. Data from a generator that passes the standard batteries must not be rejected.
/// A failure here is a false positive: non-randomness reported where there is none.
#[test]
fn test_random_data_is_not_rejected() {
    for seed in [1_u64, 2, 3, 12345, 0xDEAD_BEEF] {
        let raw = random_bytes(DATA_LEN, seed);
        let (_, p_value) = search_and_evaluate(&raw, 128, 2, 1);
        assert!(
            p_value >= ALPHA,
            "false positive on splitmix64 seed {seed}: p = {p_value:e}"
        );
    }
}

/// Power. An injected dependency between two bits must be found, and rejected decisively.
#[test]
fn test_biased_data_is_rejected() {
    let block_size = 128;
    let mut raw = random_bytes(DATA_LEN, 99);
    // Force bit 3 == bit 7 in every block. Both live in byte 0, at offsets 4 and 0.
    for block in raw.chunks_exact_mut(block_size / 8) {
        block[0] = (block[0] & !0x10) | ((block[0] & 0x01) << 4);
    }

    let (hist, p_value) = search_and_evaluate(&raw, block_size, 2, 1);
    assert!(p_value < ALPHA, "missed the injected bias: p = {p_value:e}");
    assert_eq!(hist.bits, vec![3, 7], "recovered the wrong bit pair");
    // The two bits agree in every block, so the selected half of the histogram holds everything.
    assert_eq!(hist.best_division, 2);
}

/// A bias that only shows up at one block size must not be masked by testing at another. Here the
/// dependency spans a 64-bit period, so a 128-bit block sees it and an 8-bit block cannot.
#[test]
fn test_bias_found_at_the_matching_block_size() {
    let mut raw = random_bytes(DATA_LEN, 4242);
    for block in raw.chunks_exact_mut(8) {
        block[0] = (block[0] & !0x10) | ((block[0] & 0x01) << 4);
    }

    let (_, p_value) = search_and_evaluate(&raw, 64, 2, 1);
    assert!(
        p_value < ALPHA,
        "missed the bias at block size 64: {p_value:e}"
    );
}

/// One thread and several must agree on the distinguisher and therefore on the verdict.
#[test]
fn test_search_paths_agree_end_to_end() {
    let raw = random_bytes(DATA_LEN, 7);

    let (sequential, p_sequential) = search_and_evaluate(&raw, 64, 2, 1);
    let (parallel, p_parallel) = search_and_evaluate(&raw, 64, 2, 4);

    assert_eq!(sequential.bits, parallel.bits);
    assert_eq!(sequential.best_division, parallel.best_division);
    assert_eq!(sequential.sorted_indices, parallel.sorted_indices);
    assert_eq!(p_sequential, p_parallel);
}

/// A distinguisher has to survive the round trip that `--json` and `evaluate` perform. `z_score` is
/// deliberately not serialised, so the remaining fields must be enough to evaluate on fresh data.
#[test]
fn test_json_round_trip() {
    let raw = random_bytes(DATA_LEN, 55);
    let (hist, _) = search_and_evaluate(&raw, 64, 2, 1);

    let encoded = serde_json::to_string(&hist).unwrap();
    let loaded: Histogram = serde_json::from_str(&encoded).unwrap();
    loaded.validate().unwrap();

    assert_eq!(loaded.bits, hist.bits);
    assert_eq!(loaded.best_division, hist.best_division);
    assert_eq!(loaded.sorted_indices, hist.sorted_indices);
    assert_eq!(loaded.block_size, hist.block_size);

    let fresh = random_bytes(DATA_LEN, 56);
    let data = whole_blocks(&fresh, loaded.block_size).unwrap();
    let data = Blocks::all(data, loaded.block_size);
    assert_eq!(
        evaluate_histogram(&loaded, data, 0.0).p_value,
        evaluate_histogram(&hist, data, 0.0).p_value
    );
}

/// Inputs that used to panic must now produce errors.
#[test]
fn test_degenerate_inputs_are_errors_not_panics() {
    let raw = random_bytes(1024, 3);

    // Fewer than two blocks: nothing to split into training and testing halves.
    assert!(split_blocks(&raw[..16], 256, Split::Contiguous, 0).is_err());
    assert!(split_blocks(&[], 8, Split::Contiguous, 0).is_err());

    // More selected bits than the block has.
    assert!(bottomup(Blocks::all(&raw, 8), 9, 1).is_err());
    assert!(bottomup(Blocks::all(&raw, 8), 9, 2).is_err());

    // A distinguisher wider than the data it is evaluated on is still well-formed.
    let (hist, _) = search_and_evaluate(&raw, 64, 2, 1);
    hist.validate().unwrap();
}

/// Every distinguisher the search can return must be evaluable, including on data that produces a
/// completely flat histogram.
#[test]
fn test_constant_data_produces_a_usable_distinguisher() {
    let raw = vec![0_u8; 4096];
    let (hist, p_value) = search_and_evaluate(&raw, 64, 2, 1);

    hist.validate().unwrap();
    assert!(hist.best_division >= 1);
    // All-zero blocks are maximally non-random: every block lands in the same bin.
    assert!(
        p_value < ALPHA,
        "constant data was not rejected: {p_value:e}"
    );
}

/// Searches and evaluates the way `main` does for a given split mode.
fn run_split(raw: &[u8], block_size: usize, k: usize, split: Split) -> (Histogram, f64) {
    let split = split.resolve(k);
    let halves = split_blocks(raw, block_size, split, 0).unwrap();
    let hist = bottomup(halves.search(), k, 1).unwrap();
    let ln = ln_correction(split, block_size, k);
    let p_value = evaluate_histogram(&hist, halves.test(), ln).p_value;
    (hist, p_value)
}

/// The modes that divide the blocks between search and test, and those that do not.
const ALL_SPLITS: [Split; 5] = [
    Split::Default,
    Split::Contiguous,
    Split::Golden,
    Split::Random,
    Split::None,
];

/// Calibration of the new split modes: random data must not be rejected.
#[test]
fn test_split_modes_do_not_reject_random_data() {
    for seed in [1_u64, 2, 3] {
        let raw = random_bytes(DATA_LEN, seed);
        for split in ALL_SPLITS {
            let (_, p_value) = run_split(&raw, 128, 2, split);
            assert!(
                p_value >= ALPHA,
                "false positive with {split:?} on seed {seed}: p = {p_value:e}"
            );
        }
    }
}

/// Power of the new split modes on the injected dependency of `test_biased_data_is_rejected`.
#[test]
fn test_split_modes_reject_biased_data() {
    let block_size = 128;
    let mut raw = random_bytes(DATA_LEN, 99);
    for block in raw.chunks_exact_mut(block_size / 8) {
        block[0] = (block[0] & !0x10) | ((block[0] & 0x01) << 4);
    }
    for split in ALL_SPLITS {
        let (hist, p_value) = run_split(&raw, block_size, 2, split);
        assert!(
            p_value < ALPHA,
            "{split:?} missed the injected bias: p = {p_value:e}"
        );
        assert_eq!(
            hist.bits,
            vec![3, 7],
            "{split:?} recovered the wrong bit pair"
        );
    }
}

/// The failure the golden split exists for: data whose structure changes along the input, as when
/// a counter feeds a weak function and a high counter bit flips halfway through. Contiguous halves
/// learn the first half's dependency and test it on the second half, where it no longer holds.
#[test]
fn test_golden_split_survives_a_change_along_the_input() {
    let block_size = 64;
    let n = DATA_LEN / 8;
    let mut raw = random_bytes(DATA_LEN, 5);
    for (i, block) in raw.chunks_exact_mut(8).enumerate() {
        if block[1] & 0x0F == 0 {
            continue; // leave a sixteenth of the blocks alone
        }
        // Bit 0 copies bit 1 in the first half and is simply set in the second.
        let bit0 = if i < n / 2 { (block[0] >> 6) & 1 } else { 1 };
        block[0] = (block[0] & 0x7F) | (bit0 << 7);
    }
    let (hist, p_contiguous) = run_split(&raw, block_size, 2, Split::Contiguous);
    assert_eq!(hist.bits, vec![0, 1]);
    assert!(
        p_contiguous >= ALPHA,
        "contiguous halves should miss it: p = {p_contiguous:e}"
    );
    for split in [Split::Default, Split::Golden, Split::Random, Split::None] {
        let (_, p_value) = run_split(&raw, block_size, 2, split);
        assert!(
            p_value < ALPHA,
            "{split:?} missed the change: p = {p_value:e}"
        );
    }
}

/// The golden-ratio and random splits read their blocks in place. Searching and testing them must
/// give exactly what searching and testing copies of the two halves gives, as the golden split did
/// when it copied the input.
#[test]
fn test_split_in_place_matches_copies() {
    let block_size = 64;
    let mut raw = random_bytes(DATA_LEN + 5, 31);
    for block in raw.chunks_exact_mut(8).step_by(3) {
        block[2] |= 0x81;
    }
    for split in [Split::Golden, Split::Random] {
        for k in [2, 3] {
            let halves = split_blocks(&raw, block_size, split, 4).unwrap();
            let search: Vec<u8> = halves.search().iter().flatten().copied().collect();
            let test: Vec<u8> = halves.test().iter().flatten().copied().collect();
            for threads in [1, 3] {
                let hist = bottomup(halves.search(), k, threads).unwrap();
                let copy = bottomup(Blocks::all(&search, block_size), k, threads).unwrap();
                assert_eq!(hist.bits, copy.bits, "{split:?} k={k}");
                assert_eq!(hist.sorted_indices, copy.sorted_indices, "{split:?} k={k}");
                assert_eq!(hist.z_score, copy.z_score, "{split:?} k={k}");
                let eval = evaluate_histogram(&hist, halves.test(), 0.0);
                let eval_copy = evaluate_histogram(&hist, Blocks::all(&test, block_size), 0.0);
                assert_eq!(eval.bins, eval_copy.bins, "{split:?} k={k}");
                assert_eq!(eval.p_value, eval_copy.p_value, "{split:?} k={k}");
            }
        }
    }
}

/// `--split default` is `none` up to k = 4, and `golden` above it, where a split is stronger.
#[test]
fn test_default_split_matches_the_mode_it_resolves_to() {
    let raw = random_bytes(DATA_LEN, 12);
    for (block_size, k, expected) in [
        (128, 2, Split::None),
        (32, 4, Split::None),
        (8, 6, Split::Golden),
    ] {
        let (hist, p_value) = run_split(&raw, block_size, k, Split::Default);
        let (hist_expected, p_expected) = run_split(&raw, block_size, k, expected);
        assert_eq!(hist.bits, hist_expected.bits, "b={block_size} k={k}");
        assert_eq!(p_value, p_expected, "b={block_size} k={k}");
    }
}

/// Without a split the p-value is the single function's p-value times the number of functions.
#[test]
fn test_no_split_p_value_is_bonferroni_corrected() {
    let raw = random_bytes(1 << 16, 8);
    let halves = split_blocks(&raw, 128, Split::None, 0).unwrap();
    let hist = bottomup(halves.search(), 2, 1).unwrap();
    let raw_p = evaluate_histogram(&hist, halves.test(), 0.0).p_value;
    let eval = evaluate_histogram(&hist, halves.test(), ln_correction(Split::None, 128, 2));
    assert_eq!(eval.p_value_uncorrected, raw_p);
    let expected = (raw_p * 81536.0).min(1.0);
    assert!((eval.p_value - expected).abs() <= 1e-12 * expected.max(1e-300));
}

/// `evaluate-distinguisher` reads the whole `-j` output as well as its `dis` part alone.
#[test]
fn test_parse_distinguisher() {
    let dis = r#"{"bits": [0, 3], "sorted_indices": [2, 3, 1, 0], "best_division": 2, "block_size": 128}"#;
    let output = format!(r#"{{"command": "search", "result": "random", "dis": {dis}}}"#);
    for json in [dis, &output] {
        let hist = crate::parse_distinguisher(json).unwrap();
        assert_eq!(hist.bits, [0, 3]);
        assert_eq!(hist.block_size, 128);
    }
    assert!(crate::parse_distinguisher(r#"{"dis": {"bits": []}}"#).is_err());
    assert!(crate::parse_distinguisher("not json").is_err());
}
