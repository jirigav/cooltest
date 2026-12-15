//! How the blocks are divided between the distinguisher search and its evaluation.

use crate::common::{statusln, whole_blocks, Res};
use clap::ValueEnum;
use rand::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Split {
    /// `none` for k up to 4, where it is the most sensitive mode, and `golden` for wider
    /// histograms, where the correction of `none` costs more than a split.
    #[default]
    #[serde(rename = "default")]
    Default,
    /// Search the first half of the blocks, test on the second half.
    #[serde(rename = "contiguous")]
    Contiguous,
    /// Divide the blocks by a fixed golden-ratio sequence, so that both halves span the whole
    /// input. Keeps the held-out test when the data change along the input, e.g. a counter fed
    /// to a weak function.
    #[serde(rename = "golden")]
    Golden,
    /// Divide the blocks into two halves at random, as if they were shuffled and then cut in
    /// half. `--seed` chooses the shuffle.
    #[serde(rename = "random")]
    Random,
    /// Search and test on all blocks, with the p-value Bonferroni-corrected for every function
    /// the search could have chosen. The most sensitive mode for small k.
    #[serde(rename = "none")]
    None,
}

/// Widest histogram for which `--split default` searches and tests on all blocks.
pub(crate) const DEFAULT_NO_SPLIT_MAX_K: usize = 4;

impl Split {
    /// The mode a `k`-bit search actually uses: `Default` becomes `None` or `Golden`, every other
    /// mode stays as it is.
    pub(crate) fn resolve(self, k: usize) -> Split {
        match self {
            Split::Default if k <= DEFAULT_NO_SPLIT_MAX_K => Split::None,
            Split::Default => Split::Golden,
            other => other,
        }
    }

    /// The name `--split` takes.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Split::Default => "default",
            Split::Contiguous => "contiguous",
            Split::Golden => "golden",
            Split::Random => "random",
            Split::None => "none",
        }
    }
}

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// Golden-ratio (Weyl) assignment: block `i` goes to the search when the top bit of
/// `i * 2^64 / phi` (mod 2^64) is clear.
///
/// The rule needs no seed, so the split is reproducible. Because the golden ratio is the number
/// worst approximated by fractions, the sequence is as evenly spread as a sequence can be: every
/// stretch of the input, and every residue class of the block index modulo a power of two, is
/// divided almost exactly in half. A counter in the data therefore cannot line up with the split,
/// as it does with contiguous halves (the top counter bit), even/odd blocks (the lowest bit) or
/// any other rule built from a few bits of the index.
#[cfg(test)]
pub(crate) fn golden_is_search(i: u64) -> bool {
    i.wrapping_mul(GOLDEN) >> 63 == 0
}

/// One bit per block, set for the blocks of the search: the golden-ratio assignment of
/// `golden_is_search`, computed incrementally.
fn golden_mask(n_blocks: usize) -> Vec<u64> {
    (0..n_blocks.div_ceil(64))
        .map(|w| {
            let first = w * 64;
            let mut x = (first as u64).wrapping_mul(GOLDEN);
            let mut word = 0;
            for e in 0..64.min(n_blocks - first) {
                word |= (!x >> 63) << e;
                x = x.wrapping_add(GOLDEN);
            }
            word
        })
        .collect()
}

/// One bit per block, set for exactly `n_blocks / 2` blocks chosen uniformly at random: the
/// search half of a random shuffle of the blocks.
///
/// Every block first gets an independent fair bit, which gives a uniformly random subset of a
/// random size. Single blocks, drawn uniformly from the larger side, are then moved across until
/// the sizes are right. A uniformly random subset of a given size stays uniformly random when a
/// uniformly random member is removed or a uniformly random non-member added, so the result is a
/// uniformly random subset of exactly `n_blocks / 2` blocks.
fn random_mask(n_blocks: usize, seed: u64) -> Vec<u64> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut mask: Vec<u64> = (0..n_blocks.div_ceil(64)).map(|_| rng.next_u64()).collect();
    if !n_blocks.is_multiple_of(64) {
        *mask.last_mut().unwrap() &= (1 << (n_blocks % 64)) - 1;
    }
    let target = n_blocks / 2;
    let mut count: usize = mask.iter().map(|w| w.count_ones() as usize).sum();
    while count != target {
        let i = ((rng.next_u64() as u128 * n_blocks as u128) >> 64) as usize;
        let (word, bit) = (&mut mask[i / 64], 1u64 << (i % 64));
        let searched = *word & bit != 0;
        if count > target && searched {
            *word &= !bit;
            count -= 1;
        } else if count < target && !searched {
            *word |= bit;
            count += 1;
        }
    }
    mask
}

/// Bits of word `w` of `mask` that select a block: those equal to `value`, within the first
/// `n_blocks` blocks.
fn selected_bits(mask: &[u64], value: bool, w: usize, n_blocks: usize) -> u64 {
    let bits = if value { mask[w] } else { !mask[w] };
    let in_word = n_blocks - w * 64;
    if in_word < 64 {
        bits & ((1 << in_word) - 1)
    } else {
        bits
    }
}

/// A selection of the whole blocks of an input, in input order, without a copy of them.
#[derive(Clone, Copy)]
pub(crate) struct Blocks<'a> {
    /// The input, cut to whole blocks.
    data: &'a [u8],
    block_bytes: usize,
    /// `None` selects every block; `Some((mask, value))` selects block `i` when bit `i` of `mask`
    /// equals `value`.
    mask: Option<(&'a [u64], bool)>,
    len: usize,
}

impl<'a> Blocks<'a> {
    /// Every whole `block_size`-bit block of `data`; a trailing partial block is left out.
    pub(crate) fn all(data: &'a [u8], block_size: usize) -> Blocks<'a> {
        let block_bytes = block_size / 8;
        let len = data.len() / block_bytes;
        Blocks {
            data: &data[..len * block_bytes],
            block_bytes,
            mask: None,
            len,
        }
    }

    /// The blocks of `data` (whole blocks only) whose bit in `mask` equals `value`.
    fn masked(data: &'a [u8], block_bytes: usize, mask: &'a [u64], value: bool) -> Blocks<'a> {
        let n_blocks = data.len() / block_bytes;
        debug_assert_eq!(mask.len(), n_blocks.div_ceil(64));
        let ones: usize = (0..mask.len())
            .map(|w| selected_bits(mask, true, w, n_blocks).count_ones() as usize)
            .sum();
        Blocks {
            data,
            block_bytes,
            mask: Some((mask, value)),
            len: if value { ones } else { n_blocks - ones },
        }
    }

    pub(crate) fn block_size(&self) -> usize {
        self.block_bytes * 8
    }

    /// Number of selected blocks.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// The selected blocks as one slice, when they are consecutive in the input.
    pub(crate) fn contiguous(&self) -> Option<&'a [u8]> {
        self.mask.is_none().then_some(self.data)
    }

    /// Block `i` of the input.
    pub(crate) fn input_block(&self, i: usize) -> &'a [u8] {
        &self.data[i * self.block_bytes..(i + 1) * self.block_bytes]
    }

    /// Input positions of the selected blocks, in order, from input position `from` on.
    pub(crate) fn positions_from(&self, from: usize) -> Positions<'a> {
        let n_blocks = self.data.len() / self.block_bytes;
        let (word, bits) = match self.mask {
            Some((mask, value)) if from / 64 < mask.len() => (
                from / 64,
                selected_bits(mask, value, from / 64, n_blocks) & (u64::MAX << (from % 64)),
            ),
            Some((mask, _)) => (mask.len(), 0),
            None => (0, 0),
        };
        Positions {
            mask: self.mask,
            n_blocks,
            next: from,
            word,
            bits,
        }
    }

    /// The selected blocks, in order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = &'a [u8]> + 'a {
        let blocks = *self;
        self.positions_from(0).map(move |i| blocks.input_block(i))
    }

    /// Input positions of selected blocks number 0, `step`, `2 * step`, ...
    pub(crate) fn every(&self, step: usize) -> Vec<usize> {
        let Some((mask, value)) = self.mask else {
            return (0..self.len).step_by(step).collect();
        };
        let n_blocks = self.data.len() / self.block_bytes;
        let mut out = Vec::with_capacity(self.len.div_ceil(step));
        // Selected blocks before word `w`, and the number of the next block to record.
        let mut seen = 0;
        let mut target = 0;
        for w in 0..mask.len() {
            let bits = selected_bits(mask, value, w, n_blocks);
            let here = bits.count_ones() as usize;
            while target < seen + here {
                let mut b = bits;
                for _ in 0..target - seen {
                    b &= b - 1;
                }
                out.push(w * 64 + b.trailing_zeros() as usize);
                target += step;
            }
            seen += here;
        }
        out
    }
}

/// Iterator over the input positions of selected blocks; see `Blocks::positions_from`.
pub(crate) struct Positions<'a> {
    mask: Option<(&'a [u64], bool)>,
    n_blocks: usize,
    /// Next position, when every block is selected.
    next: usize,
    /// Current mask word, and its selected bits not yet returned.
    word: usize,
    bits: u64,
}

impl Iterator for Positions<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        let Some((mask, value)) = self.mask else {
            let i = self.next;
            if i >= self.n_blocks {
                return None;
            }
            self.next += 1;
            return Some(i);
        };
        while self.bits == 0 {
            self.word += 1;
            if self.word >= mask.len() {
                self.word = mask.len();
                return None;
            }
            self.bits = selected_bits(mask, value, self.word, self.n_blocks);
        }
        let i = self.word * 64 + self.bits.trailing_zeros() as usize;
        self.bits &= self.bits - 1;
        Some(i)
    }
}

/// How the blocks are assigned.
enum Division {
    /// Blocks before this one are searched, the rest tested.
    At(usize),
    /// Every block is searched and tested.
    Shared,
    /// Blocks whose bit is set are searched, the rest tested.
    Mask(Vec<u64>),
}

/// Whole blocks of the input, divided between the search and the test.
pub(crate) struct Halves<'a> {
    data: &'a [u8],
    block_bytes: usize,
    division: Division,
}

impl Halves<'_> {
    /// Blocks the distinguisher is searched on.
    pub(crate) fn search(&self) -> Blocks<'_> {
        self.part(true)
    }

    /// Blocks the distinguisher is tested on.
    pub(crate) fn test(&self) -> Blocks<'_> {
        self.part(false)
    }

    fn part(&self, search: bool) -> Blocks<'_> {
        let block_size = self.block_bytes * 8;
        match &self.division {
            Division::At(mid) if search => {
                Blocks::all(&self.data[..mid * self.block_bytes], block_size)
            }
            Division::At(mid) => Blocks::all(&self.data[mid * self.block_bytes..], block_size),
            Division::Shared => Blocks::all(self.data, block_size),
            Division::Mask(mask) => Blocks::masked(self.data, self.block_bytes, mask, search),
        }
    }
}

/// Truncates `raw` to whole blocks and divides them as `split` says. `split` must already be
/// resolved for the search's `k`; `seed` is used by `Split::Random` only.
///
/// No split copies the data: the golden-ratio and random splits keep one bit per block saying
/// which half it belongs to.
pub(crate) fn split_blocks(
    raw: &[u8],
    block_size: usize,
    split: Split,
    seed: u64,
) -> Res<Halves<'_>> {
    let all = whole_blocks(raw, block_size)?;
    let block_bytes = block_size / 8;
    let n_blocks = all.len() / block_bytes;
    let division = match split {
        Split::Contiguous => Division::At(n_blocks / 2),
        Split::None => Division::Shared,
        Split::Golden | Split::Random => {
            let mask = if split == Split::Golden {
                golden_mask(n_blocks)
            } else {
                random_mask(n_blocks, seed)
            };
            let searched: usize = mask.iter().map(|w| w.count_ones() as usize).sum();
            let what = if split == Split::Golden {
                "Golden-ratio split".to_string()
            } else {
                format!("Random split (seed {seed})")
            };
            statusln!(
                "{what}: {searched} blocks for the search, {} for the test.",
                n_blocks - searched
            );
            Division::Mask(mask)
        }
        Split::Default => unreachable!("--split default must be resolved for k first"),
    };
    Ok(Halves {
        data: all,
        block_bytes,
        division,
    })
}

/// Boolean functions of `j` variables that depend on all `j` of them (OEIS A000371), exact up to
/// `j = 5`.
const ESSENTIAL: [f64; 6] = [2.0, 2.0, 10.0, 218.0, 64594.0, 4294642034.0];

fn ln_choose(n: usize, j: usize) -> f64 {
    (0..j)
        .map(|t| ((n - t) as f64).ln() - ((t + 1) as f64).ln())
        .sum()
}

/// Natural log of the number of distinct non-constant Boolean functions of at most `k` of the
/// `n` bits of a block: `sum_j C(n, j) * D(j)`, where `D(j)` counts the functions of `j` variables
/// that depend on all of them.
///
/// A search over `k`-bit histograms tries exactly these functions: for each number of bins, the
/// top bins by count are the largest-count set of bins of that size, so the best division of the
/// sorted histogram is the best of all functions of those `k` bits. Without a held-out test, the
/// p-value of the chosen function is therefore multiplied by this number (Bonferroni). For
/// `j > 5`, `2^(2^j)` stands in for `D(j)`, which only makes the correction more conservative.
pub(crate) fn ln_family_size(n: usize, k: usize) -> f64 {
    let terms: Vec<f64> = (1..=k.min(n))
        .map(|j| {
            let ln_d = match ESSENTIAL.get(j) {
                Some(d) => d.ln(),
                None => (1u64 << j) as f64 * std::f64::consts::LN_2,
            };
            ln_choose(n, j) + ln_d
        })
        .collect();
    let max = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    max + terms.iter().map(|t| (t - max).exp()).sum::<f64>().ln()
}

/// Natural log of the Bonferroni factor for a `k`-bit search over `n`-bit blocks divided as
/// `split`: the family size without a split, and 0 when the test runs on held-out blocks.
pub(crate) fn ln_correction(split: Split, n: usize, k: usize) -> f64 {
    match split.resolve(k) {
        Split::None => ln_family_size(n, k),
        _ => 0.0,
    }
}

/// `p` multiplied by `e^ln_factor`, capped at 1.
pub(crate) fn bonferroni(p: f64, ln_factor: f64) -> f64 {
    if p <= 0.0 || ln_factor == 0.0 {
        return p;
    }
    (p.ln() + ln_factor).exp().min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::random_bytes;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * b.abs().max(1.0)
    }

    #[test]
    fn test_family_size() {
        // With k = n the family is every non-constant function of the block: 2^(2^n) - 2.
        assert!(close(ln_family_size(1, 1), 2f64.ln()));
        assert!(close(ln_family_size(2, 2), 14f64.ln()));
        assert!(close(ln_family_size(3, 3), 254f64.ln()));
        assert!(close(ln_family_size(4, 4), 65534f64.ln()));
        assert!(close(ln_family_size(5, 5), 4294967294f64.ln()));
        // Single bits and their negations.
        assert!(close(ln_family_size(128, 1), 256f64.ln()));
        // Default configuration: 128 * 2 + C(128, 2) * 10.
        assert!(close(ln_family_size(128, 2), 81536f64.ln()));
        assert!(close(
            ln_family_size(128, 3),
            (81536.0 + 341376.0 * 218.0f64).ln()
        ));
        // Wide histograms stay finite instead of overflowing.
        assert!(ln_family_size(8, 8).is_finite());
        assert!(ln_family_size(64, 20).is_finite());
    }

    #[test]
    fn test_bonferroni() {
        assert_eq!(bonferroni(0.0, 10.0), 0.0);
        assert_eq!(bonferroni(0.3, 0.0), 0.3);
        assert!(close(bonferroni(1e-9, 81536f64.ln()), 81536e-9));
        assert_eq!(bonferroni(0.01, 1000f64.ln()), 1.0);
        // Factors far beyond f64 still give a usable answer.
        assert!(bonferroni(1e-300, 1000.0) == 1.0);
    }

    #[test]
    fn test_default_split_resolves_by_k() {
        for k in 1..=4 {
            assert_eq!(Split::Default.resolve(k), Split::None, "k = {k}");
            assert_eq!(
                ln_correction(Split::Default, 128, k),
                ln_family_size(128, k)
            );
        }
        for k in [5, 6, 8, 20] {
            assert_eq!(Split::Default.resolve(k), Split::Golden, "k = {k}");
            assert_eq!(ln_correction(Split::Default, 128, k), 0.0);
        }
        for split in [Split::Contiguous, Split::Golden, Split::Random, Split::None] {
            assert_eq!(split.resolve(2), split);
            assert_eq!(split.resolve(8), split);
        }
        assert_eq!(Split::default(), Split::Default);
        for split in [
            Split::Default,
            Split::Contiguous,
            Split::Golden,
            Split::Random,
            Split::None,
        ] {
            assert_eq!(
                serde_json::to_value(split).unwrap(),
                serde_json::json!(split.name())
            );
            assert_eq!(Split::from_str(split.name(), false).unwrap(), split);
        }
    }

    #[test]
    fn test_golden_split_is_balanced() {
        // Every counter bit, and the position in the input, must be split evenly between the
        // halves; contiguous halves and even/odd blocks each put one bit entirely on one side.
        let n = 1u64 << 16;
        let search: Vec<u64> = (0..n).filter(|i| golden_is_search(*i)).collect();
        assert!((search.len() as i64 - (n / 2) as i64).abs() <= 2);
        for bit in 0..16 {
            let ones = search.iter().filter(|i| (*i >> bit) & 1 == 1).count() as f64;
            assert!(
                (ones / search.len() as f64 - 0.5).abs() < 0.002,
                "bit {bit}"
            );
        }
    }

    #[test]
    fn test_golden_mask_matches_rule() {
        for n in [1, 2, 63, 64, 65, 1000, 4097] {
            let mask = golden_mask(n);
            assert_eq!(mask.len(), n.div_ceil(64));
            for i in 0..mask.len() * 64 {
                let bit = (mask[i / 64] >> (i % 64)) & 1 == 1;
                assert_eq!(bit, i < n && golden_is_search(i as u64), "n={n} i={i}");
            }
        }
    }

    #[test]
    fn test_random_mask() {
        for n in [2, 3, 63, 64, 65, 1000, 4097, 100_000] {
            for seed in [0, 1, 77] {
                let mask = random_mask(n, seed);
                assert_eq!(mask.len(), n.div_ceil(64));
                let ones: usize = mask.iter().map(|w| w.count_ones() as usize).sum();
                assert_eq!(ones, n / 2, "n={n} seed={seed}");
                if n % 64 != 0 {
                    assert_eq!(mask[mask.len() - 1] >> (n % 64), 0, "bits past the end");
                }
                assert_eq!(mask, random_mask(n, seed), "not reproducible");
            }
        }
        // Different seeds give different splits.
        assert_ne!(random_mask(1000, 0), random_mask(1000, 1));

        // Every block is equally likely to be searched, wherever it is in the input. Over 400
        // seeds, a block is searched 200 +- 10 times (sd); check the extremes and the spread.
        let n = 1000;
        let mut searched = vec![0usize; n];
        for seed in 0..400 {
            let mask = random_mask(n, seed);
            for (i, s) in searched.iter_mut().enumerate() {
                *s += ((mask[i / 64] >> (i % 64)) & 1) as usize;
            }
        }
        assert!(searched.iter().all(|s| (140..=260).contains(s)));
        let first: usize = searched[..n / 2].iter().sum();
        assert!((first as f64 / (200.0 * n as f64 / 2.0) - 1.0).abs() < 0.01);
    }

    fn expect_blocks(got: Blocks, expected: &[&[u8]], what: &str) {
        assert_eq!(got.len(), expected.len(), "{what}: len");
        let blocks: Vec<&[u8]> = got.iter().collect();
        assert_eq!(blocks, expected, "{what}: blocks");
    }

    #[test]
    fn test_split_blocks() {
        let raw = random_bytes(1000 * 16 + 7, 1);
        let all = &raw[..1000 * 16];
        let blocks: Vec<&[u8]> = all.chunks_exact(16).collect();

        let contiguous = split_blocks(&raw, 128, Split::Contiguous, 0).unwrap();
        assert_eq!(contiguous.search().contiguous(), Some(&all[..500 * 16]));
        assert_eq!(contiguous.test().contiguous(), Some(&all[500 * 16..]));
        expect_blocks(contiguous.search(), &blocks[..500], "contiguous search");
        expect_blocks(contiguous.test(), &blocks[500..], "contiguous test");
        // Odd block count: the extra block goes to the testing half.
        let odd = split_blocks(&raw[..15 * 16], 128, Split::Contiguous, 0).unwrap();
        assert_eq!((odd.search().len(), odd.test().len()), (7, 8));

        let none = split_blocks(&raw, 128, Split::None, 0).unwrap();
        assert_eq!(none.search().contiguous(), Some(all));
        assert_eq!(none.test().contiguous(), Some(all));

        // The golden split is a reproducible partition of the blocks, in order.
        let golden = split_blocks(&raw, 128, Split::Golden, 0).unwrap();
        let (search, test): (Vec<usize>, Vec<usize>) =
            (0..1000).partition(|i| golden_is_search(*i as u64));
        let pick = |ix: &[usize]| ix.iter().map(|i| blocks[*i]).collect::<Vec<_>>();
        expect_blocks(golden.search(), &pick(&search), "golden search");
        expect_blocks(golden.test(), &pick(&test), "golden test");
        assert!((search.len() as i64 - 500).abs() <= 2);

        // The random split: exactly half the blocks, every block on exactly one side.
        let random = split_blocks(&raw, 128, Split::Random, 9).unwrap();
        assert_eq!(random.search().len(), 500);
        assert_eq!(random.test().len(), 500);
        let mut seen: Vec<&[u8]> = random.search().iter().chain(random.test().iter()).collect();
        seen.sort();
        let mut expected = blocks.clone();
        expected.sort();
        assert_eq!(seen, expected);
        let again = split_blocks(&raw, 128, Split::Random, 9).unwrap();
        assert!(random.search().iter().eq(again.search().iter()));
        let other = split_blocks(&raw, 128, Split::Random, 10).unwrap();
        assert!(!random.search().iter().eq(other.search().iter()));

        assert!(split_blocks(&raw[..16], 128, Split::Golden, 0).is_err());
        assert!(split_blocks(&raw[..16], 128, Split::Random, 0).is_err());
    }

    #[test]
    fn test_blocks_positions_and_every() {
        for n in [2, 63, 64, 65, 130, 1000] {
            let raw = random_bytes(n * 2, n as u64);
            for split in [Split::Golden, Split::Random] {
                let halves = split_blocks(&raw, 16, split, 3).unwrap();
                for part in [halves.search(), halves.test()] {
                    let positions: Vec<usize> = part.positions_from(0).collect();
                    assert_eq!(positions.len(), part.len());
                    assert!(positions.windows(2).all(|w| w[0] < w[1]));
                    for from in [0, 1, 63, 64, 65, n - 1, n, n + 70] {
                        let tail: Vec<usize> = part.positions_from(from).collect();
                        let expected: Vec<usize> =
                            positions.iter().copied().filter(|p| *p >= from).collect();
                        assert_eq!(tail, expected, "n={n} {split:?} from={from}");
                    }
                    for step in [1, 3, 64, 128, 1000] {
                        let expected: Vec<usize> =
                            positions.iter().copied().step_by(step).collect();
                        assert_eq!(part.every(step), expected, "n={n} {split:?} step={step}");
                    }
                }
            }
        }
    }
}
