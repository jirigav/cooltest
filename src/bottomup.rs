use indicatif::ProgressBar;
use rayon::prelude::*;
use std::cmp::Ordering;

use crate::bitslice::{and_into, and_popcount, popcount, transform_data, Data};
use crate::common::{bits_block_eval, new_progress_bar, statusln, Res, MAX_K};
use crate::split::Blocks;
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Histogram {
    pub(crate) bits: Vec<usize>,
    pub(crate) sorted_indices: Vec<usize>,
    pub(crate) best_division: usize,
    #[serde(skip_serializing, default)]
    pub(crate) z_score: f64,
    pub(crate) block_size: usize,
}

impl Histogram {
    pub(crate) fn from_bins(bits: Vec<usize>, bins: &[usize], block_size: usize) -> Histogram {
        debug_assert_eq!(bins.len(), 1 << bits.len());
        let mut indices: Vec<usize> = (0..bins.len()).collect();
        indices.sort_by(|a, b| bins[*b].cmp(&bins[*a]));
        let sorted: Vec<u64> = indices.iter().map(|&i| bins[i] as u64).collect();
        let scorer = Scorer::new(bits.len(), bins.iter().sum());
        let (best_division, z_score) = scorer.best_division(&sorted);
        Histogram {
            bits,
            sorted_indices: indices,
            best_division,
            z_score,
            block_size,
        }
    }

    /// Rejects distinguishers that would index out of bounds during evaluation. Needed because a
    /// `Histogram` can arrive from a user-supplied JSON file rather than from the search.
    pub(crate) fn validate(&self) -> Res<()> {
        if self.block_size == 0 || !self.block_size.is_multiple_of(8) {
            return Err(format!("invalid block size {} in distinguisher", self.block_size).into());
        }
        if self.bits.is_empty() || self.bits.len() > MAX_K {
            return Err(format!(
                "distinguisher must select between 1 and {MAX_K} bits, got {}",
                self.bits.len()
            )
            .into());
        }
        if self.bits.windows(2).any(|w| w[0] >= w[1]) {
            return Err("distinguisher bits must be strictly increasing".into());
        }
        if let Some(bit) = self.bits.iter().find(|b| **b >= self.block_size) {
            return Err(format!(
                "distinguisher selects bit {bit}, outside a {}-bit block",
                self.block_size
            )
            .into());
        }
        let n_bins = 1_usize << self.bits.len();
        if self.sorted_indices.len() != n_bins {
            return Err(format!(
                "distinguisher has {} sorted indices, expected {n_bins}",
                self.sorted_indices.len()
            )
            .into());
        }
        let mut seen = vec![false; n_bins];
        for i in &self.sorted_indices {
            if *i >= n_bins || std::mem::replace(&mut seen[*i], true) {
                return Err(
                    "distinguisher sorted indices are not a permutation of the bins".into(),
                );
            }
        }
        if self.best_division == 0 || self.best_division >= n_bins {
            return Err(format!(
                "distinguisher division {} must be between 1 and {}",
                self.best_division,
                n_bins - 1
            )
            .into());
        }
        Ok(())
    }

    /// Counts how many of `blocks` fall in the selected bins, and in every bin.
    pub(crate) fn evaluate(&self, blocks: Blocks) -> (usize, Vec<usize>) {
        debug_assert_eq!(blocks.block_size(), self.block_size);
        let mut bins = vec![0; 1_usize << self.bits.len()];
        for block in blocks.iter() {
            bins[bits_block_eval(&self.bits, block)] += 1;
        }
        let count = self.sorted_indices[..self.best_division]
            .iter()
            .map(|i| bins[*i])
            .sum();
        (count, bins)
    }
}

impl std::fmt::Debug for Histogram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Histogram")
            .field("bits", &self.bits)
            .field("sorted indices", &self.sorted_indices)
            .field("best_division", &self.best_division)
            .field("z_score", &self.z_score)
            .finish()
    }
}

/// Ranking key for candidate distinguishers. NaN (reachable only for an empty sample) sorts below
/// every real score instead of winning, as it would under `total_cmp`.
fn score(z: f64) -> f64 {
    let z = z.abs();
    if z.is_nan() {
        f64::NEG_INFINITY
    } else {
        z
    }
}

/// True when the candidate scoring `za` on `bits_a` should beat the one scoring `zb` on `bits_b`.
/// Ties break on the bits lexicographically rather than on arrival order, so the parallel search
/// is reproducible and independent of the number of threads.
fn outranks(za: f64, bits_a: &[usize], zb: f64, bits_b: &[usize]) -> bool {
    match score(za).total_cmp(&score(zb)) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => bits_a < bits_b,
    }
}

/// True when `a` should beat `b`.
#[cfg(test)]
fn better(a: &Histogram, b: &Histogram) -> bool {
    outranks(a.z_score, &a.bits, b.z_score, &b.bits)
}

#[cfg(test)]
fn keep_best(a: Histogram, b: Histogram) -> Histogram {
    if better(&b, &a) {
        b
    } else {
        a
    }
}

// The search.
//
// For every bit subset `T` of size at most `k`, count the blocks in which all bits of `T` are set
// (its AND-count). One AND and one popcount handle 64 blocks, and subsets are built from their
// largest bit downwards, so each subset's AND is computed once and reused for every extension of
// it by a smaller bit. Every candidate's full histogram of `2^k`
// bins then follows from the AND-counts of its subsets by inclusion-exclusion, without touching
// the data again.
//
// Subsets are numbered by colex rank within each size, r(T) = sum_t C(a_t, t + 1) over the bits
// a_0 < a_1 < ... of T. The subsets whose largest bit is `m` then occupy the contiguous ranks
// C(m, j)..C(m + 1, j), which lets one task per largest bit write its own slice of the counts.

/// Widest-layer AND-counts kept in memory at once (256 MiB), unless [`top_layer_budget`] needs
/// more to keep the threads busy. Searches with more `k`-subsets than this run in several passes
/// over the data, one per group of largest bits.
const TOP_LAYER_BUDGET: usize = 1 << 25;

/// The most widest-layer AND-counts kept in memory at once, however many threads (2 GiB).
const MAX_TOP_LAYER_BUDGET: usize = 1 << 28;

/// Widest-layer AND-counts per pass of a `k`-bit search of `n`-bit blocks on `threads` threads.
///
/// A pass counts the subsets of each of its largest bits as one task. Near the top of a wide block
/// a largest bit has so many subsets that a pass of [`TOP_LAYER_BUDGET`] holds fewer of them than
/// there are threads, and the other threads wait: a search of 128-bit blocks with `k = 5` kept
/// about 4 of 8 threads busy. The budget therefore grows until a pass holds two largest bits per
/// thread, up to [`MAX_TOP_LAYER_BUDGET`]; that search then keeps 6.5 threads busy and takes 0.6
/// times as long. The result does not depend on the budget.
fn top_layer_budget(n: usize, k: usize, threads: usize) -> usize {
    if k == 0 || k > n {
        return TOP_LAYER_BUDGET;
    }
    // C(n - 1, k - 1): the subsets whose largest bit is the top bit, the largest share.
    let top_share =
        (0..k.saturating_sub(1)).fold(1usize, |c, i| c.saturating_mul(n - 1 - i) / (i + 1));
    top_share
        .saturating_mul(2 * threads)
        .clamp(TOP_LAYER_BUDGET, MAX_TOP_LAYER_BUDGET)
}

/// Refuse searches whose narrower layers alone would need more counters than this (8 GiB).
const MAX_LOWER_COUNTS: usize = 1 << 30;

/// `binom[a][t] = C(a, t)` for `a <= n`, `t <= k`, saturating instead of overflowing.
fn binomials(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut b = vec![vec![0usize; k + 1]; n + 1];
    b[0][0] = 1;
    for a in 1..=n {
        b[a][0] = 1;
        for t in 1..=k {
            b[a][t] = b[a - 1][t - 1].saturating_add(b[a - 1][t]);
        }
    }
    b
}

/// AND-counts of bit subsets, by colex rank.
struct Counts {
    k: usize,
    total: u64,
    binom: Vec<Vec<usize>>,
    /// `lower[j - 1]` holds every subset of size `j < k`.
    lower: Vec<Vec<u64>>,
    /// The `k`-subsets whose largest bit is in the current group; `top_start` is the colex rank
    /// of the first of them.
    top: Vec<u64>,
    top_start: usize,
}

/// Splits the largest bits `0..n` into consecutive groups whose `k`-subsets fit `budget`.
fn groups(binom: &[Vec<usize>], n: usize, k: usize, budget: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let (mut lo, mut size) = (0, 0usize);
    for (m, row) in binom.iter().enumerate().take(n) {
        let here = row[k - 1];
        if size > 0 && size.saturating_add(here) > budget {
            out.push((lo, m));
            (lo, size) = (m, 0);
        }
        size = size.saturating_add(here);
    }
    out.push((lo, n));
    out
}

/// Each largest bit's share of the counts: `share[j - 1]` holds the size-`j` subsets whose largest
/// bit is that bit, indexed by the colex rank of the subset without it.
fn shares<'a>(
    lower: &'a mut [Vec<u64>],
    top: &'a mut [u64],
    binom: &[Vec<usize>],
    k: usize,
    (lo, hi): (usize, usize),
) -> Vec<Vec<&'a mut [u64]>> {
    let mut out: Vec<Vec<&mut [u64]>> = (lo..hi).map(|_| Vec::with_capacity(k)).collect();
    for (j, layer) in (1..k).zip(lower.iter_mut()) {
        let mut rest = &mut layer[binom[lo][j]..binom[hi][j]];
        for (m, share) in (lo..hi).zip(out.iter_mut()) {
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(binom[m][j - 1]);
            share.push(head);
            rest = tail;
        }
    }
    let mut rest = top;
    for (m, share) in (lo..hi).zip(out.iter_mut()) {
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(binom[m][k - 1]);
        share.push(head);
        rest = tail;
    }
    out
}

struct Tile<'a> {
    data: &'a Data,
    index: usize,
    k: usize,
    binom: &'a [Vec<usize>],
}

/// Adds this tile's AND-counts of every subset whose largest bit is `m` to `share`.
fn count_with_max(tile: &Tile, m: usize, share: &mut [&mut [u64]], scratch: &mut [Vec<u64>]) {
    let column = tile.data.column(tile.index, m);
    share[0][0] += popcount(column);
    if tile.k > 1 {
        let mut path = [0usize; MAX_K];
        path[0] = m;
        extend_down(tile, share, scratch, column, &mut path, 1);
    }
}

/// Counts every extension of the subset `path[..depth]` (listed in decreasing order) by smaller
/// bits. `prefix` is the AND of the subset's columns.
fn extend_down(
    tile: &Tile,
    share: &mut [&mut [u64]],
    scratch: &mut [Vec<u64>],
    prefix: &[u64],
    path: &mut [usize; MAX_K],
    depth: usize,
) {
    let low = path[depth - 1];
    // Adding a bit q below every bit of the subset gives the rest of the subset (all but its
    // largest bit) the colex rank q + base.
    let base: usize = (0..depth - 1)
        .map(|s| tile.binom[path[depth - 1 - s]][s + 2])
        .sum();
    let size = depth + 1;
    if size == tile.k {
        for (q, count) in share[size - 1][base..base + low].iter_mut().enumerate() {
            *count += and_popcount(prefix, tile.data.column(tile.index, q));
        }
        return;
    }
    let (buffer, rest) = scratch
        .split_first_mut()
        .expect("one scratch buffer per inner level");
    let buffer = &mut buffer[..prefix.len()];
    for q in 0..low {
        share[size - 1][base + q] += and_into(prefix, tile.data.column(tile.index, q), buffer);
        path[depth] = q;
        extend_down(tile, share, rest, buffer, path, depth + 1);
    }
}

fn count_group(data: &Data, counts: &mut Counts, group: (usize, usize), pb: &ProgressBar) {
    let Counts {
        k,
        binom,
        lower,
        top,
        top_start,
        ..
    } = counts;
    let k = *k;
    *top_start = binom[group.0][k];
    top.clear();
    top.resize(binom[group.1][k] - binom[group.0][k], 0);

    for index in 0..data.n_tiles() {
        let tile = Tile {
            data,
            index,
            k,
            binom,
        };
        let mut shares = shares(lower, top, binom, k, group);
        shares.par_iter_mut().enumerate().for_each_init(
            || vec![vec![0u64; data.tile_words()]; k.saturating_sub(2)],
            |scratch, (i, share)| count_with_max(&tile, group.0 + i, share, scratch),
        );
        pb.inc(1);
    }
}

/// Scores bin counts. The search ranks candidates with it and `Histogram::from_bins` builds the
/// result with it, so the reported distinguisher is the one the search ranked first.
struct Scorer {
    expected: Vec<f64>,
    sd: Vec<f64>,
}

impl Scorer {
    fn new(k: usize, total: usize) -> Scorer {
        let prob = 2.0_f64.powf(-(k as f64));
        let n_bins = 1usize << k;
        let mut expected = vec![0.0; n_bins];
        let mut sd = vec![0.0; n_bins];
        for i in 1..n_bins {
            let p = prob * (i as f64);
            expected[i] = p * (total as f64);
            sd[i] = f64::sqrt(p * (1.0 - p) * (total as f64));
        }
        Scorer { expected, sd }
    }

    /// Sorts `bins` in decreasing order and returns the best |z| over all divisions.
    fn score(&self, bins: &mut [u64]) -> f64 {
        bins.sort_unstable_by(|a, b| b.cmp(a));
        self.best_division(bins).1
    }

    /// For counts sorted in decreasing order: the number of leading bins whose total deviates
    /// most from its expectation, and that deviation's |z|.
    fn best_division(&self, sorted: &[u64]) -> (usize, f64) {
        let (mut best, mut max_z, mut count) = (1, 0.0, 0u64);
        for i in 1..sorted.len() {
            count += sorted[i - 1];
            let z = (((count as f64) - self.expected[i]) / self.sd[i]).abs();
            if z > max_z {
                max_z = z;
                best = i;
            }
        }
        (best, max_z)
    }
}

struct Candidate {
    z: f64,
    bits: Vec<usize>,
    bins: Vec<u64>,
}

fn pick(a: Candidate, b: Candidate) -> Candidate {
    if outranks(b.z, &b.bits, a.z, &a.bits) {
        b
    } else {
        a
    }
}

/// Advances `c` to the next subset of `0..limit` of the same size in lexicographic order.
fn next_subset(c: &mut [usize], limit: usize) -> bool {
    let r = c.len();
    for i in (0..r).rev() {
        if c[i] < limit - r + i {
            c[i] += 1;
            for j in i + 1..r {
                c[j] = c[j - 1] + 1;
            }
            return true;
        }
    }
    false
}

/// Calls `f(bits, bins)` for every `k`-subset whose largest bit is `m`, in lexicographic order.
/// Bin `v` counts the blocks whose bit `bits[t]` equals bit `t` of `v`, as `bits_block_eval`.
fn for_each_with_max(counts: &Counts, m: usize, mut f: impl FnMut(&[usize], &[u64])) {
    let k = counts.k;
    if m + 1 < k {
        return;
    }
    let n_bins = 1usize << k;
    let mut bits: Vec<usize> = (0..k).collect();
    bits[k - 1] = m;
    let mut rank = vec![0usize; n_bins];
    let mut g = vec![0i64; n_bins];
    let mut bins = vec![0u64; n_bins];
    loop {
        // AND-count of the subset of `bits` selected by each mask.
        g[0] = counts.total as i64;
        for mask in 1..n_bins {
            let high = (usize::BITS - 1 - mask.leading_zeros()) as usize;
            let size = mask.count_ones() as usize;
            rank[mask] = rank[mask ^ (1 << high)] + counts.binom[bits[high]][size];
            g[mask] = if size == k {
                counts.top[rank[mask] - counts.top_start]
            } else {
                counts.lower[size - 1][rank[mask]]
            } as i64;
        }
        // Inclusion-exclusion over supersets: afterwards `g[mask]` counts the blocks whose bits
        // are set exactly at `mask`.
        for t in 0..k {
            for mask in 0..n_bins {
                if mask & (1 << t) == 0 {
                    g[mask] -= g[mask | (1 << t)];
                }
            }
        }
        for (b, v) in bins.iter_mut().zip(&g) {
            *b = *v as u64;
        }
        f(&bits, &bins);
        if !next_subset(&mut bits[..k - 1], m) {
            return;
        }
    }
}

/// Best candidate among the `k`-subsets whose largest bit is `m`.
fn best_with_max(counts: &Counts, m: usize, scorer: &Scorer) -> Option<Candidate> {
    let mut best: Option<Candidate> = None;
    let mut sorted = vec![0u64; 1 << counts.k];
    for_each_with_max(counts, m, |bits, bins| {
        sorted.copy_from_slice(bins);
        let z = scorer.score(&mut sorted);
        // Enumeration is lexicographic, so on ties the first candidate is already the winner.
        if best.as_ref().is_none_or(|b| z > b.z) {
            best = Some(Candidate {
                z,
                bits: bits.to_vec(),
                bins: bins.to_vec(),
            });
        }
    });
    best
}

/// AND-counts of every bit subset of size at most `k`, for one group of largest bits at a time.
fn for_each_group(
    data: &Data,
    k: usize,
    budget: usize,
    mut f: impl FnMut(&Counts, (usize, usize)),
) -> Result<(), String> {
    let n = data.block_size();
    let binom = binomials(n, k);
    let lower_counts = (1..k).fold(0usize, |acc, j| acc.saturating_add(binom[n][j]));
    if lower_counts > MAX_LOWER_COUNTS {
        return Err(format!(
            "k = {k} with {n}-bit blocks needs {lower_counts} subset counters, more than can be held \
             in memory; use a smaller block size or k"
        ));
    }
    let groups = groups(&binom, n, k, budget);
    let mut counts = Counts {
        k,
        total: data.num_of_blocks() as u64,
        lower: (1..k).map(|j| vec![0u64; binom[n][j]]).collect(),
        binom,
        top: Vec::new(),
        top_start: 0,
    };
    let pb = new_progress_bar(
        (groups.len() * data.n_tiles()) as u64,
        "Distinguisher search",
    );
    for &group in &groups {
        count_group(data, &mut counts, group, &pb);
        f(&counts, group);
    }
    pb.finish_and_clear();
    Ok(())
}

/// The best `k`-bit histogram distinguisher on `data`, or `None` when the block has fewer than `k`
/// bits. Runs in the current rayon pool; the result does not depend on the number of threads.
pub(crate) fn search(data: &Data, k: usize) -> Result<Option<Histogram>, String> {
    let budget = top_layer_budget(data.block_size(), k, rayon::current_num_threads());
    search_with_budget(data, k, budget)
}

fn search_with_budget(data: &Data, k: usize, budget: usize) -> Result<Option<Histogram>, String> {
    if k == 0 || k > data.block_size() {
        return Ok(None);
    }
    let scorer = Scorer::new(k, data.num_of_blocks());
    let mut best: Option<Candidate> = None;
    for_each_group(data, k, budget, |counts, (lo, hi)| {
        let group_best = (lo..hi)
            .into_par_iter()
            .filter_map(|m| best_with_max(counts, m, &scorer))
            .reduce_with(pick);
        best = match (best.take(), group_best) {
            (Some(a), Some(b)) => Some(pick(a, b)),
            (a, b) => a.or(b),
        };
    })?;
    Ok(best.map(|c| {
        let bins: Vec<usize> = c.bins.iter().map(|b| *b as usize).collect();
        Histogram::from_bins(c.bits, &bins, data.block_size())
    }))
}

/// Searches `blocks` for the best `k`-bit histogram distinguisher, on `threads` threads (at least
/// one).
pub(crate) fn bottomup(blocks: Blocks, k: usize, threads: usize) -> Res<Histogram> {
    assert!(threads >= 1, "the number of threads must be at least 1");
    let block_size = blocks.block_size();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let res = pool.install(|| {
        let transformed = transform_data(blocks);
        statusln!("Searching for distinguisher...");
        search(&transformed, k)
    })?;

    let res = res.ok_or_else(|| {
        format!("no distinguisher found: there are no {k}-bit subsets of a {block_size}-bit block")
    })?;

    statusln!("Distinguisher: {res:?}");
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitslice::transform_tiled;
    use crate::tests::random_bytes;
    use itertools::Itertools;

    #[test]
    fn test_binomials() {
        let b = binomials(50, 6);
        assert_eq!(b[0][0], 1);
        assert_eq!(b[5][6], 0);
        assert_eq!(b[8][6], 28);
        assert_eq!(b[14][6], 3003);
        assert_eq!(b[50][6], 15890700);
        // Saturates instead of wrapping.
        assert_eq!(binomials(4096, 20)[4096][20], usize::MAX);
    }

    #[test]
    fn test_next_subset_is_lexicographic() {
        for (r, limit) in [(0, 5), (1, 5), (2, 6), (3, 7)] {
            let mut c: Vec<usize> = (0..r).collect();
            let mut seen = vec![c.clone()];
            while next_subset(&mut c, limit) {
                seen.push(c.clone());
            }
            let expected: Vec<Vec<usize>> = (0..limit).combinations(r).collect();
            assert_eq!(seen, expected, "r={r} limit={limit}");
        }
    }

    /// Counts bins one block at a time. Deliberately naive: this is the specification that the
    /// search must reproduce.
    fn reference_bins(bits: &[usize], data: &[u8], block_size: usize) -> Vec<usize> {
        let mut bins = vec![0; 1_usize << bits.len()];
        for block in data.chunks_exact(block_size / 8) {
            bins[bits_block_eval(bits, block)] += 1;
        }
        bins
    }

    /// The search the tool performed before it was rewritten for speed: every k-subset in
    /// lexicographic order, scored by `from_bins`, the first best kept.
    fn reference_search(raw: &[u8], block_size: usize, k: usize) -> Option<Histogram> {
        (0..block_size)
            .combinations(k)
            .map(|bits| {
                let bins = reference_bins(&bits, raw, block_size);
                Histogram::from_bins(bits, &bins, block_size)
            })
            .reduce(keep_best)
    }

    fn biased(len: usize, block_size: usize, seed: u64) -> Vec<u8> {
        let mut raw = random_bytes(len, seed);
        for block in raw.chunks_exact_mut(block_size / 8) {
            block[0] = (block[0] & !0x10) | ((block[0] & 0x01) << 4);
        }
        raw
    }

    #[test]
    fn test_top_layer_budget() {
        // Enough already: 2 * 24 threads * C(127, 2) counts fit in the default budget.
        assert_eq!(top_layer_budget(128, 3, 24), TOP_LAYER_BUDGET);
        assert_eq!(top_layer_budget(256, 4, 4), TOP_LAYER_BUDGET);
        // Two largest bits of 128-bit blocks per thread at k = 5: 2 * 8 * C(127, 4).
        assert_eq!(top_layer_budget(128, 5, 8), 16 * 10_334_625);
        assert_eq!(top_layer_budget(512, 4, 24), MAX_TOP_LAYER_BUDGET);
        assert_eq!(top_layer_budget(8, 9, 4), TOP_LAYER_BUDGET);
        assert_eq!(top_layer_budget(8, 0, 4), TOP_LAYER_BUDGET);
    }

    /// Every candidate's bins, recovered from AND-counts, must equal the naive count, across
    /// 64-block word boundaries, tile boundaries (tiles of 1 and 3 words) and group boundaries.
    #[test]
    fn test_bins_match_reference() {
        for block_size in [8, 16, 24] {
            for k in 1..=4 {
                for n_blocks in [1, 5, 63, 64, 65, 200] {
                    for (tile_words, budget) in [(1, 1), (3, 7), (1024, TOP_LAYER_BUDGET)] {
                        let raw = random_bytes(n_blocks * block_size / 8, 0xC001_D00D);
                        let data = transform_tiled(Blocks::all(&raw, block_size), tile_words);
                        let mut seen = 0;
                        for_each_group(&data, k, budget, |counts, (lo, hi)| {
                            for m in lo..hi {
                                for_each_with_max(counts, m, |bits, bins| {
                                    let expected = reference_bins(bits, &raw, block_size);
                                    let got: Vec<usize> = bins.iter().map(|b| *b as usize).collect();
                                    assert_eq!(
                                        got, expected,
                                        "b={block_size} k={k} n={n_blocks} tile={tile_words} bits={bits:?}"
                                    );
                                    seen += 1;
                                });
                            }
                        })
                        .unwrap();
                        assert_eq!(seen, (0..block_size).combinations(k).count());
                    }
                }
            }
        }
    }

    /// The fast search must choose exactly the distinguisher the original search chose, including
    /// on ties and on constant data, for every tile width, group budget and thread count.
    #[test]
    fn test_search_matches_reference() {
        for block_size in [8, 16, 32] {
            for k in 1..=4 {
                if block_size == 32 && k == 4 {
                    continue;
                }
                for (i, raw) in [
                    random_bytes(700 * block_size / 8, 1),
                    random_bytes(3000 * block_size / 8, 2),
                    biased(3000 * block_size / 8, block_size, 3),
                    vec![0u8; 100 * block_size / 8],
                ]
                .iter()
                .enumerate()
                {
                    let expected = reference_search(raw, block_size, k).unwrap();
                    for (tile_words, budget, threads) in [
                        (2, 5, 1),
                        (5, 3, 4),
                        (1024, TOP_LAYER_BUDGET, 1),
                        (1024, TOP_LAYER_BUDGET, 3),
                    ] {
                        let pool = rayon::ThreadPoolBuilder::new()
                            .num_threads(threads)
                            .build()
                            .unwrap();
                        let got = pool
                            .install(|| {
                                search_with_budget(
                                    &transform_tiled(Blocks::all(raw, block_size), tile_words),
                                    k,
                                    budget,
                                )
                            })
                            .unwrap()
                            .unwrap();
                        let what = format!("b={block_size} k={k} input={i} tile={tile_words} budget={budget} threads={threads}");
                        assert_eq!(got.bits, expected.bits, "{what}");
                        assert_eq!(got.sorted_indices, expected.sorted_indices, "{what}");
                        assert_eq!(got.best_division, expected.best_division, "{what}");
                        assert_eq!(got.z_score, expected.z_score, "{what}");
                    }
                }
            }
        }
    }

    #[test]
    fn test_groups_cover_every_bit_once() {
        let binom = binomials(40, 3);
        for budget in [1, 10, 100, 1000, usize::MAX] {
            let gs = groups(&binom, 40, 3, budget);
            assert_eq!(gs[0].0, 0);
            assert_eq!(gs.last().unwrap().1, 40);
            assert!(gs.windows(2).all(|w| w[0].1 == w[1].0 && w[0].0 < w[0].1));
        }
        assert_eq!(groups(&binom, 40, 3, usize::MAX).len(), 1);
    }

    #[test]
    fn test_from_bins_never_selects_an_empty_division() {
        // Flat bins give every division a z-score of exactly zero; the division still has to be a
        // real one, or evaluation reports a verdict drawn from no bins.
        for k in 1..=4 {
            let bins = vec![10_usize; 1 << k];
            let hist = Histogram::from_bins((0..k).collect(), &bins, 64);
            assert!(hist.best_division >= 1);
            assert!(hist.best_division < bins.len());
            hist.validate().unwrap();
        }
        // An empty sample makes every z-score NaN.
        let hist = Histogram::from_bins(vec![0, 1], &[0, 0, 0, 0], 64);
        assert_eq!(hist.best_division, 1);
        hist.validate().unwrap();
    }

    #[test]
    fn test_better_breaks_ties_deterministically() {
        let a = Histogram::from_bins(vec![0, 1], &[4, 3, 2, 1], 64);
        let b = Histogram::from_bins(vec![0, 2], &[4, 3, 2, 1], 64);
        assert_eq!(a.z_score, b.z_score);
        // Equal scores: the lexicographically smaller bit set wins, whichever way round it is asked.
        assert!(better(&a, &b));
        assert!(!better(&b, &a));
        assert_eq!(keep_best(a.clone(), b.clone()).bits, vec![0, 1]);
        assert_eq!(keep_best(b, a).bits, vec![0, 1]);
    }

    #[test]
    fn test_validate_rejects_malformed_distinguishers() {
        let good = Histogram::from_bins(vec![0, 1], &[9, 5, 3, 1], 64);
        good.validate().unwrap();

        let mut h = good.clone();
        h.best_division = 0;
        assert!(h.validate().is_err());

        let mut h = good.clone();
        h.best_division = 4;
        assert!(h.validate().is_err());

        let mut h = good.clone();
        h.sorted_indices = vec![0, 0, 1, 2];
        assert!(h.validate().is_err());

        let mut h = good.clone();
        h.sorted_indices = vec![0, 1, 2, 9];
        assert!(h.validate().is_err());

        let mut h = good.clone();
        h.bits = vec![1, 0];
        assert!(h.validate().is_err());

        let mut h = good.clone();
        h.bits = vec![0, 64];
        assert!(h.validate().is_err());

        let mut h = good.clone();
        h.block_size = 12;
        assert!(h.validate().is_err());
    }

    #[test]
    fn test_no_candidates_returns_none() {
        let raw = random_bytes(64, 7);
        let data = transform_tiled(Blocks::all(&raw, 8), 1024);
        assert!(search(&data, 9).unwrap().is_none());
        assert!(bottomup(Blocks::all(&raw, 8), 9, 1).is_err());
        assert!(bottomup(Blocks::all(&raw, 8), 9, 2).is_err());
    }
}
