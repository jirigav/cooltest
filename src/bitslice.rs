//! Bit-sliced storage of the blocks, and the popcount kernels the search runs on.

use crate::common::new_progress_bar;
use crate::split::Blocks;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

/// Bytes of bit-sliced data in one tile: every bit's slice of a tile is meant to stay in L2 cache
/// while all bit subsets are counted on it.
const TILE_BYTES: usize = 512 * 1024;

/// Blocks in bit-sliced form.
///
/// Word `w` of bit `b` holds bit `b` of blocks `64w..64w + 64`, block `64w + e` in bit `e` of the
/// word, so one AND and one popcount process 64 blocks. Words are grouped into tiles of
/// `tile_words` words per bit; tiles are stored one after another and, within a tile, bit after
/// bit, so that a tile is one contiguous piece of memory. Bits of nonexistent blocks are zero.
pub(crate) struct Data {
    words: Vec<u64>,
    block_size: usize,
    num_of_blocks: usize,
    n_words: usize,
    tile_words: usize,
}

impl Data {
    pub(crate) fn block_size(&self) -> usize {
        self.block_size
    }

    pub(crate) fn num_of_blocks(&self) -> usize {
        self.num_of_blocks
    }

    pub(crate) fn n_tiles(&self) -> usize {
        self.n_words.div_ceil(self.tile_words)
    }

    pub(crate) fn tile_words(&self) -> usize {
        self.tile_words
    }

    /// The words of `bit` within tile `tile`.
    pub(crate) fn column(&self, tile: usize, bit: usize) -> &[u64] {
        let len = self.tile_words.min(self.n_words - tile * self.tile_words);
        let start = (tile * self.block_size + bit) * self.tile_words;
        &self.words[start..start + len]
    }

    /// Value of `bit` in block `block`.
    #[cfg(test)]
    pub(crate) fn bit(&self, block: usize, bit: usize) -> bool {
        let word = block / 64;
        let col = self.column(word / self.tile_words, bit);
        (col[word % self.tile_words] >> (block % 64)) & 1 == 1
    }
}

fn tile_words(block_size: usize) -> usize {
    (TILE_BYTES / (block_size * 8)).clamp(64, 8192)
}

/// 8x8 bit-matrix transpose: bit `8r + c` moves to bit `8c + r` (Hacker's Delight 7-3).
#[inline(always)]
fn transpose8(mut x: u64) -> u64 {
    let mut t;
    t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^= t ^ (t << 28);
    x
}

/// Writes the `count` blocks of `group`, at most 64 consecutive blocks, into word position `wi` of
/// every bit of `tile`.
fn transform_group(
    group: &[u8],
    block_bytes: usize,
    count: usize,
    tile: &mut [u64],
    tile_words: usize,
    wi: usize,
) {
    if count == 64 {
        for p in 0..block_bytes {
            // Byte `p` of 64 consecutive blocks, eight blocks per 8x8 transpose. After the
            // transpose, row `7 - j` holds bit `j` (counted from the most significant) of the eight
            // blocks.
            let mut out = [0u64; 8];
            for g in 0..8 {
                let mut x = 0u64;
                for e in 0..8 {
                    x |= (group[(g * 8 + e) * block_bytes + p] as u64) << (8 * e);
                }
                let t = transpose8(x);
                for (j, o) in out.iter_mut().enumerate() {
                    *o |= ((t >> (8 * (7 - j))) & 0xFF) << (8 * g);
                }
            }
            for (j, o) in out.iter().enumerate() {
                tile[(p * 8 + j) * tile_words + wi] = *o;
            }
        }
    } else {
        // The final, partial word.
        for (e, block) in group.chunks_exact(block_bytes).take(count).enumerate() {
            for (p, &byte) in block.iter().enumerate() {
                for j in 0..8 {
                    if (byte >> (7 - j)) & 1 == 1 {
                        tile[(p * 8 + j) * tile_words + wi] |= 1 << e;
                    }
                }
            }
        }
    }
}

/// Transforms the selected blocks into the bit-sliced layout. Runs in the current rayon pool.
pub(crate) fn transform_data(blocks: Blocks) -> Data {
    transform_tiled(blocks, tile_words(blocks.block_size()))
}

/// `transform_data` with an explicit tile width, so that tests can cross many tile boundaries
/// with little data.
pub(crate) fn transform_tiled(blocks: Blocks, tile_words: usize) -> Data {
    let block_size = blocks.block_size();
    let block_bytes = block_size / 8;
    let num_of_blocks = blocks.len();
    let n_words = num_of_blocks.div_ceil(64);
    // Small inputs get a single tile of exactly their size.
    let tile_words = tile_words.min(n_words).max(1);
    let n_tiles = n_words.div_ceil(tile_words);
    let mut words = vec![0u64; n_tiles * block_size * tile_words];
    // Input position of the first block of every tile.
    let starts = blocks.every(tile_words * 64);

    let pb = new_progress_bar(n_tiles as u64, "Transforming data");
    let done = AtomicU64::new(0);
    words
        .par_chunks_mut(block_size * tile_words)
        .enumerate()
        .for_each(|(t, tile)| {
            let first = t * tile_words;
            // Blocks that are not consecutive in the input are gathered, 64 at a time.
            let mut positions = blocks.positions_from(starts[t]);
            let mut gathered = Vec::new();
            for wi in 0..tile_words.min(n_words - first) {
                let start = (first + wi) * 64;
                let count = 64.min(num_of_blocks - start);
                let group = match blocks.contiguous() {
                    Some(data) => &data[start * block_bytes..(start + count) * block_bytes],
                    None => {
                        gathered.clear();
                        for i in positions.by_ref().take(count) {
                            gathered.extend_from_slice(blocks.input_block(i));
                        }
                        &gathered[..]
                    }
                };
                transform_group(group, block_bytes, count, tile, tile_words, wi);
            }
            pb.set_position(done.fetch_add(1, Ordering::Relaxed) + 1);
        });
    pb.finish_and_clear();

    Data {
        words,
        block_size,
        num_of_blocks,
        n_words,
        tile_words,
    }
}

// Popcount kernels. Release binaries target baseline x86-64, which has no POPCNT instruction, so
// each kernel is also compiled for AVX2 and for POPCNT and the best one is picked at run time.

#[inline(always)]
fn popcount_body(a: &[u64]) -> u64 {
    a.iter().map(|x| x.count_ones() as u64).sum()
}

#[inline(always)]
fn and_popcount_body(a: &[u64], b: &[u64]) -> u64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x & y).count_ones() as u64)
        .sum()
}

#[inline(always)]
fn and_into_body(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    let mut ones = 0;
    for ((o, x), y) in out.iter_mut().zip(a).zip(b) {
        *o = x & y;
        ones += o.count_ones() as u64;
    }
    ones
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, PartialEq)]
enum Level {
    Avx2,
    Popcnt,
    Baseline,
}

#[cfg(target_arch = "x86_64")]
fn level() -> Level {
    static LEVEL: std::sync::OnceLock<Level> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt") {
            Level::Avx2
        } else if is_x86_feature_detected!("popcnt") {
            Level::Popcnt
        } else {
            Level::Baseline
        }
    })
}

macro_rules! dispatched {
    ($(#[$doc:meta])* $name:ident = $body:ident($($arg:ident: $ty:ty),*) -> $ret:ty) => {
        $(#[$doc])*
        pub(crate) fn $name($($arg: $ty),*) -> $ret {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,popcnt")]
                unsafe fn avx2($($arg: $ty),*) -> $ret {
                    $body($($arg),*)
                }
                #[target_feature(enable = "popcnt")]
                unsafe fn popcnt($($arg: $ty),*) -> $ret {
                    $body($($arg),*)
                }
                // SAFETY: each variant is called only when `level` detected its CPU features.
                match level() {
                    Level::Avx2 => return unsafe { avx2($($arg),*) },
                    Level::Popcnt => return unsafe { popcnt($($arg),*) },
                    Level::Baseline => {}
                }
            }
            $body($($arg),*)
        }
    };
}

dispatched!(
    /// Number of set bits in `a`.
    popcount = popcount_body(a: &[u64]) -> u64
);
dispatched!(
    /// Number of set bits in `a & b`.
    and_popcount = and_popcount_body(a: &[u64], b: &[u64]) -> u64
);
dispatched!(
    /// Stores `a & b` into `out` and returns its number of set bits.
    and_into = and_into_body(a: &[u64], b: &[u64], out: &mut [u64]) -> u64
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::bit_value_in_block;
    use crate::split::{split_blocks, Split};
    use rand::prelude::*;

    fn random_bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut dst = vec![0u8; n];
        SmallRng::seed_from_u64(seed).fill_bytes(&mut dst);
        dst
    }

    #[test]
    fn test_transform_data() {
        // Three 16-bit blocks: bit 7 is set only in block 2, bit 15 only in block 1.
        let data = transform_data(Blocks::all(&[0, 0, 0, 1, 1, 0], 16));
        assert_eq!(data.num_of_blocks(), 3);
        for bit in 0..16 {
            let expected = match bit {
                7 => 0b100,
                15 => 0b010,
                _ => 0,
            };
            assert_eq!(data.column(0, bit), &[expected], "bit {bit}");
        }
    }

    /// The bit-sliced layout must agree with the direct per-block bit reads used at evaluation
    /// time, on both sides of the 64-block word boundary and across tile boundaries.
    #[test]
    fn test_transform_data_matches_direct_reads() {
        for block_size in [8, 16, 24, 64, 128] {
            let block_bytes = block_size / 8;
            for n_blocks in [1, 2, 63, 64, 65, 127, 128, 129, 300, 5000, 70_000] {
                let raw = random_bytes(n_blocks * block_bytes, n_blocks as u64);
                let data = transform_data(Blocks::all(&raw, block_size));
                assert_eq!(data.num_of_blocks(), n_blocks);
                for (e, block) in raw.chunks_exact(block_bytes).enumerate() {
                    for bit in 0..block_size {
                        assert_eq!(data.bit(e, bit), bit_value_in_block(bit, block));
                    }
                }
                // No bit may be set past the last block.
                let last = data.n_tiles() - 1;
                for bit in 0..block_size {
                    let col = data.column(last, bit);
                    let used = n_blocks - (n_blocks - 1) / 64 * 64;
                    if used < 64 {
                        assert_eq!(col[col.len() - 1] >> used, 0);
                    }
                }
            }
        }
    }

    /// Blocks selected by the golden-ratio and random splits are bit-sliced without a copy of the
    /// input. The result must be what bit-slicing a copy of exactly those blocks gives, across word
    /// and tile boundaries.
    #[test]
    fn test_transform_selected_blocks() {
        for block_size in [8, 24, 128] {
            let block_bytes = block_size / 8;
            for n_blocks in [2, 3, 65, 129, 300, 5000] {
                let raw = random_bytes(n_blocks * block_bytes, 7 + n_blocks as u64);
                for split in [Split::Golden, Split::Random] {
                    let halves = split_blocks(&raw, block_size, split, 5).unwrap();
                    for part in [halves.search(), halves.test()] {
                        let copy: Vec<u8> = part.iter().flatten().copied().collect();
                        for tile_words in [1, 2, 3, 8192] {
                            let data = transform_tiled(part, tile_words);
                            let expected =
                                transform_tiled(Blocks::all(&copy, block_size), tile_words);
                            assert_eq!(data.num_of_blocks(), part.len());
                            assert_eq!(
                                data.words, expected.words,
                                "b={block_size} n={n_blocks} {split:?} tile={tile_words}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_kernels() {
        let a = [0b1011_u64, u64::MAX, 0];
        let b = [0b0110_u64, 1 << 63, u64::MAX];
        assert_eq!(popcount(&a), 3 + 64);
        assert_eq!(and_popcount(&a, &b), 1 + 1);
        let mut out = [0u64; 3];
        assert_eq!(and_into(&a, &b, &mut out), 2);
        assert_eq!(out, [0b0010, 1 << 63, 0]);
        // Long enough to exercise the vectorised loops.
        let x = random_bytes(8 * 1000, 1);
        let words: Vec<u64> = x
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let naive: u64 = words.iter().map(|w| w.count_ones() as u64).sum();
        assert_eq!(popcount(&words), naive);
    }
}
