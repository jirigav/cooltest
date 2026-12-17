# Example 2: How autotest works

Autotest is what CoolTest runs when you give it no command. It is meant for data
whose structure you do not know, so it tries several things:

1. **Histogram searches over a ladder of block sizes:** 8, then 128, 256 and 512
   by default. It picks a histogram width `k` for each block size from the block
   size and the size of the input.
2. **The three complementary tests**
   ([Example 8](08-complementary-tests.md)), each with its default options. The
   pair-difference test runs on the halves of every block size of the ladder from
   16 bits up.

It divides alpha by the number of tests it plans (Bonferroni correction), and it
stops at the first test that rejects.

```
$ cooltest data/lcg.bin
```

```
--split default uses none for k <= 4 and golden for larger k.
Running 4 histogram searches and 5 complementary tests, significance level adjusted from 1e-4 to 1e-5

Testing block size 8; k = 8 (golden split) ...
Block size 8, 8000000 blocks.
Golden-ratio split: 4000001 blocks for the search, 3999999 for the test.
Searching for distinguisher...
Distinguisher: Histogram { bits: [0, 1, 2, 3, 4, 5, 6, 7], ... }
p-value: 9e-1 >= corrected alpha 1e-5 (not significant)

Testing block size 128; k = 3 (no split, p-value corrected for 74501504 functions) ...
Block size 128, 500000 blocks.
Searching for distinguisher...
Distinguisher: Histogram { bits: [6, 7, 38], sorted indices: [0, 1, 2, 3, 4, 5, 6, 7], best_division: 1, z_score: 1870.8286933869708 }
Early stopping: p-value 0e0 < corrected alpha 1e-5

Finished in 1.496085508s (2 tests run)
--------------------------------------------------------------------------------
RESULTS:

Smallest p-value: Histogram search, block size 128, k = 3

x6 x7 x38 | [000] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
————————————————————————————————————————————————————————————————————————————————
x6 x7 x38 | [100] |
x6 x7 x38 | [010] |
x6 x7 x38 | [110] |
x6 x7 x38 | [001] |
x6 x7 x38 | [101] |
x6 x7 x38 | [011] |
x6 x7 x38 | [111] |

Z-score: 1870.8286933869708
P-value: 0e0
(Bonferroni-corrected for 74501504 functions of up to 3 bits, since the distinguisher was chosen on the same data; uncorrected p-value 0e0)

All tests (alpha 1e-4 divided by 9 tests):
  Histogram search, block size 8, k = 8               p = 9e-1
  Histogram search, block size 128, k = 3             p = 0e0
  Histogram search, block size 256, k = 2             not run
  Histogram search, block size 512, k = 2             not run
  Pair-difference test, block size 128, 32-bit lanes  not run
  Pair-difference test, block size 256, 32-bit lanes  not run
  Pair-difference test, block size 512, 32-bit lanes  not run
  Collision test, 32-bit values                       not run
  Linear-complexity test, block size 128              not run

As the p-value < alpha 1e-5, the randomness hypothesis is REJECTED.
= Data is not random.
```

Every single block falls into bin `[000]` and the other seven bins are empty:
bits 6, 7 and 38 are always zero. That is the well-known weakness of an LCG with
a power-of-two modulus, whose low-order bits cycle with very short periods.

Note that block size 8 did **not** reject. A byte histogram cannot see a pattern
that only appears once bytes are grouped into 4-byte outputs, which is exactly
why the ladder is worth sweeping.

## Levels

`--level` sets how many tests autotest runs. The run above is the default,
`quick`. Each level runs every test of the level before it first, then its own,
with alpha divided between all of them:

| Level | Tests | Time for 1 GB |
| --- | --- | --- |
| `quick` (default) | 9 | under 2 minutes on one thread |
| `medium` | 40 | about 2 hours on 4 threads (`-t 4`) |
| `long` | 50 | about 4.5 hours on 8 threads (`-t 8`) |

`medium` adds, in the order it runs them:

1. The complementary tests in more settings: the pair-difference test on the
   halves of its new block sizes and on consecutive blocks of every block size,
   the collision test on 64-bit values, and the linear-complexity test with
   1 000 000 bits per lane.
2. Histogram searches, from the fastest to the slowest. At each block size it
   searches with `k = 3` and with the widest `k` it affords there: 8 for 16-bit
   blocks, 5 for 32-bit blocks, 4 up to 256-bit blocks and 3 above. The block
   sizes are 16, 32 and 64; the ladder from `-b` up to 512; and 320, 384 and
   448, the blocks of SAC data of 160-, 192- and 224-bit functions such as
   SHA-1 and SHA-224.

`long` adds the widest histograms of all: `k = 6` for 32-bit blocks, 5 up to
128-bit blocks and 4 up to 320-bit blocks. Its ladder goes on to 1024 bits, and
it adds 768-bit blocks, the SAC data of 384-bit functions. The searches of a
level take most of its time, and their time grows in proportion to the size of
the file.

`data/parity.bin` shows what the wider histograms add. In each 32-bit word,
bits 3, 11, 19 and 27 have even parity with probability 0.51 instead of 0.5.
Any three of these four bits are fair and independent, so no histogram of
3 bits can see the dependency, and `quick` passes the file:

```
$ cooltest data/parity.bin
```

```
All tests (alpha 1e-4 divided by 9 tests):
  Histogram search, block size 8, k = 8               p = 5e-2
  Histogram search, block size 128, k = 3             p = 1e0
  Histogram search, block size 256, k = 2             p = 9e-1
  Histogram search, block size 512, k = 2             p = 4e-1
  Pair-difference test, block size 128, 32-bit lanes  p = 9e-2
  Pair-difference test, block size 256, 32-bit lanes  p = 1e0
  Pair-difference test, block size 512, 32-bit lanes  p = 1e0
  Collision test, 32-bit values                       p = 8e-1
  Linear-complexity test, block size 128              p = 1e0

As the p-value >= alpha 1e-5, the randomness hypothesis cannot be rejected.
= CoolTest could not find statistically significant non-randomness.
```

`medium` rejects it:

```
$ cooltest --level medium -t 4 data/parity.bin
```

```
Testing block size 32; k = 5 (golden split) ...
Block size 32, 2000000 blocks.
Golden-ratio split: 999999 blocks for the search, 1000001 for the test.
Searching for distinguisher...
Distinguisher: Histogram { bits: [0, 3, 11, 19, 27], ... }
Early stopping: p-value 2e-91 < corrected alpha 3e-6
...
All tests (alpha 1e-4 divided by 40 tests):
  Quick:
    Histogram search, block size 8, k = 8                           p = 5e-2
    Histogram search, block size 128, k = 3                         p = 1e0
    Histogram search, block size 256, k = 2                         p = 9e-1
    Histogram search, block size 512, k = 2                         p = 4e-1
    Pair-difference test, block size 128, 32-bit lanes              p = 9e-2
    Pair-difference test, block size 256, 32-bit lanes              p = 1e0
    Pair-difference test, block size 512, 32-bit lanes              p = 1e0
    Collision test, 32-bit values                                   p = 8e-1
    Linear-complexity test, block size 128                          p = 1e0
  Added by medium:
    Pair-difference test, block size 16, 8-bit lanes                p = 7e-1
    Pair-difference test, block size 32, 16-bit lanes               p = 1e0
    Pair-difference test, block size 64, 32-bit lanes               p = 3e-1
    Pair-difference test, block size 320, 32-bit lanes              p = 1e0
    Pair-difference test, block size 384, 32-bit lanes              p = 1e0
    Pair-difference test, block size 448, 32-bit lanes              p = 8e-1
    Pair-difference test, consecutive 8-bit blocks, 8-bit lanes     p = 5e-1
    Pair-difference test, consecutive 16-bit blocks, 16-bit lanes   p = 1e0
    Pair-difference test, consecutive 32-bit blocks, 32-bit lanes   p = 1e-1
    Pair-difference test, consecutive 64-bit blocks, 32-bit lanes   p = 3e-1
    Pair-difference test, consecutive 128-bit blocks, 32-bit lanes  p = 1e0
    Pair-difference test, consecutive 256-bit blocks, 32-bit lanes  p = 7e-1
    Pair-difference test, consecutive 320-bit blocks, 32-bit lanes  p = 1e0
    Pair-difference test, consecutive 384-bit blocks, 32-bit lanes  p = 1e0
    Pair-difference test, consecutive 448-bit blocks, 32-bit lanes  p = 9e-1
    Pair-difference test, consecutive 512-bit blocks, 32-bit lanes  p = 1e0
    Collision test, 64-bit values                                   p = 1e0
    Linear-complexity test, block size 128, 1000000-bit lanes       p = 1e0
    Histogram search, block size 16, k = 3                          p = 5e-1
    Histogram search, block size 32, k = 3                          p = 1e0
    Histogram search, block size 16, k = 8                          p = 1e-2
    Histogram search, block size 64, k = 3                          p = 1e0
    Histogram search, block size 32, k = 5                          p = 2e-91
    Histogram search, block size 64, k = 4                          not run
    Histogram search, block size 256, k = 3                         not run
    Histogram search, block size 320, k = 3                         not run
    Histogram search, block size 384, k = 3                         not run
    Histogram search, block size 448, k = 3                         not run
    Histogram search, block size 512, k = 3                         not run
    Histogram search, block size 128, k = 4                         not run
    Histogram search, block size 256, k = 4                         not run

As the p-value < alpha 3e-6, the randomness hypothesis is REJECTED.
= Data is not random.
```

The first search with more than 3 bits, `k = 5` on 32-bit blocks, finds the
four bits, with bit 0 along unused, and rejects after 25 seconds on 4 threads.
The searches after it do not run.

## What the options change

- **`-b`:** a floor on the ladder rather than an exact choice. `-b 32` runs
  block sizes 8, 32, 64, 128, 256 and 512, and `-b 1024` runs 8 and 1024. Set it
  to the output size of the tested function. The linear-complexity test uses it
  as its block size. At `medium` and `long` the block sizes of the ladder get
  the same widest `k` as any other block size of their size: `-b 160` gives a
  search of 160-bit blocks with `k = 4`.
- **`-k`:** not taken. Autotest picks a histogram width per block size, and
  `cooltest search -b <B> -k <K> <file>` runs one search with the width you
  choose ([Example 3](03-block-size-and-k.md)).
- **`--split`:** with the default, each histogram search gets the split that
  suits its width:
  - none for the 2- and 3-bit histograms, where using all of the data for both
    steps is the more sensitive test;
  - the golden-ratio split for the 8-bit histogram of block size 8, where the
    correction for searching without a split would be about 10^77.
- **`--no-complementary`:** runs only the histogram searches, with alpha divided
  between them alone, as autotest did before it included the complementary
  tests.

## The correction

Autotest corrects alpha for every test it plans, so its verdict already
accounts for the multiple tests. That is what makes it the safe default when you
would otherwise be tempted to try settings by hand until something rejects.

The price is a smaller alpha for each test: 0.0001 / 9 here. Stopping early
only makes the correction more conservative. A test that did not run never had
the chance to reject.

---

[All examples](README.md) · Next: [Choose the block size and histogram width by hand](03-block-size-and-k.md)
