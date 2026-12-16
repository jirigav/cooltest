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

## What the options change

- **`-b`:** a floor on the ladder rather than an exact choice. `-b 32` runs
  block sizes 8, 32, 64, 128, 256 and 512, and `-b 1024` runs 8 and 1024. Set it
  to the output size of the tested function. The linear-complexity test uses it
  as its block size.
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
