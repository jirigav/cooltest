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
stops at the first test that rejects, unless `--run-all` asks it to run every
test.

```
$ cooltest data/lcg.bin
```

```
Autotest of data/lcg.bin (8.0 MB), level quick: 9 tests at alpha 1e-4 / 9 = 1.1e-5 each.

  Histogram search, block size 8, k = 8               p = 0.9
  Histogram search, block size 128, k = 3             p < 1e-300   NOT RANDOM

Stopped at the first rejection, after 2 of 9 tests, in 0.63 s; --run-all runs every test.

Most significant: Histogram search, block size 128, k = 3

Histogram(the discovered Boolean function returns 1 for values before the separator and 0 for values after the separator.):

x6 x7 x38                                                            vs expected
 0  0   0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎ +700.0%
————————————————————————————————————————————————————————————————————————————————
 1  0   0 |                                                              -100.0%
 0  1   0 |                                                              -100.0%
 1  1   0 |                                                              -100.0%
 0  0   1 |                                                              -100.0%
 1  0   1 |                                                              -100.0%
 0  1   1 |                                                              -100.0%
 1  1   1 |                                                              -100.0%

Z-score: 1870.8286933869708
P-value: < 1e-300
(Bonferroni-corrected for 74501504 functions of up to 3 bits, since the distinguisher was chosen on the same data; uncorrected p-value < 1e-300)

Result: NOT RANDOM (p < 1e-300 < alpha 1.1e-5).
```

Every single block falls into the bin where x6, x7 and x38 are all 0, eight
times as many as expected, and the other seven bins are empty: bits 6, 7 and 38
are always zero. That is the well-known weakness of an LCG with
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
Autotest of data/parity.bin (8.0 MB), level quick: 9 tests at alpha 1e-4 / 9 = 1.1e-5 each.

  Histogram search, block size 8, k = 8               p = 0.047
  Histogram search, block size 128, k = 3             p = 1
  Histogram search, block size 256, k = 2             p = 0.92
  Histogram search, block size 512, k = 2             p = 0.36
  Pair-difference test, block size 128, 32-bit lanes  p = 0.09
  Pair-difference test, block size 256, 32-bit lanes  p = 1
  Pair-difference test, block size 512, 32-bit lanes  p = 1
  Collision test, 32-bit values                       p = 0.81
  Linear-complexity test, block size 128              p = 1

Ran all 9 tests in 4.58 s.

Result: no significant non-randomness found (smallest p = 0.047 >= alpha 1.1e-5).
```

`medium` rejects it:

```
$ cooltest --level medium -t 4 data/parity.bin
```

```
Autotest of data/parity.bin (8.0 MB), level medium: 40 tests at alpha 1e-4 / 40 = 2.5e-6 each.

Tests of quick:
  ...

Added by medium:
  Pair-difference test, block size 16, 8-bit lanes                p = 0.7
  Pair-difference test, block size 32, 16-bit lanes               p = 1
  Pair-difference test, block size 64, 32-bit lanes               p = 0.28
  Pair-difference test, block size 320, 32-bit lanes              p = 1
  Pair-difference test, block size 384, 32-bit lanes              p = 1
  Pair-difference test, block size 448, 32-bit lanes              p = 0.82
  Pair-difference test, consecutive 8-bit blocks, 8-bit lanes     p = 0.54
  Pair-difference test, consecutive 16-bit blocks, 16-bit lanes   p = 1
  Pair-difference test, consecutive 32-bit blocks, 32-bit lanes   p = 0.12
  Pair-difference test, consecutive 64-bit blocks, 32-bit lanes   p = 0.34
  Pair-difference test, consecutive 128-bit blocks, 32-bit lanes  p = 1
  Pair-difference test, consecutive 256-bit blocks, 32-bit lanes  p = 0.66
  Pair-difference test, consecutive 320-bit blocks, 32-bit lanes  p = 1
  Pair-difference test, consecutive 384-bit blocks, 32-bit lanes  p = 1
  Pair-difference test, consecutive 448-bit blocks, 32-bit lanes  p = 0.87
  Pair-difference test, consecutive 512-bit blocks, 32-bit lanes  p = 1
  Collision test, 64-bit values                                   p = 1
  Linear-complexity test, block size 128, 1000000-bit lanes       p = 1
  Histogram search, block size 16, k = 3                          p = 0.49
  Histogram search, block size 32, k = 3                          p = 1
  Histogram search, block size 16, k = 8                          p = 0.012
  Histogram search, block size 64, k = 3                          p = 1
  Histogram search, block size 32, k = 5                          p = 1.9e-91  NOT RANDOM

Stopped at the first rejection, after 32 of 40 tests, in 25.2 s; --run-all runs every test.

Most significant: Histogram search, block size 32, k = 5

Histogram(the discovered Boolean function returns 1 for values before the separator and 0 for values after the separator.):

x0 x3 x11 x19 x27                                                    vs expected
 1  0   1   1   0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎   +0.9%
 0  0   1   0   1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +2.4%
 1  1   0   0   1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +1.8%
 1  0   0   1   1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +1.7%
 1  0   1   0   1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +1.8%
 0  1   1   1   1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +2.2%
... 20 more values, the separator among them (--detailed shows all) ...
 1  1   0   1   1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎    -2.0%
 0  0   1   1   1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎    -1.5%
 1  1   1   0   1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎    -2.0%
 0  0   1   0   0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎    -1.9%
 1  0   1   1   1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎    -2.2%
 0  1   1   0   1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎     -2.7%

Z-score: 20.24698987650759
P-value: 1.9e-91

Result: NOT RANDOM (p = 1.9e-91 < alpha 2.5e-6).
```

The first search with more than 3 bits, `k = 5` on 32-bit blocks, finds the
four bits, with bit 0 along unused, and rejects after 25 seconds on 4 threads.
The 16 rows above the separator are those in which x3, x11, x19 and x27 have
even parity; `--detailed` shows all 32 rows. The searches after it do not run.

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
the chance to reject. With `--run-all` every test runs and each one that
rejects is marked, which shows every kind of structure the data have, at the
same corrected alpha.

---

[All examples](README.md) · Next: [Choose the block size and histogram width by hand](03-block-size-and-k.md)
