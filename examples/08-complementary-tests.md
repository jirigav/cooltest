# Example 8: Run a complementary test

The histogram search looks for a Boolean function of at most `k` bits of one
block. Some structure never fits in such a function, and three tests are aimed
at it. Autotest runs all three after its histogram searches
([Example 2](02-autotest.md)), and `cooltest complementary` runs one of them
with the options you choose:

```
cooltest complementary <test> [options] <file>
```

| Test | Finds | Example |
| --- | --- | --- |
| `pair-difference` | a bias in the difference of two related outputs, spread over all their bits, or a low-weight difference that is too frequent | SAC data of reduced-round hash functions and block ciphers |
| `linear-complexity` | a linear recurrence over GF(2), however many blocks it spans | Mersenne Twister, xorshift, LFSRs, lagged Fibonacci |
| `collision` | too few or too many repeated values | a block cipher with a 32-bit block in counter mode |

## A generator that passes the histogram search but is linear

`data/mt.bin` is the output of Python's `random`, the Mersenne Twister
MT19937. It passes the histogram search, but not autotest:

```
$ cooltest search -q data/mt.bin
  exit 0
$ cooltest -q data/mt.bin
  exit 1
```

Every output bit of MT19937 is a linear function over GF(2) of 19 937 earlier
bits, a relation far too wide for a histogram. The linear-complexity test runs
the Berlekamp–Massey algorithm on every bit position of the block:

```
$ cooltest complementary linear-complexity data/mt.bin
```

```
Linear-complexity test of data/mt.bin (8.0 MB):
  128 lanes, one per bit of a 128-bit block; 100000 bits of each.
  Linear complexity of a lane: lowest 19937, highest 19937; for random bits 50000 or within a few bits of it.
  128 lanes are more than 16 bits away from 50000: x0 (19937), x1 (19937), x2 (19937), x3 (19937), x4 (19937), x5 (19937), x6 (19937), x7 (19937) and 120 more.

  most extreme lane  p < 1e-300  x0, linear complexity 19937 against 50000 expected, corrected for 128 lanes

Result: NOT RANDOM (p < 1e-300 < alpha 1e-4).
```

Every lane has linear complexity 19 937, the degree of the MT19937 recurrence,
where random bits would give 50 000. The test has a statistic for each lane,
and its p-value is that of the most extreme lane, times the number of lanes. `biased.bin` and `drift.bin` are built
from the same generator and leave most of its bits untouched, so they fail this
test too. `good.bin` comes from SHAKE-128 and passes it.

The other two tests find nothing in `data/good.bin`. The pair-difference test
computes four statistics and multiplies the smallest of their p-values by 4:

```
$ cooltest complementary pair-difference -b 256 data/good.bin
```

```
Pair-difference test of data/good.bin (8.0 MB):
  250000 pairs: first against second half of each 256-bit block.
  Difference of each pair: 128 bits in 4 lanes of 32 bits.

  dense             p = 0.29  mean weight of the difference 63.9880 of 128 bits, expected 64 (z = -1.06)
  dense, per lane   p = 8e-4  most extreme: lane 2 (bits x64..x95), mean weight 15.9790 of 32 (z = -3.72), corrected for 4 lanes
  sparse            p = 1     0 lanes of weight <= 2, expected 0.123
  sparse, per lane  p = 1     most extreme: lane 0 (bits x0..x31), 0 of weight <= 2, expected 0.031, corrected for 4 lanes
  The p-value is 4 x the smallest of the four (Bonferroni): p = 0.0032.

Result: no significant non-randomness found (p = 0.0032 >= alpha 1e-4).
```

```
$ cooltest complementary collision data/good.bin
```

```
Collision test of data/good.bin (8.0 MB):
  2000000 values of 32 bits, out of 2^32 possible.

  collisions  p = 0.89  469 values equal to an earlier one, expected 465.6 ± 21.6 (Poisson, two-sided)

Result: no significant non-randomness found (p = 0.89 >= alpha 1e-4).
```

## Options

Options go after the name of the test, before or after the file. `-a`, `-t`,
`-j`, `-q`, `--detailed` and the exit code work as for every other command;
`cooltest complementary <test> --help` lists each test's options.

- **`pair-difference`**: `-b` is the block. With `--pairing halves` (the
  default) the two halves of each block form a pair, as in SAC data, where
  `-b` is twice the output size. With `--pairing consecutive` each block is
  paired with the next one, for counter or low-Hamming-weight inputs, where
  `-b` is the output size. `--lane` (8, 16, 32 or 64, default 32) is the word
  size the per-lane statistics use.
- **`linear-complexity`**: one lane per bit of the `-b`-bit block, and
  `--length` bits of each (default 100 000, at most the number of blocks). It
  detects a recurrence of degree up to about `--length / 2`.
- **`collision`**: `--width` bits per value (8 to 64, default 32); it takes no
  `-b`. The input must hold fewer values than `2^width`.

Autotest runs each test with these defaults: pair-difference on the halves of
each block size of its ladder from 16 bits up, collision on 32-bit values, and
linear complexity with the block size `-b` of autotest.

---

[All examples](README.md)
