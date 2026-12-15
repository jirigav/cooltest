# Example 8: Run a complementary test

The histogram search looks for a Boolean function of at most `k` bits of one
block. Some structure never fits in such a function, and the `complementary`
subcommand runs one of three tests aimed at it:

```
cooltest <file> [cooltest options] complementary <test> [test options]
```

| Test | Finds | Example |
| --- | --- | --- |
| `pair-difference` | a bias in the difference of two related outputs, spread over all their bits, or a low-weight difference that is too frequent | SAC data of reduced-round hash functions and block ciphers |
| `linear-complexity` | a linear recurrence over GF(2), however many blocks it spans | Mersenne Twister, xorshift, LFSRs, lagged Fibonacci |
| `collision` | too few or too many repeated values | a block cipher with a 32-bit block in counter mode |

## A generator that passes CoolTest but is linear

`data/good.bin` is the output of Python's `random`, the Mersenne Twister
MT19937. It passes the histogram search:

```
$ cooltest -q data/good.bin
  exit 0
```

Every output bit of MT19937 is a linear function over GF(2) of 19 937 earlier
bits, a relation far too wide for a histogram. The linear-complexity test runs
the Berlekamp–Massey algorithm on every bit position of the block:

```
$ cooltest data/good.bin complementary linear-complexity
```

```
RESULTS (Linear-complexity test):

128 lanes, one per bit of a 128-bit block; 100000 bits of each.
Linear complexity of a lane: lowest 19937, highest 19937; for random bits 50000 or within a few bits of it.
128 lanes are more than 16 bits away from 50000: x0 (19937), x1 (19937), x2 (19937), x3 (19937), x4 (19937), x5 (19937), x6 (19937), x7 (19937) and 120 more.

most extreme lane  p = 0.0e0    x0, linear complexity 19937 against 50000 expected, corrected for 128 lanes

P-value: 0e0 (the most extreme lane, corrected for the number of lanes)
As the p-value < alpha 1e-4, the randomness hypothesis is REJECTED.
= Data is not random.
```

Every lane has linear complexity 19 937, the degree of the MT19937 recurrence,
where random bits would give 50 000. The other files of this folder are built
from the same generator, so they fail this test too: `biased.bin` and
`drift.bin` leave most of its bits untouched.

The other two tests find nothing in `data/good.bin`:

```
$ cooltest data/good.bin -b 256 complementary pair-difference
```

```
250000 pairs: first against second half of each 256-bit block.
Difference of each pair: 128 bits in 4 lanes of 32 bits.

dense             p = 9.5e-1   mean weight of the difference 64.0007 of 128 bits, expected 64 (z = 0.06)
dense, per lane   p = 1.0e0    most extreme: lane 1 (bits x32..x63), mean weight 16.0048 of 32 (z = 0.86), corrected for 4 lanes
sparse            p = 1.0e0    0 lanes of weight <= 2, expected 0.123
sparse, per lane  p = 1.0e0    most extreme: lane 0 (bits x0..x31), 0 of weight <= 2, expected 0.031, corrected for 4 lanes

P-value: 1e0 (4 x the smallest of the four (Bonferroni))
```

```
$ cooltest data/good.bin complementary collision
```

```
2000000 values of 32 bits, out of 2^32 possible.

collisions  p = 5.5e-1   452 values equal to an earlier one, expected 465.6 ± 21.6 (Poisson, two-sided)
```

## Options

Options of CoolTest itself (`-b`, `-a`, `-t`, `-j`, `-q`) go before
`complementary`, the test's own after its name. `-k` and `--split` do not
apply. The exit code is the same as for the histogram search.

- **`pair-difference`**: `-b` is the block. With `--pairing halves` (the
  default) the two halves of each block form a pair, as in SAC data, where
  `-b` is twice the output size. With `--pairing consecutive` each block is
  paired with the next one, for counter or low-Hamming-weight inputs, where
  `-b` is the output size. `--lane` (8, 16, 32 or 64, default 32) is the word
  size the per-lane statistics use.
- **`linear-complexity`**: one lane per bit of the `-b`-bit block, and
  `--length` bits of each (default 100 000, at most the number of blocks). It
  detects a recurrence of degree up to about `--length / 2`.
- **`collision`**: `--width` bits per value (8 to 64, default 32); `-b` is not
  used. The input must hold fewer values than `2^width`.

---

[All examples](README.md)
