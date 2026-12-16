# Example 1: Test a file with the default settings

With no command, CoolTest runs autotest, which does two things:
- **Histogram searches:** one for each of several block sizes, each looking for a
  Boolean function of a few bits of a block whose output is not random.
- **Complementary tests:** three tests for structure a histogram cannot see.

Alpha (0.0001 by default) is divided between all of these tests, so the single
verdict at the end accounts for having run every one of them. It is the right
thing to try when you have no additional information about your data.

```
$ cooltest data/good.bin
```

```
--------------------------------------------------------------------------------
RESULTS:

Smallest p-value: Pair-difference test, block size 256, 32-bit lanes

250000 pairs: first against second half of each 256-bit block.
Difference of each pair: 128 bits in 4 lanes of 32 bits.

dense             p = 2.9e-1   mean weight of the difference 63.9880 of 128 bits, expected 64 (z = -1.06)
dense, per lane   p = 8.0e-4   most extreme: lane 2 (bits x64..x95), mean weight 15.9790 of 32 (z = -3.72), corrected for 4 lanes
sparse            p = 1.0e0    0 lanes of weight <= 2, expected 0.123
sparse, per lane  p = 1.0e0    most extreme: lane 0 (bits x0..x31), 0 of weight <= 2, expected 0.031, corrected for 4 lanes

P-value: 3e-3 (4 x the smallest of the four (Bonferroni))

All tests (alpha 1e-4 divided by 9 tests):
  Histogram search, block size 8, k = 8               p = 3e-1
  Histogram search, block size 128, k = 3             p = 6e-1
  Histogram search, block size 256, k = 2             p = 1e0
  Histogram search, block size 512, k = 2             p = 6e-1
  Pair-difference test, block size 128, 32-bit lanes  p = 1e0
  Pair-difference test, block size 256, 32-bit lanes  p = 3e-3
  Pair-difference test, block size 512, 32-bit lanes  p = 5e-1
  Collision test, 32-bit values                       p = 9e-1
  Linear-complexity test, block size 128              p = 1e0

As the p-value >= alpha 1e-5, the randomness hypothesis cannot be rejected.
= CoolTest could not find statistically significant non-randomness.
```

`data/good.bin` is the output of SHAKE-128, a cryptographic generator. Every
test ran, and the smallest of the nine p-values, 0.003, is far above the
corrected alpha of 0.0001 / 9. Among nine tests of random data, one p-value
this small is not unusual, which is why it is compared with the corrected
alpha and not with 0.0001. Autotest shows the test with the smallest p-value in
detail, and above the results it reports each test as it runs.

The same command on the biased file:

```
$ cooltest data/biased.bin
```

```
--------------------------------------------------------------------------------
RESULTS:

Smallest p-value: Histogram search, block size 8, k = 8

(the histogram of all 256 byte values)

Z-score: 6.559309378135834
P-value: 3e-11

All tests (alpha 1e-4 divided by 9 tests):
  Histogram search, block size 8, k = 8               p = 3e-11
  Histogram search, block size 128, k = 3             not run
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

In this file one bit of every 16-byte block is 1 with probability 0.55. The
first test, a histogram of byte values, already sees it: that bit is set in
slightly more than half of all bytes. Autotest stops at the first rejection,
so the other tests did not run.

## Reading a histogram

`cooltest search` runs a single histogram search, with 128-bit blocks and
3-bit histograms unless you choose otherwise (see
[Example 3](03-block-size-and-k.md)). At the block size of the bias, it finds
the biased bit itself:

```
$ cooltest search data/biased.bin
```

```
Distinguisher: Histogram { bits: [0, 1, 3], sorted indices: [7, 4, 6, 5, 2, 0, 1, 3], best_division: 4, z_score: 70.8916974546385 }
...
x0 x1 x3 | [111] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
x0 x1 x3 | [001] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
x0 x1 x3 | [011] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
x0 x1 x3 | [101] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
————————————————————————————————————————————————————————————————————————————————
x0 x1 x3 | [010] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
x0 x1 x3 | [000] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
x0 x1 x3 | [100] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
x0 x1 x3 | [110] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎

Z-score: 70.8916974546385
P-value: 0e0
(Bonferroni-corrected for 74501504 functions of up to 3 bits, since the distinguisher was chosen on the same data; uncorrected p-value 0e0)
As the p-value < alpha 1e-4, the randomness hypothesis is REJECTED.
= Data is not random.
```

**How to read it:**
- **Rows:** the bit values in each row are printed in the order the bits are
  listed, so `[001]` means x0 = 0, x1 = 0 and x3 = 1.
- **Above the separator:** the four rows are exactly those with x3 = 1, and
  they are visibly taller than the four with x3 = 0. The bit that was tampered
  with is x3.
- **Bits 0 and 1:** they carry no bias; with 3-bit histograms the search picks
  the two that happen to fit best alongside x3.
- **P-value:** 0 (anything below about 10^-308 cannot be represented with
  64-bit floating-point numbers) indicates a very strong pattern in the data,
  far too strong for the correction for the search to matter.

---

[All examples](README.md) · Next: [How autotest works](02-autotest.md)
