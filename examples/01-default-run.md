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
Autotest of data/good.bin (8.0 MB), level quick: 9 tests at alpha 1e-4 / 9 = 1.1e-5 each.

  Histogram search, block size 8, k = 8               p = 0.34
  Histogram search, block size 128, k = 3             p = 0.55
  Histogram search, block size 256, k = 2             p = 1
  Histogram search, block size 512, k = 2             p = 0.62
  Pair-difference test, block size 128, 32-bit lanes  p = 1
  Pair-difference test, block size 256, 32-bit lanes  p = 0.0032
  Pair-difference test, block size 512, 32-bit lanes  p = 0.46
  Collision test, 32-bit values                       p = 0.89
  Linear-complexity test, block size 128              p = 1

Ran all 9 tests in 4.60 s.

Result: no significant non-randomness found (smallest p = 0.0032 >= alpha 1.1e-5).
```

`data/good.bin` is the output of SHAKE-128, a cryptographic generator. Autotest
prints each test with its p-value as soon as the test ends. All nine ran, and
the smallest p-value, 0.0032, is far above the alpha of each test, 0.0001 / 9.
Among nine tests of random data, one p-value this small is not unusual, which is
why it is compared with the divided alpha and not with 0.0001. With
`--detailed`, autotest also prints under each test how it ran: the blocks it
used and the distinguisher it found, or each statistic it computed.

The same command on the biased file:

```
$ cooltest data/biased.bin
```

```
Autotest of data/biased.bin (8.0 MB), level quick: 9 tests at alpha 1e-4 / 9 = 1.1e-5 each.

  Histogram search, block size 8, k = 8               p = 2.7e-11  NOT RANDOM

Stopped at the first rejection, after 1 of 9 tests, in 0.05 s; --run-all runs every test.

Most significant: Histogram search, block size 8, k = 8

Histogram(the discovered Boolean function returns 1 for values before the separator and 0 for values after the separator.):

x0 x1 x2 x3 x4 x5 x6 x7                                              vs expected
 0  0  0  1  1  1  1  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +1.4%
 0  1  1  1  0  1  0  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +1.5%
 1  0  0  1  0  1  1  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎   +0.4%
 1  0  0  1  0  0  1  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎   -0.2%
 1  0  0  1  0  1  0  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎   -0.2%
 1  1  0  1  0  1  0  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎   -0.1%
... 244 more values, the separator among them (--detailed shows all) ...
 0  0  0  0  1  0  1  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎   -0.7%
 0  1  1  0  0  1  0  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎   +0.4%
 1  1  0  0  0  1  0  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎    -2.0%
 0  0  0  0  1  0  0  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎   +0.2%
 1  0  0  0  0  1  1  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎   -0.9%
 1  0  0  0  1  1  0  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎   -0.5%

Z-score: 6.559309378135834
P-value: 2.7e-11

Result: NOT RANDOM (p = 2.7e-11 < alpha 1.1e-5).
```

In this file one bit of every 16-byte block is 1 with probability 0.55. The
first test, a histogram of byte values, already sees it: that bit is set in
slightly more than half of all bytes. Autotest stops at the first rejection, so
the other tests did not run; `--run-all` runs them all. It then shows the test
that rejected in detail, here its histogram. With 256 byte values the histogram
is long, so only its first and last rows are shown.

## Reading a histogram

`cooltest search` runs a single histogram search, with 128-bit blocks and
3-bit histograms unless you choose otherwise (see
[Example 3](03-block-size-and-k.md)). At the block size of the bias, it finds
the biased bit itself:

```
$ cooltest search data/biased.bin
```

```
Histogram search of data/biased.bin (8.0 MB), 128-bit blocks, k = 3:
  500000 blocks, all searched and tested; p-value corrected for 74501504 functions.

Histogram(the discovered Boolean function returns 1 for values before the separator and 0 for values after the separator.):

x0 x1 x3                                                             vs expected
 1  1  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎ +10.2%
 0  0  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +10.1%
 0  1  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎   +9.9%
 1  0  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎   +9.9%
————————————————————————————————————————————————————————————————————————————————
 0  1  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎              -9.5%
 0  0  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎             -10.0%
 1  0  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎             -10.3%
 1  1  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎             -10.3%

Z-score: 70.8916974546385
P-value: < 1e-300
(Bonferroni-corrected for 74501504 functions of up to 3 bits, since the distinguisher was chosen on the same data; uncorrected p-value < 1e-300)

Result: NOT RANDOM (p < 1e-300 < alpha 1e-4).
```

**How to read it:**
- **Rows:** each row is one value of the bits, written under their names, so
  `0  0  1` means x0 = 0, x1 = 0 and x3 = 1. The bar is the number of blocks
  with that value, and the percentage at the end how much more or less often
  than expected the value occurs.
- **Above the separator:** the four rows are exactly those with x3 = 1, and
  they are visibly taller than the four with x3 = 0, each about 10% more
  frequent than expected. The bit that was tampered with is x3.
- **Bits 0 and 1:** they carry no bias; with 3-bit histograms the search picks
  the two that happen to fit best alongside x3.
- **P-value:** below 1e-300 (anything below about 10^-308 cannot be represented
  with 64-bit floating-point numbers) indicates a very strong pattern in the
  data, far too strong for the correction for the search to matter.

---

[All examples](README.md) · Next: [How autotest works](02-autotest.md)
