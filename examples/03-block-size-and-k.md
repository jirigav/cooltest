# Example 3: Choose the block size and histogram width by hand

`cooltest search` runs one histogram search with the block size and histogram
width you choose, instead of the ladder of autotest. `-b` sets the block size in
bits and should match the structure you suspect. The counter data repeats every
16 bytes, so 128-bit blocks line up with it exactly:

```
$ cooltest search -b 128 -k 1 data/counter.bin
```

```
Histogram search of data/counter.bin (8.0 MB), 128-bit blocks, k = 1:
  500000 blocks, all searched and tested; p-value corrected for 256 functions.

Histogram(the discovered Boolean function returns 1 for values before the separator and 0 for values after the separator.):

x0                                                                   vs expected
 0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎ +100.0%
————————————————————————————————————————————————————————————————————————————————
 1 |                                                                     -100.0%

Z-score: 707.1067811865476
P-value: < 1e-300
(Bonferroni-corrected for 256 functions of 1 bit, since the distinguisher was chosen on the same data; uncorrected p-value < 1e-300)

Result: NOT RANDOM (p < 1e-300 < alpha 1e-4).
```

With `-k 1` the histogram has only two bins, and a single bit is enough here:
the counter never reaches a value with its top bit set, so x0 is always 0.

`-k` widens the histogram, letting the search consider combinations of more bits
at once. It costs time — the search runs over all `block choose k` bit subsets —
so raise it only when a narrow histogram finds nothing:

```
$ cooltest search -b 64 -k 4 data/biased.bin
```

```
Histogram search of data/biased.bin (8.0 MB), 64-bit blocks, k = 4:
  1000000 blocks, all searched and tested; p-value corrected for 41050580384 functions.

Histogram(the discovered Boolean function returns 1 for values before the separator and 0 for values after the separator.):

x0 x1 x2 x3                                                          vs expected
 0  0  0  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎ +5.7%
 0  0  1  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +5.2%
 1  1  0  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +5.1%
 1  0  0  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +4.9%
 1  0  1  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +4.9%
 0  1  1  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +4.7%
 0  1  0  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +4.6%
 1  1  1  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +4.4%
————————————————————————————————————————————————————————————————————————————————
 1  1  1  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎       -4.3%
 0  0  1  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎       -4.5%
 0  1  0  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎       -4.8%
 1  1  0  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎       -4.8%
 1  0  1  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎        -5.1%
 0  0  0  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎        -5.3%
 0  1  1  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎        -5.4%
 1  0  0  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎        -5.5%

Z-score: 49.464
P-value: < 1e-300
(Bonferroni-corrected for 41050580384 functions of up to 4 bits, since the distinguisher was chosen on the same data; uncorrected p-value < 1e-300)

Result: NOT RANDOM (p < 1e-300 < alpha 1e-4).
```

Note the weaker z-score than in [Example 1](01-default-run.md) (49.5 against
70.9): each value with x3 = 1 is about 5% more frequent than expected, not 10%.
The bias was injected on a 128-bit grid, so with 64-bit blocks only every
second block carries it. Matching `-b` to the real structure of the data matters 
more than any other setting.

Widening the histogram also raises the correction for the search: with 4-bit
histograms over 64-bit blocks, CoolTest chooses from 4.1 × 10^10 functions
instead of the 74 501 504 of the default `-b 128 -k 3`. Above `k = 4` the default
`--split` therefore stops correcting and evaluates on a held-out half of the
data instead (see [Example 7](07-split-modes.md)).

Block sizes must be a whole number of bytes; `-b` rejects anything not divisible
by 8. Above 600 bits CoolTest warns that the search will be slow.

Tuning `-b` and `-k` by hand until something rejects is a search of its own,
which no p-value accounts for. Choose them from what you know about the data, or
let autotest correct for the configurations it tries
([Example 2](02-autotest.md)).

---

[All examples](README.md) · Next: [Save the result as JSON and re-use the distinguisher](04-json-and-evaluate.md)
