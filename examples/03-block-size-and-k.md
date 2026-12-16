# Example 3: Choose the block size and histogram width by hand


`cooltest search` runs one histogram search with the block size and histogram
width you choose, instead of the ladder of autotest. `-b` sets the block size in
bits and should match the structure you suspect. The counter data repeats every
16 bytes, so 128-bit blocks line up with it exactly:

```
$ cooltest search -b 128 -k 1 data/counter.bin
```

```
x0 | [0] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
————————————————————————————————————————————————————————————————————————————————
x0 | [1] |

Z-score: 707.1067811865476
P-value: 0e0
(Bonferroni-corrected for 256 functions of 1 bit, since the distinguisher was chosen on the same data; uncorrected p-value 0e0)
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
Z-score: 49.464
P-value: 0e0
(Bonferroni-corrected for 41050580384 functions of up to 4 bits, since the distinguisher was chosen on the same data; uncorrected p-value 0e0)
As the p-value < alpha 1e-4, the randomness hypothesis is REJECTED.
= Data is not random.
```

Note the weaker z-score than in [Example 1](01-default-run.md) (49.5 against
70.9). The bias was injected on a 128-bit grid, so with 64-bit blocks only every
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
