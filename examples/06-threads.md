# Example 6: Larger blocks, multiple threads

Larger blocks and wider histograms make the search substantially more expensive,
since it enumerates every subset of `k` bit positions out of the block.

`-t N` spreads the search over N threads. The default is a single thread, and
every setting gives exactly the same result:

```
$ cooltest search -b 256 -k 2 -t 4 data/good.bin
```

```
Histogram search of data/good.bin (8.0 MB), 256-bit blocks, k = 2:
  250000 blocks, all searched and tested; p-value corrected for 326912 functions.

Histogram(the discovered Boolean function returns 1 for values before the separator and 0 for values after the separator.):

x43 x48                                                              vs expected
  0   1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎ +1.3%
  0   0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +0.2%
  1   0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +0.1%
————————————————————————————————————————————————————————————————————————————————
  1   1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎   -1.6%

Z-score: 4.503332099679081
P-value: 1
(Bonferroni-corrected for 326912 functions of up to 2 bits, since the distinguisher was chosen on the same data; uncorrected p-value 3.3e-6)

Result: no significant non-randomness found (p = 1 >= alpha 1e-4).
```

`--detailed` adds the time the search took. Be aware of how quickly the search
grows. On 8 MB with 4 threads, `-b 256 -k 2`
finishes in a few hundredths of a second; `-b 256 -k 3` has to search 2.7 million
bit triples instead of 32 640 pairs and takes under a second; `-b 256 -k 4`
covers 174 million 4-bit subsets and takes about a minute on a modern desktop
(about three minutes on one thread). Memory grows with `k` too: about 300 MB
for `-b 256 -k 4`. A wide search on many threads holds more counts at once, so
that every thread has work: about 80 MB more here with `-t 8`, and never more
than 2 GiB more.

These times are for the default `--split`, which searches all of the blocks for
`k` up to 4. A split searches only half of them, which takes about half as long
for large `k` (around 35 seconds for `-b 256 -k 4 --split golden`).

`-t` works the same way for autotest and the complementary tests. On 100 MB,
autotest takes about 15 seconds on one thread and 4 seconds with `-t 8`. The
linear-complexity test splits its lanes between the threads, and the
pair-difference test splits its pairs.

---

[All examples](README.md) · Next: [Choose how the data are split](07-split-modes.md)
