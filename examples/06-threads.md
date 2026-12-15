# Example 6: Larger blocks, multiple threads

Larger blocks and wider histograms make the search substantially more expensive,
since it enumerates every subset of `k` bit positions out of the block.

`-t N` spreads the search over N threads. The default is a single thread, and
every setting gives exactly the same result:

```
$ cooltest -b 256 -k 2 -t 4 -q data/good.bin
```

```
Z-score: 4.554138923367768
P-value: 9e-1
(Bonferroni-corrected for 326912 functions of up to 2 bits, since the distinguisher was chosen on the same data; uncorrected p-value 3e-6)
As the p-value >= alpha 1e-4, the randomness hypothesis cannot be rejected.
= CoolTest could not find statistically significant non-randomness.
```

Be aware of how quickly the search grows. On 8 MB with 4 threads, `-b 256 -k 2`
finishes in a few hundredths of a second; `-b 256 -k 3` has to search 2.7 million
bit triples instead of 32 640 pairs and takes under a second; `-b 256 -k 4`
covers 174 million 4-bit subsets and takes about a minute on a modern desktop
(about three minutes on one thread). Memory grows with `k` too: about 300 MB
for `-b 256 -k 4`, however many threads run. See
[Memory and run time](../README.md#memory-and-run-time) for the memory and time
of other settings, and for those where extra threads help little.

These times are for the default `--split`, which searches all of the blocks for
`k` up to 4. A split searches only half of them, which takes about half as long
for large `k` (around 35 seconds for `-b 256 -k 4 --split golden`).

---

[All examples](README.md) · Next: [Choose how the data are split](07-split-modes.md)
