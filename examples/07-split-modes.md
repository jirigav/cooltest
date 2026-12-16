# Example 7: Choose how the data are split

A histogram search looks for a distinguisher in one part of the data and
evaluates it on another. `--split` decides how the blocks are divided, in
`cooltest search` and in the histogram searches of autotest:

| `--split` | Searched on | Evaluated on |
| --- | --- | --- |
| `default` | as `none` for `k` up to 4, as `golden` for larger `k` | likewise |
| `contiguous` | first half of the file | second half |
| `golden` | half of the blocks, picked by a fixed golden-ratio sequence | the other half |
| `random` | a random half of the blocks, chosen by `--seed` | the other half |
| `none` | all blocks | all blocks, with the p-value corrected for the search |

`data/drift.bin` holds random blocks with a dependency that changes halfway
through the file: in the first half, bit 0 copies bit 3 slightly more often than
chance; in the second half, bit 0 is instead set slightly more often than
chance. Data look like this when a counter feeds a weak function and a high bit
of the counter flips partway through.

```
$ cooltest search --split contiguous data/drift.bin
```

```
x0 x3 | [00] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
x0 x3 | [11] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
————————————————————————————————————————————————————————————————————————————————
x0 x3 | [10] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
x0 x3 | [01] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎

Z-score: 1.008
P-value: 2e-1
As the p-value >= alpha 1e-4, the randomness hypothesis cannot be rejected.
= CoolTest could not find statistically significant non-randomness.
```

The search did find the dependency between bits 0 and 3 (with a z-score of 51
on the first half), but it was evaluated on the second half, where it no longer
holds.

```
$ cooltest search --split golden data/drift.bin
```

```
x0 x3 | [11] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
x0 x3 | [00] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
x0 x3 | [10] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
————————————————————————————————————————————————————————————————————————————————
x0 x3 | [01] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎

Z-score: 27.744045323784412
P-value: 2e-173
As the p-value < alpha 1e-4, the randomness hypothesis is REJECTED.
= Data is not random.
```

The golden-ratio split interleaves the two halves along a fixed sequence that
spreads both of them evenly over the whole file, so the distinguisher is
evaluated on the same kind of data it was found on. The split is still a
held-out test, and it needs no seed: the same file always splits the same way.

```
$ cooltest search --split random data/drift.bin
```

```
Random split (seed 0): 250000 blocks for the search, 250000 for the test.
...
Z-score: 29.523383365280704
P-value: 2e-196
As the p-value < alpha 1e-4, the randomness hypothesis is REJECTED.
= Data is not random.
```

The random split puts a uniformly random half of the blocks into the search and
the rest into the evaluation, as if the blocks were shuffled and the file cut in
half. Because the halves are drawn independently of the data, no structure of
the file can line up with them. The seed defaults to 0, so the run is
reproducible; `--seed 1`, `--seed 2`, ... draw other halves, and give z-scores
of 29.0, 28.2, ... here.

```
$ cooltest search --split none data/drift.bin
```

```
Z-score: 41.35065284450376
P-value: 0e0
(Bonferroni-corrected for 74501504 functions of up to 3 bits, since the distinguisher was chosen on the same data; uncorrected p-value 0e0)
As the p-value < alpha 1e-4, the randomness hypothesis is REJECTED.
= Data is not random.
```

Without a split, the search and the evaluation both use the whole file. The
distinguisher is the best of 74 501 504 candidate functions -- every Boolean
function of at most three of the 128 bits -- so its p-value is multiplied by that
number. The correction is what keeps the test honest on random data:

```
$ cooltest search --split none data/good.bin
```

```
Z-score: 5.656688312667287
P-value: 6e-1
(Bonferroni-corrected for 74501504 functions of up to 3 bits, since the distinguisher was chosen on the same data; uncorrected p-value 7e-9)
As the p-value >= alpha 1e-4, the randomness hypothesis cannot be rejected.
= CoolTest could not find statistically significant non-randomness.
```

The best of 74 501 504 functions on random data has an uncorrected p-value of
7e-9, which would pass for a discovery; after the correction it is 0.6.

Without `--split`, CoolTest uses `--split default`: no split for histograms of
up to 4 bits, as above, and the golden-ratio split for wider ones. So
`cooltest search data/drift.bin` gives exactly the `--split none` result, and
`-k 5` or more would give a golden-ratio split.

Which one to use:

- `default` combines the most sensitive choice for each histogram width.
- `contiguous` gives results comparable with earlier versions of CoolTest,
  where it was the default.
- `golden` keeps a held-out evaluation, but is not fooled by data that change
  along the file.
- `random` does the same with a random half instead of a fixed sequence, and
  lets you repeat the test with other halves through `--seed`.
- `none` uses all of the data for both steps and is usually the most sensitive,
  as long as `k` is small. The correction grows very fast with `k`: for the 8-bit
  histograms `autotest` uses at block size 8 it is about 10^77, which is why
  `default` switches to `golden` above `k = 4`.

`--split` applies to autotest as well, per histogram search. The complementary
tests need no split, and `evaluate-distinguisher` always uses the whole file.

---

[All examples](README.md) · Next: [Run a complementary test](08-complementary-tests.md)
