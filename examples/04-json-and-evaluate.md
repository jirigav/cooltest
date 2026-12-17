# Example 4: Save the result as JSON and re-use the distinguisher

`-j` writes the full result to a JSON file: the arguments, the distinguisher,
the histogram and the p-value. `cooltest evaluate-distinguisher` then applies
that one saved distinguisher to fresh data, without searching again.

This matters for a genuinely independent verdict. A normal run either tests on
blocks the search never saw or corrects its p-value for the search, but if you
tune `-b` and `-k` against the same file until something rejects, the reported
p-value no longer accounts for all the configurations you tried. Freezing the
distinguisher and evaluating it on data it has never seen gives a p-value you
can quote.

```
$ mkdir -p out
$ head -c 4000000 data/biased.bin > out/train.bin
$ tail -c 4000000 data/biased.bin > out/holdout.bin
$ cooltest search -q -j out/result.json out/train.bin
```

The distinguisher is under the `dis` key of the JSON output, next to `result`,
`p-value`, `z-score` and the histogram:

```json
"dis": {
  "best_division": 4,
  "bits": [0, 1, 3],
  "block_size": 128,
  "sorted_indices": [4, 5, 7, 6, 2, 1, 3, 0]
}
```

`evaluate-distinguisher` reads it from the output file directly; a file with
only the `dis` part works too. The distinguisher carries its own block size and
bits, so `-b` and `-k` are not options of this command:

```
$ cooltest evaluate-distinguisher -d out/result.json out/holdout.bin
```

```
Distinguisher of out/result.json on out/holdout.bin (4.0 MB): 250000 blocks of 128 bits.
  The p-value is valid only if this file is disjoint from the data the distinguisher was found on.

Histogram(the discovered Boolean function returns 1 for values before the separator and 0 for values after the separator.):

x0 x1 x3                                                             vs expected
 0  0  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎   +9.7%
 1  0  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎   +9.5%
 1  1  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎ +10.5%
 0  1  1 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎  +10.1%
————————————————————————————————————————————————————————————————————————————————
 0  1  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎              -9.6%
 1  0  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎             -10.5%
 1  1  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎             -10.4%
 0  0  0 | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎              -9.2%

Z-score: 49.668
P-value: < 1e-300

Result: NOT RANDOM (p < 1e-300 < alpha 1e-4).
```

The rows keep the order of the search on `out/train.bin`, and the counts are
those of `out/holdout.bin`. There is no training split here, because the whole
input file is evaluated, so it is up to you to make sure the file is disjoint
from the training data. Above, the two halves were cut apart before the search
ever ran.

The JSON output of autotest (`cooltest -j out/result.json out/train.bin`) also
has a `dis` key: the distinguisher of its histogram search with the smallest
p-value, which `evaluate-distinguisher` reads the same way. Under `tests` it
lists every test autotest planned, with its p-value or why it did not run.

The same mechanism lets you carry a distinguisher between files: search once on
a sample from a generator, then evaluate it against every later batch the
generator produces, which is much cheaper than a fresh search each time.

---

[All examples](README.md) · Next: [Use the exit code in a script](05-exit-code.md)
