# Example 1: Test a file with the default settings

The default configuration uses 128-bit blocks, 3-bit histograms and
alpha = 0.0001. CoolTest searches all of the file for a distinguisher, evaluates 
it on the whole file, and corrects the p-value for the search (see [Example 7](07-split-modes.md) 
for the other ways to divide the data). It is a reasonable thing to try if you don't have additional
information about your data and want only a single very fast test.

```
$ cooltest data/good.bin
```

```
P-value: 8e-1
As the p-value >= alpha 1e-4, the randomness hypothesis cannot be rejected.
= CoolTest could not find statistically significant non-randomness.
```

The best distinguisher CoolTest could build (bits 78, 96 and 104, z-score 4.1) has its p-value
above the default significance level therefore the data cannot be 

The same command on the biased file:

```
$ cooltest data/biased.bin
```

```
Distinguisher: Histogram { bits: [0, 3], sorted indices: [3, 2, 0, 1], best_division: 2, z_score: 70.8916974546385 }

x0 x3 | [11] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
x0 x3 | [01] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
————————————————————————————————————————————————————————————————————————————————
x0 x3 | [00] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎
x0 x3 | [10] | ∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎∎

Z-score: 70.8916974546385
P-value: 0e0
(Bonferroni-corrected for 81536 functions of up to 2 bits, since the distinguisher was chosen on the same data; uncorrected p-value 0e0)
As the p-value < alpha 1e-4, the randomness hypothesis is REJECTED.
= Data is not random.
```

CoolTest recovered exactly the bit that was tampered with. The bit values in
each row are printed in the order the bits are listed, so `[01]` means x0 = 0
and x3 = 1: the two rows above the separator are the ones with x3 = 1, and they
are visibly taller than the two with x3 = 0. P-value 0 (less than 10^-300 cannot 
be represented with 64-bit integers) indicates very strong pattern in the data,
far too strong for the correction to matter. 

---

[All examples](README.md) · Next: [Let autotest pick the configuration](02-autotest.md)
