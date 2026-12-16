# Example 5: Use the exit code in a script

CoolTest returns exit codes so that the result can be automatically processed, the same for
autotest and for every command. In such case `-q` can be used to suppress progress bars and
status messages.

| Exit status | Meaning |
| --- | --- |
| 0 | No statistically significant non-randomness found |
| 1 | Randomness hypothesis rejected — the data is not random |
| 2 | CoolTest failed to run (unreadable file, bad arguments, input too small) |

```
$ cooltest -q data/good.bin
  exit 0 -> good.bin: no significant non-randomness found
$ cooltest -q data/biased.bin
  exit 1 -> biased.bin: REJECTED, data is not random
```

Distinguish status 1 from status 2 rather than testing for "non-zero" — a typo
in a path would otherwise read as a failed randomness test:

```bash
if cooltest -q "$file"; then
    echo "PASS: $file"
elif [ $? -eq 1 ]; then
    echo "FAIL: $file is not random"
    exit 1
else
    echo "ERROR: cooltest could not run"
    exit 2
fi
```

---

[All examples](README.md) · Next: [Larger blocks, multiple threads](06-threads.md)
