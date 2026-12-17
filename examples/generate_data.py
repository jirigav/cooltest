#!/usr/bin/env python3
"""Generates the sample data files used by the CoolTest examples.

Every generator is seeded, so re-running this script reproduces byte-identical data.

Usage:
    python3 generate_data.py [--size-mb 8] [--out-dir data]
"""

import argparse
import hashlib
import os
import random


def good(size, seed=1):
    """SHAKE-128 output, a cryptographic generator seeded for reproducibility. Passes CoolTest."""
    return hashlib.shake_128(f"cooltest example {seed}".encode()).digest(size)


def mt(size, seed=1):
    """Mersenne Twister output (Python's `random`).

    Passes the histogram search, but every output bit is a linear function of earlier bits,
    which the linear-complexity test finds.
    """
    return random.Random(seed).randbytes(size)


def biased(size, block_bytes=16, bit=3, extra=0.1, seed=2):
    """Mersenne Twister blocks in which one bit position is slightly skewed towards 1.

    Every other bit is fair, so no single-bit frequency count over the whole
    file looks unusual -- the bias only shows up once blocks are aligned.
    With `extra` = 0.1 the biased bit is 1 with probability 0.1 + 0.9 * 0.5 = 0.55.
    """
    rng = random.Random(seed)
    data = bytearray(rng.randbytes(size))
    byte_index, mask = bit // 8, 1 << (7 - bit % 8)
    for start in range(0, size - block_bytes + 1, block_bytes):
        if rng.random() < extra:
            data[start + byte_index] |= mask
    return bytes(data)


def lcg(size, seed=3):
    """Low 32 bits of a power-of-two-modulus linear congruential generator.

    The classic glibc-style constants. The low bits of such a generator have
    very short periods -- bit 0 simply alternates -- which CoolTest picks up
    immediately at any block size.
    """
    state = seed
    out = bytearray()
    while len(out) < size:
        state = (state * 1103515245 + 12345) & 0xFFFFFFFF
        out += state.to_bytes(4, "little")
    return bytes(out[:size])


def counter(size, block_bytes=16):
    """A plain incrementing counter: not random at all, by construction.

    The high bytes of each block barely ever change, so the distinguisher found
    here is about as strong as a distinguisher gets.
    """
    out = bytearray()
    i = 0
    while len(out) < size:
        out += i.to_bytes(block_bytes, "big")
        i += 1
    return bytes(out[:size])


def drift(size, block_bytes=16, extra=0.1, seed=4):
    """Mersenne Twister blocks whose dependency changes halfway through the file.

    In the first half, bit 0 of a block copies bit 3 a little more often than chance; in the
    second half, bit 0 is instead set a little more often than chance. This is what data look like
    when a counter feeds a weak function and a high counter bit flips partway through: whatever
    is learned on the first half of the file does not hold on the second.
    """
    rng = random.Random(seed)
    data = bytearray(rng.randbytes(size))
    n_blocks = size // block_bytes
    for i in range(n_blocks):
        if rng.random() < extra:
            first = i * block_bytes
            if i < n_blocks // 2:
                bit3 = (data[first] >> 4) & 1
                data[first] = (data[first] & 0x7F) | (bit3 << 7)
            else:
                data[first] |= 0x80
    return bytes(data)


def parity(size, extra=0.02, seed=5):
    """SHAKE-128 output in which four bits of each 32-bit word have even parity a little more
    often than chance: bit 3 of each of its bytes, bits 3, 11, 19 and 27 of a 32-bit block.

    Any three of the four bits are fair and independent, so no histogram of at most 3 bits can
    see the dependency, and the quick level of autotest passes the file. The 4- and 5-bit
    histograms of `--level medium` find it. With `extra` = 0.02 the parity is even with
    probability 0.5 + 0.01.
    """
    data = bytearray(hashlib.shake_128(f"cooltest parity {seed}".encode()).digest(size))
    rng = random.Random(seed)
    for start in range(0, size - 3, 4):
        if rng.random() < extra:
            # Bit 3 of byte 0 (mask 0x10) is flipped when the four bits have odd parity.
            data[start] ^= (data[start] ^ data[start + 1] ^ data[start + 2] ^ data[start + 3]) & 0x10
    return bytes(data)


GENERATORS = {
    "good.bin": (good, "SHAKE-128 -- expected to pass"),
    "mt.bin": (mt, "Mersenne Twister -- passes the histogram search, fails linear complexity"),
    "biased.bin": (biased, "one bit per block skewed to p=0.55 -- expected to fail"),
    "lcg.bin": (lcg, "weak LCG, low bits -- expected to fail"),
    "counter.bin": (counter, "incrementing counter -- expected to fail badly"),
    "drift.bin": (drift, "dependency changes halfway through -- missed by --split contiguous"),
    "parity.bin": (parity, "4-bit parity slightly biased -- passes quick, fails --level medium"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size-mb", type=float, default=8.0,
                        help="size of each generated file in MB (default: 8)")
    parser.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "data"),
                        help="directory to write the files into (default: ./data)")
    args = parser.parse_args()

    size = int(args.size_mb * 1000 * 1000)
    os.makedirs(args.out_dir, exist_ok=True)

    for name, (generate, description) in GENERATORS.items():
        path = os.path.join(args.out_dir, name)
        with open(path, "wb") as f:
            f.write(generate(size))
        print(f"{path:<24} {size:>10} bytes  ({description})")


if __name__ == "__main__":
    main()
