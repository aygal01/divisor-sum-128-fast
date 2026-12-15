#!/usr/bin/env python3
"""Sum of all positive divisors sigma(X) for up to 128 integers X < 2^62.

Reads /input/<id>.in (the only file there) and writes /output/<id>.out;
falls back to stdin/stdout for local testing. Method: trial division by
the primes below 100, a deterministic Miller-Rabin test for < 2^64
(the seven bases of Jim Sinclair), Pollard's rho with Brent's cycle
search and batched gcd for what is left, then sigma from the prime
factorisation as a product of geometric sums. All arithmetic is exact
Python integers, and every choice is fixed, so runs are deterministic.
"""
import os
import sys
from math import gcd, isqrt

# Primes below 100 by a tiny sieve; rho handles larger small factors.
_sieve = bytearray(b"\x01") * 100
_sieve[0:2] = b"\x00\x00"
for _i in range(2, 11):
    if _sieve[_i]:
        _sieve[_i * _i :: _i] = b"\x00" * len(_sieve[_i * _i :: _i])
SMALL = [i for i in range(100) if _sieve[i]]


def is_prime(n):
    """Deterministic for n < 2^64."""
    for p in SMALL:
        if p * p > n:
            return True
        if n % p == 0:
            return n == p
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def rho(n):
    """A nontrivial factor of composite n, by Pollard-Brent.

    Tries polynomial x^2 + c for c = 1, 2, ... from a fixed start, so a
    number whose cycle closes without a factor (g == n even after
    backtracking) simply moves on to the next constant.
    """
    if n % 2 == 0:
        return 2
    c = 1
    while True:
        y, r, g = 2, 1, 1
        m = 64
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            q = 1
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(abs(x - ys), n)
        if g != n:
            return g
        c += 1


def sigma(n, cache):
    if n in cache:
        return cache[n]
    factors = {}
    stack = [n]
    while stack:
        v = stack.pop()
        if v == 1:
            continue
        for p in SMALL:
            if p * p > v:
                break
            if v % p == 0:
                e = 0
                while v % p == 0:
                    v //= p
                    e += 1
                factors[p] = factors.get(p, 0) + e
                if v == 1:
                    break
        if v == 1:
            continue
        r = isqrt(v)
        if r * r == v:
            stack += [r, r]
        elif is_prime(v):
            factors[v] = factors.get(v, 0) + 1
        else:
            d = rho(v)
            stack += [d, v // d]
    total = 1
    for p, e in factors.items():
        total *= (pow(p, e + 1) - 1) // (p - 1)
    cache[n] = total
    return total


def main():
    names = []
    if os.path.isdir("/input"):
        names = [f for f in os.listdir("/input") if f.endswith(".in")]
    if names:
        with open("/input/" + names[0], "rb") as fh:
            data = fh.read().split()
    else:
        data = sys.stdin.buffer.read().split()
    nums = [int(tok) for tok in data[1 : 1 + int(data[0])]] if data else []
    cache = {}
    out = "\n".join(str(sigma(x, cache)) for x in nums) + "\n"
    if names:
        os.makedirs("/output", exist_ok=True)
        with open("/output/" + names[0][:-3] + ".out", "w") as fh:
            fh.write(out)
    else:
        sys.stdout.write(out)


if __name__ == "__main__":
    main()
