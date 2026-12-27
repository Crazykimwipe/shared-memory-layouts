"""Exact scalar bank-layout solver when a tile has eight words per bank.

A vector is a nonnegative integer, bit 0 first. A pattern is an ordered list
of independent directions, one per lane bit. It requests every affine coset,
one complete, distinct-address phase at a time. Only the order of lanes and
the order of cosets depend on the choice of basis. This is a standalone
reference implementation for small tiles, with no external dependencies.
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path


SIX = ((1, 2, 4), (1, 18, 38), (2, 9, 37), (3, 29, 37),
       (13, 23, 36), (15, 22, 36))


def axes(n):
    return tuple(1 << i for i in range(n))


def span(basis):
    values = [0]
    for v in basis:
        values += [u ^ v for u in values]
    return values


def complete(n, basis, choices=None):
    """Append independent directions, trying the supplied order."""
    result = list(basis)
    if choices is None:
        choices = axes(n)
    live = set(span(result))
    if len(live) != 1 << len(result):
        raise ValueError("dependent basis")
    for v in choices:
        if v not in live:
            result.append(v)
            live |= {u ^ v for u in live}
    return tuple(result)


def invert_basis(basis):
    """Coordinates of each integer vector in a given ordered basis."""
    out = [None] * (1 << len(basis))
    for mask, value in enumerate(span(basis)):
        if out[value] is not None:
            raise ValueError("basis is singular")
        out[value] = mask
    return out


def spaces(n, d):
    """All d-spaces exactly once by reduced pivot columns, plus their span."""
    for piv in itertools.combinations(range(n), d):
        base = tuple(1 << i for i in piv)
        free = [(i, 1 << j) for i, p in enumerate(piv)
                for j in range(p) if j not in piv]
        for m in range(1 << len(free)):
            v = list(base)
            for i, (row, mask) in enumerate(free):
                if (m >> i) & 1:
                    v[row] |= mask
            yield tuple(v), span(v)


def h(s):
    x, y, z = (s >> i & 1 for i in range(3))
    return (y & z) | (x & z) << 1 | (x & y) << 2


def swizzle(x, b=5):
    """Bits 0,...,b-4 pass through, then the three bank bits, then the row."""
    return x ^ (h(x >> b) << (b - 3))


def safe_differences():
    """Definition-level test on all pairs in the 64-chunk tile."""
    return {v for v in range(1, 64)
            if all((swizzle(x, 3) ^ swizzle(x ^ v, 3)) & 7 for x in range(64))}


def safe_planes():
    good = safe_differences()
    return [v for v, U in spaces(6, 3) if set(U[1:]) <= good]


def patterns(name="six", b=5):
    """Canonical witnesses and a matched negative control."""
    if b < 3:
        raise ValueError("the named examples have b >= 3")
    if name == "six":
        source = SIX
    elif name == "control":
        source = (SIX[0], SIX[1], SIX[2], SIX[4], SIX[5], SIX[0])
    elif name == "all":
        source = safe_planes()
    elif name == "balanced":
        # One of the two families on the hyperbolic quadric.
        source = [B for B in safe_planes() if len(set(span(B)) & set(range(8))) in (2, 8)]
        assert len(source) == 15
    else:
        raise ValueError(f"unknown example {name}")
    return [axes(b-3) + tuple(v << (b-3) for v in B) for B in source]


def validate(n, times):
    b = n - 3
    if b < 1 or not times:
        raise ValueError("need n >= 4 and a nonempty pattern list")
    for B in times:
        if (len(B) != b or any(type(x) is not int or not 0 < x < 1 << n for x in B)
                or len(set(span(B))) != 1 << b):
            raise ValueError(f"expected {b} independent directions in {n} bits, got {B}")


def phases(n, B):
    chunk = span(B)
    for shift in span(complete(n, B)[len(B):]):
        yield [u ^ shift for u in chunk]


def loads(n, times, perm):
    """List of per-warp maximum bank multiplicities for each instruction."""
    if len(perm) != 1 << n or len(set(perm)) != 1 << n or min(perm) < 0:
        raise ValueError("layout must be injective and nonnegative")
    mask = (1 << (n-3))-1
    return [[max(Counter(perm[x] & mask for x in row).values())
             for row in phases(n, B)] for B in times]


def metrics(n, times, perm):
    profile = loads(n, times, perm)
    return dict(words=max(perm)+1, worst=max(map(max, profile)),
                phase_sum=sum(map(sum, profile)), maxima=list(map(max, profile)))


def mass_vector(n, times, weights=None):
    if weights is None:
        weights = [1] * len(times)
    if len(weights) != len(times) or any(w < 0 for w in weights) or not sum(weights)>0:
        raise ValueError("need one nonnegative weight per pattern and positive total")
    mass = [0] * (1 << n)
    for B, w in zip(times, weights):
        for v in span(B)[1:]:
            mass[v] += w
    return mass


def linear_optimum(n, times, weights=None):
    """Minimize total weighted excess per phase over ALL linear layouts."""
    validate(n, times)
    mass = mass_vector(n, times, weights)
    hist = Counter()
    best = axes(n)[-3:]
    best_cost = sum(mass[v] for v in span(best)[1:])
    for K, U in spaces(n, 3):
        cost = sum(mass[v] for v in U[1:])
        hist[cost] += 1
        if cost < best_cost:
            best, best_cost = K, cost
    order = complete(n, best)
    basis = order[3:] + best
    return dict(cost=best_cost, kernel=best, basis=basis, histogram=dict(sorted(hist.items())),
                count=sum(hist.values()), permutation=invert_basis(basis))


def circuit(n, B0, E):
    """Look for a rank-six eight-point circuit through 0 in the complement.

    Use one point in each nonzero B0-coset. The seventh lift is forced by
    zero total XOR. The first six must be independent, and every difference
    must be in E. Assumes a successful linear layout was already excluded.
    """
    b = n - 3
    extra = complete(n, B0)[b:]
    fibers = span(B0)
    groups = [[v ^ t for t in fibers if v ^ t in E] for v in span(extra)[1:]]
    if not all(groups):
        return None
    order = sorted(range(7), key=lambda j: len(groups[j]))
    live = [0]
    chosen = [0] * 7

    def search(k, total):
        if k == 6:
            if total not in E or any(total ^ p not in E for p in chosen if p):
                return None
            chosen[order[k]] = total
            return [0] + chosen
        j = order[k]
        for v in groups[j]:
            if v in live or any(v ^ p not in E for p in chosen if p):
                continue
            chosen[j] = v
            m = len(live)
            live.extend([v ^ w for w in live])
            ans = search(k+1, total ^ v)
            if ans:
                return ans
            del live[m:]
            chosen[j] = 0
        return None
    return search(0, 0)


def synthesize(n, times):
    """Return a solution, or certify infeasibility in the all-coset model."""
    linear = linear_optimum(n, times)
    b = n-3
    if not linear["cost"]:
        result = dict(kind="linear", basis=linear["basis"], permutation=linear["permutation"])
    elif b < 3:
        result = dict(kind="impossible")
    else:
        mass = mass_vector(n, times)
        E = {v for v in range(1, 1 << n) if not mass[v]}
        # The direct coordinates are common and worth testing before search.
        if all((swizzle(x, b) ^ swizzle(x ^ v, b)) & ((1 << b)-1)
               for v, w in enumerate(mass) if w for x in range(1 << n)):
            basis = axes(n)
        else:
            A = circuit(n, times[0], E)
            if A is None:
                basis = None
            else:
                products = (A[2] ^ A[4] ^ A[6], A[1] ^ A[4] ^ A[5], A[1] ^ A[2] ^ A[3])
                tail = complete(n, products, times[0])[3:]
                basis = tail + products + (A[1], A[2], A[4])
                if len(basis) != n:
                    raise AssertionError("incorrect circuit coordinates")
        if basis:
            result = dict(kind="quadratic", basis=basis,
                          permutation=[swizzle(x, b) for x in invert_basis(basis)])
        else:
            result = dict(kind="impossible")
    if "permutation" in result:
        assert metrics(n, times, result["permutation"])["worst"] == 1
    result["linear_excess"] = linear["cost"]
    result["linear_count"] = linear["count"]
    result["linear_kernel"] = linear["kernel"]
    return result


def cuda_function(n, result):
    """Emit a straight-line reference CUDA/C++ address function."""
    if "basis" not in result:
        raise ValueError("there is no conflict-free solution")
    basis = tuple(result["basis"])
    lines = ["#ifdef __CUDACC__", "__host__ __device__", "#endif",
             "static inline unsigned bank_address(unsigned x) {"]
    if basis != axes(n):
        coords = invert_basis(basis)
        lines.append("    x = " + " ^\n        ".join(
            f"((0u-((x>>{j})&1u))&{coords[1<<j]}u)" for j in range(n)) + ";")
    if result["kind"] == "quadratic":
        lines += [f"    unsigned s = x >> {n-3};",
                  "    unsigned h = ((s >> 1) & (s >> 2) & 1u)",
                  "               | (((s & 1u) & (s >> 2)) << 1)",
                  "               | (((s & 1u) & (s >> 1)) << 2);",
                  "    x ^= h;" if n==6 else f"    x ^= h << {n-6};"]
    lines.extend(["    return x;", "}"])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help='JSON with integer "n" and "patterns" basis arrays')
    parser.add_argument("--example", choices=["six","balanced","control","all"], default="six")
    parser.add_argument("--bits", type=int, default=5, help="bank bits for named examples")
    parser.add_argument("--cuda", action="store_true", help="print just the generated address function")
    parser.add_argument("--table", action="store_true", help="include the permutation in JSON")
    args=parser.parse_args()
    if args.input:
        spec=json.loads(args.input.read_text(encoding="utf-8-sig"))
        n, family = spec["n"], spec["patterns"]
    else:
        n, family = args.bits+3, patterns(args.example, args.bits)
    result = synthesize(n, family)
    if args.cuda:
        print(cuda_function(n, result))
    else:
        if not args.table:
            result.pop("permutation", None)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
