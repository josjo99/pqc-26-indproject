#!/usr/bin/env python3
# usage: compute the potentially admissible Crossbred parameters (D, d, k) of
# a system of m quadratic equations in n variables over F2, following
#   Vidal, Delaplace, Ionica: "An analysis of the Crossbred algorithm for the
#   MQ problem" (series G and J, Definition 7), and
#   "Improved preprocessing for the Crossbred algorithm and application to
#   the MQ problem" (Corollary 1: r = N + n - k - 1).
#
# This is the reference implementation (exact integer arithmetic) of
# src/mqsolver/prep_est.c, which is used by the solver itself.
import argparse
import sys
from math import comb


def gbinom(n, j):
    """coefficient of t^j in (1+t)^n for any integer n"""
    r = 1
    for i in range(j):
        r = r * (n - i) // (i + 1)
    return r


def pw(a, b, e, xm, ym):
    """(1 + X^a Y^b)^e truncated"""
    d = {}
    j = 0
    while a * j <= xm and b * j <= ym:
        d[(a * j, b * j)] = gbinom(e, j)
        j += 1
    return d


def mul(p, q, xm, ym):
    c = {}
    for (i, j), u in p.items():
        for (k, l), v in q.items():
            if i + k <= xm and j + l <= ym:
                c[(i + k, j + l)] = c.get((i + k, j + l), 0) + u * v
    return c


def prefix(t, xm, ym):
    """multiply by 1 / ((1 - X)(1 - Y))"""
    for i in range(xm + 1):
        for j in range(1, ym + 1):
            t[(i, j)] = t.get((i, j), 0) + t.get((i, j - 1), 0)
    for j in range(ym + 1):
        for i in range(1, xm + 1):
            t[(i, j)] = t.get((i, j), 0) + t.get((i - 1, j), 0)
    return t


def series_g(m, n, k, D, d):
    """g^k_{D,d}: coefficient of X^D Y^d in G (Proposition 3)"""
    xm, ym = D, D + 1
    a = pw(1, 0, n - k, xm, ym)
    b = mul(mul(a, pw(1, 1, k, xm, ym), xm, ym), pw(2, 2, -m, xm, ym), xm, ym)
    t = {}
    for key in set(a) | set(b):
        diff = a.get(key, 0) - b.get(key, 0)
        if diff:
            i, j = key
            t[(i, j)] = t.get((i, j), 0) - diff
            t[(i, 0)] = t.get((i, 0), 0) + diff
    return prefix(t, xm, ym).get((D, d), 0)


def series_j(m, n, k, D, d):
    """coefficient of X^D Y^d in J (Proposition 4)"""
    xm, ym = D, d
    p = mul(mul(pw(1, 0, n - k, xm, ym), pw(1, 1, k, xm, ym), xm, ym),
            pw(2, 2, -m, xm, ym), xm, ym)
    q = mul(pw(1, 0, n, xm, ym), pw(2, 0, -m, xm, ym), xm, ym)
    r = mul(pw(0, 1, k, xm, ym), pw(0, 2, -m, xm, ym), xm, ym)
    t = {}
    for dct, s in ((p, 1), (q, -1), (r, -1)):
        for key, v in dct.items():
            t[key] = t.get(key, 0) + s * v
    return prefix(t, xm, ym).get((D, d), 0)


def dreg(m, n):
    """first degree with a non-positive coefficient in (1+X)^n / (1+X^2)^m"""
    top = n + 1
    a = [comb(n, i) for i in range(top + 1)]
    b = [0] * (top + 1)
    for j in range(top // 2 + 1):
        b[2 * j] = (-1) ** j * comb(m + j - 1, j)
    for i in range(top + 1):
        if sum(a[j] * b[i - j] for j in range(i + 1)) <= 0:
            return i
    return top + 1


def nvec(k, d):
    return sum(comb(k, i) for i in range(d + 1))


def nl_cols(n, k, D, d):
    return sum(comb(k, a) * comb(n - k, t - a)
               for t in range(2, D + 1) for a in range(d + 1, t + 1))


def rows_pruned(m, n, D):
    rows = m * (n + 1)
    if D >= 4:
        rows += m * comb(n, 2) - m * (m + 1) // 2
    return rows


def rows_full(m, n, D):
    return m * (n + 1) + (m * comb(n, 2) if D >= 4 else 0)


def admissible(m, n, k, D, d=1):
    if k < 2 or k + 1 >= n or d < 1 or d >= D:
        return False
    return (series_j(m, n, k, D, d) >= 0 and D < dreg(m, n)
            and d < dreg(m, k))


def max_k(m, n, D, d=1):
    for k in range(n - 2, 1, -1):
        if admissible(m, n, k, D, d):
            return k
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('-n', type=int, required=True, help='number of variables')
    ap.add_argument('-m', type=int, help='number of equations (default 2n)')
    ap.add_argument('-D', type=int, nargs='+', default=[3, 4],
                    help='degrees of the Macaulay matrix. Default is 3 4')
    ap.add_argument('-d', type=int, default=1, help='default is 1')
    ap.add_argument('--best', action='store_true',
                    help='print only "D k" of the cheapest admissible '
                    'parameters (largest k, then smallest D)')
    ap.add_argument('--k-only', type=int, metavar='D',
                    help='print only the largest admissible k for this D '
                    '(0 if none)')
    args = ap.parse_args()
    m = args.m if args.m else 2 * args.n
    n, d = args.n, args.d

    if args.k_only is not None:
        print(max_k(m, n, args.k_only, d))
        return 0

    if args.best:
        cands = [(max_k(m, n, D, d), D) for D in args.D]
        cands = [(k, D) for k, D in cands if k]
        if not cands:
            return 1
        k, D = sorted(cands, key=lambda c: (-c[0], c[1]))[0]
        print(D, k)
        return 0

    print("m=%d n=%d d=%d  Dreg=%d" % (m, n, d, dreg(m, n)))
    print("%2s %3s %12s %12s %10s %8s %6s %5s %s" % (
        'D', 'k', 'rows(full)', 'rows(pruned)', 'nl cols', 'g', 'N',
        'keq', 'J  admissible'))
    for D in args.D:
        best = max_k(m, n, D, d)
        for k in range(max(2, best - 3), min(n - 2, best + 2) + 1):
            g = series_g(m, n, k, D, d)
            j = series_j(m, n, k, D, d)
            print("%2d %3d %12d %12d %10d %8d %6d %5d %d  %s%s" % (
                D, k, rows_full(m, n, D), rows_pruned(m, n, D),
                nl_cols(n, k, D, d), g, nvec(k, d), nvec(k, d) + n - k - 1,
                j, 'yes' if admissible(m, n, k, D, d) else 'no',
                '   <- max k' if k == best else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
