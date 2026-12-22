"""Where NumPy sums floats pairwise and where it does not: error and time per case.

`np.add.reduce` sums pairwise only inside one call of its inner loop with a scalar
accumulator: along the axis that is fastest in memory, and within one buffer of 8192
elements if the data has to be cast. This script measures what that means for `np.sum`
and its relatives.

The error is |result - reference| in ulp (unit in the last place) of the reference, where
the reference is the exact result rounded to the dtype of the result. Exact sums are
`math.fsum`; exact means, variances and weighted averages come from integer arithmetic.

Run: uv run --no-project --with numpy python numpy_gaps.py [n] [trials]
"""
import math
import operator
import platform
import subprocess
import sys
import time
from decimal import Decimal, getcontext
from fractions import Fraction
from functools import cached_property
from itertools import compress

import numpy as np

KINDS = ("one sign", "mixed sign")


def datasets(n, seed):
    """Two kinds of data, each as 2 x n float64 values."""
    rng = np.random.default_rng([seed, n])
    g = rng.normal(size=(2, n))
    yield KINDS[0], -0.5 * g * g - 0.9189385332046727  # log N(0,1) density at normal samples
    yield KINDS[1], rng.normal(0, 20, (2, n))


def scaled_ints(values):
    """Integers X and k with values[i] == X[i] / 2**k exactly."""
    ratios = [v.as_integer_ratio() for v in values]
    k = max(d.bit_length() for _, d in ratios) - 1
    return [p << (k - d.bit_length() + 1) for p, d in ratios], k


def fsum_rows(a):
    """Exact sum of each row of a 2-D array."""
    return [math.fsum(r) for r in a.tolist()]


def sqrt_exact(f):
    getcontext().prec = 60
    return float((Decimal(f.numerator) / Decimal(f.denominator)).sqrt())


class Data:
    """One random data set and everything derived from it, computed on first use."""

    def __init__(self, xx, seed):
        self.xx = np.ascontiguousarray(xx)
        self.x, self.x2 = self.xx
        self.n = self.x.size
        self.rng = np.random.default_rng([99, seed])

    def gaps(self, a, axis):
        """A view of `a` inside an array that is twice as long along `axis`."""
        shape = list(a.shape)
        shape[axis] *= 2
        big = self.rng.normal(size=shape).astype(a.dtype)
        idx = [slice(None)] * a.ndim
        idx[axis] = slice(None, None, 2)
        big[tuple(idx)] = a
        return big[tuple(idx)]

    def skip_column(self, a):
        """A view of `a` that leaves out the first column of a wider array."""
        big = self.rng.normal(size=(a.shape[0], a.shape[1] + 1))
        big[:, 1:] = a
        return big[:, 1:]

    # exact references
    S = cached_property(lambda d: math.fsum(d.x))
    S2 = cached_property(lambda d: math.fsum(d.x2))
    S32 = cached_property(lambda d: math.fsum(d.x32.tolist()))
    ints = cached_property(lambda d: scaled_ints(d.x.tolist()))
    row_sums = cached_property(lambda d: fsum_rows(d.sq_c))
    col_sums = cached_property(lambda d: fsum_rows(d.sq_c.T))

    @cached_property
    def mean_exact(d):
        X, k = d.ints
        return Fraction(sum(X), d.n << k)

    @cached_property
    def var_exact(d):
        X, k = d.ints
        s, n = sum(X), d.n
        return Fraction(sum((n * v - s) ** 2 for v in X), n**3 << (2 * k))

    @cached_property
    def average_exact(d):
        X, k = d.ints
        W, _ = scaled_ints(d.w.tolist())
        return Fraction(sum(map(operator.mul, X, W)), sum(W) << k)

    @cached_property
    def nansum_exact(d):
        X, k = d.ints
        return Fraction(sum(compress(X, (~d.nan_at).tolist())), 1 << k)

    @cached_property
    def trapezoid_exact(d):
        X, k = d.ints
        return Fraction(2 * sum(X) - X[0] - X[-1], 2 << k)

    @cached_property
    def bin_sums(d):
        order = np.argsort(d.idx, kind="stable")
        cuts = np.searchsorted(d.idx[order], np.arange(1, 100))
        return [math.fsum(p) for p in np.split(d.x[order], cuts)]

    # memory layouts of the same values
    tall_c = cached_property(lambda d: np.ascontiguousarray(d.xx.T))  # (n, 2)
    tall_f = cached_property(lambda d: np.asfortranarray(d.xx.T))
    wide_f = cached_property(lambda d: np.asfortranarray(d.xx))  # (2, n)
    sq_c = cached_property(lambda d: d.x.reshape(-1, 1000))  # (n / 1000, 1000)
    sq_f = cached_property(lambda d: np.asfortranarray(d.sq_c))
    cube = cached_property(lambda d: d.x.reshape(100, 100, -1))
    cube_f = cached_property(lambda d: np.asfortranarray(d.cube))
    x_gap = cached_property(lambda d: d.gaps(d.x, 0))
    sq_gap_cols = cached_property(lambda d: d.gaps(d.sq_c, 1))
    sq_gap_rows = cached_property(lambda d: d.gaps(d.sq_c, 0))
    sq_skip = cached_property(lambda d: d.skip_column(d.sq_c))
    long_skip = cached_property(lambda d: d.skip_column(d.x.reshape(-1, 5000)))
    tall_skip = cached_property(lambda d: d.skip_column(d.x.reshape(-1, 2)))
    x_be = cached_property(lambda d: d.x.astype(">f8"))
    x32 = cached_property(lambda d: d.x.astype(np.float32))
    tall32 = cached_property(lambda d: d.tall_c.astype(np.float32))
    z = cached_property(lambda d: d.x + 1j * d.x2)
    z_tall = cached_property(lambda d: np.ascontiguousarray(np.stack([d.z, d.z], axis=1)))
    z_gap = cached_property(lambda d: d.gaps(d.z, 0))
    out0 = cached_property(lambda d: np.empty(()))

    @cached_property
    def x_unaligned(d):
        a = np.frombuffer(bytearray(8 * d.n + 1), dtype=np.float64, count=d.n, offset=1)
        a[:] = d.x
        assert not a.flags.aligned
        return a

    # other inputs
    ones = cached_property(lambda d: np.ones(d.n))
    all_true = cached_property(lambda d: np.ones(d.n, bool))
    half = cached_property(lambda d: d.rng.random(d.n) < 0.5)
    most = cached_property(lambda d: d.rng.random(d.n) < 0.99)
    half_sum = cached_property(lambda d: math.fsum(d.x[d.half]))
    most_sum = cached_property(lambda d: math.fsum(d.x[d.most]))
    masked = cached_property(lambda d: np.ma.array(d.x, mask=~d.half))
    w = cached_property(lambda d: d.rng.random(d.n))
    nan_at = cached_property(lambda d: d.rng.random(d.n) < 0.01)
    x_nan = cached_property(lambda d: np.where(d.nan_at, np.nan, d.x))
    zeros_idx = cached_property(lambda d: np.zeros(d.n, np.intp))
    idx = cached_property(lambda d: d.rng.integers(0, 100, d.n))
    centers = cached_property(lambda d: (d.idx + 0.5) / 100)
    mid = cached_property(lambda d: np.full(d.n, 0.5))
    edges = cached_property(lambda d: np.linspace(0, 1, 101))
    seg = cached_property(lambda d: np.arange(0, d.n, 1000))
    xi = cached_property(lambda d: d.rng.integers(0, 2**40, d.n))
    xi_mean = cached_property(lambda d: Fraction(sum(d.xi.tolist()), d.n))


def add_at(d, index):
    out = np.zeros(int(index.max()) + 1)
    np.add.at(out, index, d.x)
    return out


CASES = []


def case(name, expect, run=None, ref=None, alt=None, elems=1):
    """`alt` is the same operation on the same values in another memory layout."""
    CASES.append((name, expect, run, ref, alt, elems))


def section(title):
    CASES.append((title, None, None, None, None, 0))


PW, RUN, BUF = "pairwise", "no, running sum", "pairwise per buffer of 8192"
BLOCKS = "no, running sum per block of 65536"
BUF8, ROWS = "pairwise per buffer of 8 rows", "pairwise per row, running sum over rows"

section("1-D, contiguous")
case("`x.sum()`", PW, lambda d: d.x.sum(), lambda d: d.S)

section("2-D, sum over the long axis (n elements per result)")
case("`a.sum(axis=0)`, shape (n, 2), C order", RUN, lambda d: d.tall_c.sum(axis=0),
     lambda d: [d.S, d.S2], lambda d: d.tall_f.sum(axis=0), 2)
case("`a.sum(axis=0)`, shape (n, 2), F order", PW, lambda d: d.tall_f.sum(axis=0),
     lambda d: [d.S, d.S2], lambda d: d.tall_c.sum(axis=0), 2)
case("`a.sum(axis=1)`, shape (2, n), C order", PW, lambda d: d.xx.sum(axis=1),
     lambda d: [d.S, d.S2], lambda d: d.wide_f.sum(axis=1), 2)
case("`a.sum(axis=1)`, shape (2, n), F order", RUN, lambda d: d.wide_f.sum(axis=1),
     lambda d: [d.S, d.S2], lambda d: d.xx.sum(axis=1), 2)

section("2-D, shape (n/1000, 1000): 1000 elements per result")
case("`a.sum(axis=0)`, C order", RUN, lambda d: d.sq_c.sum(axis=0), lambda d: d.col_sums,
     lambda d: d.sq_f.sum(axis=0))
case("`a.sum(axis=1)`, C order", PW, lambda d: d.sq_c.sum(axis=1), lambda d: d.row_sums,
     lambda d: d.sq_f.sum(axis=1))
case("`a.sum(axis=0)`, F order", PW, lambda d: d.sq_f.sum(axis=0), lambda d: d.col_sums,
     lambda d: d.sq_c.sum(axis=0))
case("`a.sum(axis=1)`, F order", RUN, lambda d: d.sq_f.sum(axis=1), lambda d: d.row_sums,
     lambda d: d.sq_c.sum(axis=1))
case("`a.sum()`, C order", PW, lambda d: d.sq_c.sum(), lambda d: d.S, lambda d: d.sq_f.sum())
case("`a.sum()`, F order", PW, lambda d: d.sq_f.sum(), lambda d: d.S, lambda d: d.sq_c.sum())

section("3-D, shape (100, 100, n/10000), C order")
case("`a.sum(axis=(1, 2))`", PW, lambda d: d.cube.sum(axis=(1, 2)),
     lambda d: [math.fsum(d.cube[i].ravel()) for i in range(100)],
     lambda d: d.cube_f.sum(axis=(1, 2)))
case("`a.sum(axis=(0, 2))`", ROWS,
     lambda d: d.cube.sum(axis=(0, 2)),
     lambda d: [math.fsum(d.cube[:, i].ravel()) for i in range(100)],
     lambda d: d.cube_f.sum(axis=(0, 2)))
case("`a.sum(axis=(0, 1))`", RUN, lambda d: d.cube.sum(axis=(0, 1)),
     lambda d: [math.fsum(d.cube[:, :, i].ravel()) for i in range(d.cube.shape[2])],
     lambda d: d.cube_f.sum(axis=(0, 1)))
case("`a.transpose(1, 0, 2).sum()`", "pairwise, in memory order",
     lambda d: d.cube.transpose(1, 0, 2).sum(), lambda d: d.S,
     lambda d: np.ascontiguousarray(d.cube.transpose(1, 0, 2)).sum())

section("full sum of a view")
case("`x[::2].sum()`", PW, lambda d: d.x_gap.sum(), lambda d: d.S, lambda d: d.x.sum())
case("`x[::-1].sum()`", PW, lambda d: d.x[::-1].sum(), lambda d: d.S,
     lambda d: np.ascontiguousarray(d.x[::-1]).sum())
case("`a.T.sum()`, a of shape (n/1000, 1000)", "pairwise, in memory order",
     lambda d: d.sq_c.T.sum(), lambda d: d.S,
     lambda d: np.ascontiguousarray(d.sq_c.T).sum())
case("`a[:, ::2].sum()`, view of shape (n/1000, 1000)",
     "pairwise, the axes merge into one", lambda d: d.sq_gap_cols.sum(), lambda d: d.S,
     lambda d: d.sq_c.sum())
case("`a[::2].sum()`, view of shape (n/1000, 1000)", BUF8, lambda d: d.sq_gap_rows.sum(),
     lambda d: d.S, lambda d: d.sq_c.sum())
case("`a[:, 1:].sum()`, view of shape (n/1000, 1000)", BUF8, lambda d: d.sq_skip.sum(),
     lambda d: d.S, lambda d: d.sq_c.sum())
case("`a[:, 1:].sum()`, view of shape (n/5000, 5000)", ROWS, lambda d: d.long_skip.sum(),
     lambda d: d.S, lambda d: d.x.sum())
case("`a[:, 1:].sum()`, view of shape (n/2, 2)", BUF, lambda d: d.tall_skip.sum(),
     lambda d: d.S, lambda d: d.x.sum())

section("keywords of `np.sum`")
case("`np.sum(x, initial=0.0)`", PW, lambda d: np.sum(d.x, initial=0.0), lambda d: d.S,
     lambda d: d.x.sum())
case("`np.sum(x, keepdims=True)`", PW, lambda d: np.sum(d.x, keepdims=True)[0], lambda d: d.S,
     lambda d: d.x.sum())
case("`np.sum(x, out=out)`", PW, lambda d: np.sum(d.x, out=d.out0), lambda d: d.S,
     lambda d: d.x.sum())
case("`np.sum(x, where=mask)`, mask all True", PW, lambda d: np.sum(d.x, where=d.all_true),
     lambda d: d.S, lambda d: d.x.sum())
case("`np.sum(x, where=mask)`, mask 99 % True", "pairwise per run of True",
     lambda d: np.sum(d.x, where=d.most), lambda d: d.most_sum, lambda d: d.x[d.most].sum())
case("`np.sum(x, where=mask)`, mask 50 % True", "pairwise per run of True",
     lambda d: np.sum(d.x, where=d.half), lambda d: d.half_sum, lambda d: d.x[d.half].sum())

section("reductions that cast through the buffer")
case("`np.sum(x32, dtype=np.float64)`", BUF, lambda d: np.sum(d.x32, dtype=np.float64),
     lambda d: d.S32, lambda d: d.x32.astype(np.float64).sum())
case("`x.sum()`, byte-swapped", BUF, lambda d: d.x_be.sum(), lambda d: d.S,
     lambda d: d.x.sum())
case("`x.sum()`, not aligned", BUF, lambda d: d.x_unaligned.sum(), lambda d: d.S,
     lambda d: d.x.sum())
case("`np.sum(x, dtype=np.longdouble)`", "as float64 if it has 64 bits, else " + BUF,
     lambda d: np.sum(d.x, dtype=np.longdouble), lambda d: d.S, lambda d: d.x.sum())
case("`np.mean(i)`, int64", BUF, lambda d: np.mean(d.xi), lambda d: d.xi_mean,
     lambda d: d.xi.astype(np.float64).mean())

section("cumulative sums and `reduceat`")
case("`np.cumsum(x)[-1]`", RUN, lambda d: np.cumsum(d.x)[-1], lambda d: d.S)
case("`np.cumulative_sum(x)[-1]`", RUN, lambda d: np.cumulative_sum(d.x)[-1], lambda d: d.S)
case("`np.add.accumulate(x)[-1]`", RUN, lambda d: np.add.accumulate(d.x)[-1], lambda d: d.S)
case("`np.add.reduceat(x, [0])[0]`", PW, lambda d: np.add.reduceat(d.x, [0])[0], lambda d: d.S,
     lambda d: d.x.sum())
case("`np.add.reduceat(x, starts)`, segments of 1000", PW,
     lambda d: np.add.reduceat(d.x, d.seg), lambda d: d.row_sums, lambda d: d.sq_c.sum(axis=1))

section("statistics")
case("`np.mean(x)`", PW, lambda d: np.mean(d.x), lambda d: d.mean_exact)
case("`np.mean(a, axis=0)[0]`, shape (n, 2), C order", RUN,
     lambda d: np.mean(d.tall_c, axis=0)[0], lambda d: d.mean_exact,
     lambda d: np.mean(d.tall_f, axis=0)[0], 2)
case("`np.var(x)`", "pairwise, terms are rounded", lambda d: np.var(d.x), lambda d: d.var_exact)
case("`np.std(x)`", "pairwise, terms are rounded", lambda d: np.std(d.x),
     lambda d: sqrt_exact(d.var_exact))
case("`np.average(x, weights=w)`", "pairwise, terms are rounded",
     lambda d: np.average(d.x, weights=d.w), lambda d: d.average_exact)
case("`np.nansum(x)`, 1 % NaN", PW, lambda d: np.nansum(d.x_nan), lambda d: d.nansum_exact)
case("`np.nanmean(x)`, 1 % NaN", PW, lambda d: np.nanmean(d.x_nan),
     lambda d: d.nansum_exact / int((~d.nan_at).sum()))
case("`np.ma.array(x, mask=m).sum()`, 50 % masked", PW, lambda d: d.masked.sum(),
     lambda d: d.half_sum, lambda d: d.x[d.half].sum())

section("products and integrals")
case("`np.dot(x, ones)`", "BLAS", lambda d: np.dot(d.x, d.ones), lambda d: d.S)
case("`np.vecdot(x, ones)`", "BLAS", lambda d: np.vecdot(d.x, d.ones), lambda d: d.S)
case("`np.einsum('i->', x)`", "SIMD lanes per buffer of 8192",
     lambda d: np.einsum("i->", d.x), lambda d: d.S)
case("`np.einsum('i,i->', x, ones)`", "SIMD lanes per buffer of 8192",
     lambda d: np.einsum("i,i->", d.x, d.ones), lambda d: d.S)
case("`np.trapezoid(x)`", "pairwise, terms are rounded", lambda d: np.trapezoid(d.x),
     lambda d: d.trapezoid_exact)

section("binned sums")
case("`np.bincount(i, weights=x)`, 1 bin", RUN,
     lambda d: np.bincount(d.zeros_idx, weights=d.x), lambda d: d.S)
case("`np.bincount(i, weights=x)`, 100 bins", RUN,
     lambda d: np.bincount(d.idx, weights=d.x), lambda d: d.bin_sums)
case("`np.add.at(out, i, x)`, 1 bin", RUN, lambda d: add_at(d, d.zeros_idx), lambda d: d.S)
case("`np.add.at(out, i, x)`, 100 bins", RUN, lambda d: add_at(d, d.idx), lambda d: d.bin_sums)
case("`np.histogram(v, bins=1, weights=x)`", BLOCKS,
     lambda d: np.histogram(d.mid, bins=1, range=(0, 1), weights=d.x)[0], lambda d: d.S)
case("`np.histogram(v, bins=100, weights=x)`", BLOCKS,
     lambda d: np.histogram(d.centers, bins=100, range=(0, 1), weights=d.x)[0],
     lambda d: d.bin_sums)
case("`np.histogram(v, bins=edges, weights=x)`, 100 bins",
     "no, differences of a running sum",
     lambda d: np.histogram(d.centers, bins=d.edges, weights=d.x)[0], lambda d: d.bin_sums)

section("complex128")
case("`z.sum()`", PW, lambda d: d.z.sum(), lambda d: [d.S, d.S2])
case("`z[::2].sum()`", PW, lambda d: d.z_gap.sum(), lambda d: [d.S, d.S2], lambda d: d.z.sum())
case("`a.sum(axis=0)`, shape (n, 2), C order", RUN, lambda d: d.z_tall.sum(axis=0),
     lambda d: [d.S, d.S2, d.S, d.S2], lambda d: np.asfortranarray(d.z_tall).sum(axis=0), 2)

section("float32 (error in float32 ulp)")
case("`x32.sum()`", PW, lambda d: d.x32.sum(), lambda d: d.S32)
case("`a32.sum(axis=0)`, shape (n, 2), C order", RUN, lambda d: d.tall32.sum(axis=0),
     lambda d: fsum_rows(d.tall32.T), lambda d: np.asfortranarray(d.tall32).sum(axis=0), 2)
case("`np.cumsum(x32)[-1]`", RUN, lambda d: np.cumsum(d.x32)[-1], lambda d: d.S32)
case("`np.mean(x32)`", PW, lambda d: np.mean(d.x32), lambda d: Fraction(d.S32) / d.n)

section("Python")
case("`math.fsum(x)`", "exact", lambda d: math.fsum(d.x), lambda d: d.S)
case("`sum(x.tolist())`", "Neumaier since Python 3.12", lambda d: sum(d.x.tolist()),
     lambda d: d.S)
case("`sum(x)`", RUN, lambda d: sum(d.x), lambda d: d.S)


def ulps(result, ref):
    """Errors of `result` in ulp of the exact values `ref` rounded to the dtype of `result`."""
    res = np.atleast_1d(np.asarray(result))
    if res.dtype.kind == "c":
        res = res.view(res.real.dtype)
    kind = np.float32 if res.dtype == np.float32 else np.float64
    res = res.ravel().astype(kind)
    exact = np.array([float(e) for e in (ref if isinstance(ref, list) else [ref])]).astype(kind)
    assert res.shape == exact.shape, (res.shape, exact.shape)
    diff = np.abs(res.astype(np.float64) - exact.astype(np.float64))
    return (diff / np.spacing(np.abs(exact)).astype(np.float64)).tolist()


def best_time(f, d):
    best, reps, start = math.inf, 0, time.perf_counter()
    while reps < 3 or (time.perf_counter() - start < 0.2 and reps < 200):
        t0 = time.perf_counter()
        f(d)
        best = min(best, time.perf_counter() - t0)
        reps += 1
    return best


def pairwise_model(v):
    """The recursion of NumPy's pairwise sum, for a list of Python floats."""
    n = len(v)
    if n < 8:
        res = -0.0
        for t in v:
            res += t
        return res
    if n <= 128:
        r = v[:8]
        m = n - n % 8
        for i in range(8, m, 8):
            for j in range(8):
                r[j] += v[i + j]
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
        for t in v[m:]:
            res += t
        return res
    n2 = n // 2
    n2 -= n2 % 8
    return pairwise_model(v[:n2]) + pairwise_model(v[n2:])


def chunked_model(x, chunk):
    """Running sum of the pairwise sums of consecutive chunks."""
    acc = 0.0
    for i in range(0, len(x), chunk):
        acc += pairwise_model(x[i:i + chunk])
    return acc


def model_checks(d):
    """Compare NumPy bit for bit with a Python model of what the source code does.

    Results on data of one sign can agree by chance; the data of mixed sign decide.
    """
    x = d.x.tolist()
    yield "`x.sum()` is the pairwise recursion", d.x.sum() == pairwise_model(x)
    for m in (7, 8, 129, 1000, 8191):
        yield f"the same for the first {m} elements", d.x[:m].sum() == pairwise_model(x[:m])
    yield "`a.T.sum()` and `a.transpose(1, 0, 2).sum()` sum in memory order", (
        d.sq_c.T.sum() == d.x.sum() and d.cube.transpose(1, 0, 2).sum() == d.x.sum())
    yield ("`np.sum(x32, dtype=np.float64)` is a running sum of pairwise sums of 8192",
           np.sum(d.x32, dtype=np.float64) == chunked_model(d.x32.tolist(), 8192))
    acc = chunked_model(x, 8192)
    yield ("byte-swapped, unaligned and `a[:, 1:]` of shape (n/2, 2): the same",
           d.x_be.sum() == acc and d.x_unaligned.sum() == acc and d.tall_skip.sum() == acc)
    acc = chunked_model(x, 8000)
    yield ("`a[::2].sum()` and `a[:, 1:].sum()` with rows of 1000: the same with 8 rows",
           d.sq_gap_rows.sum() == acc and d.sq_skip.sum() == acc)
    yield ("`a[:, 1:].sum()` with rows of 5000: the same with 1 row",
           d.long_skip.sum() == chunked_model(x, 5000))
    acc = 0.0
    for row in d.cube[:, 7].tolist():
        acc += pairwise_model(row)
    yield ("`a.sum(axis=(0, 2))` in 3-D is a running sum of pairwise sums of the rows",
           d.cube.sum(axis=(0, 2))[7] == acc)
    edges = np.flatnonzero(np.diff(np.r_[False, d.half, False]))
    acc = 0.0
    for lo, hi in zip(edges[::2].tolist(), edges[1::2].tolist()):
        acc += pairwise_model(x[lo:hi])
    yield ("`np.sum(x, where=mask)` is a running sum of pairwise sums of the runs of True",
           np.sum(d.x, where=d.half) == acc)
    acc = 0.0
    for t in x:
        acc += t
    yield "`np.cumsum(x)[-1]` is the running sum", np.cumsum(d.x)[-1] == acc
    yield ("`a.sum(axis=0)` in C order is the running sum", d.tall_c.sum(axis=0)[0] == acc)
    yield "`np.bincount(i, weights=x)` is the running sum", (
        np.bincount(d.zeros_idx, weights=d.x)[0] == acc)
    yield "`sum(x)` is the running sum", sum(d.x) == acc
    acc = x[0] + pairwise_model(x[1:])
    yield ("`np.add.reduceat(x, [0])` is x[0] plus the pairwise sum of the rest",
           np.add.reduceat(d.x, [0])[0] == acc)


def stagnation():
    """Sums of ones: a running float32 sum stops growing at 2**24, a float16 sum at 2**11."""
    n = 2**25
    one = np.ones((n, 2), np.float32)
    yield "`np.ones(2**25, np.float32).sum()`", one[:, 0].copy().sum(), n
    yield "`np.ones((2**25, 2), np.float32).sum()`", one.sum(), 2 * n
    yield "`np.ones((2**25, 2), np.float32).sum(axis=0)[0]`", one.sum(axis=0)[0], n
    yield "the same in F order", np.asfortranarray(one).sum(axis=0)[0], n
    yield "`np.ones((2**25, 2), np.float32).mean(axis=0)[0]`", one.mean(axis=0)[0], 1
    yield "`np.ones((2**25, 2), np.float32).sum(axis=0, dtype=np.float64)[0]`", (
        one.sum(axis=0, dtype=np.float64)[0]), n
    del one
    one = np.ones(n, np.float32)
    yield "`np.cumsum(np.ones(2**25, np.float32))[-1]`", np.cumsum(one)[-1], n
    yield "`np.add.reduce(ones32[::-1])`", np.add.reduce(one[::-1]), n
    yield "`np.einsum('i->', ones32)`", np.einsum("i->", one), n
    yield "`np.dot(ones32, ones32)`", np.dot(one, one), n
    out = np.zeros(1, np.float32)
    np.add.at(out, np.zeros(n, np.intp), one)
    yield "`np.add.at(out32, zeros, ones32)`", out[0], n
    yield "`np.bincount(zeros, weights=ones32)[0]` (always float64)", (
        np.bincount(np.zeros(n, np.intp), weights=one)[0]), n
    yield "`np.sum(ones32, where=seven_of_eight)`", (
        np.sum(one, where=np.arange(n) % 8 != 0)), n // 8 * 7
    h = np.ones((4096, 2), np.float16)
    yield "`np.ones(4096, np.float16).sum()`", h[:, 0].copy().sum(), 4096
    yield "`np.ones((4096, 2), np.float16).sum(axis=0)[0]`", h.sum(axis=0)[0], 4096
    yield "`np.cumsum(np.ones(4096, np.float16))[-1]`", np.cumsum(h[:, 0])[-1], 4096


def cpu_name():
    try:
        if sys.platform == "darwin":
            cmd = ["sysctl", "-n", "machdep.cpu.brand_string"]
            return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    n = int(float(sys.argv[1])) if len(sys.argv) > 1 else 1_000_000
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    assert n % 10000 == 0, "n must be a multiple of 10000"
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    features = np._core._multiarray_umath.__cpu_features__
    print(f"NumPy {np.__version__}, Python {platform.python_version()}, {platform.platform()}")
    print(f"CPU: {cpu_name()}, SIMD in use: {' '.join(k for k, v in features.items() if v)}")
    print(f"BLAS: {blas.get('name')} {blas.get('version')}, "
          f"longdouble mantissa bits: {np.finfo(np.longdouble).nmant}")
    print(f"n = {n}, {trials} data sets per kind, errors in ulp as mean / max\n")

    err = {c[0]: {k: [] for k in KINDS} for c in CASES}
    same = {c[0]: [] for c in CASES}
    for trial in range(trials):
        for kind, xx in datasets(n, trial):
            d = Data(xx, trial)
            for name, _, run, ref, alt, _ in CASES:
                if run is None:
                    continue
                res = run(d)
                err[name][kind].extend(ulps(res, ref(d)))
                if alt is not None:
                    same[name].append(np.array_equal(np.asarray(res), np.asarray(alt(d))))

    d = Data(next(datasets(n, 0))[1], 0)
    base = best_time(lambda d: d.x.sum(), d)
    print("| Case | Summation order (from the source) | One sign | Mixed sign | ms | "
          "Time / pairwise | Other memory layout |")
    print("|---|---|---|---|---|---|---|")
    for name, expect, run, _, alt, elems in CASES:
        if run is None:
            print(f"| **{name}** | | | | | | |")
            continue
        run(d)
        t = best_time(run, d)
        cells = [f"{np.mean(err[name][k]):.1f} / {np.max(err[name][k]):.0f}" for k in KINDS]
        layout = "" if alt is None else "same bits" if all(same[name]) else "other result"
        print(f"| {name} | {expect} | {cells[0]} | {cells[1]} | {1e3 * t:.3f} | "
              f"{t / (base * elems):.1f} | {layout} |")

    print("\nBit-for-bit comparison with a Python model of the summation order")
    for kind, xx in datasets(n, 0):
        for text, ok in model_checks(Data(xx, 0)):
            print(f"- {kind}: {text}: {bool(ok)}")

    print("\nSums of ones\n\n| Expression | Result | Exact |\n|---|---|---|")
    for text, value, exact in stagnation():
        print(f"| {text} | {float(value):.10g} | {exact} |")


if __name__ == "__main__":
    main()
