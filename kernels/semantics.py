"""Special cases (empty input, inf, nan, overflow, signed zero, subnormals) against np.sum and math.fsum.

Prints Markdown tables. The last table shows which kernels raise the floating-point "invalid" flag
although the result is not a new nan: inside a ufunc, NumPy would turn it into a RuntimeWarning.
"""
import ctypes, ctypes.util, math, sys, warnings
import numpy as np
from kernels import *

lib = Lib(build())
inf, nan, big, tiny = math.inf, math.nan, 1e308, 5e-324
KERNELS = "pairwise pw_tree_sum2 fabsum128_k16 kahan neumaier sum2 sum2_lanes16 dd xsum_small xsum_large msum".split()
KERNELS = [k for k in KERNELS if k in lib.f64]


def long(n, special):
    """n ones with some elements replaced, so that the SIMD loops see the special values."""
    x = np.ones(n)
    for i, v in special.items():
        x[i] = v
    return x


CASES = {
    "[]": [], "[1.5]": [1.5], "[-0.0]": [-0.0], "[-0.0] * 100": [-0.0] * 100, "[0.0, -0.0]": [0.0, -0.0],
    "[1.0, -1.0]": [1.0, -1.0], "[1, nan]": [1, nan], "[inf, 1]": [inf, 1], "[-inf, 1]": [-inf, 1],
    "[inf, inf]": [inf, inf], "[inf, -inf]": [inf, -inf], "[big, big]": [big, big],
    "[big, big, -big, -big]": [big, big, -big, -big], "[big, -big, big, -big]": [big, -big, big, -big],
    "[big] * 100 + [-big] * 100": [big] * 100 + [-big] * 100, "[max, 2**970, -2**970]": [sys.float_info.max, 2.0**970, -(2.0**970)],
    "[1, 1e100, 1, -1e100]": [1, 1e100, 1, -1e100], "[5e-324] * 3": [tiny] * 3,
    "[2.3e-308, -2.2e-308, 5e-324]": [2.3e-308, -2.2e-308, tiny],
    "1000 ones, x[500] = inf": long(1000, {500: inf}), "1000 ones, x[500] = nan": long(1000, {500: nan}),
    "1000 ones, x[1] = inf, x[700] = -inf": long(1000, {1: inf, 700: -inf}),
}


def fsum(x):
    try:
        return repr(math.fsum(x))
    except (OverflowError, ValueError) as e:
        return type(e).__name__


def np_sum(x):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = float(np.sum(x))
    return repr(r) + ("".join({" (w)" for _ in w}))


def table(columns, rows):
    print("| Input | " + " | ".join(columns) + " |\n|" + "---|" * (len(columns) + 1))
    for name, cells in rows:
        print(f"| `{name}` | " + " | ".join(cells) + " |")
    print()


if __name__ == "__main__":
    print("Results; (w) = np.sum gives a RuntimeWarning\n")
    rows = []
    for name, v in CASES.items():
        x = np.asarray(v, float)
        rows.append((name, [np_sum(x), fsum(x), repr(sum(x.tolist())), *(repr(lib.f64[k](x)) for k in KERNELS)]))
    table(["`np.sum`", "`math.fsum`", "`sum(list)`", *(f"`{k}`" for k in KERNELS)], rows)

    libm = ctypes.CDLL(ctypes.util.find_library("m"))
    FE_INVALID = 1  # the same value on x86 and arm64
    print("Floating-point flag `invalid` set by the kernel\n")
    rows = []
    for name in ("[1, nan]", "[inf, 1]", "[inf, inf]", "[inf, -inf]", "[big, big]", "[big, big, -big, -big]",
                 "1000 ones, x[500] = inf", "1000 ones, x[500] = nan"):
        x, cells = np.asarray(CASES[name], float), []
        for k in KERNELS:
            libm.feclearexcept(FE_INVALID)
            lib.f64[k](x)
            cells.append("invalid" if libm.fetestexcept(FE_INVALID) else "")
        rows.append((name, cells))
    table([f"`{k}`" for k in KERNELS], rows)
