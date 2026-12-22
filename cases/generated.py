"""Generated test cases for sums, and the exact arithmetic to check them.

All generators use fixed seeds. The expected value of every case is computed
with integers and fractions from the actual input values. So the cases stay
valid if a math library rounds an input value differently.
"""

from __future__ import annotations

import json
import math
import random
import struct
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

# Precision in bits, exponent of the smallest subnormal, exponent of overflow.
FORMATS = {"float64": (53, -1074, 1024), "float32": (24, -149, 128)}


# Exact arithmetic


def exact_sum(values):
    """Return the exact sum as a Fraction, or as inf or nan if it is not finite.

    Each value is an integer times a power of two. The integers are added
    separately for each power of two, in two halves. Each half stays below
    2**53 for up to 2**26 values, so all additions are exact.
    """
    a = np.asarray(values, dtype=np.float64)  # exact for float32 input
    special = a[~np.isfinite(a)]
    if special.size:
        if np.isnan(special).any() or special.min() != special.max():
            return math.nan
        return float(special[0])
    if a.size == 0:
        return Fraction(0)
    if a.size > 2**26:
        raise ValueError("too many values")
    mantissa, exponent = np.frexp(a)
    mantissa = np.ldexp(mantissa, 53).astype(np.int64)
    lowest = int(exponent.min())
    index = exponent - lowest
    low = np.bincount(index, weights=mantissa & (2**27 - 1))
    high = np.bincount(index, weights=mantissa >> 27)
    total = 0
    for i, (h, lo) in enumerate(zip(high.tolist(), low.tolist())):
        total += ((int(h) << 27) + int(lo)) << i
    return Fraction(total) * Fraction(2) ** (lowest - 53)


def _quantum(size, dtype):
    """Return the distance of neighbouring floats at a positive value."""
    precision, lowest, _ = FORMATS[dtype]
    exponent = size.numerator.bit_length() - size.denominator.bit_length()
    if Fraction(2) ** exponent > size:
        exponent -= 1
    return Fraction(2) ** max(exponent - precision + 1, lowest)


def round_exact(value, dtype="float64"):
    """Round a Fraction to the nearest float, ties to even, as IEEE 754 does."""
    if isinstance(value, float):
        return value
    if value == 0:
        return 0.0
    quantum = _quantum(abs(value), dtype)
    rounded = round(value / quantum) * quantum
    if abs(rounded) >= Fraction(2) ** FORMATS[dtype][2]:
        return math.inf if value > 0 else -math.inf
    return float(rounded)


def error_ulp(result, exact, dtype="float64"):
    """Return the error of a finite result in units of the last place."""
    size = abs(Fraction(round_exact(exact, dtype)))
    if size == 0:
        raise ValueError("the unit of the last place is not useful at zero")
    return float(abs(Fraction(result) - exact) / _quantum(size, dtype))


def condition_number(values):
    """Return sum(abs(x)) / abs(sum(x)), or None for special or all-zero input."""
    absolute = exact_sum(np.abs(values))
    if isinstance(absolute, float) or absolute == 0:
        return None
    total = abs(exact_sum(values))
    if total == 0:
        return math.inf
    return round_exact(absolute / total)


def kind_of(values):
    """Return the kind of a case. The first rule that fits is used."""
    a = np.asarray(values, dtype=np.float64)
    if not np.isfinite(a).all():
        return "special values"
    if not a.any():
        return "signed zero"
    for part in (a[a > 0], -a[a < 0]):
        # Some order of the terms has a partial sum that overflows.
        if part.size and math.isinf(round_exact(exact_sum(part))):
            return "overflow"
    total = abs(exact_sum(a))
    smallest = np.abs(a[a != 0]).min()
    if smallest < 2.0**-1022 or 0 < total < Fraction(2) ** -1022:
        return "subnormal"
    if a.size >= 1000:
        return "many terms"
    if (a > 0).any() and (a < 0).any():
        return "cancellation"
    return "one-signed"


# What can be expected from a compensated sum in doubled precision


def sum2(values):
    """Compensated sum of Neumaier, in Python floats. This is the reference."""
    total = correction = 0.0
    for x in values:
        new = total + x
        if abs(total) >= abs(x):
            correction += (total - new) + x
        else:
            correction += (x - new) + total
        total = new
    return total + correction if math.isfinite(correction) else total


def is_guaranteed(values, dtype="float64"):
    """Tell if the error bound proves that a compensated sum rounds correctly.

    Ogita, Rump, Oishi 2005, Proposition 4.5: the result is the rounded value
    of the exact sum plus an error of at most gamma**2 * sum(abs(x)), with
    gamma = (n-1) u / (1 - (n-1) u). The rounding is correct if no boundary
    between two floats is that close to the exact sum.
    """
    absolute = exact_sum(np.abs(values))
    precision = FORMATS[dtype][0]
    if math.isinf(round_exact(absolute, dtype)) or absolute != absolute:
        return False
    if absolute == 0:
        return True
    total = abs(exact_sum(values))
    if total == 0:
        return False
    nu = Fraction(max(len(values) - 1, 0), 2**precision)
    bound = (nu / (1 - nu)) ** 2 * absolute
    quantum = _quantum(total, dtype)
    scaled = total / quantum
    distance = abs(scaled % 1 - Fraction(1, 2))
    if scaled >= 2 ** (precision - 1):
        # Floats are closer to each other below a power of two.
        distance = min(distance, scaled - 2 ** (precision - 1) + Fraction(1, 4))
    return bound < distance * quantum


def doubled_precision(values, dtype="float64"):
    """Classify a case: "guaranteed", "likely", "no" or "not guaranteed".

    "likely" means that the reference sum is correct in the given order, in
    the reversed order and in 20 random orders. "no" means that at least one
    of these orders is wrong. Large and float32 cases are not tried.
    """
    if is_guaranteed(values, dtype):
        return "guaranteed"
    if len(values) > 2**14 or dtype != "float64":
        return "not guaranteed"
    expected = round_exact(exact_sum(values))
    order = [float(x) for x in values]
    orders = [order, order[::-1]]
    rng = random.Random(1)
    orders += [rng.sample(order, len(order)) for _ in range(20)]
    results = [sum2(x) for x in orders]
    good = all(r == expected or (r != r and expected != expected) for r in results)
    return "likely" if good else "no"


# Explicit cases


@dataclass
class Case:
    id: str
    source: str
    values: np.ndarray
    family: str | None = None  # None for the explicit cases
    expected: float | None = None  # with the sign of zero that the source asks for
    check_zero_sign: bool = False
    doubled_precision: str | None = None


def load_vectors(path=Path(__file__).with_name("vectors.json")):
    """Return the raw entries of vectors.json."""
    return json.loads(path.read_text())["cases"]


def explicit_cases():
    for v in load_vectors():
        yield Case(
            id=v["id"],
            source=v["source"],
            values=np.array([float.fromhex(x) for x in v["input"]], dtype=v["dtype"]),
            expected=float.fromhex(v["expected"]),
            check_zero_sign=v["check_zero_sign"],
            doubled_precision=v["doubled_precision"],
        )


# Generated cases


def cpython_random(count=100, seed=8601):
    """The random test of testFsum in CPython, with a fixed seed.

    CPython uses rng.gauss, whose last bits depend on the operating system. The sum of 12
    uniform numbers is similar, and it is the same everywhere.
    """
    rng = random.Random(seed)
    for i in range(count):
        values = [7, 1e100, -7, -1e100, -9e-20, 8e-20] * 10
        s = 0.0
        for _ in range(200):
            x = rng.random() * (sum(rng.random() for _ in range(12)) - 6)
            v = x * x * x * x * x * x * x - s
            s += v
            values.append(v)
        rng.shuffle(values)
        yield Case(f"cpython-random-{i}", "cpython", np.array(values), "random, cancelling")


def random_bits(count=100, seed=8602):
    """Short lists of floats with random bits, as in tc39/proposal-math-sum."""
    rng = random.Random(seed)
    for i in range(count):
        values = []
        length = rng.randint(3, 10)
        while len(values) < length:
            (x,) = struct.unpack("<d", rng.getrandbits(64).to_bytes(8, "little"))
            if math.isfinite(x):
                values.append(x)
        yield Case(f"random-bits-{i}", "proposal-math-sum", np.array(values), "random bits")


def xsum_extras(step=8):
    """Two terms of xsum between large and small terms that cancel exactly."""
    pairs = [v for v in load_vectors() if v["id"].startswith("xsum-two-term-")]
    for v in pairs[::step]:
        a, b = (float.fromhex(x) for x in v["input"])
        if math.isfinite(a) and math.isfinite(b):
            values = np.array([123.4e200, -543.2e-200, a, b, -123.4e200, 543.2e-200])
            yield Case(f"{v['id']}-extras", "xsum", values, "two terms with extras")


def xsum_repeated(repeat=1024):
    """The ten-term lists of xsum, repeated."""
    for v in load_vectors():
        if v["id"].startswith("xsum-ten-term-"):
            values = np.tile([float.fromhex(x) for x in v["input"]], repeat)
            yield Case(f"{v['id']}-repeated", "xsum", values, "ten terms, repeated")


def xsum_moves():
    """Special tests 2 and 3 of xsum: long runs that cancel around one value."""
    a = np.concatenate([np.tile([4567.0, 10000.0], 5000), np.tile([-4567.0, -10000.0], 5000)])
    yield Case("xsum-special-2", "xsum", np.append(a, 1234.5), "long runs")
    b = np.concatenate([np.full(4097, 2345.0), [1234.5], np.full(4097, -2345.0)])
    yield Case("xsum-special-3", "xsum", b, "long runs")


def ill_conditioned_sum(n, condition, rng):
    """Return n values whose sum has about the given condition number.

    Algorithm 6.1 (GenDot) of Ogita, Rump, Oishi 2005 makes a dot product of
    n/2 terms. Each product is then split without error into two floats.
    """
    half = n // 2
    first = half // 2
    b = math.log2(condition)
    exponents = [round(rng.random() * b / 2) for _ in range(first)]
    exponents[0] = round(b / 2) + 1
    exponents[-1] = 0
    x = [rng.uniform(-1, 1) * 2.0**e for e in exponents]
    y = [rng.uniform(-1, 1) * 2.0**e for e in exponents]
    dot = sum((Fraction(p) * Fraction(q) for p, q in zip(x, y)), Fraction(0))
    rest = half - first
    for i in range(rest):
        e = round(b / 2 * (1 - i / (rest - 1)))
        p = rng.uniform(-1, 1) * 2.0**e
        q = float((Fraction(rng.uniform(-1, 1) * 2.0**e) - dot) / Fraction(p))
        dot += Fraction(p) * Fraction(q)
        x.append(p)
        y.append(q)
    values = []
    for p, q in zip(x, y):
        product = Fraction(p) * Fraction(q)
        high = float(product)
        low = float(product - Fraction(high))
        assert Fraction(high) + Fraction(low) == product
        values += [high, low]
    rng.shuffle(values)
    return np.array(values)


def ill_conditioned(seed=8603, per_condition=5):
    """Sums with condition numbers from 1e8 to 1e32."""
    rng = random.Random(seed)
    for power in range(8, 33, 4):
        for n in (100, 1000):
            for i in range(per_condition):
                values = ill_conditioned_sum(n, 10.0**power, rng)
                yield Case(
                    f"ogita-1e{power}-n{n}-{i}", "ogita-rump-oishi", values, f"condition 1e{power}"
                )


def textbook_series():
    n = np.arange(1.0, 1_000_001.0)
    yield Case("harmonic-1e6", "textbook", 1 / n, "series")
    yield Case("harmonic-1e6-reversed", "textbook", (1 / n)[::-1].copy(), "series")
    yield Case("tenth-1e6", "textbook", np.full(1_000_000, 0.1), "series")
    # Each small term is half a unit in the last place of 1.
    small = np.append(1.0, np.full(4096, 2.0**-53))
    yield Case("one-and-half-ulps", "textbook", small, "series")
    # The float32 loop stops growing after 4096 terms.
    squares = (1 / n**2).astype(np.float32)
    yield Case("inverse-squares-float32", "textbook", squares, "series, float32")


def peters_repeated():
    """The four-term example of Peters, repeated."""
    values = np.tile([1.0, 1e100, 1.0, -1e100], 10_000)
    yield Case("peters-times-10000", "textbook", values, "series")


def duckdb_large():
    """The parallel aggregation test of DuckDB, and its two groups."""
    values = np.ones(1_000_000)
    values[0] = 1e16
    values[-1] = -1e16
    yield Case("duckdb-big", "duckdb", values, "one million rows")
    yield Case("duckdb-big-even", "duckdb", values[::2].copy(), "one million rows")
    yield Case("duckdb-big-odd", "duckdb", values[1::2].copy(), "one million rows")


def numpy_tracker():
    # numpy#8786, comment of 2024-02-18. The exact sum is close to zero.
    a = np.linspace(-100, 100, 1_000_000, dtype=np.float32)
    np.random.default_rng(42).shuffle(a)
    yield Case("numpy-8786-linspace", "numpy", a, "tracker, float32")
    # numpy#30543: one column of a (2588317, 2) array.
    yield Case("numpy-30543", "numpy", np.full(2588317, 2320.0, np.float32), "tracker, float32")
    # numpy#22956: the sum over axis 0 of a (20000000, 2) array stops at 2**24.
    yield Case("numpy-22956", "numpy", np.ones(20_000_000, np.float32), "tracker, float32")
    # numpy#9596: one period of a sine wave in 441 steps.
    signal = []
    current = 0.0
    for _ in range(441):
        signal.append(math.sin(current * (math.pi / 180.0)))
        current += 360.0 / 441
        if current >= 360:
            current -= 360
    yield Case("numpy-9596-sine", "numpy", np.array(signal), "tracker, float64")


GENERATORS = [
    cpython_random,
    random_bits,
    xsum_extras,
    xsum_repeated,
    xsum_moves,
    ill_conditioned,
    textbook_series,
    peters_repeated,
    duckdb_large,
    numpy_tracker,
]


def generated_cases():
    for generator in GENERATORS:
        yield from generator()
