"""Check the recorded cases themselves. Run with: pytest cases"""

import math
from fractions import Fraction

import generated
import numpy as np
import pytest

VECTORS = generated.load_vectors()
# DuckDB asks for the infinity of the overflowing running sum in these cases.
SOURCE_DISAGREES = {"duckdb-overflow", "duckdb-overflow-negative"}


def values_of(vector):
    return [float.fromhex(x) for x in vector["input"]]


def same(a, b):
    return a == b or (math.isnan(a) and math.isnan(b))


def exact_float64(values):
    """Exact sum and one rounding. Independent of the code in generated.py."""
    if not all(map(math.isfinite, values)):
        return sum(x for x in values if not math.isfinite(x))
    total = sum(map(Fraction, values), Fraction(0))
    try:
        # The division of two integers is correctly rounded in Python.
        return total.numerator / total.denominator
    except OverflowError:
        return math.inf if total > 0 else -math.inf


def test_ids_and_inputs_are_unique():
    assert len({v["id"] for v in VECTORS}) == len(VECTORS)
    assert len({(v["dtype"], *v["input"]) for v in VECTORS}) == len(VECTORS)


@pytest.mark.parametrize("vector", VECTORS, ids=lambda v: v["id"])
def test_expected_value_is_the_rounded_exact_sum(vector):
    values = values_of(vector)
    expected = float.fromhex(vector["expected"])
    exact = exact_float64(values)
    if vector["dtype"] == "float32":
        exact = float(np.float32(exact))
    assert same(expected, exact)
    assert same(expected, generated.round_exact(generated.exact_sum(values), vector["dtype"]))
    if vector["expected_in_source"] is not None:
        agrees = same(expected, float.fromhex(vector["expected_in_source"]))
        assert agrees == (vector["id"] not in SOURCE_DISAGREES)


@pytest.mark.parametrize("vector", VECTORS, ids=lambda v: v["id"])
def test_recorded_labels(vector):
    values = values_of(vector)
    assert vector["kind"] == generated.kind_of(values)
    if vector["dtype"] == "float64":
        assert vector["doubled_precision"] == generated.doubled_precision(values)


@pytest.mark.parametrize("vector", VECTORS, ids=lambda v: v["id"])
def test_fsum(vector):
    """math.fsum gives the expected value, or it raises an exception.

    It raises OverflowError if a partial sum or the result overflows, and
    ValueError for inf - inf. JavaScript gives the finite result, inf or nan.
    """
    values = values_of(vector)
    expected = float.fromhex(vector["expected"])
    try:
        result = math.fsum(values)
    except OverflowError:
        assert vector["kind"] == "overflow"
    except ValueError:
        assert math.inf in values and -math.inf in values
        assert math.isnan(expected)
    else:
        assert same(result, expected)


def test_exact_sum_of_many_values():
    rng = np.random.default_rng(1)
    a = rng.normal(size=5000) * 2.0 ** rng.integers(-1070, 1000, size=5000)
    assert generated.exact_sum(a) == sum(map(Fraction, a.tolist()), Fraction(0))


def test_rounding_to_float32():
    rng = np.random.default_rng(2)
    a = rng.normal(size=1000) * 2.0 ** rng.integers(-150, 127, size=1000)
    rounded = [generated.round_exact(Fraction(x), "float32") for x in a.tolist()]
    np.testing.assert_array_equal(rounded, a.astype(np.float32))
    assert generated.round_exact(Fraction(2) ** 128, "float32") == math.inf


@pytest.mark.parametrize("name", ["cpython_random", "random_bits", "ill_conditioned"])
def test_generators_are_reproducible(name):
    generator = getattr(generated, name)
    for first, second in zip(generator(), generator(), strict=True):
        assert first.id == second.id
        np.testing.assert_array_equal(first.values, second.values)


def test_condition_numbers_of_the_ill_conditioned_sums():
    for case in generated.ill_conditioned():
        target = float(case.family.split()[-1])
        assert target / 100 < generated.condition_number(case.values) < target * 1000
