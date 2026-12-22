"""numba: a plain loop, and np.sum inside compiled code. There is no accurate sum."""
import numba
import numpy as np

from common import run


@numba.njit
def loop(x):
    total = 0.0
    for value in x:
        total += value
    return total


@numba.njit
def numpy_sum(x):
    return np.sum(x)


run("numba", numba.__version__, [
    ("for loop", "plain loop", "plain", True, lambda x: lambda: loop(x)),
    ("np.sum in njit", "plain loop", "plain", False, lambda x: lambda: numpy_sum(x)),
])
