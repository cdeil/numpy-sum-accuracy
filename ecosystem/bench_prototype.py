"""The prototype of np.precise_sum, with the NumPy branch of this repository."""
import numpy as np

from common import run

run("NumPy prototype", np.__version__.split("+")[0], [
    ("np.sum(ndarray)", "pairwise, blocks of 128", "plain", True, lambda x: lambda: np.sum(x)),
    ("np.precise_sum(ndarray)", "Sum2 in 8 lanes", "neumaier", False, lambda x: lambda: np.precise_sum(x)),
])
