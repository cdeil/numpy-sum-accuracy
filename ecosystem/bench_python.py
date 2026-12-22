"""CPython and NumPy.

`sum` compensates only for exact Python floats. The items of an ndarray are
`np.float64`, a subclass, so `sum(ndarray)` is a plain sum. Both are measured.
"""
import math
import platform

import numpy as np

from common import run


def on_array(function):
    return lambda x: lambda: function(x)


def on_list(function):
    def make(x):
        values = x.tolist()
        return lambda: function(values)

    return make


run("Python + NumPy", f"{platform.python_version()} + {np.__version__}", [
    ("np.sum(ndarray)", "pairwise, blocks of 128", "plain", True, on_array(np.sum)),
    ("sum(ndarray)", "plain loop over np.float64", "plain", False, on_array(sum)),
    ("sum(list)", "Neumaier", "neumaier", False, on_list(sum)),
    ("math.fsum(ndarray)", "Shewchuk partials", "exact", False, on_array(math.fsum)),
    ("math.fsum(list)", "Shewchuk partials", "exact", False, on_list(math.fsum)),
])
