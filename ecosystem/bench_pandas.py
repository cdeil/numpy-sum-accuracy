"""pandas: Series.sum() is np.sum. groupby().sum() is Kahan summation, or not.

Since pandas 3.1, groupby().sum() calls np.add.reduceat when the group labels
are sorted and there is no NaN. That is NumPy's pairwise sum. Only unsorted
labels still reach the Kahan loop. Both paths are measured, on the same values:

- sorted: all rows are in group 0;
- unsorted: one extra row of group 1 comes first, the data are group 0.

The group labels are computed before the timing.
"""
import numpy as np
import pandas as pd

from common import run


def series_sum(x):
    series = pd.Series(x)
    return lambda: series.sum()


def sorted_groups(x):
    groups = pd.Series(x).groupby(np.zeros(len(x), dtype=np.int64))
    return lambda: groups.sum().loc[0]


def unsorted_groups(x):
    labels = np.zeros(len(x) + 1, dtype=np.int64)
    labels[0] = 1
    groups = pd.Series(np.concatenate([[0.0], x])).groupby(labels)
    return lambda: groups.sum().loc[0]


run("pandas", pd.__version__, [
    ("Series.sum()", "pairwise (np.sum)", "plain", True, series_sum),
    ("groupby().sum(), sorted", "pairwise (np.add.reduceat)", "plain", False, sorted_groups),
    ("groupby().sum(), unsorted", "Kahan", "kahan", False, unsorted_groups),
])
