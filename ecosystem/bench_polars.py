"""Polars: Series.sum, with one thread (POLARS_MAX_THREADS=1 from collect.py)."""
import polars as pl

from common import run


def series_sum(x):
    series = pl.Series(x)
    return lambda: series.sum()


run("Polars", pl.__version__, [
    ("Series.sum()", "pairwise, blocks of 128", "plain", True, series_sum),
])
