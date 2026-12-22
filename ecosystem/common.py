"""Shared by all Python scripts: the data, the timing and the output format.

Every benchmark script, in every language, is called as

    script <data folder> <seconds per measurement>

and prints one JSON object per line:

- one line per function and data set, with the time and the result;
- one line per function with the results of three short probe sums, which
  show the kind of algorithm that really runs (see PROBES).
"""
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

CACHE = Path(
    os.environ.get("NUMPY_SUM_ACCURACY_DATA") or Path.home() / "data" / "numpy-sum-accuracy"
)
FOLDER = CACHE / "ecosystem"
DATA = ("nll", "mixed", "illcond")
SECONDS = 0.1

# Three short sums. The pattern of right answers names the algorithm:
#
#                                          plain  Kahan  Neumaier  exact
#   2^53 + 1 + 1             = 2^53 + 2    wrong  right  right     right
#   1 + 1e100 + 1 - 1e100    = 2           wrong  wrong  right     right
#   1e100 + 1e50 + 1 - 1e50 - 1e100 = 1    wrong  wrong  wrong     right
PROBES = (
    (2.0**53, 1.0, 1.0),
    (1.0, 1e100, 1.0, -1e100),
    (1e100, 1e50, 1.0, -1e50, -1e100),
)


def load(name, folder=FOLDER):
    return np.fromfile(Path(folder) / f"{name}.f64", dtype="<f8")


def measure(call, seconds):
    """Best and median time in ms, after a warm-up of two calls."""
    call()
    result = call()
    times = []
    stop = time.perf_counter() + seconds
    while len(times) < 3 or time.perf_counter() < stop:
        start = time.perf_counter_ns()
        call()
        times.append((time.perf_counter_ns() - start) / 1e6)
    return min(times), statistics.median(times), len(times), float(result)


def run(ecosystem, version, functions):
    """Measure all functions of one runtime.

    `functions` lists tuples (name, algorithm, kind, is the plain sum, make).
    `make(x)` gets the NumPy array and returns the call to time, so copying the
    data into the format of the library is not part of the time.
    """
    folder = sys.argv[1] if len(sys.argv) > 1 else FOLDER
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else SECONDS
    base = {"ecosystem": ecosystem, "version": version}
    for name in DATA:
        x = load(name, folder)
        for function, algorithm, kind, plain, make in functions:
            ms, median, repeats, result = measure(make(x), seconds)
            print(json.dumps({
                **base, "function": function, "algorithm": algorithm, "kind": kind,
                "plain": plain, "data": name, "n": len(x), "ms": ms, "ms_median": median,
                "repeats": repeats, "ns_per_element": 1e6 * ms / len(x),
                "result": result.hex(),
            }), flush=True)
    for function, algorithm, kind, plain, make in functions:
        results = [float(make(np.array(p))()).hex() for p in PROBES]
        print(json.dumps({**base, "function": function, "kind": kind, "probe": results}), flush=True)


def ulp_error(result, exact):
    """Distance from the exactly rounded sum in units of its last place."""
    return abs(result - exact) / math.ulp(exact)
