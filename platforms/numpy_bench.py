"""Speed and accuracy of released NumPy, natively or in Pyodide.

Called as: numpy_bench.py <data folder> <seconds per measurement>
The data files are written by pyodide_bench.mjs: the same bytes as elsewhere.
"""
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROWS = 1000


def best(call, seconds):
    call()
    times = []
    stop = time.perf_counter() + seconds
    while len(times) < 5 or time.perf_counter() < stop:
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return min(times)


def error_ulp(x, result):
    """|result - exact sum| in ulp of the exact sum."""
    values = x.tolist()
    exact = math.fsum(values)
    return abs(math.fsum(values + [-float(result)])) / math.ulp(exact)


def float32_bits(x):
    """np.sum of the values as float32: collect.py compares the bits."""
    f = x.astype(np.float32)
    return {
        "np_sum_f32": np.float64(np.sum(f)).tobytes()[::-1].hex(),
        "np_sum_f32_to_f64": np.sum(f, dtype=np.float64).tobytes()[::-1].hex(),
    }


def main(folder, seconds):
    info = np.finfo(np.longdouble)
    print(json.dumps({
        "kind": "numpy", "numpy": np.__version__, "python": platform.python_version(),
        "machine": platform.machine(), "system": sys.platform,
        "longdouble_bytes": np.dtype(np.longdouble).itemsize,
        "longdouble_mantissa_bits": int(info.nmant) + 1,
        "simd": np.show_config(mode="dicts").get("SIMD Extensions"),
        "has_precise_sum": hasattr(np, "precise_sum"),
    }))
    for name in ("likelihood", "mixed", "illcond", "extreme"):
        x = np.fromfile(Path(folder) / f"{name}.f64", dtype="<f8")
        table = x.reshape(ROWS, -1)
        if name != "illcond":  # kernel_bench has other values there
            print(json.dumps({"kind": "check", "data": name, "n": x.size, **float32_bits(x)}))
        cases = {
            "np.sum": lambda: np.sum(x),
            "np.sum(dtype=longdouble)": lambda: np.sum(x, dtype=np.longdouble),
            "np.cumsum": lambda: np.cumsum(x)[-1],
            "math.fsum": lambda: math.fsum(x),
            "np.sum(axis=0)": lambda: np.sum(table, axis=0),
        }
        if hasattr(np, "precise_sum"):
            cases["np.precise_sum"] = lambda: np.precise_sum(x)
            cases["np.precise_sum(axis=0)"] = lambda: np.precise_sum(table, axis=0)
        for case, call in cases.items():
            result = call()
            line = {"kind": "numpy_sum", "case": case, "data": name, "n": x.size}
            if np.ndim(result) == 0:
                line["bits"] = np.float64(result).tobytes()[::-1].hex()
                line["error_ulp"] = error_ulp(x, result)
            else:
                errors = [error_ulp(c, r) for c, r in zip(table.T, result)]
                line["error_ulp"] = max(errors)
            if name == "likelihood":
                line["ns"] = 1e9 * best(call, seconds) / x.size
            print(json.dumps(line))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]))
