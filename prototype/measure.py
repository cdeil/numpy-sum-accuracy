"""Speed and accuracy of np.precise_sum against np.sum, for every way to call them.

Run `pixi run measure`. It takes about a minute, prints a Markdown table and writes
results/prototype-<label>.json. The label is the environment variable MACHINE.

Error: distance from the exact sum (math.fsum, rounded to the dtype of the result) in
ulp, units in the last place of the exact sum: mean and maximum over the results of
several random arrays. Time: minimum over many calls. The two functions take turns, so
that other programs on the machine disturb both.
"""
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np

LOAD = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0
LABEL = os.environ.get("MACHINE", f"{platform.system()} {platform.machine()}")
OUTPUT = Path(__file__).parents[1] / f"results/prototype-{LABEL.replace(' ', '-').lower()}.json"
N = 10**6
SEEDS = 5


def loglike(rng, n):
    """Values of one sign, like the terms of a log-likelihood."""
    return 0.5 * rng.standard_normal(n) ** 2 + 0.9189385332046727


def exact(a, dtype):
    total = math.fsum(x for part in np.array_split(a, max(1, a.size // 2**16)) for x in part.tolist())
    return dtype(total)


def ulp_errors(result, columns):
    result = np.atleast_1d(result)
    dtype = result.dtype.type
    reference = np.array([exact(c, dtype) for c in columns])
    return np.abs(result.astype(float) - reference.astype(float)) / np.spacing(np.abs(reference)).astype(float)


def two_columns(rng, dtype, order="C"):
    return np.array(loglike(rng, 2 * N).reshape(N, 2), dtype=dtype, order=order)


def masked(rng):
    a, mask = loglike(rng, N), rng.random(N) < 0.5
    return a, {"where": mask}, [a[mask]]


# name: function that returns the array, the keyword arguments and the 1-d arrays which are summed
CASES = {
    "float64": lambda r: (a := loglike(r, N), {}, [a]),
    "float32": lambda r: (a := loglike(r, N).astype("f4"), {}, [a]),
    "float16, small values": lambda r: (a := (loglike(r, N) / 1000).astype("f2"), {}, [a]),
    "every second element `a[::2]`": lambda r: (a := loglike(r, 2 * N)[::2], {}, [a]),
    "byte-swapped": lambda r: (a := loglike(r, N).astype(np.dtype("f8").newbyteorder()), {}, [a]),
    "`where=` with half of the elements": lambda r: masked(r),
    "(n, 2), `axis=0`": lambda r: (a := two_columns(r, "f8"), {"axis": 0}, list(a.T)),
    "(n, 2), `axis=0`, float32": lambda r: (a := two_columns(r, "f4"), {"axis": 0}, list(a.T)),
    "(n, 2), `axis=0`, Fortran order": lambda r: (a := two_columns(r, "f8", "F"), {"axis": 0}, list(a.T)),
    "(1000, 1000), `axis=0`": lambda r: (a := loglike(r, N).reshape(1000, 1000), {"axis": 0}, list(a.T)),
    "(1000, 1000), `axis=1`": lambda r: (a := loglike(r, N).reshape(1000, 1000), {"axis": 1}, list(a)),
    "both signs, nearly cancelling": lambda r: (a := cancelling(r), {}, [a]),
}
SIZES = [10, 100, 1000, 10**4, 10**5, 10**6, 10**7]


def cancelling(rng):
    x = loglike(rng, N // 2 - 1)
    return rng.permutation(np.concatenate([x, -x * (1 + 1e-13 * rng.random(x.size)), [1e-4, 0.0]]))


def best_times(functions, budget=1.0, rounds=200):
    """Minimum time in microseconds of each function; they take turns."""
    best = [math.inf] * len(functions)
    calls = []
    for f in functions:
        start = time.perf_counter()
        f()
        calls.append(max(1, int(2e-5 / (time.perf_counter() - start))))
    stop = time.perf_counter() + budget
    for _ in range(rounds):
        for i, (f, k) in enumerate(zip(functions, calls)):
            start = time.perf_counter()
            for _ in range(k):
                f()
            best[i] = min(best[i], (time.perf_counter() - start) / k * 1e6)
        if time.perf_counter() > stop:
            break
    return best


def fmt(x):
    return f"{x:.3g}" if x < 1000 else f"{x:,.0f}"


def main():
    np.seterr(all="ignore")
    print(f"{LABEL}, NumPy {np.__version__}, load {LOAD:.0f}\n")
    rows = []
    print("| case, n = 1e6 | np.sum error | np.precise_sum error | np.sum | np.precise_sum | ratio |")
    print("|---|--:|--:|--:|--:|--:|")
    for name, make in CASES.items():
        errors = {f: [] for f in ("sum", "precise_sum")}
        for seed in range(SEEDS):
            a, kwargs, columns = make(np.random.default_rng(seed))
            for f in errors:
                errors[f].extend(ulp_errors(getattr(np, f)(a, **kwargs), columns).tolist())
        times = best_times([lambda: np.sum(a, **kwargs), lambda: np.precise_sum(a, **kwargs)])
        row = {"case": name, "n": a.size}
        for f, t in zip(errors, times):
            row[f] = {"mean_ulp": float(np.mean(errors[f])), "max_ulp": max(errors[f]), "us": t}
        rows.append(row)
        s, p = row["sum"], row["precise_sum"]
        print(f"| {name} | {fmt(s['mean_ulp'])} (max {fmt(s['max_ulp'])}) | {fmt(p['mean_ulp'])} (max {fmt(p['max_ulp'])}) "
              f"| {s['us']:,.0f} us | {p['us']:,.0f} us | {p['us'] / s['us']:.2f} |", flush=True)

    sizes = []
    print("\n| n, float64 | np.sum | np.precise_sum | ratio | np.mean | math.fsum | np.log |\n|--:|--:|--:|--:|--:|--:|--:|")
    for n in SIZES:
        a = loglike(np.random.default_rng(0), n)
        functions = [np.sum, np.precise_sum, np.mean, math.fsum, np.log]
        t = best_times([lambda f=f: f(a) for f in functions if f is not math.fsum or n <= 10**6], budget=0.7)
        if n > 10**6:
            t.insert(3, None)
        sizes.append({"n": n, **{k: v for k, v in zip(["sum", "precise_sum", "mean", "fsum", "log"], t)}})
        cells = [f"{x:,.2f} us" if x is not None else "" for x in t]
        print(f"| {n:,} | {cells[0]} | {cells[1]} | {t[1] / t[0]:.1f} | {' | '.join(cells[2:])} |", flush=True)

    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps({"machine": LABEL, "numpy": np.__version__, "python": platform.python_version(),
                                  "load": LOAD, "cases": rows, "sizes": sizes}, indent=1) + "\n")


if __name__ == "__main__":
    main()
