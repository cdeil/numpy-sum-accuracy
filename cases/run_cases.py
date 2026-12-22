"""Run all test cases against several sum functions.

Run from the repository root:

    uv run --no-project --with numpy python cases/run_cases.py

Another function can be added with --function module:name. It must take a
one-dimensional NumPy array. The script prints Markdown tables and writes
results/cases.json.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import json
import math
import platform
from collections import Counter, defaultdict
from pathlib import Path

import generated
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

PASS = "pass"
FAIL = "fail"
RAISED = "raised"  # the function raised an exception instead of giving a value
SIGN = "zero sign"  # the value is zero as expected, but has the other sign

# Order of the rows in the tables.
ORDER = ["one-signed", "many terms", "cancellation", "subnormal"]
ORDER += ["overflow", "special values", "signed zero"]
ORDER += ["guaranteed", "likely", "no", "not guaranteed"]


def python_floats(a, chunk=2**16):
    """Iterate over Python floats without a large list in memory."""
    parts = (a[i : i + chunk].tolist() for i in range(0, a.size, chunk))
    return itertools.chain.from_iterable(parts)


def on_slow_axis(function):
    """Sum over axis 0 of an (n, 2) array that holds the data twice."""

    def run(a):
        first, second = function(np.stack([a, a], axis=1), axis=0)
        assert first == second or (first != first and second != second)
        return first

    return run


def default_functions():
    functions = {
        "np.sum": np.sum,
        "np.sum, axis=0": on_slow_axis(np.sum),
        "sum": lambda a: sum(python_floats(a)),
        "math.fsum": lambda a: math.fsum(python_floats(a)),
    }
    if hasattr(np, "precise_sum"):
        functions["np.precise_sum"] = np.precise_sum
        functions["np.precise_sum, axis=0"] = on_slow_axis(np.precise_sum)
    return functions


def check(function, values, exact, expected, check_zero_sign=False):
    """Run one function on one case. Return the status, the value and the error.

    The error is in units of the last place of the expected value. It is None
    if that has no meaning: for an expected 0, inf or nan, or another inf or nan.
    """
    dtype = values.dtype.name
    try:
        with np.errstate(all="ignore"):
            result = float(values.dtype.type(function(values)))
    except (OverflowError, ValueError) as error:
        return RAISED, type(error).__name__, None
    if result == expected or (result != result and expected != expected):
        if check_zero_sign and math.copysign(1, result) != math.copysign(1, expected):
            return SIGN, result, None
        return PASS, result, 0.0
    if math.isfinite(result) and math.isfinite(expected) and expected != 0:
        return FAIL, result, generated.error_ulp(result, exact, dtype)
    return FAIL, result, None


def run(functions):
    """Return one record per case."""
    also_in = {v["id"]: v["also_in"] for v in generated.load_vectors()}
    records = []
    for case in itertools.chain(generated.explicit_cases(), generated.generated_cases()):
        exact = generated.exact_sum(case.values)
        expected = case.expected
        if expected is None:
            expected = generated.round_exact(exact, case.values.dtype.name)
        level = case.doubled_precision
        if level is None:
            level = generated.doubled_precision(case.values, case.values.dtype.name)
        condition = generated.condition_number(case.values)
        records.append(
            {
                "id": case.id,
                "sources": [case.source, *also_in.get(case.id, [])],
                "family": case.family,
                "kind": generated.kind_of(case.values),
                "dtype": case.values.dtype.name,
                "terms": case.values.size,
                "input_hash": hashlib.sha256(case.values.tobytes()).hexdigest()[:16],
                "condition": condition,
                "doubled_precision": level,
                "expected": expected,
                "results": {
                    name: check(function, case.values, exact, expected, case.check_zero_sign)
                    for name, function in functions.items()
                },
            }
        )
    return records


# Tables


def table(header, rows):
    lines = ["| " + " | ".join(map(str, row)) + " |" for row in [header, *rows]]
    lines.insert(1, "|---" * len(header) + "|")
    return "\n".join(lines) + "\n"


def pass_table(title, records, functions, groups_of):
    groups = defaultdict(list)
    for r in records:
        for group in groups_of(r):
            groups[group].append(r)
    rows = []
    for group in sorted(groups, key=lambda g: ORDER.index(g) if g in ORDER else -1):
        members = groups[group]
        counts = [sum(r["results"][f][0] == PASS for r in members) for f in functions]
        rows.append([group, len(members), *counts])
    return table([title, "cases", *functions], rows)


def error_text(result):
    status, value, ulp = result
    if status == PASS:
        return ""
    if status in (RAISED, SIGN):
        return value if status == RAISED else "sign of zero"
    return f"gives {value:.2g}" if ulp is None else f"{ulp:.2g} ulp"


def failure_table(records, functions):
    """All explicit cases that at least one function does not pass."""
    rows = []
    for r in records:
        errors = [error_text(r["results"][f]) for f in functions]
        if r["family"] is None and any(errors):
            rows.append([r["id"], r["doubled_precision"], f"{r['expected']:.17g}", *errors])
    return table(["case", "doubled precision", "expected", *functions], rows)


def family_table(records, functions):
    """Generated cases: how many fail, and the largest error."""
    families = defaultdict(list)
    for r in records:
        if r["family"]:
            families[r["family"]].append(r)
    rows = []
    for family, members in families.items():
        cells = []
        for f in functions:
            results = [r["results"][f] for r in members]
            counts = Counter(status for status, _, _ in results)
            failed = [r for r in results if r[0] == FAIL]
            cell = f"{counts[PASS]}"
            if failed:
                worst = max(failed, key=lambda r: -1 if r[2] is None else r[2])
                cell += f" ({error_text(worst)})"
            if counts[RAISED]:
                cell += f" ({counts[RAISED]} raised)"
            cells.append(cell)
        rows.append([family, len(members), *cells])
    return table(["generated family", "cases", *functions], rows)


def to_json(value):
    """JSON has no inf and nan, and hexadecimal floats keep all bits."""
    return value.hex() if isinstance(value, float) else value


def write_json(path, records, functions, environment):
    lines = []
    for r in records:
        r = dict(r, expected=to_json(r["expected"]))
        if r["condition"] is not None and math.isinf(r["condition"]):
            r["condition"] = "inf"
        r["results"] = {
            f: {"status": s, "value": to_json(v), "error_ulp": u}
            for f, (s, v, u) in r["results"].items()
        }
        lines.append(json.dumps(r, allow_nan=False))
    path.parent.mkdir(exist_ok=True)
    head = json.dumps({"environment": environment, "functions": list(functions)})
    path.write_text(head[:-1] + ',\n"cases": [\n' + ",\n".join(lines) + "\n]}\n")


def compare(new, old):
    """np.precise_sum must return the same bits on all platforms."""
    print(f"## Comparison with {old['environment']}\n")
    pairs = list(zip(new["cases"], old["cases"], strict=True))
    same = [(a, b) for a, b in pairs if a["input_hash"] == b["input_hash"]]
    print(f"{len(same)} cases with the same input. The other {len(pairs) - len(same)} use sin or log, "
          "whose last bit depends on the system.\n")
    different = []
    for a, b in same:
        for f in set(a["results"]) & set(b["results"]):
            if a["results"][f]["value"] != b["results"][f]["value"]:
                different.append((f, a["id"]))
    for f in new["functions"]:
        print(f"- `{f}`: {sum(f == g for g, _ in different)} of {len(same)} results differ")
    print()
    if any("precise_sum" in f for f, _ in different):
        raise SystemExit(f"np.precise_sum differs: {different}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--function", action="append", default=[], metavar="MODULE:NAME")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "cases.json")
    parser.add_argument("--compare", type=Path, help="results of another platform; fail if bits differ")
    args = parser.parse_args()
    other = json.loads(args.compare.read_text()) if args.compare else None
    functions = default_functions()
    for spec in args.function:
        module, name = spec.split(":")
        functions[spec] = getattr(importlib.import_module(module), name)
    environment = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "system": platform.system(),
        "machine": platform.machine(),
    }
    records = run(functions)
    write_json(args.output, records, functions, environment)

    names = list(functions)
    print("Environment: " + ", ".join(f"{k} {v}" for k, v in environment.items()) + "\n")
    print("## Passed cases by source\n")
    print("A case that is in several sources counts for each of them.\n")
    explicit = [r for r in records if r["family"] is None]
    print(pass_table("source (explicit cases)", explicit, names, lambda r: r["sources"]))
    print(family_table(records, names))
    print("## Passed cases by kind\n")
    print(pass_table("kind (all cases)", records, names, lambda r: [r["kind"]]))
    print("## Passed cases by what doubled precision can do\n")
    print(pass_table("doubled precision", records, names, lambda r: [r["doubled_precision"]]))
    print("## All cases\n")
    rows = []
    for status in (PASS, FAIL, RAISED, SIGN):
        counts = [sum(r["results"][f][0] == status for r in records) for f in names]
        rows.append([status, *counts])
    print(table([f"{len(records)} cases", *names], rows))
    if other:
        compare(json.loads(args.output.read_text()), other)
    print("## Explicit cases that are not passed\n")
    print("An empty cell means pass.\n")
    print(failure_table(records, names))


if __name__ == "__main__":
    main()
