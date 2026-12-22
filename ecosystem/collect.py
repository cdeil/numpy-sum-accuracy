"""Run all runtimes on the same data, compare, and write results/ecosystem.json.

    pixi run bench                                  all runtimes except Julia
    pixi run -e julia bench-julia                   add Julia
    pixi run bench --duckdb-only --duckdb-rows 1e8 --duckdb-versions 0.3.4 1.5.5 2.0.1

A run replaces only the rows of the runtimes it measured; the others stay.
"""
import argparse
import datetime
import json
import os
import platform
import shutil
import statistics
import struct
import subprocess
import sys
from pathlib import Path

from common import CACHE, DATA, FOLDER, ulp_error

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "ecosystem.json"

ONE_THREAD = {
    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1",
    "POLARS_MAX_THREADS": "1", "ARROW_NUM_THREADS": "1",
}
JULIA_VERSION = "1.13.4"

# The three probe sums of common.py: which results belong to which algorithm.
# np.add.reduceat adds the first number last, so it is a plain sum in another order.
TWO53 = 2.0**53
FINGERPRINTS = {
    (TWO53, 0.0, 0.0): "plain",
    (TWO53 + 2, 1.0, 0.0): "plain",
    (TWO53 + 2, 0.0, 0.0): "kahan",
    (TWO53 + 2, 2.0, 0.0): "neumaier",
    (TWO53 + 2, 2.0, 1.0): "exact",
}


def runtimes(julia):
    """Name of each runtime, its command and its extra environment."""
    if julia:
        return {"julia": julia_command()}
    python = {name: ([sys.executable, HERE / f"bench_{name}.py"], ONE_THREAD) for name in (
        "python", "numba", "pandas", "polars", "pyarrow", "duckdb", "sqlite")}
    if (CACHE / "install").exists():  # after `pixi run build` in the root folder
        root = HERE.parent
        python["prototype"] = ([os.environ.get("PIXI_EXE", "pixi"), "run", "-q", "--manifest-path", root / "pixi.toml",
                                "python", root / "prototype/branch.py", "run", HERE / "bench_prototype.py"], ONE_THREAD)
    js = HERE / "bench_js.mjs"
    return python | {
        "node": (["node", "--js-sum-precise", js], {}),
        "bun": (["bun", js], {}),
        "deno": (["deno", "run", f"--allow-read={FOLDER}", js], {}),
    }


def julia_command():
    """Install the Julia packages into the cache directory, not into the home directory."""
    env = {
        "JULIA_DEPOT_PATH": str(CACHE / "julia-depot"),
        "JULIAUP_DEPOT_PATH": str(CACHE / "juliaup"),
        "JULIA_NUM_THREADS": "1",
    }
    julia = ["julia"]
    if shutil.which("juliaup"):  # macOS, see pixi.toml
        julia.append(f"+{JULIA_VERSION}")
        subprocess.run(["juliaup", "add", JULIA_VERSION], env=os.environ | env,
                       capture_output=True)  # fails if it is already there
    julia += ["--startup-file=no", f"--project={HERE / 'julia'}"]
    subprocess.run([*julia, "-e", "using Pkg; Pkg.instantiate()"], env=os.environ | env, check=True)
    return [*julia, HERE / "bench_julia.jl"], env


def run(command, env, seconds):
    out = subprocess.run([*map(str, command), str(FOLDER), str(seconds)], check=True, text=True,
                         stdout=subprocess.PIPE, env=os.environ | env, cwd=HERE).stdout
    return [json.loads(line) for line in out.splitlines()]


def value(row, key):
    """Results come as hex floats or as the 16 hex digits of the float64."""
    if key in row:
        texts, convert = row[key], float.fromhex
    else:
        texts, convert = row[f"{key}_bits"], lambda t: struct.unpack(">d", bytes.fromhex(t))[0]
    return [convert(t) for t in texts] if isinstance(texts, list) else convert(texts)


def measure(name, command, env, seconds, rounds, extra):
    """Best time of several rounds. Repeat until the two best rounds agree within 10%."""
    best, times = {}, {}
    for i in range(rounds + extra):
        if i >= rounds and scatter(times) <= 0.1:
            break
        for row in run(command, env, seconds):
            key = (row["function"], row.get("data"))
            if "data" not in row:
                best[key] = row
                continue
            row["result"] = value(row, "result").hex()
            row.pop("result_bits", None)
            if key in best and best[key]["result"] != row["result"]:
                raise SystemExit(f"{name} {key}: the result changes from run to run")
            times.setdefault(key, []).append(row["ms"])
            if key not in best or row["ms"] < best[key]["ms"]:
                best[key] = row
    for key, values in times.items():
        best[key]["scatter"] = round(sorted(values)[1] / min(values) - 1, 3)
        best[key]["rounds"] = len(values)
    return list(best.values())


def scatter(times):
    return max(sorted(v)[1] / min(v) - 1 for v in times.values())


def evaluate(rows, info):
    """Add the error and the ratio to the plain sum; check the fingerprints."""
    probes = {r["function"]: tuple(value(r, "probe")) for r in rows if "data" not in r and not r.get("missing")}
    rows = [r for r in rows if "data" in r]
    plain = {(r["ecosystem"], r["data"]): r["ms"] for r in rows if r["plain"]}
    for r in rows:
        exact = float.fromhex(info["sets"][r["data"]]["exact"])
        r["ulp"] = ulp_error(float.fromhex(r["result"]), exact)
        base = plain.get((r["ecosystem"], r["data"]))
        r["ratio"] = r["ms"] / base if base else None
        seen = FINGERPRINTS.get(probes[r["function"]], "unknown")
        if seen != r["kind"]:
            raise SystemExit(f"{r['ecosystem']} {r['function']}: is {seen}, not {r['kind']}")
    return rows


def node_default():
    """Does Node.js have Math.sumPrecise without the flag?"""
    out = subprocess.run(["node", "-p", "typeof Math.sumPrecise"], capture_output=True, text=True)
    return out.stdout.strip() == "function"


def duckdb_replication(rows, versions):
    import duckdb

    out = []
    for version in versions or [duckdb.__version__]:
        command = [sys.executable]
        if version != duckdb.__version__:
            python = "3.10" if version.startswith("0.") else "3.14"
            command = [os.environ.get("PIXI_EXE", "pixi"), "exec", "-s", f"python={python}",
                       "-s", f"python-duckdb={version}", "python"]
        command += [HERE / "duckdb_replication.py", "--rows", rows]
        # not in the folder of a pixi project, so that `pixi exec` uses conda-forge only
        text = subprocess.run([*map(str, command)], check=True, text=True, cwd=FOLDER,
                              stdout=subprocess.PIPE).stdout
        out += [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    return out


def machine():
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                             text=True).stdout.strip()
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {"cpu": cpu, "cores": os.cpu_count(), "system": f"{platform.system()} {platform.machine()}"}


def number(x):
    if x == 0:
        return "0"
    return f"{x:.0f}" if x < 1e5 else f"{x:.0e}".replace("e+", "e")


def print_table(rows):
    print("| Runtime | Function | Algorithm | ns per number | Times plain sum "
          "| Error `nll` | Error `mixed` | Error `illcond` |")
    print("|---|---|---|--:|--:|--:|--:|--:|")
    seen = {}
    for r in rows:
        seen.setdefault((r["ecosystem"], r["function"]), {})[r["data"]] = r
    for (ecosystem, function), sets in seen.items():
        r = sets["nll"]
        ns = [sets[d]["ns_per_element"] for d in DATA]
        ratio = [sets[d]["ratio"] for d in DATA]
        times = "-" if None in ratio else span(ratio)
        errors = " | ".join(number(sets[d]["ulp"]) for d in DATA)
        print(f"| {ecosystem} {r['version'].split(',')[0]} | `{function}` | {r['algorithm']} "
              f"| {span(ns)} | {times} | {errors} |")


def span(values):
    """One number, or a range if the data sets differ by more than a quarter."""
    low, high = min(values), max(values)
    text = [f"{v:.2f}" if v < 0.995 else f"{v:.1f}" if v < 9.95 else f"{v:.0f}" for v in (low, high)]
    return text[0] if high < 1.25 * low else " to ".join(text)


def print_duckdb(rows):
    print("\n| DuckDB | `fsum` is | Rows | Threads | `avg` | `sum` | `fsum` | `favg` | `fsum` / `sum` |")
    print("|---|---|--:|--:|--:|--:|--:|--:|--:|")
    for r in rows:
        s = r["seconds"]
        cells = " | ".join(f"{s[f]:.4f} s" for f in ("avg", "sum", "fsum", "favg"))
        print(f"| {r['version']} | {r['fsum_algorithm']} | {r['rows'] / 1e6:.0f}M | {r['threads']} "
              f"| {cells} | {s['fsum'] / s['sum']:.1f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--julia", action="store_true", help="run only Julia")
    parser.add_argument("--seconds", type=float, default=0.05, help="per function, data set and round")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--extra", type=int, default=3, help="more rounds if the times scatter")
    parser.add_argument("--duckdb-only", action="store_true", help="only the DuckDB replication")
    parser.add_argument("--duckdb-rows", default="1e7", help="1e8 is the size of the pull request")
    parser.add_argument("--duckdb-versions", nargs="*", help="other releases, through `pixi exec`")
    args = parser.parse_args()

    info = json.loads((FOLDER / "data.json").read_text())
    old = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    result = {"data": info, "rows": old.get("rows", []), "runs": old.get("runs", {}),
              "duckdb_replication": old.get("duckdb_replication", [])}
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="minutes")
    load = [os.getloadavg()[0]]

    new = []
    if not args.duckdb_only:
        for name, (command, env) in runtimes(args.julia).items():
            print(f"{name} ...", file=sys.stderr, flush=True)
            new += evaluate(measure(name, command, env, args.seconds, args.rounds, args.extra), info)
            load.append(os.getloadavg()[0])
        measured = {r["ecosystem"] for r in new}
        result["rows"] = [r for r in result["rows"] if r["ecosystem"] not in measured] + new
    if not args.julia:
        print("duckdb replication ...", file=sys.stderr, flush=True)
        rows = duckdb_replication(args.duckdb_rows, args.duckdb_versions)
        keys = {(r["version"], r["rows"], r["threads"]) for r in rows}
        kept = [r for r in result["duckdb_replication"]
                if (r["version"], r["rows"], r["threads"]) not in keys]
        result["duckdb_replication"] = kept + rows
        load.append(os.getloadavg()[0])
    if not args.julia and not args.duckdb_only:
        result["node_has_sum_precise_without_flag"] = node_default()
    elif "node_has_sum_precise_without_flag" in old:
        result["node_has_sum_precise_without_flag"] = old["node_has_sum_precise_without_flag"]

    kind = "julia" if args.julia else "duckdb_replication" if args.duckdb_only else "bench"
    result["runs"][kind] = {
        "utc": now, **machine(),
        "load_average": {"min": round(min(load), 1), "median": round(statistics.median(load), 1),
                         "max": round(max(load), 1)},
    }
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(result, indent=1) + "\n")

    if new:
        print_table(new)
        for r in new:
            if r["scatter"] > 0.1:
                print(f"\nNot stable: {r['ecosystem']} {r['function']} {r['data']}: "
                      f"the two best of {r['rounds']} rounds differ by {r['scatter']:.0%}")
    if not args.julia:
        print_duckdb(rows)
    print(f"\nLoad average {result['runs'][kind]['load_average']}, written to results/ecosystem.json")


if __name__ == "__main__":
    main()
