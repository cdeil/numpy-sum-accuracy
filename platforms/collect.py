"""Merge the raw results of run.sh: collect.py <raw folder> <output.json>

Times are the best of all repetitions. The script checks that every platform
summed the same bytes, and that the results have the same bits everywhere.
"""
import json
import sys
from pathlib import Path

KERNELS = [
    "macos-apple", "macos-gcc", "macos-conda", "ios-simulator",
    "linux-gcc-v2", "linux-clang-v2", "linux-gcc-v3", "linux-clang-v3", "linux-gcc-32bit",
    "wasm-simd-node", "wasm-simd-deno", "wasm-simd-chromium",
    "wasm-simd-bun", "wasm-simd-webkit", "wasm-simd-firefox",
    "wasm-scalar-node", "wasm-scalar-deno", "wasm-scalar-chromium",
    "wasm-scalar-bun", "wasm-scalar-webkit", "wasm-scalar-firefox",
    "macos-nosimd", "linux-gcc-nosimd",
]
NUMPY = ["numpy-native", "numpy-pyodide", "prototype-pyodide", "prototype-pyodide-simd"]

# Different code for the same sum: the bits have to be the same as well.
SAME_AS = {
    "precise_widest": "precise", "precise_no_simd": "precise",
    "precise_axis0_widest": "precise_axis0",
    "js_loop": "plain_loop", "js_sumPrecise": "exact",
    "np.sum": "np_sum", "np.cumsum": "plain_loop", "math.fsum": "exact",
    "np.precise_sum": "precise",
}


def read(path):
    """One raw file: the runs, the facts about the platform, the sums."""
    p = {"runs": [], "facts": {}, "inputs": {}, "sums": {}}
    for line in path.read_text().splitlines():
        d = json.loads(line)
        kind = d.pop("kind")
        d.pop("platform", None)
        if kind == "run":
            p["runs"].append(d)
        elif kind in ("platform", "browser", "numpy"):
            p["facts"].update(d)
        elif kind == "data":
            p["inputs"][d["data"], d["dtype"], d["n"]] = d
        elif kind == "check":  # float32 sums of real NumPy
            for case in ("np_sum_f32", "np_sum_f32_to_f64"):
                p["sums"][case, d["data"], d["n"]] = {"bits": d[case]}
        else:
            old = p["sums"].setdefault((d["case"], d["data"], d["n"]), d)
            if old.get("bits") != d.get("bits"):
                raise SystemExit(f"{path.name}: {line} is not reproducible")
            if "ns" in d:
                old["ns"] = min(old["ns"], d["ns"])
    p["label"] = p["runs"][0]["label"]
    return p


def compare(platforms):
    """Compare the bits of every sum with the first platform that has it."""
    reference, inputs = {}, {}
    for p in platforms.values():
        for key, d in p["inputs"].items():
            if inputs.setdefault(key, d)["input"] != d["input"]:
                raise SystemExit(f"{p['label']} summed other bytes: {key}")
        p["compared"], p["different"] = 0, []
        for key, d in p["sums"].items():
            if "bits" not in d:
                continue
            same = (SAME_AS.get(key[0], key[0]), *key[1:])
            other = reference.setdefault(same, d)
            p["compared"] += 1
            if other["bits"] != d["bits"]:
                p["different"].append(
                    {"case": key[0], "data": key[1], "n": key[2], "bits": d["bits"]})
    return reference, inputs


def times(p):
    """{case: {n: ns}}"""
    out = {}
    for (case, _, n), d in p["sums"].items():
        if "ns" in d:
            out.setdefault(case, {})[str(n)] = round(d["ns"], 4)
    return out


def write(platforms, reference, inputs, output):
    lines = lambda rows: "[\n" + ",\n".join("  " + json.dumps(r) for r in rows) + "\n ]"
    about = (
        "Written by platforms/collect.py. ns: nanoseconds per element by n, the best of many "
        "short samples, on machines with other load. input: hash of the summed bytes, equal on "
        "all platforms. results: valid for every platform, except for the sums that a platform "
        "lists under 'different'. error_ulp: distance to the exact sum in units in the last "
        "place, for axis 0 the largest of the 1000 sums, for np_sum_f32 in units of float32."
    )
    rows = [{
        "slug": slug, "label": p["label"], "cpu": p["runs"][0]["cpu"],
        "header": p["runs"][0]["header"], "date": p["runs"][0]["date"],
        "load": [r["load"] for r in p["runs"]], **p["facts"],
        "bits_compared": p["compared"], "different": p["different"], "ns": times(p),
        **({"error_ulp": {f"{k[0]}, {k[1]}": d["error_ulp"] for k, d in p["sums"].items()
                          if "error_ulp" in d}} if slug in NUMPY else {}),
    } for slug, p in platforms.items()]
    results = [
        {"case": k[0], "data": k[1], "n": k[2], "bits": d["bits"], "error_ulp": d["error_ulp"]}
        for k, d in reference.items() if "error_ulp" in d]
    text = (f'{{\n "about": {json.dumps(about)},\n "platforms": {lines(rows)},\n'
            f' "inputs": {lines(inputs.values())},\n "results": {lines(results)}\n}}\n')
    json.loads(text)
    output.parent.mkdir(exist_ok=True)
    output.write_text(text)


def ns(p, case, n):
    return p["sums"].get((case, "likelihood", n), {}).get("ns")


def cell(value, base=None):
    if value is None:
        return ""
    text = f"{value:.2f}" if value < 10 else f"{value:.0f}"
    if base is None:
        return text
    ratio = value / base
    return f"{text} ({ratio:.1f}x)" if ratio < 10 else f"{text} ({ratio:.0f}x)"


def row(*cells):
    return "| " + " | ".join(cells) + " |"


def head(*cells):
    return row(*cells) + "\n|" + "---|" * len(cells)


def kernel_table(platforms, n=10_000):
    yield head("Platform", "`np.sum`", "precise", "widest vectors", "float32: `np.sum`",
               "float32: precise", "axis 0: `np.sum`", "axis 0: precise", "exact (xsum)", "same bits")
    for p in platforms:
        base, base32, base0 = ns(p, "np_sum", n), ns(p, "np_sum_f32", n), ns(p, "np_sum_axis0", 10**6)
        wide = ns(p, "precise_widest", n) if p["facts"].get("widest", 1) > 2 else None
        bad = {d["case"] for d in p["different"]}
        yield row(p["label"], cell(base), cell(ns(p, "precise", n), base), cell(wide, base),
                  cell(base32), cell(ns(p, "precise_f32", n), base32),
                  cell(base0), cell(ns(p, "precise_axis0", 10**6), base0),
                  cell(ns(p, "exact", n), base),
                  "no: " + ", ".join(sorted(bad)) if bad else f"{p['compared']} of {p['compared']}")


def size_table(platforms):
    yield head("Platform", *(f"n = 1e{k}" for k in range(3, 8)))
    for p in platforms:
        cells = []
        for k in range(3, 8):
            a, b = ns(p, "np_sum", 10**k), ns(p, "precise", 10**k)
            cells.append("" if a is None else f"{a:.2f}, {b:.2f} ({b / a:.1f}x)")
        yield row(p["label"], *cells)


def js_table(platforms, n=100_000):
    yield head("Engine", "`np.sum` in WebAssembly", "precise in WebAssembly",
               "JavaScript loop", "`Math.sumPrecise`")
    for p in platforms:
        if ns(p, "js_loop", n) and p["facts"]["numpy_simd"]:
            yield row(p["label"].split(", ")[1], *(cell(ns(p, c, n)) or "not available" for c in (
                "np_sum", "precise", "js_loop", "js_sumPrecise")))


def error_table(reference):
    names = {"np_sum": "`np.sum`", "precise": "precise", "plain_loop": "plain loop",
             "np_sum_axis0": "`np.sum(axis=0)`", "precise_axis0": "precise, axis 0"}
    sets = [("likelihood", 10**6), ("mixed", 10**6), ("illcond", 10**6), ("extreme", 10**6), ("cancel", 40000)]
    yield head("Error in ulp", *(d for d, _ in sets))
    for case, name in names.items():
        yield row(name, *(f"{reference[case, d, n]['error_ulp']:.2g}"
                          if (case, d, n) in reference else "" for d, n in sets))


def numpy_table(platforms):
    yield head("ns per element, n = 1e6", *(p["label"] for p in platforms))
    for case in dict.fromkeys(k[0] for p in platforms for k in p["sums"] if "ns" in p["sums"][k]):
        yield row(f"`{case}`", *(cell(ns(p, case, 10**6)) for p in platforms))


def main(raw, output):
    platforms = {s: read(raw / f"{s}.jsonl") for s in KERNELS + NUMPY if (raw / f"{s}.jsonl").exists()}
    reference, inputs = compare(platforms)
    write(platforms, reference, inputs, output)
    print("header:", {r["header"] for p in platforms.values() for r in p["runs"]})
    kernels = [platforms[s] for s in KERNELS if s in platforms]
    for lines in (kernel_table(kernels), size_table(kernels), js_table(kernels), error_table(reference),
                  numpy_table([platforms[s] for s in NUMPY if s in platforms])):
        print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
