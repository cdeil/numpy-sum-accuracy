"""One table for all platforms, from results/prototype-*.json: `pixi run table`."""
import json
from pathlib import Path

files = sorted(Path(__file__).parents[1].glob("results/prototype-*.json"))
runs = [json.loads(f.read_text()) for f in files]
runs.sort(key=lambda r: (r["machine"].startswith("GitHub"), r["machine"]))
names = [r["machine"].replace("GitHub ", "") + (" (CI)" if "GitHub" in r["machine"] else "") for r in runs]

print("Time of `np.precise_sum` relative to `np.sum`:\n")
print("| case, 1e6 values | " + " | ".join(names) + " |\n|---|" + "--:|" * len(runs))
for i, case in enumerate(runs[0]["cases"]):
    ratios = [r["cases"][i]["precise_sum"]["us"] / r["cases"][i]["sum"]["us"] for r in runs]
    print(f"| {case['case']} | " + " | ".join(f"{x:.1f}" for x in ratios) + " |")
for i, size in enumerate(runs[0]["sizes"]):
    ratios = [r["sizes"][i]["precise_sum"] / r["sizes"][i]["sum"] for r in runs]
    print(f"| {size['n']:,} float64 values | " + " | ".join(f"{x:.1f}" for x in ratios) + " |")

errors = {c["precise_sum"]["max_ulp"] for r in runs for c in r["cases"]}
print(f"\nLargest error of `np.precise_sum` in all cases on all platforms: {max(errors):g} ulp.")
same = all(abs(a["sum"]["max_ulp"] / b["sum"]["max_ulp"] - 1) < 1e-9 if b["sum"]["max_ulp"] else not a["sum"]["max_ulp"]
           for r in runs for a, b in zip(r["cases"], runs[0]["cases"]))
print(f"The errors of `np.sum` are {'the same' if same else 'not the same'} on all platforms.")
