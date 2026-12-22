"""Draw docs/speed-light.svg and docs/speed-dark.svg from results/ecosystem.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROWS = [  # ecosystem, function, label
    ("NumPy prototype", "np.precise_sum(ndarray)", "NumPy, np.precise_sum (prototype)"),
    ("Julia", "Xsum.xsum", "Julia, Xsum.xsum"),
    ("Julia", "KahanSummation.sum_kbn", "Julia, sum_kbn"),
    ("Python + NumPy", "sum(list)", "Python, sum(list)"),
    ("Node.js (V8)", "Math.sumPrecise(Array)", "Node.js, Math.sumPrecise"),
    ("DuckDB", "fsum(x)", "DuckDB, fsum"),
    ("SQLite", "sum(x)", "SQLite, sum"),
    ("Python + NumPy", "math.fsum(ndarray)", "Python, math.fsum(ndarray)"),
]
THEMES = {
    "light": {"text": "#191919", "muted": "#666666", "accent": "#257de0", "bar": "#b8b8b8", "axis": "#d0d0d0"},
    "dark": {"text": "#efefef", "muted": "#9c9c9c", "accent": "#338ced", "bar": "#5c5c5c", "axis": "#444444"},
}
WIDTH, LEFT, RIGHT, TOP, STEP, BAR = 760, 252, 60, 58, 28, 16

rows = json.loads((ROOT / "results/ecosystem.json").read_text())["rows"]
values = []
for ecosystem, function, label in ROWS:
    ns = [r["ns_per_element"] for r in rows if (r["ecosystem"], r["function"], r["data"]) == (ecosystem, function, "nll")]
    assert len(ns) == 1, (ecosystem, function, len(ns))
    values.append((label, ns[0]))

scale = (WIDTH - LEFT - RIGHT) / max(v for _, v in values)
height = TOP + STEP * len(values) + 12
for theme, c in THEMES.items():
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" role="img" '
        'font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif" font-size="13">',
        "<title>Time per value of accurate sums</title>",
        "<desc>" + "; ".join(f"{label}: {v:.2g} ns" for label, v in values) + "</desc>",
        f'<text x="0" y="17" font-size="15" font-weight="600" fill="{c["text"]}">Accurate sums: nanoseconds per value</text>',
        f'<text x="0" y="37" fill="{c["muted"]}">Shorter is better. One million float64 values, one thread, Apple M5 Pro</text>',
        f'<line x1="{LEFT}" x2="{LEFT}" y1="{TOP - 4}" y2="{height - 10}" stroke="{c["axis"]}"/>',
    ]
    for i, (label, v) in enumerate(values):
        y, w = TOP + i * STEP, max(v * scale, 3)
        r = min(4, w / 2)
        color, weight = (c["accent"], 600) if i == 0 else (c["bar"], 400)
        path = f"M{LEFT} {y}h{w - r:.1f}a{r:.1f} {r:.1f} 0 0 1 {r:.1f} {r:.1f}v{BAR - 2 * r:.1f}a{r:.1f} {r:.1f} 0 0 1 -{r:.1f} {r:.1f}h-{w - r:.1f}z"
        out += [
            f'<text x="{LEFT - 10}" y="{y + 12.5}" text-anchor="end" font-weight="{weight}" fill="{c["text"]}">{label}</text>',
            f'<path d="{path}" fill="{color}"/>',
            f'<text x="{LEFT + w + 7:.1f}" y="{y + 12.5}" font-weight="{weight}" fill="{c["text"]}">{v:.1f}</text>',
        ]
    (ROOT / f"docs/speed-{theme}.svg").write_text("\n".join(out) + "\n</svg>\n")
