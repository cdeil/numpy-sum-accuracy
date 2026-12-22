"""Count the added lines of the prototype commit, by kind of file: `pixi run size`."""
import subprocess
from collections import Counter
from pathlib import Path

KINDS = [
    ("C++ loops and ufunc", ("src/umath/precise_sum",)),
    ("tests and benchmark", ("/tests/", "benchmarks/")),
    ("type stubs", (".pyi",)),
    ("Python function and masked arrays", ("fromnumeric.py", "ma/core.py")),
    ("documentation", ("doc/",)),
    ("exports, build file", ("",)),
]
repo = Path(__file__).parents[1] / "numpy"


def git(*args):
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True, text=True).stdout


lines, code, files = Counter(), Counter(), Counter()
for row in git("diff", "--numstat", "HEAD~1").splitlines():
    added, _, name = row.split("\t")
    kind = next(k for k, patterns in KINDS if any(p in name for p in patterns))
    lines[kind] += int(added)
    files[kind] += 1
    text, inside = git("diff", "-U0", "HEAD~1", "--", name), False
    for line in text.splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        line = line[1:].strip()
        if name.endswith((".cpp", ".hpp", ".h")):
            comment = inside or line.startswith(("/*", "//"))
            inside = (inside or line.startswith("/*")) and "*/" not in line
        elif name.endswith(".py"):
            quotes = line.count('"""')
            comment = inside or quotes > 0 or line.startswith("#")
            inside ^= quotes == 1
        else:
            comment = False
        code[kind] += bool(line) and not comment

print("| part | files | added lines | without comments, docstrings, blank lines |\n|---|--:|--:|--:|")
for kind, _ in KINDS:
    print(f"| {kind} | {files[kind]} | {lines[kind]} | {code[kind]} |")
print(f"| **total** | **{files.total()}** | **{lines.total()}** | **{code.total()}** |")
