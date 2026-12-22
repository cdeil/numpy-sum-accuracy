"""Which kernels lose their accuracy with -ffast-math, and do per-function guards protect them?

SUMS_GUARD=1: clang "fp reassociate(off)", GCC optimize("no-fast-math").
SUMS_GUARD=2: clang "float_control(precise, on)", GCC optimize("no-associative-math").
Compiler from CC, for example CC=gcc.
"""
import time
from kernels import *

BUILDS = {"-O3": "", "-O3 -ffast-math": "_fast", "-O3 -ffast-math -DSUMS_GUARD=1": "_fast1",
          "-O3 -ffast-math -DSUMS_GUARD=2": "_fast2"}
NAMES = ("naive8 pairwise kahan kahan_lanes16 neumaier neumaier_lanes16 sum2 sum2_lanes16 fabsum128_k8 fabsum128_k16 "
         "fabsum128_k16_neumaier pw_blocks_sum2 pw_tree_sum2 dd msum xsum_small xsum_large").split()

n, seeds = 1_000_000, 5
libs = {f: Lib(build(f, tag=t + "_" + os.path.basename(CC))) for f, t in BUILDS.items()}
sets = [nll(n, np.random.default_rng([s, n])) for s in range(seeds)]
exact = [math.fsum(x) for x in sets]
ill = [gen_sum(2000, 1e12, np.random.default_rng([s, 12])) for s in range(20)]
special = {"inf": np.r_[np.ones(500), math.inf, np.ones(500)], "nan": np.r_[np.ones(500), math.nan, np.ones(500)]}
rows = []
print(f"{BUILD}\nMaximal error in ulp for {seeds} sets of {n} terms (nll); median relative error at condition 1e12; "
      "result with one inf, with one nan; ns per element\n")
print("| Method | " + " | ".join(f"`{f}`" for f in BUILDS) + " |\n|" + "---|" * (len(BUILDS) + 1))
for m in NAMES:
    cells = []
    for f, lib in libs.items():
        if m not in lib.f64:
            continue
        e = [ulp_error(lib.f64[m](x), t) for x, t in zip(sets, exact)]
        r = [abs(lib.f64[m](x) - t) / abs(t) for x, t, _ in ill]
        s = [lib.f64[m](v) for v in special.values()]
        t = []
        for _ in range(30):
            t0 = time.perf_counter_ns()
            lib.f64[m](sets[0])
            t.append((time.perf_counter_ns() - t0) / n)
        cells.append(f"{max(e):.0f} ulp; {np.median(r):.0e}; {s[0]:.4g}, {s[1]:.4g}; {min(t):.2f} ns")
        rows.append(dict(build=f"{BUILD.split(' -')[0]} {f}", method=m, dataset="nll", dtype="float64", n=n, seeds=seeds,
                         ns_per_element=min(t), err_mean_ulp=float(np.mean(e)), err_max_ulp=float(max(e))))
        rows.append(dict(build=f"{BUILD.split(' -')[0]} {f}", method=m, dataset="cond 1e+12", dtype="float64", n=2000,
                         seeds=20, rel_err_median=float(np.median(r)), rel_err_max=float(max(r))))
    print(f"| `{m}` | " + " | ".join(cells) + " |")
save(rows, "fast-math")
