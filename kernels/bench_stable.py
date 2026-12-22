"""Accuracy and speed of summation kernels compiled from C: python bench_stable.py TEST...

Tests: check, accuracy, accuracy-large, cond, speed, speed-small, speed-data, float32, speed32, chunked, packages.
"""
import math, os, sys, time
import numpy as np
from kernels import *

try:
    import numba as nb
except ImportError:
    nb = None

lib = Lib(build(tag=os.environ.get("TAG", "")))
now = time.perf_counter_ns


def block_fsum(x, block=1024):
    m = x.size // block * block
    return math.fsum([*x[:m].reshape(-1, block).sum(axis=1).tolist(), *x[m:].tolist()])


PYTHON = {
    "np.sum": lambda x: float(np.sum(x)),
    "math.fsum": math.fsum,
    "sum(x.tolist())": lambda x: sum(x.tolist()),
    "np.sum longdouble": lambda x: float(np.sum(x, dtype=np.longdouble)),
    "np.sum(np.sort(x))": lambda x: float(np.sum(np.sort(x))),
    "np.sum blocks of 1024 + fsum": block_fsum,
}
SLOW = {"math.fsum", "sum(x.tolist())", "np.sum(np.sort(x))"}

if nb is not None:

    @nb.njit
    def _nb_naive(x):
        s = 0.0
        for v in x:
            s += v
        return s

    @nb.njit
    def _nb_neumaier(x):
        s = 0.0
        c = 0.0
        for v in x:
            t = s + v
            if abs(s) >= abs(v):
                c += (s - t) + v
            else:
                c += (v - t) + s
            s = t
        return s + c

    _nb_naive(np.ones(3)), _nb_neumaier(np.ones(3))
    PYTHON |= {"numba plain loop": _nb_naive, "numba Neumaier": _nb_neumaier}


def check():
    """pairwise == np.sum bit for bit, exact kernels == math.fsum bit for bit."""
    rng = np.random.default_rng(0)
    bits = lambda v, t: np.asarray(v, t).tobytes()
    sizes = [*range(1, 300), 1000, 1023, 1024, 1025, 4096, 10007, 65536, 100003, 1000000, 1234567]
    bad = {"pairwise f64": 0, "pairwise f32": 0} | {m: 0 for m in EXACT if m in lib.f64}
    count = 0
    for n in sizes:
        for x in (rng.normal(0, 20, n), rng.lognormal(0, 5, n), rng.normal(size=n) * 10.0 ** rng.uniform(-300, 300, n)):
            count += 1
            bad["pairwise f64"] += bits(lib.f64["pairwise"](x), "f8") != bits(np.sum(x), "f8")
            y = np.clip(x, -1e30, 1e30).astype(np.float32)
            bad["pairwise f32"] += bits(lib.f32["pairwise"](y), "f4") != bits(np.sum(y), "f4")
            exact = math.fsum(x)
            for m in EXACT:
                if m in lib.f64:
                    bad[m] += lib.f64[m](x) != exact
    for cond in (1e8, 1e16, 1e24, 1e32, 1e60, 1e100):
        for seed in range(20):
            x, exact, _ = gen_sum(1000, cond, np.random.default_rng([seed, 7]))
            count += 1
            for m in EXACT:
                if m in lib.f64:
                    bad[m] += lib.f64[m](x) != exact
    print(f"check: {count} arrays, number of differences: {bad}, vector width {lib.dll.sums_vector_bytes()} bytes")
    # results for a given number of lanes must not depend on the vector width: print a digest
    x = np.random.default_rng(3).normal(0, 20, 100003)
    import hashlib
    h = hashlib.sha256()
    for kind, table in (("f64", lib.f64), ("f32", lib.f32)):
        y = x if kind == "f64" else x.astype(np.float32)
        for m in sorted(table):
            for n in (0, 1, 5, 17, 63, 100, 1000, 100003):
                h.update(np.float64(table[m](y[:n])).tobytes())
    print("digest of all kernel results:", h.hexdigest()[:16])
    assert not any(bad.values())


def accuracy(sizes=((1000, 200), (1_000_000, 20))):
    for n, seeds in sizes:
        for dname, gen in DATASETS.items():
            k = 1 if dname == "const" else seeds
            err = {}
            for seed in range(k):
                x = gen(n, np.random.default_rng([seed, n]))
                exact = math.fsum(x)
                for m, f in (lib.f64 | PYTHON).items():
                    err.setdefault(m, []).append(ulp_error(f(x), exact))
            save([dict(method=m, dataset=dname, dtype="float64", n=n, seeds=k, err_mean_ulp=float(np.mean(e)),
                       err_max_ulp=float(np.max(e)), correctly_rounded=float(np.mean(np.equal(e, 0))))
                  for m, e in err.items()], "accuracy")


def accuracy_large(n=100_000_000):
    for dname, seeds in (("nll", 3), ("const", 1)):
        err = {}
        for seed in range(seeds):
            x = DATASETS[dname](n, np.random.default_rng([seed, n]))
            exact = math.fsum(x)
            for m, f in (lib.f64 | PYTHON).items():
                if m not in SLOW or m == "math.fsum":
                    err.setdefault(m, []).append(ulp_error(f(x), exact))
        save([dict(method=m, dataset=dname, dtype="float64", n=n, seeds=len(e), err_mean_ulp=float(np.mean(e)),
                   err_max_ulp=float(np.max(e)), correctly_rounded=float(np.mean(np.equal(e, 0))))
              for m, e in err.items()], "accuracy")


def cond(n=2000, seeds=50):
    for c in (1e6, 1e8, 1e12, 1e16, 1e20, 1e24, 1e28, 1e32):
        rel, conds = {}, []
        for seed in range(seeds):
            x, exact, achieved = gen_sum(n, c, np.random.default_rng([seed, int(math.log10(c))]))
            conds.append(achieved)
            for m, f in (lib.f64 | PYTHON).items():
                rel.setdefault(m, []).append(abs(f(x) - exact) / abs(exact))
        g = float(np.exp(np.mean(np.log(conds))))
        save([dict(method=m, dataset=f"cond {c:.0e}", dtype="float64", n=n, seeds=seeds, cond=g,
                   correctly_rounded=float(np.mean(np.equal(e, 0))), rel_err_median=float(np.median(e)),
                   rel_err_max=float(np.max(e))) for m, e in rel.items()], "cond")


def time_methods(jobs, n, rounds, sample_ns=300_000):
    """jobs: name -> callable(reps). Round robin over the jobs, so that a disturbance hits all of
    them; returns name -> (best, median) in ns per element."""
    reps = {}
    for m, f in jobs.items():
        f(1)
        t0 = now(); f(1); dt = max(now() - t0, 1)
        reps[m] = max(1, math.ceil(sample_ns / dt))
        if reps[m] > 1:  # calibrate again with a longer run
            t0 = now(); f(reps[m]); dt = (now() - t0) / reps[m]
            reps[m] = max(1, math.ceil(sample_ns / dt))
    times = {m: [] for m in jobs}
    for r in range(rounds):
        for m, f in jobs.items():
            if r >= 3 and times[m][0] > 2e8:  # more than 0.2 s per sample: three samples only
                continue
            t0 = now(); f(reps[m]); t = now() - t0
            times[m].append(t if reps[m] == 1 else t / reps[m])
    return {m: (min(t) / n, float(np.median(t)) / n) for m, t in times.items()}


def loop(f, x):
    def run(reps):
        for _ in range(reps):
            f(x)
    return run


def report_speed(res, test, dataset, dtype, n):
    save([dict(method=m, dataset=dataset, dtype=dtype, n=n, ns_per_element=a, ns_median=b, load=os.getloadavg()[0])
          for m, (a, b) in res.items()], test, keep_best=True)
    base, ref = res["np.sum"][0], res["naive8"][0]
    print(f"n = {n}, {dataset}, load {os.getloadavg()[0]:.1f}, largest median/best: "
          f"{max(res, key=lambda m: res[m][1] / res[m][0])} {max(b / a for a, b in res.values()):.2f}")
    for m, (a, b) in res.items():
        print(f"  {m:30} {a:8.4f} ns  median {b:8.4f}  x np.sum {a / base:7.2f}  x naive8 {a / ref:7.2f}")
    sys.stdout.flush()


def speed(sizes=(1000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000)):
    for n in sizes:
        x = nll(n, np.random.default_rng(5))
        out, p = np.empty_like(x), np.exp(-x)
        jobs = {m: (lambda reps, f=lib.raw["f64", m]: f(x, reps)) for m in lib.f64}
        jobs |= {m: loop(f, x) for m, f in PYTHON.items() if not (n > 10**7 and m in SLOW)}
        jobs["np.log"] = loop(lambda v: np.log(v, out=out), p)
        jobs["np.exp"] = loop(lambda v: np.exp(v, out=out), -x)
        rounds = 60 if n <= 10**6 else 25 if n <= 10**7 else 9
        report_speed(time_methods(jobs, n, rounds), "speed", "nll", "float64", n)


def speed_data(n=1_000_000):
    """Methods with data-dependent branches: the same length, different data."""
    rng = np.random.default_rng(5)
    ill = np.concatenate([gen_sum(2000, 1e32, np.random.default_rng(s))[0] for s in range(20)])
    data = {"poisson": poisson(n, rng), "wide": wide(n, rng), "cond 1e+32": np.resize(ill, n),
            "uniform(1, 2)": rng.uniform(1, 2, n)}  # one exponent: the same chunk of xsum all the time
    names = [*EXACT, "neumaier", "neumaier_lanes16", "sum2_lanes16", "pairwise", "naive8"]
    for dname, x in data.items():
        jobs = {m: (lambda reps, f=lib.raw["f64", m]: f(x, reps)) for m in names if m in lib.f64}
        jobs |= {m: loop(PYTHON[m], x) for m in ("np.sum", "math.fsum", "sum(x.tolist())")}
        report_speed(time_methods(jobs, n, 40), "speed", dname, "float64", n)


def speed_small(sizes=(8, 16, 32, 64, 128, 256, 512)):
    """Cost per call for short arrays: many short rows summed along the last axis."""
    names = ["naive", "naive8", "pairwise", "neumaier", "sum2", *(f"sum2_lanes{k}" for k in LANES["f64"]),
             "fabsum128_k8", "fabsum128_k16", "pw_tree_sum2", "dd", *EXACT]
    for n in sizes:
        x = nll(n, np.random.default_rng(5))
        jobs = {m: (lambda reps, f=lib.raw["f64", m]: f(x, reps)) for m in names if m in lib.f64}
        report_speed(time_methods(jobs | {"np.sum": loop(np.sum, x)}, n, 60), "speed", "nll", "float64", n)


def weights(n, rng):
    """Event weights of a simulation: log-normal around 1."""
    return rng.lognormal(0, 0.5, n).astype(np.float32)


PYTHON32 = {
    "np.sum": lambda x: float(np.sum(x)),
    "np.sum(dtype=float64)": lambda x: float(np.sum(x, dtype=np.float64)),
    "math.fsum": math.fsum,
}


def float32():
    data = [("ones", 2**25, 1, lambda n, r: np.ones(n, np.float32)),
            ("const 0.1", 2**25, 1, lambda n, r: np.full(n, 0.1, np.float32)),
            ("weights", 2**25, 3, weights),
            ("weights", 1_000_000, 20, weights),
            ("wide", 1_000_000, 20, lambda n, r: r.normal(0, 20, n).astype(np.float32))]
    for dname, n, seeds, gen in data:
        err, value = {}, {}
        for seed in range(seeds):
            x = gen(n, np.random.default_rng([seed, n]))
            exact = math.fsum(x)
            for m, f in (lib.f32 | PYTHON32).items():
                value[m] = np.float32(f(x))
                err.setdefault(m, []).append(ulp_error(value[m], exact, np.float32))
        save([dict(method=m, dataset=dname, dtype="float32", n=n, seeds=seeds, err_mean_ulp=float(np.mean(e)),
                   err_max_ulp=float(np.max(e)), correctly_rounded=float(np.mean(np.equal(e, 0))),
                   rel_err_max=abs(float(value[m]) - exact) / abs(exact) if seeds == 1 else "")
              for m, e in err.items()], "float32")
        print(dname, n, "exact", exact, {m: float(v) for m, v in value.items()} if seeds == 1 else "", flush=True)


def speed32(sizes=(1000, 100_000, 1_000_000, 10_000_000, 100_000_000)):
    for n in sizes:
        x = weights(n, np.random.default_rng(5))
        jobs = {m: (lambda reps, f=lib.raw["f32", m]: f(x, reps)) for m in lib.f32}
        jobs |= {m: loop(PYTHON32[m], x) for m in ("np.sum", "np.sum(dtype=float64)")}
        report_speed(time_methods(jobs, n, 40 if n <= 10**7 else 9), "speed", "weights", "float32", n)


def chunked(chunks=1000, n=1_000_000, seeds=3):
    """1e9 terms in chunks of 1e6: running totals of the chunk results against the exact total."""
    import ctypes
    dll = lib.dll
    P, N = ctypes.c_void_p, ctypes.c_ssize_t
    dll.msum_init.argtypes, dll.msum_add.argtypes = [P], [P, P, N]
    dll.msum_result.argtypes, dll.msum_result.restype = [P], ctypes.c_double
    dll.sum2_pair16_f64.argtypes, dll.sum2_pair16_f64.restype = [P, N, P], None
    have_xsum = hasattr(dll, "xsum_large_sizeof")
    if have_xsum:
        dll.xsum_large_addv.argtypes, dll.xsum_large_addv.restype = [P, P, N], None
        dll.xsum_large_init.argtypes, dll.xsum_large_init.restype = [P], None
        dll.xsum_large_round.argtypes, dll.xsum_large_round.restype = [P], ctypes.c_double

    def two_sum(a, b):
        s = a + b
        z = s - a
        return s, (a - (s - z)) + (b - z)

    for dname in ("nll", "wide"):
        err, spent, exacts = {}, {}, []
        for seed in range(seeds):
            rng = np.random.default_rng([seed, chunks, n])
            exact_state = ctypes.create_string_buffer(dll.msum_sizeof())
            dll.msum_init(exact_state)
            if have_xsum:
                xs = ctypes.create_string_buffer(dll.xsum_large_sizeof())
                dll.xsum_large_init(xs)
            total = {k: 0.0 for k in ("naive", "np.sum", "sum2_lanes16")}
            pair = {k: (0.0, 0.0) for k in ("np.sum", "sum2_lanes16")}
            merged, out = (0.0, 0.0), np.zeros(2)

            def clock(name, t0):
                spent[name] = spent.get(name, 0) + now() - t0

            for _ in range(chunks):
                x = DATASETS[dname](n, rng)
                p = x.ctypes.data
                dll.msum_add(exact_state, p, n)
                t0 = now(); total["naive"] += lib.f64["naive"](x); clock("naive, plain total", t0)
                t0 = now(); v = float(np.sum(x)); total["np.sum"] += v; clock("np.sum, plain total", t0)
                s, c = pair["np.sum"]
                s, e = two_sum(s, v)
                pair["np.sum"] = s, c + e
                t0 = now(); v = lib.f64["sum2_lanes16"](x); total["sum2_lanes16"] += v
                clock("sum2_lanes16, plain total", t0)
                s, c = pair["sum2_lanes16"]
                s, e = two_sum(s, v)
                pair["sum2_lanes16"] = s, c + e
                t0 = now(); dll.sum2_pair16_f64(p, n, out.ctypes.data)
                s, e = two_sum(merged[0], out[0])
                merged = float(s), float(merged[1] + out[1] + e)
                clock("sum2_lanes16, (sum, compensation) merged", t0)
                if have_xsum:
                    t0 = now(); dll.xsum_large_addv(xs, p, n); clock("xsum_large accumulator", t0)
            exact = dll.msum_result(exact_state)
            exacts.append(exact)
            result = {"naive, plain total": total["naive"], "np.sum, plain total": total["np.sum"],
                      "np.sum, compensated total": sum(pair["np.sum"]),
                      "sum2_lanes16, plain total": total["sum2_lanes16"],
                      "sum2_lanes16, compensated total": sum(pair["sum2_lanes16"]),
                      "sum2_lanes16, (sum, compensation) merged": sum(merged)}
            if have_xsum:
                result["xsum_large accumulator"] = dll.xsum_large_round(xs)
            for m, v in result.items():
                err.setdefault(m, []).append(ulp_error(v, exact))
            print(dname, seed, exact, {m: e[-1] for m, e in err.items()}, flush=True)
        spent |= {f"{m}, compensated total": spent[f"{m}, plain total"] for m in ("np.sum", "sum2_lanes16")}
        save([dict(method=m, dataset=f"{dname} chunked", dtype="float64", n=chunks * n, seeds=seeds,
                   ns_per_element=spent[m] / (seeds * chunks * n), err_mean_ulp=float(np.mean(e)),
                   err_max_ulp=float(np.max(e)), correctly_rounded=float(np.mean(np.equal(e, 0))))
              for m, e in err.items()], "chunked")


def packages(n=1_000_000, seeds=5):
    """Packages from PyPI that come as wheels: numpy-quaddtype (128 bit floats) and gmpy2 (MPFR)."""
    import gmpy2, numpy_quaddtype
    quad = numpy_quaddtype.QuadPrecDType()
    methods = {
        "np.sum quaddtype": lambda x: float(np.sum(x.astype(quad))),
        "gmpy2.fsum(x.tolist())": lambda x: float(gmpy2.fsum(x.tolist())),
        "np.sum": PYTHON["np.sum"], "naive8": lib.f64["naive8"],
    }
    for dname in ("nll", "wide"):
        sets = [DATASETS[dname](n, np.random.default_rng([s, n])) for s in range(seeds)]
        times = time_methods({m: loop(f, sets[0]) for m, f in methods.items()}, n, 15)
        rows = []
        for m, f in methods.items():
            e = [ulp_error(f(x), math.fsum(x)) for x in sets]
            rows.append(dict(method=m, dataset=dname, dtype="float64", n=n, seeds=seeds, ns_per_element=times[m][0],
                             ns_median=times[m][1], err_mean_ulp=float(np.mean(e)), err_max_ulp=float(np.max(e))))
            print(rows[-1])
        save(rows, "packages")


if __name__ == "__main__":
    pin()
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}, numba {nb.__version__ if nb else 'none'}, "
          f"longdouble mantissa {np.finfo(np.longdouble).nmant} bits, build: {BUILD}, load {os.getloadavg()}")
    tests = {"check": check, "accuracy": accuracy, "accuracy-large": accuracy_large, "cond": cond, "speed": speed,
             "speed-small": speed_small, "speed-data": speed_data, "float32": float32, "speed32": speed32, "chunked": chunked,
             "packages": packages}
    for name in sys.argv[1:] or ["check"]:
        tests[name]()
