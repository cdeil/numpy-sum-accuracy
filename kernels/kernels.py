"""Build and load the C kernels of sums.c, the data sets and the CSV output shared by the scripts."""
import csv, ctypes, math, os, pathlib, platform, subprocess, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SCRATCH = pathlib.Path(os.environ.get("STABLE_SUM_DATA", pathlib.Path.home() / "data/numpy-sum-accuracy/tasks/kernels"))
XSUM = pathlib.Path(os.environ.get("XSUM_SRC", HERE.parent / "platforms/xsum"))
CC = os.environ.get("CC", "cc")
CFLAGS = os.environ.get("SUMS_CFLAGS", "-O3")
MACHINE = os.environ.get("MACHINE", platform.machine())  # label in the CSV, for example "Apple M5 Pro"
BUILD = os.environ.get("BUILD", f"{CC} {CFLAGS}")  # label in the CSV
CSV = pathlib.Path(os.environ.get("SUMS_CSV", HERE.parent / "results/kernels.csv"))
FIELDS = ("machine build test method dataset dtype n seeds ns_per_element ns_median load "
          "err_mean_ulp err_max_ulp correctly_rounded cond rel_err_median rel_err_max").split()

LANES = {"f64": (4, 8, 16, 32), "f32": (8, 16, 32, 64)}
FABSUM = ("fabsum64_k8 fabsum128_k8 fabsum256_k8 fabsum1024_k8 fabsum128_k16 fabsum128_k32 "
          "fabsum256_k32 fabsum1024_k32 fabsum128_k16_neumaier").split()


def kernel_names(kind):
    k = LANES[kind]
    names = ["naive", *(f"naive{j}" for j in k), "pairwise", "kahan", *(f"kahan_lanes{j}" for j in k),
             "neumaier", *(f"neumaier_lanes{j}" for j in k), "sum2", *(f"sum2_lanes{j}" for j in k),
             *FABSUM, "pw_blocks_sum2", "pw_tree_sum2", "dd"]
    if kind == "f64":
        names += ["msum", "xsum_small", "xsum_large", "xsum_auto"]
    return names


EXACT = ("msum", "xsum_small", "xsum_large", "xsum_auto")


def build(flags=CFLAGS, cc=CC, tag="", xsum=True):
    """Compile sums.c (and xsum.c) into a shared library and return its path."""
    (SCRATCH / "build").mkdir(parents=True, exist_ok=True)
    out = SCRATCH / "build" / f"libsums{tag}.so"
    cmd = [cc, *flags.split(), "-shared", "-fPIC", "-w", "-o", str(out), str(HERE / "sums.c")]
    if xsum and (XSUM / "xsum.c").exists():
        cmd += ["-DHAVE_XSUM", f"-I{XSUM}", str(XSUM / "xsum.c")]
    subprocess.run([*cmd, "-lm"], check=True)
    return out


class Lib:
    """The kernels of one build. lib.f64["pairwise"](x) returns a Python float."""

    def __init__(self, path):
        self.dll = ctypes.CDLL(str(path))
        self.f64, self.f32, self.raw = {}, {}, {}
        for kind, ctype in (("f64", ctypes.c_double), ("f32", ctypes.c_float)):
            for name in kernel_names(kind):
                self._add(getattr(self, kind), kind, name, ctype)
        for k in LANES["f64"]:
            self._add(self.f32, "f32", f"acc64_lanes{k}", ctypes.c_double)

    def _add(self, table, kind, name, restype):
        fn = getattr(self.dll, f"{name}_{kind}", None)
        if fn is None:
            return
        fn.restype, fn.argtypes = restype, [ctypes.c_void_p, ctypes.c_ssize_t]
        dtype = np.float64 if kind == "f64" else np.float32

        def call(x, fn=fn):
            assert x.dtype == dtype and x.ndim == 1 and (x.flags.c_contiguous or x.size == 0)
            return fn(x.ctypes.data, x.size)

        table[name] = call
        driver = "repeat_f64" if kind == "f64" else "repeat_f32d" if restype is ctypes.c_double else "repeat_f32"
        rep = getattr(self.dll, driver)
        rep.restype = ctypes.c_double
        rep.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_ssize_t]
        ptr = ctypes.cast(fn, ctypes.c_void_p)
        self.raw[kind, name] = lambda x, reps: rep(ptr, x.ctypes.data, x.size, reps)


# --------------------------------------------------------------------------------------
# Data sets


def nll(n, rng):
    """Log densities of a Gaussian peak on an exponential background, as in ../bench.py."""
    s = rng.random(n) < 0.1
    z = np.where(s, rng.normal(0.5, 0.01, n), rng.exponential(1, n))
    pdf = 0.1 * np.exp(-0.5 * ((z - 0.5) / 0.01) ** 2) / (0.01 * 2.5066282746310002) + 0.9 * np.exp(-z)
    return -np.log(pdf)


def poisson(n, rng):
    """Poisson deviance per bin with expectations log-uniform between 0.01 and 10000."""
    mu = 10 ** rng.uniform(-2, 4, n)
    k = rng.poisson(mu).astype(float)
    return 2 * (mu - k + k * np.log(np.where(k > 0, k, 1) / mu) * (k > 0))


def wide(n, rng):
    return rng.normal(0, 20, n)


def const(n, rng):
    return np.full(n, 0.1)


DATASETS = {"nll": nll, "poisson": poisson, "wide": wide, "const": const}


def gen_sum(n, cond, rng):
    """Ill-conditioned sum: Algorithm 6.1 (GenDot) of Ogita, Rump, Oishi (2005) with all y_i = 1.

    First half: random mantissas with exponents uniform in [0, log2(cond)], both ends included.
    Second half: exponents falling from log2(cond) to 0, each term minus the exact sum so far,
    so that the running sum shrinks to order one. Then a random permutation.
    Returns the terms, their exact sum (rounded) and the achieved condition number.
    """
    b = math.log2(cond)
    for _ in range(20):  # sum |x| is about 3.6 n / b * 2**b times the size of the sum
        b = max(math.log2(cond) - math.log2(3.6 * n / b), 1.0)
    h = n // 2
    e = np.rint(rng.random(h) * b)
    e[0], e[-1] = round(b) + 1, 0
    x = np.zeros(n)
    x[:h] = (2 * rng.random(h) - 1) * 2.0**e
    partials = []

    def add(v):  # Shewchuk's exact partials
        i = 0
        for y in partials:
            if abs(v) < abs(y):
                v, y = y, v
            hi = v + y
            lo = y - (hi - v)
            if lo:
                partials[i] = lo
                i += 1
            v = hi
        partials[i:] = [v]

    for v in x[:h].tolist():
        add(v)
    e = np.rint(np.linspace(round(b) + 1, 0, n - h))
    r = (2 * rng.random(n - h) - 1) * 2.0**e
    for i, v in enumerate(r.tolist()):
        v -= math.fsum(partials)
        x[h + i] = v
        add(v)
    x = x[rng.permutation(n)]
    exact = math.fsum(x)
    return x, exact, math.fsum(np.abs(x)) / abs(exact)


# --------------------------------------------------------------------------------------


def pin():
    """Ask for a fast core: highest QoS class on macOS, one fixed core (BENCH_CPU) on Linux."""
    if sys.platform == "darwin":
        ctypes.CDLL(None).pthread_set_qos_class_self_np(0x21, 0)
    elif "BENCH_CPU" in os.environ:
        os.sched_setaffinity(0, {int(os.environ["BENCH_CPU"])})


def ulp_error(value, exact, dtype=np.float64):
    """Distance from the exactly rounded result in units of its last place."""
    with np.errstate(all="ignore"):
        r = dtype(exact)
        return abs(float(value) - float(r)) / float(np.spacing(abs(r)))


def save(rows, test, keep_best=False):
    """Write rows to the CSV; earlier rows of the same machine, build, test, method, data set and n
    are replaced. keep_best: an earlier faster time stays, so that several passes can be made on a
    busy machine (delete the rows after a change of the kernels)."""
    rows = [dict(machine=MACHINE, build=BUILD, test=test) | r for r in rows]
    for r in rows:
        for k, v in r.items():
            if isinstance(v, float):
                r[k] = f"{v:.4g}"
    key = lambda r: tuple(str(r.get(k, "")) for k in ("machine", "build", "test", "dataset", "dtype", "n", "method"))
    old = []
    if CSV.exists():
        with open(CSV, newline="") as f:
            old = list(csv.DictReader(f))
    if keep_best:
        before = {key(r): r for r in old}
        rows = [min(r, before.get(key(r), r), key=lambda q: float(q["ns_per_element"])) for r in rows]
    new = {key(r) for r in rows}
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, restval="", lineterminator="\n")
        w.writeheader()
        w.writerows([r for r in old if key(r) not in new] + rows)
    print(f"[{len(rows)} rows for {test} saved]", flush=True)
