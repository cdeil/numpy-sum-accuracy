# Compiled summation kernels: speed and accuracy

Which algorithm could be a higher-accuracy sum in NumPy? The kernels are written in C as a ufunc inner loop would be,
compiled without `-ffast-math` and called through `ctypes`. Results of 2026-12-22:
[results/kernels.csv](../results/kernels.csv).

| File | Content |
|---|---|
| `sums.c` | The kernels, once for `double` and once for `float`: plain, pairwise (port of NumPy), Kahan, Neumaier, Sum2, FABsum, double-double, exact partials. The lane versions use the vector extensions of GCC and Clang |
| `kernels.py` | Compiles and loads the kernels, generates the data sets, writes the CSV |
| `bench_stable.py` | Accuracy, condition numbers, speed, float32, chunked accumulation, packages from PyPI |
| `semantics.py` | Empty input, inf, nan, overflow, signed zeros, subnormals |
| `fastmath.py` | The same kernels compiled with `-ffast-math`, with and without a guard per function |

The exact superaccumulators come from [xsum](https://gitlab.com/radfordneal/xsum) by Radford Neal (MIT licence), which is
not part of this repository. Without it the scripts leave these methods out.

```bash
export STABLE_SUM_DATA=~/data/numpy-sum-accuracy/tasks/kernels   # scratch: compiled libraries
export XSUM_SRC=$STABLE_SUM_DATA/src/xsum
git clone --depth 1 https://gitlab.com/radfordneal/xsum.git $XSUM_SRC

export MACHINE="Apple M5 Pro" CC=cc BUILD="clang 21 -O3" SUMS_CFLAGS="-O3"
run="uv run --no-project --with numpy --with numba python"
$run bench_stable.py check                                     # pairwise == np.sum, exact == math.fsum
$run bench_stable.py accuracy accuracy-large cond float32
$run bench_stable.py speed-small speed speed-data speed32      # repeat on a busy machine, the best time is kept
$run bench_stable.py chunked                                   # 1e9 terms, takes minutes
$run semantics.py
$run fastmath.py
```

On Linux: `CC=gcc`, `SUMS_CFLAGS="-O3 -march=native"` for AVX2, and `BENCH_CPU=4` to stay on one performance core.
`SUMS_CSV` changes the output file. `uv run --no-project --with numpy --with numpy-quaddtype --with gmpy2 python` is needed for `bench_stable.py packages`.

In the CSV, `ns_per_element` is the best and `ns_median` the median time, `load` the load average. Accuracy rows of the Linux machine that
equal those of the Mac are left out.

How it is measured:

- Error: distance from the correctly rounded result (`math.fsum`) in units of its last place, so 0 means correctly
  rounded. Mean and maximum over random data sets with fixed seeds.
- Time: `time.perf_counter_ns` around one `ctypes` call that runs the kernel often enough for 0.3 ms. All methods take
  turns, 9 to 60 rounds. The best time is reported, the median is in the CSV as well.
- For a given number of lanes all builds (NEON, SSE2, AVX2; GCC and Clang) return the same bits. `check` prints a digest.
