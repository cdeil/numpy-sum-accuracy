# The same kernel on every platform

The prototype of `np.precise_sum` has its arithmetic in one small header,
[`precise_sum_kernels.hpp`](https://github.com/cdeil/numpy/blob/precise-sum/numpy/_core/src/umath/precise_sum_kernels.hpp).
Here we compile this file, unchanged, for many platforms and measure it.
One C++ program, [`kernel_bench.cpp`](kernel_bench.cpp), compares it with a copy of
the pairwise sum behind `np.sum`, and with an exact sum ([xsum](xsum/)).

## Results

- **Same bits everywhere.** 23 combinations of platform, compiler and engine give
  the same results to the last bit: at least 219 sums each, no difference.
- **2 to 3 times the time of `np.sum`** on Apple silicon with clang and in
  WebAssembly with SIMD. On x86-64 it is 5 times for 10⁴ values, 3 times for 10⁶ and
  1.6 times for 10⁷. Vectors for AVX2 would halve the time there.
- **Exact sums are 7 to 20 times slower** than `np.sum`.
- **It works in the browser.** The NumPy branch builds for Pyodide without changes,
  and all 309 tests of the new function pass there.

Time in nanoseconds per `float64`, for 10⁴ values; in brackets, relative to `np.sum`:

| Platform | `np.sum` | precise | axis 0: `np.sum` | axis 0: precise | exact | same bits |
|---|---|---|---|---|---|---|
| macOS arm64, Apple clang | 0.09 | 0.24 (2.7x) | 0.16 | 0.35 (2.1x) | 1.22 (14x) | yes |
| macOS arm64, GCC 16 | 0.06 | 0.26 (4.2x) | 0.14 | 0.25 (1.7x) | 1.18 (19x) | yes |
| macOS arm64, conda-forge clang | 0.09 | 0.23 (2.5x) | 0.21 | 0.39 (1.9x) | 1.22 (13x) | yes |
| iOS simulator, Apple clang | 0.12 | 0.29 (2.5x) | 0.20 | 0.37 (1.9x) | 1.31 (11x) | yes |
| Linux x86-64, GCC 16, SSE4 | 0.07 | 0.34 (4.5x) | 0.13 | 0.33 (2.5x) | 0.83 (11x) | yes |
| Linux x86-64, clang 23, SSE4 | 0.10 | 0.34 (3.5x) | 0.13 | 0.33 (2.5x) | 0.83 (8.5x) | yes |
| Linux x86-64, GCC 16, AVX2 | 0.07 | 0.33 (4.9x) | 0.13 | 0.33 (2.6x) | 0.83 (12x) | yes |
| the same, with 256-bit vectors | 0.07 | 0.17 (2.5x) | 0.13 | 0.17 (1.3x) | | yes |
| Linux x86-64, clang 23, AVX2 | 0.11 | 0.33 (3.0x) | 0.13 | 0.33 (2.5x) | 0.83 (7.5x) | yes |
| Linux x86, 32-bit, GCC 16, SSE4 | 0.07 | 0.34 (4.6x) | 0.13 | 0.33 (2.5x) | 0.77 (11x) | yes |
| WebAssembly SIMD, Node.js (V8) | 0.08 | 0.24 (3.1x) | 0.14 | 0.26 (1.9x) | 1.23 (16x) | yes |
| WebAssembly SIMD, Chromium (V8) | 0.09 | 0.24 (2.7x) | 0.13 | 0.26 (1.9x) | 1.53 (17x) | yes |
| WebAssembly SIMD, Bun (JavaScriptCore) | 0.07 | 0.22 (3.1x) | 0.14 | 0.29 (2.1x) | 1.24 (18x) | yes |
| WebAssembly SIMD, WebKit (JavaScriptCore) | 0.07 | 0.22 (3.1x) | 0.13 | 0.27 (2.0x) | 1.44 (20x) | yes |
| WebAssembly SIMD, Firefox | 0.12 | 0.25 (2.1x) | 0.16 | 0.42 (2.6x) | 2.25 (19x) | yes |
| WebAssembly without SIMD, Chromium (V8) | 0.13 | 0.48 (3.7x) | 0.22 | 0.51 (2.3x) | 1.25 (10x) | yes |
| macOS arm64, SIMD disabled in NumPy | 0.12 | 0.61 (4.9x) | 0.27 | 0.56 (2.1x) | 1.32 (11x) | yes |
| Linux x86-64, SIMD disabled in NumPy | 0.07 | 0.66 (9.1x) | 0.14 | 0.33 (2.5x) | 0.84 (12x) | yes |

Apple M5 Pro and Intel Core i5-14600K. "axis 0" sums a 1000 x 1000 array.
[`results/platforms.json`](../results/platforms.json) has all platforms, sizes and
`float32`, where `np.sum` stays in `float32` and is relatively faster: on x86-64 with
GCC the new kernel takes 8 to 9 times as long for 10⁴ values.

The errors are the same on every platform, in units in the last place (ulp).
0.5 or less means: correctly rounded.

| 10⁶ values | likelihood | mixed signs | ill-conditioned (10¹⁰) | extreme (10²⁴) | `[1, 1e100, 1, -1e100] * 10000` |
|---|---|---|---|---|---|
| `np.sum` | 0.12 | 5 | 3·10⁷ | 10²² | 5·10¹⁵ (gives 1, not 20000) |
| precise | 0.12 | 0.02 | 0 | 3·10⁹ | 0 |
| `np.sum(axis=0)`, worst column | 19 | 5·10³ | 5·10³ | 9·10³ | |
| precise, axis 0, worst column | 0.5 | 0.5 | 0.5 | 0.5 | |

The numbers in brackets are condition numbers. The column "extreme" shows the limit
of the method: twice the working precision is not exact.

## Why the bits agree, and how we know

The kernel always uses 8 lanes, whatever the width of the vectors, and it has only
additions and subtractions. There is nothing to contract to FMA and nothing from the
math library.

- All data come from an integer generator and exact products. A hash of the input
  proves that every platform summed the same bytes.
- On easy data every accurate method returns the correctly rounded sum, so equal bits
  prove little. On the "extreme" data an error remains, and it depends on the order of
  the operations. Equal bits there mean equal operations.
- This test found a problem in an earlier version of the header: without SIMD it used one
  lane instead of 8, and the last bits differed. The header now keeps the 8 lanes, which is
  also faster without SIMD.
- The copy of the pairwise sum is faithful: NumPy 2.4.6 gives the same bits, natively and
  in Pyodide, for `float64` and `float32`.

## For NumPy maintainers

- One baseline version of the kernel is enough to start: no CPU dispatch, one result.
- On x86-64, `np.sum` runs AVX2 code while the new kernel uses the SSE4 baseline. A
  dispatched AVX2 version takes 0.17 instead of 0.33 ns: 1.4 times `np.sum` for 10⁶
  values. The result has the same bits, so it can be added later without any visible change.
- `long double` is not a portable way to accuracy. It has 53 bits on macOS arm64 and
  Windows, 64 on Linux x86-64, and 113 in Pyodide, where it is done in software.

## For Python in the browser

NumPy in Pyodide uses the same pairwise sum with the same bits, and the same naive
sum for `axis=0` and `cumsum`. The accurate alternatives of today are slow there:

| ns per value, 10⁶ values, Node.js | native | Pyodide | branch in Pyodide | branch in Pyodide, with SIMD |
|---|---|---|---|---|
| `np.sum` | 0.14 | 0.17 | 0.22 | 0.18 |
| `np.precise_sum` | | | 0.81 | 0.39 |
| `np.sum(dtype=np.longdouble)` | 0.13 (no gain) | 15 | 15 | 15 |
| `math.fsum` | 20 | 54 | 49 | 49 |
| `np.sum(axis=0)` | 0.15 | 0.35 | 0.44 | 0.36 |
| `np.precise_sum(axis=0)` | | | 0.72 | 0.33 |

NumPy does not switch on WebAssembly SIMD today. With `-msimd128` the branch builds, the
tests of the new function pass, and it is twice as fast. We did not run the rest of
NumPy's tests in that build.

JavaScript has an exact sum in the language, `Math.sumPrecise`. Its speed differs a lot
between engines. Our kernel in WebAssembly, on the same 10⁵ values:

| ns per value | V8 (Chromium) | JavaScriptCore (WebKit) | Firefox |
|---|---|---|---|
| JavaScript loop | 0.47 | 0.58 | 0.50 |
| `Math.sumPrecise` | 1.9 | 26 | 60 |
| precise, WebAssembly SIMD | 0.24 | 0.22 | 0.25 |

Node.js 26 does not have `Math.sumPrecise` yet; Deno and Bun do.

## Run it

```sh
git submodule update --init --recursive
platforms/run.sh macos            # or: linux, ios, wasm, browser, wheels, pyodide
platforms/run.sh collect          # writes results/platforms.json, prints the tables
```

`run.sh` explains each platform. Builds go to `~/data/numpy-sum-accuracy`, not into the
checkout. `wasm` installs Emscripten with [pixi](https://pixi.sh). `browser` and `pyodide`
need `npm`; `wheels` builds the branch for Pyodide, about 5 minutes the first time.

**On an iPhone** (prepared, not yet measured on a device): `run.sh ios-device` builds
`KernelBench.app`, a program without a user interface. Copy a development profile to
`KernelBench.app/embedded.mobileprovision`, sign with `codesign`, then

```sh
xcrun devicectl device install app --device <id> KernelBench.app
xcrun devicectl device process launch --console --device <id> \
    org.example.kernelbench iphone 0.05 1e6
```

## Limits

- Both machines were busy with other work. Times are the best of many short samples in
  three runs. Trust the ratios to about 30 %, not the second digit. The load is in the JSON file.
- The iOS simulator runs on the processor of the Mac. It tests the iOS toolchain and the
  bits, not the speed of an iPhone.
- WebKit is Playwright's build, not Safari itself.
- Not measured here: Windows, Linux on arm64, and big-endian machines.
