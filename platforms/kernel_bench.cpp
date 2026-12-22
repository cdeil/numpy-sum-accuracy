/*
 * Speed and accuracy of the `np.precise_sum` kernels, without Python.
 *
 * This file includes `precise_sum_kernels.hpp` from the NumPy branch unchanged,
 * and compares it with what `np.sum` does today.  All data come from an integer
 * random generator and exact arithmetic, so every platform sums the same bytes;
 * the printed hashes prove it.
 *
 * Output: one JSON object per line.  Usage:
 *
 *     kernel_bench [platform label] [seconds per measurement] [largest n]
 *                  [shortest sample in microseconds]
 */
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "precise_sum_kernels.hpp"

extern "C" {
#define restrict __restrict
#include "xsum/xsum.h"
#undef restrict
}

#ifdef __APPLE__
#include <pthread.h>
#endif
#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define EXPORT extern "C"
#endif

namespace ps = np::precise_sum;
using u64 = std::uint64_t;

/* ------------------------------------------------------------------ data */

struct Random {  /* splitmix64 */
    u64 state;
    u64 next()
    {
        u64 z = (state += 0x9e3779b97f4a7c15u);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
        return z ^ (z >> 31);
    }
    std::int64_t bits(int n) { return (std::int64_t)(next() >> (64 - n)); }
};

static const char *const DATA[] = {
        "likelihood", "mixed", "illcond", "extreme", "cancel"};
constexpr int CANCEL = 4;

/*
 * No libm, and every product is exact: then neither the math library nor a
 * contraction to FMA can change a bit.
 *
 * likelihood  0.5 z^2 + log(sqrt(2 pi)), z nearly normal: all values positive
 * mixed       both signs, magnitudes from 2^-15 to 1
 * illcond     pairs that cancel almost completely, in random order: the
 *             condition number sum(|x|) / |sum(x)| is about 1e10 for float64,
 *             and 1e6 for float32, which cannot hold smaller differences
 * extreme     condition number about 1e24: too hard for twice the working
 *             precision.  An error remains and it depends on the order of the
 *             operations, so equal bits here mean equal operations.  (On
 *             easier data every accurate method gives the same bits.)
 * cancel      [1, 1e100, 1, -1e100] repeated: the exact sum is n / 2, and an
 *             unsafe floating point optimization would return 0
 */
static std::vector<double>
make_data(int kind, npy_intp n, bool float32 = false)
{
    std::vector<double> x(n);
    if (kind == CANCEL) {
        const double pattern[] = {1, 1e100, 1, -1e100};
        for (npy_intp i = 0; i < n; i++) {
            x[i] = pattern[i % 4];
        }
        return x;
    }
    Random random{(u64)(20261222 + kind)};
    if (kind == 0) {
        for (double &v : x) {
            std::int64_t k = -(std::int64_t(1) << 23);
            for (int j = 0; j < 4; j++) {
                k += random.bits(22);
            }
            const double z = (double)(7 * k) * 0x1p-24;  /* 26 bits */
            const double square = 0.5 * z * z;           /* exact */
            v = square + 0.9189385332046727;
        }
    }
    if (kind == 1) {
        for (double &v : x) {
            const double u = (double)((random.bits(53) << 1) - (std::int64_t(1) << 53));
            v = u * (0x1p-53 / (double)(1 << random.bits(4)));
        }
    }
    if (kind == 2) {
        const double rest = float32 ? 0x1.8p-12 : 0x1.4p-25;
        for (npy_intp i = 0; i + 1 < n; i += 2) {
            const double a = (double)((std::int64_t(1) << 52) + random.bits(52)) * 0x1p-52;
            const double tiny = (double)random.bits(32) * (0x1p-32 * rest);
            x[i] = random.bits(1) ? a : a * 128;
            x[i + 1] = tiny - x[i];
        }
    }
    if (kind == 3) {
        for (npy_intp i = 0; i + 1 < n; i += 2) {
            if (i % 8 == 0) {
                x[i] = (double)random.bits(32) * 0x1p-98;
                x[i + 1] = (double)random.bits(32) * 0x1p-98;
                continue;
            }
            const double a = (double)((std::int64_t(1) << 52) + random.bits(52)) * 0x1p-52;
            x[i] = a * (double)(1 << random.bits(4));
            x[i + 1] = -x[i];
        }
    }
    if (kind >= 2) {
        for (npy_intp i = n - 1; i > 0; i--) {
            std::swap(x[i], x[(npy_intp)(random.next() % (u64)(i + 1))]);
        }
    }
    return x;
}

/* FNV-1a, on 64-bit or 32-bit words instead of bytes. */
template <typename Word, typename T>
static u64
hash(const T *x, npy_intp n)
{
    static_assert(sizeof(Word) == sizeof(T));
    u64 h = 0xcbf29ce484222325u;
    for (npy_intp i = 0; i < n; i++) {
        Word word;
        std::memcpy(&word, x + i, sizeof(T));
        h = (h ^ word) * 0x100000001b3u;
    }
    return h;
}

/* --------------------------------------------- what NumPy does today */

/* `@TYPE@_pairwise_sum` of NumPy's loops_utils.h.src, as a template. */
#define PW_BLOCKSIZE 128
template <typename T>
static T
pairwise_sum(const char *a, npy_intp n, npy_intp stride)
{
    if (n < 8) {
        T res = -0.0;
        for (npy_intp i = 0; i < n; i++) {
            res += *((const T *)(a + i * stride));
        }
        return res;
    }
    else if (n <= PW_BLOCKSIZE) {
        npy_intp i;
        T r[8], res;
        r[0] = *((const T *)(a + 0 * stride));
        r[1] = *((const T *)(a + 1 * stride));
        r[2] = *((const T *)(a + 2 * stride));
        r[3] = *((const T *)(a + 3 * stride));
        r[4] = *((const T *)(a + 4 * stride));
        r[5] = *((const T *)(a + 5 * stride));
        r[6] = *((const T *)(a + 6 * stride));
        r[7] = *((const T *)(a + 7 * stride));
        for (i = 8; i < n - (n % 8); i += 8) {
            __builtin_prefetch(a + (i + 512 / (npy_intp)sizeof(T)) * stride, 0, 3);
            r[0] += *((const T *)(a + (i + 0) * stride));
            r[1] += *((const T *)(a + (i + 1) * stride));
            r[2] += *((const T *)(a + (i + 2) * stride));
            r[3] += *((const T *)(a + (i + 3) * stride));
            r[4] += *((const T *)(a + (i + 4) * stride));
            r[5] += *((const T *)(a + (i + 5) * stride));
            r[6] += *((const T *)(a + (i + 6) * stride));
            r[7] += *((const T *)(a + (i + 7) * stride));
        }
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) {
            res += *((const T *)(a + i * stride));
        }
        return res;
    }
    else {
        npy_intp n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum<T>(a, n2, stride)
               + pairwise_sum<T>(a + n2 * stride, n - n2, stride);
    }
}

/* np.sum(x) for contiguous x: one call.  numpy_bench.py checks the bits. */
template <typename T>
static double
np_sum(const T *x, npy_intp n)
{
    return pairwise_sum<T>((const char *)x, n, sizeof(T));
}

/* np.sum(x32, dtype=np.float64): the iterator casts blocks of 8192. */
static double
np_sum_cast(const float *x, npy_intp n)
{
    static double buffer[8192];
    double sum = 0;
    for (npy_intp i = 0; i < n; i += 8192) {
        const npy_intp m = n - i < 8192 ? n - i : 8192;
        for (npy_intp j = 0; j < m; j++) {
            buffer[j] = x[i + j];
        }
        sum += pairwise_sum<double>((const char *)buffer, m, sizeof(double));
    }
    return sum;
}

static double
plain_loop(const double *x, npy_intp n)
{
    double sum = 0;
    for (npy_intp i = 0; i < n; i++) {
        sum += x[i];
    }
    return sum;
}

/* ------------------------------------------- vectors of any width */

struct Scalar {
    using V = double;
    static constexpr npy_intp WIDTH = 1;
    static V zero() { return 0; }
    static V load(const double *p) { return *p; }
    static void store(V v, double *p) { *p = v; }
    static V add(V a, V b) { return a + b; }
    static V sub(V a, V b) { return a - b; }
};

#if NPY_HWY_F64
struct Widest {
    using V = np::simd::Vec<double>;
    static constexpr npy_intp WIDTH = np::simd::kMaxLanes<double>;
    static V zero() { return np::simd::Zero<double>(); }
    static V load(const double *p) { return np::simd::LoadU(p); }
    static void store(V v, double *p) { np::simd::StoreU(v, p); }
    static V add(V a, V b) { return np::simd::Add(a, b); }
    static V sub(V a, V b) { return np::simd::Sub(a, b); }
};
#else
using Widest = Scalar;
#endif

/* The simplest fast sum: 8 lanes, no error terms. */
static double
plain_8_lanes(const double *x, npy_intp n)
{
    using S = Widest;
    constexpr npy_intp NVEC = 8 / S::WIDTH;
    typename S::V vs[NVEC];
    double lane[8], sum = 0;
    npy_intp i = 0;
    for (npy_intp k = 0; k < NVEC; k++) {
        vs[k] = S::zero();
    }
    for (; i + 8 <= n; i += 8) {
        for (npy_intp k = 0; k < NVEC; k++) {
            vs[k] = S::add(vs[k], S::load(x + i + k * S::WIDTH));
        }
    }
    for (npy_intp k = 0; k < NVEC; k++) {
        S::store(vs[k], lane + k * S::WIDTH);
    }
    for (double v : lane) {
        sum += v;
    }
    for (; i < n; i++) {
        sum += x[i];
    }
    return sum;
}

template <typename S>
static inline void
twosum(typename S::V &s, typename S::V &c, const typename S::V x)
{
    const typename S::V t = S::add(s, x);
    const typename S::V z = S::sub(t, s);
    c = S::add(c, S::add(S::sub(s, S::sub(t, z)), S::sub(x, z)));
    s = t;
}

/*
 * `twosum_reduce_one` once more, for vectors of any width that divides 8.
 * With S = Widest: what a version for AVX2 or AVX-512 would do.
 * With S = Scalar: the same 8 lanes on a machine without SIMD.
 * The order of the additions is the same, so the result has to be the same.
 */
template <typename S>
static double
precise_lanes(const double *x, npy_intp n)
{
    constexpr npy_intp NVEC = 8 / S::WIDTH;
    typename S::V vs[NVEC], vc[NVEC];
    double ls[8], lc[8], s = 0, c = 0, cc = 0;
    npy_intp i = 0;
    if (n >= 16) {
        for (npy_intp k = 0; k < NVEC; k++) {
            vs[k] = vc[k] = S::zero();
        }
        for (; i + 8 <= n; i += 8) {
            for (npy_intp k = 0; k < NVEC; k++) {
                twosum<S>(vs[k], vc[k], S::load(x + i + k * S::WIDTH));
            }
        }
        for (npy_intp k = 0; k < NVEC; k++) {
            S::store(vs[k], ls + k * S::WIDTH);
            S::store(vc[k], lc + k * S::WIDTH);
        }
        for (int j = 0; j < 8; j++) {
            double e = 0;
            twosum<Scalar>(s, e, ls[j]);
            twosum<Scalar>(c, cc, e);
            twosum<Scalar>(c, cc, lc[j]);
        }
        c += cc;
    }
    for (; i < n; i++) {
        twosum<Scalar>(s, c, x[i]);
    }
    return s + c;
}

/* ------------------------------------------------ the new kernels */

/* The calls that `np.precise_sum` makes for contiguous input. */
template <typename X>
static double
precise(const X *x, npy_intp n)
{
    double s = 0, c = 0;
    ps::twosum_reduce_one<double, X, true>(s, c, (const char *)x, sizeof(X), n);
    return s + c;
}

static double
exact(const double *x, npy_intp n)
{
    static xsum_large_accumulator acc;
    xsum_large_init(&acc);
    xsum_large_addv(&acc, x, n);
    return xsum_large_round(&acc);
}

/* ------------------------------------------------- slow axis, axis=0 */

constexpr npy_intp ROWS = 1000, COLS = 1000;
static double axis_s[COLS], axis_c[COLS];

template <typename S>
static void
plain_axis0(const double *x)
{
    std::memset(axis_s, 0, sizeof(axis_s));
    for (npy_intp r = 0; r < ROWS; r++, x += COLS) {
        for (npy_intp i = 0; i < COLS; i += S::WIDTH) {
            S::store(S::add(S::load(axis_s + i), S::load(x + i)), axis_s + i);
        }
    }
}

template <void Reduce(double *, double *, const double *, npy_intp)>
static void
precise_axis0(const double *x)
{
    std::memset(axis_s, 0, sizeof(axis_s));
    std::memset(axis_c, 0, sizeof(axis_c));
    for (npy_intp r = 0; r < ROWS; r++) {
        Reduce(axis_s, axis_c, x + r * COLS, COLS);
    }
    for (npy_intp i = 0; i < COLS; i++) {
        axis_s[i] += axis_c[i];
    }
}

static void
many(double *s, double *c, const double *x, npy_intp n)
{
    ps::twosum_reduce_many<double, double>(s, c, x, n);
}

template <typename S>
static void
many_lanes(double *s, double *c, const double *x, npy_intp n)
{
    for (npy_intp i = 0; i < n; i += S::WIDTH) {
        typename S::V vs = S::load(s + i), vc = S::load(c + i);
        twosum<S>(vs, vc, S::load(x + i));
        S::store(vs, s + i);
        S::store(vc, c + i);
    }
}

/* ------------------------------------------------- error and output */

static double
ulp_of(double value)
{
    int exponent;
    std::frexp(value, &exponent);
    return std::ldexp(1.0, exponent - 53);
}

/* |result - exact sum| in ulp of the exact sum, without rounding `exact`. */
static double
error_ulp(const double *x, npy_intp n, npy_intp stride, double result)
{
    static xsum_small_accumulator acc;
    xsum_small_init(&acc);
    if (stride == 1) {
        xsum_small_addv(&acc, x, n);
    }
    else {
        for (npy_intp i = 0; i < n; i++) {
            xsum_small_add1(&acc, x[i * stride]);
        }
    }
    const double sum = xsum_small_round(&acc);
    xsum_small_add1(&acc, -result);
    return std::fabs(xsum_small_round(&acc)) / ulp_of(sum);
}

static const char *label = "unknown";
static double seconds = 0.15, sample_us = 50;

static const char *
compiler()
{
#if defined(__apple_build_version__)
    return "Apple clang " __clang_version__;
#elif defined(__EMSCRIPTEN__)
    return "Emscripten clang " __clang_version__;
#elif defined(__clang__)
    return "clang " __clang_version__;
#else
    return "GCC " __VERSION__;
#endif
}

static void
head(const char *kind)
{
    std::printf("{\"kind\": \"%s\", \"platform\": \"%s\"", kind, label);
}

static u64
bits_of(double value)
{
    u64 word;
    std::memcpy(&word, &value, 8);
    return word;
}

static volatile double sink;

/* Nanoseconds per element: the best of many short samples. */
template <typename F>
static double
measure(npy_intp n, F call)
{
    using clock = std::chrono::steady_clock;
    auto sample = [&](long repeats) {
        const auto start = clock::now();
        for (long i = 0; i < repeats; i++) {
            __asm__ volatile("" : : : "memory");
            sink = call();
        }
        return std::chrono::duration<double>(clock::now() - start).count();
    };
    const auto stop = clock::now() + std::chrono::duration<double>(seconds);
    long repeats = 1;
    while (sample(repeats) < 1e-6 * sample_us) {
        repeats *= 2;
    }
    double best = 1e300;
    for (int i = 0; i < 5 || clock::now() < stop; i++) {
        const double t = sample(repeats) / (double)repeats;
        best = t < best ? t : best;
    }
    return 1e9 * best / (double)n;
}

struct Input {
    const char *data;
    npy_intp n;
    const double *x;  /* the values, also those of the float32 cases */
    u64 hash;
    bool timed;
};

template <typename F>
static void
report(const char *name, const Input &in, F call, bool float32_result = false)
{
    const double result = call();
    double error = error_ulp(in.x, in.n, 1, result);
    if (float32_result) {
        error *= 0x1p-29;
    }
    head("sum");
    std::printf(", \"case\": \"%s\", \"data\": \"%s\", \"n\": %ld, "
                "\"input\": \"%016" PRIx64 "\", \"bits\": \"%016" PRIx64 "\", "
                "\"result\": \"%a\", \"error_ulp\": %.4g",
                name, in.data, (long)in.n, in.hash, bits_of(result), result, error);
    if (in.timed) {
        std::printf(", \"ns\": %.5g", measure(in.n, call));
    }
    std::printf("}\n");
    std::fflush(stdout);
}

template <typename F>
static void
report_axis0(const char *name, const Input &in, F call)
{
    call(in.x);
    double worst = 0;
    for (npy_intp i = 0; i < COLS; i++) {
        const double error = error_ulp(in.x + i, ROWS, COLS, axis_s[i]);
        worst = error > worst ? error : worst;
    }
    head("sum");
    std::printf(", \"case\": \"%s\", \"data\": \"%s\", \"n\": %ld, "
                "\"input\": \"%016" PRIx64 "\", \"bits\": \"%016" PRIx64 "\", "
                "\"error_ulp\": %.4g",
                name, in.data, (long)in.n, in.hash, hash<u64>(axis_s, COLS), worst);
    if (in.timed) {
        std::printf(", \"ns\": %.5g", measure(in.n, [&] {
            call(in.x);
            return axis_s[0];
        }));
    }
    std::printf("}\n");
    std::fflush(stdout);
}

static void
describe(const Input &in, const char *dtype)
{
    double absolute = 0;
    for (npy_intp i = 0; i < in.n; i++) {
        absolute += std::fabs(in.x[i]);
    }
    const double sum = exact(in.x, in.n);
    head("data");
    std::printf(", \"data\": \"%s\", \"dtype\": \"%s\", \"n\": %ld, "
                "\"input\": \"%016" PRIx64 "\", \"exact\": \"%a\", "
                "\"condition\": %.3g}\n",
                in.data, dtype, (long)in.n, in.hash, sum, absolute / std::fabs(sum));
}

static void
run(int kind, npy_intp n)
{
    const std::vector<double> data = make_data(kind, n);
    const double *x = data.data();
    /* The time does not depend on the values (except a little for xsum). */
    const bool timed = kind == 0 && seconds > 0;
    const Input in{DATA[kind], n, x, hash<u64>(x, n), timed};
    describe(in, "float64");

    report("plain_loop", in, [=] { return plain_loop(x, n); });
    report("plain_8_lanes", in, [=] { return plain_8_lanes(x, n); });
    report("np_sum", in, [=] { return np_sum(x, n); });
    report("precise", in, [=] { return precise(x, n); });
    report("precise_widest", in, [=] { return precise_lanes<Widest>(x, n); });
    report("precise_no_simd", in, [=] { return precise_lanes<Scalar>(x, n); });
    report("exact", in, [=] { return exact(x, n); });

    if (n == ROWS * COLS) {
        report_axis0("np_sum_axis0", in, plain_axis0<Widest>);
        report_axis0("precise_axis0", in, precise_axis0<many>);
        report_axis0("precise_axis0_widest", in,
                     precise_axis0<many_lanes<Widest>>);
    }

    if (kind == CANCEL) {
        return;  /* 1e100 is not a float32 */
    }
    std::vector<double> promoted = make_data(kind, n, true);
    std::vector<float> data32(n);
    for (npy_intp i = 0; i < n; i++) {
        promoted[i] = data32[i] = (float)promoted[i];
    }
    const float *f = data32.data();
    const Input in32{DATA[kind], n, promoted.data(),
                     hash<std::uint32_t>(f, n), timed};
    describe(in32, "float32");
    report("np_sum_f32", in32, [=] { return np_sum(f, n); }, true);
    report("np_sum_f32_to_f64", in32, [=] { return np_sum_cast(f, n); });
    report("precise_f32", in32, [=] { return precise(f, n); });
}

EXPORT int
bench(const char *platform, double seconds_per_case, double largest_n,
      double shortest_sample_us)
{
    static std::string name;
    name = platform;
    label = name.c_str();
    seconds = seconds_per_case;
    sample_us = shortest_sample_us;
#ifdef __APPLE__
    /* Ask for the fastest cores. */
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    head("platform");
    std::printf(", \"compiler\": \"%s\", \"simd\": \"%s\", \"numpy_simd\": %s, "
                "\"widest\": %d, \"pointer_bits\": %d}\n",
                compiler(),
#if NPY_HWY
                hwy::TargetName(HWY_TARGET),
#else
                "none",
#endif
                NPY_HWY_F64 ? "true" : "false", (int)Widest::WIDTH,
                (int)(8 * sizeof(void *)));
    for (npy_intp n = 1000; n <= (npy_intp)largest_n; n *= 10) {
        for (int kind = 0; kind < CANCEL; kind++) {
            run(kind, n);
        }
    }
    run(CANCEL, 40000);
    return 0;
}

/* For the JavaScript comparison: the same data and the same error measure. */
static std::vector<double> shared;

EXPORT const double *
shared_data(int kind, int n)
{
    shared = make_data(kind, n);
    return shared.data();
}

EXPORT double
shared_error_ulp(double result)
{
    return error_ulp(shared.data(), (npy_intp)shared.size(), 1, result);
}

#ifndef KERNEL_BENCH_NO_MAIN
int
main(int argc, char **argv)
{
    return bench(argc > 1 ? argv[1] : "unknown",
                 argc > 2 ? std::atof(argv[2]) : 0.15,
                 argc > 3 ? std::atof(argv[3]) : 1e7,
                 argc > 4 ? std::atof(argv[4]) : 50);
}
#endif
