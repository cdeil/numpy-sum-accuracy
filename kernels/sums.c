/*
 * Candidate kernels for a higher-accuracy floating-point sum in NumPy.
 *
 * Build as a shared library WITHOUT -ffast-math, for example
 *
 *     cc -O3 -shared -fPIC -o libsums.so sums.c
 *     cc -O3 -shared -fPIC -DHAVE_XSUM -I"$XSUM_SRC" -o libsums.so sums.c "$XSUM_SRC/xsum.c"
 *
 * The second form adds the exact superaccumulators of Radford Neal's xsum
 * (https://gitlab.com/radfordneal/xsum, MIT licence), which are not part of this file.
 *
 * Every kernel exists for double (suffix _f64) and float (suffix _f32): the file includes
 * itself twice with a different element type T. All kernels take a contiguous array.
 *
 * The SIMD kernels need the vector extensions of GCC or Clang.
 *
 * -DSUMS_GUARD=1 or 2 adds a per-function protection against -ffast-math (see STRICT_FN).
 *
 * Conventions shared by the kernels:
 * - the running sum starts at -0.0, as in NumPy's pairwise sum, so that a sum of negative
 *   zeros is a negative zero; a kernel called with n = 0 therefore returns -0.0;
 * - a compensated kernel returns s + c only if the compensation c is finite and non-zero.
 *   After an overflow or with inf or nan in the input, c is nan, and the kernel returns the
 *   plain sum s, which then has the same value as an uncompensated sum in the same order.
 */
#ifndef SUMS_TEMPLATE_PASS

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef ptrdiff_t idx;

#define PREFETCH(p) __builtin_prefetch((p), 0, 3)

/*
 * Per-function protection of the compensated kernels against -ffast-math.
 * SUMS_GUARD=1: clang "fp reassociate(off)" in the function body, GCC optimize("no-fast-math").
 * SUMS_GUARD=2: clang "float_control(precise, on)", GCC optimize("no-associative-math").
 */
#if defined(SUMS_GUARD) && defined(__clang__)
#  define STRICT_FN
#  if SUMS_GUARD == 2
#    define STRICT_BODY _Pragma("float_control(precise, on)")
#  else
#    define STRICT_BODY _Pragma("clang fp reassociate(off)")
#  endif
#elif defined(SUMS_GUARD) && defined(__GNUC__)
#  if SUMS_GUARD == 2
#    define STRICT_FN __attribute__((optimize("no-associative-math")))
#  else
#    define STRICT_FN __attribute__((optimize("no-fast-math")))
#  endif
#  define STRICT_BODY
#else
#  define STRICT_FN
#  define STRICT_BODY
#endif

/* TwoSum of Knuth: 6 operations, no branch. s + e == a + b exactly (s may alias a or b). */
#define TWO_SUM(a, b, s, e)                               \
    do {                                                  \
        const T ts_a = (a), ts_b = (b);                   \
        const T ts_s = ts_a + ts_b;                       \
        const T ts_z = ts_s - ts_a;                       \
        (e) = (ts_a - (ts_s - ts_z)) + (ts_b - ts_z);     \
        (s) = ts_s;                                       \
    } while (0)

/* Result of a compensated sum: the plain sum if the compensation is zero or not finite. */
#define FINISH(s, c) (((c) == 0 || !isfinite(c)) ? (s) : (s) + (c))

/* Stride in elements used by the NumPy ports. A global, so that the compiler cannot
   specialise the strided code for contiguous data: NumPy's loop gets the stride at run time. */
idx sums_stride = 1;

#define PW_BLOCKSIZE 128

/*
 * SIMD: the lane kernels are written with the GCC/Clang vector extensions in vectors of the
 * native width: 16 bytes for NEON and SSE2, 32 bytes for AVX2 (AVX-512 is not used).
 * A kernel with K lanes keeps K / VL vectors of VL elements in registers. Which element
 * goes to which lane, and the order in which the lanes are combined (lane j with lane
 * j + K/2, and so on), do not depend on the vector width: for a given K the result has the
 * same bits on every machine.
 */
#if defined(__AVX2__)
#  define SUMS_VBYTES 32
#  define LANES_F64(X) X(4, 1) X(8, 2) X(16, 4) X(32, 8)
#  define LANES_F32(X) X(8, 1) X(16, 2) X(32, 4) X(64, 8)
#else
#  define SUMS_VBYTES 16
#  define LANES_F64(X) X(4, 2) X(8, 4) X(16, 8) X(32, 16)
#  define LANES_F32(X) X(8, 2) X(16, 4) X(32, 8) X(64, 16)
#endif

int sums_vector_bytes(void) { return SUMS_VBYTES; }

/* REP(NV, M) expands to M(0) M(1) ... M(NV - 1) */
#define REP_1(M) M(0)
#define REP_2(M) M(0) M(1)
#define REP_4(M) REP_2(M) M(2) M(3)
#define REP_8(M) REP_4(M) M(4) M(5) M(6) M(7)
#define REP_16(M) REP_8(M) M(8) M(9) M(10) M(11) M(12) M(13) M(14) M(15)
#define REP(NV, M) REP_##NV(M)

/* FOLD_NV(v) adds the upper half of the vectors v0 ... v(NV-1) to the lower half until v0
   holds everything */
#define FOLD_1(v)
#define FOLD_2(v) v##0 += v##1;
#define FOLD_4(v) v##0 += v##2; v##1 += v##3; FOLD_2(v)
#define FOLD_8(v) v##0 += v##4; v##1 += v##5; v##2 += v##6; v##3 += v##7; FOLD_4(v)
#define FOLD_16(v)                                                          \
    v##0 += v##8;  v##1 += v##9;  v##2 += v##10; v##3 += v##11;             \
    v##4 += v##12; v##5 += v##13; v##6 += v##14; v##7 += v##15; FOLD_8(v)

#define SUMS_TEMPLATE_PASS

#define T double
#define ITYPE int64_t
#define F(name) name##_f64
#define ABS(v) fabs(v)
#define LANES(X) LANES_F64(X)
#include "sums.c"
#undef T
#undef ITYPE
#undef F
#undef ABS
#undef LANES

#define T float
#define ITYPE int32_t
#define F(name) name##_f32
#define ABS(v) fabsf(v)
#define LANES(X) LANES_F32(X)
#include "sums.c"
#undef T
#undef ITYPE
#undef F
#undef ABS
#undef LANES

/* ------------------------------------------------------------------------------------ */
/* acc64_lanesK: float32 input summed plainly in K float64 lanes, the usual cure for float32
 * sums. One conversion and one addition in double precision per element. */

typedef float f32_half __attribute__((vector_size(SUMS_VBYTES / 2), aligned(4), may_alias));

#define VL64 ((idx)(SUMS_VBYTES / sizeof(double)))
#define A64_INIT(j) vec_f64 s##j = zero;
#define A64_STEP(j) \
    s##j += __builtin_convertvector(*(const f32_half *)(x + i + (j) * VL64), vec_f64);
#define A64_STORE(j) memcpy(r + (j) * VL64, &s##j, sizeof(vec_f64));

#define DEF_ACC64_LANES(K, NV)                                                  \
    double acc64_lanes##K##_f32(const float *x, idx n)                          \
    {                                                                           \
        const vec_f64 zero = {0};                                               \
        double r[K];                                                            \
        idx i = 0;                                                              \
        REP(NV, A64_INIT)                                                       \
        for (; i + K <= n; i += K) { REP(NV, A64_STEP) }                        \
        REP(NV, A64_STORE)                                                      \
        for (int j = 0; i + j < n; j++) r[j] += (double)x[i + j];               \
        for (int w = K / 2; w > 0; w /= 2)                                      \
            for (int j = 0; j < w; j++) r[j] += r[j + w];                       \
        return r[0];                                                            \
    }

LANES_F64(DEF_ACC64_LANES)

/* ------------------------------------------------------------------------------------ */
/*
 * msum: exactly rounded sum with Shewchuk's partials, a C port of math.fsum of CPython
 * (Modules/mathmodule.c). The state can be kept between calls, so it is a mergeable
 * accumulator for chunked data. Differences from math.fsum, which raises exceptions:
 * an intermediate overflow gives nan here, and +inf together with -inf gives nan.
 */
/* The partials do not overlap, and a finite double has bits at 2098 positions, so there are at
   most 2098 of them. Usually 2 or 3; 89 were seen for exponents spread over 10**+-300. */
#define MSUM_MAX 2100

typedef struct {
    double p[MSUM_MAX];
    int n;
    int error; /* 1: intermediate overflow, 2: too many partials */
    double special_sum, inf_sum;
} msum_state;

size_t msum_sizeof(void) { return sizeof(msum_state); }

void msum_init(msum_state *st)
{
    st->n = 0;
    st->error = 0;
    st->special_sum = 0.0;
    st->inf_sum = 0.0;
}

STRICT_FN void msum_add(msum_state *st, const double *xs, idx count)
{
    STRICT_BODY
    double *p = st->p;
    int n = st->n;
    for (idx k = 0; k < count; k++) {
        double x = xs[k];
        const double xsave = x;
        int i = 0;
        for (int j = 0; j < n; j++) { /* for y in partials */
            double y = p[j];
            if (fabs(x) < fabs(y)) {
                const double t = x;
                x = y;
                y = t;
            }
            const double hi = x + y;
            const double yr = hi - x;
            const double lo = y - yr;
            if (lo != 0.0) p[i++] = lo;
            x = hi;
        }
        n = i; /* partials[i:] = [x] */
        if (x != 0.0) {
            if (!isfinite(x)) {
                /* intermediate overflow, or inf or nan among the summands */
                if (isfinite(xsave)) {
                    st->error = 1;
                }
                else {
                    if (isinf(xsave)) st->inf_sum += xsave;
                    st->special_sum += xsave;
                }
                n = 0; /* reset partials */
            }
            else if (n >= MSUM_MAX) {
                st->error = 2;
                n = 0;
            }
            else {
                p[n++] = x;
            }
        }
    }
    st->n = n;
}

STRICT_FN double msum_result(const msum_state *st)
{
    STRICT_BODY
    const double *p = st->p;
    int n = st->n;
    double hi = 0.0, lo = 0.0;
    if (st->error) return NAN;
    if (st->special_sum != 0.0) return isnan(st->inf_sum) ? NAN : st->special_sum;
    if (n > 0) {
        hi = p[--n];
        /* sum the partials from the top, stop when the sum becomes inexact */
        while (n > 0) {
            const double x = hi;
            const double y = p[--n];
            hi = x + y;
            const double yr = hi - x;
            lo = y - yr;
            if (lo != 0.0) break;
        }
        /* make round-half-even work across several partials */
        if (n > 0 && ((lo < 0.0 && p[n - 1] < 0.0) || (lo > 0.0 && p[n - 1] > 0.0))) {
            const double y = lo * 2.0;
            const double x = hi + y;
            const double yr = x - hi;
            if (y == yr) hi = x;
        }
    }
    return hi;
}

double msum_f64(const double *x, idx n)
{
    msum_state st;
    msum_init(&st);
    msum_add(&st, x, n);
    return msum_result(&st);
}

/* ------------------------------------------------------------------------------------ */
/* Exact superaccumulators of xsum (reference code, compiled separately from xsum.c). */

#ifdef HAVE_XSUM
#include "xsum.h"

size_t xsum_small_sizeof(void) { return sizeof(xsum_small_accumulator); }
size_t xsum_large_sizeof(void) { return sizeof(xsum_large_accumulator); }

double xsum_small_f64(const double *x, idx n)
{
    xsum_small_accumulator acc;
    xsum_small_init(&acc);
    xsum_small_addv(&acc, x, n);
    return xsum_small_round(&acc);
}

double xsum_large_f64(const double *x, idx n)
{
    xsum_large_accumulator acc;
    xsum_large_init(&acc);
    xsum_large_addv(&acc, x, n);
    return xsum_large_round(&acc);
}

/* What a library would do: the small accumulator for short arrays, the large one otherwise. */
double xsum_auto_f64(const double *x, idx n)
{
    return n < 256 ? xsum_small_f64(x, n) : xsum_large_f64(x, n);
}
#endif

/* ------------------------------------------------------------------------------------ */
/* Timing drivers: call a kernel `reps` times, so that one ctypes call covers many calls. */

double repeat_f64(double (*f)(const double *, idx), const double *x, idx n, idx reps)
{
    double acc = 0.0;
    for (idx r = 0; r < reps; r++) acc += f(x, n);
    return acc;
}

double repeat_f32(float (*f)(const float *, idx), const float *x, idx n, idx reps)
{
    double acc = 0.0;
    for (idx r = 0; r < reps; r++) acc += (double)f(x, n);
    return acc;
}

double repeat_f32d(double (*f)(const float *, idx), const float *x, idx n, idx reps)
{
    double acc = 0.0;
    for (idx r = 0; r < reps; r++) acc += f(x, n);
    return acc;
}

#else /* SUMS_TEMPLATE_PASS: the kernels, once for double and once for float */

typedef T F(vec) __attribute__((vector_size(SUMS_VBYTES)));
typedef T F(uvec) __attribute__((vector_size(SUMS_VBYTES), aligned(sizeof(T)), may_alias));
typedef ITYPE F(ivec) __attribute__((vector_size(SUMS_VBYTES)));

#define V F(vec)
#define VL ((idx)(SUMS_VBYTES / sizeof(T)))
#define LOAD(p) ((V) * (const F(uvec) *)(p))
#define STORE(p, v) memcpy((p), &(v), sizeof(V))
/* bits of a where the mask m is set, bits of b elsewhere */
#define SELECT(m, a, b) ((V)(((m) & (F(ivec))(a)) | (~(m) & (F(ivec))(b))))

/* ------------------------------------------------------------------------------------ */
/* 1. naive: plain loop in strict order. 1 addition per element, one dependency chain.   */

T F(naive)(const T *x, idx n)
{
    T s = (T)-0.0;
    for (idx i = 0; i < n; i++) s += x[i];
    return s;
}

/* 2. naiveK: plain sum in K independent lanes, as a SIMD sum does. 1 addition per element.
 *    The n % K elements at the end are added to the first lanes. */

#define NV_INIT(j) V s##j = minus_zero;
#define NV_STEP(j) s##j += LOAD(x + i + (j) * VL);
#define NV_STORE(j) STORE(r + (j) * VL, s##j);

#define DEF_NAIVE_LANES(K, NV)                                                  \
    static inline __attribute__((always_inline))                                \
    T F(plain##K)(const T *x, idx n)                                            \
    {                                                                           \
        const V minus_zero = -(V){0};                                           \
        idx i = 0;                                                              \
        REP(NV, NV_INIT)                                                        \
        for (; i + K <= n; i += K) { REP(NV, NV_STEP) }                         \
        if (i == n) { /* fold in registers */                                   \
            T r[SUMS_VBYTES / sizeof(T)];                                       \
            FOLD_##NV(s)                                                        \
            STORE(r, s0);                                                       \
            for (idx w = VL / 2; w > 0; w /= 2)                                 \
                for (idx j = 0; j < w; j++) r[j] += r[j + w];                   \
            return r[0];                                                        \
        }                                                                       \
        else {                                                                  \
            T r[K];                                                             \
            REP(NV, NV_STORE)                                                   \
            for (idx j = 0; i + j < n; j++) r[j] += x[i + j];                   \
            for (idx w = K / 2; w > 0; w /= 2)                                  \
                for (idx j = 0; j < w; j++) r[j] += r[j + w];                   \
            return r[0];                                                        \
        }                                                                       \
    }                                                                           \
    T F(naive##K)(const T *x, idx n) { return F(plain##K)(x, n); }

LANES(DEF_NAIVE_LANES)

/* ------------------------------------------------------------------------------------ */
/* 3. pairwise: port of NumPy's @TYPE@_pairwise_sum (numpy/_core/src/umath/loops_utils.h.src),
 *    with the run-time stride of the original. pw_leaf is its part for n <= 128. */

static inline T F(pw_leaf)(const char *a, idx n, idx stride)
{
    if (n < 8) {
        idx i;
        /* start with -0 to preserve -0 values */
        T res = (T)-0.0;

        for (i = 0; i < n; i++) {
            res += *((const T *)(a + i * stride));
        }
        return res;
    }
    else {
        idx i;
        T r[8], res;

        /* sum a block with 8 accumulators */
        r[0] = *((const T *)(a + 0 * stride));
        r[1] = *((const T *)(a + 1 * stride));
        r[2] = *((const T *)(a + 2 * stride));
        r[3] = *((const T *)(a + 3 * stride));
        r[4] = *((const T *)(a + 4 * stride));
        r[5] = *((const T *)(a + 5 * stride));
        r[6] = *((const T *)(a + 6 * stride));
        r[7] = *((const T *)(a + 7 * stride));

        for (i = 8; i < n - (n % 8); i += 8) {
            /* small blocksizes seems to mess with hardware prefetch */
            PREFETCH(a + (i + 512 / (idx)sizeof(T)) * stride);
            r[0] += *((const T *)(a + (i + 0) * stride));
            r[1] += *((const T *)(a + (i + 1) * stride));
            r[2] += *((const T *)(a + (i + 2) * stride));
            r[3] += *((const T *)(a + (i + 3) * stride));
            r[4] += *((const T *)(a + (i + 4) * stride));
            r[5] += *((const T *)(a + (i + 5) * stride));
            r[6] += *((const T *)(a + (i + 6) * stride));
            r[7] += *((const T *)(a + (i + 7) * stride));
        }

        /* accumulate now to avoid stack spills for single peel loop */
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));

        /* do non multiple of 8 rest */
        for (; i < n; i++) {
            res += *((const T *)(a + i * stride));
        }
        return res;
    }
}

static inline T F(pairwise_sum)(const char *a, idx n, idx stride)
{
    if (n <= PW_BLOCKSIZE) {
        return F(pw_leaf)(a, n, stride);
    }
    else {
        /* divide by two but avoid non-multiples of unroll factor */
        idx n2 = n / 2;

        n2 -= n2 % 8;
        return F(pairwise_sum)(a, n2, stride) + F(pairwise_sum)(a + n2 * stride, n - n2, stride);
    }
}

T F(pairwise)(const T *x, idx n)
{
    return F(pairwise_sum)((const char *)x, n, sums_stride * (idx)sizeof(T));
}

/* 8b. pw_tree_sum2: NumPy's recursion and leaves unchanged, but every addition of the tree
 *     is a TwoSum whose rounding error goes into one compensation term.
 *     Extra cost: 7 operations per tree node, that is per 64 to 128 elements. */

STRICT_FN static T F(pw_tree_rec)(const char *a, idx n, idx stride, T *c)
{
    STRICT_BODY
    if (n <= PW_BLOCKSIZE) {
        return F(pw_leaf)(a, n, stride);
    }
    else {
        idx n2 = n / 2;
        T s, e;

        n2 -= n2 % 8;
        const T s1 = F(pw_tree_rec)(a, n2, stride, c);
        const T s2 = F(pw_tree_rec)(a + n2 * stride, n - n2, stride, c);
        TWO_SUM(s1, s2, s, e);
        *c += e;
        return s;
    }
}

STRICT_FN T F(pw_tree_sum2)(const T *x, idx n)
{
    STRICT_BODY
    T c = 0;
    const T s = F(pw_tree_rec)((const char *)x, n, sums_stride * (idx)sizeof(T), &c);
    return FINISH(s, c);
}

/* 8c. pw_blocks_sum2: NumPy's 128-element block kernel on consecutive blocks, the block
 *     sums combined with Sum2 instead of the recursion tree. */

STRICT_FN T F(pw_blocks_sum2)(const T *x, idx n)
{
    STRICT_BODY
    const idx stride = sums_stride * (idx)sizeof(T);
    const char *a = (const char *)x;
    T s = (T)-0.0, c = 0, e;
    idx i = 0;
    for (; n - i > PW_BLOCKSIZE; i += PW_BLOCKSIZE) {
        const T r = F(pw_leaf)(a + i * stride, PW_BLOCKSIZE, stride);
        TWO_SUM(s, r, s, e);
        c += e;
    }
    const T r = F(pw_leaf)(a + i * stride, n - i, stride);
    TWO_SUM(s, r, s, e);
    c += e;
    return FINISH(s, c);
}

/* ------------------------------------------------------------------------------------ */
/* 4. kahan: classic Kahan sum. 4 operations per element, all four on the dependency chain. */

STRICT_FN T F(kahan)(const T *x, idx n)
{
    STRICT_BODY
    T s = 0, c = 0;
    for (idx i = 0; i < n; i++) {
        const T y = x[i] - c;
        const T t = s + y;
        c = (t - s) - y;
        s = t;
    }
    return s;
}

/* kahan_lanesK: Kahan in K lanes (the idea of ROOT::Math::KahanSum<T, N>). The lanes are
 * combined with TwoSum. */

#define CS_INIT(j) V s##j = minus_zero, c##j = zero;
#define CS_STORE(j) STORE(ls + (j) * VL, s##j); STORE(lc + (j) * VL, c##j);

/* Combine K lanes (sum ls, compensation lc): lane j with lane j + K/2, and so on */
#define CS_FOLD(K)                                                              \
    for (idx w = K / 2; w > 0; w /= 2)                                          \
        for (idx j = 0; j < w; j++) {                                           \
            T e;                                                                \
            TWO_SUM(ls[j], ls[j + w], ls[j], e);                                \
            lc[j] = (lc[j] + lc[j + w]) + e;                                    \
        }

#define KH_STEP(j)                                                              \
    {                                                                           \
        const V y = LOAD(x + i + (j) * VL) - c##j;                              \
        const V t = s##j + y;                                                   \
        c##j = (t - s##j) - y;                                                  \
        s##j = t;                                                               \
    }

#define DEF_KAHAN_LANES(K, NV)                                                  \
    STRICT_FN T F(kahan_lanes##K)(const T *x, idx n)                            \
    {                                                                           \
        STRICT_BODY                                                             \
        const V zero = {0}, minus_zero = -(V){0};                               \
        T ls[K], lc[K];                                                         \
        idx i = 0;                                                              \
        REP(NV, CS_INIT)                                                        \
        for (; i + K <= n; i += K) { REP(NV, KH_STEP) }                         \
        REP(NV, CS_STORE)                                                       \
        for (idx j = 0; i + j < n; j++) {                                       \
            const T y = x[i + j] - lc[j];                                       \
            const T t = ls[j] + y;                                              \
            lc[j] = (t - ls[j]) - y;                                            \
            ls[j] = t;                                                          \
        }                                                                       \
        for (idx j = 0; j < K; j++) lc[j] = -lc[j];                             \
        CS_FOLD(K)                                                              \
        return FINISH(ls[0], lc[0]);                                            \
    }

LANES(DEF_KAHAN_LANES)

/* ------------------------------------------------------------------------------------ */
/* 5. neumaier: Kahan-Babuska-Neumaier with the magnitude branch. 4 additions, 2 absolute
 *    values and a comparison per element; only s = s + x is on the dependency chain. */

STRICT_FN T F(neumaier)(const T *x, idx n)
{
    STRICT_BODY
    T s = (T)-0.0, c = 0;
    for (idx i = 0; i < n; i++) {
        const T v = x[i];
        const T t = s + v;
        if (ABS(s) >= ABS(v))
            c += (s - t) + v;
        else
            c += (v - t) + s;
        s = t;
    }
    return FINISH(s, c);
}

/* 7. neumaier_lanesK: the same in K lanes, the branch written as a select of the operands.
 *    4 additions, 2 absolute values, a comparison and 2 selects per element. */

#define NM_STEP(j)                                                              \
    {                                                                           \
        const V a = s##j, b = LOAD(x + i + (j) * VL);                           \
        const V t = a + b;                                                      \
        const F(ivec) big = (V)((F(ivec))a & abs_mask) >= (V)((F(ivec))b & abs_mask); \
        c##j += (SELECT(big, a, b) - t) + SELECT(big, b, a);                    \
        s##j = t;                                                               \
    }

#define DEF_NEUMAIER_LANES(K, NV)                                               \
    STRICT_FN T F(neumaier_lanes##K)(const T *x, idx n)                         \
    {                                                                           \
        STRICT_BODY                                                             \
        const V zero = {0}, minus_zero = -(V){0};                               \
        const F(ivec) abs_mask = ~(F(ivec))minus_zero;                          \
        T ls[K], lc[K];                                                         \
        idx i = 0;                                                              \
        REP(NV, CS_INIT)                                                        \
        for (; i + K <= n; i += K) { REP(NV, NM_STEP) }                         \
        REP(NV, CS_STORE)                                                       \
        for (idx j = 0; i + j < n; j++) {                                       \
            T e;                                                                \
            TWO_SUM(ls[j], x[i + j], ls[j], e);                                 \
            lc[j] += e;                                                         \
        }                                                                       \
        CS_FOLD(K)                                                              \
        return FINISH(ls[0], lc[0]);                                            \
    }

LANES(DEF_NEUMAIER_LANES)

/* ------------------------------------------------------------------------------------ */
/* 6. sum2: Sum2 of Ogita, Rump and Oishi: TwoSum of the running sum and the element, the
 *    errors summed separately. 7 additions per element, no branch; only s = s + x and
 *    c = c + e are on dependency chains. Result as if computed in twice the precision. */

STRICT_FN T F(sum2)(const T *x, idx n)
{
    STRICT_BODY
    T s = (T)-0.0, c = 0, e;
    for (idx i = 0; i < n; i++) {
        TWO_SUM(s, x[i], s, e);
        c += e;
    }
    return FINISH(s, c);
}

/* sum2_lanesK: Sum2 in K independent lanes, each with its own sum and compensation; the
 * n % K elements at the end go to the first lanes, and the lanes are combined with TwoSum. */

#define S2_STEP(j)                                                              \
    {                                                                           \
        const V a = s##j, b = LOAD(x + i + (j) * VL);                           \
        const V t = a + b;                                                      \
        const V z = t - a;                                                      \
        c##j += (a - (t - z)) + (b - z);                                        \
        s##j = t;                                                               \
    }

#define DEF_SUM2_LANES(K, NV)                                                   \
    /* the pair out = (sum, compensation) is a mergeable state for chunked data */ \
    STRICT_FN void F(sum2_pair##K)(const T *x, idx n, T *out)                   \
    {                                                                           \
        STRICT_BODY                                                             \
        const V zero = {0}, minus_zero = -(V){0};                               \
        T ls[K], lc[K];                                                         \
        idx i = 0;                                                              \
        REP(NV, CS_INIT)                                                        \
        for (; i + K <= n; i += K) { REP(NV, S2_STEP) }                         \
        REP(NV, CS_STORE)                                                       \
        for (idx j = 0; i + j < n; j++) {                                       \
            T e;                                                                \
            TWO_SUM(ls[j], x[i + j], ls[j], e);                                 \
            lc[j] += e;                                                         \
        }                                                                       \
        CS_FOLD(K)                                                              \
        out[0] = ls[0];                                                         \
        out[1] = lc[0];                                                         \
    }                                                                           \
    STRICT_FN T F(sum2_lanes##K)(const T *x, idx n)                             \
    {                                                                           \
        STRICT_BODY                                                             \
        T sc[2];                                                                \
        F(sum2_pair##K)(x, n, sc);                                              \
        return FINISH(sc[0], sc[1]);                                            \
    }

LANES(DEF_SUM2_LANES)

/* ------------------------------------------------------------------------------------ */
/* 8. fabsumB_kK: FABsum of Blanchard, Higham and Mary: plain sums in K lanes over blocks of B
 *    elements, the block sums combined with Sum2 (or Neumaier).
 *    1 addition per element plus the fold of the lanes and 7 operations per block. */

#define COMBINE_SUM2(s, v, c)                                                   \
    do {                                                                        \
        T cs_e;                                                                 \
        TWO_SUM(s, v, s, cs_e);                                                 \
        (c) += cs_e;                                                            \
    } while (0)

#define COMBINE_NEUMAIER(s, v, c)                                               \
    do {                                                                        \
        const T cn_v = (v);                                                     \
        const T cn_t = (s) + cn_v;                                              \
        if (ABS(s) >= ABS(cn_v))                                                \
            (c) += ((s) - cn_t) + cn_v;                                         \
        else                                                                    \
            (c) += (cn_v - cn_t) + (s);                                         \
        (s) = cn_t;                                                             \
    } while (0)

#define DEF_FABSUM(NAME, B, K, COMBINE)                                         \
    STRICT_FN T F(NAME)(const T *x, idx n)                                      \
    {                                                                           \
        STRICT_BODY                                                             \
        T s = (T)-0.0, c = 0;                                                   \
        idx i = 0;                                                              \
        for (; i + B <= n; i += B) COMBINE(s, F(plain##K)(x + i, B), c);        \
        if (i < n) COMBINE(s, F(plain##K)(x + i, n - i), c);                    \
        return FINISH(s, c);                                                    \
    }

DEF_FABSUM(fabsum64_k8, 64, 8, COMBINE_SUM2)
DEF_FABSUM(fabsum128_k8, 128, 8, COMBINE_SUM2)
DEF_FABSUM(fabsum256_k8, 256, 8, COMBINE_SUM2)
DEF_FABSUM(fabsum1024_k8, 1024, 8, COMBINE_SUM2)
DEF_FABSUM(fabsum128_k16, 128, 16, COMBINE_SUM2)
DEF_FABSUM(fabsum128_k32, 128, 32, COMBINE_SUM2)
DEF_FABSUM(fabsum256_k32, 256, 32, COMBINE_SUM2)
DEF_FABSUM(fabsum1024_k32, 1024, 32, COMBINE_SUM2)
DEF_FABSUM(fabsum128_k16_neumaier, 128, 16, COMBINE_NEUMAIER)

/* ------------------------------------------------------------------------------------ */
/* 9. dd: double-double accumulator: Sum2 plus a renormalisation of (hi, lo) after every
 *    element. 10 additions per element, and all of them are on the dependency chain. */

STRICT_FN T F(dd)(const T *x, idx n)
{
    STRICT_BODY
    T hi = (T)-0.0, lo = 0;
    for (idx i = 0; i < n; i++) {
        T t, e;
        TWO_SUM(hi, x[i], t, e);
        lo += e;
        hi = t + lo; /* FastTwoSum(t, lo) */
        lo -= hi - t;
    }
    return FINISH(hi, lo);
}

#undef V
#undef VL
#undef LOAD
#undef STORE
#undef SELECT
#undef NV_INIT
#undef NV_STEP
#undef NV_STORE
#undef DEF_NAIVE_LANES
#undef CS_INIT
#undef CS_STORE
#undef CS_FOLD
#undef KH_STEP
#undef DEF_KAHAN_LANES
#undef NM_STEP
#undef DEF_NEUMAIER_LANES
#undef S2_STEP
#undef DEF_SUM2_LANES
#undef COMBINE_SUM2
#undef COMBINE_NEUMAIER
#undef DEF_FABSUM

#endif /* SUMS_TEMPLATE_PASS */
