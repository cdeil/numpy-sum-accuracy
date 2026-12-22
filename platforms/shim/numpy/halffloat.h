/*
 * Stand-in for NumPy's header of the same name, so that
 * `precise_sum_kernels.hpp` compiles without Python and without a configured
 * NumPy.  It only provides the three names that the kernels use.
 */
#ifndef PLATFORMS_SHIM_NUMPY_HALFFLOAT_H_
#define PLATFORMS_SHIM_NUMPY_HALFFLOAT_H_

#include <cstddef>
#include <cstdint>
#include <cstring>

typedef std::ptrdiff_t npy_intp;
typedef std::uint16_t npy_half;

static inline double
npy_half_to_double(npy_half h)
{
    const std::uint64_t sign = (std::uint64_t)(h >> 15) << 63;
    const std::uint64_t exponent = (h >> 10) & 31, mantissa = h & 1023;
    double value;
    if (exponent == 0) {
        value = (double)mantissa * 0x1p-24;
        return sign ? -value : value;
    }
    const std::uint64_t e = exponent == 31 ? 2047 : exponent + 1023 - 15;
    const std::uint64_t bits = sign | e << 52 | mantissa << 42;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

#endif
