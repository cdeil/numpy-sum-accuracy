# Test cases for accurate sums

This folder collects published test cases for floating-point sums. They run
against any sum function that takes a NumPy array.

```sh
uv run --no-project --with numpy python cases/run_cases.py
uv run --no-project --with numpy --with pytest pytest cases
```

The first command takes a few seconds. It prints tables and writes
`results/cases.json`. It runs `np.sum`, `np.sum` over axis 0 of an `(n, 2)`
array, the builtin `sum` and `math.fsum`. It also runs `np.precise_sum` if
NumPy has it. Add another function with `--function module:name`.

- `vectors.json`: 270 explicit cases.
- `generated.py`: 313 generated cases with fixed seeds, and the exact arithmetic.
- `run_cases.py`: runs all cases.
- `test_cases.py`: checks the cases themselves.

## Sources

A case that is in several sources is stored once. `also_in` names the others.

| source | cases | where | licence |
|---|---|---|---|
| `cpython` | 22 | `testFsum`, `test_sum`, `test_sum_accuracy` | PSF-2.0 |
| `test262` | 36 | `Math/sumPrecise`, the JavaScript conformance suite | BSD-3-Clause |
| `proposal-math-sum` | 28 | tests of the JavaScript polyfill | BSD-3-Clause |
| `webkit` | 45 | `PreciseSum.cpp`, `math-sum-precise.js` | BSD-2-Clause, BSD-3-Clause |
| `v8` | 12 | `math-sum-precise/basic.js` | BSD-3-Clause |
| `xsum` | 184 | `xsum-check.c` of Radford Neal | MIT |
| `duckdb` | 13 | `test_kahan_*.test` | MIT |
| `sqlite` | 3 | `func.test` | public domain |
| `KahanSummation.jl` | 7 | `runtests.jl` | MIT |
| `textbook` | 4 | Kahan, Peters, Fast2Sum, `2**24` in float32 | short examples |
| `numpy` | 5 | [numpy#8786](https://github.com/numpy/numpy/issues/8786) | numbers from an issue |

Each case has a permanent link to the line it comes from.

Generated cases:

- The random test of `testFsum`, with a fixed seed and numbers that are the same on all platforms.
- Short lists with random bits, as in the fuzz test of `proposal-math-sum`.
- The lists of xsum, repeated or mixed with large terms that cancel.
- Sums with condition numbers from 1e8 to 1e32. The method is Algorithm 6.1 of
  Ogita, Rump, Oishi, [Accurate Sum and Dot Product](https://doi.org/10.1137/030601818),
  2005. Each product is split into two terms without error. The code is our own.
- Series: harmonic, `0.1` one million times, `1/k**2` in float32.
- The test of DuckDB with one million rows.
- [numpy#8786](https://github.com/numpy/numpy/issues/8786#issuecomment-1951329202),
  [numpy#9596](https://github.com/numpy/numpy/issues/9596),
  [numpy#22956](https://github.com/numpy/numpy/issues/22956),
  [numpy#30543](https://github.com/numpy/numpy/issues/30543).

## Fields

- `input`: hexadecimal floats. `dtype` is their type.
- `expected`: the exact sum, rounded once to the nearest float.
- `expected_in_source`: the value that the source gives, if it gives one.
- `check_zero_sign`: the source asks for a sign of zero.
- `condition`: `sum(abs(x)) / abs(sum(x))`. The larger it is, the more digits a
  plain sum can lose. It is `"inf"` if the exact sum is zero.
- `kind`: the first of these rules that fits.
  1. *special values*: the input has inf or nan.
  2. *signed zero*: the input is empty or has only zeros.
  3. *overflow*: a partial sum overflows in some order of the terms.
  4. *subnormal*: a term or the result is subnormal.
  5. *many terms*: at least 1000 terms.
  6. *cancellation*: positive and negative terms.
  7. *one-signed*: all other cases.
- `doubled_precision`: can a compensated sum in doubled precision get the exact
  rounded result?
  - *guaranteed*: the error bound of Ogita, Rump, Oishi proves it.
  - *likely*: the reference sum gets it in 22 orders of the terms.
  - *no*: the reference sum misses it in at least one of these orders.
  - *not guaranteed*: large or float32 case, only the bound was tried.

A function passes if its result has the same value as `expected`. A wrong sign
of zero is counted separately.

## Where the sources differ

- **Sign of zero.** JavaScript asks for `-0.0` for an empty list and for a list
  of `-0.0`. CPython and NumPy give `0.0`. This is a convention, not an error.
- **Overflow.** JavaScript asks for the exact result even if a partial sum
  overflows. `math.fsum` raises `OverflowError` in these cases, and also if the
  result itself overflows. DuckDB asks for inf. Two DuckDB cases therefore have
  an `expected_in_source` that is not the exact sum.
- **inf - inf.** JavaScript asks for nan. `math.fsum` raises `ValueError`.
- **Builtin `sum`.** It is compensated since Python 3.12. Before, it was a plain
  loop.

## Notes

- 60 entries of `xsum-check.c` repeat another entry and are left out. For
  example, `1.0 + 1e-45` is `1.0` in float64. The negated lists are left out too.
- The seven weights in numpy#8786 are only printed with rounded digits.
  `np.sum` is exact for these digits. The case does not show the original error.
- The tests of pandas are for rolling windows, not for plain sums. A search for
  "kahan" in the tests of Polars found nothing.
- The tests of [AccurateArithmetic.jl](https://github.com/JuliaMath/AccurateArithmetic.jl)
  and of the Rust crate [accurate](https://github.com/bsteinb/accurate) use only
  random data.
- OpenJDK has GPL
  [tests for DoubleStream.sum](https://github.com/openjdk/jdk/blob/master/test/jdk/java/util/DoubleStreamSums/CompensatedSums.java).
  Nothing is copied from them.

## Licences

The code in this folder has the licence of this repository. The test values
have the licence of their source. The changes are: only the values were taken,
they were written as hexadecimal floats, and the expected values were computed
again.

<details>
<summary>CPython: PSF License Version 2</summary>

Copyright (c) 2001 Python Software Foundation; All Rights Reserved

```text
PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2
--------------------------------------------

1. This LICENSE AGREEMENT is between the Python Software Foundation
("PSF"), and the Individual or Organization ("Licensee") accessing and
otherwise using this software ("Python") in source or binary form and
its associated documentation.

2. Subject to the terms and conditions of this License Agreement, PSF hereby
grants Licensee a nonexclusive, royalty-free, world-wide license to reproduce,
analyze, test, perform and/or display publicly, prepare derivative works,
distribute, and otherwise use Python alone or in any derivative version,
provided, however, that PSF's License Agreement and PSF's notice of copyright,
i.e., "Copyright (c) 2001 Python Software Foundation; All Rights Reserved"
are retained in Python alone or in any derivative version prepared by Licensee.

3. In the event Licensee prepares a derivative work that is based on
or incorporates Python or any part thereof, and wants to make
the derivative work available to others as provided herein, then
Licensee hereby agrees to include in any such work a brief summary of
the changes made to Python.

4. PSF is making Python available to Licensee on an "AS IS"
basis.  PSF MAKES NO REPRESENTATIONS OR WARRANTIES, EXPRESS OR
IMPLIED.  BY WAY OF EXAMPLE, BUT NOT LIMITATION, PSF MAKES NO AND
DISCLAIMS ANY REPRESENTATION OR WARRANTY OF MERCHANTABILITY OR FITNESS
FOR ANY PARTICULAR PURPOSE OR THAT THE USE OF PYTHON WILL NOT
INFRINGE ANY THIRD PARTY RIGHTS.

5. PSF SHALL NOT BE LIABLE TO LICENSEE OR ANY OTHER USERS OF PYTHON
FOR ANY INCIDENTAL, SPECIAL, OR CONSEQUENTIAL DAMAGES OR LOSS AS
A RESULT OF MODIFYING, DISTRIBUTING, OR OTHERWISE USING PYTHON,
OR ANY DERIVATIVE THEREOF, EVEN IF ADVISED OF THE POSSIBILITY THEREOF.

6. This License Agreement will automatically terminate upon a material
breach of its terms and conditions.

7. Nothing in this License Agreement shall be deemed to create any
relationship of agency, partnership, or joint venture between PSF and
Licensee.  This License Agreement does not grant permission to use PSF
trademarks or trade name in a trademark sense to endorse or promote
products or services of Licensee, or any third party.

8. By copying, installing or otherwise using Python, Licensee
agrees to be bound by the terms and conditions of this License
Agreement.
```

</details>

<details>
<summary>test262, and math-sum-precise.js in WebKit: BSD-3-Clause</summary>

The files are Copyright (C) 2024 Kevin Gibbons. All rights reserved.

```text
Test262: ECMAScript Test Suite ("Software") is protected by copyright and is being
made available under the  "BSD License", included below. This Software may be subject to third party rights (rights
from parties other than Ecma International), including patent rights, and no licenses under such third party rights
are granted under this license even if the third party concerned is a member of Ecma International.  SEE THE ECMA
CODE OF CONDUCT IN PATENT MATTERS AVAILABLE AT https://www.ecma-international.org/ipr FOR
INFORMATION REGARDING THE LICENSING OF PATENT CLAIMS THAT ARE REQUIRED TO IMPLEMENT ECMA INTERNATIONAL STANDARDS*.

Copyright (C) 2012 Ecma International
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:
1.   Redistributions of source code must retain the above copyright notice, this list of conditions and the following
     disclaimer.
2.   Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
     following disclaimer in the documentation and/or other materials provided with the distribution.
3.   Neither the name of the authors nor Ecma International may be used to endorse or promote products derived from
     this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE ECMA INTERNATIONAL "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT
SHALL ECMA INTERNATIONAL BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
DAMAGE.

* Ecma International Standards hereafter means Ecma International Standards as well as Ecma Technical Reports
```

</details>

<details>
<summary>proposal-math-sum: BSD-3-Clause</summary>

```text
BSD 3-Clause License

Copyright (c) 2024 Kevin Gibbons

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS” AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

</details>

<details>
<summary>V8: BSD-3-Clause</summary>

The test file is Copyright 2026 the V8 project authors. All rights reserved.

```text
Copyright 2014, the V8 project authors. All rights reserved.
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above
      copyright notice, this list of conditions and the following
      disclaimer in the documentation and/or other materials provided
      with the distribution.
    * Neither the name of Google Inc. nor the names of its
      contributors may be used to endorse or promote products derived
      from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

</details>

<details>
<summary>WebKit, PreciseSum.cpp: BSD-2-Clause</summary>

Copyright (C) 2025 Keita Nonaka.

```text
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:
1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY APPLE INC. AND ITS CONTRIBUTORS ``AS IS''
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL APPLE INC. OR ITS CONTRIBUTORS
BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
THE POSSIBILITY OF SUCH DAMAGE.
```

</details>

<details>
<summary>xsum, DuckDB, KahanSummation.jl: MIT</summary>

- xsum: Copyright 2015, 2018, 2021, 2024 Radford M. Neal
- DuckDB: Copyright 2018-2026 Stichting DuckDB Foundation
- KahanSummation.jl: Copyright (c) 2012 Jeff Bezanson, Jeffrey Sarnoff, and other contributors

```text
Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

</details>
