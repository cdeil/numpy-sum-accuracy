# Accurate sums in other languages

| Language | Plain sum | Accurate sum | How it is offered |
|---|---|---|---|
| Python | [Neumaier since 3.12](https://github.com/python/cpython/issues/100425) | `math.fsum`, correctly rounded, since 2.6 | default changed, and a function |
| JavaScript | – | [`Math.sumPrecise`](https://github.com/tc39/proposal-math-sum), correctly rounded, in ES2026 | new function |
| Java | – | Kahan in `DoubleStream.sum` since 2013 | default of the new API |
| Julia | pairwise for arrays | `sum_kbn` in [KahanSummation.jl](https://github.com/JuliaMath/KahanSummation.jl), before 0.7 in the base library | function |
| D | pairwise or Kahan, depends on the type | the same | default |
| Octave | plain loop | `sum(x, "extra")` | option |
| Mathematica | plain | `Total[x, Method -> "CompensatedSummation"]` | option |
| Racket | plain | `flsum`, the algorithm of `math.fsum` | function |
| Fortran (Flang) | plain since [December 2026](https://github.com/llvm/llvm-project/pull/244546), before Kahan | `-fcompensated-sum` | compiler flag |
| Rust, Go, Zig, C++, Kotlin, .NET | plain | nothing public in the standard library | – |

**A new function is the most common solution.** It keeps the plain sum fast, and the name tells what the user gets.

**JavaScript is the most recent example.** The committee discussed a cheap compensated sum and an exact one, and chose the
exact one: the specification then fixes every bit of the result, so all browsers agree. V8, Firefox and WebKit use the
algorithm [xsum](https://gitlab.com/radfordneal/xsum) by Radford Neal.

**Python has both.** The built-in `sum` uses the same algorithm class as our prototype. It is not always correctly
rounded, and `math.fsum` stayed for users who need that.
