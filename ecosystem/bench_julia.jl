# Julia: sum, KahanSummation.sum_kbn and Xsum.xsum.
# Called as: bench_julia.jl <data folder> <seconds per measurement>
using KahanSummation, Printf, Statistics, Xsum

const DATA = ["nll", "mixed", "illcond"]
const PROBES = [ # see common.py
    [2.0^53, 1.0, 1.0],
    [1.0, 1e100, 1.0, -1e100],
    [1e100, 1e50, 1.0, -1e50, -1e100],
]
const FUNCTIONS = [
    ("sum", "pairwise, blocks of 1024", "plain", true, sum),
    ("KahanSummation.sum_kbn", "Neumaier", "neumaier", false, sum_kbn),
    ("Xsum.xsum", "Neal superaccumulator", "exact", false, xsum),
]

const SINK = Ref(0.0) # keeps the results, or the compiler removes the timed calls

bits(value) = string(reinterpret(UInt64, value), base = 16, pad = 16)

function measure(f, x, seconds)
    f(x) # warm-up and compilation
    result = f(x)
    times = Float64[]
    stop = time() + seconds
    while length(times) < 3 || time() < stop
        start = time_ns()
        SINK[] = f(x)
        push!(times, (time_ns() - start) / 1e6)
    end
    return minimum(times), median(times), length(times), result
end

function main(folder, seconds)
    head = "\"ecosystem\": \"Julia\", \"version\": \"$VERSION\""
    for data in DATA
        x = collect(reinterpret(Float64, read(joinpath(folder, "$data.f64"))))
        for (name, algorithm, kind, plain, f) in FUNCTIONS
            ms, middle, repeats, result = measure(f, x, seconds)
            @printf("{%s, \"function\": \"%s\", \"algorithm\": \"%s\", \"kind\": \"%s\", \"plain\": %s, ",
                head, name, algorithm, kind, plain)
            @printf("\"data\": \"%s\", \"n\": %d, \"ms\": %.6f, \"ms_median\": %.6f, \"repeats\": %d, ",
                data, length(x), ms, middle, repeats)
            @printf("\"ns_per_element\": %.6f, \"result_bits\": \"%s\"}\n", 1e6 * ms / length(x), bits(result))
        end
    end
    for (name, _, kind, _, f) in FUNCTIONS
        probe = join(["\"$(bits(f(p)))\"" for p in PROBES], ", ")
        println("{$head, \"function\": \"$name\", \"kind\": \"$kind\", \"probe_bits\": [$probe]}")
    end
end

main(ARGS[1], parse(Float64, ARGS[2]))
