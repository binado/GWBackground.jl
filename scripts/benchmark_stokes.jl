# julia -t 4 --project=GWBackground scripts/benchmark_stokes.jl
using GWBackground
using LinearAlgebra
include("../GWBackground/test/stokes_reference.jl")

combined(s) = @. s.II + s.linear / 71 + (69 / 71) * s.VV

function measure(f)
    f()
    runs = [@timed f() for _ in 1:3]
    return sort!(runs; by = r -> r.time)[2]
end

function benchmark(names, frequencies, order)
    net = Network(names)
    b = measure(() -> stokes_overlap_reduction_functions(net, frequencies))
    g = measure(() -> gl_stokes(net, frequencies, order))
    ref = combined(g.value)
    err = norm(combined(b.value) - ref) / norm(ref)
    println(names, " through ", last(frequencies), " Hz, relative error ", err)
    for (method, r) in (("Bessel", b), ("GL$order", g))
        println(method, " ", 1000r.time, " ms, ", r.bytes / 2^20, " MiB")
    end
end

BLAS.set_num_threads(Threads.nthreads())
for names in (
        [:E1, :E2, :E3],
        [:S1, :R1],
        [:S2, :R2],
        [:S2, :R2, :C1],
        [:E1, :E2, :E3, :C1],
        [:S1, :R1, :C1],
    )
    benchmark(names, 2.0:200.0, 80)
    benchmark(names, 2.0:256.0, 96)
end
benchmark(
    [:E1, :E2, :E3, :C1],
    [
        2.0,
        50.0,
        128.0,
        200.0,
        256.0,
        260.5,
        516.5,
        772.5,
        1028.5,
        1284.5,
        1540.5,
        1796.5,
        2044.5,
    ],
    576,
)
