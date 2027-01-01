# The training loop on the `JLArray` stand-in device under `allowscalar(false)`, against the host: a tree
# with every leaf kind, and its saved state.

using GeometricOptimizers
using GeometricOptimizers: Lift, export_state, import_state!!, step!!
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using LinearAlgebra: norm
using Random: Xoshiro
using Test

include("../helpers/eltypes.jl")
include("../helpers/jlarray_cholesky.jl")
include("../helpers/training_fixtures.jl")

allowscalar(false)

arrays(s::NamedTuple) = mapreduce(arrays, vcat, values(s); init = Any[])
arrays(s::AbstractArray) = Any[s]
arrays(_) = Any[]

# `JLArray` has no `lu`, which the Cayley retraction takes, so the Stiefel leaf retracts by `Geodesic`.
const LIFT = Lift(; retraction = Geodesic())

@testset "$name on JLArray, $T" for T in REAL_ELTYPES,
    (name, method) in (
        "ScalarMomentAdam and Adam" => CompositeMethod(
        ScalarMomentAdam(; representation = LIFT), Adam()),
        "Adam and MomentumMethod" => CompositeMethod(
        Adam(; representation = LIFT), MomentumMethod()),
        "AdamWithEuclideanDecay" => AdamWithEuclideanDecay(; representation = LIFT))

    build(place; seed = 11) = TrainingOptimizer(MIXED, mixed_tree(T; seed, place), method,
        mixed_batch(T, 1; place); step_size = LinearDecay(; η = 1e-2, n = 10), rng = Xoshiro(3))
    host, device = build(identity), build(JLArray)
    compare() = begin
        h, d = host_leaves(host.solver.state.x), host_leaves(device.solver.state.x)
        for k in keys(h)
            @test norm(d[k] - h[k]) ≤ 64 * eps(T) * norm(h[k])
        end
    end
    for k in 1:5
        step!!(host, mixed_batch(T, k))
        step!!(device, mixed_batch(T, k; place = JLArray))
        compare()
    end
    @test all(x -> coordinates(x) isa JLArray{T}, mixed_leaves(device.solver.state.x))

    s = export_state(device)
    saved = arrays(s)
    @test length(saved) ≥ 15 && all(a -> a isa Array{T}, saved)
    restored = import_state!!(build(JLArray; seed = 12), s)
    @test all(x -> coordinates(x) isa JLArray{T}, mixed_leaves(restored.solver.state.x))
    batch = mixed_batch(T, 6; place = JLArray)
    step!!(restored, batch)
    step!!(device, batch)
    step!!(host, mixed_batch(T, 6))
    compare()
    @test host_leaves(restored.solver.state.x) == host_leaves(device.solver.state.x)
end

@testset "$(nameof(typeof(rule))) on JLArray, $T" for T in REAL_ELTYPES,
    rule in (StochasticPolyak(; α_max = 1e-1), StochasticArmijo(; α_max = 1))

    method = CompositeMethod(ScalarMomentAdam(; representation = LIFT), Adam())
    build(place; seed = 11) = TrainingOptimizer(MIXED, mixed_tree(T; seed, place), method,
        mixed_batch(T, 1; place); step_size = rule, rng = Xoshiro(3))
    host, device = build(identity), build(JLArray)
    compare() = begin
        h, d = host_leaves(host.solver.state.x), host_leaves(device.solver.state.x)
        for k in keys(h)
            @test norm(d[k] - h[k]) ≤ 256 * eps(T) * norm(h[k])
        end
    end
    for k in 1:5
        s_h = step!!(host, mixed_batch(T, k))
        s_d = step!!(device, mixed_batch(T, k; place = JLArray))
        @test s_d.code === s_h.code === GeometricOptimizers.MAXITERS
        @test s_d.stepnorm > 0
        @test (s_d.f_calls, s_d.linesearch_failures) ==
              (s_h.f_calls, s_h.linesearch_failures)
        compare()
    end
    @test all(x -> coordinates(x) isa JLArray{T}, mixed_leaves(device.solver.state.x))

    s = export_state(device)
    @test all(a -> a isa Array{T}, arrays(s))
    restored = import_state!!(build(JLArray; seed = 12), s)
    batch = mixed_batch(T, 6; place = JLArray)
    @test step!!(restored, batch) === step!!(device, batch)
    @test host_leaves(restored.solver.state.x) == host_leaves(device.solver.state.x)
end

@testset "a device takes up a saved state of views, $T" for T in REAL_ELTYPES
    quad = OptimizationProblem((x, p) -> sum(abs2, x .- p) / 2;
        gradient = (g, x, p) -> (g .= x .- p; nothing))
    opt = TrainingOptimizer(quad, JLArray(zeros(T, 2)), GradientMethod(), one(T))
    s = export_state(opt)
    import_state!!(opt, merge(s, (; x = view(T[5, 6, 7], 3:-2:1))))
    @test Array(opt.solver.state.x) == T[7, 5]
end

@testset "a tree on two backends names the leaf, $T" for T in REAL_ELTYPES
    x = NetworkParameters((a = zeros(T, 2), S = SymmetricMatrix(JLArray(zeros(T, 1)), 1)))
    prob = OptimizationProblem(
        (x, p) -> zero(T); gradient = (g, x, p) -> (g.a .= 0; g.S .= 0; nothing))
    @test_throws r"^ArgumentError: leaf `S`: mixed backends" TrainingOptimizer(
        prob, x, GradientMethod())
end
