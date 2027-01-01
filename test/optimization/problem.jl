# `OptimizationProblem`, its options and its status: the forms of a gradient, of a Hessian and of its
# product with a vector, the kernel types, and the starts that need a gradient.

using ADTypes: AutoForwardDiff, AutoZygote
using GeometricOptimizers
using GeometricOptimizers: Ambient, GeometricSolvers, Lift, OptimizationOptions,
                           OptimizationStatus, SUCCESS, step!!
using JLArrays: JLArray
using LinearAlgebra: norm, tr
using NeuralNetworkParameters: NetworkParameters
using Random: Xoshiro
using Test
using Zygote: Zygote

include("../helpers/eltypes.jl")

rosenbrock(x, p) = 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2
# The return value of a `gradient` is not read, so this one returns something else.
function rosenbrock_gradient!(g, x, p)
    g[1] = -400 * x[1] * (x[2] - x[1]^2) - 2 * (1 - x[1])
    g[2] = 200 * (x[2] - x[1]^2)
    "not read"
end
function rosenbrock_combined!(g, x, p)
    rosenbrock_gradient!(g, x, p)
    rosenbrock(x, p)
end

# The iterates of `n` steps from the start of Rosenbrock's function.
function iterates(prob, T, n = 30)
    solver = init(prob, T[-1.2, 1], GradientMethod())
    map(1:n) do _
        status = step!!(solver)
        @test status isa OptimizationStatus{T}
        copy(solver.state.x)
    end
end

@testset "The forms of a problem, $T" for T in REAL_ELTYPES
    reference = iterates(OptimizationProblem(rosenbrock; gradient = rosenbrock_gradient!), T)
    @test reference isa Vector{Vector{T}}
    @test allunique(reference)
    for kw in ((; value_and_gradient = rosenbrock_combined!),
        (; gradient = rosenbrock_gradient!, value_and_gradient = rosenbrock_combined!))
        @test iterates(OptimizationProblem(rosenbrock; kw...), T) == reference
    end
    @testset "automatic, $kw" for kw in ((;), (; gradient = AutoForwardDiff()),
        (; gradient = AutoZygote()))
        automatic = iterates(OptimizationProblem(rosenbrock; kw...), T)
        @test eltype(eltype(automatic)) === T
        for (x, y) in zip(automatic[1:5], reference)
            @test norm(x - y) ≤ sqrt(eps(T)) * norm(y)
        end
        x, status = solve(OptimizationProblem(rosenbrock; kw...), T[-1.2, 1],
            GradientMethod(); max_iterations = 30)
        @test x isa Vector{T} && x == automatic[30]
        # one call of the automatic gradient counts once, and its calls of `f` count nowhere
        @test status.g_calls ≤ status.f_calls
    end
end

# A problem without a gradient would hold no source of one, so the keywords are the only form.
@testset "The one constructor" begin
    refusal = r"^MethodError: no method matching (GeometricOptimizers\.)?OptimizationProblem\("
    @test_throws refusal OptimizationProblem(rosenbrock, nothing, nothing)
    @test OptimizationProblem(rosenbrock).gradient === AutoForwardDiff()
end

@testset "The form of a Hessian" begin
    hessian!(H, x, p) = error("a method that needs no Hessian evaluates it")
    given = OptimizationProblem(rosenbrock; gradient = rosenbrock_gradient!,
        hessian = hessian!)
    @test given.hessian === hessian!
    @test OptimizationProblem(rosenbrock).hessian === nothing
    @test OptimizationProblem(rosenbrock; hessian = nothing).hessian === nothing
    # a `hessian` is no source of the gradient
    @test OptimizationProblem(rosenbrock; hessian = hessian!).gradient === AutoForwardDiff()
    for backend in (AutoForwardDiff(), AutoZygote())
        @test_throws r"^ArgumentError: `hessian` is a function `hessian\(H, x, p\)` or `nothing`" OptimizationProblem(
            rosenbrock; hessian = backend)
    end
    # a method that needs no Hessian ignores it
    reference = OptimizationProblem(rosenbrock; gradient = rosenbrock_gradient!)
    for T in REAL_ELTYPES
        x = iterates(given, T)
        @test x isa Vector{Vector{T}} && x == iterates(reference, T)
    end
end

@testset "The form of a Hessian-vector product" begin
    hvp!(Hv, x, v, p) = error("a method that needs no product evaluates it")
    given = OptimizationProblem(rosenbrock; gradient = rosenbrock_gradient!, hvp = hvp!)
    @test given.hvp === hvp!
    @test OptimizationProblem(rosenbrock).hvp === nothing
    @test OptimizationProblem(rosenbrock; hvp = nothing).hvp === nothing
    # an `hvp` is no source of the gradient, and no `hessian`
    automatic = OptimizationProblem(rosenbrock; hvp = hvp!)
    @test automatic.gradient === AutoForwardDiff()
    @test automatic.hessian === nothing
    for backend in (AutoForwardDiff(), AutoZygote())
        @test_throws r"^ArgumentError: `hvp` is a callable `hvp\(Hv, x, v, p\)` or `nothing`" OptimizationProblem(
            rosenbrock; hvp = backend)
    end
    # the methods that need no product ignore it, and count none
    reference = OptimizationProblem(rosenbrock; gradient = rosenbrock_gradient!)
    for T in REAL_ELTYPES
        x = iterates(given, T)
        @test x isa Vector{Vector{T}} && x == iterates(reference, T)
        for method in (GradientMethod(), MomentumMethod(), Adam(), ScalarMomentAdam(), BFGS(),
            DFP(), LBFGS(), Newton())
            x, status = solve(given, T[-1.2, 1], method; max_iterations = 20)
            y, expected = solve(reference, T[-1.2, 1], method; max_iterations = 20)
            @test x isa Vector{T} && x == y && x != T[-1.2, 1]
            @test status === expected && status.hvp_calls == 0
        end
    end
end

@testset "The value is converted to the element type of the iterate, $T" for T in REAL_ELTYPES
    wide(x, p) = rosenbrock(Float64.(x), p)
    @test wide(T[1, 2], nothing) isa Float64
    @testset "$form" for (form, narrow, given) in (
        ("separate",
        OptimizationProblem((x, p) -> T(wide(x, p)); gradient = rosenbrock_gradient!),
        OptimizationProblem(wide; gradient = rosenbrock_gradient!)),
        ("combined",
        OptimizationProblem(wide;
            value_and_gradient = (g, x, p) -> (
                rosenbrock_gradient!(
                    g, x, p); T(wide(x, p)))),
        OptimizationProblem(wide;
            value_and_gradient = (g, x, p) -> (rosenbrock_gradient!(
                    g, x, p); wide(x, p)))))
        @test iterates(given, T) == iterates(narrow, T)
        solver = init(given, T[-1.2, 1], GradientMethod())
        step!!(solver)
        line = GeometricOptimizers.ObjectiveLine(solver.state, given, nothing)
        GeometricOptimizers.clear_trials!!(solver.state)
        @test @inferred(GeometricSolvers.φ(line, T(0.25))) isa T
    end
    combined = OptimizationProblem(wide;
        value_and_gradient = (g, x, p) -> (rosenbrock_gradient!(g, x, p); wide(x, p)))
    @test GeometricOptimizers.value_and_gradient!!(zeros(T, 2), combined, T[1, 2], nothing) ===
          T(100)
    # an integer value
    _, status = solve(
        OptimizationProblem((x, p) -> 3; gradient = (g, x, p) -> fill!(g, 0)),
        T[1, 2], GradientMethod())
    @test status.f === T(3) && status.code === SUCCESS
end

@testset "Kernel types" begin
    @test isbits(OptimizationProblem(rosenbrock))
    @test isbits(OptimizationProblem(rosenbrock; gradient = rosenbrock_gradient!))
    @test isbits(OptimizationProblem(rosenbrock; value_and_gradient = rosenbrock_combined!))
    @test isbits(OptimizationProblem(rosenbrock; hessian = (H, x, p) -> fill!(H, 0)))
    @test isbits(OptimizationProblem(rosenbrock; hvp = (Hv, x, v, p) -> fill!(Hv, 0)))
    @test isbits(Lift())
    @test isbits(Lift(; retraction = Geodesic()))
    @test isbits(Ambient())
    @test isbits(GradientMethod())
    @test isbits(GradientMethod(; representation = Lift()))
    @test isbits(GradientMethod(; representation = Ambient()))
    for search in (GeometricSolvers.Static(0.1), GeometricSolvers.Backtracking(),
        GeometricSolvers.Backtracking(; expand = true), GeometricSolvers.Bisection(),
        GeometricSolvers.StrongWolfe(), GeometricSolvers.StrongWolfe(; approximate = true))
        @test isbits(GradientMethod(; linesearch = search))
        @test isbits(GradientMethod(; linesearch = search, representation = Ambient()))
    end
    @test :reorthonormalize_every in fieldnames(OptimizationOptions)
    @test :drift in fieldnames(OptimizationStatus)
    for T in REAL_ELTYPES
        @test isbits(OptimizationOptions(T))
        _, status = solve(OptimizationProblem(rosenbrock), T[-1.2, 1], GradientMethod();
            max_iterations = 1)
        @test isbits(status)
        @test status.drift === zero(T)
    end
end

@testset "The options, $T" for T in REAL_ELTYPES
    options = OptimizationOptions(T)
    @test options isa OptimizationOptions{T}
    @test (options.g_abstol, options.g_reltol) === (zero(T), sqrt(eps(T)))
    @test (options.max_iterations, options.max_stalls, options.reorthonormalize_every) ==
          (1000, 10, 0)
    options = OptimizationOptions(
        T; g_abstol = 0.5, g_reltol = 0.25, max_iterations = 3, max_stalls = 2,
        reorthonormalize_every = 5)
    @test (options.g_abstol, options.g_reltol) === (T(0.5), T(0.25))
    @test (options.max_iterations, options.max_stalls, options.reorthonormalize_every) ==
          (3, 2, 5)
    @test OptimizationOptions() isa OptimizationOptions{Float64}
    @test_throws r"^ArgumentError: the element type of `OptimizationOptions` is a concrete `AbstractFloat`" OptimizationOptions(
        AbstractFloat; g_abstol = 0.0, g_reltol = 0.0)
    @test_throws r"^ArgumentError: the element type of `OptimizationOptions` is a concrete `AbstractFloat`" OptimizationOptions(
        Union{Float32, Float64}; g_abstol = 0.0, g_reltol = 0.0)
    # `reorthonormalize_every` refuses negative integers and `Bool`
    for bad in (-1, -10, true, false)
        @test_throws r"^ArgumentError: `reorthonormalize_every` is a non-negative integer" OptimizationOptions(
            T; reorthonormalize_every = bad)
    end
end

# A host array without a method of `KernelAbstractions.get_backend`.
struct HostVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(x::HostVector) = size(x.data)
Base.getindex(x::HostVector, i::Int) = x.data[i]
Base.setindex!(x::HostVector, a, i::Int) = setindex!(x.data, a, i)
Base.similar(x::HostVector) = HostVector(similar(x.data))

@testset "The refused starts, $T" for T in REAL_ELTYPES
    square(x, p) = sum(abs2, x)
    square!(g, x, p) = (g .= 2 .* x; nothing)
    square_combined!(g, x, p) = (g .= 2 .* x; sum(abs2, x))
    device = JLArray(T[1, 2])
    tree = NetworkParameters((a = T[1, 2],))
    for prob in (OptimizationProblem(square), OptimizationProblem(square; gradient = AutoForwardDiff())),
        x₀ in (device, tree), entry in (init, solve)

        @test_throws r"^ArgumentError: .*keyword `gradient`"s entry(prob, x₀, GradientMethod())
    end
    # Other `ADTypes` backends (such as `AutoZygote()`) are also refused on `NetworkParameters`
    for entry in (init, solve)
        @test_throws r"^ArgumentError: .*keyword `gradient`"s entry(
            OptimizationProblem(square; gradient = AutoZygote()), tree, GradientMethod())
    end
    for kw in ((; gradient = square!), (; value_and_gradient = square_combined!))
        x, status = solve(OptimizationProblem(square; kw...), device, GradientMethod())
        @test x isa JLArray{T, 1} && status.code === SUCCESS
    end
    # a host start with no gradient is not refused, nor one whose type declares no backend
    for x₀ in (T[1, 2], range(T(1), T(2); length = 2), HostVector(T[1, 2]))
        x, status = solve(OptimizationProblem(square), x₀, GradientMethod())
        @test eltype(x) === T && status.code === SUCCESS
    end

    # `AutoForwardDiff()` and `AutoZygote()` work on CPU `StiefelManifold` and `GrassmannManifold`;
    # `AutoForwardDiff()` is refused on GPU manifolds
    rng = Xoshiro(91)
    M = T.(randn(rng, 5, 5))
    M = (M + M') / 2
    rayleigh(Y, p) = -tr(Y.A' * p * Y.A)
    rayleigh!(g, Y, p) = (g .= -2 .* (p * Y.A); nothing)
    for MT in (StiefelManifold, GrassmannManifold)
        Y₀ = rand(rng, MT{T}, 5, 2)
        prob_ad = OptimizationProblem(rayleigh)
        prob_zyg = OptimizationProblem(rayleigh; gradient = AutoZygote())
        prob_an = OptimizationProblem(rayleigh; gradient = rayleigh!)
        for rep in (Lift(), Ambient())
            s_ad = init(prob_ad, Y₀, GradientMethod(; representation = rep), M;
                rng = Xoshiro(7))
            s_zyg = init(prob_zyg, Y₀, GradientMethod(; representation = rep), M;
                rng = Xoshiro(7))
            s_an = init(prob_an, Y₀, GradientMethod(; representation = rep), M;
                rng = Xoshiro(7))
            for _ in 1:5
                step!!(s_ad)
                step!!(s_zyg)
                step!!(s_an)
                @test norm(s_ad.state.x.A - s_an.state.x.A) ≤ 100 * eps(T)
                @test norm(s_zyg.state.x.A - s_an.state.x.A) ≤ 100 * eps(T)
            end
        end
        # GPU manifold with AutoForwardDiff() is refused naming `gradient`
        Y_dev = MT(JLArray(copy(Y₀.A)))
        for entry in (init, solve)
            @test_throws r"^ArgumentError: .*keyword `gradient`"s entry(
                prob_ad, Y_dev, GradientMethod(), M)
        end
        # N < n manifold is refused at start validation (standalone and inside NetworkParameters)
        Y_wide = MT(zeros(T, 2, 4))
        for bad_start in (Y_wide, NetworkParameters((Y = Y_wide,)))
            @test_throws r"^ArgumentError: a `.*` (start|tree leaf) requires rows ≥ columns" GeometricOptimizers.check_start(
                prob_an, bad_start)
            @test_throws r"^ArgumentError: a `.*` (start|tree leaf) requires rows ≥ columns" init(
                prob_an, bad_start, GradientMethod(), M)
        end
    end
end
