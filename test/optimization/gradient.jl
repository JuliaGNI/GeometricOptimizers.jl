# `GradientMethod` with a line search of GeometricSolvers, its refusal by the solves that take their own
# line search, and the two seams that a method of another kind overrides.

using GeometricOptimizers
using GeometricOptimizers: Ambient, GeometricSolvers, Lift, LINESEARCH_FAILED,
                           OptimizerMethod, SUCCESS, step!!
using LinearAlgebra: norm
using SimpleSolvers: SimpleSolvers
using Test

include("../helpers/eltypes.jl")

quadratic(x, p) = (x[1]^2 + 10 * x[2]^2) / 2
quadratic_gradient!(g, x, p) = (g[1] = x[1]; g[2] = 10 * x[2]; nothing)
const QUADRATIC = OptimizationProblem(quadratic; gradient = quadratic_gradient!)

real_type(::GeometricSolvers.LineSearch{R}) where {R} = R

@testset "The searches, $T" for T in REAL_ELTYPES
    @testset "$name" for (name, search) in (
        "Static" => GeometricSolvers.Static(0.1),
        "Backtracking" => GeometricSolvers.Backtracking(),
        "Bisection" => GeometricSolvers.Bisection(),
        "StrongWolfe" => GeometricSolvers.StrongWolfe())
        @test real_type(search) === Float64
        method = GradientMethod(; linesearch = search)
        @test method.linesearch === search
        solver = init(QUADRATIC, T[1, 1], method)
        @test real_type(solver.method.linesearch) === T
        x, status = solve(QUADRATIC, T[1, 1], method)
        @test x isa Vector{T}
        @test status.code === SUCCESS
        # the gradient at the start is (1, 10), and the smallest curvature is 1
        @test norm(x) ≤ 11 * sqrt(eps(T))
    end
    # the options of a search and its numbers survive the conversion
    search = init(QUADRATIC, T[1, 1],
        GradientMethod(;
            linesearch = GeometricSolvers.Backtracking(;
            c₁ = 0.25, p = 0.125, expand = true, maxiter = 7))).method.linesearch
    @test search === GeometricSolvers.Backtracking(;
        c₁ = T(0.25), p = T(0.125), expand = true, maxiter = 7)
    default = init(QUADRATIC, T[1, 1], GradientMethod()).method.linesearch
    @test default ===
          GeometricSolvers.StrongWolfe(; c₁ = T(1e-4), c₂ = T(0.9), αmax = T(65536),
        approximate = true)
end

@testset "The refused searches and representations" begin
    for search in (SimpleSolvers.Backtracking(), SimpleSolvers.StrongWolfe(),
        Backtracking(Float32), 0.1, GeometricSolvers.Backtracking)
        @test_throws r"^ArgumentError: .*GeometricSolvers"s GradientMethod(;
            linesearch = search)
    end
    for rep in (:lift, :ambient, 1, Cayley(), RotationTransport())
        @test_throws r"^ArgumentError: `representation` is a `Representation`" GradientMethod(;
            representation = rep)
    end
    for T in REAL_ELTYPES
        @test GeometricOptimizers.core_method(T, GradientMethod()).representation === Lift()
        @test GeometricOptimizers.core_method(
            T, GradientMethod(; representation = Ambient())).representation === Ambient()
    end
end

@testset "The printed form" begin
    @test string(GradientMethod()) == "GradientMethod()"
    text = string(GradientMethod(; linesearch = GeometricSolvers.Static(0.5)))
    @test occursin("linesearch = ", text) && occursin("Static", text)
    text_rep = string(GradientMethod(; representation = Ambient()))
    @test occursin("representation = ", text_rep) && occursin("Ambient", text_rep)
    text_both = string(GradientMethod(; linesearch = GeometricSolvers.Static(0.5),
        representation = Lift(; retraction = Geodesic())))
    @test occursin("linesearch = ", text_both) && occursin("representation = ", text_both)
end

@testset "The old core, $T" for T in REAL_ELTYPES
    f(x) = quadratic(x, nothing)
    holding = GradientMethod(; linesearch = GeometricSolvers.Static(0.1))
    refusal = r"^ArgumentError: the line search in a `GradientMethod` belongs to the solve of an"
    rep_refusal = r"^ArgumentError: the representation in a `GradientMethod` belongs to the solve of an"

    x = T[1, 1]
    solve!(x, OptimizerState(GradientMethod(), x), Optimizer(x, f; algorithm = GradientMethod()))
    @test x isa Vector{T} && norm(x) ≤ 1e-2
    @test_throws refusal Optimizer(T[1, 1], f; algorithm = holding)
    problem = OptimizerProblem(f, T[1, 1])
    @test_throws refusal Optimizer(T[1, 1], problem; algorithm = holding)

    y = T[1, 1]
    optimization_step!(y, TrainingOptimizer(y; algorithm = GradientMethod(), linesearch = 0.5), T[1, 1])
    @test y == T[0.5, 0.5]
    @test_throws refusal TrainingOptimizer(T[1, 1]; algorithm = holding)
    @test_throws refusal TrainingOptimizer(NetworkParameters((a = T[1, 1],));
        algorithm = CompositeMethod(; manifold = GradientMethod(), array = holding))

    for rep_alg in (GradientMethod(; representation = Lift()),
        GradientMethod(; representation = Ambient()))
        @test_throws rep_refusal Optimizer(T[1, 1], f; algorithm = rep_alg)
        @test_throws rep_refusal Optimizer(T[1, 1], problem; algorithm = rep_alg)
        @test_throws rep_refusal TrainingOptimizer(T[1, 1]; algorithm = rep_alg)
        @test_throws rep_refusal TrainingOptimizer(NetworkParameters((a = T[1, 1],));
            algorithm = CompositeMethod(; manifold = GradientMethod(), array = rep_alg))
    end
end

# A method that accepts a step by the ratio of the actual to the predicted decrease, halves the step
# otherwise, and measures `2‖∇f‖∞`. It has no line search.
struct RatioMethod <: OptimizerMethod end
function GeometricOptimizers.core_method(::Type{T}, method::RatioMethod) where {T <:
                                                                                AbstractFloat}
    method
end
function GeometricOptimizers.direction!!(state, ::RatioMethod)
    state.ξ .= .-state.g
    state
end
function GeometricOptimizers.accept!!(state, ::RatioMethod, prob, p)
    line = GeometricOptimizers.ObjectiveLine(state, prob, p)
    α = one(state.f)
    for _ in 1:30
        φ = GeometricSolvers.φ(line, α)
        state.f - φ ≥ α * sum(abs2, state.g) / 4 &&
            return GeometricOptimizers.take_step!!(state, prob, p, α, φ)
        α /= 2
    end
    LINESEARCH_FAILED
end
GeometricOptimizers.stationarity(state, ::RatioMethod) = 2 * maximum(abs, state.g)

# A method that takes the step 1/4 and only moves the state.
struct FixedMethod <: OptimizerMethod end
function GeometricOptimizers.core_method(::Type{T}, method::FixedMethod) where {T <:
                                                                                AbstractFloat}
    method
end
function GeometricOptimizers.direction!!(state, ::FixedMethod)
    state.ξ .= .-state.g
    state
end
function GeometricOptimizers.accept!!(state, ::FixedMethod, prob, p)
    GeometricOptimizers.take_step!!(state, prob, p, oftype(state.f, 0.25))
end

# Each step has the same length, and its trial is a new one.
@testset "A step of a method that only moves the state, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem((x, p) -> sum(abs2, x) / 2;
        gradient = (g, x, p) -> (g .= x; nothing))
    solver = init(prob, T[1, 2], FixedMethod())
    for k in 1:4
        status = step!!(solver)
        @test solver.state.x == solver.state.g == T(0.75)^k * T[1, 2]
        @test (status.iterations, status.f_calls, status.g_calls) == (k, k + 1, k + 1)
    end
end

@testset "The seams, $T" for T in REAL_ELTYPES
    x, status = solve(QUADRATIC, T[1, 1], RatioMethod())
    g = zeros(T, 2)
    quadratic_gradient!(g, x, nothing)
    @test x isa Vector{T}
    @test status.code === SUCCESS
    @test status.gnorm === 2 * maximum(abs, g)
    @test status.gnorm ≤ sqrt(eps(T)) * 20
    @test status.linesearch_failures == 0

    # A tolerance between the two measures: `2‖∇f‖∞` is 20 at the start and `‖∇f‖` is √101.
    tight = init(QUADRATIC, T[1, 1], RatioMethod(); g_abstol = 15, max_iterations = 0)
    @test last(solve!(tight)).code !== SUCCESS
    loose = init(QUADRATIC, T[1, 1], RatioMethod(); g_abstol = 21, max_iterations = 0)
    @test last(solve!(loose)).code === SUCCESS

    # a step that a method refuses ends the solve with the code of the method
    uphill = OptimizationProblem(
        quadratic; gradient = (g, x, p) -> (quadratic_gradient!(g, x, p); g .= .-g))
    x, status = solve(uphill, T[1, 1], RatioMethod())
    @test status.code === LINESEARCH_FAILED && x == T[1, 1]
    @test status.iterations == 0
end
