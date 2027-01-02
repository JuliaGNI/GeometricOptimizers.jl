# The evaluations of a solve of an `OptimizationProblem`, the line function that shares them between a
# search and the accepted step, and the geometry operations that it goes through.

using GeometricOptimizers
using GeometricOptimizers: GeometricSolvers, SUCCESS, step!!
using LinearAlgebra: norm
using NeuralNetworkParameters: NeuralNetworkParameters, NetworkParameters
using Test

include("../helpers/standard_problems.jl")

const VECTOR_PROBLEMS = filter(p -> p.x₀(Float64) isa Vector, STANDARD_PROBLEMS)

const SEARCHES = (
    "Static" => GeometricSolvers.Static(1e-3),
    "Backtracking" => GeometricSolvers.Backtracking(),
    "Backtracking expand" => GeometricSolvers.Backtracking(; expand = true),
    "Bisection" => GeometricSolvers.Bisection(),
    "StrongWolfe" => GeometricSolvers.StrongWolfe(),
    "StrongWolfe approximate" => GeometricSolvers.StrongWolfe(; approximate = true)
)

# The calls of one function of a problem, the points of the calls, and the calls at a point that an
# earlier one had.
mutable struct Calls
    n::Int
    repeated::Int
    const seen::Set{Vector{Float64}}
end
Calls() = Calls(0, 0, Set{Vector{Float64}}())

function record!(c::Calls, x)
    c.n += 1
    # the sum gives a negative zero the hash of a positive one
    point = Float64.(vec(x)) .+ 0.0
    point in c.seen ? (c.repeated += 1) : push!(c.seen, point)
    nothing
end

# The three functions of a problem, with their calls. `values` and `gradients` record every request
# for a value and for a gradient, whichever function serves it.
struct CountedFunctions{F, G}
    f::F
    g::G
    values::Calls
    gradients::Calls
    combined::Calls
end
CountedFunctions(f, g) = CountedFunctions(f, g, Calls(), Calls(), Calls())

value(c::CountedFunctions) = (x, p) -> (record!(c.values, x); c.f(x))
function gradient(c::CountedFunctions)
    (h, x, p) -> (record!(c.gradients, x); copyto!(h, c.g(x)); nothing)
end
function combined(c::CountedFunctions)
    function (h, x, p)
        foreach(calls -> record!(calls, x), (c.values, c.gradients, c.combined))
        copyto!(h, c.g(x))
        c.f(x)
    end
end

function counted_solve(p, T, search, forms)
    c = CountedFunctions(p.f(T), p.g(T))
    prob = OptimizationProblem(value(c); forms(c)...)
    x, status = solve(
        prob, p.x₀(T), GradientMethod(; linesearch = search); max_iterations = 200)
    @test x isa Vector{T}
    @test status.f_calls == c.values.n
    @test status.g_calls == c.gradients.n
    c, status
end

@testset "The counts, $name, $T" for (name, search) in SEARCHES, T in REAL_ELTYPES

    @testset "$(p.name)" for p in VECTOR_PROBLEMS
        c, status = counted_solve(p, T, search, c -> (; gradient = gradient(c)))
        @test status.iterations > 0
        @test c.values.repeated == 0
        @test c.gradients.repeated == 0
        name == "Static" &&
            @test status.f_calls == status.g_calls == status.iterations + 1
        startswith(name, "Backtracking") && @test status.g_calls == status.iterations + 1
    end
end

@testset "The combined function, $name, $T" for (name, search) in SEARCHES,
    T in REAL_ELTYPES

    @testset "$(p.name)" for p in VECTOR_PROBLEMS
        alone, status = counted_solve(
            p, T, search, c -> (; value_and_gradient = combined(c)))
        both,
        status′ = counted_solve(p, T, search,
            c -> (; gradient = gradient(c), value_and_gradient = combined(c)))
        @test alone.gradients.repeated == both.gradients.repeated == 0
        @test both.values.repeated == 0
        # every gradient of the first problem is a combined call
        @test alone.combined.n == alone.gradients.n
        if startswith(name, "StrongWolfe")
            # each trial, and the start, is one combined call and no other
            for (c, s) in ((alone, status), (both, status′))
                @test c.combined.n == s.f_calls == s.g_calls
            end
        end
        if startswith(name, "Backtracking")
            # the value at each accepted step comes from `f`, and again with its gradient
            @test alone.values.repeated == status.iterations
        else
            @test alone.values.repeated == 0
        end
    end
end

rosenbrock(x, p) = 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2
function rosenbrock_gradient!(g, x, p)
    g[1] = -400 * x[1] * (x[2] - x[1]^2) - 2 * (1 - x[1])
    g[2] = 200 * (x[2] - x[1]^2)
    nothing
end
function rosenbrock_combined!(g, x, p)
    rosenbrock_gradient!(g, x, p)
    rosenbrock(x, p)
end

@testset "The triple, $name, $T" for (name, search) in SEARCHES, T in REAL_ELTYPES

    @testset "$form" for (form, kw) in (
        "gradient" => (; gradient = rosenbrock_gradient!),
        "combined" => (; value_and_gradient = rosenbrock_combined!))
        solver = init(OptimizationProblem(rosenbrock; kw...), T[-1.2, 1],
            GradientMethod(; linesearch = search))
        g = zeros(T, 2)
        moved = 0
        for _ in 1:100
            x = copy(solver.state.x)
            status = step!!(solver)
            moved += solver.state.x != x
            rosenbrock_gradient!(g, solver.state.x, nothing)
            @test solver.state.f == status.f == rosenbrock(solver.state.x, nothing)
            @test solver.state.g == g
            @test status.gnorm == norm(g)
        end
        @test moved ≥ 50
        @test solver.state.f isa T
    end
end

# A step that the search returns and that neither record holds: the line function evaluates the value
# and the gradient there, and counts them.
@testset "A step without a record, $T" for T in REAL_ELTYPES
    solver = init(
        OptimizationProblem(rosenbrock; gradient = rosenbrock_gradient!), T[-1.2, 1],
        GradientMethod())
    (; state, prob, method) = solver
    step!!(solver)
    GeometricOptimizers.direction!!(state, method)
    GeometricOptimizers.clear_trials!!(state)
    line = GeometricOptimizers.ObjectiveLine(state, prob, nothing)
    α = T(1e-4)
    f = GeometricSolvers.φ(line, α)
    @test f isa T
    foreach(β -> GeometricSolvers.φ(line, β), (2α, 3α))
    calls = (state.f_calls, state.g_calls)
    @test GeometricOptimizers.take_step!!(state, prob, nothing, α, f) === SUCCESS
    @test (state.f_calls, state.g_calls) == calls .+ (0, 1)
    @test state.f == rosenbrock(state.x, nothing) == f
end

# A step evaluates only what neither the trials nor its caller know.
@testset "The evaluations of a step, $T" for T in REAL_ELTYPES
    f(x) = sum(abs2, x) / 2
    c = CountedFunctions(f, copy)
    prob = OptimizationProblem(value(c); gradient = gradient(c))
    α = T(0.25)
    # (the trial before the step, the value that the caller gives, the values that the step evaluates)
    for (trial, given, evaluated) in ((nothing, false, 1), (nothing, true, 0),
        (GeometricSolvers.φ, false, 0), (GeometricSolvers.φ, true, 0),
        (GeometricSolvers.φ′, false, 0), (GeometricSolvers.φ′, true, 0))
        solver = init(prob, T[2, 4], GradientMethod())
        GeometricOptimizers.evaluate!!(solver)
        state = solver.state
        GeometricOptimizers.direction!!(state, solver.method)
        GeometricOptimizers.clear_trials!!(state)
        line = GeometricOptimizers.ObjectiveLine(state, prob, nothing)
        trial === nothing || trial(line, α)
        values = state.f_calls
        φα = given ? f(T[1.5, 3]) : T(NaN)
        @test GeometricOptimizers.take_step!!(state, prob, nothing, α, φα) === SUCCESS
        @test state.f_calls - values == evaluated
        @test state.g_calls == 2
        @test state.x == state.g == T[1.5, 3] && state.f === f(T[1.5, 3])
    end
end

# Which trials the line function still knows after later ones. Along the direction the objective is
# `10(1 - α)²`, so `α` and `2 - α` have equal values.
@testset "The records of the trials, $T" for T in REAL_ELTYPES
    φ, φφ′ = GeometricSolvers.φ, GeometricSolvers.φφ′
    # (the trials, the step asked for again)
    for (trials, again) in (
    # the lowest value, after two higher ones
        (((φφ′, 0.75), (φφ′, 0.5), (φφ′, 0.25)), 0.75),
    # the lowest value, after a higher one and before another
        (((φφ′, 0.25), (φφ′, 0.75), (φφ′, 0.5)), 0.75),
    # the later one of two equal values
        (((φφ′, 0.75), (φφ′, 1.25), (φφ′, 0.5)), 1.25),
    # a trial with a gradient, after a lower value without one
        (((φφ′, 0.75), (φ, 1.0), (φ, 0.5)), 0.75),
    # the lowest value, after a slope trial with a higher one
        (((φφ′, 0.75), (GeometricSolvers.φ′, 0.25), (φ, 0.5)), 0.75))
        c = CountedFunctions(x -> sum(abs2, x) / 2, copy)
        prob = OptimizationProblem(value(c); gradient = gradient(c),
            value_and_gradient = combined(c))
        solver = init(prob, T[2, 4], GradientMethod())
        GeometricOptimizers.evaluate!!(solver)
        GeometricOptimizers.direction!!(solver.state, solver.method)
        # stale smaller value in the records, as an earlier iteration can leave
        solver.state.last.f = solver.state.best.f = zero(T)
        line = GeometricOptimizers.ObjectiveLine(solver.state, prob, nothing)
        foreach(((f, α),) -> f(line, T(α)), trials)
        calls = (c.values.n, c.gradients.n)
        @test φφ′(line, T(again)) == (10 * T(1 - again)^2, -20 * T(1 - again))
        @test (c.values.n, c.gradients.n) == calls
    end
end

# For a search that asks for slopes alone, the best earlier record is the last trial with a
# finite negative slope: neither a zero slope nor a positive slope replaces it. Along the direction
# of `sum(abs2, x) / 2` from `[2, 4]`, the slope is `-20(1 - α)`, which is zero at `α = 1`.
@testset "The records of slope trials, $T" for T in REAL_ELTYPES
    φ′ = GeometricSolvers.φ′
    # (the trials, the step asked for again)
    for (trials, again) in (
    # a zero slope after a negative one keeps the negative trial
        ((0.5, 1.0, 1.5), 0.5),
    # a positive slope after a negative one keeps the negative trial
        ((0.5, 1.5, 2.0), 0.5),
    # a later negative slope replaces an earlier one
        ((0.25, 0.75, 1.5), 0.75))
        c = CountedFunctions(x -> sum(abs2, x) / 2, copy)
        prob = OptimizationProblem(value(c); gradient = gradient(c))
        solver = init(prob, T[2, 4], GradientMethod())
        GeometricOptimizers.evaluate!!(solver)
        GeometricOptimizers.direction!!(solver.state, solver.method)
        line = GeometricOptimizers.ObjectiveLine(solver.state, prob, nothing)
        slopes = [φ′(line, T(α)) for α in trials]
        trials == (0.5, 1.0, 1.5) && @test iszero(slopes[2])
        calls = (c.values.n, c.gradients.n)
        @test φ′(line, T(again)) === -20 * T(1 - again)
        @test (c.values.n, c.gradients.n) == calls
    end
end

# A trial with a number that is not finite leaves the record of an earlier finite trial.
@testset "The records beside a trial that is not finite, $T" for T in REAL_ELTYPES
    exponential = OptimizationProblem((x, p) -> -exp(x[1]);
        gradient = (g, x, p) -> (g[1] = -exp(x[1]); nothing))
    # `-x` up to the edge of its domain at 1
    outside(x) = x[1] > 1
    descent(x, p) = outside(x) ? T(NaN) : -x[1]
    halfline = OptimizationProblem(descent;
        value_and_gradient = (g, x, p) -> (
            g[1] = outside(x) ? T(NaN) : -one(T); descent(x, p)))
    # (the request, the problem, its start, the trials, the finite trial asked for again)
    for (φ, prob, start, trials, again) in (
        (GeometricSolvers.φ′, exponential, 1, (1, 1000, 2), 1),
        (GeometricSolvers.φφ′, halfline, 0, (2, 0.5, 3), 0.5))
        solver = init(prob, T[start], GradientMethod())
        GeometricOptimizers.evaluate!!(solver)
        state = solver.state
        GeometricOptimizers.direction!!(state, solver.method)
        line = GeometricOptimizers.ObjectiveLine(state, prob, nothing)
        results = [φ(line, T(α)) for α in trials]
        @test any(r -> !all(isfinite, r), results)
        calls = (state.f_calls, state.g_calls)
        @test φ(line, T(again)) === results[findfirst(==(again), trials)]
        @test (state.f_calls, state.g_calls) == calls
    end
    # The slope is `NaN` where the value is not finite, also where the gradient is finite there. Without a
    # combined function the gradient is not called there, and with one each trial is one combined call.
    gradient!(g, x, p) = (g[1] = -one(T); nothing)
    both!(g, x, p) = (gradient!(g, x, p); descent(x, p))
    for (kw, called) in (((; gradient = gradient!), 1),
        ((; value_and_gradient = both!), 3),
        ((; gradient = gradient!, value_and_gradient = both!), 3))
        prob = OptimizationProblem(descent; kw...)
        solver = init(prob, T[0], GradientMethod())
        GeometricOptimizers.evaluate!!(solver)
        state = solver.state
        GeometricOptimizers.direction!!(state, solver.method)
        line = GeometricOptimizers.ObjectiveLine(state, prob, nothing)
        calls = (state.f_calls, state.g_calls)
        slopes = [GeometricSolvers.φ′(line, T(α)) for α in (0.5, 2, 3, 0.5)]
        @test slopes isa Vector{T} && isequal(slopes, T[-1, NaN, NaN, -1])
        @test (state.f_calls, state.g_calls) == calls .+ (3, called)
        # a trial whose value a search has read already
        @test GeometricSolvers.φ(line, T(4)) === T(Inf)
        calls = (state.f_calls, state.g_calls)
        @test GeometricSolvers.φ′(line, T(4)) === T(NaN)
        @test (state.f_calls, state.g_calls) == calls
    end
end

# A vector on which a step `α` along `ξ` reaches `x + 2αξ`.
struct DoubledVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(x::DoubledVector) = size(x.data)
Base.getindex(x::DoubledVector, i::Int) = x.data[i]
Base.setindex!(x::DoubledVector, a, i::Int) = setindex!(x.data, a, i)
Base.similar(x::DoubledVector) = DoubledVector(similar(x.data))
const RETRACTIONS = Ref(0)
function GeometricOptimizers.retract!!(
        y::DoubledVector, ::GeometricOptimizers.EuclideanGeometry, x::DoubledVector, ξ, α)
    RETRACTIONS[] += 1
    y .= x .+ 2 .* α .* ξ
    (y, nothing)
end
function GeometricOptimizers.slope(
        ::GeometricOptimizers.EuclideanGeometry, x::DoubledVector, ξ, α, y, G)
    2 * sum(G .* ξ)
end

@testset "The operations, $name, $T" for (name, search) in SEARCHES[2:end],
    T in REAL_ELTYPES

    points = Vector{T}[]
    f(x, p) = (push!(points, collect(x)); (x[1] - 1)^2 / 2 + 5 * (x[2] - 2)^2)
    g!(h, x, p) = (h[1] = x[1] - 1; h[2] = 10 * (x[2] - 2); nothing)
    x₀ = DoubledVector(T[3, 1])
    RETRACTIONS[] = 0
    x, status = solve(OptimizationProblem(f; gradient = g!), x₀,
        GradientMethod(; linesearch = search); max_stalls = 100)
    @test x isa DoubledVector{T}
    @test status.code === SUCCESS
    # the gradient at the start is (2, -10), and the inverse of the smallest curvature is 1
    @test norm(x - [1, 2]) ≤ 11 * sqrt(eps(T))
    @test RETRACTIONS[] > 0
    # the unit step from the start is twice the gradient
    name == "Bisection" || @test points[2] ≈ T[3, 1] - 2 * T[2, -10]
end

@testset "The operations of a vector space, $T" for T in REAL_ELTYPES
    x, ξ, G = T[1, 2], T[3, 5], T[7, 11]
    geo = GeometricOptimizers.geometry(x)
    @test GeometricOptimizers.gradient_rep!!(zeros(T, 2), geo, x, G) == G
    @test GeometricOptimizers.inner(geo, x, ξ, G) === T(76)
    y_ret, step = GeometricOptimizers.retract!!(zeros(T, 2), geo, x, ξ, T(2))
    @test y_ret == T[7, 12] && step === nothing
    @test GeometricOptimizers.slope(geo, x, ξ, T(2), y_ret, G) === T(76)
    @test GeometricOptimizers.αmax(geo, x, ξ) === T(Inf)
end

@testset "Evaluation counts on manifolds and trees, $T" for T in REAL_ELTYPES
    for pname in ("rayleigh_stiefel", "procrustes_stiefel", "rayleigh_grassmann", "tree")
        p = standard_problem(pname)
        for (name, search) in (("Static", GeometricSolvers.Static(1e-3)),
            ("Backtracking", GeometricSolvers.Backtracking(; expand = true)),
            ("StrongWolfe", GeometricSolvers.StrongWolfe(; approximate = true)))
            c_val = Calls()
            c_grad = Calls()
            f_fn = p.f(T)
            g_fn = p.g(T)
            prob = OptimizationProblem(
                (x, _) -> (v = flat_storage(x); record!(c_val, v); f_fn(v));
                gradient = (h, x, _) -> begin
                    v = flat_storage(x)
                    record!(c_grad, v)
                    gv = g_fn(v)
                    if h isa NetworkParameters
                        NeuralNetworkParameters.unflatten!(
                            h, NeuralNetworkParameters.parameterlayout(h), gv)
                    else
                        copyto!(h, gv)
                    end
                    nothing
                end)
            _, status = solve(prob, p.x₀(T), GradientMethod(; linesearch = search);
                max_iterations = 20)
            @test status.iterations > 0
            @test status.f_calls == c_val.n
            @test status.g_calls == c_grad.n
            @test c_val.repeated == 0
            @test c_grad.repeated == 0
            name == "Static" &&
                @test status.f_calls == status.g_calls == status.iterations + 1
            name == "Backtracking" && @test status.g_calls == status.iterations + 1
        end
    end
end
