# `init`, `solve`, `solve!` and `step!!` of an `OptimizationProblem`: the entry points, the refused starts
# and arguments, the stop tests, and a caller's loop.

using CommonSolve: CommonSolve
using GeometricOptimizers
using GeometricOptimizers: GeometricSolvers, MAXITERS, NONFINITE, OptimizationOptions,
                           STALLED,
                           SUCCESS, step!!
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using LinearAlgebra: I, norm
using NeuralNetworkParameters: NetworkParameters
using Random: Xoshiro
using Test

include("../helpers/eltypes.jl")
include("../helpers/allocations.jl")

allowscalar(false)

const SEARCHES = (
    "Static" => GeometricSolvers.Static(0.05),
    "Backtracking" => GeometricSolvers.Backtracking(),
    "Backtracking expand" => GeometricSolvers.Backtracking(; expand = true),
    "Bisection" => GeometricSolvers.Bisection(),
    "StrongWolfe" => GeometricSolvers.StrongWolfe(),
    "StrongWolfe approximate" => GeometricSolvers.StrongWolfe(; approximate = true)
)

quadratic(x, p) = (x[1]^2 + 10 * x[2]^2) / 2
quadratic_gradient!(g, x, p) = (g[1] = x[1]; g[2] = 10 * x[2]; nothing)
const QUADRATIC = OptimizationProblem(quadratic; gradient = quadratic_gradient!)

rosenbrock(x, p) = 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2
function rosenbrock_gradient!(g, x, p)
    g[1] = -400 * x[1] * (x[2] - x[1]^2) - 2 * (1 - x[1])
    g[2] = 200 * (x[2] - x[1]^2)
    nothing
end
const ROSENBROCK = OptimizationProblem(rosenbrock; gradient = rosenbrock_gradient!)

@testset "The entry points, $T" for T in REAL_ELTYPES
    @test solve === GeometricOptimizers.solve !== CommonSolve.solve
    @test solve! === GeometricOptimizers.solve! !== CommonSolve.solve!
    @test init === CommonSolve.init
    arguments = (ROSENBROCK, T[-1.2, 1], GradientMethod())
    x, status = CommonSolve.solve(arguments...; max_iterations = 40)
    @test x isa Vector{T}
    @test status isa GeometricOptimizers.OptimizationStatus{T}
    @test status.iterations == 40
    @test solve(arguments...; max_iterations = 40) == (x, status)
    @test solve!(init(arguments...; max_iterations = 40)) == (x, status)
    @test CommonSolve.solve!(init(arguments...; max_iterations = 40)) == (x, status)
    options = OptimizationOptions(T; max_iterations = 40)
    @test solve(arguments...; options) == (x, status)
    # with an iterate, both `solve!` write the solution into it
    for solve_into! in (solve!, CommonSolve.solve!)
        y = T[-1.2, 1]
        solver = init(ROSENBROCK, zeros(T, 2), GradientMethod(); max_iterations = 40)
        z, status′ = solve_into!(solver, y)
        @test z === y == x && status′ == status
    end
end

@testset "The refused starts" begin
    supported = r"^ArgumentError: .*a start is an `AbstractArray` whose element type is a concrete"s
    square(x, p) = sum(abs2, x)
    square!(g, x, p) = (g .= 2 .* x; nothing)
    prob = OptimizationProblem(square; gradient = square!)
    Y = Matrix{Float64}(I, 4, 2)
    starts = (
        [1, 2], [true, false], Any[1.0, 2.0], Real[1.0, 2.0], AbstractFloat[1.0, 2.0],
        [1.0 + 2im], 1.0, (1.0, 2.0), StiefelManifold(Y), GrassmannManifold(Y),
        rand(SkewSymMatrix{Float64}, 3), rand(StiefelLieAlgHorMatrix{Float64}, 4, 2),
        NetworkParameters((a = [1.0, 2.0],)))
    @testset "$(typeof(x₀))" for x₀ in starts, entry in (init, solve, CommonSolve.solve)

        @test_throws supported entry(prob, x₀, GradientMethod())
    end
    @test_throws supported init(OptimizationProblem(square), StiefelManifold(Y), GradientMethod())
end

@testset "The refused arguments, $T" for T in REAL_ELTYPES
    S = T === Float32 ? Float64 : Float32
    start(; kw...) = init(QUADRATIC, T[1, 1], GradientMethod(); kw...)
    @test_throws r"^ArgumentError: give either `options` or the keywords g_abstol" start(;
        options = OptimizationOptions(T), g_abstol = 1)
    @test_throws r"^ArgumentError: `options` is an `OptimizationOptions` in" start(;
        options = OptimizationOptions(S))
    @test_throws r"^ArgumentError: `options` is an `OptimizationOptions` in" start(;
        options = Options(T))
    for name in (:g_abstol, :g_reltol), value in (-1, -eps(T), T(NaN))

        @test_throws Regex("^ArgumentError: `$name` is not negative") start(; name => value)
    end
    @test_throws r"^ArgumentError: `max_iterations` is not negative" start(;
        max_iterations = -1)
    @test_throws r"^ArgumentError: `max_stalls` is at least 1" start(; max_stalls = 0)
    @test start(; g_abstol = 0, g_reltol = 0, max_iterations = 0, max_stalls = 1).options ===
          OptimizationOptions(T; g_reltol = 0, max_iterations = 0, max_stalls = 1)
    for method in (BFGS(), Adam(), Newton(), MomentumMethod(), 0.1)
        @test_throws r"^ArgumentError: a solve of an `OptimizationProblem` runs `GradientMethod`" init(
            QUADRATIC, T[1, 1], method)
    end

    # a refused call changes neither the solver nor `x`
    shifted = OptimizationProblem((x, p) -> sum(abs2, x .- p[1]) / 2;
        gradient = (g, x, p) -> (g .= x .- p[1]; nothing))
    p = T[2]
    solver = init(
        shifted, T[1, 1], GradientMethod(;
            linesearch = GeometricSolvers.Static(0.5)), p)
    status = step!!(solver)
    x, f, g = copy(solver.state.x), solver.state.f, copy(solver.state.g)
    iterate = r"^ArgumentError: the iterate of this solver is a"
    for y in (S[1, 1], T[1, 1, 1], T[1 1], view(T[1, 1], 1:2), 1.0)
        y′ = copy(y)
        @test_throws iterate solve!(solver, y, T[3])
        @test y == y′
        @test solver.p === p
    end
    parameters = r"^ArgumentError: the parameters of this solver are of type"
    y = T[5, 5]
    for q in (nothing, 1.0, S[3], T[1 1])
        @test_throws parameters solve!(solver, y, q)
        @test_throws parameters step!!(solver, q)
        @test y == T[5, 5]
        @test solver.p === p
    end
    @test solver.state.held
    @test (solver.state.x, solver.state.f, solver.state.g) == (x, f, g)
    # the next step follows from the held triple, with one more value and gradient
    next = step!!(solver)
    @test (next.f_calls, next.g_calls) == (status.f_calls, status.g_calls) .+ 1
    @test solver.state.x == (x .+ 2) ./ 2
end

@testset "The starts, $T" for T in REAL_ELTYPES
    @testset "$name" for (name, linesearch) in SEARCHES
        x₀ = T[-1.2, 1]
        solver = init(ROSENBROCK, x₀, GradientMethod(; linesearch))
        # `init` evaluates nothing
        @test (solver.state.f_calls, solver.state.g_calls) == (0, 0)
        name == "Static" || solve!(solver)
        name == "Static" || solve(ROSENBROCK, x₀, GradientMethod(; linesearch))
        step!!(solver)
        @test x₀ == T[-1.2, 1]
        @test solver.state.x != x₀
    end

    square(x, p) = sum(abs2, x .- 1)
    square!(g, x, p) = (g .= 2 .* (x .- 1); nothing)
    prob = OptimizationProblem(square; gradient = square!)
    x, status = solve(prob, T[], GradientMethod())
    @test x isa Vector{T} && isempty(x)
    @test status.code === SUCCESS && status.iterations == 0
    x, status = solve(prob, T[3], GradientMethod())
    @test status.code === SUCCESS && x ≈ T[1]
    # a view of a start, and a range, whose copies are arrays
    for x₀ in (view(T[3, 4, 5], 1:2), range(T(3), T(4); length = 2))
        x, status = solve(prob, x₀, GradientMethod())
        @test status.code === SUCCESS && x ≈ T[1, 1]
    end

    # a matrix against its `vec`
    d = T[1 3 5; 2 4 6]
    weighted(x, p) = sum(reshape(p, size(x)) .* abs2.(x)) / 2
    weighted!(g, x, p) = (g .= reshape(p, size(x)) .* x; nothing)
    prob = OptimizationProblem(weighted; gradient = weighted!)
    A = T[1 -1 2; 3 1 -2]
    matrix, vector = init(prob, A, GradientMethod(), d),
    init(prob, vec(A), GradientMethod(), d)
    for _ in 1:10
        step!!(matrix)
        step!!(vector)
        @test matrix.state.x isa Matrix{T}
        @test norm(vec(matrix.state.x) - vector.state.x) ≤ sqrt(eps(T)) * norm(A)
    end
end

@testset "A BigFloat start" begin
    prob = OptimizationProblem((x, p) -> sum(abs2, x .- 1);
        gradient = (g, x, p) -> (g .= 2 .* (x .- 1); nothing))
    x₀ = BigFloat[3, -2, 5]
    x, status = solve(prob, x₀, GradientMethod())
    @test status isa GeometricOptimizers.OptimizationStatus{BigFloat}
    @test x isa Vector{BigFloat} && x₀ == [3, -2, 5]
    @test status.code === SUCCESS
    @test norm(x .- 1) ≤ sqrt(eps(BigFloat)) * norm(x₀ .- 1)
end

@testset "Allocations and inference, $name, $T" for (name, linesearch) in SEARCHES,
    T in REAL_ELTYPES

    weighted(x, p) = mapreduce((a, b) -> b * a^2, +, x, p) / 2
    weighted_gradient!(g, x, p) = (g .= p .* x; nothing)
    value(x, p) = (s = zero(eltype(x)); for i in eachindex(x, p)
            s += p[i] * x[i]^2 / 2
        end; s)
    prob = OptimizationProblem(value; gradient = weighted_gradient!)
    method = GradientMethod(; linesearch)
    for (x₀, d) in ((T[1, 2, 3], T[1, 4, 9]), (T[1 2; 3 4], T[1 4; 9 16]))
        solver = @inferred init(prob, x₀, method, d)
        status = @inferred step!!(solver)
        @test min_allocated(step!!, solver) == 0
        @test min_allocated(step!!, solver, d) == 0
        # every measured step moved: the solve is not at the minimiser
        @test solver.state.iterations ≥ (name == "Static" ? 13 : 2)
        @test status.f isa T
        @inferred solve!(solver)
        @inferred solve!(solver, copy(x₀), d)
        @inferred CommonSolve.solve!(solver)
        @inferred solve(prob, x₀, method, d)
        @inferred CommonSolve.solve(prob, x₀, method, d)
    end
    @test min_allocated(collect, T[1, 2]) > 0
end

@testset "The codes, $T" for T in REAL_ELTYPES
    method = GradientMethod()
    x, status = solve(QUADRATIC, T[1, 1], method)
    @test status.code === SUCCESS && status.iterations > 0
    @test norm(x) ≤ 11 * sqrt(eps(T))

    # the gradient test is relative to the start: an objective times 1e4 or 1e-4 ends at the same error
    for scale in T[1e4, 1e-4]
        scaled = OptimizationProblem((x, p) -> scale * quadratic(x, p);
            gradient = (g, x, p) -> (quadratic_gradient!(g, x, p); g .*= scale; nothing))
        for linesearch in (nothing, GeometricSolvers.Static(0.05 / scale))
            x, status = solve(scaled, T[1, 1], GradientMethod(; linesearch))
            @test status.code === SUCCESS
            @test status.gnorm ≤ sqrt(eps(T)) * scale * sqrt(T(101))
            @test norm(x) ≤ 11 * sqrt(eps(T))
        end
    end
    # the last step is needed: one iteration less does not pass the test
    static = GradientMethod(; linesearch = GeometricSolvers.Static(0.05))
    n = last(solve(QUADRATIC, T[1, 1], static)).iterations
    @test last(solve(QUADRATIC, T[1, 1], static; max_iterations = n - 1)).code === MAXITERS
    # `g_abstol` alone
    x, status = solve(QUADRATIC, T[1, 1], static; g_abstol = 0.5, g_reltol = 0)
    @test status.code === SUCCESS && T(0.4) < status.gnorm ≤ T(0.5)

    x, status = solve(QUADRATIC, T[0, 0], method)
    @test status.code === SUCCESS && x == T[0, 0]
    @test (status.iterations, status.f_calls, status.g_calls) == (0, 1, 1)
    # a norm equal to the relative tolerance passes the test
    status = last(solve(QUADRATIC, T[1, 1], method; g_reltol = 1))
    @test status.code === SUCCESS && status.iterations == 0
    # a zero gradient passes the test with every tolerance
    @test last(solve(QUADRATIC, T[0, 0], method; g_reltol = Inf)).code === SUCCESS

    # the start is tested before a step, also where a step would find a lower value
    x, status = solve(QUADRATIC, T[1, 1], method; g_abstol = 11)
    @test status.code === SUCCESS && x == T[1, 1]
    @test (status.iterations, status.f_calls, status.g_calls) == (0, 1, 1)

    # a second solve that ends at its start has no step
    solver = init(QUADRATIC, T[1, 1], method; g_abstol = 0.5)
    @test last(solve!(solver)).stepnorm > 0
    status = last(solve!(solver))
    @test status.code === SUCCESS && status.iterations == 0 && status.stepnorm === zero(T)

    x, status = solve(QUADRATIC, T[1, 1], method; max_iterations = 0)
    @test status.code === MAXITERS && x == T[1, 1]
    @test (status.iterations, status.f_calls, status.g_calls) == (0, 1, 1)
    @test status.stepnorm === zero(T)

    for a in (T(NaN), T(Inf), -T(Inf))
        solver = init(QUADRATIC, T[1, a], method)
        x, status = solve!(solver)
        @test status.code === NONFINITE && status.iterations == 0
        # and so does a step, which evaluates the start once
        status = step!!(solver)
        @test status.code === NONFINITE
        @test (status.iterations, status.f_calls, status.g_calls) == (0, 1, 1)
    end
    # a finite value beside a gradient that is not finite
    kink = OptimizationProblem((x, p) -> sqrt(abs(x[1]));
        gradient = (g, x, p) -> (g[1] = sign(x[1]) / (2 * sqrt(abs(x[1]))); nothing))
    @test last(solve(kink, T[0], method)).code === NONFINITE
    # `Static` reads no slope, so only the check of the start keeps it from a trial there
    twice = GradientMethod(; linesearch = GeometricSolvers.Static(2))
    status = step!!(init(kink, T[0], twice))
    @test status.code === NONFINITE && (status.f_calls, status.g_calls) == (1, 1)

    # a step to a finite value beside a gradient that is not finite, and to the reverse, is not taken
    halfline = OptimizationProblem((x, p) -> x[1] > 0 ? x[1] : T(NaN);
        gradient = (g, x, p) -> (g[1] = 1; nothing))
    for (prob, start, g) in ((kink, T[1], T(0.5)), (halfline, T[1], T(1)))
        x, status = solve(prob, start, twice)
        @test status.code === NONFINITE && x == start
        @test status.f === T(1) && status.gnorm === g && status.iterations == 0
    end

    exponential = OptimizationProblem((x, p) -> -exp(x[1]);
        gradient = (g, x, p) -> (g[1] = -exp(x[1]); nothing))
    @testset "unbounded, $name" for (name, linesearch) in SEARCHES
        x, status = solve(exponential, T[0], GradientMethod(; linesearch))
        @test status.code === NONFINITE
        @test isfinite(x[1]) && isfinite(status.f) && status.f == -exp(x[1])
        @test isfinite(status.gnorm)
    end

    slanted = OptimizationProblem((x, p) -> 1; gradient = (g, x, p) -> (
        fill!(g, 1); nothing))
    step = GradientMethod(; linesearch = GeometricSolvers.Static(0.1))
    x, status = solve(slanted, T[0, 0], step)
    @test status.code === STALLED && status.iterations == 10
    @test status.gnorm ≈ sqrt(T(2))
    @test last(solve(slanted, T[0, 0], step; max_stalls = 3)).iterations == 3
    @test last(solve(slanted, T[0, 0], step; max_iterations = 9)).code === MAXITERS

    # a constant value with a gradient norm that decreases is progress and no stall
    shrinking = OptimizationProblem((x, p) -> 1; gradient = (g, x, p) -> (g .= x; nothing))
    x, status = solve(shrinking, T[1, 1], step)
    @test status.code === SUCCESS && status.iterations > 10

    # a norm below that of the start and not below the smallest one is no progress
    dropping = OptimizationProblem((x, p) -> 1;
        gradient = (g, x, p) -> (g[1] = x[1] > 999.5 ? 2 : 1; nothing))
    unit = GradientMethod(; linesearch = GeometricSolvers.Static(1))
    x, status = solve(dropping, T[1000], unit)
    @test status.code === STALLED && status.iterations == 11

    # the rounding error of the value is 4 units in its last place
    alternating(k) = OptimizationProblem((x, p) -> 1 + k * eps(T) * mod(x[1], 2);
        gradient = (g, x, p) -> (g[1] = 1; nothing))
    @test last(solve(alternating(3), T[1000], unit)).code === STALLED
    @test last(solve(alternating(8), T[1000], unit; max_iterations = 50)).code === MAXITERS
end

# What a solve makes of a search that ends with another code than `SUCCESS`.
@testset "A failed search, $name, $T" for (name, linesearch) in SEARCHES[2:end],
    T in REAL_ELTYPES

    method = GradientMethod(; linesearch)
    linear(a, f) = OptimizationProblem(f; gradient = (g, x, p) -> (g[1] = a; nothing))
    # a step that keeps the value is taken, and the stalls end the solve
    x, status = solve(linear(1, (x, p) -> 1), T[0], method)
    @test status.code === STALLED && x[1] < 0
    @test status.iterations == status.linesearch_failures == 10
    # no trial has a finite value
    for a in T[NaN, Inf]
        x, status = solve(linear(1, (x, p) -> x[1] == 1 ? T(1) : a), T[1], method)
        @test status.code === NONFINITE && x == T[1]
        @test (status.iterations, status.linesearch_failures) == (0, 1)
    end
    # a slope that underflows to 0 or overflows: the search evaluates nothing
    for (a, code) in ((sqrt(floatmin(T)) / 2^30, STALLED), (
        sqrt(floatmax(T)) * 2, NONFINITE))
        x, status = solve(linear(a, (x, p) -> a * x[1]), T[1], method; g_reltol = 0)
        @test status.code === code && x == T[1] && status.gnorm ≈ a
        @test (status.iterations, status.f_calls, status.g_calls) == (0, 1, 1)
        @test status.linesearch_failures == 1
    end
end

# The count of stalls restarts at an iteration that changes the value.
@testset "Stalls are consecutive, $T" for T in REAL_ELTYPES
    staircase = OptimizationProblem((x, p) -> floor(x[1] / 5);
        gradient = (g, x, p) -> (g[1] = 1; nothing))
    step = GradientMethod(; linesearch = GeometricSolvers.Static(1))
    start = T[1000.5]
    @test last(solve(staircase, start, step; max_stalls = 5, max_iterations = 50)).code ===
          MAXITERS
    @test last(solve(staircase, start, step; max_stalls = 4, max_iterations = 50)).code ===
          STALLED
end

@testset "The last step, $T" for T in REAL_ELTYPES
    solver = init(ROSENBROCK, T[-1.2, 1], GradientMethod())
    for _ in 1:5
        x = copy(solver.state.x)
        status = step!!(solver)
        @test status.stepnorm≈norm(solver.state.x - x) rtol=sqrt(eps(T))
    end
end

@testset "A trial outside the domain, $name, $T" for (name, linesearch) in SEARCHES[2:end],
    T in REAL_ELTYPES

    barrier = OptimizationProblem((x, p) -> x[1] > 0 ? x[1] - log(x[1]) : T(NaN);
        gradient = (g, x, p) -> (g[1] = x[1] > 0 ? 1 - 1 / x[1] : T(NaN); nothing))
    x, status = solve(barrier, T[5], GradientMethod(; linesearch))
    @test x isa Vector{T}
    @test status.code === SUCCESS
    @test abs(x[1] - 1) ≤ 10 * sqrt(eps(T))
end

@testset "The offsets, $T" for T in REAL_ELTYPES
    codes = map(1:100) do seed
        rng = Xoshiro(seed)
        n = rand(rng, 1:8)
        λ = T[1 + 99 * rand(rng) for _ in 1:n]
        c = T(10.0^(-2 + 6 * rand(rng)))
        x₀ = T[randn(rng) for _ in 1:n]
        prob = OptimizationProblem((x, p) -> c + sum(λ .* x .^ 2) / 2;
            gradient = (g, x, p) -> (g .= λ .* x; nothing))
        x, status = solve(prob, x₀, GradientMethod())
        holds = norm(λ .* x) ≤ sqrt(eps(T)) * norm(λ .* x₀)
        @test (status.code === SUCCESS) == holds
        status.code
    end
    @test count(==(SUCCESS), codes) ≥ 95
end

tracking(x, p) = (x[1] - p)^2 + 4 * (x[2] - p)^2
tracking_gradient!(g, x, p) = (g[1] = 2 * (x[1] - p); g[2] = 8 * (x[2] - p); nothing)
const TRACKING = OptimizationProblem(tracking; gradient = tracking_gradient!)

@testset "A changed parameter, $name, $T" for (name, linesearch) in SEARCHES,
    T in REAL_ELTYPES

    method = GradientMethod(; linesearch)
    solver = init(TRACKING, T[0, 0], method, T(0))
    calls = (0, 0)
    for k in 1:4
        fresh = init(TRACKING, solver.state.x, method, T(k))
        expected = step!!(fresh)
        status = step!!(solver, T(k))
        @test solver.p === T(k)
        @test solver.state.x == fresh.state.x && solver.state.x isa Vector{T}
        @test (status.code, status.f, status.gnorm) ==
              (expected.code, expected.f, expected.gnorm)
        # a fresh solver evaluates its start too
        @test (status.f_calls, status.g_calls) .- calls ==
              (expected.f_calls, expected.g_calls)
        calls = (status.f_calls, status.g_calls)
    end
    # a step without `p` from the same iterate costs one value and one gradient less
    copied = init(TRACKING, solver.state.x, method, solver.p)
    with = step!!(copied)
    without = step!!(solver)
    @test copied.state.x == solver.state.x
    @test (without.f_calls, without.g_calls) .- calls == (with.f_calls, with.g_calls) .- 1
end

# The stop tests of a step after a change of the objective refer to that objective.
@testset "The stop tests after a changed parameter, $T" for T in REAL_ELTYPES
    method = GradientMethod(; linesearch = GeometricSolvers.Static(1e-4))
    slanted = OptimizationProblem((x, p) -> p; gradient = (g, x, p) -> (
        fill!(g, p); nothing))
    solver = init(slanted, T[0], method, T(1); max_stalls = 3)
    @test [step!!(solver).code for _ in 1:3] == [MAXITERS, MAXITERS, STALLED]
    @test [step!!(solver, T(k)).code for k in 1:5] == fill(MAXITERS, 5)
    # a gradient that is small beside that of the old objective
    solver = init(TRACKING, T[0, 0], method, T(1e6))
    step!!(solver)
    @test step!!(solver, solver.state.x[1] + T(0.5)).code === MAXITERS
end

@testset "A changed objective, $T" for T in REAL_ELTYPES
    target = Ref(T(1))
    prob = OptimizationProblem((x, p) -> tracking(x, target[]);
        gradient = (g, x, p) -> tracking_gradient!(g, x, target[]))
    solver = init(prob, T[0, 0], GradientMethod())
    step!!(solver)
    target[] = T(5)
    fresh = init(prob, solver.state.x, GradientMethod())
    step!!(solver, solver.p)
    step!!(fresh)
    @test solver.state.x == fresh.state.x

    inplace = OptimizationProblem((x, p) -> tracking(x, p[1]);
        gradient = (g, x, p) -> tracking_gradient!(g, x, p[1]))
    p = T[1]
    solver = init(inplace, T[0, 0], GradientMethod(), p)
    step!!(solver)
    p[1] = 5
    fresh = init(inplace, solver.state.x, GradientMethod(), p)
    step!!(solver, p)
    step!!(fresh)
    @test solver.state.x == fresh.state.x && solver.p === p

    # an iterate that the caller moved
    solver.state.x .= T[7, 8]
    fresh = init(inplace, T[7, 8], GradientMethod(), p)
    step!!(solver, p)
    step!!(fresh)
    @test solver.state.x == fresh.state.x
end

@testset "Steps and a solve, $name, $T" for (name, linesearch) in SEARCHES,
    T in REAL_ELTYPES

    method = GradientMethod(;
        linesearch = name == "Static" ? GeometricSolvers.Static(1e-3) : linesearch)
    solver = init(ROSENBROCK, T[-1.2, 1], method)
    status = [step!!(solver) for _ in 1:20][end]
    x, expected = solve(ROSENBROCK, T[-1.2, 1], method; max_iterations = 20)
    @test expected.iterations == 20
    @test solver.state.x == x && x isa Vector{T}
    @test status == expected
    # a solve that starts again from the held iterate counts afresh
    y = copy(x)
    _, again = solve!(solver, y)
    x, expected = solve(ROSENBROCK, x, method)
    @test y == x && again == expected
end

# An objective that throws at its call number `at[]`.
@testset "The exceptions, $T" for T in REAL_ELTYPES
    calls, at = Ref(0), Ref(0)
    function f(x, p)
        calls[] += 1
        calls[] == at[] && error("the objective throws")
        rosenbrock(x, p) + p * x[1]
    end
    g!(g, x, p) = (rosenbrock_gradient!(g, x, p); g[1] += p; nothing)
    prob = OptimizationProblem(f; gradient = g!)
    @testset "at a trial, $name" for (name, linesearch) in SEARCHES
        method = GradientMethod(;
            linesearch = name == "Static" ? GeometricSolvers.Static(1e-3) : linesearch)
        calls[] = at[] = 0
        solver = init(prob, T[-1.2, 1], method, T(0))
        step!!(solver)
        step!!(solver)
        x, value = copy(solver.state.x), solver.state.f
        at[] = calls[] + 1
        @test_throws "the objective throws" step!!(solver)
        @test solver.state.held
        @test solver.state.x == x && solver.state.f == value == rosenbrock(x, T(0))
        @test solver.state.iterations == 2
        fresh = init(prob, x, method, T(0))
        step!!(fresh)
        step!!(solver)
        @test solver.state.x == fresh.state.x != x
    end
    @testset "at the iterate" begin
        calls[] = at[] = 0
        solver = init(prob, T[-1.2, 1], GradientMethod(), T(0))
        step!!(solver)
        step!!(solver)
        x = copy(solver.state.x)
        at[] = calls[] + 1
        @test_throws "the objective throws" step!!(solver, T(3))
        @test solver.p === T(3) && solver.state.x == x
        fresh = init(prob, x, GradientMethod(), T(3))
        expected = step!!(fresh)
        status = step!!(solver)
        @test solver.state.x == fresh.state.x != x
        @test (status.f, status.gnorm, status.code) ==
              (expected.f, expected.gnorm, expected.code)
    end
end

@testset "The devices, $name, $T" for (name, linesearch) in SEARCHES, T in REAL_ELTYPES

    f(x, p) = sum(p .* x .^ 2) / 2 - sum(x)
    g!(g, x, p) = (g .= p .* x .- 1; nothing)
    prob = OptimizationProblem(f; gradient = g!)
    x₀, d = T[1, -2, 3], T[1, 4, 10]
    method = GradientMethod(; linesearch)
    host, device = init(prob, x₀, method, d), init(prob, JLArray(x₀), method, JLArray(d))
    for _ in 1:5
        step!!(host)
        step!!(device)
        @test device.state.x isa JLArray{T, 1}
        @test norm(Array(device.state.x) - host.state.x) ≤ sqrt(eps(T)) * norm(x₀)
    end
    _, status = solve(prob, x₀, method, d)
    y, status′ = solve(prob, JLArray(x₀), method, JLArray(d))
    @test y isa JLArray{T, 1}
    @test status′.code === status.code
end
