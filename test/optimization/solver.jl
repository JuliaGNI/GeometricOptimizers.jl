# `init`, `solve`, `solve!` and `step!!` of an `OptimizationProblem`: the entry points, the refused starts
# and arguments, the stop tests, and a caller's loop.

using CommonSolve: CommonSolve
using GeometricOptimizers
using GeometricOptimizers: Ambient, GeometricSolvers, Lift, MAXITERS, NONFINITE,
                           OptimizationOptions, STALLED, SUCCESS, step!!
using LinearAlgebra: Diagonal, I, Symmetric, det, dot, eigvals, norm, svdvals, tr
using NeuralNetworkParameters: NetworkParameters
using Random: Random, Xoshiro
using Test

include("../helpers/eltypes.jl")
include("../helpers/allocations.jl")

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
    supported = r"^ArgumentError: .*a start is an `AbstractArray`, a `StiefelManifold`, a `GrassmannManifold`"s
    square(x, p) = sum(abs2, x)
    square!(g, x, p) = (g .= 2 .* x; nothing)
    prob = OptimizationProblem(square; gradient = square!)
    Y_sym = rand(Xoshiro(1), SymplecticStiefelManifold{Float64}, 6, 4)
    Y_bio = rand(Xoshiro(2), BiorthogonalManifold{Float64}, 6, 4)
    Y_st = rand(Xoshiro(3), StiefelManifold{Float64}, 4, 2)
    starts = (
        [1, 2], [true, false], Any[1.0, 2.0], Real[1.0, 2.0], AbstractFloat[1.0, 2.0],
        [1.0 + 2im], 1.0, (1.0, 2.0), Y_sym, Y_bio,
        rand(SkewSymMatrix{Float64}, 3), rand(StiefelLieAlgHorMatrix{Float64}, 4, 2),
        NetworkParameters((a = Y_sym,)),
        NetworkParameters((a = Y_bio,)),
        NetworkParameters((a = rand(SkewSymMatrix{Float64}, 3),)),
        NetworkParameters((a = rand(StiefelLieAlgHorMatrix{Float64}, 4, 2),)),
        NetworkParameters((a = 1.0,)),
        NetworkParameters((a = [1, 2],)),
        NetworkParameters((a = Any[1.0, 2.0],)),
        NetworkParameters((a = [1.0 + 2im],)),
        NetworkParameters((a = 1.0:2.0,)))
    @testset "$(typeof(x₀))" for x₀ in starts, entry in (init, solve, CommonSolve.solve)

        @test_throws supported entry(prob, x₀, GradientMethod())
    end
    # Empty trees (mixed eltypes are refused by NetworkParameters itself and by _check_tree_leaf)
    @test_throws r"^ArgumentError: the leaves of a parameter set have one element type" NetworkParameters((
        a = Float32[1, 2], b = Float64[1, 2]))
    for bad_tree in (
        NetworkParameters((;)),
        NetworkParameters((a = (;), b = [1.0])))
        for entry in (init, solve)
            @test_throws r"^ArgumentError: a `NetworkParameters` start cannot be empty" entry(
                prob, bad_tree, GradientMethod())
        end
    end
    # AutoForwardDiff() refused on NetworkParameters trees
    prob_ad = OptimizationProblem((x, p) -> 0.0)
    for bad_ad in (
        NetworkParameters((a = [1.0, 2.0],)),
        NetworkParameters((Y = Y_st, v = [1.0, 2.0])))
        @test_throws r"^ArgumentError: .*keyword `gradient`"s init(prob_ad, bad_ad, GradientMethod())
    end
    # Old-core `Optimizer` refuses `GradientMethod` with non-nothing `representation`
    @test_throws r"^ArgumentError: the representation in a `GradientMethod` belongs to" Optimizer(
        [1.0, 1.0], x -> sum(abs2, x);
        algorithm = GradientMethod(; representation = Lift()))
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
    for method in (0.1, :bogus)
        @test_throws r"^ArgumentError: a solve of an `OptimizationProblem` runs a first-order method .*, a quasi-Newton method \(`BFGS`, `DFP`, or `LBFGS`\), `Newton`, or `RiemannianTrustRegion`, not" init(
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

mutable struct _FailingDrawRNG <: Random.AbstractRNG
    fail::Bool
    const inner::Xoshiro
end
function Random.randn!(rng::_FailingDrawRNG, A::AbstractArray)
    rng.fail ? fill!(A, zero(eltype(A))) : Random.randn!(rng.inner, A)
end

@testset "Manifold and tree solves, $T" for T in REAL_ELTYPES
    rng = Xoshiro(201)
    N, n = 6, 3
    Q_mat = rand(rng, StiefelManifold{T}, N, N).A
    M_mat = Q_mat * Diagonal(T.(1:N)) * Q_mat'
    M_mat = (M_mat + M_mat') / 2
    W_diag = Diagonal(T.(3:-1:1))
    C_mat = T.(randn(rng, N, n))

    rayleigh_st_f(Y, p) = -tr(Y.A' * p[1] * Y.A * p[2])
    rayleigh_st_g!(g, Y, p) = (g .= -2 .* (p[1] * Y.A * p[2]); nothing)
    rayleigh_st_vg!(g, Y, p) = (rayleigh_st_g!(g, Y, p); rayleigh_st_f(Y, p))

    procrustes_f(Y, p) = sum(abs2, Y.A .- p) / 2
    procrustes_g!(g, Y, p) = (g .= Y.A .- p; nothing)

    rayleigh_gr_f(Y, p) = -tr(Y.A' * p * Y.A)
    rayleigh_gr_g!(g, Y, p) = (g .= -2 .* (p * Y.A); nothing)

    Y_st₀ = rand(rng, StiefelManifold{T}, N, n)
    Y_gr₀ = rand(rng, GrassmannManifold{T}, N, n)

    # Convergence, non-mutation of x₀, rng isolation, Lift vs Ambient 5-step agreement,
    # section invariance, and CPU AutoForwardDiff()
    for (label, prob_an, prob_vg, prob_ad, Y₀, p) in (
        ("Stiefel Rayleigh",
        OptimizationProblem(rayleigh_st_f; gradient = rayleigh_st_g!),
        OptimizationProblem(rayleigh_st_f; value_and_gradient = rayleigh_st_vg!),
        OptimizationProblem(rayleigh_st_f), Y_st₀, (M_mat, W_diag)),
        ("Stiefel Procrustes",
        OptimizationProblem(procrustes_f; gradient = procrustes_g!),
        OptimizationProblem(procrustes_f;
            value_and_gradient = (g, Y, p) -> (procrustes_g!(g, Y, p); procrustes_f(Y, p))),
        OptimizationProblem(procrustes_f), Y_st₀, C_mat),
        ("Grassmann Rayleigh",
        OptimizationProblem(rayleigh_gr_f; gradient = rayleigh_gr_g!),
        OptimizationProblem(rayleigh_gr_f;
            value_and_gradient = (g, Y, p) -> (
                rayleigh_gr_g!(g, Y, p); rayleigh_gr_f(Y, p))),
        OptimizationProblem(rayleigh_gr_f), Y_gr₀, M_mat))
        @testset "$label" begin
            Y₀_orig = copy(Y₀.A)
            # Lift(Cayley), Lift(Geodesic), Ambient(CanonicalMetric, RotationTransport)
            for rep in (Lift(; retraction = Cayley()), Lift(; retraction = Geodesic()),
                Ambient(; metric = CanonicalMetric(), transport = RotationTransport()))
                method = GradientMethod(; representation = rep)
                Random.seed!(555)
                ref_draws = (rand(), rand())
                Random.seed!(555)
                Y_sol, st = solve(prob_an, Y₀, method, p; rng = Xoshiro(17),
                    max_iterations = 400)
                @test (rand(), rand()) == ref_draws
                @test Y₀.A == Y₀_orig
                @test Y_sol isa typeof(Y₀)
                @test st.code === SUCCESS
                @test st.iterations > 0
                @test st.f < prob_an.f(Y₀, p)
                @test isfinite(st.drift) && st.drift ≤ 1000 * eps(T)

                # value_and_gradient matches analytic
                Y_vg, _ = solve(prob_vg, Y₀, method, p; rng = Xoshiro(17),
                    max_iterations = 5)
                Y_an5, st_an5 = solve(prob_an, Y₀, method, p; rng = Xoshiro(17),
                    max_iterations = 5)
                @test norm(Y_vg.A - Y_an5.A) ≤ 100 * eps(T)

                # init + step!! matches solve
                solver = init(prob_an, Y₀, method, p; rng = Xoshiro(17))
                st_step = [step!!(solver) for _ in 1:5][end]
                @test norm(solver.state.x.A - Y_an5.A) ≤ 100 * eps(T)
                @test st_step.f ≈ st_an5.f rtol = 16 * eps(T)

                # solve!(solver, x, p) works, isolates default_rng, and rejects bad_x without mutating
                Y_into = typeof(Y₀)(copy(Y₀.A))
                Random.seed!(556)
                ref_draws2 = (rand(), rand())
                Random.seed!(556)
                Y_out, st_into = solve!(solver, Y_into, p)
                @test (rand(), rand()) == ref_draws2
                @test Y_out === Y_into && st_into.code === SUCCESS
                snap_x = copy(solver.state.x.A)
                snap_f = solver.state.f
                bad_Y = typeof(Y₀)(zeros(T, N + 1, n))
                @test_throws r"^ArgumentError: the iterate of this solver is a" solve!(
                    solver, bad_Y, p)
                @test solver.state.x.A == snap_x && solver.state.f == snap_f
                @test bad_Y.A == zeros(T, N + 1, n)
            end

            # 5-step Lift(Cayley) vs Ambient(CanonicalMetric, RotationTransport) agreement
            s_lift = init(prob_an, Y₀, GradientMethod(; representation = Lift()), p;
                rng = Xoshiro(17))
            s_amb = init(prob_an, Y₀, GradientMethod(; representation = Ambient()), p;
                rng = Xoshiro(17))
            for _ in 1:5
                step!!(s_lift)
                step!!(s_amb)
                @test norm(s_lift.state.x.A - s_amb.state.x.A) ≤ 100 * eps(T)
            end

            # Section invariance: two different rng seeds in `Lift` give matching iterates
            s_sec1 = init(prob_an, Y₀, GradientMethod(; representation = Lift()), p;
                rng = Xoshiro(1))
            s_sec2 = init(prob_an, Y₀, GradientMethod(; representation = Lift()), p;
                rng = Xoshiro(2))
            for _ in 1:5
                step!!(s_sec1)
                step!!(s_sec2)
                @test norm(s_sec1.state.x.A - s_sec2.state.x.A) ≤ 100 * eps(T)
            end

            # CPU `AutoForwardDiff()` matches analytic iterates within 100 * eps(T)
            s_ad = init(prob_ad, Y₀, GradientMethod(; representation = Lift()), p;
                rng = Xoshiro(17))
            s_an = init(prob_an, Y₀, GradientMethod(; representation = Lift()), p;
                rng = Xoshiro(17))
            for _ in 1:5
                step!!(s_ad)
                step!!(s_an)
                @test norm(s_ad.state.x.A - s_an.state.x.A) ≤ 100 * eps(T)
            end
        end
    end

    # NetworkParameters tree combining StiefelManifold, GrassmannManifold, Matrix, Vector
    Z_gr₀ = rand(rng, GrassmannManifold{T}, 5, 2)
    M5 = T.(randn(rng, 5, 5))
    M5 = (M5 + M5') / 2
    W₀ = T.(randn(rng, 4, 3))
    v₀ = T[1, -2, 3]
    ps₀ = NetworkParameters((Y = Y_st₀, Z = Z_gr₀, W = W₀, v = v₀))
    ps_f(ps, p) = procrustes_f(ps.Y, p.C) + rayleigh_gr_f(ps.Z, p.M) +
                  sum(abs2, ps.W) / 2 + sum(abs2, ps.v) / 2
    function ps_g!(g, ps, p)
        procrustes_g!(g.Y, ps.Y, p.C)
        rayleigh_gr_g!(g.Z, ps.Z, p.M)
        g.W .= ps.W
        g.v .= ps.v
        nothing
    end
    ps_prob = OptimizationProblem(ps_f; gradient = ps_g!)
    ps_p = (C = C_mat, M = M5)
    for rep in (Lift(; retraction = Cayley()), Lift(; retraction = Geodesic()),
        Ambient(; metric = CanonicalMetric(), transport = RotationTransport()))
        Y_orig = copy(ps₀.Y.A)
        ps_sol, st = solve(ps_prob, ps₀, GradientMethod(; representation = rep), ps_p;
            rng = Xoshiro(23), max_iterations = 500)
        @test ps₀.Y.A == Y_orig
        @test ps_sol isa NetworkParameters
        @test ps_sol.Y isa StiefelManifold{T} && ps_sol.Z isa GrassmannManifold{T}
        @test st.code === SUCCESS
        @test st.f < ps_f(ps₀, ps_p)
        @test isfinite(st.drift) && st.drift ≤ 1000 * eps(T)
        # solve!(solver, bad_ps, ps_p) rejects mismatched keys without mutating
        solver = init(ps_prob, ps₀, GradientMethod(; representation = rep), ps_p;
            rng = Xoshiro(23))
        step!!(solver)
        snap = copy(solver.state.x.v)
        bad_ps = NetworkParameters((Y = Y_st₀, Z = Z_gr₀, W = W₀, wrong = copy(v₀)))
        @test_throws r"^ArgumentError: the iterate of this solver has keys" solve!(
            solver, bad_ps, ps_p)
        @test_throws r"^ArgumentError: the iterate of this solver is a " solve!(
            solver, copy(v₀), ps_p)
        @test solver.state.x.v == snap && bad_ps.wrong == v₀
    end

    # Nested `NetworkParameters` tree `solve!(solver, x, p)` and layout checks
    ps_nested = NetworkParameters((
        l1 = (Y = Y_st₀, Z = Z_gr₀), l2 = (v = v₀,)))
    nested_f(ps, p) = procrustes_f(ps.l1.Y, p.C) + rayleigh_gr_f(ps.l1.Z, p.M) +
                      sum(abs2, ps.l2.v) / 2
    function nested_g!(g, ps, p)
        procrustes_g!(g.l1.Y, ps.l1.Y, p.C)
        rayleigh_gr_g!(g.l1.Z, ps.l1.Z, p.M)
        g.l2.v .= ps.l2.v
        nothing
    end
    nested_prob = OptimizationProblem(nested_f; gradient = nested_g!)
    for rep in (Lift(), Ambient())
        s_nest = init(nested_prob, ps_nested, GradientMethod(; representation = rep), ps_p;
            rng = Xoshiro(24), max_iterations = 10)
        x_in = NetworkParameters((
            l1 = (Y = StiefelManifold(copy(Y_st₀.A)), Z = GrassmannManifold(copy(Z_gr₀.A))),
            l2 = (v = copy(v₀),)))
        x_out, st_n = solve!(s_nest, x_in, ps_p)
        @test x_out === x_in && isfinite(st_n.f) && st_n.iterations > 0
        bad_flat = NetworkParameters((l1 = copy(v₀), l2 = (v = copy(v₀),)))
        @test_throws r"^ArgumentError: the iterate of this solver has a nested `NamedTuple` at key :l1" solve!(
            s_nest, bad_flat, ps_p)
    end

    # Non-finite starts and non-finite gradients return NONFINITE preserving last finite iterate
    for rep in (Lift(), Ambient())
        for bad_val in (T(NaN), T(Inf))
            Y_bad = StiefelManifold(copy(Y_st₀.A))
            Y_bad.A[1, 1] = bad_val
            _, st_bad = solve(OptimizationProblem(procrustes_f; gradient = procrustes_g!),
                Y_bad, GradientMethod(; representation = rep), C_mat)
            @test st_bad.code === NONFINITE && st_bad.iterations == 0
        end
        # Non-finite gradient on a trial preserves last finite iterate
        k_calls = Ref(0)
        nan_after = OptimizationProblem(procrustes_f;
            gradient = (g, Y, p) -> begin
                k_calls[] += 1
                if k_calls[] >= 2
                    fill!(g, T(NaN))
                else
                    procrustes_g!(g, Y, p)
                end
                nothing
            end)
        Y_fin, st_fin = solve(nan_after, Y_st₀,
            GradientMethod(; linesearch = GeometricSolvers.Static(0.1), representation = rep),
            C_mat)
        @test st_fin.code === NONFINITE && st_fin.iterations == 0
        @test Y_fin.A == Y_st₀.A
    end

    # Small-gradient underflow regression on StiefelManifold (a = sqrt(floatmin(T)) / 2^30)
    a_tiny = sqrt(floatmin(T)) / T(2)^30
    small_prob = OptimizationProblem((Y, p) -> a_tiny * tr(p' * Y.A);
        gradient = (g, Y, p) -> (g .= a_tiny .* p; nothing))
    for rep in (Lift(), Ambient())
        Y_sm, st_sm = solve(
            small_prob, Y_st₀, GradientMethod(; representation = rep), C_mat;
            g_reltol = 0)
        @test st_sm.code === STALLED
        @test st_sm.gnorm > zero(T) && isfinite(st_sm.gnorm)
        @test Y_sm.A == Y_st₀.A
    end

    # View-backed StiefelManifold and GrassmannManifold starts solve cleanly in Lift and Ambient
    for (MT, prob_vw, p_vw) in (
        (StiefelManifold,
        OptimizationProblem(procrustes_f; gradient = procrustes_g!), C_mat),
        (GrassmannManifold,
        OptimizationProblem(rayleigh_gr_f; gradient = rayleigh_gr_g!), M_mat))
        A_big = rand(Xoshiro(211), MT{T}, N, n + 1).A
        Y_vw = MT(view(A_big, :, 1:n))
        for rep in (Lift(), Ambient())
            sol_vw, st_vw = solve(
                prob_vw, Y_vw, GradientMethod(; representation = rep), p_vw;
                max_iterations = 3, rng = Xoshiro(212))
            @test sol_vw isa MT{T, Matrix{T}}
            @test isfinite(st_vw.drift) && st_vw.drift ≤ 100 * eps(T)
        end
    end

    # `init` + `step!!(solver)` and `solve!(solver, x, p)` skip redundant `_refresh_point!!` calls
    # (zero allocation in `evaluate!!(; refresh = false)`, no extra `Y' * λ` in `solve!(solver, x, p)`,
    # and no RNG consumption after `init` / `_reset_point!!`).
    rng_init = Xoshiro(220)
    s_keep = init(OptimizationProblem(procrustes_f; gradient = procrustes_g!), Y_st₀,
        GradientMethod(; representation = Lift()), C_mat; rng = rng_init,
        max_iterations = 0)
    s_keep_ctrl = init(OptimizationProblem(procrustes_f; gradient = procrustes_g!), Y_st₀,
        GradientMethod(; representation = Lift()), C_mat; rng = Xoshiro(220),
        max_iterations = 0)
    λ_init = copy(s_keep.state.pt.λ)
    rng_after_init = copy(rng_init)
    solve!(s_keep)
    @test s_keep.state.pt.λ == λ_init
    @test rng_init == rng_after_init
    step!!(s_keep)
    step!!(s_keep_ctrl)
    @test rng_init == rng_after_init
    step!!(s_keep, C_mat)
    step!!(s_keep_ctrl)
    @test s_keep.state.pt.λ == s_keep_ctrl.state.pt.λ
    @test rng_init == rng_after_init
    # Sentinel check: `init` -> `step!!(solver)` does not call `_refresh_point!!`, so an invalid
    # `pt.λ` is not overwritten and `rng` is not advanced.
    rng_noref = Xoshiro(231)
    s_noref = init(OptimizationProblem(procrustes_f; gradient = procrustes_g!), Y_st₀,
        GradientMethod(; representation = Lift()), C_mat; rng = rng_noref)
    rng_noref_after_init = copy(rng_noref)
    s_noref.state.pt.λ .= T(NaN)
    st_noref = step!!(s_noref)
    @test all(isnan, s_noref.state.pt.λ)
    @test st_noref.code === NONFINITE
    @test rng_noref == rng_noref_after_init
    # `evaluate!!(solver; refresh = false)` allocates 0 bytes on `Lift` (no `Y' * λ`), bare
    # `evaluate!!(solver)` defaults to `refresh = true`, `solve` matches `init` (no extra
    # `_refresh_point!!`), and `solve!(solver, x, p)` matches `solve!(solver)` (one
    # `_refresh_point!!`, not two; at N = 40, n = 20 one extra `Y' * λ` is 1600 B in Float32 /
    # 3200 B in Float64 > 1024 B).
    let rng_a = Xoshiro(232)
        Y_40 = rand(rng_a, StiefelManifold{T}, 40, 20)
        C_40 = T.(randn(rng_a, 40, 20))
        f_noalloc(Y, p) = begin
            acc = zero(eltype(Y.A))
            @inbounds for i in eachindex(Y.A, p)
                d = Y.A[i] - p[i]
                acc += d * d
            end
            acc / 2
        end
        prob_noalloc = OptimizationProblem(f_noalloc; gradient = procrustes_g!)
        method_lift = GradientMethod(; representation = Lift())
        rng_sx = Xoshiro(233)
        s_alloc = init(prob_noalloc, Y_40, method_lift, C_40;
            rng = rng_sx, max_iterations = 0)
        Y_40_in = StiefelManifold(copy(Y_40.A))
        rng_sx_after_init = copy(rng_sx)
        @test min_allocated(GeometricOptimizers.evaluate!!, s_alloc; refresh = false) == 0
        @test min_allocated(GeometricOptimizers.evaluate!!, s_alloc; refresh = true) > 0
        @test min_allocated(GeometricOptimizers.evaluate!!, s_alloc) > 0
        b_solve = min_allocated(solve!, s_alloc)
        b_solve_x = min_allocated(solve!, s_alloc, Y_40_in, C_40)
        @test n_independent(b_solve_x, b_solve)
        @test rng_sx == rng_sx_after_init
        rng_top = Xoshiro(235)
        b_init = min_allocated(
            init, prob_noalloc, Y_40, method_lift, C_40;
            rng = rng_top, max_iterations = 0)
        b_solve_top = min_allocated(
            solve, prob_noalloc, Y_40, method_lift, C_40;
            rng = rng_top, max_iterations = 0)
        @test n_independent(b_solve_top, b_init)
        # Bare `evaluate!!(solver)` refreshes an externally mutated `Lift` iterate.
        s_ev = init(prob_noalloc, StiefelManifold(T[1; 0;;]), method_lift, T[1; 0;;];
            rng = Xoshiro(236))
        λ_ev_before = copy(s_ev.state.pt.λ)
        s_ev.state.x.A .= T[0; 1;;]
        GeometricOptimizers.evaluate!!(s_ev)
        @test s_ev.state.pt.λ != λ_ev_before
        full_ev = hcat(s_ev.state.pt.Y.A, s_ev.state.pt.λ)
        @test norm(full_ev' * full_ev - I) ≤ 100 * eps(T)
    end

    # External mutation of `solver.state.x.A` in `Lift` refreshes the section in `solve!` and `step!!(s, p)`
    Y_e1 = StiefelManifold(T[1; 0;;])
    Y_e2 = T[0; 1;;]
    prob_lin = OptimizationProblem((Y, p) -> -p * Y.A[1, 1];
        gradient = (g, Y, p) -> (g .= T[-p; 0;;]; nothing))
    s_cr1 = init(prob_lin, Y_e1, GradientMethod(; representation = Lift()), one(T);
        rng = Xoshiro(221))
    s_cr1.state.x.A .= Y_e2
    y_cr1, st_cr1 = solve!(s_cr1)
    @test st_cr1.code === SUCCESS && st_cr1.iterations > 0
    @test isapprox(y_cr1.A[1, 1], one(T); atol = 100 * sqrt(eps(T)))

    s_cr2 = init(prob_lin, Y_e1, GradientMethod(; representation = Lift()), one(T);
        rng = Xoshiro(221))
    step!!(s_cr2)
    s_cr2.state.x.A .= Y_e2
    st_cr2 = step!!(s_cr2, one(T))
    @test st_cr2.iterations > 0 && s_cr2.state.x.A[1, 1] > zero(T)

    # Small external rotation (`~sqrt(eps(T))`) in `Lift` refreshes `pt.λ` so retraction keeps `drift ≤ 100 * eps(T)`
    δ_rot = T(0.5) * sqrt(eps(T))
    prob_rot_st = OptimizationProblem((Y, p) -> -p * Y.A[2, 1];
        gradient = (g, Y, p) -> (g .= T[0; -p;;]; nothing))
    prob_rot_gr = OptimizationProblem((Y, p) -> -p * Y.A[2, 1]^2;
        gradient = (g, Y, p) -> (g .= T[0; -2 * p * Y.A[2, 1];;]; nothing))
    for (MT, prob_rot) in ((StiefelManifold, prob_rot_st), (GrassmannManifold, prob_rot_gr)),
        ret in (Cayley(), Geodesic())

        s_rot = init(prob_rot, MT(T[1; 0;;]),
            GradientMethod(; linesearch = GeometricSolvers.Static(T(0.5)),
                representation = Lift(; retraction = ret)),
            one(T); rng = Xoshiro(226))
        s_rot.state.x.A .= T[cos(δ_rot); sin(δ_rot);;]
        st_rot = step!!(s_rot, one(T))
        @test st_rot.drift ≤ 100 * eps(T)
        full_rot = hcat(s_rot.state.pt.Y.A, s_rot.state.pt.λ)
        @test norm(full_rot' * full_rot - I) ≤ 100 * eps(T)
    end

    # Section redraw failure inside `solve!(solver, x, p)` invalidates `state.held` so a subsequent
    # `step!!(solver)` refreshes the complement and re-evaluates at the new point.
    fail_rng = _FailingDrawRNG(false, Xoshiro(225))
    prob_hold = OptimizationProblem((Y, p) -> -p * Y.A[2, 1];
        gradient = (g, Y, p) -> (g .= T[0; -p;;]; nothing))
    s_hold = init(prob_hold, Y_e1,
        GradientMethod(; linesearch = GeometricSolvers.Static(T(0.25)),
            representation = Lift()),
        one(T); rng = fail_rng)
    step!!(s_hold)
    @test s_hold.state.held
    fail_rng.fail = true
    Y_reset = StiefelManifold(copy(Y_e2))
    @test_throws r"^OrthonormalizationFailure: orthonormalization failed" solve!(
        s_hold, Y_reset, one(T))
    @test !s_hold.state.held
    @test s_hold.state.x.A == Y_e2
    fail_rng.fail = false
    st_hold_rec = step!!(s_hold)
    s_hold_fresh = init(prob_hold, Y_reset,
        GradientMethod(; linesearch = GeometricSolvers.Static(T(0.25)),
            representation = Lift()),
        one(T); rng = Xoshiro(227))
    st_hold_fresh = step!!(s_hold_fresh)
    @test norm(s_hold.state.x.A - s_hold_fresh.state.x.A) ≤ 100 * eps(T)
    @test isapprox(st_hold_rec.f, st_hold_fresh.f; rtol = 100 * eps(T), atol = 100 * eps(T))

    # Section redraw failure inside `step!!(solver, p)` leaves `needs_refresh = true` so a
    # subsequent `step!!(solver)` refreshes the complement and recovers cleanly.
    fail_rng2 = _FailingDrawRNG(false, Xoshiro(234))
    s_hold2 = init(prob_hold, Y_e1,
        GradientMethod(; linesearch = GeometricSolvers.Static(T(0.25)),
            representation = Lift()),
        one(T); rng = fail_rng2)
    step!!(s_hold2)
    s_hold2.state.x.A .= Y_e2
    fail_rng2.fail = true
    @test_throws r"^OrthonormalizationFailure: orthonormalization failed" step!!(
        s_hold2, one(T))
    @test !s_hold2.state.held && s_hold2.state.needs_refresh
    fail_rng2.fail = false
    st_hold2_rec = step!!(s_hold2)
    @test !s_hold2.state.needs_refresh
    @test norm(s_hold2.state.x.A - s_hold_fresh.state.x.A) ≤ 100 * eps(T)
    @test isapprox(st_hold2_rec.f, st_hold_fresh.f; rtol = 100 * eps(T), atol = 100 *
                                                                                eps(T))

    # Tree `solve!(solver, x, p)` rejects cross-leaf and self-leaf aliasing without mutating state
    ps_ab = NetworkParameters((a = T[1], b = T[2]))
    prob_ab = OptimizationProblem((x, p) -> (x.a[1]^2 + x.b[1]^2) / 2;
        gradient = (g, x, p) -> (g.a .= x.a; g.b .= x.b; nothing))
    s_ab = init(prob_ab, ps_ab, GradientMethod(), one(T); max_iterations = 0)
    solve!(s_ab)
    @test s_ab.state.held && s_ab.state.x.a == T[1] && s_ab.state.x.b == T[2]
    alias_cross_msg = r"^ArgumentError: solve!: parameter tree has leaves sharing overlapping storage with `solver\.state\.x`"
    alias_self_msg = r"^ArgumentError: solve!: parameter tree has leaves sharing overlapping storage; target leaves for in-place `solve!` must be disjoint"
    @test_throws alias_cross_msg solve!(
        s_ab, NetworkParameters((a = s_ab.state.x.b, b = s_ab.state.x.a)), T(2))
    @test_throws alias_cross_msg solve!(
        s_ab, NetworkParameters((a = s_ab.state.x.b, b = T[9])), T(2))
    v_shared = T[3]
    @test_throws alias_self_msg solve!(
        s_ab, NetworkParameters((a = v_shared, b = v_shared)), T(2))
    @test s_ab.state.held && s_ab.p === one(T) &&
          s_ab.state.x.a == T[1] && s_ab.state.x.b == T[2]
    # Passing `solver.state.x` itself or the same leaves under reordered keys succeeds
    x_same, st_same = solve!(
        s_ab, NetworkParameters((b = s_ab.state.x.b, a = s_ab.state.x.a)), one(T))
    @test st_same.code === MAXITERS && x_same.a == T[1] && x_same.b == T[2]
    # Manifold leaf aliasing across `StiefelManifold` and `GrassmannManifold` via `.A` is also rejected
    Y_sq = rand(Xoshiro(228), StiefelManifold{T}, 4, 2)
    Z_sq = rand(Xoshiro(229), GrassmannManifold{T}, 4, 2)
    ps_mz = NetworkParameters((Y = Y_sq, Z = Z_sq))
    prob_mz = OptimizationProblem((x, p) -> sum(abs2, x.Y.A) + sum(abs2, x.Z.A);
        gradient = (g, x, p) -> (g.Y .= 2 .* x.Y.A; g.Z .= 2 .* x.Z.A; nothing))
    s_mz = init(prob_mz, ps_mz, GradientMethod(); max_iterations = 0, rng = Xoshiro(230))
    solve!(s_mz)
    @test_throws alias_cross_msg solve!(s_mz,
        NetworkParameters((Y = StiefelManifold(s_mz.state.x.Z.A),
            Z = GrassmannManifold(s_mz.state.x.Y.A))))
    A_shared = copy(Y_sq.A)
    @test_throws alias_self_msg solve!(s_mz,
        NetworkParameters((Y = StiefelManifold(A_shared), Z = GrassmannManifold(A_shared))))
    # Nested tree cross-leaf alias is rejected without mutating state
    ps_nest_ab = NetworkParameters((l1 = (a = T[1],), l2 = (b = T[2],)))
    prob_nest_ab = OptimizationProblem((x, p) -> (x.l1.a[1]^2 + x.l2.b[1]^2) / 2;
        gradient = (g, x, p) -> (g.l1.a .= x.l1.a; g.l2.b .= x.l2.b; nothing))
    s_nab = init(prob_nest_ab, ps_nest_ab, GradientMethod(); max_iterations = 0)
    solve!(s_nab)
    @test_throws alias_cross_msg solve!(s_nab,
        NetworkParameters((l1 = (a = s_nab.state.x.l2.b,), l2 = (b = s_nab.state.x.l1.a,))))
    @test s_nab.state.x.l1.a == T[1] && s_nab.state.x.l2.b == T[2]

    # Non-finite Euclidean gradient on 1×1 `StiefelManifold` (0-dim `Lift` tangent space) returns
    # `NONFINITE` in initial evaluation, trial evaluation, and projected re-evaluation.
    Y_1x1 = StiefelManifold(T[1;;])
    for rep in (Lift(; retraction = Cayley()), Lift(; retraction = Geodesic()), Ambient())
        # Initial evaluation
        for bad in (T(NaN), T(Inf))
            prob_1_init = OptimizationProblem((Y, p) -> one(T);
                gradient = (g, Y, p) -> (g[1, 1] = bad; nothing))
            _, st_1_init = solve(prob_1_init, Y_1x1, GradientMethod(; representation = rep))
            @test st_1_init.code === NONFINITE && st_1_init.iterations == 0
        end
        # Trial evaluation on standalone 1×1 Stiefel via `step!!`
        c_trial = Ref(0)
        prob_1_trial = OptimizationProblem((Y, p) -> one(T);
            gradient = (g, Y, p) -> (
                c_trial[] += 1; g[1, 1] = c_trial[] >= 2 ? T(NaN) : one(T); nothing))
        s_1_trial = init(prob_1_trial, Y_1x1,
            GradientMethod(; linesearch = GeometricSolvers.Static(T(0.1)),
                representation = rep))
        st_1_trial = step!!(s_1_trial)
        @test st_1_trial.code === NONFINITE && st_1_trial.iterations == 0
        # Trial evaluation inside a tree (`Static` and `StrongWolfe`)
        ps_1 = NetworkParameters((Y = StiefelManifold(T[1;;]), v = T[2]))
        c_tree_tr = Ref(0)
        prob_1_tree_tr = OptimizationProblem((ps, p) -> sum(abs2, ps.v) / 2;
            gradient = (g, ps, p) -> begin
                c_tree_tr[] += 1
                g.Y[1, 1] = c_tree_tr[] >= 2 ? T(NaN) : one(T)
                g.v .= ps.v
                nothing
            end)
        ps_1_sol, st_1_tree_tr = solve(prob_1_tree_tr, ps_1,
            GradientMethod(; linesearch = GeometricSolvers.Static(T(0.1)),
                representation = rep))
        @test st_1_tree_tr.code === NONFINITE && st_1_tree_tr.iterations == 0
        @test ps_1_sol.v == T[2]
        c_tree_sw = Ref(0)
        prob_1_tree_sw = OptimizationProblem((ps, p) -> sum(abs2, ps.v) / 2;
            gradient = (g, ps, p) -> begin
                c_tree_sw[] += 1
                g.Y[1, 1] = c_tree_sw[] >= 2 ? T(NaN) : one(T)
                g.v .= ps.v
                nothing
            end)
        ps_1_sw_sol, st_1_tree_sw = solve(prob_1_tree_sw, ps_1,
            GradientMethod(; linesearch = GeometricSolvers.StrongWolfe(),
                representation = rep))
        @test st_1_tree_sw.code === NONFINITE && st_1_tree_sw.iterations == 0
        @test ps_1_sw_sol.v == T[2]
        # Projected evaluation (`reorthonormalize_every = 1`) on standalone 1×1 Stiefel and tree
        Y_1_drift = StiefelManifold(T[1.001;;])
        c_proj = Ref(0)
        prob_1_proj = OptimizationProblem((Y, p) -> one(T);
            gradient = (g, Y, p) -> (
                c_proj[] += 1; g[1, 1] = c_proj[] == 3 ? T(NaN) : one(T); nothing))
        s_1_proj = init(prob_1_proj, Y_1_drift,
            GradientMethod(; linesearch = GeometricSolvers.Static(T(0.1)),
                representation = rep);
            reorthonormalize_every = 1)
        st_1_proj = step!!(s_1_proj)
        @test st_1_proj.code === NONFINITE && st_1_proj.iterations == 0
        @test st_1_proj.stepnorm === zero(T) && s_1_proj.state.x.A == Y_1_drift.A

        ps_1_drift = NetworkParameters((Y = StiefelManifold(T[1.001;;]), v = T[2]))
        c_tree_pr = Ref(0)
        prob_1_tree_pr = OptimizationProblem((ps, p) -> sum(abs2, ps.v) / 2;
            gradient = (g, ps, p) -> begin
                c_tree_pr[] += 1
                g.Y[1, 1] = c_tree_pr[] == 3 ? T(NaN) : one(T)
                g.v .= ps.v
                nothing
            end)
        ps_1_pr_sol, st_1_tree_pr = solve(prob_1_tree_pr, ps_1_drift,
            GradientMethod(; linesearch = GeometricSolvers.Static(T(0.1)),
                representation = rep);
            reorthonormalize_every = 1, max_iterations = 5)
        @test st_1_tree_pr.code === NONFINITE && st_1_tree_pr.iterations == 0
        @test st_1_tree_pr.stepnorm === zero(T) &&
              ps_1_pr_sol.Y.A == T[1.001;;] && ps_1_pr_sol.v == T[2]
    end

    # External mutation to NaN marks `pt.λ` non-finite; restoring a finite point refreshes `pt.λ`
    s_cr2.state.x.A .= T(NaN)
    st_cr_nan = step!!(s_cr2, one(T))
    @test st_cr_nan.code === NONFINITE && all(isnan, s_cr2.state.pt.λ)
    s_cr2.state.x.A .= Y_e2
    st_cr_rec = step!!(s_cr2, one(T))
    @test all(isfinite, s_cr2.state.pt.λ) && st_cr_rec.code !== NONFINITE

    # Parameter-only `step!!(solver, p2)` on Lift stays valid and isolates `default_rng`
    Random.seed!(222)
    ref_p = (rand(), rand())
    Random.seed!(222)
    st_p2 = step!!(s_cr2, T(2))
    @test (rand(), rand()) == ref_p
    @test isfinite(st_p2.f) && isfinite(st_p2.gnorm)

    # Tree external leaf mutation in Lift also refreshes the leaf section
    ps_lin = NetworkParameters((Y = StiefelManifold(T[1; 0;;]),
        Z = GrassmannManifold(T[1; 0;;]), v = T[1]))
    prob_tree_lin = OptimizationProblem(
        (ps, p) -> -ps.Y.A[1, 1] - ps.Z.A[1, 1]^2 + sum(abs2, ps.v) / 2;
        gradient = (g, ps, p) -> (
            g.Y .= T[-1; 0;;]; g.Z .= T[-2 * ps.Z.A[1, 1]; 0;;]; g.v .= ps.v; nothing))
    s_tree_cr = init(prob_tree_lin, ps_lin, GradientMethod(; representation = Lift()),
        nothing; rng = Xoshiro(223))
    s_tree_cr.state.x.Y.A .= Y_e2
    s_tree_cr.state.x.Z.A .= T[T(0.6); T(0.8);;]
    st_tcr = step!!(s_tree_cr, nothing)
    @test st_tcr.iterations == 1 && s_tree_cr.state.x.Y.A[1, 1] > zero(T)

    # Huge starts with non-finite drift return NONFINITE without taking a trial step:
    # `Y_huge` overflows both `gnorm` and `drift`; `Y_huge_orth` keeps `f` and `gnorm` finite
    # so non-finite `drift` alone triggers NONFINITE in `_is_finite`.
    huge_s = T === Float32 ? T(1e20) : T(1e200)
    Y_huge = StiefelManifold(huge_s .* Y_st₀.A)
    A_huge_orth = copy(Y_st₀.A)
    A_huge_orth[1, :] .= zero(T)
    A_huge_orth[2:end, :] .*= huge_s
    Y_huge_orth = StiefelManifold(A_huge_orth)
    const_prob = OptimizationProblem((Y, p) -> one(T);
        gradient = (g, Y, p) -> (fill!(g, zero(T)); g[1, 1] = one(T); nothing))
    for rep in (Lift(), Ambient())
        y_h, st_h = solve(const_prob, Y_huge,
            GradientMethod(; linesearch = GeometricSolvers.Static(one(T)), representation = rep),
            nothing; rng = Xoshiro(224))
        @test st_h.code === NONFINITE && st_h.iterations == 0
        @test (st_h.f_calls, st_h.g_calls) == (1, 1)
        @test y_h.A == Y_huge.A
    end
    for rep in (Ambient(), Ambient(; metric = EuclideanMetric()))
        s_h = init(const_prob, Y_huge_orth,
            GradientMethod(; linesearch = GeometricSolvers.Static(one(T)), representation = rep),
            nothing; rng = Xoshiro(224))
        st_h = step!!(s_h)
        @test isfinite(s_h.state.f) && isfinite(s_h.state.gnorm) && !isfinite(st_h.drift)
        @test st_h.code === NONFINITE && st_h.iterations == 0
        @test (st_h.f_calls, st_h.g_calls) == (1, 1)
        @test s_h.state.x.A == Y_huge_orth.A
    end
end

# On these shapes a geodesic returns to its start — or, for an even objective on a Stiefel manifold,
# to an equivalent antipodal point — at a multiple of π. A search that can take such a step ends at
# a point that is not a minimiser. The linear minimum is minus the sum of the singular values of C
# (with the smallest singular value negated on St(3, 3) when det(Y0) * det(C) < 0, because exp(A)
# stays on the component of Y0), and the Rayleigh minimum is minus the sum of the n largest
# eigenvalues of S.
@testset "Geodesic solves on small manifolds, $T" for T in REAL_ELTYPES
    linear = OptimizationProblem((Y, C) -> -dot(C, Y.A); gradient = (g, Y, C) -> g .= .-C)
    rayleigh = OptimizationProblem((Y, S) -> -dot(Y.A, S * Y.A);
        gradient = (g, Y, S) -> g .= -2 .* (S * Y.A))
    lift = Lift(; retraction = Geodesic())
    ambient = Ambient(; retraction = Geodesic())

    @testset "Stiefel linear ($N, $n), $(nameof(typeof(rep)))" for rep in (lift, ambient),
        (N, n) in ((3, 1), (3, 2), (3, 3))

        method = GradientMethod(; representation = rep)
        rng = Xoshiro(1)
        for _ in 1:20
            C = T.(10 .* randn(rng, N, n))
            Y0 = rand(rng, StiefelManifold{T}, N, n)
            Y, status = solve(linear, Y0, method, C; rng)
            @test status.code === SUCCESS
            YᵀC = Y.A' * C
            @test norm(YᵀC - YᵀC') ≤ 10 * sqrt(eps(T)) * norm(C)
            σ = svdvals(C)
            expected = n < N ? sum(σ) :
                       σ[1] + σ[2] + (det(Y0.A) * det(C) ≥ zero(T) ? σ[3] : -σ[3])
            @test dot(C, Y.A) ≈ expected rtol=100 * eps(T)
        end
    end

    @testset "Stiefel Rayleigh ($N, $n), $(nameof(typeof(rep)))" for rep in (lift, ambient),
        (N, n) in ((2, 1), (3, 1), (3, 2))

        method = GradientMethod(; representation = rep)
        rng = Xoshiro(1)
        for _ in 1:20
            S = Matrix(Symmetric(T.(10 .* randn(rng, N, N))))
            Y0 = rand(rng, StiefelManifold{T}, N, n)
            Y, status = solve(rayleigh, Y0, method, S; rng)
            @test status.code === SUCCESS
            @test dot(Y.A, S * Y.A)≈sum(eigvals(Symmetric(S))[(end - n + 1):end]) atol=100 *
                                                                                       eps(T) *
                                                                                       norm(S)
        end
    end

    @testset "Grassmann ($N, $n)" for (N, n) in ((2, 1), (3, 1), (3, 2))
        method = GradientMethod(; representation = lift)
        rng = Xoshiro(1)
        for _ in 1:20
            S = Matrix(Symmetric(T.(10 .* randn(rng, N, N))))
            Y0 = rand(rng, GrassmannManifold{T}, N, n)
            Y, status = solve(rayleigh, Y0, method, S; rng)
            @test status.code === SUCCESS
            @test dot(Y.A, S * Y.A)≈sum(eigvals(Symmetric(S))[(end - n + 1):end]) atol=100 *
                                                                                       eps(T) *
                                                                                       norm(S)
        end
    end
end

@testset "Drift and periodic re-orthonormalisation, $T" for T in REAL_ELTYPES
    rng = Xoshiro(301)
    N, n = 6, 3
    C_mat = T.(randn(rng, N, n))
    M_mat = T.(randn(rng, N, N))
    M_mat = (M_mat + M_mat') / 2
    Y_st_clean = rand(rng, StiefelManifold{T}, N, n)
    Y_gr_clean = rand(rng, GrassmannManifold{T}, N, n)
    # Deterministically drifted starts with drift ≈ 1e-3 (in [1e-3, 5e-3])
    Y_st_drifted = StiefelManifold((one(T) + T(1e-3)) .* Y_st_clean.A)
    Y_gr_drifted = GrassmannManifold((one(T) + T(1e-3)) .* Y_gr_clean.A)
    ps_drifted = NetworkParameters((Y = Y_st_drifted, Z = Y_gr_drifted, v = T[1, -2]))

    procrustes_f(Y, p) = sum(abs2, Y.A .- p) / 2
    procrustes_g!(g, Y, p) = (g .= Y.A .- p; nothing)
    gr_f(Y, p) = -tr(Y.A' * p * Y.A)
    gr_g!(g, Y, p) = (g .= -2 .* (p * Y.A); nothing)
    tree_f(ps, p) = procrustes_f(ps.Y, p.C) + gr_f(ps.Z, p.M) + sum(abs2, ps.v) / 2
    function tree_g!(g, ps, p)
        procrustes_g!(g.Y, ps.Y, p.C)
        gr_g!(g.Z, ps.Z, p.M)
        g.v .= ps.v
        nothing
    end

    fixed_ls = GeometricSolvers.Static(T(1e-2))

    for (label, prob, x₀, p) in (
        ("Stiefel", OptimizationProblem(procrustes_f; gradient = procrustes_g!),
        Y_st_drifted, C_mat),
        ("Grassmann", OptimizationProblem(gr_f; gradient = gr_g!), Y_gr_drifted, M_mat),
        ("Tree", OptimizationProblem(tree_f; gradient = tree_g!), ps_drifted,
        (C = C_mat, M = M_mat)))
        @testset "$label, $rep" for rep in (Lift(), Ambient())
            method = GradientMethod(; linesearch = fixed_ls, representation = rep)
            # `status.drift` reflects actual non-zero drift at start and with `reorthonormalize_every = 0`
            s0 = init(prob, x₀, method, p; reorthonormalize_every = 0, rng = Xoshiro(31))
            st0_1 = step!!(s0)
            st0_2 = step!!(s0)
            @test st0_1.drift > T(1e-4)
            @test st0_2.drift > T(1e-4)

            # `reorthonormalize_every = 2` projects on step 2,
            # re-orthogonalises Lift complement λ, and re-evaluates (f, g, gnorm)
            s2 = init(prob, x₀, method, p; reorthonormalize_every = 2, rng = Xoshiro(31))
            st2_1 = step!!(s2)
            @test st2_1.drift > T(1e-4)
            calls_before = (st2_1.f_calls, st2_1.g_calls)
            st2_2 = step!!(s2)
            @test st2_2.iterations == 2
            @test st2_2.drift ≤ 100 * eps(T)
            # f_calls and g_calls include the extra re-evaluation after projection
            @test (st2_2.f_calls, st2_2.g_calls) == calls_before .+ (2, 2)
            # Full section `[Y λ]` in `Lift` is orthonormal after projection
            if rep isa Lift
                if x₀ isa NetworkParameters
                    for k in (:Y, :Z)
                        sec = getfield(s2.state.pt, k)
                        full_sec = hcat(sec.Y.A, sec.λ)
                        @test norm(full_sec' * full_sec - I) ≤ 100 * eps(T)
                    end
                else
                    full_sec = hcat(s2.state.pt.Y.A, s2.state.pt.λ)
                    @test norm(full_sec' * full_sec - I) ≤ 100 * eps(T)
                end
            end
            # `status.f` and `status.gnorm` match the projected iterate to 100 * eps(T)
            f_expected = prob.f(s2.state.x, p)
            @test isapprox(st2_2.f, f_expected; rtol = 100 * eps(T), atol = 100 * eps(T))
            g_buf = GeometricOptimizers._euclidean_gradient(s2.state.geo, s2.state.x)
            prob.gradient(g_buf, s2.state.x, p)
            gnorm_expected = GeometricOptimizers._riemannian_gradient_norm(
                s2.state.geo, s2.state.pt, g_buf)
            @test isapprox(st2_2.gnorm, gnorm_expected;
                rtol = 100 * eps(T), atol = 100 * eps(T))
        end
    end

    # Rank-deficient matrix during reorthonormalize_every = 1 ends with NONFINITE and preserves state
    Y_rank1 = StiefelManifold(hcat(Y_st_clean.A[:, 1], zeros(T, N)))
    C_rank1 = hcat(C_mat[:, 1], zeros(T, N))
    Z_rank1 = GrassmannManifold(hcat(Y_gr_clean.A[:, 1], zeros(T, N)))
    v_tilt = Y_gr_clean.A[:, 1] .+ T(0.5) .* Y_gr_clean.A[:, 2]
    M_rank1 = v_tilt * v_tilt'
    ps_rank1 = NetworkParameters((Y = Y_rank1, Z = Y_gr_clean, v = T[1, -2]))
    for rep in (Lift(), Ambient())
        y_st, st_fail = solve(OptimizationProblem(procrustes_f; gradient = procrustes_g!),
            Y_rank1, GradientMethod(; linesearch = fixed_ls, representation = rep), C_rank1;
            reorthonormalize_every = 1, max_iterations = 5, rng = Xoshiro(33))
        @test st_fail.code === NONFINITE && st_fail.iterations == 0
        @test st_fail.stepnorm === zero(T) && y_st.A == Y_rank1.A

        y_gr, st_gr_fail = solve(OptimizationProblem(gr_f; gradient = gr_g!),
            Z_rank1, GradientMethod(; linesearch = fixed_ls, representation = rep), M_rank1;
            reorthonormalize_every = 1, max_iterations = 5, rng = Xoshiro(33))
        @test st_gr_fail.code === NONFINITE && st_gr_fail.iterations == 0
        @test st_gr_fail.stepnorm === zero(T) && y_gr.A == Z_rank1.A

        ps_r, st_tr_fail = solve(OptimizationProblem(tree_f; gradient = tree_g!),
            ps_rank1, GradientMethod(; linesearch = fixed_ls, representation = rep),
            (C = C_rank1, M = M_mat);
            reorthonormalize_every = 1, max_iterations = 5, rng = Xoshiro(33))
        @test st_tr_fail.code === NONFINITE && st_tr_fail.iterations == 0
        @test st_tr_fail.stepnorm === zero(T) && ps_r.Y.A == Y_rank1.A

        # Post-projection NaN re-evaluation returns NONFINITE preserving pre-step iterate & status
        nan_calls = Ref(0)
        prob_nan = OptimizationProblem(
            (Y, p) -> (nan_calls[] += 1; nan_calls[] == 3 ? T(NaN) : procrustes_f(Y, p));
            gradient = procrustes_g!)
        y_nan, st_nan = solve(prob_nan, Y_st_drifted,
            GradientMethod(; linesearch = fixed_ls, representation = rep), C_mat;
            reorthonormalize_every = 1, max_iterations = 5, rng = Xoshiro(33))
        @test st_nan.code === NONFINITE && st_nan.iterations == 0
        @test st_nan.stepnorm === zero(T) && y_nan.A == Y_st_drifted.A
        @test isfinite(st_nan.f) && st_nan.f == procrustes_f(Y_st_drifted, C_mat)

        # Trial non-finite inside `accept!!` on a re-orthonormalisation step returns NONFINITE
        trial_nan_calls = Ref(0)
        prob_trial_nan = OptimizationProblem(
            (Y, p) -> (trial_nan_calls[] += 1;
                trial_nan_calls[] == 2 ? T(NaN) :
                procrustes_f(Y, p));
            gradient = procrustes_g!)
        y_tn, st_tn = solve(prob_trial_nan, Y_st_drifted,
            GradientMethod(; linesearch = fixed_ls, representation = rep), C_mat;
            reorthonormalize_every = 1, max_iterations = 5, rng = Xoshiro(33))
        @test st_tn.code === NONFINITE && st_tn.iterations == 0 && y_tn.A == Y_st_drifted.A

        # Post-projection exception restores pre-step valid triple so a subsequent step recovers cleanly
        g_ref_drifted = similar(Y_st_drifted.A)
        procrustes_g!(g_ref_drifted, Y_st_drifted, C_mat)
        throw_calls = Ref(0)
        prob_throw = OptimizationProblem(
            (Y, p) -> (throw_calls[] += 1; throw_calls[] == 3 && error("boom");
                procrustes_f(Y, p));
            gradient = procrustes_g!)
        s_th = init(prob_throw, Y_st_drifted,
            GradientMethod(; linesearch = fixed_ls, representation = rep), C_mat;
            reorthonormalize_every = 1, rng = Xoshiro(33))
        gnorm_ref_drifted = GeometricOptimizers._riemannian_gradient_norm(
            s_th.state.geo, s_th.state.pt, g_ref_drifted)
        @test_throws "boom" step!!(s_th)
        @test s_th.state.held && s_th.state.x.A == Y_st_drifted.A
        @test s_th.state.f == procrustes_f(Y_st_drifted, C_mat)
        @test s_th.state.g == g_ref_drifted
        @test s_th.state.gnorm == gnorm_ref_drifted == s_th.state.measure
        @test s_th.state.iterations == 0 && s_th.state.stepnorm === zero(T)
        st_rec = step!!(s_th)
        s_ctrl = init(OptimizationProblem(procrustes_f; gradient = procrustes_g!),
            Y_st_drifted, GradientMethod(; linesearch = fixed_ls, representation = rep),
            C_mat; reorthonormalize_every = 1, rng = Xoshiro(33))
        st_ctrl = step!!(s_ctrl)
        @test st_rec.iterations == 1 && st_rec.drift ≤ 100 * eps(T)
        @test isapprox(s_th.state.x.A, s_ctrl.state.x.A; rtol = 8 * eps(T), atol = 8 *
                                                                                   eps(T))
        @test isapprox(st_rec.gnorm, st_ctrl.gnorm; rtol = 8 * eps(T), atol = 8 * eps(T))
        @test isapprox(st_rec.f, st_ctrl.f; rtol = 8 * eps(T), atol = 8 * eps(T))
    end

    # Plain Vector with `reorthonormalize_every = 1` skips projection and extra evaluations
    _, st_v0 = solve(QUADRATIC, T[1, 1], GradientMethod(; linesearch = fixed_ls);
        reorthonormalize_every = 0, max_iterations = 3)
    _, st_v1 = solve(QUADRATIC, T[1, 1], GradientMethod(; linesearch = fixed_ls);
        reorthonormalize_every = 1, max_iterations = 3)
    @test (st_v1.f_calls, st_v1.g_calls) == (st_v0.f_calls, st_v0.g_calls)
end

@testset "GradientMethod in Ambient with a geodesic step, $T" for T in REAL_ELTYPES
    # `f(Y) = ⟨G₀, Y⟩` falls as `-3 sin 3α` along the negative canonical gradient at this start, and
    # as `-7 sin(√6 α)/√6` along the Euclidean one. Its minimum is minus the sum of the singular
    # values of `G₀`.
    Y₀ = StiefelManifold(T[1 0; 0 1; 0 0])
    G₀ = T[0 1; -1 0; -1 -2]
    linear = OptimizationProblem((Y, p) -> sum(p .* Y.A);
        gradient = (g, Y, p) -> (copyto!(g, p); nothing))
    geodesic(metric) = Ambient(; metric, retraction = Geodesic())
    fixed(α) = GeometricSolvers.Static(T(α))

    for (metric, f, stepnorm) in (
        (CanonicalMetric(), -3 * sin(0.3), 0.3),
        (EuclideanMetric(), -7 * sin(0.1 * sqrt(6)) / sqrt(6), 0.1 * sqrt(7)))
        rep = geodesic(metric)
        _, st = solve(
            linear, Y₀, GradientMethod(; linesearch = fixed(0.1), representation = rep),
            G₀; max_iterations = 1)
        @test st.f isa T && st.iterations == 1
        @test abs(st.f - f) ≤ 64 * eps(T)
        @test abs(st.stepnorm - stepnorm) ≤ 64 * eps(T)

        # the default search reads `slope` at its trials; no random number is drawn
        rng = Xoshiro(41)
        Y, st = solve(linear, Y₀, GradientMethod(; representation = rep), G₀; rng)
        @test rng == Xoshiro(41)
        @test Y isa StiefelManifold{T}
        @test st.code === SUCCESS && st.linesearch_failures == 0
        @test abs(st.f + 1 + sqrt(6)) ≤ (T === Float32 ? 1e-6 : 1e-12)

        # five fixed steps evaluate the start and each new point once
        _, st = solve(
            linear, Y₀, GradientMethod(; linesearch = fixed(0.05), representation = rep),
            G₀; max_iterations = 5)
        @test (st.iterations, st.f_calls, st.g_calls) == (5, 6, 6)

        # the projection of a drifted start
        _, st = solve(linear, StiefelManifold(T(1.001) .* Y₀.A),
            GradientMethod(; linesearch = fixed(0.05), representation = rep), G₀;
            reorthonormalize_every = 2, max_iterations = 2)
        @test st.iterations == 2 && st.drift ≤ 64 * eps(T)

        # a manifold of no dimension is at its solution
        for N in (3, 0)
            _, st = solve(linear, StiefelManifold(zeros(T, N, 0)),
                GradientMethod(; representation = rep), zeros(T, N, 0))
            @test st.code === SUCCESS && st.iterations == 0
        end
    end

    # The refusal of a Grassmann leaf comes before a call of `f`.
    calls = Ref(0)
    counted = OptimizationProblem((x, p) -> (calls[] += 1; zero(T));
        gradient = (g, x, p) -> (calls[] += 1; nothing))
    Z = rand(Xoshiro(42), GrassmannManifold{T}, 5, 2)
    for start in (Z, NetworkParameters((Y = Y₀, Z = Z)))
        @test_throws r"^ArgumentError: `Ambient` on `GrassmannManifold`" solve(
            counted, start,
            GradientMethod(; representation = geodesic(CanonicalMetric())))
    end
    @test calls[] == 0
end
