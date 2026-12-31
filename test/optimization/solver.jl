# `init`, `solve`, `solve!` and `step!!` of an `OptimizationProblem`: the entry points, the refused starts
# and arguments, the stop tests, and a caller's loop.

using CommonSolve: CommonSolve
using GeometricOptimizers
using GeometricOptimizers: Ambient, GeometricSolvers, Lift, MAXITERS, NONFINITE,
                           OptimizationOptions, STALLED, SUCCESS, step!!
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using LinearAlgebra: Diagonal, I, norm, tr
using NeuralNetworkParameters: NetworkParameters
using Random: Random, Xoshiro
using Test

include("../helpers/eltypes.jl")
include("../helpers/allocations.jl")
include("../helpers/jlarray_cholesky.jl")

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
    # Empty trees, mixed backends (mixed eltypes are refused by NetworkParameters itself and by _check_tree_leaf)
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
    for bad_tree in (
        NetworkParameters((a = JLArray(Float64[1, 2]), b = Float64[1, 2])),
        NetworkParameters((a = StiefelManifold(JLArray(copy(Y_st.A))), b = Float64[1, 2])))
        for entry in (init, solve)
            @test_throws r"^ArgumentError: mixed backends in `NetworkParameters` start:" entry(
                prob, bad_tree, GradientMethod())
        end
    end
    # AutoForwardDiff() refused on GPU manifolds and on NetworkParameters trees
    prob_ad = OptimizationProblem((x, p) -> 0.0)
    for bad_ad in (
        StiefelManifold(JLArray(copy(Y_st.A))),
        GrassmannManifold(JLArray(copy(Y_st.A))),
        NetworkParameters((a = [1.0, 2.0],)),
        NetworkParameters((Y = Y_st, v = [1.0, 2.0])))
        @test_throws r"^ArgumentError: .*keyword `gradient`"s init(prob_ad, bad_ad, GradientMethod())
    end
    # MU1: old-core Optimizer refuses GradientMethod with non-nothing representation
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
    # section invariance, and CPU AutoForwardDiff() (MU13)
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

                # solve!(solver, x, p) works and rejects bad_x without mutating
                Y_into = typeof(Y₀)(copy(Y₀.A))
                Y_out, st_into = solve!(solver, Y_into, p)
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

            # Section invariance (§V): two different rng seeds in Lift give matching iterates
            s_sec1 = init(prob_an, Y₀, GradientMethod(; representation = Lift()), p;
                rng = Xoshiro(1))
            s_sec2 = init(prob_an, Y₀, GradientMethod(; representation = Lift()), p;
                rng = Xoshiro(2))
            for _ in 1:5
                step!!(s_sec1)
                step!!(s_sec2)
                @test norm(s_sec1.state.x.A - s_sec2.state.x.A) ≤ 100 * eps(T)
            end

            # MU13: CPU AutoForwardDiff() matches analytic iterates within 100 * eps(T)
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
        @test solver.state.x.v == snap && bad_ps.wrong == v₀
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
end

@testset "Drift and periodic re-orthonormalisation (MU14-MU17), $T" for T in REAL_ELTYPES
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
            # MU14: status.drift reflects actual non-zero drift at start and with reorthonormalize_every = 0
            s0 = init(prob, x₀, method, p; reorthonormalize_every = 0, rng = Xoshiro(31))
            st0_1 = step!!(s0)
            st0_2 = step!!(s0)
            @test st0_1.drift > T(1e-4)
            @test st0_2.drift > T(1e-4)

            # MU15, MU16, MU17: reorthonormalize_every = 2 projects on step 2,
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
            # MU16: full section [Y λ] in Lift is orthonormal after projection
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
            # MU17: status.f and status.gnorm match the projected iterate to 100 * eps(T)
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

    # Rank-deficient matrix during reorthonormalize_every = 1 ends with NONFINITE
    # A zero second column with zero second target column stays identically zero after step 1,
    # while column 1 has non-zero gradient so step 1 runs and `_cholesky_qr2` fails deterministically
    Y_rank1 = StiefelManifold(hcat(Y_st_clean.A[:, 1], zeros(T, N)))
    C_rank1 = hcat(C_mat[:, 1], zeros(T, N))
    for rep in (Lift(), Ambient())
        _, st_fail = solve(OptimizationProblem(procrustes_f; gradient = procrustes_g!),
            Y_rank1, GradientMethod(; linesearch = fixed_ls, representation = rep), C_rank1;
            reorthonormalize_every = 1, max_iterations = 5, rng = Xoshiro(33))
        @test st_fail.code === NONFINITE
    end
end

@testset "JLArray manifold and tree solves under allowscalar(false), $T" for T in REAL_ELTYPES
    rng = Xoshiro(401)
    N, n = 6, 3
    C_h = T.(randn(rng, N, n))
    M_h = T.(randn(rng, N, N))
    M_h = (M_h + M_h') / 2
    Y_h = rand(rng, StiefelManifold{T}, N, n)
    Z_h = rand(rng, GrassmannManifold{T}, N, n)
    v_h = T[1, -2, 3]

    C_d = JLArray(copy(C_h))
    M_d = JLArray(copy(M_h))
    Y_d = StiefelManifold(JLArray(copy(Y_h.A)))
    Z_d = GrassmannManifold(JLArray(copy(Z_h.A)))
    v_d = JLArray(copy(v_h))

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

    method = GradientMethod(; representation = Lift(; retraction = Geodesic()))

    # Stiefel
    prob_st = OptimizationProblem(procrustes_f; gradient = procrustes_g!)
    Y_sol_h, _ = solve(prob_st, Y_h, method, C_h; rng = Xoshiro(41), max_iterations = 10)
    Y_sol_d, st_d = solve(prob_st, Y_d, method, C_d; rng = Xoshiro(41), max_iterations = 10)
    @test Y_sol_d.A isa JLArray{T, 2}
    @test norm(Array(Y_sol_d.A) - Y_sol_h.A) ≤ 1000 * eps(T)
    @test st_d.drift ≤ 100 * eps(T)

    # Grassmann with reorthonormalize_every = 2 on drifted start
    Z_drifted_d = GrassmannManifold(JLArray((one(T) + T(1e-3)) .* Z_h.A))
    prob_gr = OptimizationProblem(gr_f; gradient = gr_g!)
    Z_sol_d, st_gr = solve(prob_gr, Z_drifted_d,
        GradientMethod(; linesearch = GeometricSolvers.Static(T(1e-2)),
            representation = Lift(; retraction = Geodesic())),
        M_d; rng = Xoshiro(42), reorthonormalize_every = 2, max_iterations = 2)
    @test Z_sol_d.A isa JLArray{T, 2}
    @test st_gr.drift ≤ 100 * eps(T)

    # Tree
    ps_h = NetworkParameters((Y = Y_h, Z = Z_h, v = v_h))
    ps_d = NetworkParameters((Y = Y_d, Z = Z_d, v = v_d))
    prob_tr = OptimizationProblem(tree_f; gradient = tree_g!)
    ps_sol_h, _ = solve(prob_tr, ps_h, method, (C = C_h, M = M_h); rng = Xoshiro(43),
        max_iterations = 10)
    ps_sol_d, st_tr = solve(prob_tr, ps_d, method, (C = C_d, M = M_d); rng = Xoshiro(43),
        max_iterations = 10)
    @test ps_sol_d.Y.A isa JLArray{T, 2}
    @test ps_sol_d.Z.A isa JLArray{T, 2}
    @test ps_sol_d.v isa JLArray{T, 1}
    @test norm(Array(ps_sol_d.Y.A) - ps_sol_h.Y.A) ≤ 1000 * eps(T)
    @test norm(Array(ps_sol_d.Z.A) - ps_sol_h.Z.A) ≤ 1000 * eps(T)
    @test norm(Array(ps_sol_d.v) - ps_sol_h.v) ≤ 1000 * eps(T)
    @test st_tr.drift ≤ 100 * eps(T)
end
