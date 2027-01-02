# The evaluations of a solve: the objective once per step length along one direction from one iterate,
# the slope at `α = 0` from the gradient that the cache holds, and the value at the new iterate from
# the step that is taken. The user's own functions count the calls, and compare each point with the
# points before it.

using GeometricOptimizers
using GeometricOptimizers: cache, direction, increase_iteration_number!,
                           invalidate_latest_gradient!, iteration_number, linesearch,
                           linesearch_problem, solver_step!, status, trace, x_abschange
using JLArrays: JLArray, allowscalar
using LinearAlgebra: norm
using Random: Random, Xoshiro
using SimpleSolvers: SimpleSolvers, Backtracking, Bisection, Linesearch, LinesearchMethod,
                     Static, StrongWolfe
using Test

include("../helpers/standard_cells.jl")
include("../helpers/symplectic_points.jl")

# One solve from `x`, which it overwrites, with `f` and the gradient `g` counted. The global generator
# is seeded, because a `GlobalSection` completes its frame from it.
function counted_solve(x, f, g, method, ls; max_iterations, kw...)
    F, G = CountedObjective(f), CountedGradient(g)
    Random.seed!(1234)
    opt = Optimizer(x, F; ∇F! = G, algorithm = method, linesearch = ls, max_iterations,
        warn_iterations = 0, verbosity = 0, kw...)
    state = OptimizerState(method, x)
    result = solve!(x, state, opt)
    (; x, result, k = iteration_number(state),
        f_evals = F.primal, f_repeated = F.repeated,
        g_evals = G.calls)
end

function counted_solve(p::StandardProblem, method, ls, ::Type{T}; kw...) where {T}
    counted_solve(p.x₀(T), p.f(T), p.g(T), method, ls; kw...)
end

# The solves stop before the round-off floor of the objective, where two step lengths can round to one
# point on some processors.
@testset "The counts of $name, $(nameof(typeof(method))), $T" for name in (
        "rosenbrock2", "rayleigh_stiefel", "rayleigh_grassmann", "tree"),
    method in (GradientMethod(), BFGS(), DFP(), LBFGS()),
    T in REAL_ELTYPES
    s = counted_solve(standard_problem(name), method, Backtracking(T; expand = true), T;
        max_iterations = 8)
    @test s.k > 2
    @test s.f_evals > s.k
    @test s.f_repeated == 0
    @test s.g_evals == s.k + 1
    @test eltype(flat_storage(s.x)) == T
    @test minimum(s.result) isa T
end

# `GradientMethod` steps along the steepest descent, so its second search runs along the direction of
# the first one and finds every value known. A last step of length zero is the mark of that search.
@testset "A second search along the same direction, $T" for T in REAL_ELTYPES
    s = counted_solve(standard_problem("procrustes_stiefel"), GradientMethod(),
        Backtracking(T; expand = true), T; max_iterations = 200)
    @test s.k < 200
    @test x_abschange(status(s.result)) == 0
    @test s.f_repeated == 0
    @test s.g_evals == s.k + 1
    @test eltype(s.x) == T
end

# The first direction of `MomentumMethod` is the steepest descent, although the method replaces the
# direction for the second search.
@testset "A second search along an equal direction, $T" for T in REAL_ELTYPES
    # The start is the minimiser, and the gradient claims a descent, so the first search is rejected.
    s = counted_solve(T[1, 2], v -> 1 + sum(abs2, v .- T[1, 2]), v -> ones(T, 2),
        MomentumMethod(; α = 0.9), Backtracking(T); max_iterations = 1)
    @test s.f_evals > 3
    @test s.f_repeated == 0
    @test s.g_evals == 2
end

# The `j`-th value of the trace against the objective at the iterate of a second solve that stops
# after `j` iterations, and the value of the result against the last one.
function check_trace(p, method, ls, T, n)
    s = counted_solve(p, method, ls, T; max_iterations = n, store_trace = true)
    entries = trace(s.result)
    @test length(entries) == s.k > 1
    for j in 1:(s.k)
        x = counted_solve(p, method, ls, T; max_iterations = j).x
        @test entries[j].f isa T
        @test entries[j].f≈p.f(T)(x) rtol=8 * eps(T)
    end
    @test minimum(s.result)≈p.f(T)(s.x) rtol=8 * eps(T)
end

@testset "The trace, $(nameof(typeof(method))) $(nameof(typeof(ls(Float64)))), $T" for (method, ls) in (
        (BFGS(), T -> Backtracking(T; expand = true)), (BFGS(), T -> StrongWolfe(T)),
        (BFGS(), T -> Bisection(T)), (Adam(), T -> Static(T(1e-3)))),
    T in REAL_ELTYPES

    check_trace(standard_problem("rosenbrock10"), method, ls(T), T, 20)
end

@testset "A zero step, $T" for T in REAL_ELTYPES
    p = standard_problem("quadratic")
    s = counted_solve(p, BFGS(), StrongWolfe(T), T; max_iterations = 200)
    @test x_abschange(status(s.result)) == 0
    @test minimum(s.result) == p.f(T)(s.x)
    @test minimum(s.result) isa T
end

# A search is rejected early, and the second one takes a step along another direction.
@testset "A rejected search, $(nameof(typeof(method))), $T" for method in (
        MomentumMethod(; α = 0.9), Adam()),
    T in REAL_ELTYPES

    check_trace(
        standard_problem("rosenbrock2"), method, Backtracking(T; expand = true), T, 40)
end

@testset "A shortened direction, $(nameof(typeof(method))), $nonfinite, $T" for method in (
        GradientMethod(), BFGS()),
    nonfinite in (NaN, Inf),
    T in REAL_ELTYPES
    f(v) = v[1] ≤ 0 ? T(nonfinite) : 4 * v[1] - log(v[1]) + v[2]^2
    g(v) = T[4 - 1 / v[1], 2 * v[2]]
    ls = Backtracking(T; expand = true)
    # the first direction is `-(3, 2)`, and a quarter of it ends at `(1/4, 1/2)`
    first_step = counted_solve(T[1, 1], f, g, method, ls; max_iterations = 1)
    @test minimum(first_step.result)≈T(5 / 4 + log(4)) rtol=10 * eps(T)
    s = counted_solve(T[1, 1], f, g, method, ls; max_iterations = 200)
    @test minimum(s.result) isa T
    @test abs(minimum(s.result) - T(1 + log(4))) ≤ sqrt(eps(T))
    @test s.f_repeated == 0
    @test s.g_evals == s.k + 1
end

# Where the non-finite check finds no finite value, or makes no trial, no value is known at the unit
# step, and the search evaluates it.
@testset "No finite value in the non-finite check, nan_max_iterations = $n, $T" for n in (0, 1),
    T in REAL_ELTYPES

    f(v) = v[1] ≤ 0 ? T(NaN) : 4 * v[1] - log(v[1]) + v[2]^2
    g(v) = T[4 - 1 / v[1], 2 * v[2]]
    s = counted_solve(T[1, 1], f, g, GradientMethod(), Backtracking(T; expand = true);
        max_iterations = 5, nan_max_iterations = n)
    @test s.f_repeated == 0
    @test minimum(s.result) === f(s.x)
    @test minimum(s.result) < f(T[1, 1])
end

# A `Backtracking` that writes down the slopes at `α = 0` and `α = 1/2` that the search gets, and
# those of `fresh`, a problem built by hand on the same cache.
struct SlopeProbe{T, PT} <: LinesearchMethod{T}
    fresh::PT
    held::Vector{T}
    evaluated::Vector{T}
end
SlopeProbe(::Type{T}, fresh) where {T} = SlopeProbe{T, typeof(fresh)}(fresh, T[], T[])

function SimpleSolvers.solve_with_status(
        ls::Linesearch{T, <:SlopeProbe}, α::T, params) where {T}
    probe = ls.method
    for a in (zero(T), T(0.5))
        push!(probe.held, ls.problem.D(a, params))
        push!(probe.evaluated, probe.fresh.D(a, params))
    end
    SimpleSolvers.solve_with_status(
        Linesearch(ls.problem, Backtracking(T), ls.config), α, params)
end

# A strictly convex quadratic function of the stored entries.
const WEIGHTS = collect(range(0.5, 2.0; length = 40))
const SHIFT = randn(Xoshiro(5), 40)
function quadratic_of_entries(T)
    v -> sum(T.(WEIGHTS[eachindex(v)]) .* v .^ 2) / 2 +
         sum(T.(SHIFT[eachindex(v)]) .* v)
end
function quadratic_of_entries_gradient(T)
    v -> T.(WEIGHTS[eachindex(v)]) .* v .+ T.(SHIFT[eachindex(v)])
end

# The first two methods hold `global_rep` of the gradient, and `Adam` and `BFGS` hold `gradient_rep!`.
@testset "The slope of a search, $(nameof(typeof(method))), $manifold, $T" for method in (
        GradientMethod(), MomentumMethod(), Adam(), BFGS()),
    manifold in (:symplectic, :biorthogonal),
    T in REAL_ELTYPES

    # starts where the terms of the slope do not cancel, so that its relative error is of the order of
    # `eps(T)`; the entrywise direction of `Adam` can be nearly orthogonal to the gradient
    start() = manifold === :symplectic ? conditioned_point(Xoshiro(1), T, 10, 4) :
              rand(Xoshiro(1), BiorthogonalManifold{T}, 8, 2)
    f, g = quadratic_of_entries(T), quadratic_of_entries_gradient(T)

    x = start()
    # the section draws its frame from the global generator, and the direction of `Adam` depends on it
    Random.seed!(1234)
    typed = GeometricOptimizers.change_precision(T, method)
    F, G = CountedObjective(f), CountedGradient(g)
    objective = OptimizerProblem(F, G, x)
    c = GeometricOptimizers.OptimizerCache(typed, x)
    ∇F = GeometricOptimizers._riemannian_gradient(
        SimpleSolvers.GradientFunction(F, G, x), x)
    probe = SlopeProbe(T, linesearch_problem(objective, ∇F, c, Cayley()))
    opt = Optimizer(
        typed, objective, GeometricOptimizers.Hessian(typed, objective, x), c, probe;
        gradient = ∇F, max_iterations = 1, warn_iterations = 0, verbosity = 0)
    solve!(x, OptimizerState(typed, x), opt)
    @test first(probe.held) isa T
    @test first(probe.held) < 0
    @test probe.held[1]≈probe.evaluated[1] rtol=100 * eps(T)
    @test probe.held[2]≈probe.evaluated[2] rtol=100 * eps(T)
    @test !isapprox(probe.held[1], probe.held[2]; rtol = 0.01)

    s = counted_solve(start(), f, g, method, Backtracking(T); max_iterations = 30)
    @test s.g_evals == s.k + 1
    @test s.f_repeated == 0
    @test eltype(s.x) == T
end

# The caller may change the objective between two steps of its own loop. The held gradient belongs to the
# objective before the change, so the caller declares it stale. Without that, a step from the minimiser
# of the last objective has the direction zero, and each step length gives the start again.
@testset "An objective that changes between two steps, $(nameof(typeof(method))), stale = $stale, $T" for method in (
        GradientMethod(), BFGS()),
    stale in (true, false),
    T in REAL_ELTYPES
    c, points = Ref(zero(T)), Vector{T}[]
    f(v) = (push!(points, copy(v)); sum(abs2, v .- c[]))
    x = T[1.5, -2.5]
    opt = Optimizer(x, f; ∇F! = (h, v) -> (h .= 2 .* (v .- c[])), algorithm = method,
        linesearch = Backtracking(T; expand = true), verbosity = 0)
    state = OptimizerState(method, x)
    for k in 1:6
        c[] = k
        start = copy(x)
        empty!(points)
        stale && invalidate_latest_gradient!(cache(opt))
        increase_iteration_number!(state)
        solver_step!(x, state, opt)
        @test any(==(start), points)
        if stale && method isa GradientMethod
            @test count(==(start), points) == 1
            # the line minimiser of this objective is its minimiser
            @test x≈fill(T(k), 2) rtol=8 * eps(T)
        elseif method isa GradientMethod
            x == start || @test count(==(start), points) == 1
        end
        GeometricOptimizers.update!(state, opt, x)
    end
    @test eltype(x) == T
end

@testset "The same optimizer in two solves, $(nameof(typeof(method))), $T" for method in (
        GradientMethod(), BFGS(), MomentumMethod(; α = 0.9)),
    T in REAL_ELTYPES

    p = standard_problem("rosenbrock2")
    F, G = CountedObjective(p.f(T)), CountedGradient(p.g(T))
    options = (; ∇F! = G, algorithm = method, linesearch = Backtracking(T; expand = true),
        max_iterations = 20, warn_iterations = 0, verbosity = 0)
    used = Optimizer(p.x₀(T), F; options...)
    # the outcome of a solve from `start` with the counts of its own calls
    function outcome(opt, start)
        x = copy(start)
        F.primal = F.repeated = G.calls = 0
        empty!(F.seen)
        state = OptimizerState(method, x)
        r = solve!(x, state, opt)
        (x, minimum(r), iteration_number(state), F.primal, F.repeated, G.calls)
    end
    outcome(used, p.x₀(T))
    second = T[2, -1]
    @test outcome(used, second) == outcome(Optimizer(second, F; options...), second)
    @test eltype(first(outcome(used, second))) == T
end

# The search of an optimizer that takes no step evaluates every point, because the caller may move the
# cache between two calls.
@testset "The line search by hand after a step, $T" for T in REAL_ELTYPES
    calls, gradients = Ref(0), Ref(0)
    f(v) = (calls[] += 1; sum(abs2, v))
    x = T[1, 2]
    opt = Optimizer(x, f; ∇F! = (h, v) -> (gradients[] += 1; h .= 2 .* v),
        algorithm = GradientMethod(), linesearch = Backtracking(T), verbosity = 0)
    state = OptimizerState(GradientMethod(), x)
    solver_step!(x, state, opt)
    φ = linesearch(opt).problem
    y = T[3, 4]
    copyto!(direction(cache(opt)), T[-1, 0])
    calls[] = gradients[] = 0
    for _ in 1:2
        @test φ.F(zero(T), (x = y, state = state)) == 25
        @test φ.F(one(T), (x = y, state = state)) == 20
        @test φ.D(zero(T), (x = y, state = state)) == -6
    end
    @test (calls[], gradients[]) == (4, 2)
    # a closed record takes no value, so it does not grow outside a step
    known = length(opt.merit_record.steps)
    φ.F(T(0.5), (x = y, state = state))
    @test length(opt.merit_record.steps) == known
end

# The user's function may throw inside a step, here at the trial at `α = 1/2`. The search by hand after
# it evaluates every point, as after a step that ends.
@testset "The line search by hand after a step that throws, $T" for T in REAL_ELTYPES
    calls, limit = Ref(0), Ref(2)
    function f(v)
        calls[] += 1
        calls[] > limit[] && error("the limit of calls")
        sum(abs2, v)
    end
    x = T[1, 2]
    opt = Optimizer(x, f; ∇F! = (h, v) -> (h .= 2 .* v), algorithm = GradientMethod(),
        linesearch = Backtracking(T), verbosity = 0)
    state = OptimizerState(GradientMethod(), x)
    calls[] = 0
    @test_throws r"^the limit of calls" solver_step!(x, state, opt)
    @test x == T[1, 2]
    calls[], limit[] = 0, 10
    φ = linesearch(opt).problem
    @test φ.F(zero(T), (x = x, state = state)) === T(5)
    @test φ.F(one(T), (x = x, state = state)) === T(5)
    @test calls[] == 2
    @test solver_step!(x, state, opt) == zeros(T, 2)
end

# An objective of another type than the iterate: a fixed step reads no value, so it is taken, and the
# record converts no value, so it holds none. `solve!` needs the value and has no method for its type.
@testset "A value of another type, $T" for T in REAL_ELTYPES
    S = T === Float64 ? Float32 : Float64
    x = T[1, 2]
    opt = Optimizer(x, v -> S(sum(abs2, v)); ∇F! = (h, v) -> (h .= 2 .* v),
        algorithm = GradientMethod(), linesearch = Static(T(0.25)), verbosity = 0)
    state = OptimizerState(GradientMethod(), x)
    @test solver_step!(x, state, opt) == T[0.5, 1]
    @test eltype(x) == T
    @test isempty(opt.merit_record.values)
    @test_throws r"^MethodError: no method matching" solve!(x, state, opt)
end

@testset "A device array, $(nameof(typeof(method))), $T" for method in (BFGS(), GradientMethod()),
    T in REAL_ELTYPES

    allowscalar(false)
    gradients = Ref(0)
    x = JLArray(collect(T, 1:10))
    opt = Optimizer(x, v -> sum(abs2, v .- 1);
        ∇F! = (h, v) -> (gradients[] += 1; h .= 2 .* (v .- 1)), algorithm = method,
        linesearch = Backtracking(T; expand = true), max_iterations = 50,
        warn_iterations = 0, verbosity = 0)
    state = OptimizerState(method, x)
    solve!(x, state, opt)
    @test x isa JLArray{T}
    @test norm(Array(x) .- 1) ≤ sqrt(eps(T))
    @test gradients[] == iteration_number(state) + 1
end
