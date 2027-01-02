# The step-size rules of the training loop, `StochasticPolyak` and `StochasticArmijo`: the step that each
# takes, its evaluations, the steps that are refused, every method and leaf, and the saved state.

using GeometricOptimizers
using GeometricOptimizers: Ambient, GeometricSolvers, Lift, MAXITERS, NONFINITE,
                           _method_αmax, _move!!, _schedule, direction!!, epoch_number,
                           evaluate!!, export_state,
                           import_state!!, slope, step!!
using LinearAlgebra: norm
using Random: Xoshiro
using Test

include("../helpers/eltypes.jl")
include("../helpers/allocations.jl")
include("../helpers/training_fixtures.jl")
include("../helpers/symplectic_points.jl")

const SP = StochasticPolyak
const SA = StochasticArmijo

const QUAD = OptimizationProblem((x, p) -> sum(abs2, x .- p) / 2;
    gradient = (g, x, p) -> (g .= x .- p; nothing))
const LIN = OptimizationProblem(
    (x, p) -> p * sum(x); gradient = (g, x, p) -> (g .= p; nothing))
# a batch `(L, c)` is a parabola with the curvature `L` and the minimiser `c`
const CURV = OptimizationProblem((x, p) -> p[1] * sum(abs2, x .- p[2]) / 2;
    gradient = (g, x, p) -> (g .= p[1] .* (x .- p[2]); nothing))
const SPHERE = OptimizationProblem((Y, p) -> 3 * Y.A[1] + 4 * Y.A[2] + p;
    gradient = (g, Y, p) -> (g[1] = 3; g[2] = 4; nothing))

iterate(opt) = opt.solver.state.x
function build(prob, x₀, p, rule; method = GradientMethod(), kw...)
    TrainingOptimizer(prob, x₀, method, p; step_size = rule, kw...)
end

function same(a::NamedTuple, b::NamedTuple)
    keys(a) == keys(b) && all(map(same, values(a), values(b)))
end
same(a, b) = typeof(a) === typeof(b) && isequal(a, b)

@testset "the step of StochasticPolyak, $T" for T in REAL_ELTYPES
    for (rule, x) in ((SP(; α_max = 10), 2), (SP(; α_max = 10, c = 1), 1),
        (SP(; α_max = 1 // 4), 1 // 2), (SP(; α_max = 10, f_min = 1), 1),
        (SP(; α_max = 10, c = 1, f_min = -2), 2), (SP(; α_max = Inf), 2))
        opt = build(QUAD, zeros(T, 1), T(2), rule)
        status = step!!(opt, T(2))
        @test iterate(opt) == T[x] && iterate(opt) isa Vector{T}
        @test status isa GeometricOptimizers.OptimizationStatus{T}
        @test (status.f, status.gnorm, status.stepnorm) === (T(2), T(2), T(x))
        @test (status.code, status.iterations) === (MAXITERS, 1)
        @test (status.f_calls, status.g_calls, status.linesearch_failures) === (1, 1, 0)
    end
end

@testset "StochasticPolyak takes a step of length 0, $T" for T in REAL_ELTYPES
    # a loss at and below `f_min`
    for f_min in (2, 3)
        opt = build(QUAD, zeros(T, 1), T(2), SP(; α_max = 10, f_min))
        status = step!!(opt, T(2), 4)
        @test iterate(opt) == T[0]
        @test status.code === MAXITERS && status.iterations == 1 &&
              status.stepnorm === zero(T)
        @test epoch_number(opt) == 4
    end
    # a zero gradient above `f_min`
    flat = OptimizationProblem(
        (x, p) -> one(p); gradient = (g, x, p) -> (g .= 0; nothing))
    opt = build(flat, zeros(T, 1), one(T), SP(; α_max = Inf))
    status = step!!(opt, one(T))
    @test iterate(opt) == T[0]
    @test status.code === MAXITERS && status.iterations == 1 && status.stepnorm === zero(T)
    # the state of the method is updated
    opt = build(QUAD, zeros(T, 1), T(2), SP(; α_max = 10, f_min = 3);
        method = MomentumMethod(; α = 1 // 2))
    step!!(opt, T(2))
    @test iterate(opt) == T[0] && opt.solver.state.method_state.p == T[-2]
end

@testset "one step size from the norm over the whole tree, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem((x, p) -> 3 * sum(x.a) + 4 * sum(x.b) + p;
        gradient = (g, x, p) -> (g.a .= 3; g.b .= 4; nothing))
    x₀ = NetworkParameters((a = zeros(T, 1), b = zeros(T, 1)))
    for method in (GradientMethod(), CompositeMethod(GradientMethod(), GradientMethod()))
        opt = build(prob, x₀, T(25), SP(; α_max = 10, c = 1); method)
        status = step!!(opt, T(25))
        @test iterate(opt).a ≈ T[-3] rtol = 8 * eps(T)
        @test iterate(opt).b ≈ T[-4] rtol = 8 * eps(T)
        @test eltype(iterate(opt).a) === T
        @test status.stepnorm ≈ T(5) rtol = 8 * eps(T)
    end
end

@testset "both rules on a sphere, $T, $(nameof(typeof(representation)))" for T in REAL_ELTYPES,
    representation in (Lift(), Ambient())

    method = GradientMethod(; representation)
    # Cayley along `ξ = (0, -4)` reaches `((1 - t²) / (1 + t²), -2t / (1 + t²))` with `t = 2α`
    opt = build(SPHERE, StiefelManifold(T[1; 0;;]), T(13), SP(; α_max = 10, c = 1); method)
    step!!(opt, T(13))
    @test iterate(opt).A ≈ T[-3 // 5; -4 // 5;;] atol = 16 * eps(T)
    @test eltype(iterate(opt)) === T
    # the search starts at the geometric bound `2π / 4 = π / 2`, where `t = π`, and takes it
    opt = build(SPHERE, StiefelManifold(T[1; 0;;]), T(13), SA(; α_max = 10); method)
    status = step!!(opt, T(13))
    t = big(π)
    point = T[(1 - t^2) / (1 + t^2); -2t / (1 + t^2);;]
    @test point ≈ [-0.8160007; -0.5780510;;] atol = 1e-7
    @test iterate(opt).A ≈ point atol = 64 * eps(T)
    @test status.f_calls == 2 && status.linesearch_failures == 0
end

@testset "the cap of a method under both rules, $T" for T in REAL_ELTYPES
    x₀ = NetworkParameters((Y = StiefelManifold(T[1 0; 0 1; 0 0; 0 0]), b = zeros(T, 1)))
    G = (Y = T[0 0; 0 0; 3 0; 0 4], b = T[1])
    prob = OptimizationProblem((x, p) -> sum(x.Y.A .* p.Y) + sum(x.b .* p.b) + 78;
        gradient = (g, x, p) -> (g.Y .= p.Y; g.b .= p.b; nothing))
    method = CompositeMethod(FactoredStiefelAdam(), Adam(; δ = 0))
    tol = sqrt(eps(T))
    # `α = 78 / 26 = 3`, and the cap `1 / √2` shortens the step of `Y` alone
    opt = build(prob, x₀, G, SP(; α_max = 10, c = 1); method)
    step!!(opt, G)
    @test iterate(opt).Y.A[1, 1] ≈ T(7 // 9) atol = tol
    @test iterate(opt).b ≈ T[-3] atol = tol
    # one search has one step for all leaves, so the cap of `Y` is its ceiling
    opt = build(prob, x₀, G, SA(; α_max = 3); method)
    status = step!!(opt, G)
    @test iterate(opt).Y.A[1, 1] ≈ T(7 // 9) atol = tol
    # `FactoredStiefelAdam` keeps its denominators from zero by `√eps(T)`, so the two entries of its
    # direction are `1 - √eps(T)·(5/3, 5/4)`, and the cap is above `1 / √2` by `√eps(T)·1.03`
    @test iterate(opt).b≈[-1 / (norm(opt.solver.state.ξ.Y) + T(1e-8))] rtol=8 * eps(T)
    @test iterate(opt).b ≈ T[-1 / sqrt(T(2))] atol = 2 * tol
    @test status.f_calls == 2
end

@testset "a capped method with an unbounded or overflowing Polyak step, $T" for T in REAL_ELTYPES
    Y = StiefelManifold(T[1 0; 0 1; 0 0; 0 0])
    prob = OptimizationProblem((M, p) -> one(T) + p * M.A[3, 1];
        gradient = (g, M, p) -> (g .= 0; g[3, 1] = p; nothing))
    p_inf = T === Float32 ? T(1.0f-20) : T(1e-160)
    # `_polyak_step` overflows to `Inf`; a single capped method takes its capped step instead of `NONFINITE`
    for method in (FactoredStiefelAdam(), ScalarMomentAdam(; α_max = one(T)))
        opt = build(prob, Y, p_inf, SP(; α_max = Inf); method)
        status = step!!(opt, p_inf)
        @test status.code === MAXITERS && status.iterations == 1
        @test status.stepnorm > zero(T) && iterate(opt).A != Y.A
        cap = _method_αmax(opt.solver.state, opt.solver.method)
        @test isfinite(cap)
        @test status.stepnorm ≈ cap * norm(opt.solver.state.ξ) rtol = 8 * eps(T)
    end
    # a finite Polyak step large enough that `cap / α` underflows to `0` still takes the capped step
    f_big, p_small, α_cap = T === Float32 ? (1.0f13, 1.0f-12, 1.0f-10) :
                            (1e100, 1e-100, 1e-50)
    prob_big = OptimizationProblem((M, p) -> f_big + p * M.A[3, 1];
        gradient = (g, M, p) -> (g .= 0; g[3, 1] = p; nothing))
    opt_uf = build(prob_big, Y, p_small, SP(; α_max = Inf);
        method = ScalarMomentAdam(; α_max = α_cap))
    status_uf = step!!(opt_uf, p_small)
    @test status_uf.code === MAXITERS && status_uf.iterations == 1
    @test status_uf.stepnorm > zero(T) && iterate(opt_uf).A != Y.A
    cap_uf = _method_αmax(opt_uf.solver.state, opt_uf.solver.method)
    @test status_uf.stepnorm ≈ cap_uf * norm(opt_uf.solver.state.ξ) rtol = 8 * eps(T)
    # a composite tree where every leaf carries a finite cap also takes its capped step when `α == Inf`
    x₀ = NetworkParameters((Y = Y, v = zeros(T, 2)))
    prob_comp = OptimizationProblem((x, p) -> one(T) + p * x.Y.A[3, 1] + p * x.v[1];
        gradient = (g, x, p) -> (g.Y .= 0; g.Y[3, 1] = p; g.v .= 0; g.v[1] = p; nothing))
    opt_comp = build(prob_comp, x₀, p_inf, SP(; α_max = Inf);
        method = CompositeMethod(FactoredStiefelAdam(), ScalarMomentAdam(; α_max = one(T))))
    status_comp = step!!(opt_comp, p_inf)
    @test status_comp.code === MAXITERS && status_comp.iterations == 1
    @test status_comp.stepnorm > zero(T)
    @test iterate(opt_comp).Y.A != Y.A && iterate(opt_comp).v != zeros(T, 2)
end

@testset "the start of a search of StochasticArmijo and its growth, $T" for T in REAL_ELTYPES
    opt = build(CURV, zeros(T, 1), T[4, 2], SA(; α_max = 1))
    for (k, (p, x, values)) in enumerate((
        (T[4, 2], 2, 3), (T[4, 4], 4, 5), (T[1, 8], 8, 8)))
        status = step!!(opt, p)
        @test iterate(opt) ≈ T[x] rtol = 8 * eps(T)
        @test status.f_calls == values && status.g_calls == status.iterations == k
        @test status.code === MAXITERS && status.linesearch_failures == 0
    end
    @test iterate(opt) isa Vector{T}
    # the growth stays below `α_max`: the minimiser of the second batch needs `α = 4`
    opt = build(CURV, zeros(T, 1), T[4, 2], SA(; α_max = 1 // 2))
    for (p, x) in ((T[4, 2], 2), (T[1 // 4, 4], 9 // 4))
        step!!(opt, p)
        @test iterate(opt) ≈ T[x] rtol = 8 * eps(T)
    end
end

@testset "the option c of StochasticArmijo, $T" for T in REAL_ELTYPES
    # a step `α` on a parabola of curvature 1 passes where `α ≤ 2(1 - c)`, and a rejected one is halved
    # at least, which passes here
    for (c, α) in ((1 // 10, 3 // 2), (1 // 5, 3 // 2), (3 // 10, 3 // 4))
        opt = build(QUAD, zeros(T, 1), T(2), SA(; α_max = 3 // 2, c))
        status = step!!(opt, T(2))
        @test iterate(opt) ≈ T[2α] rtol = 8 * eps(T)
        @test status.f_calls == (α == 3 // 2 ? 2 : 3)
    end
end

@testset "a momentum that ascends takes a step of length 0, $T" for T in REAL_ELTYPES
    opt = build(LIN, zeros(T, 1), one(T), SA(; α_max = 1);
        method = MomentumMethod(; α = 1 // 2))
    # the momentum, in the sign of the gradient
    momentum() = only(opt.solver.state.method_state.p)
    for (p, x, m, failures, values) in ((1, -1, 1, 0, 2), (-1 // 4, -1, 1 // 4, 1, 3),
        (-1 // 4, -7 // 8, -1 // 8, 1, 5))
        iterations = opt.solver.state.iterations
        status = step!!(opt, T(p))
        @test status.code === MAXITERS && status.iterations == iterations + 1
        @test iterate(opt) == T[x]
        @test momentum() == T(m)
        @test status.linesearch_failures == failures && status.f_calls == values
        @test status.stepnorm == (m == 1 // 4 ? 0 : abs(T(m)))
    end
end

@testset "a search at the round-off floor, $T" for T in REAL_ELTYPES
    flat = OptimizationProblem((x, p) -> p + sum(abs2, x) / 2;
        gradient = (g, x, p) -> (g .= x; nothing))
    # no trial lowers the loss `1 + x² / 2` by a number that `T` can hold
    x₀ = sqrt(eps(T)) / 8
    opt = build(flat, [x₀], one(T), SA(; α_max = 300))
    status = step!!(opt, one(T))
    @test iterate(opt) == [x₀]
    @test status.code === MAXITERS && status.iterations == 1 && status.stepnorm === zero(T)
    @test status.linesearch_failures == 1
end

@testset "a last trial that keeps the loss is taken, $T" for T in REAL_ELTYPES
    # the gradient promises a decrease that the loss does not have
    constant = OptimizationProblem(
        (x, p) -> one(p); gradient = (g, x, p) -> (g .= p; nothing))
    opt = build(constant, zeros(T, 1), one(T), SA(; α_max = 1))
    status = step!!(opt, one(T))
    @test status.code === MAXITERS && status.linesearch_failures == 1
    @test zero(T) < status.stepnorm < sqrt(eps(T))
    @test iterate(opt) == [-status.stepnorm]
    # the start of the next search is not that step: it starts at 1 and accepts it at once
    values = status.f_calls
    opt2 = import_state!!(build(LIN, zeros(T, 1), one(T), SA(; α_max = 1)), export_state(opt))
    status = step!!(opt2, one(T))
    @test status.f_calls == values + 2 && status.stepnorm === one(T)
end

@testset "a trial that is not finite, $T" for T in REAL_ELTYPES
    barrier = OptimizationProblem((x, p) -> x[1] > 0 ? x[1] - log(x[1]) : p;
        gradient = (g, x, p) -> (g .= 1 .- 1 ./ x; nothing))
    for v in (T(Inf), T(NaN))
        opt = build(barrier, T[3], v, SA(; α_max = 10))
        status = step!!(opt, v)
        @test 0 < only(iterate(opt)) < 3
        @test status.f_calls == 3 && status.code === MAXITERS
        @test status.linesearch_failures == 0
    end
    opt = build(barrier, T[3], -T(Inf), SA(; α_max = 10))
    status = step!!(opt, -T(Inf), 2)
    @test status.code === NONFINITE && iterate(opt) == T[3]
    @test status.iterations == 0 && epoch_number(opt) == 0 &&
          status.linesearch_failures == 1

    # every trial is `NaN`, and the next search starts at `α_max` again
    only_start = OptimizationProblem((x, p) -> x[1] == 0 ? one(p) : p;
        gradient = (g, x, p) -> (g .= 1; nothing))
    opt = build(only_start, zeros(T, 1), one(T), SA(; α_max = 1))
    status = step!!(opt, T(NaN))
    @test status.code === NONFINITE && status.iterations == 0 && iterate(opt) == T[0]
    @test status.linesearch_failures == 1
    values = status.f_calls
    status = step!!(opt, zero(T))
    @test status.code === MAXITERS && status.iterations == 1
    @test iterate(opt) == T[-1] && status.f_calls == values + 2
end

@testset "a slope that is not finite, $T" for T in REAL_ELTYPES
    # the norm of the gradient is finite, and its square is not
    p = T === Float32 ? T(1.0f30) : T(1e200)
    opt = build(LIN, zeros(T, 1), p, SA(; α_max = 1); method = MomentumMethod())
    status = step!!(opt, p, 3)
    @test status.code === NONFINITE && isfinite(status.gnorm)
    @test status.f_calls == 1 && status.iterations == 0 && status.linesearch_failures == 1
    @test iterate(opt) == opt.solver.state.method_state.p == T[0] && epoch_number(opt) == 0
end

@testset "an accepted step to a point that is not finite, $T" for T in REAL_ELTYPES
    # the value at each evaluation of a step from `-floatmax(T)`: the search rejects its first trial and
    # accepts the second, and both are at `-Inf`
    values, calls = T[0, 1, -floatmax(T) / 2], Ref(0)
    prob = OptimizationProblem((x, p) -> values[calls[] += 1];
        gradient = (g, x, p) -> (g .= 1; nothing))
    α_max = floatmax(T) / 64
    opt = build(prob, [-floatmax(T)], one(T), SA(; α_max))
    status = step!!(opt, one(T))
    @test status.code === NONFINITE && status.f_calls == 3 && status.iterations == 0
    @test status.linesearch_failures == 0 && iterate(opt) == [-floatmax(T)]
    # the start of the next search stays
    @test export_state(opt).step_size.α === α_max
end

@testset "a bad batch changes nothing for the next one, $T" for T in REAL_ELTYPES
    # a batch `(c, x̄)`: the loss throws away from `x̄` where `x̄` is a number
    f(x, p) = isnan(p[2]) || x[1] == p[2] ? sum(abs2, x .- p[1]) / 2 :
              error("no such trial")
    prob = OptimizationProblem(f; gradient = (g, x, p) -> (g .= x .- p[1]; nothing))
    good(c) = T[c, NaN]
    for method in (GradientMethod(), MomentumMethod(; α = 1 // 2), Adam())
        for fail in (opt -> @test(step!!(opt, good(NaN), 2).code === NONFINITE),
            opt -> @test_throws(r"^no such trial",
            step!!(opt, T[3, only(iterate(opt))], 2)))
            opt, twin = (build(prob, zeros(T, 1), good(2), SA(; α_max = 10); method)
            for _ in 1:2)
            s, t = step!!(opt, good(2), 1), step!!(twin, good(2), 1)
            @test s === t && 0 < s.stepnorm
            before = export_state(opt)
            fail(opt)
            after = export_state(opt)
            # the counts of the evaluations alone go on
            @test same(merge(after, (; before.f_calls, before.g_calls)), before)
            values = after.f_calls
            s, t₃ = step!!(opt, good(5), 2), step!!(twin, good(5), 2)
            @test s.f_calls - values == t₃.f_calls - t.f_calls
            @test iterate(opt) == iterate(twin) &&
                  epoch_number(opt) == epoch_number(twin) == 2
            @test s.iterations == 2
        end
    end
    # the first search accepts a step well below `α_max`, so a reset start costs a value
    opt = build(QUAD, zeros(T, 1), T(2), SA(; α_max = 10))
    @test step!!(opt, T(2)).f_calls == 3
    step!!(opt, T(NaN))
    @test step!!(opt, T(3)).f_calls == 3 + 1 + 2
end

@testset "an edit before a bad batch is treated first, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem((Y, p) -> sum(abs2, Y.A .- p) / 2;
        gradient = (g, Y, p) -> (g .= Y.A .- p; nothing))
    C = T.(randn(Xoshiro(2), 5, 2))
    for rule in (SP(; α_max = 0.1), SA(; α_max = 0.1))
        opt = build(prob, rand(Xoshiro(1), StiefelManifold{T}, 5, 2), C, rule;
            method = Adam(), rng = Xoshiro(3))
        foreach(_ -> step!!(opt, C), 1:3)
        iterate(opt).A .*= -1
        edited = copy(iterate(opt).A)
        @test step!!(opt, T(NaN) .* C).code === NONFINITE
        @test iterate(opt).A == edited && opt.solver.state.method_state.t == 0
        @test step!!(opt, C).iterations == 4
    end
end

@testset "the evaluations of k steps, $T" for T in REAL_ELTYPES
    calls = [0, 0, 0]
    f(x, p) = (calls[1] += 1; sum(abs2, x .- p) / 2)
    g!(g, x, p) = (calls[2] += 1; g .= x .- p; nothing)
    fg!(g, x, p) = (calls[3] += 1; g .= x .- p; sum(abs2, x .- p) / 2)
    for (rule, trials) in ((SP(; α_max = 10), 0), (SA(; α_max = 1), 10)),
        (kw, expected) in (((; gradient = g!), [10 + trials, 10, 0]),
            ((; value_and_gradient = fg!), [trials, 0, 10]),
            ((; gradient = g!, value_and_gradient = fg!), [trials, 0, 10]))

        calls .= 0
        opt = build(OptimizationProblem(f; kw...), zeros(T, 3), zero(T), rule)
        @test calls == [0, 0, 0]
        for k in 1:10
            status = step!!(opt, T(k))
            @test status.g_calls == status.iterations == k
            # the search accepts its start, which is the minimiser
            @test status.f_calls == (trials == 0 ? k : 2k)
        end
        @test calls == expected
    end
end

@testset "the epoch is checked and stored, and no rule reads it, $T" for T in REAL_ELTYPES
    for rule in (SP(; α_max = 10), SA(; α_max = 1))
        opt, twin = build(QUAD, zeros(T, 1), T(2), rule),
        build(QUAD, zeros(T, 1), T(2), rule)
        for (k, p) in enumerate((2, 5, 4))
            step!!(opt, T(p), 100k)
            step!!(twin, T(p))
            @test epoch_number(opt) == 100k && epoch_number(twin) == 0
            @test iterate(opt) == iterate(twin)
        end
        before = export_state(opt)
        for epoch in (0, -1, true)
            @test_throws r"^ArgumentError: the schedule index has to be a positive integer" step!!(
                opt, T(1), epoch)
        end
        @test_throws r"^ArgumentError: the parameters of this solver are of type" step!!(opt, "p")
        @test same(export_state(opt), before)
    end
end

const MIXED_METHODS = (
    "GradientMethod" => GradientMethod(), "MomentumMethod" => MomentumMethod(),
    "Adam" => Adam(), "AdamWithEuclideanDecay" => AdamWithEuclideanDecay(; λ = 0.2),
    "ScalarMomentAdam, Ambient" => ScalarMomentAdam(; representation = Ambient()),
    "ScalarMomentAdam, Lift" => ScalarMomentAdam(; representation = Lift()),
    "FactoredStiefelAdam and Adam" => CompositeMethod(FactoredStiefelAdam(), Adam()),
    "Adam and MomentumMethod" => CompositeMethod(Adam(), MomentumMethod()))

function mixed(::Type{T}, method, rule; seed = 11) where {T}
    build(MIXED, mixed_tree(T; seed), mixed_batch(T, 1), rule; method, rng = Xoshiro(3))
end

@testset "StochasticPolyak at its bound is a fixed step size: $name, $T" for T in REAL_ELTYPES,
    (name, method) in MIXED_METHODS

    opt, fixed = mixed(T, method, SP(; α_max = 1e-3)), mixed(T, method, 1e-3)
    for k in 1:10
        batch = mixed_batch(T, k)
        @test step!!(opt, batch) === step!!(fixed, batch)
        @test host_leaves(iterate(opt)) == host_leaves(iterate(fixed))
    end
    @test same(export_state(opt), export_state(fixed))
end

# Step `opt` on `batch`, and hold the step against the Armijo test with the loss of this batch and the
# slope of this direction, which a copy of `opt` gives.
function check_armijo_step(opt, loss, batch, c)
    T = typeof(opt.solver.state.f)
    twin = deepcopy(opt)
    twin.solver.p = batch
    evaluate!!(twin.solver)
    direction!!(twin.solver.state, twin.solver.method)
    (; geo, pt, ξ, g) = twin.solver.state
    d = slope(geo, pt, ξ, zero(T), pt, g)
    (; f_calls, linesearch_failures) = opt.solver.state
    start = min(opt.search_start, _method_αmax(twin.solver.state, twin.solver.method))
    status = step!!(opt, batch)
    after = loss(iterate(opt), batch)
    @test status.code === MAXITERS && after isa T
    @test after ≤ status.f
    if status.linesearch_failures == linesearch_failures
        α = export_state(opt).step_size.α
        @test after ≤ status.f + c * α * d + 8 * eps(T) * abs(status.f)
        @test status.f_calls ≥ f_calls + 2
        if 2α ≤ start
            # the search halved its step, so the trial before the accepted one fails the test
            _move!!(twin.solver.state, twin.solver.method, 2α)
            @test loss(iterate(twin), batch) >
                  status.f + 2c * α * d - 8 * eps(T) * abs(status.f)
        end
    end
    # a search evaluates where the direction descends, and nowhere else
    @test (d < 0) == (status.f_calls > f_calls + 1)
    status
end

@testset "StochasticArmijo lowers the loss of each batch: $name, $T" for T in REAL_ELTYPES,
    (name, method) in MIXED_METHODS

    # the loss has the curvature 1, so `c = 9 / 10` rejects most steps near `α_max`, and a search with
    # another slope stops at a step that is too long or too short
    for c in (1 // 10, 9 // 10)
        opt = mixed(T, method, SA(; α_max = 1, c))
        steps = 0
        for k in 1:10
            status = check_armijo_step(opt, mixed_loss, mixed_batch(T, k), T(c))
            steps += status.stepnorm > 0
        end
        @test steps ≥ 5
        Y = iterate(opt).L1.Y
        @test Y isa StiefelManifold{T} && norm(Y.A' * Y.A - [1 0; 0 1]) ≤ 64 * eps(T)
    end
end

# `FactoredStiefelAdam` steps a Stiefel leaf alone, so the other manifolds have another method.
struct SectionSplit <: GeometricOptimizers.AbstractCompositeMethod end
GeometricOptimizers.leafmethod(::SectionSplit, ::StiefelManifold) = FactoredStiefelAdam()
GeometricOptimizers.leafmethod(::SectionSplit, ::AbstractMatrix) = ScalarMomentAdam()
GeometricOptimizers.leafmethod(::SectionSplit, ::AbstractVector) = Adam()

@testset "both rules on a symplectic leaf: $(nameof(typeof(method))), $T" for T in REAL_ELTYPES,
    method in (GradientMethod(), MomentumMethod(), Adam(), ScalarMomentAdam(), SectionSplit())

    rng = Xoshiro(5)
    U = SymplecticStiefelManifold(T.(conditioned_point(rng, Float64, 6, 2).A))
    Y = rand(rng, StiefelManifold{T}, 6, 2)
    x₀ = NetworkParameters((; U, Y, b = T.(randn(rng, 3))))
    draw(A) = T.(A .+ randn(rng, size(A)...) ./ 10)
    batches = [(; U = draw(U.A), Y = draw(Y.A), b = draw(x₀.b)) for _ in 1:10]
    loss(x, p) = (sum(abs2, x.U.A .- p.U) + sum(abs2, x.Y.A .- p.Y) +
                  sum(abs2, x.b .- p.b)) / 2
    gradient!(g, x, p) = (
        g.U .= x.U.A .- p.U; g.Y .= x.Y.A .- p.Y; g.b .= x.b .- p.b; nothing)
    prob = OptimizationProblem(loss; gradient = gradient!)
    kw = (; method, rng = Xoshiro(3))

    opt = build(prob, x₀, batches[1], SA(; α_max = 1 // 10); kw...)
    steps = count(p -> check_armijo_step(opt, loss, p, 1 / T(10)).stepnorm > 0, batches)
    @test steps ≥ 5
    @test iterate(opt).U isa SymplecticStiefelManifold{T}
    @test step!!(opt, batches[1]).drift ≤ 1e3 * eps(T)

    polyak = build(prob, x₀, batches[1], SP(; α_max = 1e-3); method, rng = Xoshiro(3))
    fixed = build(prob, x₀, batches[1], 1e-3; method, rng = Xoshiro(3))
    for p in batches
        @test step!!(polyak, p) === step!!(fixed, p)
    end
    @test same(export_state(polyak), export_state(fixed))
end

# 20 batches of 4 rows of a least-squares problem in 8 unknowns with an exact solution, and the loss
# scaled by `s`.
function least_squares(::Type{T}; s = one(T)) where {T}
    rng = Xoshiro(1)
    solution = randn(rng, 8)
    batches = map(1:20) do _
        A = randn(rng, 4, 8)
        (; A = T.(A), y = T.(A * solution))
    end
    prob = OptimizationProblem((x, p) -> s * sum(abs2, p.A * x .- p.y) / 2;
        gradient = (g, x, p) -> (g .= s .* (p.A' * (p.A * x .- p.y)); nothing))
    prob, batches, T.(solution)
end

@testset "400 steps on an interpolating least-squares problem, $T" for T in REAL_ELTYPES,
    rule in (SP(; α_max = 10), SA(; α_max = 1))

    prob, batches, solution = least_squares(T)
    opt = build(prob, zeros(T, 8), batches[1], rule)
    for _ in 1:20, p in batches

        step!!(opt, p)
    end
    @test iterate(opt) isa Vector{T} && opt.solver.state.iterations == 400
    @test norm(iterate(opt) - solution) ≤ sqrt(eps(T)) * norm(solution)
end

@testset "the scale of the loss, $T" for T in REAL_ELTYPES, rule in (SP, SA)

    function run(s)
        prob, batches, _ = least_squares(T; s = T(s))
        opt = build(prob, zeros(T, 8), batches[1], rule(; α_max = 10 / s))
        foreach(p -> step!!(opt, p), batches[1:10])
        (; x = iterate(opt), opt.solver.state.f_calls, opt.solver.state.linesearch_failures)
    end
    reference = run(1)
    for s in (3e-8, 3e8)
        scaled = run(s)
        @test norm(scaled.x - reference.x) ≤ 64 * eps(T) * norm(reference.x)
        @test scaled.f_calls == reference.f_calls
        @test scaled.linesearch_failures == reference.linesearch_failures
    end
end

@testset "10 steps equal 5, a save and 5: $(nameof(typeof(method))), $T" for T in REAL_ELTYPES,
    (method, rule) in ((GradientMethod(), SA(; α_max = 10)),
        (CompositeMethod(FactoredStiefelAdam(), Adam()), SA(; α_max = 10)),
        (MomentumMethod(), SA(; α_max = 10)), (Adam(), SP(; α_max = 1e-2)))

    run!(opt, steps) = foreach(k -> step!!(opt, mixed_batch(T, k)), steps)
    whole, half, other = (mixed(T, method, rule; seed) for seed in (11, 11, 12))
    run!(whole, 1:10)
    run!(half, 1:5)
    run!(other, 1:2)
    s = export_state(half)
    if rule isa SA
        @test keys(s) == (:x, :method, :iterations, :epoch, :f_calls, :g_calls, :step_size)
        @test s.step_size isa @NamedTuple{α::T, linesearch_failures::Int}
        # the next search does not start at `α_max`, where a new optimizer starts
        @test 0 < s.step_size.α < 10
    else
        @test keys(s) == (:x, :method, :iterations, :epoch, :f_calls, :g_calls)
    end
    @test import_state!!(other, s) === other
    @test same(export_state(other), s)
    run!(other, 6:10)
    @test host_leaves(iterate(other)) == host_leaves(iterate(whole))
    @test same(export_state(other), export_state(whole))
    a, b = (step!!(opt, mixed_batch(T, 11)) for opt in (other, whole))
    @test a === b
end

@testset "the saved state holds the failed searches, $T" for T in REAL_ELTYPES
    method = MomentumMethod(; α = 1 // 2)
    opt = build(LIN, zeros(T, 1), one(T), SA(; α_max = 1 // 2); method)
    step!!(opt, one(T))
    step!!(opt, T(-1 // 4))
    s = export_state(opt)
    @test s.step_size === (; α = T(1 // 2), linesearch_failures = 1)
    other = import_state!!(build(LIN, zeros(T, 1), one(T), SA(; α_max = 1 // 2); method), s)
    @test step!!(other, T(-1 // 4)) === step!!(opt, T(-1 // 4))
end

@testset "the state of another rule is refused, $T" for T in REAL_ELTYPES
    other = T === Float32 ? Float64 : Float32
    message(opt, s) =
        try
            import_state!!(opt, s)
            "accepted"
        catch e
            e isa ArgumentError ? e.msg : rethrow()
        end
    rules = (; polyak = SP(; α_max = 1), armijo = SA(; α_max = 1), fixed = 1)
    opts = map(rule -> build(QUAD, zeros(T, 2), T(2), rule), rules)
    foreach(opt -> step!!(opt, T(2)), opts)
    before = map(export_state, opts)
    moved = map(s -> merge(s, (; x = s.x .+ 1, iterations = 9)), before)
    for (into, from) in ((:polyak, :armijo), (:fixed, :armijo), (:armijo, :polyak),
        (:armijo, :fixed))
        @test occursin("the exported state has the keys", message(opts[into], moved[from]))
        @test same(export_state(opts[into]), before[into])
    end
    for step_size in ((; α = one(T)), (; α = one(other), linesearch_failures = 0),
        (; α = one(T), linesearch_failures = 0.0), one(T))
        s = merge(moved.armijo, (; step_size))
        @test occursin("the entry `step_size", message(opts.armijo, s))
        @test same(export_state(opts.armijo), before.armijo)
    end
    # a schedule and `StochasticPolyak` save one layout
    @test message(opts.polyak, before.fixed) == "accepted"
end

@testset "an empty and a one-element start, $T" for T in REAL_ELTYPES
    for (rule, failures) in ((SP(; α_max = 1), 0), (SA(; α_max = 1), 1))
        opt = build(QUAD, T[], one(T), rule)
        status = step!!(opt, one(T))
        @test isempty(iterate(opt)) && status.code === MAXITERS
        @test status.iterations == 1 && status.stepnorm === zero(T)
        @test status.linesearch_failures == failures

        opt = build(QUAD, zeros(T, 1), one(T), rule)
        @test step!!(opt, one(T)).stepnorm === one(T) && iterate(opt) == T[1]
    end
end

@testset "what the rules refuse" begin
    for (α_max, phrase) in ((0, "α_max must be positive"), (-1, "α_max must be positive"),
        (NaN, "α_max must be positive"), (-Inf, "α_max must be positive"))
        @test_throws Regex("^ArgumentError: .*$phrase") SP(; α_max)
    end
    for α_max in (0, -1, NaN, Inf, -Inf)
        @test_throws r"^ArgumentError: .*α_max must be finite and positive" SA(; α_max)
    end
    for c in (0, -1, NaN, Inf)
        @test_throws r"^ArgumentError: .*c must be finite and positive" SP(; α_max = 1, c)
    end
    for c in (0, 1, -1, NaN, Inf)
        @test_throws r"^ArgumentError: .*c must satisfy 0 < c < 1" SA(; α_max = 1, c)
    end
    for f_min in (NaN, Inf, -Inf)
        @test_throws r"^ArgumentError: .*f_min must be finite" SP(; α_max = 1, f_min)
    end
    for rule in (SP, SA), value in (true, false)

        @test_throws r"^ArgumentError: α_max must be a real number, not a Bool" rule(;
            α_max = value)
        @test_throws r"^ArgumentError: c must be a real number, not a Bool" rule(;
            α_max = 1, c = value)
        @test_throws r"^ArgumentError: f_min must be a real number, not a Bool" SP(;
            α_max = 1, f_min = value)
    end
    for rule in (SP, SA)
        @test_throws r"^UndefKeywordError: keyword argument `α_max` not assigned" rule()
    end
    @test_throws r"^MethodError: .*unsupported keyword argument \"f_min\""s SA(;
        α_max = 1, f_min = 0)
end

@testset "what the rules refuse in the element type of the iterate" begin
    for (rule, phrase) in ((SP(; α_max = 1e50), "α_max = 1.0e50 is Inf in Float32"),
        (SP(; α_max = 1e-60), "α_max = 1.0e-60 is 0.0 in Float32"),
        (SP(; α_max = 1, c = 1e50), "c = 1.0e50 is Inf in Float32"),
        (SP(; α_max = 1, c = 1e-60), "c = 1.0e-60 is 0.0 in Float32"),
        (SP(; α_max = 1, f_min = -1e50), "f_min = -1.0e50 is -Inf in Float32"),
        (SA(; α_max = 1e50), "α_max = 1.0e50 is Inf in Float32"),
        (SA(; α_max = 1, c = 1e-60), "c = 1.0e-60 is 0.0 in Float32"),
        (SA(; α_max = 1, c = 1 - 1e-12), "c = 0.999999999999 is 1.0 in Float32"))
        @test_throws Regex("^ArgumentError: .*$phrase") build(
            QUAD, zeros(Float32, 1), 1.0f0, rule)
        @test build(QUAD, zeros(Float64, 1), 1.0, rule) isa
              GeometricOptimizers.TrainingSolver
    end
end

@testset "a rule in the element type of the iterate, $T" for T in REAL_ELTYPES
    @test _schedule(T, SP(; α_max = 3)) ===
          SP(; α_max = T(3), c = T(1 // 2), f_min = T(0))
    @test _schedule(T, SP(; α_max = Inf)).α_max === T(Inf)
    @test _schedule(T, SA(; α_max = 3)) === SA(; α_max = T(3), c = T(1 // 10))
    for rule in (SP(; α_max = T(3)), SA(; α_max = 3), SP(; α_max = 1 // 3, c = 1, f_min = 0),
        _schedule(T, SP(; α_max = big"0.1")), _schedule(T, SA(; α_max = big"0.1")))
        @test isbits(rule)
    end
    # neither is a schedule: it has no step size at an index
    @test !applicable(SP(; α_max = 1), 1) && !applicable(SA(; α_max = 1), 1)
end

@testset "a rule is no line search of a method" begin
    for rule in (SP(; α_max = 1), SA(; α_max = 1))
        @test_throws r"^ArgumentError: `linesearch` is a line search of GeometricSolvers" GradientMethod(;
            linesearch = rule)
    end
end

@testset "a step with a rule is inferred, $T" for T in REAL_ELTYPES,
    rule in (SP(; α_max = 10), SA(; α_max = 1))

    for method in (GradientMethod(), Adam())
        opt = build(QUAD, zeros(T, 3), one(T), rule; method)
        @test @inferred(step!!(opt, one(T))) isa GeometricOptimizers.OptimizationStatus{T}
        @test @inferred(step!!(opt, one(T), 1)) isa
              GeometricOptimizers.OptimizationStatus{T}
    end
    batch = mixed_batch(T, 1)
    for method in (CompositeMethod(FactoredStiefelAdam(), Adam()),
        CompositeMethod(ScalarMomentAdam(; representation = Lift()), MomentumMethod()))
        opt = mixed(T, method, rule)
        @test @inferred(step!!(opt, batch)) isa GeometricOptimizers.OptimizationStatus{T}
    end
end

# Two batches with minimisers that `Adam` does not reach, so that every step descends and a search has
# trials.
two_steps!!(opt, p, q) = (step!!(opt, p); step!!(opt, q))

@testset "a step with a rule on a vector allocates nothing, $T" for T in REAL_ELTYPES
    f(x, p) = (s = zero(eltype(x)); for xᵢ in x
            s += abs2(xᵢ - p) / 2
        end; s)
    prob = OptimizationProblem(f; gradient = (g, x, p) -> (g .= x .- p; nothing))
    for n in (100, 10000), method in (GradientMethod(), Adam()),
        rule in (SP(; α_max = 10), SA(; α_max = 3))

        opt = build(prob, zeros(T, n), one(T), rule; method)
        @test min_allocated(two_steps!!, opt, T(1000), T(1100)) == 0
        (; f_calls, iterations) = opt.solver.state
        @test rule isa SP ? f_calls == iterations : f_calls ≥ 2 * iterations
    end
    @test min_allocated(collect, zeros(T, 100)) > 0
end
