# 10-step oracle comparisons for first-order methods on the solve core against old-core
# `TrainingOptimizer` (`MomentumMethod`, `DirectMomentum`, `Adam`, `AdamWithEuclideanDecay`,
# `ScalarMomentAdam`, and `FactoredStiefelAdam`), and the step with the cap switched off by
# `α_max = Inf` in both cores.

using GeometricOptimizers
using GeometricOptimizers: Ambient, GeometricSolvers, Lift, step!!
using LinearAlgebra: Diagonal, norm, tr
using NeuralNetworkParameters: NetworkParameters
using Random: Xoshiro
using Test

include("../helpers/eltypes.jl")

function _oracle_wquad_f(x, p)
    s = zero(eltype(x))
    for i in eachindex(x, p)
        s += p[i] * x[i]^2 / 2
    end
    s
end
_oracle_wquad_g!(g, x, p) = (g .= p .* x; nothing)

_oracle_rayleigh_st_f(Y, p) = -tr(Y.A' * p[1] * Y.A * p[2])
_oracle_rayleigh_st_g!(g, Y, p) = (g .= -2 .* (p[1] * Y.A * p[2]); nothing)

_oracle_procrustes_f(Y, p) = sum(abs2, Y.A .- p) / 2
_oracle_procrustes_g!(g, Y, p) = (g .= Y.A .- p; nothing)

_oracle_rayleigh_gr_f(Y, p) = -tr(Y.A' * p * Y.A)
_oracle_rayleigh_gr_g!(g, Y, p) = (g .= -2 .* (p * Y.A); nothing)

function _oracle_mix_ywv_f(ps, p)
    _oracle_procrustes_f(ps.Y, p) + sum(abs2, ps.W) / 2 + sum(abs2, ps.v) / 2
end
function _oracle_mix_ywv_g!(g, ps, p)
    _oracle_procrustes_g!(g.Y, ps.Y, p)
    g.W .= ps.W
    g.v .= ps.v
    nothing
end

const OR_PROB_WQUAD = OptimizationProblem(_oracle_wquad_f; gradient = _oracle_wquad_g!)
const OR_PROB_RAY_ST = OptimizationProblem(
    _oracle_rayleigh_st_f; gradient = _oracle_rayleigh_st_g!)
const OR_PROB_RAY_GR = OptimizationProblem(
    _oracle_rayleigh_gr_f; gradient = _oracle_rayleigh_gr_g!)
const OR_PROB_MIX_YWV = OptimizationProblem(
    _oracle_mix_ywv_f; gradient = _oracle_mix_ywv_g!)

function _copy_lift_section!(old_sec::GlobalSection, new_pt::GlobalSection)
    copyto!(old_sec.λ, new_pt.λ)
    old_sec
end
_copy_lift_section!(old_sec, new_pt) = old_sec
function _copy_lift_section!(old_sec::NamedTuple, new_pt::NamedTuple)
    for k in keys(old_sec)
        _copy_lift_section!(getfield(old_sec, k), getfield(new_pt, k))
    end
    old_sec
end

function _make_oracle_fixtures(::Type{T}, N::Int, n::Int, seed::Int) where {T}
    rng = Xoshiro(seed)
    Q = rand(rng, StiefelManifold{T}, N, N).A
    M = Q * Diagonal(T.(1:N)) * Q'
    M = (M + M') / 2
    W = Diagonal(T.(n:-1:1))
    C = T.(randn(rng, N, n))
    Y_st = rand(rng, StiefelManifold{T}, N, n)
    Y_gr = rand(rng, GrassmannManifold{T}, N, n)
    (; M, W, C, Y_st, Y_gr)
end

@testset "MomentumMethod 10-step oracle match, $T" for T in REAL_ELTYPES
    fx = _make_oracle_fixtures(T, 6, 3, 201)
    η = T(1e-2)
    α = T(0.5)
    ls_core = GeometricSolvers.Static(η)

    # Vector
    x0_v = T[1.0, -2.0, 0.5, 3.0, -1.5, 2.5]
    d_v = T[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    s_new = init(OR_PROB_WQUAD, x0_v, MomentumMethod(; α, linesearch = ls_core), d_v)
    x_old = copy(x0_v)
    opt_old = TrainingOptimizer(x_old; algorithm = MomentumMethod(; α), linesearch = η)
    g_buf = similar(x_old)
    for _ in 1:10
        step!!(s_new)
        _oracle_wquad_g!(g_buf, x_old, d_v)
        optimization_step!(x_old, opt_old, g_buf)
        @test norm(s_new.state.x - x_old) ≤ 64 * eps(T) * max(one(T), norm(x_old))
    end
    @test s_new.state.f_calls == s_new.state.g_calls == 11

    # StiefelManifold and GrassmannManifold in Lift
    for (Y0, prob, p) in (
        (fx.Y_st, OR_PROB_RAY_ST, (fx.M, fx.W)),
        (fx.Y_gr, OR_PROB_RAY_GR, fx.M))
        s_m = init(
            prob, Y0, MomentumMethod(; α, linesearch = ls_core, representation = Lift()), p;
            rng = Xoshiro(11))
        Y_old = typeof(Y0)(copy(Y0.A))
        opt_m = TrainingOptimizer(Y_old; algorithm = MomentumMethod(; α), linesearch = η)
        _copy_lift_section!(GeometricOptimizers.section(opt_m.state), s_m.state.pt)
        g_m = similar(Y0.A)
        for _ in 1:10
            step!!(s_m)
            prob.gradient(g_m, Y_old, p)
            optimization_step!(Y_old, opt_m, g_m)
            @test norm(s_m.state.x.A - Y_old.A) ≤ 64 * eps(T) * max(one(T), norm(Y_old.A))
        end
    end

    # NetworkParameters tree in Lift
    W0 = T[1 -1 2; 0.5 2 -0.5]
    v0 = T[1.0, -2.0, 3.0]
    ps0 = NetworkParameters((Y = fx.Y_st, W = W0, v = v0))
    s_tr = init(
        OR_PROB_MIX_YWV, ps0,
        MomentumMethod(; α, linesearch = ls_core, representation = Lift()),
        fx.C; rng = Xoshiro(12))
    ps_old = NetworkParameters((
        Y = StiefelManifold(copy(fx.Y_st.A)), W = copy(W0), v = copy(v0)))
    opt_tr = TrainingOptimizer(ps_old; algorithm = MomentumMethod(; α), linesearch = η)
    _copy_lift_section!(GeometricOptimizers.section(opt_tr.state), s_tr.state.pt)
    g_tr = NetworkParameters((Y = similar(fx.Y_st.A), W = similar(W0), v = similar(v0)))
    for _ in 1:10
        step!!(s_tr)
        _oracle_mix_ywv_g!(g_tr, ps_old, fx.C)
        optimization_step!(ps_old, opt_tr, g_tr)
        @test norm(s_tr.state.x.Y.A - ps_old.Y.A) ≤
              64 * eps(T) * max(one(T), norm(ps_old.Y.A))
        @test norm(s_tr.state.x.W - ps_old.W) ≤ 64 * eps(T) * max(one(T), norm(ps_old.W))
        @test norm(s_tr.state.x.v - ps_old.v) ≤ 64 * eps(T) * max(one(T), norm(ps_old.v))
    end

    # DirectMomentum on Ambient (both metrics, both transports)
    p_st = (fx.M, fx.W)
    for metric in (CanonicalMetric(), EuclideanMetric()),
        tr in (ProjectionTransport(), DifferentiatedCayleyTransport())

        s_amb = init(OR_PROB_RAY_ST, fx.Y_st,
            MomentumMethod(; α, linesearch = ls_core,
                representation = Ambient(; metric, transport = tr)), p_st)
        Y_old = StiefelManifold(copy(fx.Y_st.A))
        opt_dm = TrainingOptimizer(Y_old;
            algorithm = DirectMomentum(; α, metric, transport = tr), linesearch = η)
        g_m = similar(fx.Y_st.A)
        for _ in 1:10
            step!!(s_amb)
            _oracle_rayleigh_st_g!(g_m, Y_old, p_st)
            optimization_step!(Y_old, opt_dm, g_m)
            @test norm(s_amb.state.x.A - Y_old.A) ≤ 64 * eps(T) * max(one(T), norm(Y_old.A))
        end
    end
end

@testset "Adam and AdamWithEuclideanDecay 10-step oracle match, $T" for T in REAL_ELTYPES
    fx = _make_oracle_fixtures(T, 6, 3, 301)
    η = T(1e-3)
    ls_core = GeometricSolvers.Static(η)
    ps_mix = NetworkParameters((Y = fx.Y_st, W = ones(T, 2, 2), v = T[1, 2]))

    x0_v = T[1.0, -2.0, 0.5, 3.0]
    d_v = T[1.0, 3.0, 2.0, 5.0]
    for (m_new, m_old) in (
        (Adam(; linesearch = ls_core), Adam()),
        (AdamWithEuclideanDecay(; λ = T(0.2), linesearch = ls_core),
        AdamWithEuclideanDecay(; λ = T(0.2))))
        s_new = init(OR_PROB_WQUAD, x0_v, m_new, d_v)
        x_old = copy(x0_v)
        opt_old = TrainingOptimizer(x_old; algorithm = m_old, linesearch = η)
        g_buf = similar(x_old)
        for _ in 1:10
            step!!(s_new)
            _oracle_wquad_g!(g_buf, x_old, d_v)
            optimization_step!(x_old, opt_old, g_buf)
            @test norm(s_new.state.x - x_old) ≤ 64 * eps(T) * max(one(T), norm(x_old))
        end
    end

    for (Y0, prob, p) in (
        (fx.Y_st, OR_PROB_RAY_ST, (fx.M, fx.W)),
        (fx.Y_gr, OR_PROB_RAY_GR, fx.M))
        s_new = init(prob, Y0, Adam(; linesearch = ls_core), p; rng = Xoshiro(31))
        Y_old = typeof(Y0)(copy(Y0.A))
        opt_old = TrainingOptimizer(Y_old; algorithm = Adam(), linesearch = η)
        _copy_lift_section!(GeometricOptimizers.section(opt_old.state), s_new.state.pt)
        g_buf = similar(Y0.A)
        for _ in 1:10
            step!!(s_new)
            prob.gradient(g_buf, Y_old, p)
            optimization_step!(Y_old, opt_old, g_buf)
            @test norm(s_new.state.x.A - Y_old.A) ≤ 64 * eps(T) * max(one(T), norm(Y_old.A))
        end
    end

    for (m_new, m_old) in (
        (Adam(; linesearch = ls_core), Adam()),
        (AdamWithEuclideanDecay(; λ = T(0.25), linesearch = ls_core),
        AdamWithEuclideanDecay(; λ = T(0.25))))
        s_tr = init(OR_PROB_MIX_YWV, ps_mix, m_new, fx.C; rng = Xoshiro(32))
        ps_old = NetworkParameters((
            Y = StiefelManifold(copy(fx.Y_st.A)), W = copy(ps_mix.W), v = copy(ps_mix.v)))
        opt_tr = TrainingOptimizer(ps_old; algorithm = m_old, linesearch = η)
        _copy_lift_section!(GeometricOptimizers.section(opt_tr.state), s_tr.state.pt)
        g_tr = NetworkParameters((
            Y = similar(fx.Y_st.A), W = similar(ps_mix.W), v = similar(ps_mix.v)))
        for _ in 1:10
            step!!(s_tr)
            _oracle_mix_ywv_g!(g_tr, ps_old, fx.C)
            optimization_step!(ps_old, opt_tr, g_tr)
            @test norm(s_tr.state.x.Y.A - ps_old.Y.A) ≤
                  64 * eps(T) * max(one(T), norm(ps_old.Y.A))
            @test norm(s_tr.state.x.W - ps_old.W) ≤
                  64 * eps(T) * max(one(T), norm(ps_old.W))
            @test norm(s_tr.state.x.v - ps_old.v) ≤
                  64 * eps(T) * max(one(T), norm(ps_old.v))
        end
    end
end

@testset "ScalarMomentAdam and FactoredStiefelAdam 10-step oracle match, $T" for T in REAL_ELTYPES
    fx = _make_oracle_fixtures(T, 8, 3, 401)
    p_st = (fx.M, fx.W)
    η = T(1e-2)
    ls_core = GeometricSolvers.Static(η)

    # ScalarMomentAdam against old core for ambient_norm ∈ (false, true)
    for ambient_norm in (false, true)
        s_amb = init(OR_PROB_RAY_ST, fx.Y_st,
            ScalarMomentAdam(; ambient_norm, linesearch = ls_core), p_st)
        s_lift1 = init(OR_PROB_RAY_ST, fx.Y_st,
            ScalarMomentAdam(; ambient_norm, linesearch = ls_core,
                representation = Lift(; retraction = Cayley())), p_st; rng = Xoshiro(1))
        s_lift2 = init(OR_PROB_RAY_ST, fx.Y_st,
            ScalarMomentAdam(; ambient_norm, linesearch = ls_core,
                representation = Lift(; retraction = Cayley())), p_st; rng = Xoshiro(2))
        Y_old = StiefelManifold(copy(fx.Y_st.A))
        opt_old = TrainingOptimizer(Y_old;
            algorithm = ScalarMomentAdam(; ambient_norm), linesearch = η)
        g_m = similar(fx.Y_st.A)
        for _ in 1:10
            step!!(s_amb)
            step!!(s_lift1)
            step!!(s_lift2)
            _oracle_rayleigh_st_g!(g_m, Y_old, p_st)
            optimization_step!(Y_old, opt_old, g_m)
            @test norm(s_amb.state.x.A - Y_old.A) ≤ 64 * eps(T)
            @test norm(s_lift1.state.x.A - Y_old.A) ≤ 64 * eps(T)
            @test norm(s_lift1.state.x.A - s_lift2.state.x.A) ≤ 64 * eps(T)
        end
        @test s_amb.state.g_calls == 11 && s_amb.state.f_calls == 11
    end

    # FactoredStiefelAdam against old core (both metrics, Projection & DifferentiatedCayley)
    for metric in (CanonicalMetric(), EuclideanMetric()),
        tr in (ProjectionTransport(), DifferentiatedCayleyTransport())

        s_new = init(OR_PROB_RAY_ST, fx.Y_st,
            FactoredStiefelAdam(; metric, transport = tr, linesearch = ls_core), p_st)
        Y_old = StiefelManifold(copy(fx.Y_st.A))
        opt_old = TrainingOptimizer(Y_old;
            algorithm = FactoredStiefelAdam(; metric, transport = tr), linesearch = η)
        g_m = similar(fx.Y_st.A)
        for _ in 1:10
            step!!(s_new)
            _oracle_rayleigh_st_g!(g_m, Y_old, p_st)
            optimization_step!(Y_old, opt_old, g_m)
            @test norm(s_new.state.x.A - Y_old.A) ≤ 64 * eps(T)
        end
    end

    # FactoredStiefelAdam β₁ = 0, β₂ = 0 against old core
    η_cf, δ_cf = T(0.1), T(0.25)
    s_f0 = init(OR_PROB_RAY_ST, fx.Y_st,
        FactoredStiefelAdam(; β₁ = zero(T), β₂ = zero(T), δ = δ_cf,
            linesearch = GeometricSolvers.Static(η_cf)), p_st)
    Y_f0_old = StiefelManifold(copy(fx.Y_st.A))
    opt_f0 = TrainingOptimizer(Y_f0_old;
        algorithm = FactoredStiefelAdam(; β₁ = zero(T), β₂ = zero(T), δ = δ_cf),
        linesearch = η_cf)
    g_f0 = similar(fx.Y_st.A)
    for _ in 1:2
        st_f0 = step!!(s_f0)
        @test isfinite(st_f0.f) && isfinite(st_f0.gnorm)
        _oracle_rayleigh_st_g!(g_f0, Y_f0_old, p_st)
        optimization_step!(Y_f0_old, opt_f0, g_f0)
        @test norm(s_f0.state.x.A - Y_f0_old.A) ≤ 64 * eps(T)
    end
end

@testset "`α_max = Inf` switches the step cap off, $T" for T in REAL_ELTYPES
    # `1e8` is above every step length here, so its step is the step without a cap.
    fx = _make_oracle_fixtures(T, 8, 3, 402)
    η = T(3)
    for scale in (0.0, 3e-8, 1.0, 3e8)
        p = (T(scale) .* fx.M, fx.W)
        g = similar(fx.Y_st.A)
        _oracle_rayleigh_st_g!(g, fx.Y_st, p)
        for M in (DirectScalarMomentAdam, FactoredStiefelAdam)
            Y_capped, Y_large, Y_inf = map((1.0, 1e8, Inf)) do α_max
                Y = StiefelManifold(copy(fx.Y_st.A))
                opt = TrainingOptimizer(Y; algorithm = M(; α_max), linesearch = η)
                optimization_step!(Y, opt, g)
                Y.A
            end
            @test all(isfinite, Y_inf) && Y_inf == Y_large
            iszero(scale) || @test Y_inf != Y_capped
        end

        (Y_large, _), (Y_inf, st_inf) = map((1e8, Inf)) do α_max
            s = init(OR_PROB_RAY_ST, fx.Y_st,
                FactoredStiefelAdam(; α_max, linesearch = GeometricSolvers.Static(η)), p)
            st = step!!(s)
            (s.state.x.A, st)
        end
        @test all(isfinite, Y_inf) && Y_inf == Y_large
        isone(scale) && @test st_inf.stepnorm > one(T)
    end
end
