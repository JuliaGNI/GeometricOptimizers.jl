# First-order methods on the solve core: `MomentumMethod`, `Adam`, `ScalarMomentAdam`,
# `AdamWithEuclideanDecay`, and `FactoredStiefelAdam`.

using CommonSolve: CommonSolve
using GeometricOptimizers
using GeometricOptimizers: Ambient, AmbientGeometry, AmbientStep, GeometricSolvers, Lift,
                           LiftGeometry, LINESEARCH_FAILED, MAXITERS, NONFINITE,
                           OptimizationOptions, OptimizationStatus, STALLED, SUCCESS,
                           change_precision, core_method, direction!!, gradient_rep!!,
                           riemannian_norm, step!!
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using LinearAlgebra: Diagonal, I, norm, tr
using NeuralNetworkParameters: NetworkParameters
using Random: Random, Xoshiro
using SimpleSolvers: SimpleSolvers
using Test

include("../helpers/eltypes.jl")
include("../helpers/allocations.jl")

allowscalar(false)

# Copy `GlobalSection` completions from new-core `Lift` solver state into old-core `OptimizerState`
# or `TrainingOptimizer` state so section-dependent methods (`Adam`, `AdamWithEuclideanDecay`)
# share the exact same initial frame.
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

# Helper to build Rayleigh and Procrustes problems on Stiefel and Grassmann manifolds.
function _make_manifold_fixtures(::Type{T}, N::Int, n::Int, seed::Int) where {T}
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

_rayleigh_st_f(Y, p) = -tr(Y.A' * p[1] * Y.A * p[2])
_rayleigh_st_g!(g, Y, p) = (g .= -2 .* (p[1] * Y.A * p[2]); nothing)

_procrustes_f(Y, p) = sum(abs2, Y.A .- p) / 2
_procrustes_g!(g, Y, p) = (g .= Y.A .- p; nothing)

_rayleigh_gr_f(Y, p) = -tr(Y.A' * p * Y.A)
_rayleigh_gr_g!(g, Y, p) = (g .= -2 .* (p * Y.A); nothing)

@testset "Method structs, constructors, isbits, and validation" begin
    ls = GeometricSolvers.Static(1e-3)
    ls_bt = GeometricSolvers.Backtracking(; expand = true)
    methods_core = (
        MomentumMethod(; linesearch = ls_bt, representation = Ambient()),
        Adam(; linesearch = ls, representation = Lift()),
        ScalarMomentAdam(; α_max = 1.0, linesearch = ls, representation = Ambient()),
        AdamWithEuclideanDecay(; linesearch = ls, representation = Lift()),
        FactoredStiefelAdam(; linesearch = ls)
    )
    for m in methods_core
        @test isbits(m)
    end
    for m in (MomentumMethod(), Adam(), ScalarMomentAdam(), AdamWithEuclideanDecay(),
        FactoredStiefelAdam())
        @test isbits(m)
    end

    # `T` stays the first type parameter and positional inner `M{T}(...)` constructors still work.
    @test MomentumMethod{Float32}(0.01f0) isa MomentumMethod{Float32}
    @test Adam{Float32}(0.9f0, 0.99f0, 1.0f-8) isa Adam{Float32}
    @test ScalarMomentAdam{Float32}(0.9f0, 0.99f0, 1.0f-8, false) isa
          ScalarMomentAdam{Float32}
    @test AdamWithEuclideanDecay{Float32}(0.9f0, 0.99f0, 1.0f-8, 0.01f0) isa
          AdamWithEuclideanDecay{Float32}
    @test FactoredStiefelAdam{Float32}(
        0.9f0, 0.99f0, 1.0f-8, 1.0f0, CanonicalMetric(), ProjectionTransport()) isa
          FactoredStiefelAdam{Float32}

    # Keyword-only outer constructors refuse positional arguments.
    @test_throws r"^MethodError: no method matching (GeometricOptimizers\.)?MomentumMethod\(" MomentumMethod(0.5)
    @test_throws r"^MethodError: no method matching (GeometricOptimizers\.)?Adam\(" Adam(0.9)
    @test_throws r"^MethodError: no method matching (GeometricOptimizers\.)?ScalarMomentAdam\(" ScalarMomentAdam(0.9)
    @test_throws r"^MethodError: no method matching (GeometricOptimizers\.)?AdamWithEuclideanDecay\(" AdamWithEuclideanDecay(0.9)
    @test_throws r"^MethodError: no method matching (GeometricOptimizers\.)?FactoredStiefelAdam\(" FactoredStiefelAdam(1e-3)

    # Validation of `linesearch`, `representation`, and numeric coefficients.
    bad_ls_pat = r"^ArgumentError: `linesearch` is a line search of GeometricSolvers"
    bad_rep_pat = r"^ArgumentError: `representation` is a `Representation`"
    for bad_ls in (SimpleSolvers.Static(0.1), SimpleSolvers.Backtracking(), 0.1, :static)
        @test_throws bad_ls_pat MomentumMethod(; linesearch = bad_ls)
        @test_throws bad_ls_pat Adam(; linesearch = bad_ls)
        @test_throws bad_ls_pat ScalarMomentAdam(; linesearch = bad_ls)
        @test_throws bad_ls_pat AdamWithEuclideanDecay(; linesearch = bad_ls)
        @test_throws bad_ls_pat FactoredStiefelAdam(; linesearch = bad_ls)
    end
    for bad_rep in (:lift, :ambient, 1, Cayley(), RotationTransport())
        @test_throws bad_rep_pat MomentumMethod(; representation = bad_rep)
        @test_throws bad_rep_pat Adam(; representation = bad_rep)
        @test_throws bad_rep_pat ScalarMomentAdam(; representation = bad_rep)
        @test_throws bad_rep_pat AdamWithEuclideanDecay(; representation = bad_rep)
    end

    for bad_unit in (-0.1, 1.0, 1.5, NaN, Inf, -Inf)
        @test_throws r"^ArgumentError: α must satisfy 0 ≤ α < 1" MomentumMethod(;
            α = bad_unit)
        @test_throws r"^ArgumentError: β₁ must satisfy 0 ≤ β₁ < 1" Adam(; β₁ = bad_unit)
        @test_throws r"^ArgumentError: β₂ must satisfy 0 ≤ β₂ < 1" Adam(; β₂ = bad_unit)
        @test_throws r"^ArgumentError: β₁ must satisfy 0 ≤ β₁ < 1" ScalarMomentAdam(;
            β₁ = bad_unit)
        @test_throws r"^ArgumentError: β₂ must satisfy 0 ≤ β₂ < 1" ScalarMomentAdam(;
            β₂ = bad_unit)
        @test_throws r"^ArgumentError: β₁ must satisfy 0 ≤ β₁ < 1" AdamWithEuclideanDecay(;
            β₁ = bad_unit)
        @test_throws r"^ArgumentError: β₂ must satisfy 0 ≤ β₂ < 1" AdamWithEuclideanDecay(;
            β₂ = bad_unit)
        @test_throws r"^ArgumentError: β₁ must satisfy 0 ≤ β₁ < 1" FactoredStiefelAdam(;
            β₁ = bad_unit)
        @test_throws r"^ArgumentError: β₂ must satisfy 0 ≤ β₂ < 1" FactoredStiefelAdam(;
            β₂ = bad_unit)
    end
    for bad_nonneg in (-1e-8, -1.0, NaN, Inf, -Inf)
        @test_throws r"^ArgumentError: δ must be" Adam(; δ = bad_nonneg)
        @test_throws r"^ArgumentError: δ must be" ScalarMomentAdam(; δ = bad_nonneg)
        @test_throws r"^ArgumentError: δ must be" AdamWithEuclideanDecay(; δ = bad_nonneg)
        @test_throws r"^ArgumentError: λ must be" AdamWithEuclideanDecay(; λ = bad_nonneg)
    end
    # δ = 0 is valid on Adam, ScalarMomentAdam, AdamWithEuclideanDecay; λ = 0 is valid on AdamWithEuclideanDecay.
    @test Adam(; δ = 0.0).δ === 0.0
    @test ScalarMomentAdam(; δ = 0.0).δ === 0.0
    @test AdamWithEuclideanDecay(; δ = 0.0, λ = 0.0).λ === 0.0

    # ScalarMomentAdam `α_max` validation (`α_max ≤ 0`, `NaN`, `Inf`, non-Real, `Bool`).
    for bad_amax in (0.0, -0.0, -1.0, NaN, Inf, -Inf)
        @test_throws r"^ArgumentError: α_max must be positive" ScalarMomentAdam(;
            α_max = bad_amax)
        @test_throws r"^ArgumentError: α_max must be positive" FactoredStiefelAdam(;
            α_max = bad_amax)
    end
    for bad_amax_type in (true, "1.0", :max)
        @test_throws r"^ArgumentError: `α_max`" ScalarMomentAdam(; α_max = bad_amax_type)
    end
    @test ScalarMomentAdam(; α_max = 0.5).α_max === 0.5
    @test ScalarMomentAdam(; α_max = 2).α_max === 2.0

    # `Base.show` renders cleanly and shows non-nothing new-core fields.
    @test occursin("linesearch", string(MomentumMethod(; linesearch = ls)))
    @test occursin("representation", string(MomentumMethod(; representation = Ambient())))
    @test occursin("linesearch", string(Adam(; linesearch = ls)))
    @test occursin("α_max", string(ScalarMomentAdam(; α_max = 0.5)))
    @test occursin("linesearch", string(AdamWithEuclideanDecay(; linesearch = ls)))
    @test occursin("linesearch", string(FactoredStiefelAdam(; linesearch = ls)))

    # `change_precision` refuses any non-`nothing` new-core field across all five methods.
    for m in (
        MomentumMethod(; linesearch = ls),
        MomentumMethod(; representation = Lift()),
        Adam(; linesearch = ls),
        Adam(; representation = Lift()),
        ScalarMomentAdam(; linesearch = ls),
        ScalarMomentAdam(; representation = Ambient()),
        ScalarMomentAdam(; α_max = 1.0),
        AdamWithEuclideanDecay(; linesearch = ls),
        AdamWithEuclideanDecay(; representation = Lift()),
        FactoredStiefelAdam(; linesearch = ls)
    )
        @test_throws r"^ArgumentError: .*`OptimizationProblem`" change_precision(Float32, m)
    end
    # Default instances still convert cleanly to `Float32`.
    @test change_precision(Float32, MomentumMethod()) isa MomentumMethod{Float32}
    @test change_precision(Float32, Adam()) isa Adam{Float32}
    @test change_precision(Float32, ScalarMomentAdam()) isa ScalarMomentAdam{Float32}
    @test change_precision(Float32, AdamWithEuclideanDecay()) isa
          AdamWithEuclideanDecay{Float32}
    @test change_precision(Float32, FactoredStiefelAdam()) isa FactoredStiefelAdam{Float32}

    # Rounding a valid Float64 parameter out of range in Float32 is caught in `core_method`.
    @test_throws r"^ArgumentError: .*α must satisfy" core_method(
        Float32, MomentumMethod(; α = prevfloat(1.0)))
    @test_throws r"^ArgumentError: .*α_max must be positive" core_method(
        Float32, ScalarMomentAdam(; α_max = 1e-50))
end

@testset "Method-state lifecycle, AmbientStep retention, and rollback, $T" for T in REAL_ELTYPES
    # Multi-trial line search (rejects initial α = 1 and accepts smaller α, AND a case where
    # an earlier best trial is re-retracted) must transport momentum using the AmbientStep for the
    # accepted α.
    fx = _make_manifold_fixtures(T, 6, 3, 101)
    # Scale the objective so α = 1 overshoots and Backtracking shrinks to α < 1.
    scale_big = T(50)
    prob_st = OptimizationProblem(
        (Y, p) -> scale_big * _rayleigh_st_f(Y, p);
        gradient = (g, Y, p) -> (_rayleigh_st_g!(g, Y, p); g .*= scale_big; nothing))
    p_st = (fx.M, fx.W)
    rep_rot = Ambient(; metric = CanonicalMetric(), transport = RotationTransport())
    # Backtracking with expand=true triggers multi-trial shrink on step 1 when scale_big = 50.
    m_bt = MomentumMethod(;
        α = T(0.5),
        linesearch = GeometricSolvers.Backtracking(; expand = true),
        representation = rep_rot)
    s_bt = init(prob_st, fx.Y_st, m_bt, p_st)
    # Step 1: starts with p = 0, so after step 1, p = transport(g_tan_0, Y_0 -> Y_1)
    st1 = step!!(s_bt)
    @test st1.f_calls > 2  # confirms multi-trial line search occurred
    g0 = similar(fx.Y_st.A)
    prob_st.gradient(g0, fx.Y_st, p_st)
    g0_tan = rgrad(fx.Y_st, g0)
    α1 = st1.stepnorm / riemannian_norm(s_bt.state.geo, fx.Y_st, -g0_tan)
    Δ1 = -α1 .* g0_tan
    Y1_ref = cayley_direct(fx.Y_st, Δ1)
    p1_ref = transport(Y1_ref, fx.Y_st, Δ1, g0_tan, RotationTransport())
    @test norm(s_bt.state.x.A - Y1_ref.A) ≤ 16 * eps(T) * max(one(T), norm(Y1_ref.A))
    @test norm(s_bt.state.method_state.p - p1_ref) ≤
          16 * eps(T) * max(one(T), norm(p1_ref))

    # Also explicitly exercise re-retraction to an earlier trial inside `take_step!!` (`state.yα != α`),
    # verifying that a later trial overwriting `geo.ws` does not corrupt the accepted α's `AmbientStep`.
    s_re = init(prob_st, fx.Y_st, m_bt, p_st)
    GeometricOptimizers.evaluate!!(s_re)
    direction!!(s_re.state, s_re.method)
    GeometricOptimizers.clear_trials!!(s_re.state)
    line = GeometricOptimizers.ObjectiveLine(s_re.state, prob_st, p_st)
    α_good = T(1e-3)
    α_bad = T(1.0)
    φ_good = GeometricSolvers.φ(line, α_good)
    _ = GeometricSolvers.φ(line, α_bad)  # overwrites state.y, state.yα, state.y_step, and geo.ws!
    @test s_re.state.yα == α_bad
    code_re = GeometricOptimizers.take_step!!(
        s_re.state, s_re.method, prob_st, p_st, α_good, φ_good)
    @test code_re === SUCCESS
    Δ_good = -α_good .* g0_tan
    Y_good_ref = cayley_direct(fx.Y_st, Δ_good)
    p_good_ref = transport(Y_good_ref, fx.Y_st, Δ_good, g0_tan, RotationTransport())
    @test norm(s_re.state.method_state.p - p_good_ref) ≤
          16 * eps(T) * max(one(T), norm(p_good_ref))

    # `solve!(solver, x₀, p)` resets `method_state` (two identical solves match bit-for-bit);
    # `step!!(solver, p)` preserves `method_state` across minibatch parameter updates.
    prob_vec = OptimizationProblem(
        (x, p) -> sum(abs2, x .- p) / 2;
        gradient = (g, x, p) -> (g .= x .- p; nothing))
    prob_ray = OptimizationProblem(_rayleigh_st_f; gradient = _rayleigh_st_g!)
    ls_st = GeometricSolvers.Static(T(1e-2))
    vec_methods = (
        MomentumMethod(; α = T(0.5), linesearch = ls_st),
        Adam(; linesearch = ls_st),
        ScalarMomentAdam(; linesearch = ls_st),
        AdamWithEuclideanDecay(; λ = T(0.1), linesearch = ls_st)
    )
    x0_vec = T[2.0, -3.0, 1.5]
    p1_vec, p2_vec = T[0.5, 0.5, 0.5], T[-1.0, 2.0, 0.0]
    for m in vec_methods
        solver = init(prob_vec, x0_vec, m, p1_vec; max_iterations = 5)
        x_a, st_a = solve!(solver, copy(x0_vec), p1_vec)
        x_b, st_b = solve!(solver, copy(x0_vec), p1_vec)
        @test x_a == x_b
        @test st_a == st_b
        # `step!!(solver, p)` preserves state across steps!
        s_mb = init(prob_vec, x0_vec, m, p1_vec)
        step!!(s_mb, p1_vec)
        if hasfield(typeof(s_mb.state.method_state), :t)
            @test s_mb.state.method_state.t == 1
        else
            @test norm(s_mb.state.method_state.p) > zero(T)
        end
        x_after1 = copy(s_mb.state.x)
        step!!(s_mb, p2_vec)
        if hasfield(typeof(s_mb.state.method_state), :t)
            @test s_mb.state.method_state.t == 2
        end
        # Compare against a fresh solver starting at `x_after1` with `p2_vec` (which has zeroed state):
        # the second step must differ because state from step 1 was preserved!
        s_fresh = init(prob_vec, x_after1, m, p2_vec)
        step!!(s_fresh)
        @test s_mb.state.x != s_fresh.state.x
    end
    # Same reset & minibatch preservation check for `FactoredStiefelAdam` on `StiefelManifold`.
    m_fsa = FactoredStiefelAdam(; linesearch = ls_st)
    s_fsa = init(prob_ray, fx.Y_st, m_fsa, p_st; max_iterations = 5)
    Y_a, st_fa = solve!(s_fsa, StiefelManifold(copy(fx.Y_st.A)), p_st)
    Y_b, st_fb = solve!(s_fsa, StiefelManifold(copy(fx.Y_st.A)), p_st)
    @test Y_a.A == Y_b.A
    @test st_fa == st_fb
    s_fsa_mb = init(prob_ray, fx.Y_st, m_fsa, p_st)
    step!!(s_fsa_mb, p_st)
    @test s_fsa_mb.state.method_state.t == 1
    Y_after1 = StiefelManifold(copy(s_fsa_mb.state.x.A))
    p_st2 = (fx.M .* T(2), fx.W)
    step!!(s_fsa_mb, p_st2)
    @test s_fsa_mb.state.method_state.t == 2
    s_fsa_fresh = init(prob_ray, Y_after1, m_fsa, p_st2)
    step!!(s_fsa_fresh)
    @test s_fsa_mb.state.x.A != s_fsa_fresh.state.x.A

    # `reorthonormalize_every = 1` rollback on exception and post-projection NaN restores `method_state`
    # alongside `(pt, f, g, gnorm, stepnorm)` across all five stateful methods.
    Y_drifted = StiefelManifold((one(T) + T(1e-3)) .* fx.Y_st.A)
    st_methods = (
        MomentumMethod(; α = T(0.5), linesearch = ls_st, representation = Ambient()),
        MomentumMethod(; α = T(0.5), linesearch = ls_st, representation = Lift()),
        Adam(; linesearch = ls_st),
        ScalarMomentAdam(; linesearch = ls_st),
        AdamWithEuclideanDecay(; λ = T(0.0), linesearch = ls_st),
        FactoredStiefelAdam(; linesearch = ls_st)
    )
    for m in st_methods
        # Step 1 succeeds normally (reorthonormalize_every = 2 -> no projection on step 1, projection on step 2).
        calls = Ref(0)
        prob_throw = OptimizationProblem(
            (Y, p) -> (
                calls[] += 1; calls[] == 4 && error("reorth boom"); _procrustes_f(Y, p));
            gradient = _procrustes_g!)
        s = init(
            prob_throw, Y_drifted, m, fx.C; reorthonormalize_every = 2, rng = Xoshiro(77))
        step!!(s)  # step 1: calls 1 (init eval) and 2 (trial eval); method_state now non-zero
        snap_x = copy(s.state.x.A)
        snap_f = s.state.f
        snap_g = copy(s.state.g)
        snap_gnorm = s.state.gnorm
        snap_stepnorm = s.state.stepnorm
        snap_ms = deepcopy(s.state.method_state)
        @test_throws "reorth boom" step!!(s)  # call 3 = trial, call 4 = post-projection re-eval throws!
        @test s.state.held
        @test s.state.x.A == snap_x
        @test s.state.f == snap_f
        @test s.state.g == snap_g
        @test s.state.gnorm == snap_gnorm
        @test s.state.stepnorm == snap_stepnorm
        # Verify every field of `method_state` was restored exactly.
        for fn in fieldnames(typeof(snap_ms))
            v_now = getfield(s.state.method_state, fn)
            v_ref = getfield(snap_ms, fn)
            if v_now isa GeometricOptimizers.LiftVector
                @test v_now.v == v_ref.v
            elseif !(fn in (:S, :A, :Ã, :K, :n², :d, :A₁_tmp, :V_W_tmp, :v_K_tmp))
                @test v_now == v_ref
            end
        end
    end

    # Allocations and `@inferred` on `Vector` and `Matrix` (and `@inferred` on `StiefelManifold` for FactoredStiefelAdam).
    w_val(x, p) = (s = zero(eltype(x)); for i in eachindex(x, p)
            s += p[i] * x[i]^2 / 2
        end; s)
    w_grad!(g, x, p) = (g .= p .* x; nothing)
    prob_w = OptimizationProblem(w_val; gradient = w_grad!)
    for m in vec_methods
        for (x0, d) in ((T[1, 2, 3], T[1, 4, 9]), (T[1 2; 3 4], T[1 4; 9 16]))
            s = @inferred init(prob_w, x0, m, d)
            st = @inferred step!!(s)
            @test st.f isa T
            @test min_allocated(step!!, s) == 0
            @test min_allocated(step!!, s, d) == 0
            @inferred solve!(s)
        end
    end
    @test min_allocated(collect, T[1, 2]) > 0
    s_fsa_inf = @inferred init(prob_ray, fx.Y_st, m_fsa, p_st)
    @inferred step!!(s_fsa_inf)
end

@testset "MomentumMethod on the solve core, $T" for T in REAL_ELTYPES
    # Default linesearch and representation
    cm = core_method(T, MomentumMethod())
    @test cm.linesearch ===
          GeometricSolvers.Backtracking(; c₁ = T(1e-4), p = T(0.5), expand = true)
    @test cm.representation === Lift()

    fx = _make_manifold_fixtures(T, 6, 3, 201)
    η = T(1e-2)
    α = T(0.5)
    ls_core = GeometricSolvers.Static(η)

    # 10-step oracle match: Vector
    prob_v = OptimizationProblem(
        (x, p) -> sum(p .* x .^ 2) / 2;
        gradient = (g, x, p) -> (g .= p .* x; nothing))
    x0_v = T[1.0, -2.0, 0.5, 3.0, -1.5, 2.5]
    d_v = T[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    s_new = init(prob_v, x0_v, MomentumMethod(; α, linesearch = ls_core), d_v)
    x_old = copy(x0_v)
    opt_old = TrainingOptimizer(x_old; algorithm = MomentumMethod(; α), linesearch = η)
    g_buf = similar(x_old)
    for _ in 1:10
        step!!(s_new)
        prob_v.gradient(g_buf, x_old, d_v)
        optimization_step!(x_old, opt_old, g_buf)
        @test norm(s_new.state.x - x_old) ≤ 64 * eps(T) * max(one(T), norm(x_old))
    end
    @test s_new.state.f_calls == s_new.state.g_calls == 11

    # 10-step oracle match: StiefelManifold and GrassmannManifold in Lift
    for (label, Y0, prob, p) in (
        (
        "Stiefel", fx.Y_st, OptimizationProblem(_rayleigh_st_f; gradient = _rayleigh_st_g!),
        (fx.M, fx.W)),
        ("Grassmann", fx.Y_gr,
        OptimizationProblem(_rayleigh_gr_f; gradient = _rayleigh_gr_g!),
        fx.M))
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

    # 10-step oracle match: NetworkParameters tree in Lift
    W0 = T[1 -1 2; 0.5 2 -0.5]
    v0 = T[1.0, -2.0, 3.0]
    ps0 = NetworkParameters((Y = fx.Y_st, W = W0, v = v0))
    prob_tr = OptimizationProblem(
        (ps, p) -> _procrustes_f(ps.Y, p) + sum(abs2, ps.W) / 2 + sum(abs2, ps.v) / 2;
        gradient = (g, ps, p) -> (
            _procrustes_g!(g.Y, ps.Y, p); g.W .= ps.W; g.v .= ps.v; nothing))
    s_tr = init(
        prob_tr, ps0, MomentumMethod(; α, linesearch = ls_core, representation = Lift()),
        fx.C; rng = Xoshiro(12))
    ps_old = NetworkParameters((
        Y = StiefelManifold(copy(fx.Y_st.A)), W = copy(W0), v = copy(v0)))
    opt_tr = TrainingOptimizer(ps_old; algorithm = MomentumMethod(; α), linesearch = η)
    _copy_lift_section!(GeometricOptimizers.section(opt_tr.state), s_tr.state.pt)
    g_tr = NetworkParameters((Y = similar(fx.Y_st.A), W = similar(W0), v = similar(v0)))
    for _ in 1:10
        step!!(s_tr)
        prob_tr.gradient(g_tr, ps_old, fx.C)
        optimization_step!(ps_old, opt_tr, g_tr)
        @test norm(s_tr.state.x.Y.A - ps_old.Y.A) ≤
              64 * eps(T) * max(one(T), norm(ps_old.Y.A))
        @test norm(s_tr.state.x.W - ps_old.W) ≤ 64 * eps(T) * max(one(T), norm(ps_old.W))
        @test norm(s_tr.state.x.v - ps_old.v) ≤ 64 * eps(T) * max(one(T), norm(ps_old.v))
    end

    # 10-step oracle match against `DirectMomentum` on `Ambient` (both metrics, both transports).
    prob_st = OptimizationProblem(_rayleigh_st_f; gradient = _rayleigh_st_g!)
    p_st = (fx.M, fx.W)
    for metric in (CanonicalMetric(), EuclideanMetric()),
        tr in (ProjectionTransport(), DifferentiatedCayleyTransport())

        s_amb = init(prob_st, fx.Y_st,
            MomentumMethod(; α, linesearch = ls_core,
                representation = Ambient(; metric, transport = tr)), p_st)
        Y_old = StiefelManifold(copy(fx.Y_st.A))
        opt_dm = TrainingOptimizer(Y_old;
            algorithm = DirectMomentum(; α, metric, transport = tr), linesearch = η)
        g_m = similar(fx.Y_st.A)
        for _ in 1:10
            step!!(s_amb)
            prob_st.gradient(g_m, Y_old, p_st)
            optimization_step!(Y_old, opt_dm, g_m)
            @test norm(s_amb.state.x.A - Y_old.A) ≤ 64 * eps(T) * max(one(T), norm(Y_old.A))
        end
    end

    # `direction!!` does not mutate `state.method_state.p`.
    s_dir = init(prob_v, x0_v, MomentumMethod(; α, linesearch = ls_core), d_v)
    step!!(s_dir)
    p_before = copy(s_dir.state.method_state.p)
    direction!!(s_dir.state, s_dir.method)
    @test s_dir.state.method_state.p == p_before
    ξ1 = copy(s_dir.state.ξ)
    direction!!(s_dir.state, s_dir.method)
    @test s_dir.state.method_state.p == p_before
    @test s_dir.state.ξ == ξ1

    # Section invariance and Lift-Ambient equivalence on St(8, 3) and Gr(8, 3).
    fx8 = _make_manifold_fixtures(T, 8, 3, 202)
    for (Y0, prob, p) in (
        (fx8.Y_st, OptimizationProblem(_rayleigh_st_f; gradient = _rayleigh_st_g!),
        (fx8.M, fx8.W)),
        (fx8.Y_gr, OptimizationProblem(_rayleigh_gr_f; gradient = _rayleigh_gr_g!), fx8.M))
        m_lift = MomentumMethod(; α, linesearch = ls_core,
            representation = Lift(; retraction = Cayley()))
        m_amb = MomentumMethod(; α, linesearch = ls_core,
            representation = Ambient(; metric = CanonicalMetric(),
                transport = RotationTransport()))
        s1 = init(prob, Y0, m_lift, p; rng = Xoshiro(1))
        s2 = init(prob, Y0, m_lift, p; rng = Xoshiro(2))
        s3 = init(prob, Y0, m_amb, p)
        for _ in 1:10
            step!!(s1)
            step!!(s2)
            step!!(s3)
            @test norm(s1.state.x.A - s2.state.x.A) ≤ 64 * eps(T)
            @test norm(s1.state.x.A - s3.state.x.A) ≤ 64 * eps(T)
        end
    end

    # Non-descent momentum recovery with `Backtracking(; expand = true)`.
    prob_q = OptimizationProblem(
        (x, p) -> (x[1]^2 + 10 * x[2]^2) / 2;
        gradient = (g, x, p) -> (g[1] = x[1]; g[2] = 10 * x[2]; nothing))
    s_nd = init(prob_q, T[1.0, 1.0],
        MomentumMethod(; α = T(0.9),
            linesearch = GeometricSolvers.Backtracking(; expand = true)))
    GeometricOptimizers.evaluate!!(s_nd)
    # Inject an uphill momentum `p = -20 * g` so `-(α * p + g)` points strictly uphill (`slope > 0`).
    s_nd.state.method_state.p .= T(-20) .* s_nd.state.g
    s_nd.state.method_state.has_momentum = true
    f_before = s_nd.state.f
    g_before = copy(s_nd.state.g)
    st_nd = step!!(s_nd)
    @test st_nd.code !== LINESEARCH_FAILED
    @test st_nd.iterations == 1
    @test st_nd.f < f_before
    # Momentum was reset on the steepest-descent retry, so `p` holds `g_before` (not `α * p_old + g_before`).
    @test norm(s_nd.state.method_state.p - g_before) ≤ 16 * eps(T) * norm(g_before)
    # Also verify full solve converges with high momentum on ill-conditioned quadratic.
    x_sol, st_sol = solve(prob_q, T[1.0, 1.0],
        MomentumMethod(; α = T(0.95),
            linesearch = GeometricSolvers.Backtracking(; expand = true));
        max_iterations = 500)
    @test st_sol.code === SUCCESS
    @test norm(x_sol) ≤ 20 * sqrt(eps(T))

    # With α = 0, a rejected line search on a non-descent gradient does not retry the identical direction.
    prob_bad_g = OptimizationProblem(
        (x, p) -> sum(abs2, x) / 2;
        gradient = (g, x, p) -> (g .= .-x; nothing))
    s_a0 = init(prob_bad_g, T[1.0, 1.0],
        MomentumMethod(; α = zero(T),
            linesearch = GeometricSolvers.Backtracking(; expand = true)))
    s_a0.state.method_state.has_momentum = true
    st_a0 = step!!(s_a0)
    @test st_a0.code in (STALLED, LINESEARCH_FAILED)
    @test st_a0.linesearch_failures == 1
end

@testset "Adam and AdamWithEuclideanDecay on the solve core, $T" for T in REAL_ELTYPES
    # Defaults
    @test core_method(T, Adam()).linesearch === GeometricSolvers.Static(T(1e-3))
    @test core_method(T, Adam()).representation === Lift()
    @test core_method(T, AdamWithEuclideanDecay()).linesearch ===
          GeometricSolvers.Static(T(1e-3))
    @test core_method(T, AdamWithEuclideanDecay()).representation === Lift()

    fx = _make_manifold_fixtures(T, 6, 3, 301)
    η = T(1e-3)
    ls_core = GeometricSolvers.Static(η)

    # Refuse `Ambient()` on StiefelManifold, GrassmannManifold, and mixed trees.
    prob_st = OptimizationProblem(_rayleigh_st_f; gradient = _rayleigh_st_g!)
    prob_gr = OptimizationProblem(_rayleigh_gr_f; gradient = _rayleigh_gr_g!)
    ps_mix = NetworkParameters((Y = fx.Y_st, W = ones(T, 2, 2), v = T[1, 2]))
    prob_mix = OptimizationProblem(
        (ps, p) -> _procrustes_f(ps.Y, p) + sum(abs2, ps.W) / 2 + sum(abs2, ps.v) / 2;
        gradient = (g, ps, p) -> (
            _procrustes_g!(g.Y, ps.Y, p); g.W .= ps.W; g.v .= ps.v; nothing))
    amb_refusal = r"^ArgumentError: `(Adam|AdamWithEuclideanDecay)` requires `Lift\(\)` on manifolds"
    for m_amb in (Adam(; representation = Ambient()),
        AdamWithEuclideanDecay(; representation = Ambient()))
        @test_throws amb_refusal init(prob_st, fx.Y_st, m_amb, (fx.M, fx.W))
        @test_throws amb_refusal init(prob_gr, fx.Y_gr, m_amb, fx.M)
        @test_throws amb_refusal init(prob_mix, ps_mix, m_amb, fx.C)
    end

    # 10-step oracle match: Vector, Stiefel, Grassmann, mixed tree for both Adam and AdamWithEuclideanDecay.
    prob_v = OptimizationProblem(
        (x, p) -> sum(p .* x .^ 2) / 2;
        gradient = (g, x, p) -> (g .= p .* x; nothing))
    x0_v = T[1.0, -2.0, 0.5, 3.0]
    d_v = T[1.0, 3.0, 2.0, 5.0]
    for (m_new, m_old) in (
        (Adam(; linesearch = ls_core), Adam()),
        (AdamWithEuclideanDecay(; λ = T(0.2), linesearch = ls_core),
        AdamWithEuclideanDecay(; λ = T(0.2))))
        s_new = init(prob_v, x0_v, m_new, d_v)
        x_old = copy(x0_v)
        opt_old = TrainingOptimizer(x_old; algorithm = m_old, linesearch = η)
        g_buf = similar(x_old)
        for _ in 1:10
            step!!(s_new)
            prob_v.gradient(g_buf, x_old, d_v)
            optimization_step!(x_old, opt_old, g_buf)
            @test norm(s_new.state.x - x_old) ≤ 64 * eps(T) * max(one(T), norm(x_old))
        end
    end

    for (Y0, prob, p) in (
        (fx.Y_st, prob_st, (fx.M, fx.W)),
        (fx.Y_gr, prob_gr, fx.M))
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

    # Mixed tree oracle match for Adam and AdamWithEuclideanDecay.
    for (m_new, m_old) in (
        (Adam(; linesearch = ls_core), Adam()),
        (AdamWithEuclideanDecay(; λ = T(0.25), linesearch = ls_core),
        AdamWithEuclideanDecay(; λ = T(0.25))))
        s_tr = init(prob_mix, ps_mix, m_new, fx.C; rng = Xoshiro(32))
        ps_old = NetworkParameters((
            Y = StiefelManifold(copy(fx.Y_st.A)), W = copy(ps_mix.W), v = copy(ps_mix.v)))
        opt_tr = TrainingOptimizer(ps_old; algorithm = m_old, linesearch = η)
        _copy_lift_section!(GeometricOptimizers.section(opt_tr.state), s_tr.state.pt)
        g_tr = NetworkParameters((
            Y = similar(fx.Y_st.A), W = similar(ps_mix.W), v = similar(ps_mix.v)))
        for _ in 1:10
            step!!(s_tr)
            prob_mix.gradient(g_tr, ps_old, fx.C)
            optimization_step!(ps_old, opt_tr, g_tr)
            @test norm(s_tr.state.x.Y.A - ps_old.Y.A) ≤
                  64 * eps(T) * max(one(T), norm(ps_old.Y.A))
            @test norm(s_tr.state.x.W - ps_old.W) ≤
                  64 * eps(T) * max(one(T), norm(ps_old.W))
            @test norm(s_tr.state.x.v - ps_old.v) ≤
                  64 * eps(T) * max(one(T), norm(ps_old.v))
        end
    end

    # Section-dependence contract on St(8, 3).
    fx8 = _make_manifold_fixtures(T, 8, 3, 302)
    prob_st8 = OptimizationProblem(_rayleigh_st_f; gradient = _rayleigh_st_g!)
    m_ad_big = Adam(; linesearch = GeometricSolvers.Static(T(0.05)))
    Y1a, _ = solve(prob_st8, fx8.Y_st, m_ad_big, (fx8.M, fx8.W);
        rng = Xoshiro(7), max_iterations = 5)
    Y1b, _ = solve(prob_st8, fx8.Y_st, m_ad_big, (fx8.M, fx8.W);
        rng = Xoshiro(7), max_iterations = 5)
    Y2, _ = solve(prob_st8, fx8.Y_st, m_ad_big, (fx8.M, fx8.W);
        rng = Xoshiro(8), max_iterations = 5)
    @test Y1a.A == Y1b.A
    @test norm(Y1a.A - Y2.A) > T(1e-3)

    # Decoupled weight decay check — `λ * x` does not enter `m₁`/`m₂` and does not touch manifold leaves.
    λ_wd = T(0.5)
    α_wd = T(0.1)
    ps_wd = NetworkParameters((Y = fx.Y_st, w = T[2.0, -4.0, 6.0]))
    prob_wd = OptimizationProblem(
        (ps, p) -> _procrustes_f(ps.Y, p) + sum(abs2, ps.w) / 2;
        gradient = (g, ps, p) -> (_procrustes_g!(g.Y, ps.Y, p); g.w .= ps.w; nothing))
    s_a = init(prob_wd, ps_wd, Adam(; linesearch = GeometricSolvers.Static(α_wd)), fx.C;
        rng = Xoshiro(33))
    s_w = init(prob_wd, ps_wd,
        AdamWithEuclideanDecay(; λ = λ_wd, linesearch = GeometricSolvers.Static(α_wd)), fx.C;
        rng = Xoshiro(33))
    step!!(s_a)
    step!!(s_w)
    # Moments after step 1 must be identical (proving λ * x did not enter g -> m₁, m₂).
    @test s_w.state.method_state.m₁.w == s_a.state.method_state.m₁.w
    @test s_w.state.method_state.m₂.w == s_a.state.method_state.m₂.w
    @test s_w.state.method_state.m₁.Y.v == s_a.state.method_state.m₁.Y.v
    @test s_w.state.method_state.m₂.Y.v == s_a.state.method_state.m₂.Y.v
    # Manifold leaf is untouched by decay; Euclidean leaf is shrunk by exactly -α * λ * w0.
    @test s_w.state.x.Y.A == s_a.state.x.Y.A
    @test norm(s_w.state.x.w - (s_a.state.x.w .- α_wd * λ_wd .* ps_wd.w)) ≤
          16 * eps(T) * norm(ps_wd.w)
    # Manifold-only AdamWithEuclideanDecay with λ > 0 is identical to Adam.
    Y_ad_only, _ = solve(prob_st, fx.Y_st, Adam(; linesearch = ls_core), (fx.M, fx.W);
        rng = Xoshiro(34), max_iterations = 5)
    Y_wd_only, _ = solve(prob_st, fx.Y_st,
        AdamWithEuclideanDecay(; λ = λ_wd, linesearch = ls_core), (fx.M, fx.W);
        rng = Xoshiro(34), max_iterations = 5)
    @test Y_wd_only.A == Y_ad_only.A
end

@testset "ScalarMomentAdam on the solve core (K53 and K54), $T" for T in REAL_ELTYPES
    # Default representation is `Ambient(; transport = RotationTransport())`, no `GlobalSection` (K54).
    cm = core_method(T, ScalarMomentAdam())
    @test cm.linesearch === GeometricSolvers.Static(T(1e-3))
    @test cm.representation === Ambient(; transport = RotationTransport())

    fx = _make_manifold_fixtures(T, 8, 3, 401)
    prob_st = OptimizationProblem(_rayleigh_st_f; gradient = _rayleigh_st_g!)
    p_st = (fx.M, fx.W)
    η = T(1e-2)
    ls_core = GeometricSolvers.Static(η)

    s_def = init(prob_st, fx.Y_st, ScalarMomentAdam(; linesearch = ls_core), p_st)
    @test s_def.state.geo isa AmbientGeometry
    @test s_def.state.geo.transport === RotationTransport()
    @test s_def.state.pt isa StiefelManifold{T}

    # 10-step oracle match against old ScalarMomentAdam for ambient_norm ∈ (false, true),
    # comparing default Ambient, explicit Lift(Cayley), and old-core ScalarMomentAdam.
    for ambient_norm in (false, true)
        s_amb = init(prob_st, fx.Y_st,
            ScalarMomentAdam(; ambient_norm, linesearch = ls_core), p_st)
        s_lift1 = init(prob_st, fx.Y_st,
            ScalarMomentAdam(; ambient_norm, linesearch = ls_core,
                representation = Lift(; retraction = Cayley())), p_st; rng = Xoshiro(1))
        s_lift2 = init(prob_st, fx.Y_st,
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
            prob_st.gradient(g_m, Y_old, p_st)
            optimization_step!(Y_old, opt_old, g_m)
            @test norm(s_amb.state.x.A - Y_old.A) ≤ 64 * eps(T)
            @test norm(s_lift1.state.x.A - Y_old.A) ≤ 64 * eps(T)
            @test norm(s_lift1.state.x.A - s_lift2.state.x.A) ≤ 64 * eps(T)
        end
        # Zero extra gradient evaluations for `ambient_norm = true` (k + 1 over k Static steps).
        @test s_amb.state.g_calls == 11
        @test s_amb.state.f_calls == 11
    end

    # `δ` inside the square root (`sqrt(m₂_new + δ)` vs `sqrt(m₂_new) + δ`) and `ambient_norm` effect.
    δ_big = T(0.25)
    prob_v = OptimizationProblem(
        (x, p) -> sum(abs2, x) / 2;
        gradient = (g, x, p) -> (g .= x; nothing))
    x0 = T[3.0, 4.0]  # ‖g‖ = 5, ‖g‖² = 25
    s_delta = init(prob_v, x0, ScalarMomentAdam(; δ = δ_big, linesearch = GeometricSolvers.Static(T(0.1))))
    step!!(s_delta)
    # Step 1: m₁ = g = [3, 4], m₂ = ‖g‖² = 25, denom = sqrt(25 + 0.25) = sqrt(25.25), NOT sqrt(25) + 0.25 = 5.25.
    x1_expected = x0 .- T(0.1) .* (x0 ./ sqrt(T(25) + δ_big))
    @test norm(s_delta.state.x - x1_expected) ≤ 16 * eps(T) * norm(x1_expected)

    # Verify `ambient_norm = true` vs `false` on StiefelManifold with a Euclidean gradient having a large
    # normal component (Y * S_sym), where `sum(abs2, G) > riemannian_norm(geo, Y, g_tan)^2`.
    G_const = fx.Y_st.A * T[3 0 0; 0 3 0; 0 0 3] .+ fx.C
    prob_norm_cmp = OptimizationProblem(
        (Y, p) -> tr(p' * Y.A);
        gradient = (g, Y, p) -> (copyto!(g, p); nothing))
    s_riem = init(prob_norm_cmp, fx.Y_st,
        ScalarMomentAdam(; ambient_norm = false, δ = δ_big, linesearch = ls_core), G_const)
    s_euc = init(prob_norm_cmp, fx.Y_st,
        ScalarMomentAdam(; ambient_norm = true, δ = δ_big, linesearch = ls_core), G_const)
    step!!(s_riem)
    step!!(s_euc)
    @test s_euc.state.method_state.m₂ ≈ sum(abs2, G_const) rtol = 16 * eps(T)
    @test s_euc.state.method_state.m₂ > s_riem.state.method_state.m₂ + one(T)
    @test norm(s_euc.state.x.A - s_riem.state.x.A) > T(1e-4)

    # `α_max` cap enforcement on StiefelManifold and Vector with unit gradient.
    α_cap = T(0.02)
    m_cap = ScalarMomentAdam(; α_max = α_cap, δ = T(1e-8),
        linesearch = GeometricSolvers.Static(one(T)))
    s_cap_v = init(prob_v, T[1.0, 0.0], m_cap)
    GeometricOptimizers.evaluate!!(s_cap_v)
    direction!!(s_cap_v.state, s_cap_v.method)
    nξ_v = riemannian_norm(s_cap_v.state.geo, s_cap_v.state.pt, s_cap_v.state.ξ)
    α_exp_v = min(one(T), α_cap / (nξ_v + T(1e-8)))
    st_cap_v = step!!(s_cap_v)
    @test st_cap_v.stepnorm ≤ α_cap
    @test isapprox(st_cap_v.stepnorm, α_exp_v * nξ_v; rtol = 16 * eps(T))

    s_cap_st = init(prob_st, fx.Y_st, m_cap, p_st)
    GeometricOptimizers.evaluate!!(s_cap_st)
    direction!!(s_cap_st.state, s_cap_st.method)
    nξ_st = riemannian_norm(s_cap_st.state.geo, s_cap_st.state.pt, s_cap_st.state.ξ)
    α_exp_st = min(one(T), α_cap / (nξ_st + T(1e-8)))
    st_cap_st = step!!(s_cap_st)
    @test st_cap_st.stepnorm ≤ α_cap
    @test isapprox(st_cap_st.stepnorm, α_exp_st * nξ_st; rtol = 16 * eps(T))

    # GrassmannManifold, Vector, and mixed NetworkParameters tree solve cleanly.
    prob_gr = OptimizationProblem(_rayleigh_gr_f; gradient = _rayleigh_gr_g!)
    Y_gr_sol, st_gr = solve(prob_gr, fx.Y_gr,
        ScalarMomentAdam(; linesearch = GeometricSolvers.Static(T(5e-2))), fx.M;
        max_iterations = 20)
    @test Y_gr_sol isa GrassmannManifold{T} && st_gr.f < _rayleigh_gr_f(fx.Y_gr, fx.M)

    ps_mix = NetworkParameters((Y = fx.Y_st, Z = fx.Y_gr, v = T[1.0, -2.0]))
    prob_mix = OptimizationProblem(
        (ps, p) -> _procrustes_f(ps.Y, p.C) + _rayleigh_gr_f(ps.Z, p.M) +
                   sum(abs2, ps.v) / 2;
        gradient = (g, ps, p) -> (_procrustes_g!(g.Y, ps.Y, p.C);
            _rayleigh_gr_g!(g.Z, ps.Z, p.M); g.v .= ps.v; nothing))
    ps_sol, st_mix = solve(prob_mix, ps_mix,
        ScalarMomentAdam(; linesearch = GeometricSolvers.Static(T(5e-2))),
        (C = fx.C, M = fx.M); max_iterations = 10)
    @test ps_sol isa NetworkParameters
    @test st_mix.f < prob_mix.f(ps_mix, (C = fx.C, M = fx.M))
end

@testset "FactoredStiefelAdam on the solve core, $T" for T in REAL_ELTYPES
    @test core_method(T, FactoredStiefelAdam()).linesearch ===
          GeometricSolvers.Static(T(1e-3))

    fx = _make_manifold_fixtures(T, 8, 3, 501)
    prob_st = OptimizationProblem(_rayleigh_st_f; gradient = _rayleigh_st_g!)
    p_st = (fx.M, fx.W)
    η = T(1e-2)
    ls_core = GeometricSolvers.Static(η)

    # 10-step oracle match for ProjectionTransport and DifferentiatedCayleyTransport across both metrics.
    for metric in (CanonicalMetric(), EuclideanMetric()),
        tr in (ProjectionTransport(), DifferentiatedCayleyTransport())

        s_new = init(prob_st, fx.Y_st,
            FactoredStiefelAdam(; metric, transport = tr, linesearch = ls_core), p_st)
        @test s_new.state.geo isa AmbientGeometry
        @test s_new.state.pt isa StiefelManifold{T}
        Y_old = StiefelManifold(copy(fx.Y_st.A))
        opt_old = TrainingOptimizer(Y_old;
            algorithm = FactoredStiefelAdam(; metric, transport = tr), linesearch = η)
        g_m = similar(fx.Y_st.A)
        for _ in 1:10
            step!!(s_new)
            prob_st.gradient(g_m, Y_old, p_st)
            optimization_step!(Y_old, opt_old, g_m)
            @test norm(s_new.state.x.A - Y_old.A) ≤ 64 * eps(T)
        end
    end

    # RotationTransport on both metrics: decreases objective, preserves YᵀK₁ ≈ 0 and A₁ + A₁ᵀ ≈ 0, O(Mk) state.
    for metric in (CanonicalMetric(), EuclideanMetric())
        s_rot = init(prob_st, fx.Y_st,
            FactoredStiefelAdam(; metric, transport = RotationTransport(),
                linesearch = GeometricSolvers.Static(T(5e-2))), p_st)
        @test s_rot.state.geo isa AmbientGeometry
        @test s_rot.state.pt isa StiefelManifold{T}
        f0 = _rayleigh_st_f(fx.Y_st, p_st)
        # Step 1: verify `K₁` matches `P_H(Y₁)(transport(Y₁, Y₀, Δ₀, K₀, RotationTransport()))`.
        g0_rot = similar(fx.Y_st.A)
        _rayleigh_st_g!(g0_rot, fx.Y_st, p_st)
        K0_rot = g0_rot - fx.Y_st.A * (fx.Y_st.A' * g0_rot)
        step!!(s_rot)
        Y1_rot = s_rot.state.pt
        Δ0_rot = copy(s_rot.state.y_step.Δ)
        K1_tr = transport(Y1_rot, fx.Y_st, Δ0_rot, K0_rot, RotationTransport())
        K1_ref = K1_tr - Y1_rot.A * (Y1_rot.A' * K1_tr)
        @test norm(s_rot.state.method_state.K₁ - K1_ref) ≤
              64 * eps(T) * max(one(T), norm(K1_ref))
        for _ in 2:10
            step!!(s_rot)
            Y = s_rot.state.pt
            ms = s_rot.state.method_state
            @test norm(Y.A' * ms.K₁) ≤ 64 * eps(T) * max(one(T), norm(ms.K₁))
            @test norm(ms.A₁ + ms.A₁') ≤ 64 * eps(T) * max(one(T), norm(ms.A₁))
        end
        @test s_rot.state.f < f0
    end

    # Vertical-gradient floor check (`ε = sqrt(eps(T)) * sqrt(sum(V_W) + sum(v_K))`):
    # a pure vertical gradient `G = Y * S` must keep the direction vertical (not blow up horizontal round-off).
    S_vert = T[0 2 -1; -2 0 3; 1 -3 0]
    prob_vert = OptimizationProblem(
        (Y, p) -> zero(T);
        gradient = (g, Y, p) -> (g .= Y.A * p; nothing))
    s_vert = init(prob_vert, fx.Y_st,
        FactoredStiefelAdam(; δ = T(1e-12),
            linesearch = GeometricSolvers.Static(T(5e-2))), S_vert)
    for _ in 1:5
        step!!(s_vert)
        Y_v = s_vert.state.pt.A
        ξ_v = s_vert.state.ξ
        @test norm(ξ_v - Y_v * (Y_v' * ξ_v)) ≤ 16 * sqrt(eps(T)) * norm(ξ_v)
    end

    # Two-pass horizontal re-orthogonalisation of K₁.
    # On `St(8, 1)`, a Cayley step of length `α = 2 - δ_ang` along `-K₀` (`‖K₀‖ = 1`) rotates `Y₀`
    # by nearly `π/2` onto `-K₀`, so `K₀ - Y₁(Y₁ᵀK₀)` cancels by `O(1 / δ_ang)`: one pass leaves
    # `‖Y₁ᵀK₁‖ / ‖K₁‖ ≈ eps(T) / δ_ang >> 64 * eps(T)`, while two passes keep `≤ 64 * eps(T)`.
    Y_mu14 = rand(Xoshiro(505), StiefelManifold{T}, 8, 1)
    g_raw = T.(randn(Xoshiro(506), 8, 1))
    K0_mu14 = g_raw .- Y_mu14.A * (Y_mu14.A' * g_raw)
    K0_mu14 ./= norm(K0_mu14)
    δ_ang = T === Float32 ? T(1e-3) : T(1e-6)
    prob_mu14 = OptimizationProblem(
        (Y, p) -> tr(p' * Y.A);
        gradient = (g, Y, p) -> (copyto!(g, p); nothing))
    s_mu14 = init(prob_mu14, Y_mu14,
        FactoredStiefelAdam(; transport = ProjectionTransport(), δ = T(1e-12),
            α_max = T(100.0), linesearch = GeometricSolvers.Static(T(2) - δ_ang)), K0_mu14)
    step!!(s_mu14)
    Y1_m14 = s_mu14.state.pt
    K1_m14 = s_mu14.state.method_state.K₁
    @test norm(K1_m14) > zero(T)
    @test norm(Y1_m14.A' * K1_m14) ≤ 64 * eps(T) * norm(K1_m14)

    # `α_max` cap on Frobenius step norm.
    α_cap = T(0.02)
    s_cap = init(prob_st, fx.Y_st,
        FactoredStiefelAdam(; α_max = α_cap, linesearch = GeometricSolvers.Static(one(T))), p_st)
    st_cap = step!!(s_cap)
    @test st_cap.stepnorm ≤ α_cap
    @test norm(s_cap.state.y_step.Δ) ≤ α_cap + 8 * eps(T)

    # Non-StiefelManifold starts throw ArgumentError.
    refusal = r"^ArgumentError: `FactoredStiefelAdam` runs on `StiefelManifold` only"
    prob_any = OptimizationProblem((x, p) -> zero(T); gradient = (g, x, p) -> (
        fill!(g, zero(T)); nothing))
    @test_throws refusal init(prob_any, T[1, 2, 3], FactoredStiefelAdam())
    @test_throws refusal init(prob_any, ones(T, 4, 2), FactoredStiefelAdam())
    @test_throws refusal init(prob_any, fx.Y_gr, FactoredStiefelAdam())
    @test_throws refusal init(prob_any, NetworkParameters((Y = fx.Y_st,)), FactoredStiefelAdam())
end

@testset "Decided edges and hostile inputs, $T" for T in REAL_ELTYPES
    fx = _make_manifold_fixtures(T, 6, 3, 601)
    ls_st = GeometricSolvers.Static(T(1e-2))
    vec_methods = (
        MomentumMethod(; α = T(0.5), linesearch = ls_st),
        Adam(; linesearch = ls_st),
        ScalarMomentAdam(; linesearch = ls_st),
        AdamWithEuclideanDecay(; λ = T(0.1), linesearch = ls_st)
    )
    st_methods = (
        MomentumMethod(; α = T(0.5), linesearch = ls_st, representation = Ambient()),
        Adam(; linesearch = ls_st),
        ScalarMomentAdam(; linesearch = ls_st),
        AdamWithEuclideanDecay(; λ = T(0.1), linesearch = ls_st),
        FactoredStiefelAdam(; linesearch = ls_st)
    )

    # (a) Non-finite objective or gradient returns NONFINITE without advancing or corrupting method_state.
    for bad_val in (T(NaN), T(Inf))
        for m in st_methods
            # Step 1 succeeds, step 2 returns non-finite objective/gradient at trial.
            calls = Ref(0)
            prob_nf_f = OptimizationProblem(
                (Y, p) -> (calls[] += 1; calls[] >= 3 ? bad_val : _procrustes_f(Y, p));
                gradient = _procrustes_g!)
            s = init(prob_nf_f, fx.Y_st, m, fx.C; rng = Xoshiro(61))
            st1 = step!!(s)
            @test st1.iterations == 1
            snap_x = copy(s.state.x.A)
            snap_ms = deepcopy(s.state.method_state)
            st2 = step!!(s)
            @test st2.code === NONFINITE && st2.iterations == 1
            @test s.state.x.A == snap_x
            if hasfield(typeof(snap_ms), :t)
                @test s.state.method_state.t == snap_ms.t == 1
            end
            for fn in fieldnames(typeof(snap_ms))
                v_now = getfield(s.state.method_state, fn)
                v_ref = getfield(snap_ms, fn)
                if v_now isa GeometricOptimizers.LiftVector
                    @test v_now.v == v_ref.v
                elseif !(fn in (:S, :A, :Ã, :K, :n², :d, :A₁_tmp, :V_W_tmp, :v_K_tmp))
                    @test v_now == v_ref
                end
            end

            # Non-finite gradient at start.
            prob_nf_g = OptimizationProblem(_procrustes_f;
                gradient = (g, Y, p) -> (fill!(g, bad_val); nothing))
            Y_nf, st_nf = solve(prob_nf_g, fx.Y_st, m, fx.C; rng = Xoshiro(62))
            @test st_nf.code === NONFINITE && st_nf.iterations == 0
            @test Y_nf.A == fx.Y_st.A
        end
    end

    # (b) Zero initial gradient stops SUCCESS at 0 iterations (including ScalarMomentAdam(; δ = 0.0)).
    prob_zero_v = OptimizationProblem((x, p) -> zero(T);
        gradient = (g, x, p) -> (fill!(g, zero(T)); nothing))
    for m in (vec_methods..., ScalarMomentAdam(; δ = zero(T), linesearch = ls_st),
        Adam(; δ = zero(T), linesearch = ls_st))
        x_z, st_z = solve(prob_zero_v, T[1.0, 2.0], m)
        @test st_z.code === SUCCESS && st_z.iterations == 0
        @test isfinite(st_z.f) && isfinite(st_z.gnorm) && x_z == T[1.0, 2.0]
    end
    prob_zero_st = OptimizationProblem((Y, p) -> zero(T);
        gradient = (g, Y, p) -> (fill!(g, zero(T)); nothing))
    for m in (st_methods..., ScalarMomentAdam(; δ = zero(T), linesearch = ls_st))
        Y_z, st_z = solve(prob_zero_st, fx.Y_st, m)
        @test st_z.code === SUCCESS && st_z.iterations == 0
        @test isfinite(st_z.f) && isfinite(st_z.gnorm) && Y_z.A == fx.Y_st.A
    end

    # (c) β₁ = 0, β₂ = 0 (and α = 0) on step 1 and step 2 match exact closed-form iterates.
    prob_q = OptimizationProblem(
        (x, p) -> sum(p .* x .^ 2) / 2;
        gradient = (g, x, p) -> (g .= p .* x; nothing))
    x0 = T[2.0, -3.0]
    d = T[1.0, 4.0]
    η_cf = T(0.1)
    δ_cf = T(0.25)

    # Momentum α = 0 -> plain steepest descent
    s_m0 = init(prob_q, x0, MomentumMethod(; α = zero(T), linesearch = GeometricSolvers.Static(η_cf)), d)
    x_ref = copy(x0)
    for _ in 1:2
        step!!(s_m0)
        x_ref = x_ref .- η_cf .* (d .* x_ref)
        @test norm(s_m0.state.x - x_ref) ≤ 16 * eps(T) * norm(x_ref)
    end

    # Adam β₁ = 0, β₂ = 0 -> x ← x - η * g / (|g| + δ)
    s_a0 = init(prob_q, x0,
        Adam(; β₁ = zero(T), β₂ = zero(T), δ = δ_cf,
            linesearch = GeometricSolvers.Static(η_cf)), d)
    x_ref = copy(x0)
    for _ in 1:2
        step!!(s_a0)
        g = d .* x_ref
        x_ref = x_ref .- η_cf .* (g ./ (abs.(g) .+ δ_cf))
        @test norm(s_a0.state.x - x_ref) ≤ 16 * eps(T) * norm(x_ref)
    end

    # ScalarMomentAdam β₁ = 0, β₂ = 0 -> x ← x - η * g / sqrt(‖g‖² + δ)
    s_s0 = init(prob_q, x0,
        ScalarMomentAdam(; β₁ = zero(T), β₂ = zero(T), δ = δ_cf,
            linesearch = GeometricSolvers.Static(η_cf)), d)
    x_ref = copy(x0)
    for _ in 1:2
        step!!(s_s0)
        g = d .* x_ref
        x_ref = x_ref .- η_cf .* (g ./ sqrt(sum(abs2, g) + δ_cf))
        @test norm(s_s0.state.x - x_ref) ≤ 16 * eps(T) * norm(x_ref)
    end

    # AdamWithEuclideanDecay β₁ = 0, β₂ = 0 -> x ← x - η * (g / (|g| + δ) + λ * x)
    λ_cf = T(0.2)
    s_w0 = init(prob_q, x0,
        AdamWithEuclideanDecay(; β₁ = zero(T), β₂ = zero(T), δ = δ_cf, λ = λ_cf,
            linesearch = GeometricSolvers.Static(η_cf)), d)
    x_ref = copy(x0)
    for _ in 1:2
        step!!(s_w0)
        g = d .* x_ref
        x_ref = x_ref .- η_cf .* (g ./ (abs.(g) .+ δ_cf) .+ λ_cf .* x_ref)
        @test norm(s_w0.state.x - x_ref) ≤ 16 * eps(T) * norm(x_ref)
    end

    # FactoredStiefelAdam β₁ = 0, β₂ = 0 on step 1 and step 2 is finite and matches old core.
    prob_st = OptimizationProblem(_rayleigh_st_f; gradient = _rayleigh_st_g!)
    s_f0 = init(prob_st, fx.Y_st,
        FactoredStiefelAdam(; β₁ = zero(T), β₂ = zero(T), δ = δ_cf,
            linesearch = GeometricSolvers.Static(η_cf)), (fx.M, fx.W))
    Y_f0_old = StiefelManifold(copy(fx.Y_st.A))
    opt_f0 = TrainingOptimizer(Y_f0_old;
        algorithm = FactoredStiefelAdam(; β₁ = zero(T), β₂ = zero(T), δ = δ_cf),
        linesearch = η_cf)
    g_f0 = similar(fx.Y_st.A)
    for _ in 1:2
        st_f0 = step!!(s_f0)
        @test isfinite(st_f0.f) && isfinite(st_f0.gnorm)
        prob_st.gradient(g_f0, Y_f0_old, (fx.M, fx.W))
        optimization_step!(Y_f0_old, opt_f0, g_f0)
        @test norm(s_f0.state.x.A - Y_f0_old.A) ≤ 64 * eps(T)
    end

    # (d) Empty vector `T[]` stops SUCCESS at 0 iterations.
    prob_empty = OptimizationProblem((x, p) -> sum(abs2, x);
        gradient = (g, x, p) -> (g .= 2 .* x; nothing))
    for m in vec_methods
        x_e, st_e = solve(prob_empty, T[], m)
        @test x_e isa Vector{T} && isempty(x_e)
        @test st_e.code === SUCCESS && st_e.iterations == 0
    end

    # (e) Range ends: `a_tiny = sqrt(floatmin(T)) / 2^30` and `a_big = 1e4`.
    a_tiny = sqrt(floatmin(T)) / T(2)^30
    a_big = T(1e4)
    prob_tiny_st = OptimizationProblem((Y, p) -> a_tiny * tr(p' * Y.A);
        gradient = (g, Y, p) -> (g .= a_tiny .* p; nothing))
    prob_big_st = OptimizationProblem((Y, p) -> a_big * _procrustes_f(Y, p);
        gradient = (g, Y, p) -> (_procrustes_g!(g, Y, p); g .*= a_big; nothing))
    for m in st_methods
        # With g_reltol = 0, tiny gradient must NOT spuriously underflow to SUCCESS.
        _, st_tiny = solve(prob_tiny_st, fx.Y_st, m, fx.C;
            g_reltol = 0, max_iterations = 2, rng = Xoshiro(63))
        @test st_tiny.code !== SUCCESS
        @test st_tiny.gnorm > zero(T) && isfinite(st_tiny.gnorm)
        # Large gradient 1e4 takes finite steps.
        Y_big, st_big = solve(prob_big_st, fx.Y_st, m, fx.C;
            max_iterations = 3, rng = Xoshiro(64))
        @test st_big.iterations == 3 && isfinite(st_big.f) && isfinite(st_big.gnorm)
        @test all(isfinite, Y_big.A)
    end
end

@testset "JLArray vector backend keeps method state on device, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem(
        (x, p) -> sum(p .* x .^ 2) / 2 - sum(x);
        gradient = (g, x, p) -> (g .= p .* x .- 1; nothing))
    x0, d = T[1, -2, 3], T[1, 4, 10]
    ls = GeometricSolvers.Static(T(1e-2))
    for m in (
        MomentumMethod(; α = T(0.5), linesearch = ls),
        Adam(; linesearch = ls),
        ScalarMomentAdam(; linesearch = ls),
        AdamWithEuclideanDecay(; λ = T(0.1), linesearch = ls))
        s_h = init(prob, x0, m, d)
        s_d = init(prob, JLArray(copy(x0)), m, JLArray(copy(d)))
        # Verify method state arrays live on JLArray (not host Array).
        ms = s_d.state.method_state
        for fn in fieldnames(typeof(ms))
            v = getfield(ms, fn)
            v isa AbstractArray && @test v isa JLArray{T}
        end
        for _ in 1:5
            step!!(s_h)
            step!!(s_d)
            @test s_d.state.x isa JLArray{T, 1}
            @test norm(Array(s_d.state.x) - s_h.state.x) ≤
                  64 * eps(T) * max(one(T), norm(x0))
        end
    end
end
