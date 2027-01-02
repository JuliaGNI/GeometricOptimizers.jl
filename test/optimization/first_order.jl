# First-order methods on the solve core: `MomentumMethod`, `Adam`, `ScalarMomentAdam`,
# `AdamWithEuclideanDecay`, and `FactoredStiefelAdam`.

using CommonSolve: CommonSolve
using GeometricOptimizers
using GeometricOptimizers: Ambient, AmbientGeometry, AmbientStep, GeometricSolvers, Lift,
                           LiftGeometry, LINESEARCH_FAILED, MAXITERS, NONFINITE,
                           OptimizationOptions, OptimizationStatus, STALLED, SUCCESS,
                           change_precision, core_method, direction!!, gradient_rep!!,
                           riemannian_norm, step!!
using LinearAlgebra: Diagonal, I, norm, tr
using NeuralNetworkParameters: NetworkParameters, params
using Random: Random, Xoshiro
using SimpleSolvers: SimpleSolvers
using Test

include("../helpers/eltypes.jl")
include("../helpers/allocations.jl")

# Shared top-level problem functions keep concrete `OptimizationProblem` types across testsets so
# cold compilation stays well under the 60 s core budget.
function _wquad_f(x, p)
    s = zero(eltype(x))
    for i in eachindex(x, p)
        s += p[i] * x[i]^2 / 2
    end
    s
end
_wquad_g!(g, x, p) = (g .= p .* x; nothing)

_shift_quad_f(x, p) = sum(abs2, x .- p) / 2
_shift_quad_g!(g, x, p) = (g .= x .- p; nothing)

_lin_vec_f(x, p) = sum(p .* x)
_lin_vec_g!(g, x, p) = (copyto!(g, p); nothing)

_bad_g_vec_f(x, _) = sum(abs2, x) / 2
_bad_g_vec_g!(g, x, _) = (g .= .-x; nothing)

_rayleigh_st_f(Y, p) = -tr(Y.A' * p[1] * Y.A * p[2])
_rayleigh_st_g!(g, Y, p) = (g .= -2 .* (p[1] * Y.A * p[2]); nothing)

_procrustes_f(Y, p) = sum(abs2, Y.A .- p) / 2
_procrustes_g!(g, Y, p) = (g .= Y.A .- p; nothing)

_lin_st_f(Y, p) = tr(p' * Y.A)
_lin_st_g!(g, Y, p) = (copyto!(g, p); nothing)

_vert_st_f(Y, _) = zero(eltype(Y.A))
_vert_st_g!(g, Y, S) = (g .= Y.A * S; nothing)

_rayleigh_gr_f(Y, p) = -tr(Y.A' * p * Y.A)
_rayleigh_gr_g!(g, Y, p) = (g .= -2 .* (p * Y.A); nothing)

_mix_ywv_f(ps, p) = _procrustes_f(ps.Y, p) + sum(abs2, ps.W) / 2 + sum(abs2, ps.v) / 2
function _mix_ywv_g!(g, ps, p)
    _procrustes_g!(g.Y, ps.Y, p)
    g.W .= ps.W
    g.v .= ps.v
    nothing
end

_mix_yw_f(ps, p) = _procrustes_f(ps.Y, p) + sum(abs2, ps.w) / 2
_mix_yw_g!(g, ps, p) = (_procrustes_g!(g.Y, ps.Y, p); g.w .= ps.w; nothing)

function _mix_yzv_f(ps, p)
    _procrustes_f(ps.Y, p.C) + _rayleigh_gr_f(ps.Z, p.M) + sum(abs2, ps.v) / 2
end
function _mix_yzv_g!(g, ps, p)
    _procrustes_g!(g.Y, ps.Y, p.C)
    _rayleigh_gr_g!(g.Z, ps.Z, p.M)
    g.v .= ps.v
    nothing
end

function _two_st_tree_f(ps, p)
    _procrustes_f(ps.Y1, p.C1) + _procrustes_f(ps.Y2, p.C2) + sum(abs2, ps.v) / 2
end
function _two_st_tree_g!(g, ps, p)
    _procrustes_g!(g.Y1, ps.Y1, p.C1)
    _procrustes_g!(g.Y2, ps.Y2, p.C2)
    g.v .= ps.v
    nothing
end

# Parameterised failing-objective helper: `p = (C, counter_ref, fail_at, fail_val)` where
# `fail_val === nothing` throws an error and a float returns that non-finite value.
function _faulty_procrustes_f(Y, p)
    C, counter, fail_at, fail_val = p
    counter[] += 1
    if counter[] >= fail_at
        fail_val === nothing && error("reorth boom")
        return fail_val
    end
    _procrustes_f(Y, C)
end
_faulty_procrustes_g!(g, Y, p) = _procrustes_g!(g, Y, p[1])

function _faulty_vec_f(x, p)
    d, counter, fail_at, fail_val = p
    counter[] += 1
    counter[] >= fail_at && return fail_val
    _wquad_f(x, d)
end
_faulty_vec_g!(g, x, p) = _wquad_g!(g, x, p[1])

# Finite-value/gradient problem ignoring non-finite entries in `x` (for `take_step!!` `_finite_point` tests).
_const_one_f(x, p) = one(p)
_const_one_g!(g::AbstractArray, x, p) = (fill!(g, p); nothing)
function _const_one_g!(g::NetworkParameters, x, p)
    for v in values(params(g))
        fill!(v, p)
    end
    nothing
end

const PROB_WQUAD = OptimizationProblem(_wquad_f; gradient = _wquad_g!)
const PROB_SHIFT = OptimizationProblem(_shift_quad_f; gradient = _shift_quad_g!)
const PROB_LIN_V = OptimizationProblem(_lin_vec_f; gradient = _lin_vec_g!)
const PROB_BAD_V = OptimizationProblem(_bad_g_vec_f; gradient = _bad_g_vec_g!)
const PROB_RAY_ST = OptimizationProblem(_rayleigh_st_f; gradient = _rayleigh_st_g!)
const PROB_PROC = OptimizationProblem(_procrustes_f; gradient = _procrustes_g!)
const PROB_LIN_ST = OptimizationProblem(_lin_st_f; gradient = _lin_st_g!)
const PROB_VERT_ST = OptimizationProblem(_vert_st_f; gradient = _vert_st_g!)
const PROB_RAY_GR = OptimizationProblem(_rayleigh_gr_f; gradient = _rayleigh_gr_g!)
const PROB_MIX_YWV = OptimizationProblem(_mix_ywv_f; gradient = _mix_ywv_g!)
const PROB_MIX_YW = OptimizationProblem(_mix_yw_f; gradient = _mix_yw_g!)
const PROB_MIX_YZV = OptimizationProblem(_mix_yzv_f; gradient = _mix_yzv_g!)
const PROB_TWO_ST = OptimizationProblem(_two_st_tree_f; gradient = _two_st_tree_g!)
const PROB_FAULTY_PROC = OptimizationProblem(
    _faulty_procrustes_f; gradient = _faulty_procrustes_g!)
const PROB_FAULTY_VEC = OptimizationProblem(_faulty_vec_f; gradient = _faulty_vec_g!)
const PROB_CONST_ONE = OptimizationProblem(_const_one_f; gradient = _const_one_g!)

function _assert_ms_equal(ms_now, ms_ref)
    for fn in fieldnames(typeof(ms_ref))
        fn in (:S, :A, :Ã, :K, :n², :d, :A₁_tmp, :V_W_tmp, :v_K_tmp) && continue
        v_now = getfield(ms_now, fn)
        v_ref = getfield(ms_ref, fn)
        _assert_ms_field_equal(v_now, v_ref)
    end
end
function _assert_ms_field_equal(a::GeometricOptimizers.LiftVector, b::GeometricOptimizers.LiftVector)
    @test a.v == b.v
end
function _assert_ms_field_equal(a::NamedTuple, b::NamedTuple)
    for k in keys(b)
        _assert_ms_field_equal(getfield(a, k), getfield(b, k))
    end
end
_assert_ms_field_equal(a, b) = @test a == b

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
        @test_throws r"^ArgumentError: δ must be finite and nonnegative$" Adam(;
            δ = bad_nonneg)
        @test_throws r"^ArgumentError: δ must be finite and nonnegative$" ScalarMomentAdam(;
            δ = bad_nonneg)
        @test_throws r"^ArgumentError: δ must be finite and nonnegative$" AdamWithEuclideanDecay(;
            δ = bad_nonneg)
        @test_throws r"^ArgumentError: λ must be finite and nonnegative$" AdamWithEuclideanDecay(;
            λ = bad_nonneg)
    end
    # Reject `Bool` for numeric coefficients in both outer and inner constructors.
    bool_pat = r"^ArgumentError: .*not a Bool"
    for b in (false, true)
        @test_throws bool_pat MomentumMethod(; α = b)
        @test_throws bool_pat MomentumMethod{Float64}(b)
        @test_throws bool_pat Adam(; β₁ = b)
        @test_throws bool_pat Adam(; β₂ = b)
        @test_throws bool_pat Adam(; δ = b)
        @test_throws bool_pat Adam{Float64}(b, 0.99, 1e-8)
        @test_throws bool_pat ScalarMomentAdam(; β₁ = b)
        @test_throws bool_pat ScalarMomentAdam(; β₂ = b)
        @test_throws bool_pat ScalarMomentAdam(; δ = b)
        @test_throws bool_pat AdamWithEuclideanDecay(; β₁ = b)
        @test_throws bool_pat AdamWithEuclideanDecay(; β₂ = b)
        @test_throws bool_pat AdamWithEuclideanDecay(; δ = b)
        @test_throws bool_pat AdamWithEuclideanDecay(; λ = b)
        @test_throws bool_pat FactoredStiefelAdam(; β₁ = b)
        @test_throws bool_pat FactoredStiefelAdam(; β₂ = b)
        @test_throws bool_pat FactoredStiefelAdam(; δ = b)
        @test_throws bool_pat FactoredStiefelAdam(; α_max = b)
        @test_throws bool_pat FactoredStiefelAdam{Float64}(
            0.9, 0.99, 1e-8, b, CanonicalMetric(), ProjectionTransport())
    end

    # δ = 0 is valid on Adam, ScalarMomentAdam, AdamWithEuclideanDecay; λ = 0 is valid on AdamWithEuclideanDecay.
    @test Adam(; δ = 0.0).δ === 0.0
    @test ScalarMomentAdam(; δ = 0.0).δ === 0.0
    @test AdamWithEuclideanDecay(; δ = 0.0, λ = 0.0).λ === 0.0

    # `α_max` validation (`α_max ≤ 0`, `NaN`, `Inf`, non-Real, `Bool`). `ScalarMomentAdam` refuses
    # `Inf`, because `nothing` switches its cap off.
    for bad_amax in (0.0, -0.0, -1.0, NaN, -Inf)
        @test_throws r"^ArgumentError: α_max must be positive" ScalarMomentAdam(;
            α_max = bad_amax)
        @test_throws r"^ArgumentError: α_max must be positive" FactoredStiefelAdam(;
            α_max = bad_amax)
    end
    @test_throws r"^ArgumentError: α_max must be finite$" ScalarMomentAdam(; α_max = Inf)
    @test_throws r"^ArgumentError: α_max = 1.0e300 is Inf in Float32, and α_max must be finite$" core_method(
        Float32, ScalarMomentAdam(; α_max = 1e300))
    # `FactoredStiefelAdam` and `DirectScalarMomentAdam` accept an infinite `α_max` or `δ`.
    for M in (FactoredStiefelAdam, DirectScalarMomentAdam)
        @test M(; α_max = Inf).α_max === Inf
        @test M(; δ = Inf).δ === Inf
        @test change_precision(Float32, M(; α_max = Inf)).α_max === Inf32
        @test change_precision(Float32, M(; δ = Inf)).δ === Inf32
    end
    for bad_amax_type in (true, false, "1.0", :max)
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

@testset "The printed form of a method evaluates to an equal method, $T" for T in REAL_ELTYPES
    # Evaluate in a fresh module with only public exports visible (plus the `GeometricSolvers`
    # module binding) so missing module qualification on unexported types (`Lift`, `Ambient`,
    # exponential algorithms) is caught.
    mod = Module()
    Core.eval(mod, :(using GeometricOptimizers))
    Core.eval(mod, :(using GeometricOptimizers: GeometricSolvers))
    roundtrip(x) = Core.eval(mod, Meta.parse(repr(x; context = :module => mod)))

    retractions = (
        Cayley(), Geodesic(), Geodesic(GeometricOptimizers.ScaledSquaring(T(0.25))),
        Geodesic(GeometricOptimizers.NativePade(T(0.25))),
        Geodesic(GeometricOptimizers.TaylorSeries()))
    transports = (
        RotationTransport(), ProjectionTransport(), DifferentiatedCayleyTransport())
    metrics = (CanonicalMetric(), EuclideanMetric())
    representations = (nothing, map(r -> Lift(; retraction = r), retractions)...,
        (Ambient(; metric, transport) for metric in metrics, transport in transports)...,
        (Ambient(; metric, transport, retraction)
        for metric in metrics,
        transport in transports[1:2], retraction in retractions[2:4])...)
    searches = (
        GeometricSolvers.Static(0.1), GeometricSolvers.Backtracking(; expand = true),
        GeometricSolvers.Bisection(), GeometricSolvers.StrongWolfe(; approximate = true))
    linesearches = (nothing,
        map(ls -> GeometricOptimizers._adapt_linesearch(T, ls, nothing), searches)...)

    # Each option prints on its own, so every representation goes with one line search and every line
    # search with one representation.
    for (linesearch, representation) in (
        map(rep -> (last(linesearches), rep), representations)...,
        map(ls -> (ls, Lift()), linesearches)...)
        @test roundtrip(representation) === representation
        for m in (GradientMethod(; linesearch, representation),
            MomentumMethod{T}(0.3, linesearch, representation),
            Adam{T}(0.8, 0.95, 1e-6, linesearch, representation),
            ScalarMomentAdam{T}(
            0.8, 0.95, 1e-6, false, nothing, linesearch, representation),
            ScalarMomentAdam{T}(0.8, 0.95, 1e-6, true, 0.3, linesearch, representation),
            AdamWithEuclideanDecay{T}(0.8, 0.95, 1e-6, 0.03, linesearch, representation))
            @test roundtrip(m) === m
        end
    end
    for metric in metrics, transport in transports, α_max in (0.3, Inf)
        m = FactoredStiefelAdam{T}(
            0.8, 0.95, 1e-6, α_max, metric, transport, last(linesearches))
        @test roundtrip(m) === m
    end
end

@testset "Method-state lifecycle, AmbientStep retention, rollback, and frame invalidation, $T" for T in REAL_ELTYPES
    fx = _make_manifold_fixtures(T, 6, 3, 101)
    p_st = (fx.M, fx.W)
    p_st_big = (T(50) .* fx.M, fx.W)
    rep_rot = Ambient(; metric = CanonicalMetric(), transport = RotationTransport())
    m_bt = MomentumMethod(;
        α = T(0.5),
        linesearch = GeometricSolvers.Backtracking(; expand = true),
        representation = rep_rot)

    # Multi-trial line search must transport momentum using the AmbientStep for the accepted α.
    s_bt = init(PROB_RAY_ST, fx.Y_st, m_bt, p_st_big)
    st1 = step!!(s_bt)
    @test st1.f_calls > 2
    g0 = similar(fx.Y_st.A)
    _rayleigh_st_g!(g0, fx.Y_st, p_st_big)
    g0_tan = rgrad(fx.Y_st, g0)
    α1 = st1.stepnorm / riemannian_norm(s_bt.state.geo, fx.Y_st, -g0_tan)
    Δ1 = -α1 .* g0_tan
    Y1_ref = cayley_direct(fx.Y_st, Δ1)
    p1_ref = transport(Y1_ref, fx.Y_st, Δ1, g0_tan, RotationTransport())
    @test norm(s_bt.state.x.A - Y1_ref.A) ≤ 16 * eps(T) * max(one(T), norm(Y1_ref.A))
    @test norm(s_bt.state.method_state.p - p1_ref) ≤
          16 * eps(T) * max(one(T), norm(p1_ref))

    # Re-retraction to an earlier trial inside `take_step!!` (`state.yα != α`) updates `y_step`.
    s_re = init(PROB_RAY_ST, fx.Y_st, m_bt, p_st_big)
    GeometricOptimizers.evaluate!!(s_re)
    direction!!(s_re.state, s_re.method)
    GeometricOptimizers.clear_trials!!(s_re.state)
    line = GeometricOptimizers.ObjectiveLine(s_re.state, PROB_RAY_ST, p_st_big)
    α_good, α_bad = T(1e-3), T(1.0)
    φ_good = GeometricSolvers.φ(line, α_good)
    _ = GeometricSolvers.φ(line, α_bad)
    @test s_re.state.yα == α_bad
    @test GeometricOptimizers.take_step!!(
        s_re.state, s_re.method, PROB_RAY_ST, p_st_big, α_good, φ_good) === SUCCESS
    Δ_good = -α_good .* g0_tan
    Y_good_ref = cayley_direct(fx.Y_st, Δ_good)
    p_good_ref = transport(Y_good_ref, fx.Y_st, Δ_good, g0_tan, RotationTransport())
    @test norm(s_re.state.method_state.p - p_good_ref) ≤
          16 * eps(T) * max(one(T), norm(p_good_ref))

    # `solve!(solver, x₀, p)` resets `method_state`; `step!!(solver, p)` preserves it.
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
        solver = init(PROB_SHIFT, x0_vec, m, p1_vec; max_iterations = 5)
        x_a, st_a = solve!(solver, copy(x0_vec), p1_vec)
        x_b, st_b = solve!(solver, copy(x0_vec), p1_vec)
        @test x_a == x_b && st_a == st_b
        s_mb = init(PROB_SHIFT, x0_vec, m, p1_vec)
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
        s_fresh = init(PROB_SHIFT, x_after1, m, p2_vec)
        step!!(s_fresh)
        @test s_mb.state.x != s_fresh.state.x
    end
    m_fsa = FactoredStiefelAdam(; linesearch = ls_st)
    s_fsa = init(PROB_RAY_ST, fx.Y_st, m_fsa, p_st; max_iterations = 5)
    Y_a, st_fa = solve!(s_fsa, StiefelManifold(copy(fx.Y_st.A)), p_st)
    Y_b, st_fb = solve!(s_fsa, StiefelManifold(copy(fx.Y_st.A)), p_st)
    @test Y_a.A == Y_b.A && st_fa == st_fb
    s_fsa_mb = init(PROB_RAY_ST, fx.Y_st, m_fsa, p_st)
    step!!(s_fsa_mb, p_st)
    @test s_fsa_mb.state.method_state.t == 1
    Y_after1 = StiefelManifold(copy(s_fsa_mb.state.x.A))
    p_st2 = (fx.M .* T(2), fx.W)
    step!!(s_fsa_mb, p_st2)
    @test s_fsa_mb.state.method_state.t == 2
    s_fsa_fresh = init(PROB_RAY_ST, Y_after1, m_fsa, p_st2)
    step!!(s_fsa_fresh)
    @test s_fsa_mb.state.x.A != s_fsa_fresh.state.x.A

    # `reorthonormalize_every` rollback across ALL three paths:
    # (1) exception in `catch`, (2) post-projection `NaN`, (3) `reorthonormalize!! === nothing`.
    Y_drifted = StiefelManifold((one(T) + T(1e-3)) .* fx.Y_st.A)
    Y_zero = StiefelManifold(zeros(T, 6, 3))
    C_rank1 = repeat(T[1, 2, 3, 4, 5, 6], 1, 3)
    st_methods = (
        MomentumMethod(; α = T(0.5), linesearch = ls_st, representation = Ambient()),
        MomentumMethod(; α = T(0.5), linesearch = ls_st, representation = Lift()),
        Adam(; linesearch = ls_st),
        ScalarMomentAdam(; linesearch = ls_st),
        AdamWithEuclideanDecay(; λ = T(0.0), linesearch = ls_st),
        FactoredStiefelAdam(; linesearch = ls_st)
    )
    for m in st_methods
        # (1) Exception rollback
        s_ex = init(PROB_FAULTY_PROC, Y_drifted, m, (fx.C, Ref(0), 4, nothing);
            reorthonormalize_every = 2, rng = Xoshiro(77))
        step!!(s_ex)
        snap = (copy(s_ex.state.x.A), s_ex.state.f, copy(s_ex.state.g),
            s_ex.state.gnorm, s_ex.state.stepnorm, deepcopy(s_ex.state.method_state))
        @test_throws "reorth boom" step!!(s_ex)
        @test s_ex.state.held && s_ex.state.x.A == snap[1] && s_ex.state.f == snap[2] &&
              s_ex.state.g == snap[3] && s_ex.state.gnorm == snap[4] &&
              s_ex.state.stepnorm == snap[5]
        _assert_ms_equal(s_ex.state.method_state, snap[6])

        # (2) Post-projection non-finite objective rollback
        s_nan = init(PROB_FAULTY_PROC, Y_drifted, m, (fx.C, Ref(0), 4, T(NaN));
            reorthonormalize_every = 2, rng = Xoshiro(77))
        step!!(s_nan)
        snap_n = (copy(s_nan.state.x.A), s_nan.state.f, copy(s_nan.state.g),
            s_nan.state.gnorm, s_nan.state.stepnorm, deepcopy(s_nan.state.method_state))
        st_nan = step!!(s_nan)
        @test st_nan.code === NONFINITE && st_nan.iterations == 1
        @test s_nan.state.held && s_nan.state.x.A == snap_n[1] &&
              s_nan.state.f == snap_n[2] && s_nan.state.g == snap_n[3] &&
              s_nan.state.gnorm == snap_n[4] && s_nan.state.stepnorm == snap_n[5]
        _assert_ms_equal(s_nan.state.method_state, snap_n[6])

        # (3) `reorthonormalize!! === nothing` rollback (rank-1 matrix fails `_cholesky_qr2`)
        s_rn = init(PROB_PROC, Y_zero, m, C_rank1;
            reorthonormalize_every = 2, rng = Xoshiro(77))
        step!!(s_rn)
        snap_r = (copy(s_rn.state.x.A), s_rn.state.f, copy(s_rn.state.g),
            s_rn.state.gnorm, s_rn.state.stepnorm, deepcopy(s_rn.state.method_state))
        st_rn = step!!(s_rn)
        @test st_rn.code === NONFINITE && st_rn.iterations == 1
        @test s_rn.state.held && s_rn.state.x.A == snap_r[1] &&
              s_rn.state.f == snap_r[2] && s_rn.state.g == snap_r[3] &&
              s_rn.state.gnorm == snap_r[4] && s_rn.state.stepnorm == snap_r[5]
        _assert_ms_equal(s_rn.state.method_state, snap_r[6])
    end

    # `take_step!!` with non-finite `state.y` while `trial.f` and `gnorm` are finite returns
    # `NONFINITE` without mutating `state.pt` or `state.method_state` across all four geometries.
    for (x0, m, corrupt!) in (
        (T[1, 2], Adam(; linesearch = ls_st), st -> (st.y[2] = T(Inf))),
        (fx.Y_st,
        MomentumMethod(; α = T(0.5), linesearch = ls_st, representation = Ambient()),
        st -> (st.y.A[1, 1] = T(NaN))),
        (fx.Y_st, Adam(; linesearch = ls_st, representation = Lift()),
        st -> (st.y.λ[1, 1] = T(NaN))),
        (NetworkParameters((Y = fx.Y_st, w = T[1, 2])),
        Adam(; linesearch = ls_st, representation = Lift()),
        st -> (st.y.w[2] = T(-Inf))))
        s_nf = init(PROB_CONST_ONE, x0, m, one(T); rng = Xoshiro(88))
        step!!(s_nf)
        snap_pt = deepcopy(s_nf.state.pt)
        snap_ms = deepcopy(s_nf.state.method_state)
        direction!!(s_nf.state, s_nf.method)
        GeometricOptimizers.clear_trials!!(s_nf.state)
        s_nf.state.yα = T(1e-2)
        corrupt!(s_nf.state)
        f_before, g_before = s_nf.state.f_calls, s_nf.state.g_calls
        code = GeometricOptimizers.take_step!!(
            s_nf.state, s_nf.method, PROB_CONST_ONE, one(T), T(1e-2), one(T))
        @test code === NONFINITE
        @test s_nf.state.f_calls == f_before && s_nf.state.g_calls == g_before
        _assert_ms_equal(s_nf.state.method_state, snap_ms)
        if snap_pt isa GlobalSection
            @test s_nf.state.pt.Y.A == snap_pt.Y.A && s_nf.state.pt.λ == snap_pt.λ
        elseif snap_pt isa NamedTuple
            @test s_nf.state.pt.Y.Y.A == snap_pt.Y.Y.A && s_nf.state.pt.w == snap_pt.w
        elseif snap_pt isa StiefelManifold
            @test s_nf.state.pt.A == snap_pt.A
        else
            @test s_nf.state.pt == snap_pt
        end
    end

    # Lift frame invalidation on external `state.x` edit vs parameter-only preservation.
    Y3_0 = StiefelManifold(T[1; 0; 0;;])
    Y3_1 = StiefelManifold(T[0; 1; 0;;])
    C3 = T[0.5; -1.2; 0.8;;]
    for m_inv in (
        MomentumMethod(; α = T(0.8), linesearch = ls_st, representation = Lift()),
        ScalarMomentAdam(; linesearch = ls_st, representation = Lift()))
        # Two solvers with different RNG seeds externally jumped to `Y3_1` must invalidate old lift
        # moments so the next step is independent of the replacement section `pt.λ`.
        s1 = init(PROB_PROC, Y3_0, m_inv, C3; rng = Xoshiro(11))
        s2 = init(PROB_PROC, Y3_0, m_inv, C3; rng = Xoshiro(22))
        step!!(s1)
        step!!(s2)
        copyto!(s1.state.x.A, Y3_1.A)
        copyto!(s2.state.x.A, Y3_1.A)
        step!!(s1, C3)
        step!!(s2, C3)
        @test norm(s1.state.x.A - s2.state.x.A) ≤ 64 * eps(T)
        # Parameter-only `step!!(solver, p)` retains `pt.λ` and preserves moments.
        s_keep = init(PROB_PROC, Y3_0, m_inv, C3; rng = Xoshiro(11))
        step!!(s_keep)
        λ_before = copy(s_keep.state.pt.λ)
        x_after1 = StiefelManifold(copy(s_keep.state.x.A))
        C3_b = T[-0.3; 0.7; 1.1;;]
        s_keep.p = C3_b
        GeometricOptimizers.evaluate!!(s_keep)
        @test s_keep.state.pt.λ == λ_before
        step!!(s_keep, C3_b)
        s_fresh_k = init(PROB_PROC, x_after1, m_inv, C3_b; rng = Xoshiro(11))
        step!!(s_fresh_k)
        @test norm(s_keep.state.x.A - s_fresh_k.state.x.A) > 64 * eps(T)
    end
    for m_ad_inv in (Adam(; linesearch = ls_st, representation = Lift()),
        AdamWithEuclideanDecay(; λ = T(0.1), linesearch = ls_st, representation = Lift()))
        s_ad = init(PROB_PROC, Y3_0, m_ad_inv, C3; rng = Xoshiro(11))
        step!!(s_ad)
        @test s_ad.state.method_state.t == 1
        # Parameter-only call preserves `t == 1` -> after step 2, `t == 2`.
        step!!(s_ad, T[-0.3; 0.7; 1.1;;])
        @test s_ad.state.method_state.t == 2
        # External point jump invalidates frame -> resets `t` to 0 before step, so `t == 1` after step.
        copyto!(s_ad.state.x.A, Y3_1.A)
        step!!(s_ad, C3)
        @test s_ad.state.method_state.t == 1
    end
    # Per-leaf invalidation in a `TreeGeometry`: editing only `Y1` zeroes `Y1`'s momentum while
    # preserving `Y2`'s and `v`'s momentum.
    Y4_a = StiefelManifold(T[1; 0; 0; 0;;])
    Y4_b = StiefelManifold(T[0; 1; 0; 0;;])
    ps_two = NetworkParameters((
        Y1 = StiefelManifold(copy(Y4_a.A)), Y2 = StiefelManifold(copy(Y4_a.A)), v = T[1, -2]))
    p_two = (C1 = T[0.2; 0.9; -0.4; 0.5;;], C2 = T[-0.3; 0.6; 0.8; -0.2;;])
    s_tree = init(PROB_TWO_ST, ps_two,
        MomentumMethod(; α = T(0.8), linesearch = ls_st, representation = Lift()), p_two;
        rng = Xoshiro(19))
    step!!(s_tree)
    p_y2_before = copy(s_tree.state.method_state.p.Y2.v)
    p_v_before = copy(s_tree.state.method_state.p.v)
    @test norm(p_y2_before) > zero(T) && norm(p_v_before) > zero(T)
    copyto!(s_tree.state.x.Y1.A, Y4_b.A)
    GeometricOptimizers.evaluate!!(s_tree)
    @test iszero(s_tree.state.method_state.p.Y1.v)
    @test s_tree.state.method_state.p.Y2.v == p_y2_before
    @test s_tree.state.method_state.p.v == p_v_before

    # Frame invalidation on `St(2, 2)` empty-complement `I -> -I` under `Lift`.
    Y22_I = StiefelManifold(Matrix{T}(I, 2, 2))
    Y22_negI = StiefelManifold(-Matrix{T}(I, 2, 2))
    C22 = T[0.5 -1.2; 0.8 0.3]
    for m_22 in (
        MomentumMethod(; α = T(0.8), linesearch = ls_st, representation = Lift()),
        Adam(; linesearch = ls_st, representation = Lift()),
        ScalarMomentAdam(; linesearch = ls_st, representation = Lift()))
        s22 = init(PROB_PROC, Y22_I, m_22, C22; rng = Xoshiro(41))
        step!!(s22)
        copyto!(s22.state.x.A, Y22_negI.A)
        GeometricOptimizers.evaluate!!(s22)
        ms22 = s22.state.method_state
        if m_22 isa MomentumMethod
            @test iszero(ms22.p.v)
        elseif m_22 isa Adam
            @test iszero(ms22.m₁.v) && iszero(ms22.rms₂.v) && ms22.t == 0
        else
            @test iszero(ms22.m₁.v) && iszero(ms22.rms₂) && ms22.t == 0
        end
        step!!(s22, C22)
        s22_fresh = init(PROB_PROC, Y22_negI, m_22, C22; rng = Xoshiro(41))
        step!!(s22_fresh)
        @test norm(s22.state.x.A - s22_fresh.state.x.A) ≤ 64 * eps(T)
    end

    # Frame invalidation on `St(4, 2)` complement-preserving rotation `Y -> Y * Q` (`pt.λ` stays
    # orthogonal and unchanged, yet `!(pt.Y.A == ref.Y.A)` invalidates stored moments).
    Y42_0 = StiefelManifold(T[1 0; 0 1; 0 0; 0 0])
    Y42_rot = StiefelManifold(T[0 1; -1 0; 0 0; 0 0])
    C42_vert = T[0 1; -1 0; 0 0; 0 0]
    for m_42 in (
        MomentumMethod(; α = T(0.8), linesearch = ls_st, representation = Lift()),
        Adam(; linesearch = ls_st, representation = Lift()),
        ScalarMomentAdam(; linesearch = ls_st, representation = Lift()))
        s42 = init(PROB_PROC, Y42_0, m_42, C42_vert; rng = Xoshiro(42))
        step!!(s42)
        ms42 = s42.state.method_state
        if m_42 isa MomentumMethod
            @test !iszero(ms42.p.v)
        elseif m_42 isa Adam
            @test !iszero(ms42.m₁.v) && !iszero(ms42.rms₂.v) && ms42.t == 1
        else
            @test !iszero(ms42.m₁.v) && !iszero(ms42.rms₂) && ms42.t == 1
        end
        λ_42_before = copy(s42.state.pt.λ)
        copyto!(s42.state.x.A, Y42_rot.A)
        GeometricOptimizers.evaluate!!(s42)
        @test s42.state.pt.λ == λ_42_before
        if m_42 isa MomentumMethod
            @test iszero(ms42.p.v)
        elseif m_42 isa Adam
            @test iszero(ms42.m₁.v) && iszero(ms42.rms₂.v) && ms42.t == 0
        else
            @test iszero(ms42.m₁.v) && iszero(ms42.rms₂) && ms42.t == 0
        end
    end

    # Frame invalidation on `Ambient` `MomentumMethod`, `ScalarMomentAdam` and
    # `FactoredStiefelAdam`: `St(2, 2)` `I -> -I` and `St(4, 2)` `[I; 0] -> [0; I]`.
    Y42_bot = StiefelManifold(T[0 0; 0 0; 1 0; 0 1])
    C42_gen = T[0.5 -1.2; 0.8 0.3; -0.4 0.7; 0.9 -0.6]
    for (Y_a0, Y_a1, C_a) in ((Y22_I, Y22_negI, C22), (Y42_0, Y42_bot, C42_gen))
        for m_amb in (
            MomentumMethod(; α = T(0.8), linesearch = ls_st, representation = Ambient()),
            ScalarMomentAdam(; linesearch = ls_st),
            FactoredStiefelAdam(; linesearch = ls_st))
            sa = init(PROB_PROC, Y_a0, m_amb, C_a)
            step!!(sa)
            msa = sa.state.method_state
            if m_amb isa MomentumMethod
                @test !iszero(msa.p)
            elseif m_amb isa ScalarMomentAdam
                @test msa.t == 1 && !iszero(msa.m₁) && !iszero(msa.rms₂)
            else
                @test msa.t == 1 && (!iszero(msa.A₁) || !iszero(msa.K₁))
            end
            copyto!(sa.state.x.A, Y_a1.A)
            GeometricOptimizers.evaluate!!(sa)
            if m_amb isa MomentumMethod
                @test iszero(msa.p)
            elseif m_amb isa ScalarMomentAdam
                @test iszero(msa.m₁) && iszero(msa.rms₂) && msa.t == 0
            else
                @test iszero(msa.A₁) && iszero(msa.K₁) && iszero(msa.V_W) &&
                      iszero(msa.v_K) && msa.t == 0
            end
            step!!(sa, C_a)
            sa_fresh = init(PROB_PROC, Y_a1, m_amb, C_a)
            step!!(sa_fresh)
            @test norm(sa.state.x.A - sa_fresh.state.x.A) ≤ 64 * eps(T)
        end
    end

    # `TreeGeometry` `(Y1 = St(2, 2), Y2 = St(2, 2), v = Vector)` partial-leaf `I -> -I` edit.
    ps_22 = NetworkParameters((
        Y1 = StiefelManifold(copy(Y22_I.A)), Y2 = StiefelManifold(copy(Y22_I.A)),
        v = T[1, -2]))
    p_22 = (C1 = C22, C2 = T[-0.3 0.6; 0.8 -0.2])
    s_tree22 = init(PROB_TWO_ST, ps_22,
        MomentumMethod(; α = T(0.8), linesearch = ls_st, representation = Lift()), p_22;
        rng = Xoshiro(43))
    step!!(s_tree22)
    p22_y2 = copy(s_tree22.state.method_state.p.Y2.v)
    p22_v = copy(s_tree22.state.method_state.p.v)
    @test norm(p22_y2) > zero(T) && norm(p22_v) > zero(T)
    copyto!(s_tree22.state.x.Y1.A, Y22_negI.A)
    GeometricOptimizers.evaluate!!(s_tree22)
    @test iszero(s_tree22.state.method_state.p.Y1.v)
    @test s_tree22.state.method_state.p.Y2.v == p22_y2
    @test s_tree22.state.method_state.p.v == p22_v

    # `NaN` external edit on `Lift` sets `pt.λ` to `NaN` and invalidates moments.
    for m_nan_l in (
        MomentumMethod(; α = T(0.8), linesearch = ls_st, representation = Lift()),
        Adam(; linesearch = ls_st, representation = Lift()))
        s_nl = init(PROB_PROC, Y42_0, m_nan_l, C42_gen; rng = Xoshiro(44))
        step!!(s_nl)
        s_nl.state.x.A[1, 1] = T(NaN)
        GeometricOptimizers.evaluate!!(s_nl)
        @test all(isnan, s_nl.state.pt.λ)
        if m_nan_l isa MomentumMethod
            @test iszero(s_nl.state.method_state.p.v)
        else
            @test iszero(s_nl.state.method_state.m₁.v) &&
                  iszero(s_nl.state.method_state.rms₂.v) &&
                  s_nl.state.method_state.t == 0
        end
    end

    # Parameter-only preservation after step 1, after a drifting `reorthonormalize_every = 2`
    # step, and after a `_restore_step!` rollback.
    C_alt = fx.C .* T(0.7) .+ T(0.1)
    for m_pres in (
        MomentumMethod(; α = T(0.8), linesearch = ls_st, representation = Lift()),
        MomentumMethod(; α = T(0.8), linesearch = ls_st, representation = Ambient()),
        Adam(; linesearch = ls_st, representation = Lift()),
        ScalarMomentAdam(; linesearch = ls_st),
        FactoredStiefelAdam(; linesearch = ls_st))
        # (a) After step 1
        s_p1 = init(PROB_PROC, fx.Y_st, m_pres, fx.C; rng = Xoshiro(45))
        step!!(s_p1)
        step!!(s_p1, C_alt)
        ms_p1 = s_p1.state.method_state
        if m_pres isa MomentumMethod
            @test !iszero(m_pres.representation isa Lift ? ms_p1.p.v : ms_p1.p)
            # Verify `evaluate!!` right after step 1 preserves `p`.
            s_p1_chk = init(PROB_PROC, fx.Y_st, m_pres, fx.C; rng = Xoshiro(45))
            step!!(s_p1_chk)
            p_chk = m_pres.representation isa Lift ? copy(s_p1_chk.state.method_state.p.v) :
                    copy(s_p1_chk.state.method_state.p)
            GeometricOptimizers.evaluate!!(s_p1_chk)
            @test (m_pres.representation isa Lift ? s_p1_chk.state.method_state.p.v :
                   s_p1_chk.state.method_state.p) == p_chk
        else
            @test ms_p1.t == 2
        end
        if m_pres isa ScalarMomentAdam
            s_p1_sma = init(PROB_PROC, fx.Y_st, m_pres, fx.C)
            step!!(s_p1_sma)
            ms_p1_sma = deepcopy(s_p1_sma.state.method_state)
            @test !iszero(ms_p1_sma.m₁) && !iszero(ms_p1_sma.rms₂) && ms_p1_sma.t == 1
            GeometricOptimizers.evaluate!!(s_p1_sma)
            _assert_ms_equal(s_p1_sma.state.method_state, ms_p1_sma)
        end

        # (b) After a drifting `reorthonormalize_every = 2` step
        s_re = init(PROB_PROC, Y_drifted, m_pres, fx.C;
            reorthonormalize_every = 2, rng = Xoshiro(46))
        step!!(s_re)
        step!!(s_re)
        p_re_before = m_pres isa MomentumMethod ?
                      (m_pres.representation isa Lift ? copy(s_re.state.method_state.p.v) :
                       copy(s_re.state.method_state.p)) : nothing
        ms_re_before = deepcopy(s_re.state.method_state)
        GeometricOptimizers.evaluate!!(s_re)
        if m_pres isa ScalarMomentAdam
            @test !iszero(ms_re_before.m₁) && !iszero(ms_re_before.rms₂)
            _assert_ms_equal(s_re.state.method_state, ms_re_before)
        end
        if m_pres isa MomentumMethod
            @test (m_pres.representation isa Lift ? s_re.state.method_state.p.v :
                   s_re.state.method_state.p) == p_re_before
            @test !iszero(p_re_before)
        else
            @test s_re.state.method_state.t == 2
        end
        step!!(s_re, C_alt)
        if !(m_pres isa MomentumMethod)
            @test s_re.state.method_state.t == 3
        end

        # (c) After a `_restore_step!` rollback
        cnt_r5 = Ref(0)
        s_r5 = init(PROB_FAULTY_PROC, Y_drifted, m_pres, (fx.C, cnt_r5, 4, T(NaN));
            reorthonormalize_every = 2, rng = Xoshiro(47))
        step!!(s_r5)
        st_r5 = step!!(s_r5)
        @test st_r5.code === NONFINITE && st_r5.iterations == 1
        p_r5_before = m_pres isa MomentumMethod ?
                      (m_pres.representation isa Lift ? copy(s_r5.state.method_state.p.v) :
                       copy(s_r5.state.method_state.p)) : nothing
        ms_r5_before = deepcopy(s_r5.state.method_state)
        cnt_r5[] = 0
        s_r5.p = (C_alt, cnt_r5, 100, T(NaN))
        GeometricOptimizers.evaluate!!(s_r5)
        if m_pres isa ScalarMomentAdam
            @test !iszero(ms_r5_before.m₁) && !iszero(ms_r5_before.rms₂)
            _assert_ms_equal(s_r5.state.method_state, ms_r5_before)
        end
        if m_pres isa MomentumMethod
            @test (m_pres.representation isa Lift ? s_r5.state.method_state.p.v :
                   s_r5.state.method_state.p) == p_r5_before
            @test !iszero(p_r5_before)
        else
            @test s_r5.state.method_state.t == 1
        end
        step!!(s_r5, (C_alt, cnt_r5, 100, T(NaN)))
        if !(m_pres isa MomentumMethod)
            @test s_r5.state.method_state.t == 2
        end
    end

    # Zero allocations and `@inferred` on `Vector` and `Matrix`, plus `@inferred` on `FactoredStiefelAdam`.
    for m in vec_methods
        for (x0, d) in ((T[1, 2, 3], T[1, 4, 9]), (T[1 2; 3 4], T[1 4; 9 16]))
            s = @inferred init(PROB_WQUAD, x0, m, d)
            st = @inferred step!!(s)
            @test st.f isa T
            @test min_allocated(step!!, s) == 0
            @test min_allocated(step!!, s, d) == 0
            @inferred solve!(s)
        end
    end
    @test min_allocated(collect, T[1, 2]) > 0
    s_fsa_inf = @inferred init(PROB_RAY_ST, fx.Y_st, m_fsa, p_st)
    @inferred step!!(s_fsa_inf)
end

@testset "MomentumMethod on the solve core, $T" for T in REAL_ELTYPES
    cm = core_method(T, MomentumMethod())
    @test cm.linesearch ===
          GeometricSolvers.Backtracking(; c₁ = T(1e-4), p = T(0.5), expand = true)
    @test cm.representation === Lift()

    η = T(1e-2)
    α = T(0.5)
    ls_core = GeometricSolvers.Static(η)

    # `direction!!` does not mutate `state.method_state.p`, and `Static` takes `k + 1` evaluations.
    x0_v = T[1.0, -2.0, 0.5, 3.0, -1.5, 2.5]
    d_v = T[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    s_dir = init(PROB_WQUAD, x0_v, MomentumMethod(; α, linesearch = ls_core), d_v)
    step!!(s_dir)
    @test s_dir.state.f_calls == s_dir.state.g_calls == 2
    p_before = copy(s_dir.state.method_state.p)
    direction!!(s_dir.state, s_dir.method)
    @test s_dir.state.method_state.p == p_before
    ξ1 = copy(s_dir.state.ξ)
    direction!!(s_dir.state, s_dir.method)
    @test s_dir.state.method_state.p == p_before && s_dir.state.ξ == ξ1

    # Section invariance and Lift-Ambient equivalence on St(8, 3) and Gr(8, 3).
    fx8 = _make_manifold_fixtures(T, 8, 3, 202)
    for (Y0, prob, p) in (
        (fx8.Y_st, PROB_RAY_ST, (fx8.M, fx8.W)),
        (fx8.Y_gr, PROB_RAY_GR, fx8.M))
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
    d_q = T[1.0, 10.0]
    s_nd = init(PROB_WQUAD, T[1.0, 1.0],
        MomentumMethod(; α = T(0.9),
            linesearch = GeometricSolvers.Backtracking(; expand = true)), d_q)
    GeometricOptimizers.evaluate!!(s_nd)
    s_nd.state.method_state.p .= T(-20) .* s_nd.state.g
    f_before = s_nd.state.f
    g_before = copy(s_nd.state.g)
    st_nd = step!!(s_nd)
    @test st_nd.code !== LINESEARCH_FAILED && st_nd.iterations == 1 && st_nd.f < f_before
    @test norm(s_nd.state.method_state.p - g_before) ≤ 16 * eps(T) * norm(g_before)

    # Trial-cache clearing on momentum retry (`clear_trials!!(state)`): momentum direction has
    # negative slope so `Backtracking` caches a bad `α = 1` trial (`f > f₀`), fails, and retries
    # along steepest descent `-g` where `α = 1` hits the exact minimiser `f = 0`.
    d_ct = T[1.0, 100.0]
    s_ct = init(PROB_WQUAD, T[1.0, 0.0],
        MomentumMethod(; α = T(0.5),
            linesearch = GeometricSolvers.Backtracking(; expand = true, maxiter = 1)),
        d_ct)
    GeometricOptimizers.evaluate!!(s_ct)
    s_ct.state.method_state.p .= T[0.0, 10.0]
    st_ct = step!!(s_ct)
    @test st_ct.code === SUCCESS && st_ct.iterations == 1
    @test st_ct.f ≤ 16 * eps(T)
    @test isapprox(st_ct.stepnorm, one(T); rtol = 16 * eps(T))

    # Full solve converges with high momentum on ill-conditioned quadratic.
    x_sol, st_sol = solve(PROB_WQUAD, T[1.0, 1.0],
        MomentumMethod(; α = T(0.95),
            linesearch = GeometricSolvers.Backtracking(; expand = true)), d_q;
        max_iterations = 500)
    @test st_sol.code === SUCCESS && norm(x_sol) ≤ 20 * sqrt(eps(T))

    # With α = 0, OR with α > 0 and zero momentum `ms.p == 0`, a rejected line search does not
    # retry the identical `-g_tan`.
    for α_nr in (zero(T), T(0.5))
        s_nr = init(PROB_BAD_V, T[1.0, 1.0],
            MomentumMethod(; α = α_nr,
                linesearch = GeometricSolvers.Backtracking(; expand = true)))
        st_nr = step!!(s_nr)
        @test st_nr.code in (STALLED, LINESEARCH_FAILED)
        @test st_nr.linesearch_failures == 1
    end

    # With a nonzero momentum the search is retried along `-g_tan`, and where the retry fails too,
    # `x` and the momentum stay unchanged.
    s_fr = init(PROB_BAD_V, T[1, 1],
        MomentumMethod(; α = T(0.5),
            linesearch = GeometricSolvers.Backtracking(; expand = true)))
    GeometricOptimizers.evaluate!!(s_fr)
    s_fr.state.method_state.p .= T[0.25, -0.5]
    st_fr = step!!(s_fr)
    @test st_fr.code in (STALLED, LINESEARCH_FAILED) && st_fr.iterations == 0
    @test st_fr.linesearch_failures == 2
    @test s_fr.state.x == T[1, 1]
    @test s_fr.state.method_state.p == T[0.25, -0.5]

    # `Backtracking(; expand = true)` encountering a `NONFINITE` trial returns `NONFINITE` without
    # advancing `state.x` or `state.method_state`.
    s_bt_nf = init(PROB_FAULTY_VEC, T[2.0, 3.0],
        MomentumMethod(; α = T(0.5),
            linesearch = GeometricSolvers.Backtracking(; expand = true)),
        (T[1.0, 2.0], Ref(0), 2, T(NaN)))
    snap_x = copy(s_bt_nf.state.x)
    snap_ms = deepcopy(s_bt_nf.state.method_state)
    st_bt_nf = step!!(s_bt_nf)
    @test st_bt_nf.code === NONFINITE && st_bt_nf.iterations == 0
    @test s_bt_nf.state.x == snap_x
    _assert_ms_equal(s_bt_nf.state.method_state, snap_ms)
end

@testset "Adam and AdamWithEuclideanDecay on the solve core, $T" for T in REAL_ELTYPES
    @test core_method(T, Adam()).linesearch === GeometricSolvers.Static(T(1e-3))
    @test core_method(T, Adam()).representation === Lift()
    @test core_method(T, AdamWithEuclideanDecay()).linesearch ===
          GeometricSolvers.Static(T(1e-3))
    @test core_method(T, AdamWithEuclideanDecay()).representation === Lift()

    fx = _make_manifold_fixtures(T, 6, 3, 301)
    η = T(1e-3)
    ls_core = GeometricSolvers.Static(η)

    # Refuse `Ambient()` on StiefelManifold, GrassmannManifold, and mixed trees.
    ps_mix = NetworkParameters((Y = fx.Y_st, W = ones(T, 2, 2), v = T[1, 2]))
    amb_refusal = r"^ArgumentError: `(Adam|AdamWithEuclideanDecay)` requires `Lift\(\)` on manifolds"
    for m_amb in (Adam(; representation = Ambient()),
        AdamWithEuclideanDecay(; representation = Ambient()),
        Adam(; representation = Ambient(; retraction = Geodesic())),
        AdamWithEuclideanDecay(; representation = Ambient(; retraction = Geodesic())))
        @test_throws amb_refusal init(PROB_RAY_ST, fx.Y_st, m_amb, (fx.M, fx.W))
        @test_throws amb_refusal init(PROB_RAY_GR, fx.Y_gr, m_amb, fx.M)
        @test_throws amb_refusal init(PROB_MIX_YWV, ps_mix, m_amb, fx.C)
    end

    # Section-dependence contract on St(8, 3).
    fx8 = _make_manifold_fixtures(T, 8, 3, 302)
    m_ad_big = Adam(; linesearch = GeometricSolvers.Static(T(0.05)))
    Y1a, _ = solve(PROB_RAY_ST, fx8.Y_st, m_ad_big, (fx8.M, fx8.W);
        rng = Xoshiro(7), max_iterations = 5)
    Y1b, _ = solve(PROB_RAY_ST, fx8.Y_st, m_ad_big, (fx8.M, fx8.W);
        rng = Xoshiro(7), max_iterations = 5)
    Y2, _ = solve(PROB_RAY_ST, fx8.Y_st, m_ad_big, (fx8.M, fx8.W);
        rng = Xoshiro(8), max_iterations = 5)
    @test Y1a.A == Y1b.A && norm(Y1a.A - Y2.A) > T(1e-3)

    # Decoupled weight decay check — `λ * x` does not enter `m₁`/`rms₂` and does not touch manifold leaves.
    λ_wd, α_wd = T(0.5), T(0.1)
    ps_wd = NetworkParameters((Y = fx.Y_st, w = T[2.0, -4.0, 6.0]))
    s_a = init(
        PROB_MIX_YW, ps_wd, Adam(; linesearch = GeometricSolvers.Static(α_wd)), fx.C;
        rng = Xoshiro(33))
    s_w = init(PROB_MIX_YW, ps_wd,
        AdamWithEuclideanDecay(; λ = λ_wd, linesearch = GeometricSolvers.Static(α_wd)), fx.C;
        rng = Xoshiro(33))
    step!!(s_a)
    step!!(s_w)
    @test s_w.state.method_state.m₁.w == s_a.state.method_state.m₁.w
    @test s_w.state.method_state.rms₂.w == s_a.state.method_state.rms₂.w
    @test s_w.state.method_state.m₁.Y.v == s_a.state.method_state.m₁.Y.v
    @test s_w.state.method_state.rms₂.Y.v == s_a.state.method_state.rms₂.Y.v
    @test s_w.state.x.Y.A == s_a.state.x.Y.A
    @test norm(s_w.state.x.w - (s_a.state.x.w .- α_wd * λ_wd .* ps_wd.w)) ≤
          16 * eps(T) * norm(ps_wd.w)
    Y_ad_only, _ = solve(PROB_RAY_ST, fx.Y_st, Adam(; linesearch = ls_core), (fx.M, fx.W);
        rng = Xoshiro(34), max_iterations = 5)
    Y_wd_only, _ = solve(PROB_RAY_ST, fx.Y_st,
        AdamWithEuclideanDecay(; λ = λ_wd, linesearch = ls_core), (fx.M, fx.W);
        rng = Xoshiro(34), max_iterations = 5)
    @test Y_wd_only.A == Y_ad_only.A

    # Decided `δ = 0` semantics:
    # (1) Inactive coordinate (`f(x) = x[1]^2 / 2`, `g = [x[1], 0]`) leaves `sol[2] == T(2)` for Adam
    #     and decays `sol[2] ≈ T(2) * (1 - T(1e-3))^2` for AdamWithEuclideanDecay(; λ = T(0.1)).
    sol_ad0, st_ad0 = solve(PROB_WQUAD, T[1, 2],
        Adam(; δ = zero(T), linesearch = GeometricSolvers.Static(T(1e-2))), T[1, 0];
        max_iterations = 2)
    @test st_ad0.code === MAXITERS && all(isfinite, sol_ad0) && sol_ad0[2] === T(2)
    sol_aw0, st_aw0 = solve(PROB_WQUAD, T[1, 2],
        AdamWithEuclideanDecay(; δ = zero(T), λ = T(0.1),
            linesearch = GeometricSolvers.Static(T(1e-2))), T[1, 0];
        max_iterations = 2)
    @test st_aw0.code === MAXITERS && all(isfinite, sol_aw0)
    @test isapprox(sol_aw0[2], T(2) * (one(T) - T(1e-3))^2; rtol = 16 * eps(T))

    # (2) `β₁ = 0.9, β₂ = 0, δ = 0` with `g₁ = [1, 1]` then `g₂ = [1, 0]` returns `NONFINITE` on
    #     step 2 without mutating `state.x` or `state.method_state`.
    for m_b20 in (
        Adam(; β₁ = T(0.9), β₂ = zero(T), δ = zero(T),
        linesearch = GeometricSolvers.Static(T(1e-2))),
        AdamWithEuclideanDecay(; β₁ = T(0.9), β₂ = zero(T), δ = zero(T), λ = T(0.1),
        linesearch = GeometricSolvers.Static(T(1e-2))))
        s_b = init(PROB_LIN_V, T[1, 2], m_b20, T[1, 1]; g_reltol = 0)
        st1_b = step!!(s_b)
        @test st1_b.code === MAXITERS && st1_b.iterations == 1
        snap_x = copy(s_b.state.x)
        snap_ms = deepcopy(s_b.state.method_state)
        st2_b = step!!(s_b, T[1, 0])
        @test st2_b.code === NONFINITE && st2_b.iterations == 1
        @test s_b.state.x == snap_x
        _assert_ms_equal(s_b.state.method_state, snap_ms)
    end

    # (3) Range probe at `s ∈ (3 * sqrt(floatmin(T)) / 2^30, 3 * 1e4)` with `δ = 0`:
    #     step 1 (`g = [s, s]`) gives `ξ ≈ [-1, -1]`, step 2 (`g = [s, 0]`) gives
    #     `ξ[1] ≈ -1`, `ξ[2] ≈ -(c₁₁ / sqrt(c₂₁))` within `16 * eps(T)`.
    for s_val in (T(3) * sqrt(floatmin(T)) / T(2)^30, T(3) * T(1e4))
        for m_rng in (
            Adam(; δ = zero(T), linesearch = GeometricSolvers.Static(T(1e-2))),
            AdamWithEuclideanDecay(; δ = zero(T), λ = zero(T),
            linesearch = GeometricSolvers.Static(T(1e-2))))
            s_r = init(PROB_LIN_V, T[1, 2], m_rng, T[s_val, s_val]; g_reltol = 0)
            st1_r = step!!(s_r)
            @test st1_r.code === MAXITERS && st1_r.stepnorm > zero(T)
            @test isapprox(s_r.state.ξ, T[-1, -1]; rtol = 16 * eps(T))
            c₁₁, _ = GeometricOptimizers._core_bias_weights(s_r.method.β₁, 2)
            c₂₁, _ = GeometricOptimizers._core_bias_weights(s_r.method.β₂, 2)
            st2_r = step!!(s_r, T[s_val, zero(T)])
            @test st2_r.code === MAXITERS && st2_r.stepnorm > zero(T)
            @test isapprox(s_r.state.ξ[1], -one(T); rtol = 16 * eps(T))
            @test isapprox(s_r.state.ξ[2], -(c₁₁ / sqrt(c₂₁)); rtol = 16 * eps(T))
        end
    end
end

@testset "ScalarMomentAdam on the solve core (K53 and K54), $T" for T in REAL_ELTYPES
    cm = core_method(T, ScalarMomentAdam())
    @test cm.linesearch === GeometricSolvers.Static(T(1e-3))
    # the representation of each leaf follows from its manifold
    @test cm.representation === nothing
    Y = StiefelManifold(T.(rand(Xoshiro(400), StiefelManifold{Float64}, 4, 2).A))
    geo = init(OptimizationProblem((x, p) -> sum(x)), Y, ScalarMomentAdam()).state.geo
    @test geo isa GeometricOptimizers.AmbientGeometry
    @test geo.transport === RotationTransport()

    fx = _make_manifold_fixtures(T, 8, 3, 401)
    p_st = (fx.M, fx.W)
    η = T(1e-2)
    ls_core = GeometricSolvers.Static(η)

    s_def = init(PROB_RAY_ST, fx.Y_st, ScalarMomentAdam(; linesearch = ls_core), p_st)
    @test s_def.state.geo isa AmbientGeometry
    @test s_def.state.geo.transport === RotationTransport()
    @test s_def.state.pt isa StiefelManifold{T}

    # Section invariance, Lift-Ambient equivalence, and zero extra gradient calls for `ambient_norm = true`.
    for ambient_norm in (false, true)
        s_amb = init(PROB_RAY_ST, fx.Y_st,
            ScalarMomentAdam(; ambient_norm, linesearch = ls_core), p_st)
        s_lift1 = init(PROB_RAY_ST, fx.Y_st,
            ScalarMomentAdam(; ambient_norm, linesearch = ls_core,
                representation = Lift(; retraction = Cayley())), p_st; rng = Xoshiro(1))
        s_lift2 = init(PROB_RAY_ST, fx.Y_st,
            ScalarMomentAdam(; ambient_norm, linesearch = ls_core,
                representation = Lift(; retraction = Cayley())), p_st; rng = Xoshiro(2))
        for _ in 1:5
            step!!(s_amb)
            step!!(s_lift1)
            step!!(s_lift2)
            @test norm(s_amb.state.x.A - s_lift1.state.x.A) ≤ 64 * eps(T)
            @test norm(s_lift1.state.x.A - s_lift2.state.x.A) ≤ 64 * eps(T)
        end
        @test s_amb.state.g_calls == 6 && s_amb.state.f_calls == 6
    end

    # `δ` inside the square root (`sqrt(m₂_new + δ)` vs `sqrt(m₂_new) + δ`) and `ambient_norm`.
    δ_big = T(0.25)
    x0 = T[3.0, 4.0]
    s_delta = init(PROB_WQUAD, x0,
        ScalarMomentAdam(; δ = δ_big, linesearch = GeometricSolvers.Static(T(0.1))), T[1, 1])
    step!!(s_delta)
    x1_expected = x0 .- T(0.1) .* (x0 ./ sqrt(T(25) + δ_big))
    @test norm(s_delta.state.x - x1_expected) ≤ 16 * eps(T) * norm(x1_expected)

    G_const = fx.Y_st.A * T[3 0 0; 0 3 0; 0 0 3] .+ fx.C
    s_riem = init(PROB_LIN_ST, fx.Y_st,
        ScalarMomentAdam(; ambient_norm = false, δ = δ_big, linesearch = ls_core), G_const)
    s_euc = init(PROB_LIN_ST, fx.Y_st,
        ScalarMomentAdam(; ambient_norm = true, δ = δ_big, linesearch = ls_core), G_const)
    step!!(s_riem)
    step!!(s_euc)
    @test isapprox(s_euc.state.method_state.rms₂, norm(G_const); rtol = 16 * eps(T))
    @test s_euc.state.method_state.rms₂ > s_riem.state.method_state.rms₂ + T(0.1)
    @test norm(s_euc.state.x.A - s_riem.state.x.A) > T(1e-4)

    # Underflow-free scaling invariance at `a_tiny = sqrt(floatmin(T)) / 2^30` with `δ = 0`,
    # both `ambient_norm = false` and `true`, across steps 1 and 2, plus parameter drop and
    # `nextfloat(zero(T))` with a zero component (no `0 * Inf = NaN`).
    a_tiny = sqrt(floatmin(T)) / T(2)^30
    for an in (false, true)
        m_t = ScalarMomentAdam(; ambient_norm = an, δ = zero(T), linesearch = ls_core)
        s_t_v = init(PROB_LIN_V, T[1, 2, 3], m_t, a_tiny .* T[1, -2, 3]; g_reltol = 0)
        st1_v, st2_v = step!!(s_t_v), step!!(s_t_v)
        @test isapprox(st1_v.stepnorm, η; rtol = 16 * eps(T))
        @test isapprox(st2_v.stepnorm, η; rtol = 16 * eps(T))

        s_t_st = init(PROB_LIN_ST, fx.Y_st, m_t, a_tiny .* fx.C; g_reltol = 0)
        s_u_st = init(PROB_LIN_ST, fx.Y_st, m_t, fx.C; g_reltol = 0)
        st1_t, st1_u = step!!(s_t_st), step!!(s_u_st)
        st2_t, st2_u = step!!(s_t_st), step!!(s_u_st)
        @test st1_t.stepnorm > zero(T)
        @test isapprox(st1_t.stepnorm, st1_u.stepnorm; rtol = 16 * eps(T))
        @test isapprox(st2_t.stepnorm, st2_u.stepnorm; rtol = 16 * eps(T))
        @test norm(s_t_st.state.x.A - s_u_st.state.x.A) ≤ 64 * eps(T)
    end
    # Parameter drop from `sqrt(floatmin)/2^20` to `sqrt(floatmin)/2^30` has no overshoot.
    s_drop = init(PROB_LIN_V, T[1, 2],
        ScalarMomentAdam(; δ = zero(T), linesearch = ls_core),
        T[sqrt(floatmin(T)) / T(2) ^ 20, zero(T)]; g_reltol = 0)
    st_d1 = step!!(s_drop)
    st_d2 = step!!(s_drop, T[a_tiny, zero(T)])
    @test isapprox(st_d1.stepnorm, η; rtol = 16 * eps(T))
    @test st_d2.stepnorm ≤ T(2) * η && all(isfinite, s_drop.state.x)
    # `nextfloat(zero(T))` with a zero component must not produce `0 * Inf = NaN`.
    s_sub = init(PROB_LIN_V, T[1, 2],
        ScalarMomentAdam(; δ = zero(T), linesearch = ls_core),
        T[nextfloat(zero(T)), zero(T)]; g_reltol = 0)
    st_sub = step!!(s_sub)
    @test st_sub.code === MAXITERS && all(isfinite, s_sub.state.x)
    @test isapprox(st_sub.stepnorm, η; rtol = 16 * eps(T))

    # Direct `direction!!` at zero gradient with `δ = 0` exercises `_neg_div_elem`'s `0/0` guard.
    s_zdir = init(PROB_LIN_V, T[1, 2],
        ScalarMomentAdam(; δ = zero(T), linesearch = ls_core), T[0, 0])
    GeometricOptimizers.evaluate!!(s_zdir)
    direction!!(s_zdir.state, s_zdir.method)
    @test all(iszero, s_zdir.state.ξ) && eltype(s_zdir.state.ξ) === T

    # `α_max` cap enforcement on StiefelManifold and Vector.
    α_cap = T(0.02)
    m_cap = ScalarMomentAdam(; α_max = α_cap, δ = T(1e-8),
        linesearch = GeometricSolvers.Static(one(T)))
    s_cap_v = init(PROB_WQUAD, T[1.0, 0.0], m_cap, T[1.0, 1.0])
    GeometricOptimizers.evaluate!!(s_cap_v)
    direction!!(s_cap_v.state, s_cap_v.method)
    nξ_v = riemannian_norm(s_cap_v.state.geo, s_cap_v.state.pt, s_cap_v.state.ξ)
    α_exp_v = min(one(T), α_cap / (nξ_v + T(1e-8)))
    st_cap_v = step!!(s_cap_v)
    @test st_cap_v.stepnorm ≤ α_cap * (one(T) + 2 * eps(T))
    @test isapprox(st_cap_v.stepnorm, α_exp_v * nξ_v; rtol = 16 * eps(T))

    s_cap_st = init(PROB_RAY_ST, fx.Y_st, m_cap, p_st)
    GeometricOptimizers.evaluate!!(s_cap_st)
    direction!!(s_cap_st.state, s_cap_st.method)
    nξ_st = riemannian_norm(s_cap_st.state.geo, s_cap_st.state.pt, s_cap_st.state.ξ)
    α_exp_st = min(one(T), α_cap / (nξ_st + T(1e-8)))
    st_cap_st = step!!(s_cap_st)
    @test st_cap_st.stepnorm ≤ α_cap * (one(T) + 2 * eps(T))
    @test isapprox(st_cap_st.stepnorm, α_exp_st * nξ_st; rtol = 16 * eps(T))

    # GrassmannManifold and mixed NetworkParameters tree solve cleanly.
    Y_gr_sol, st_gr = solve(PROB_RAY_GR, fx.Y_gr,
        ScalarMomentAdam(; linesearch = GeometricSolvers.Static(T(5e-2))), fx.M;
        max_iterations = 20)
    @test Y_gr_sol isa GrassmannManifold{T} && st_gr.f < _rayleigh_gr_f(fx.Y_gr, fx.M)

    ps_mix = NetworkParameters((Y = fx.Y_st, Z = fx.Y_gr, v = T[1.0, -2.0]))
    ps_sol, st_mix = solve(PROB_MIX_YZV, ps_mix,
        ScalarMomentAdam(; linesearch = GeometricSolvers.Static(T(5e-2))),
        (C = fx.C, M = fx.M); max_iterations = 10)
    @test ps_sol isa NetworkParameters &&
          st_mix.f < _mix_yzv_f(ps_mix, (C = fx.C, M = fx.M))
end

@testset "FactoredStiefelAdam on the solve core, $T" for T in REAL_ELTYPES
    @test core_method(T, FactoredStiefelAdam()).linesearch ===
          GeometricSolvers.Static(T(1e-3))

    fx = _make_manifold_fixtures(T, 8, 3, 501)
    p_st = (fx.M, fx.W)

    # RotationTransport on both metrics.
    for metric in (CanonicalMetric(), EuclideanMetric())
        s_rot = init(PROB_RAY_ST, fx.Y_st,
            FactoredStiefelAdam(; metric, transport = RotationTransport(),
                linesearch = GeometricSolvers.Static(T(5e-2))), p_st)
        @test s_rot.state.geo isa AmbientGeometry && s_rot.state.pt isa StiefelManifold{T}
        f0 = _rayleigh_st_f(fx.Y_st, p_st)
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

    # Vertical-gradient floor check.
    S_vert = T[0 2 -1; -2 0 3; 1 -3 0]
    s_vert = init(PROB_VERT_ST, fx.Y_st,
        FactoredStiefelAdam(; δ = T(1e-12),
            linesearch = GeometricSolvers.Static(T(5e-2))), S_vert)
    for _ in 1:5
        step!!(s_vert)
        Y_v, ξ_v = s_vert.state.pt.A, s_vert.state.ξ
        @test norm(ξ_v - Y_v * (Y_v' * ξ_v)) ≤ 16 * sqrt(eps(T)) * norm(ξ_v)
    end

    # Two-pass horizontal re-orthogonalisation of K₁.
    Y_mu14 = rand(Xoshiro(505), StiefelManifold{T}, 8, 1)
    g_raw = T.(randn(Xoshiro(506), 8, 1))
    K0_mu14 = g_raw .- Y_mu14.A * (Y_mu14.A' * g_raw)
    K0_mu14 ./= norm(K0_mu14)
    δ_ang = T === Float32 ? T(1e-3) : T(1e-6)
    s_mu14 = init(PROB_LIN_ST, Y_mu14,
        FactoredStiefelAdam(; transport = ProjectionTransport(), δ = T(1e-12),
            α_max = T(100.0), linesearch = GeometricSolvers.Static(T(2) - δ_ang)), K0_mu14)
    step!!(s_mu14)
    Y1_m14, K1_m14 = s_mu14.state.pt, s_mu14.state.method_state.K₁
    @test norm(K1_m14) > zero(T)
    @test norm(Y1_m14.A' * K1_m14) ≤ 64 * eps(T) * norm(K1_m14)

    # `α_max` cap on Frobenius step norm.
    α_cap = T(0.02)
    s_cap = init(PROB_RAY_ST, fx.Y_st,
        FactoredStiefelAdam(; α_max = α_cap, linesearch = GeometricSolvers.Static(one(T))),
        p_st)
    st_cap = step!!(s_cap)
    @test st_cap.stepnorm ≤ α_cap * (one(T) + 2 * eps(T))
    @test norm(s_cap.state.y_step.Δ) ≤ α_cap + 8 * eps(T)

    # `α_max = Inf` switches the cap off even when `δ = Inf` (no `Inf / Inf = NaN` in `_method_αmax`).
    s_uncap_inf = init(PROB_RAY_ST, fx.Y_st,
        FactoredStiefelAdam(; δ = Inf, α_max = Inf,
            linesearch = GeometricSolvers.Static(T(0.1))),
        p_st)
    GeometricOptimizers.evaluate!!(s_uncap_inf)
    direction!!(s_uncap_inf.state, s_uncap_inf.method)
    @test GeometricOptimizers._method_αmax(s_uncap_inf.state, s_uncap_inf.method) ===
          typemax(T)
    Y_inf, st_inf = solve(PROB_RAY_ST, fx.Y_st,
        FactoredStiefelAdam(; δ = Inf, α_max = Inf,
            linesearch = GeometricSolvers.Static(T(0.1))),
        p_st; max_iterations = 2)
    @test st_inf.code === MAXITERS
    @test st_inf.iterations == 2
    @test st_inf.linesearch_failures == 0
    @test iszero(st_inf.stepnorm)
    @test norm(Y_inf.A - fx.Y_st.A) ≤ 8 * eps(T) * norm(fx.Y_st.A)

    # Non-StiefelManifold starts throw ArgumentError.
    refusal = r"^ArgumentError: `FactoredStiefelAdam` runs on `StiefelManifold` only"
    @test_throws refusal init(PROB_LIN_V, T[1, 2, 3], FactoredStiefelAdam(), T[0, 0, 0])
    @test_throws refusal init(PROB_LIN_V, ones(T, 4, 2), FactoredStiefelAdam(), zeros(T, 4, 2))
    @test_throws refusal init(PROB_RAY_GR, fx.Y_gr, FactoredStiefelAdam(), fx.M)
    @test_throws refusal init(
        PROB_MIX_YW, NetworkParameters((Y = fx.Y_st, w = T[1])), FactoredStiefelAdam(), fx.C)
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
        G_bad = fill(bad_val, size(fx.Y_st.A))
        for m in st_methods
            s = init(PROB_FAULTY_PROC, fx.Y_st, m, (fx.C, Ref(0), 3, bad_val);
                rng = Xoshiro(61))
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
            _assert_ms_equal(s.state.method_state, snap_ms)

            Y_nf, st_nf = solve(PROB_LIN_ST, fx.Y_st, m, G_bad; rng = Xoshiro(62))
            @test st_nf.code === NONFINITE && st_nf.iterations == 0 && Y_nf.A == fx.Y_st.A
        end
    end

    # (b) Zero initial gradient stops SUCCESS at 0 iterations (including `δ = 0`).
    for m in (vec_methods..., ScalarMomentAdam(; δ = zero(T), linesearch = ls_st),
        Adam(; δ = zero(T), linesearch = ls_st))
        x_z, st_z = solve(PROB_LIN_V, T[1.0, 2.0], m, T[0.0, 0.0])
        @test st_z.code === SUCCESS && st_z.iterations == 0 &&
              isfinite(st_z.f) && isfinite(st_z.gnorm) && x_z == T[1.0, 2.0]
    end
    G_zero = zeros(T, size(fx.Y_st.A))
    for m in (st_methods..., ScalarMomentAdam(; δ = zero(T), linesearch = ls_st))
        Y_z, st_z = solve(PROB_LIN_ST, fx.Y_st, m, G_zero)
        @test st_z.code === SUCCESS && st_z.iterations == 0 &&
              isfinite(st_z.f) && isfinite(st_z.gnorm) && Y_z.A == fx.Y_st.A
    end

    # (c) β₁ = 0, β₂ = 0 (and α = 0) on step 1 and step 2 match exact closed-form iterates.
    x0, d, η_cf, δ_cf = T[2.0, -3.0], T[1.0, 4.0], T(0.1), T(0.25)
    s_m0 = init(PROB_WQUAD, x0,
        MomentumMethod(; α = zero(T), linesearch = GeometricSolvers.Static(η_cf)), d)
    x_ref = copy(x0)
    for _ in 1:2
        step!!(s_m0)
        x_ref = x_ref .- η_cf .* (d .* x_ref)
        @test norm(s_m0.state.x - x_ref) ≤ 16 * eps(T) * norm(x_ref)
    end

    s_a0 = init(PROB_WQUAD, x0,
        Adam(; β₁ = zero(T), β₂ = zero(T), δ = δ_cf,
            linesearch = GeometricSolvers.Static(η_cf)), d)
    x_ref = copy(x0)
    for _ in 1:2
        step!!(s_a0)
        g = d .* x_ref
        x_ref = x_ref .- η_cf .* (g ./ (abs.(g) .+ δ_cf))
        @test norm(s_a0.state.x - x_ref) ≤ 16 * eps(T) * norm(x_ref)
    end

    s_s0 = init(PROB_WQUAD, x0,
        ScalarMomentAdam(; β₁ = zero(T), β₂ = zero(T), δ = δ_cf,
            linesearch = GeometricSolvers.Static(η_cf)), d)
    x_ref = copy(x0)
    for _ in 1:2
        step!!(s_s0)
        g = d .* x_ref
        x_ref = x_ref .- η_cf .* (g ./ sqrt(sum(abs2, g) + δ_cf))
        @test norm(s_s0.state.x - x_ref) ≤ 16 * eps(T) * norm(x_ref)
    end

    λ_cf = T(0.2)
    s_w0 = init(PROB_WQUAD, x0,
        AdamWithEuclideanDecay(; β₁ = zero(T), β₂ = zero(T), δ = δ_cf, λ = λ_cf,
            linesearch = GeometricSolvers.Static(η_cf)), d)
    x_ref = copy(x0)
    for _ in 1:2
        step!!(s_w0)
        g = d .* x_ref
        x_ref = x_ref .- η_cf .* (g ./ (abs.(g) .+ δ_cf) .+ λ_cf .* x_ref)
        @test norm(s_w0.state.x - x_ref) ≤ 16 * eps(T) * norm(x_ref)
    end

    s_f0 = init(PROB_RAY_ST, fx.Y_st,
        FactoredStiefelAdam(; β₁ = zero(T), β₂ = zero(T), δ = δ_cf,
            linesearch = GeometricSolvers.Static(η_cf)), (fx.M, fx.W))
    for _ in 1:2
        st_f0 = step!!(s_f0)
        @test isfinite(st_f0.f) && isfinite(st_f0.gnorm) && st_f0.stepnorm > zero(T)
    end

    # (d) Empty vector `T[]` stops SUCCESS at 0 iterations.
    for m in vec_methods
        x_e, st_e = solve(PROB_WQUAD, T[], m, T[])
        @test x_e isa Vector{T} && isempty(x_e) &&
              st_e.code === SUCCESS && st_e.iterations == 0
    end

    # (e) Range ends: `a_tiny = sqrt(floatmin(T)) / 2^30` and `a_big = 1e4`.
    a_tiny = sqrt(floatmin(T)) / T(2)^30
    a_big = T(1e4)
    p_tiny = a_tiny .* fx.C
    p_big = (a_big .* fx.M, fx.W)
    for m in (st_methods..., Adam(; δ = zero(T), linesearch = ls_st),
        ScalarMomentAdam(; δ = zero(T), linesearch = ls_st),
        ScalarMomentAdam(; δ = zero(T), ambient_norm = true, linesearch = ls_st),
        AdamWithEuclideanDecay(; δ = zero(T), λ = zero(T), linesearch = ls_st))
        _, st_tiny = solve(PROB_LIN_ST, fx.Y_st, m, p_tiny;
            g_reltol = 0, max_iterations = 2, rng = Xoshiro(63))
        @test st_tiny.code !== SUCCESS && st_tiny.gnorm > zero(T) && isfinite(st_tiny.gnorm)
        if m isa Union{Adam, ScalarMomentAdam, AdamWithEuclideanDecay} && iszero(m.δ)
            @test st_tiny.stepnorm > zero(T)
        end
        Y_big, st_big = solve(PROB_RAY_ST, fx.Y_st, m, p_big;
            max_iterations = 3, rng = Xoshiro(64))
        @test st_big.iterations == 3 && isfinite(st_big.f) && isfinite(st_big.gnorm) &&
              all(isfinite, Y_big.A)
    end
end

@testset "Ambient with a geodesic step takes the steps of Lift with one, $T" for T in REAL_ELTYPES
    ls = GeometricSolvers.Static(T(0.05))
    methods_with(representation) = (
        GradientMethod(; linesearch = ls, representation),
        MomentumMethod(; α = T(0.5), linesearch = ls, representation),
        ScalarMomentAdam(; linesearch = ls, representation))
    final(x₀, method, p; prob = PROB_PROC) = first(solve(prob, x₀, method, p;
        rng = Xoshiro(3), g_reltol = 0, max_iterations = 10))

    for (N, n) in ((6, 3), (5, 5), (4, 1))
        fx = _make_manifold_fixtures(T, N, n, 900 + N)
        # The gradient at the start has a norm of at most 3, so the step with `α = 0.05` along it
        # is shorter than the bound `π/2` of a geodesic step.
        C = T(3) .* fx.C ./ norm(fx.C)
        rotated = methods_with(Ambient(; retraction = Geodesic()))
        lifted = methods_with(Lift(; retraction = Geodesic()))
        for (m, m_lift) in zip(rotated, lifted)
            Y = final(fx.Y_st, m, C)
            @test Y isa StiefelManifold{T}
            @test norm(Y.A - final(fx.Y_st, m_lift, C).A) ≤ 64 * eps(T) * norm(Y.A)
        end
        projected = methods_with(Ambient(; transport = ProjectionTransport(),
            retraction = Geodesic()))
        @test norm(final(fx.Y_st, rotated[2], C).A - final(fx.Y_st, projected[2], C).A) >
              T(1e-3)
    end

    # Each leaf of a tree takes the steps of its own solve.
    fx = _make_manifold_fixtures(T, 6, 3, 901)
    C = T(3) .* fx.C ./ norm(fx.C)
    w = T[2, -4, 6]
    for method in methods_with(Ambient(; retraction = Geodesic()))[1:2]
        ps, st = solve(PROB_MIX_YW, NetworkParameters((Y = fx.Y_st, w = w)), method, C;
            g_reltol = 0, max_iterations = 5)
        @test st.iterations == 5
        Y, _ = solve(PROB_PROC, fx.Y_st, method, C; g_reltol = 0, max_iterations = 5)
        v, _ = solve(PROB_WQUAD, w, method, ones(T, 3); g_reltol = 0, max_iterations = 5)
        @test ps.Y.A == Y.A && ps.w == v
    end

    # Two leaves of one shape hold scratch of their own; `ScalarMomentAdam` has one moment per tree.
    ps₂ = NetworkParameters((Y1 = fx.Y_st, Y2 = StiefelManifold(-fx.Y_st.A), v = w))
    p₂ = (C1 = C, C2 = reverse(C; dims = 1))
    rotated, lifted = map((Ambient(; retraction = Geodesic()),
        Lift(; retraction = Geodesic()))) do rep
        map(m -> final(ps₂, m, p₂; prob = PROB_TWO_ST), methods_with(rep))
    end
    for (a, b) in zip(rotated, lifted)
        @test norm(a.Y1.A - b.Y1.A) + norm(a.Y2.A - b.Y2.A) + norm(a.v - b.v) ≤
              64 * eps(T) * norm(w)
    end
end
