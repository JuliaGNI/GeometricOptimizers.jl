# `JLArray` backend tests for first-order methods on the solve core under `allowscalar(false)`.

using GeometricOptimizers
using GeometricOptimizers: GeometricSolvers, Lift, LiftVector, step!!
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using LinearAlgebra: norm, tr
using NeuralNetworkParameters: NetworkParameters
using Random: Xoshiro
using Test

include("../helpers/eltypes.jl")
include("../helpers/jlarray_cholesky.jl")
include("../helpers/jlarray_lu.jl")

allowscalar(false)

function _assert_method_state_backend(ms, ::Type{AT}, ::Type{T}) where {AT, T}
    for fn in fieldnames(typeof(ms))
        _assert_value_backend(getfield(ms, fn), AT, T)
    end
end
function _assert_value_backend(v::AbstractArray, ::Type{AT}, ::Type{T}) where {AT, T}
    @test v isa AT{T}
end
function _assert_value_backend(v::LiftVector, ::Type{AT}, ::Type{T}) where {AT, T}
    @test v.v isa AT{T}
end
function _assert_value_backend(v::NamedTuple, ::Type{AT}, ::Type{T}) where {AT, T}
    for x in values(v)
        _assert_value_backend(x, AT, T)
    end
end
_assert_value_backend(_, ::Type, ::Type) = nothing

@testset "JLArray vector backend keeps method state on device, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem(
        (x, p) -> sum(p .* x .^ 2) / 2 - sum(x);
        gradient = (g, x, p) -> (g .= p .* x .- 1; nothing))
    x0, d = T[1, -2, 3], T[1, 4, 10]
    ls = GeometricSolvers.Static(T(1e-2))
    for m in (
        MomentumMethod(; α = T(0.5), linesearch = ls),
        Adam(; linesearch = ls),
        Adam(; δ = zero(T), linesearch = ls),
        ScalarMomentAdam(; linesearch = ls),
        ScalarMomentAdam(; δ = zero(T), ambient_norm = true, linesearch = ls),
        AdamWithEuclideanDecay(; λ = T(0.1), linesearch = ls),
        AdamWithEuclideanDecay(; δ = zero(T), λ = T(0.1), linesearch = ls))
        s_h = init(prob, x0, m, d)
        s_d = init(prob, JLArray(copy(x0)), m, JLArray(copy(d)))
        _assert_method_state_backend(s_d.state.method_state, JLArray, T)
        for _ in 1:5
            step!!(s_h)
            step!!(s_d)
            @test s_d.state.x isa JLArray{T, 1}
            @test norm(Array(s_d.state.x) - s_h.state.x) ≤
                  64 * eps(T) * max(one(T), norm(x0))
        end
    end

    # Verify `hypot.` and `ifelse.` with inactive zero-gradient coordinate and `δ = 0` under `allowscalar(false)`.
    prob_inact = OptimizationProblem(
        (x, p) -> sum(p .* x .^ 2) / 2;
        gradient = (g, x, p) -> (g .= p .* x; nothing))
    x_in = T[1, 2]
    p_in = T[1, 0]
    for m in (
        Adam(; δ = zero(T), linesearch = ls),
        AdamWithEuclideanDecay(; δ = zero(T), λ = T(0.1), linesearch = ls))
        sol_h, st_h = solve(prob_inact, x_in, m, p_in; max_iterations = 2)
        sol_d, st_d = solve(prob_inact, JLArray(copy(x_in)), m, JLArray(copy(p_in));
            max_iterations = 2)
        @test sol_d isa JLArray{T, 1}
        @test st_d.code === st_h.code
        @test all(isfinite, Array(sol_d))
        @test norm(Array(sol_d) - sol_h) ≤ 16 * eps(T) * norm(sol_h)
    end
end

@testset "First-order methods on JLArray manifolds and trees, $T" for T in REAL_ELTYPES
    rng = Xoshiro(701)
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

    prob_st = OptimizationProblem(procrustes_f; gradient = procrustes_g!)
    prob_gr = OptimizationProblem(gr_f; gradient = gr_g!)
    prob_tr = OptimizationProblem(tree_f; gradient = tree_g!)
    ps_h = NetworkParameters((Y = Y_h, Z = Z_h, v = v_h))
    ps_d = NetworkParameters((Y = Y_d, Z = Z_d, v = v_d))

    ls = GeometricSolvers.Static(T(1e-2))
    rep = Lift(; retraction = Geodesic())

    methods = (
        ("MomentumMethod",
            MomentumMethod(; α = T(0.5), linesearch = ls, representation = rep)),
        ("Adam", Adam(; linesearch = ls, representation = rep)),
        ("ScalarMomentAdam", ScalarMomentAdam(; linesearch = ls, representation = rep)),
        ("ScalarMomentAdam ambient_norm",
            ScalarMomentAdam(; ambient_norm = true, linesearch = ls, representation = rep)),
        ("AdamWithEuclideanDecay",
            AdamWithEuclideanDecay(; λ = T(0.1), linesearch = ls, representation = rep))
    )

    @testset "$name" for (name, method) in methods
        # StiefelManifold
        s_st_h = init(prob_st, Y_h, method, C_h; rng = Xoshiro(71))
        s_st_d = init(prob_st, Y_d, method, C_d; rng = Xoshiro(71))
        _assert_method_state_backend(s_st_d.state.method_state, JLArray, T)
        for _ in 1:5
            step!!(s_st_h)
            step!!(s_st_d)
        end
        @test s_st_d.state.x.A isa JLArray{T, 2}
        @test norm(Array(s_st_d.state.x.A) - s_st_h.state.x.A) ≤ 64 * eps(T)

        # GrassmannManifold
        s_gr_h = init(prob_gr, Z_h, method, M_h; rng = Xoshiro(72))
        s_gr_d = init(prob_gr, Z_d, method, M_d; rng = Xoshiro(72))
        _assert_method_state_backend(s_gr_d.state.method_state, JLArray, T)
        for _ in 1:5
            step!!(s_gr_h)
            step!!(s_gr_d)
        end
        @test s_gr_d.state.x.A isa JLArray{T, 2}
        @test norm(Array(s_gr_d.state.x.A) - s_gr_h.state.x.A) ≤ 64 * eps(T)

        # NetworkParameters tree
        s_tr_h = init(prob_tr, ps_h, method, (C = C_h, M = M_h); rng = Xoshiro(73))
        s_tr_d = init(prob_tr, ps_d, method, (C = C_d, M = M_d); rng = Xoshiro(73))
        _assert_method_state_backend(s_tr_d.state.method_state, JLArray, T)
        for _ in 1:5
            step!!(s_tr_h)
            step!!(s_tr_d)
        end
        @test s_tr_d.state.x.Y.A isa JLArray{T, 2}
        @test s_tr_d.state.x.Z.A isa JLArray{T, 2}
        @test s_tr_d.state.x.v isa JLArray{T, 1}
        @test norm(Array(s_tr_d.state.x.Y.A) - s_tr_h.state.x.Y.A) ≤ 64 * eps(T)
        @test norm(Array(s_tr_d.state.x.Z.A) - s_tr_h.state.x.Z.A) ≤ 64 * eps(T)
        @test norm(Array(s_tr_d.state.x.v) - s_tr_h.state.x.v) ≤ 64 * eps(T)
    end

    # Frame-change comparison `!(pt.Y.A == ref.Y.A)` runs on `JLArray` under `allowscalar(false)`.
    Y22_d = StiefelManifold(JLArray(T[1 0; 0 1]))
    Y22_neg_d = JLArray(T[-1 0; 0 -1])
    C22_d = JLArray(T[0.5 -1.2; 0.8 0.3])
    s_inv_d = init(prob_st, Y22_d,
        MomentumMethod(; α = T(0.8), linesearch = ls, representation = rep), C22_d;
        rng = Xoshiro(74))
    step!!(s_inv_d)
    @test !iszero(Array(s_inv_d.state.method_state.p.v))
    copyto!(s_inv_d.state.x.A, Y22_neg_d)
    GeometricOptimizers.evaluate!!(s_inv_d)
    @test iszero(Array(s_inv_d.state.method_state.p.v))
end

@testset "A JLArray biorthogonal point, $(nameof(typeof(retraction))), $T" for T in REAL_ELTYPES,
    retraction in (Cayley(), Geodesic())

    rng = Xoshiro(702)
    Y = BiorthogonalManifold(T.(rand(rng, BiorthogonalManifold{Float64}, 6, 4).A))
    W = T.(randn(rng, 2, 3))
    C = T.(randn(rng, 6, 4))
    loss(Y::Manifold, C) = sum(abs2, Y.A .- C) / 2
    gradient!(g, Y::Manifold, C) = (g .= Y.A .- C; nothing)
    loss(x, C) = loss(x.Y, C) + sum(abs2, x.W) / 2
    gradient!(g, x, C) = (gradient!(g.Y, x.Y, C); g.W .= x.W; nothing)
    prob = OptimizationProblem(loss; gradient = gradient!)
    linesearch, representation = GeometricSolvers.Static(1e-2), Lift(; retraction)
    device(Y::BiorthogonalManifold) = BiorthogonalManifold(JLArray(Y.A))
    device(x) = NetworkParameters((; Y = device(x.Y), W = JLArray(x.W)))
    stored(Y::BiorthogonalManifold) = Array(Y.A)
    stored(x) = vcat(vec(Array(x.Y.A)), vec(Array(x.W)))
    for method in (GradientMethod(; linesearch, representation),
        # the default search evaluates the slope at trials
            GradientMethod(; representation),
            MomentumMethod(; α = 0.5, linesearch, representation),
            Adam(; linesearch, representation),
            ScalarMomentAdam(; linesearch, representation)),
        x in (Y, NetworkParameters((; Y, W)))

        host = init(prob, x, method, C; rng = Xoshiro(75))
        dev = init(prob, device(x), method, JLArray(C); rng = Xoshiro(75))
        _assert_method_state_backend(dev.state.method_state, JLArray, T)
        for _ in 1:5
            a, b = step!!(host), step!!(dev)
            @test abs(a.gnorm - b.gnorm) ≤ 256 * eps(T) * max(1, a.gnorm)
        end
        reference = stored(host.state.x)
        @test norm(stored(dev.state.x) - reference) ≤ 64 * eps(T) * norm(reference)
        @test norm(reference - stored(x)) > 1e-3
    end
end
