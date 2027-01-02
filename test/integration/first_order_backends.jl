# `JLArray` backend tests for the first-order and the quasi-Newton methods on the solve core under
# `allowscalar(false)`.

using GeometricOptimizers
using GeometricOptimizers: Ambient, GeometricSolvers, Lift, LiftVector, step!!
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using LinearAlgebra: Diagonal, Symmetric, diag, eigvecs, norm, qr, svd, tr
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
# the pairs of `LBFGS` are on the device, and their scalars on the host
function _assert_method_state_backend(
        ms::GeometricOptimizers.LimitedMethodState, ::Type{AT}, ::Type{T}) where {AT, T}
    for v in [ms.S; ms.Y]
        _assert_value_backend(v, AT, T)
    end
    @test ms.ρ isa Vector{T} && ms.a isa Vector{T}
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
        Adam(; δ = zero(T), linesearch = ls),
        ScalarMomentAdam(; linesearch = ls),
        ScalarMomentAdam(; δ = zero(T), ambient_norm = true, linesearch = ls),
        AdamWithEuclideanDecay(; λ = T(0.1), linesearch = ls),
        AdamWithEuclideanDecay(; δ = zero(T), λ = T(0.1), linesearch = ls),
        BFGS(; linesearch = ls), DFP(; linesearch = ls), LBFGS(; linesearch = ls),
        LBFGS(; memory = 2, linesearch = ls, representation = Ambient()),
        BarzilaiBorwein(),
        BarzilaiBorwein(; linesearch = GeometricSolvers.Static(T(1 / 2))))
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

@testset "The bound on yᵀQy on a JLArray, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem((x, p) -> p * sum(abs2, x) / 2;
        gradient = (g, x, p) -> (g .= p .* x; nothing))
    for M in (BFGS, DFP), σ in T[3e-8, 1, 3e8],
        (δ, due) in ((eps(T) / 4, true), (4 * eps(T), false))
        solver = init(prob, JLArray(T[0, 2]),
            M(; linesearch = GeometricSolvers.Static(0.5)), σ; g_reltol = 0)
        ms = solver.state.method_state
        copyto!(ms.Q, T[1 0; 0 δ] ./ σ)
        GeometricOptimizers.evaluate!!(solver)
        GeometricOptimizers.direction!!(solver.state, solver.method)
        @test ms.Q isa JLArray{T, 2}
        @test ms.scale_due == due
    end
end

@testset "The methods on JLArray manifolds and trees, $T" for T in REAL_ELTYPES
    rng = Xoshiro(701)
    N, n = 6, 3
    C_h = T.(randn(rng, N, n))
    M_h = T.(randn(rng, N, N))
    M_h = (M_h + M_h') / 2
    Y_h = rand(rng, StiefelManifold{T}, N, n)
    Z_h = rand(rng, GrassmannManifold{T}, N, n)
    v_h = T[1, -2, 3]
    # The starts of the quasi-Newton methods are near the minimisers, where the Hessian is positive
    # definite: a secant pair of a small curvature enlarges the round-off of the two backends.
    top = eigvecs(Symmetric(M_h))[:, (N - n + 1):N]
    Z_near = GrassmannManifold(Matrix(qr(top + Z_h.A / 4).Q))
    U, _, V = svd(C_h)
    near = qr(U * V' + Y_h.A / 4)
    Y_near = StiefelManifold(Matrix(near.Q) * Diagonal(sign.(diag(near.R))))

    C_d = JLArray(copy(C_h))
    M_d = JLArray(copy(M_h))
    on_device(x::StiefelManifold) = StiefelManifold(JLArray(copy(x.A)))
    on_device(x::GrassmannManifold) = GrassmannManifold(JLArray(copy(x.A)))
    on_device(x::AbstractVector) = JLArray(copy(x))
    Y_d = on_device(Y_h)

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
            AdamWithEuclideanDecay(; λ = T(0.1), linesearch = ls, representation = rep)),
        ("BFGS", BFGS(; linesearch = ls, representation = rep)),
        ("DFP", DFP(; linesearch = ls, representation = rep)),
        ("LBFGS", LBFGS(; linesearch = ls, representation = rep)),
        ("BarzilaiBorwein", BarzilaiBorwein()),
        ("BarzilaiBorwein Lift", BarzilaiBorwein(; representation = rep)),
        ("BarzilaiBorwein ProjectionTransport",
            BarzilaiBorwein(;
                representation = Ambient(; transport = ProjectionTransport())))
    )

    @testset "$name" for (name, method) in methods
        quasi_newton = method isa Union{BFGS, DFP, LBFGS}
        Z₀ = quasi_newton ? Z_near : Z_h
        tree₀ = (Y = quasi_newton ? Y_near : Y_h, Z = Z₀, v = v_h)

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
        s_gr_h = init(prob_gr, Z₀, method, M_h; rng = Xoshiro(72))
        s_gr_d = init(prob_gr, on_device(Z₀), method, M_d; rng = Xoshiro(72))
        _assert_method_state_backend(s_gr_d.state.method_state, JLArray, T)
        for _ in 1:5
            step!!(s_gr_h)
            step!!(s_gr_d)
        end
        @test s_gr_d.state.x.A isa JLArray{T, 2}
        @test norm(Array(s_gr_d.state.x.A) - s_gr_h.state.x.A) ≤ 64 * eps(T)

        # NetworkParameters tree
        s_tr_h = init(prob_tr, NetworkParameters(tree₀), method, (C = C_h, M = M_h);
            rng = Xoshiro(73))
        s_tr_d = init(prob_tr, NetworkParameters(map(on_device, tree₀)), method,
            (C = C_d, M = M_d); rng = Xoshiro(73))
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
            ScalarMomentAdam(; linesearch, representation),
            BarzilaiBorwein(; representation)),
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
    # The quasi-Newton methods start near the target, where the pairs have positive curvature.
    near = T.(Y.A .+ randn(rng, 6, 4) ./ 10)
    fixed = GeometricSolvers.Static(0.25)
    for method in (BFGS(; linesearch = fixed, representation),
            DFP(; linesearch = fixed, representation),
            LBFGS(; linesearch = fixed, representation),
            LBFGS(; initial = :bfgs, linesearch = fixed, representation)),
        x in (Y, NetworkParameters((; Y, W)))

        host = init(prob, x, method, near; rng = Xoshiro(75))
        dev = init(prob, device(x), method, JLArray(near); rng = Xoshiro(75))
        _assert_method_state_backend(dev.state.method_state, JLArray, T)
        for _ in 1:5
            step!!(host)
            step!!(dev)
        end
        ms = dev.state.method_state
        @test method isa LBFGS ? ms.npairs == 5 : !ms.fresh
        reference = stored(host.state.x)
        @test norm(stored(dev.state.x) - reference) ≤ 64 * eps(T) * max(1, norm(reference))
        @test norm(reference - stored(x)) > 1e-2
    end
end

@testset "A symplectic start on a device is refused, $T" for T in REAL_ELTYPES
    U = SymplecticStiefelManifold(JLArray(T[1 2; 0 1]))
    prob = OptimizationProblem((U, p) -> sum(abs2, U.A) / 2; gradient = (
        G, U, p) -> copyto!(G, U.A))
    for method in (BFGS(), DFP(), LBFGS())
        @test_throws r"^ArgumentError: the section of `SymplecticStiefelManifold` is computed on the host" init(
            prob, U, method)
    end
end

@testset "Ambient with a geodesic step on JLArray, $T" for T in REAL_ELTYPES
    # A Cayley step in `Ambient` needs an `lu!`, which `JLArray` has not. This step needs products.
    rng = Xoshiro(711)
    Y_h = rand(rng, StiefelManifold{T}, 12, 3)
    Y_d = StiefelManifold(JLArray(copy(Y_h.A)))
    C_h = T.(randn(rng, 12, 3))
    C_h .*= 3 / norm(C_h)
    C_d = JLArray(copy(C_h))
    prob = OptimizationProblem((Y, p) -> sum(abs2, Y.A .- p) / 2;
        gradient = (g, Y, p) -> (g .= Y.A .- p; nothing))
    ls = GeometricSolvers.Static(T(0.1))
    for algorithm in (GeometricOptimizers.ScaledSquaring(), GeometricOptimizers.NativePade()),
        transport in (RotationTransport(), ProjectionTransport())

        representation = Ambient(; transport, retraction = Geodesic(algorithm))
        for method in (GradientMethod(; linesearch = ls, representation),
            MomentumMethod(; α = T(0.5), linesearch = ls, representation),
            ScalarMomentAdam(; linesearch = ls, representation))
            s_h = init(prob, Y_h, method, C_h)
            s_d = init(prob, Y_d, method, C_d)
            for _ in 1:5
                step!!(s_h)
                step!!(s_d)
            end
            @test s_d.state.x.A isa JLArray{T, 2}
            @test s_d.state.iterations == 5
            @test norm(Array(s_d.state.x.A) - s_h.state.x.A) ≤ 64 * eps(T)
        end
        # a search reads `slope` on the device too
        method = GradientMethod(; representation)
        Y_s, st_d = solve(prob, Y_d, method, C_d; max_iterations = 3)
        @test Y_s.A isa JLArray{T, 2} && st_d.iterations == 3
        @test norm(Array(Y_s.A) -
                   first(solve(prob, Y_h, method, C_h; max_iterations = 3)).A) ≤
              64 * eps(T)
    end
end
