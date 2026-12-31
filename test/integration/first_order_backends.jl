# `JLArray` backend tests for first-order methods on the solve core under `allowscalar(false)`.

using GeometricOptimizers
using GeometricOptimizers: GeometricSolvers, Lift, step!!
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using LinearAlgebra: Diagonal, norm, tr
using NeuralNetworkParameters: NetworkParameters
using Random: Xoshiro
using Test

include("../helpers/eltypes.jl")
include("../helpers/jlarray_cholesky.jl")

allowscalar(false)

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
        for _ in 1:5
            step!!(s_st_h)
            step!!(s_st_d)
        end
        @test s_st_d.state.x.A isa JLArray{T, 2}
        @test norm(Array(s_st_d.state.x.A) - s_st_h.state.x.A) ≤ 64 * eps(T)

        # GrassmannManifold
        s_gr_h = init(prob_gr, Z_h, method, M_h; rng = Xoshiro(72))
        s_gr_d = init(prob_gr, Z_d, method, M_d; rng = Xoshiro(72))
        for _ in 1:5
            step!!(s_gr_h)
            step!!(s_gr_d)
        end
        @test s_gr_d.state.x.A isa JLArray{T, 2}
        @test norm(Array(s_gr_d.state.x.A) - s_gr_h.state.x.A) ≤ 64 * eps(T)

        # NetworkParameters tree
        s_tr_h = init(prob_tr, ps_h, method, (C = C_h, M = M_h); rng = Xoshiro(73))
        s_tr_d = init(prob_tr, ps_d, method, (C = C_d, M = M_d); rng = Xoshiro(73))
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
end
