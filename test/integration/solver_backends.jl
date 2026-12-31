# `solve` and `step!!` of an `OptimizationProblem` on `JLArray` vectors, manifolds, and
# `NetworkParameters` trees under `allowscalar(false)`.

using GeometricOptimizers
using GeometricOptimizers: GeometricSolvers, Lift, step!!
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using LinearAlgebra: norm, tr
using NeuralNetworkParameters: NetworkParameters
using Random: Xoshiro
using Test

include("../helpers/eltypes.jl")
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

@testset "Refused mixed-backend and GPU AD starts" begin
    square(x, p) = sum(abs2, x)
    square!(g, x, p) = (g .= 2 .* x; nothing)
    prob = OptimizationProblem(square; gradient = square!)
    Y_st = rand(Xoshiro(3), StiefelManifold{Float64}, 4, 2)
    for bad_tree in (
        NetworkParameters((a = JLArray(Float64[1, 2]), b = Float64[1, 2])),
        NetworkParameters((a = StiefelManifold(JLArray(copy(Y_st.A))), b = Float64[1, 2])))
        for entry in (init, solve)
            @test_throws r"^ArgumentError: mixed backends in `NetworkParameters` start:" entry(
                prob, bad_tree, GradientMethod())
        end
    end
    prob_ad = OptimizationProblem((x, p) -> 0.0)
    for bad_ad in (
        StiefelManifold(JLArray(copy(Y_st.A))),
        GrassmannManifold(JLArray(copy(Y_st.A))))
        @test_throws r"^ArgumentError: .*keyword `gradient`"s init(
            prob_ad, bad_ad, GradientMethod())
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
