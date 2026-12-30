using GeometricOptimizers
using GeometricOptimizers: GeometricSolvers, HeldOutStopping
using GPUArraysCore: GPUArraysCore
using JLArrays: JLArray
using KernelAbstractions: get_backend
using LinearAlgebra: I, norm
using NeuralNetworkParameters: NetworkParameters
using Random: Xoshiro
using Test

include("../helpers/eltypes.jl")

const jl_backend = get_backend(JLArray(zeros(Float32, 1)))

@testset "JLArray device solves under allowscalar(false)" begin
    GPUArraysCore.allowscalar(false)

    @testset "$T" for T in REAL_ELTYPES
        # Zero-residual nonlinear problem whose residual is scalar-indexing-free
        rng = Xoshiro(202)
        A_host = T.(randn(rng, 8, 5))
        v_true = T[0.6, -0.4, 0.5, -0.3, 0.7]
        b_host = A_host * v_true .+ T(0.25) .* (A_host * (v_true .^ 2))
        A_dev = JLArray(A_host)
        b_dev = JLArray(b_host)

        function r_dev!(res, ps, p)
            A, b = p
            v = vcat(ps.u, ps.v)
            res .= A * v .- b .+ T(0.25) .* (A * (v .^ 2))
            return res
        end
        ps_host₀ = NetworkParameters((u = T[0.2, -0.1, 0.3], v = T[-0.2, 0.4]))
        ps_dev₀ = NetworkParameters((u = JLArray(copy(ps_host₀.u)),
            v = JLArray(copy(ps_host₀.v))))

        # (1) Plain solve with default method (selects SVDFactorization on GPU)
        prob_plain = ParameterLeastSquaresProblem(r_dev!, 8)
        ps_h, st_h = solve(prob_plain, ps_host₀, nothing, (A_host, b_host);
            f_reltol = 10 * eps(T), g_tol = 10 * eps(T))
        ps_d, st_d = solve(prob_plain, ps_dev₀, nothing, (A_dev, b_dev);
            f_reltol = 10 * eps(T), g_tol = 10 * eps(T))
        @test st_h.code === GeometricOptimizers.SUCCESS
        @test st_d.code === GeometricOptimizers.SUCCESS
        @test ps_d.u isa JLArray{T} && get_backend(ps_d.u) == jl_backend
        @test ps_d.v isa JLArray{T} && get_backend(ps_d.v) == jl_backend
        @test norm(Array(ps_d.u) - ps_h.u) ≤ 100 * eps(T) * max(one(T), norm(ps_h.u))
        @test norm(Array(ps_d.v) - ps_h.v) ≤ 100 * eps(T) * max(one(T), norm(ps_h.v))

        # (2) weight_decay > 0 (also with analytic Jacobian, zero scalar indexing)
        λ = T(0.3)
        b_lin_host = A_host * v_true
        b_lin_dev = JLArray(b_lin_host)
        v_ridge_exact = (A_host' * A_host + λ * I) \ (A_host' * b_lin_host)
        r_lin_dev!(res, ps, p) = ((A, b) = p; res .= A * vcat(ps.u, ps.v) .- b; res)
        J_lin_dev!(J, ps, p) = (J .= p[1]; J)
        prob_wd_ad = ParameterLeastSquaresProblem(r_lin_dev!, 8; weight_decay = λ)
        prob_wd_an = ParameterLeastSquaresProblem(
            r_lin_dev!, 8; jacobian = J_lin_dev!, weight_decay = λ)
        m_svd = GeometricSolvers.GaussNewton(;
            linsolve = GeometricSolvers.SVDFactorization(),
            globalization = GeometricSolvers.LevenbergMarquardt())
        for prob_wd in (prob_wd_ad, prob_wd_an)
            ps_hw, st_hw = solve(prob_wd, ps_host₀, m_svd, (A_host, b_lin_host))
            ps_dw, st_dw = solve(prob_wd, ps_dev₀, nothing, (A_dev, b_lin_dev))
            @test st_hw.code === GeometricOptimizers.SUCCESS
            @test st_dw.code === GeometricOptimizers.SUCCESS
            @test ps_dw.u isa JLArray{T} && get_backend(ps_dw.u) == jl_backend
            @test ps_dw.v isa JLArray{T} && get_backend(ps_dw.v) == jl_backend
            err_u = norm(Array(ps_dw.u) - ps_hw.u)
            err_v = norm(Array(ps_dw.v) - ps_hw.v)
            scale_u = max(one(T), norm(ps_hw.u))
            scale_v = max(one(T), norm(ps_hw.v))
            @test err_u ≤ 1000 * eps(T) * scale_u
            @test err_v ≤ 1000 * eps(T) * scale_v
            @test norm(vcat(Array(ps_dw.u), Array(ps_dw.v)) - v_ridge_exact) ≤
                  sqrt(eps(T)) * max(one(T), norm(v_ridge_exact))
        end

        # (3) linear_leaves (VariableProjection on JLArray)
        b_sep_host = A_host[:, 1:3] * tanh.(v_true[1:3]) .+ A_host[:, 4:5] * v_true[4:5]
        b_sep_dev = JLArray(b_sep_host)
        function r_sep_dev!(res, ps, p)
            A, b = p
            Au = A[:, 1:3] * tanh.(ps.u)
            Av = A[:, 4:5] * ps.v
            res .= Au .+ Av .- b
            return res
        end
        prob_vp_dev = ParameterLeastSquaresProblem(r_sep_dev!, 8; linear_leaves = :v)
        ps_hvp, st_hvp = solve(prob_vp_dev, ps_host₀, nothing, (A_host, b_sep_host);
            f_reltol = 10 * eps(T), g_tol = 10 * eps(T))
        ps_dvp, st_dvp = solve(prob_vp_dev, ps_dev₀, nothing, (A_dev, b_sep_dev);
            f_reltol = 10 * eps(T), g_tol = 10 * eps(T))
        @test st_hvp.code === GeometricOptimizers.SUCCESS
        @test st_dvp.code === GeometricOptimizers.SUCCESS
        @test ps_dvp.u isa JLArray{T} && get_backend(ps_dvp.u) == jl_backend
        @test ps_dvp.v isa JLArray{T} && get_backend(ps_dvp.v) == jl_backend
        @test norm(Array(ps_dvp.u) - ps_hvp.u) ≤ 100 * eps(T) * max(one(T), norm(ps_hvp.u))
        @test norm(Array(ps_dvp.v) - ps_hvp.v) ≤ 100 * eps(T) * max(one(T), norm(ps_hvp.v))

        # (4) HeldOutStopping on JLArray (start far enough to take >= 4 steps in both precisions)
        ps_dev_far₀ = NetworkParameters((u = JLArray(T[-1.5, 1.8, -1.2]),
            v = JLArray(T[1.4, -1.6])))
        seen_u = Vector{Vector{T}}()
        seen_v = Vector{Vector{T}}()
        k_ho = Ref(0)
        function ho_dev(ps)
            k_ho[] += 1
            push!(seen_u, Array(ps.u))
            push!(seen_v, Array(ps.v))
            return k_ho[] == 1 ? T(1.0) : T(2.0) + T(k_ho[]) + sum(abs2, ps.u) * zero(T)
        end
        stopping = HeldOutStopping(2)
        ps_dho, st_dho = solve(
            prob_plain, ps_dev_far₀, nothing, (A_dev, b_dev);
            heldout = ho_dev, stopping = stopping)
        @test st_dho.code === GeometricOptimizers.STALLED
        @test ps_dho.u isa JLArray{T} && get_backend(ps_dho.u) == jl_backend
        @test ps_dho.v isa JLArray{T} && get_backend(ps_dho.v) == jl_backend
        @test stopping.checks == 3
        @test Array(ps_dho.u) == seen_u[1]
        @test Array(ps_dho.v) == seen_v[1]
        @test Array(ps_dho.u) != seen_u[end]
        r_dho = zeros(T, 8)
        r_dev!(r_dho, NetworkParameters((u = Array(ps_dho.u), v = Array(ps_dho.v))),
            (A_host, b_host))
        @test isapprox(st_dho.fnorm, norm(r_dho); rtol = 8 * eps(T))
    end
end
