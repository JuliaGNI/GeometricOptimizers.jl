# The device sweeps of `device_manifolds.jl`, `device_products.jl` and `device_solve.jl` on a real
# Apple GPU, with `MtlArray` in place of the `JLArrays` stand-in, and the direct Cayley retraction
# and its three transports on Stiefel and Grassmann manifolds against the dense host reference.
# `runtests.jl` runs this file in the `metal` group, which a default run on Apple silicon includes
# and `Pkg.test(test_args = ["metal"])` selects anywhere.
#
# Where `Metal.functional()` is `true` the file runs the sweep. Where Metal loads and
# `Metal.functional()` is `false` the file runs no test and records one visible skip: on a Mac
# without a usable device, and inside a sandbox, where `Metal.devices()` is empty although the
# hardware is present. Metal precompiles there too, so the file loads and records its skip.
# The skip does not fail the run, so `.github/workflows/Metal.yml` keeps the guarantee instead: a
# step before the tests fails that job where Metal is not functional, so the workflow cannot pass
# without having run the sweeps.
#
# Metal supplies the `lu` that `JLArrays` lacks, so the two `cayley` rows that are gaps in
# `device_products.jl` pass here and every row is asserted to pass.

using GeometricOptimizers
using GeometricOptimizers: Ambient, Lift
using GPUArraysCore: allowscalar
using LinearAlgebra: I, norm, tr
using Metal
using Random
using Test

if Metal.functional()
    include(joinpath(@__DIR__, "..", "helpers", "allocations.jl"))
    include(joinpath(@__DIR__, "..", "helpers", "curvature_problems.jl"))
    include(joinpath(@__DIR__, "..", "..", "scripts", "device_products.jl"))
    include(joinpath(@__DIR__, "..", "..", "scripts", "device_manifolds.jl"))
    include(joinpath(@__DIR__, "..", "..", "scripts", "device_solve.jl"))

    @testset "the manifold operations run on Metal and match the host" begin
        for (name, status) in device_manifolds(MtlArray)
            @testset "$name" begin
                @test status === :pass
            end
        end
    end

    @testset "every product and sum runs on Metal and matches the host" begin
        @info "Metal device" Metal.device()
        for (name, status) in device_products(MtlArray)
            @testset "$name" begin
                @test status === :pass
            end
        end
    end

    # `global_section(Y)` forwards to `Random.default_rng()`, so Metal draws the same global
    # section as the host twin when `Random.seed!` is called and every row — including `Adam` — is
    # compared directly against the host twin (`matched_rng = true`). Metal supplies an `lu`, so
    # `Cayley()` runs too. Metal has no `Float64`, so the sweep runs in `Float32` only.
    @testset "solve! runs on Metal and matches the host twin, $(nameof(typeof(retraction)))" for retraction in (
        Cayley(), Geodesic())
        for (name, status) in device_solve(MtlArray, Float32; retraction = retraction)
            @testset "$name" begin
                @test status === :pass
            end
        end
    end

    # The direct Cayley retraction and the three direct transports on Metal, in `Float32`, on both
    # Stiefel and Grassmann manifolds. The oracle is the dense `M × M` Cayley transform
    # `(𝕀 - W/2)⁻¹(𝕀 + W/2)Y`, its orthogonal action `(𝕀 - W/2)⁻¹(𝕀 + W/2)Ξ` and its differential,
    # computed on the host in `Float64` from the same data, so a wrong formula fails here although a
    # host run of the same functions would agree with it. The bounds are those of the host test,
    # `test/manifolds/direct_cayley_and_metrics.jl`: the `Float32` data are exact in `Float64`, so
    # the reference adds no error of its own, and the device differs from the host only in the
    # rounding of its products and of its `2k × 2k` solve.
    @testset "the direct Cayley retraction and transports run on Metal and match the dense host reference" begin
        T = Float32
        rng = Random.Xoshiro(5)
        M, k = 20, 4
        proj(Y, Ξ) = Ξ - Y * (Y' * Ξ + Ξ' * Y) / 2
        generator(Y, Δ) = Δ * Y' - Y * Δ' + Y * Δ' * Y * Y'
        Y = rand(rng, StiefelManifold{T}, M, k)
        Δ = proj(Y.A, randn(rng, T, M, k))
        Δ = T(1 / 2) * Δ / norm(Δ)
        # a vector off the tangent space at `Y`, and a point that is not the retraction of `Δ`
        S = randn(rng, T, k, k)
        Ξ = proj(Y.A, randn(rng, T, M, k)) + Y.A * (S + S')
        Y_other = rand(rng, StiefelManifold{T}, M, k)

        Y₆₄, Δ₆₄, Ξ₆₄ = Float64.(Y.A), Float64.(Δ), Float64.(Ξ)
        Y_other₆₄ = Float64.(Y_other.A)
        W₆₄ = generator(Y₆₄, Δ₆₄)
        L = I - W₆₄ / 2
        retracted = L \ ((I + W₆₄ / 2) * Y₆₄)
        rotated = L \ ((I + W₆₄ / 2) * Ξ₆₄)
        differentiated = L \ (generator(Y₆₄, proj(Y₆₄, Ξ₆₄)) * (L \ Y₆₄))
        projected = proj(Y_other₆₄, Ξ₆₄)

        Y_d = StiefelManifold(MtlArray(Y.A))
        Δ_d, Ξ_d = MtlArray(Δ), MtlArray(Ξ)
        Y_other_d = StiefelManifold(MtlArray(Y_other.A))
        on_device(X) = X isa MtlMatrix && eltype(X) === T
        allowscalar(false)

        Y_new = cayley_direct(Y_d, Δ_d)
        @test on_device(Y_new.A)
        @test norm(Array(Y_new.A) - retracted) ≤ 50eps(T)
        @test norm(Array(Y_new.A)' * Array(Y_new.A) - I) ≤ 20eps(T)

        ws = DirectCayleyWorkspace(Y_d)
        Z = StiefelManifold(similar(Y_d.A))
        @test cayley_direct!(Z, Y_d, Δ_d, ws) === Z
        @test on_device(Z.A)
        @test norm(Array(Z.A) - retracted) ≤ 50eps(T)

        for (tr, reference, bound) in ((ProjectionTransport(), projected, 10eps(T)),
            (RotationTransport(), rotated, 50eps(T)),
            (DifferentiatedCayleyTransport(), differentiated, 50eps(T)))
            out = transport(Y_other_d, Y_d, Δ_d, Ξ_d, tr)
            @test on_device(out)
            @test norm(Array(out) - reference) ≤ bound * norm(Ξ)
            out! = similar(Ξ_d)
            @test transport!(out!, Y_other_d, Y_d, Δ_d, Ξ_d, tr, ws) === out!
            @test on_device(out!)
            @test norm(Array(out!) - reference) ≤ bound * norm(Ξ)
        end
    end

    @testset "Grassmann direct Cayley retraction and transports run on Metal and match the dense host reference" begin
        T = Float32
        rng = Random.Xoshiro(15)
        M, k = 20, 4
        gr_proj(Y, Ξ) = Ξ - Y * (Y' * Ξ)
        gr_gen(Y, Δ) =
            let K = gr_proj(Y, Δ)
                K * Y' - Y * K'
            end
        Y = rand(rng, GrassmannManifold{T}, M, k)
        Δ = gr_proj(Y.A, T.(randn(rng, M, k)))
        Δ = T(1 / 2) * Δ / norm(Δ)
        # Off-tangent `Ξ` with both symmetric and skew-symmetric vertical components
        Ξ = gr_proj(Y.A, T.(randn(rng, M, k))) + Y.A * T.(randn(rng, k, k))
        Y_other = rand(rng, GrassmannManifold{T}, M, k)

        Y₆₄, Δ₆₄, Ξ₆₄ = Float64.(Y.A), Float64.(Δ), Float64.(Ξ)
        Y_other₆₄ = Float64.(Y_other.A)
        W₆₄ = gr_gen(Y₆₄, Δ₆₄)
        L = I - W₆₄ / 2
        retracted = L \ ((I + W₆₄ / 2) * Y₆₄)
        rotated = L \ ((I + W₆₄ / 2) * Ξ₆₄)
        diff_unproj = L \ (gr_gen(Y₆₄, Ξ₆₄) * (L \ Y₆₄))
        differentiated = gr_proj(retracted, diff_unproj)
        projected = gr_proj(Y_other₆₄, Ξ₆₄)

        Y_d = GrassmannManifold(MtlArray(Y.A))
        Δ_d, Ξ_d = MtlArray(Δ), MtlArray(Ξ)
        Y_other_d = GrassmannManifold(MtlArray(Y_other.A))
        on_device(X) = X isa MtlMatrix && eltype(X) === T
        allowscalar(false)

        Y_new = cayley_direct(Y_d, Δ_d)
        @test Y_new isa GrassmannManifold{T}
        @test on_device(Y_new.A)
        @test norm(Array(Y_new.A) - retracted) ≤ 50eps(T)
        @test norm(Array(Y_new.A)' * Array(Y_new.A) - I) ≤ 20eps(T)

        ws = DirectCayleyWorkspace(Y_d)
        Z = GrassmannManifold(similar(Y_d.A))
        @test cayley_direct!(Z, Y_d, Δ_d, ws) === Z
        @test on_device(Z.A)
        @test norm(Array(Z.A) - retracted) ≤ 50eps(T)

        for (tr, reference, bound) in ((ProjectionTransport(), projected, 10eps(T)),
            (RotationTransport(), rotated, 50eps(T)),
            (DifferentiatedCayleyTransport(), differentiated, 50eps(T)))
            out = transport(Y_other_d, Y_d, Δ_d, Ξ_d, tr)
            @test on_device(out)
            @test norm(Array(out) - reference) ≤ bound * norm(Ξ)
            out! = similar(Ξ_d)
            @test transport!(out!, Y_other_d, Y_d, Δ_d, Ξ_d, tr, ws) === out!
            @test on_device(out!)
            @test norm(Array(out!) - reference) ≤ bound * norm(Ξ)
        end
    end

    @testset "a solve of an OptimizationProblem runs on Metal, $linesearch" for linesearch in (
        nothing, GeometricOptimizers.GeometricSolvers.Backtracking(; expand = true))
        T = Float32
        allowscalar(false)
        prob = OptimizationProblem((x, p) -> sum(p .* x .^ 2) / 2 - sum(x);
            gradient = (g, x, p) -> (g .= p .* x .- 1; nothing))
        x₀, d = T[1, -2, 3], T[1, 4, 10]
        x, status = solve(prob, MtlArray(x₀), GradientMethod(; linesearch), MtlArray(d))
        @test x isa MtlVector{T}
        @test status isa GeometricOptimizers.OptimizationStatus{T}
        @test status.code === GeometricOptimizers.SUCCESS
        # the smallest curvature is 1, so the error is at most the norm of the gradient
        @test norm(Array(x) - 1 ./ d) ≤ sqrt(eps(T)) * norm(d .* x₀ .- 1)
    end

    @testset "RiemannianTrustRegion runs on Metal and matches the host, $name" for (name, hvp) in (
        ("with hvp", (Hv, x, v, d) -> (Hv .= d .* v .+ 3 .* x .^ 2 .* v; nothing)),
        ("without hvp", nothing))
        T = Float32
        allowscalar(false)
        prob = OptimizationProblem(
            (x, d) -> sum(d .* x .^ 2) / 2 + sum(x .^ 4) / 4 - sum(x);
            gradient = (g, x, d) -> (g .= d .* x .+ x .^ 3 .- 1; nothing), hvp)
        x₀, d = T[1, -2, 3], T[1, 4, 10]
        x, status = solve(prob, x₀, RiemannianTrustRegion(), d)
        y, device_status = solve(
            prob, MtlArray(x₀), RiemannianTrustRegion(), MtlArray(d))
        @test y isa MtlVector{T}
        @test status.code === device_status.code === GeometricOptimizers.SUCCESS
        @test device_status.hvp_calls > 0
        # the smallest curvature is 1, so each error is at most the norm of its gradient
        @test norm(Array(y) - x) ≤ 2 * sqrt(eps(T)) * norm(d .* x₀ .+ x₀ .^ 3 .- 1)
    end

    @testset "RiemannianTrustRegion on manifolds and a tree runs on Metal, $name" for (name, exact) in (
        ("with hvp", true), ("without hvp", false))
        T = Float32
        allowscalar(false)
        device(x::AbstractArray) = MtlArray(x)
        device(Y::StiefelManifold) = StiefelManifold(MtlArray(Y.A))
        device(Y::GrassmannManifold) = GrassmannManifold(MtlArray(Y.A))
        device(x::NamedTuple) = map(device, x)
        device(x::NetworkParameters) = NetworkParameters(
            (Y = device(x.Y), Z = device(x.Z), v = device(x.v)))
        storage(Y) = Y.A
        storage(x::NetworkParameters) = vcat(vec(x.Y.A), vec(x.Z.A), x.v)
        S, G = trace_data(StiefelManifold, T), trace_data(GrassmannManifold, T)
        both = OptimizationProblem(
            (x, p) -> TRACE.f(x.Y, p.S) + TRACE.f(x.Z, p.G) + sum(abs2, x.v) / 2;
            gradient = (g, x, p) -> (trace_gradient!(g.Y, x.Y, p.S);
                trace_gradient!(g.Z, x.Z, p.G);
                g.v .= x.v;
                nothing),
            hvp = exact ?
                  (Hv, x, v, p) -> (trace_product!(Hv.Y, x.Y, v.Y, p.S);
                trace_product!(Hv.Z, x.Z, v.Z, p.G);
                Hv.v .= v.v;
                nothing) : nothing)
        tree = NetworkParameters((Y = trace_point(StiefelManifold, T),
            Z = trace_point(GrassmannManifold, T), v = T[1, -2, 3]))
        single = exact ? TRACE : TRACE_DIFFERENCES
        # the rounding of the device product enters the difference of two gradients over `√eps(T)`
        bound = exact ? 1000 * eps(T) : 32 * sqrt(eps(T))
        for representation in (Lift(), Lift(; retraction = Geodesic()), Ambient()),
            (prob, x₀, p) in ((single, tree.Y, S), (single, tree.Z, G), (
                both, tree, (; S, G)))

            method = RiemannianTrustRegion(; representation)
            x, _ = solve(prob, x₀, method, p; rng = Random.Xoshiro(1), max_iterations = 3)
            y, status = solve(prob, device(x₀), method, device(p);
                rng = Random.Xoshiro(1), max_iterations = 3)
            @test storage(y) isa MtlArray{T}
            @test status.iterations == 3 && status.hvp_calls > 0
            @test norm(Array(storage(y)) - storage(x)) ≤ bound
            @test norm(storage(x) - storage(x₀)) > 0.1
        end
    end

    @testset "ParameterLeastSquaresProblem runs on Metal under allowscalar(false)" begin
        T = Float32
        allowscalar(false)
        rng = Random.Xoshiro(303)
        A_host = T.(randn(rng, 8, 5))
        v_true = T[0.6, -0.4, 0.5, -0.3, 0.7]
        b_host = A_host * v_true .+ T(0.25) .* (A_host * (v_true .^ 2))
        A_dev = MtlArray(A_host)
        b_dev = MtlArray(b_host)

        function r_mtl!(res, ps, p)
            A, b = p
            v = vcat(ps.u, ps.v)
            res .= A * v .- b .+ T(0.25) .* (A * (v .^ 2))
            return res
        end
        ps_host₀ = NetworkParameters((u = T[0.2, -0.1, 0.3], v = T[-0.2, 0.4]))
        ps_dev₀ = NetworkParameters((
            u = MtlArray(copy(ps_host₀.u)), v = MtlArray(copy(ps_host₀.v))))

        # Plain solve with GPU default method (SVDFactorization + LevenbergMarquardt)
        prob_plain = ParameterLeastSquaresProblem(r_mtl!, 8)
        ps_h, st_h = solve(prob_plain, ps_host₀, nothing, (A_host, b_host);
            f_reltol = 10 * eps(T), g_tol = 10 * eps(T))
        ps_d, st_d = solve(prob_plain, ps_dev₀, nothing, (A_dev, b_dev);
            f_reltol = 10 * eps(T), g_tol = 10 * eps(T))
        @test st_h.code === GeometricOptimizers.SUCCESS
        @test st_d.code === GeometricOptimizers.SUCCESS
        @test ps_d.u isa MtlArray{T} && ps_d.v isa MtlArray{T}
        @test norm(Array(ps_d.u) - ps_h.u) ≤ 100 * eps(T) * max(one(T), norm(ps_h.u))
        @test norm(Array(ps_d.v) - ps_h.v) ≤ 100 * eps(T) * max(one(T), norm(ps_h.v))

        # weight_decay > 0 (both AD Jacobian and analytic Jacobian)
        λ = T(0.3)
        b_lin_host = A_host * v_true
        b_lin_dev = MtlArray(b_lin_host)
        r_lin_mtl!(res, ps, p) = ((A, b) = p; res .= A * vcat(ps.u, ps.v) .- b; res)
        J_lin_mtl!(J, ps, p) = (J .= p[1]; J)
        m_svd = GeometricOptimizers.GeometricSolvers.GaussNewton(;
            linsolve = GeometricOptimizers.GeometricSolvers.SVDFactorization(),
            globalization = GeometricOptimizers.GeometricSolvers.LevenbergMarquardt())
        for prob_wd in (
            ParameterLeastSquaresProblem(r_lin_mtl!, 8; weight_decay = λ),
            ParameterLeastSquaresProblem(
            r_lin_mtl!, 8; jacobian = J_lin_mtl!, weight_decay = λ))
            ps_hw, st_hw = solve(prob_wd, ps_host₀, m_svd, (A_host, b_lin_host))
            ps_dw, st_dw = solve(prob_wd, ps_dev₀, nothing, (A_dev, b_lin_dev))
            @test st_hw.code === GeometricOptimizers.SUCCESS
            @test st_dw.code === GeometricOptimizers.SUCCESS
            @test ps_dw.u isa MtlArray{T} && ps_dw.v isa MtlArray{T}
            @test norm(Array(ps_dw.u) - ps_hw.u) ≤ 100 * eps(T) * max(one(T), norm(ps_hw.u))
            @test norm(Array(ps_dw.v) - ps_hw.v) ≤ 100 * eps(T) * max(one(T), norm(ps_hw.v))
        end

        # linear_leaves (VariableProjection on Metal)
        b_sep_host = A_host[:, 1:3] * tanh.(v_true[1:3]) .+ A_host[:, 4:5] * v_true[4:5]
        b_sep_dev = MtlArray(b_sep_host)
        function r_sep_mtl!(res, ps, p)
            A, b = p
            res .= A[:, 1:3] * tanh.(ps.u) .+ A[:, 4:5] * ps.v .- b
            return res
        end
        prob_vp = ParameterLeastSquaresProblem(r_sep_mtl!, 8; linear_leaves = :v)
        ps_hvp, st_hvp = solve(prob_vp, ps_host₀, nothing, (A_host, b_sep_host);
            f_reltol = 10 * eps(T), g_tol = 10 * eps(T))
        ps_dvp, st_dvp = solve(prob_vp, ps_dev₀, nothing, (A_dev, b_sep_dev);
            f_reltol = 10 * eps(T), g_tol = 10 * eps(T))
        @test st_hvp.code === GeometricOptimizers.SUCCESS
        @test st_dvp.code === GeometricOptimizers.SUCCESS
        @test ps_dvp.u isa MtlArray{T} && ps_dvp.v isa MtlArray{T}
        @test norm(Array(ps_dvp.u) - ps_hvp.u) ≤ 100 * eps(T) * max(one(T), norm(ps_hvp.u))
        @test norm(Array(ps_dvp.v) - ps_hvp.v) ≤ 100 * eps(T) * max(one(T), norm(ps_hvp.v))

        # HeldOutStopping on Metal
        ps_dev_far₀ = NetworkParameters((
            u = MtlArray(T[-1.5, 1.8, -1.2]), v = MtlArray(T[1.4, -1.6])))
        seen_u = Vector{Vector{T}}()
        seen_v = Vector{Vector{T}}()
        k_ho = Ref(0)
        function ho_mtl(ps)
            k_ho[] += 1
            push!(seen_u, Array(ps.u))
            push!(seen_v, Array(ps.v))
            return k_ho[] == 1 ? T(1.0) : T(2.0) + T(k_ho[]) + sum(abs2, ps.u) * zero(T)
        end
        stopping = HeldOutStopping(2)
        ps_dho, st_dho = solve(
            prob_plain, ps_dev_far₀, nothing, (A_dev, b_dev);
            heldout = ho_mtl, stopping = stopping)
        @test st_dho.code === GeometricOptimizers.STALLED
        @test ps_dho.u isa MtlArray{T} && ps_dho.v isa MtlArray{T}
        @test stopping.checks == 3
        @test Array(ps_dho.u) == seen_u[1]
        @test Array(ps_dho.v) == seen_v[1]
        @test Array(ps_dho.u) != seen_u[end]
        r_dho = zeros(T, 8)
        r_mtl!(r_dho, NetworkParameters((u = Array(ps_dho.u), v = Array(ps_dho.v))),
            (A_host, b_host))
        @test isapprox(st_dho.fnorm, norm(r_dho); rtol = 8 * eps(T))
    end

    @testset "global_section and GlobalSection thread caller RNG on Metal" begin
        T = Float32
        allowscalar(false)
        for MT in (StiefelManifold, GrassmannManifold), (N, n) in ((6, 3), (12, 4))

            Y = MT(MtlArray(rand(Random.Xoshiro(500 + N), MT{T}, N, n).A))
            Random.seed!(999)
            ref = (rand(), rand())

            Random.seed!(999)
            λ1 = global_section(Random.Xoshiro(17), Y)
            r1 = (rand(), rand())
            Random.seed!(999)
            λ2 = global_section(Random.Xoshiro(17), Y)
            r2 = (rand(), rand())
            @test r1 == ref && r2 == ref
            @test λ1 isa MtlMatrix{T}
            @test eltype(λ1) === T
            @test size(λ1) == (N, N - n)
            @test Array(λ1) == Array(λ2)
            @test norm(Array(λ1' * λ1) - I) < 100 * eps(T)
            @test norm(Array(Y.A' * λ1)) < 100 * eps(T)

            Random.seed!(999)
            λ_a = global_section(Random.Xoshiro(1), Y)
            ra = (rand(), rand())
            Random.seed!(999)
            λ_b = global_section(Random.Xoshiro(2), Y)
            rb = (rand(), rand())
            @test ra == ref && rb == ref
            @test Array(λ_a) != Array(λ_b)

            Random.seed!(999)
            gs1 = GlobalSection(Random.Xoshiro(17), Y)
            r3 = (rand(), rand())
            Random.seed!(999)
            gs2 = GlobalSection(Random.Xoshiro(17), Y)
            r4 = (rand(), rand())
            @test r3 == ref && r4 == ref
            @test gs1.λ isa MtlMatrix{T}
            @test gs1.Y isa MT{T, <:MtlMatrix{T}}
            @test eltype(gs1.λ) === T
            @test Array(gs1.λ) == Array(gs2.λ)
            @test Array(gs1.λ) == Array(λ1)
            @test norm(Array(gs1.λ' * gs1.λ) - I) < 100 * eps(T)
            @test norm(Array(gs1.Y.A' * gs1.λ)) < 100 * eps(T)
        end

        for (N, n2) in ((6, 6), (12, 8))
            n = n2 ÷ 2
            Y = BiorthogonalManifold(MtlArray(rand(
                Random.Xoshiro(550 + N), BiorthogonalManifold{T}, N, n2).A))
            Random.seed!(999)
            ref = (rand(), rand())

            Random.seed!(999)
            λ1 = global_section(Random.Xoshiro(17), Y)
            r1 = (rand(), rand())
            Random.seed!(999)
            λ2 = global_section(Random.Xoshiro(17), Y)
            r2 = (rand(), rand())
            Random.seed!(999)
            λ_a = global_section(Random.Xoshiro(1), Y)
            ra = (rand(), rand())
            Random.seed!(999)
            λ_b = global_section(Random.Xoshiro(2), Y)
            rb = (rand(), rand())
            @test r1 == ref && r2 == ref && ra == ref && rb == ref
            @test λ1 isa MtlMatrix{T}
            @test eltype(λ1) === T
            @test size(λ1) == (N, 2 * (N - n))
            @test Array(λ1) == Array(λ2)
            @test Array(λ_a) != Array(λ_b)

            Y_h = Array(Y.A)
            λ_h = Array(λ1)
            Φ, Ψ = Y_h[:, 1:n], Y_h[:, (n + 1):(2n)]
            K, K̃ = λ_h[:, 1:(N - n)], λ_h[:, (N - n + 1):end]
            @test norm(K' * K - I) < 100 * eps(T)
            @test norm(Ψ' * K) < 100 * eps(T) * norm(Ψ)
            @test norm(hcat(Ψ, K̃)' * hcat(Φ, K) - I) < 100 * eps(T) * norm(Φ) * norm(Ψ)

            Random.seed!(999)
            gs1 = GlobalSection(Random.Xoshiro(17), Y)
            r3 = (rand(), rand())
            Random.seed!(999)
            gs2 = GlobalSection(Random.Xoshiro(17), Y)
            r4 = (rand(), rand())
            @test r3 == ref && r4 == ref
            @test gs1.λ isa MtlMatrix{T}
            @test gs1.Y isa BiorthogonalManifold{T, <:MtlMatrix{T}}
            @test eltype(gs1.λ) === T
            @test Array(gs1.λ) == Array(gs2.λ)
            @test Array(gs1.λ) == λ_h
        end
    end

    @testset "OptimizationProblem on manifolds and trees runs on Metal under allowscalar(false)" begin
        T = Float32
        allowscalar(false)
        rng = Random.Xoshiro(601)
        N, n = 8, 3
        C_h = T.(randn(rng, N, n))
        M_h = T.(randn(rng, N, N))
        M_h = (M_h + M_h') / 2
        Y_h = rand(rng, StiefelManifold{T}, N, n)
        Z_h = rand(rng, GrassmannManifold{T}, N, n)
        v_h = T[1, -2, 3]

        C_d = MtlArray(copy(C_h))
        M_d = MtlArray(copy(M_h))
        Y_d = StiefelManifold(MtlArray(copy(Y_h.A)))
        Z_d = GrassmannManifold(MtlArray(copy(Z_h.A)))
        v_d = MtlArray(copy(v_h))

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

        for rep in (Lift(; retraction = Cayley()), Lift(; retraction = Geodesic()),
            Ambient(; metric = CanonicalMetric(), transport = RotationTransport()))
            method = GradientMethod(; representation = rep)
            # Stiefel
            Y_sol_h, _ = solve(prob_st, Y_h, method, C_h; rng = Random.Xoshiro(7),
                max_iterations = 5)
            Y_sol_d, st_d = solve(prob_st, Y_d, method, C_d; rng = Random.Xoshiro(7),
                max_iterations = 5)
            @test Y_sol_d.A isa MtlMatrix{T}
            @test st_d isa GeometricOptimizers.OptimizationStatus{T}
            @test st_d.drift ≤ 100 * eps(T)
            @test norm(Array(Y_sol_d.A) - Y_sol_h.A) ≤ 1000 * eps(T)

            # Grassmann
            Z_sol_h, _ = solve(prob_gr, Z_h, method, M_h; rng = Random.Xoshiro(8),
                max_iterations = 5)
            Z_sol_d, st_gr = solve(prob_gr, Z_d, method, M_d; rng = Random.Xoshiro(8),
                max_iterations = 5)
            @test Z_sol_d.A isa MtlMatrix{T}
            @test st_gr.drift ≤ 100 * eps(T)
            @test norm(Array(Z_sol_d.A) - Z_sol_h.A) ≤ 1000 * eps(T)

            # NetworkParameters tree
            ps_sol_h, _ = solve(prob_tr, ps_h, method, (C = C_h, M = M_h);
                rng = Random.Xoshiro(9), max_iterations = 5)
            ps_sol_d, st_tr = solve(prob_tr, ps_d, method, (C = C_d, M = M_d);
                rng = Random.Xoshiro(9), max_iterations = 5)
            @test ps_sol_d.Y.A isa MtlMatrix{T}
            @test ps_sol_d.Z.A isa MtlMatrix{T}
            @test ps_sol_d.v isa MtlVector{T}
            @test st_tr.drift ≤ 100 * eps(T)
            @test norm(Array(ps_sol_d.Y.A) - ps_sol_h.Y.A) ≤ 1000 * eps(T)
            @test norm(Array(ps_sol_d.Z.A) - ps_sol_h.Z.A) ≤ 1000 * eps(T)
            @test norm(Array(ps_sol_d.v) - ps_sol_h.v) ≤ 1000 * eps(T)

            # Periodic re-orthonormalisation on Metal
            Y_drifted_d = StiefelManifold(MtlArray((one(T) + T(1e-3)) .* Y_h.A))
            Y_re_d, st_re = solve(prob_st, Y_drifted_d,
                GradientMethod(;
                    linesearch = GeometricOptimizers.GeometricSolvers.Static(T(1e-2)),
                    representation = rep),
                C_d; rng = Random.Xoshiro(10), reorthonormalize_every = 2, max_iterations = 2)
            @test Y_re_d.A isa MtlMatrix{T}
            @test st_re.drift ≤ 100 * eps(T)
        end
    end

    @testset "Quasi-Newton methods on the solve core run on Metal under allowscalar(false)" begin
        T = Float32
        allowscalar(false)
        rng = Random.Xoshiro(701)
        N, n = 8, 3
        C_h = T.(randn(rng, N, n))
        Y_h = rand(rng, StiefelManifold{T}, N, n)
        Z_h = rand(rng, GrassmannManifold{T}, N, n)
        v_h = T[1, -2, 3, -4]
        d_h = T[1, 2, 3, 4]
        problem(f, g!) = OptimizationProblem(f; gradient = g!)
        procrustes = problem((Y, p) -> sum(abs2, Y.A .- p) / 2,
            (g, Y, p) -> (g .= Y.A .- p; nothing))
        euclidean = problem((x, p) -> sum(p .* x .^ 2) / 2 - sum(x),
            (g, x, p) -> (g .= p .* x .- 1; nothing))
        starts = (
            ("vector", euclidean, v_h, MtlArray(v_h), d_h, MtlArray(d_h)),
            ("Stiefel", procrustes, Y_h,
                StiefelManifold(MtlArray(Y_h.A)), C_h, MtlArray(C_h)),
            ("Grassmann", procrustes, Z_h, GrassmannManifold(MtlArray(Z_h.A)), C_h,
                MtlArray(C_h)))
        fixed = GeometricOptimizers.GeometricSolvers.Static(T(1e-2))
        storage(x) = x isa AbstractVector ? x : x.A
        for linesearch in (fixed, nothing),
            (name, method) in (
                ("BFGS", BFGS(; linesearch)), ("DFP", DFP(; linesearch)),
                ("LBFGS", LBFGS(; memory = 3, linesearch)),
                ("LBFGS Ambient", LBFGS(; linesearch, representation = Ambient())))

            # the default search reaches the round-off floor after a few steps
            max_iterations = linesearch === nothing ? 3 : 5
            @testset "$name, $start, $linesearch" for (start, prob, x_h, x_d, p_h, p_d) in starts
                host = init(prob, x_h, method, p_h;
                    rng = Random.Xoshiro(17), max_iterations, g_reltol = 0)
                device = init(prob, x_d, method, p_d;
                    rng = Random.Xoshiro(17), max_iterations, g_reltol = 0)
                ms = device.state.method_state
                if method isa LBFGS
                    tangents = [ms.S; ms.Y]
                    @test all(
                        v -> (v isa GeometricOptimizers.LiftVector ? v.v : v) isa
                             MtlArray{T},
                        tangents)
                else
                    @test all(a -> a isa MtlArray{T}, (ms.Q, ms.s, ms.y, ms.Qy))
                end
                y_h, _ = solve!(host)
                y_d, status = solve!(device)
                @test storage(y_d) isa MtlArray{T}
                @test status isa GeometricOptimizers.OptimizationStatus{T}
                @test status.iterations == max_iterations
                @test norm(Array(storage(y_d)) - storage(y_h)) ≤ T(1e-3)
            end
        end
    end

    @testset "First-order methods on the solve core run on Metal under allowscalar(false)" begin
        T = Float32
        allowscalar(false)
        rng = Random.Xoshiro(701)
        N, n = 8, 3
        C_h = T.(randn(rng, N, n))
        Y_h = rand(rng, StiefelManifold{T}, N, n)
        v_h = T[1, -2, 3, -4]
        d_h = T[1, 2, 3, 4]

        C_d = MtlArray(copy(C_h))
        Y_d = StiefelManifold(MtlArray(copy(Y_h.A)))
        v_d = MtlArray(copy(v_h))
        d_d = MtlArray(copy(d_h))

        procrustes_f(Y, p) = sum(abs2, Y.A .- p) / 2
        procrustes_g!(g, Y, p) = (g .= Y.A .- p; nothing)
        vec_f(x, p) = sum(p .* x .^ 2) / 2 - sum(x)
        vec_g!(g, x, p) = (g .= p .* x .- 1; nothing)

        prob_st = OptimizationProblem(procrustes_f; gradient = procrustes_g!)
        prob_v = OptimizationProblem(vec_f; gradient = vec_g!)
        ls = GeometricOptimizers.GeometricSolvers.Static(T(1e-2))

        st_methods = (
            ("MomentumMethod Lift",
                MomentumMethod(; α = T(0.5), linesearch = ls, representation = Lift())),
            ("MomentumMethod Ambient",
                MomentumMethod(; α = T(0.5), linesearch = ls,
                    representation = Ambient(; transport = RotationTransport()))),
            ("MomentumMethod Ambient Geodesic",
                MomentumMethod(; α = T(0.5), linesearch = ls,
                    representation = Ambient(; retraction = Geodesic()))),
            ("Adam Lift", Adam(; linesearch = ls, representation = Lift())),
            ("ScalarMomentAdam default Ambient", ScalarMomentAdam(; linesearch = ls)),
            ("ScalarMomentAdam ambient_norm",
                ScalarMomentAdam(; ambient_norm = true, linesearch = ls)),
            ("ScalarMomentAdam Lift",
                ScalarMomentAdam(; linesearch = ls, representation = Lift())),
            ("AdamWithEuclideanDecay Lift",
                AdamWithEuclideanDecay(; λ = T(0.1), linesearch = ls, representation = Lift())),
            ("FactoredStiefelAdam ProjectionTransport",
                FactoredStiefelAdam(; transport = ProjectionTransport(), linesearch = ls)),
            ("FactoredStiefelAdam DifferentiatedCayleyTransport",
                FactoredStiefelAdam(;
                    transport = DifferentiatedCayleyTransport(), linesearch = ls)),
            ("FactoredStiefelAdam RotationTransport",
                FactoredStiefelAdam(; transport = RotationTransport(), linesearch = ls))
        )
        @testset "Stiefel: $name" for (name, method) in st_methods
            s_h = init(prob_st, Y_h, method, C_h;
                rng = Random.Xoshiro(17), max_iterations = 5)
            s_d = init(prob_st, Y_d, method, C_d;
                rng = Random.Xoshiro(17), max_iterations = 5)
            ms = s_d.state.method_state
            for fn in fieldnames(typeof(ms))
                val = getfield(ms, fn)
                if val isa AbstractArray
                    @test val isa MtlArray{T}
                elseif val isa GeometricOptimizers.LiftVector
                    @test val.v isa MtlArray{T}
                end
            end
            Y_sol_h, _ = solve!(s_h)
            Y_sol_d, st_d = solve!(s_d)
            @test Y_sol_d.A isa MtlMatrix{T}
            @test st_d isa GeometricOptimizers.OptimizationStatus{T}
            @test st_d.iterations == 5
            @test st_d.drift ≤ 100 * eps(T)
            @test norm(Array(Y_sol_d.A) - Y_sol_h.A) ≤ T(1e-4)
        end

        vec_methods = (
            ("MomentumMethod", MomentumMethod(; α = T(0.5), linesearch = ls)),
            ("Adam", Adam(; linesearch = ls)),
            ("Adam δ = 0", Adam(; δ = zero(T), linesearch = ls)),
            ("ScalarMomentAdam", ScalarMomentAdam(; linesearch = ls)),
            ("ScalarMomentAdam δ = 0 ambient_norm",
                ScalarMomentAdam(; δ = zero(T), ambient_norm = true, linesearch = ls)),
            ("AdamWithEuclideanDecay",
                AdamWithEuclideanDecay(; λ = T(0.1), linesearch = ls)),
            ("AdamWithEuclideanDecay δ = 0",
                AdamWithEuclideanDecay(; δ = zero(T), λ = T(0.1), linesearch = ls))
        )
        @testset "Vector: $name" for (name, method) in vec_methods
            s_h = init(prob_v, v_h, method, d_h; max_iterations = 5)
            s_d = init(prob_v, v_d, method, d_d; max_iterations = 5)
            ms = s_d.state.method_state
            for fn in fieldnames(typeof(ms))
                val = getfield(ms, fn)
                val isa AbstractArray && @test val isa MtlArray{T}
            end
            v_sol_h, _ = solve!(s_h)
            v_sol_d, st_d = solve!(s_d)
            @test v_sol_d isa MtlVector{T}
            @test st_d isa GeometricOptimizers.OptimizationStatus{T}
            @test st_d.iterations == 5
            @test norm(Array(v_sol_d) - v_sol_h) ≤ T(1e-4)
        end

        # Verify `hypot.` and `ifelse.` with inactive zero-gradient coordinate and `δ = 0` on Metal.
        prob_inact = OptimizationProblem(
            (x, p) -> sum(p .* x .^ 2) / 2;
            gradient = (g, x, p) -> (g .= p .* x; nothing))
        x_in_h, p_in_h = T[1, 2], T[1, 0]
        for method in (
            Adam(; δ = zero(T), linesearch = ls),
            AdamWithEuclideanDecay(; δ = zero(T), λ = T(0.1), linesearch = ls))
            sol_h, st_h = solve(prob_inact, x_in_h, method, p_in_h; max_iterations = 2)
            sol_d, st_d = solve(
                prob_inact, MtlArray(copy(x_in_h)), method, MtlArray(copy(p_in_h));
                max_iterations = 2)
            @test sol_d isa MtlVector{T}
            @test st_d.code === st_h.code
            @test all(isfinite, Array(sol_d))
            @test norm(Array(sol_d) - sol_h) ≤ T(1e-4)
        end

        # Verify `FactoredStiefelAdam` `RotationTransport` `update_method!!` performs no host
        # `Array` copy on `MtlArray`. Both `(128, 32)` and `(512, 64)` sit in Metal's MPS
        # matmul regime, so Metal dispatch overhead stays constant across sizes while an `O(M*k)`
        # host `Array` temporary grows by `4 * (512 * 64 - 128 * 32) = 114,688` bytes (`>> 4096`).
        @testset "FactoredStiefelAdam RotationTransport no host copy" begin
            m_rot = FactoredStiefelAdam(; transport = RotationTransport(), linesearch = ls)
            rng_m = Random.Xoshiro(702)
            function _prep_rot(M, k)
                Y_m = StiefelManifold(MtlArray(rand(rng_m, StiefelManifold{T}, M, k).A))
                C_m = MtlArray(T.(randn(rng_m, M, k)))
                s_m = init(prob_st, Y_m, m_rot, C_m)
                GeometricOptimizers.step!!(s_m)
                s_m
            end
            s_small = _prep_rot(128, 32)
            s_big = _prep_rot(512, 64)
            prev_g_small = copy(s_small.state.g)
            prev_g_big = copy(s_big.state.g)
            step_small = s_small.state.y_step
            step_big = s_big.state.y_step
            t_before = s_big.state.method_state.t
            alloc_small = min_allocated(GeometricOptimizers.update_method!!,
                s_small.state, s_small.method, T(1e-2), step_small,
                s_small.state.prev_pt, prev_g_small)
            alloc_big = min_allocated(GeometricOptimizers.update_method!!,
                s_big.state, s_big.method, T(1e-2), step_big,
                s_big.state.prev_pt, prev_g_big)
            @test s_big.state.method_state.t > t_before
            @test n_independent(alloc_small, alloc_big; tolerance = 4096)
            @test min_allocated(Array, s_big.state.method_state.K₁) ≥ 4 * 512 * 64
        end

        # Verify `!(pt.Y.A == ref.Y.A)` and `!(pt.A == ref.A)` frame invalidation on Metal under
        # `allowscalar(false)`.
        Y22_m = StiefelManifold(MtlArray(T[1 0; 0 1]))
        Y22_neg_m = MtlArray(T[-1 0; 0 -1])
        C22_m = MtlArray(T[0.5 -1.2; 0.8 0.3])
        s_l_m = init(prob_st, Y22_m,
            MomentumMethod(; α = T(0.8), linesearch = ls, representation = Lift()), C22_m;
            rng = Random.Xoshiro(703))
        GeometricOptimizers.step!!(s_l_m)
        @test !iszero(Array(s_l_m.state.method_state.p.v))
        copyto!(s_l_m.state.x.A, Y22_neg_m)
        GeometricOptimizers.evaluate!!(s_l_m)
        @test iszero(Array(s_l_m.state.method_state.p.v))

        s_a_m = init(prob_st, Y22_m,
            FactoredStiefelAdam(; transport = RotationTransport(), linesearch = ls), C22_m)
        GeometricOptimizers.step!!(s_a_m)
        @test s_a_m.state.method_state.t == 1
        copyto!(s_a_m.state.x.A, Y22_neg_m)
        GeometricOptimizers.evaluate!!(s_a_m)
        @test s_a_m.state.method_state.t == 0 &&
              iszero(Array(s_a_m.state.method_state.A₁)) &&
              iszero(Array(s_a_m.state.method_state.K₁))
    end

    # A biorthogonal point and a tree with one, as in the `JLArray` case of `first_order_backends.jl`. Each
    # of the 5 steps adds rounding of the order of `eps(T)`, and `256 * eps(T)` is above their sum.
    @testset "A biorthogonal point on the solve core runs on Metal, $(nameof(typeof(retraction))), $N × $n2" for retraction in (
            Cayley(), Geodesic()),
        (N, n2) in ((6, 4), (3, 4))

        T = Float32
        allowscalar(false)
        rng = Random.Xoshiro(702)
        Y = BiorthogonalManifold(T.(rand(rng, BiorthogonalManifold{Float64}, N, n2).A))
        W = T.(randn(rng, 2, 3))
        C = T.(randn(rng, N, n2))
        loss(Y::Manifold, C) = sum(abs2, Y.A .- C) / 2
        gradient!(g, Y::Manifold, C) = (g .= Y.A .- C; nothing)
        loss(x, C) = loss(x.Y, C) + sum(abs2, x.W) / 2
        gradient!(g, x, C) = (gradient!(g.Y, x.Y, C); g.W .= x.W; nothing)
        prob = OptimizationProblem(loss; gradient = gradient!)
        linesearch = GeometricOptimizers.GeometricSolvers.Static(T(1e-2))
        representation = Lift(; retraction)
        device(Y::BiorthogonalManifold) = BiorthogonalManifold(MtlArray(Y.A))
        device(x) = NetworkParameters((; Y = device(x.Y), W = MtlArray(x.W)))
        stored(Y::BiorthogonalManifold) = Array(Y.A)
        stored(x) = vcat(vec(Array(x.Y.A)), vec(Array(x.W)))
        # the quasi-Newton methods start near the target, where the pairs have positive curvature
        near = T.(Y.A .+ randn(rng, N, n2) ./ 10)
        fixed = GeometricOptimizers.GeometricSolvers.Static(T(0.25))
        for (method, target) in (
                (GradientMethod(; linesearch, representation), C),
            # the default search evaluates the slope at trials
                (GradientMethod(; representation), C),
                (MomentumMethod(; α = T(0.5), linesearch, representation), C),
                (Adam(; linesearch, representation), C),
                (ScalarMomentAdam(; linesearch, representation), C),
                (BFGS(; linesearch = fixed, representation), near),
                (DFP(; linesearch = fixed, representation), near),
                (LBFGS(; linesearch = fixed, representation), near),
                (LBFGS(; initial = :bfgs, linesearch = fixed, representation), near)),
            x in (Y, NetworkParameters((; Y, W)))

            host = init(prob, x, method, target; rng = Random.Xoshiro(75))
            dev = init(prob, device(x), method, MtlArray(target); rng = Random.Xoshiro(75))
            for _ in 1:5
                a = GeometricOptimizers.step!!(host)
                b = GeometricOptimizers.step!!(dev)
                @test a.code === b.code
                @test abs(a.gnorm - b.gnorm) ≤ 256 * eps(T) * max(1, a.gnorm)
            end
            x_d = dev.state.x
            @test (x_d isa BiorthogonalManifold ? x_d.A : x_d.Y.A) isa MtlMatrix{T}
            reference = stored(host.state.x)
            @test norm(stored(x_d) - reference) ≤ 256 * eps(T) * norm(reference)
            @test norm(reference - stored(x)) > 1e-3
        end
    end

    # A symplectic point and a tree with one in `Ambient`, as with `JLArray` in
    # `integration/symplectic_ambient_backends.jl`. Its Cholesky factor and its eigenvalues are
    # computed on the host.
    @testset "A symplectic point in `Ambient` runs on Metal, $(nameof(typeof(retraction))), $N × $n" for retraction in (
            Cayley(), Geodesic()),
        (N, n) in ((8, 2), (4, 4))

        T = Float32
        allowscalar(false)
        rng = Random.Xoshiro(703)
        U = SymplecticStiefelManifold(T.(rand(rng, SymplecticStiefelManifold{Float64}, N, n).A))
        W = T.(randn(rng, 2, 3))
        # a target near the point, so that the metric stays well conditioned
        C = U.A .+ T(0.1) .* T.(randn(rng, N, n))
        loss(Y::Manifold, C) = sum(abs2, Y.A .- C) / 2
        gradient!(g, Y::Manifold, C) = (g .= Y.A .- C; nothing)
        loss(x, C) = loss(x.Y, C) + sum(abs2, x.W) / 2
        gradient!(g, x, C) = (gradient!(g.Y, x.Y, C); g.W .= x.W; nothing)
        prob = OptimizationProblem(loss; gradient = gradient!)
        linesearch = GeometricOptimizers.GeometricSolvers.Static(T(1e-2))
        device(Y::Manifold) = SymplecticStiefelManifold(MtlArray(Y.A))
        device(x) = NetworkParameters((; Y = device(x.Y), W = MtlArray(x.W)))
        point(x) = x isa Manifold ? x : x.Y
        transports = (RotationTransport(), ProjectionTransport())
        retraction isa Cayley &&
            (transports = (transports..., DifferentiatedCayleyTransport()))
        # the canonical-like metric reads no transport, so one covers it
        representations = (
            (Ambient(; retraction, transport) for transport in transports)...,
            Ambient(; retraction, metric = CanonicalLikeMetric(; ρ = 5)))
        for representation in representations, x in (U, NetworkParameters((; Y = U, W)))

            # the first method has the default search, which evaluates the slope at trials
            for method in (GradientMethod(; representation),
                GradientMethod(; linesearch, representation),
                MomentumMethod(; α = T(0.5), linesearch, representation),
                ScalarMomentAdam(; linesearch, representation))
                host = init(prob, x, method, C)
                dev = init(prob, device(x), method, MtlArray(C))
                for _ in 1:5
                    a = GeometricOptimizers.step!!(host)
                    b = GeometricOptimizers.step!!(dev)
                    @test a.code === b.code
                    @test abs(a.gnorm - b.gnorm) ≤ 1024 * eps(T) * max(1, a.gnorm)
                end
                reference = point(host.state.x).A
                @test point(dev.state.x).A isa MtlMatrix{T}
                @test norm(Array(point(dev.state.x).A) - reference) ≤
                      1024 * eps(T) * norm(reference)
                @test norm(reference - U.A) > 1e-4
            end
        end
    end

    # The projection of a symplectic iterate from a drift of about 0.28.
    @testset "A symplectic point is projected on Metal, $N × $n" for (N, n) in (
        (8, 2), (4, 4))
        T = Float32
        allowscalar(false)
        rng = Random.Xoshiro(704)
        A = T(1.1) .*
            T.(rand(rng, SymplecticStiefelManifold{Float64}, N, n).A) .*
            T(n == 2 ? 1 : 0.97)
        C = T.(randn(rng, N, n))
        prob = OptimizationProblem((Y, C) -> sum(abs2, Y.A .- C) / 2;
            gradient = (g, Y, C) -> (g .= Y.A .- C; nothing))
        linesearch = GeometricOptimizers.GeometricSolvers.Static(T(1e-3))
        method = MomentumMethod(;
            α = T(0.5), linesearch, representation = Ambient())
        host = init(
            prob, SymplecticStiefelManifold(A), method, C; reorthonormalize_every = 2)
        dev = init(prob, SymplecticStiefelManifold(MtlArray(A)), method, MtlArray(C);
            reorthonormalize_every = 2)
        for k in 1:4
            a, b = GeometricOptimizers.step!!(host), GeometricOptimizers.step!!(dev)
            @test a.code === b.code
            # the round-off of the drift has the scale of the squared norm of the point
            scale = 64 * eps(T) * max(1, norm(host.state.x.A)^2)
            k == 1 ? (@test b.drift > 0.1) : (@test b.drift ≤ scale)
        end
        @test dev.state.x.A isa MtlMatrix{T}
        @test norm(Array(dev.state.x.A) - host.state.x.A) ≤
              1024 * eps(T) * norm(host.state.x.A)^2
    end

    # The training loop on a tree with every leaf kind and one method per leaf, and its saved state.
    # Each step adds rounding of the same order on both sides, and 20 of them stay below `1e-4`.
    @testset "a mixed composite tree trains on Metal and matches the host" begin
        include(joinpath(@__DIR__, "..", "helpers", "training_fixtures.jl"))
        T = Float32
        allowscalar(false)
        build(place; seed = 11) = TrainingOptimizer(MIXED, mixed_tree(T; seed, place),
            CompositeMethod(FactoredStiefelAdam(), Adam()), mixed_batch(T, 1; place);
            step_size = LinearDecay(; η = 1e-2, n = 30, warmup = 3), rng = Random.Xoshiro(3))
        on_metal(opt) = all(mixed_leaves(opt.solver.state.x)) do leaf
            coordinates(leaf) isa MtlArray{T}
        end
        function compare(device, host)
            d, h = host_leaves(device.solver.state.x), host_leaves(host.solver.state.x)
            for k in keys(h)
                @test norm(d[k] - h[k]) ≤ T(1e-4) * max(1, norm(h[k]))
            end
        end
        host, device = build(identity), build(MtlArray)
        start = host_leaves(host.solver.state.x)
        for k in 1:20
            s_h = GeometricOptimizers.step!!(host, mixed_batch(T, k))
            s_d = GeometricOptimizers.step!!(device, mixed_batch(T, k; place = MtlArray))
            @test s_d.code === s_h.code === GeometricOptimizers.MAXITERS
            @test s_d.f ≈ s_h.f rtol = 1e-4
        end
        compare(device, host)
        @test on_metal(device)
        @test all(k -> norm(host_leaves(device.solver.state.x)[k] - start[k]) > 1e-2, keys(start))

        saved = GeometricOptimizers.export_state(device)
        arrays(s::NamedTuple) = mapreduce(arrays, vcat, values(s); init = Any[])
        arrays(s::AbstractArray) = Any[s]
        arrays(_) = Any[]
        @test length(arrays(saved)) ≥ 15 && all(a -> a isa Array{T}, arrays(saved))
        restored = GeometricOptimizers.import_state!!(build(MtlArray; seed = 12), saved)
        batch = mixed_batch(T, 21; place = MtlArray)
        GeometricOptimizers.step!!(device, batch)
        GeometricOptimizers.step!!(restored, batch)
        GeometricOptimizers.step!!(host, mixed_batch(T, 21))
        @test on_metal(restored)
        compare(device, host)
        compare(restored, host)
    end

    # The two sides can count different trials where a trial passes the test within its rounding error,
    # so the steps are compared and not the counts. A search takes its step from a difference of losses,
    # which magnifies their rounding. Over 10 steps from six starts, the largest relative difference of a
    # loss, a step or a leaf is `1.2e-6` with `StochasticArmijo` and `2e-7` with `StochasticPolyak`. The
    # bound `1e-5` leaves a margin for another device.
    isdefined(@__MODULE__, :MIXED) ||
        include(joinpath(@__DIR__, "..", "helpers", "training_fixtures.jl"))
    @testset "a mixed composite tree trains on Metal with $(nameof(typeof(rule))) and matches the host" for rule in (
        StochasticPolyak(; α_max = 1e-1), StochasticArmijo(; α_max = 1))
        T = Float32
        allowscalar(false)
        build(place) = TrainingOptimizer(MIXED, mixed_tree(T; place),
            CompositeMethod(FactoredStiefelAdam(), Adam()), mixed_batch(T, 1; place);
            step_size = rule, rng = Random.Xoshiro(3))
        host, device = build(identity), build(MtlArray)
        start = host_leaves(host.solver.state.x)
        for k in 1:10
            s_h = GeometricOptimizers.step!!(host, mixed_batch(T, k))
            s_d = GeometricOptimizers.step!!(device, mixed_batch(T, k; place = MtlArray))
            @test s_d.code === s_h.code === GeometricOptimizers.MAXITERS
            @test s_d.f ≈ s_h.f rtol = 1e-5
            @test s_d.stepnorm ≈ s_h.stepnorm rtol = 1e-5
        end
        d, h = host_leaves(device.solver.state.x), host_leaves(host.solver.state.x)
        for k in keys(h)
            @test norm(d[k] - h[k]) ≤ T(1e-5) * max(1, norm(h[k]))
            @test norm(d[k] - start[k]) > 1e-2
        end
        @test all(x -> coordinates(x) isa MtlArray{T}, mixed_leaves(device.solver.state.x))
    end
else
    @test_skip Metal.functional()
end
