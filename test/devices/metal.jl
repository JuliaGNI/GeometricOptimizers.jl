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
using GPUArraysCore: allowscalar
using LinearAlgebra: I, norm
using Metal
using Random
using Test

if Metal.functional()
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
else
    @test_skip Metal.functional()
end
