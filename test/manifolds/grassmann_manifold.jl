# Every bound below is a small multiple of `eps(T)`, and holds in `Float32` and `Float64` alike:
# over 200 seeds of this sweep the residuals of `check`, of the gradient and of the tangent space
# stay under `6eps(T)` in both precisions. The coordinate chart inverts the leading `n × n` block of
# the point, so its residual is that block's condition number times `eps(T)` (measured at most
# `0.25eps(T)` times it in both precisions), and its bound is written in that condition number.

using Test
using LinearAlgebra
using GeometricOptimizers
using GeometricOptimizers: Ω, metric, check, rgrad!
using GeometricOptimizers: global_section, global_rep
using GPUArraysCore: GPUArraysCore, allowscalar
using JLArrays: JLArray
import Random

include("../helpers/eltypes.jl")
include("../helpers/allocations.jl")

# `GlobalSection` draws its completion from the global generator
Random.seed!(1234)

function check_gradient(rng, T, N::Integer, n::Integer)
    Y = rand(rng, GrassmannManifold{T}, N, n)

    #element of the tangent space
    Δ = rgrad(Y, randn(rng, T, N, n))
    A = randn(rng, T, N, n)
    V = rgrad(Y, A)
    norm(tr(Δ'*A) - metric(Y, Δ, V))/N/n
end

function tangent_space_rep(rng, T, N::Integer, n::Integer)
    Y = rand(rng, GrassmannManifold{T}, N, n)
    Δ = rgrad(Y, randn(rng, T, N, n))
    Y.A' * Δ
end

function gloabl_tangent_space_representation(rng, T, N::Integer, n::Integer)
    Y = rand(rng, GrassmannManifold{T}, N, n)
    Δ = rgrad(Y, randn(rng, T, N, n))
    λY = GlobalSection(Y)
    global_rep(λY, Δ)
end

# The chart and the condition number of the block it inverts.
function coordinate_chart_rep(rng, T, N::Integer, n::Integer)
    Y = rand(rng, GrassmannManifold{T}, N, n)
    Y₁ = Y.A[1:n, 1:n]
    Y = GrassmannManifold(Y.A * inv(Y₁))
    Y, cond(Y₁)
end

function metric_test(rng, T, N, n)
    Y = rand(rng, GrassmannManifold{T}, N, n)
    Δ₁ = rgrad(Y, rand(rng, T, N, n))
    Δ₂ = rgrad(Y, rand(rng, T, N, n))
    @test T(0.5) * tr(Ω(Y, Δ₁)' * Ω(Y, Δ₂)) ≈ metric(Y, Δ₁, Δ₂)
    @test eltype(metric(Y, Δ₁, Δ₂)) == T
end

function run_tests(rng, T, N, n)
    # round-off of a CholeskyQR2 and of `O(Nn)` products on `N ≤ 10`: measured under `6eps(T)`
    tol = 16eps(T)
    # `check` used to be defined for `StiefelManifold` only, so the one function that measures
    # distance from the manifold was a `MethodError` here — see bugs.md A3. The representative of a
    # `GrassmannManifold` point satisfies `YᵗY = I` just as the Stiefel one does.
    Y = rand(rng, GrassmannManifold{T}, N, n)
    @test eltype(Y) == T
    @test check(Y) < tol
    @test check_gradient(rng, T, N, n) < tol
    @test norm(tangent_space_rep(rng, T, N, n)[1:n, 1:n])/N/n < tol
    B = gloabl_tangent_space_representation(rng, T, N, n)
    @test typeof(B) <: GrassmannLieAlgHorMatrix
    @test eltype(B) == T
    # the inversion amplifies round-off by the condition number of the inverted block, measured at
    # most `0.25eps(T)` times it
    C, κ = coordinate_chart_rep(rng, T, N, n)
    @test eltype(C) == T
    @test norm(C[1:n, 1:n]-I(n)) / N / n < 2eps(T) * κ
    metric_test(rng, T, N, n)
end

@testset "Grassmann manifold, $T" for T in REAL_ELTYPES
    rng = Random.Xoshiro(1234)
    for N in 1:10
        for n in 1:(N - 1)
            run_tests(rng, T, N, n)
        end
    end
end

# The reference is the out-of-place `rgrad`; the two group the same products, so they agree to
# round-off. A sign or a transpose slip in `rgrad!` is an `O(1)` difference.
@testset "rgrad! writes rgrad into its buffers, $T" for T in REAL_ELTYPES
    rng = Random.Xoshiro(17)
    Y = rand(rng, GrassmannManifold{T}, 12, 4)
    ∇L = randn(rng, T, 12, 4)
    Δ, S = zeros(T, 12, 4), zeros(T, 4, 4)
    @test rgrad!(Δ, S, Y, ∇L) === Δ
    @test isapprox(Δ, rgrad(Y, ∇L); rtol = 8eps(T))
    @test min_allocated(rgrad!, Δ, S, Y, ∇L) == 0
    @test min_allocated(rgrad, Y, ∇L) > 0
end

# All four manifold wrappers are immutable structs holding `A::AT`: field rebinding is refused,
# while in-place updates of `Y.A` through `copyto!`, explicit `{T, AT}` constructors, `copy`, and
# `deepcopy` keep working on host and on `JLArray` under `allowscalar(false)`.
@testset "all four manifold types are immutable structs, $T" for T in REAL_ELTYPES
    rng = Random.Xoshiro(31)
    points = (
        rand(rng, StiefelManifold{T}, 6, 3),
        rand(rng, GrassmannManifold{T}, 6, 3),
        rand(rng, SymplecticStiefelManifold{T}, 6, 4),
        rand(rng, BiorthogonalManifold{T}, 6, 4)
    )
    for Y in points
        MT = typeof(Y)
        @test !ismutabletype(MT)
        @test !ismutable(Y)
        err = try
            setproperty!(Y, :A, copy(Y.A))
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("immutable struct", sprint(showerror, err))

        Y_ctor = MT(Y.A)
        @test Y_ctor == Y
        @test eltype(Y_ctor) === T

        Yc = copy(Y)
        @test Yc == Y
        @test Yc.A !== Y.A
        @test eltype(Yc) === T

        Yd = deepcopy(Y)
        @test Yd == Y
        @test Yd.A !== Y.A
        @test eltype(Yd) === T

        Z = MT(zeros(T, size(Y)...))
        Z_ref = Z.A
        @test copyto!(Z, Y) === Z
        @test Z.A === Z_ref
        @test Z.A == Y.A
    end

    prev_tls = get(task_local_storage(), :ScalarIndexing, nothing)
    prev_req = GPUArraysCore.requested_scalar_indexing[]
    allowscalar(false)
    try
        for Y in (points[1], points[2], points[4])
            wrapper = GeometricOptimizers.manifold_constructor(Y)
            Yj = wrapper(JLArray(Y.A))
            MTj = typeof(Yj)
            @test !ismutabletype(MTj)
            is_mut_j = ismutable(Yj)
            @test !is_mut_j
            @test copy(Yj).A !== Yj.A
            @test Array(copy(Yj).A) == Array(Yj.A)
            @test deepcopy(Yj).A !== Yj.A
            @test Array(deepcopy(Yj).A) == Array(Yj.A)
            Zj = MTj(JLArray(zeros(T, size(Y)...)))
            Zj_ref = Zj.A
            @test copyto!(Zj, Yj) === Zj
            @test Zj.A === Zj_ref
            @test Array(Zj.A) == Array(Yj.A)
        end
    finally
        if prev_tls === nothing
            delete!(task_local_storage(), :ScalarIndexing)
        else
            task_local_storage(:ScalarIndexing, prev_tls)
        end
        GPUArraysCore.requested_scalar_indexing[] = prev_req
    end
end

@testset "immutable manifold constructors preserve integer and non-real guards" begin
    A_int = [1 0; 0 1; 0 0; 0 0]
    for wrapper in (StiefelManifold, GrassmannManifold)
        Yi = wrapper(A_int)
        @test !ismutabletype(typeof(Yi))
        @test eltype(Yi) === Int
    end
    @test_throws r"^ArgumentError: a BiorthogonalManifold has a real element type" BiorthogonalManifold(zeros(
        ComplexF64, 4, 2))
    @test_throws r"^ArgumentError: a BiorthogonalManifold has a real element type" BiorthogonalManifold{
        ComplexF64, Matrix{ComplexF64}}(zeros(ComplexF64, 4, 2))
end
