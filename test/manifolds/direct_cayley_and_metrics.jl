# The Stiefel metric traits, the direct Cayley retraction on Stiefel and Grassmann manifolds, and
# the three direct vector transports.
#
# Every expected value is a dense expression: the closed form of `rgrad`, the `M × M` Cayley
# transform `(𝕀 - W/2)⁻¹(𝕀 + W/2)Y`, its orthogonal action `(𝕀 - W/2)⁻¹(𝕀 + W/2)Ξ`, its
# differential, or a central finite difference of `cayley_direct`. Only the finite difference goes
# through the rank-`2k` factorization, and it checks the transport against the retraction, whose own
# values the dense transform checks.

using GeometricOptimizers
using LinearAlgebra: LinearAlgebra, I, norm, tr
using Test
import Random

include("../helpers/eltypes.jl")
include("../helpers/allocations.jl")

# The tangent projection at `Y`, `Ξ - Y(YᵀΞ + ΞᵀY)/2`, in dense form.
proj(Y, Ξ) = Ξ - Y * (Y' * Ξ + Ξ' * Y) / 2

# The generator of the Cayley transform at `Y` along `Δ`, as an `M × M` matrix.
generator(Y, Δ) = Δ * Y' - Y * Δ' + Y * Δ' * Y * Y'

dense_cayley(Y, Δ) = (I - generator(Y, Δ) / 2) \ ((I + generator(Y, Δ) / 2) * Y)

function dense_transport(Y, Δ, Ξ)
    L = I - generator(Y, Δ) / 2
    L \ (generator(Y, proj(Y, Ξ)) * (L \ Y))
end

# Dense Grassmann helpers: horizontal projection `Ξ - Y(YᵀΞ)`, generator `W = KYᵀ - YKᵀ`, Cayley
# retraction, orthogonal Cayley action `Cay(W)Ξ`, and horizontally projected differential.
grassmann_proj(Y, Ξ) = Ξ - Y * (Y' * Ξ)

function grassmann_generator(Y, Δ)
    K = grassmann_proj(Y, Δ)
    K * Y' - Y * K'
end

function dense_grassmann_cayley(Y, Δ)
    W = grassmann_generator(Y, Δ)
    (I - W / 2) \ ((I + W / 2) * Y)
end

dense_rotation(W, Ξ) = (I - W / 2) \ ((I + W / 2) * Ξ)

function dense_grassmann_transport(Y, Δ, Ξ)
    W = grassmann_generator(Y, Δ)
    L = I - W / 2
    Y_step = L \ ((I + W / 2) * Y)
    unproj = L \ (grassmann_generator(Y, Ξ) * (L \ Y))
    grassmann_proj(Y_step, unproj), unproj
end

# A point of `St(k, M)` and a tangent vector at it of Frobenius norm `scale`.
function point_and_tangent(rng, ::Type{T}, M, k; scale = 1 / 2) where {T}
    Y = rand(rng, StiefelManifold{T}, M, k)
    Δ = proj(Y.A, randn(rng, T, M, k))
    Y, T(scale) * Δ / norm(Δ)
end

# A point of `Gr(k, M)` and a horizontal tangent vector at it of Frobenius norm `scale` (zero when
# `M == k`, where `T_Y Gr(k, k) = {0}`).
function grassmann_point_and_tangent(rng, ::Type{T}, M, k; scale = 1 / 2) where {T}
    Y = rand(rng, GrassmannManifold{T}, M, k)
    if M == k
        return Y, zeros(T, M, k)
    end
    Δ = grassmann_proj(Y.A, T.(randn(rng, M, k)))
    Y, T(scale) * Δ / norm(Δ)
end

tangent_defect(Y, Δ) = norm(Y' * Δ + Δ' * Y)
horizontal_defect(Y, Δ) = norm(Y' * Δ)

# The whole messages of the two size guards. A size error raised later, by `mul!` or a
# broadcast, is also a `DimensionMismatch`, and Base's matrix-product message holds the words
# "a matrix of size" too, so a test of a guard matches its whole message.
const POINT_GUARD = r"^a matrix of size \(\d+, \d+\) at a point of size \(\d+, \d+\)$"
const WORKSPACE_GUARD = r"^a workspace for points of size \(\d+, \d+\) at a point of size \(\d+, \d+\)$"

# `f()` raises a `DimensionMismatch` whose whole message matches `pattern`.
function refuses(f, pattern)
    err = try
        f()
        nothing
    catch e
        e
    end
    err isa DimensionMismatch && occursin(pattern, err.msg)
end

@testset "the guard patterns match only their own guard, $T" for T in REAL_ELTYPES
    rng = Random.Xoshiro(7)
    Y = rand(rng, StiefelManifold{T}, 20, 4)
    Δ = zero(Y.A)
    Z = StiefelManifold(zero(Y.A))
    ws = DirectCayleyWorkspace(rand(rng, StiefelManifold{T}, 19, 4))
    point = () -> cayley_direct(Y, randn(rng, T, 20, 3))
    workspace = () -> cayley_direct!(Z, Y, Δ, ws)
    @test refuses(point, POINT_GUARD)
    @test !refuses(point, WORKSPACE_GUARD)
    @test refuses(workspace, WORKSPACE_GUARD)
    @test !refuses(workspace, POINT_GUARD)
    # the size errors of a matrix product and of a broadcast
    for f in (() -> randn(rng, T, 20, 4) * randn(rng, T, 5, 4),
        () -> randn(rng, T, 20, 4) .+ randn(rng, T, 20, 3))
        @test_throws DimensionMismatch f()
        @test !refuses(f, POINT_GUARD)
        @test !refuses(f, WORKSPACE_GUARD)
    end
end

@testset "Stiefel metric traits" begin
    @test CanonicalMetric() isa StiefelMetric
    @test EuclideanMetric() isa StiefelMetric

    @testset "$T" for T in REAL_ELTYPES
        rng = Random.Xoshiro(1)
        M, k = 16, 4
        Y = rand(rng, StiefelManifold{T}, M, k)
        for trial in 1:20
            G = randn(rng, T, M, k)
            canonical = rgrad(Y, G, CanonicalMetric())
            euclidean = rgrad(Y, G, EuclideanMetric())
            @test eltype(canonical) === T
            @test eltype(euclidean) === T
            # the two-argument form is the canonical metric, bit for bit
            @test canonical == rgrad(Y, G)
            @test norm(canonical - (G - Y.A * G' * Y.A)) ≤ 10eps(T) * norm(G)
            @test norm(euclidean - (G - Y.A * (Y.A' * G + G' * Y.A) / 2)) ≤
                  10eps(T) * norm(G)
            @test tangent_defect(Y.A, canonical) ≤ 10eps(T) * norm(G)
            @test tangent_defect(Y.A, euclidean) ≤ 10eps(T) * norm(G)

            # the Riesz identity: the gradient of each metric represents `Δ ↦ tr(GᵀΔ)`
            Δ = proj(Y.A, randn(rng, T, M, k))
            for m in (CanonicalMetric(), EuclideanMetric())
                value = metric(Y, rgrad(Y, G, m), Δ, m)
                @test value isa T
                @test abs(value - tr(G' * Δ)) ≤ 20eps(T) * norm(G) * norm(Δ)
            end
            Δ₂ = proj(Y.A, randn(rng, T, M, k))
            @test metric(Y, Δ, Δ₂, CanonicalMetric()) == metric(Y, Δ, Δ₂)
            @test abs(metric(Y, Δ, Δ₂, EuclideanMetric()) - tr(Δ' * Δ₂)) ≤
                  10eps(T) * norm(Δ) * norm(Δ₂)
        end

        # the two metrics differ on a tangent vector with a component in the span of `Y`
        Δ = proj(Y.A, randn(rng, T, M, k))
        @test !isapprox(metric(Y, Δ, Δ, CanonicalMetric()), metric(Y, Δ, Δ, EuclideanMetric()))

        wrong = randn(rng, T, M, k + 1)
        for m in (CanonicalMetric(), EuclideanMetric())
            @test refuses(() -> rgrad(Y, wrong, m), POINT_GUARD)
            @test refuses(() -> rgrad(Y, randn(rng, T, M + 1, k), m), POINT_GUARD)
            @test refuses(() -> metric(Y, wrong, Δ, m), POINT_GUARD)
            @test refuses(() -> metric(Y, Δ, wrong, m), POINT_GUARD)
            # two arguments of one wrong size have a well-defined dot product
            @test refuses(() -> metric(Y, wrong, wrong, m), POINT_GUARD)
        end
    end
end

@testset "direct Cayley retraction, $T" for T in REAL_ELTYPES
    rng = Random.Xoshiro(2)
    # `k = 1` has `A = 0`, and `k = M` has `K = 0`
    for (M, k) in ((20, 4), (20, 1), (5, 5)), trial in 1:10

        Y, Δ = point_and_tangent(rng, T, M, k)
        Y_new = cayley_direct(Y, Δ)
        @test Y_new isa StiefelManifold{T}
        @test eltype(Y_new.A) === T
        reference = dense_cayley(Float64.(Y.A), Float64.(Δ))
        @test norm(Y_new.A - reference) ≤ 50eps(T)
        @test norm(Y_new.A' * Y_new.A - I) ≤ 20eps(T)

        # the in-place form returns its first argument and agrees with the out-of-place one
        ws = DirectCayleyWorkspace(Y)
        Z = StiefelManifold(zero(Y.A))
        @test cayley_direct!(Z, Y, Δ, ws) === Z
        @test Z.A == Y_new.A

        # writing into the point itself gives the same bits as writing into another one
        Y_alias = StiefelManifold(copy(Y.A))
        cayley_direct!(Y_alias, Y_alias, Δ, ws)
        @test Y_alias.A == Y_new.A

        # a zero step returns the point
        cayley_direct!(Z, Y, zero(Y.A), ws)
        @test norm(Z.A - Y.A) ≤ 10eps(T)
        @test Z.A == Y.A
    end

    Y, Δ = point_and_tangent(rng, T, 20, 4)
    ws = DirectCayleyWorkspace(Y)
    Z = StiefelManifold(zero(Y.A))
    @test refuses(() -> cayley_direct(Y, randn(rng, T, 20, 3)), POINT_GUARD)
    @test refuses(() -> cayley_direct(Y, randn(rng, T, 19, 4)), POINT_GUARD)
    @test refuses(() -> cayley_direct!(Z, Y, randn(rng, T, 20, 3), ws), POINT_GUARD)
    @test refuses(() -> cayley_direct!(StiefelManifold(zeros(T, 20, 3)), Y, Δ, ws),
        POINT_GUARD)
    for M_ws in (21, 19)
        @test refuses(
            () -> cayley_direct!(
                Z, Y, Δ, DirectCayleyWorkspace(rand(rng, StiefelManifold{T}, M_ws, 4))),
            WORKSPACE_GUARD)
    end
    # a refused call leaves the output alone
    @test Z.A == zero(Y.A)
end

@testset "direct Cayley retraction: first-order slope" begin
    rng = Random.Xoshiro(3)
    τ = 1.0e-4
    for (M, k) in ((20, 4), (20, 1), (5, 5)), trial in 1:10

        Y, Δ = point_and_tangent(rng, Float64, M, k)
        slope = (cayley_direct(Y, τ * Δ).A - Y.A) / τ
        @test norm(slope - Δ) ≤ 2τ * norm(Δ)^2
    end
end

@testset "vector transports, $T" for T in REAL_ELTYPES
    rng = Random.Xoshiro(4)
    @test ProjectionTransport() isa AbstractVectorTransport
    @test DifferentiatedCayleyTransport() isa AbstractVectorTransport
    for (M, k) in ((20, 4), (20, 1), (5, 5)), trial in 1:10

        Y, Δ = point_and_tangent(rng, T, M, k)
        Y_new = cayley_direct(Y, Δ)
        ws = DirectCayleyWorkspace(Y)
        # a tangent vector at `Y`, and a vector off the tangent space with the same projection
        Ξ_t = proj(Y.A, randn(rng, T, M, k))
        S = randn(rng, T, k, k)
        Ξ = Ξ_t + Y.A * (S + S')

        projected = transport(Y_new, Y, Δ, Ξ, ProjectionTransport())
        @test eltype(projected) === T
        @test norm(projected - proj(Y_new.A, Ξ)) ≤ 10eps(T) * norm(Ξ)
        @test tangent_defect(Y_new.A, projected) ≤ 50eps(T) * norm(Ξ)

        differentiated = transport(Y_new, Y, Δ, Ξ, DifferentiatedCayleyTransport())
        @test eltype(differentiated) === T
        reference = dense_transport(Float64.(Y.A), Float64.(Δ), Float64.(Ξ))
        @test norm(differentiated - reference) ≤ 50eps(T) * norm(Ξ)
        @test tangent_defect(Y_new.A, differentiated) ≤ 50eps(T) * norm(Ξ)
        # the part of `Ξ` off the tangent space at `Y` is dropped
        @test norm(differentiated -
                   transport(Y_new, Y, Δ, Ξ_t, DifferentiatedCayleyTransport())) ≤
              50eps(T) * norm(Ξ)
        # it reads only the size of `Y_new`: another point gives the same result
        @test transport(Y, Y, Δ, Ξ, DifferentiatedCayleyTransport()) == differentiated

        # the in-place forms agree with the out-of-place ones, also when `Ξ_out === Ξ`
        for (tr, expected) in ((ProjectionTransport(), projected),
            (DifferentiatedCayleyTransport(), differentiated))
            out = zero(Ξ)
            @test transport!(out, Y_new, Y, Δ, Ξ, tr, ws) === out
            @test out == expected
            Ξ_alias = copy(Ξ)
            transport!(Ξ_alias, Y_new, Y, Δ, Ξ_alias, tr, ws)
            @test Ξ_alias == expected
        end

        # at a zero step both transports are the tangent projection at `Y`
        Δ₀ = zero(Y.A)
        for tr in (ProjectionTransport(), DifferentiatedCayleyTransport())
            @test norm(transport(Y, Y, Δ₀, Ξ, tr) - Ξ_t) ≤ 10eps(T) * norm(Ξ)
        end

        wrong = randn(rng, T, M, k + 1)
        for tr in (ProjectionTransport(), DifferentiatedCayleyTransport())
            @test refuses(() -> transport(Y_new, Y, Δ, wrong, tr), POINT_GUARD)
            @test refuses(() -> transport(Y_new, Y, wrong, Ξ, tr), POINT_GUARD)
            @test refuses(
                () -> transport(StiefelManifold(zeros(T, M + 1, k)), Y, Δ, Ξ, tr),
                POINT_GUARD)
            @test refuses(() -> transport!(copy(wrong), Y_new, Y, Δ, Ξ, tr, ws),
                POINT_GUARD)
            @test refuses(
                () -> transport!(zero(Ξ), Y_new, Y, Δ, Ξ, tr,
                    DirectCayleyWorkspace(rand(rng, StiefelManifold{T}, M + 1, k))),
                WORKSPACE_GUARD)
            # a refused call leaves the output alone
            out = copy(wrong)
            @test refuses(() -> transport!(out, Y_new, Y, Δ, Ξ, tr, ws), POINT_GUARD)
            @test out == wrong
        end
        # the guard refuses a `Y_new` with one column, which the differentiated transport would
        # otherwise accept, because it reads no entry of `Y_new`
        if k > 1
            @test refuses(
                () -> transport(StiefelManifold(randn(rng, T, M, 1)), Y, Δ, Ξ,
                    DifferentiatedCayleyTransport()),
                POINT_GUARD)
        end
    end
end

@testset "differentiated Cayley transport is the derivative of the retraction" begin
    rng = Random.Xoshiro(5)
    s = 1.0e-6
    for (M, k) in ((20, 4), (20, 1), (5, 5)), trial in 1:10

        Y, Δ = point_and_tangent(rng, Float64, M, k)
        Y_new = cayley_direct(Y, Δ)
        Ξ_t = proj(Y.A, randn(rng, M, k))
        S = randn(rng, k, k)
        for Ξ in (Ξ_t, Ξ_t + Y.A * (S + S'))
            difference = (cayley_direct(Y, Δ + s * Ξ).A - cayley_direct(Y, Δ - s * Ξ).A) /
                         2s
            @test norm(transport(Y_new, Y, Δ, Ξ, DifferentiatedCayleyTransport()) -
                       difference) ≤
                  1.0e-8
        end
    end
end

@testset "RotationTransport, $T" for T in REAL_ELTYPES
    rng = Random.Xoshiro(11)
    @test RotationTransport() isa AbstractVectorTransport
    @test isbits(RotationTransport())

    scales = T === Float32 ?
             T[1.0e-4, 1.0e-2, 0.3, 1.0, 1.7, 1.0e1, 1.0e2] :
             T[1.0e-8, 1.0e-4, 0.3, 1.0, 1.7, 1.0e2, 1.0e4]
    ordinary = T[0.3, 1.7]

    for MT in (StiefelManifold, GrassmannManifold), (M, k) in ((20, 4), (20, 1), (5, 5))

        Y = rand(rng, MT{T}, M, k)
        ws = DirectCayleyWorkspace(Y)
        is_grassmann = MT === GrassmannManifold

        Δ_unit = if is_grassmann
            M == k ? zeros(T, M, k) :
            (d = grassmann_proj(Y.A, T.(randn(rng, M, k))); d / norm(d))
        else
            d = proj(Y.A, T.(randn(rng, M, k)))
            d / norm(d)
        end

        Ξ_t1 = if is_grassmann
            M == k ? zeros(T, M, k) : grassmann_proj(Y.A, T.(randn(rng, M, k)))
        else
            proj(Y.A, T.(randn(rng, M, k)))
        end
        Ξ_t2 = if is_grassmann
            M == k ? zeros(T, M, k) : grassmann_proj(Y.A, T.(randn(rng, M, k)))
        else
            proj(Y.A, T.(randn(rng, M, k)))
        end
        Ξ_off = Ξ_t1 + Y.A * T.(randn(rng, k, k))

        # Accuracy across the full step-scale sweep, for tangent and off-tangent `Ξ`
        for s in scales
            Δ = s * Δ_unit
            Y_new = cayley_direct(Y, Δ)
            Y₆₄, Δ₆₄ = Float64.(Y.A), Float64.(Δ)
            W₆₄ = is_grassmann ? grassmann_generator(Y₆₄, Δ₆₄) : generator(Y₆₄, Δ₆₄)
            for Ξ in (Ξ_t1, Ξ_off)
                out = @inferred transport(Y_new, Y, Δ, Ξ, RotationTransport())
                @test eltype(out) === T
                @test all(isfinite, out)
                ref = dense_rotation(W₆₄, Float64.(Ξ))
                bound = s in ordinary ? 50eps(T) * norm(Ξ) :
                        100eps(T) * max(one(T), norm(Δ)) * norm(Ξ)
                @test norm(out - ref) ≤ bound
            end
        end

        # Ordinary-scale properties: lift match, tangency, metric isometry, aliasing, Y_new size only
        for s in ordinary
            Δ = s * Δ_unit
            Y_new = cayley_direct(Y, Δ)
            out1 = transport(Y_new, Y, Δ, Ξ_t1, RotationTransport())
            out2 = transport(Y_new, Y, Δ, Ξ_t2, RotationTransport())
            out_off = transport(Y_new, Y, Δ, Ξ_off, RotationTransport())

            if norm(Ξ_t1) > 0
                Λ = GlobalSection(Y)
                B_Δ = global_rep(Λ, Δ)
                B_Ξ = global_rep(Λ, Ξ_t1)
                E = GeometricOptimizers.StiefelProjection(B_Ξ)
                lift_out = (Λ * cayley(B_Δ)) * (B_Ξ * E)
                @test norm(out1 - lift_out) ≤ 50eps(T) * norm(Ξ_t1)
            else
                @test out1 == Ξ_t1
            end

            if is_grassmann
                @test horizontal_defect(Y_new.A, out1) ≤ 50eps(T) * norm(Ξ_t1)
                @test abs(metric(Y_new, out1, out2) - metric(Y, Ξ_t1, Ξ_t2)) ≤
                      50eps(T) * norm(Ξ_t1) * norm(Ξ_t2)
            else
                @test tangent_defect(Y_new.A, out1) ≤ 50eps(T) * norm(Ξ_t1)
                for m in (CanonicalMetric(), EuclideanMetric())
                    @test abs(metric(Y_new, out1, out2, m) - metric(Y, Ξ_t1, Ξ_t2, m)) ≤
                          50eps(T) * norm(Ξ_t1) * norm(Ξ_t2)
                end
            end

            # Reads only the size of `Y_new`
            @test transport(Y, Y, Δ, Ξ_off, RotationTransport()) == out_off

            # In-place and aliased `Ξ_out === Ξ` are bit-identical to out-of-place
            buf = zero(Ξ_off)
            @test (@inferred transport!(
                buf, Y_new, Y, Δ, Ξ_off, RotationTransport(), ws)) ===
                  buf
            @test buf == out_off
            Ξ_alias = copy(Ξ_off)
            transport!(Ξ_alias, Y_new, Y, Δ, Ξ_alias, RotationTransport(), ws)
            @test Ξ_alias == out_off
        end

        # `Δ = 0` returns `Ξ` exactly
        Δ₀ = zero(Y.A)
        for Ξ in (Ξ_t1, Ξ_off)
            @test transport(Y, Y, Δ₀, Ξ, RotationTransport()) == Ξ
        end
    end

    # Guards for `RotationTransport` on `StiefelManifold`
    Y, Δ = point_and_tangent(rng, T, 20, 4)
    Y_new = cayley_direct(Y, Δ)
    ws = DirectCayleyWorkspace(Y)
    Ξ = T.(randn(rng, 20, 4))
    wrong = T.(randn(rng, 20, 5))
    @test refuses(() -> transport(Y_new, Y, Δ, wrong, RotationTransport()), POINT_GUARD)
    @test refuses(() -> transport(Y_new, Y, wrong, Ξ, RotationTransport()), POINT_GUARD)
    @test refuses(
        () -> transport(StiefelManifold(zeros(T, 21, 4)), Y, Δ, Ξ, RotationTransport()),
        POINT_GUARD)
    @test refuses(
        () -> transport(StiefelManifold(zeros(T, 20, 1)), Y, Δ, Ξ, RotationTransport()),
        POINT_GUARD)
    out_wrong = copy(wrong)
    @test refuses(
        () -> transport!(out_wrong, Y_new, Y, Δ, Ξ, RotationTransport(), ws), POINT_GUARD)
    @test out_wrong == wrong
    out_ok = copy(Ξ)
    @test refuses(
        () -> transport!(out_ok, Y_new, Y, Δ, wrong, RotationTransport(), ws),
        POINT_GUARD)
    @test out_ok == Ξ
    @test refuses(
        () -> transport!(out_ok, Y_new, Y, Δ, Ξ, RotationTransport(),
            DirectCayleyWorkspace(rand(rng, StiefelManifold{T}, 21, 4))),
        WORKSPACE_GUARD)
    @test out_ok == Ξ
end

@testset "Grassmann direct Cayley retraction, $T" for T in REAL_ELTYPES
    rng = Random.Xoshiro(12)
    for (M, k) in ((20, 4), (20, 1), (5, 5)), trial in 1:10

        Y, Δ = grassmann_point_and_tangent(rng, T, M, k)
        Y_new = @inferred cayley_direct(Y, Δ)
        @test Y_new isa GrassmannManifold{T}
        @test eltype(Y_new.A) === T
        reference = dense_grassmann_cayley(Float64.(Y.A), Float64.(Δ))
        @test norm(Y_new.A - reference) ≤ 50eps(T)
        @test norm(Y_new.A - cayley(Y, Δ).A) ≤ 50eps(T)
        @test norm(Y_new.A' * Y_new.A - I) ≤ 20eps(T)

        # Off-tangent vertical component `Y S` (including nonzero skew-symmetric part) is dropped
        R = T.(randn(rng, k, k))
        S_skew = (R - R') / 2
        S = S_skew + (R + R') / 2
        Δ_off = Δ + Y.A * S
        Y_off = cayley_direct(Y, Δ_off)
        @test norm(Y_off.A - Y_new.A) ≤ 50eps(T)
        @test norm(Y_off.A - dense_grassmann_cayley(Float64.(Y.A), Float64.(Δ_off))) ≤
              50eps(T)

        # In-place returns first argument and matches out-of-place
        ws = @inferred DirectCayleyWorkspace(Y)
        Z = GrassmannManifold(zero(Y.A))
        @test (@inferred cayley_direct!(Z, Y, Δ, ws)) === Z
        @test Z.A == Y_new.A

        # Aliasing `Y_new === Y` is bit-identical to out-of-place
        Y_alias = GrassmannManifold(copy(Y.A))
        cayley_direct!(Y_alias, Y_alias, Δ, ws)
        @test Y_alias.A == Y_new.A

        # Zero step returns `Y.A` bit-identically
        cayley_direct!(Z, Y, zero(Y.A), ws)
        @test Z.A == Y.A
    end

    # SubArray view input works on both manifolds (same species, different matrix wrappers)
    for MT in (StiefelManifold, GrassmannManifold)
        Y = rand(rng, MT{T}, 12, 3)
        Δ = T.(randn(rng, 12, 3))
        Y_view = MT(view(Y.A, :, :))
        @test cayley_direct(Y_view, Δ).A == cayley_direct(Y, Δ).A
    end
end

@testset "Grassmann direct Cayley retraction: first-order slope" begin
    rng = Random.Xoshiro(13)
    τ = 1.0e-4
    for (M, k) in ((20, 4), (20, 1), (6, 5)), trial in 1:10

        Y, Δ = grassmann_point_and_tangent(rng, Float64, M, k)
        @test norm(Δ) > 0
        slope = (cayley_direct(Y, τ * Δ).A - Y.A) / τ
        @test norm(slope - Δ) ≤ 2τ * norm(Δ)^2
    end
end

@testset "Grassmann vector transports, $T" for T in REAL_ELTYPES
    rng = Random.Xoshiro(14)
    for (M, k) in ((20, 4), (20, 1), (5, 5)), trial in 1:10

        Y, Δ = grassmann_point_and_tangent(rng, T, M, k)
        Y_new = cayley_direct(Y, Δ)
        ws = DirectCayleyWorkspace(Y)

        Ξ_t = M == k ? zeros(T, M, k) : grassmann_proj(Y.A, T.(randn(rng, M, k)))
        # Off-tangent `Ξ` carries both symmetric and skew-symmetric vertical components
        R = T.(randn(rng, k, k))
        S_skew = (R - R') / 2
        Ξ = Ξ_t + Y.A * (S_skew + (R + R') / 2)

        projected = @inferred transport(Y_new, Y, Δ, Ξ, ProjectionTransport())
        @test eltype(projected) === T
        @test norm(projected - grassmann_proj(Y_new.A, Ξ)) ≤ 10eps(T) * norm(Ξ)
        @test horizontal_defect(Y_new.A, projected) ≤ 50eps(T) * norm(Ξ)

        differentiated = @inferred transport(
            Y_new, Y, Δ, Ξ, DifferentiatedCayleyTransport())
        @test eltype(differentiated) === T
        ref_proj, _ = dense_grassmann_transport(Float64.(Y.A), Float64.(Δ), Float64.(Ξ))
        @test norm(differentiated - ref_proj) ≤ 50eps(T) * norm(Ξ)
        @test horizontal_defect(Y_new.A, differentiated) ≤ 50eps(T) * norm(Ξ)
        # Vertical part of `Ξ` (including skew) is dropped
        @test norm(differentiated -
                   transport(Y_new, Y, Δ, Ξ_t, DifferentiatedCayleyTransport())) ≤
              50eps(T) * norm(Ξ)
        # For `Ξ = Δ`, matches the unprojected velocity `D_Δ Cay(W(Δ))[Δ]`
        _, ref_vel = dense_grassmann_transport(Float64.(Y.A), Float64.(Δ), Float64.(Δ))
        @test norm(transport(Y_new, Y, Δ, Δ, DifferentiatedCayleyTransport()) - ref_vel) ≤
              50eps(T) * norm(Δ)
        # Reads only the size of `Y_new`
        @test transport(Y, Y, Δ, Ξ, DifferentiatedCayleyTransport()) == differentiated

        # In-place and aliased `Ξ_out === Ξ` are bit-identical to out-of-place
        for (tr, expected) in ((ProjectionTransport(), projected),
            (DifferentiatedCayleyTransport(), differentiated))
            out = zero(Ξ)
            @test (@inferred transport!(out, Y_new, Y, Δ, Ξ, tr, ws)) === out
            @test out == expected
            Ξ_alias = copy(Ξ)
            transport!(Ξ_alias, Y_new, Y, Δ, Ξ_alias, tr, ws)
            @test Ξ_alias == expected
        end

        # At `Δ = 0`, both equal `Ξ - Y(YᵀΞ)`
        Δ₀ = zero(Y.A)
        for tr in (ProjectionTransport(), DifferentiatedCayleyTransport())
            @test norm(transport(Y, Y, Δ₀, Ξ, tr) - grassmann_proj(Y.A, Ξ)) ≤
                  10eps(T) * norm(Ξ)
        end
    end
end

@testset "Grassmann differentiated Cayley transport is the horizontal derivative of the retraction" begin
    rng = Random.Xoshiro(15)
    s = 1.0e-6
    for (M, k) in ((20, 4), (20, 1), (5, 5)), trial in 1:10

        Y, Δ = grassmann_point_and_tangent(rng, Float64, M, k)
        Y_new = cayley_direct(Y, Δ)
        Ξ_t = M == k ? zeros(Float64, M, k) : grassmann_proj(Y.A, randn(rng, M, k))
        Ξ_off = Ξ_t + Y.A * randn(rng, k, k)
        for Ξ in (Ξ_t, Ξ_off)
            fd = (cayley_direct(Y, Δ + s * Ξ).A - cayley_direct(Y, Δ - s * Ξ).A) / 2s
            fd_horiz = grassmann_proj(Y_new.A, fd)
            @test norm(transport(Y_new, Y, Δ, Ξ, DifferentiatedCayleyTransport()) -
                       fd_horiz) ≤ 1.0e-8
        end
    end
end

@testset "Grassmann guards, mixed species and non-finite inputs, $T" for T in REAL_ELTYPES
    rng = Random.Xoshiro(16)
    M, k = 20, 4
    Yg, Δg = grassmann_point_and_tangent(rng, T, M, k)
    Ys, Δs = point_and_tangent(rng, T, M, k)
    Y_new_g = cayley_direct(Yg, Δg)
    Y_new_s = cayley_direct(Ys, Δs)
    ws_g = DirectCayleyWorkspace(Yg)
    ws_s = DirectCayleyWorkspace(Ys)
    Ξ = T.(randn(rng, M, k))
    wrong_k = T.(randn(rng, M, k + 1))
    wrong_M = T.(randn(rng, M + 1, k))

    # Grassmann size guards on `cayley_direct` and `cayley_direct!`
    Z = GrassmannManifold(fill(T(3.5), M, k))
    Z_before = copy(Z.A)
    @test refuses(() -> cayley_direct(Yg, wrong_k), POINT_GUARD)
    @test refuses(() -> cayley_direct(Yg, wrong_M), POINT_GUARD)
    @test refuses(() -> cayley_direct!(Z, Yg, wrong_k, ws_g), POINT_GUARD)
    @test refuses(
        () -> cayley_direct!(GrassmannManifold(zeros(T, M, k - 1)), Yg, Δg, ws_g),
        POINT_GUARD)
    for M_ws in (M + 1, M - 1)
        @test refuses(
            () -> cayley_direct!(
                Z, Yg, Δg, DirectCayleyWorkspace(rand(rng, GrassmannManifold{T}, M_ws, k))),
            WORKSPACE_GUARD)
    end
    @test Z.A == Z_before

    # Grassmann size guards on all three transports
    for tr in (ProjectionTransport(), RotationTransport(), DifferentiatedCayleyTransport())
        @test refuses(() -> transport(Y_new_g, Yg, Δg, wrong_k, tr), POINT_GUARD)
        @test refuses(() -> transport(Y_new_g, Yg, wrong_k, Ξ, tr), POINT_GUARD)
        @test refuses(
            () -> transport(GrassmannManifold(zeros(T, M + 1, k)), Yg, Δg, Ξ, tr),
            POINT_GUARD)
        @test refuses(
            () -> transport(GrassmannManifold(zeros(T, M, 1)), Yg, Δg, Ξ, tr),
            POINT_GUARD)
        out_wrong = copy(wrong_k)
        @test refuses(() -> transport!(out_wrong, Y_new_g, Yg, Δg, Ξ, tr, ws_g), POINT_GUARD)
        @test out_wrong == wrong_k
        out_ok = fill(T(2.25), M, k)
        out_before = copy(out_ok)
        @test refuses(
            () -> transport!(out_ok, Y_new_g, Yg, Δg, wrong_k, tr, ws_g), POINT_GUARD)
        @test out_ok == out_before
        @test refuses(
            () -> transport!(out_ok, Y_new_g, Yg, Δg, Ξ, tr,
                DirectCayleyWorkspace(rand(rng, GrassmannManifold{T}, M + 1, k))),
            WORKSPACE_GUARD)
        @test out_ok == out_before
    end

    # Mixing StiefelManifold and GrassmannManifold raises MethodError at the entry point
    for f in (
        () -> cayley_direct!(GrassmannManifold(zero(Ys.A)), Ys, Δs, ws_s),
        () -> cayley_direct!(StiefelManifold(zero(Yg.A)), Yg, Δg, ws_g))
        @test_throws r"^MethodError: no method matching .*cayley_direct!\(" f()
    end
    out = zero(Ξ)
    for tr in (ProjectionTransport(), RotationTransport(), DifferentiatedCayleyTransport())
        for f in (
            () -> transport(Y_new_g, Ys, Δs, Ξ, tr),
            () -> transport(Y_new_s, Yg, Δg, Ξ, tr))
            @test_throws r"^MethodError: no method matching .*transport\(" f()
        end
        for f in (
            () -> transport!(out, Y_new_g, Ys, Δs, Ξ, tr, ws_s),
            () -> transport!(out, Y_new_s, Yg, Δg, Ξ, tr, ws_g))
            @test_throws r"^MethodError: no method matching .*transport!\(" f()
        end
    end

    # Non-finite `Δ` (`NaN`, `Inf`, `-Inf`) throws `ArgumentError` before writing to output
    for (Y, Y_new, Δ, ws) in ((Ys, Y_new_s, Δs, ws_s), (Yg, Y_new_g, Δg, ws_g))
        for val in (T(NaN), T(Inf), -T(Inf))
            Δ_bad = copy(Δ)
            Δ_bad[1, 1] = val
            Z_buf = typeof(Y)(fill(T(7.5), M, k))
            Z_ref = copy(Z_buf.A)
            @test_throws r"^ArgumentError: matrix contains Infs or NaNs$" cayley_direct(
                Y, Δ_bad)
            @test_throws r"^ArgumentError: matrix contains Infs or NaNs$" cayley_direct!(
                Z_buf, Y, Δ_bad, ws)
            @test Z_buf.A == Z_ref

            for tr in (RotationTransport(), DifferentiatedCayleyTransport())
                out_buf = fill(T(4.25), M, k)
                out_ref = copy(out_buf)
                @test_throws r"^ArgumentError: matrix contains Infs or NaNs$" transport(
                    Y_new, Y, Δ_bad, Ξ, tr)
                @test_throws r"^ArgumentError: matrix contains Infs or NaNs$" transport!(
                    out_buf, Y_new, Y, Δ_bad, Ξ, tr, ws)
                @test out_buf == out_ref
            end

            # `ProjectionTransport` ignores `Δ` and stays finite
            pt_out = transport(Y_new, Y, Δ_bad, Ξ, ProjectionTransport())
            @test all(isfinite, pt_out)
            out_buf = zero(Ξ)
            transport!(out_buf, Y_new, Y, Δ_bad, Ξ, ProjectionTransport(), ws)
            @test all(isfinite, out_buf)

            # Non-finite `Ξ` propagates without throwing
            Ξ_bad = copy(Ξ)
            Ξ_bad[1, 1] = val
            for tr in (
                ProjectionTransport(), RotationTransport(), DifferentiatedCayleyTransport())
                res = transport(Y_new, Y, Δ, Ξ_bad, tr)
                @test !all(isfinite, res)
            end
        end
    end
end

# A workspace whose arrays are `O(Mk + k²)`, and a retraction whose allocation does not grow with
# `M`. One `M × M` temporary at `M = 200` is 160 kB in `Float32`, far above the 1024 B tolerance.
@testset "allocations do not grow with M, $T" for T in REAL_ELTYPES
    rng = Random.Xoshiro(6)
    k = 4
    for MT in (StiefelManifold, GrassmannManifold)
        measured = map((200, 800)) do M
            Y, Δ = MT === GrassmannManifold ?
                   grassmann_point_and_tangent(rng, T, M, k) :
                   point_and_tangent(rng, T, M, k)
            ws = DirectCayleyWorkspace(Y)
            arrays = [getfield(ws, f)
                      for f in fieldnames(typeof(ws))
                      if getfield(ws, f) isa AbstractArray]
            @test !isempty(arrays)
            @test all(a -> length(a) ≤ 2k * M, arrays)
            @test all(a -> eltype(a) === T, arrays)
            Y_new = MT(zero(Y.A))
            Ξ = T.(randn(rng, M, k))
            out = zero(Ξ)
            (min_allocated(cayley_direct!, Y_new, Y, Δ, ws),
                min_allocated(transport!, out, Y_new, Y, Δ, Ξ, ProjectionTransport(), ws),
                min_allocated(transport!, out, Y_new, Y, Δ, Ξ, RotationTransport(), ws),
                min_allocated(
                    transport!, out, Y_new, Y, Δ, Ξ, DifferentiatedCayleyTransport(), ws))
        end
        for i in 1:4
            @test n_independent(measured[1][i], measured[2][i])
        end
        Y, Δ = MT === GrassmannManifold ?
               grassmann_point_and_tangent(rng, T, 20, k) :
               point_and_tangent(rng, T, 20, k)
        @test min_allocated(cayley_direct, Y, Δ) > 0
    end
end

@testset "the new names are exported" begin
    for name in (:StiefelMetric, :CanonicalMetric, :EuclideanMetric,
        :cayley_direct, :cayley_direct!, :DirectCayleyWorkspace,
        :AbstractVectorTransport, :ProjectionTransport, :RotationTransport,
        :DifferentiatedCayleyTransport, :transport, :transport!)
        @test Base.isexported(GeometricOptimizers, name)
    end
end
