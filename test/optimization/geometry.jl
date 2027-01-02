# The geometry interface (`src/optimization/geometry.jl`) across vectors, `StiefelManifold`,
# `GrassmannManifold` and `NetworkParameters` trees in `Lift` and `Ambient`, on host and `JLArray`.

using GeometricOptimizers
using GeometricOptimizers: Ambient, AugmentedPade, Lift, NativePade, ProjectedSkew,
                           Representation, ScaledSquaring, TaylorSeries,
                           axpby!!, check_gradient, copy!!, copy_point!!, drift, geometry,
                           global_rep, gradient_rep!!, inner, keeps_inner, point,
                           reorthonormalize!!, retract!!, riemannian_norm, scale!!, slope,
                           solution!!, transport, transport!!, zero_vector, αmax,
                           _checked_lu_solve!, _dense_skew!, _geo_backend,
                           _skew_from_matrix!
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using KernelAbstractions: KernelAbstractions, CPU, get_backend
using LinearAlgebra: BlasInt, I, dot, norm, tr
using NeuralNetworkParameters: NetworkParameters
using Random: Random, Xoshiro
using Test

include("../helpers/eltypes.jl")
include("../helpers/allocations.jl")
include("../helpers/jlarray_cholesky.jl")

allowscalar(false)

function _central_fd(f, α::T) where {T}
    h = cbrt(eps(T)) * max(one(T), abs(α))
    (f(α + h) - f(α - h)) / (2 * h)
end

# `exp(W)` in `Float64`, with the `N × N` generator `W` of the step `Δ` at `Y`.
function _dense_exp(Y::StiefelManifold, Δ)
    A, D = Float64.(Y.A), Float64.(Δ)
    exp(D * A' - A * D' + A * D' * A * A')
end

# A point, two tangent vectors and a gradient with closed forms: `exp(αW)` is the rotation about
# `(2, -1, 2)` by the angle `3α`, `ξ` has the canonical norm 3, and `f(Y) = ⟨G₀, Y⟩` falls as
# `-3 sin 3α` along `ξ = -grad f` of the canonical metric.
function _rodrigues_fixture(::Type{T}) where {T}
    (Y = StiefelManifold(T[1 0; 0 1; 0 0]), ξ = T[0 -2; 2 0; 1 2], η = T[0 -1; 1 0; 1 0],
        G₀ = T[0 1; -1 0; -1 -2])
end

function _geodesics(::Type{T}) where {T}
    (
        Geodesic(), Geodesic(ScaledSquaring(T(0.25))), Geodesic(NativePade()))
end

struct _BrokenBackendVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(x::_BrokenBackendVector) = size(x.data)
Base.getindex(x::_BrokenBackendVector, i::Int) = x.data[i]
KernelAbstractions.get_backend(::_BrokenBackendVector) = error("device query failed")

struct _NoBackendVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(x::_NoBackendVector) = size(x.data)
Base.getindex(x::_NoBackendVector, i::Int) = x.data[i]

@testset "Representation types and guards" begin
    @test Lift <: Representation
    @test Ambient <: Representation
    @test isbits(Lift())
    @test isbits(Lift(; retraction = Cayley()))
    @test isbits(Lift(; retraction = Geodesic()))
    @test isbits(Ambient())
    @test isbits(Ambient(; metric = CanonicalMetric(), transport = RotationTransport()))
    @test isbits(Ambient(; metric = EuclideanMetric(), transport = ProjectionTransport()))
    @test isbits(Ambient(; metric = CanonicalMetric(),
        transport = DifferentiatedCayleyTransport()))
    @test Lift().retraction === Cayley()
    @test Ambient().metric === CanonicalMetric()
    @test Ambient().transport === RotationTransport()

    @test_throws r"^ArgumentError: `Lift` takes an `AbstractRetraction`" Lift(;
        retraction = :cayley)
    @test_throws r"^ArgumentError: `Lift` takes an `AbstractRetraction`" Lift(;
        retraction = 1)
    @test_throws r"^ArgumentError: `Ambient` takes a `StiefelMetric`" Ambient(;
        metric = :canonical)
    @test_throws r"^ArgumentError: `Ambient` takes an `AbstractVectorTransport`" Ambient(;
        transport = :rotation)

    # `Ambient` takes `Cayley()` with every transport, and `Geodesic` of the two scaled algorithms
    # with the two transports that do not need a Cayley factorization.
    @test Ambient().retraction === Cayley()
    @test Ambient(; retraction = Cayley()) === Ambient()
    for retraction in (Geodesic(), Geodesic(ScaledSquaring(0.25)), Geodesic(NativePade())),
        metric in (CanonicalMetric(), EuclideanMetric())

        rep = Ambient(; metric, retraction)
        @test isbits(rep) && rep.retraction === retraction && rep.metric === metric
        @test rep.transport === RotationTransport()
        @test Ambient(; metric, retraction, transport = ProjectionTransport()).retraction ===
              retraction
        @test_throws r"^ArgumentError: `DifferentiatedCayleyTransport\(\)` .*`retraction = Cayley\(\)` only.*use `transport = RotationTransport\(\)`" Ambient(;
            metric, retraction, transport = DifferentiatedCayleyTransport())
    end
    for bad in (:geodesic, 1, Geodesic, Geodesic(ProjectedSkew()), Geodesic(AugmentedPade()),
        Geodesic(TaylorSeries()))
        @test_throws r"^ArgumentError: `Ambient` takes `retraction = Cayley\(\)`, `Geodesic\(\)`" Ambient(;
            retraction = bad)
    end

    for T in REAL_ELTYPES
        Yg = rand(Xoshiro(11), GrassmannManifold{T}, 6, 3)
        @test_throws r"^ArgumentError: `Ambient` on `GrassmannManifold` supports `CanonicalMetric\(\)` only" geometry(
            Yg, Ambient(; metric = EuclideanMetric()))
        # A geodesic step in `Ambient` is refused on a Grassmann point, alone and as a leaf
        for start in (Yg, NetworkParameters((v = T[1, 2], l = (Z = Yg,))))
            @test_throws r"^ArgumentError: `Ambient` on `GrassmannManifold` supports `retraction = Cayley\(\)` only.*use `Ambient\(\)` or `Lift\(; retraction = Geodesic\(\)\)`" geometry(
                start, Ambient(; retraction = Geodesic()))
        end
        # Refused manifolds/structured matrices
        Ysym = rand(Xoshiro(12), SymplecticStiefelManifold{T}, 6, 4)
        Ybio = rand(Xoshiro(13), BiorthogonalManifold{T}, 6, 4)
        S = rand(Xoshiro(14), SkewSymMatrix{T}, 4)
        L = rand(Xoshiro(15), StiefelLieAlgHorMatrix{T}, 6, 3)
        for bad in (Ysym, Ybio, S, L)
            @test_throws r"^ArgumentError: `geometry` does not support" geometry(bad, Lift())
        end
        # N < n manifolds refused in both Lift and Ambient
        for MT in (StiefelManifold, GrassmannManifold), rep in (Lift(), Ambient())

            @test_throws r"^ArgumentError: .*requires rows ≥ columns" geometry(
                MT(zeros(T, 2, 4)), rep)
        end
        # Unsupported non-array/non-manifold types (standalone and inside `NetworkParameters`)
        for bad_scalar in (T(1), NetworkParameters((a = T(1),)))
            @test_throws r"^ArgumentError: `geometry` does not support" geometry(
                bad_scalar, Lift())
        end
        # Non-AbstractFloat and abstract element types are refused
        @test_throws r"^ArgumentError: `geometry` requires a concrete `AbstractFloat`" geometry(
            [1, 2], Lift())
        for rep in (Lift(), Ambient())
            @test_throws r"^ArgumentError: `geometry` requires a concrete `AbstractFloat`" geometry(
                StiefelManifold(AbstractFloat[1.0 0.0; 0.0 1.0]), rep)
        end
        # Cross-family manifold mismatches (`StiefelManifold` vs `GrassmannManifold`) are refused
        Ys = rand(Xoshiro(16), StiefelManifold{T}, 6, 3)
        for rep in (Lift(), Ambient())
            gs = geometry(Ys, rep)
            gg = geometry(Yg, rep)
            @test_throws r"^MethodError: no method matching (GeometricOptimizers\.)?point\(" point(
                gs, Yg)
            @test_throws r"^MethodError: no method matching (GeometricOptimizers\.)?point\(" point(
                gg, Ys)
            @test_throws r"^DimensionMismatch: point of size" point(
                gs, rand(Xoshiro(17), StiefelManifold{T}, 5, 2))
        end
        # Tree geometry refuses non-strided leaves and mixed backends directly
        @test_throws r"^ArgumentError: .*strided" geometry(
            NetworkParameters((a = range(T(1), T(2); length = 3),)), Lift())
        @test_throws r"^ArgumentError: mixed backends in `NetworkParameters` tree" geometry(
            NetworkParameters((a = JLArray(T[1, 2]), b = T[1, 2])), Lift())
        # Non-container argument to tree operations throws `ArgumentError`
        geo_tr = geometry(NetworkParameters((a = T[1, 2],)), Lift())
        @test_throws r"^ArgumentError: expected a `NetworkParameters` or `NamedTuple`" point(
            geo_tr, T[1, 2])
        # Pure-Euclidean `TreeGeometry` `reorthonormalize!!` is a no-op
        pt_euc_tr = point(geo_tr, NetworkParameters((a = T[1, 2],)), Xoshiro(18))
        @test reorthonormalize!!(pt_euc_tr, geo_tr) === pt_euc_tr
    end
    # `_geo_backend` must not swallow errors from `KernelAbstractions.get_backend`
    @test_throws ErrorException("device query failed") _geo_backend(
        _BrokenBackendVector([1.0, 2.0]))
    @test_throws r"^ArgumentError: Implement `KernelAbstractions\.get_backend" _geo_backend(
        _NoBackendVector([1.0, 2.0]))
end

@testset "EuclideanGeometry, $T" for T in REAL_ELTYPES
    for x₀ in (T[1, -2, 3], T[1 -2; 3 4])
        geo = geometry(x₀, Lift())
        @test keeps_inner(geo)
        pt = point(geo, x₀, Xoshiro(1))
        @test pt == x₀ && pt !== x₀
        out = zero(x₀)
        @test solution!!(out, geo, pt) === out && out == x₀
        ξ = zero_vector(geo, pt)
        @test ξ == zero(x₀) && eltype(ξ) === T
        G = T(2) .* x₀ .+ one(T)
        G_orig = copy(G)
        @test check_gradient(geo, pt, G) === nothing
        @test_throws r"^ArgumentError: expected an `AbstractArray` gradient" check_gradient(
            geo, pt, one(T))
        @test_throws r"^DimensionMismatch: gradient has size" check_gradient(
            geo, pt, zeros(T, length(x₀) + 1))
        @test_throws r"^ArgumentError: mixed backends" check_gradient(
            geo, pt, JLArray(copy(G)))
        @test gradient_rep!!(ξ, geo, pt, G) === ξ
        @test G == G_orig && ξ == G
        η = T(3) .* x₀ .- T(0.5)
        @test inner(geo, pt, ξ, η) ≈ dot(ξ, η) rtol = 8 * eps(T)
        @test riemannian_norm(geo, pt, ξ) ≈ norm(ξ) rtol = 8 * eps(T)
        y = point(geo, x₀, Xoshiro(2))
        y_ret, step = retract!!(y, geo, pt, ξ, T(0.3))
        @test y_ret === y && y ≈ x₀ .+ T(0.3) .* ξ
        η_copy = copy(η)
        @test transport!!(η_copy, geo, pt, step, y) === η_copy && η_copy == η
        @test slope(geo, pt, ξ, T(0.3), y, G) ≈ dot(G, ξ) rtol = 8 * eps(T)
        @test αmax(geo, pt, ξ) === T(Inf)
        @test drift(geo, pt) === zero(T)
        @test reorthonormalize!!(pt, geo) === pt
        # Vector algebra including a=0 and b=0 with NaN in destination/source
        buf = fill(T(NaN), size(x₀))
        @test axpby!!(buf, geo, T(2), ξ, zero(T)) === buf && buf ≈ T(2) .* ξ
        @test axpby!!(buf, geo, zero(T), fill(T(NaN), size(x₀)), T(3)) === buf &&
              buf ≈ T(6) .* ξ
        @test axpby!!(buf, geo, T(0.5), η, T(-1)) === buf &&
              buf ≈ T(0.5) .* η .- T(6) .* ξ
        buf0 = fill(T(NaN), size(x₀))
        @test axpby!!(buf0, geo, zero(T), fill(T(NaN), size(x₀)), zero(T)) === buf0 &&
              all(iszero, buf0)
        @test scale!!(buf, geo, T(0.25)) === buf
        dst = zero_vector(geo, pt)
        @test copy!!(dst, geo, buf) === dst && dst == buf
        pt2 = point(geo, zero(x₀), Xoshiro(3))
        @test copy_point!!(pt2, geo, pt) === pt2 && pt2 == pt
    end
end

@testset "StiefelManifold and GrassmannManifold geometry, $T" for T in REAL_ELTYPES
    shapes_for(::Type{StiefelManifold}) = ((6, 3), (5, 5), (4, 1))
    shapes_for(::Type{GrassmannManifold}) = ((6, 3), (4, 1))

    reps_for(::Type{StiefelManifold}) = (
        Lift(; retraction = Cayley()),
        Lift(; retraction = Geodesic()),
        Ambient(; metric = CanonicalMetric(), transport = RotationTransport()),
        Ambient(; metric = CanonicalMetric(), transport = ProjectionTransport()),
        Ambient(; metric = CanonicalMetric(), transport = DifferentiatedCayleyTransport()),
        Ambient(; metric = EuclideanMetric(), transport = RotationTransport()),
        Ambient(; metric = EuclideanMetric(), transport = ProjectionTransport()),
        Ambient(; metric = EuclideanMetric(), transport = DifferentiatedCayleyTransport()),
        Ambient(; transport = RotationTransport(), retraction = Geodesic()),
        Ambient(; transport = ProjectionTransport(), retraction = Geodesic())
    )
    # `transport` rotates by the Cayley matrix of the step, so a geodesic rotation needs `exp(W)Ξ`.
    function reference_transport(rep, y_out, Y, Δ, Ξ)
        rep.retraction isa Geodesic && rep.transport isa RotationTransport ?
        T.(_dense_exp(Y, Δ) * Ξ) : transport(y_out, Y, Δ, Ξ, rep.transport)
    end
    reps_for(::Type{GrassmannManifold}) = (
        Lift(; retraction = Cayley()),
        Lift(; retraction = Geodesic()),
        Ambient(; metric = CanonicalMetric(), transport = RotationTransport()),
        Ambient(; metric = CanonicalMetric(), transport = ProjectionTransport()),
        Ambient(; metric = CanonicalMetric(), transport = DifferentiatedCayleyTransport())
    )

    @testset "$MT ($N, $n)" for MT in (StiefelManifold, GrassmannManifold),
        (N, n) in shapes_for(MT)

        rng = Xoshiro(100 + 10 * N + n)
        Y = rand(rng, MT{T}, N, n)
        M_mat = T.(randn(rng, N, N))
        M_mat = (M_mat + M_mat') / 2
        C_mat = T.(randn(rng, N, n))
        # Objective and Euclidean gradient (Grassmann-invariant for GrassmannManifold)
        f_obj(A) = MT === StiefelManifold ?
                   (-tr(A' * M_mat * A) + sum(abs2, A - C_mat) / 2) :
                   -tr(A' * M_mat * A)
        g_obj(A) = MT === StiefelManifold ? (-2 * M_mat * A + (A - C_mat)) : -2 * M_mat * A

        @testset "$rep" for rep in reps_for(MT)
            geo = geometry(Y, rep)

            # `point` threads `rng` and does not perturb `Random.default_rng()`
            Random.seed!(777)
            ref_draws = (rand(), rand())
            Random.seed!(777)
            pt1 = point(geo, Y, Xoshiro(7))
            after1 = (rand(), rand())
            Random.seed!(777)
            pt2 = point(geo, Y, Xoshiro(7))
            after2 = (rand(), rand())
            @test after1 == ref_draws && after2 == ref_draws
            out1 = MT(similar(Y.A))
            out2 = MT(similar(Y.A))
            @test solution!!(out1, geo, pt1) === out1
            @test solution!!(out2, geo, pt2) === out2
            @test out1 == Y && out2 == Y
            if rep isa Lift
                @test pt1.λ == pt2.λ
                if N > n
                    pt_other = point(geo, Y, Xoshiro(8))
                    @test pt_other.λ != pt1.λ
                end
            end

            # gradient_rep!! does not mutate G
            G = g_obj(Y.A)
            G_orig = copy(G)
            ξ = zero_vector(geo, pt1)
            η = zero_vector(geo, pt1)
            @test check_gradient(geo, pt1, G) === nothing
            @test_throws r"^DimensionMismatch: gradient has size" check_gradient(
                geo, pt1, zeros(T, N + 1, n))
            @test_throws r"^ArgumentError: expected an `AbstractMatrix` Euclidean gradient" check_gradient(
                geo, pt1, zeros(T, N * n))
            @test gradient_rep!!(ξ, geo, pt1, G) === ξ
            @test G == G_orig

            G2 = T.(randn(rng, N, n))
            gradient_rep!!(η, geo, pt1, G2)

            # inner agrees with metric(Y, Δ₁, Δ₂)
            m_ref = rep isa Ambient ? rep.metric : CanonicalMetric()
            Δ1 = MT === StiefelManifold ? rgrad(Y, G, m_ref) : rgrad(Y, G)
            Δ2 = MT === StiefelManifold ? rgrad(Y, G2, m_ref) : rgrad(Y, G2)
            expected_inner = MT === StiefelManifold ? metric(Y, Δ1, Δ2, m_ref) :
                             metric(Y, Δ1, Δ2)
            @test inner(geo, pt1, ξ, η) ≈ expected_inner rtol=32*eps(T) atol=32*eps(T)
            expected_inner_self = MT === StiefelManifold ? metric(Y, Δ1, Δ1, m_ref) :
                                  metric(Y, Δ1, Δ1)
            @test riemannian_norm(geo, pt1, ξ) ≈ sqrt(max(zero(T), expected_inner_self)) rtol = 32 *
                                                                                                eps(T)

            # `keeps_inner` contract
            expected_keeps = rep isa Lift || rep.transport isa RotationTransport
            @test keeps_inner(geo) === expected_keeps

            # `retract!!`, `transport!!`, and `slope` vs central finite differences
            ξ_dir = copy!!(zero_vector(geo, pt1), geo, ξ)
            ξ_norm = riemannian_norm(geo, pt1, ξ_dir)
            if ξ_norm > zero(T)
                scale!!(ξ_dir, geo, -one(T) / ξ_norm)
            end
            y_pt = point(geo, Y, Xoshiro(7))
            y_out = MT(similar(Y.A))
            for α in (zero(T), T(0.3))
                y_ret, step = retract!!(y_pt, geo, pt1, ξ_dir, α)
                @test y_ret === y_pt
                solution!!(y_out, geo, y_pt)
                @test drift(geo, y_pt) ≤ 100 * eps(T)
                @test isapprox(drift(geo, y_pt), norm(y_out.A' * y_out.A - I);
                    atol = 8 * eps(T), rtol = 8 * eps(T))

                η_imm = nothing
                if α == T(0.3)
                    # Transport check immediately after retract!! (while step factors are live in geo)
                    η_t = copy!!(zero_vector(geo, pt1), geo, η)
                    @test transport!!(η_t, geo, pt1, step, y_pt) === η_t
                    η_imm = η_t
                    if keeps_inner(geo)
                        ξ_t = copy!!(zero_vector(geo, pt1), geo, ξ)
                        transport!!(ξ_t, geo, pt1, step, y_pt)
                        @test isapprox(inner(geo, y_pt, ξ_t, η_t), inner(geo, pt1, ξ, η);
                            rtol = 100 * eps(T), atol = 100 * eps(T))
                    elseif rep isa Ambient
                        ref_t = reference_transport(rep, y_out, Y, α .* ξ_dir, η)
                        @test norm(η_t - ref_t) ≤ 100 * eps(T) * max(one(T), norm(ref_t))
                    end
                end

                Gα = g_obj(y_out.A)
                sl = slope(geo, pt1, ξ_dir, α, y_pt, Gα)
                @test sl isa T
                if α == T(0.3) && rep isa Ambient
                    # Calling `slope` at another α must not clobber `step` factors read by `transport!!`
                    _ = slope(geo, pt1, ξ_dir, T(0.5), y_pt, Gα)
                    η_late = copy!!(zero_vector(geo, pt1), geo, η)
                    transport!!(η_late, geo, pt1, step, y_pt)
                    η_ref = copy!!(zero_vector(geo, pt1), geo, η)
                    ref_t = reference_transport(rep, y_out, Y, α .* ξ_dir, η_ref)
                    @test norm(η_late - η_imm) ≤ 100 * eps(T) * max(one(T), norm(η_imm))
                    @test norm(η_late - ref_t) ≤ 100 * eps(T) * max(one(T), norm(ref_t))
                    if keeps_inner(geo)
                        @test isapprox(inner(geo, y_pt, η_late, η_late),
                            inner(geo, pt1, η, η);
                            rtol = 100 * eps(T), atol = 100 * eps(T))
                    end
                end
                geo_fd = geometry(Y, rep)
                y_fd = point(geo_fd, Y, Xoshiro(7))
                y_fd_out = MT(similar(Y.A))
                fd = _central_fd(α) do a
                    retract!!(y_fd, geo_fd, pt1, ξ_dir, a)
                    solution!!(y_fd_out, geo_fd, y_fd)
                    f_obj(y_fd_out.A)
                end
                # Central FD error scales as cbrt(eps(T))^2
                tol_fd = T(20) * cbrt(eps(T))^2 * max(one(T), abs(fd), abs(sl))
                @test isapprox(sl, fd; atol = tol_fd, rtol = tol_fd)
            end

            # αmax on finite, zero and non-finite directions
            longest = rep.retraction isa Geodesic ? π / 2 : 2π
            @test αmax(geo, pt1, ξ_dir)≈T(longest) / riemannian_norm(geo, pt1, ξ_dir) rtol=8 *
                                                                                           eps(T)
            @test αmax(geo, pt1, zero_vector(geo, pt1)) === T(Inf)
            ξ_nan = copy!!(zero_vector(geo, pt1), geo, ξ_dir)
            scale!!(ξ_nan, geo, T(NaN))
            @test αmax(geo, pt1, ξ_nan) === T(Inf)

            # Vector algebra: axpby!!, scale!!, copy!!
            z = zero_vector(geo, pt1)
            @test axpby!!(z, geo, T(2), ξ, zero(T)) === z
            @test axpby!!(z, geo, T(-3), η, T(0.5)) === z
            @test isapprox(inner(geo, pt1, z, ξ),
                inner(geo, pt1, ξ, ξ) - T(3) * inner(geo, pt1, η, ξ);
                rtol = 64 * eps(T), atol = 64 * eps(T))

            # Drift on a deterministically perturbed point (`drift ≈ 2e-3`) and reorthonormalize!!
            Y_drifted = MT((one(T) + T(1e-3)) .* Y.A)
            pt_d = point(geo, Y_drifted, Xoshiro(19))
            d_before = drift(geo, pt_d)
            @test isapprox(d_before, norm(Y_drifted.A' * Y_drifted.A - I);
                atol = 8 * eps(T), rtol = 8 * eps(T))
            @test d_before > T(1e-4)
            @test reorthonormalize!!(pt_d, geo) === pt_d
            @test drift(geo, pt_d) ≤ 100 * eps(T)
            if rep isa Lift
                full_sec = hcat(pt_d.Y.A, pt_d.λ)
                @test norm(full_sec' * full_sec - I) ≤ 100 * eps(T)
            end

            # reorthonormalize!! returns nothing on zero/rank-deficient matrix without mutating
            Y_zero = MT(zeros(T, N, n))
            pt_z = point(geo, Y_zero, Xoshiro(21))
            @test reorthonormalize!!(pt_z, geo) === nothing
            out_z = MT(similar(Y.A))
            solution!!(out_z, geo, pt_z)
            @test out_z.A == zeros(T, N, n)
        end

        # View-backed manifolds (`SubArray` storage) construct owned internal points in Lift and Ambient
        if N > n
            A_wide = rand(Xoshiro(35), MT{T}, N, n + 1).A
            Y_vw = MT(view(A_wide, :, 1:n))
            for rep_vw in (Lift(), Ambient())
                geo_vw = geometry(Y_vw, rep_vw)
                pt_vw = point(geo_vw, Y_vw, Xoshiro(36))
                pt_vw2 = GeometricOptimizers._alloc_point_like(geo_vw, pt_vw)
                out_vw = MT(similar(Y_vw.A))
                solution!!(out_vw, geo_vw, pt_vw)
                @test out_vw.A == Y_vw.A && out_vw.A isa Matrix{T}
                @test GeometricOptimizers._point_view(geo_vw, pt_vw2).A isa Matrix{T}
            end
        end

        # Huge finite start in Lift returns a point with non-finite drift instead of throwing
        huge_scale = T === Float32 ? T(1e20) : T(1e200)
        Y_huge = MT(huge_scale .* Y.A)
        geo_hl = geometry(Y_huge, Lift())
        pt_hl = point(geo_hl, Y_huge, Xoshiro(37))
        @test !isfinite(drift(geo_hl, pt_hl))

        # `_skew_from_matrix!` does not overflow when M[i,j] = floatmax(T) and M[j,i] = -floatmax(T)
        if MT === StiefelManifold && n ≥ 2
            M_ext = zeros(T, n, n)
            M_ext[2, 1] = floatmax(T)
            M_ext[1, 2] = -floatmax(T)
            A_sk = SkewSymMatrix(view(zeros(T, n * (n - 1) ÷ 2), 1:(n * (n - 1) ÷ 2)), n)
            _skew_from_matrix!(A_sk, M_ext)
            @test isfinite(A_sk[2, 1]) && A_sk[2, 1] == floatmax(T)
        end

        # Lift(Cayley) and Ambient(CanonicalMetric, RotationTransport) agree along a step
        geo_l = geometry(Y, Lift(; retraction = Cayley()))
        geo_a = geometry(Y, Ambient(; metric = CanonicalMetric(),
            transport = RotationTransport()))
        pt_l = point(geo_l, Y, Xoshiro(31))
        pt_a = point(geo_a, Y, Xoshiro(31))
        G1 = g_obj(Y.A)
        G2 = T.(randn(rng, N, n))
        ξ_l = gradient_rep!!(zero_vector(geo_l, pt_l), geo_l, pt_l, G1)
        η_l = gradient_rep!!(zero_vector(geo_l, pt_l), geo_l, pt_l, G2)
        ξ_a = gradient_rep!!(zero_vector(geo_a, pt_a), geo_a, pt_a, G1)
        η_a = gradient_rep!!(zero_vector(geo_a, pt_a), geo_a, pt_a, G2)
        s = one(T) / max(one(T), riemannian_norm(geo_l, pt_l, ξ_l))
        scale!!(ξ_l, geo_l, -s)
        scale!!(ξ_a, geo_a, -s)
        y_l = point(geo_l, Y, Xoshiro(31))
        y_a = point(geo_a, Y, Xoshiro(31))
        _, step_l = retract!!(y_l, geo_l, pt_l, ξ_l, T(0.25))
        _, step_a = retract!!(y_a, geo_a, pt_a, ξ_a, T(0.25))
        out_l, out_a = MT(similar(Y.A)), MT(similar(Y.A))
        solution!!(out_l, geo_l, y_l)
        solution!!(out_a, geo_a, y_a)
        @test norm(out_l.A - out_a.A) ≤ 100 * eps(T)
        transport!!(η_l, geo_l, pt_l, step_l, y_l)
        transport!!(η_a, geo_a, pt_a, step_a, y_a)
        G3 = g_obj(out_l.A)
        ζ_l = gradient_rep!!(zero_vector(geo_l, y_l), geo_l, y_l, G3)
        ζ_a = gradient_rep!!(zero_vector(geo_a, y_a), geo_a, y_a, G3)
        @test isapprox(inner(geo_l, y_l, η_l, ζ_l), inner(geo_a, y_a, η_a, ζ_a);
            rtol = 100 * eps(T), atol = 100 * eps(T))
    end
end

@testset "Host allocations: drift and _dense_skew! on LiftVector, $T" for T in REAL_ELTYPES
    Y = rand(Xoshiro(41), StiefelManifold{T}, 6, 3)
    for rep in (Lift(; retraction = Cayley()), Ambient())
        geo = geometry(Y, rep)
        pt = point(geo, Y, Xoshiro(41))
        @test min_allocated(drift, geo, pt) == 0
    end
    # `_dense_skew!` on `LiftVector`'s `SubArray` `SkewSymMatrix` allocates 0 bytes on CPU
    geo_l = geometry(Y, Lift(; retraction = Cayley()))
    pt_l = point(geo_l, Y, Xoshiro(41))
    ξ_l = gradient_rep!!(zero_vector(geo_l, pt_l), geo_l, pt_l, T.(randn(Xoshiro(42), 6, 3)))
    @test ξ_l.D.A.S isa SubArray{T, 1, Vector{T}}
    if Base.JLOptions().check_bounds != 1
        # skipped where a run forces --check-bounds=yes
        @test min_allocated(_dense_skew!, geo_l.ws.A_mat, ξ_l.D.A, geo_l.ws.unit) == 0
    end
    @test min_allocated(collect, T[1, 2]) > 0
end

@testset "Host _dense_skew! broadcast path on SubArray SkewSymMatrix (BigFloat)" begin
    # The fallback `mul!` routes through KernelAbstractions CPU kernels which reject `BigFloat`;
    # the host broadcast method handles `SubArray`-backed `SkewSymMatrix` directly.
    v_big = BigFloat[1, -2, 3]
    A_big = SkewSymMatrix(view(v_big, 1:3), 3)
    C_big = zeros(BigFloat, 3, 3)
    u_big = Matrix{BigFloat}(I, 3, 3)
    _dense_skew!(C_big, A_big, u_big)
    @test C_big == Matrix(A_big)
end

@testset "TreeGeometry: nested NetworkParameters, key-order pairing, $T" for T in REAL_ELTYPES
    rng = Xoshiro(51)
    Y = rand(rng, StiefelManifold{T}, 6, 3)
    Z = rand(rng, GrassmannManifold{T}, 5, 2)
    W = T.(randn(rng, 4, 3))
    v = T.(randn(rng, 3))
    ps = NetworkParameters((layer1 = (Y = Y, Z = Z), layer2 = (W = W, v = v)))

    @testset "$rep" for rep in (Lift(; retraction = Cayley()), Lift(;
        retraction = Geodesic()),
        Ambient(; metric = CanonicalMetric(), transport = RotationTransport()),
        Ambient(; metric = CanonicalMetric(), transport = ProjectionTransport()))
        geo = geometry(ps, rep)
        pt = point(geo, ps, Xoshiro(52))
        geo_Y = geometry(Y, rep)
        geo_Z = geometry(Z, rep)
        geo_W = geometry(W, rep)
        geo_v = geometry(v, rep)

        @test keeps_inner(geo) === (rep isa Lift || rep.transport isa RotationTransport)

        GY = T.(randn(rng, 6, 3))
        GZ = T.(randn(rng, 5, 2))
        GW = T.(randn(rng, 4, 3))
        Gv = T.(randn(rng, 3))
        G_canon = NetworkParameters((layer1 = (Y = GY, Z = GZ), layer2 = (W = GW, v = Gv)))
        # Swapped key order at both top level and nested level
        G_swapped = NetworkParameters((
            layer2 = (v = Gv, W = GW), layer1 = (Z = GZ, Y = GY)))

        ξ1 = gradient_rep!!(zero_vector(geo, pt), geo, pt, G_canon)
        ξ2 = gradient_rep!!(zero_vector(geo, pt), geo, pt, G_swapped)
        @test inner(geo, pt, ξ1, ξ1) ≈ inner(geo, pt, ξ2, ξ2) rtol = 8 * eps(T)
        # Compare against leaf-wise operations
        ξY = gradient_rep!!(zero_vector(geo_Y, pt.layer1.Y), geo_Y, pt.layer1.Y, GY)
        ξZ = gradient_rep!!(zero_vector(geo_Z, pt.layer1.Z), geo_Z, pt.layer1.Z, GZ)
        ξW = gradient_rep!!(zero_vector(geo_W, pt.layer2.W), geo_W, pt.layer2.W, GW)
        ξv = gradient_rep!!(zero_vector(geo_v, pt.layer2.v), geo_v, pt.layer2.v, Gv)
        leaf_inner = inner(geo_Y, pt.layer1.Y, ξY, ξY) +
                     inner(geo_Z, pt.layer1.Z, ξZ, ξZ) +
                     inner(geo_W, pt.layer2.W, ξW, ξW) +
                     inner(geo_v, pt.layer2.v, ξv, ξv)
        @test inner(geo, pt, ξ1, ξ1) ≈ leaf_inner rtol = 32 * eps(T)
        @test riemannian_norm(geo, pt, ξ1) ≈ sqrt(leaf_inner) rtol = 32 * eps(T)

        # Swapped-order tangent vector in inner, axpby!!, copy!!
        ξ_swapped = (layer2 = (v = ξ2.layer2.v, W = ξ2.layer2.W),
            layer1 = (Z = ξ2.layer1.Z, Y = ξ2.layer1.Y))
        @test inner(geo, pt, ξ1, ξ_swapped) ≈ leaf_inner rtol = 32 * eps(T)
        z = zero_vector(geo, pt)
        @test copy!!(z, geo, ξ_swapped) === z
        @test inner(geo, pt, z, z) ≈ leaf_inner rtol = 32 * eps(T)
        axpby!!(z, geo, T(2), ξ_swapped, T(-1))
        @test inner(geo, pt, z, z) ≈ leaf_inner rtol = 32 * eps(T)

        # αmax is minimum over leaves
        expected_αmax = min(αmax(geo_Y, pt.layer1.Y, ξY), αmax(geo_Z, pt.layer1.Z, ξZ),
            αmax(geo_W, pt.layer2.W, ξW), αmax(geo_v, pt.layer2.v, ξv))
        @test αmax(geo, pt, ξ1) ≈ expected_αmax rtol = 8 * eps(T)

        # `drift` is the maximum (not sum, not zero) over leaves
        Y_d = StiefelManifold(Y.A .+ T(1e-3) .* T.(randn(rng, 6, 3)))
        Z_d = GrassmannManifold(Z.A .+ T(3e-3) .* T.(randn(rng, 5, 2)))
        ps_d = NetworkParameters((layer1 = (Y = Y_d, Z = Z_d), layer2 = (W = W, v = v)))
        pt_d = point(geo, ps_d, Xoshiro(53))
        dY = norm(Y_d.A' * Y_d.A - I)
        dZ = norm(Z_d.A' * Z_d.A - I)
        @test dY > T(1e-4) && dZ > T(1e-4) && abs(dZ - dY) > T(1e-4)
        @test drift(geo, pt_d) ≈ max(dY, dZ) rtol = 16 * eps(T)
        @test abs(drift(geo, pt_d) - (dY + dZ)) > T(1e-4)

        # Retract, slope, transport on tree
        ξ_step = copy!!(zero_vector(geo, pt), geo, ξ1)
        scale!!(ξ_step, geo, -one(T) / riemannian_norm(geo, pt, ξ1))
        y_pt = point(geo, ps, Xoshiro(52))
        _, step = retract!!(y_pt, geo, pt, ξ_step, T(0.2))
        sl = slope(geo, pt, ξ_step, T(0.2), y_pt, G_swapped)
        # Leaf-wise slope matches tree slope
        sl_expected = slope(
                          geo_Y, pt.layer1.Y, ξ_step.layer1.Y, T(0.2), y_pt.layer1.Y, GY) +
                      slope(
                          geo_Z, pt.layer1.Z, ξ_step.layer1.Z, T(0.2), y_pt.layer1.Z, GZ) +
                      slope(
                          geo_W, pt.layer2.W, ξ_step.layer2.W, T(0.2), y_pt.layer2.W, GW) +
                      slope(geo_v, pt.layer2.v, ξ_step.layer2.v, T(0.2), y_pt.layer2.v, Gv)
        @test sl ≈ sl_expected rtol = 32 * eps(T)
        η_t = copy!!(zero_vector(geo, pt), geo, ξ1)
        @test transport!!(η_t, geo, pt, step, y_pt) === η_t
        if keeps_inner(geo)
            @test inner(geo, y_pt, η_t, η_t) ≈ inner(geo, pt, ξ1, ξ1) rtol = 100 * eps(T)
        end

        # reorthonormalize!! on tree: succeeds when valid, atomic failure when one leaf is rank-deficient
        @test reorthonormalize!!(pt_d, geo) === pt_d
        @test drift(geo, pt_d) ≤ 100 * eps(T)
        ps_bad = NetworkParameters((
            layer1 = (Y = Y_d, Z = GrassmannManifold(zeros(T, 5, 2))),
            layer2 = (W = W, v = v)))
        pt_bad = point(geo, ps_bad, Xoshiro(54))
        Y_before = copy(rep isa Lift ? pt_bad.layer1.Y.Y.A : pt_bad.layer1.Y.A)
        @test reorthonormalize!!(pt_bad, geo) === nothing
        Y_after = rep isa Lift ? pt_bad.layer1.Y.Y.A : pt_bad.layer1.Y.A
        @test Y_after == Y_before

        # Mismatched tree keys / layouts throw ArgumentError
        G_missing = NetworkParameters((layer1 = (Y = GY, Z = GZ),))
        G_extra = NetworkParameters((layer1 = (Y = GY, Z = GZ),
            layer2 = (W = GW, v = Gv, extra = zeros(T, 2))))
        G_wrong_key = NetworkParameters((layer1 = (Y = GY, Z = GZ),
            layer2 = (W = GW, u = Gv)))
        G_flat = NetworkParameters((Y = GY, Z = GZ, W = GW, v = Gv))
        for bad_G in (G_missing, G_extra, G_wrong_key, G_flat)
            @test_throws r"^ArgumentError: tree keys" check_gradient(geo, pt, bad_G)
            @test_throws r"^ArgumentError: tree keys" gradient_rep!!(
                zero_vector(geo, pt), geo, pt, bad_G)
        end
    end
end

@testset "Underflow/overflow-free riemannian_norm, $T" for T in REAL_ELTYPES
    rng = Xoshiro(61)
    Y = rand(rng, StiefelManifold{T}, 6, 3)
    Z = rand(rng, GrassmannManifold{T}, 6, 3)
    v = T[1, -2, 3]
    ps = NetworkParameters((Y = Y, Z = Z, v = v))

    tiny = sqrt(floatmin(T)) / T(2)^30
    @test iszero(tiny^2)
    scales = (zero(T), tiny, T(3e-4), one(T), T(3e4))

    cases = (
        ("Vector", v, Lift(), T[3, 4, -5]),
        ("Stiefel Lift", Y, Lift(), T.(randn(rng, 6, 3))),
        ("Stiefel Ambient Canonical", Y, Ambient(; metric = CanonicalMetric()),
            T.(randn(rng, 6, 3))),
        ("Stiefel Ambient Euclidean", Y, Ambient(; metric = EuclideanMetric()),
            T.(randn(rng, 6, 3))),
        ("Grassmann Lift", Z, Lift(), T.(randn(rng, 6, 3))),
        ("Grassmann Ambient", Z, Ambient(; metric = CanonicalMetric()),
            T.(randn(rng, 6, 3))),
        ("Tree Lift", ps, Lift(),
            NetworkParameters((Y = T.(randn(rng, 6, 3)), Z = T.(randn(rng, 6, 3)),
                v = T[1, -2, 3]))),
        ("Tree Ambient", ps, Ambient(; metric = CanonicalMetric()),
            NetworkParameters((Y = T.(randn(rng, 6, 3)), Z = T.(randn(rng, 6, 3)),
                v = T[1, -2, 3])))
    )

    @testset "$name" for (name, x₀, rep, G_unit) in cases
        geo = geometry(x₀, rep)
        pt = point(geo, x₀, Xoshiro(62))
        ξ_unit = gradient_rep!!(zero_vector(geo, pt), geo, pt, G_unit)
        n_unit = riemannian_norm(geo, pt, ξ_unit)
        @test isfinite(n_unit) && n_unit > zero(T)
        @test n_unit ≈ sqrt(inner(geo, pt, ξ_unit, ξ_unit)) rtol = 16 * eps(T)

        for s in scales
            ξ_s = copy!!(zero_vector(geo, pt), geo, ξ_unit)
            scale!!(ξ_s, geo, s)
            ns = riemannian_norm(geo, pt, ξ_s)
            @test ns isa T
            if iszero(s)
                @test ns === zero(T)
            else
                @test isfinite(ns) && ns > zero(T)
                @test ns ≈ s * n_unit rtol = 32 * eps(T)
            end
        end

        for bad in (T(NaN), T(Inf), -T(Inf))
            ξ_b = copy!!(zero_vector(geo, pt), geo, ξ_unit)
            scale!!(ξ_b, geo, bad)
            nb = riemannian_norm(geo, pt, ξ_b)
            if isnan(bad)
                @test isnan(nb)
            else
                @test isinf(nb)
            end
        end
    end
end

@testset "JLArray geometry under allowscalar(false), $T" for T in REAL_ELTYPES
    rng = Xoshiro(71)
    Y_h = rand(rng, StiefelManifold{T}, 6, 3)
    Z_h = rand(rng, GrassmannManifold{T}, 5, 2)
    v_h = T[1, -2, 3]
    GY_h = T.(randn(rng, 6, 3))
    GZ_h = T.(randn(rng, 5, 2))
    Gv_h = T[2, 1, -1]

    Y_d = StiefelManifold(JLArray(copy(Y_h.A)))
    Z_d = GrassmannManifold(JLArray(copy(Z_h.A)))
    v_d = JLArray(copy(v_h))
    ps_d = NetworkParameters((Y = Y_d, Z = Z_d, v = v_d))
    G_d = NetworkParameters((Y = JLArray(copy(GY_h)), Z = JLArray(copy(GZ_h)),
        v = JLArray(copy(Gv_h))))

    rep = Lift(; retraction = Geodesic())
    jl_backend = get_backend(v_d)

    for (x_d, G_leaf) in ((Y_d, JLArray(copy(GY_h))), (Z_d, JLArray(copy(GZ_h))))
        geo = geometry(x_d, rep)
        @test get_backend(geo.S) == jl_backend
        pt = point(geo, x_d, Xoshiro(72))
        ξ = zero_vector(geo, pt)
        @test get_backend(ξ.v) == jl_backend
        gradient_rep!!(ξ, geo, pt, G_leaf)
        @test get_backend(ξ.v) == jl_backend
        n = riemannian_norm(geo, pt, ξ)
        @test n isa T && isfinite(n) && n > zero(T)
        y = point(geo, x_d, Xoshiro(72))
        retract!!(y, geo, pt, ξ, T(-0.1))
        @test get_backend(y.Y.A) == jl_backend
        @test drift(geo, y) ≤ 100 * eps(T)
        sl = slope(geo, pt, ξ, T(-0.1), y, G_leaf)
        @test sl isa T && isfinite(sl)
        @test reorthonormalize!!(y, geo) === y
        @test drift(geo, y) ≤ 100 * eps(T)
    end

    geo_t = geometry(ps_d, rep)
    pt_t = point(geo_t, ps_d, Xoshiro(73))
    ξ_t = gradient_rep!!(zero_vector(geo_t, pt_t), geo_t, pt_t, G_d)
    @test get_backend(ξ_t.Y.v) == jl_backend
    @test get_backend(ξ_t.Z.v) == jl_backend
    @test get_backend(ξ_t.v) == jl_backend
    y_t = point(geo_t, ps_d, Xoshiro(73))
    retract!!(y_t, geo_t, pt_t, ξ_t, T(-0.1))
    @test drift(geo_t, y_t) ≤ 100 * eps(T)
    @test reorthonormalize!!(y_t, geo_t) === y_t
    @test drift(geo_t, y_t) ≤ 100 * eps(T)
end

@testset "Zero-dimensional Lift spaces and non-finite Euclidean gradients, $T" for T in REAL_ELTYPES
    for (Y, rep) in (
        (StiefelManifold(T[1;;]), Lift(; retraction = Cayley())),
        (StiefelManifold(T[1;;]), Lift(; retraction = Geodesic())),
        (StiefelManifold(T[1;;]), Ambient()),
        (GrassmannManifold(T[1;;]), Lift(; retraction = Cayley())),
        (GrassmannManifold(T[1 0; 0 1]), Lift(; retraction = Geodesic())),
        (GrassmannManifold(T[1 0; 0 1]), Ambient()))
        geo = geometry(Y, rep)
        pt = point(geo, Y, Xoshiro(81))
        ξ = zero_vector(geo, pt)
        G_fin = fill(one(T), size(Y))
        @test GeometricOptimizers._riemannian_gradient_norm(geo, pt, G_fin) === zero(T)
        @test slope(geo, pt, ξ, zero(T), pt, G_fin) === zero(T)
        for bad in (T(NaN), T(Inf), -T(Inf))
            G_bad = fill(one(T), size(Y))
            G_bad[1, 1] = bad
            @test isnan(GeometricOptimizers._riemannian_gradient_norm(geo, pt, G_bad))
            @test isnan(slope(geo, pt, ξ, zero(T), pt, G_bad))
        end
    end
end

@testset "_alloc_point_like on LiftGeometry avoids Cholesky-QR2, $T" for T in REAL_ELTYPES
    for (MT, N, n) in (
        (StiefelManifold, 6, 3), (StiefelManifold, 4, 4), (GrassmannManifold, 6, 3))
        Y = rand(Xoshiro(91 + N + n), MT{T}, N, n)
        geo = geometry(Y, Lift(; retraction = Cayley()))
        pt = point(geo, Y, Xoshiro(92))

        Random.seed!(909)
        ref_draws = (rand(), rand())
        Random.seed!(909)
        pt_copy = GeometricOptimizers._alloc_point_like(geo, pt)
        @test (rand(), rand()) == ref_draws
        @test typeof(pt_copy) === typeof(pt)
        @test pt_copy.Y.A == pt.Y.A && pt_copy.λ == pt.λ
        @test pt_copy.Y.A !== pt.Y.A && pt_copy.λ !== pt.λ

        # Non-finite point copies cleanly without invoking orthonormalisation
        Y_nan = MT(fill(T(NaN), N, n))
        pt_nan = point(geo, Y_nan, Xoshiro(93))
        @test typeof(pt_nan) === typeof(pt)
        @test all(isnan, pt_nan.Y.A)
        @test isempty(pt_nan.λ) || all(isnan, pt_nan.λ)
        pt_nan_copy = GeometricOptimizers._alloc_point_like(geo, pt_nan)
        @test typeof(pt_nan_copy) === typeof(pt_nan)
        @test all(isnan, pt_nan_copy.Y.A)
        @test isempty(pt_nan_copy.λ) || all(isnan, pt_nan_copy.λ)
    end

    # Allocation stays near the raw Y + λ payload (far below a Cholesky-QR2 GlobalSection build)
    Y20 = rand(Xoshiro(94), StiefelManifold{T}, 20, 4)
    geo20 = geometry(Y20, Lift())
    pt20 = point(geo20, Y20, Xoshiro(95))
    payload = sizeof(pt20.Y.A) + sizeof(pt20.λ)
    alloc_like = min_allocated(GeometricOptimizers._alloc_point_like, geo20, pt20)
    alloc_sec = min_allocated(GlobalSection, Xoshiro(0), Y20)
    @test alloc_like < 2 * payload + 512
    @test alloc_like < alloc_sec ÷ 4

    # Also works on JLArray with scalar indexing forbidden
    Y_jl = StiefelManifold(JLArray(copy(rand(Xoshiro(96), StiefelManifold{T}, 6, 3).A)))
    geo_jl = geometry(Y_jl, Lift(; retraction = Geodesic()))
    pt_jl = point(geo_jl, Y_jl, Xoshiro(97))
    pt_jl_copy = GeometricOptimizers._alloc_point_like(geo_jl, pt_jl)
    @test typeof(pt_jl_copy) === typeof(pt_jl)
    @test Array(pt_jl_copy.Y.A) == Array(pt_jl.Y.A)
    @test Array(pt_jl_copy.λ) == Array(pt_jl.λ)
end

@testset "AmbientStep stays valid across gradient_rep!! and inner before transport!!, $T" for T in REAL_ELTYPES
    rng = Xoshiro(101)
    for (MT, metrics) in (
        (StiefelManifold, (CanonicalMetric(), EuclideanMetric())),
        (GrassmannManifold, (CanonicalMetric(),))
    )
        Y = rand(rng, MT{T}, 6, 3)
        G1 = T.(randn(rng, 6, 3))
        G2 = T.(randn(rng, 6, 3))
        G3 = T.(randn(rng, 6, 3))
        for m in metrics,
            tr in (RotationTransport(), ProjectionTransport(),
                DifferentiatedCayleyTransport())

            geo = geometry(Y, Ambient(; metric = m, transport = tr))
            pt = point(geo, Y, Xoshiro(102))
            ξ = gradient_rep!!(zero_vector(geo, pt), geo, pt, G1)
            η = gradient_rep!!(zero_vector(geo, pt), geo, pt, G2)
            scale!!(ξ, geo, -one(T) / max(one(T), riemannian_norm(geo, pt, ξ)))
            y_pt = point(geo, Y, Xoshiro(102))
            _, step = retract!!(y_pt, geo, pt, ξ, T(0.25))

            # Immediate transport reference
            η_imm = copy!!(zero_vector(geo, pt), geo, η)
            transport!!(η_imm, geo, pt, step, y_pt)

            # Interleaved gradient_rep!! and inner both reuse geo.ws.A (and geo.ws.Y_out / U_Ξ)
            ζ = gradient_rep!!(zero_vector(geo, y_pt), geo, y_pt, G3)
            val = inner(geo, y_pt, ζ, η_imm)
            @test isfinite(val)

            # Subsequent transport!! with the same step still matches immediate and direct reference
            η_after = copy!!(zero_vector(geo, pt), geo, η)
            transport!!(η_after, geo, pt, step, y_pt)
            ref_t = transport(y_pt, pt, T(0.25) .* ξ, η, tr)
            @test norm(η_after - η_imm) ≤ 100 * eps(T) * max(one(T), norm(η_imm))
            @test norm(η_after - ref_t) ≤ 100 * eps(T) * max(one(T), norm(ref_t))
        end
    end
end

@testset "Cayley retract!! and slope guard huge and non-finite directions, $T" for T in REAL_ELTYPES
    rng = Xoshiro(111)
    huge = T === Float32 ? T(1e20) : T(1e160)
    for MT in (StiefelManifold, GrassmannManifold)
        Y = rand(rng, MT{T}, 6, 3)
        G = T.(randn(rng, 6, 3))
        reps = (
            Lift(; retraction = Cayley()),
            Ambient(; metric = CanonicalMetric(), transport = RotationTransport()),
            Ambient(; metric = CanonicalMetric(), transport = ProjectionTransport()),
            Ambient(; metric = CanonicalMetric(),
                transport = DifferentiatedCayleyTransport())
        )
        for rep in reps
            geo = geometry(Y, rep)
            pt = point(geo, Y, Xoshiro(112))
            ξ = gradient_rep!!(zero_vector(geo, pt), geo, pt, G)
            y = point(geo, Y, Xoshiro(112))

            # Huge finite direction with α = 1
            ξ_huge = copy!!(zero_vector(geo, pt), geo, ξ)
            scale!!(ξ_huge, geo, huge)
            y_ret, step = retract!!(y, geo, pt, ξ_huge, one(T))
            @test y_ret === y
            y_mat = rep isa Lift ? y.Y.A : y.A
            @test all(isnan, y_mat)
            if rep isa Lift && !isempty(y.λ)
                @test all(isnan, y.λ)
            end
            η_tr = copy!!(zero_vector(geo, pt), geo, ξ)
            @test transport!!(η_tr, geo, pt, step, y) === η_tr
            sl_huge = slope(geo, pt, ξ_huge, one(T), pt, G)
            @test sl_huge isa T && isnan(sl_huge)

            # Non-finite α and non-finite ξ
            for bad in (T(NaN), T(Inf), -T(Inf))
                y_ret2, step2 = retract!!(y, geo, pt, ξ, bad)
                @test y_ret2 === y
                @test all(isnan, rep isa Lift ? y.Y.A : y.A)
                η_tr2 = copy!!(zero_vector(geo, pt), geo, ξ)
                @test transport!!(η_tr2, geo, pt, step2, y) === η_tr2
                sl_bad_α = slope(geo, pt, ξ, bad, pt, G)
                @test sl_bad_α isa T && isnan(sl_bad_α)

                ξ_bad = copy!!(zero_vector(geo, pt), geo, ξ)
                scale!!(ξ_bad, geo, bad)
                y_ret3, step3 = retract!!(y, geo, pt, ξ_bad, one(T))
                @test y_ret3 === y
                @test all(isnan, rep isa Lift ? y.Y.A : y.A)
                η_tr3 = copy!!(zero_vector(geo, pt), geo, ξ)
                @test transport!!(η_tr3, geo, pt, step3, y) === η_tr3
                sl_bad_ξ = slope(geo, pt, ξ_bad, one(T), pt, G)
                @test sl_bad_ξ isa T && isnan(sl_bad_ξ)
            end
        end
    end

    # Extreme finite Cayley steps on Lift(; retraction = Cayley()) (skew-only A swamping the
    # identity block) never throw SingularException and return either all-NaN (when getrf!
    # reports a zero pivot) or all-finite values (when getrf! succeeds), never partial/mixed
    # Inf; normal host retract!! and slope allocate 0 bytes.
    s_sing = T === Float32 ? T(1e10) : T(1e75)
    for (N, n) in ((6, 3), (4, 3), (3, 3))
        Y_id = StiefelManifold(Matrix{T}(I, N, n))
        geo_l = geometry(Y_id, Lift(; retraction = Cayley()))
        pt_l = point(geo_l, Y_id, Xoshiro(113))
        ξ_skew = zero_vector(geo_l, pt_l)
        ξ_skew.D.A.S .= one(T)
        ξ_scaled = copy!!(zero_vector(geo_l, pt_l), geo_l, ξ_skew)
        scale!!(ξ_scaled, geo_l, s_sing)
        G_id = copy(Y_id.A)

        y_l = point(geo_l, Y_id, Xoshiro(113))
        retract!!(y_l, geo_l, pt_l, ξ_skew, s_sing)
        @test (all(isnan, y_l.Y.A) && all(isnan, y_l.λ)) ||
              (all(isfinite, y_l.Y.A) && all(isfinite, y_l.λ))

        y_l2 = point(geo_l, Y_id, Xoshiro(113))
        retract!!(y_l2, geo_l, pt_l, ξ_scaled, one(T))
        @test (all(isnan, y_l2.Y.A) && all(isnan, y_l2.λ)) ||
              (all(isfinite, y_l2.Y.A) && all(isfinite, y_l2.λ))

        sl_s1 = slope(geo_l, pt_l, ξ_skew, s_sing, pt_l, G_id)
        sl_s2 = slope(geo_l, pt_l, ξ_scaled, one(T), pt_l, G_id)
        @test sl_s1 isa T && (isnan(sl_s1) || isfinite(sl_s1))
        @test sl_s2 isa T && (isnan(sl_s2) || isfinite(sl_s2))

        G_n = T.(randn(Xoshiro(114 + N), N, n))
        ξ_n = gradient_rep!!(zero_vector(geo_l, pt_l), geo_l, pt_l, G_n)
        y_n = point(geo_l, Y_id, Xoshiro(113))
        @test min_allocated(retract!!, y_n, geo_l, pt_l, ξ_n, T(0.25)) == 0
        @test min_allocated(slope, geo_l, pt_l, ξ_n, T(0.25), y_n, G_n) == 0
    end

    # Deterministic platform-independent check of `_checked_lu_solve!`: identically singular
    # and non-finite matrices return `false` without throwing `SingularException` or
    # `ArgumentError`, while non-singular matrices return `true` and solve `rhs` in place.
    for n in (2, 3)
        m = 2n
        ipiv = zeros(BlasInt, m)
        rhs0 = reshape(T.(collect(1:(m * n))), m, n)

        @test !_checked_lu_solve!(zeros(T, m, m), ipiv, copy(rhs0))

        M_rank1 = [T(j) for _ in 1:m, j in 1:m]
        @test !_checked_lu_solve!(M_rank1, ipiv, copy(rhs0))

        M_inf = Matrix{T}(I, m, m)
        M_inf[1, 1] = T(Inf)
        @test !_checked_lu_solve!(M_inf, ipiv, copy(rhs0))

        M_nan = Matrix{T}(I, m, m)
        M_nan[1, 1] = T(NaN)
        @test !_checked_lu_solve!(M_nan, ipiv, copy(rhs0))

        rhs_ok = copy(rhs0)
        @test _checked_lu_solve!(Matrix{T}(I, m, m), ipiv, rhs_ok)
        @test rhs_ok == rhs0

        rhs_scaled = copy(rhs0)
        @test _checked_lu_solve!(T(2) * Matrix{T}(I, m, m), ipiv, rhs_scaled)
        @test rhs_scaled == rhs0 ./ T(2)
    end

    # Singular finite Cayley Lift on BigFloat exercises the generic `lu!(; check = false)` fallback
    if T === Float64
        Y_bf_id = StiefelManifold(Matrix{BigFloat}(I, 4, 3))
        geo_bf_l = geometry(Y_bf_id, Lift(; retraction = Cayley()))
        pt_bf_l = point(geo_bf_l, Y_bf_id, Xoshiro(115))
        ξ_bf_s = zero_vector(geo_bf_l, pt_bf_l)
        ξ_bf_s.D.A.S .= one(BigFloat)
        s_bf = BigFloat(10)^100
        y_bf_l = point(geo_bf_l, Y_bf_id, Xoshiro(115))
        retract!!(y_bf_l, geo_bf_l, pt_bf_l, ξ_bf_s, s_bf)
        @test all(isnan, y_bf_l.Y.A)
        @test all(isnan, y_bf_l.λ)
        # Grassmann BigFloat singular slope also exercises generic `_checked_cayley_differential!`
        Y_bf_g = GrassmannManifold(Matrix{BigFloat}(I, 4, 2))
        geo_bf_g = geometry(Y_bf_g, Lift(; retraction = Cayley()))
        pt_bf_g = point(geo_bf_g, Y_bf_g, Xoshiro(116))
        ξ_bf_g = zero_vector(geo_bf_g, pt_bf_g)
        ξ_bf_g.D.B .= one(BigFloat)
        y_bf_g = point(geo_bf_g, Y_bf_g, Xoshiro(116))
        retract!!(y_bf_g, geo_bf_g, pt_bf_g, ξ_bf_g, BigFloat(0.1))
        sl_bf_g = slope(geo_bf_g, pt_bf_g, ξ_bf_g, BigFloat(0.1), y_bf_g, copy(Y_bf_g.A))
        @test sl_bf_g isa BigFloat && isfinite(sl_bf_g)
    end
end

# A retraction and an exponential with no checks of their own, whose overflow reaches one column only.
struct _SquaringRetraction <: GeometricOptimizers.AbstractRetraction end
function GeometricOptimizers.retraction(
        ::_SquaringRetraction, B::GeometricOptimizers.AbstractLieAlgHorMatrix)
    Y = GeometricOptimizers.geodesic(zero(B))
    Y.A[1, 1] += sum(abs2, B.B)
    Y
end
struct _HugeExponential <: GeometricOptimizers.AbstractExponentialAlgorithm end
function GeometricOptimizers.𝔄(X::AbstractMatrix, ::_HugeExponential)
    W = zero(X)
    W[1, 1] = iszero(X[end, 1]) ? 0 : floatmax(eltype(X))
    W
end

@testset "Geodesic retract!! gives NaN where the exponential overflows, $T" for T in REAL_ELTYPES
    algorithms = (ScaledSquaring(), NativePade(), AugmentedPade(), TaylorSeries(),
        ProjectedSkew())
    decades = T === Float32 ? (-4:2:38) : (-32:16:304)
    # with the scales around `floatmax` and its square root, where a linear and a quadratic argument have
    # finite entries whose sums overflow
    scales = (T(10) .^ decades..., (T.(2.0 .^ (-4:4)) .* sqrt(floatmax(T)))...,
        (floatmax(T) ./ (16, 8, 6, 5, 4, 2, 1))...)
    for MT in (StiefelManifold, GrassmannManifold), n in (3, 6), algorithm in algorithms
        Y = rand(Xoshiro(121), MT{T}, 7, n)
        geo = geometry(Y, Lift(; retraction = Geodesic(algorithm)))
        pt = point(geo, Y, Xoshiro(122))
        ξ = zero_vector(geo, pt)
        # entries of modulus 1, so that the scale is that of every entry of the lift
        ξ.v .= ifelse.(isodd.(eachindex(ξ.v)), one(T), -one(T))
        y = point(geo, Y, Xoshiro(122))
        for s in scales
            @test retract!!(y, geo, pt, ξ, s) === (y, nothing)
            bad = all(isnan, y.Y.A) && all(isnan, y.λ)
            @test bad || (all(isfinite, y.Y.A) && all(isfinite, y.λ))
            # the argument of `ProjectedSkew` is linear in the lift, that of the others quadratic
            if algorithm isa ProjectedSkew
                s ≤ floatmax(T) / 1024 && @test !bad
            else
                s ≥ 4 * sqrt(floatmax(T)) && @test bad
            end
        end
        for bad in (T(NaN), T(Inf), -T(Inf))
            retract!!(y, geo, pt, ξ, bad)
            @test all(isnan, y.Y.A) && all(isnan, y.λ)
        end
        # one entry of the point or of its complement that is not finite
        for entries in (pt.Y.A, pt.λ)
            kept = entries[1, 1]
            entries[1, 1] = T(NaN)
            retract!!(y, geo, pt, ξ, one(T))
            @test all(isnan, y.Y.A) && all(isnan, y.λ)
            entries[1, 1] = kept
        end
    end
    Y = rand(Xoshiro(121), StiefelManifold{T}, 7, 3)
    geo = geometry(Y, Lift(; retraction = Geodesic()))
    pt = point(geo, Y, Xoshiro(122))
    ξ = gradient_rep!!(zero_vector(geo, pt), geo, pt, T.(randn(Xoshiro(123), 7, 3)))
    @test min_allocated(retract!!, point(geo, Y, Xoshiro(122)), geo, pt, ξ, T(0.25)) == 0
end

@testset "Lift retract!! gives NaN for a matrix that is finite in part, $T" for T in REAL_ELTYPES
    Y = rand(Xoshiro(121), StiefelManifold{T}, 7, 3)
    for (retraction, α) in ((_SquaringRetraction(), sqrt(floatmax(T))),
        (Geodesic(_HugeExponential()), one(T)))
        geo = geometry(Y, Lift(; retraction))
        pt = point(geo, Y, Xoshiro(122))
        y = point(geo, Y, Xoshiro(122))
        ξ = zero_vector(geo, pt)
        retract!!(y, geo, pt, ξ, one(T))
        @test y.Y.A == pt.Y.A && y.λ == pt.λ
        ξ.D.B .= 2
        retract!!(y, geo, pt, ξ, α)
        @test all(isnan, y.Y.A) && all(isnan, y.λ)
        # the matrix of `_SquaringRetraction` does not show this entry
        fill!(ξ.v, zero(T))
        ξ.D.A.S[1] = T(NaN)
        retract!!(y, geo, pt, ξ, one(T))
        @test all(isnan, y.Y.A) && all(isnan, y.λ)
    end
    # a lift without coordinates
    for retraction in (Cayley(), Geodesic())
        Y₁ = StiefelManifold(T[1;;])
        geo = geometry(Y₁, Lift(; retraction))
        pt = point(geo, Y₁, Xoshiro(122))
        y = point(geo, Y₁, Xoshiro(122))
        retract!!(y, geo, pt, zero_vector(geo, pt), one(T))
        @test y.Y.A == T[1;;]
        retract!!(y, geo, pt, zero_vector(geo, pt), T(NaN))
        @test all(isnan, y.Y.A)
    end
end

@testset "BigFloat LiftGeometry on StiefelManifold" begin
    rng = Xoshiro(121)
    for (N, n) in ((4, 2), (3, 3))
        Y_bf = StiefelManifold(Matrix{BigFloat}(I, N, n))
        G_bf = BigFloat.(randn(rng, N, n))
        for rep in (Lift(; retraction = Cayley()), Lift(; retraction = Geodesic()))
            geo = geometry(Y_bf, rep)
            pt = point(geo, Y_bf, Xoshiro(122))
            out = StiefelManifold(similar(Y_bf.A))
            @test solution!!(out, geo, pt) === out && out.A == Y_bf.A
            ξ = gradient_rep!!(zero_vector(geo, pt), geo, pt, G_bf)
            nrm = riemannian_norm(geo, pt, ξ)
            @test nrm isa BigFloat && isfinite(nrm) && nrm > zero(BigFloat)
            y = point(geo, Y_bf, Xoshiro(122))
            retract!!(y, geo, pt, ξ, BigFloat(0.1))
            @test y.Y.A != Y_bf.A
            d = drift(geo, y)
            @test d isa BigFloat && isfinite(d) && d < BigFloat(1e-18)
            @test reorthonormalize!!(y, geo) === y
            @test drift(geo, y) ≤ 100 * eps(BigFloat)
        end
    end
end

@testset "Scaled AmbientGeometry canonical inner and _orthonormality_drift, $T" for T in REAL_ELTYPES
    rng = Xoshiro(131)
    Y = rand(rng, StiefelManifold{T}, 6, 3)
    geo = geometry(Y, Ambient(; metric = CanonicalMetric()))
    pt = point(geo, Y, Xoshiro(132))
    ξ = gradient_rep!!(zero_vector(geo, pt), geo, pt, T.(randn(rng, 6, 3)))
    η = gradient_rep!!(zero_vector(geo, pt), geo, pt, T.(randn(rng, 6, 3)))
    ref_inner = inner(geo, pt, ξ, η)
    ref_self = inner(geo, pt, ξ, ξ)
    @test isfinite(ref_inner) && isfinite(ref_self) && ref_self > zero(T)

    # Normal-magnitude host calls allocate 0 bytes
    @test min_allocated(inner, geo, pt, ξ, ξ) == 0
    @test min_allocated(inner, geo, pt, ξ, η) == 0
    @test min_allocated(drift, geo, pt) == 0

    # High-scale canonical inner does not cancel Inf - Inf to NaN and preserves reciprocal scaling
    huge = T === Float32 ? T(1e20) : T(1e200)
    ξ_huge = huge .* ξ
    η_tiny = (one(T) / huge) .* η
    inner_huge_self = inner(geo, pt, ξ_huge, ξ_huge)
    @test isinf(inner_huge_self) && inner_huge_self > zero(T)
    @test inner(geo, pt, ξ_huge, η_tiny) ≈ ref_inner rtol = 32 * eps(T)

    # Representable mixed-scale and near-floatmax pairings are preserved by the direct fast path,
    # including zero-step slope, near-floatmax self-inner (+Inf), and NaN iterate with zero tangent.
    x_e1 = StiefelManifold(reshape(T[1, 0, 0], 3, 1))
    geo_e1 = geometry(x_e1, Ambient(; metric = CanonicalMetric()))
    big = T === Float32 ? T(1e25) : T(1e200)
    ξ_mix = reshape(T[0, big, inv(big)], 3, 1)
    η_mix = reshape(T[0, inv(big), big], 3, 1)
    @test inner(geo_e1, x_e1, ξ_mix, η_mix) ≈ T(2) rtol = 8 * eps(T)
    @test slope(geo_e1, x_e1, ξ_mix, zero(T), x_e1, η_mix) ≈ T(2) rtol = 8 * eps(T)

    hmax = T === Float32 ? T(2.5e38) : T(1.5e308)
    tiny = one(T) / (T === Float32 ? T(1e38) : T(1e308))
    ξ_hmax = reshape(T[0, hmax, hmax], 3, 1)
    η_tiny = reshape(T[0, tiny, tiny], 3, 1)
    expected_hmax_pair = T(2) * (hmax * tiny)
    @test inner(geo_e1, x_e1, ξ_hmax, η_tiny) ≈ expected_hmax_pair rtol = 8 * eps(T)
    @test slope(geo_e1, x_e1, ξ_hmax, zero(T), x_e1, η_tiny) ≈ expected_hmax_pair rtol = 8 *
                                                                                         eps(T)
    inner_hmax_self = inner(geo_e1, x_e1, ξ_hmax, ξ_hmax)
    @test isinf(inner_hmax_self) && inner_hmax_self > zero(T)

    Y_nan3 = StiefelManifold(fill(T(NaN), 3, 1))
    z3 = zeros(T, 3, 1)
    @test isnan(inner(geo_e1, Y_nan3, z3, z3))
    @test isnan(inner(geo_e1, Y_nan3, z3, η_mix))

    # Zero and non-finite inputs to canonical inner
    z = zero_vector(geo, pt)
    @test inner(geo, pt, z, η) === zero(T)
    @test inner(geo, pt, ξ, z) === zero(T)
    for bad in (T(NaN), T(Inf), -T(Inf))
        ξ_bad = copy(ξ)
        ξ_bad[1, 1] = bad
        @test isnan(inner(geo, pt, ξ_bad, η))
        @test isnan(inner(geo, pt, ξ, ξ_bad))
        @test isnan(inner(geo, pt, z, ξ_bad))
    end

    # Off-manifold 2x-scaled StiefelManifold: canonical inner stays bilinear (negative on range(Y))
    # while riemannian_norm clamps negative radicands to zero without throwing DomainError.
    Y_2x = StiefelManifold(T(2) .* Y.A)
    A_skew = T[0 1 -2; -1 0 3; 2 -3 0]
    ξ_col = Y.A * A_skew
    in_2x = inner(geo, Y_2x, ξ_col, ξ_col)
    @test isfinite(in_2x) && in_2x < zero(T)
    @test in_2x ≈ -T(dot(ξ_col, ξ_col)) rtol = 32 * eps(T)
    @test riemannian_norm(geo, Y_2x, ξ_col) === zero(T)

    # Scaled _orthonormality_drift at near-overflow finite scale and above sqrt(floatmax)
    mid = T === Float32 ? T(1.2e19) : T(6e153)
    Y_mid = StiefelManifold(mid .* Y.A)
    @test maximum(abs, Y_mid.A) > sqrt(floatmax(T) / T(size(Y_mid.A, 1))) / T(2)
    d_mid = drift(geo, Y_mid)
    @test isfinite(d_mid)
    @test d_mid ≈ sqrt(T(3)) * (mid * mid) rtol = 32 * eps(T)

    Y_orth = StiefelManifold(T[1 1; 1 -1; 0 0; 0 0] ./ sqrt(T(2)))
    geo_orth = geometry(Y_orth, Ambient(; metric = CanonicalMetric()))
    d_huge = drift(geo_orth, StiefelManifold(huge .* Y_orth.A))
    @test isinf(d_huge) && d_huge > zero(T)
    @test all(isfinite, geo_orth.S)

    Y_nan = StiefelManifold(fill(T(NaN), 6, 3))
    @test isnan(drift(geo, Y_nan))
    Y_inf = StiefelManifold(fill(T(Inf), 6, 3))
    @test isinf(drift(geo, Y_inf))

    # JLArray with allowscalar(false) at normal, near-overflow, and huge scales
    Y_jl = StiefelManifold(JLArray(copy(Y.A)))
    geo_jl = geometry(Y_jl, Ambient(; metric = CanonicalMetric()))
    ξ_jl = JLArray(copy(ξ))
    η_jl = JLArray(copy(η))
    @test inner(geo_jl, Y_jl, ξ_jl, η_jl) ≈ ref_inner rtol = 32 * eps(T)
    @test inner(geo_jl, Y_jl, huge .* ξ_jl, (one(T) / huge) .* η_jl) ≈ ref_inner rtol = 32 *
                                                                                        eps(T)
    d_jl_huge = inner(geo_jl, Y_jl, huge .* ξ_jl, huge .* ξ_jl)
    @test isinf(d_jl_huge) && d_jl_huge > zero(T)
    x_e1_jl = StiefelManifold(JLArray(copy(x_e1.A)))
    geo_e1_jl = geometry(x_e1_jl, Ambient(; metric = CanonicalMetric()))
    @test inner(geo_e1_jl, x_e1_jl, JLArray(copy(ξ_mix)), JLArray(copy(η_mix))) ≈ T(2) rtol = 32 *
                                                                                              eps(T)
    @test inner(geo_e1_jl, x_e1_jl, JLArray(copy(ξ_hmax)), JLArray(copy(η_tiny))) ≈
          expected_hmax_pair rtol = 32 * eps(T)
    d_jl_hmax = inner(geo_e1_jl, x_e1_jl, JLArray(copy(ξ_hmax)), JLArray(copy(ξ_hmax)))
    @test isinf(d_jl_hmax) && d_jl_hmax > zero(T)
    @test isnan(inner(geo_e1_jl, StiefelManifold(JLArray(copy(Y_nan3.A))),
        JLArray(copy(z3)), JLArray(copy(z3))))
    @test drift(geo_jl, Y_jl) ≤ 100 * eps(T)
    @test drift(geo_jl, StiefelManifold(mid .* Y_jl.A)) ≈ sqrt(T(3)) * (mid * mid) rtol = 32 *
                                                                                          eps(T)
    d_jl_drift_huge = drift(geo_jl, StiefelManifold(huge .* Y_jl.A))
    @test isinf(d_jl_drift_huge) && d_jl_drift_huge > zero(T)
end

@testset "Geodesic step in Ambient: closed forms, $T" for T in REAL_ELTYPES
    (; Y, ξ, η) = _rodrigues_fixture(T)
    near(a, b) = eltype(a) === T && norm(a - b) ≤ 64 * eps(T) * max(one(T), T(norm(b)))
    # `point(α)` and `transport(α)` of the fixture, at the three angles `3α` with rational values
    points = (T(π) / 6 => T[4 -8; 4 1; 7 4] ./ 9, T(π) / 3 => T[-1 -4; -4 -7; 8 -4] ./ 9,
        2 * T(π) / 3 => T[1 0; 0 1; 0 0])
    η_rotated = T[-7 -4; -7 -4; 8 -7] ./ 9

    for metric in (CanonicalMetric(), EuclideanMetric()), retraction in _geodesics(T)

        geo = geometry(Y, Ambient(; metric, retraction))
        pt = point(geo, Y)
        y = point(geo, Y)
        for (α, expected) in points
            @test first(retract!!(y, geo, pt, ξ, α)) === y
            @test near(y.A, expected)
        end
        retract!!(y, geo, pt, ξ, zero(T))
        @test y.A == Y.A
        # the length of `αξ` counts, not that of `ξ`
        for s in (T(3e-8), T(3e8))
            retract!!(y, geo, pt, s .* ξ, T(π) / 6 / s)
            @test near(y.A, last(first(points)))
        end
        # the output may be the input
        y_alias = point(geo, Y)
        retract!!(y_alias, geo, y_alias, ξ, T(π) / 6)
        @test near(y_alias.A, last(first(points)))

        _, step = retract!!(y, geo, pt, ξ, T(π) / 6)
        @test near(transport!!(copy(η), geo, pt, step, y), η_rotated)
        # `slope` and `inner` between the step and its transport leave the step as it is
        G = T[1 0; 0 0; 0 0]
        # and the slope is the one at its own `α`, zero here, not at the `α` of the step
        @test abs(slope(geo, pt, ξ, T(π) / 3, StiefelManifold(copy(last(points[2]))), G)) ≤
              64 * eps(T) * 3
        inner(geo, y, ξ, η)
        @test near(transport!!(copy(η), geo, pt, step, y), η_rotated)

        for (α, expected) in (T(π) / 6 => T(-5) / 3, T(π) / 3 => zero(T))
            retract!!(y, geo, pt, ξ, α)
            sl = slope(geo, pt, ξ, α, y, G)
            @test sl isa T && abs(sl - expected) ≤ 64 * eps(T) * 3
        end
    end

    # `n = 1` has no `A`, and `n = N` no `K`
    for retraction in _geodesics(T)
        rep = Ambient(; retraction)
        e₁ = StiefelManifold(T[1; 0; 0;;])
        y₁ = StiefelManifold(zeros(T, 3, 1))
        retract!!(y₁, geometry(e₁, rep), e₁, T[0; 3; 4;;], T(0.2))
        @test near(y₁.A, T[cos(1); 0.6 * sin(1); 0.8 * sin(1);;])
        I₂ = StiefelManifold(T[1 0; 0 1])
        y₂ = StiefelManifold(zeros(T, 2, 2))
        retract!!(y₂, geometry(I₂, rep), I₂, T[0 -1; 1 0], T(0.5))
        @test near(y₂.A, T[cos(0.5) -sin(0.5); sin(0.5) cos(0.5)])
    end
end

@testset "Geodesic step in Ambient against the dense exponential, $T" for T in REAL_ELTYPES
    for (N, n) in ((6, 3), (5, 5), (40, 6)), seed in 1:3

        rng = Xoshiro(140 + seed)
        Y = rand(rng, StiefelManifold{T}, N, n)
        for retraction in (Geodesic(), Geodesic(NativePade())), s in (0.1, 1, 2π)

            geo = geometry(Y, Ambient(; retraction))
            pt = point(geo, Y)
            ξ = gradient_rep!!(zero_vector(geo, pt), geo, pt, T.(randn(rng, N, n)))
            η = gradient_rep!!(zero_vector(geo, pt), geo, pt, T.(randn(rng, N, n)))
            scale!!(ξ, geo, T(s) / riemannian_norm(geo, pt, ξ))
            E = _dense_exp(Y, ξ)
            y = point(geo, Y)
            # a step of length zero changes no bit of a point with rounding errors
            retract!!(y, geo, pt, ξ, zero(T))
            @test y.A == Y.A
            _, step = retract!!(y, geo, pt, ξ, one(T))
            @test norm(y.A - E * Y.A) ≤ 64 * eps(T) * norm(Y.A)
            # the tangent space at `Y` goes onto the one at the new point, and `Y` to that point
            transport!!(η, geo, pt, step, y)
            @test eltype(η) === T
            @test norm(y.A' * η + η' * y.A) ≤ 64 * eps(T) * max(1, norm(η))
            Ξ = copy(Y.A)
            transport!!(Ξ, geo, pt, step, y)
            @test norm(Ξ - y.A) ≤ 64 * eps(T) * norm(Y.A)
            Ξ = T.(randn(rng, N, n))
            Ξ₀ = copy(Ξ)
            transport!!(Ξ, geo, pt, step, y)
            @test norm(Ξ - E * Ξ₀) ≤ 64 * eps(T) * max(1, norm(Ξ₀))
            # a step off the tangent space is the step of its tangent projection
            S = T.(randn(rng, n, n))
            y_off = point(geo, Y)
            retract!!(y_off, geo, pt, ξ + Y.A * (S + S') / 8, one(T))
            @test norm(y_off.A - y.A) ≤ 64 * eps(T) * norm(Y.A)
        end
    end
end

@testset "Geodesic step in Ambient at non-finite and overflowing steps, $T" for T in REAL_ELTYPES
    fx = _rodrigues_fixture(T)
    huge = T === Float32 ? T(1e25) : T(1e160)
    with(A, i, v) = (B = copy(A); B[i] = v; B)
    bads = (T(NaN), T(Inf), -T(Inf))
    I₄ = Matrix{T}(I, 4, 4)
    skew(N) = T[i > j ? 1 : i < j ? -1 : 0 for i in 1:N, j in 1:N]
    cases = (
        ((fx.Y.A, fx.ξ, bad) for bad in bads)...,
        ((fx.Y.A, zero(fx.ξ), bad) for bad in bads)...,
        ((fx.Y.A, with(fx.ξ, i, bad), T(0.1)) for bad in bads, i in (1, 2, 3))...,
        ((with(fx.Y.A, i, bad), fx.ξ, T(0.1)) for bad in bads, i in (1, 2, 3))...,
        (fx.Y.A, fx.ξ, huge), (fx.Y.A, huge .* fx.ξ, one(T)),
        # finite entries with an infinite norm, and a norm whose scaling `2^s` is not finite
        (I₄, T(0.45) * floatmax(T) .* skew(4), one(T)),
        (I₄[1:2, 1:2], T(0.4) * floatmax(T) .* skew(2), one(T)))
    for retraction in _geodesics(T),
        transport in (RotationTransport(), ProjectionTransport()),
        metric in (CanonicalMetric(), EuclideanMetric())
        rep = Ambient(; metric, transport, retraction)
        for (A, ξ, α) in cases
            Y = StiefelManifold(copy(A))
            geo = geometry(Y, rep)
            y = StiefelManifold(copy(A))
            _, step = retract!!(y, geo, Y, ξ, α)
            @test all(isnan, y.A)
            @test all(isnan, transport!!(ones(T, size(A)), geo, Y, step, y))
            G = ones(T, size(A))
            on_manifold = StiefelManifold(Matrix{T}(I, size(A)...))
            sl = slope(geo, Y, ξ, α, on_manifold, G)
            @test sl isa T && isnan(sl)
            # the next finite step does not see the failed one
            Y_ok = on_manifold
            retract!!(y, geo, Y_ok, zero(ξ), one(T))
            @test y.A == Y_ok.A
        end
    end

    # When `2 * sum(abs, VU) / θ` is still finite, `𝔄!` or `_rotation_transport!` can overflow
    # on one block of a block-diagonal point while another block stays finite. Every non-finite
    # step must still leave all entries of `y.A` and of a transported vector `NaN`.
    rng = Xoshiro(6)
    Y₅ = rand(rng, StiefelManifold{T}, 5, 5)
    ξ₅ = T.(randn(rng, 5, 5))
    ξ₅ = ξ₅ .- Y₅.A * ((Y₅.A' * ξ₅ + ξ₅' * Y₅.A) / 2)
    Y₇ = StiefelManifold(Matrix{T}(I, 7, 7))
    Y₇.A[1:5, 1:5] .= Y₅.A
    on_manifold₇ = StiefelManifold(Matrix{T}(I, 7, 7))
    scales = T === Float32 ? (T(2e9), T(5e9), T(1e10), T(1e12)) :
             (T(1e70), T(1e75), T(1e80))
    for retraction in _geodesics(T),
        transport in (RotationTransport(), ProjectionTransport())

        geo = geometry(Y₇, Ambient(; transport, retraction))
        saw_nonfinite = false
        for sc in scales
            ξ₇ = zeros(T, 7, 7)
            ξ₇[1:5, 1:5] .= ξ₅ .* (sc / norm(ξ₅))
            ξ₇[6, 7] = T(0.5)
            ξ₇[7, 6] = -T(0.5)
            y = StiefelManifold(copy(Y₇.A))
            _, step = retract!!(y, geo, Y₇, ξ₇, one(T))
            if !all(isfinite, y.A)
                saw_nonfinite = true
                @test all(isnan, y.A)
                @test all(isnan, transport!!(Matrix{T}(I, 7, 7), geo, Y₇, step, y))
                @test all(isnan, transport!!(ones(T, 7, 7), geo, Y₇, step, y))
                sl = slope(geo, Y₇, ξ₇, one(T), on_manifold₇, ones(T, 7, 7))
                @test sl isa T && isnan(sl)
                retract!!(y, geo, on_manifold₇, zero(ξ₇), one(T))
                @test y.A == on_manifold₇.A
            end
        end
        @test saw_nonfinite
    end
end

@testset "Geodesic step in Ambient: storage and host allocations, $T" for T in REAL_ELTYPES
    rep = Ambient(; retraction = Geodesic())
    sizes = map((400, 800)) do N
        Base.summarysize(geometry(rand(Xoshiro(151), StiefelManifold{T}, N, 3), rep))
    end
    @test last(sizes) ≤ 2.1 * first(sizes)
    # the scratch of the exponential is there for the geodesic step alone
    Y = rand(Xoshiro(152), StiefelManifold{T}, 6, 3)
    @test geometry(Y, Ambient()).step_scratch === geometry(Y, Ambient()).slope_scratch ===
          nothing

    for retraction in _geodesics(T)
        geo = geometry(Y, Ambient(; retraction))
        pt, y = point(geo, Y), point(geo, Y)
        G = T.(randn(Xoshiro(153), 6, 3))
        ξ = gradient_rep!!(zero_vector(geo, pt), geo, pt, G)
        η = copy(ξ)
        _, step = @inferred retract!!(y, geo, pt, ξ, T(0.5))
        @test min_allocated(retract!!, y, geo, pt, ξ, T(0.5)) == 0
        @test min_allocated(transport!!, η, geo, pt, step, y) == 0
        @test min_allocated(slope, geo, pt, ξ, T(0.5), y, G) == 0
    end
end
