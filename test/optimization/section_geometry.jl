# The geometry interface on `SymplecticStiefelManifold` and `BiorthogonalManifold`
# (`src/optimization/section_geometry.jl`): the gradient in the metric, the derivative in the stored
# blocks of a lift, the inner product, the retraction, the slope, the step bound and the drift.

using GeometricOptimizers
using GeometricOptimizers: Ambient, AmbientGeometry, EuclideanGeometry, Lift, ProjectedSkew,
                           SectionGeometry, drift, geometry, gradient_rep!!, inner,
                           keeps_inner, point, retract!!, riemannian_norm, slope,
                           transport!!, zero_vector, αmax,
                           _derivative_rep!!, _finite_point, _reset_point!!,
                           _section_tangent
using JLArrays: JLArray
using LinearAlgebra: I, dot, norm
using NeuralNetworkParameters: NetworkParameters
using Test

include("../helpers/eltypes.jl")
include("../helpers/symplectic_points.jl")
include("../helpers/section_fixtures.jl")

# The storage sizes of the random points: `(2N, 2n)` of a symplectic point, and `(N, 2n)` of a
# biorthogonal one, which has more columns than rows at `(3, 4)`.
const SYMPLECTIC_SIZES = ((6, 2), (6, 4), (4, 4), (2, 2))
const BIORTHOGONAL_SIZES = ((6, 4), (3, 4), (2, 4))

random_lift(rng, geo, pt) = (ξ = zero_vector(geo, pt); ξ.v .= randn(rng, length(ξ.v)); ξ)

@testset "The gradient norm and the slope at the start, $T" for T in REAL_ELTYPES
    for ((Y, G), gnorm, slope₀) in zip(fixtures(T), (sqrt(20), sqrt(3.5)), (-20, -3.5))
        s = prepared(LINEAR, Y, GradientMethod(), G)
        (; geo, pt, ξ, g) = s.state
        @test geo isa SectionGeometry{<:Any, T}
        @test s.state.gnorm isa T && near(s.state.gnorm, gnorm)
        φ′ = slope(geo, pt, ξ, zero(T), pt, g)
        @test φ′ isa T && near(φ′, slope₀)
        @test near(riemannian_norm(geo, pt, ξ), gnorm)
        # the metric does not square its argument
        for σ in T.((3.0e-8, 3.0e8))
            sσ = prepared(LINEAR, Y, GradientMethod(), σ .* G)
            @test abs(sσ.state.gnorm / σ - T(gnorm)) ≤ 64 * eps(T) * gnorm
            α, ασ = αmax(geo, pt, ξ), αmax(geo, pt, sσ.state.ξ)
            @test α isa T && abs(ασ * σ - α) ≤ 64 * eps(T) * α
        end
        # the squares of these tangents overflow and underflow
        for σ in (sqrt(floatmax(T)) * 16, sqrt(floatmin(T)) / 16)
            η = zero_vector(geo, pt)
            η.v .= σ .* ξ.v
            @test abs(riemannian_norm(geo, pt, η) / σ - T(gnorm)) ≤ 64 * eps(T) * gnorm
        end
    end
end

@testset "The slope along a retraction, $T" for T in REAL_ELTYPES
    (U, G), (Y, H) = fixtures(T)
    for α in T.((0.1, 0.2))
        x = Float64(α)
        along_cayley = -20 * (1 + 3x^2) / (1 - 3x^2)^2
        along_geodesic = -20 * cosh(sqrt(12) * x)
        for (retraction, expected) in zip(
            (Cayley(), Geodesic()), (along_cayley, along_geodesic))
            (; geo, pt, ξ) = prepared(
                LINEAR, U, GradientMethod(; representation = Lift(; retraction)), G).state
            y, _ = retract!!(point(geo, U), geo, pt, ξ, α)
            @test near(slope(geo, pt, ξ, α, y, G), expected)
        end
    end
    (; geo, pt, ξ) = prepared(LINEAR, Y, GradientMethod(), H).state
    for (α, expected) in ((0.1, -3.3814639), (0.2, -3.2699246))
        y, _ = retract!!(point(geo, Y), geo, pt, ξ, T(α))
        @test near(slope(geo, pt, ξ, T(α), y, H), expected; tol = 5e-8 + 64 * eps(T))
    end
end

# A retraction of a caller, which has the two methods that `AbstractRetraction` asks for and no others. It
# is the Cayley transform under another type.
struct OwnRetraction <: GeometricOptimizers.AbstractRetraction end
function GeometricOptimizers.retraction(
        ::OwnRetraction, B::GeometricOptimizers.AbstractLieAlgHorMatrix)
    GeometricOptimizers.retraction(Cayley(), B)
end
function GeometricOptimizers.retraction_differential(
        ::OwnRetraction, B::GeometricOptimizers.AbstractLieAlgHorMatrix, α)
    GeometricOptimizers.retraction_differential(Cayley(), B, α)
end

# The group element of a lift, its inverse, and the derivatives of both, from dense matrices.
function dense_retraction(::Union{Cayley, OwnRetraction}, X, α)
    a = α / 2
    R, S = inv(I - a * X), inv(I + a * X)
    (R * (I + a * X), S * (I - a * X), X * R^2, -X * S^2)
end
function dense_retraction(::Geodesic, X, α)
    E, F = exp(α * X), exp(-α * X)
    (E, F, X * E, -X * F)
end
function dense_move(Y::SymplecticStiefelManifold, λ, g, g⁻¹)
    n = size(Y, 2)
    moved = hcat(Y.A, λ) * g
    (moved[:, 1:n], moved[:, (n + 1):end])
end
function dense_move(Y::BiorthogonalManifold, λ, g, g⁻¹)
    N, n = size(Y, 1), size(Y, 2) ÷ 2
    m = N - n
    frame = hcat(Y.A[:, 1:n], λ[:, 1:m]) * g
    dual = hcat(Y.A[:, (n + 1):end], λ[:, (m + 1):end]) * g⁻¹'
    (hcat(frame[:, 1:n], dual[:, 1:n]), hcat(frame[:, (n + 1):end], dual[:, (n + 1):end]))
end

@testset "The retraction and its slope against dense matrices, $(nameof(typeof(R))), $T" for T in REAL_ELTYPES,
    R in (Cayley(), Geodesic(), OwnRetraction())

    rng = Xoshiro(41)
    points = Iterators.flatten((
        (symplectic_draw(rng, T, s...) for s in SYMPLECTIC_SIZES),
        (biorthogonal_draw(rng, T, s...) for s in BIORTHOGONAL_SIZES)))
    for Y in points
        geo = geometry(Y, Lift(; retraction = R))
        pt = point(geo, Y, rng)
        ξ = random_lift(rng, geo, pt)
        ξ.v ./= 2 * norm(ξ.v)
        G = T.(randn(rng, size(Y)...))
        α = T(0.6)
        y, step = retract!!(point(geo, Y, rng), geo, pt, ξ, α)
        @test step === nothing
        g, g⁻¹, ġ, ġ⁻¹ = dense_retraction(R, Float64.(Matrix(ξ.D)), Float64(α))
        λ = Float64.(pt.λ)
        Y₁, λ₁ = dense_move(Y, λ, g, g⁻¹)
        @test y.Y.A isa Matrix{T}
        @test norm(y.Y.A - Y₁) ≤ 256 * eps(T) * norm(Y₁)
        @test norm(y.λ - λ₁) ≤ 256 * eps(T) * max(1, norm(λ₁))
        # the derivative of the moved point; `dense_move` is linear in the two group elements
        Ẏ, _ = dense_move(Y, λ, ġ, ġ⁻¹)
        s = slope(geo, pt, ξ, α, y, G)
        @test s isa T
        @test abs(s - dot(G, Ẏ)) ≤ 1024 * eps(T) * norm(G) * norm(Ẏ)
        # the point stays on the manifold, and the section stays a section
        @test drift(geo, y) ≤ 256 * eps(T) * norm(Y₁)^2
        @test transport!!(ξ, geo, pt, step, y) === ξ
    end
end

@testset "The step bound, $T" for T in REAL_ELTYPES
    U = SymplecticStiefelManifold(T[1 0; 0 1])
    geo = geometry(U, Lift())
    pt = point(geo, U)
    lift(entries...) = (ξ = zero_vector(geo, pt); ξ.v .= entries; ξ)
    for ξ in (lift(0, 1, 0), lift(0, 0, 0), lift(0, NaN, 0), lift(1, Inf, 0))
        @test αmax(geo, pt, ξ) === T(Inf)
    end
    @test near(αmax(geo, pt, lift(-4, 0, 0)), 0.25)
    # a pole of the Cayley transform at `α = 2`
    y, _ = retract!!(point(geo, U), geo, pt, lift(1, 0, 0), one(T))
    @test near(y.Y.A, [3 0; 0 1 / 3])
    y, _ = retract!!(y, geo, pt, lift(1, 0, 0), T(2))
    @test all(isnan, y.Y.A)
    @test isnan(slope(geo, pt, lift(1, 0, 0), T(2), pt, ones(T, 2, 2)))

    # the first factor of `diag(a)` is regular at a pole of the dual one, and the reverse
    Y = BiorthogonalManifold(T[1 1])
    geo = geometry(Y, Lift())
    pt = point(geo, Y)
    for a in (1, -1)
        ξ = zero_vector(geo, pt)
        ξ.v .= a
        @test near(αmax(geo, pt, ξ), 1)
        y, _ = retract!!(point(geo, Y), geo, pt, ξ, one(T))
        @test near(y.Y.A, a == 1 ? [3 1 / 3] : [1 / 3 3])
        for bad in (T(2), T(Inf), T(NaN))
            y, _ = retract!!(y, geo, pt, ξ, bad)
            @test all(isnan, y.Y.A)
            @test isnan(slope(geo, pt, ξ, bad, pt, ones(T, 1, 2)))
        end
    end
end

# The generic solve with a singular factor, which `Float16` takes, throws where that of LAPACK does not.
@testset "A pole of the Cayley transform in `Float16`" begin
    Y = BiorthogonalManifold(Float16[1 1])
    geo = geometry(Y, Lift())
    pt = point(geo, Y)
    ξ = zero_vector(geo, pt)
    ξ.v .= 1
    @test isnan(slope(geo, pt, ξ, Float16(2), pt, ones(Float16, 1, 2)))
    @test slope(geo, pt, ξ, Float16(0.5), pt, ones(Float16, 1, 2)) === Float16(0)
end

@testset "The derivative in the stored blocks is exact in integers, $T" for T in REAL_ELTYPES
    U = SymplecticStiefelManifold(T[1 1000; 0 1])
    geo = geometry(U, Lift())
    G = T[1 1; 1 2]
    @test _derivative_rep!!(geo, point(geo, U), G).v == T[-1001, 1, 1001]
    Y = BiorthogonalManifold(T[1 1000 1 0; 0 1 -1000 1])
    geo = geometry(Y, Lift())
    H = T[1 1 1 1; 1 2 1 3]
    @test _derivative_rep!!(geo, point(geo, Y), H).v == T[1000, 4000, 0, 999]
    # the gradient in the metric and the derivative on the two fixtures
    for ((Y, G), d, g) in zip(fixtures(T), ([0, 1, 3], [0, 1, 2, 2]),
        ([8, 26, -2], [5 / 6, -1 / 6, 7 / 3, -1 / 2]))
        geo = geometry(Y, Lift())
        pt = point(geo, Y)
        Gc = copy(G)
        @test _derivative_rep!!(geo, pt, G).v == d
        @test near(gradient_rep!!(zero_vector(geo, pt), geo, pt, G).v, g)
        @test G == Gc
    end
end

@testset "Three forms of the derivative along a lift, $T" for T in REAL_ELTYPES
    rng = Xoshiro(42)
    draws = vcat([(symplectic_draw, s) for s in SYMPLECTIC_SIZES],
        [(biorthogonal_draw, s) for s in BIORTHOGONAL_SIZES])
    for (draw, dims) in draws
        worst = zeros(3)
        for _ in 1:50
            Y = draw(rng, T, dims...)
            geo = geometry(Y, Lift())
            pt = point(geo, Y, rng)
            G = T.(randn(rng, dims...))
            η, ζ = random_lift(rng, geo, pt), random_lift(rng, geo, pt)
            tangent = _section_tangent(pt, η.D)
            scale = norm(G) * norm(tangent)
            along = dot(G, tangent)
            d = _derivative_rep!!(geo, pt, G)
            worst[1] = max(worst[1], abs(dot(d.v, η.v) - along) / scale)
            # At `n = N` the dual frame is the inverse transpose of a square random matrix, whose
            # condition number has no bound. The coordinates of the gradient are products with both
            # frames, and so is the tangent of these coordinates, so its error grows with
            # `‖Φ‖‖Ψ‖ ≤ ‖Y‖²/2`.
            κ = dims == (2, 4) ? norm(pt.Y.A)^2 : one(T)
            g = gradient_rep!!(zero_vector(geo, pt), geo, pt, G)
            worst[2] = max(worst[2], abs(inner(geo, pt, g, η) - along) / (κ * scale))
            # the inner product is the metric of the two tangent vectors
            reference = GeometricOptimizers.metric(pt.Y, _section_tangent(pt, ζ.D), tangent)
            worst[3] = max(worst[3],
                abs(inner(geo, pt, ζ, η) - reference) /
                (norm(_section_tangent(pt, ζ.D)) * norm(tangent)))
        end
        @test all(≤(64 * eps(T)), worst)
    end
end

@testset "On the other spaces the derivative is the gradient, $T" for T in REAL_ELTYPES
    rng = Xoshiro(43)
    for x in (randn(rng, 4), rand(rng, StiefelManifold{Float64}, 6, 2).A,
        rand(rng, GrassmannManifold{Float64}, 6, 2).A)
        A = T.(x)
        starts = A isa Vector ? (A,) : (StiefelManifold(A), GrassmannManifold(A))
        for Y in starts
            geo = geometry(Y, Lift())
            pt = point(geo, Y, rng)
            G = T.(randn(rng, size(A)...))
            g = gradient_rep!!(zero_vector(geo, pt), geo, pt, G)
            d = _derivative_rep!!(geo, pt, G)
            @test geo isa EuclideanGeometry ? d == g : d.v == g.v
        end
    end
    Y = symplectic_draw(rng, T, 6, 2)
    ps = NetworkParameters((; S = Y, W = T.(randn(rng, 2, 3))))
    geo = geometry(ps, Lift())
    pt = point(geo, ps, rng)
    G = NetworkParameters((; W = T.(randn(rng, 2, 3)), S = T.(randn(rng, 6, 2))))
    d = _derivative_rep!!(geo, pt, G)
    @test d.W == G.W
    # the copy, because both calls write the scratch tangent of the leaf
    of_tree = copy(d.S.v)
    @test of_tree == _derivative_rep!!(geo.leaves.S, pt.S, G.S).v
    @test !near(of_tree, gradient_rep!!(zero_vector(geo.leaves.S, pt.S), geo.leaves.S, pt.S, G.S).v)
end

@testset "The inner product is not kept, $T" for T in REAL_ELTYPES
    (U, _), (Y, _) = fixtures(T)
    St = StiefelManifold(T.(rand(Xoshiro(44), StiefelManifold{Float64}, 4, 2).A))
    for Z in (U, Y)
        @test keeps_inner(geometry(Z, Lift())) === false
        @test keeps_inner(geometry(NetworkParameters((; St, Z)), Lift())) === false
    end
    @test keeps_inner(geometry(NetworkParameters((; St)), Lift())) === true
end

@testset "Points, $T" for T in REAL_ELTYPES
    (U, G), (Y, _) = fixtures(T)
    for (Z, _) in fixtures(T)
        geo = geometry(Z, Lift())
        # a point takes a copy, and its drift is that of the manifold
        pt = point(geo, Z)
        @test pt.Y.A !== Z.A && pt.Y.A == Z.A
        @test near(drift(geo, point(geo, typeof(Z)(T(1.1) .* Z.A))), 0.21 * sqrt(2))
        @test_throws r"^DimensionMismatch: point of size" point(geo,
            typeof(Z)(vcat(Z.A, zero(Z.A))))
        for (A, d) in ((T(1.4) .* Z.A, 0.96 * sqrt(2)), (zero(Z.A), sqrt(2)))
            message = try
                point(geo, typeof(Z)(A))
                "accepted"
            catch e
                e isa ArgumentError ? e.msg : rethrow()
            end
            @test occursin("`$(nameof(typeof(Z)))`", message)
            @test occursin("drift $(drift(geo, typeof(Z)(A)))", message)
            @test near(drift(geo, typeof(Z)(A)), d)
        end
        # a point that is not finite has a section of `NaN`
        A = copy(Z.A)
        A[1] = T(NaN)
        pt = point(geo, typeof(Z)(A))
        @test all(isnan, pt.λ)
        ξ = gradient_rep!!(zero_vector(geo, pt), geo, pt, one.(Z.A))
        @test all(isnan, ξ.v)
        @test isnan(riemannian_norm(geo, pt, ξ))
        @test isnan(drift(geo, pt))
    end
    # the same with a section that has columns, and a step from a section that is not finite
    rng = Xoshiro(45)
    for Z in (symplectic_draw(rng, T, 6, 2), biorthogonal_draw(rng, T, 6, 4))
        geo = geometry(Z, Lift())
        pt = point(geo, Z)
        ξ = random_lift(rng, geo, pt)
        @test riemannian_norm(geo, pt, zero_vector(geo, pt)) === zero(T)
        for entry in (NaN, Inf)
            η = random_lift(rng, geo, pt)
            η.v[1] = T(entry)
            @test isnan(riemannian_norm(geo, pt, η))
        end
        @test _finite_point(geo, pt)
        pt.λ[1] = T(NaN)
        @test !_finite_point(geo, pt)
        y, _ = retract!!(point(geo, Z), geo, pt, ξ, T(0.1))
        @test all(isnan, y.Y.A) && all(isnan, y.λ)
        for bad in (NaN, Inf)
            A = copy(Z.A)
            A[1] = T(bad)
            pt = point(geo, typeof(Z)(A))
            @test all(isnan, pt.λ)
            pt.λ .= 0
            @test !_finite_point(geo, pt)
        end
    end
    @test_throws r"^DimensionMismatch: gradient has size" gradient_rep!!(
        zero_vector(geometry(Y, Lift()), Y), geometry(Y, Lift()),
        point(geometry(Y, Lift()), Y), G)
    # a factor of `UᵀU` that fails gives `NaN` and no exception
    geo = geometry(U, Lift())
    pt = point(geo, U)
    pt.Y.A .= 0
    ξ = zero_vector(geo, pt)
    ξ.v .= 1
    @test isnan(inner(geo, pt, ξ, ξ))
    # a mismatched `SectionManifold` of the same matrix size is rejected by `point`, `drift` and
    # `_reset_point!!`
    geo_s = geometry(SymplecticStiefelManifold(T[1 2; 0 1]), Lift())
    pt_s = point(geo_s, SymplecticStiefelManifold(T[1 2; 0 1]))
    geo_b = geometry(BiorthogonalManifold(T[1 1; 0 0]), Lift())
    pt_b = point(geo_b, BiorthogonalManifold(T[1 1; 0 0]))
    for bad in (BiorthogonalManifold(T[1 0; 0 1]), BiorthogonalManifold(T[NaN 0; 0 1]))
        @test_throws r"^MethodError: no method matching .*point\(" point(geo_s, bad)
        @test_throws r"^MethodError: no method matching .*drift\(" drift(geo_s, bad)
        @test_throws r"^MethodError: no method matching .*_reset_point!!\(" _reset_point!!(
            pt_s, geo_s, bad, Xoshiro(1), nothing)
    end
    for bad in (SymplecticStiefelManifold(T[1 2; 0 1]), SymplecticStiefelManifold(T[NaN 2;
                                                                                    0 1]))
        @test_throws r"^MethodError: no method matching .*point\(" point(geo_b, bad)
        @test_throws r"^MethodError: no method matching .*drift\(" drift(geo_b, bad)
        @test_throws r"^MethodError: no method matching .*_reset_point!!\(" _reset_point!!(
            pt_b, geo_b, bad, Xoshiro(1), nothing)
    end
end

@testset "Symplectic `riemannian_norm` avoids squaring overflow at small singular values, $T" for T in REAL_ELTYPES
    s = T === Float32 ? T(1.5f19) : T(1e154)
    U = SymplecticStiefelManifold(T[s 0; 0 0; 0 inv(s); 0 0])
    geo = geometry(U, Lift())
    pt = point(geo, U, Xoshiro(1))
    ξ = zero_vector(geo, pt)
    ξ.D.B .= T[-1 -1; 0 -1]
    r = riemannian_norm(geo, pt, ξ)
    Δ = _section_tangent(pt, ξ.D)
    ref = hypot(norm(BigFloat.(Δ[:, 1])) / BigFloat(s), norm(BigFloat.(Δ[:, 2])) *
                                                        BigFloat(s))
    @test r isa T && isfinite(r)
    @test abs(BigFloat(r) - ref) ≤ 64 * eps(T) * ref
end

# Near the condition number `1/√eps(T)` the factor of `UᵀU` exists and can be so inaccurate that the
# squared norm of a tangent rounds to a negative number. Which points do so depends on the rounding of the
# machine, so the test takes a grid of them.
@testset "A squared norm that rounds to a negative number gives `NaN`, $T" for T in REAL_ELTYPES
    negative = positive = 0
    for U in ill_conditioned_points(T)
        geo = geometry(U, Lift())
        pt = point(geo, U)
        ξ = random_lift(Xoshiro(1), geo, pt)
        r = riemannian_norm(geo, pt, ξ)
        @test r isa T
        @test isnan(r) || 0 < r < Inf
        # a factor that fails gives `NaN` here
        finite = isfinite(inner(geo, pt, ξ, ξ))
        negative += isnan(r) && finite
        positive += r > 0
    end
    @test negative > 0
    @test positive > 0
end

@testset "`geometry` refuses, $T" for T in REAL_ELTYPES
    for (Z, _) in fixtures(T)
        name = nameof(typeof(Z))
        refuses(Y, rep, hint) = @test_throws Regex("^ArgumentError: .*`$name`.*$hint", "s") geometry(
            Y, rep)
        Z isa BiorthogonalManifold && refuses(Z, Ambient(), "use `Lift\\(\\)`")
        refuses(Z, Lift(; retraction = Geodesic(ProjectedSkew())), "`Geodesic\\(\\)` or `Cayley\\(\\)`")
        refuses(getproperty(GeometricOptimizers, name)(big.(Z.A)), Lift(), "`Float64`")
    end
    U = first(first(fixtures(T)))
    @test geometry(U, Ambient()) isa AmbientGeometry{<:SymplecticStiefelManifold, T}
    on_device = SymplecticStiefelManifold(JLArray(U.A))
    @test_throws r"^ArgumentError: .*`SymplecticStiefelManifold`.*host"s geometry(
        on_device, Lift())
    @test geometry(on_device, Ambient()) isa AmbientGeometry{<:SymplecticStiefelManifold, T}
end
