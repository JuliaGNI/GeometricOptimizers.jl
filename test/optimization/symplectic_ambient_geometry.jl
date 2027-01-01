# The `Ambient` representation on `SymplecticStiefelManifold`
# (`src/optimization/symplectic_ambient_geometry.jl`): the gradient, the metric, the two retractions, the
# three transports, the slope, the step bound and the drift, against closed forms and dense matrices, and
# the solves against those of `Lift`.

using GeometricOptimizers
using GeometricOptimizers: Ambient, AmbientGeometry, Lift, MAXITERS, NONFINITE, SUCCESS,
                           NativePade, SectionGeometry, drift, export_state, geometry,
                           gradient_rep!!, import_state!!, inner, keeps_inner, point,
                           retract!!, riemannian_norm, slope, step!!, transport!!,
                           zero_vector, αmax, _alloc_point_like, _checked_step_factor!,
                           _finite_point
using GeometricOptimizers.GeometricSolvers: Static
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using LinearAlgebra: I, dot, eigvals, norm, opnorm
using NeuralNetworkParameters: NetworkParameters, params
using Test

include("../helpers/allocations.jl")
include("../helpers/eltypes.jl")
include("../helpers/jlarray_lu.jl")
include("../helpers/symplectic_points.jl")
include("../helpers/section_fixtures.jl")

const RETRACTIONS = (Cayley(), Geodesic())
# The transports that go with a retraction.
transports(::Geodesic) = (RotationTransport(), ProjectionTransport())
transports(::Cayley) = (transports(Geodesic())..., DifferentiatedCayleyTransport())

# The geometry of `U`, its point, and the gradient there of the loss `⟨G, U⟩`.
function at(U, G; kwargs...)
    geo = geometry(U, Ambient(; kwargs...))
    pt = point(geo, U)
    (geo, pt, gradient_rep!!(zero_vector(geo, pt), geo, pt, G))
end
moved(geo, pt, ξ, α) = retract!!(_alloc_point_like(geo, pt), geo, pt, ξ, α)
# The small matrix of the step `Δ`, or `nothing` where the step has no finite result.
function factor(geo, pt, Δ)
    _checked_step_factor!(geo.retraction, geo.ws, geo.step_scratch, pt, Δ)
end
# The message of the `ArgumentError` of `f`, or "accepted".
function refusal(f)
    try
        f()
        "accepted"
    catch e
        e isa ArgumentError ? e.msg : rethrow()
    end
end

@testset "The gradient, the metric and the step bound in closed form, $T" for T in REAL_ELTYPES
    for (fixture, expected, square, bound) in (
        (tall_symplectic_fixture(T), [0 1; 2 6; 8 16; 0 -3], 41, 1 / (3 * sqrt(2))),
        (symplectic_fixture(T), [4 10; -2 -8], 20, 1 / sqrt(12)))
        U, G = fixture
        Gc = copy(G)
        geo, pt, ξ = at(U, G)
        @test geo isa AmbientGeometry{<:SymplecticStiefelManifold, T}
        @test ξ isa Matrix{T} && near(ξ, expected)
        @test G == Gc && pt.A == U.A && pt.A !== U.A
        @test inner(geo, pt, ξ, ξ) isa T && near(inner(geo, pt, ξ, ξ), square)
        @test near(inner(geo, pt, ξ, copy(ξ)), square)
        @test riemannian_norm(geo, pt, ξ) isa T
        @test near(riemannian_norm(geo, pt, ξ), sqrt(square))
        @test αmax(geo, pt, -ξ) isa T && near(αmax(geo, pt, -ξ), bound)
        @test riemannian_norm(geo, pt, zero(ξ)) === zero(T)
        # the metric and the bound do not square their argument
        for σ in T.((1.0e-30, 3.0e-8, 3.0e8, 1.0e30))
            ξσ = gradient_rep!!(zero_vector(geo, pt), geo, pt, σ .* G)
            @test near(riemannian_norm(geo, pt, ξσ) / σ, sqrt(square))
            @test near(σ * αmax(geo, pt, -ξσ), bound)
        end
    end
end

@testset "The points, the slopes and the transport in closed form, $T" for T in REAL_ELTYPES
    U, G = symplectic_fixture(T)
    c = sqrt(12) / 8
    α = T(1 / 8)
    geo, pt, ξ = at(U, G)
    y, step = moved(geo, pt, -ξ, α)
    @test y.A isa Matrix{T} && near(y.A, [35 54; 16 131] / 61)
    @test near(slope(geo, pt, -ξ, α, y, G), -85760 / 3721)
    @test near(transport!!(copy(ξ), geo, pt, step, y), [172 478; -134 -632] / 61)
    geo, pt, ξ = at(U, G; retraction = Geodesic())
    y, _ = moved(geo, pt, -ξ, α)
    @test near(y.A, cosh(c) * U.A - sinh(c) / sqrt(12) * ξ)
    @test near(slope(geo, pt, -ξ, α, y, G), -20 * cosh(c))

    U, G = tall_symplectic_fixture(T)
    geo, pt, ξ = at(U, G)
    y, _ = moved(geo, pt, -ξ, T(1 / 32))
    @test near(y.A,
        [4177839 8226334; -225920 3462703; -1048576 2129839; -49152 296640] / 4198481)
    @test slope(geo, pt, -ξ, T(1 / 32), y, G) isa T
    @test near(slope(geo, pt, -ξ, T(1 / 32), y, G), -39.239445894058)
end

# The group element of the step `αΔ` at `U`, and the derivatives of the step and of the retraction along `Ξ`.
function dense_step(::Cayley, U, Δ, α)
    W, R = dense_generator(U, Δ), α / 2
    F = inv(I - R * W)
    (F * (I + R * W), F * W * F * U, Ξ -> F * dense_generator(U, Ξ) * F * U)
end
function dense_step(::Geodesic, U, Δ, α)
    W = dense_generator(U, Δ)
    g = exp(α * W)
    (g, g * W * U, nothing)
end
dense_transport(::RotationTransport, g, D, Y, Ξ) = g * Ξ
dense_transport(::DifferentiatedCayleyTransport, g, D, Y, Ξ) = D(Ξ)
function dense_transport(::ProjectionTransport, g, D, Y, Ξ)
    S = dense_adjoint(Y) * Ξ
    Ξ - Y * (S + dense_adjoint(S)) / 2
end

@testset "Steps against dense matrices, $(nameof(typeof(R))), $T" for T in REAL_ELTYPES,
    R in (Cayley(), Geodesic(), Geodesic(NativePade()))

    rng = Xoshiro(41)
    for (N, n) in ((8, 2), (10, 4), (4, 4)), transport in transports(R)

        U = symplectic_draw(rng, T, N, n)
        geo, pt, ξ = at(U, T.(randn(rng, N, n)); retraction = R, transport)
        ξ ./= norm(ξ)
        Ξ = gradient_rep!!(zero_vector(geo, pt), geo, pt, T.(randn(rng, N, n)))
        G = T.(randn(rng, N, n))
        α = T(0.7)
        g, v, D = dense_step(R, Float64.(U.A), ξ, Float64(α))
        y, step = moved(geo, pt, ξ, α)
        @test near(y.A, g * U.A)
        # these calls do not touch the factors that the transport reads
        gradient_rep!!(zero_vector(geo, pt), geo, y, G)
        @test near(slope(geo, pt, ξ, α, y, G), dot(Float64.(G), v))
        @test near(αmax(geo, pt, ξ), 1 / maximum(abs, eigvals(dense_generator(U.A, ξ))))
        @test riemannian_norm(geo, pt, ξ) > 0 && drift(geo, y) ≤ 64 * eps(T) * norm(y.A)^2
        η = transport!!(copy(Ξ), geo, pt, step, y)
        @test η isa Matrix{T}
        @test near(η, dense_transport(transport, g, D, g * U.A, Float64.(Ξ)))
        # the transported vector is tangent at the new point: `y⁺η` is Hamiltonian
        S = dense_adjoint(y.A) * η
        @test norm(S + dense_adjoint(S)) ≤ 64 * eps(T) * max(1, norm(S))
        @test keeps_inner(geo) === false
    end
end

# The inner product against `metric`, which builds the dense Poisson tensor.
@testset "The metric against its dense form, $T" for T in REAL_ELTYPES
    rng = Xoshiro(42)
    for (N, n) in ((8, 2), (10, 4), (4, 4))
        U = symplectic_draw(rng, T, N, n)
        geo, pt, ξ = at(U, T.(randn(rng, N, n)))
        G = T.(randn(rng, N, n))
        η = gradient_rep!!(zero_vector(geo, pt), geo, pt, G)
        u = SymplecticStiefelManifold(Float64.(U.A))
        scale = norm(ξ) * norm(η)
        @test abs(inner(geo, pt, ξ, η) - metric(u, Float64.(ξ), Float64.(η))) ≤
              64 * eps(T) * scale
        @test near(η, rgrad(u, Float64.(G)))
        # the gradient represents the derivative
        @test abs(inner(geo, pt, η, ξ) - dot(G, ξ)) ≤ 64 * eps(T) * norm(G) * norm(ξ)
    end
end

@testset "The slope at a point with a drift, $(nameof(typeof(R))), $T" for T in REAL_ELTYPES,
    R in RETRACTIONS

    rng = Xoshiro(44)
    U₀ = conditioned_point(rng, Float64, 8, 2).A
    E = randn(rng, 8, 2)
    U = SymplecticStiefelManifold(T.(U₀ + 0.3 * E / opnorm(E)))
    geo, pt, ξ = at(U, T.(randn(rng, 8, 2)); retraction = R)
    @test 0.1 < drift(geo, pt) < 1
    ξ ./= norm(ξ)
    G = T.(randn(rng, 8, 2))
    for α in T.((0, 0.5))
        _, v, _ = dense_step(R, Float64.(U.A), ξ, Float64(α))
        y, _ = moved(geo, pt, ξ, α)
        @test near(slope(geo, pt, ξ, α, y, G), dot(Float64.(G), v))
        # the velocity from `ξ` is another one
        @test !near(dot(Float64.(G), v), dot(G, ξ); tol = 1e-3)
    end
end

@testset "Poles and input that is not finite, $T" for T in REAL_ELTYPES
    _, G = symplectic_fixture(T)
    identity = SymplecticStiefelManifold(T[1 0; 0 1])
    for transport in transports(Cayley())
        geo, pt, _ = at(identity, G; transport)
        ξ = T[2 0; 0 -2]
        y, step = moved(geo, pt, ξ, one(T))
        @test all(isnan, y.A)
        @test all(isnan, transport!!(copy(ξ), geo, pt, step, y))
        @test isnan(slope(geo, pt, ξ, one(T), pt, G))
        # the singular factor is not used, whatever its solve would give
        @test factor(geo, pt, ξ) === nothing
        # half of the step to the pole is regular
        @test near(first(moved(geo, pt, ξ, T(1 / 2))).A, [3 0; 0 1 / 3])
    end
    for (U, G) in (symplectic_fixture(T), tall_symplectic_fixture(T)),
        R in RETRACTIONS, transport in transports(R)
        geo, pt, ξ = at(U, G; retraction = R, transport)
        bad(entry) = (η = copy(ξ); η[1] = entry; η)
        for (η, α) in ((ξ, Inf), (ξ, NaN), (bad(NaN), 1), (bad(Inf), 1))
            α = T(α)
            y, step = moved(geo, pt, η, α)
            @test all(isnan, y.A)
            @test !_finite_point(geo, y)
            @test all(isnan, transport!!(copy(ξ), geo, pt, step, y))
            @test isnan(slope(geo, pt, η, α, pt, G))
            @test factor(geo, pt, α .* η) === nothing
            isfinite(α) && @test αmax(geo, pt, η) === T(Inf)
            isfinite(α) && @test isnan(riemannian_norm(geo, pt, η))
        end
        @test αmax(geo, pt, zero(ξ)) === T(Inf)
        # a slope needs a finite gradient and a finite trial point
        for entry in (NaN, Inf)
            @test isnan(slope(geo, pt, ξ, zero(T), pt, bad(entry)))
            y = SymplecticStiefelManifold(bad(entry))
            @test isnan(slope(geo, pt, ξ, zero(T), y, G))
        end
        # and a velocity that does not overflow
        huge = ξ .* (T(0.9) * floatmax(T) / maximum(abs, ξ))
        @test isnan(slope(geo, pt, huge, zero(T), pt, G))
        # a point that is not finite is accepted, and nothing finite comes from it
        for entry in T.((NaN, Inf))
            A = copy(U.A)
            A[1] = entry
            x = point(geo, SymplecticStiefelManifold(A))
            @test !_finite_point(geo, x)
            @test all(isnan, first(moved(geo, x, ξ, T(0.1))).A)
            @test isnan(riemannian_norm(geo, x, ξ))
            @test αmax(geo, x, ξ) === T(Inf)
            for method in (GradientMethod, MomentumMethod, ScalarMomentAdam)
                m = method(; representation = Ambient(; retraction = R, transport))
                z, status = solve(LINEAR, SymplecticStiefelManifold(A), m, G)
                @test status.code === NONFINITE && status.iterations == 0
                @test isequal(z.A, A)
            end
        end
    end
end

# The message of each entry names the manifold and the drift `d`.
@testset "Starts off the manifold, $T" for T in REAL_ELTYPES
    E = T[1 0; 0 0; 0 1; 0 0]
    C = T[1 0; 0 1; 2 1; 1 -1]
    calls = Ref(0)
    leaf(x) = x isa NetworkParameters ? x.l.Y : x
    prob = OptimizationProblem((x, p) -> (calls[] += 1; distance_loss(leaf(x), p));
        gradient = (g, x, p) -> (calls[] += 1; distance_gradient!(leaf(g), leaf(x), p)))
    for (A, d) in ((sqrt(T(9 / 5)) .* E, 4 * sqrt(2) / 5), (zero(E), sqrt(2))),
        method in (GradientMethod(; representation = Ambient()),
            MomentumMethod(; representation = Ambient()))

        X = SymplecticStiefelManifold(A)
        tree = NetworkParameters((; l = (; Y = X)))
        s, edited = (init(prob, SymplecticStiefelManifold(E), method, C) for _ in 1:2)
        kept = copy(s.state.x.A)
        edited.state.x.A .= A
        calls[] = 0
        for (start, entry) in (("", () -> init(prob, X, method, C)),
            ("", () -> solve(prob, X, method, C)),
            ("", () -> init(prob, tree, method, C)),
            ("", () -> solve!(s, X, C)),
            ("", () -> step!!(edited, C)),
            ("leaf `l.Y`: ", () -> TrainingOptimizer(prob, tree, method, C)))
            message = refusal(entry)
            @test startswith(message, start)
            @test occursin("`SymplecticStiefelManifold`", message)
            shown = match(r"drift (\S+)", message)
            @test shown !== nothing && near(parse(T, shown[1]), d)
        end
        @test calls[] == 0
        # a start of `solve!` that is refused changes nothing
        @test s.state.x.A == kept && X.A == A
        # a later edit to a point is accepted
        edited.state.x.A .= E
        @test step!!(edited, C).code === MAXITERS
        # and so is another start of `solve!`
        other() = SymplecticStiefelManifold(T[2 0; 0 0; 0 1 / 2; 0 0])
        solve!(s, other(), C)
        fresh = init(prob, other(), method, C)
        solve!(fresh)
        @test s.state.x.A == fresh.state.x.A
    end
    # a drift of exactly 1: both pairs of columns have the product 1/2
    half = SymplecticStiefelManifold(T[1/2 0 0 0; 0 1/2 0 0; 0 0 1 0; 0 0 0 1])
    geo = geometry(half, Ambient())
    @test drift(geo, half) === one(T) && !_finite_point(geo, half)
    @test occursin("drift 1.0", refusal(() -> point(geo, half)))
    # a smaller drift is kept and reported
    A = sqrt(T(7 / 5)) .* E
    for R in RETRACTIONS
        x, status = solve(DISTANCE, SymplecticStiefelManifold(A),
            GradientMethod(; representation = Ambient(; retraction = R)), C; max_iterations = 0)
        @test x.A == A && status.drift isa T && near(status.drift, 2 * sqrt(2) / 5)
    end
end

@testset "A step that leaves the manifold is not taken, $T" for T in REAL_ELTYPES
    U, G = symplectic_fixture(T)
    method = GradientMethod(; representation = Ambient(; retraction = Geodesic()))
    opt = TrainingOptimizer(LINEAR, U, method, G; step_size = 1)
    status = step!!(opt, 10 .* G)
    @test status.code === NONFINITE && opt.solver.state.x.A == U.A
    (; geo, y) = opt.solver.state
    @test all(isfinite, y.A) && drift(geo, y) ≥ 1
end

# The Gram matrix of this point rounds to a singular one, although the point is exact.
@testset "A factorisation that fails gives the norm `NaN`, $T" for T in REAL_ELTYPES
    a = T === Float32 ? T(2)^13 : T(2)^27
    U = SymplecticStiefelManifold(T[a 1; 0 1 / a])
    G = symplectic_fixture(T)[2]
    geo, pt, ξ = at(U, G)
    @test drift(geo, pt) == 0
    @test all(isfinite, ξ) && isnan(riemannian_norm(geo, pt, ξ))
    x, status = solve(LINEAR, U, GradientMethod(; representation = Ambient()), G)
    @test status.code === NONFINITE && status.iterations == 0 && x.A == U.A
end

# The three methods with the step length 1/50.
function methods_with(representation, T)
    linesearch = Static(T(1 / 50))
    (GradientMethod(; linesearch, representation),
        MomentumMethod(; α = T(1 / 2), linesearch, representation),
        ScalarMomentAdam(; linesearch, representation))
end

@testset "20 steps of `Ambient` and `Lift`, $(nameof(typeof(R))), $T" for T in REAL_ELTYPES,
    R in RETRACTIONS

    for (N, n) in ((10, 4), (4, 4))
        rng = Xoshiro(2)
        U = symplectic_draw(rng, T, N, n)
        M = spd_matrix(rng, N)
        M = T.(M ./ opnorm(M))
        for (a, b) in zip(methods_with(Ambient(; retraction = R), T),
            methods_with(Lift(; retraction = R), T))
            sa = init(EIGENVALUES, U, a, M)
            sb = init(EIGENVALUES, U, b, M; rng = Xoshiro(1))
            for _ in 1:20
                ra, rb = step!!(sa), step!!(sb)
                @test near(ra.f, rb.f) && near(ra.gnorm, rb.gnorm) &&
                      near(ra.stepnorm, rb.stepnorm)
            end
            @test sa.state.x.A isa Matrix{T} && near(sa.state.x.A, sb.state.x.A)
            @test norm(sa.state.x.A - U.A) > 1e-2
            # one value and one gradient at the start, and one of each per step
            @test sa.state.f_calls == sa.state.g_calls == 21
        end
    end
end

@testset "Every method, retraction and transport lowers the objective, $T" for T in REAL_ELTYPES
    rng = Xoshiro(44)
    U = symplectic_draw(rng, T, 8, 2)
    M = spd_matrix(rng, 8)
    M = T.(M ./ opnorm(M))
    for R in RETRACTIONS, transport in transports(R),
        method in methods_with(Ambient(; retraction = R, transport), T)
        x, status = solve(EIGENVALUES, U, method, M; max_iterations = 30)
        @test x isa SymplecticStiefelManifold{T, Matrix{T}}
        @test status.code === MAXITERS && status.iterations == 30
        @test status.f < eigenvalue_loss(U, M) && status.drift ≤ 256 * eps(T)
    end
end

@testset "The symplectic eigenvalue problem, $T" for T in REAL_ELTYPES
    for (N, n) in ((8, 2), (10, 4)), R in RETRACTIONS,
        make in (GradientMethod, MomentumMethod)
        method = make(; representation = Ambient(; retraction = R))
        rng = Xoshiro(5)
        U = symplectic_draw(rng, T, N, n)
        M = spd_matrix(rng, N)
        M ./= opnorm(M)
        minimum = williamson_minimum(M, n)
        _, status = solve(EIGENVALUES, U, method, T.(M); max_iterations = 3000)
        @test status.f isa T
        @test abs(status.f - minimum) ≤ (T === Float32 ? 1e-3 : 1e-10) * minimum
        @test status.drift ≤ 1e3 * eps(T)
    end
end

@testset "An edit of the iterate clears the momentum, $T" for T in REAL_ELTYPES
    rng = Xoshiro(45)
    U, V = symplectic_draw(rng, T, 8, 2), symplectic_draw(rng, T, 8, 2)
    C = T.(randn(rng, 8, 2))
    for method in methods_with(Ambient(), T)[2:3]
        s = init(DISTANCE, U, method, C)
        foreach(_ -> step!!(s, C), 1:3)
        s.state.x.A .= V.A
        step!!(s, C)
        fresh = init(DISTANCE, V, method, C)
        step!!(fresh, C)
        @test s.state.x.A == fresh.state.x.A
        # without an edit the momentum stays
        step!!(s, C)
        again = init(DISTANCE, SymplecticStiefelManifold(copy(fresh.state.x.A)), method, C)
        step!!(again, C)
        @test s.state.x.A != again.state.x.A
    end
end

@testset "Empty points and points of the group, $T" for T in REAL_ELTYPES
    for R in RETRACTIONS, method in methods_with(Ambient(; retraction = R), T)

        for dims in ((4, 0), (0, 0))
            E = zeros(T, dims...)
            x, status = solve(DISTANCE, SymplecticStiefelManifold(E), method, E)
            @test status.code === SUCCESS && status.iterations == 0
            @test x.A isa Matrix{T} && size(x.A) == dims
            s = init(DISTANCE, SymplecticStiefelManifold(E), method, E)
            @test step!!(s).f == 0
        end
    end
end

# One step allocates small matrices for the host and no `2N × 2N` array, which would grow the bytes by
# the factor 4 from one size to the next.
@testset "The bytes of the state and of a step grow with `N`, $T" for T in REAL_ELTYPES
    for R in RETRACTIONS
        sizes = map((400, 800)) do N
            U = symplectic_draw(Xoshiro(1), T, N, 4)
            s = init(DISTANCE, U,
                MomentumMethod(; α = T(1 / 2), linesearch = Static(T(1e-3)),
                    representation = Ambient(; retraction = R)), zeros(T, N, 4))
            (Base.summarysize(s.state), min_allocated(step!!, s))
        end
        @test sizes[2][1] ≤ 2.2 * sizes[1][1]
        @test sizes[2][2] ≤ 2.2 * sizes[1][2]
        # a positive control: one dense generator at the smaller size
        @test sizes[1][1] < 400^2 * sizeof(T) && 0 < sizes[1][2] < 400^2 * sizeof(T)
    end
end

@testset "A step is inferred, $T" for T in REAL_ELTYPES
    U, G = tall_symplectic_fixture(T)
    for R in RETRACTIONS, method in methods_with(Ambient(; retraction = R), T)

        s = init(LINEAR, U, method, G)
        @test (@inferred step!!(s)).f isa T
        @test isbits(method)
    end
end

@testset "`geometry` refuses, $T" for T in REAL_ELTYPES
    U, G = symplectic_fixture(T)
    @test_throws r"^ArgumentError: `Ambient` on `SymplecticStiefelManifold` supports `CanonicalMetric" geometry(
        U, Ambient(; metric = EuclideanMetric()))
    for E in (BigFloat, Real)
        @test_throws Regex("^ArgumentError: .*`SymplecticStiefelManifold` needs the element type .*$E") geometry(
            SymplecticStiefelManifold(Matrix{E}(U.A)), Ambient())
    end
    @test_throws r"^DimensionMismatch: point of size" point(
        geometry(U, Ambient()), first(tall_symplectic_fixture(T)))
    tall = last(tall_symplectic_fixture(T))
    @test_throws r"^DimensionMismatch: gradient has size" at(U, tall)
    geo, pt, ξ = at(U, G)
    @test_throws r"^DimensionMismatch: gradient has size" slope(
        geo, pt, ξ, one(T), pt, tall)
end

@testset "`Float16`" begin
    U, G = symplectic_fixture(Float16)
    geo, pt, ξ = at(U, G)
    @test ξ isa Matrix{Float16} && near(ξ, [4 10; -2 -8])
    @test near(riemannian_norm(geo, pt, ξ), sqrt(20)) && αmax(geo, pt, ξ) isa Float16
    method = GradientMethod(; linesearch = Static(1 / 50), representation = Ambient())
    _, status = solve(LINEAR, U, method, G; max_iterations = 2)
    @test status.f isa Float16 && status.code === MAXITERS
end

# A Stiefel leaf, a symplectic leaf and a vector, each with the loss of its distance to a target.
array(x::Manifold) = x.A
array(x) = x
tree_loss(x, p) = sum(k -> sum(abs2, array(x[k]) .- p[k]) / 2, keys(p))
tree_gradient!(g, x, p) = foreach(k -> g[k] .= array(x[k]) .- p[k], keys(p))
const TREE = OptimizationProblem(tree_loss; gradient = tree_gradient!)
function tree_start(::Type{T}; seed = 46) where {T}
    rng = Xoshiro(seed)
    St = StiefelManifold(T.(rand(rng, StiefelManifold{Float64}, 6, 2).A))
    x = NetworkParameters((; St, Sp = symplectic_draw(rng, T, 8, 2), w = T.(randn(rng, 3))))
    (x, (; St = T.(randn(rng, 6, 2)), Sp = T.(randn(rng, 8, 2)), w = T.(randn(rng, 3))))
end

@testset "A tree and its training loop, $(nameof(typeof(R))), $T" for T in REAL_ELTYPES,
    R in RETRACTIONS

    x, p = tree_start(T)
    q = map(v -> 2 .* v, p)
    for method in (representation -> GradientMethod(; representation),
        representation -> MomentumMethod(; α = T(1 / 2), representation),
        representation -> ScalarMomentAdam(; representation))
        function make(representation = Ambient(; retraction = R))
            TrainingOptimizer(TREE, x, method(representation), p; step_size = T(1 / 100))
        end
        run!(opt, steps) = foreach(k -> step!!(opt, isodd(k) ? p : q), steps)
        whole, half, other = make(), make(), make()
        run!(whole, 1:20)
        run!(half, 1:10)
        saved = export_state(half)
        @test saved.x.Sp isa Matrix{T} && size(saved.x.Sp) == (8, 2)
        import_state!!(other, saved)
        run!(other, 11:20)
        for k in keys(p)
            a, b = (array(o.solver.state.x[k]) for o in (whole, other))
            @test a isa Array{T} && a == b && norm(a - array(x[k])) > 1e-2
        end
        # the same steps with the representation `Lift`
        by_lift = make(Lift(; retraction = R))
        run!(by_lift, 1:20)
        @test near(whole.solver.state.x.Sp.A, by_lift.solver.state.x.Sp.A)
    end
end

# The stand-in has an `lu!` and no Cholesky factorisation, so that one has to be taken on the host.
allowscalar(false)
on_device(x::Manifold) = typeof(x).name.wrapper(JLArray(x.A))
on_device(x::NetworkParameters) = NetworkParameters(map(on_device, params(x)))
on_device(x::NamedTuple) = map(on_device, x)
on_device(x::AbstractArray) = JLArray(x)

@testset "A `JLArray` and the host, $(nameof(typeof(R))), $T" for T in REAL_ELTYPES,
    R in RETRACTIONS

    x, p = tree_start(T)
    # the first method has the default search, which evaluates the slope at trials
    for transport in transports(R),
        method in (GradientMethod(; representation = Ambient(; retraction = R, transport)),
            methods_with(Ambient(; retraction = R, transport), T)...)

        # the tree calls the same kernels, so one transport covers it
        cases = ((DISTANCE, x.Sp, p.Sp), (TREE, x, p))
        for (prob, start, q) in (transport isa RotationTransport ? cases : cases[1:1])
            point(s) = s.state.x isa Manifold ? s.state.x.A : s.state.x.Sp.A
            host = init(prob, start, method, q)
            device = init(prob, on_device(start), method, on_device(q))
            for _ in 1:5
                a, b = step!!(host), step!!(device)
                @test a.code === b.code && near(b.gnorm, a.gnorm) &&
                      near(b.stepnorm, a.stepnorm)
            end
            @test point(device) isa JLArray{T, 2}
            @test near(Array(point(device)), point(host))
            @test norm(point(host) - x.Sp.A) > 1e-3
        end
    end
end

@testset "The default representation stays `Lift`, $T" for T in REAL_ELTYPES
    U, G = symplectic_fixture(T)
    for method in (GradientMethod(), MomentumMethod(), ScalarMomentAdam())
        @test init(LINEAR, U, method, G).state.geo isa SectionGeometry
    end
end
