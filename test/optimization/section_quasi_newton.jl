# `BFGS`, `DFP` and `LBFGS` on `SymplecticStiefelManifold` and `BiorthogonalManifold`. The expected
# values are closed forms, or those of a dense quasi-Newton method in `BigFloat` that is written from
# the definitions and shares no code with the package.

using GeometricOptimizers
using GeometricOptimizers: Ambient, Lift, MAXITERS, NONFINITE, ProjectedSkew, STALLED,
                           SUCCESS,
                           gradient_rep!!, inner, point, step!!, zero_vector
using GeometricOptimizers.GeometricSolvers: Backtracking, Static
using LinearAlgebra: I, Symmetric, eigen, norm
using NeuralNetworkParameters: NetworkParameters
using Test

include("../helpers/eltypes.jl")
include("../helpers/symplectic_points.jl")
include("../helpers/section_fixtures.jl")

scaled(; kw...) = LBFGS(; kw...)
unscaled(; kw...) = LBFGS(; initial = :bfgs, kw...)
const METHODS = (BFGS, DFP, scaled, unscaled)
const GEODESIC = Lift(; retraction = Geodesic())

# The stated values are rounded to eight decimals or more.
stated(a::T, b) where {T} = near(a, b; tol = 5e-9 + 256 * eps(T))

# Whether the method holds no curvature.
is_empty(ms::GeometricOptimizers.DenseMethodState) = ms.fresh
is_empty(ms::GeometricOptimizers.LimitedMethodState) = ms.npairs == 0

# `φ - ψ` on the one-element pairs `(φ, 1/φ)`, in the value with the weight `p`.
const PAIR = OptimizationProblem((Y, p) -> p * (Y.A[1] - Y.A[2]) + (1 - p);
    gradient = (g, Y, p) -> (g[1] = 1; g[2] = -1; nothing))

@testset "M⁻¹ in closed form, $T" for T in REAL_ELTYPES
    rng = Xoshiro(71)
    points = vcat(
        [symplectic_draw(rng, T, s...) for s in ((6, 2), (6, 4), (4, 4), (2, 2))],
        [conditioned_pair(rng, T, s...) for s in ((6, 4), (3, 4), (2, 4), (1, 2))])
    for Y in points
        geo = GeometricOptimizers.geometry(Y)
        pt = point(geo, Y, rng)
        d = length(zero_vector(geo, pt).v)
        unit(i) = (e = zero_vector(geo, pt); e.v[i] = 1; e)
        M = [inner(geo, pt, unit(i), unit(j)) for i in 1:d, j in 1:d]
        for _ in 1:5
            c = zero_vector(geo, pt)
            c.v .= randn(rng, d)
            given = copy(c.v)
            v = GeometricOptimizers._metric_inverse!!(geo, pt, c).v
            @test eltype(v) === T
            @test c.v == given
            @test norm(M * v - c.v) ≤ 256 * eps(T) * norm(c.v)
        end
        # the matrix that `BFGS` and `DFP` start from
        Q = fill(T(NaN), d, d)
        GeometricOptimizers._set_metric_inverse!(Q, geo, pt)
        @test Q == Q'
        @test norm(M * Q - I) ≤ 256 * eps(T) * d
    end
end

@testset "M⁻¹ of a tree, $T" for T in REAL_ELTYPES
    x, p = section_tree(T)
    s = prepared(TREE, x, BFGS(), p)
    (; geo, pt) = s.state
    v = zero_vector(geo, pt)
    d = GeometricOptimizers._tangent_length(v)
    Q = fill(T(NaN), d, d)
    GeometricOptimizers._set_metric_inverse!(Q, geo, pt)
    c = T.(randn(Xoshiro(72), d))
    GeometricOptimizers._unpack!(v, c, 0)
    expected = zero(c)
    GeometricOptimizers._pack!(expected, 0, GeometricOptimizers._metric_inverse!!(geo, pt, v))
    @test near(Q * c, expected; tol = 256 * eps(T))
    # the gradient in the metric is `M⁻¹` of the derivative, and the two differ here
    derivative = zero(c)
    GeometricOptimizers._pack!(
        derivative, 0, GeometricOptimizers._derivative_rep!!(geo, pt, s.state.g))
    gradient = zero(c)
    GeometricOptimizers._pack!(gradient, 0, gradient_rep!!(v, geo, pt, s.state.g))
    @test near(Q * derivative, gradient; tol = 256 * eps(T))
    @test !near(derivative, gradient; tol = 0.1)
end

@testset "The value after three steps, $T" for T in REAL_ELTYPES
    (U, G), (Y, H) = fixtures(T)
    for (prob, x, p, η, values) in (
        (LINEAR, Y, H, 0.05, (-0.77242147, 0.59068711, 0.07524873, -0.77242147)),
        (DISTANCE, U, T[2 2; 0 1], 0.25,
        (0.162418047, 0.211153528, 0.401590695, 0.162418047)),
    # no pair passes the curvature test, so each step is one of `GradientMethod`
        (LINEAR, U, G, 0.05, ntuple(_ -> -3.355516800, 4)))
        for (method, f) in zip(METHODS, values)
            z, status = solve(
                prob, x, method(; linesearch = Static(η)), p; max_iterations = 3, g_reltol = 0)
            @test typeof(z) === typeof(x) && status.f isa T
            @test stated(status.f, f)
            @test status.code === MAXITERS
            @test status.f_calls == status.g_calls == 4
        end
    end
    gradient = last(solve(LINEAR, U, GradientMethod(; linesearch = Static(0.05)), G;
        max_iterations = 3, g_reltol = 0))
    for method in METHODS
        status = last(solve(LINEAR, U, method(; linesearch = Static(0.05)), G;
            max_iterations = 3, g_reltol = 0))
        @test near(status.f, gradient.f)
    end
end

@testset "The tests of a pair, $T" for T in REAL_ELTYPES
    for (φ, steps, expected) in (
        # the cautious guard rejects the first pair, and accepts it from a start a little above
            (1.26057550665572, 2, 0.499402277), (1.260791875325893, 2, 0.291961346),
        # the first pair is used and the second one empties the memory
            (2, 3, 0.410789170),
        # the first pair has negative curvature
            (1, 2, 0.420890989)),
        method in METHODS

        linesearch = Static(1 / 2)
        x, status = solve(PAIR, BiorthogonalManifold(T[φ 1/φ]),
            method(; linesearch, representation = GEODESIC), one(T);
            max_iterations = steps, g_reltol = 0)
        @test x.A isa Matrix{T} && stated(x.A[1], expected)
        @test status.f_calls == status.g_calls == steps + 1
    end
    # The guard decides on the first pair. The metric is nearly the same at the two ends of that step, so
    # these rows do not show at which end the guard takes `‖s‖`.
    for (φ, used) in ((1.26057550665572, false), (1.260791875325893, true)),
        method in METHODS

        s = init(PAIR, BiorthogonalManifold(T[φ 1/φ]),
            method(; linesearch = Static(1 / 2), representation = GEODESIC), one(T))
        step!!(s)
        @test is_empty(s.state.method_state) != used
    end
end

@testset "The tests of a pair do not depend on the scale of `f`, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem((Y, σ) -> σ * (Y.A[1] - Y.A[2]);
        gradient = (g, Y, σ) -> (g[1] = σ; g[2] = -σ; nothing))
    for σ in (T(1e-10), T(1e10)), method in METHODS,
        (φ, used) in ((1.2604, false), (1.261, true))
        s = init(prob, BiorthogonalManifold(T[φ 1/φ]),
            method(; linesearch = Static(1 / (2 * Float64(σ))), representation = GEODESIC), σ)
        step!!(s)
        @test is_empty(s.state.method_state) != used
    end
end

@testset "`_derivative_norm` scales without intermediate overflow or underflow" begin
    for (T, scales) in (
        (Float16, (Float16(100), Float16(1e-3))),
        (Float32, (1.0f20, 1.0f-25)),
        (Float64, (1e160, 1e-200)))
        for Y in (first(symplectic_fixture(T)), first(biorthogonal_fixture(T)))
            geo = GeometricOptimizers.geometry(Y)
            pt = point(geo, Y, Xoshiro(1))
            c = zero_vector(geo, pt)
            @test iszero(GeometricOptimizers._derivative_norm(geo, pt, c))
            c.v .= one(T)
            unit = GeometricOptimizers._derivative_norm(geo, pt, c)
            @test unit isa T && isfinite(unit) && unit > 0
            for s in scales
                c.v .= s
                got = GeometricOptimizers._derivative_norm(geo, pt, c)
                @test got isa T && isfinite(got)
                @test isapprox(got, s * unit; rtol = 8 * eps(T))
            end
            c.v .= T(Inf)
            @test isinf(GeometricOptimizers._derivative_norm(geo, pt, c))
            c.v .= T(NaN)
            @test isnan(GeometricOptimizers._derivative_norm(geo, pt, c))
        end
    end
    # A tree combines leaves with `hypot` and handles a zero or empty section leaf.
    for T in REAL_ELTYPES
        scale = T === Float32 ? 1.0f-25 : 1e-200
        x, p = section_tree(T)
        s = prepared(TREE, x, BFGS(), p)
        (; geo, pt) = s.state
        v = zero_vector(geo, pt)
        d = GeometricOptimizers._tangent_length(v)
        GeometricOptimizers._unpack!(v, ones(T, d), 0)
        unit = GeometricOptimizers._derivative_norm(geo, pt, v)
        GeometricOptimizers._unpack!(v, fill(scale, d), 0)
        got = GeometricOptimizers._derivative_norm(geo, pt, v)
        @test got isa T && isfinite(got) && isapprox(got, scale * unit; rtol = 16 * eps(T))
        # Empty section leaf beside a dense leaf gives the dense leaf's norm.
        xe = NetworkParameters((;
            Sp = SymplecticStiefelManifold(zeros(T, 0, 0)), W = ones(T, 2)))
        pe = (; Sp = zeros(T, 0, 0), W = zeros(T, 2))
        se = prepared(
            OptimizationProblem((x, p) -> sum(abs2, x.W) / 2;
                gradient = (g, x, p) -> (g.Sp .= 0; g.W .= x.W; nothing)),
            xe, BFGS(), pe)
        ve = zero_vector(se.state.geo, se.state.pt)
        ve.W .= T[3, 4]
        @test isapprox(GeometricOptimizers._derivative_norm(se.state.geo, se.state.pt, ve),
            T(5); rtol = 8 * eps(T))
    end
    # `LBFGS` accepts a positive-curvature pair even when `‖y‖²` would underflow or overflow.
    prob = OptimizationProblem((Y, σ) -> σ * (Y.A[1] - Y.A[2]);
        gradient = (g, Y, σ) -> (g[1] = σ; g[2] = -σ; nothing))
    for σ in (1.0f-25, 1.0f20), method in (scaled, unscaled),
        (φ, used) in ((1.2604f0, false), (1.261f0, true))
        s = init(prob, BiorthogonalManifold(Float32[φ 1/φ]),
            method(; linesearch = Static(1 / (2 * Float64(σ))), representation = GEODESIC), σ)
        step!!(s)
        @test is_empty(s.state.method_state) != used
    end
end

@testset "A direction that round-off can decide, $T" for T in REAL_ELTYPES
    for (method, f) in ((BFGS, 0.576442186), (DFP, 0.578024464))
        s = init(
            DISTANCE, first(symplectic_fixture(T)), method(; linesearch = Static(0.25)),
            T[2 2; 0 1]; g_reltol = 0)
        step!!(s)
        ms = s.state.method_state
        @test !ms.fresh
        ms.Q .*= -1
        @test stated(step!!(s).f, 0.738380621)
        @test !ms.scale_due && !ms.fresh
        @test stated(step!!(s).f, f)
    end
    # `LBFGS` takes `-g` in place of a direction that ascends, and keeps its pair
    for method in (scaled, unscaled)
        s = init(
            DISTANCE, first(symplectic_fixture(T)), method(; linesearch = Static(0.25)),
            T[2 2; 0 1]; g_reltol = 0)
        step!!(s)
        (; geo, pt, g, method_state) = s.state
        method_state.γ *= -1
        method_state.ρ .= 0
        GeometricOptimizers.direction!!(s.state, s.method)
        @test method_state.steepest && method_state.npairs == 1
        @test s.state.ξ.v == -gradient_rep!!(zero_vector(geo, pt), geo, pt, g).v
    end
end

@testset "`M⁻¹` that round-off or overflow spoils, $T" for T in REAL_ELTYPES
    U, _ = symplectic_fixture(T)
    Y, _ = biorthogonal_fixture(T)
    geo = GeometricOptimizers.geometry(U)
    dense(geo, pt, d) = GeometricOptimizers._set_metric_inverse!(zeros(T, d, d), geo, pt)
    # offer the pair of the step `ξ = 1` and the derivative `y` from the start `prev_pt`, whose gradient is 0
    function offer(method, x, prev_pt, y; sy = maximum(abs, y))
        s = prepared(DISTANCE, x, method(), x.A)
        s.state.ξ.v .= 1
        s.state.method_state.y .= y
        GeometricOptimizers._update_section_method!!(
            s.state, s.method, one(T), sy, prev_pt, zero(x.A))
        s.state.method_state
    end
    negative, undefined = 0, 0
    for V in ill_conditioned_points(T)
        pt = point(geo, V, Xoshiro(1))
        Q = dense(geo, pt, 3)
        vectors = eigen(Symmetric(Q)).vectors
        for y in eachcol(vectors)
            c = zero_vector(geo, pt)
            c.v .= y
            if sum(c.v .* GeometricOptimizers._metric_inverse!!(geo, pt, c).v) ≤ 0
                undefined += 1
                @test isnan(GeometricOptimizers._derivative_norm(geo, pt, c))
            end
        end
        y = vectors[:, 1]
        y' * (Q * y) < 0 || continue
        negative += 1
        for method in (BFGS, DFP)
            ms = offer(method, U, pt, y)
            @test is_empty(ms) && ms.Q == I
        end
    end
    @test negative > 0 && undefined > 0
    # `M⁻¹` is finite, and `yᵀM⁻¹y` overflows
    geo = GeometricOptimizers.geometry(Y)
    pt = point(geo, Y, Xoshiro(1))
    d = length(zero_vector(geo, pt).v)
    y = zeros(T, d)
    y[1] = floatmax(T)^(1 // 4)
    for method in (BFGS, DFP)
        @test !is_empty(offer(method, Y, pt, y))
        # the cautious test accepts this pair, and the curvature test rejects it
        @test is_empty(offer(method, Y, pt, y; sy = maximum(y) * T(1e-9)))
    end
    pt.Y.A .*= floatmax(T)^(3 // 8)
    pt.λ .*= floatmax(T)^(3 // 8)
    @test all(isfinite, dense(geo, pt, d)) && y' * (dense(geo, pt, d) * y) == Inf
    for method in (BFGS, DFP)
        ms = offer(method, Y, pt, y)
        @test is_empty(ms) && ms.Q == I
    end
end

# Offer the pair of the step `s = ξ` and the derivative `y` to an empty memory. The step starts at
# `prev_pt`, where the gradient is `prev_g`, and the gradient at its end follows from `y`.
function offer_pair!(s, prev_pt, prev_g, y)
    (; geo, pt) = s.state
    c = zero_vector(geo, pt)
    c.v .= GeometricOptimizers._derivative_rep!!(geo, prev_pt, prev_g).v .+ y
    s.state.g .= GeometricOptimizers._euclidean_covector(pt, c.D)
    GeometricOptimizers.reset_method!!(s.state, s.method)
    GeometricOptimizers.update_method!!(
        s.state, s.method, one(eltype(y)), nothing, prev_pt, prev_g)
    s
end

@testset "The points of the norms of the cautious test, $T" for T in REAL_ELTYPES
    for (x, z, G) in (
            (
            SymplecticStiefelManifold(T[1 2; 0 1]), SymplecticStiefelManifold(T[1 5; 0 1]),
            T[1 2; 3 -1]),
            (BiorthogonalManifold(T[1 1]), BiorthogonalManifold(T[3 1/3]), T[2 1])),
        method in METHODS

        s = prepared(DISTANCE, x, method(), G)
        (; geo, pt) = s.state
        s.state.ξ.v .= 1
        prev_pt = point(geo, z, Xoshiro(73))
        step(pt) = GeometricOptimizers.riemannian_norm(geo, pt, s.state.ξ)
        gradient(pt, g) = GeometricOptimizers._riemannian_gradient_norm(geo, pt, g)
        bound = T(1e-4) * gradient(prev_pt, G) * step(pt)^2
        d = length(s.state.ξ.v)
        for (factor, used) in ((0.95, false), (1.05, true))
            offer_pair!(s, prev_pt, G, fill(T(factor) * bound / d, d))
            @test is_empty(s.state.method_state) != used
            # the two points give norms that differ by more than the factors of the bound
            @test abs(step(prev_pt) / step(pt) - 1) > 0.1
            @test abs(gradient(prev_pt, G) / gradient(pt, s.state.g) - 1) > 0.1
        end
    end
end

@testset "The curvature test alone, $T" for T in REAL_ELTYPES
    for (x, z) in (
            (
            SymplecticStiefelManifold(T[1 2; 0 1]), SymplecticStiefelManifold(T[1 5; 0 1])),
            (BiorthogonalManifold(T[1 2 1 0; 0 1 -2 1]),
            BiorthogonalManifold(T[1 5 1 0; 0 1 -5 1]))),
        method in METHODS

        s = prepared(DISTANCE, x, method(), x.A)
        (; geo, pt) = s.state
        s.state.ξ.v .= 0
        s.state.ξ.v[1] = 1
        prev_pt = point(geo, z, Xoshiro(74))
        y = zero(s.state.ξ.v)
        y[2] = 1
        c = zero_vector(geo, pt)
        c.v .= y
        step(pt) = GeometricOptimizers.riemannian_norm(geo, pt, s.state.ξ)
        derivative(pt) = GeometricOptimizers._derivative_norm(geo, pt, c)
        # the two points give norms that differ by more than the factors of the bound
        @test abs(step(prev_pt) / step(pt) - 1) > 0.1
        @test abs(derivative(prev_pt) / derivative(pt) - 1) > 0.1
        bound = T(1e-8) * step(pt) * derivative(pt)
        # the gradient at the start is 0, so the cautious test accepts each pair with `⟨s, y⟩ ≥ 0`, and the
        # gradient at the end holds `⟨s, y⟩` without cancellation
        for (factor, used) in ((0.95, false), (1.05, true))
            y[1] = T(factor) * bound
            offer_pair!(s, prev_pt, zero(x.A), y)
            @test is_empty(s.state.method_state) != used
        end
    end
end

@testset "The state of the memory, $T" for T in REAL_ELTYPES
    U, _ = symplectic_fixture(T)
    C = T[2 2; 0 1]
    stepped(method) = (s = init(DISTANCE, U, method(; linesearch = Static(0.25)), C);
        step!!(s);
        s)
    derivative(s) = copy(GeometricOptimizers._derivative_rep!!(s.state.geo, s.state.pt, s.state.g).v)
    for method in (BFGS, DFP)
        s = stepped(method)
        ms = s.state.method_state
        # `Q = I` does not give steepest descent here
        ms.Q .= [i == j for i in 1:3, j in 1:3]
        GeometricOptimizers.direction!!(s.state, s.method)
        @test !ms.steepest && near(s.state.ξ.v, -derivative(s))
        # a copy takes `fresh` too
        copied = GeometricOptimizers._alloc_method_state_like(ms)
        for fresh in (true, false)
            ms.fresh = fresh
            copied.fresh = !fresh
            GeometricOptimizers._copy_method_state!!(copied, ms)
            @test copied.fresh == fresh
        end
        # a zero gradient does not keep a matrix that is not finite
        ms.Q .= T(NaN)
        s.state.g .= 0
        GeometricOptimizers.direction!!(s.state, s.method)
        @test ms.steepest && ms.scale_due && is_empty(ms) && iszero(s.state.ξ.v)
    end
    for method in (scaled, unscaled)
        # `⟨s, y⟩` of a stored pair is not computed again
        s = stepped(method)
        ms = s.state.method_state
        j = ms.newest
        ms.ρ[j] *= T(1.01)
        ρ = ms.ρ[j]
        step!!(s)
        @test ms.npairs == 2 && ms.ρ[j] == ρ
        # a direction with the coordinates of `-d` is not steepest descent: here `M = 2` and `θ = 2`
        s = prepared(PAIR, BiorthogonalManifold(T[1 1]), method(), one(T))
        ms = s.state.method_state
        ms.npairs, ms.γ = 1, 2
        ms.ρ .= 0
        ms.base === nothing ||
            GeometricOptimizers.copy_point!!(ms.base, s.state.geo, s.state.pt)
        GeometricOptimizers.direction!!(s.state, s.method)
        @test s.state.ξ.v == -derivative(s) && !ms.steepest
    end
    # only `initial = :bfgs` on these manifolds holds a second point
    W = StiefelManifold(T[1 0; 0 1; 0 0])
    base(x, method) = init(DISTANCE, x, method(), x.A).state.method_state.base
    @test base(U, scaled) === base(W, scaled) === base(W, unscaled) === nothing
    @test base(U, unscaled) !== nothing
end

@testset "A change of the section, $T" for T in REAL_ELTYPES
    rng = Xoshiro(53)
    for Y in (symplectic_draw(rng, T, 8, 2), biorthogonal_draw(rng, T, 5, 4))
        C = T.(Y.A .+ randn(rng, size(Y)...) ./ 10)
        for method in METHODS
            m = method(; linesearch = Static(0.25))
            a = init(DISTANCE, Y, m, C; rng = Xoshiro(54))
            b = init(DISTANCE, Y, m, C; rng = Xoshiro(54))
            set_section!(b.state.pt, b.state.prev_pt, other_section(Y, Float64.(a.state.pt.λ)))
            for k in 1:15
                sa, sb = step!!(a), step!!(b)
                @test near(a.state.x.A, b.state.x.A; tol = 128 * eps(T))
                @test near(sa.gnorm, sb.gnorm; tol = 128 * eps(T))
                @test near(sa.stepnorm, sb.stepnorm; tol = 128 * eps(T))
                @test sa.f_calls == sa.g_calls == k + 1
            end
            @test !near(a.state.pt.λ, b.state.pt.λ; tol = 0.1)
            @test !near(a.state.x.A, Y.A; tol = 1e-3)
            @test !is_empty(a.state.method_state)
        end
    end
end

@testset "Failed searches, $T" for T in REAL_ELTYPES
    Y = BiorthogonalManifold(T[2 1/2])
    for method in METHODS
        # the value stays and the slope descends: the first search is along `-g` and is the only one
        s = init(PAIR, Y, method(; linesearch = Backtracking()), zero(T))
        status = step!!(s)
        @test status.code === STALLED && status.linesearch_failures == 1
        @test s.state.x.A == Y.A
        # with a pair, a second search along `-g` follows
        s = init(PAIR, Y, method(; linesearch = Backtracking()), one(T))
        step!!(s)
        @test !is_empty(s.state.method_state)
        x = copy(s.state.x.A)
        status = step!!(s, zero(T))
        @test status.code === STALLED && status.linesearch_failures == 2
        @test is_empty(s.state.method_state)
        @test s.state.x.A == x
    end
end

@testset "A trial that is not finite, $T" for T in REAL_ELTYPES
    # the second step leaves the domain `φ ≥ 1` of the value
    prob = OptimizationProblem((Y, p) -> Y.A[1] ≥ 1 ? Y.A[1] - Y.A[2] : T(NaN);
        gradient = (g, Y, p) -> (g[1] = 1; g[2] = -1; nothing))
    for method in METHODS
        s = init(prob, BiorthogonalManifold(T[2 1/2]),
            method(; linesearch = Static(1 / 2), representation = GEODESIC))
        @test step!!(s).code === MAXITERS
        x = copy(s.state.x.A)
        status = step!!(s)
        @test status.code === NONFINITE && status.linesearch_failures == 0
        @test status.iterations == 1
        @test s.state.x.A == x && !is_empty(s.state.method_state)
    end
end

@testset "`step!!(solver, p)` and an edit, $T" for T in REAL_ELTYPES
    rng = Xoshiro(55)
    for Y in (symplectic_draw(rng, T, 6, 2), biorthogonal_draw(rng, T, 6, 4)),
        method in METHODS

        C = T.(Y.A .+ randn(rng, size(Y)...) ./ 10)
        m = method(; linesearch = Static(0.25))
        draws = Xoshiro(56)
        a = init(DISTANCE, Y, m, C; rng = draws)
        b = init(DISTANCE, Y, m, C; rng = Xoshiro(56))
        after_init = copy(draws)
        for _ in 1:20
            step!!(a, C)
            step!!(b)
        end
        @test a.state.x.A == b.state.x.A && a.state.pt.λ == b.state.pt.λ
        @test draws == after_init
        @test !is_empty(a.state.method_state)
        a.state.x.A .= Y.A
        step!!(a, C)
        fresh = init(DISTANCE, Y, m, C; rng = Xoshiro(3))
        step!!(fresh)
        @test near(a.state.x.A, fresh.state.x.A; tol = 16 * eps(T))
    end
    # an edit of one leaf empties the memory of the tree
    x, p = section_tree(T)
    for method in METHODS, k in (:Sp, :Bi)

        s = init(TREE, x, method(; linesearch = Static(1e-2)), p)
        foreach(_ -> step!!(s), 1:2)
        @test !is_empty(s.state.method_state)
        leaves(s.state.x)[k].A .= leaves(x)[k].A
        GeometricOptimizers.evaluate!!(s)
        @test is_empty(s.state.method_state)
    end
end

@testset "A second solve, $T" for T in REAL_ELTYPES
    U, _ = symplectic_fixture(T)
    for method in METHODS
        s = init(DISTANCE, U, method(; linesearch = Static(0.25)), T[2 2; 0 1];
            max_iterations = 3, g_reltol = 0)
        x = copy(solve!(s)[1].A)
        @test solve!(s, SymplecticStiefelManifold(copy(U.A)))[1].A == x
    end
end

@testset "Empty and drifted starts, $T" for T in REAL_ELTYPES
    for method in METHODS
        for MT in (SymplecticStiefelManifold, BiorthogonalManifold),
            dims in ((0, 0), (MT === BiorthogonalManifold ? 3 : 4, 0))

            E = zeros(T, dims...)
            x, status = solve(DISTANCE, MT(E), method(), E)
            @test status.code === SUCCESS && status.iterations == 0
            @test x.A isa Matrix{T} && size(x.A) == dims
        end
        for (Y, _) in fixtures(T)
            X = typeof(Y)(T(1.1) .* Y.A)
            _, status = solve(DISTANCE, X, method(), T.(Y.A); max_iterations = 200)
            @test status.code === SUCCESS && status.iterations > 0
        end
    end
end

@testset "Ill-conditioned points, $T" for T in REAL_ELTYPES
    C = T[0 1; 3 -2]
    for method in METHODS, linesearch in (Static(0.01), nothing)

        @test all(ill_conditioned_points(T)) do U
            status = last(solve(DISTANCE, U, method(; linesearch), C; max_iterations = 5))
            status.stepnorm isa T && isfinite(status.stepnorm)
        end
    end
end

@testset "Refusals, $T" for T in REAL_ELTYPES
    projected = Lift(; retraction = Geodesic(ProjectedSkew()))
    for (Y, G) in fixtures(T), method in METHODS

        name = nameof(typeof(Y))
        off = typeof(Y)(zero(Y.A))
        for start in (identity, Y -> NetworkParameters((; l = (; Y), W = ones(T, 2))))
            for (options, keywords, hint) in (
                ((; representation = Ambient()), (;), "`Lift()`"),
                ((; representation = Ambient(; metric = CanonicalLikeMetric())),
                (;), "`Lift()`"),
                ((; representation = projected), (;), "`Cayley()`"),
                ((;), (; reorthonormalize_every = 2), "`reorthonormalize_every = 0`"))
                # the symplectic manifold has a projection
                Y isa SymplecticStiefelManifold && !isempty(keywords) && continue
                message = refusal(() -> init(
                    LINEAR, start(Y), method(; options...), G; keywords...))
                @test occursin("`$name`", message) && occursin(hint, message)
            end
            message = refusal(() -> init(LINEAR, start(off), method(), G))
            @test occursin("`$name`", message) && occursin("drift", message)
            message = refusal(
                () -> TrainingOptimizer(LINEAR, start(Y), method(), G; step_size = 0.1))
            @test occursin("whose step belongs to `solve`", message)
        end
        wide = getproperty(GeometricOptimizers, name)(big.(Y.A))
        for start in (wide, NetworkParameters((; l = (; Y = wide))))
            message = refusal(() -> init(LINEAR, start, method(), G))
            @test occursin("`$name`", message) && occursin("BigFloat", message)
        end
    end
end

@testset "A step is inferred, $(nameof(typeof(Y)))" for Y in (
    symplectic_draw(Xoshiro(1), Float64, 6, 2), biorthogonal_draw(Xoshiro(1), Float64, 6, 4))
    for method in (BFGS(), DFP(), LBFGS(), LBFGS(; initial = :bfgs))
        s = init(DISTANCE, Y, method, Y.A .+ 0.1)
        step!!(s)
        @test !is_empty(s.state.method_state)
        @test (@inferred step!!(s)).iterations == 2
    end
end
