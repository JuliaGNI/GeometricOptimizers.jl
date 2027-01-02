# `RiemannianTrustRegion` on arrays: the truncated conjugate-gradient step against closed forms, the ratio
# and the radius, the codes of a refused step, the round-off rule, the products by differences, the range,
# the evaluation counts, the entry points and the refusals.

using ForwardDiff: ForwardDiff
using GeometricOptimizers
using GeometricOptimizers: evaluate!!, MAXITERS, NONFINITE, product_at!!, STALLED, step!!,
                           SUCCESS
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using LinearAlgebra: Diagonal, dot, mul!, norm, normalize
using NeuralNetworkParameters: NetworkParameters
using Random: Xoshiro
using Test
using ADTypes: AutoForwardDiff, AutoZygote

include("../helpers/eltypes.jl")
include("../helpers/allocations.jl")

const TR = RiemannianTrustRegion

# The problem of `n` steps from `x₀`: the solver and its last status.
function steps(prob, x₀, method, p = nothing; n = 1, kw...)
    solver = init(prob, x₀, method, p; kw...)
    status = step!!(solver)
    for _ in 2:n
        status = step!!(solver)
    end
    solver, status
end

function is_close(x, expected::Vector{T}) where {T}
    x isa Vector{T} && isapprox(x, expected; rtol = 16 * eps(T))
end

# `xᵀAx/2 + bᵀx` with `p = (A, b)` and its exact product.
const QUADRATIC = OptimizationProblem((x, p) -> dot(x, p[1], x) / 2 + dot(p[2], x);
    gradient = (g, x, p) -> (mul!(g, p[1], x); g .+= p[2]; nothing),
    hvp = (Hv, x, v, p) -> mul!(Hv, p[1], v))
function quadratic_step(T, A, b, method)
    solver, status = steps(QUADRATIC, zeros(T, length(b)), method, (T.(A), T.(b)))
    @test status.iterations == 1
    solver.state.x, status
end

# `x²/2` with the product `c v`, which is exact for `c = 1`.
function parabola(c)
    OptimizationProblem((x, p) -> x[1]^2 / 2;
        gradient = (g, x, p) -> (g[1] = x[1]; nothing),
        hvp = (Hv, x, v, p) -> (Hv[1] = oftype(v[1], c) * v[1]; nothing))
end

# The point of norm `Δ` on the segment from `a`, inside the sphere, through `b`.
function on_sphere(a, b, Δ)
    u = b - a
    A, B, C = dot(u, u), dot(a, u), dot(a, a) - Δ^2
    a + (-B + sqrt(B^2 - A * C)) / A * u
end
# The first step of the conjugate gradients on `gᵀη + ηᵀHη/2`, and a point of their second segment.
function two_segments(H, g)
    H, g = big.(H), big.(g)
    η₁ = -dot(g, g) / dot(g, H * g) * g
    r = g + H * η₁
    η₁, η₁ - r - dot(r, r) / dot(g, g) * g
end

# A convex objective on a vector with the smallest curvature 1. `s` scales it.
fc(x, s) = s * (sum(cosh, x) + sum(abs2, diff(x)) / 2 + x[1])
function fc_gradient!(g, x, s)
    g .= sinh.(x)
    g[1] += 1
    for i in 2:length(x)
        d = x[i] - x[i - 1]
        g[i] += d
        g[i - 1] -= d
    end
    g .*= s
    nothing
end
# The return value of an `hvp` is not read, so this one returns something else.
function fc_product!(Hv, x, v, s)
    Hv .= cosh.(x) .* v
    for i in 2:length(x)
        d = v[i] - v[i - 1]
        Hv[i] += d
        Hv[i - 1] -= d
    end
    Hv .*= s
    "not read"
end
const FC = OptimizationProblem(fc; gradient = fc_gradient!, hvp = fc_product!)
const FC_DIFFERENCES = OptimizationProblem(fc; gradient = fc_gradient!)
fc_start(T) = T[1.5, -2, 0.75, 2.5, -1]
fc_gradient(x::Vector{T}) where {T} = (g = similar(x); fc_gradient!(g, x, one(T)); g)

# The minimiser of `fc` by plain Newton iterations in `BigFloat`.
function fc_minimiser(::Type{T}) where {T}
    x = zeros(BigFloat, 5)
    for _ in 1:12
        x -= ForwardDiff.hessian(v -> fc(v, 1), x) \ fc_gradient(x)
    end
    norm(fc_gradient(x)) < 1e-70 || error("the reference iteration did not converge")
    T.(x)
end

@testset "The inner iteration on a convex model, $T" for T in REAL_ELTYPES
    A, b = Diagonal([4, 1]), [3, 4]
    η₁, _ = two_segments(A, b)
    x, status = quadratic_step(T, A, b, TR(; radius = 10))
    @test is_close(x, T[-3 / 4, -4])
    @test status.hvp_calls == 2
    @test is_close(quadratic_step(T, A, b, TR(; radius = 1))[1], T[-3 / 5, -4 / 5])
    x, _ = quadratic_step(T, A, b, TR(; radius = 3))
    @test is_close(x, T.(on_sphere(η₁, [-3 // 4, -4], 3)))
    @test isapprox(x, T[-1.1612949, -2.7661154]; atol = 16 * eps(Float32))
    # the second segment leaves the ball although the squares of its two parts sum to less than Δ²
    x, _ = quadratic_step(T, A, b, TR(; radius = 3.5))
    @test is_close(x, T.(on_sphere(η₁, [-3 // 4, -4], 7 // 2)))
    # the cap
    x, status = quadratic_step(T, A, b, TR(; radius = 10, inner_iterations = 1))
    @test is_close(x, T[-75 / 52, -25 / 13])
    @test status.hvp_calls == 1
    # the number of entries caps the products too: with this matrix, which is not symmetric, the residual
    # keeps its norm
    for inner_iterations in (nothing, 100)
        _, status = quadratic_step(
            T, [1 1; -1 1], [3, 4], TR(; radius = 1e6, inner_iterations))
        @test status.hvp_calls == 2
    end
    # a minimiser of the model on the sphere itself
    @test is_close(quadratic_step(T, Diagonal([1, 1]), [3, 4], TR(; radius = 5))[1], T[-3, -4])
end

@testset "The point on the sphere, $T" for T in REAL_ELTYPES
    for a in (0, 0.25, 0.75, 1 - 2.0^-10), c in (-1, -0.5, 0, 0.5, 1) .* a

        A, C = big(a), big(c)
        b = GeometricOptimizers._to_unit_sphere(T(a), T(c))
        @test b isa T
        @test isapprox(b, T(-C + sqrt(C^2 + 1 - A^2)); rtol = 8 * eps(T))
    end
    # a length above the radius by rounding
    for c in (0, 0.5)
        @test GeometricOptimizers._to_unit_sphere(nextfloat(one(T)), T(c)) === zero(T)
    end
end

@testset "Negative and zero curvature, $T" for T in REAL_ELTYPES
    @test is_close(quadratic_step(T, Diagonal([1, -3]), [2, 2], TR(; radius = 4))[1],
        T[-2sqrt(2), -2sqrt(2)])
    # the second direction is the first one of negative curvature
    A, b = Diagonal([4, -1]), [4, 1 // 2]
    x, status = quadratic_step(T, A, b, TR(; radius = 2))
    @test is_close(x, T.(on_sphere(two_segments(A, b)..., 2)))
    @test isapprox(x, T[-1.0684587, -1.6906791]; atol = 16 * eps(Float32))
    @test status.hvp_calls == 2
    # a zero product, as that of a linear objective
    x, _ = quadratic_step(T, zeros(2, 2), [1, 2], TR(; radius = 1))
    @test is_close(x, T[-1 / sqrt(5), -2 / sqrt(5)])
end

@testset "A singular Hessian, $T" for T in REAL_ELTYPES
    # a gradient in the range: the nearest minimiser
    plane = OptimizationProblem((x, p) -> (x[1] + x[2] - 1)^2;
        gradient = (g, x, p) -> (g .= 2 * (x[1] + x[2] - 1); nothing),
        hvp = (Hv, x, v, p) -> (Hv .= 2 * (v[1] + v[2]); nothing))
    solver, status = steps(plane, T[1, 2], TR(; radius = 10))
    @test solver.state.x isa Vector{T}
    @test norm(solver.state.x - T[0, 1]) ≤ 16 * eps(T)
    @test status.hvp_calls == 1 && status.code === SUCCESS
    # a gradient with a part in the null space: along it to the boundary
    x, _ = quadratic_step(T, Diagonal([1, 0]), [1, 1], TR(; radius = 5))
    @test is_close(x, T[-2, -sqrt(21)])
end

@testset "The ratio and the radius, $T" for T in REAL_ELTYPES
    function parabola_steps(c, x₀, n; kw...)
        steps(parabola(c), T[x₀], TR(; kw...); n)
    end
    # an accepted step with a small ratio shortens the radius to a quarter of the step
    solver, status = parabola_steps(0.55, 1, 2; radius = 10)
    @test is_close(solver.state.x, T[-4 / 11])
    @test status.f_calls == 3 && status.iterations == 2
    # a refused trial is repeated with the shorter radius
    solver, status = parabola_steps(0.51, 1, 1; radius = 10)
    @test is_close(solver.state.x, T[26 / 51])
    @test status.f_calls == 3 && status.iterations == 1
    # an interior step of `parabola(c)` has the ratio 2 − 1/c: 0.125 is accepted
    solver, status = parabola_steps(1 / 1.875, 1, 1; radius = 10)
    @test is_close(solver.state.x, T[-0.875])
    @test status.f_calls == 2 && status.iterations == 1
    # 0.225 shortens the radius to a quarter of the step 1.775, which ends the next step
    solver, status = parabola_steps(1 / 1.775, 1, 2; radius = 10)
    @test is_close(solver.state.x, T[-0.775 + 1.775 / 4])
    @test status.f_calls == 3 && status.iterations == 2
    # 0.4 keeps it, so the next step is an interior one too
    solver, status = parabola_steps(1 / 1.6, 1, 2; radius = 10)
    @test is_close(solver.state.x, T[0.36])
    @test status.f_calls == 3 && status.iterations == 2
    # a good step to the boundary doubles the radius up to its cap
    @test is_close(parabola_steps(0, 4, 2; radius = 1)[1].state.x, T[1])
    @test is_close(parabola_steps(0, 4, 2; radius = 1, max_radius = 1.5)[1].state.x, T[1.5])
    # a step to the boundary with a middling ratio keeps it
    @test is_close(parabola_steps(-2, 4, 2; radius = 1)[1].state.x, T[2])
    # and so does a good step inside. `step!!(solver, p)` keeps the radius and takes the new `p`.
    shifted = OptimizationProblem((x, p) -> (x[1] - p)^2 / 2;
        gradient = (g, x, p) -> (g[1] = x[1] - p; nothing),
        hvp = (Hv, x, v, p) -> (Hv[1] = v[1]; nothing))
    solver, _ = steps(shifted, T[0], TR(; radius = 2), T(1))
    @test is_close(solver.state.x, T[1])
    step!!(solver, T(100))
    @test is_close(solver.state.x, T[3])
    # a step whose minimiser is on the sphere itself is a step to the boundary
    solver, _ = steps(shifted, T[0], TR(), T(1))
    step!!(solver, T(100))
    @test is_close(solver.state.x, T[3])
    # a new solve resets it
    solver, _ = steps(parabola(0), T[4], TR(; radius = 1); max_iterations = 1)
    x, status = solve!(solver, T[4])
    @test is_close(x, T[3])
    @test status.code === MAXITERS && status.hvp_calls == 1
end

@testset "The parameters reach the product, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem((x, p) -> p[1] * x[1]^2 / 2 - p[2] * x[1];
        gradient = (g, x, p) -> (g[1] = p[1] * x[1] - p[2]; nothing),
        hvp = (Hv, x, v, p) -> (Hv[1] = p[1] * v[1]; nothing))
    solver, _ = steps(prob, T[1], TR(; radius = 10), T[1, 2])
    @test is_close(solver.state.x, T[2])
    step!!(solver, T[4, 2])
    @test is_close(solver.state.x, T[1 / 2])
end

@testset "Values and gradients that are not finite, $T" for T in REAL_ELTYPES
    for v in (Inf, NaN, -Inf)
        barrier = OptimizationProblem(
            (x, p) -> x[1] > 0 ? x[1] - log(x[1]) : oftype(x[1], v);
            gradient = (g, x, p) -> (g[1] = 1 - 1 / x[1]; nothing),
            hvp = (Hv, x, w, p) -> (Hv[1] = w[1] / x[1]^2; nothing))
        solver, status = steps(barrier, T[3], TR(; radius = 10))
        @test is_close(solver.state.x, T[1.5])
        @test status.f_calls == 3 && status.iterations == 1
        # no gradient at the refused trial
        @test status.g_calls == 2
    end
    # a trial point that overflows is refused, and no function of the problem gets it
    top = floatmax(T)
    finite_only(x) = isfinite(x[1]) || error("called at $(x[1])")
    downhill(x, p) = (finite_only(x); -x[1])
    slope!(g, x, p) = (finite_only(x); g[1] = -1; nothing)
    for kw in ((; gradient = slope!),
        (; value_and_gradient = (g, x, p) -> (slope!(g, x, p); downhill(x, p))))
        prob = OptimizationProblem(downhill; kw..., hvp = (Hv, x, v, p) -> (
            Hv[1] = 0; nothing))
        solver, status = steps(prob, [3 * (top / 4)], TR(; radius = top / 2))
        @test is_close(solver.state.x, [7 * (top / 8)])
        @test status.f_calls == 2 && status.g_calls == 2 && status.hvp_calls == 2
    end
    # doubling near `floatmax` keeps the radius finite so a subsequent overflowing trial can shorten it
    s_top = inv(top / 16)
    linear_top = OptimizationProblem((x, p) -> (finite_only(x); -s_top * x[1]);
        gradient = (g, x, p) -> (finite_only(x); g[1] = -s_top; nothing),
        hvp = (Hv, x, v, p) -> (Hv[1] = 0; nothing))
    solver, status = steps(linear_top, T[0], TR(; radius = top / 2))
    @test is_close(solver.state.x, [top / 2])
    @test solver.state.method_state.radius === top
    status = step!!(solver)
    @test is_close(solver.state.x, [3 * (top / 4)])
    @test status.iterations == 2
    # every trial is refused
    isolated = OptimizationProblem((x, p) -> oftype(x[1], x[1] == 0 ? 1 : NaN);
        gradient = (g, x, p) -> (g[1] = 1; nothing),
        hvp = (Hv, x, v, p) -> (Hv[1] = 0; nothing))
    solver, status = steps(isolated, T[0], TR())
    @test status.code === NONFINITE && status.iterations == 0
    @test status.f_calls == 51
    @test solver.state.x isa Vector{T} && solver.state.x == [0]
    # flat finite value with a non-finite trial gradient under the round-off slope rule
    flat_nan_grad = OptimizationProblem((x, p) -> one(x[1]);
        gradient = (g, x, p) -> (g[1] = x[1] == 0 ? one(x[1]) : oftype(x[1], NaN); nothing),
        hvp = (Hv, x, v, p) -> (Hv[1] = zero(v[1]); nothing))
    solver, status = steps(flat_nan_grad, T[0], TR())
    @test status.code === NONFINITE && status.iterations == 0
    @test status.f_calls == 51 && status.g_calls == 51
    @test solver.state.x isa Vector{T} && solver.state.x == [0]
    # repeated refusals that underflow the radius to 0 stop cleanly without jumping across a barrier
    tiny_r = T === Float32 ? 1.0f-20 : 1e-300
    underflow_barrier = OptimizationProblem(
        (x, p) -> (x[1] == 0 || x[1] ≥ T(0.5)) ? -x[1] : oftype(x[1], Inf);
        gradient = (g, x, p) -> (g[1] = -one(x[1]); nothing),
        hvp = (Hv, x, v, p) -> (Hv[1] = v[1]; nothing))
    solver, status = steps(underflow_barrier, T[0], TR(; radius = tiny_r))
    @test status.code === NONFINITE && status.iterations == 0
    @test status.f_calls < 51
    @test solver.state.x isa Vector{T} && solver.state.x == [0]
    # underflow on an everywhere-finite refused step returns STALLED rather than NONFINITE
    underflow_linear = OptimizationProblem((x, p) -> x[1];
        gradient = (g, x, p) -> (g[1] = -one(x[1]); nothing),
        hvp = (Hv, x, v, p) -> (Hv[1] = zero(v[1]); nothing))
    solver, status = steps(underflow_linear, T[0], TR(; radius = tiny_r))
    @test status.code === STALLED && status.iterations == 0
    @test status.f_calls < 51
    @test solver.state.x isa Vector{T} && solver.state.x == [0]
    # subnormal gradient and direction norms normalize without overflowing `inv`
    s_sub = floatmin(T) / 16
    subnormal_quad = OptimizationProblem(
        (x, p) -> s_sub * (x[1]^2 / 2 + 2 * x[2]^2);
        gradient = (g, x, p) -> (g[1] = s_sub * x[1]; g[2] = 4 * s_sub * x[2]; nothing),
        hvp = (Hv, x, v, p) -> (Hv[1] = s_sub * v[1]; Hv[2] = 4 * s_sub * v[2]; nothing))
    x_sub, st_sub = solve(subnormal_quad, T[1, 1], TR(; radius = 10))
    @test st_sub.code === SUCCESS && st_sub.iterations == 1 && st_sub.hvp_calls == 2
    @test norm(x_sub) ≤ 16 * eps(T)
    # a product
    solver, status = steps(parabola(NaN), T[1], TR())
    @test status.code === NONFINITE && status.hvp_calls == 1
    @test solver.state.x isa Vector{T} && solver.state.x == [1]
    solver, status = steps(parabola(NaN), T[0], TR())
    @test status.code === SUCCESS && status.hvp_calls == 0
    # the gradient test holds here, and the product is read first
    solver, status = steps(parabola(NaN), T[1], TR(); g_abstol = 2)
    @test status.code === NONFINITE && status.hvp_calls == 1
    @test solve(parabola(NaN), T[1], TR(); g_abstol = 2)[2].code === SUCCESS
    # the gradient at an accepted trial, and at the point of a difference
    kink = OptimizationProblem((x, p) -> x[1]^2 / 2; hvp = parabola(1).hvp,
        gradient = (g, x, p) -> (g[1] = x[1] == 0 ? oftype(x[1], NaN) : x[1]; nothing))
    solver, status = steps(kink, T[1], TR(; radius = 10))
    @test status.code === NONFINITE && status.iterations == 0
    @test solver.state.x isa Vector{T} && solver.state.x == [1]
    lone = OptimizationProblem((x, p) -> x[1]^2 / 2;
        gradient = (g, x, p) -> (g[1] = x[1] == 1 ? x[1] : oftype(x[1], NaN); nothing))
    solver, status = steps(lone, T[1], TR())
    @test status.code === NONFINITE
    @test status.f_calls == 1 && status.g_calls == 2
    @test solver.state.x isa Vector{T} && solver.state.x == [1]
end

@testset "A step without an accepted trial, $T" for T in REAL_ELTYPES
    # the gradient −1 is wrong for `p = 1`, and right for `p = −1`
    wrong = OptimizationProblem((x, p) -> p * x[1];
        gradient = (g, x, p) -> (g[1] = -1; nothing),
        hvp = (Hv, x, v, p) -> (Hv[1] = 0; nothing))
    solver, status = steps(wrong, T[0], TR(), T(1))
    @test status.code === STALLED && status.iterations == 0
    @test status.f_calls == 51 && status.linesearch_failures == 0
    @test solver.state.x isa Vector{T} && solver.state.x == [0]
    # the radius is that of before the step
    step!!(solver, T(-1))
    @test is_close(solver.state.x, T[1])
    # steps too short to change the value, which the slopes accept
    x, status = solve(wrong, T[1], TR(), T(1))
    @test status.code === STALLED && status.iterations == 10
    @test x isa Vector{T} && abs(x[1] - 1) ≤ 64 * eps(T)
    # a non-positive predicted decrease refuses an uphill trial even when actual / predicted > 1/10
    rng = Xoshiro(1)
    ω = T === Float32 ? T(500) : T(1e7)
    for _ in 1:40
        x₀ = T.(randn(rng, 4))
        A = T.(randn(rng, 4, 4))
        osc = OptimizationProblem(
            (x, p) -> sum(sin, ω .* (A * x)) + sum(abs2, x) / 2;
            gradient = (g, x, p) -> (g .= A' * (ω .* cos.(ω .* (A * x))) .+ x; nothing))
        f₀ = osc.f(x₀, nothing)
        solver, status = steps(osc, x₀, TR())
        if status.iterations == 1
            @test status.f ≤ f₀ + 4 * eps(T) * abs(f₀)
        end
    end
end

@testset "An exception after a refused trial, $T" for T in REAL_ELTYPES
    # the third value or the second product throws, once: the trial at −9 is refused before it
    for throws in (:f, :hvp)
        armed, values, products = Ref(true), Ref(0), Ref(0)
        function fail_once(here)
            here && armed[] || return nothing
            armed[] = false
            error("thrown by $throws")
        end
        prob = OptimizationProblem(
            (x, p) -> (values[] += 1;
                fail_once(throws === :f && values[] == 3);
                x[1]^2 / 2);
            gradient = (g, x, p) -> (g[1] = x[1]; nothing),
            hvp = (Hv, x, v, p) -> (products[] += 1;
                fail_once(throws === :hvp && products[] == 2);
                Hv[1] = v[1] / 10;
                nothing))
        solver = init(prob, T[1], TR(; radius = 100); max_iterations = 1)
        @test_throws "thrown by $throws" step!!(solver)
        # the iterate and the shorter radius stay
        @test solver.state.x isa Vector{T} && solver.state.x == [1]
        @test isapprox(solver.state.method_state.radius, T(2.5); rtol = 16 * eps(T))
        # the next step is correct, from that radius: trials at −1.5 and at 0.375
        calls = solver.state.f_calls
        status = step!!(solver)
        @test is_close(solver.state.x, T[0.375])
        @test status.iterations == 1 && status.f_calls == calls + 2
        # a new solve starts from `radius`: trials at −9, −1.5 and 0.375
        x, status = solve!(solver, T[1])
        @test is_close(x, T[0.375])
        @test status.iterations == 1 && status.f_calls == 4
    end
end

@testset "The round-off rule, $T" for T in REAL_ELTYPES
    x₀ = sqrt(eps(T)) / 8
    # a step to the minimiser whose value is higher by rounding error
    bump = OptimizationProblem(
        (x, p) -> 1 + x[1]^2 / 2 + (abs(x[1]) < p / 16 ? 2 * p^2 : zero(p));
        gradient = (g, x, p) -> (g[1] = x[1]; nothing),
        hvp = (Hv, x, v, p) -> (Hv[1] = v[1]; nothing))
    x, status = solve(bump, [x₀], TR(), sqrt(eps(T)))
    @test status.code === SUCCESS && status.iterations == 1
    @test x isa Vector{T} && x == [0]
    # a step past the minimiser by more than its start, with the same value
    flat = OptimizationProblem((x, p) -> 1 + x[1]^2 / 2;
        gradient = (g, x, p) -> (g[1] = x[1]; nothing),
        hvp = (Hv, x, v, p) -> (Hv[1] = v[1] / 3; nothing))
    solver, status = steps(flat, [x₀], TR())
    @test is_close(solver.state.x, [x₀ / 4])
    # the slopes of the two trials and the value of each
    @test status.f_calls == 3 && status.g_calls == 3
end

@testset "The inner tolerance, $T" for T in REAL_ELTYPES
    d = T.(exp10.(range(0, log10(50); length = 50)))
    x, status = solve(QUADRATIC, zeros(T, 50), TR(; radius = 1e6), (Diagonal(d), -d))
    @test x isa Vector{T} && status.code === SUCCESS
    @test status.iterations == (T === Float32 ? 3 : 4)
end

@testset "The product by differences, $T" for T in REAL_ELTYPES
    solver = init(FC_DIFFERENCES, fc_start(T), TR(), one(T))
    evaluate!!(solver; refresh = false)
    exact, product = zeros(T, 5), zeros(T, 5)
    errors = map(1:200) do seed
        v = normalize(T.(randn(Xoshiro(seed), 5)))
        product_at!!(product, solver.state, FC_DIFFERENCES, v, one(T))
        fc_product!(exact, fc_start(T), v, one(T))
        norm(product - exact) / norm(exact)
    end
    @test eltype(errors) === T
    @test maximum(errors) ≤ 8 * sqrt(eps(T))
    @test solver.state.hvp_calls == 200
    @test solver.state.g_calls == 201 && solver.state.f_calls == 1

    # the step of the difference has the scale of the iterate
    centred = OptimizationProblem((x, b) -> sum(abs2, x .- b) / 2;
        gradient = (g, x, b) -> (g .= x .- b; nothing))
    for (b, x₀, radius) in ((T(3e8) .* T[1, 2], T(9e8) .* T[1, 2], 3e9),
        (T[1, 2], T[0, 0], 10))
        x, status = solve(centred, x₀, TR(; radius), b)
        @test x isa Vector{T} && status.code === SUCCESS
        @test status.iterations == 1
    end

    saddle = OptimizationProblem((x, p) -> x[1]^2 - x[2]^2 + x[2]^4;
        gradient = (g, x, p) -> (g .= (2 * x[1], 4 * x[2]^3 - 2 * x[2]); nothing))
    x, status = solve(saddle, T[1, 0.1], TR())
    @test x isa Vector{T} && status.code === SUCCESS
    @test norm(x - T[0, 1 / sqrt(2)]) ≤ sqrt(eps(T))

    # the automatic gradient
    for prob in (OptimizationProblem(fc), OptimizationProblem(fc; gradient = AutoForwardDiff()))
        x, status = solve(prob, fc_start(T), TR(), one(T))
        @test x isa Vector{T} && status.code === SUCCESS
        @test status.hvp_calls > 0
        @test status.g_calls == status.iterations + 1 + status.hvp_calls
        @test norm(x - fc_minimiser(T)) ≤ 2 * sqrt(eps(T)) * norm(fc_gradient(fc_start(T)))
    end
end

@testset "The scale of the objective, $T" for T in REAL_ELTYPES
    bound = 2 * sqrt(eps(T)) * norm(fc_gradient(fc_start(T)))
    reference, _ = solve(FC, fc_start(T), TR(), one(T))
    for (prob, exact) in ((FC, true), (FC_DIFFERENCES, false)), s in (1, 3e-8, 3e8)

        x, status = solve(prob, fc_start(T), TR(), T(s))
        @test x isa Vector{T} && status.code === SUCCESS
        @test norm(x - fc_minimiser(T)) ≤ bound
        exact && @test norm(x - reference) ≤ 64 * eps(T) * norm(reference)
    end
end

@testset "The evaluations, $T" for T in REAL_ELTYPES
    values, gradients, pairs, products = (Ref(0) for _ in 1:4)
    # a dual number would fail the assertion of the type
    f(x, p) = (values[] += 1; fc(x::Vector{T}, p))
    gradient!(g, x, p) = (gradients[] += 1; fc_gradient!(g, x, p))
    pair!(g, x, p) = (pairs[] += 1; fc_gradient!(g, x, p); fc(x, p))
    hvp!(Hv, x, v, p) = (products[] += 1; fc_product!(Hv, x, v, p))
    for hvp in (hvp!, nothing),
        (kw, separate) in (((; gradient = gradient!), true),
            ((; value_and_gradient = pair!), false))

        foreach(c -> c[] = 0, (values, gradients, pairs, products))
        x, status = solve(OptimizationProblem(f; kw..., hvp), fc_start(T), TR(), one(T))
        @test x isa Vector{T} && status.code === SUCCESS
        k, m = status.iterations, status.hvp_calls
        @test k ≥ 3 && m ≥ k
        differences = hvp === nothing ? m : 0
        @test products[] == m - differences
        @test status.g_calls == k + 1 + differences
        # no trial of this solve is refused
        @test status.f_calls == k + 1 + (separate ? 0 : differences)
        @test (values[], gradients[], pairs[]) ==
              (separate ? (status.f_calls, status.g_calls, 0) : (0, 0, status.g_calls))
    end
    # with both functions a trial calls the combined one, and a difference the gradient alone
    foreach(c -> c[] = 0, (values, gradients, pairs, products))
    prob = OptimizationProblem(f; gradient = gradient!, value_and_gradient = pair!)
    _, status = solve(prob, fc_start(T), TR(), one(T))
    @test (values[], gradients[], pairs[]) == (0, status.hvp_calls, status.iterations + 1)
end

@testset "The entry points, $T" for T in REAL_ELTYPES
    x₁, status₁ = solve(FC, fc_start(T), TR(), one(T))
    solver = init(FC, zeros(T, 5), TR(), T(0.5))
    x, status = solve!(solver)
    @test x isa Vector{T} && status.code === SUCCESS && status.iterations ≥ 1
    y = fc_start(T)
    x, status = solve!(solver, y, one(T))
    @test x === y
    # the counts and the radius start afresh
    @test status === status₁ && x == x₁
    # a caller's loop runs the steps of a solve
    solver = init(FC, fc_start(T), TR(), one(T))
    for _ in 1:(status₁.iterations)
        step!!(solver)
    end
    @test solver.state.x isa Vector{T} && solver.state.x == x₁
end

@testset "An empty, a one-element, a matrix and a view start, $T" for T in REAL_ELTYPES
    square = OptimizationProblem((x, p) -> sum(abs2, x; init = zero(eltype(x))) / 2;
        gradient = (g, x, p) -> (g .= x; nothing),
        hvp = (Hv, x, v, p) -> (Hv .= v; nothing))
    for x₀ in (T[], T[3], T[1 2; 3 4], view(T[1, 2, 3, 4], 2:3))
        x, status = solve(square, x₀, TR(; radius = 10))
        @test status.code === SUCCESS && status.iterations == !isempty(x₀)
        @test eltype(x) === T && size(x) == size(x₀)
        @test norm(x) ≤ 16 * eps(T) * norm(x₀)
    end
    # the same steps for a matrix and for its entries in a vector
    weighted = OptimizationProblem((x, d) -> sum(d .* x .^ 2) / 2;
        gradient = (g, x, d) -> (g .= d .* x; nothing),
        hvp = (Hv, x, v, d) -> (Hv .= d .* v; nothing))
    X, D = T[1 -1 2; 3 1 -2], T[1 2 4; 8 3 5]
    matrix, _ = steps(weighted, X, TR(), D; n = 3)
    vector, _ = steps(weighted, vec(X), TR(), vec(D); n = 3)
    @test matrix.state.x isa Matrix{T}
    @test norm(vec(matrix.state.x) - vector.state.x) ≤ 64 * eps(T) * norm(X)
end

@testset "BigFloat" begin
    for prob in (FC, FC_DIFFERENCES)
        x, status = solve(prob, fc_start(BigFloat), TR(), big(1.0); g_reltol = 1e-40)
        @test x isa Vector{BigFloat} && status.code === SUCCESS
        @test norm(fc_gradient(x)) ≤ 1e-40 * norm(fc_gradient(fc_start(BigFloat)))
    end
end

@testset "Allocations and inference, $T" for T in REAL_ELTYPES
    weighted(x, p) = (s = zero(eltype(x));
        for i in eachindex(x, p)
            s += p[i] * x[i]^2 / 2
        end;
        s)
    weighted_gradient!(g, x, p) = (g .= p .* x; nothing)
    exact!(Hv, x, v, p) = (Hv .= p .* v; nothing)
    # half the curvature, so that the first trial of each step is refused
    half!(Hv, x, v, p) = (Hv .= T(0.51) .* p .* v; nothing)
    d = T[1, 4, 9]
    for (hvp, method, refuses) in ((exact!, TR(; radius = 1e-2, max_radius = 1e-2), false),
        (nothing, TR(; radius = 1e-2, max_radius = 1e-2), false),
        (half!, TR(; radius = 1e6), true))
        prob = OptimizationProblem(weighted; gradient = weighted_gradient!, hvp)
        solver = @inferred init(prob, T[1, 2, 3], method, d)
        @inferred step!!(solver)
        @test min_allocated(step!!, solver) == 0
        @test min_allocated(step!!, solver, d) == 0
        # every measured step moved
        @test solver.state.iterations == 13
        # the values of 13 accepted trials, of the start and of 6 new parameters
        @test (solver.state.f_calls > 13 + 1 + 6) == refuses
    end
    @test min_allocated(collect, T[1, 2]) > 0
end

@testset "The devices, $T" for T in REAL_ELTYPES
    allowscalar(false)
    prob = OptimizationProblem((x, d) -> sum(d .* x .^ 2) / 2 + sum(x .^ 4) / 4 - sum(x);
        gradient = (g, x, d) -> (g .= d .* x .+ x .^ 3 .- 1; nothing),
        hvp = (Hv, x, v, d) -> (Hv .= d .* v .+ 3 .* x .^ 2 .* v; nothing))
    x₀, d = T[1, -2, 3], T[1, 4, 10]
    host, device = init(prob, x₀, TR(), d), init(prob, JLArray(x₀), TR(), JLArray(d))
    for _ in 1:5
        step!!(host)
        step!!(device)
        @test device.state.x isa JLArray{T, 1}
        @test norm(Array(device.state.x) - host.state.x) ≤ 64 * eps(T) * norm(x₀)
    end
end

@testset "The method" begin
    @test TR() === TR(; radius = 1, max_radius = Inf, inner_iterations = nothing)
    @test (TR().radius, TR().max_radius) === (1.0, Inf)
    for method in (TR(), TR(; radius = 2.0f0, max_radius = 8, inner_iterations = 5))
        @test isbits(method)
        for T in REAL_ELTYPES
            core = init(FC, fc_start(T), method, one(T)).method
            @test isbits(core)
            @test (core.radius, core.max_radius, core.inner_iterations) ===
                  (T(method.radius), T(method.max_radius), method.inner_iterations)
        end
    end
    @test TR(; radius = 2, max_radius = 2).max_radius === 2.0

    for radius in (0, 0.0, -1, -0.5, NaN, Inf, NaN32)
        @test_throws r"^ArgumentError: `radius` of a `RiemannianTrustRegion` is positive and finite" TR(;
            radius)
    end
    for value in (true, false, nothing, 1.0im)
        @test_throws r"^ArgumentError: `radius` of a `RiemannianTrustRegion` is a real number" TR(;
            radius = value)
        @test_throws r"^ArgumentError: `max_radius` of a `RiemannianTrustRegion` is a real number" TR(;
            max_radius = value)
    end
    for max_radius in (0, -1, 0.5, prevfloat(1.0), NaN, -Inf)
        @test_throws r"^ArgumentError: `max_radius` of a `RiemannianTrustRegion` is at least its `radius`" TR(;
            max_radius)
    end
    for inner_iterations in (0, -1, NaN, 2.0, true, false)
        @test_throws r"^ArgumentError: `inner_iterations` of a `RiemannianTrustRegion` is `nothing` or an integer of at least 1" TR(;
            inner_iterations)
    end
    # a cap above `typemax(Int)` is one that `length(x)` bounds
    for inner_iterations in (typemax(Int), typemax(UInt64), big(10)^30)
        method = TR(; inner_iterations)
        @test method.inner_iterations === typemax(Int) && isbits(method)
        @test solve(FC, fc_start(Float64), method, 1.0) ==
              solve(FC, fc_start(Float64), TR(), 1.0)
    end
    for T in (AbstractFloat, Union{Float32, Float64})
        @test_throws r"^ArgumentError: the element type of `RiemannianTrustRegion` is a concrete `AbstractFloat`" TR{T}(
            1, Inf, nothing)
    end
    for radius in (1e50, 1e-50)
        @test TR(; radius).radius === radius
        @test_throws r"^ArgumentError: `radius` of a `RiemannianTrustRegion` .* in Float32" init(
            FC, fc_start(Float32), TR(; radius), 1.0f0)
    end
end

@testset "The refusals, $T" for T in REAL_ELTYPES
    square = OptimizationProblem((x, p) -> sum(abs2, x);
        gradient = (g, x, p) -> (g .= 2 .* x; nothing))
    for x₀ in (rand(Xoshiro(1), StiefelManifold{T}, 4, 2),
        rand(Xoshiro(1), GrassmannManifold{T}, 4, 2), NetworkParameters((a = ones(T, 2),)))
        @test_throws r"^ArgumentError: `RiemannianTrustRegion` optimizes a plain `AbstractArray`, not a" init(
            square, x₀, TR())
    end
    @test_throws r"^ArgumentError: `RiemannianTrustRegion` solves an `OptimizationProblem`" Optimizer(
        ones(T, 2), x -> sum(abs2, x); algorithm = TR())
    for x₀ in (ones(T, 2), NetworkParameters((a = ones(T, 2),)))
        @test_throws r"^ArgumentError: a training step runs .* not a `RiemannianTrustRegion`" TrainingOptimizer(
            square, x₀, TR(); step_size = T(0.1))
    end
    opt = TrainingOptimizer(square, ones(T, 2), GradientMethod(); step_size = T(0.1))
    @test step!!(opt, nothing).hvp_calls == 0
    for backend in (AutoForwardDiff(), AutoZygote())
        @test_throws r"^ArgumentError: `hvp` is a callable `hvp\(Hv, x, v, p\)` or `nothing`" OptimizationProblem(
            square.f; hvp = backend)
    end
end
