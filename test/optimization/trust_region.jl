# `RiemannianTrustRegion` on arrays: the truncated conjugate-gradient step against closed forms, the ratio
# and the radius, the codes of a refused step, the round-off rule, the products by differences, the range,
# the evaluation counts, the entry points and the refusals. On manifolds and parameter trees: the product
# against the second derivative along geodesics, one step against closed forms, the invariance of the path
# and the re-orthonormalisation.

using ForwardDiff: ForwardDiff
using GeometricOptimizers
using GeometricOptimizers: Ambient, evaluate!!, gradient_rep!!, inner, Lift, MAXITERS,
                           NONFINITE, product_at!!, retract!!, riemannian_norm, scale!!,
                           STALLED, step!!, SUCCESS, zero_vector
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using LinearAlgebra: cholesky, Diagonal, dot, I, mul!, norm, normalize, Symmetric
using NeuralNetworkParameters: NetworkParameters
using Random: Random, Xoshiro
using Test
using ADTypes: AutoForwardDiff, AutoZygote

include("../helpers/standard_problems.jl")
include("../helpers/allocations.jl")
include("../helpers/curvature_problems.jl")
include("../helpers/jlarray_cholesky.jl")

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

## Manifolds and parameter trees

const EUCLIDEAN = Ambient(; metric = EuclideanMetric())

# The exponential of a small matrix of `BigFloat`s by its Taylor series.
function taylor_exp(A)
    S = term = one(A)
    for k in 1:60
        term = term * A / k
        S += term
    end
    S
end

# The geodesic from `Y` with the velocity `Ξ`: of the canonical metric, which is that of Grassmann too,
# and of the Euclidean metric on Stiefel (Edelman, Arias and Smith).
function canonical_geodesic(Y, Ξ, t)
    PΞ = Ξ - Y * (Y' * Ξ) / 2
    taylor_exp(t * (PΞ * Y' - Y * PΞ')) * Y
end
function euclidean_geodesic(Y, Ξ, t)
    n = size(Y, 2)
    A = Y' * Ξ
    block = taylor_exp(t * [A -Ξ'*Ξ; Matrix{BigFloat}(I, n, n) A])
    [Y Ξ] * block[:, 1:n] * taylor_exp(-t * A)
end

# A point and a tangent matrix near the given ones, with the constraints to the precision of `BigFloat`.
big_point(Y) = (Y = big.(Y); Y / cholesky(Symmetric(Y' * Y)).U)
big_tangent(Y, Ξ) = (Ξ = big.(Ξ); Ξ - Y * (Y' * Ξ + Ξ' * Y) / 2)

second_derivative(φ) = (h = big(10.0)^-20; (φ(h) - 2 * φ(zero(h)) + φ(-h)) / h^2)

# The matrix of the bilinear form with the quadratic form `q`, by polarisation.
polarised(q, Ξs) = [(q(a .+ b) - q(a .- b)) / 4 for a in Ξs, b in Ξs]

# A representation's vector as the tangent matrix.
ambient(pt, ξ) = copy(ξ)
function ambient(pt::GlobalSection, ξ)
    [pt.Y.A pt.λ] * Matrix(ξ.D)[:, 1:size(pt.Y.A, 2)]
end

# A solver of `prob` with the gradient at `x₀`.
function evaluated(prob, x₀, method, p)
    solver = init(prob, x₀, method, p; rng = Xoshiro(1))
    evaluate!!(solver; refresh = false)
    solver
end
# The tangent part of `G`, with norm 1.
function unit_tangent((; geo, pt), G)
    ξ = gradient_rep!!(zero_vector(geo, pt), geo, pt, G)
    scale!!(ξ, geo, inv(riemannian_norm(geo, pt, ξ)))
end
# The matrix `⟨Hξᵢ, ξⱼ⟩` of the product of the solver.
function product_matrix(solver, ξs)
    (; state, prob, p) = solver
    (; geo, pt) = state
    Hξs = [product_at!!(zero_vector(geo, pt), state, prob, ξ, p) for ξ in ξs]
    [inner(geo, pt, Hξ, ξ) for Hξ in Hξs, ξ in ξs]
end

@testset "The product and the second derivative along geodesics, $T" for T in REAL_ELTYPES
    for (M, representation, geodesic) in (
        (StiefelManifold, Lift(), canonical_geodesic),
        (StiefelManifold, Lift(; retraction = Geodesic()), canonical_geodesic),
        (StiefelManifold, Ambient(), canonical_geodesic),
        (StiefelManifold, EUCLIDEAN, euclidean_geodesic),
        (GrassmannManifold, Lift(), canonical_geodesic),
        (GrassmannManifold, Ambient(), canonical_geodesic))
        Y₀, p, P = trace_point(M, T), trace_data(M, T), trace_data(M, BigFloat)
        for (prob, bound) in ((TRACE, 64 * eps(T)), (TRACE_DIFFERENCES, 8 * sqrt(eps(T))))
            solver = evaluated(prob, Y₀, TR(; representation), p)
            (; pt) = solver.state
            ξs = [unit_tangent(solver.state, T.(randn(Xoshiro(10 + i), 6, 3))) for i in 1:4]
            Y = big_point(Y₀.A)
            function q(Ξ)
                Ξ = big_tangent(Y, Ξ)
                second_derivative(t -> trace_value(geodesic(Y, Ξ, t), P))
            end
            expected = polarised(q, [big.(ambient(pt, ξ)) for ξ in ξs])
            H = product_matrix(solver, ξs)
            @test H isa Matrix{T}
            @test norm(H - expected) ≤ bound * norm(expected)
            # conjugate gradients need a symmetric product
            @test norm(H - H') ≤ bound * norm(H)
            # the product does not change the iterate or its gradient
            g = similar(Y₀.A)
            trace_gradient!(g, Y₀, p)
            @test solver.state.x.A == Y₀.A && solver.state.g == g
            @test solver.state.hvp_calls == 4
            @test solver.state.g_calls == 1 + (prob === TRACE ? 0 : 4)
        end
    end
end

@testset "The product on a tree, $T" for T in REAL_ELTYPES
    x₀, B = coupled_point(T), coupled_data(T)
    for (representation, geodesic) in ((Lift(), canonical_geodesic),
            (Ambient(), canonical_geodesic), (EUCLIDEAN, euclidean_geodesic)),
        (prob, bound) in ((COUPLED, 64 * eps(T)), (COUPLED_DIFFERENCES, 8 * sqrt(eps(T))))

        solver = evaluated(prob, x₀, TR(; representation), B)
        (; pt) = solver.state
        ξs = map(1:4) do i
            rng = Xoshiro(10 * i)
            unit_tangent(solver.state,
                NetworkParameters((Y = T.(randn(rng, 5, 2)), W = T.(randn(rng, 4, 2)),
                    u = T.(randn(rng, 3)))))
        end
        Y, W, u = big_point(x₀.Y.A), big.(x₀.W), big.(x₀.u)
        function q((Ξ, V, w))
            Ξ = big_tangent(Y, Ξ)
            second_derivative(t -> coupled_value(
                geodesic(Y, Ξ, t), W + t * V, u + t * w, coupled_data(BigFloat)))
        end
        expected = polarised(q, [(big.(ambient(pt.Y, ξ.Y)), big.(ξ.W), big.(ξ.u))
                                 for ξ in ξs])
        H = product_matrix(solver, ξs)
        @test H isa Matrix{T}
        @test norm(H - expected) ≤ bound * norm(expected)
    end
end

@testset "The step of the difference has the scale of the tree, $T" for T in REAL_ELTYPES
    centred = OptimizationProblem(
        (x, b) -> (sum(abs2, x.u .- b.u) + sum(abs2, x.v .- b.v)) / 2;
        gradient = (g, x, b) -> (g.u .= x.u .- b.u; g.v .= x.v .- b.v; nothing))
    for scales in ((1, 3e8), (3e8, 1))
        b = (u = T(scales[1]) .* T[1, 2], v = T(scales[2]) .* T[2, 1])
        x₀ = NetworkParameters((u = 3 .* b.u, v = 3 .* b.v))
        solver = evaluated(centred, x₀, TR(), b)
        ξ = unit_tangent(solver.state, NetworkParameters((u = T[1, 2], v = T[-1, 1])))
        Hξ = product_at!!(
            zero_vector(solver.state.geo, x₀), solver.state, centred, ξ, b)
        # the Hessian is the identity
        @test norm(vcat(Hξ.u - ξ.u, Hξ.v - ξ.v)) ≤ 8 * sqrt(eps(T))
    end
    # at a point of size N × n the norm is √n, and it does not depend on N
    Y₀ = rand(Xoshiro(1), StiefelManifold{T}, 4, 2)
    for representation in (Lift(), Ambient())
        solver = evaluated(TRACE_DIFFERENCES, Y₀, TR(; representation),
            (A = zeros(T, 4, 4), N = zeros(T, 2, 2), C = zeros(T, 4, 2)))
        @test isapprox(GeometricOptimizers._difference_step(solver.state),
            sqrt(eps(T)) * (1 + sqrt(T(2))); rtol = 16 * eps(T))
    end
end

# The angle of a point of size 3 × 1 in the plane of the first two axes.
circle(M, θ, T) = M(T[cos(big(θ)); sin(big(θ)); 0;;])
angle_of(Y) = atan(Y.A[2], Y.A[1])

@testset "One step on a circle, $T" for T in REAL_ELTYPES
    height = OptimizationProblem((Y, p) -> -Y.A[1];
        gradient = (g, Y, p) -> (g .= 0; g[1] = -1; nothing),
        hvp = (Hv, Y, v, p) -> (Hv .= 0; nothing))
    height_differences = OptimizationProblem(height.f; gradient = height.gradient)
    for (prob, bound) in ((height, 16 * eps(T)), (height_differences, 8 * sqrt(eps(T)))),
        (representation, arc) in ((Lift(), t -> 2 * atan(t / 2)), (
            Ambient(), t -> 2 * atan(t / 2)),
            (EUCLIDEAN, t -> 2 * atan(t / 2)), (Lift(; retraction = Geodesic()), identity))
        # the step has the length `tan(θ) = 1`, inside the ball and then on its boundary
        for (θ, radius) in ((big(π) / 4, 10), (3 * big(π) / 4, 1))
            solver, status = steps(
                prob, circle(StiefelManifold, θ, T), TR(; radius, representation))
            @test status.iterations == 1 && status.hvp_calls == 1
            @test angle_of(solver.state.x) isa T
            @test abs(angle_of(solver.state.x) - (θ - arc(big(1)))) ≤ bound
        end
    end

    square = OptimizationProblem((Y, p) -> -Y.A[1]^2 / 2;
        gradient = (g, Y, p) -> (g .= 0; g[1] = -Y.A[1]; nothing),
        hvp = (Hv, Y, v, p) -> (Hv .= 0; Hv[1] = -v[1]; nothing))
    for representation in (Lift(), Ambient())
        θ = big(π) / 8
        solver, _ = steps(
            square, circle(GrassmannManifold, θ, T), TR(; radius = 10, representation))
        @test angle_of(solver.state.x) isa T
        @test abs(angle_of(solver.state.x) - (θ - 2 * atan(big(1) / 4))) ≤ 16 * eps(T)
    end
end

# `rayleigh_stiefel` and `rayleigh_grassmann` of the standard test set, with or without the product.
function rayleigh(M, T, exact)
    name = M === StiefelManifold ? "rayleigh_stiefel" : "rayleigh_grassmann"
    (; f, g, x₀) = standard_problem(name)
    A = T.(STANDARD_M)
    N = M === StiefelManifold ? Diagonal(T.(STANDARD_WEIGHTS)) : Diagonal(ones(T, 3))
    F, G = f(T), g(T)
    hvp = exact ? (Hv, Y, v, p) -> (Hv .= -2 .* (A * v * N); nothing) : nothing
    OptimizationProblem((Y, p) -> F(vec(Y.A));
        gradient = (h, Y, p) -> (copyto!(h, G(vec(Y.A))); nothing), hvp),
    x₀(T)
end

@testset "Sections, representations and re-orthonormalisation, $T" for T in REAL_ELTYPES
    for M in (StiefelManifold, GrassmannManifold), exact in (true, false)

        prob, Y₀ = rayleigh(M, T, exact)
        bound = exact ? 512 * eps(T) : 16 * sqrt(eps(T))
        function path(representation; seed = 1, kw...)
            solver, status = steps(
                prob, Y₀, TR(; representation); n = 5, rng = Xoshiro(seed), kw...)
            @test solver.state.x isa M{T} && status.iterations == 5
            @test norm(solver.state.x.A - Y₀.A) > 0.1
            solver
        end
        lift, ambient_path = path(Lift()), path(Ambient())
        reference = lift.state.x.A
        @test lift.state.pt.λ != path(Lift(); seed = 2).state.pt.λ
        @test norm(path(Lift(); seed = 2).state.x.A - reference) ≤ bound
        @test norm(ambient_path.state.x.A - reference) ≤ bound
        # the default is `Lift()`, and no transport is read
        @test path(nothing).state.x.A == reference
        @test path(Ambient(; transport = ProjectionTransport())).state.x.A ==
              ambient_path.state.x.A
        for solver in (lift, ambient_path)
            again = path(solver.method.representation; reorthonormalize_every = 1)
            @test norm(again.state.x.A - solver.state.x.A) ≤ bound
            @test isapprox(again.state.method_state.radius,
                solver.state.method_state.radius; rtol = bound)
        end
    end
end

@testset "A failed re-orthonormalisation, $T" for T in REAL_ELTYPES
    # the projected point gives a value that is not finite: the third one
    for representation in (Lift(), Ambient())
        values = Ref(0)
        prob = OptimizationProblem(
            (Y, p) -> (values[] += 1; values[] == 3 ? T(NaN) : -Y.A[1]);
            gradient = (g, Y, p) -> (g .= 0; g[1] = -1; nothing),
            hvp = (Hv, Y, v, p) -> (Hv .= 0; nothing))
        Y₀ = circle(StiefelManifold, 3 * big(π) / 4, T)
        radius = T(1) / 4
        solver, status = steps(
            prob, Y₀, TR(; radius, representation); reorthonormalize_every = 1)
        @test status.code === NONFINITE && status.iterations == 0
        @test solver.state.x isa StiefelManifold{T} && solver.state.x.A == Y₀.A
        # the accepted step had doubled it
        @test solver.state.method_state.radius === radius
        @test step!!(solver).iterations == 1
        @test solver.state.method_state.radius === 2 * radius
    end
end

@testset "A tree of vectors and a vector, $T" for T in REAL_ELTYPES
    joined(x) = vcat(x.a, x.b)
    for (hvp, prob) in ((nothing, FC_DIFFERENCES),
        (
        (Hv, x, v, s) -> (H = zeros(T, 5);
            fc_product!(H, joined(x), joined(v), s);
            Hv.a .= H[1:2];
            Hv.b .= H[3:5]),
        FC))
        split = OptimizationProblem((x, s) -> fc(joined(x), s); hvp,
            gradient = (g, x, s) -> (G = zeros(T, 5);
                fc_gradient!(G, joined(x), s);
                g.a .= G[1:2];
                g.b .= G[3:5];
                nothing))
        x₀ = fc_start(T)
        # With 2.5, a step meets the boundary after an inner iteration inside it, so the length of the
        # whole tree enters the boundary test.
        for radius in (1, 2.5)
            tree, _ = steps(split, NetworkParameters((a = x₀[1:2], b = x₀[3:5])),
                TR(; radius), one(T); n = 4)
            vector, _ = steps(prob, x₀, TR(; radius), one(T); n = 4)
            @test joined(tree.state.x) isa Vector{T}
            @test norm(joined(tree.state.x) - vector.state.x) ≤
                  (hvp === nothing ? 16 * sqrt(eps(T)) : 64 * eps(T)) * norm(x₀)
            @test tree.state.hvp_calls == vector.state.hvp_calls
        end
    end
    # the entries of all leaves cap the products, as in the first testset of this file
    rotating = OptimizationProblem((x, p) -> 3 * x.a[1] + 4 * x.b[1];
        gradient = (g, x, p) -> (g.a[1] = 3; g.b[1] = 4; nothing),
        hvp = (Hv, x, v, p) -> (Hv.a[1] = v.a[1] + v.b[1];
            Hv.b[1] = v.b[1] - v.a[1];
            nothing))
    _, status = steps(
        rotating, NetworkParameters((a = T[0], b = T[0])), TR(; radius = 1e6))
    @test status.hvp_calls == 2
end

@testset "What the product receives, $T" for T in REAL_ELTYPES
    for representation in (Lift(), Lift(; retraction = Geodesic()), Ambient(), EUCLIDEAN),
        M in (StiefelManifold, GrassmannManifold)

        M === GrassmannManifold && representation === EUCLIDEAN && continue
        defects = T[]
        function hvp!(Hv, Y, v, p)
            @test Y isa M{T} && v isa Matrix{T} && Hv isa Matrix{T}
            push!(defects, norm(Y.A' * v + v' * Y.A))
            trace_product!(Hv, Y, v, p)
        end
        prob = OptimizationProblem(TRACE.f; gradient = TRACE.gradient, hvp = hvp!)
        _, status = solve(prob, trace_point(M, T), TR(; representation), trace_data(M, T))
        @test status.code === SUCCESS
        @test length(defects) == status.hvp_calls > 3
        @test maximum(defects) ≤ 64 * eps(T)
    end
    for representation in (Lift(), Ambient(), EUCLIDEAN)
        defects = T[]
        prob = OptimizationProblem(COUPLED.f; gradient = COUPLED.gradient,
            hvp = (Hv, x, v, B) -> (push!(defects, norm(x.Y.A' * v.Y + v.Y' * x.Y.A));
                coupled_product!(Hv, x, v, B)))
        _, status = solve(prob, coupled_point(T), TR(; representation), coupled_data(T))
        @test status.code === SUCCESS && length(defects) == status.hvp_calls > 3
        @test maximum(defects) ≤ 64 * eps(T)
    end
    # a tree of plain arrays, also where it is nested
    nested = OptimizationProblem((x, p) -> sum(abs2, x.a.u) / 2 - x.Y.A[1];
        gradient = (g, x, p) -> (g.a.u .= x.a.u; g.Y .= 0; g.Y[1] = -1; nothing),
        hvp = (Hv, x, v, p) -> (
            @test(v isa NetworkParameters && v.Y isa Matrix{T} && v.a.u isa Vector{T});
            Hv.a.u .= v.a.u;
            Hv.Y .= 0;
            nothing))
    x₀ = NetworkParameters((a = (u = T[1, 2],), Y = circle(StiefelManifold, 1, T)))
    x, status = solve(nested, x₀, TR())
    @test status.code === SUCCESS && status.hvp_calls > 0
    @test norm(x.a.u) ≤ sqrt(eps(T)) * norm(x₀.a.u) && x.Y.A[1] > 1 - sqrt(eps(T))
end

@testset "A solve on manifolds and a tree, $T" for T in REAL_ELTYPES
    for M in (StiefelManifold, GrassmannManifold), exact in (true, false),
        representation in (Lift(), Ambient())
        prob, Y₀ = rayleigh(M, T, exact)
        Y, status = solve(prob, Y₀, TR(; representation))
        @test Y isa M{T} && status.code === SUCCESS
        fmin = M === StiefelManifold ? -(3 * 20 + 2 * 19 + 18) : -(20 + 19 + 18)
        @test abs(status.f - fmin) ≤ 64 * eps(T) * abs(fmin)
        # a product by a difference costs one gradient
        refused = status.f_calls - status.iterations - 1
        @test refused ≥ 0
        @test status.iterations + 1 ≤
              status.g_calls - (exact ? 0 : status.hvp_calls) ≤
              status.iterations + 1 + refused
    end
    # the automatic gradient
    p = trace_data(StiefelManifold, T)
    Y, status = solve(OptimizationProblem(TRACE.f), trace_point(StiefelManifold, T), TR(), p)
    @test Y isa StiefelManifold{T} && status.code === SUCCESS && status.hvp_calls > 0

    x, status = solve(COUPLED, coupled_point(T), TR(), coupled_data(T))
    @test x.Y isa StiefelManifold{T} && status.code === SUCCESS
    @test status.g_calls ≤ status.f_calls
end

@testset "Subnormal gradients on manifolds and a tree, $T" for T in REAL_ELTYPES
    # the inverse of the norms of the gradient and of the later directions overflows at the scale `s`, and the
    # first step is that of the scale 1
    A = Diagonal(T[1, 2, 4])
    sphere = OptimizationProblem((Y, s) -> s * sum(Y.A .* (A * Y.A)) / 2;
        gradient = (g, Y, s) -> (g .= s .* (A * Y.A); nothing),
        hvp = (Hv, Y, v, s) -> (Hv .= s .* (A * v); nothing))
    tree = OptimizationProblem((x, s) -> s * (x.a[1]^2 / 2 + 2 * x.b[1]^2);
        gradient = (g, x, s) -> (g.a .= s .* x.a; g.b .= 4 * s .* x.b; nothing),
        hvp = (Hv, x, v, s) -> (Hv.a .= s .* v.a; Hv.b .= 4 * s .* v.b; nothing))
    Y = reshape(normalize(T[4, 1, 1]), 3, 1)
    flat(x) = x.A
    flat(x::NetworkParameters) = [x.a; x.b]
    cases = Any[(sphere, M(Y), representation) for M in (StiefelManifold, GrassmannManifold)
                for representation in (Lift(), Ambient())]
    push!(cases, (tree, NetworkParameters((a = T[1], b = T[1])), Lift()))
    for (prob, x₀, representation) in cases
        x, x₁ = map((floatmin(T) / 16, one(T))) do s
            solver, status = steps(prob, x₀, TR(; radius = 10, representation), s)
            @test status.iterations == 1 && status.hvp_calls == 2
            flat(solver.state.x)
        end
        @test x isa Array{T} && norm(x - x₁) ≤ sqrt(eps(T))
    end
end

@testset "A square point, $T" for T in REAL_ELTYPES
    # the section has no column, and a tangent vector no horizontal part
    Y₀ = rand(Xoshiro(3), StiefelManifold{T}, 3, 3)
    C = T[2 1 0; 0 1 -1; 1 0 3]
    linear = OptimizationProblem((Y, C) -> -sum(C .* Y.A);
        gradient = (g, Y, C) -> (g .= .-C; nothing), hvp = (Hv, Y, v, C) -> (
            Hv .= 0; nothing))
    (lift, _), (matrix, _) = (steps(linear, Y₀, TR(; representation), C; n = 3)
    for representation in (Lift(), Ambient()))
    @test lift.state.x isa StiefelManifold{T}
    @test norm(lift.state.x.A - matrix.state.x.A) ≤ 512 * eps(T)
    Y, status = solve(linear, Y₀, TR(), C)
    @test status.code === SUCCESS
    # a stationary point: `YᵀC` is symmetric
    @test norm(Y.A' * C - C' * Y.A) ≤ 2 * sqrt(eps(T)) * norm(Y₀.A' * C - C' * Y₀.A)
    method = TR(; representation = Lift(; retraction = Geodesic()))
    host, _ = steps(linear, Y₀, method, C)
    device, _ = steps(linear, StiefelManifold(JLArray(Y₀.A)), method, JLArray(C))
    @test device.state.x.A isa JLArray{T}
    @test norm(Array(device.state.x.A) - host.state.x.A) ≤ 512 * eps(T)
end

@testset "An edit of the iterate keeps the radius, $T" for T in REAL_ELTYPES
    for representation in (Lift(), Ambient())
        height = OptimizationProblem((Y, p) -> -Y.A[1];
            gradient = (g, Y, p) -> (g .= 0; g[1] = -1; nothing),
            hvp = (Hv, Y, v, p) -> (Hv .= 0; nothing))
        solver, _ = steps(height, circle(StiefelManifold, 3 * big(π) / 4, T),
            TR(; radius = 0.25, representation))
        @test solver.state.method_state.radius === T(0.5)
        # a point with another frame: the third axis takes the place of the second
        θ = 3 * big(π) / 4
        solver.state.x.A .= T[cos(θ), 0, sin(θ)]
        step!!(solver, nothing)
        @test abs(atan(solver.state.x.A[3], solver.state.x.A[1]) -
                  (θ - 2 * atan(big(0.25)))) ≤ 16 * eps(T)
        @test solver.state.x isa StiefelManifold{T}
    end
end

@testset "Inference and memory on manifolds, $T" for T in REAL_ELTYPES
    for representation in (Lift(), Ambient(), EUCLIDEAN)
        for (prob, x₀, p) in ((TRACE, trace_point(StiefelManifold, T),
            trace_data(StiefelManifold, T)),
            (COUPLED_DIFFERENCES, coupled_point(T), coupled_data(T)))
            solver = @inferred init(prob, x₀, TR(; representation), p)
            @inferred step!!(solver)
        end
        # the correction forms no N × N matrix, and no other one
        free = OptimizationProblem(
            (Y, p) -> sum(Y.A); hvp = (Hv, Y, v, p) -> (Hv .= v; nothing),
            gradient = (g, Y, p) -> (g .= 1; nothing))
        solver = evaluated(
            free, rand(Xoshiro(1), StiefelManifold{T}, 40, 3), TR(; representation), nothing)
        (; state) = solver
        v = unit_tangent(state, T.(randn(Xoshiro(2), 40, 3)))
        Hv = zero_vector(state.geo, state.pt)
        @test min_allocated(product_at!!, Hv, state, free, v, nothing) == 0
    end
end

@testset "Manifolds and trees on a device, $T" for T in REAL_ELTYPES
    allowscalar(false)
    device(x::AbstractArray) = JLArray(x)
    device(Y::StiefelManifold) = StiefelManifold(JLArray(Y.A))
    device(Y::GrassmannManifold) = GrassmannManifold(JLArray(Y.A))
    device(x::NamedTuple) = map(device, x)
    device(x::NetworkParameters) = NetworkParameters(
        (Y = device(x.Y), Z = device(x.Z), v = device(x.v)))
    storage(Y) = Y.A
    storage(x::NetworkParameters) = vcat(vec(x.Y.A), vec(x.Z.A), x.v)
    S, G = trace_data(StiefelManifold, T), trace_data(GrassmannManifold, T)
    both = OptimizationProblem(
        (x, p) -> TRACE.f(x.Y, p.S) + TRACE.f(x.Z, p.G) + dot(x.v, x.v) / 2;
        gradient = (g, x, p) -> (trace_gradient!(g.Y, x.Y, p.S);
            trace_gradient!(g.Z, x.Z, p.G);
            g.v .= x.v;
            nothing),
        hvp = (Hv, x, v, p) -> (trace_product!(Hv.Y, x.Y, v.Y, p.S);
            trace_product!(Hv.Z, x.Z, v.Z, p.G);
            Hv.v .= v.v;
            nothing))
    tree = NetworkParameters((Y = trace_point(StiefelManifold, T),
        Z = trace_point(GrassmannManifold, T), v = T[1, -2, 3]))
    method = TR(; representation = Lift(; retraction = Geodesic()))
    for (prob, x₀, p) in ((TRACE, tree.Y, S), (TRACE_DIFFERENCES, tree.Y, S),
        (TRACE, tree.Z, G), (both, tree, (; S, G)))
        host = init(prob, x₀, method, p; rng = Xoshiro(1))
        solver = init(prob, device(x₀), method, device(p); rng = Xoshiro(1))
        bound = prob === TRACE_DIFFERENCES ? 16 * sqrt(eps(T)) : 512 * eps(T)
        for _ in 1:3
            step!!(host)
            step!!(solver)
            @test storage(solver.state.x) isa JLArray{T}
            @test norm(Array(storage(solver.state.x)) - storage(host.state.x)) ≤ bound
        end
        @test norm(storage(host.state.x) - storage(x₀)) > 0.1
    end
end

@testset "The representation of the method" begin
    @test TR().representation === nothing
    for representation in (nothing, Lift(), Ambient(), EUCLIDEAN)
        method = TR(; representation)
        @test method.representation === representation && isbits(method)
        for T in REAL_ELTYPES
            core = init(FC, fc_start(T), method, one(T)).method
            @test core.representation === something(representation, Lift()) && isbits(core)
        end
    end
    for representation in (Cayley(), EuclideanMetric(), :lift)
        @test_throws r"^ArgumentError: `representation` is a `Representation`" TR(;
            representation)
    end
    @test_throws r"^ArgumentError: `Ambient` on `GrassmannManifold` supports `CanonicalMetric" init(
        TRACE, trace_point(GrassmannManifold, Float64), TR(; representation = EUCLIDEAN))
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
    for M in (SymplecticStiefelManifold, BiorthogonalManifold),
        representation in (nothing, Lift(), Ambient())

        X = M(T.(rand(Xoshiro(1), M{Float64}, 6, 4).A))
        refused = Regex("^ArgumentError: `RiemannianTrustRegion` does not run on `$(nameof(M))`")
        for x₀ in (X, NetworkParameters((; l = (; X), v = ones(T, 2))))
            @test_throws refused init(square, x₀, TR(; representation))
        end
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
