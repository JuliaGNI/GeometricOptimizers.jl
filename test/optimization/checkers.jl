# The checkers of a gradient, a retraction and a Hessian-vector product
# (`src/optimization/checkers.jl`), on vectors, manifold points and parameter trees.

using GeometricOptimizers
using GeometricOptimizers: Ambient, HVPCheck, Lift, OrderCheck, RetractionCheck, _direction,
                           check_gradient, check_hvp, check_retraction, geometry, point,
                           riemannian_norm
using ADTypes: AutoForwardDiff
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using LinearAlgebra: Diagonal, I, dot, norm, tr
using NeuralNetworkParameters: NetworkParameters
using Random: Random, Xoshiro
using Test

include("../helpers/standard_problems.jl")
include("../helpers/jlarray_cholesky.jl")

allowscalar(false)

const NSTEPS = Dict(Float32 => 24, Float64 => 53)

order_tolerance(::Type{Float32}) = 0.1
order_tolerance(::Type{Float64}) = 0.05

# The order, its element type and the verdict of one order test.
function test_order(check::OrderCheck, T, order, passed = true)
    @test check isa OrderCheck{T}
    @test check.order isa T
    @test eltype(check.steps) === eltype(check.errors) === T
    @test length(check.steps) == length(check.errors) == NSTEPS[T]
    @test abs(check.order - order) ≤ order_tolerance(T)
    @test length(check.window) == 3
    @test check.passed === passed
end

# A test with an empty window.
function test_no_order(check::OrderCheck, T, passed)
    @test check isa OrderCheck{T}
    @test isnan(check.order)
    @test isempty(check.window)
    @test check.passed === passed
end

x₃(T) = T[1.5, -2, 0.75]
d₃(T) = T[1, 1, 1]
c(x, p) = sum(cosh, x)
∇c!(g, x, p) = (g .= sinh.(x); nothing)

# `∇!` with the first entry of the gradient multiplied by `factor`.
function first_entry_times(∇!, factor)
    (g, x, p) -> (∇!(g, x, p); g[1] *= eltype(g)(factor); nothing)
end

write_product!(y, A, x) = (y .= A * x; nothing)

const SQUARES = OptimizationProblem(
    (x, p) -> sum(abs2, x) / 2; gradient = (g, x, p) -> (g .= x; nothing))

# `t(Y) = −tr(YᵀAYN)` on 6 × 3 matrices, and its Euclidean gradient.
trace_A(T) = Diagonal(T.(1:6))
trace_N(T) = Diagonal(T.(3:-1:1))
t(Y, p) = (T = eltype(Y); -tr(Y.A' * trace_A(T) * Y.A * trace_N(T)))
trace_gradient(Y) = (T = eltype(Y); -2 * trace_A(T) * Y.A * trace_N(T))
∇t!(g, Y, p) = (g .= trace_gradient(Y); nothing)

frame(::Type{M}, T) where {M} = rand(Xoshiro(2), M{T}, 6, 3)
const REPRESENTATIONS = (Lift(), Lift(; retraction = Geodesic()), Ambient())

tangent_part(Y::StiefelManifold, Z) = Z - Y.A * (Y.A' * Z + Z' * Y.A) / 2
tangent_part(Y::GrassmannManifold, Z) = Z - Y.A * (Y.A' * Z)
tangent(Y) = tangent_part(Y, eltype(Y).(randn(Xoshiro(11), 6, 3)))

function tree_start(T)
    NetworkParameters((Y = frame(StiefelManifold, T),
        W = T[0.5 -1; 1.25 0.25], v = T[1, -0.5, 0.75, 2]))
end
tree_objective(x, p) = t(x.Y, p) + sum(cosh, x.W) + sum(cosh, x.v)
function tree_gradient!(factor)
    function (g, x, p)
        ∇t!(g.Y, x.Y, p)
        ∇c!(g.W, x.W, p)
        ∇c!(g.v, x.v, p)
        g.v[1] *= factor
        nothing
    end
end

@testset "a right and a wrong gradient, $T" for T in REAL_ELTYPES
    x, d = x₃(T), d₃(T)
    right = check_gradient(OptimizationProblem(c; gradient = ∇c!), x; direction = d)
    test_order(right, T, 2)
    @test right.expected === T(2)
    @test right.steps == T(2) .^ (0:-1:(1 - NSTEPS[T]))
    @test last(right.steps) == eps(T)
    @test x == x₃(T)

    wrong = OptimizationProblem(c; gradient = first_entry_times(∇c!, 1.1))
    test_order(check_gradient(wrong, x; direction = d), T, 0, false)
    opposite = OptimizationProblem(c; gradient = (g, x, p) -> (g .= .-sinh.(x); nothing))
    test_order(check_gradient(opposite, x; direction = d), T, 0, false)

    # the gradient of `AutoForwardDiff` and a start that is a view
    test_order(check_gradient(OptimizationProblem(c), view(x, 1:3); direction = d), T, 2)
end

@testset "the cube at zero, $T" for T in REAL_ELTYPES
    cube = OptimizationProblem(
        (x, p) -> x[1]^3; gradient = (g, x, p) -> (g .= 3 .* x .^ 2; nothing))
    check = check_gradient(cube, T[0]; direction = T[1])
    test_order(check, T, 2)
    @test check.errors == check.steps .^ 2
    @test check.window == (NSTEPS[T] - 2):NSTEPS[T]

    # a step without a finite error does not count, and the window holds consecutive steps
    gap = OptimizationProblem((x, p) -> abs(x[1]) == 2 * eps(T) ? T(NaN) : x[1]^3;
        gradient = (g, x, p) -> (g .= 3 .* x .^ 2; nothing))
    check = check_gradient(gap, T[0]; direction = T[1])
    test_order(check, T, 2)
    @test isnan(check.errors[end - 1])
    @test check.window == (NSTEPS[T] - 4):(NSTEPS[T] - 2)
end

@testset "a quadratic has no error that counts, $T" for T in REAL_ELTYPES
    x, d = x₃(T), d₃(T)
    test_no_order(check_gradient(SQUARES, x; direction = d), T, true)

    quad = standard_problem("quadratic")
    f, g = quad.f(T), quad.g(T)
    prob = OptimizationProblem(
        (x, p) -> f(x); gradient = (G, x, p) -> (G .= g(x); nothing))
    @test count(seed -> check_gradient(prob, quad.x₀(T); rng = Xoshiro(seed)).passed, 1:20) ==
          20

    linear = OptimizationProblem((x, p) -> x[1] / 3 + x[2] / 7 - 10 * x[3] / 21;
        gradient = (g, x, p) -> (g .= T[1 // 3, 1 // 7, -10 // 21]; nothing))
    @test check_gradient(linear, ones(T, 3); direction = T[3, 1, 2.5]).passed
    # at 0 the rounding error of the objective scales with the step
    @test count(seed -> check_gradient(linear, zeros(T, 3); rng = Xoshiro(seed)).passed,
        1:200) == 200

    # an offset hides the slope
    offset = OptimizationProblem((x, p) -> 2 / eps(T) + sum(abs2, x) / 2;
        gradient = (g, x, p) -> (g .= x; nothing))
    test_no_order(check_gradient(offset, x; direction = d), T, false)

    constant = OptimizationProblem(
        (x, p) -> one(T); gradient = (g, x, p) -> (g .= 0; nothing))
    check = check_gradient(constant, x; direction = d)
    test_no_order(check, T, true)
    @test all(iszero, check.errors)
end

# Along `d` from `x₃` the slope of `SQUARES` is 0.3767 and the size at `h = 1` is 7.19, so the
# reading resolves the slope up to `rtol = 0.01 · 0.3767 / (16 · 7.19) = 3.27e-5`.
@testset "the resolution test and an incomplete window, $T" for T in REAL_ELTYPES
    x, d = x₃(T), d₃(T)
    test_no_order(check_gradient(SQUARES, x; direction = d, rtol = 3.0e-5), T, true)
    test_no_order(check_gradient(SQUARES, x; direction = d, rtol = 3.6e-5), T, false)

    # an error of 2 % counts at `h = 1` and `h = 1/2` alone
    wrong = OptimizationProblem((x, p) -> sum(abs2, x) / 2;
        gradient = (g, x, p) -> (g .= T(1.02) .* x; nothing))
    check = check_gradient(wrong, x; direction = d, rtol = 3.0e-5)
    test_no_order(check, T, false)
    @test all(>(0), check.errors[1:2])

    # `f(x) = x₁` at 1 has the size 2 at `h = 1`, from one of the two values, and the slope 1, so the
    # reading resolves it up to `rtol = 0.01 / 32 = 3.1e-4`. The error 1e-5 counts at no step.
    first_entry = OptimizationProblem(
        (x, p) -> x[1]; gradient = (g, x, p) -> (g .= T(1.00001); nothing))
    for d in (T[1], T[-1])
        @test check_gradient(first_entry, T[1]; direction = d, rtol = 3.0e-4).passed
        test_no_order(
            check_gradient(first_entry, T[1]; direction = d, rtol = 4.0e-4), T, false)
    end
end

@testset "rtol is the accuracy of the objective, $T" for T in REAL_ELTYPES
    cancelling = OptimizationProblem((x, p) -> (1024 + x[1]^2 / 2) - 1024;
        gradient = (g, x, p) -> (g .= x; nothing))
    @test !check_gradient(cancelling, T[1.3]; direction = T[1]).passed
    @test check_gradient(cancelling, T[1.3]; direction = T[1], rtol = 1024 * eps(T)).passed
end

@testset "scales of f and x, $T" for T in REAL_ELTYPES
    for k in T.((3e-8, 1, 3e8)), s in T.((3e-8, 1, 3e8))

        f = (x, p) -> c(x ./ s, p) * k
        ∇f! = (g, x, p) -> (g .= sinh.(x ./ s) .* (k / s); nothing)
        x, d = x₃(T) .* s, d₃(T) .* s
        test_order(
            check_gradient(
                OptimizationProblem(f; gradient = ∇f!), x; direction = d), T, 2)
        wrong = OptimizationProblem(f; gradient = first_entry_times(∇f!, 1.1))
        test_order(check_gradient(wrong, x; direction = d), T, 0, false)
    end
end

@testset "values that are not finite, $T" for T in REAL_ELTYPES
    barrier = OptimizationProblem((x, p) -> x[1] > 0 ? x[1] - log(x[1]) : T(Inf);
        gradient = (g, x, p) -> (g .= 1 .- 1 ./ x; nothing))
    check = check_gradient(barrier, T[0.5])
    test_order(check, T, 2)
    @test isnan(first(check.errors))

    x = x₃(T)
    value_nan = OptimizationProblem((x, p) -> T(NaN); gradient = ∇c!)
    gradient_nan = OptimizationProblem(
        c; gradient = (g, x, p) -> (g .= T(NaN); nothing))
    # the value is finite at every trial and not at `x`
    only_at_x = OptimizationProblem((y, p) -> y == x ? T(NaN) : c(y, p); gradient = ∇c!)
    for (prob, y) in ((value_nan, x), (gradient_nan, x), (only_at_x, x),
        (OptimizationProblem(c; gradient = ∇c!), T[1, NaN, 2]),
        (OptimizationProblem(c; gradient = ∇c!), T[1, Inf, 2]))
        check = check_gradient(prob, y)
        test_no_order(check, T, false)
        @test all(isnan, check.errors)
    end
    for M in (StiefelManifold, GrassmannManifold), bad in (NaN, Inf), rep in REPRESENTATIONS
        host = frame(M, T)
        Y = M(copy(host.A))
        Y.A[2, 1] = bad
        check = check_gradient(
            OptimizationProblem(t; gradient = ∇t!), Y; representation = rep)
        test_no_order(check, T, false)
        check = check_retraction(Y, tangent(host); representation = rep)
        test_no_order(check.retraction, T, false)
        test_no_order(check.slope, T, false)
    end

    # a gradient that leaves an entry unwritten
    partial = OptimizationProblem(
        c; gradient = (g, x, p) -> (g[1] = sinh(x[1]); nothing))
    test_no_order(check_gradient(partial, x), T, false)
end

@testset "manifold points, $T" for T in REAL_ELTYPES
    Y = frame(StiefelManifold, T)
    prob = OptimizationProblem(t; gradient = ∇t!)
    riemannian = OptimizationProblem(t;
        gradient = (g, Y, p) -> (G = trace_gradient(Y);
            g .= G .- Y.A * (G' * Y.A);
            nothing))
    for rep in REPRESENTATIONS
        test_order(check_gradient(prob, Y; representation = rep, rng = Xoshiro(3)), T, 2)
        test_order(
            check_gradient(prob, Y; direction = tangent(Y), representation = rep), T, 2)
        test_order(
            check_gradient(OptimizationProblem(t; gradient = AutoForwardDiff()), Y;
                representation = rep, rng = Xoshiro(3)), T, 2)
        test_order(
            check_gradient(riemannian, Y; representation = rep, rng = Xoshiro(3)),
            T, 0, false)
    end

    # the representative of a Grassmann point makes a Riemannian gradient harmless
    Z = frame(GrassmannManifold, T)
    s(Z, p) = -tr(Z.A' * trace_A(T) * Z.A)
    ∇s(Z) = -2 * trace_A(T) * Z.A
    for gradient in ((g, Z, p) -> (g .= ∇s(Z); nothing),
        (g, Z, p) -> (g .= tangent_part(Z, ∇s(Z)); nothing))
        for rep in REPRESENTATIONS
            test_order(
                check_gradient(OptimizationProblem(s; gradient), Z;
                    representation = rep, rng = Xoshiro(3)), T, 2)
        end
    end

    # a point made from the numbers that the check draws first
    twin = GrassmannManifold(orthonormal(T.(randn(Xoshiro(3), 18)), 6, 3))
    test_order(
        check_gradient(
            OptimizationProblem(s; gradient = (g, Z, p) -> (g .= ∇s(Z); nothing)),
            twin; representation = Ambient(), rng = Xoshiro(3)), T, 2)
end

@testset "a parameter tree, $T" for T in REAL_ELTYPES
    x = tree_start(T)
    for rep in REPRESENTATIONS
        right = OptimizationProblem(tree_objective; gradient = tree_gradient!(1))
        wrong = OptimizationProblem(tree_objective; gradient = tree_gradient!(T(1.5)))
        test_order(check_gradient(right, x; representation = rep, rng = Xoshiro(4)), T, 2)
        test_order(
            check_gradient(wrong, x; representation = rep, rng = Xoshiro(4)), T, 0, false)
        # a direction with a zero leaf, as a tree of plain arrays with the keys in another order
        direction = (v = T[1, 0, 0, 0], Y = tangent(x.Y), W = zeros(T, 2, 2))
        test_order(check_gradient(right, x; representation = rep, direction), T, 2)
        test_order(check_gradient(wrong, x; representation = rep, direction), T, 0, false)
        check = check_retraction(
            x, NetworkParameters(direction); representation = rep, rng = Xoshiro(4))
        test_order(check.retraction, T, 2)
        test_order(check.slope, T, 2)
    end

    # a leaf with no tangent direction keeps the other leaves
    square = NetworkParameters((Z = GrassmannManifold(Matrix{T}(I, 3, 3)), v = x₃(T)))
    prob = OptimizationProblem((x, p) -> c(x.v, p);
        gradient = (g, x, p) -> (g.Z .= 0; ∇c!(g.v, x.v, p)))
    for rep in REPRESENTATIONS
        test_order(
            check_gradient(prob, square; representation = rep, rng = Xoshiro(5)), T, 2)
    end
end

@testset "the size of a direction, $T" for T in REAL_ELTYPES
    x = tree_start(T)
    sizes(geo, pt, Ξ) = (
        riemannian_norm(geo.leaves.Y, pt.Y,
            GeometricOptimizers._represent(geo.leaves.Y, pt.Y, x.Y, Ξ.Y)),
        norm(Ξ.W) / norm(x.W), norm(Ξ.v) / norm(x.v))
    for rep in REPRESENTATIONS
        geo = geometry(x, rep)
        pt = point(geo, x, Xoshiro(1))
        @test all(≈(1), sizes(geo, pt, _direction(geo, pt, x, nothing, Xoshiro(1))))
        given = (Y = tangent(x.Y), W = T[1 2; 3 4], v = T[1, 0, 0, 0])
        Ξ = _direction(geo, pt, x, given, Xoshiro(1))
        @test maximum(sizes(geo, pt, Ξ)) ≈ 1
        @test Ξ.W ./ Ξ.v[1] ≈ given.W
        @test Ξ.Y ./ Ξ.v[1] ≈ given.Y
        for scale in (1e-60, 1e60)
            scaled = map(A -> scale .* Float64.(A), given)
            @test _direction(geo, pt, x, scaled, Xoshiro(1)).W ≈ Ξ.W
        end
    end
    geo = geometry(x₃(T))
    @test norm(_direction(geo, zeros(T, 3), zeros(T, 3), T[3, 0, 4], Xoshiro(1))) ≈ 1
    @test _direction(geo, x₃(T), x₃(T), 1:3, Xoshiro(1)) isa Vector{T}
end

@testset "check_retraction, $T" for T in REAL_ELTYPES
    for M in (StiefelManifold, GrassmannManifold), rep in REPRESENTATIONS

        Y = frame(M, T)
        ξ = tangent(Y)
        for factor in T.((1, 3e8, 3e-8))
            check = check_retraction(Y, factor .* ξ; representation = rep, rng = Xoshiro(6))
            @test check isa RetractionCheck{T}
            @test check.passed === true
            test_order(check.retraction, T, 2)
            test_order(check.slope, T, 2)
            @test check.retraction.expected === T(1)
            @test check.slope.expected === T(2)
        end
    end

    # the slope is read at the step length 1/2: the first error against the closed form of the Cayley
    # transform along the direction of canonical norm 1
    Y = frame(StiefelManifold, T)
    A = Float64.(Y.A)
    Ξ = Float64.(tangent(Y))
    P = I - A * A' / 2
    Ξ ./= sqrt(dot(Ξ, P * Ξ))
    W = P * Ξ * A' - A * Ξ' * P
    C = randn(Xoshiro(6), 6, 3)
    R(β) = (I - β * W / 2) \ (A + β * W * A / 2)
    dR(β) = (I - β * W / 2) \ (W * (R(β) + A) / 2)
    check = check_retraction(Y, tangent(Y); representation = Ambient(), rng = Xoshiro(6))
    @test first(check.slope.errors) ≈
          abs(dot(C, R(3 / 2) - R(-1 / 2)) / 2 - dot(C, dR(1 / 2))) atol = 100 * eps(T)

    euclidean = Ambient(; metric = EuclideanMetric())
    check = check_retraction(Y, tangent(Y); representation = euclidean, rng = Xoshiro(6))
    test_order(check.retraction, T, 1)
    test_order(check.slope, T, 2)
    @test check.passed === true

    # a vector space has no error
    for x in (x₃(T), zeros(T, 3), x₃(T) .* T(3e8), x₃(T) .* T(3e-8))
        check = check_retraction(x, d₃(T); rng = Xoshiro(6))
        test_no_order(check.retraction, T, true)
        @test check.passed === true
    end
    # at 0 the rounding error of the linear function scales with the direction
    for x in (x₃(T), zeros(T, 3))
        @test count(seed -> check_retraction(x, d₃(T); rng = Xoshiro(seed)).passed,
            1:200) == 200
    end
end

# One `OrderCheck` with the given verdict.
order_check(T, passed) = OrderCheck{T}(T[1], T[0], 1:0, T(NaN), T(1), passed)

@testset "a composite verdict needs each part, $T" for T in REAL_ELTYPES
    good, bad = order_check(T, true), order_check(T, false)
    @test RetractionCheck(good, good).passed
    @test !RetractionCheck(good, bad).passed
    @test !RetractionCheck(bad, good).passed
    @test HVPCheck(good, sqrt(eps(T))).passed
    @test !HVPCheck(good, 2 * sqrt(eps(T))).passed
    @test !HVPCheck(good, T(NaN)).passed
    @test !HVPCheck(bad, zero(T)).passed
end

@testset "check_hvp, $T" for T in REAL_ELTYPES
    x = x₃(T)
    prob = OptimizationProblem(c; gradient = ∇c!)
    right!(Hv, x, v, p) = (Hv .= cosh.(x) .* v; nothing)
    check = check_hvp(prob, x; hvp = right!, rng = Xoshiro(7))
    @test check isa HVPCheck{T}
    @test check.passed === true
    test_order(check.product, T, 2)
    @test check.symmetry isa T
    @test check.symmetry ≤ sqrt(eps(T))
    wrong = check_hvp(prob, x; rng = Xoshiro(7),
        hvp = (Hv, x, v, p) -> (Hv .= T(1.1) .* cosh.(x) .* v; nothing))
    test_order(wrong.product, T, 0, false)
    @test wrong.passed === false
    @test check_hvp(prob, x; hvp = right!, v = d₃(T), w = T[1, 0, 2]).passed
    @test check_hvp(OptimizationProblem(c), x; hvp = right!).passed

    B = T[2 1; 0 2]
    linear = OptimizationProblem(
        (x, p) -> zero(T); gradient = (g, x, p) -> write_product!(g, B, x))
    check = check_hvp(linear, T[1, 2]; v = T[1, 0], w = T[0, 1],
        hvp = (Hv, x, v, p) -> write_product!(Hv, B, v))
    @test check.product.passed
    @test check.symmetry ≈ 1 / (2 + sqrt(T(5)))
    @test check.passed === false

    H = T[1, 1000]
    z = T[1 // 3, 1 // 7]
    b = H .* z
    quad = OptimizationProblem((x, p) -> sum(H .* x .^ 2) / 2 - dot(b, x);
        gradient = (g, x, p) -> (g .= H .* x .- b; nothing))
    hvp = (Hv, x, v, p) -> (Hv .= H .* v; nothing)
    @test count(seed -> check_hvp(quad, z; hvp, rng = Xoshiro(seed)).passed, 1:50) == 50

    flat = OptimizationProblem((x, p) -> sum(x); gradient = (g, x, p) -> (g .= 1; nothing))
    check = check_hvp(flat, x; hvp = (Hv, x, v, p) -> (Hv .= 0; nothing))
    @test check.symmetry === zero(T)
    @test check.passed === true

    # a product that is not finite, and one that is not written
    for hvp in ((Hv, x, v, p) -> (Hv .= T(NaN); nothing), (Hv, x, v, p) -> nothing)
        check = check_hvp(prob, x; hvp)
        test_no_order(check.product, T, false)
        @test all(isnan, check.product.errors)
        @test check.passed === false
    end

    # a linear term makes the gradient larger than the product, and its rounding error with it
    tilted = OptimizationProblem((x, p) -> c(x, p) + 1024 * sum(x);
        gradient = (g, x, p) -> (g .= sinh.(x) .+ 1024; nothing))
    @test count(seed -> check_hvp(tilted, x; hvp = right!, rng = Xoshiro(seed)).passed,
        1:50) == 50

    # a gradient with a rounding error of about `1024 · eps(T)`, which `rtol` declares
    rough = OptimizationProblem(c;
        gradient = (g, x, p) -> (g .= (T(1024) .+ sinh.(x)) .- T(1024); nothing))
    @test !check_hvp(rough, x; hvp = right!, rng = Xoshiro(7)).passed
    @test check_hvp(rough, x; hvp = right!, rng = Xoshiro(7), rtol = 1024 * eps(T)).passed
end

@testset "evaluations and parameters, $T" for T in REAL_ELTYPES
    n = NSTEPS[T]
    f_calls, g_calls, h_calls, both_calls = Ref(0), Ref(0), Ref(0), Ref(0)
    f(x, p) = (f_calls[] += 1; p == 3 || error("p"); p * c(x, p))
    ∇f!(g, x, p) = (g_calls[] += 1; p == 3 || error("p"); g .= p .* sinh.(x); nothing)
    both!(g, x, p) = (both_calls[] += 1; g .= p .* sinh.(x); p * c(x, p))
    hvp(Hv, x, v, p) = (h_calls[] += 1; Hv .= p .* cosh.(x) .* v; nothing)
    prob = OptimizationProblem(f; gradient = ∇f!)
    @test check_gradient(prob, x₃(T), 3).passed
    @test f_calls[] == 2n + 1 == (T === Float32 ? 49 : 107)
    @test g_calls[] == 1
    f_calls[] = g_calls[] = 0
    @test check_hvp(prob, x₃(T), 3; hvp).passed
    @test (f_calls[], g_calls[], h_calls[]) == (0, 2n, 2)

    # `value_and_gradient` is checked where it is the only gradient
    only_both = OptimizationProblem(f; value_and_gradient = both!)
    test_order(check_gradient(only_both, x₃(T), 3; direction = d₃(T)), T, 2)
    @test both_calls[] == 1
    @test check_hvp(only_both, x₃(T), 3; hvp).passed
    wrong! = (g, x, p) -> (both!(g, x, p); g[1] *= T(1.1); p * c(x, p))
    test_order(
        check_gradient(OptimizationProblem(f; value_and_gradient = wrong!), x₃(T), 3;
            direction = d₃(T)), T, 0, false)
    two = OptimizationProblem(f; gradient = ∇f!, value_and_gradient = wrong!)
    @test check_gradient(two, x₃(T), 3; direction = d₃(T)).passed
end

@testset "rng is the only source of random numbers, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem(t; gradient = ∇t!)
    Y = frame(StiefelManifold, T)
    before = copy(Random.default_rng())
    a = check_gradient(prob, Y; rng = Xoshiro(8))
    b = check_gradient(prob, Y; rng = Xoshiro(8))
    other = check_gradient(prob, Y; rng = Xoshiro(9))
    r = check_retraction(Y, tangent(Y); rng = Xoshiro(8))
    check_hvp(OptimizationProblem(c; gradient = ∇c!), x₃(T); rng = Xoshiro(8),
        hvp = (Hv, x, v, p) -> (Hv .= cosh.(x) .* v; nothing))
    @test a.errors == b.errors != other.errors
    @test r.slope.errors == check_retraction(Y, tangent(Y); rng = Xoshiro(8)).slope.errors
    @test copy(Random.default_rng()) == before
end

@testset "refused inputs, $T" for T in REAL_ELTYPES
    Y = frame(StiefelManifold, T)
    Z = frame(GrassmannManifold, T)
    x = x₃(T)
    vector = OptimizationProblem(c; gradient = ∇c!)
    matrix = OptimizationProblem(t; gradient = ∇t!)
    hvp = (Hv, x, v, p) -> (Hv .= v; nothing)
    for (M, P) in ((StiefelManifold, Y), (GrassmannManifold, Z)), rep in REPRESENTATIONS

        off = M(T(1.01) .* P.A)
        @test_throws r"^ArgumentError: the point is off its manifold" check_gradient(
            matrix, off; representation = rep)
        @test_throws r"^ArgumentError: the point is off its manifold" check_retraction(
            off, tangent(P); representation = rep)
        for ξ in (P.A, tangent(P) .+ T(0.01) .* P.A)
            @test_throws r"^ArgumentError: the direction is not tangent" check_gradient(
                matrix, P; direction = ξ, representation = rep)
            @test_throws r"^ArgumentError: the direction is not tangent" check_retraction(
                P, ξ; representation = rep)
        end
    end
    for (bad, message) in ((zeros(T, 3), r"^ArgumentError: a direction of zeros"),
        (T[1, NaN, 0], r"^ArgumentError: a direction holds a value that is not finite"),
        (T[1, Inf, 0], r"^ArgumentError: a direction holds a value that is not finite"),
        (ones(T, 2), r"^ArgumentError: a direction has the shape of the point"),
        (ones(T, 3, 1), r"^ArgumentError: a direction has the shape of the point"),
        (im .* ones(T, 3), r"^ArgumentError: a direction is a real array"),
        (1, r"^ArgumentError: a direction is a real array"))
        @test_throws message check_gradient(vector, x; direction = bad)
        @test_throws message check_retraction(x, bad)
        @test_throws message check_hvp(vector, x; hvp, v = bad)
        @test_throws message check_hvp(vector, x; hvp, w = bad)
    end
    # `check_retraction` draws no direction of its own
    @test_throws r"^ArgumentError: a direction is a real array" check_retraction(x, nothing)
    tree = tree_start(T)
    @test_throws r"^ArgumentError: tree keys" check_retraction(
        tree, (Y = tangent(Y), W = zeros(T, 2, 2)))
    @test_throws r"^ArgumentError: expected a `NetworkParameters`" check_retraction(tree, x)

    # the square frame of `rand` has entries whose products round
    square = rand(Xoshiro(2), GrassmannManifold{T}, 3, 3)
    constant = OptimizationProblem(
        (x, p) -> one(T); gradient = (g, x, p) -> (g .= 0; nothing))
    for start in (StiefelManifold(ones(T, 1, 1)), square), rep in REPRESENTATIONS

        @test_throws r"^ArgumentError: the point has no tangent direction" check_gradient(
            constant, start; representation = rep)
    end
    @test_throws r"^ArgumentError: the point has no tangent direction" check_gradient(
        vector, T[])
    @test_throws r"^ArgumentError: the point has no tangent direction" check_hvp(
        vector, T[]; hvp)
    @test_throws r"^ArgumentError: a direction of zeros" check_retraction(T[], T[])

    for rtol in (0, -1e-3, NaN, Inf, true, big"1e-400")
        @test_throws r"^ArgumentError: `rtol` is a finite positive number" check_gradient(
            vector, x; rtol)
        @test_throws r"^ArgumentError: `rtol` is a finite positive number" check_hvp(
            vector, x; hvp, rtol)
    end

    for point in (Y, Z, tree)
        @test_throws r"^ArgumentError: `check_hvp` takes a plain `AbstractArray`" check_hvp(
            matrix, point; hvp)
    end
    @test_throws r"^UndefKeywordError: keyword argument `hvp`" check_hvp(vector, x)

    for start in (rand(Xoshiro(1), SymplecticStiefelManifold{T}, 6, 4),
        rand(Xoshiro(1), BiorthogonalManifold{T}, 6, 4))
        @test_throws r"^ArgumentError: a start is an" check_gradient(matrix, start)
        @test_throws r"^ArgumentError: `geometry` does not support" check_retraction(
            start, zeros(T, 6, 4))
    end
end

@testset "element types" begin
    vector = OptimizationProblem(c; gradient = ∇c!)
    hvp = (Hv, x, v, p) -> (Hv .= cosh.(x) .* v; nothing)
    for x in ([1, 2], [true, false], AbstractFloat[1.0, 2.0f0], Real[1, 2])
        @test_throws r"^ArgumentError: a start is an" check_gradient(vector, x)
        @test_throws r"^ArgumentError: a start is an" check_hvp(vector, x; hvp)
        @test_throws r"^ArgumentError: `geometry` requires" check_retraction(x, [1.0, 1.0])
    end
    # `Float16` has too few steps, also where its reading has the right order
    cube = OptimizationProblem(
        (x, p) -> x[1]^3; gradient = (g, x, p) -> (g .= 3 .* x .^ 2; nothing))
    check = check_gradient(cube, Float16[0]; direction = Float16[1])
    @test check isa OrderCheck{Float16}
    @test check.order == 2
    @test check.passed === false
    @test !check_retraction(Float16[1, 2], Float16[1, 0]).passed
    @test !check_hvp(vector, Float16[1, 2]; hvp).passed
end

@testset "a device array, $T" for T in REAL_ELTYPES
    geodesic_lift = Lift(; retraction = Geodesic())
    vector = OptimizationProblem(c; gradient = ∇c!)
    x = JLArray(x₃(T))
    @test check_gradient(vector, x; rng = Xoshiro(1)).passed
    @test check_gradient(vector, x; direction = JLArray(d₃(T))).passed
    @test check_gradient(vector, x; direction = d₃(T)).passed
    @test check_retraction(x, JLArray(d₃(T)); rng = Xoshiro(1)).passed
    @test check_hvp(vector, x; rng = Xoshiro(1),
        hvp = (Hv, x, v, p) -> (Hv .= cosh.(x) .* v; nothing)).passed

    A = JLArray(Matrix{T}(Diagonal(1:6)))
    N = JLArray(Matrix{T}(Diagonal(3:-1:1)))
    for (M, weights) in ((StiefelManifold, N), (
        GrassmannManifold, JLArray(Matrix{T}(I, 3, 3))))
        host = frame(M, T)
        Y = M(JLArray(host.A))
        prob = OptimizationProblem((Y, p) -> -sum((A * Y.A * weights) .* Y.A);
            gradient = (g, Y, p) -> (g .= -2 .* (A * Y.A * weights); nothing))
        check = check_gradient(
            prob, Y; representation = geodesic_lift, rng = Xoshiro(1))
        test_order(check, T, 2)
        check = check_retraction(Y, JLArray(tangent(host));
            representation = geodesic_lift, rng = Xoshiro(1))
        test_order(check.retraction, T, 2)
        test_order(check.slope, T, 2)
    end
end

@testset "the printed tables, $T" for T in REAL_ELTYPES
    table(x) = sprint(show, MIME("text/plain"), x)
    prob = OptimizationProblem(c; gradient = ∇c!)
    right = check_gradient(prob, x₃(T); direction = d₃(T))
    text = table(right)
    @test occursin("passed", text) && !occursin("failed", text)
    lines = split(text, '\n')
    rows = filter(l -> occursin(r"^ [* ] \d\.\d{3}e[+-]\d\d ", l), lines)
    @test length(rows) == NSTEPS[T]
    @test findall(startswith(" *"), rows) == collect(right.window)
    wrong = OptimizationProblem(c; gradient = first_entry_times(∇c!, 1.1))
    @test occursin("failed", table(check_gradient(wrong, x₃(T); direction = d₃(T))))

    Y = frame(StiefelManifold, T)
    text = table(check_retraction(Y, tangent(Y)))
    @test occursin("retraction: OrderCheck{$T}", text)
    @test occursin("slope: OrderCheck{$T}", text)
    text = table(check_hvp(prob, x₃(T);
        hvp = (Hv, x, v, p) -> (Hv .= cosh.(x) .* v; nothing)))
    @test occursin("product: OrderCheck{$T}", text)
    @test occursin("symmetry", text)
end
