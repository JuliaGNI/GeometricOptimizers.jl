# The checkers of a gradient, a retraction and a Hessian-vector product
# (`src/optimization/checkers.jl`), on vectors, manifold points and parameter trees.

using GeometricOptimizers
using GeometricOptimizers: Ambient, HVPCheck, Lift, OrderCheck, RetractionCheck, _direction,
                           _draw_point, _leaf_size, check_gradient, check_hvp,
                           check_retraction,
                           geometry,
                           point, riemannian_norm
using ADTypes: AutoForwardDiff
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using LinearAlgebra: Bidiagonal, Diagonal, Hermitian, I, LowerTriangular, SymTridiagonal,
                     Symmetric, Tridiagonal, UnitLowerTriangular, UnitUpperTriangular,
                     UpperHessenberg, UpperTriangular, dot, norm, tr
using NeuralNetworkParameters: NetworkParameters
using Random: Random, Xoshiro
using Test

include("../helpers/standard_problems.jl")
include("../helpers/jlarray_cholesky.jl")
include("../helpers/curvature_problems.jl")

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

# The number of checks that pass over the seeds 1 to 200. `check` takes the random generator.
passes(check) = count(seed -> check(Xoshiro(seed)).passed, 1:200)

# The scales of an objective, of an array and of one leaf of a tree.
scales(T) = T.((3e-8, 1, 3e8))
leaf_scales(T) = T.((3e-8, 1, 1e4, 3e8))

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
    # the error `h²` counts for `h³ > 16 eps(T) h²`, because the gradient at `h` is of the size `h²`
    @test check.window == (NSTEPS[T] - 7):(NSTEPS[T] - 5)

    # a step without a finite error does not count, and the window holds consecutive steps
    gap = OptimizationProblem((x, p) -> abs(x[1]) == 64 * eps(T) ? T(NaN) : x[1]^3;
        gradient = (g, x, p) -> (g .= 3 .* x .^ 2; nothing))
    check = check_gradient(gap, T[0]; direction = T[1])
    test_order(check, T, 2)
    @test isnan(check.errors[end - 6])
    @test check.window == (NSTEPS[T] - 9):(NSTEPS[T] - 7)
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

# Along `d` from `x₃` the objective `SQUARES` changes by 3.783 at `h = 1`, and the size there is 7.19,
# so the reading resolves the change up to `rtol = 0.01 · 3.783 / (16 · 7.19) = 3.29e-4`.
@testset "the resolution test and an incomplete window, $T" for T in REAL_ELTYPES
    x, d = x₃(T), d₃(T)
    test_no_order(check_gradient(SQUARES, x; direction = d, rtol = 3.0e-4), T, true)
    test_no_order(check_gradient(SQUARES, x; direction = d, rtol = 3.6e-4), T, false)

    # an error of 2 % counts at `h = 1` and `h = 1/2` alone
    wrong = OptimizationProblem((x, p) -> sum(abs2, x) / 2;
        gradient = (g, x, p) -> (g .= T(1.02) .* x; nothing))
    check = check_gradient(wrong, x; direction = d, rtol = 3.0e-5)
    test_no_order(check, T, false)
    @test all(>(0), check.errors[1:2])

    # `f(x) = x₁` at 1 has the size 2 at `h = 1`, from one of the two values, and changes by 1, so the
    # reading resolves it up to `rtol = 0.01 / 32 = 3.1e-4`. The error 1e-5 counts at no step.
    first_entry = OptimizationProblem(
        (x, p) -> x[1]; gradient = (g, x, p) -> (g .= T(1.00001); nothing))
    for d in (T[1], T[-1])
        @test check_gradient(first_entry, T[1]; direction = d, rtol = 3.0e-4).passed
        test_no_order(
            check_gradient(first_entry, T[1]; direction = d, rtol = 4.0e-4), T, false)
    end

    # `2 − x²/2` at 0 has the size 2 at `h = 1`, from the value at `x`, and changes by 1/2, so the
    # reading resolves it up to `rtol = 0.01 / 64 = 1.56e-4`. The error 1e-5 counts at no step.
    cap = OptimizationProblem(
        (x, p) -> 2 - x[1]^2 / 2; gradient = (g, x, p) -> (g .= T(1e-5); nothing))
    test_no_order(check_gradient(cap, T[0]; direction = T[1], rtol = 1.4e-4), T, true)
    test_no_order(check_gradient(cap, T[0]; direction = T[1], rtol = 1.8e-4), T, false)

    # `(x − 1/2)²` at 1 has equal values at 0 and 1, so at `h = 1` one of the two trials alone changes
    # the objective
    parabola = OptimizationProblem((x, p) -> (x[1] - T(0.5))^2;
        gradient = (g, x, p) -> (g .= 2 .* x .- 1; nothing))
    for d in (T[1], T[-1])
        test_no_order(check_gradient(parabola, T[1]; direction = d), T, true)
    end

    # without a finite value at `h = 1` the reading is at `h = 1/2`. The factors 1/3 and 1/7 keep the
    # errors from being 0.
    bounded = OptimizationProblem(
        (x, p) -> 0 < x[1] < 2 ? x[1]^2 / 3 + x[1] / 7 : T(Inf);
        gradient = (g, x, p) -> (g .= 2 .* x ./ 3 .+ T(1 // 7); nothing))
    check = check_gradient(bounded, T[1]; direction = T[1])
    test_no_order(check, T, true)
    @test findfirst(isfinite, check.errors) == 2
    @test any(>(0), check.errors)

    # The gradient `x` is finite for `|x − 1| < 1/8` alone, so the largest step with a finite error is
    # `h = 1/16`. The size there is 1.0625 and `‖Hv‖` is 1, so the product is resolved up to
    # `rtol = 0.01 · h / (16 · 1.0625) = 3.7e-5`. Its error 1e-5 counts at no step.
    near = OptimizationProblem((x, p) -> x[1]^2 / 2;
        gradient = (g, x, p) -> (g .= abs(x[1] - 1) < T(1 // 8) ? x[1] : T(NaN); nothing))
    hvp = (Hv, x, v, p) -> (Hv .= T(1.00001) .* v; nothing)
    for (rtol, passed) in ((3.0e-5, true), (1.0e-4, false))
        check = check_hvp(near, T[1]; hvp, v = T[1], w = T[1], rtol).product
        test_no_order(check, T, passed)
        @test findfirst(isfinite, check.errors) == 5
    end
end

# At the centre `b` of a quadratic the gradient is 0, and the rounding error at a trial comes from the
# gradient there.
@testset "a stationary point, $T" for T in REAL_ELTYPES
    for k in scales(T), s in scales(T)

        b = T[1, 0.5, -2] .* s
        f(x, p) = k * sum(abs2, (x .- b) ./ s) / 2
        ∇f!(shift) = (g, x, p) -> (g .= k .* ((x .- b) ./ s .+ T(shift)) ./ s; nothing)
        right = OptimizationProblem(f; gradient = ∇f!(0))
        wrong = OptimizationProblem(f; gradient = ∇f!(0.01))
        @test passes(rng -> check_gradient(right, b; rng)) == 200
        @test passes(rng -> check_gradient(wrong, b; rng)) == 0
    end
    b = T[1, 0.5, -2]
    shifted = OptimizationProblem((x, p) -> 1 + sum(abs2, x .- b) / 2;
        gradient = (g, x, p) -> (g .= x .- b; nothing))
    @test passes(rng -> check_gradient(shifted, b; rng)) == 200
end

@testset "rtol is the accuracy of the objective, $T" for T in REAL_ELTYPES
    cancelling = OptimizationProblem((x, p) -> (1024 + x[1]^2 / 2) - 1024;
        gradient = (g, x, p) -> (g .= x; nothing))
    @test !check_gradient(cancelling, T[1.3]; direction = T[1]).passed
    @test check_gradient(cancelling, T[1.3]; direction = T[1], rtol = 1024 * eps(T)).passed
end

@testset "scales of f and x, $T" for T in REAL_ELTYPES
    for k in scales(T), s in scales(T)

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

    # a step that is not finite beside errors of 0: the barrier of (−1, 1) at its centre, and a
    # constant on a half line
    centred = OptimizationProblem((x, p) -> abs(x[1]) < 1 ? -log(1 - x[1]^2) : T(Inf);
        gradient = (g, x, p) -> (g .= 2 .* x ./ (1 .- x .^ 2); nothing))
    half_line = OptimizationProblem((x, p) -> x[1] > 0 ? one(T) : T(Inf);
        gradient = (g, x, p) -> (g .= 0; nothing))
    for (prob, start) in ((centred, T[0]), (half_line, T[0.5]))
        check = check_gradient(prob, start; direction = T[1])
        test_no_order(check, T, true)
        @test isnan(first(check.errors))
        @test all(iszero, check.errors[2:end])
    end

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

# Objectives on trees whose leaf `a` has the scale `s`, and whose other leaf does not.
@testset "leaves of different scales, $T" for T in REAL_ELTYPES
    for s in leaf_scales(T)
        x = NetworkParameters((a = x₃(T) .* s, b = T[0.3, 0.1]))
        f(x, p) = sum(cosh, x.a ./ s) + sum(cosh, x.b)
        ∇f!(factor) = (g, x, p) -> (g.a .= sinh.(x.a ./ s) ./ s;
            g.a[1] *= T(factor);
            g.b .= sinh.(x.b);
            nothing)
        right = OptimizationProblem(f; gradient = ∇f!(1))
        wrong = OptimizationProblem(f; gradient = ∇f!(1.5))
        @test passes(rng -> check_gradient(right, x; rng)) == 200
        @test passes(rng -> check_gradient(wrong, x; rng)) == 0

        Y = frame(StiefelManifold, T)
        check = check_retraction(NetworkParameters((Y = Y, a = x₃(T) .* s)),
            (Y = tangent(Y), a = d₃(T) .* s); rng = Xoshiro(6))
        test_order(check.retraction, T, 2)
        test_order(check.slope, T, 2)

        # a leaf of zeros, and a leaf of one element
        x = NetworkParameters((a = zeros(T, 3), b = T[2] .* s))
        prob = OptimizationProblem((x, p) -> sum(sinh, x.a) + sum(cosh, x.b ./ s);
            gradient = (g, x, p) -> (g.a .= cosh.(x.a);
                g.b .= sinh.(x.b ./ s) ./ s;
                nothing))
        @test passes(rng -> check_gradient(prob, x; rng)) == 200
        @test passes(rng -> check_retraction(
            x, (a = randn(rng, 3), b = randn(rng, 1) .* s); rng)) == 200
    end
end

@testset "the tangency of a leaf of a given direction, $T" for T in REAL_ELTYPES
    square = rand(Xoshiro(2), GrassmannManifold{T}, 3, 3)
    Z = T.(randn(Xoshiro(3), 3, 3))
    x = NetworkParameters((Z = square, v = x₃(T)))
    far = NetworkParameters((Z = square, v = x₃(T) .* T(3e8)))
    prob = OptimizationProblem((x, p) -> c(x.v, p);
        gradient = (g, x, p) -> (g.Z .= 0; ∇c!(g.v, x.v, p)))
    # the tangent part is rounding error, because the point has no tangent direction
    noise = (Z = tangent_part(square, Z), v = d₃(T))
    @test 0 < norm(noise.Z) < 100 * eps(T)
    for rep in REPRESENTATIONS
        test_order(check_gradient(prob, x; representation = rep, direction = noise), T, 2)
        @test check_retraction(x, noise; representation = rep, rng = Xoshiro(6)).passed
        for factor in T.((1, 1e-3))
            direction = (Z = factor .* Z, v = d₃(T))
            @test_throws r"^ArgumentError: the direction is not tangent" check_gradient(
                prob, x; representation = rep, direction)
            @test_throws r"^ArgumentError: the direction is not tangent" check_retraction(
                x, direction; representation = rep)
            # an array leaf of a large scale does not hide the other leaf
            @test_throws r"^ArgumentError: the direction is not tangent" check_retraction(
                far, (Z = factor .* Z, v = d₃(T) .* T(3e8)); representation = rep)
        end
    end
end

# The entries of `W` in the storage of each structured matrix type, and a 0-dimensional array.
function in_storages(W)
    (fill(W[1]), Diagonal(W), Bidiagonal(W, :U), Bidiagonal(W, :L), Tridiagonal(W),
        SymTridiagonal(Symmetric(W)), UpperTriangular(W), LowerTriangular(W), UpperHessenberg(W))
end

@testset "structured and 0-dimensional starts, $T" for T in REAL_ELTYPES
    W = T[1.5 2 0.3; 0.7 -1 0.4; 0.2 0.6 1.25]
    D = T[1 0.5 -0.25; 2 1 1.5; -1 0.75 0.5]
    f(x, p) = sum(abs2, x) / 2 + sum(y -> y^4, x) / 4
    quartic(factor) = OptimizationProblem(
        f; gradient = (g, x, p) -> (g .= T(factor) .* (x .+ x .^ 3); nothing))
    hvp(factor) = (Hv, x, v, p) -> (Hv .= T(factor) .* (v .+ 3 .* x .^ 2 .* v); nothing)
    right, wrong = quartic(1), quartic(1.1)
    for (x, d) in zip(in_storages(W), in_storages(D))
        geo = geometry(x)
        @test typeof(_direction(geo, x, x, nothing, Xoshiro(1))) === typeof(x)
        given = _direction(geo, x, x, d, Xoshiro(1))
        @test typeof(given) === typeof(x)
        # the same entries in a dense array
        @test _direction(geo, x, x, collect(d), Xoshiro(1)) == given
        for direction in (nothing, d)
            rng = Xoshiro(7)
            test_order(check_gradient(right, x; direction, rng), T, 2)
            test_order(check_gradient(wrong, x; direction, rng), T, 0, false)
            check = check_hvp(right, x; hvp = hvp(1), v = direction, w = direction, rng)
            test_order(check.product, T, 2)
            @test check.passed === true
            check = check_hvp(right, x; hvp = hvp(1.1), v = direction, w = direction, rng)
            test_order(check.product, T, 0, false)
        end
        check = check_retraction(x, d; rng = Xoshiro(7))
        test_no_order(check.retraction, T, true)
        @test check.passed === true

        # an entry that the storage of `x` does not hold
        x isa Array && continue
        name = Regex("^ArgumentError: a direction has the structure of the point, $(nameof(typeof(x)))")
        @test_throws name check_gradient(right, x; direction = D)
        @test_throws name check_retraction(x, D)
        @test_throws name check_hvp(right, x; hvp = hvp(1), v = D)
    end
    # a structured matrix over a structured parent, and a direction that fits the outer type and not
    # the parent
    for (x, outside) in (
        (UpperTriangular(Diagonal(W)), T[1 1 0; 0 1 0; 0 0 1]),
        (LowerTriangular(Tridiagonal(W)), T[1 0 0; 1 1 0; 1 1 1]),
        (UpperHessenberg(Diagonal(W)), T[1 0 0; 1 1 0; 0 0 1]),
        (UpperTriangular(LowerTriangular(W)), T[1 1 0; 0 1 0; 0 0 1]))
        for direction in (nothing, collect(x))
            rng = Xoshiro(7)
            @test typeof(_direction(geometry(x), x, x, direction, rng)) === typeof(x)
            test_order(check_gradient(right, x; direction, rng), T, 2)
            test_order(check_gradient(wrong, x; direction, rng), T, 0, false)
            check = check_hvp(right, x; hvp = hvp(1), v = direction, w = direction, rng)
            test_order(check.product, T, 2)
            @test check.passed === true
            check = check_hvp(right, x; hvp = hvp(1.1), v = direction, w = direction, rng)
            test_order(check.product, T, 0, false)
        end
        @test check_retraction(x, collect(x); rng = Xoshiro(7)).passed
        name = Regex("^ArgumentError: a direction has the structure of the point, $(nameof(typeof(x)))")
        @test_throws name check_gradient(right, x; direction = outside)
        @test_throws name check_retraction(x, outside)
        @test_throws name check_hvp(right, x; hvp = hvp(1), v = outside)
    end
    # the start of a solve has the same storages
    for x in (Symmetric(W), Hermitian(W), UnitUpperTriangular(W), UnitLowerTriangular(W)),
        direction in (nothing, D)

        refusal = r"^ArgumentError: [Cc]annot set (a|index)"
        @test_throws refusal solve(right, x, GradientMethod())
        @test_throws refusal check_gradient(right, x; direction)
        @test_throws refusal check_hvp(right, x; hvp = hvp(1), v = direction)
    end
    @test check_gradient(OptimizationProblem(f), Diagonal(W); rng = Xoshiro(7)).passed
    @test check_gradient(OptimizationProblem(f), UpperTriangular(W); rng = Xoshiro(7)).passed
    # an array that is not stored densely itself takes a direction without structure
    for x in (transpose(W), view(W, 1:2, :), view(Diagonal(W), 1:2, 1:2))
        @test check_gradient(right, x; rng = Xoshiro(7)).passed
        @test check_gradient(right, x; direction = D[axes(x)...]).passed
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
        @test _leaf_size(geo.leaves.Y, x.Y) === one(T)
        @test _leaf_size(geo.leaves.v, x.v) === norm(x.v)
        for scale in (1e-60, 1e60)
            scaled = map(A -> scale .* Float64.(A), given)
            @test _direction(geo, pt, x, scaled, Xoshiro(1)).W ≈ Ξ.W
        end
    end
    geo = geometry(x₃(T))
    @test norm(_direction(geo, zeros(T, 3), zeros(T, 3), T[3, 0, 4], Xoshiro(1))) ≈ 1
    @test _direction(geo, x₃(T), x₃(T), 1:3, Xoshiro(1)) isa Vector{T}
    # the absolute value of `typemin` wraps
    @test _direction(geo, x₃(T), x₃(T), Int8[-128, 0, 0], Xoshiro(1)) ≈
          T[-norm(x₃(T)), 0, 0]
    @test _direction(geo, x₃(T), x₃(T), Int8[-128, 64, 0], Xoshiro(1)) ≈
          _direction(geo, x₃(T), x₃(T), [-2, 1, 0], Xoshiro(1))

    # extreme small scales: `norm(Ξ) / norm(x)` would overflow `floatmax(T)`
    tiny = zeros(T, 100)
    tiny[1] = 2 * floatmin(T)
    geo_tiny = geometry(tiny)
    @test norm(_direction(geo_tiny, tiny, tiny, nothing, Xoshiro(1))) ≈ norm(tiny)
    @test norm(_direction(geo_tiny, tiny, tiny, ones(T, 100), Xoshiro(1))) ≈ norm(tiny)
    zero_grad = OptimizationProblem(
        (x, p) -> sum(x); gradient = (g, x, p) -> (g .= 0; nothing))
    @test !check_gradient(zero_grad, tiny; rng = Xoshiro(1)).passed
    @test !check_gradient(zero_grad, tiny; direction = ones(T, 100)).passed
    @test !check_hvp(SQUARES, tiny;
        hvp = (Hv, x, v, p) -> (Hv .= T(10) .* v; nothing), rng = Xoshiro(1)).passed

    sub = T[ldexp(floatmin(T), -10)]
    @test !check_gradient(zero_grad, sub; direction = T[1]).passed
    @test !check_gradient(zero_grad, sub; rng = Xoshiro(1)).passed

    Y = frame(StiefelManifold, T)
    tree_sub = NetworkParameters((Y = Y, a = sub))
    tree_zero = OptimizationProblem(
        (x, p) -> sum(x.a); gradient = (g, x, p) -> (g.Y .= 0; g.a .= 0; nothing))
    @test !check_gradient(tree_zero, tree_sub; direction = (Y = Y.A, a = T[1])).passed
    @test_throws r"^ArgumentError: the direction is not tangent" check_gradient(
        tree_zero, tree_sub; direction = (Y = Y.A, a = sub))

    deep = zeros(T, 1000)
    deep[1] = nextfloat(zero(T))
    @test_throws r"^ArgumentError: the direction underflows to zero" check_gradient(
        zero_grad, deep; direction = ones(T, 1000))
    @test_throws r"^ArgumentError: the direction underflows to zero" check_gradient(
        zero_grad, deep; rng = Xoshiro(1))

    # widely separated leaf scales: dividing every leaf by one global maximum would underflow `a`
    s_wide = T === Float32 ? 2.0f0^-75 : 2.0^-600
    L_wide = T === Float32 ? 2.0f0^75 : 2.0^600
    wide = NetworkParameters((a = T[s_wide], b = T[L_wide]))
    wide_dir = (a = T[s_wide], b = T[L_wide])
    wide_right = OptimizationProblem(
        (x, p) -> x.a[1] / s_wide + x.b[1] / L_wide;
        gradient = (g, x, p) -> (g.a .= inv(s_wide); g.b .= inv(L_wide); nothing))
    wide_wrong = OptimizationProblem(
        (x, p) -> x.a[1] / s_wide + x.b[1] / L_wide;
        gradient = (g, x, p) -> (g.a .= 0; g.b .= inv(L_wide); nothing))
    @test check_gradient(wide_right, wide; direction = wide_dir).passed
    @test !check_gradient(wide_wrong, wide; direction = wide_dir).passed
    # an unrepresentable direction ratio at an equal-scale point rejects instead of erasing a leaf
    unit_tree = NetworkParameters((a = T[1], b = T[1]))
    @test_throws r"^ArgumentError: the direction underflows to zero" check_gradient(
        wide_wrong, unit_tree; direction = wide_dir)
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

    # small normal and subnormal vectors: `Z ./ c` would overflow `floatmax(T)`
    tiny = zeros(T, 100)
    tiny[1] = 2 * floatmin(T)
    check = check_retraction(tiny, ones(T, 100); rng = Xoshiro(6))
    @test check.retraction.passed && check.slope.passed && check.passed
    sub = T[ldexp(floatmin(T), -10)]
    check = check_retraction(sub, T[1]; rng = Xoshiro(6))
    @test check.retraction.passed && all(isfinite, check.slope.errors)
    check = check_retraction(
        NetworkParameters((Y = Y, a = tiny)), (Y = tangent(Y), a = tiny); rng = Xoshiro(6))
    test_order(check.retraction, T, 2)
    test_order(check.slope, T, 2)
    @test check.passed === true
end

# The curve is the geodesic of the canonical metric, so it has the order 1 in the Euclidean one.
@testset "the geodesic step of Ambient, $T" for T in REAL_ELTYPES
    host = frame(StiefelManifold, T)
    prob = OptimizationProblem(t; gradient = ∇t!)
    A, N = JLArray(Matrix(trace_A(T))), JLArray(Matrix(trace_N(T)))
    device_prob = OptimizationProblem((Y, p) -> -sum((A * Y.A * N) .* Y.A);
        gradient = (g, Y, p) -> (g .= -2 .* (A * Y.A * N); nothing))
    for (metric, order) in ((CanonicalMetric(), 2), (EuclideanMetric(), 1))
        representation = Ambient(; metric, retraction = Geodesic())
        # `JLArray` has no `lu!`, which the Cayley step needs
        for (Y, ξ, problem) in ((host, tangent(host), prob),
            (StiefelManifold(JLArray(host.A)), JLArray(tangent(host)), device_prob))
            test_order(check_gradient(problem, Y; representation, rng = Xoshiro(1)), T, 2)
            check = check_retraction(Y, ξ; representation, rng = Xoshiro(6))
            test_order(check.retraction, T, order)
            test_order(check.slope, T, 2)
            @test check.passed === true
        end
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

    # extreme vector scales: unscaled symmetry products underflow to 0 or overflow to NaN
    M = T[1 0.5; 0 1]
    s_small = T === Float32 ? 2.0f0^-75 : 2.0^-600
    check = check_hvp(SQUARES, T[s_small, 0]; v = T[1, 0], w = T[0, 1],
        hvp = (Hv, x, v, p) -> write_product!(Hv, M, v))
    @test check.product.passed
    @test check.symmetry ≈ T(0.5) / (one(T) + sqrt(T(1.25)))
    @test check.passed === false

    s_large = T === Float32 ? 1.0f25 : 1e200
    check = check_hvp(SQUARES, T[s_large, 0]; v = T[1, 1], w = T[1, 2],
        hvp = (Hv, x, v, p) -> (Hv .= v; nothing))
    @test check.product.passed
    @test check.symmetry ≤ sqrt(eps(T))
    @test check.passed === true
end

@testset "check_hvp on manifolds and a tree, $T" for T in REAL_ELTYPES
    euclidean = Ambient(; metric = EuclideanMetric())
    # the product of the problem with the factor 1.1, and its tangent part with the curvature term of the
    # Euclidean metric, which is the Riemannian Hessian. Both are symmetric.
    scaled(Hv, Y, v, p) = (trace_product!(Hv, Y, v, p); Hv .*= T(1.1); nothing)
    function riemannian(Hv, Y, v, p)
        trace_product!(Hv, Y, v, p)
        g = similar(Hv)
        trace_gradient!(g, Y, p)
        Hv .-= v * (Y.A' * g + g' * Y.A) / 2
        Hv .= tangent_part(Y, Hv)
        nothing
    end
    for (M, representations) in ((StiefelManifold, (REPRESENTATIONS..., euclidean)),
            (GrassmannManifold, REPRESENTATIONS)),
        representation in representations

        Y, p = trace_point(M, T), trace_data(M, T)
        # the keyword defaults to the product of the problem
        check = check_hvp(TRACE, Y, p; representation, rng = Xoshiro(7))
        @test check isa HVPCheck{T} && check.passed === true
        test_order(check.product, T, 2)
        @test count(
            seed -> check_hvp(TRACE, Y, p; representation, rng = Xoshiro(seed)).passed,
            1:20) == 20
        # the keyword replaces the product of the problem
        for hvp in (scaled, riemannian)
            wrong = check_hvp(TRACE, Y, p; hvp, representation, rng = Xoshiro(7))
            test_order(wrong.product, T, 0, false)
            @test wrong.passed === false && wrong.symmetry ≤ sqrt(eps(T))
        end
        @test check_hvp(TRACE_DIFFERENCES, Y, p; hvp = trace_product!, representation,
            v = tangent_part(Y, T.(randn(Xoshiro(3), 6, 3))),
            w = tangent_part(Y, T.(randn(Xoshiro(4), 6, 3)))).passed
    end

    x, B = coupled_point(T), coupled_data(T)
    for representation in (REPRESENTATIONS..., euclidean)
        check = check_hvp(COUPLED, x, B; representation, rng = Xoshiro(7))
        test_order(check.product, T, 2)
        @test check.symmetry isa T && check.passed === true
        # twice the product in one leaf alone, which is coupled to another one, is not symmetric
        for leaf in (:Y, :W, :u)
            hvp(Hv, x, v, B) = (coupled_product!(Hv, x, v, B);
                parent_leaf = getproperty(Hv, leaf);
                parent_leaf .*= 2;
                nothing)
            wrong = check_hvp(COUPLED, x, B; hvp, representation, rng = Xoshiro(7))
            @test wrong.passed === false && wrong.symmetry > sqrt(eps(T))
        end
    end
    # trees of arrays as directions, and a tree without a manifold leaf
    Y = x.Y
    v = (Y = tangent_part(Y, ones(T, 5, 2)), W = ones(T, 4, 2), u = zeros(T, 3))
    containers = Bool[]
    recording(Hv, x, v, B) = (push!(containers, v isa NetworkParameters);
        coupled_product!(Hv, x, v, B);
        nothing)
    @test check_hvp(COUPLED, x, B; hvp = recording, v, w = NetworkParameters(v)).passed
    @test containers == [true, true]
    plain = NetworkParameters((a = (b = x₃(T),), c = d₃(T)))
    cosines = OptimizationProblem((x, p) -> c(x.a.b, p) + c(x.c, p);
        gradient = (g, x, p) -> (∇c!(g.a.b, x.a.b, p); ∇c!(g.c, x.c, p)),
        hvp = (Hv, x, v, p) -> (Hv.a.b .= cosh.(x.a.b) .* v.a.b;
            Hv.c .= cosh.(x.c) .* v.c;
            nothing))
    @test check_hvp(cosines, plain; rng = Xoshiro(7)).passed

    # the symmetry of a product that is not symmetric, against its closed form: the entries of the vector
    # `(2v₁ + v₂, 2v₂)` in two leaves
    upper = OptimizationProblem((x, p) -> zero(T);
        gradient = (g, x, p) -> (g.a .= 2 .* x.a .+ x.b; g.b .= 2 .* x.b; nothing),
        hvp = (Hv, x, v, p) -> (Hv.a .= 2 .* v.a .+ v.b; Hv.b .= 2 .* v.b; nothing))
    check = check_hvp(upper, NetworkParameters((a = T[1], b = T[1]));
        v = (a = T[1], b = T[0]), w = (a = T[0], b = T[1]))
    @test check.product.passed && check.symmetry ≈ 1 / (2 + sqrt(T(5)))
    # on a manifold, of the tangent parts with the curvature term
    Z, p = trace_point(StiefelManifold, T), trace_data(StiefelManifold, T)
    L = T[i < j for i in 1:6, j in 1:6]
    skewed(Hv, Y, v, p) = (trace_product!(Hv, Y, v, p); Hv .+= L * v; nothing)
    a, b = (tangent_part(Z, T.(randn(Xoshiro(seed), 6, 3))) for seed in 3:4)
    function with_curvature(v)
        Hv, g = similar(v), similar(v)
        skewed(Hv, Z, v, p)
        trace_gradient!(g, Z, p)
        tangent_part(Z, Hv - v * (Z.A' * g + g' * Z.A) / 2)
    end
    Ha, Hb = with_curvature(a), with_curvature(b)
    @test check_hvp(TRACE, Z, p; hvp = skewed, representation = euclidean, v = a, w = b).symmetry ≈
          abs(dot(Ha, b) - dot(a, Hb)) / (norm(Ha) * norm(b) + norm(a) * norm(Hb))

    # the symmetry has one gradient more at a manifold point
    for (x₀, calls) in ((Y, 2 * NSTEPS[T] + 1), (x₃(T), 2 * NSTEPS[T]))
        g_calls, h_calls = Ref(0), Ref(0)
        counted = OptimizationProblem((x, p) -> error("the objective is not read");
            gradient = (g, x, p) -> (g_calls[] += 1; g .= 1; nothing),
            hvp = (Hv, x, v, p) -> (h_calls[] += 1; Hv .= 0; nothing))
        @test check_hvp(counted, x₀; rng = Xoshiro(7)).passed
        @test (g_calls[], h_calls[]) == (calls, 2)
    end
end

@testset "the symmetry of products that cancel, $T" for T in REAL_ELTYPES
    euclidean = Ambient(; metric = EuclideanMetric())
    identity!(Hv, Y, v, p) = (Hv .= v; nothing)
    # `‖Y‖²/2` is constant on both manifolds, so the curvature term cancels the product
    constant = OptimizationProblem((Y, p) -> sum(abs2, Y.A) / 2;
        gradient = (g, Y, p) -> (g .= Y.A; nothing), hvp = identity!)
    # the shift of `A` adds such a constant, whose product is 10⁶ times that of the rest
    A = trace_matrix(T) + T(1e6) * I
    shifted = OptimizationProblem((Y, p) -> sum((A * Y.A) .* Y.A) / 2;
        gradient = (g, Y, p) -> (g .= A * Y.A; nothing),
        hvp = (Hv, Y, v, p) -> (Hv .= A * v; nothing))
    L = T[i < j for i in 1:6, j in 1:6]
    for (M, representations) in ((StiefelManifold, (REPRESENTATIONS..., euclidean)),
            (GrassmannManifold, REPRESENTATIONS)),
        representation in representations

        for prob in (constant, shifted), seed in 1:20

            Y = rand(Xoshiro(seed), M{T}, 6, 3)
            @test check_hvp(prob, Y; representation, rng = Xoshiro(100 + seed)).passed
        end
        # an asymmetry of the relative size `√eps(T)` is above the rounding error of the two terms, which
        # are `v` and `−v`, and the symmetry is relative to `16 √eps(T)` times their sizes
        t, Y = sqrt(eps(T)), trace_point(M, T)
        a, b = (tangent_part(Y, T.(randn(Xoshiro(seed), 6, 3))) for seed in 3:4)
        skewed(Hv, Y, v, p) = (Hv .= v .+ t .* (L * v); nothing)
        check = check_hvp(constant, Y; hvp = skewed, representation, v = a, w = b)
        size(v) = 16 * t * (norm(v + t * (L * v)) + norm(Y.A) * norm(v))
        expected = t * abs(dot(L * a, b) - dot(a, L * b)) /
                   (size(a) * norm(b) + norm(a) * size(b))
        @test check.symmetry≈expected rtol=64*t
        @test check.symmetry > sqrt(eps(T)) && check.passed === false
    end

    # in a tree the sizes are those of the manifold leaves: the large gradient of `u` has no term there
    x = NetworkParameters((Y = trace_point(StiefelManifold, T), u = ones(T, 2)))
    tree = OptimizationProblem((x, c) -> sum(abs2, x.Y.A) / 2 + c * sum(x.u);
        gradient = (g, x, c) -> (g.Y .= x.Y.A; g.u .= c; nothing),
        hvp = (Hv, x, v, c) -> (Hv.Y .= v.Y; Hv.u .= 0; nothing))
    skewed_leaf(Hv, x, v, c) = (Hv.Y .= v.Y .+ L * v.Y; Hv.u .= 0; nothing)
    for representation in (REPRESENTATIONS..., euclidean)
        @test count(
            seed -> check_hvp(
                tree, x, one(T); representation, rng = Xoshiro(seed)).passed,
            1:20) == 20
        wrong = check_hvp(tree, x, inv(eps(T)); hvp = skewed_leaf, representation,
            rng = Xoshiro(7))
        @test wrong.symmetry > T(0.01)
    end
end

@testset "a point drawn with the seed of check_hvp, $T" for T in REAL_ELTYPES
    # The first draws of the section repeat the numbers of the point and lie in its span, and the drift, half
    # of the admitted one, leaves a section there. The section of a 5 × 4 point has one column, so its
    # first four draws do. At a 2 × 1 point a random direction is almost normal for some seeds.
    function drawn(M, rng, N = 6, n = 3)
        Y = rand(rng, M{T}, N, n)
        Y.A .*= 1 + cbrt(eps(T))^2 / (4 * sqrt(T(n)))
        Y
    end
    constant = OptimizationProblem((Y, p) -> sum(abs2, Y.A) / 2;
        gradient = (g, Y, p) -> (g .= Y.A; nothing),
        hvp = (Hv, Y, v, p) -> (Hv .= v; nothing))
    for M in (StiefelManifold, GrassmannManifold), representation in REPRESENTATIONS,
        (N, n) in ((6, 3), (5, 4), (2, 1)), seed in 1:40
        Y = drawn(M, Xoshiro(seed), N, n)
        @test check_hvp(constant, Y; representation, rng = Xoshiro(seed)).passed
    end
    # the same where the product is not that of a constant
    for M in (StiefelManifold, GrassmannManifold), seed in 1:20

        Y, p = drawn(M, Xoshiro(seed)), trace_data(M, T)
        @test check_hvp(TRACE, Y, p; rng = Xoshiro(seed)).passed
    end
    tree = OptimizationProblem((x, p) -> (sum(abs2, x.Y.A) + sum(abs2, x.W.A)) / 2;
        gradient = (g, x, p) -> (g.Y .= x.Y.A; g.W .= x.W.A; nothing),
        hvp = (Hv, x, v, p) -> (Hv.Y .= v.Y; Hv.W .= v.W; nothing))
    for seed in 1:20
        rng = Xoshiro(seed)
        x = NetworkParameters((
            Y = drawn(StiefelManifold, rng), W = drawn(GrassmannManifold, rng)))
        @test check_hvp(tree, x; rng = Xoshiro(seed)).passed
    end
    # a section that is orthogonal to the point is kept
    Y = drawn(StiefelManifold, Xoshiro(1))
    geo = geometry(Y, Lift())
    @test _draw_point(geo, Y, Xoshiro(101)).λ == point(geo, Y, Xoshiro(101)).λ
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

    for (prob, point) in ((vector, x), (matrix, Y), (matrix, Z),
        (OptimizationProblem(tree_objective; gradient = tree_gradient!(1)), tree))
        needs_product = r"^ArgumentError: `check_hvp` needs an `hvp`, from its keyword or"
        @test_throws needs_product check_hvp(prob, point)
        @test_throws needs_product check_hvp(prob, point; hvp = nothing)
        for bad in (1, (Hv, x, v) -> nothing)
            @test_throws r"^ArgumentError: `hvp` is not callable as `hvp\(Hv, x, v, p\)`" check_hvp(
                prob, point; hvp = bad)
        end
    end
    for (M, P) in ((StiefelManifold, Y), (GrassmannManifold, Z)),
        representation in REPRESENTATIONS

        @test_throws r"^ArgumentError: the point is off its manifold" check_hvp(
            matrix, M(T(1.01) .* P.A); hvp, representation)
        for direction in ((v = P.A,), (w = P.A,))
            @test_throws r"^ArgumentError: the direction is not tangent" check_hvp(
                matrix, P; hvp, representation, direction...)
        end
    end
    @test_throws r"^ArgumentError: tree keys" check_hvp(
        OptimizationProblem(tree_objective; gradient = tree_gradient!(1)), tree; hvp,
        v = (Y = tangent(Y), W = zeros(T, 2, 2)))

    for M in (SymplecticStiefelManifold, BiorthogonalManifold)
        X = M(T.(rand(Xoshiro(1), M{Float64}, 6, 4).A))
        refused(check) = Regex("^ArgumentError: `$check` does not run on `$(nameof(M))`")
        for (x, ξ) in ((X, zeros(T, 6, 4)),
            (NetworkParameters((; l = (; X), v = x)),
            NetworkParameters((; l = (; X = zeros(T, 6, 4)), v = x))))
            @test_throws refused("check_gradient") check_gradient(matrix, x)
            @test_throws refused("check_hvp") check_hvp(matrix, x; hvp)
            @test_throws refused("check_retraction") check_retraction(x, ξ)
        end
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

    # the structured matrices that a solve runs on with their entries on a device
    W = JLArray(T[1.5 2; 0.7 -1])
    d = JLArray(T[1.5, -1])
    off = JLArray(T[0.5])
    quartic = OptimizationProblem((x, p) -> sum(abs2, x) / 2 + sum(y -> y^4, x) / 4;
        gradient = (g, x, p) -> (g .= x .+ x .^ 3; nothing))
    hvp = (Hv, x, v, p) -> (Hv .= v .+ 3 .* x .^ 2 .* v; nothing)
    for x in (Diagonal(d), Tridiagonal(off, d, off), UpperTriangular(W), LowerTriangular(W),
        JLArray(fill(T(0.7))))
        geo = geometry(x)
        @test typeof(_direction(geo, x, x, nothing, Xoshiro(1))) === typeof(x)
        # a direction has the norm of `x`, so `x` is its own direction
        for direction in (x, collect(x))
            @test collect(_direction(geo, x, x, direction, Xoshiro(1))) ≈ collect(x)
        end
    end
    x = UpperTriangular(W)
    test_order(check_gradient(quartic, x; rng = Xoshiro(1)), T, 2)
    @test check_hvp(quartic, x; hvp, rng = Xoshiro(1)).passed
    @test check_retraction(x, x; rng = Xoshiro(1)).passed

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
        check = check_hvp(prob, Y; representation = geodesic_lift, rng = Xoshiro(1),
            hvp = (Hv, Y, v, p) -> (Hv .= -2 .* (A * v * weights); nothing))
        test_order(check.product, T, 2)
        @test check.passed === true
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
