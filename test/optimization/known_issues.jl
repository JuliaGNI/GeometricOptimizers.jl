# Seven solves in which `Optimizer` reports a convergence away from the minimiser or without the
# gradient test, or does not converge, on the solve of an `OptimizationProblem`. The issues are 240 (a
# failed line search is invisible), 225 (a solve that diverges downhill), 153 (a search that finds no
# decrease), 154 (a small fixed step), 155 (the gradient tolerance under an offset), 234 (a start two
# ulps from the standard one) and 235 (a start near the minimiser).

using GeometricOptimizers
using GeometricOptimizers: GeometricSolvers, LINESEARCH_FAILED, MAXITERS, STALLED, SUCCESS
using LinearAlgebra: norm
using Test

include("../helpers/eltypes.jl")

quadratic(x) = (x[1]^2 + 10 * x[2]^2) / 2
quadratic_gradient(x) = [x[1], 10 * x[2]]

function problem(f, g)
    OptimizationProblem((x, p) -> f(x); gradient = (h, x, p) -> copyto!(h, g(x)))
end

# The solve, with the norm of the gradient at its result computed here.
function run_core(f, g, x₀; method = GradientMethod, linesearch = nothing, kw...)
    x, status = solve(problem(f, g), x₀, method(; linesearch); kw...)
    @test x isa typeof(x₀)
    @test status.gnorm ≈ norm(g(x))
    converged = norm(g(x)) ≤ sqrt(eps(eltype(x))) * norm(g(x₀))
    @test (status.code === SUCCESS) == converged
    x, status
end

const VALUE_SEARCHES = (GeometricSolvers.Backtracking(),
    GeometricSolvers.Backtracking(; expand = true), GeometricSolvers.Bisection(),
    GeometricSolvers.StrongWolfe(), GeometricSolvers.StrongWolfe(; approximate = true))

far(T) = T[T == Float32 ? 1e6 : 1e15]
unbounded(x) = -sqrt(1 + x[1]^2)
unbounded_gradient(x) = [-x[1] / sqrt(1 + x[1]^2)]

@testset "B1: the status counts the failed line searches, $T" for T in REAL_ELTYPES
    _, status = run_core(unbounded, unbounded_gradient, far(T); max_iterations = 20)
    @test status.code === MAXITERS
    @test status.iterations == 20
    @test status.linesearch_failures == status.iterations
end

@testset "A14: a solve that diverges downhill, $T" for T in REAL_ELTYPES
    _, status = run_core(unbounded, unbounded_gradient, far(T);
        linesearch = GeometricSolvers.Static(0.1))
    @test status.code === STALLED
    @test status.gnorm ≈ 1
    @test status.linesearch_failures == 0
end

@testset "K27: a gradient of the wrong sign, $T" for T in REAL_ELTYPES
    @testset "$(nameof(typeof(linesearch)))" for linesearch in VALUE_SEARCHES
        x, status = run_core(quadratic, x -> -quadratic_gradient(x), T[1, 1]; linesearch)
        @test status.code in (STALLED, LINESEARCH_FAILED)
        @test x == T[1, 1] && status.iterations == 0
        @test status.gnorm ≈ sqrt(T(101))
        @test status.linesearch_failures == 1
    end
end

@testset "K28: a small fixed step, $T" for T in REAL_ELTYPES
    f, g = x -> 1 + quadratic(x), quadratic_gradient
    linesearch = GeometricSolvers.Static(1e-3)
    _, status = run_core(f, g, T[1, 1]; linesearch, max_iterations = 100_000)
    @test status.code === SUCCESS
    _, status = run_core(f, g, T[1, 1]; linesearch, max_iterations = 100)
    @test status.code === MAXITERS && status.iterations == 100
end

@testset "K29: the defaults under an offset, $T" for T in REAL_ELTYPES
    _, status = run_core(
        x -> 1000 + 100 * quadratic(x), x -> 100 * quadratic_gradient(x), T[1, 1])
    @test status.code === SUCCESS
end

@testset "K30: a start near the minimiser, $T" for T in REAL_ELTYPES
    f, g = x -> sum(x .^ 2 .+ x .^ 4) + 1, x -> 2 .* x .+ 4 .* x .^ 3
    @testset "$a" for a in (1e-3, 5e-4)
        x, status = run_core(f, g, T[a])
        @test status.code === SUCCESS
        @test abs(x[1]) ≤ 2 * sqrt(eps(T)) * T(a)
        # `run_core` asserts that the code is `SUCCESS` only where the gradient test holds
        run_core(f, g, T[a]; linesearch = GeometricSolvers.Backtracking())
        for method in (BFGS, DFP, LBFGS)
            _, status = run_core(f, g, T[a]; method)
            @test (status.code, status.iterations) == (SUCCESS, 1)
        end
    end
end

@testset "K26: the starts within 3 ulps, $method" for method in (BFGS, DFP, LBFGS)
    f(x) = 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2
    g(x) = [-400 * x[1] * (x[2] - x[1]^2) - 2 * (1 - x[1]), 200 * (x[2] - x[1]^2)]
    near(a) = [nextfloat(Float32(a), k) for k in -3:3]
    rosenbrock = problem(f, g)
    for x₁ in near(-1.2), x₂ in near(1)

        x, status = solve(
            rosenbrock, [x₁, x₂], method(); g_reltol = 1e-5, max_iterations = 300)
        @test x isa Vector{Float32}
        @test status.code === SUCCESS
        @test norm(g(x)) ≤ 1.01f-5 * norm(g([x₁, x₂]))
    end
end
