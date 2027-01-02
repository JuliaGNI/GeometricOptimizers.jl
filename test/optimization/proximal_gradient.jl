# `ProximalGradient` on the solve core: single steps against hand-computed values, row-sparse principal
# components with a known support, the step control, the counts of evaluations, and the refusals.

using GeometricOptimizers
using GeometricOptimizers: AbsoluteSum, Ambient, LINESEARCH_FAILED, MAXITERS, NONFINITE,
                           ProximalTerm, RowNormSum, SUCCESS, core_method,
                           direction!!, evaluate!!, is_rotation_invariant, prox!,
                           prox_jacobian!, step!!, term_value
using JLArrays: JLArray
using LinearAlgebra: Diagonal, I, Symmetric, diag, dot, eigen, eigvals, norm, qr, tr
using NeuralNetworkParameters: NetworkParameters
using Test

include("../helpers/allocations.jl")
include("../helpers/eltypes.jl")

## Problems

# An objective with its gradient on the plain matrix of the iterate, counted by call.
mutable struct Calls
    f::Int
    g::Int
    vg::Int
end
Calls() = Calls(0, 0, 0)

function counted_problem(f, ∇f!, calls = Calls())
    OptimizationProblem((x, p) -> (calls.f += 1; f(x.A));
        gradient = (g, x, p) -> (calls.g += 1; ∇f!(g, x.A); nothing))
end
function combined_problem(f, ∇f!, calls = Calls())
    OptimizationProblem((x, p) -> error("the value alone is never requested");
        value_and_gradient = (g, x, p) -> (calls.vg += 1; ∇f!(g, x.A); f(x.A)))
end

# The Q factor of `A` with a positive diagonal of the R factor, by Householder reflections in
# `BigFloat`.
function q_factor(A)
    F = qr(BigFloat.(A))
    Matrix(F.Q)[:, axes(A, 2)] * Diagonal(sign.(diag(F.R)))
end

# Row-sparse principal components: the covariance of a plane supported in the rows `support`, with a
# small dense symmetric perturbation, and its two leading eigenvectors as the start.
function planted(::Type{T}; support = 1:5, γ = 0.3, s = 1) where {T}
    N = 20
    U = zeros(BigFloat, N, 2)
    U[support, :] = q_factor([1 1; 1 -1; 1 2; 2 0; 1 -1])
    E = [cos(big(i * j)) for i in 1:N, j in 1:N]
    C = U * Diagonal(big.([9, 4])) * U' + 9 * I / big(100) + (E + E') / 40
    λ, Q = eigen(Symmetric(Float64.(C)))
    x₀ = T.(q_factor(Q[:, [N, N - 1]]))
    CT = T.(s * C)
    (; f = x -> -tr(x' * CT * x), ∇f! = (g, x) -> (g .= -2 .* (CT * x)),
        x₀, L = T(s * 2 * λ[N]), γ = T(s * γ), support, N)
end

# Principal components of a dense covariance, from a start with no zero entry. All entries are built in
# `BigFloat`.
function cosine(::Type{T}, N, n; s = 1) where {T}
    B = [cos(big(i * j^2)) for i in 1:N, j in 1:N]
    C = B * B' / N
    λ = eigvals(Symmetric(Float64.(C)))[N]
    CT = T.(s * C)
    (; f = x -> -tr(x' * CT * x), ∇f! = (g, x) -> (g .= -2 .* (CT * x)),
        x₀ = T.(q_factor([sin(big(i * j^2)) for i in 1:N, j in 1:n])), L = T(s * 2 * λ), C)
end

const TERMS = (row = (GrassmannManifold, RowNormSum), abs = (StiefelManifold, AbsoluteSum))

zero_rows(x) = [i for i in axes(x, 1) if all(iszero, view(x, i, :))]
outside(problem) = setdiff(1:(problem.N), problem.support)

circle(T) = StiefelManifold(T[0.6; 0.8;;])
square_gradient!(g, x) = (g[1] = x[1]; g[2] = 0)
sine_start(T, N, n) = T.(q_factor([sin(big(i + 2j)) for i in 1:N, j in 1:n]))

## One step against hand-computed values

@testset "One step on the Grassmann manifold, $T" for T in REAL_ELTYPES
    S = zeros(T, 4, 4)
    S[1:2, 1:2] = [1 0.5; 0.5 2]
    S[3, 1:2] = [-0.4, 0.8]
    S[4, 1:2] = [-2.4, -3.2]
    S[1:2, 3:4] = S[3:4, 1:2]'
    prob = counted_problem(x -> tr(x' * S * x) / 2, (g, x) -> (g .= S * x))
    x₀ = GrassmannManifold(T[1 0; 0 1; 0 0; 0 0])
    solver = init(prob, x₀, ProximalGradient(RowNormSum(2); t = 1 / 4))
    evaluate!!(solver; refresh = false)
    @test solver.state.measure ≈ 2 rtol=16eps(T)
    @test solver.state.f ≈ 5.5 rtol=16eps(T)
    status = step!!(solver)
    @test status isa GeometricOptimizers.OptimizationStatus{T}
    @test status.f ≈ 4.3767011 atol=max(1e-7, 64eps(T))
    @test status.stepnorm ≈ 0.5 rtol=16eps(T)
    @test (status.iterations, status.f_calls, status.g_calls) == (1, 2, 2)
    y = solver.state.x.A
    @test y isa Matrix{T}
    @test y[1, :]≈[0.957826, -0.102805] atol=1e-6
    @test y ≈ q_factor([1 0; 0 1; 0 0; 0.3 0.4]) rtol=32eps(T)
    @test iszero(y[3, :])
    # the start is not written
    @test x₀.A == T[1 0; 0 1; 0 0; 0 0]
end

@testset "One step with the absolute values on the sphere, $T" for T in REAL_ELTYPES
    g₀ = T[-0.4; 1.2; -0.1;;]
    prob = counted_problem(x -> dot(g₀, x), (g, x) -> (g .= g₀))
    solver = init(prob, StiefelManifold(T[0.6; 0.8; 0;;]),
        ProximalGradient(AbsoluteSum(0.2); t = 1 / 2))
    evaluate!!(solver; refresh = false)
    @test solver.state.measure ≈ 1 rtol=32eps(T)
    step!!(solver)
    @test solver.state.x.A isa Matrix{T}
    @test solver.state.x.A ≈ T[1; 0.5; 0;;] ./ sqrt(T(1.25)) rtol=32eps(T)
    @test iszero(solver.state.x.A[3])
end

@testset "One step without a nonsmooth term on the Stiefel manifold, $T" for T in REAL_ELTYPES
    G = T[0 2; 0 0; 0 4]
    prob = counted_problem(x -> dot(G, x), (g, x) -> (g .= G))
    solver = init(prob, StiefelManifold(T[1 0; 0 1; 0 0]),
        ProximalGradient(RowNormSum(0); t = 1 / 4))
    evaluate!!(solver; refresh = false)
    @test solver.state.measure ≈ sqrt(18) rtol=16eps(T)
    status = step!!(solver)
    @test status.stepnorm ≈ sqrt(18) / 4 rtol=16eps(T)
    @test solver.state.x.A isa Matrix{T}
    @test solver.state.x.A ≈ hcat(
        [1, 0.25, 0] ./ sqrt(1.0625), [-0.25, 1, -1] ./ sqrt(2.0625)) rtol=32eps(T)
end

@testset "The step is horizontal on the Grassmann manifold, $T" for T in REAL_ELTYPES
    S = [i == j ? T(i) : T(abs(i - j) == 1) for i in 1:5, j in 1:5]
    x₀ = GrassmannManifold(T.(q_factor([1 2; 3 -1; 0 1; 2 2; 1 0])))
    prob = counted_problem(x -> tr(x' * S * x) / 2, (g, x) -> (g .= S * x))
    solver = init(prob, x₀, ProximalGradient(RowNormSum(2); t = 0.1))
    evaluate!!(solver; refresh = false)
    @test norm(x₀.A' * solver.state.method_state.V) ≤ 64eps(T)
    _, status = solve!(solver)
    @test status.code === SUCCESS
    @test status.f isa T
    @test status.f ≈ 5.5 rtol=64eps(T)
end

## Row-sparse principal components

@testset "An exact support without a threshold, $name, $T" for T in REAL_ELTYPES,
    name in keys(TERMS)

    M, term = TERMS[name]
    F = (row = -12.1505925, abs = -11.9517721)[name]
    problem = planted(T)
    prob = counted_problem(problem.f, problem.∇f!)
    method = ProximalGradient(term(problem.γ); t = 1 / problem.L)
    solver = init(prob, M(problem.x₀), method)
    x, status = solve!(solver)
    @test status.code === SUCCESS
    @test x isa M{T, Matrix{T}}
    @test zero_rows(x.A) == 6:20
    @test status.f ≈ F atol=max(1e-7, 64eps(T) * abs(F))
    @test status.gnorm ≤ sqrt(eps(T)) * solver.state.reference
    @test status.linesearch_failures == 0
    @test status.drift ≤ 64eps(T)
    # `solve` gives the same
    x′, status′ = solve(prob, M(problem.x₀), method)
    @test x′.A == x.A && status′ == status
end

@testset "A support that is not in the first rows, $name, $T" for T in REAL_ELTYPES,
    name in keys(TERMS)

    M, term = TERMS[name]
    problem = planted(T; support = 16:20)
    x, status = solve(counted_problem(problem.f, problem.∇f!), M(problem.x₀),
        ProximalGradient(term(problem.γ); t = 1 / problem.L))
    @test status.code === SUCCESS
    @test eltype(x) === T
    @test zero_rows(x.A) == 1:15
end

@testset "The evaluations of a solve with rejected trials, $T" for T in REAL_ELTYPES
    problem = planted(T)
    method = ProximalGradient(RowNormSum(problem.γ); t = 4 / problem.L)
    x₀ = GrassmannManifold(problem.x₀)
    calls = Calls()
    x, status = solve(counted_problem(problem.f, problem.∇f!, calls), x₀, method)
    k = status.iterations
    @test status.code === SUCCESS
    @test eltype(x) === T
    @test zero_rows(x.A) == 6:20
    @test (status.f_calls, status.g_calls) == (calls.f, calls.g) == (1 + k + 2, 1 + k)
    calls = Calls()
    x, status = solve(combined_problem(problem.f, problem.∇f!, calls), x₀, method)
    k = status.iterations
    @test status.code === SUCCESS
    @test status.f_calls == status.g_calls == calls.vg == 1 + k + 2
end

@testset "A step size far too large is halved, $T" for T in REAL_ELTYPES
    problem = planted(T)
    solver = init(counted_problem(problem.f, problem.∇f!), GrassmannManifold(problem.x₀),
        ProximalGradient(RowNormSum(problem.γ); t = 100 / problem.L); g_reltol = 1e-3)
    x, status = solve!(solver)
    @test status.code === SUCCESS
    @test eltype(x) === T
    @test length(zero_rows(x.A)) == 15
    @test solver.state.method_state.t === solver.method.t / 2^7
end

@testset "An automatic gradient differentiates the smooth part, $T" for T in REAL_ELTYPES
    problem = planted(T)
    for (M, term) in TERMS
        method = ProximalGradient(term(problem.γ); t = 1 / problem.L)
        x₀ = M(problem.x₀)
        _, analytic = solve(counted_problem(problem.f, problem.∇f!), x₀, method)
        x, status = solve(OptimizationProblem((x, p) -> problem.f(x.A)), x₀, method)
        @test status.code === SUCCESS
        @test status.f isa T
        @test status.f ≈ analytic.f rtol=64eps(T)
        @test zero_rows(x.A) == 6:20
    end
end

@testset "A Hessian of the problem is ignored, $T" for T in REAL_ELTYPES
    problem = planted(T)
    reference = counted_problem(problem.f, problem.∇f!)
    given = OptimizationProblem(reference.f; gradient = reference.gradient,
        hessian = (H, x, p) -> error("a method that needs no Hessian evaluates it"))
    for (M, term) in TERMS
        method = ProximalGradient(term(problem.γ); t = 1 / problem.L)
        x₀ = M(problem.x₀)
        x, status = solve(given, x₀, method)
        x_reference, status_reference = solve(reference, x₀, method)
        @test x isa M{T} && x.A == x_reference.A
        @test status === status_reference
    end
end

@testset "The iterates without a nonsmooth term are those of GradientMethod, $T" for T in REAL_ELTYPES
    # the direction of `GradientMethod`, then an independent QR; the eigenvectors are stationary here,
    # so the start is another one
    problem = planted(T)
    prob = counted_problem(problem.f, problem.∇f!)
    t = 1 / problem.L
    solver = init(prob, StiefelManifold(sine_start(T, 20, 2)),
        ProximalGradient(RowNormSum(0); t))
    gradient_method = GradientMethod(;
        representation = Ambient(; metric = EuclideanMetric()))
    for _ in 1:10
        x = StiefelManifold(copy(solver.state.x.A))
        reference = init(prob, x, gradient_method)
        evaluate!!(reference; refresh = false)
        direction!!(reference.state, reference.method)
        y = q_factor(x.A + t * reference.state.ξ)
        status = step!!(solver)
        @test status.f_calls == status.iterations + 1
        @test solver.state.x.A isa Matrix{T}
        @test norm(solver.state.x.A - y) ≤ 64eps(T)
        @test norm(solver.state.x.A - x.A) > 1e5 * eps(T)
    end
end

@testset "The iterates do not depend on the basis of a subspace, $T" for T in REAL_ELTYPES
    problem = planted(T)
    Q = T[0.6 -0.8; 0.8 0.6]
    solvers = map((problem.x₀, problem.x₀ * Q)) do x₀
        init(counted_problem(problem.f, problem.∇f!), GrassmannManifold(x₀),
            ProximalGradient(RowNormSum(problem.γ); t = 1 / problem.L))
    end
    for _ in 1:5
        foreach(step!!, solvers)
        y, z = map(s -> s.state.x.A, solvers)
        @test eltype(y) === T
        @test norm(y * y' - z * z') ≤ 64eps(T)
    end
    @test norm(solvers[1].state.x.A - problem.x₀) > 1e-3
end

@testset "A change of scale of the objective, $s, t = $c/L, $T" for T in REAL_ELTYPES,
    s in (3e8, 3e-8), c in (1, 4)

    # with 4/L two trials are rejected, so the floor of the step size is read
    runs = map((1, s)) do scale
        problem = planted(T; s = scale)
        solve(counted_problem(problem.f, problem.∇f!), GrassmannManifold(problem.x₀),
            ProximalGradient(RowNormSum(problem.γ); t = c / problem.L))
    end
    (x, status), (x_s, status_s) = runs
    @test status.code === status_s.code === SUCCESS
    @test eltype(x_s) === T
    @test status_s.iterations == status.iterations
    @test status_s.f_calls - status_s.g_calls == status.f_calls - status.g_calls ==
          (c == 4 ? 2 : 0)
    @test norm(x_s.A - x.A) ≤ 64eps(T)
    @test zero_rows(x_s.A) == 6:20
end

@testset "Every subproblem of a dense problem is solved, $N × $n, scale $s, $T" for T in REAL_ELTYPES,
    (N, n, γ, s, F) in ((20, 10, 1, 1, 4.925449979), (20, 10, 1, 3e8, 4.925449979),
        (20, 10, 1, 3e-8, 4.925449979), (30, 20, 1, 1, 9.738150107),
        (20, 1, 0.5, 1, -0.186056993))

    problem = cosine(T, N, n; s)
    solver = init(counted_problem(problem.f, problem.∇f!), StiefelManifold(problem.x₀),
        ProximalGradient(AbsoluteSum(s * γ); t = 1 / problem.L))
    x, status = solve!(solver)
    @test status.code === SUCCESS
    @test eltype(x) === T
    @test status.f_calls == status.g_calls
    # a subproblem without a solution halves the step size
    @test solver.state.method_state.t === solver.method.t
    @test status.f / s≈F atol=max(1e-8, 64eps(T) * abs(F))
    if n > 1
        # the columns are unit vectors with n different supports, where F = s(n - ∑ Cᵢᵢ)
        support = setdiff(1:N, zero_rows(x.A))
        @test count(!iszero, x.A) == length(support) == n
        @test status.f / s≈n - sum(i -> problem.C[i, i], support) rtol=64eps(T)
    end
end

@testset "Re-orthonormalisation at every step $m, $T" for T in REAL_ELTYPES, m in (1, 3)

    problem = planted(T)
    calls = Calls()
    x, status = solve(counted_problem(problem.f, problem.∇f!, calls),
        GrassmannManifold(problem.x₀),
        ProximalGradient(RowNormSum(problem.γ); t = 4 / problem.L); reorthonormalize_every = m)
    k = status.iterations
    @test status.code === SUCCESS
    @test eltype(x) === T
    @test zero_rows(x.A) == 6:20
    @test (status.f_calls, status.g_calls) == (calls.f, calls.g) ==
          (1 + k + 2 + k ÷ m, 1 + k + k ÷ m)
end

## The step control

@testset "The required decrease is ‖V‖²/(2t), $T" for T in REAL_ELTYPES
    for (t, f_calls) in ((1, 2), (2, 3))
        solver = init(counted_problem(x -> x[1]^2 / 2, square_gradient!), circle(T),
            ProximalGradient(RowNormSum(0); t))
        status = step!!(solver)
        @test status.f_calls == f_calls
        @test solver.state.x.A isa Matrix{T}
        @test solver.state.x.A[1] ≈ 0.19473 atol=5e-6
        @test solver.state.method_state.t === one(T)
    end
end

@testset "The rounding error of a cancelling objective is no increase, $T" for T in REAL_ELTYPES
    # f ≈ -1 and h ≈ 1, and the step raises the value by 3 eps
    θ = sqrt(eps(T)) / 8
    f(x) = -one(T) + x[2, 1]^2 / 2 + (abs(x[2, 1]) < T(0.99) * θ ? 3eps(T) : zero(T))
    prob = counted_problem(f, (g, x) -> (fill!(g, 0); g[2, 1] = x[2, 1]))
    x, status = solve(prob, StiefelManifold([cos(θ) -sin(θ); sin(θ) cos(θ)]),
        ProximalGradient(RowNormSum(0.5); t = 1); g_abstol = T(0.4) * θ)
    @test status.code === SUCCESS
    @test eltype(x) === T
    @test (status.iterations, status.f_calls, status.linesearch_failures) == (1, 2, 0)
end

@testset "No trial lowers the objective, $T" for T in REAL_ELTYPES
    start = circle(T).A
    for (elsewhere, code) in ((1, LINESEARCH_FAILED), (Inf, NONFINITE))
        prob = counted_problem(x -> x == start ? 0.0 : elsewhere,
            (g, x) -> (g[1] = 1; g[2] = 0))
        x, status = solve(prob, circle(T), ProximalGradient(RowNormSum(0); t = 1))
        @test status.code === code
        @test x.A == start && eltype(x) === T
        @test (status.iterations, status.linesearch_failures) == (0, 1)
        @test status.f_calls == (T === Float32 ? 13 : 27)
        @test status.g_calls == 1
    end
end

@testset "A trial without a finite value is rejected, $T" for T in REAL_ELTYPES
    prob = counted_problem(x -> x[1] > 0.3 ? x[1]^2 / 2 : NaN, square_gradient!)
    solver = init(prob, circle(T), ProximalGradient(RowNormSum(0); t = 1))
    status = step!!(solver)
    @test status.code === MAXITERS
    @test status.f_calls == 3
    @test solver.state.x.A[1] ≈ 0.396734 atol=1e-6
    @test solver.state.method_state.t === T(1 / 2)
    # the direction of the state is that of the accepted trial, and not that of the rejected one
    V = -T[0.6 - 0.6^3; -0.6^2 * 0.8;;] ./ 2
    @test solver.state.ξ ≈ V
    @test status.stepnorm ≈ norm(V)
end

@testset "A trial whose orthonormalisation breaks down is rejected, $T" for T in REAL_ELTYPES
    prob = counted_problem(x -> x[3, 1] + x[3, 2], (g, x) -> (fill!(g, 0); g[3, :] .= 1))
    t = T === Float32 ? 1e5 : 1e9
    x₀ = StiefelManifold(T[1 0; 0 1; 0 0; 0 0])
    solver = init(prob, x₀, ProximalGradient(RowNormSum(0); t))
    evaluate!!(solver; refresh = false)
    @test GeometricOptimizers._cholesky_qr2(x₀.A + solver.state.method_state.V) === nothing
    _, status = solve!(solver)
    @test status.code === SUCCESS
    @test status.f isa T
    @test status.f ≈ -sqrt(2) rtol=64eps(T)
end

@testset "An accepted trial without a finite gradient, $T" for T in REAL_ELTYPES
    start = circle(T).A
    prob = counted_problem(x -> x[1]^2 / 2,
        (g, x) -> (square_gradient!(g, x); x == start || (g[2] = NaN)))
    solver = init(prob, circle(T), ProximalGradient(RowNormSum(0); t = 1 / 2))
    status = step!!(solver)
    @test status.code === NONFINITE
    @test solver.state.x.A == start
    @test (status.iterations, status.f_calls, status.g_calls) == (0, 2, 2)
    @test (status.stepnorm, status.linesearch_failures) == (0, 0)
end

@testset "A gradient of the wrong sign, $T" for T in REAL_ELTYPES
    problem = planted(T)
    prob = counted_problem(problem.f, (g, x) -> (problem.∇f!(g, x); g .*= -1))
    x₀ = sine_start(T, 20, 2)
    x, status = solve(prob, GrassmannManifold(x₀),
        ProximalGradient(RowNormSum(problem.γ); t = 1 / problem.L))
    @test status.code === LINESEARCH_FAILED
    @test x.A == x₀ && eltype(x) === T
    @test status.linesearch_failures == 1
end

# A term without a usable proximal map, and one with its own methods of every function.
struct NaNTerm <: ProximalTerm end
GeometricOptimizers.term_value(::NaNTerm, x) = zero(eltype(x))
GeometricOptimizers.prox!(P, ::NaNTerm, Z, t) = fill!(P, NaN)
GeometricOptimizers.prox_jacobian!(W, ::NaNTerm, Z, t, D) = copyto!(W, D)

# A bounded term whose proximal map clamps each entry to `[-bound, bound]`, used to test overflow
# guards in `_solve_subproblem!` and `_solve_tangent_step!`.
struct ClampedBoxTerm{T <: AbstractFloat} <: ProximalTerm
    bound::T
end
GeometricOptimizers.term_value(::ClampedBoxTerm, x) = zero(eltype(x))
function GeometricOptimizers.prox!(P, h::ClampedBoxTerm, Z, t)
    P .= clamp.(Z, -h.bound, h.bound)
    P
end
function GeometricOptimizers.prox_jacobian!(W, h::ClampedBoxTerm, Z, t, D)
    W .= ifelse.(abs.(Z) .< h.bound, D, zero(eltype(W)))
    W
end

@testset "An overflowing subproblem argument is rejected, $T" for T in REAL_ELTYPES
    scale, t = T === Float32 ? (1.0f18, 8.0f20) : (1e155, 1e155)
    prob = counted_problem(x -> scale * x[2], (g, x) -> (g[1] = 0; g[2] = scale))
    for h in (AbsoluteSum(zero(T)), RowNormSum(one(T)))
        x, status = solve(prob, circle(T), ProximalGradient(h; t))
        @test status.code === SUCCESS
        @test status.iterations > 0
        @test isfinite(status.gnorm)
        @test x.A ≈ T[0; -1;;] atol=sqrt(eps(T))
    end
    # even when `prox!` keeps `P` and the residual `E` finite, an infinite `norm(Z)` is rejected
    solver = init(prob, circle(T), ProximalGradient(ClampedBoxTerm(T(0.5)); t))
    ms = solver.state.method_state
    GeometricOptimizers._tangent_projection!(ms.ws.H, ms.ws.E, solver.state.pt, T[0; scale;;])
    @test !GeometricOptimizers._solve_subproblem!(
        ms.V, ms.ws, solver.state.pt, solver.method.h, t)
    @test isinf(norm(ms.ws.Z)) && isfinite(norm(ms.ws.E))
end

@testset "An overflowing stationarity measure is rejected, $T" for T in REAL_ELTYPES
    t = T === Float32 ? 1.0f-40 : 1e-310
    prob = counted_problem(x -> zero(T), (g, x) -> fill!(g, 0))
    x, status = solve(prob, circle(T), ProximalGradient(ClampedBoxTerm(T(0.75)); t))
    @test status.code === LINESEARCH_FAILED
    @test status.iterations == 0
    @test isnan(status.gnorm)
    @test status.linesearch_failures == 1
    @test x.A == circle(T).A
end

@testset "A subproblem without a solution, $T" for T in REAL_ELTYPES
    calls = Calls()
    solver = init(counted_problem(x -> x[1]^2 / 2, square_gradient!, calls), circle(T),
        ProximalGradient(NaNTerm(); t = 1))
    x, status = solve!(solver)
    @test status.code === LINESEARCH_FAILED
    @test isnan(status.gnorm)
    @test x.A == circle(T).A && eltype(x) === T
    @test (status.linesearch_failures, status.iterations) == (1, 0)
    @test calls.f == calls.g == 1
    @test solver.state.method_state.t === one(T)
end

# Half the squared norm, whose proximal map is `Z/(1 + t)`; the value and the map fail where asked.
struct HalfSquare{F} <: ProximalTerm
    fails::F
end
GeometricOptimizers.term_value(::HalfSquare, x) = sum(abs2, x) / 2
function GeometricOptimizers.prox!(P, h::HalfSquare, Z, t)
    h.fails(t) ? fill!(P, NaN) : (P .= Z ./ (1 + t))
end
GeometricOptimizers.prox_jacobian!(W, ::HalfSquare, Z, t, D) = (W .= D ./ (1 + t))

@testset "A term of the caller, $T" for T in REAL_ELTYPES
    # on the sphere the term is constant, so the solution is the minimiser of f
    prob = counted_problem(x -> x[1]^2 / 2, square_gradient!)
    x, status = solve(
        prob, circle(T), ProximalGradient(HalfSquare(t -> false); t = 1 / 2))
    @test status.code === SUCCESS
    @test status.f isa T
    @test status.f ≈ 1 / 2
    @test x.A ≈ T[0; 1;;] atol=sqrt(eps(T))
    # a subproblem that fails for a large step size is solved with a smaller one
    solver = init(prob, circle(T), ProximalGradient(HalfSquare(>(0.3)); t = 1))
    evaluate!!(solver; refresh = false)
    @test solver.state.method_state.t === T(1 / 4)
    @test isfinite(solver.state.measure)
    _, status = solve!(solver)
    @test status.code === SUCCESS && status.linesearch_failures == 0
end

# The same term with counters, where `fails(t, k)` decides on the `k`-th proximal map since `t` changed.
mutable struct CountedSquare{F} <: ProximalTerm
    const fails::F
    t::Float64
    k::Int
    maps::Int
    products::Int
end
CountedSquare(fails) = CountedSquare(fails, NaN, 0, 0, 0)
GeometricOptimizers.term_value(::CountedSquare, x) = sum(abs2, x) / 2
function GeometricOptimizers.prox!(P, h::CountedSquare, Z, t)
    h.k = h.t == t ? h.k + 1 : 1
    h.t = t
    h.maps += 1
    h.fails(t, h.k) ? fill!(P, NaN) : (P .= Z ./ (1 + t))
end
function GeometricOptimizers.prox_jacobian!(W, h::CountedSquare, Z, t, D)
    h.products += 1
    W .= D ./ (1 + t)
end

@testset "The work of one subproblem, $T" for T in REAL_ELTYPES
    prob = counted_problem(x -> x[1]^2 / 2, square_gradient!)
    # with one unknown, each Newton step takes one product and one proximal map
    h = CountedSquare((t, k) -> false)
    evaluate!!(init(prob, circle(T), ProximalGradient(h; t = 1)); refresh = false)
    @test h.products == h.maps - 1 > 0
    # a map that fails at the multiplier 0 ends each of the 61 attempts at once
    h = CountedSquare((t, k) -> true)
    solver = init(prob, circle(T), ProximalGradient(h; t = 1))
    evaluate!!(solver; refresh = false)
    @test (h.maps, h.products) == (61, 0)
    # the next step solves no subproblem again
    @test step!!(solver).code === LINESEARCH_FAILED
    @test h.maps == 61
    # one that fails at every other multiplier ends each attempt with its first line search of 31
    # trials, up to a `t` so small that the multiplier 0 is a solution
    h = CountedSquare((t, k) -> k > 1)
    evaluate!!(init(prob, circle(T), ProximalGradient(h; t = 1)); refresh = false)
    @test h.maps == h.products * (1 + 31) + 1 && h.products > 1
end

# The term 0.6 max(0, ‖P‖ - 1/2) on the ball ‖P‖ ≤ 1.2, with the norms of the arguments of its proximal map.
struct BallTerm <: ProximalTerm
    norms::Vector{Float64}
end
GeometricOptimizers.term_value(::BallTerm, x) = oftype(x[1], 0.6) * max(0, norm(x) - 1 // 2)
function GeometricOptimizers.prox!(P, h::BallTerm, Z, t)
    ρ = norm(Z)
    push!(h.norms, ρ)
    P .= (ρ ≤ 0.5 ? one(ρ) : clamp(ρ - 0.6 * t, 0.5, 1.2) / ρ) .* Z
end
# The derivative along `Z`, the only direction that a subproblem with one column and no gradient needs.
function GeometricOptimizers.prox_jacobian!(W, ::BallTerm, Z, t, D)
    W .= (norm(Z) ≤ 0.5 || 0.5 < norm(Z) - 0.6 * t < 1.2) .* D
end

@testset "A Newton step that halves the residual is taken, $T" for T in REAL_ELTYPES
    # At the multiplier 0 the map is constant, and the step of length 0.5/μ, with μ = 1e-3, leads to the
    # norm 501. The residual falls from 0.5 to 0.2 there, and the dual function grows. The next step is
    # 0.2/μ from there, and not a half of the first one.
    h = BallTerm(Float64[])
    prob = counted_problem(x -> zero(T), (g, x) -> fill!(g, 0))
    evaluate!!(init(prob, circle(T), ProximalGradient(h; t = 1)); refresh = false)
    @test h.norms[1:3] ≈ [1, 501, 301] rtol=64eps(T)
end

@testset "A subproblem that needs damped steps, $(nameof(term)), $N × $n, $T" for T in REAL_ELTYPES,
    (M, term, N, n, t) in ((StiefelManifold, AbsoluteSum, 4, 2, 10),
        (StiefelManifold, AbsoluteSum, 6, 3, 100), (GrassmannManifold, RowNormSum, 6, 2, 1))

    # a linear objective with a gradient that is large against the step size
    G = T[3 * cos(i * j) for i in 1:N, j in 1:n]
    prob = counted_problem(x -> dot(G, x), (g, x) -> copyto!(g, G))
    x₀ = M(sine_start(T, N, n))
    h = core_method(T, ProximalGradient(term(3); t)).h
    solver = init(prob, x₀, ProximalGradient(term(3); t))
    evaluate!!(solver; refresh = false)
    (; V) = solver.state.method_state
    @test solver.state.method_state.t === T(t)
    @test norm(V) > 1 / 10
    A = x₀.A' * V
    @test norm(M === StiefelManifold ? A + A' : A) ≤ 64 * N * t * eps(T)
    # the decrease of the strongly convex model at its minimiser
    @test dot(G, V) + term_value(h, x₀.A + V) - term_value(h, x₀.A) ≤
          -dot(V, V) / t + 64 * N * t * eps(T)
end

@testset "A new iterate whose subproblem has no solution, $T" for T in REAL_ELTYPES
    # from the first trial on, the proximal map fails for every `t` above 1e-12, which is far below
    # the floor of the step size
    broken = Ref(false)
    calls = Calls()
    prob = counted_problem(x -> (broken[] = calls.f > 1; x[1]^2 / 2), square_gradient!, calls)
    fails(t) = broken[] && t > 1e-12
    solver = init(prob, circle(T), ProximalGradient(HalfSquare(fails); t = 1 / 2))
    status = step!!(solver)
    @test status.iterations == 1
    @test isnan(status.gnorm)
    x = copy(solver.state.x.A)
    status = step!!(solver)
    @test status.code === LINESEARCH_FAILED
    @test status.linesearch_failures == 1
    @test solver.state.x.A == x
end

@testset "A failed subproblem does not pass the floor of the step size, $T" for T in REAL_ELTYPES
    # The trials with 1 and 1/2 are rejected, and the map fails for every smaller `t` above 1e-12,
    # which is far below the floor.
    start = circle(T).A
    prob = counted_problem(x -> x == start ? 0.0 : 1.0, (g, x) -> (g[1] = 1; g[2] = 0))
    solver = init(prob, circle(T), ProximalGradient(HalfSquare(t -> 1e-12 < t < 0.4); t = 1))
    x, status = solve!(solver)
    @test status.code === LINESEARCH_FAILED
    @test x.A == start
    @test (status.f_calls, status.linesearch_failures) == (3, 1)
    @test solver.state.method_state.t === T(1 / 2)
    # no trial belongs to the direction that replaced the rejected one
    @test isnan(solver.state.last.α)
end

@testset "A minimiser with a nonzero tangent gradient, $name, $T" for T in REAL_ELTYPES,
    name in keys(TERMS)

    # the gradient lies inside the subdifferential of the term at the zero row, so V is exactly 0
    M, term = TERMS[name]
    G = T[0 0; 0 0; 0.5 -0.3]
    prob = counted_problem(x -> dot(G, x), (g, x) -> copyto!(g, G))
    x₀ = T[1 0; 0 1; 0 0]
    x, status = solve(prob, M(x₀), ProximalGradient(term(1); t = 1))
    @test status.code === SUCCESS
    @test status.iterations == 0
    @test status.gnorm === zero(T)
    @test x.A == x₀
end

@testset "A start that is not finite keeps the step size, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem((x, p) -> x.A[1]^2 / 2;
        gradient = (g, x, p) -> (square_gradient!(g, x.A); g .*= p[1]; nothing))
    solver = init(prob, circle(T), ProximalGradient(RowNormSum(0); t = 1 / 2), T[NaN])
    @test step!!(solver).code === NONFINITE
    @test solver.state.method_state.t === T(1 / 2)
    status = step!!(solver, T[1])
    @test status.code === MAXITERS && status.iterations == 1
end

@testset "A projected point without a finite value restores the step, $T" for T in REAL_ELTYPES
    # The values are those at the start, at a rejected trial, which halves `t`, at the accepted trial
    # and at the projected point.
    count = Ref(0)
    values = (1.0, 2.0, 0.0, NaN)
    prob = OptimizationProblem(
        (x, p) -> (count[] += 1; count[] ≤ 4 ? values[count[]] : x.A[1]^2 / 2);
        gradient = (g, x, p) -> (square_gradient!(g, x.A); nothing))
    solver = init(prob, circle(T), ProximalGradient(RowNormSum(0); t = 1);
        reorthonormalize_every = 1)
    evaluate!!(solver; refresh = false)
    V, measure = copy(solver.state.method_state.V), solver.state.measure
    @test step!!(solver).code === NONFINITE
    ms = solver.state.method_state
    @test solver.state.x.A == circle(T).A
    @test ms.t === one(T)
    @test ms.V == V && ms.vnorm / ms.t == measure
    # the next step starts from the restored direction
    status = step!!(solver)
    @test status.iterations == 1
    @test solver.state.x.A[1] ≈ 0.19473 atol=5e-6
end

@testset "A nonsmooth term alone, $T" for T in REAL_ELTYPES
    c, s = cos(T(0.5)), sin(T(0.5))
    prob = counted_problem(x -> zero(T), (g, x) -> fill!(g, 0))
    _, status = solve(prob, StiefelManifold(T[c -s; s c; 0 0]),
        ProximalGradient(AbsoluteSum(1); t = 0.05))
    @test status.code === SUCCESS
    @test status.iterations == 16
    @test status.f isa T
    @test status.f ≈ 2 rtol=16eps(T)
end

@testset "A second solve starts with the step size of the method, $T" for T in REAL_ELTYPES
    problem = planted(T)
    solver = init(counted_problem(problem.f, problem.∇f!), GrassmannManifold(problem.x₀),
        ProximalGradient(RowNormSum(problem.γ); t = 4 / problem.L))
    runs = map(1:2) do _
        _, status = solve!(solver, GrassmannManifold(copy(problem.x₀)))
        @test solver.state.method_state.t === solver.method.t / 4
        status
    end
    @test runs[1] == runs[2]
    @test runs[1].f isa T
    @test runs[1].f_calls - runs[1].g_calls == 2
end

@testset "A step with other parameters, $T" for T in REAL_ELTYPES
    problem = planted(T)
    prob = OptimizationProblem((x, p) -> p[1] * problem.f(x.A);
        gradient = (g, x, p) -> (problem.∇f!(g, x.A); g .*= p[1]; nothing))
    method = ProximalGradient(RowNormSum(problem.γ); t = 4 / problem.L)
    solver = init(prob, GrassmannManifold(problem.x₀), method, T[1])
    for _ in 1:50
        step!!(solver)
        solver.state.method_state.t < solver.method.t && break
    end
    t = solver.state.method_state.t
    @test t < solver.method.t
    x = copy(solver.state.x.A)
    status = step!!(solver, T[1 / 2])
    # the value and the gradient at the iterate are those of the new parameters, and `t` is kept
    fresh = init(prob, GrassmannManifold(x), ProximalGradient(method.h; t), T[1 / 2])
    @test step!!(fresh).f == status.f
    @test fresh.state.x.A == solver.state.x.A
    @test solver.state.reference === fresh.state.reference
    @test solver.state.method_state.t === fresh.state.method_state.t ≤ t
end

@testset "A point without columns, $(nameof(M)), $T" for T in REAL_ELTYPES,
    M in (StiefelManifold, GrassmannManifold)

    prob = counted_problem(x -> zero(T), (g, x) -> g)
    x, status = solve(prob, M(zeros(T, 4, 0)), ProximalGradient(RowNormSum(1); t = 1))
    @test status.code === SUCCESS && status.iterations == 0
    @test size(x) == (4, 0) && eltype(x) === T
    M === StiefelManifold &&
        @test solve(prob, M(zeros(T, 4, 0)), ProximalGradient(AbsoluteSum(1); t = 1))[2].code ===
              SUCCESS
end

@testset "A square point, $T" for T in REAL_ELTYPES
    c, s = cos(T(0.5)), sin(T(0.5))
    prob = counted_problem(x -> zero(T), (g, x) -> fill!(g, 0))
    x, status = solve(prob, StiefelManifold(T[c -s; s c]),
        ProximalGradient(AbsoluteSum(1); t = 0.05))
    @test status.code === SUCCESS
    @test x.A ≈ I(2)
    # a subspace of full dimension has no tangent vector, so the start is a minimiser up to rounding
    _, status = solve(prob, GrassmannManifold(T[1 0; 0 1]),
        ProximalGradient(RowNormSum(1); t = 0.05); g_abstol = 64eps(T) / 0.05)
    @test status.code === SUCCESS && status.iterations == 0
end

## The terms

@testset "The values and the proximal maps, $T" for T in REAL_ELTYPES
    Z = T[3 4; 0.3 -0.4; 0 0; -6 8]
    P = similar(Z)
    @test term_value(RowNormSum(T(2)), Z) ≈ 31
    @test term_value(RowNormSum(T(2)), Z) isa T
    @test term_value(AbsoluteSum(T(2)), Z) ≈ 2 * 21.7
    @test term_value(AbsoluteSum(T(2)), Z) isa T
    @test prox!(P, RowNormSum(T(2)), Z, T(0.5)) === P
    @test P ≈ [2.4 3.2; 0 0; 0 0; -5.4 7.2]
    @test iszero(P[2:3, :])
    @test prox!(P, AbsoluteSum(T(2)), Z, T(0.5)) === P
    @test P ≈ [2 3; 0 0; 0 0; -5 7]
    @test iszero(P[2:3, :])
    for h in (RowNormSum(zero(T)), AbsoluteSum(zero(T)))
        @test prox!(P, h, Z, T(0.5)) == Z
        W = similar(Z)
        D = T[1 2; 3 4; 5 6; 7 8]
        @test prox_jacobian!(W, h, Z, T(0.5), D) == D
        @test term_value(h, Z) === zero(T)
    end
    # a value that is not a number is not hidden by a zero
    @test isnan(prox!(P, RowNormSum(T(2)), fill(T(NaN), 4, 2), T(0.5))[1])
    @test isnan(prox!(P, AbsoluteSum(T(2)), fill(T(NaN), 4, 2), T(0.5))[1])
    @test is_rotation_invariant(RowNormSum(1))
    @test !is_rotation_invariant(AbsoluteSum(1))
    @test !is_rotation_invariant(NaNTerm())
end

@testset "The rounding error of the value of a term, $(nameof(term)), $T" for T in REAL_ELTYPES,
    (term, reference) in (
        (RowNormSum, x -> sum(i -> sqrt(sum(abs2, x[i, :])), axes(x, 1))),
        (AbsoluteSum, x -> sum(abs, x)))

    h = term(one(T))
    for N in (1, 10000)
        x = T[cos(i * j) for i in 1:N, j in 1:4]
        value = term_value(h, x)
        @test value isa T
        @test value ≈ reference(big.(x)) rtol=4eps(T)
    end
    for (N, n) in ((5, 0), (0, 0), (0, 5))
        @test term_value(h, zeros(T, N, n)) === zero(T)
    end
end

@testset "The value of a term allocates nothing, $(nameof(term)), $T" for T in REAL_ELTYPES,
    term in (RowNormSum, AbsoluteSum)

    h = term(one(T))
    x = T[cos(i * j) for i in 1:200, j in 1:4]
    @test min_allocated(term_value, h, x) == 0
    @test min_allocated(collect, x) > 0
end

@testset "The generalised Jacobian of $(nameof(term)), $T" for T in REAL_ELTYPES,
    term in (RowNormSum, AbsoluteSum)

    # the kinks are at the norm 0.35 of a row and at the size 0.35 of an entry
    h, t = term(T(0.7)), T(0.5)
    Z = T[0.9 -0.5; 0.1 0.2; -1.3 0.6; 0.05 -0.1; 0.5 1.1]
    J = zeros(T, 10, 10)
    for k in 1:10
        D = zeros(T, 5, 2)
        D[k] = 1
        W = similar(D)
        @test prox_jacobian!(W, h, Z, t, D) === W
        J[:, k] = vec(W)
    end
    δ = cbrt(eps(BigFloat))
    central = zeros(BigFloat, 10, 10)
    for k in 1:10
        D = zeros(BigFloat, 5, 2)
        D[k] = δ
        plus = prox!(similar(D), h, big.(Z) + D, big(t))
        minus = prox!(similar(D), h, big.(Z) - D, big(t))
        central[:, k] = vec((plus - minus) / 2δ)
    end
    @test J ≈ central rtol=16eps(T)
    @test norm(J - J') ≤ 4eps(T)
    @test all(λ -> -16eps(T) ≤ λ ≤ 1 + 16eps(T), eigvals(Symmetric(J)))
    # two rows, or four entries, are inside the kink
    @test count(iszero, diag(J)) == 4
end

## The interface

@testset "The refused arguments of the method and the terms" begin
    h = RowNormSum(1)
    for t in (0, -1, NaN, Inf, -Inf, true)
        @test_throws r"^ArgumentError: t must be" ProximalGradient(h; t)
    end
    @test_throws r"^UndefKeywordError: keyword argument `t` not assigned" ProximalGradient(h)
    @test ProximalGradient(h; t = 2).t === 2.0
    @test ProximalGradient(h; t = 2.0f0).t === 2.0f0
    for term in (RowNormSum, AbsoluteSum)
        for γ in (-1, NaN, Inf, false)
            @test_throws r"^ArgumentError: γ must be" term(γ)
        end
        @test term(0).γ === 0.0
        @test term(0.5f0).γ === 0.5f0
        @test_throws r"^ArgumentError: γ must be finite and nonnegative" core_method(
            Float32, ProximalGradient(term(1e300); t = 1))
    end
    # out of range only after the conversion to the element type
    @test_throws r"^ArgumentError: t = 1.0e-60 is 0.0 in Float32, and t must be finite" core_method(
        Float32, ProximalGradient(h; t = 1e-60))
    @test_throws r"^ArgumentError: t = 1.0e60 is Inf in Float32, and t must be finite" core_method(
        Float32, ProximalGradient(h; t = 1e60))
end

@testset "The refused starts, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem((x, p) -> zero(T);
        gradient = (g, x, p) -> error("no start here reaches the gradient"))
    Y = T[1 0; 0 1; 0 0]
    row, absolute = ProximalGradient(RowNormSum(1); t = 1),
    ProximalGradient(AbsoluteSum(1); t = 1)
    starts = (T[1, 0], Y, NetworkParameters((a = StiefelManifold(Y),)))
    for x₀ in starts, method in (row, absolute), entry in (init, solve)
        @test_throws r"^ArgumentError: `ProximalGradient` runs on a `StiefelManifold` or a `GrassmannManifold`, not" entry(
            prob, x₀, method)
    end
    for M in (StiefelManifold, GrassmannManifold)
        @test_throws r"^ArgumentError: `ProximalGradient` runs on the host" init(
            prob, M(JLArray(Y)), row)
    end
    for method in (absolute, ProximalGradient(NaNTerm(); t = 1))
        @test_throws r"^ArgumentError: .* is not invariant under a change of the basis"s init(
            prob, GrassmannManifold(Y), method)
        @test init(prob, StiefelManifold(Y), method) isa
              GeometricOptimizers.OptimizationSolver
    end
    # the starts that no method of the core accepts
    @test_throws r"^ArgumentError: .*requires rows ≥ columns" init(
        prob, StiefelManifold(T[1 0]), row)
    @test_throws r"^ArgumentError: a start is" init(prob, StiefelManifold([1 0; 0 1]), row)
end

@testset "Optimizer and TrainingOptimizer refuse the method" begin
    Y = StiefelManifold([1.0 0.0; 0.0 1.0; 0.0 0.0])
    method = ProximalGradient(RowNormSum(1); t = 1)
    refusal = r"^ArgumentError: `ProximalGradient` runs in a solve of an `OptimizationProblem`"
    @test_throws refusal Optimizer(Y, x -> sum(abs2, x.A); algorithm = method)
    @test_throws refusal GeometricOptimizers.change_precision(Float32, method)
    # the keyword `algorithm` of `TrainingOptimizer` admits its own methods only
    @test_throws r"^TypeError: in keyword argument algorithm" TrainingOptimizer(
        Y; algorithm = method, linesearch = 0.1)
end

@testset "The training loop refuses the method, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem((x, p) -> zero(T);
        gradient = (g, x, p) -> error("no start here reaches the gradient"))
    Y = StiefelManifold(T[1 0; 0 1; 0 0])
    method = ProximalGradient(RowNormSum(0.3); t = 1)
    # `step_size` is given, because the method has no default one and that refusal comes first
    for x₀ in (Y, NetworkParameters((a = Y,)))
        @test_throws r"^ArgumentError: a training step runs .*, and not a `ProximalGradient`" TrainingOptimizer(
            prob, x₀, method; step_size = 1)
    end
end

@testset "The types, $name, $T" for T in REAL_ELTYPES, name in (:row, :abs, :stiefel_row)

    M, term = name === :stiefel_row ? (StiefelManifold, RowNormSum) : TERMS[name]
    problem = planted(T)
    method = ProximalGradient(term(problem.γ); t = 1 / problem.L)
    @test method isa OptimizerMethod
    @test isbits(method)
    for prob in (counted_problem(problem.f, problem.∇f!),
        combined_problem(problem.f, problem.∇f!))
        solver = init(prob, M(problem.x₀), method)
        @test isbits(solver.method)
        @test (@inferred step!!(solver)).iterations == 1
        @test (@inferred step!!(solver, nothing)).iterations == 2
    end
    # the numbers of a method in another precision are converted
    S = T === Float32 ? Float64 : Float32
    converted = core_method(S, method)
    @test converted.t === S(method.t) && converted.h.γ === S(method.h.γ)
end

@testset "show prints a constructor of the same method" begin
    for h in (RowNormSum(0.3), RowNormSum(0.3f0), AbsoluteSum(2)), t in (0.1, 0.1f0, 1)

        method = ProximalGradient(h; t)
        for (object, text) in (
            method => repr(method), method => string(method), h => repr(h))
            @test Core.eval(@__MODULE__, Meta.parse(text)) === object
        end
    end
end
