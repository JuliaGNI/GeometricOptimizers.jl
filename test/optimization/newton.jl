# `Newton` on the solve core: the step of its three variants against closed forms and the old core, the
# codes of a step that it refuses, its evaluation counts, a Hessian from the caller, its range, its entry
# points, and the starts that it refuses.

using ForwardDiff: ForwardDiff
using GeometricOptimizers
using GeometricOptimizers: change_precision, core_method, GeometricSolvers,
                           GradientRegularization,
                           increase_iteration_number!, initialize_state!, LINESEARCH_FAILED,
                           MAXITERS, NONFINITE, solver_step!, SpectralModification, step!!,
                           SUCCESS
using JLArrays: JLArray
using LinearAlgebra: Diagonal, dot, norm
using NeuralNetworkParameters: NetworkParameters
using Random: Xoshiro
using SimpleSolvers: SimpleSolvers
using Test

include("../helpers/eltypes.jl")

const UNIT_STEP = GeometricSolvers.Static(1.0)
const NEWTON = Newton()
const SPECTRAL = Newton(; modification = SpectralModification())
regularized(H) = Newton(; modification = GradientRegularization(; H))
unit_step(; kw...) = Newton(; linesearch = UNIT_STEP, kw...)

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
const FC = OptimizationProblem(fc; gradient = fc_gradient!)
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

# The objective `xᵀAx/2 + bᵀx`, with `p = (A, b)`.
const QUADRATIC = OptimizationProblem((x, p) -> dot(x, p[1], x) / 2 + dot(p[2], x);
    gradient = (g, x, p) -> (g .= p[1] * x .+ p[2]; nothing))

# The iterate after one step of `method` from `x₀`.
function one_step(prob, x₀, method, p = nothing)
    solver = init(prob, x₀, method, p)
    step!!(solver)
    @test solver.state.iterations == 1
    solver.state.x
end
function quadratic_step(T, A, b, method)
    one_step(QUADRATIC, zeros(T, length(b)), method, (Matrix{T}(A), Vector{T}(b)))
end

function is_close(x, expected::Vector{T}) where {T}
    x isa Vector{T} && isapprox(x, expected; rtol = 16 * eps(T))
end

@testset "The direction without a modification, $T" for T in REAL_ELTYPES
    # the unit steps of the old core, whose Hessian and solve are those of SimpleSolvers
    x = fc_start(T)
    opt = Optimizer(x, v -> fc(v, one(T)); ∇F! = (g, v) -> fc_gradient!(g, v, one(T)),
        algorithm = Newton(), linesearch = SimpleSolvers.Static(one(T)))
    old = OptimizerState(Newton(), x)
    initialize_state!(old, opt, x)
    solver = init(FC, fc_start(T), unit_step(), one(T))
    for _ in 1:5
        increase_iteration_number!(old)
        solver_step!(x, old, opt)
        GeometricOptimizers.update!(old, opt, x, fc(x, one(T)))
        step!!(solver)
        @test solver.state.x isa Vector{T}
        @test norm(solver.state.x - x) ≤ 64 * eps(T) * norm(x)
    end
    @test norm(x - fc_start(T)) > 1

    # an indefinite Hessian: an ascending solution gives `−g`, and a descending one is kept
    A = Diagonal([4, -1])
    @test is_close(quadratic_step(T, A, [0.5, 4], unit_step()), T[-0.5, -4])
    @test is_close(quadratic_step(T, A, [4, 0.5], unit_step()), T[-1, 0.5])
    # a solution with the slope 0 does not descend
    @test is_close(quadratic_step(T, Diagonal([1, -1]), [1, 1], unit_step()), T[-1, -1])
    # a singular Hessian gives `−g`
    singular = OptimizationProblem((x, p) -> (x[1] + x[2] - 1)^2;
        gradient = (g, x, p) -> (g .= 2 * (x[1] + x[2] - 1); nothing))
    @test is_close(one_step(singular, T[1, 2], unit_step()), T[-3, -2])
    # also where the slope of the solution is `−Inf` instead of `NaN`
    @test is_close(quadratic_step(T, Diagonal([1, 0]), [0, 1], unit_step()), T[0, -1])
end

@testset "The spectral modification, $T" for T in REAL_ELTYPES
    method = unit_step(; modification = SpectralModification())
    # the eigenvalues −1 and 3 with the eigenvectors (−0.8, 0.6) and (0.6, 0.8)
    A = [0.44 1.92; 1.92 1.56]
    @test is_close(quadratic_step(T, A, [1, 0], method), T[-0.76, 0.32])
    # the eigenvalues −9, 18 and 36 with the eigenvectors (2, −2, 1)/3, (1, 2, 2)/3 and (2, 1, −2)/3,
    # whose matrix is symmetric for no choice of their signs
    A = [14 16 -14; 16 8 2; -14 2 23]
    @test is_close(quadratic_step(T, A, [162, 0, 0], method), T[-11, 5, -4])
    x = quadratic_step(T, Diagonal([1, -1e-12, -2]), [1, 1, 1], method)
    @test is_close(x, T[-1, -1 / (2 * sqrt(eps(T))), -0.5])
    @test x[[1, 3]]≈T[-1, -0.5] rtol=16*eps(T)
    linear = OptimizationProblem((x, p) -> x[1] + 2 * x[2];
        gradient = (g, x, p) -> (g .= (1, 2); nothing))
    @test is_close(one_step(linear, T[1, 1], method), T[0, -1])
    # a subnormal maximum eigenvalue whose relative floor underflows to zero gives `-g`
    sub = Diagonal(T[10 * nextfloat(zero(T)), zero(T)])
    @test is_close(quadratic_step(T, sub, [1, 1], method), T[-1, -1])
end

@testset "The gradient regularization, $T" for T in REAL_ELTYPES
    # `λ = √(0.8 · 5) = 2`
    @test is_close(quadratic_step(T, Diagonal([4, 1]), [3, 4], regularized(0.8)),
        T[-1 / 2, -4 / 3])

    # The step bound `‖s‖ ≤ ‖g‖/(1 + λ)` and the Hessian constant `2H` along the path give
    # `‖g₊‖ ≤ H‖g‖² + λ‖g‖ ≤ 2√H‖g‖^(3/2)` for `‖g‖ ≤ 1/(4H)`.
    H = T(5)
    solver = init(FC, fc_start(T), regularized(5), one(T); g_reltol = 0)
    step!!(solver)
    g₀ = norm(fc_gradient(fc_start(T)))
    checked = 0
    for _ in 1:60
        gnorm = solver.state.gnorm
        step!!(solver).code === MAXITERS || break
        bound = 2 * sqrt(H) * gnorm^T(3 // 2)
        gnorm ≤ 1 / (4 * H) && bound > 1000 * eps(T) * g₀ || continue
        checked += 1
        @test solver.state.gnorm ≤ bound
        @test solver.state.x isa Vector{T} && solver.state.gnorm isa T
    end
    @test checked ≥ 1

    # a shifted Hessian that is not positive definite
    saddle = OptimizationProblem((x, p) -> x[1]^2 - x[2]^2 + x[2]^4)
    x, status = solve(saddle, T[1, 0.1], regularized(1))
    @test status.code === LINESEARCH_FAILED
    @test status.linesearch_failures == 1 && status.iterations == 0
    @test x isa Vector{T}
    @test x == T[1, 0.1]

    # a unit step that raises the value, and an `H` for which none does
    root = OptimizationProblem((x, p) -> sqrt(1 + x[1]^2);
        gradient = (g, x, p) -> (g[1] = x[1] / sqrt(1 + x[1]^2); nothing))
    x, status = solve(root, T[2], regularized(1e-6))
    @test status.code === LINESEARCH_FAILED
    @test status.linesearch_failures == 1 && status.iterations == 0
    @test status.f_calls == 2 && status.g_calls == 1
    @test x isa Vector{T}
    @test x == T[2]
    x, status = solve(root, T[2], regularized(0.5))
    @test status.code === SUCCESS && status.linesearch_failures == 0
    @test x isa Vector{T} && abs(x[1]) ≤ 2 * sqrt(eps(T))

    # a value that is not finite is no value above that of the iterate, and does not call `gradient`
    barrier = OptimizationProblem(
        (x, p) -> x[1] > 0 ? x[1] - log(x[1]) : oftype(x[1], Inf);
        gradient = (g, x, p) -> (
            x[1] > 0 || error("gradient called outside domain");
            g[1] = 1 - 1 / x[1];
            nothing))
    x, status = solve(barrier, T[3], regularized(1e-6))
    @test status.code === NONFINITE && status.linesearch_failures == 0
    @test status.f_calls == 2 && status.g_calls == 1
    @test x isa Vector{T}
    @test x == T[3]

    # an overflowed trial point returns `NONFINITE` without calling `f` or `gradient` on it
    big_x = (floatmax(T) / T(4)) * T(3)
    overflow = OptimizationProblem(
        (x, p) -> all(isfinite, x) ? big_x * (x[1] + big_x) : T(100);
        gradient = (g, x, p) -> (g[1] = big_x; nothing))
    x, status = solve(overflow, T[-big_x], regularized(inv(big_x)))
    @test status.code === NONFINITE && status.linesearch_failures == 0
    @test status.f_calls == 1 && status.g_calls == 1
    @test x isa Vector{T} && x == T[-big_x]
end

@testset "The round-off band of the unit step, $T" for T in REAL_ELTYPES
    # The value `p[1]` at the start, and `p[2]` more near the minimiser 0, where the unit step ends.
    bump = OptimizationProblem(
        (x, p) -> p[1] + x[1]^2 / 2 + (abs(x[1]) < p[3] ? p[2] : zero(p[2]));
        gradient = (g, x, p) -> (g[1] = x[1]; nothing))
    for offset in (1, -1), (rise, taken) in ((2, true), (4, true), (5, false))

        p = T[offset, rise * eps(T), sqrt(eps(T)) / 16]
        solver = init(bump, [sqrt(eps(T)) / 8], regularized(1e-6), p)
        step!!(solver)
        @test solver.state.x isa Vector{T}
        @test solver.state.iterations == taken
        @test solver.state.linesearch_failures == !taken
        @test (abs(solver.state.x[1]) < p[3]) == taken
    end
end

@testset "A Hessian that is not finite, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem((x, p) -> abs(x[1])^1.5 + (x[2] - 1)^2;
        gradient = (g, x, p) -> begin
            g[1] = 3 * sign(x[1]) * sqrt(abs(x[1])) / 2
            g[2] = 2 * (x[2] - 1)
            nothing
        end)
    for method in (NEWTON, SPECTRAL, regularized(1))
        x, status = solve(prob, T[0, 3], method)
        @test status.code === NONFINITE
        @test status.iterations == 0 && status.linesearch_failures == 0
        @test x isa Vector{T}
        @test x == T[0, 3]

        # at a stationary point a step reads the Hessian, and a solve stops before it
        solver = init(prob, T[0, 1], method)
        @test step!!(solver).code === NONFINITE
        @test solver.state.x isa Vector{T} && solver.state.x == T[0, 1]
        x, status = solve(prob, T[0, 1], method)
        @test status.code === SUCCESS && status.iterations == 0
        @test x isa Vector{T} && x == T[0, 1]
    end
end

@testset "The scale of the objective, $T" for T in REAL_ELTYPES
    for (name, method) in (
        "none" => s -> NEWTON, "spectral" => s -> SPECTRAL,
        "regularized" => s -> regularized(5 * s))
        x₁, status₁ = solve(FC, fc_start(T), method(1), one(T))
        @test status₁.code === SUCCESS
        @test x₁ isa Vector{T}
        # the smallest curvature is 1
        @test norm(x₁ - fc_minimiser(T)) ≤
              2 * sqrt(eps(T)) * norm(fc_gradient(fc_start(T)))
        for s in (3e-8, 3e8)
            x, status = solve(FC, fc_start(T), method(s), T(s))
            @test status.code === SUCCESS
            @test x isa Vector{T}
            @test norm(x - x₁) ≤ 64 * eps(T) * norm(x₁)
        end
    end
end

@testset "The entry points, $T" for T in REAL_ELTYPES
    for method in (NEWTON, SPECTRAL, regularized(5))
        x₁, status₁ = solve(FC, fc_start(T), method, one(T))
        # a solver that starts at its own iterate, and then again from another start with other parameters
        solver = init(FC, zeros(T, 5), method, T(0.5))
        x, status = solve!(solver)
        @test status.code === SUCCESS && status.iterations ≥ 1
        @test x isa Vector{T}
        @test norm(x - x₁) ≤ 2 * sqrt(eps(T)) * norm(fc_gradient(fc_start(T)))
        y = fc_start(T)
        x, status = solve!(solver, y, one(T))
        @test x === y
        @test status.code === SUCCESS && status.iterations == status₁.iterations
        @test norm(x - x₁) ≤ 64 * eps(T) * norm(x₁)
        @test status.f ≈ status₁.f
    end
end

@testset "The evaluations, $T" for T in REAL_ELTYPES
    values, hessians, gradients, pairs = (Ref(0) for _ in 1:4)
    function f(x::AbstractVector{S}, p) where {S}
        if S <: ForwardDiff.Dual
            @test ForwardDiff.valtype(S) <: ForwardDiff.Dual
            hessians[] += 1
        else
            values[] += 1
        end
        fc(x, p)
    end
    gradient!(g, x, p) = (gradients[] += 1; fc_gradient!(g, x, p))
    pair!(g, x, p) = (pairs[] += 1; fc_gradient!(g, x, p); fc(x, p))
    for method in (NEWTON, SPECTRAL, regularized(5)),
        (prob, separate) in ((OptimizationProblem(f; gradient = gradient!), true),
            (OptimizationProblem(f; value_and_gradient = pair!), false))

        foreach(c -> c[] = 0, (values, hessians, gradients, pairs))
        x, status = solve(prob, fc_start(T), method, one(T))
        @test x isa Vector{T}
        k = status.iterations
        @test status.code === SUCCESS && k ≥ 3
        @test status.f_calls == status.g_calls == k + 1
        @test hessians[] == k
        @test (values[], gradients[], pairs[]) ==
              (separate ? (k + 1, k + 1, 0) : (0, 0, k + 1))
    end
end

# The exact Hessian of `fc`. The return value of a `hessian` is not read, so this one returns something
# else.
function fc_hessian!(H, x, s)
    n = length(x)
    fill!(H, 0)
    for i in 1:n
        H[i, i] = s * (cosh(x[i]) + (1 < i < n ? 2 : 1))
    end
    for i in 2:n
        H[i - 1, i] = H[i, i - 1] = -s
    end
    "not read"
end

const HardwareVector = Vector{<:Union{Float32, Float64}}

@testset "The step with a Hessian from the caller, $T" for T in REAL_ELTYPES
    parabola = (x, p) -> x[1]^2 / 2
    parabola_gradient! = (g, x, p) -> (g[1] = x[1]; nothing)
    # the Hessian 2 is not that of the objective, so the step shows which one it takes
    double = OptimizationProblem(parabola; gradient = parabola_gradient!,
        hessian = (H, x, p) -> (H[1, 1] = 2; nothing))
    spectral = unit_step(; modification = SpectralModification())
    # the third variant adds `λ = √(H‖g‖)`, which is 1 here and in the first step of each test below
    for (method, expected) in ((unit_step(), 1 / 2), (spectral, 1 / 2),
        (regularized(1), 2 / 3))
        @test is_close(one_step(double, T[1], method), T[expected])
    end

    # the lower triangle is neither read nor tested
    for unread in (NaN, Inf, 5)
        linear = OptimizationProblem((x, p) -> 3 * x[1];
            gradient = (g, x, p) -> (g .= (3, 0); nothing),
            hessian = (H, x, p) -> (H .= [2 1; unread 2]; nothing))
        for (method, expected) in ((unit_step(), [-2, 1]), (spectral, [-2, 1]),
            (regularized(1 / 3), [-9 / 8, 3 / 8]))
            @test is_close(one_step(linear, T[0, 0], method), T.(expected))
        end
    end

    # each step evaluates the Hessian with its own parameters
    scaled = OptimizationProblem(parabola; gradient = parabola_gradient!,
        hessian = (H, x, p) -> (H[1, 1] = p; nothing))
    for (method, first_step, second_step) in ((unit_step(), 1 / 2, 3 / 8),
        (spectral, 1 / 2, 3 / 8),
        (regularized(1), 2 / 3, 2 / 3 * (1 - 1 / (4 + sqrt(2 / 3)))))
        solver = init(scaled, T[1], method, 2)
        step!!(solver)
        @test is_close(solver.state.x, T[first_step])
        step!!(solver, 4)
        @test is_close(solver.state.x, T[second_step])
    end

    # the Hessian is a `Matrix` of the element type of the iterate, also for a start that is no `Vector`
    typed = OptimizationProblem(parabola; gradient = parabola_gradient!,
        hessian = (H, x, p) -> begin
            @test H isa Matrix{T} && size(H) == (1, 1) && x isa Vector{T}
            H[1, 1] = 2
        end)
    for method in (unit_step(), spectral, regularized(1))
        solver = init(typed, view(ones(T, 3), 2:2), method)
        @test @inferred(step!!(solver)).code === MAXITERS
        @test solver.state.x isa Vector{T}
    end
end

@testset "An objective that refuses dual numbers, $T" for T in REAL_ELTYPES
    f(x::HardwareVector, p) = fc(x, p)
    gradient!(g::HardwareVector, x::HardwareVector, p) = fc_gradient!(g, x, p)
    pair!(g::HardwareVector, x::HardwareVector, p) = (fc_gradient!(g, x, p); fc(x, p))
    for method in (NEWTON, SPECTRAL, regularized(5)),
        kw in ((; gradient = gradient!), (; value_and_gradient = pair!))

        x, status = solve(OptimizationProblem(f; kw..., hessian = fc_hessian!),
            fc_start(T), method, one(T))
        @test x isa Vector{T} && status.code === SUCCESS
        # the automatic Hessian calls `f` with dual numbers
        @test_throws r"^MethodError: no method matching .*::Vector\{ForwardDiff\.Dual" solve(
            OptimizationProblem(f; kw...), fc_start(T), method, one(T))
    end
end

@testset "A Hessian from the caller that is not finite, $T" for T in REAL_ELTYPES
    for H₀ in ([NaN 0; 0 1], [1 0; 0 NaN], [1 NaN; 0 1], [1 Inf; 0 1], [-Inf 0; 0 1])
        prob = OptimizationProblem((x, p) -> sum(abs2, x);
            gradient = (g, x, p) -> (g .= 2 .* x; nothing),
            hessian = (H, x, p) -> (H .= H₀; nothing))
        for method in (unit_step(), NEWTON, SPECTRAL, regularized(1))
            solver = init(prob, T[1, 2], method)
            status = step!!(solver)
            @test status.code === NONFINITE
            @test status.iterations == 0 && status.linesearch_failures == 0
            @test solver.state.x isa Vector{T} && solver.state.x == T[1, 2]
            x, status = solve(prob, T[1, 2], method)
            @test status.code === NONFINITE && status.iterations == 0
            @test x isa Vector{T} && x == T[1, 2]
        end
    end
end

@testset "A solve with a Hessian from the caller, $T" for T in REAL_ELTYPES
    hessians = Ref(0)
    hessian!(H, x, p) = (hessians[] += 1; fc_hessian!(H, x, p))
    prob = OptimizationProblem(fc; gradient = fc_gradient!, hessian = hessian!)
    for method in (NEWTON, SPECTRAL, regularized(5))
        automatic, _ = solve(FC, fc_start(T), method, one(T))
        hessians[] = 0
        x, status = solve(prob, fc_start(T), method, one(T))
        k = status.iterations
        @test status.code === SUCCESS && k ≥ 3
        @test x isa Vector{T}
        @test norm(x - automatic) ≤ 64 * eps(T) * norm(automatic)
        @test hessians[] == k
        @test status.f_calls == status.g_calls == k + 1
    end
end

@testset "The parameters, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem((x, p) -> p[1] * x[1]^2 / 2 - p[2] * x[1];
        gradient = (g, x, p) -> (g[1] = p[1] * x[1] - p[2]; nothing))
    for modification in (nothing, SpectralModification())
        solver = init(prob, T[1], unit_step(; modification), T[1, 2])
        step!!(solver)
        @test is_close(solver.state.x, T[2])
        step!!(solver, T[4, 2])
        @test is_close(solver.state.x, T[0.5])
    end
end

@testset "A stationary and an empty start, $T" for T in REAL_ELTYPES
    square = OptimizationProblem((x, p) -> sum(abs2, x .- 1; init = zero(eltype(x)));
        gradient = (g, x, p) -> (g .= 2 .* (x .- 1); nothing))
    flat = OptimizationProblem((x, p) -> sum(x -> x^4, x);
        gradient = (g, x, p) -> (g .= 4 .* x .^ 3; nothing))
    for method in (NEWTON, SPECTRAL, regularized(1)),
        (prob, x₀) in ((square, ones(T, 3)), (flat, zeros(T, 2)), (square, T[]))

        solver = init(prob, x₀, method)
        @test step!!(solver).code === SUCCESS
        @test solver.state.x isa Vector{T} && solver.state.x == x₀
        x, status = solve(prob, x₀, method)
        @test status.code === SUCCESS && status.iterations == 0
        @test x isa Vector{T}
        @test x == x₀
    end
end

@testset "BigFloat" begin
    for method in (NEWTON, regularized(5))
        x, status = solve(FC, fc_start(BigFloat), method, big(1.0); g_reltol = 1e-40)
        @test x isa Vector{BigFloat}
        @test status.code === SUCCESS
        @test norm(fc_gradient(x)) ≤ 1e-40 * norm(fc_gradient(fc_start(BigFloat)))
    end
    # the generic factorisations read the upper triangle of a Hessian from the caller alone
    function upper!(H, x, s)
        fc_hessian!(H, x, s)
        for j in axes(H, 2), i in (j + 1):lastindex(H, 1)

            H[i, j] = NaN
        end
    end
    prob = OptimizationProblem(fc; gradient = fc_gradient!, hessian = upper!)
    for method in (NEWTON, regularized(5))
        x, status = solve(prob, fc_start(BigFloat), method, big(1.0); g_reltol = 1e-40)
        @test x isa Vector{BigFloat}
        @test status.code === SUCCESS
        @test norm(fc_gradient(x)) ≤ 1e-40 * norm(fc_gradient(fc_start(BigFloat)))
    end
end

@testset "The method" begin
    line_search = GeometricSolvers.StrongWolfe(; approximate = true)
    methods = (NEWTON, unit_step(), SPECTRAL, regularized(0.5))
    @test all(isbits, methods)
    for T in REAL_ELTYPES, method in methods

        solver = init(FC, fc_start(T), method, one(T))
        @test isbits(solver.method)
        @test @inferred(step!!(solver)).code === MAXITERS
        # the numbers of the method have the element type of the iterate
        search, modification = solver.method.linesearch, solver.method.modification
        if method === regularized(0.5)
            @test search === nothing &&
                  modification === GradientRegularization(; H = T(0.5))
        else
            @test search === core_method(T, GradientMethod(;
                linesearch = something(method.linesearch, line_search))).linesearch
            @test modification === method.modification
        end
    end
    @test sprint(show, Newton()) == "Newton"
    both_options = unit_step(; modification = SpectralModification())
    for method in (methods[2:end]..., regularized(0.5f0), both_options)
        # the printed form builds the method and holds only the options that are set
        printed = sprint(show, method)
        @test Core.eval(@__MODULE__, Meta.parse(printed)) === method
        @test !occursin("nothing", printed)
        @test !occursin("GradientRegularization{", printed)
    end
    @test occursin("GradientRegularization(; H = 0.5)",
        sprint(show, GradientRegularization(; H = 0.5)))
    @test occursin("GradientRegularization(; H = 0.5f0)",
        sprint(show, GradientRegularization(; H = 0.5f0)))
    @test change_precision(Float32, Newton()) === Newton()

    @test GradientRegularization(; H = 2).H === 2.0
    @test GradientRegularization(; H = 2.0f0).H === 2.0f0
    @test_throws r"^ArgumentError: the element type of `GradientRegularization` is a concrete `AbstractFloat`" GradientRegularization{AbstractFloat}(1.0)
    for H in (0, 0.0, -1, -0.5, NaN, Inf, NaN32)
        @test_throws r"^ArgumentError: `H` of a `GradientRegularization` is positive and finite" GradientRegularization(;
            H)
    end
    for H in (true, false, nothing, 1.0im)
        @test_throws r"^ArgumentError: `H` of a `GradientRegularization` is a positive real" GradientRegularization(;
            H)
    end
    @test_throws UndefKeywordError(:H) GradientRegularization()
    for H in (1e-50, 1e50)
        @test_throws r"^ArgumentError: `H` of a `GradientRegularization` .* in Float32" init(
            FC, fc_start(Float32), regularized(H), 1.0f0)
    end
    @test_throws r"^ArgumentError: a `Newton` with a `GradientRegularization` takes the unit" unit_step(;
        modification = GradientRegularization(; H = 1))
    for modification in (:spectral, SpectralModification, 1.0)
        @test_throws r"^ArgumentError: `modification` is a `GradientRegularization" Newton(;
            modification)
    end
    for linesearch in (SimpleSolvers.Backtracking(), 0.1)
        @test_throws r"^ArgumentError: `linesearch` is a line search of GeometricSolvers" Newton(;
            linesearch)
    end
    # the old core takes neither option
    old(algorithm) = Optimizer(ones(2), x -> sum(abs2, x); algorithm)
    @test old(Newton()).algorithm === Newton()
    @test_throws r"^ArgumentError: the line search in a `Newton` belongs to" old(unit_step())
    for method in (SPECTRAL, regularized(1))
        @test_throws r"^ArgumentError: the modification in a `Newton` belongs to" old(method)
    end
end

@testset "The refused starts, $T" for T in REAL_ELTYPES
    square = OptimizationProblem((x, p) -> sum(abs2, x);
        gradient = (g, x, p) -> (g .= 2 .* x; nothing))
    # a Hessian from the caller changes no refusal
    with_hessian = OptimizationProblem(square.f; gradient = square.gradient,
        hessian = (H, x, p) -> error("a refused start evaluates no Hessian"))
    for method in (NEWTON, SPECTRAL, regularized(1))
        for prob in (square, with_hessian),
            x₀ in (ones(T, 2, 2), rand(Xoshiro(1), StiefelManifold{T}, 4, 2),
                NetworkParameters((a = ones(T, 2),)), JLArray(ones(T, 2, 2)))

            @test_throws r"^ArgumentError: Newton optimizes an AbstractVector only" init(
                prob, x₀, method)
        end
        @test_throws r"^ArgumentError: Newton runs on the host" init(
            with_hessian, JLArray(ones(T, 2)), method)
        # the message names the type of the start
        @test_throws Regex("^ArgumentError: Newton optimizes .*, not a Matrix\\{$T\\}\$") init(
            square, ones(T, 2, 2), method)
        @test_throws r"^ArgumentError: Newton runs on the host" init(
            square, JLArray(ones(T, 2)), method)
        # a start that is no `Vector`
        x, status = solve(square, view(ones(T, 4), 2:3), method)
        @test x isa Vector{T} && status.code === SUCCESS
    end
end

@testset "The element types of the spectral modification" begin
    for T in (Float16, BigFloat)
        @test_throws r"^ArgumentError: a `SpectralModification` runs in Float32 and Float64" init(
            FC, fc_start(T), SPECTRAL, one(T))
    end
end
