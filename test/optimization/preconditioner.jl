# The preconditioner of `LBFGS` and of `RiemannianTrustRegion`, the caller's norm of the gradient test, and
# the trial points whose value is not finite. The references are the textbook update in `BigFloat`, a
# change of variables, closed forms and iterates that a hand calculation gives.

using GeometricOptimizers
using GeometricOptimizers: Ambient, GeometricSolvers, MAXITERS, NONFINITE, STALLED, SUCCESS,
                           step!!
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using LinearAlgebra: LinearAlgebra, Cholesky, Diagonal, I, dot, norm
using NeuralNetworkParameters: NetworkParameters
using Test

include("../helpers/standard_problems.jl")
include("../helpers/allocations.jl")

allowscalar(false)

# One problem type for every objective of this file: `p` holds the objective and its gradient.
const CALLED = OptimizationProblem((x, p) -> p[1](x)::eltype(x);
    gradient = (g, x, p) -> (copyto!(g, p[2](x)); nothing))
start(f, g, x₀, method; kw...) = init(CALLED, x₀, method, Function[f, g]; kw...)
run_solve(f, g, x₀, method; kw...) = solve(CALLED, x₀, method, Function[f, g]; kw...)

fixed(α) = GeometricSolvers.Static(α)

# The solver after `n` steps, which no stop test ends.
function after(n, f, g, x₀, method; kw...)
    solver = start(f, g, x₀, method; g_reltol = 0, kw...)
    foreach(_ -> step!!(solver), 1:n)
    solver
end

# A tabulated value of seven digits, in the precision of `x`.
agrees(x, y) = isapprox(x, eltype(x).(y); rtol = max(1e-6, 64 * eps(eltype(x))))

# `(d₁x₁² + d₂x₂² + …)/2` and its gradient.
weighted(d) = (x -> sum(d .* x .^ 2) / 2, x -> d .* x)

# A diagonal preconditioner that `rule(d, x, p, k)` changes at its `k`-th refresh. It records the point
# and the parameters of each refresh.
struct Refreshed{T, F, Q}
    d::Vector{T}
    rule::F
    points::Vector{Vector{T}}
    parameters::Vector{Q}
end
Refreshed(d, rule, ::Type{Q} = Nothing) where {Q} = Refreshed(d, rule, typeof(d)[], Q[])
LinearAlgebra.ldiv!(r::AbstractVector, P::Refreshed, q::AbstractVector) = (r .= q ./ P.d)
function GeometricOptimizers.refresh!(P::Refreshed{T, F, Q}, x, p) where {T, F, Q}
    push!(P.points, copy(x))
    Q === Nothing || push!(P.parameters, p)
    P.rule(P.d, x, p, length(P.points))
    nothing
end

## The preconditioner

# The Hessian has the eigenvalues 1 to 1e6, and `P` is within a factor of 3 of its diagonal.
spread(::Type{T}) where {T} = T.(exp10.(range(0, 6; length = 50)))
spread_preconditioner(d::Vector{T}) where {T} = T.(d .* (1 .+ sin.(1:50) ./ 2))

@testset "Fewer iterations on an ill-conditioned quadratic, $T" for T in REAL_ELTYPES
    d = spread(T)
    f, g = weighted(d)
    P = Diagonal(spread_preconditioner(d))
    _, plain = run_solve(f, g, ones(T, 50), LBFGS(); g_reltol = 1e-4)
    x, status = run_solve(f, g, ones(T, 50), LBFGS(); g_reltol = 1e-4, preconditioner = P)
    @test eltype(x) === T
    @test plain.code === status.code === SUCCESS
    @test plain.iterations > 5 * status.iterations
    @test status.iterations ≤ 10
    @test status.preconditioner_failures == 0
    # the scale of `P` does not matter
    for σ in (T(3e-8), T(3e8))
        _, scaled = run_solve(f, g, ones(T, 50), LBFGS(); g_reltol = 1e-4,
            preconditioner = Diagonal(σ .* P.diag))
        @test scaled.code === SUCCESS
        @test scaled.iterations ≤ 10
        @test scaled.preconditioner_failures == 0
    end
end

@testset "Two steps by hand, $T" for T in REAL_ELTYPES
    f, g = weighted(T[1, 10])
    P = Diagonal(T[1, 4])
    two(; initial) = after(2, f, g, T[1, 1], LBFGS(; linesearch = fixed(0.25), initial);
        preconditioner = P).state.x
    x = two(; initial = :scaled)
    @test x isa Vector{T}
    @test agrees(x, [0.6491110, 0.2777856])
    # `initial = :bfgs` has `γ = 1`
    @test agrees(two(; initial = :bfgs), [0.5590125, 0.2813895])
end

@testset "P = I is the method without a preconditioner, $T" for T in REAL_ELTYPES
    x₀ = standard_problem("rosenbrock10").x₀(T)
    f, g = rosenbrock10(T), rosenbrock10_gradient(T)
    for initial in (:scaled, :bfgs), P in (I, Diagonal(ones(T, 10)))

        plain = after(10, f, g, x₀, LBFGS(; initial)).state.x
        x = after(10, f, g, x₀, LBFGS(; initial); preconditioner = P).state.x
        @test eltype(x) === T
        @test norm(x - plain) ≤ 64 * eps(T) * norm(plain)
    end
end

@testset "P = LLᵀ is the change of variables x = L⁻ᵀy, $T" for T in REAL_ELTYPES
    A = T[3 1 0; 1 5 2; 0 2 9]
    L = T[2 0 0; 1 3 0; -1 1 1.5]
    f(x) = dot(x, A * x) / 2 + sum(x .^ 4) / 4
    g(x) = A * x .+ x .^ 3
    x₀ = T[1, -2, 1.5]
    P = Cholesky(L, 'L', 0)
    for initial in (:scaled, :bfgs)
        method = LBFGS(; linesearch = fixed(0.25), initial)
        x = after(10, f, g, x₀, method; preconditioner = P).state.x
        y = after(10, y -> f(L' \ y), y -> L \ g(L' \ y), L' * x₀, method).state.x
        @test eltype(x) === T
        @test norm(x - L' \ y) ≤ 64 * eps(T) * norm(x₀)
    end
end

# The inverse Hessian that the pairs give from `H₀`, by the product form of BFGS.
function textbook(H₀, pairs)
    Q = Matrix{BigFloat}(H₀)
    for (s, y) in pairs
        ρ = 1 / dot(s, y)
        V = I - ρ * y * s'
        Q = V' * Q * V + ρ * s * s'
    end
    Q
end

@testset "A refresh at each step keeps the pairs, $T" for T in REAL_ELTYPES
    d = T[1, 5, 20]
    f(x) = sum(d .* x .^ 2) / 2 + sum(x .^ 4) / 4
    g(x) = d .* x .+ x .^ 3
    # not a multiple of the Hessian, and another one at each step
    rule(P, x, p, k) = (P .= (d .+ 3 .* x .^ 2) .* T[1, k, 1 + k / 2])
    # the default search of `LBFGS` evaluates trial points; `P` must not see them
    for (linesearch, n) in ((fixed(0.25), 4), (nothing, 4))
        P = Refreshed(ones(T, 3), rule)
        solver = start(f, g, T[1, -2, 1.5], LBFGS(; linesearch); g_reltol = 0,
            preconditioner = P)
        @test isempty(P.points)
        points, directions, matrices = [copy(solver.state.x)], Vector{T}[], Vector{T}[]
        for _ in 1:n
            step!!(solver)
            push!(matrices, copy(P.d))
            push!(directions, copy(solver.state.ξ))
            push!(points, copy(solver.state.x))
        end
        @test P.points == points[1:n]
        @test solver.state.linesearch_failures == 0
        @test solver.state.preconditioner.failures == 0
        xs = [BigFloat.(x) for x in points]
        gs = [big.(d) .* x .+ x .^ 3 for x in xs]
        pairs = [(xs[k + 1] - xs[k], gs[k + 1] - gs[k]) for k in 1:n]
        for k in 1:n
            H = inv(Diagonal(big.(matrices[k])))
            held = pairs[1:(k - 1)]
            γ = k == 1 ? big(1) : dot(held[end]...) / dot(held[end][2], H * held[end][2])
            d_k = -textbook(γ * H, held) * gs[k]
            ξ = BigFloat.(directions[k])
            @test norm(d_k - ξ) ≤ 1e3 * eps(T) * norm(d_k)
        end
    end
end

@testset "The refresh gets the present parameters, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem((x, p) -> p * sum(abs2, x) / 2;
        gradient = (g, x, p) -> (g .= p .* x; nothing))
    P = Refreshed(ones(T, 2), (d, x, p, k) -> nothing, T)
    solver = init(prob, T[1, 2], LBFGS(; linesearch = fixed(0.25)), T(1);
        preconditioner = P, g_reltol = 0)
    step!!(solver)
    step!!(solver, T(2))
    step!!(solver)
    @test P.parameters == T[1, 2, 2]
    # an object without a method of its own is not changed
    @test GeometricOptimizers.refresh!(P.d, T[1, 2], nothing) === nothing
end

@testset "A preconditioner that is not positive definite, $T" for T in REAL_ELTYPES
    f, g = weighted(T[1, 2])
    method = LBFGS(; linesearch = fixed(0.25))
    # both products are negative
    solver = after(2, f, g, T[2, 1 / 2], method; preconditioner = Diagonal(-ones(T, 2)))
    @test agrees(solver.state.x, [1.125, 0.125])
    @test step!!(solver).preconditioner_failures == 3
    # a new solve counts from 0
    _, status = solve!(solver)
    @test status.iterations > 0
    @test status.preconditioner_failures == status.iterations
    # `qᵀP⁻¹q` of the second step alone
    solver = after(2, f, g, T[2, 1 / 2], method; preconditioner = Diagonal(T[1, -3]))
    @test agrees(solver.state.x, [1.125, 0.2916667])
    @test solver.state.preconditioner.failures == 1
    @test solver.state.method_state.npairs == 2
    # `yᵀP⁻¹y` of the second step
    flip(d, x, p, k) = (k == 2 && (d[2] = -1); nothing)
    solver = after(2, f, g, T[1, 1], method; preconditioner = Refreshed(ones(T, 2), flip))
    @test agrees(solver.state.x, [0.5625, 0.25])
    @test solver.state.preconditioner.failures == 1
end

@testset "A preconditioner whose inverse is not finite, $T" for T in REAL_ELTYPES
    f, g = weighted(T[1, 2])
    method = LBFGS(; linesearch = fixed(0.25))
    for bad in T[0, NaN]
        # `q ./ d` holds `Inf` or `NaN`, at the first step and at the second one
        for k₀ in (1, 2)
            spoil(d, x, p, k) = (k == k₀ && (d[2] = bad); nothing)
            solver = after(k₀, f, g, T[1, 1], method;
                preconditioner = Refreshed(ones(T, 2), spoil))
            @test solver.state.preconditioner.failures == 1
            @test agrees(solver.state.x, k₀ == 1 ? [0.75, 0.5] : [0.5625, 0.25])
        end
    end
end

@testset "A scale γ that is not positive and finite, $T" for T in REAL_ELTYPES
    # `yᵀP⁻¹y` and `qᵀP⁻¹q` are positive, and `sᵀy / yᵀP⁻¹y` overflows
    c = T[1e-3, 2e-3]
    f, g = weighted(c)
    enlarge(d, x, p, k) = (k == 2 && (d .= inv(floatmin(T))); nothing)
    solver = after(2, f, g, T[1e6, 1e6], LBFGS(; linesearch = fixed(0.25));
        preconditioner = Refreshed(ones(T, 2), enlarge))
    y = solver.state.method_state.Y[1]      # the pair of the first step
    @test 0 < dot(y, y .* floatmin(T)) < Inf
    @test agrees(solver.state.x, 1e6 .* (1 .- 0.25 .* [1e-3, 2e-3]) .^ 2)
    @test solver.state.preconditioner.failures == 1

    # `yᵀP⁻¹y` is positive and finite, and `γ = (sᵀy / ‖y‖) / (yᵀP⁻¹y / ‖y‖)` underflows to 0
    c_big = T === Float64 ? T[1e20, 2e20] : T[1.0f8, 2.0f8]
    x₀_small = T === Float64 ? T[1e-22, 1e-22] : T[1.0f-10, 1.0f-10]
    α_small = T === Float64 ? T(1e-21) : T(1.0f-9)
    f_big, g_big = weighted(c_big)
    shrink(d, x, p, k) = (k == 2 && (d .= floatmin(T)); nothing)
    solver = after(2, f_big, g_big, x₀_small, LBFGS(; linesearch = fixed(α_small));
        preconditioner = Refreshed(ones(T, 2), shrink))
    @test solver.state.preconditioner.failures == 1
    @test solver.state.method_state.steepest
    @test agrees(solver.state.x, x₀_small .* (1 .- α_small .* c_big) .^ 2)
end

@testset "A scaled product γP⁻¹q that overflows or underflows, $T" for T in REAL_ELTYPES
    # `γ` and `qᵀP⁻¹q / ‖q‖` are positive and finite, while `γP⁻¹q` overflows (isotropic and
    # anisotropic `P`) or underflows to 0
    cases = T === Float64 ?
            (
        (T[1e-100, 1e-100], T[1e250, 1e250], T[1e-20, 1e-20], T[1e50, -1e50]),
        (T[1.0, 1.0, 1e-200], T[1e85, 0.0, 0.0], T[1e-85, 0.0, 0.0], T[0.0, 1.0, 1e-50]),
        (T[1e100, 1e100], T[1e-250, 1e-250], T[1e20, 1e20], T[1e-60, -1e-60])
    ) :
            (
        (T[1.0f-10, 1.0f-10], T[1.0f16, 1.0f16], T[1.0f-16, 1.0f-16], T[1.0f10, -1.0f10]),
        (T[1.0f0, 1.0f0, 1.0f-24], T[1.0f11, 0.0f0, 0.0f0], T[1.0f-11, 0.0f0, 0.0f0],
            T[0.0f0, 1.0f0, 1.0f-6]),
        (T[1.0f10, 1.0f10], T[1.0f-16, 1.0f-16], T[1.0f16, 1.0f16], T[1.0f-16, -1.0f-16])
    )
    for (pdiag, s, y, gval) in cases
        P = Diagonal(pdiag)
        ny = norm(y)
        yz = dot(y, (P \ y) ./ ny)
        γ = (dot(s, y) / ny) / yz
        qz = dot(gval ./ norm(gval), P \ gval)
        @test 0 < yz < Inf && 0 < γ < Inf && 0 < qz < Inf
        f, g = weighted(ones(T, length(pdiag)))
        solver = start(f, g, ones(T, length(pdiag)), LBFGS(); g_reltol = 0,
            preconditioner = P)
        st = solver.state
        ms = st.method_state
        copyto!(ms.S[1], s)
        copyto!(ms.Y[1], y)
        ms.ρ[1] = inv(dot(s, y))
        ms.newest = 1
        ms.npairs = 1
        st.g .= gval
        st.ξ .= gval
        @test !GeometricOptimizers._initial_inverse!!(st, solver.method)
        GeometricOptimizers.direction!!(st, solver.method)
        @test st.preconditioner.failures == 1
        @test ms.steepest
        @test st.ξ == -gval
    end
end

@testset "Products of P⁻¹ whose squares leave the range, $T" for T in REAL_ELTYPES
    # the Hessian is `σP`, so one pair gives the direction `-x`. At the first step the slope underflows
    # too, which is no failure of `P`.
    cases = T === Float32 ? ((1.0f-23, 1.0f0), (1.0f25, 1.0f-5)) :
            ((1.0e-165, 1.0), (1.0e165, 1.0e-5))
    for (σ, r) in cases
        f, g = weighted(σ .* T[1, 2])
        x₀ = r .* T[1, 3]
        # the squares underflow to 0 or overflow
        @test !(floatmin(T) ≤ dot(g(x₀), g(x₀)) < Inf)
        solver = start(f, g, x₀, LBFGS(; linesearch = fixed(1 / (4 * σ))); g_reltol = 0,
            preconditioner = Diagonal(T[1, 2]))
        step!!(solver)
        @test solver.state.preconditioner.failures == 0
        @test solver.state.x != x₀ && solver.state.method_state.npairs == 1
        GeometricOptimizers.direction!!(solver.state, solver.method)
        @test isapprox(solver.state.ξ, -solver.state.x; rtol = 64 * eps(T))
        @test solver.state.preconditioner.failures == 0
    end
end

@testset "A zero gradient is no failure of P, $T" for T in REAL_ELTYPES
    f, g = weighted(T[1, 2])
    solver = start(f, g, T[0, 0], LBFGS(); preconditioner = Diagonal(T[1, 2]))
    status = step!!(solver)
    @test status.code === SUCCESS
    @test status.preconditioner_failures == 0
    # in one dimension a pair of a quadratic takes the whole gradient, and `q` can be 0
    solver = after(3, x -> x[1]^2 / 2, copy, T[1], LBFGS(; linesearch = fixed(0.5));
        preconditioner = Diagonal(T[3]))
    @test solver.state.preconditioner.failures == 0
    @test agrees(solver.state.x, [5 / 24])
    # an empty start
    _, status = run_solve(x -> zero(T), copy, T[], LBFGS(); preconditioner = I)
    @test status.code === SUCCESS && status.preconditioner_failures == 0
end

@testset "A failed search along a preconditioned direction, $T" for T in REAL_ELTYPES
    # the wrong gradient lets `-P⁻¹g` fail and `-g` descend, so the step searches twice
    f(x) = x[1]
    g(x) = T[1, -3]
    climb(x) = x[1] + 2 * x[2]^2
    solver = start(climb, g, T[0, 0],
        LBFGS(; linesearch = GeometricSolvers.Backtracking(; maxiter = 2));
        preconditioner = Diagonal(T[100, 1e-3]), g_reltol = 0)
    step!!(solver)
    @test solver.state.linesearch_failures ≥ 1
    @test solver.state.method_state.steepest
    @test solver.state.ξ == T[-1, 3]
    # the first direction is not `-g`, and the state says so
    solver = after(1, f, x -> T[1, 1], T[0, 0], LBFGS(; linesearch = fixed(0.25));
        preconditioner = Diagonal(T[1, 2]))
    @test !solver.state.method_state.steepest
    @test solver.state.ξ == T[-1, -0.5]
end

@testset "A matrix start, $T" for T in REAL_ELTYPES
    d = T[1, 10]
    f(x) = sum(d .* x .^ 2) / 2
    g(x) = d .* x
    method = LBFGS(; linesearch = fixed(0.25))
    X = after(3, f, g, T[1 1; 1 2], method; preconditioner = Diagonal(T[1, 4])).state.x
    x = after(3, x -> f(reshape(x, 2, 2)), x -> vec(g(reshape(x, 2, 2))), T[1, 1, 1, 2],
        method; preconditioner = Diagonal(T[1, 4, 1, 4])).state.x
    @test X isa Matrix{T}
    @test norm(vec(X) - x) ≤ 64 * eps(T) * norm(x)
end

@testset "On a device array, $T" for T in REAL_ELTYPES
    d = T[1, 10, 100]
    prob = OptimizationProblem((x, p) -> sum(p .* x .^ 2) / 2;
        gradient = (g, x, p) -> (g .= p .* x; nothing))
    solver(AT, sign) = init(prob, AT(T[1, 1, 1]), LBFGS(), AT(d); g_reltol = 0,
        preconditioner = Diagonal(AT(sign .* T[1, 4, 50])), gradient_norm = g -> sum(abs, g))
    for sign in T[1, -1]
        host, device = solver(Array, sign), solver(JLArray, sign)
        for _ in 1:3
            step!!(host)
            status = step!!(device)
            @test device.state.x isa JLArray{T, 1}
            @test norm(Array(device.state.x) - host.state.x) ≤ 1e3 * eps(T)
            @test status.preconditioner_failures == (sign > 0 ? 0 : status.iterations)
        end
    end
end

@testset "The starts and the methods that are refused, $T" for T in REAL_ELTYPES
    f, g = weighted(T[1, 2])
    P = Diagonal(T[1, 2])
    for entry in (start, run_solve)
        for method in (BFGS(), DFP(), GradientMethod(), Adam(), Newton())
            @test_throws r"^ArgumentError: `preconditioner` needs the method `LBFGS` or `RiemannianTrustRegion`, not `\w+`$" entry(
                f, g, T[1, 1], method; preconditioner = P)
        end
        Y = StiefelManifold(reshape(T[1, 0], 2, 1))
        for x₀ in (Y, NetworkParameters((a = T[1, 1],)))
            for method in (LBFGS(), RiemannianTrustRegion())
                @test_throws r"^ArgumentError: `preconditioner` needs a plain array start, not a " entry(
                    f, g, x₀, method; preconditioner = P)
            end
            @test_throws r"^ArgumentError: `gradient_norm` needs a plain array start, not a " entry(
                f, g, x₀, GradientMethod(); gradient_norm = norm)
        end
    end
    @test Base.ispublic(GeometricOptimizers, :refresh!)
    @test !Base.isexported(GeometricOptimizers, :refresh!)
end

@testset "A step with a preconditioner is inferred, $T" for T in REAL_ELTYPES
    f(x, p) = (x[1]^2 + 2 * x[2]^2) / 2
    g!(g, x, p) = (g[1] = x[1]; g[2] = 2 * x[2]; nothing)
    prob = OptimizationProblem(f; gradient = g!)
    options = (; preconditioner = Diagonal(T[1, 2]), gradient_norm = norm, g_reltol = 0)
    solver = init(prob, T[1, 1], LBFGS(); options...)
    @test (@inferred step!!(solver)) isa GeometricOptimizers.OptimizationStatus{T}
    solver = init(prob, T[1, 1], LBFGS(; linesearch = fixed(0.01)); options...)
    @test min_allocated(step!!, solver) == 0
    @test solver.state.preconditioner.failures == 0
    # without one the state holds no buffer for it
    @test init(prob, T[1, 1], LBFGS()).state.preconditioner === nothing
    @test min_allocated(collect, T[1, 2]) > 0
end

## The preconditioner of the trust region

const TR = RiemannianTrustRegion

# `xᵀAx/2 + bᵀx` with `p = (A, b)` and the product `cAv`, which is exact for `c = 1`.
function quadratic(c = 1)
    OptimizationProblem((x, p) -> dot(x, p[1] * x) / 2 + dot(p[2], x);
        gradient = (g, x, p) -> (g .= p[1] * x .+ p[2]; nothing),
        hvp = (Hv, x, v, p) -> (Hv .= eltype(x)(c) .* (p[1] * v); nothing))
end
const QUADRATIC = quadratic()
# The solver and the status of `n` steps from `x₀`.
function region_steps(prob, x₀, method, p = nothing; n = 1, kw...)
    solver = init(prob, x₀, method, p; g_reltol = 0, kw...)
    status = step!!(solver)
    for _ in 2:n
        status = step!!(solver)
    end
    solver, status
end
# One step from 0 on the quadratic.
function first_step(T, A, b, radius, P)
    solver, status = region_steps(
        QUADRATIC, zeros(T, length(b)), TR(; radius), (T.(A), T.(b)); preconditioner = P)
    @test status.iterations == 1
    solver.state.x, status
end
function is_close(x, expected::Vector{T}; ulps = 16) where {T}
    x isa Vector{T} && norm(x - expected) ≤ ulps * eps(T) * norm(expected)
end

# A preconditioner that counts its products.
struct Counted{M}
    P::M
    products::Base.RefValue{Int}
end
Counted(P) = Counted(P, Ref(0))
function LinearAlgebra.ldiv!(z::AbstractVector, C::Counted, r::AbstractVector)
    C.products[] += 1
    LinearAlgebra.ldiv!(z, C.P, r)
end

@testset "The ball of the norm of P, $T" for T in REAL_ELTYPES
    # the step `-P⁻¹b/√(bᵀP⁻¹b)` of a linear objective
    x, status = first_step(T, zeros(2, 2), [3, 4], 1, Diagonal(T[1, 4]))
    @test is_close(x, T[-3 / sqrt(13), -1 / sqrt(13)])
    @test status.hvp_calls == 1 && status.preconditioner_failures == 0
    # a good step to the boundary doubles the radius
    linear = (zeros(T, 2, 2), T[3, 4])
    solver, _ = region_steps(
        QUADRATIC, zeros(T, 2), TR(), linear; n = 2, preconditioner = Diagonal(T[1, 4]))
    @test is_close(solver.state.x, T[-9 / sqrt(13), -3 / sqrt(13)])
    # a refused step inside the ball leaves a quarter of its length in the norm of `P`
    solver, status = region_steps(quadratic(0.51), T[1], TR(; radius = 10),
        (ones(T, 1, 1), T[0]); preconditioner = Diagonal(T[4]))
    @test is_close(solver.state.x, T[26 / 51])
    @test status.f_calls == 3 && status.preconditioner_failures == 0
end

@testset "Fewer products on an ill-conditioned quadratic, $T" for T in REAL_ELTYPES
    d = spread(T)
    p = (Diagonal(d), zeros(T, 50))
    options = (; g_reltol = 1e-4)
    _, plain = solve(QUADRATIC, ones(T, 50), TR(; radius = 1e4), p; options...)
    @test plain.code === SUCCESS
    # the Hessian itself
    x, status = solve(QUADRATIC, ones(T, 50), TR(; radius = 1e4), p; options...,
        preconditioner = Diagonal(d))
    @test x isa Vector{T} && status.code === SUCCESS
    @test status.iterations == 1 && status.hvp_calls == 1
    near = spread_preconditioner(d)
    x, status = solve(QUADRATIC, ones(T, 50), TR(; radius = 1e4), p; options...,
        preconditioner = Diagonal(near))
    @test x isa Vector{T} && status.code === SUCCESS
    @test status.iterations == 3
    @test 5 * status.hvp_calls ≤ plain.hvp_calls
    # the radius is a length in the norm of `P`, so its scale changes the path, with products by
    # differences too
    differences = OptimizationProblem(QUADRATIC.f; gradient = QUADRATIC.gradient)
    for prob in (QUADRATIC, differences), σ in (T(3e-8), T(1), T(3e8))

        x, status = solve(prob, ones(T, 50), TR(), p; options...,
            preconditioner = Diagonal(σ .* near))
        @test x isa Vector{T} && status.code === SUCCESS
        @test status.iterations ≤ 40
        @test status.preconditioner_failures == 0
    end
end

@testset "The difference step does not depend on the scale of P, $T" for T in REAL_ELTYPES
    # the gradients of a product are at the distance `√ε(1 + ‖x‖)` from the iterate
    d = T[1, 10]
    points = Vector{T}[]
    prob = OptimizationProblem((x, p) -> sum(d .* x .^ 2) / 2;
        gradient = (g, x, p) -> (push!(points, copy(x)); g .= d .* x; nothing))
    x₀ = T[1, 1]
    for σ in (T(3e-8), T(3e8))
        empty!(points)
        region_steps(prob, x₀, TR(); preconditioner = Diagonal(σ .* T[1, 4]))
        h = sqrt(eps(T)) * (1 + norm(x₀))
        @test points[1] == x₀
        @test isapprox(norm(points[2] - x₀), h; rtol = 4 * sqrt(eps(T)))
    end
end

@testset "The trust region with P = LLᵀ is the one in y = Lᵀx, $T" for T in REAL_ELTYPES
    A = T[3 1 0; 1 5 2; 0 2 9]
    L = T[2 0 0; 1 3 0; -1 1 1.5]
    P = Cholesky(L, 'L', 0)
    # `c` scales the product, and `c = 0.3` has refused trials
    function pair(c)
        gradient(x) = A * x .+ x .^ 3 .- 1
        product(x, v) = T(c) .* (A * v .+ 3 .* x .^ 2 .* v)
        f(x) = dot(x, A * x) / 2 + sum(x .^ 4) / 4 - sum(x)
        in_x = OptimizationProblem((x, p) -> f(x);
            gradient = (g, x, p) -> (g .= gradient(x); nothing),
            hvp = (Hv, x, v, p) -> (Hv .= product(x, v); nothing))
        in_y = OptimizationProblem((y, p) -> f(L' \ y);
            gradient = (g, y, p) -> (g .= L \ gradient(L' \ y); nothing),
            hvp = (Hv, y, v, p) -> (Hv .= L \ product(L' \ y, L' \ v); nothing))
        in_x, in_y
    end
    x₀ = T[3, -2, 2]
    # The inner tolerance reads the norm of the gradient test, which is another number in `y`. With
    # `gradient_norm = ‖L⁻¹g‖` it is the same one.
    for (c, radius, gradient_norm) in ((1, 1, nothing), (1, 0.1, nothing),
        ((c, radius, g -> norm(L \ g)) for c in (1, 0.3) for radius in (0.3, 3, 30))...)
        in_x, in_y = pair(c)
        a = init(in_x, x₀, TR(; radius); g_reltol = 0, preconditioner = P, gradient_norm)
        b = init(in_y, L' * x₀, TR(; radius); g_reltol = 0)
        # From radius 3 and 30 the gradient in `Float32` is at its rounding error after step 6, and
        # rounding then decides whether step 7 is accepted.
        steps = c == 0.3 ? 3 : gradient_norm === nothing ? 7 : 5
        # a radius can be a quarter of the length of a step, with the rounding error of the step
        rtol = gradient_norm === nothing ? 0 : 1024 * eps(T)
        for _ in 1:steps
            s, t = step!!(a), step!!(b)
            x = L' \ b.state.x
            @test a.state.x isa Vector{T}
            @test norm(a.state.x - x) ≤ 256 * eps(T) * norm(x)
            @test isapprox(a.state.method_state.radius, b.state.method_state.radius; rtol)
            @test s.hvp_calls == t.hvp_calls && s.f_calls == t.f_calls
            @test s.preconditioner_failures == 0
        end
        c == 0.3 && radius == 30 && @test a.state.f_calls > a.state.iterations + 1
    end
end

@testset "A trust region with an indefinite P, $T" for T in REAL_ELTYPES
    A, b = [4 0; 0 1], [3, 4]
    # `-I` fails before the first product, and the other one after it. That product stays in the count.
    for (P, products) in ((Diagonal(T[-1, -1]), 2), (Diagonal(T[1, -3]), 3))
        x, status = first_step(T, A, b, 10, P)
        @test is_close(x, T[-3 / 4, -4])
        @test status.preconditioner_failures == 1 && status.hvp_calls == products
    end
    x, status = first_step(T, [2 1; 1 3], [1, 0], 10, Diagonal(T[1, -1]))
    @test is_close(x, T[-3 / 5, 1 / 5])
    @test status.preconditioner_failures == 1 && status.hvp_calls == 3
    # `gᵀP⁻¹g = 0` at the first inner iteration
    x, status = first_step(T, A, [1, 1], 10, Diagonal(T[1, -1]))
    @test is_close(x, T[-1 / 4, -1])
    @test status.preconditioner_failures == 1 && status.hvp_calls == 2
    # a residual of 0 later is the end of the iteration
    x, status = first_step(T, [4;;], [1], 10, Diagonal(T[1]))
    @test is_close(x, T[-1 / 4])
    @test status.preconditioner_failures == 0 && status.hvp_calls == 1
    # each trial of a step starts with `P`, and a new solve counts from 0
    solver, status = region_steps(quadratic(0.51), T[1], TR(; radius = 10),
        (ones(T, 1, 1), T[0]); preconditioner = Diagonal(T[-1]), max_iterations = 1)
    @test is_close(solver.state.x, T[26 / 51])
    @test status.f_calls == 3 && status.preconditioner_failures == 2
    _, status = solve!(solver, T[1])
    @test status.preconditioner_failures == 2
end

# A preconditioner whose `k₀`-th product is not finite.
struct Spoilt{T}
    k₀::Int
    value::T
    products::Base.RefValue{Int}
end
function LinearAlgebra.ldiv!(z::AbstractVector, S::Spoilt, r::AbstractVector)
    S.products[] += 1
    z .= r
    S.products[] == S.k₀ && (z[1] = S.value)
    z
end

@testset "A trust region with a product of P that is not finite, $T" for T in REAL_ELTYPES
    for value in T[Inf, -Inf, NaN], k₀ in (1, 2)

        x, status = first_step(T, [2 1; 1 3], [1, 0], 10, Spoilt(k₀, value, Ref(0)))
        @test is_close(x, T[-3 / 5, 1 / 5])
        @test status.preconditioner_failures == 1 && status.hvp_calls == 1 + k₀
    end
end

@testset "A scale of f whose squares leave the range, $T" for T in REAL_ELTYPES
    A, b, P = [2 1; 1 3], [1, 0], Diagonal(T[1, 4])
    for radius in (10, 0.3)
        reference, _ = first_step(T, A, b, radius, P)
        for s in (T === Float32 ? (1e-23, 1e25) : (1e-165, 1e165))
            x, status = first_step(T, s .* A, s .* b, radius, P)
            @test is_close(x, reference; ulps = 64)
            @test status.preconditioner_failures == 0
        end
    end
end

@testset "The trust region with P = I is the one without, $T" for T in REAL_ELTYPES
    K = T[1 -1 0 0 0; -1 2 -1 0 0; 0 -1 2 -1 0; 0 0 -1 2 -1; 0 0 0 -1 1]
    e₁ = T[1, 0, 0, 0, 0]
    fc = OptimizationProblem((x, p) -> sum(cosh, x) + dot(x, K * x) / 2 + x[1];
        gradient = (g, x, p) -> (g .= sinh.(x) .+ K * x .+ e₁; nothing),
        hvp = (Hv, x, v, p) -> (Hv .= cosh.(x) .* v .+ K * v; nothing))
    x₀ = T[1.5, -2, 0.75, 2.5, -1]
    for P in (I, Diagonal(ones(T, 5)))
        plain, with = init(fc, x₀, TR()), init(fc, x₀, TR(); preconditioner = P)
        for _ in 1:5
            step!!(plain)
            step!!(with)
            @test is_close(with.state.x, plain.state.x; ulps = 64)
        end
        @test plain.state.hvp_calls == with.state.hvp_calls
    end
end

@testset "The refresh and the products of P in a trust region, $T" for T in REAL_ELTYPES
    d = T[1, 5, 20]
    log = Symbol[]
    # half the curvature, so that a trial is refused
    prob = OptimizationProblem((x, p) -> sum(d .* x .^ 2) / 2;
        gradient = (g, x, p) -> (g .= d .* x; nothing),
        hvp = (Hv, x, v, p) -> (push!(log, :product); Hv .= T(0.51) .* d .* v; nothing))
    P = Refreshed(ones(T, 3), (P, x, p, k) -> (push!(log, :refresh); P .= d ./ k))
    solver = init(prob, T[1, -2, 1.5], TR(; radius = 100); g_reltol = 0, preconditioner = P)
    @test isempty(P.points)
    points = [copy(solver.state.x)]
    for k in 1:4
        empty!(log)
        step!!(solver)
        @test log[1] === :refresh && count(==(:refresh), log) == 1
        push!(points, copy(solver.state.x))
    end
    @test P.points == points[1:4] && allunique(points)
    @test solver.state.f_calls > solver.state.iterations + 1
    @test solver.state.preconditioner.failures == 0
    # one product of `P⁻¹` for each inner iteration and one at the start
    counted = Counted(Diagonal(T[1, 4]))
    _, status = first_step(T, [2 1; 1 3], [1, 0], 10, counted)
    @test status.hvp_calls == 2 && counted.products[] == 3
    # none after the boundary
    counted = Counted(Diagonal(T[1, 4]))
    _, status = first_step(T, [2 1; 1 3], [1, 0], 1e-2, counted)
    @test status.hvp_calls == 1 && counted.products[] == 1
end

@testset "A preconditioned trust region on a matrix and a device array, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem((x, p) -> sum(p .* x .^ 2) / 2 + sum(x .^ 4) / 4;
        gradient = (g, x, p) -> (g .= p .* x .+ x .^ 3; nothing),
        hvp = (Hv, x, v, p) -> (Hv .= (p .+ 3 .* x .^ 2) .* v; nothing))
    X, d = T[1 -1; 2 3], T[1, 10]
    matrix, _ = region_steps(prob, X, TR(), d; n = 3, preconditioner = Diagonal(T[1, 4]))
    vector, _ = region_steps(
        prob, vec(X), TR(), repeat(d, 2); n = 3, preconditioner = Diagonal(T[1, 4, 1, 4]))
    @test matrix.state.x isa Matrix{T}
    @test norm(vec(matrix.state.x) - vector.state.x) ≤ 64 * eps(T) * norm(X)
    for sign in T[1, -1]
        solver(AT) = region_steps(prob, AT(T[1, -2, 3]), TR(), AT(T[1, 10, 100]); n = 3,
            preconditioner = Diagonal(AT(sign .* T[1, 4, 50])))
        (host, _), (device, status) = solver(Array), solver(JLArray)
        @test device.state.x isa JLArray{T, 1}
        @test norm(Array(device.state.x) - host.state.x) ≤ 1e3 * eps(T)
        @test (status.preconditioner_failures == 0) == (sign > 0)
    end
end

@testset "A preconditioned step of the trust region is inferred, $T" for T in REAL_ELTYPES
    f(x, p) = (x[1]^2 + 2 * x[2]^2) / 2
    g!(g, x, p) = (g[1] = x[1]; g[2] = 2 * x[2]; nothing)
    exact!(Hv, x, v, p) = (Hv[1] = v[1]; Hv[2] = 2 * v[2]; nothing)
    method = TR(; radius = 1e-2, max_radius = 1e-2)
    for hvp in (exact!, nothing), (sign, fails) in ((1, false), (-1, true))

        prob = OptimizationProblem(f; gradient = g!, hvp)
        solver = @inferred init(prob, T[1, 1], method; g_reltol = 0,
            preconditioner = Diagonal(T[sign, 2 * sign]))
        @test (@inferred step!!(solver)) isa GeometricOptimizers.OptimizationStatus{T}
        @test min_allocated(step!!, solver) == 0
        @test (solver.state.preconditioner.failures > 0) == fails
    end
end

## The norm of the gradient test

@testset "The caller's norm of the gradient, $T" for T in REAL_ELTYPES
    f, g = weighted(T[1, 10])
    x₀ = T[1, 1]
    method = GradientMethod(; linesearch = fixed(0.1))
    _, status = run_solve(f, g, x₀, method; g_reltol = 0.5)
    @test status.code === SUCCESS && status.iterations == 1
    x, status = run_solve(f, g, x₀, method; g_reltol = 0.5, gradient_norm = g -> abs(g[1]))
    @test status.code === SUCCESS && status.iterations == 7
    @test status.gnorm isa T
    @test agrees([status.gnorm], [0.9^7])
    # every method takes it, and the absolute test and the status read it
    for M in (
        BFGS, DFP, LBFGS, GradientMethod, MomentumMethod, Adam, Newton,
        RiemannianTrustRegion)
        x, status = run_solve(f, g, x₀, M(); g_reltol = 0, g_abstol = 20,
            gradient_norm = g -> 3 * maximum(abs, g))
        @test status.gnorm == 3 * maximum(abs, g(x))
        @test status.code === SUCCESS && status.gnorm ≤ 20
        @test status.iterations > 0
    end
    # a number of another type
    _, status = run_solve(f, g, x₀, method; g_reltol = 0.5,
        gradient_norm = g -> big(abs(g[1])))
    @test status.iterations == 7 && status.gnorm isa T
end

# The shift of `GradientRegularization` is `√(H‖g‖₂)`, whatever the norm of the gradient test.
@testset "The caller's norm leaves the step of Newton, $T" for T in REAL_ELTYPES
    f, g = weighted(T[1, 10])
    H = T(0.5)
    method = Newton(; modification = GeometricOptimizers.GradientRegularization(; H))
    solver = after(1, f, g, T[1, 1], method; gradient_norm = g -> 100 * norm(g))
    λ = sqrt(H * norm(T[1, 10]))
    @test solver.state.x isa Vector{T}
    @test isapprox(solver.state.x, [1 - 1 / (1 + λ), 1 - 10 / (10 + λ)]; rtol = 64 * eps(T))
    # `RiemannianTrustRegion` scales its first tCG direction by the Euclidean norm, not `gradient_norm`.
    tr_base = after(1, f, g, T[1, 1], RiemannianTrustRegion())
    tr_scaled = after(1, f, g, T[1, 1], RiemannianTrustRegion();
        gradient_norm = g -> 100 * norm(g))
    @test tr_scaled.state.x isa Vector{T}
    @test isapprox(tr_scaled.state.x, tr_base.state.x; rtol = 8 * eps(T))
end

@testset "A norm that is not finite or negative, $T" for T in REAL_ELTYPES
    f, g = weighted(T[1, 10])
    method = GradientMethod(; linesearch = fixed(0.1))
    for bad in (NaN, Inf)
        x, status = run_solve(f, g, T[1, 1], method; gradient_norm = _ -> bad)
        @test status.code === NONFINITE
        @test x == T[1, 1] && status.iterations == 0
        # at the second iterate, which is not taken
        x, status = run_solve(f, g, T[1, 1], method; g_reltol = 0,
            gradient_norm = g -> g[1] < 0.85 ? bad : 1)
        @test status.code === NONFINITE
        @test status.iterations == 1 && agrees(x[1:1], [0.9])
    end
    for bad in (-1, -Inf)
        @test_throws r"^ArgumentError: `gradient_norm` returned .*, and a norm is not negative$" run_solve(
            f, g, T[1, 1], method; gradient_norm = _ -> bad)
    end
    # a norm that leaves out an entry does not hide that the entry is not finite
    _, status = run_solve(
        f, x -> T[0, NaN], T[1, 1], method; gradient_norm = g -> abs(g[1]))
    @test status.code === NONFINITE
    # a finite number above the range of `T` is not finite in `T`
    x, status = run_solve(f, g, T[1, 1], method; g_reltol = 0,
        gradient_norm = g -> g[1] < 0.85 ? big(10.0)^400 : big(1.0))
    @test status.code === NONFINITE
    @test status.iterations == 1 && agrees(x[1:1], [0.9])
end

## Trial points whose value is not finite

# The first trial step from 3 leaves the domain `x > 0`.
barrier(v) = x -> x[1] > 0 ? 10 * (x[1] - log(x[1])) : oftype(x[1], v)
barrier_gradient(x) = 10 .* (1 .- 1 ./ x)
const SEARCHES = (nothing, GeometricSolvers.Backtracking(; expand = true),
    GeometricSolvers.Bisection())

@testset "A first trial without a finite value, $v, $T" for T in REAL_ELTYPES,
    v in (Inf, NaN, -Inf)

    for M in (BFGS, DFP, LBFGS), linesearch in SEARCHES

        x, status = run_solve(barrier(v), barrier_gradient, T[3], M(; linesearch))
        @test x isa Vector{T}
        @test abs(x[1] - 1) ≤ 1e-3
        bisects = linesearch isa GeometricSolvers.Bisection
        @test status.code === (bisects && T === Float64 ? STALLED : SUCCESS)
    end
    for M in (BFGS, DFP, LBFGS)
        x, status = run_solve(barrier(v), barrier_gradient, T[3], M(;
            linesearch = fixed(1)))
        @test status.code === NONFINITE
        @test x == T[3] && status.f_calls == 2
    end
    # the start
    x, status = run_solve(barrier(v), barrier_gradient, T[-3], LBFGS())
    @test status.code === NONFINITE
    @test x == T[-3] && status.iterations == 0
end

@testset "A later trial without a finite value, $v, $T" for T in REAL_ELTYPES,
    v in (Inf, NaN, -Inf)

    # the search of a method that does not shorten its first trial
    method = GradientMethod(; linesearch = GeometricSolvers.Backtracking())
    x, status = run_solve(barrier(v), barrier_gradient, T[3], method; max_iterations = 1)
    @test status.code === MAXITERS
    @test 0 < x[1] < 3 && status.f == barrier(v)(x)
    # the first trials of 1, 2, 4 and 8 are finite, and the one of 16 is not
    f(x) = x[1] < 4 ? (x[1] - 3)^2 / 20 : T(v)
    g(x) = (x .- 3) ./ 10
    search = GeometricSolvers.StrongWolfe(; c₂ = 0.1)
    for M in (BFGS, DFP, LBFGS)
        x, status = run_solve(f, g, T[0], M(; linesearch = search); max_iterations = 1,
            g_reltol = 0)
        @test status.linesearch_failures == 0
        @test abs(x[1] - 3) ≤ 0.3
    end
end

# The objective of `p`, as in `CALLED`, with each form of the gradient.
const FORMS = (
    "automatic" => OptimizationProblem((x, p) -> p[1](x)::eltype(x)),
    "formula" => CALLED,
    "combined" => OptimizationProblem((x, p) -> p[1](x)::eltype(x);
        value_and_gradient = (g, x, p) -> (copyto!(g, p[2](x)); p[1](x)::eltype(x))))

# The bracket of `Bisection` reaches the domain's end from 10, where the slope of the formula is negative
# and the automatic one is 0.
@testset "Bisection stays in the domain, $form, $T" for T in REAL_ELTYPES,
    (form, prob) in FORMS

    linesearch = GeometricSolvers.Bisection()
    for c in T[1, 37], v in T[Inf, NaN, -Inf],
        M in (BFGS, DFP, LBFGS, GradientMethod, MomentumMethod, Newton)
        f(x) = x[1] > 0 ? c * (x[1] - log(x[1])) : oftype(x[1], v)
        g(x) = c .* (1 .- 1 ./ x)
        x, status = solve(prob, T[10], M(; linesearch), Function[f, g])
        @test x isa Vector{T}
        @test status.code === SUCCESS
        @test abs(x[1] - 1) ≤ 1e-3
    end
end

@testset "The calls of Bisection out of the domain, $form, $T" for T in REAL_ELTYPES,
    (form, prob) in FORMS

    linesearch = GeometricSolvers.Bisection()
    values, gradients = T[], T[]
    f(x) = (eltype(x) === T && push!(values, x[1]);
        x[1] > 0 ? x[1] - log(x[1]) : oftype(x[1], Inf))
    g(x) = (push!(gradients, x[1]); 1 .- 1 ./ x)
    _, status = solve(prob, T[10], LBFGS(; linesearch), Function[f, g])
    @test (status.f_calls, status.g_calls) == (form == "combined" ? (8, 8) : (8, 6))
    @test length(values) == status.f_calls && allunique(values)
    form == "automatic" ||
        @test length(gradients) == status.g_calls && allunique(gradients)
end

@testset "A gradient that raises an error out of the domain, $T" for T in REAL_ELTYPES
    x, status = run_solve(
        x -> x[1] > 0 ? x[1] * log(x[1]) : T(Inf), x -> log.(x) .+ 1, T[10],
        LBFGS(; linesearch = GeometricSolvers.Bisection()))
    @test status.code === SUCCESS
    @test x isa Vector{T} && abs(x[1] - exp(-1)) ≤ 1e-3
end

@testset "No point is evaluated twice, $T" for T in REAL_ELTYPES
    for linesearch in SEARCHES, combined in (false, true), M in (BFGS, DFP, LBFGS)
        values, gradients = Vector{T}[], Vector{T}[]
        f(x, p) = (push!(values, copy(x)); barrier(Inf)(x))
        g!(g, x, p) = (push!(gradients, copy(x)); g .= barrier_gradient(x); nothing)
        both!(g, x, p) = (g!(g, x, p); f(x, p))
        prob = combined ? OptimizationProblem(f; value_and_gradient = both!) :
               OptimizationProblem(f; gradient = g!)
        solver = init(prob, T[3], M(; linesearch))
        status = step!!(solver)
        # the trials 1 and 1/10, at least
        @test length(values) ≥ 3
        @test allunique(gradients)
        # `Backtracking` takes values alone, so the combined function repeats the one of the accepted step
        again = combined && linesearch isa GeometricSolvers.Backtracking
        @test length(values) - length(unique(values)) == again
        @test (status.f_calls, status.g_calls) == (length(values), length(gradients))
        @test status.linesearch_failures == 0
    end
end

@testset "The steps before the search, $T" for T in REAL_ELTYPES
    # the value is finite for a step below `limit`, and the trials are the powers of 1/10 before it
    function trials(limit)
        seen = T[]
        f(x) = (push!(seen, -x[1]); -x[1] < limit ? x[1] : T(Inf))
        linesearch = GeometricSolvers.Backtracking()
        solver = start(f, _ -> T[1], T[0], LBFGS(; linesearch); g_reltol = 0)
        step!!(solver)
        seen[2:end], solver.state.x[1]
    end
    seen, x = trials(2)
    @test seen == T[1] && x == -1
    seen, x = trials(0.05)
    @test agrees(seen, [1, 0.1, 0.01]) && agrees([x], [-0.01])
    # the tenth shorter step is the last one before the search
    seen, _ = trials(3e-10)
    @test agrees(seen, exp10.(0:-1:-10))
    seen, _ = trials(3e-12)
    @test agrees(seen[1:11], exp10.(0:-1:-10))
    @test !isapprox(seen[12], 1e-11; rtol = 1e-3)
    # the ceiling is 5 times the shortened step, and a step that is not shortened has none
    downhill(limit) = start(x -> -x[1] < limit ? x[1] : T(Inf), _ -> T[1], T[0],
        LBFGS(; linesearch = GeometricSolvers.Backtracking(; expand = true)); g_reltol = 0)
    solver = downhill(0.9)
    step!!(solver)
    @test agrees(solver.state.x, [-0.5])
    solver = downhill(1e6)
    step!!(solver)
    @test agrees(solver.state.x, [-1000])
    # the ceiling of the search bounds the first trial
    seen = T[]
    f(x) = (push!(seen, -x[1]); x[1])
    linesearch = GeometricSolvers.StrongWolfe(; αmax = 0.25)
    step!!(start(f, _ -> T[1], T[0], LBFGS(; linesearch); g_reltol = 0))
    @test seen == T[0, 0.25]
end

@testset "A slope that the search refuses costs no evaluation, $T" for T in REAL_ELTYPES
    f, g = weighted(T[1, 2])
    status = step!!(start(f, g, T[0, 0], LBFGS()))
    @test (status.f_calls, status.g_calls) == (1, 1)
    # the slope `-‖g‖²` overflows
    big_slope = sqrt(floatmax(T)) * 2
    status = step!!(start(x -> x[1], _ -> T[big_slope], T[0], BFGS()))
    @test (status.f_calls, status.g_calls) == (1, 1)
end

@testset "The first trial on a manifold, $T" for T in REAL_ELTYPES
    Y₀ = StiefelManifold(reshape(T[1, 2, 2] ./ 3, 3, 1))
    # the norm of the gradient is above 2π, so the geometry bounds the step below 1
    seen = Matrix{T}[]
    recorded(Y) = (push!(seen, copy(Y.A)); -Y.A[1] * 20)
    for representation in (GeometricOptimizers.Lift(), Ambient())
        empty!(seen)
        step!!(start(recorded, Y -> T[-20, 0, 0], Y₀, LBFGS(; representation)))
        bounded = after(1, Y -> -Y.A[1] * 20, Y -> T[-20, 0, 0], Y₀,
            LBFGS(; representation, linesearch = fixed(1))).state.x
        @test norm(seen[2] - bounded.A) ≤ 64 * eps(T)
        @test allunique(seen)
    end
    # `f` is finite near the start only
    f(Y) = norm(Y.A - Y₀.A) < 0.3 ? -Y.A[1] * 20 : T(Inf)
    for representation in (GeometricOptimizers.Lift(), Ambient()),
        linesearch in (nothing, GeometricSolvers.Bisection())

        solver = start(f, Y -> T[-20, 0, 0], Y₀, LBFGS(; representation, linesearch))
        status = step!!(solver)
        @test status.iterations == 1
        @test status.f < f(Y₀) && solver.state.x isa StiefelManifold{T}
    end
end
