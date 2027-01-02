# `BFGS`, `DFP` and `LBFGS` on the solve core. The references are the textbook update in `BigFloat`, the
# old core, closed forms and iterates that a hand calculation gives.

using GeometricOptimizers
using GeometricOptimizers: Ambient, GeometricSolvers, Lift, LINESEARCH_FAILED, MAXITERS,
                           STALLED, SUCCESS, change_precision, evaluate!!,
                           increase_iteration_number!, initialize_state!, section,
                           solver_step!, step!!, update!
using LinearAlgebra: I, dot, norm
using NeuralNetworkParameters: NetworkParameters
using Random: Xoshiro
using SimpleSolvers: SimpleSolvers
using Test

include("../helpers/standard_problems.jl")
include("../helpers/allocations.jl")

# One problem type for every objective of this file: `p` holds the objective and its gradient on the
# flat storage of the iterate, so that each solve compiles once per method and element type.
_called_f(x, p) = p[1](flat_storage(x))::eltype(flat_storage(x))
_called_g!(g, x, p) = (store_gradient!(g, p[2](flat_storage(x))); nothing)
store_gradient!(g::AbstractArray, v) = copyto!(g, v)
function store_gradient!(g, v)
    Y, W, u = tree_blocks(v)
    g.Y .= Y
    g.W .= W
    g.v .= u
end
const CALLED = OptimizationProblem(_called_f; gradient = _called_g!)
start(f, g, x₀, method; kw...) = init(CALLED, x₀, method, Function[f, g]; kw...)
run_solve(f, g, x₀, method; kw...) = solve(CALLED, x₀, method, Function[f, g]; kw...)
# `p (x₁² + 3x₂²)/2` and its gradient, as parameters of `CALLED`.
function weighted(p)
    Function[x -> p * (x[1] ^ 2 + 3 * x[2] ^ 2) / 2, x -> [p * x[1], 3 * p * x[2]]]
end

fixed(α) = GeometricSolvers.Static(α)
const ALL = (BFGS, DFP, LBFGS)

# The iterate after `n` steps of the fixed step `α`.
function iterate_after(f, g, x₀, method, n; kw...)
    solver = start(f, g, x₀, method; g_reltol = 0, kw...)
    for _ in 1:n
        step!!(solver)
    end
    solver.state.x
end

# A tabulated value of seven digits, in the precision `T`.
function agrees(x, y)
    eltype(x) !== BigFloat &&
        isapprox(x, eltype(x).(y); rtol = max(1e-6, 64 * eps(eltype(x))))
end

# Whether a method state holds no curvature, and whether two of them hold the same.
memory_empty(ms) = hasfield(typeof(ms), :Q) ? ms.Q == I : ms.npairs == 0
function same_memory(a, b)
    hasfield(typeof(a), :Q) || return same_pairs(a, b)
    a.Q == b.Q && a.scale_due == b.scale_due
end
tangent_values(v::NamedTuple) = map(tangent_values, values(v))
tangent_values(v::AbstractArray) = v
tangent_values(v::GeometricOptimizers.LiftVector) = v.v
function same_pairs(a, b)
    (a.npairs, a.newest, a.γ) == (b.npairs, b.newest, b.γ) || return false
    held = [mod1(a.newest - i, length(a.S)) for i in 0:(a.npairs - 1)]
    all(held) do j
        a.ρ[j] == b.ρ[j] && tangent_values(a.S[j]) == tangent_values(b.S[j]) &&
            tangent_values(a.Y[j]) == tangent_values(b.Y[j])
    end
end

## The update

# The inverse Hessian that the pairs give from `H₀ = θI`, by the product form of BFGS or by DFP.
function textbook(::Type{<:Union{BFGS, LBFGS}}, θ, n, pairs)
    Q = Matrix{BigFloat}(θ * I, n, n)
    for (s, y) in pairs
        ρ = 1 / dot(s, y)
        V = I - ρ * y * s'
        Q = V' * Q * V + ρ * s * s'
    end
    Q
end
function textbook(::Type{<:DFP}, θ, n, pairs)
    Q = Matrix{BigFloat}(θ * I, n, n)
    for (s, y) in pairs
        Q = Q - Q * y * y' * Q / dot(y, Q * y) + s * s' / dot(s, y)
    end
    Q
end

@testset "The directions against the textbook update, $T" for T in REAL_ELTYPES
    big_gradient = rosenbrock10_gradient(BigFloat)
    x₀ = standard_problem("rosenbrock10").x₀(T)
    for (method, memory, scaled) in (
        (BFGS(), 20, false), (DFP(), 20, false), (LBFGS(), 10, true),
        (LBFGS(; memory = 2), 2, true), (LBFGS(; memory = 20, initial = :bfgs), 20, false))
        solver = start(rosenbrock10(T), rosenbrock10_gradient(T), x₀, method; g_reltol = 0)
        points, directions = [copy(x₀)], Vector{T}[]
        for _ in 1:10
            step!!(solver)
            push!(directions, copy(solver.state.ξ))
            push!(points, copy(solver.state.x))
        end
        @test solver.state.linesearch_failures == 0
        @test eltype(solver.state.x) === T
        xs = [BigFloat.(x) for x in points]
        gs = big_gradient.(xs)
        pairs = [(xs[k + 1] - xs[k], gs[k + 1] - gs[k]) for k in 1:10]
        for k in 1:10
            held = pairs[max(1, k - memory):(k - 1)]
            θ = scaled && k > 1 ? dot(held[end]...) / dot(held[end][2], held[end][2]) : 1
            d = -textbook(typeof(method), θ, 10, held) * gs[k]
            ξ = BigFloat.(directions[k])
            @test norm(d / norm(d) - ξ / norm(ξ)) ≤ 1e3 * eps(T)
        end
    end
end

# The iterates of `steps` steps of the old core with the fixed step `α`. `frame` is the complement that
# the lift of the new solve starts with.
set_frame!(_, ::Nothing) = nothing
set_frame!(state, frame) = copyto!(section(state).λ, frame)
function old_iterate(f, g, x₀, algorithm, α, steps; frame = nothing)
    T = eltype(x₀)
    x = x₀ isa Manifold ? typeof(x₀)(copy(x₀.A)) : copy(x₀)
    F = y -> f(flat_storage(y))
    opt = Optimizer(x, F; ∇F! = (h, v) -> copyto!(h, g(v)), algorithm,
        linesearch = SimpleSolvers.Static(T(α)))
    state = OptimizerState(algorithm, x)
    set_frame!(state, frame)
    initialize_state!(state, opt, x, F(x))
    for _ in 1:steps
        increase_iteration_number!(state)
        solver_step!(x, state, opt)
        update!(state, opt, x, F(x))
    end
    x
end

fc(x) = sum(cosh, x) + sum(abs2, diff(x)) / 2 + x[1]
function fc_gradient(x)
    g = sinh.(x)
    g[1] += 1
    for i in 1:(length(x) - 1)
        g[i] -= x[i + 1] - x[i]
        g[i + 1] += x[i + 1] - x[i]
    end
    g
end

@testset "Ten steps on a vector against the old core, $T" for T in REAL_ELTYPES
    x₀ = T[1.5, -2, 0.75, 2.5, -1]
    for M in ALL
        old = old_iterate(fc, fc_gradient, x₀, M(), 0.25, 10)
        new = iterate_after(fc, fc_gradient, x₀, M(; linesearch = fixed(0.25)), 10)
        @test new isa Vector{T}
        @test norm(new - old) ≤ 64 * eps(T) * norm(old)
    end
end

@testset "The memory of LBFGS, $T" for T in REAL_ELTYPES
    d = T[1, 3, 7, 12]
    f(x) = sum(d .* x .^ 2) / 2 + sum(x .^ 4) / 4
    g(x) = d .* x .+ x .^ 3
    for (memory, x₁) in ((1, 0.5605448), (2, 0.5598532), (20, 0.5584499))
        x = iterate_after(f, g, ones(T, 4), LBFGS(; memory, linesearch = fixed(0.25)), 5)
        @test agrees(x[1:1], [x₁])
    end
end

## Manifolds

const RAYLEIGH = (rayleigh_stiefel, rayleigh_grassmann)
const RAYLEIGH_GRADIENT = (rayleigh_stiefel_gradient, rayleigh_grassmann_gradient)

# The bound holds for these fixtures and is no property of the methods: the round-off of ten steps from
# `Q = I` depends on the scale of `f`. With the quotient as it is, whose matrix has the eigenvalues 1 to
# 20, `BFGS` and `DFP` can exceed it; with the quotient over 20 all three methods meet it.
@testset "Ten steps on a manifold, f / $c, $T" for T in REAL_ELTYPES,
    (c, methods) in ((20, ALL), (1, (LBFGS,)))

    bound = 256 * eps(T)
    for (i, name) in enumerate(("rayleigh_stiefel", "rayleigh_grassmann"))
        x₀ = standard_problem(name).x₀(T)
        quotient, quotient_gradient = RAYLEIGH[i](T), RAYLEIGH_GRADIENT[i](T)
        f(v) = quotient(v) / c
        g(v) = quotient_gradient(v) ./ c
        for M in methods
            method = M(; linesearch = fixed(0.25))
            solver = start(f, g, x₀, method; g_reltol = 0, rng = Xoshiro(1))
            old = old_iterate(f, g, x₀, M(), 0.25, 10; frame = copy(solver.state.pt.λ))
            for _ in 1:10
                step!!(solver)
            end
            new = solver.state.x
            @test new isa typeof(x₀)
            @test norm(new.A - old.A) ≤ bound
            # another section of the same start
            other = iterate_after(f, g, x₀, method, 10; rng = Xoshiro(2))
            @test norm(new.A - other.A) ≤ bound
            M === LBFGS || continue
            ambient = iterate_after(
                f, g, x₀, M(; linesearch = fixed(0.25), representation = Ambient()), 10)
            @test norm(new.A - ambient.A) ≤ bound
        end
    end
end

@testset "A change of the point empties the memory, $T" for T in REAL_ELTYPES
    f, g = procrustes_stiefel(T), procrustes_stiefel_gradient(T)
    x₀ = standard_problem("procrustes_stiefel").x₀(T)
    x₁ = stiefel_point(normal_entries(T, 9, 60))
    lift, ambient = Lift(), Ambient()
    for (M, representation) in ((BFGS, lift), (DFP, lift), (LBFGS, lift), (LBFGS, ambient))
        method = M(; linesearch = fixed(0.25), representation)
        solver = start(f, g, x₀, method; g_reltol = 0)
        foreach(_ -> step!!(solver), 1:3)
        copyto!(solver.state.x.A, x₁.A)
        evaluate!!(solver; refresh = true)
        step!!(solver)
        @test norm(solver.state.x.A - iterate_after(f, g, x₁, method, 1).A) ≤ 16 * eps(T)
    end
end

@testset "A change of one manifold leaf empties the whole memory, $T" for T in REAL_ELTYPES
    f, g = tree(T), tree_gradient(T)
    tree_solver(x, method) = start(f, g, x, method; g_reltol = 0, rng = Xoshiro(3))
    x₀ = standard_problem("tree").x₀(T)
    lift, ambient = Lift(), Ambient()
    for (M, representation) in ((BFGS, lift), (DFP, lift), (LBFGS, lift), (LBFGS, ambient))
        method = M(; linesearch = fixed(0.01), representation)
        solver = tree_solver(x₀, method)
        foreach(_ -> step!!(solver), 1:3)
        # an array leaf has no frame, so its change keeps the memory
        solver.state.x.v .+= 1
        kept = deepcopy(solver.state.method_state)
        evaluate!!(solver; refresh = true)
        @test !memory_empty(solver.state.method_state)
        @test same_memory(kept, solver.state.method_state)
        copyto!(solver.state.x.Y.A, stiefel_point(normal_entries(T, 9, 60)).A)
        evaluate!!(solver; refresh = true)
        @test memory_empty(solver.state.method_state)
        fresh = tree_solver(deepcopy(solver.state.x), method)
        step!!(solver)
        step!!(fresh)
        for k in (:Y, :W, :v)
            a, b = getproperty(solver.state.x, k), getproperty(fresh.state.x, k)
            @test norm(parent(a) - parent(b)) ≤ 64 * eps(T) * max(1, norm(parent(b)))
        end
    end
end

@testset "A tree of arrays takes the path of its flat vector, $T" for T in REAL_ELTYPES
    f_tree(x, p) = fc(vcat(vec(x.a), x.b.c))
    function g_tree!(h, x, p)
        g = fc_gradient(vcat(vec(x.a), x.b.c))
        copyto!(h.a, view(g, 1:4))
        copyto!(h.b.c, view(g, 5:5))
        nothing
    end
    x₀ = T[1.5, -2, 0.75, 2.5, -1]
    for M in ALL
        method = M(; linesearch = fixed(0.25))
        solver = init(OptimizationProblem(f_tree; gradient = g_tree!),
            NetworkParameters((a = reshape(x₀[1:4], 2, 2), b = (c = x₀[5:5],))), method;
            g_reltol = 0)
        foreach(_ -> step!!(solver), 1:10)
        flat = iterate_after(fc, fc_gradient, x₀, method, 10)
        @test norm(vcat(vec(solver.state.x.a), solver.state.x.b.c) - flat) ≤
              64 * eps(T) * norm(flat)
    end
end

## Transports that change the inner product

circle_point(::Type{T}, θ) where {T} = StiefelManifold(reshape(T[cos(θ), sin(θ)], 2, 1))
circle_f(v) = -v[1]^2 / 2
circle_g(v) = [-v[1], zero(v[1])]
angle_of(Y) = atan(Y.A[2], Y.A[1])
function projecting(α; kw...)
    LBFGS(; linesearch = fixed(α),
        representation = Ambient(; transport = ProjectionTransport()), kw...)
end

@testset "The cautious guard, $T" for T in REAL_ELTYPES
    for (θ₀, θ₂) in ((0.8320419696442912, 0.584407), (0.8315609600901278, -1.81800))
        Y = iterate_after(circle_f, circle_g, circle_point(T, θ₀), projecting(0.25), 2)
        # the angles with and without the pair of the first step differ by 2.4, far above the bound
        @test isapprox(angle_of(Y), T(θ₂); atol = T === Float32 ? 1e-2 : 1e-5)
    end
end

@testset "The cautious guard reads the gradient at the start of the step, $T" for T in REAL_ELTYPES
    # the pair has `⟨s, y⟩/‖s‖²` near 2e-4, between `1e-4 ‖grad f‖` at the start and at the end
    c = T(3.056e-4)
    f(v) = v[2] + c * v[2]^2 / 2 + 20 * v[2] * v[3]
    g(v) = [zero(T), 1 + c * v[2] + 20 * v[3], 20 * v[2]]
    solver = start(
        f, g, StiefelManifold(reshape(T[1, 0, 0], 3, 1)), projecting(0.25); g_reltol = 0)
    step!!(solver)
    @test solver.state.method_state.npairs == 1
end

sphere_f(v) = -(v[1]^2 + v[2]^2 / 2) / 2
sphere_g(v) = [-v[1], -v[2] / 2, zero(v[1])]
sphere_start(::Type{T}) where {T} = StiefelManifold(reshape(T[1, 2, 2] ./ 3, 3, 1))

@testset "Isometric paths run neither rule, $T" for T in REAL_ELTYPES
    # `⟨s, y⟩/‖s‖² = 1` and `1e-4 ‖grad f‖ = 2`, so the cautious test would refuse the pair
    f(x) = sum(abs2, x) / 2
    for representation in (Lift(), Ambient())
        solver = start(
            f, copy, T[2e4, 0], LBFGS(; linesearch = fixed(0.25), representation);
            g_reltol = 0)
        step!!(solver)
        @test solver.state.method_state.npairs == 1
    end
    # the same for the iterates, against the old core
    steep(x) = T(1e5) * x[1] + (x[1]^2 + 3 * x[2]^2) / 2
    steep_g(x) = [T(1e5) + x[1], 3 * x[2]]
    x = iterate_after(steep, steep_g, T[1, 1], LBFGS(; linesearch = fixed(0.25)), 3)
    old = old_iterate(steep, steep_g, T[1, 1], LBFGS(), 0.25, 3)
    @test x isa Vector{T}
    @test isapprox(x[2], old[2]; rtol = 64 * eps(T))
    @test isapprox(x[2], T(-1.109375); atol = 1e-5)
    # a stored pair keeps its `ρ`, whatever its curvature at the new point
    Y₀ = sphere_start(T)
    for transport in (RotationTransport(), ProjectionTransport())
        solver = start(sphere_f, sphere_g, Y₀,
            LBFGS(; linesearch = fixed(1.0), representation = Ambient(; transport));
            g_reltol = 0)
        foreach(_ -> step!!(solver), 1:2)
        ms = solver.state.method_state
        @test ms.npairs == 2
        oldest = mod1(ms.newest - 1, length(ms.S))
        ρ = ms.ρ[oldest]
        ms.S[oldest] .= .-ms.Y[oldest]
        step!!(solver)
        @test ms.ρ[oldest] == (transport isa RotationTransport ? ρ : 0)
    end
end

@testset "ρ after a transport that changes the inner product, $T" for T in REAL_ELTYPES
    Y = iterate_after(sphere_f, sphere_g, sphere_start(T), projecting(1.0), 3)
    @test isapprox(Y.A[1], T(-0.648274); rtol = max(1e-5, 64 * eps(T)))
end

@testset "LBFGS with each retraction and transport, $T" for T in REAL_ELTYPES
    p = standard_problem("procrustes_stiefel")
    for representation in (
        Ambient(; transport = RotationTransport()),
        Ambient(; transport = ProjectionTransport()),
        Ambient(; transport = DifferentiatedCayleyTransport()),
        Ambient(; retraction = Geodesic(), transport = RotationTransport()),
        Ambient(; retraction = Geodesic(), transport = ProjectionTransport()))
        x, status = run_solve(p.f(T), p.g(T), p.x₀(T), LBFGS(; representation))
        @test status.code === SUCCESS
        @test p.f(T)(flat_storage(x)) ≈ p.fmin(T)
    end
    # `Ambient(; retraction = Geodesic())` agrees with `Lift(; retraction = Geodesic())` in exact
    # arithmetic, and differs from `Cayley()` and `ProjectionTransport()`.
    f, g, x₀ = p.f(T), p.g(T), p.x₀(T)
    lift_geo = iterate_after(f, g, x₀,
        LBFGS(; linesearch = fixed(0.25),
            representation = Lift(; retraction = Geodesic())),
        10; rng = Xoshiro(1))
    amb_geo = iterate_after(f, g, x₀,
        LBFGS(; linesearch = fixed(0.25),
            representation = Ambient(; retraction = Geodesic())), 10)
    amb_cay = iterate_after(f, g, x₀,
        LBFGS(; linesearch = fixed(0.25), representation = Ambient()), 10)
    amb_proj = iterate_after(f, g, x₀,
        LBFGS(; linesearch = fixed(0.25),
            representation = Ambient(;
                retraction = Geodesic(), transport = ProjectionTransport())), 10)
    @test norm(amb_geo.A - lift_geo.A) ≤ 64 * eps(T) * norm(lift_geo.A)
    @test norm(amb_cay.A - lift_geo.A) > T(1e-2)
    @test norm(amb_proj.A - lift_geo.A) > T(1e-2)
end

## The curvature tests and the direction

@testset "A pair without positive curvature is not used, $T" for T in REAL_ELTYPES
    f(x) = (x[1]^2 + 2 * x[1] * x[2] - x[2]^2) / 2
    g(x) = [x[1] + x[2], x[1] - x[2]]
    @test agrees(iterate_after(f, g, T[-2, 1], BFGS(; linesearch = fixed(0.25)), 2),
        [-1.75, 2.625])
    saddle(x) = (x[1]^2 - x[2]^2) / 2
    saddle_g(x) = [x[1], -x[2]]
    for M in ALL
        @test agrees(
            iterate_after(saddle, saddle_g, T[1, 1], M(; linesearch = fixed(0.5)), 2),
            [0.25, 2.25])
    end
    T === Float64 || continue
    for M in (BFGS, LBFGS)
        x = iterate_after(
            saddle, saddle_g, [1, sqrt(1 - 1e-9)], M(; linesearch = fixed(0.5)), 2)
        @test x isa Vector{Float64}
        @test isapprox(x, [0.25, 2.249999998875]; rtol = 1e-11)
    end
end

@testset "A rejected pair leaves the memory, $T" for T in REAL_ELTYPES
    f(x) = (x[1]^2 - x[2]^2) / 2
    g(x) = [x[1], -x[2]]
    linesearch = fixed(0.5)
    for method in (BFGS(; linesearch), DFP(; linesearch), LBFGS(; memory = 1, linesearch))
        solver = start(f, g, T[2, 0.5], method; g_reltol = 0)
        step!!(solver)
        ms = solver.state.method_state
        @test !memory_empty(ms)
        before = deepcopy(ms)
        # from here the step is nearly along `x₂`, where the curvature is negative
        x = T[0, 1]
        solver.state.x .= x
        evaluate!!(solver)
        step!!(solver)
        s = solver.state.x - x
        @test dot(s, g(solver.state.x) - g(x)) < 0
        @test same_memory(before, ms)
    end
end

@testset "A direction that does not descend, $T" for T in REAL_ELTYPES
    f(x) = sum(abs2, x) / 2
    for M in (BFGS, DFP)
        solver = start(f, copy, T[1, 2], M(; linesearch = fixed(0.5)); g_reltol = 0)
        step!!(solver)
        solver.state.method_state.Q .*= -1
        step!!(solver)
        @test agrees(solver.state.x, [0.25, 0.5])
        # `Q = I`, and the pair of this step has `y = s`
        @test norm(solver.state.method_state.Q - I) ≤ 64 * eps(T)
    end
    # the slope `NaN`
    for M in ALL
        solver = start(f, copy, T[1, 2], M(; linesearch = fixed(0.5)); g_reltol = 0)
        step!!(solver)
        ms = solver.state.method_state
        M === LBFGS ? (ms.γ = T(NaN)) : fill!(ms.Q, T(NaN))
        step!!(solver)
        @test agrees(solver.state.x, [0.25, 0.5])
    end
end

@testset "LBFGS keeps its pairs where the direction does not descend, $T" for T in REAL_ELTYPES
    f, g = weighted(one(T))
    solver = start(f, g, T[1, 2], LBFGS(; linesearch = fixed(0.25)); g_reltol = 0)
    points = [copy(solver.state.x)]
    for k in 1:3
        # a negative scale of the initial matrix, large enough to outweigh the pair
        k == 2 && (solver.state.method_state.γ *= -100)
        step!!(solver)
        push!(points, copy(solver.state.x))
        @test solver.state.method_state.steepest == (k < 3)
        @test solver.state.method_state.npairs == k
    end
    @test points[3] ≈ points[2] - g(points[2]) / 4
    # the third step uses the pairs of the first two
    xs = [BigFloat.(x) for x in points]
    pairs = [(d, [1, 3] .* d) for d in (xs[2] - xs[1], xs[3] - xs[2])]
    θ = dot(pairs[2]...) / dot(pairs[2][2], pairs[2][2])
    x₄ = xs[3] - textbook(LBFGS, θ, 2, pairs) * ([1, 3] .* xs[3]) / 4
    @test norm(points[4] - x₄) ≤ 64 * eps(T)
end

@testset "A matrix whose direction round-off can decide, $T" for T in REAL_ELTYPES
    f, g = weighted(one(T))
    for M in (BFGS, DFP)
        method = M(; linesearch = fixed(0.5))
        # `yᵀQy / (‖Q‖ ‖y‖²)` is a quarter of `eps(T)`, or four times it
        below = start(f, g, T[0, 2], method; g_reltol = 0)
        copyto!(below.state.method_state.Q, T[1 0; 0 eps(T) / 4])
        step!!(below)
        @test agrees(below.state.x, [0, -1])
        @test norm(below.state.method_state.Q - I / 3) ≤ 8 * eps(T)
        @test !below.state.method_state.scale_due
        above = start(f, g, T[0, 2], method; g_reltol = 0)
        copyto!(above.state.method_state.Q, T[1 0; 0 4 * eps(T)])
        step!!(above)
        @test norm(above.state.x - T[0, 2]) ≤ 16 * eps(T)
        @test above.state.method_state.Q[1, 1] == 1
        @test !above.state.method_state.scale_due
        # the bound does not depend on the scale of the objective
        for σ in T[3e-8, 1, 3e8], (δ, due) in ((eps(T) / 4, true), (4 * eps(T), false))

            solver = start(weighted(σ)..., T[0, 2], method; g_reltol = 0)
            copyto!(solver.state.method_state.Q, T[1 0; 0 δ] ./ σ)
            evaluate!!(solver)
            GeometricOptimizers.direction!!(solver.state, solver.method)
            @test solver.state.method_state.scale_due == due
        end
        # a `NaN`, also with a zero gradient
        for p in T[1, 0]
            solver = start(weighted(p)..., T[1, 2], method; g_reltol = 0)
            ms = solver.state.method_state
            fill!(ms.Q, T(NaN))
            evaluate!!(solver)
            GeometricOptimizers.direction!!(solver.state, solver.method)
            @test ms.Q == I
            @test ms.scale_due && ms.steepest
        end
        # a zero matrix with a nonzero gradient resets
        solver = start(f, g, T[1, 2], method; g_reltol = 0)
        fill!(solver.state.method_state.Q, zero(T))
        evaluate!!(solver)
        GeometricOptimizers.direction!!(solver.state, solver.method)
        @test solver.state.method_state.Q == I
        @test solver.state.method_state.scale_due && solver.state.method_state.steepest
        # extreme gradient norms where `‖y‖²` underflows to `0` or overflows to `Inf`
        σ_small = T === Float32 ? 1.0f-23 : 1.0e-165
        solver = start(weighted(σ_small)..., T[1, 0], method; g_reltol = 0)
        solver.state.method_state.Q .*= -1
        evaluate!!(solver)
        GeometricOptimizers.direction!!(solver.state, solver.method)
        @test solver.state.method_state.Q == I
        @test solver.state.method_state.scale_due && solver.state.method_state.steepest
        σ_large = T === Float32 ? 1.0f25 : 1.0e165
        solver = start(weighted(σ_large)..., T[1e-5, 0], method; g_reltol = 0)
        solver.state.method_state.Q ./= σ_large
        evaluate!!(solver)
        GeometricOptimizers.direction!!(solver.state, solver.method)
        @test !solver.state.method_state.scale_due
        for x₀ in (T[], T[3])
            solver = start(x -> sum(abs2, x) / 2, copy, x₀, method; g_reltol = 0)
            step!!(solver)
            @test eltype(solver.state.x) === T
            @test !solver.state.method_state.scale_due
        end
    end
end

@testset "A zero gradient keeps the memory, $T" for T in REAL_ELTYPES
    on, off = weighted(one(T)), weighted(zero(T))
    for M in ALL, linesearch in (fixed(0.25), nothing)
        # `p = 1, 1, 0, 1` against `p = 1, 1, 1`
        solver = start(on..., T[1, 2], M(; linesearch); g_reltol = 0)
        other = start(on..., T[1, 2], M(; linesearch); g_reltol = 0)
        for s in (solver, solver, other, other, other)
            step!!(s, on)
        end
        x, ms = copy(solver.state.x), deepcopy(solver.state.method_state)
        @test step!!(solver, off).code === SUCCESS
        @test solver.state.x == x
        @test same_memory(solver.state.method_state, ms)
        M === LBFGS && @test solver.state.method_state.npairs == 2
        step!!(solver, on)
        @test eltype(solver.state.x) === T
        @test solver.state.x == other.state.x
        # the scale that is due stays due
        M === LBFGS && continue
        solver = start(on..., T[1, 2], M(; linesearch); g_reltol = 0)
        foreach(_ -> step!!(solver, on), 1:2)
        ms = solver.state.method_state
        ms.scale_due = true
        x, Q = copy(solver.state.x), copy(ms.Q)
        @test step!!(solver, off).code === SUCCESS
        @test solver.state.x == x
        @test ms.Q == Q && ms.scale_due
    end
end

@testset "The next pair scales the new Q, $T" for T in REAL_ELTYPES
    f(x) = (x[1]^2 + 3 * x[2]^2) / 2
    g(x) = [x[1], 3 * x[2]]
    for (M, x³) in ((BFGS, [0.2337368, 0.2560409]), (DFP, [0.2344122, 0.2560785]))
        solver = start(f, g, T[1, 2], M(; linesearch = fixed(0.5)); g_reltol = 0)
        step!!(solver)
        ms = solver.state.method_state
        ms.Q .*= -1
        step!!(solver)
        @test agrees(solver.state.x, [0.25, 0.5])
        @test !ms.scale_due
        step!!(solver)
        @test agrees(solver.state.x, x³)
    end
end

@testset "A rejected pair does not scale the new Q, $T" for T in REAL_ELTYPES
    f(x) = (x[1]^2 - x[2]^2) / 2
    g(x) = [x[1], -x[2]]
    for M in (BFGS, DFP)
        solver = start(f, g, T[0.5, 1], M(; linesearch = fixed(0.5)); g_reltol = 0)
        ms = solver.state.method_state
        ms.Q .*= -1
        step!!(solver)
        @test agrees(solver.state.x, [0.25, 1.5])
        @test ms.Q == I
        @test ms.scale_due
    end
end

@testset "A reset clears the scale of the new Q, and a copy keeps it, $T" for T in REAL_ELTYPES
    f(x) = (x[1]^2 + 3 * x[2]^2) / 2
    g(x) = [x[1], 3 * x[2]]
    for M in (BFGS, DFP)
        method = M(; linesearch = fixed(0.25))
        solver = start(f, g, T[1, 2], method; g_reltol = 0)
        step!!(solver)
        (; state) = solver
        ms = state.method_state
        kept = GeometricOptimizers._alloc_method_state_like(ms)
        @test !kept.scale_due
        ms.Q .*= -1
        GeometricOptimizers.direction!!(state, solver.method)
        @test ms.scale_due && ms.Q == I
        GeometricOptimizers._copy_method_state!!(kept, ms)
        @test kept.scale_due
        GeometricOptimizers.reset_method!!(state, solver.method)
        @test !ms.scale_due
        x = copy(state.x)
        foreach(_ -> step!!(solver), 1:3)
        fresh = iterate_after(f, g, x, method, 3)
        @test norm(state.x - fresh) ≤ 16 * eps(T) * norm(fresh)
    end
end

@testset "A pair with yᵀQy < 0, $T" for T in REAL_ELTYPES
    # `-Qg` descends, and the pair has `sᵀy > 0`
    f(x) = (x[1]^2 + 4 * x[2]^2) / 2
    g(x) = [x[1], 4 * x[2]]
    Q = T[1 0; 0 -1/2]
    for (M, Q₁) in ((BFGS, T[0.25 -0.375; -0.375 0.0625]), (DFP, Q))
        solver = start(f, g, T[1, 1 / 4], M(; linesearch = fixed(0.5)); g_reltol = 0)
        copyto!(solver.state.method_state.Q, Q)
        step!!(solver)
        @test norm(solver.state.method_state.Q - Q₁) ≤ 64 * eps(T)
    end
end

@testset "The bounds of the two pair tests, $T" for T in REAL_ELTYPES
    usable, cautious = GeometricOptimizers._usable_curvature,
    GeometricOptimizers._is_cautious
    ε = T(1e-8)
    @test usable(nextfloat(6 * ε), T(2), T(3)) && !usable(T(2) * ε * T(3), T(2), T(3))
    @test !usable(zero(T), zero(T), zero(T)) && !usable(T(NaN), one(T), one(T))
    δ = T(1e-4)
    @test cautious(4 * δ, T(2), one(T)) && !cautious(prevfloat(4 * δ), T(2), one(T))
    @test cautious(12 * δ, T(2), T(2)) && !cautious(7 * δ, T(2), T(2))
    # extreme `‖s‖` where `‖s‖²` underflows to `0` or overflows to `Inf`
    if T === Float32
        @test !cautious(1.0f-44, 1.0f-23, 1.0f7)
        @test cautious(1.0f38, 1.0f20, 1.0f-5)
    else
        @test !cautious(1.0e-305, 1.0e-160, 1.0e20)
        @test cautious(1.0e305, 1.0e160, 1.0e-20)
    end
end

@testset "Scaling avoids `‖y‖²` underflow and overflow, $T" for T in REAL_ELTYPES
    isotropic(σ) = (x -> σ * sum(abs2, x) / 2, x -> σ .* x)
    cases = T === Float32 ?
            ((1.0f-23, Float32[1, 0], 1.0f22), (1.0f25, Float32[1e-5, 0], 1.0f-25)) :
            ((1.0e-165, [1.0, 0.0], 1.0e164), (1.0e165, [1.0e-5, 0.0], 1.0e-165))
    for (σ, x₀, α) in cases
        f, g = isotropic(σ)
        lsolver = start(f, g, x₀, LBFGS(; linesearch = fixed(α)); g_reltol = 0)
        step!!(lsolver)
        @test isfinite(lsolver.state.method_state.γ)
        @test isapprox(lsolver.state.method_state.γ, inv(σ); rtol = 64 * eps(T))
        for M in (BFGS, DFP)
            solver = start(f, g, x₀, M(; linesearch = fixed(α)); g_reltol = 0)
            solver.state.method_state.Q .*= -1
            step!!(solver)
            @test solver.state.x[1] < x₀[1]
            @test all(isfinite, solver.state.method_state.Q)
            @test !solver.state.method_state.scale_due
            @test isapprox(solver.state.method_state.Q[1, 1], inv(σ); rtol = 64 * eps(T))
        end
    end
end

@testset "A stored pair that loses its curvature, $T" for T in REAL_ELTYPES
    solver = start(sphere_f, sphere_g, sphere_start(T), projecting(1.0); g_reltol = 0)
    step!!(solver)
    step!!(solver)
    ms = solver.state.method_state
    @test ms.npairs == 2
    oldest = mod1(ms.newest - 1, length(ms.S))
    ms.S[oldest] .= .-ms.Y[oldest]
    step!!(solver)
    @test iszero(ms.ρ[oldest])
    @test ms.ρ[ms.newest] > 0
end

## The restart

@testset "The direction -g with a memory, $T" for T in REAL_ELTYPES
    # with `f = ‖x‖²/2` every pair has `δ = γ`, and the direction of the memory is `-g`
    isotropic(x) = sum(abs2, x) / 2
    anisotropic(x) = (x[1]^2 + 3 * x[2]^2) / 2
    for M in ALL
        for (f, g, steepest) in (
            (isotropic, copy, true), (anisotropic, x -> [x[1], 3 * x[2]], false))
            solver = start(f, g, T[1, 2], M(; linesearch = fixed(0.5)); g_reltol = 0)
            step!!(solver)
            @test solver.state.method_state.steepest
            step!!(solver)
            @test solver.state.method_state.steepest == steepest
        end
    end
end

@testset "A failed search empties the memory and searches along -g, $T" for T in REAL_ELTYPES
    f(x) = sqrt(1 + x[1]^2) + x[2]^2 / 4 + x[1] * x[2] / 8
    g(x) = [x[1] / sqrt(1 + x[1]^2) + x[2] / 8, x[2] / 2 + x[1] / 8]
    linesearch = GeometricSolvers.Backtracking(; maxiter = 1)
    for (M, x³) in ((BFGS, [-0.1075811, -0.04642843]), (DFP, [-0.1073685, -0.04691167]),
        (LBFGS, [-0.1196652, -0.01895452]))
        solver = start(f, g, T[2, 1], M(; linesearch); g_reltol = 0)
        step!!(solver)
        status = step!!(solver)
        @test agrees(solver.state.x, [0.2491856, 0.002428399])
        @test status.linesearch_failures == 1
        @test status.code === MAXITERS
        step!!(solver)
        @test agrees(solver.state.x, x³)
    end
end

@testset "STALLED along -g ends the solve, $T" for T in REAL_ELTYPES
    f(x) = abs(x[1]) > 1 ? x[1]^2 / 2 : one(T) / 2
    g(x) = 3 .* x ./ 4
    for M in ALL
        x, status = run_solve(f, g, T[2], M(; linesearch = GeometricSolvers.Backtracking()))
        @test status.code === STALLED
        @test x == T[0.5]
        @test (status.iterations, status.linesearch_failures) == (1, 2)
    end
end

@testset "A failure along -g, $T" for T in REAL_ELTYPES
    # the first direction is `-g`, so one search fails, and the iterate stays
    wrong(x) = .-x
    linesearch = GeometricSolvers.Backtracking(; maxiter = 2)
    for M in ALL
        x, status = run_solve(x -> sum(abs2, x) / 2, wrong, T[1, 2], M(; linesearch))
        @test status.code === LINESEARCH_FAILED
        @test x == T[1, 2]
        @test (status.iterations, status.linesearch_failures) == (0, 1)
        # a value that is not finite does not evaluate the gradient at the trial point
        for value in T[Inf, -Inf, NaN]
            guarded_g(x) = x == T[1, 2] ? copy(x) : throw(DomainError(x, "trial gradient"))
            x, status = run_solve(
                x -> x == T[1, 2] ? one(T) : value, guarded_g, T[1, 2], M(; linesearch))
            @test status.code === GeometricOptimizers.NONFINITE
            @test x == T[1, 2]
            @test status.iterations == 0
            @test status.g_calls == 1
        end
        # a search that spends its cap on a step that keeps the objective: the step is taken
        x, status = run_solve(
            _ -> one(T), copy, T[1, 2], M(; linesearch); max_iterations = 1)
        @test agrees(x, [0.5, 1.0])
        @test (status.iterations, status.linesearch_failures) == (1, 1)
        # the same on a step that lowers it
        x, status = run_solve(x -> sum(abs2, x) / 2, copy, T[1, 2],
            M(;
                linesearch = GeometricSolvers.StrongWolfe(;
                c₁ = 1e-4, c₂ = 2e-4, αmax = 0.5)); max_iterations = 1)
        @test agrees(x, [0.5, 1.0])
        @test (status.iterations, status.linesearch_failures) == (1, 1)
    end
end

## The parameters and the starts

_scaled_f(x, p) = p * (x[1]^2 + 2 * x[2]^2) / 2
_scaled_g!(g, x, p) = (g[1] = p * x[1]; g[2] = 2 * p * x[2]; nothing)
const SCALED = OptimizationProblem(_scaled_f; gradient = _scaled_g!)

@testset "A change of the parameters keeps the memory, $T" for T in REAL_ELTYPES
    for (M, x³) in ((BFGS, [0.2714024, 0.1850227]), (DFP, [0.2758813, 0.186463]),
        (LBFGS, [0.3579326, 0.1661588]))
        solver = init(SCALED, T[1, 1], M(; linesearch = fixed(0.25)), one(T); g_reltol = 0)
        for p in T[1, 2, 2]
            step!!(solver, p)
        end
        @test agrees(solver.state.x, x³)
    end
end

@testset "A new solve starts with an empty memory, $T" for T in REAL_ELTYPES
    for M in ALL
        solver = init(SCALED, T[1, 1], M(; linesearch = fixed(0.25)), one(T);
            g_reltol = 0, max_iterations = 4)
        first_x, _ = solve!(solver, T[1, 1])
        second_x, _ = solve!(solver, T[1, 1])
        @test first_x == second_x
    end
end

@testset "An empty and a one-element start, $T" for T in REAL_ELTYPES
    f(x) = sum(abs2, x .- 1) / 2
    g(x) = x .- 1
    for M in ALL
        x, status = run_solve(f, g, T[], M())
        @test x isa Vector{T} && isempty(x)
        @test status.code === SUCCESS && status.iterations == 0
        x, status = run_solve(f, g, T[3], M())
        @test x isa Vector{T}
        @test status.code === SUCCESS
        @test x[1] ≈ 1
    end
end

@testset "Leaves without a coordinate, $T" for T in REAL_ELTYPES
    # the tangent space of `Gr(2, 2)` and that of an empty vector are trivial
    prob = OptimizationProblem((x, p) -> sum(abs2, x.v .- 1) / 2;
        gradient = function (h, x, p)
            h.Z .= 0
            h.v .= x.v .- 1
            nothing
        end)
    x₀ = NetworkParameters((Z = GrassmannManifold(T[1 0; 0 1]), e = T[], v = T[3, 5]))
    for M in ALL
        x, status = solve(prob, x₀, M())
        @test status.code === SUCCESS
        @test x.v ≈ T[1, 1]
    end
end

@testset "A projection onto the manifold during the solve, $T" for T in REAL_ELTYPES
    p = standard_problem("procrustes_stiefel")
    for method in (BFGS(), DFP(), LBFGS(), LBFGS(; representation = Ambient()))
        x, status = run_solve(p.f(T), p.g(T), p.x₀(T), method; reorthonormalize_every = 2)
        @test status.code === SUCCESS
        @test status.drift ≤ 100 * eps(T)
        @test p.f(T)(flat_storage(x)) ≈ p.fmin(T)
    end
end

@testset "A matrix start, $T" for T in REAL_ELTYPES
    C = T[1 2; 3 4; 5 6]
    f(v) = sum(abs2, v .- vec(C)) / 2 + sum(v .^ 4) / 4
    g(v) = v .- vec(C) .+ v .^ 3
    flat(m) = iterate_after(f, g, zeros(T, 6), m, 5)
    for M in ALL
        method = M(; linesearch = fixed(0.2))
        prob = OptimizationProblem((x, p) -> f(vec(x));
            gradient = (h, x, p) -> (copyto!(h, g(vec(x))); nothing))
        solver = init(prob, zeros(T, 3, 2), method; g_reltol = 0)
        foreach(_ -> step!!(solver), 1:5)
        @test solver.state.x isa Matrix{T}
        @test norm(vec(solver.state.x) - flat(method)) ≤ 64 * eps(T) * norm(flat(method))
    end
end

## Range and evaluations

@testset "The range of the objective, $M, $T" for T in REAL_ELTYPES, M in (BFGS, LBFGS)

    f, g = rosenbrock2(T), rosenbrock2_gradient(T)
    near(a) = [nextfloat(T(a), k) for k in -3:3]
    for σ in T[3e-8, 3e8]
        scaled_f, scaled_g = x -> σ * f(x), x -> σ .* g(x)
        for x₁ in near(-1.2), x₂ in near(1)

            x, status = run_solve(
                scaled_f, scaled_g, [x₁, x₂], M(); g_reltol = 3e-6, max_iterations = 300)
            @test x isa Vector{T}
            @test status.code === SUCCESS
            @test norm(scaled_g(x)) ≤ 1.01 * 3e-6 * norm(scaled_g([x₁, x₂]))
            # The error follows from that bound. `‖∇f(x₀)‖ = 232.9`, the round-off of the `Float32`
            # gradient near `(1, 1)` is below 3e-5, and the smallest eigenvalue of the Hessian there
            # is 0.3994: `(1.01 · 3e-6 · 232.9 + 3e-5) / 0.3994 < 1.85e-3`.
            @test norm(x .- 1) ≤ 2e-3
        end
    end
end

@testset "The range of the objective on $(p.name), $T" for T in REAL_ELTYPES,
    p in STANDARD_PROBLEMS

    f, g = p.f(T), p.g(T)
    for (M, σ) in ((BFGS, T(3e8)), (LBFGS, T(3e8)), (LBFGS, T(3e-8)))
        x, status = run_solve(v -> σ * f(v), v -> σ .* g(v), p.x₀(T), M();
            g_reltol = 1e-4, max_iterations = 300)
        @test eltype(flat_storage(x)) === T
        @test status.code === SUCCESS
    end
end

@testset "One gradient per iteration, $T" for T in REAL_ELTYPES
    f, g = rosenbrock2(T), rosenbrock2_gradient(T)
    linesearch = GeometricSolvers.Backtracking(; expand = true)
    for M in ALL
        calls, seen, repeated = Ref(0), Set{Vector{T}}(), Ref(0)
        counted_f(x) = (x in seen ? (repeated[] += 1) : push!(seen, copy(x)); f(x))
        counted_g(x) = (calls[] += 1; g(x))
        _, status = run_solve(counted_f, counted_g, T[-1.2, 1], M(; linesearch))
        @test status.code === SUCCESS
        @test status.linesearch_failures == 0
        @test calls[] == status.g_calls == status.iterations + 1
        @test repeated[] == 0
        # the default search
        empty!(seen)
        _, status = run_solve(counted_f, counted_g, T[-1.2, 1], M())
        @test status.code === SUCCESS
        @test repeated[] == 0
    end
end

## The interface

@testset "The methods" begin
    for M in ALL
        options = (; linesearch = fixed(0.25), representation = Lift())
        @test isbits(M())
        @test isbits(M(; options...))
        @test (M().linesearch, M().representation) === (nothing, nothing)
        @test (M(; options...).linesearch, M(; options...).representation) ===
              values(options)
        @test_throws r"^ArgumentError: `linesearch` is a line search of GeometricSolvers" M(;
            linesearch = SimpleSolvers.Static(0.1))
        @test_throws r"^ArgumentError: `representation` is a `Representation`" M(;
            representation = 1)
        name = nameof(M)
        @test_throws Regex("^ArgumentError: the line search in a `$name` belongs to") Optimizer(
            [1.0, 1.0], x -> sum(abs2, x); algorithm = M(; linesearch = fixed(0.25)))
        @test_throws Regex("^ArgumentError: the representation in a `$name` belongs to") Optimizer(
            [1.0, 1.0], x -> sum(abs2, x); algorithm = M(; representation = Lift()))
        @test change_precision(Float32, M()) === M()
    end
    @test isbits(LBFGS(; memory = 3, initial = :bfgs))
    @test (LBFGS().memory, LBFGS().initial) === (10, :scaled)
    @test LBFGS(; memory = 3, initial = :bfgs).initial === :bfgs
    @test :initial in propertynames(LBFGS())
    @test typeof(LBFGS()) !== typeof(LBFGS(; initial = :bfgs))
    @test_throws r"^ArgumentError: LBFGS needs `memory ≥ 1`, got 0\.$" LBFGS(; memory = 0)
    @test_throws r"^ArgumentError: LBFGS takes `initial = :scaled` or `:bfgs`, got `:unit`\.$" LBFGS(;
        initial = :unit)
    @test_throws r"^MethodError: no method matching (GeometricOptimizers\.)?LBFGS\(" LBFGS(
        3, :scaled)
    @test string(BFGS()) == "BFGS"
    @test string(DFP()) == "DFP"
    @test string(LBFGS()) == "LBFGS(memory = 10, initial = :scaled)"
    search = fixed(0.25)
    @test string(BFGS(; linesearch = search)) == "BFGS(; linesearch = $search)"
    @test string(DFP(; linesearch = search)) == "DFP(; linesearch = $search)"
    @test string(LBFGS(; linesearch = search)) ==
          "LBFGS(memory = 10, initial = :scaled, linesearch = $search)"
    for (M, head) in ((BFGS, "BFGS(; "), (DFP, "DFP(; "),
        (LBFGS, "LBFGS(memory = 10, initial = :scaled, "))
        @test string(M(; representation = Lift())) == "$(head)representation = $(Lift()))"
        @test string(M(; linesearch = search, representation = Lift())) ==
              "$(head)linesearch = $search, representation = $(Lift()))"
    end
end

@testset "The defaults in the core, $T" for T in REAL_ELTYPES
    wolfe(c₂) = GeometricSolvers.StrongWolfe{T, true}(1e-4, c₂, 65536, 100)
    for (M, c₂) in ((BFGS, 0.9), (DFP, 0.1), (LBFGS, 0.9))
        core = GeometricOptimizers.core_method(T, M())
        @test core.linesearch === wolfe(T(c₂))
        @test core.representation === Lift()
        given = M(; linesearch = fixed(0.25), representation = Ambient())
        core = GeometricOptimizers.core_method(T, given)
        @test core.linesearch === fixed(T(0.25))
        @test core.representation === Ambient()
    end
    core = GeometricOptimizers.core_method(T, LBFGS(; memory = 3, initial = :bfgs))
    @test (core.memory, core.initial) === (3, :bfgs)
end

@testset "BFGS and DFP need the lift on a manifold, $T" for T in REAL_ELTYPES
    f, g = procrustes_stiefel(T), procrustes_stiefel_gradient(T)
    Y = standard_problem("procrustes_stiefel").x₀(T)
    for M in (BFGS, DFP)
        refused = Regex("^ArgumentError: `$(nameof(M))` requires `Lift\\(\\)` on manifolds")
        method = M(; linesearch = fixed(0.25), representation = Ambient())
        @test_throws refused start(f, g, Y, method)
        @test_throws refused start(f, g, NetworkParameters((Y = Y, v = T[1])), method)
        # a start without a manifold runs
        x = iterate_after(fc, fc_gradient, T[1, 2], method, 3)
        @test x == iterate_after(fc, fc_gradient, T[1, 2], M(; linesearch = fixed(0.25)), 3)
    end
end

@testset "A step is inferred and allocates nothing, $T" for T in REAL_ELTYPES
    for M in ALL
        solver = init(SCALED, T[1, 1], M(; linesearch = fixed(0.01)), one(T); g_reltol = 0)
        @test (@inferred step!!(solver)) isa GeometricOptimizers.OptimizationStatus{T}
        @test min_allocated(step!!, solver) == 0
        @test !memory_empty(solver.state.method_state)
        solver = init(SCALED, T[1, 1], M(), one(T); g_reltol = 0)
        @inferred step!!(solver)
        Y = standard_problem("procrustes_stiefel").x₀(T)
        @inferred step!!(start(
            procrustes_stiefel(T), procrustes_stiefel_gradient(T), Y, M()))
        X = init(
            OptimizationProblem((x, p) -> sum(abs2, x) / 2;
                gradient = (h, x, p) -> (h .= x; nothing)),
            T[1 2; 3 4],
            M())
        @inferred step!!(X)
    end
    @test min_allocated(collect, T[1, 2]) > 0
end

@testset "A copy of the method state restores it, $T" for T in REAL_ELTYPES
    for M in ALL
        solver = start(fc, fc_gradient, T[1.5, -2, 0.75], M(; linesearch = fixed(0.25)))
        foreach(_ -> step!!(solver), 1:3)
        ms = solver.state.method_state
        kept = GeometricOptimizers._alloc_method_state_like(ms)
        GeometricOptimizers._copy_method_state!!(kept, ms)
        reference = deepcopy(ms)
        @test same_memory(kept, reference)
        step!!(solver)
        @test !same_memory(ms, reference)
        @test same_memory(kept, reference)
        GeometricOptimizers.reset_method!!(solver.state, solver.method)
        @test memory_empty(ms)
        GeometricOptimizers._copy_method_state!!(ms, kept)
        @test same_memory(ms, reference) && !memory_empty(ms)
    end
end
