# `BarzilaiBorwein` on the solve core, and the reference value of a non-monotone `Backtracking`, which every
# method with a line search passes on. The step sizes are compared with a dense method in `BigFloat` that is
# written here from the formulas and calls no function of the package.

using GeometricOptimizers
using GeometricOptimizers: Ambient, core_method, GeometricSolvers, Lift, MAXITERS, step!!,
                           SUCCESS
using LinearAlgebra: Diagonal, I, norm, qr, tr
using NeuralNetworkParameters: NetworkParameters
using Random: Xoshiro
using Test

include("../helpers/eltypes.jl")
include("../helpers/allocations.jl")
include("../helpers/symplectic_points.jl")
include("../helpers/section_fixtures.jl")

const BB = BarzilaiBorwein
const VARIANTS = (:alternating, :bb1, :bb2)
fixed(α) = GeometricSolvers.Static(α)
nonmonotone(; kw...) = GeometricSolvers.Backtracking(; nonmonotone = 0.85, kw...)

storage(x::AbstractArray) = copy(x)
storage(x::Manifold) = copy(x.A)

# The iterates of `n` steps from `x₀`, with the start as the first one, and the solver.
function path(prob, x₀, method, n, p = nothing; kw...)
    solver = init(prob, x₀, method, p; g_reltol = 0, kw...)
    iterates = [storage(solver.state.x)]
    for _ in 1:n
        step!!(solver)
        push!(iterates, storage(solver.state.x))
    end
    iterates, solver
end

# The largest distance of two paths, and the largest one relative to the norm of the second.
distance(a, b) = maximum(norm(x - y) for (x, y) in zip(a, b))
relative_distance(a, b) = maximum(norm(x - y) / norm(y) for (x, y) in zip(a, b))

# `a` equals a value printed with ten digits.
near10(a::T, b) where {T} = abs(a - b) ≤ (5e-9 + 256 * eps(T)) * abs(b)

# `n` steps of the length `α` from `x₀`, with the Euclidean gradient `∇f`, on an array, a Stiefel or a
# Grassmann manifold. The step moves `x` by the Cayley transform of `W`.
function textbook(∇f, x₀, α, n; space = :array, variant = :alternating,
        transport = :rotation, metric = :canonical)
    x, α, λ, first_rule = big.(x₀), big(α), big(0), true
    canonical = space === :stiefel && metric === :canonical
    P(x) = I - x * x' / 2
    product(x, a, b) = canonical ? tr(a' * P(x) * b) : sum(a .* b)
    function gradient(x)
        G = ∇f(x)
        space === :array ? G :
        space === :grassmann ? G - x * (x' * G) :
        canonical ? G - x * G' * x : G - x * (x' * G + G' * x) / 2
    end
    iterates = [x]
    for _ in 1:n
        g = gradient(x)
        iszero(λ) && (λ = 1 / sqrt(product(x, g, g)))
        ξ = -λ * g
        if space === :array
            x₊, T = x + α * ξ, identity
        else
            Δ = space === :stiefel ? P(x) * ξ : ξ
            W = α * (Δ * x' - x * Δ')
            C = (I - W / 2) \ Matrix(I + W / 2)
            x₊ = C * x
            T = transport === :rotation ? (v -> C * v) :
                space === :stiefel ? (v -> v - x₊ * (x₊' * v + v' * x₊) / 2) :
                (v -> v - x₊ * (x₊' * v))
        end
        s, y = α * T(ξ), gradient(x₊) - T(g)
        sy = product(x₊, s, y)
        if sy > 0
            one_over = variant === :bb1 || variant === :alternating && first_rule
            λ = one_over ? product(x₊, s, s) / sy : sy / product(x₊, y, y)
            first_rule = !first_rule
        else
            λ = big(0)
        end
        x = x₊
        push!(iterates, x)
    end
    iterates
end

# `Σ dᵢxᵢ²/2`, with the parameters `d`.
weighted(x, d) = sum(d .* x .^ 2) / 2
weighted_gradient!(g, x, d) = (g .= d .* x; nothing)
const WEIGHTED = OptimizationProblem(weighted; gradient = weighted_gradient!)

# `−tr(YᵀAYN)/20`, with the parameters `(A, N)`.
const TRACE = OptimizationProblem((Y, p) -> -tr(Y.A' * p[1] * Y.A * p[2]) / 20;
    gradient = (g, Y, p) -> (g .= -(p[1] * Y.A * p[2]) ./ 10; nothing))
trace_matrix(T) = T[i == j ? i : 1 / (i + j) for i in 1:6, j in 1:6]
trace_weights(::Type{<:StiefelManifold}, T) = Diagonal(T[2, 1])
trace_weights(::Type{<:GrassmannManifold}, T) = Diagonal(T[1, 1])
trace_data(M, T) = (trace_matrix(T), trace_weights(M, T))
orthonormal(T, seed) = T.(Matrix(qr(randn(Xoshiro(seed), 6, 2)).Q))

const PROJECTED = Ambient(; transport = ProjectionTransport())
const ROTATED = Ambient(; transport = RotationTransport())

@testset "The constructor" begin
    @test isbits(BB()) &&
          isbits(BB(; representation = Ambient(), linesearch = nonmonotone()))
    @test (BB().variant, BB().α_min, BB().α_max) === (:alternating, 1e-10, 1e10)
    @test BB().linesearch === BB().representation === nothing
    @test propertynames(BB()) ==
          (:variant, :α_min, :α_max, :linesearch, :representation)
    for variant in VARIANTS
        @test BB(; variant).variant === variant
    end
    @test (@inferred (() -> BB(; variant = :bb2))()) isa BB{:bb2, Float64}
    @test BB(; α_min = 1, α_max = 1).α_max === 1.0
    # bounds of a wider type keep their digits up to the type of the iterate
    @test BB(; α_min = 1.0f-5, α_max = 1.0f5) isa BB{:alternating, Float32}
    @test core_method(BigFloat, BB(; α_min = big"0.1", α_max = 2)).α_min == big"0.1"
    for T in REAL_ELTYPES
        core = core_method(T, BB(; variant = :bb1, α_min = 0.1, α_max = 2))
        @test isbits(core) && core isa BB{:bb1, T}
        @test (core.α_min, core.α_max) === (T(0.1), T(2))
        @test core.linesearch ===
              GeometricSolvers.Backtracking(; c₁ = T(1e-4), p = T(0.5), nonmonotone = T(0.85))
        @test core_method(T, BB(; linesearch = fixed(0.5))).linesearch === fixed(T(0.5))
    end

    @test_throws r"^ArgumentError: .*`:alternating`, `:bb1` or `:bb2`, got `:bb3`" BB(;
        variant = :bb3)
    for (α_min, α_max) in ((0, 1), (-1, 1), (2, 1), (1, Inf), (NaN, 1), (1, NaN), (
        Inf, Inf))
        @test_throws r"^ArgumentError: .*`0 < α_min ≤ α_max < Inf`" BB(; α_min, α_max)
    end
    for kw in ((; α_min = true), (; α_max = true), (; α_min = "1"), (; α_max = nothing))
        @test_throws r"^ArgumentError: `α_m(in|ax)` of a `BarzilaiBorwein` is a real number" BB(;
            kw...)
    end
    @test_throws r"^ArgumentError: `linesearch` is a line search of GeometricSolvers" BB(;
        linesearch = 0.1)
    @test_throws r"^ArgumentError: `representation` is a `Representation`" BB(;
        representation = Cayley())
    # bounds that leave the range of the element type of the iterate
    for kw in ((; α_min = 1e-50), (; α_max = 1e50))
        @test init(WEIGHTED, ones(2), BB(; kw...), ones(2)).method isa BB
        @test_throws r"^ArgumentError: .*`0 < α_min ≤ α_max < Inf` in Float32" init(
            WEIGHTED, ones(Float32, 2), BB(; kw...), ones(Float32, 2))
    end
end

@testset "The step sizes on a quadratic, $T" for T in REAL_ELTYPES
    d = T[1, 4, 10]
    fourth = (alternating = (0.7867995598, 0.3445189426, 0.02547184456),
        bb1 = (0.7813748729, 0.3330404771, 0.02183775355),
        bb2 = (0.8031726045, 0.3826266918, 0.04633322123))
    for variant in VARIANTS
        iterates, solver = path(
            WEIGHTED, ones(T, 3), BB(; variant, linesearch = fixed(0.5)), 10, d)
        reference = textbook(x -> d .* x, ones(T, 3), 1 // 2, 10; variant)
        @test solver.state.x isa Vector{T} && solver.state.iterations == 10
        @test relative_distance(iterates, reference) ≤ 64 * eps(T)
        @test all(near10.(iterates[5], fourth[variant]))
    end
end

@testset "A pair without positive curvature, $T" for T in REAL_ELTYPES
    saddle = OptimizationProblem((x, p) -> (x[1]^2 - x[2]^2) / 2;
        gradient = (g, x, p) -> (g .= (x[1], -x[2]); nothing))
    iterates, _ = path(saddle, T[1, 2], BB(; linesearch = fixed(0.5)), 3)
    @test eltype(iterates[3]) === T
    @test all(near10.(iterates[3], (0.6251920982, 2.923803803)))
    @test all(near10.(iterates[4], (0.5206413801, 3.412750781)))

    # `⟨s, y⟩ = 0`
    linear = OptimizationProblem((x, p) -> x[1]; gradient = (g, x, p) -> (g .= 1; nothing))
    for variant in VARIANTS
        iterates, _ = path(linear, T[0], BB(; variant, linesearch = fixed(1)), 3)
        @test iterates == [T[0], T[-1], T[-2], T[-3]]
    end

    # the arguments are the rule, `‖s‖`, `⟨s, y⟩`, `‖y‖` and the two bounds
    for rule in (true, false)
        pair(ns, sy, ny) = GeometricOptimizers._pair_step_size(
            rule, T(ns), T(sy), T(ny), T(1e-10), T(1e10))
        @test pair(2, 2, 4) === (rule ? T(2) : T(1 // 8))
        for sy in (0, -1, NaN, Inf, -Inf)
            @test pair(2, sy, 4) === zero(T)
        end
        @test pair(NaN, 1, NaN) === zero(T)
        # the quotients leave the range of `T`, and the bounds hold
        @test pair(floatmax(T), floatmin(T), floatmin(T)) === T(1e10)
        @test pair(floatmin(T), floatmin(T), floatmax(T)) === T(1e-10)
    end
end

# The curvatures are −1 in the first step, and 1 and 3 afterwards.
@testset "An unusable pair keeps the turn of the alternation, $T" for T in REAL_ELTYPES
    solver = init(WEIGHTED, T[1, 2], BB(; linesearch = fixed(0.5)), T[-1, -1]; g_reltol = 0)
    step!!(solver)
    @test iszero(solver.state.method_state.λ)
    @test solver.state.method_state.bb1
    d = T[1, 3]
    x = copy(solver.state.x)
    step!!(solver, d)
    # the first usable pair gives `BB1 = Σg²/Σdg²`
    g = d .* x
    @test isapprox(solver.state.method_state.λ, sum(abs2, g) / sum(d .* g .^ 2); rtol = 16 *
                                                                                        eps(T))
    @test !solver.state.method_state.bb1
    g = d .* solver.state.x
    step!!(solver)
    @test isapprox(solver.state.method_state.λ, sum(d .* g .^ 2) / sum(abs2, d .* g);
        rtol = 16 * eps(T))
    @test solver.state.method_state.bb1
end

@testset "The bounds of the step size, $T" for T in REAL_ELTYPES
    run(; kw...) = first(path(WEIGHTED, T[1], BB(; linesearch = fixed(1), kw...), 3, T[1]))
    @test run(; α_max = 0.5) == [T[1], T[0.5], T[0.25], T[0.125]]
    @test run(; α_min = 2) == [T[1], T[-1], T[1], T[-1]]
end

@testset "The circle, $T" for T in REAL_ELTYPES
    # a step of the length `t` turns by `2atan(t/2)`
    angles(θ, representation) = map(first(path(
        LINEAR, StiefelManifold(T[cos(θ); sin(θ);;]),
        BB(; linesearch = fixed(0.5), representation), 4, T[-1; 0;;]))) do Y
        atan(Y[2], Y[1])
    end
    rotated = angles(1.0, ROTATED)
    @test eltype(rotated) === T
    @test all(near10.(
        rotated[2:5], (0.5100426737, 0.1679096553, 0.07805496626, 0.03873577801)))
    @test all(near10.(angles(1.0, PROJECTED)[2:5],
        (0.5100426737, 0.09264970127, 0.04203295322, 0.02094646761)))
    # the bound `2π/‖ξ‖` caps the last step
    @test all(near10.(angles(2.5, PROJECTED)[2:5],
        (2.010042674, 1.520085347, 1.030128021, 1.030128021 - 2 * atan(π))))
end

@testset "The metric of a biorthogonal pair, $T" for T in REAL_ELTYPES
    Y₀ = BiorthogonalManifold(T[3 1 / 3])
    method = BB(;
        linesearch = fixed(0.5), representation = Lift(; retraction = Geodesic()))
    iterates, _ = path(LINEAR, Y₀, method, 5, T[1 1])
    @test eltype(iterates[6]) === T
    u = [log(Y[1]) for Y in iterates]
    @test all(near10.(
        u[2:6], (0.9329649996, 0.7385859523, 0.5056829756, -0.4943170244, -0.2452275445)))
end

@testset "The textbook on $space, $T" for T in REAL_ELTYPES,
    (M, space) in ((StiefelManifold, :stiefel), (GrassmannManifold, :grassmann))

    (A, N) = p = trace_data(M, T)
    Y₀ = M(orthonormal(T, 3))
    cases = ((Lift(), :rotation, :canonical), (ROTATED, :rotation, :canonical),
        (PROJECTED, :projection, :canonical), (nothing, :rotation, :canonical))
    if space === :stiefel
        euclidean(transport) = Ambient(; metric = EuclideanMetric(), transport)
        cases = (cases..., (euclidean(RotationTransport()), :rotation, :euclidean),
            (euclidean(ProjectionTransport()), :projection, :euclidean))
    end
    for α in (1 // 2, 1 // 1), (representation, transport, metric) in cases

        method = BB(; linesearch = fixed(Float64(α)), representation)
        iterates, solver = path(TRACE, Y₀, method, 10, p; rng = Xoshiro(1))
        reference = textbook(
            Y -> -(big.(A) * Y * big.(N)) / 10, Y₀.A, α, 10; space, transport, metric)
        @test solver.state.x isa M{T}
        @test distance(iterates, reference) ≤ 256 * eps(T)
        @test norm(iterates[11] - iterates[1]) > 0.1
        representation isa Lift || continue
        # another section gives the same path
        other, rotated = path(TRACE, Y₀, method, 10, p; rng = Xoshiro(2))
        @test rotated.state.pt.λ != solver.state.pt.λ
        @test distance(iterates, other) ≤ 256 * eps(T)
    end
    # the geodesic step, with a section and without one
    if space === :stiefel
        lifted, ambient = map((Lift, Ambient)) do Representation
            representation = Representation(; retraction = Geodesic())
            method = BB(; linesearch = fixed(0.5), representation)
            first(path(TRACE, Y₀, method, 10, p; rng = Xoshiro(1)))
        end
        @test distance(lifted, ambient) ≤ 256 * eps(T)
        @test norm(lifted[11] - lifted[1]) > 0.1
    end
end

@testset "The default representation, $T" for T in REAL_ELTYPES
    geometry(Y) = init(DISTANCE, Y, BB(), zeros(T, size(Y.A))).state.geo
    for M in (StiefelManifold, GrassmannManifold)
        geo = geometry(M(orthonormal(T, 3)))
        @test geo isa GeometricOptimizers.AmbientGeometry
        @test geo.transport isa RotationTransport
    end
    for (Y, _) in fixtures(T)
        @test geometry(Y) isa GeometricOptimizers.SectionGeometry
    end
end

@testset "Two sections of one point, $(size(Y₀)), $T" for T in REAL_ELTYPES,
    Y₀ in (symplectic_draw(Xoshiro(81), T, 6, 2), biorthogonal_draw(Xoshiro(81), T, 6, 4))

    B = T.(randn(Xoshiro(82), size(Y₀.A)...))
    paths = map((false, true)) do change
        solver = init(DISTANCE, Y₀, BB(; linesearch = fixed(0.5)), B; g_reltol = 0)
        (; state) = solver
        change && set_section!(
            state.pt, state.prev_pt, T.(other_section(Y₀, Float64.(state.pt.λ))))
        map(1:5) do _
            step!!(solver)
            copy(solver.state.x.A)
        end
    end
    @test eltype(paths[1][5]) === T
    @test relative_distance(paths...) ≤ 64 * eps(T)
    @test norm(paths[1][5] - Y₀.A) > 0.1
end

@testset "One step size for a tree, $T" for T in REAL_ELTYPES
    d = T[1, 4, 10, 2, 7]
    # a quartic term in the entries of the second leaf
    vector = OptimizationProblem(
        (x, d) -> weighted(x, d) + sum(x -> x^4, view(x, 3:5)) / 4;
        gradient = (g, x, d) -> (g .= d .* x; g[3:5] .+= view(x, 3:5) .^ 3; nothing))
    tree = OptimizationProblem(
        (x, d) -> weighted(x.a, d[1:2]) + weighted(x.b, d[3:5]) + sum(x -> x^4, x.b) / 4;
        gradient = (g, x, d) -> (g.a .= d[1:2] .* x.a;
            g.b .= d[3:5] .* x.b .+ x.b .^ 3;
            nothing))
    method = BB(; linesearch = fixed(0.5))
    iterates, _ = path(vector, ones(T, 5), method, 10, d)
    solver = init(
        tree, NetworkParameters((a = ones(T, 2), b = ones(T, 3))), method, d; g_reltol = 0)
    for k in 1:10
        step!!(solver)
        x = vcat(solver.state.x.a, solver.state.x.b)
        @test x isa Vector{T}
        @test norm(x - iterates[k + 1]) ≤ 16 * eps(T)
    end
end

@testset "A tree of four kinds of leaves, $T" for T in REAL_ELTYPES
    x₀, targets = section_tree(T)
    x, status = solve(TREE, x₀, BB(), targets)
    @test status.code === SUCCESS && status.f isa T
    @test status.f < tree_loss(x₀, targets)
    @test x.W isa Matrix{T} && norm(x.W - targets.W) ≤ sqrt(eps(T)) * 100
end

## The reference value

const SEVEN = (
    "BarzilaiBorwein" => ls -> BB(; linesearch = ls),
    "GradientMethod" => ls -> GradientMethod(; linesearch = ls),
    "MomentumMethod" => ls -> MomentumMethod(; α = 0, linesearch = ls),
    "BFGS" => ls -> BFGS(; linesearch = ls),
    "DFP" => ls -> DFP(; linesearch = ls),
    "LBFGS" => ls -> LBFGS(; linesearch = ls),
    "Newton" => ls -> Newton(; linesearch = ls))

# `values[i]` for `x` in the interval `i` between the bounds 0.5, 1.5, …, with the slope −`tilt` and the
# offset `p`. The gradient is −1, and the Hessian that the problem gives is 1.
function staircase(values, tilt)
    function f(x, p)
        i = clamp(ceil(Int, x[1] + 1 // 2), 1, length(values))
        oftype(x[1], values[i]) - tilt * x[1] + p
    end
    OptimizationProblem(f; gradient = (g, x, p) -> (g .= -1; nothing),
        hessian = (H, x, p) -> (H .= 1; nothing))
end

@testset "A search without an average has the value as its reference, $T" for T in REAL_ELTYPES
    for linesearch in (fixed(0.1), GeometricSolvers.Backtracking(),
        GeometricSolvers.Bisection(), GeometricSolvers.StrongWolfe())
        solver = init(WEIGHTED, ones(T, 2), BB(; linesearch), T[1, 4])
        for _ in 1:3
            step!!(solver)
            @test solver.state.merit === solver.state.f
        end
    end
end

@testset "The reference of Zhang and Hager, $name, $T" for (name, build) in SEVEN,
    T in REAL_ELTYPES

    method = build(nonmonotone())
    tilt = T(0.1)
    for (b, x₃, f_calls) in ((4.5, T(3), 4), (4.6, T(2 + 1 / 3), 5))
        iterates, solver = path(staircase((10, 0, 4, b), tilt), T[0], method, 3, T(0))
        (; state) = solver
        @test state.x isa Vector{T} && iterates[2:3] == [T[1], T[2]]
        @test abs(state.x[1] - x₃) ≤ 64 * eps(T)
        @test (state.f_calls, state.linesearch_failures) == (f_calls, 0)
    end

    # the average and its weight
    solver = init(staircase((10, 0, 4, 4.5), tilt), T[0], method, T(0); g_reltol = 0)
    for (merit, weight) in ((T(8.4 / 1.85), T(1.85)), (T((7.14 + 3.8) / 2.5725), T(2.5725)))
        step!!(solver)
        @test isapprox(solver.state.merit, merit; rtol = 16 * eps(T))
        @test isapprox(solver.state.weight, weight; rtol = 4 * eps(T))
    end

    # an average that round-off puts below the value does not count
    @test GeometricOptimizers._reference((; f = T(2), merit = T(1))) === T(2)
    @test GeometricOptimizers._reference((; f = T(1), merit = T(2))) === T(2)

    # new parameters start the average again, and so does a new solve
    solver = init(staircase((10, 0, 4, 4.5), tilt), T[0], method, T(0); g_reltol = 0)
    step!!(solver)
    step!!(solver, T(-100))
    @test isapprox(solver.state.x[1], T(1 + 5 / 49); rtol = 512 * eps(T))
    solver = init(staircase((10, 0, 4, 4.5), tilt), T[0], method, T(0);
        g_reltol = 0, max_iterations = 0)
    step!!(solver)
    @test solver.state.merit > solver.state.f
    solve!(solver)
    @test solver.state.merit === solver.state.f && solver.state.weight === one(T)

    # a failed search whose last trial is below the reference and above `f`
    iterates, solver = path(staircase((10, 0, 4), T(0)), T[0],
        build(nonmonotone(; c₁ = 0.9, maxiter = 1)), 2, T(0))
    @test iterates == [T[0], T[1], T[2]]
    @test solver.state.linesearch_failures == 1

    # a monotone search keeps the value at the iterate
    solver = init(staircase((10, 0, 4, 4.5), tilt), T[0],
        build(GeometricSolvers.Backtracking()), T(0); g_reltol = 0)
    for _ in 1:3
        status = step!!(solver)
        @test solver.state.merit === status.f && solver.state.weight === one(T)
    end
    @test abs(solver.state.x[1] - 2) > 0.5
end

# The retry of `MomentumMethod` along the gradient reads the reference too. The momentum ascends at the
# second step, where the gradient changes its sign.
@testset "The retry of the momentum, $T" for T in REAL_ELTYPES
    # from 0 to 2 by the first step, and back to 1 by the second
    prob = OptimizationProblem(
        (x, p) -> T(x[1] < 1 // 2 ? 10 : x[1] < 3 // 2 ? 4 : 0);
        gradient = (g, x, p) -> (g .= x[1] < 1 // 2 ? -2 : 1; nothing))
    for (linesearch, failures) in ((nonmonotone(; c₁ = 0.1), 1),
        (nonmonotone(; c₁ = 0.9, maxiter = 1), 2))
        method = MomentumMethod(; α = 0.9, linesearch)
        iterates, solver = path(prob, T[0], method, 2)
        @test iterates == [T[0], T[2], T[1]]
        @test solver.state.linesearch_failures == failures
    end
end

@testset "A failed step keeps the reference, $T" for T in REAL_ELTYPES
    # every trial from 1 raises the value above the reference
    prob = staircase((10, 0, 40), T(0.1))
    solver = init(
        prob, T[0], BB(; linesearch = nonmonotone(; maxiter = 1)), T(0); g_reltol = 0)
    step!!(solver)
    (; merit, weight) = solver.state
    status = step!!(solver)
    @test status.code === GeometricOptimizers.LINESEARCH_FAILED && solver.state.x == T[1]
    @test (solver.state.merit, solver.state.weight) === (merit, weight)
end

@testset "A value that is not finite, $T" for T in REAL_ELTYPES
    for c in (1, 10), v in (Inf, NaN, -Inf)

        barrier = OptimizationProblem(
            (x, p) -> x[1] > 0 ? T(c) * (x[1] - log(x[1])) : T(v);
            gradient = (g, x, p) -> (g .= T(c) .* (1 .- 1 ./ x); nothing))
        x, status = solve(barrier, T[3], BB())
        @test x isa Vector{T} && status.code === SUCCESS
        @test abs(x[1] - 1) ≤ sqrt(eps(T))
        @test status.f_calls > status.g_calls
    end
    # a fixed step takes no trial back
    wall = OptimizationProblem((x, p) -> x[1] > 0 ? x[1] : T(NaN);
        gradient = (g, x, p) -> (g .= 1; nothing))
    x, status = solve(wall, T[0.5], BB(; linesearch = fixed(1)))
    @test status.code === GeometricOptimizers.NONFINITE && x == T[0.5]
end

## The life of the state

@testset "The scale of the objective, $T" for T in REAL_ELTYPES
    d = T[1, 3, 12]
    for linesearch in (fixed(0.5), nonmonotone())
        reference, _ = path(WEIGHTED, ones(T, 3), BB(; linesearch), 10, d)
        for s in (3e-8, 3e8)
            iterates, _ = path(WEIGHTED, ones(T, 3), BB(; linesearch), 10, T(s) .* d)
            @test distance(iterates, reference) ≤ 64 * eps(T)
        end
    end
    # `gradient_norm` is a matter of the stop test
    reference, _ = path(WEIGHTED, ones(T, 3), BB(), 5, d)
    iterates, solver = path(
        WEIGHTED, ones(T, 3), BB(), 5, d; gradient_norm = g -> 10 * norm(g))
    @test iterates == reference
    @test solver.state.gnorm ≈ 10 * norm(d .* solver.state.x)
end

@testset "An edit of the iterate, $T" for T in REAL_ELTYPES
    p = trace_data(StiefelManifold, T)
    method(representation) = BB(; linesearch = fixed(0.5), representation)
    Y₀, Y₁ = orthonormal(T, 3), orthonormal(T, 4)
    for representation in (Lift(), Ambient())
        _, solver = path(
            TRACE, StiefelManifold(Y₀), method(representation), 3, p; rng = Xoshiro(1))
        solver.state.x.A .= Y₁
        step!!(solver, p)
        fresh, _ = path(TRACE, StiefelManifold(Y₁), method(representation), 1, p)
        @test norm(solver.state.x.A - fresh[2]) ≤ 16 * eps(T)
        # the alternation starts again too: the pair of this step gave BB1
        @test !solver.state.method_state.bb1
    end

    # a manifold leaf clears the step size of the whole tree
    tree = OptimizationProblem((x, p) -> TRACE.f(x.Y, p[1]) + weighted(x.v, p[2]);
        gradient = (g, x, p) -> (TRACE.gradient(g.Y, x.Y, p[1]);
            weighted_gradient!(g.v, x.v, p[2]);
            nothing))
    q = (p, T[1, 4, 10])
    start(Y, v) = NetworkParameters((; Y = StiefelManifold(copy(Y)), v = copy(v)))
    solver = init(tree, start(Y₀, ones(T, 3)), method(nothing), q; g_reltol = 0)
    foreach(_ -> step!!(solver), 1:3)
    solver.state.x.Y.A .= Y₁
    v = copy(solver.state.x.v)
    step!!(solver, q)
    fresh = init(tree, start(Y₁, v), method(nothing), q; g_reltol = 0)
    step!!(fresh)
    @test norm(solver.state.x.Y.A - fresh.state.x.Y.A) ≤ 16 * eps(T)
    @test norm(solver.state.x.v - fresh.state.x.v) ≤ 16 * eps(T)

    # an array keeps its step size, and so do new parameters
    d = T[1, 4, 10]
    _, solver = path(WEIGHTED, ones(T, 3), method(nothing), 3, d)
    λ = solver.state.method_state.λ
    solver.state.x .= T[3, 2, 1]
    step!!(solver, 2 .* d)
    @test λ > 0
    @test norm(solver.state.x - T[3, 2, 1] .* (1 .- λ .* d)) ≤ 16 * eps(T) * 20
end

@testset "A step size of no pair belongs to one step, $T" for T in REAL_ELTYPES
    # no step leaves the minimiser for `p = 0`, where the first step size is the upper bound
    square = OptimizationProblem((x, p) -> sum(abs2, x .- p) / 2;
        gradient = (g, x, p) -> (g .= x .- p; nothing))
    solver = init(square, T[0], BB(), T(0))
    status = step!!(solver)
    @test status.code === SUCCESS && solver.state.x == T[0]
    step!!(solver, T(2))
    @test solver.state.x == T[1]
end

@testset "A second solve, $T" for T in REAL_ELTYPES
    d = T[1, 4, 10]
    # an odd number of pairs leaves the turn to BB2
    for max_iterations in (2, 3)
        solver = init(WEIGHTED, ones(T, 3), BB(; linesearch = fixed(0.5)), d;
            g_reltol = 0, max_iterations)
        x₁, x₂ = ones(T, 3), ones(T, 3)
        solve!(solver, x₁)
        solve!(solver, x₂)
        @test x₁ == x₂ != ones(T, 3)
    end
end

@testset "Re-orthonormalisation, $T" for T in REAL_ELTYPES
    p = trace_data(StiefelManifold, T)
    Y₀ = StiefelManifold(orthonormal(T, 3))
    for representation in (Lift(), Ambient())
        run(; kw...) = first(path(
            TRACE, Y₀, BB(; representation), 10, p; rng = Xoshiro(1), kw...))
        @test distance(run(; reorthonormalize_every = 1), run()) ≤ 128 * eps(T)

        # the value at the projected point of the third step is not finite, and the step is taken back;
        # the second step gives the first usable pair
        calls = Ref(0)
        broken = Ref(typemax(Int))
        prob = OptimizationProblem(
            (Y, p) -> (calls[] += 1; calls[] == broken[] ? T(NaN) : TRACE.f(Y, p));
            gradient = TRACE.gradient)
        solver = init(prob, Y₀, BB(; linesearch = fixed(0.5), representation), p;
            g_reltol = 0, reorthonormalize_every = 1, rng = Xoshiro(1))
        foreach(_ -> step!!(solver), 1:2)
        (; λ, bb1) = solver.state.method_state
        @test λ > 0 && !bb1
        merit = solver.state.merit
        broken[] = calls[] + 2
        @test step!!(solver).code === GeometricOptimizers.NONFINITE
        @test (solver.state.method_state.λ, solver.state.method_state.bb1) === (λ, bb1)
        @test solver.state.merit === merit
    end
end

@testset "The evaluations, $T" for T in REAL_ELTYPES
    d = T[1, 4, 10]
    values, gradients, pairs = Ref(0), Ref(0), Ref(0)
    points = Vector{T}[]
    f(x, d) = (values[] += 1; push!(points, copy(x)); weighted(x, d))
    gradient!(g, x, d) = (gradients[] += 1; weighted_gradient!(g, x, d))
    pair!(g, x, d) = (pairs[] += 1; weighted_gradient!(g, x, d); weighted(x, d))
    # the curvatures lie in [1, 10], and a reference above `f` takes each of these steps
    _, solver = path(OptimizationProblem(f; gradient = gradient!), ones(T, 3), BB(), 5, d)
    (; state) = solver
    refused = state.f_calls - 6
    @test refused ≥ 0 && state.g_calls == 6 && state.linesearch_failures == 0
    @test (values[], gradients[]) == (state.f_calls, 6)
    @test allunique(points)
    _, solver = path(
        OptimizationProblem(f; value_and_gradient = pair!), ones(T, 3), BB(), 5, d)
    @test pairs[] == solver.state.g_calls == 6
    # a fixed step evaluates nothing but the iterates
    _, solver = path(OptimizationProblem(f; gradient = gradient!), ones(T, 3),
        BB(; linesearch = fixed(0.5)), 7, d)
    @test (solver.state.f_calls, solver.state.g_calls) == (8, 8)
    # one trial of the third step is refused
    _, solver = path(staircase((10, 0, 4, 4.6), T(0.1)), T[0], BB(), 3, T(0))
    @test (solver.state.f_calls, solver.state.g_calls) == (5, 4)
end

@testset "The line searches of GeometricSolvers, $T" for T in REAL_ELTYPES
    d = T[1, 4, 10]
    for linesearch in (GeometricSolvers.Backtracking(),
        GeometricSolvers.Backtracking(; expand = true), GeometricSolvers.Bisection(),
        GeometricSolvers.StrongWolfe(), GeometricSolvers.StrongWolfe(; approximate = true))
        x, status = solve(WEIGHTED, ones(T, 3), BB(; linesearch), d)
        @test x isa Vector{T} && status.code === SUCCESS
        @test norm(x) ≤ 2 * sqrt(eps(T)) * norm(d)
    end
end

@testset "An empty, a one-element and a stationary start, $T" for T in REAL_ELTYPES
    square = OptimizationProblem((x, p) -> sum(abs2, x; init = zero(eltype(x))) / 2;
        gradient = (g, x, p) -> (g .= x; nothing))
    for (x₀, stationary) in ((T[], true), (T[0, 0], true), (T[3], false), (
        T[1 2; 3 4], false))
        x, status = solve(square, x₀, BB())
        @test typeof(x) === typeof(x₀) && size(x) == size(x₀)
        @test status.code === SUCCESS && (status.iterations == 0) == stationary
        @test norm(x) ≤ sqrt(eps(T)) * norm(x₀)
    end
end

@testset "Allocations and inference, $T" for T in REAL_ELTYPES
    value(x, d) = (s = zero(eltype(x));
        for i in eachindex(x, d)
            s += d[i] * x[i]^2 / 2
        end;
        s)
    prob = OptimizationProblem(value; gradient = weighted_gradient!)
    d = T[1, 2, 3, 5, 7, 11, 13, 17, 19, 23]
    for linesearch in (nothing, fixed(0.5))
        solver = @inferred init(prob, ones(T, 10), BB(; linesearch), d; g_reltol = 0)
        @inferred step!!(solver)
        @test min_allocated(step!!, solver) == 0
        @test min_allocated(step!!, solver, d) == 0
        # every measured step moved
        @test solver.state.iterations == 13
    end
    matrix = init(WEIGHTED, ones(T, 2, 2), BB(), T[1 2; 3 4])
    @inferred step!!(matrix)
    @test min_allocated(collect, T[1, 2]) > 0
end

@testset "The refusals, $T" for T in REAL_ELTYPES
    for (Y, G) in fixtures(T)
        name = nameof(typeof(Y))
        for x₀ in (Y, NetworkParameters((; l = (; Y), v = ones(T, 2))))
            @test refusal(() -> init(LINEAR, x₀, BB(; representation = Ambient()), G)) ==
                  "`$name` has no `Ambient` representation; give the `BarzilaiBorwein` the " *
                  "representation `Lift()`"
            @test refusal(() -> init(LINEAR, x₀, BB(), G; reorthonormalize_every = 1)) ==
                  "`$name` has no re-orthonormalisation; use `reorthonormalize_every = 0`"
        end
    end
    d = ones(T, 2)
    @test_throws r"^ArgumentError: `preconditioner` needs the method `LBFGS`, not `BarzilaiBorwein`" init(
        WEIGHTED, d, BB(), d; preconditioner = Diagonal(d))
    @test_throws r"^ArgumentError: `BarzilaiBorwein` solves an `OptimizationProblem`" Optimizer(
        ones(T, 2), x -> sum(abs2, x); algorithm = BB())
    for x₀ in (d, NetworkParameters((a = d,)))
        @test_throws r"^ArgumentError: a training step runs .* not a `BarzilaiBorwein`" TrainingOptimizer(
            WEIGHTED, x₀, BB(), d; step_size = T(0.1))
    end
    unmatched = r"^MethodError: no method matching .*CompositeMethod.*BarzilaiBorwein"
    @test_throws unmatched CompositeMethod(; manifold = BB(), array = GradientMethod())
    @test_throws unmatched CompositeMethod(; manifold = GradientMethod(), array = BB())
end
