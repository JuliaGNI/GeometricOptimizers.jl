# `BFGS`, `DFP` and `LBFGS` of the solve core on `SymplecticStiefelManifold` and `BiorthogonalManifold`:
# ten steps against ten of `Optimizer` from the same section, and whole solves of two problems with a
# known minimum.

using GeometricOptimizers
using GeometricOptimizers: Lift, SUCCESS, increase_iteration_number!, section, solver_step!,
                           step!!
using GeometricOptimizers.GeometricSolvers: Static
using LinearAlgebra: norm, svdvals
using SimpleSolvers: SimpleSolvers
using Test

include("../helpers/eltypes.jl")
include("../helpers/symplectic_points.jl")
include("../helpers/section_fixtures.jl")

const η = 0.25

# The methods, as functions of the keywords of the solve core. `Optimizer` takes them without any.
const METHODS = (BFGS, DFP, (; kw...) -> LBFGS(; memory = 3, kw...),
    (; kw...) -> LBFGS(; memory = 20, initial = :bfgs, kw...))

# `Optimizer` and its state at the iterate of `solver`, with the sections of `solver`.
function reference(solver, x, loss, algorithm, retraction)
    T = GeometricOptimizers._geo_eltype(solver.state.geo)
    X = deepcopy(x)
    opt = Optimizer(X, loss; mode = :autodiff, algorithm,
        linesearch = SimpleSolvers.Static(T(η)), retraction)
    state = OptimizerState(algorithm, X)
    GeometricOptimizers._start_section!(section(state), X)
    copy_sections!(section(state), solver.state.pt)
    GeometricOptimizers._start_inverse_hessian!(state)
    X, function ()
        increase_iteration_number!(state)
        solver_step!(X, state, opt)
        update!(state, opt, X, loss(X))
    end
end
copy_sections!(dest, src) = copyto!(dest.λ, src.λ)
function copy_sections!(dest::NamedTuple, src::NamedTuple)
    foreach(k -> copyto!(leaves(dest)[k].λ, leaves(src)[k].λ), (:St, :Sp, :Bi))
end

@testset "Ten steps, $(nameof(typeof(retraction))), $T" for T in REAL_ELTYPES,
    retraction in (Cayley(), Geodesic())

    rng = Xoshiro(71)
    starts = vcat([symplectic_draw(rng, T, s...) for s in ((6, 2), (6, 4), (4, 4))],
        [biorthogonal_draw(rng, T, s...) for s in ((6, 4), (3, 4), (2, 4))])
    for Y in starts
        C = T.(Y.A .+ randn(rng, size(Y)...) ./ 10)
        for method in METHODS
            s = init(DISTANCE, Y,
                method(; linesearch = Static(η), representation = Lift(; retraction)), C; rng)
            X, advance! = reference(s, Y, X -> distance_loss(X, C), method(), retraction)
            for _ in 1:10
                step!!(s)
                advance!()
                @test s.state.x.A isa Matrix{T} && near(s.state.x.A, X.A)
            end
            @test norm(X.A - Y.A) > 0.05
        end
    end
end

@testset "Ten steps of a tree, $T" for T in REAL_ELTYPES
    x, _ = section_tree(T)
    rng = Xoshiro(61)
    p = map(v -> T.(array(v) .+ randn(rng, size(v)...) ./ 10), leaves(x))
    for method in METHODS
        m = method(; linesearch = Static(η))
        a = init(TREE, x, m, p; rng = Xoshiro(62))
        b = init(TREE, x, m, p; rng = Xoshiro(62))
        for k in (:Sp, :Bi)
            λ = Float64.(leaves(a.state.pt)[k].λ)
            set_section!(leaves(b.state.pt)[k], leaves(b.state.prev_pt)[k],
                other_section(leaves(x)[k], λ))
        end
        X, advance! = reference(a, x, X -> tree_loss(X, p), method(), Cayley())
        for _ in 1:10
            step!!(a)
            step!!(b)
            advance!()
            for k in keys(p)
                xₖ = array(leaves(a.state.x)[k])
                @test near(xₖ, array(leaves(X)[k]))
                @test near(xₖ, array(leaves(b.state.x)[k]))
            end
        end
        @test all(k -> norm(array(leaves(X)[k]) - array(leaves(x)[k])) > 0.05, keys(p))
    end
end

# The reconstruction of a data matrix by an oblique projector of rank 3, as in
# `biorthogonal_optimizer_tests.jl`. By the Eckart-Young theorem the minimum is half the sum of the
# squares of the other singular values.
const DATA = randn(Xoshiro(3), 10, 30) .* (1:10) ./ 10
const DATA_MINIMUM = sum(abs2, svdvals(DATA)[4:end]) / 2
function reconstruction_loss(Y, X)
    @views sum(abs2, X - Y.A[:, 1:3] * (Y.A[:, 4:6]' * X)) / 2
end
function reconstruction_gradient!(g, Y, X)
    Φ, Ψ = Y.A[:, 1:3], Y.A[:, 4:6]
    R = Φ * (Ψ' * X) - X
    g .= hcat(R * (X' * Ψ), X * (R' * Φ))
    nothing
end
const RECONSTRUCTION = OptimizationProblem(
    reconstruction_loss; gradient = reconstruction_gradient!)

@testset "The symplectic eigenvalue problem, $T" for T in REAL_ELTYPES
    M = spd_matrix(Xoshiro(1), 10)
    U = symplectic_draw(Xoshiro(2), T, 10, 4)
    minimum = williamson_minimum(M, 4)
    for method in (BFGS, DFP, LBFGS, (; kw...) -> LBFGS(; initial = :bfgs, kw...)),
        retraction in (Cayley(), Geodesic())

        _, status = solve(
            EIGENVALUES, U, method(; representation = Lift(; retraction)), T.(M);
            max_iterations = 300, rng = Xoshiro(7))
        @test status.code === SUCCESS && status.linesearch_failures == 0
        @test abs(status.f - minimum) ≤ (T === Float32 ? 1e-5 : 1e-10) * minimum
    end
end

@testset "The reconstruction problem, $method, $(nameof(typeof(retraction)))" for method in (
        BFGS, DFP),
    retraction in (Cayley(), Geodesic())

    solved = count(1:20) do k
        Y = rand(Xoshiro(k), BiorthogonalManifold{Float64}, 10, 6)
        _, status = solve(
            RECONSTRUCTION, Y, method(; representation = Lift(; retraction)), DATA;
            max_iterations = 1000, rng = Xoshiro(7))
        status.code === SUCCESS && status.f ≤ (1 + 1e-6) * DATA_MINIMUM
    end
    @test solved ≥ 19
end

@testset "The scale of the objective, $T" for T in REAL_ELTYPES
    M = T.(spd_matrix(Xoshiro(1), 10))
    U = symplectic_draw(Xoshiro(2), T, 10, 4)
    Y = biorthogonal_draw(Xoshiro(4), T, 10, 6)
    for (prob, x, p) in ((EIGENVALUES, U, M), (RECONSTRUCTION, Y, T.(DATA))),
        (method, σ) in ((BFGS(), 3e8), (LBFGS(), 3e8), (LBFGS(), 3e-8))

        s = T(σ)
        scaled = OptimizationProblem((x, p) -> s * prob.f(x, p);
            gradient = (g, x, p) -> (prob.gradient(g, x, p); g .*= s; nothing))
        _, status = solve(
            scaled, x, method, p; max_iterations = 300, g_reltol = 1e-3, rng = Xoshiro(7))
        @test status.code === SUCCESS && status.f isa T
    end
end
