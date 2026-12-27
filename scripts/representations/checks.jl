# The checks of the prototype.
#
#     julia --startup-file=no --project=test scripts/representations/checks.jl [set …]
#
# runs the named sets, or all of them: `bodies`, `present`, `reference`, `representations`,
# `sections`, `slope`, `edges`. The points are on `St(4, 20)`, in `Float32` and `Float64`; `slope` runs
# in `Float64` alone.

using GeometricOptimizers
using LinearAlgebra: norm
using Random: Random
using Test

include(joinpath(@__DIR__, "references.jl"))
using .Representations: Representations as R

const REALS = (Float32, Float64)
const MOMENTUM_STEPS, MOMENTUM_EPS = 20, 1.0e3
const LBFGS_STEPS, LBFGS_EPS = 10, 1.0e4

problem(T) = Brockett(T, 20, 4)
steps(name) = startswith(string(name), "momentum") ? MOMENTUM_STEPS : LBFGS_STEPS
function bound(name, T)
    (startswith(string(name), "momentum") ? MOMENTUM_EPS : LBFGS_EPS) * eps(T)
end

# every symbol of an expression
symbols!(found, s::Symbol) = push!(found, s)
symbols!(found, q::QuoteNode) = symbols!(found, q.value)
symbols!(found, e::Expr) = (foreach(a -> symbols!(found, a), e.args); found)
symbols!(found, _) = found

const SETS = Dict{String, Function}()

SETS["bodies"] = function ()
    @testset "one body per method, and no representation in it" begin
        file = joinpath(@__DIR__, "methods.jl")
        found = symbols!(Set{Symbol}(), Meta.parseall(read(file, String)))
        # the representations, their types, a type test, and the fields that hold a storage array
        forbidden = Set([:Lift, :Ambient, :LiftGeometry, :AmbientGeometry, :LiftVector,
            :RotationTransport, :ProjectionTransport, :Representation, :GlobalSection, :isa,
            :typeof, :hasproperty, :hasfield, :storage, :A, :v, :B, :workspace, :transport,
            :αξ])
        @test isempty(intersect(found, forbidden))
        bodies = filter(m -> m.module === R, methods(step!!))
        @test length(bodies) == 2
    end
end

SETS["present"] = function ()
    @testset "$name, $T: the steps of the present method" for T in REALS,
        name in (:momentum_lift, :momentum_ambient, :lbfgs_lift)

        p = problem(T)
        present, prototype = map(make -> make(p.start), COMPARISONS[name])
        a, b = iterates(present, p, steps(name)), iterates(prototype, p, steps(name))
        @test eltype(b[end]) === T
        difference = path_difference(a, b)
        @info "$name, $T" difference_in_eps=difference / eps(T)
        @test difference ≤ bound(name, T)
        name === :lbfgs_lift && @test prototype.run.npairs ≥ 1
        name === :lbfgs_lift && @test prototype.run.npairs == present.state.npairs
        # the solve moves, and stays on the manifold
        @test norm(a[end] - Array(p.start.A)) > 1.0e-2
        @test R.drift(prototype.run.geo, prototype.run.x) ≤ 100 * eps(T)
    end
end

SETS["reference"] = function ()
    @testset "$T: the reference of LBFGS takes the steps of solver_step!" for T in REALS
        p = problem(T)
        F(Y) = objective(p, Y)
        ∇F!(g, v) = (g .= vec(-(p.A * reshape(v, size(p.start)) * p.D)); g)
        Y = StiefelManifold(copy(p.start.A))
        opt = Optimizer(Y, F; ∇F! = ∇F!, algorithm = LBFGS(), linesearch = lbfgs_step(Y))
        state = OptimizerState(LBFGS(), Y)
        GO.initialize_state!(state, opt, Y, F(Y))
        solved = map(1:LBFGS_STEPS) do _
            GO.increase_iteration_number!(state)
            GO.solver_step!(Y, state, opt)
            GO.update!(state, opt, Y, F(Y))
            copy(Y.A)
        end
        reference = iterates(
            PresentLBFGS(LBFGS(), p.start, lbfgs_step(p.start)), p, LBFGS_STEPS)
        difference = path_difference(solved, reference)
        @info "reference, $T" difference_in_eps=difference / eps(T)
        @test difference ≤ LBFGS_EPS * eps(T)
    end
end

function run_pair(p, method, reps, η, n)
    map(rep -> iterates(PrototypeStep(method, rep, p.start, η), p, n), reps)
end

SETS["representations"] = function ()
    @testset "$T: the two representations" for T in REALS
        p = problem(T)
        for (method, name, η) in ((MomentumMethod(), :momentum, MOMENTUM_STEP),
            (LBFGS(), :lbfgs, lbfgs_step(p.start)))
            a, b = run_pair(p, method, (Lift(), Ambient()), η, steps(name))
            difference = path_difference(a, b)
            @info "$name, $T, rotation transport" difference_in_eps=difference / eps(T)
            @test difference ≤ bound(name, T)
        end
        projected = Ambient(; transport = ProjectionTransport())
        a, b = run_pair(
            p, MomentumMethod(), (Lift(), projected), MOMENTUM_STEP, MOMENTUM_STEPS)
        @info "momentum, $T, projection transport" difference=path_difference(a, b)
        # the difference is about `8e-6` in both element types; `1e6 eps(Float32)` is 0.12, so only
        # `Float64` resolves it
        T === Float64 && @test path_difference(a, b) > 1.0e6 * eps(T)
        @test_throws ArgumentError init(LBFGS(), projected, p.start)
    end
end

SETS["sections"] = function ()
    @testset "$T: the path in the lift does not depend on the section" for T in REALS
        p = problem(T)
        for (method, name, η) in ((MomentumMethod(), :momentum, MOMENTUM_STEP),
            (LBFGS(), :lbfgs, lbfgs_step(p.start)))
            Random.seed!(1)
            one_section = PrototypeStep(method, Lift(), p.start, η)
            Random.seed!(2)
            another = PrototypeStep(method, Lift(), p.start, η)
            @test norm(one_section.start.λ - another.start.λ) > 0.1
            a, b = iterates(one_section, p, steps(name)), iterates(another, p, steps(name))
            @test path_difference(a, b) ≤ bound(name, T)
        end
    end
end

SETS["slope"] = function ()
    @testset "the slope along the retraction, the bound of the step, the drift" begin
        T = Float64
        p = problem(T)
        geos = map(rep -> R.geometry(rep, p.start), (Lift(), Ambient()))
        for α in (0.0, 0.7)
            slopes = map(geos) do geo
                x, y = R.point(geo, p.start), R.point(geo, p.start)
                ξ = R.gradient_rep!!(geo, R.zero_vector(geo), x, 3 .* sin.(1:20) .*
                                                                 cos.(1:4)')
                trial(α) = (R.retract!!(geo, y, x, ξ, α);
                    R.solution!!(StiefelManifold(zero(p.start.A)), y))
                h = 1.0e-5
                difference = (objective(p, trial(α + h)) - objective(p, trial(α - h))) / 2h
                G = gradient(p, trial(α))
                s = R.slope(geo, x, ξ, α, y, G)
                @test s≈difference rtol=1.0e-6
                @test R.drift(geo, y) ≤ 100 * eps(T)
                s
            end
            @test slopes[1]≈slopes[2] rtol=1.0e-10
        end
        # the bound of the package, from `inner` alone, is the same number in both representations
        bounds = map(geos) do geo
            x = R.point(geo, p.start)
            ξ = R.gradient_rep!!(geo, R.zero_vector(geo), x, gradient(p, p.start))
            R.αmax(geo, x, ξ), ξ
        end
        @test bounds[1][1]≈bounds[2][1] rtol=1.0e-12
        @test bounds[1][1]≈GO.step_αmax(1.0, bounds[1][2].B) rtol=1.0e-12
    end
end

SETS["edges"] = function ()
    @testset "$T, $(nameof(typeof(method))), $(nameof(typeof(rep))): a refused gradient" for T in REALS,
        method in (MomentumMethod(), LBFGS()), rep in (Lift(), Ambient())

        p = problem(T)
        r = PrototypeStep(method, rep, p.start, 0.1)
        Y = StiefelManifold(copy(p.start.A))
        advance!(Y, r, gradient(p, Y))
        before = copy(Y.A)
        @test_throws DimensionMismatch advance!(Y, r, zeros(T, 20, 3))
        @test R.solution!!(StiefelManifold(zero(before)), r.run.x).A == before
        if rep isa Ambient
            G = gradient(p, Y)
            G[3, 2] = T(NaN)
            @test_throws ArgumentError advance!(Y, r, G)
            @test R.solution!!(StiefelManifold(zero(before)), r.run.x).A == before
            @test Y.A == before
            # and the next step is the step of a run that saw no refused gradient
            q = PrototypeStep(method, rep, p.start, 0.1)
            Z = StiefelManifold(copy(p.start.A))
            advance!(Z, q, gradient(p, Z))
            advance!(Z, q, gradient(p, Z))
            advance!(Y, r, gradient(p, Y))
            @test Y.A == Z.A
        end
        @test @inferred(advance!(Y, r, gradient(p, Y))) === Y
    end
end

chosen = isempty(ARGS) ? sort!(collect(keys(SETS))) : ARGS
@testset "representations: $(join(chosen, ", "))" begin
    foreach(name -> SETS[name](), chosen)
end
