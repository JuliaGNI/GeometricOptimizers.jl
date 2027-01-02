# `BFGS`, `DFP` and `LBFGS` with `reorthonormalize_every > 0` on `SymplecticStiefelManifold`, as a start
# and as a leaf of a parameter tree: the pairs after a projection, and the state after a step that is not
# taken.

using GeometricOptimizers
using GeometricOptimizers: Lift, NONFINITE, step!!
using GeometricOptimizers.GeometricSolvers: Static
using LinearAlgebra: I, norm
using NeuralNetworkParameters: NetworkParameters
using Test

include("../helpers/eltypes.jl")
include("../helpers/symplectic_points.jl")
include("../helpers/section_fixtures.jl")

const METHODS = (BFGS, DFP, LBFGS, (; kw...) -> LBFGS(; initial = :bfgs, kw...))

# Every array and number of a method state or of a point, as a tuple of copies.
stored(::Nothing) = nothing
stored(x::Union{Number, AbstractArray{<:Number}}) = copy(x)
stored(Y::GeometricOptimizers.Manifold) = copy(Y.A)
stored(pt::GlobalSection) = (copy(pt.Y.A), copy(pt.λ))
stored(v::GeometricOptimizers.LiftVector) = copy(v.v)
stored(x::Union{NamedTuple, Vector}) = map(stored, Tuple(x))
stored(g::NetworkParameters) = map(copy, leaves(g))
stored(ms::GeometricOptimizers.DenseMethodState) = stored((; ms.Q, ms.scale_due, ms.fresh))
function stored(ms::GeometricOptimizers.LimitedMethodState)
    stored((; ms.S, ms.Y, ms.ρ, ms.base, ms.γ, ms.newest, ms.npairs))
end
function stored(state::GeometricOptimizers.OptimizationState)
    stored((; state.pt, state.prev_pt, state.g, state.method_state, state.f, state.gnorm,
        state.stepnorm))
end

# Half the squared distance to `p.C`, for a start and for a tree with a symplectic leaf `l.Sp`. The value
# is `NaN` where `p.fails` holds for the symplectic point.
blocks(Y::AbstractMatrix) = (; Sp = Y)
blocks(x) = leaves(x)
const BLOCKS = OptimizationProblem(
    (x, p) -> p.fails[](blocks(x).Sp) ? eltype(blocks(x).Sp)(NaN) :
              sum(map((a, c) -> sum(abs2, array(a) .- c) / 2, blocks(x), p.C));
    gradient = (g, x, p) -> (
        map((h, a, c) -> h .= array(a) .- c, blocks(g), blocks(x), p.C);
        nothing))
never(Y) = false
always(Y) = true
is_projected(Y) = GeometricOptimizers.check(Y) < 1e-3
# A start whose symplectic point has the drift 0.3, and a target next to it.
function drifted_start(rng, T, tree)
    Sp = SymplecticStiefelManifold(drifted_matrix(rng, T, 8, 2, 0.3))
    St = StiefelManifold(T(1.1) .* T.(rand(rng, StiefelManifold{Float64}, 6, 2).A))
    x = tree ? NetworkParameters((; St, l = (; Sp), W = T.(randn(rng, 2, 3)))) : Sp
    C = map(a -> array(a) .+ T.(randn(rng, size(a)...)) ./ 10, blocks(x))
    (x, (; C, fails = Ref{Function}(never)))
end
symplectic_part(pt) = pt isa GlobalSection ? pt : pt.l.Sp

@testset "A projection keeps the pairs, tree = $tree, $T" for T in REAL_ELTYPES,
    tree in (false, true)

    for (k, retraction) in enumerate((Cayley(), Geodesic()))
        x, p = drifted_start(Xoshiro(80 + k), T, tree)
        solvers = map(METHODS) do method
            representation = Lift(; retraction)
            s = init(BLOCKS, x, method(; linesearch = Static(0.25), representation), p;
                reorthonormalize_every = 2, rng = Xoshiro(82))
            drifts = [step!!(s).drift for _ in 1:4]
            @test drifts[1] > 0.1
            @test maximum(drifts[2:4]) ≤ 64 * eps(T)
            @test frame_defect(symplectic_part(s.state.pt)) ≤ 64 * eps(T)
            tree && @test norm(s.state.x.St.A' * s.state.x.St.A - I) ≤ 64 * eps(T)
            @test s.state.iterations == 4 && s.state.f_calls == s.state.g_calls == 1 + 4 + 2
            s
        end
        bfgs, dfp, scaled, unscaled = solvers
        @test !bfgs.state.method_state.fresh && !dfp.state.method_state.fresh
        @test scaled.state.method_state.npairs == unscaled.state.method_state.npairs == 4
        # `LBFGS(; initial = :bfgs)` takes the steps of `BFGS`, so it keeps every pair and its base point
        for (a, b) in zip(blocks(bfgs.state.x), blocks(unscaled.state.x))
            @test near(array(a), array(b); tol = 1024 * eps(T))
        end
        @test !near(array(blocks(scaled.state.x).Sp), array(blocks(unscaled.state.x).Sp);
            tol = 1e-4)
    end
end

@testset "A step with a projection that is not taken, tree = $tree, $T" for T in REAL_ELTYPES,
    tree in (false, true), method in METHODS, emptied in (false, true)

    # A section that is not symplectic has no projection. In the other two cases the value is not finite,
    # at the projected point or at the trial.
    for failure in (:section, :projected, :trial)
        x, p = drifted_start(Xoshiro(83), T, tree)
        function two_steps()
            s = init(BLOCKS, x, method(; linesearch = Static(0.25)), p;
                reorthonormalize_every = 3, rng = Xoshiro(84))
            foreach(_ -> step!!(s), 1:2)
            # the pair of the next step is then the first one, and its start the base point of `LBFGS`
            emptied && GeometricOptimizers.reset_method!!(s.state, s.method)
            s
        end
        s, other = two_steps(), two_steps()
        failure === :section && (symplectic_part(s.state.pt).λ .*= 2)
        failure === :projected && (p.fails[] = is_projected)
        failure === :trial && (p.fails[] = always)
        before = stored(s.state)
        status = step!!(s)
        @test status.code === NONFINITE && status.iterations == 2
        # `prev_pt` takes the section that this test doubled
        failure === :section && (symplectic_part(s.state.prev_pt).λ ./= 2)
        restored = stored(s.state) == before
        @test restored
        # the next step is the one that a solve without the failure takes
        failure === :section && (symplectic_part(s.state.pt).λ ./= 2)
        p.fails[] = never
        @test step!!(s).iterations == step!!(other).iterations == 3
        same = stored(other.state) == stored(s.state)
        @test same
    end
end
