# Ten steps of the first-order methods of the solve core on `SymplecticStiefelManifold` and
# `BiorthogonalManifold` against ten of `TrainingOptimizer`, from the same section.

using GeometricOptimizers
using GeometricOptimizers: Lift, step!!
using GeometricOptimizers.GeometricSolvers: Static
using LinearAlgebra: norm
using Test

include("../helpers/eltypes.jl")
include("../helpers/symplectic_points.jl")
include("../helpers/section_fixtures.jl")

const η = 1e-2

@testset "$(nameof(typeof(method))), $(nameof(typeof(retraction))), $T" for T in REAL_ELTYPES,
    retraction in (Cayley(), Geodesic()),
    method in (GradientMethod(), MomentumMethod(; α = 0.5), Adam())

    rng = Xoshiro(71)
    starts = vcat(
        [conditioned_point(rng, Float64, s...).A for s in ((6, 2), (6, 4), (4, 4))],
        [rand(rng, BiorthogonalManifold{Float64}, s...).A for s in ((6, 4), (3, 4), (2, 4))])
    for (i, A) in enumerate(starts)
        MT = i ≤ 3 ? SymplecticStiefelManifold : BiorthogonalManifold
        Y = MT(T.(A))
        C = T.(randn(rng, size(Y)...))
        linesearch, representation = Static(η), Lift(; retraction)
        core = if method isa MomentumMethod
            MomentumMethod(; α = 0.5, linesearch, representation)
        elseif method isa Adam
            Adam(; linesearch, representation)
        else
            GradientMethod(; linesearch, representation)
        end
        s = init(DISTANCE, Y, core, C; rng)
        X = MT(copy(Y.A))
        opt = TrainingOptimizer(X; algorithm = method, linesearch = η, retraction)
        copyto!(GeometricOptimizers.section(opt.state).λ, s.state.pt.λ)
        g = similar(X.A)
        for _ in 1:10
            step!!(s)
            distance_gradient!(g, X, C)
            optimization_step!(X, opt, g)
            @test near(s.state.x.A, X.A)
        end
        @test norm(X.A - Y.A) > 10 * η * eps(T)^(1 / 4)
    end
end
