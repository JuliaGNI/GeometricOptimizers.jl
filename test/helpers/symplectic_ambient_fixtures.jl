# The methods and the parameter tree for the tests of `Ambient` on `SymplecticStiefelManifold`.
# `symplectic_points.jl` and `section_fixtures.jl` are included before it.

using GeometricOptimizers
using GeometricOptimizers.GeometricSolvers: Static
using NeuralNetworkParameters: NetworkParameters
using Random: Xoshiro

const RETRACTIONS = (Cayley(), Geodesic())
# The transports that go with a retraction.
transports(::Geodesic) = (RotationTransport(), ProjectionTransport())
transports(::Cayley) = (transports(Geodesic())..., DifferentiatedCayleyTransport())

# The three methods with the step length 1/50.
function methods_with(representation, T)
    linesearch = Static(T(1 / 50))
    (GradientMethod(; linesearch, representation),
        MomentumMethod(; α = T(1 / 2), linesearch, representation),
        ScalarMomentAdam(; linesearch, representation))
end

# A Stiefel leaf, a symplectic leaf and a vector, each with the loss of its distance to a target.
array(x::Manifold) = x.A
array(x) = x
tree_loss(x, p) = sum(k -> sum(abs2, array(x[k]) .- p[k]) / 2, keys(p))
tree_gradient!(g, x, p) = foreach(k -> g[k] .= array(x[k]) .- p[k], keys(p))
const TREE = OptimizationProblem(tree_loss; gradient = tree_gradient!)
function tree_start(::Type{T}; seed = 46) where {T}
    rng = Xoshiro(seed)
    St = StiefelManifold(T.(rand(rng, StiefelManifold{Float64}, 6, 2).A))
    x = NetworkParameters((; St, Sp = symplectic_draw(rng, T, 8, 2), w = T.(randn(rng, 3))))
    (x, (; St = T.(randn(rng, 6, 2)), Sp = T.(randn(rng, 8, 2)), w = T.(randn(rng, 3))))
end
