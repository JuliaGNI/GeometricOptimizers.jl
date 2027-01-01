# The parameter tree with every leaf kind of the training loop, its loss and its batches, shared by the
# tests of the training loop, of its saved state and of its backends.
#
# A batch holds one target array per leaf, in the shape of its coordinates, and the loss is half the
# squared distance of the coordinates to the targets. `place` moves an array to the backend under test.

using GeometricOptimizers
using Random: Xoshiro

coordinates(x::AbstractArray) = x
coordinates(x::StiefelManifold) = x.A
coordinates(x::Union{SymmetricMatrix, SkewSymMatrix, AbstractTriangular}) = parent(x)

function mixed_tree(::Type{T}; seed = 11, place = identity) where {T}
    rng = Xoshiro(seed)
    draw(dims...) = place(T.(randn(rng, dims...)))
    Y = rand(rng, StiefelManifold{T}, 6, 2)
    NetworkParameters((L1 = (Y = StiefelManifold(place(Y.A)),),
        L2 = (W = draw(3, 2), b = draw(4), S = SymmetricMatrix(draw(6), 3),
            K = SkewSymMatrix(draw(3), 3), Lo = StrictlyLowerTriangular(draw(6), 4),
            Up = StrictlyUpperTriangular(draw(1), 2))))
end

function mixed_batch(::Type{T}, k; place = identity) where {T}
    rng = Xoshiro(1000 + k)
    draw(dims...) = place(T.(randn(rng, dims...)))
    (; Y = draw(6, 2), W = draw(3, 2), b = draw(4),
        S = draw(6), K = draw(3), Lo = draw(6),
        Up = draw(1))
end

mixed_leaves(x) = (; Y = x.L1.Y, x.L2...)

function mixed_loss(x, p)
    leaves = mixed_leaves(x)
    sum(k -> sum(abs2, coordinates(leaves[k]) .- p[k]) / 2, keys(p))
end
function mixed_gradient!(g, x, p)
    leaves, buffers = mixed_leaves(x), mixed_leaves(g)
    foreach(k -> buffers[k] .= coordinates(leaves[k]) .- p[k], keys(p))
end
const MIXED = OptimizationProblem(mixed_loss; gradient = mixed_gradient!)

# The coordinates of every leaf of the iterate as host arrays.
host_leaves(x::NetworkParameters) = map(v -> Array(coordinates(v)), mixed_leaves(x))
