# The geometry of an iterate. A method, the line function and the solver reach the space of the
# iterate through these operations only. The methods here are those of a vector space, on which a
# tangent vector is an array like the iterate. The norm of the gradient is the exception: it is the
# Euclidean one, which is that of the metric on a vector space.

"""
    gradient_rep!!(ξ, x, G)

Write the Euclidean gradient `G` at `x` into `ξ` as a tangent vector, with respect to the metric at `x`.
"""
gradient_rep!!(ξ, x::AbstractArray, G) = copyto!(ξ, G)

"""
    inner(x, ξ, η)

The metric at `x` of the tangent vectors `ξ` and `η`.
"""
inner(x::AbstractArray, ξ, η) = dot(ξ, η)

"""
    retract!!(y, x, ξ, α)

Write into `y` the point that the retraction reaches from `x` along `αξ`.
"""
retract!!(y, x::AbstractArray, ξ, α) = (y .= x .+ α .* ξ; y)

"""
    slope(x, ξ, α, G)

The derivative at `α` of the objective along the curve `α ↦ retract(x, αξ)`, where `G` is the Euclidean
gradient at the point of the curve.
"""
slope(x::AbstractArray, ξ, α, G) = dot(G, ξ)

"""
    αmax(x, ξ)

The largest step along `ξ` that the geometry at `x` allows, `Inf` on a vector space.
"""
αmax(x::AbstractArray, ξ) = eltype(x)(Inf)
