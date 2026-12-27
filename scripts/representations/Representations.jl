"""
    Representations

A prototype: `MomentumMethod` and `LBFGS`, each with one body of a step, on `StiefelManifold` in two
representations of a tangent vector. It is not part of the package and exports nothing.

- `geometry.jl` holds the interface and its two implementations, [`Lift`](@ref) and
  [`Ambient`](@ref).
- `methods.jl` holds the two methods, and names no representation.

A step takes the Euclidean gradient and the step size and evaluates nothing:

    run = init(LBFGS(), Ambient(), Y)
    step!!(Y, run, G, η)
"""
module Representations

using GeometricOptimizers
using GeometricOptimizers: AbstractVectorTransport, CanonicalMetric, Cayley,
                           CURVATURE_TOLERANCE,
                           DifferentiatedCayleyTransport, DirectCayleyWorkspace,
                           EuclideanMetric,
                           LBFGS, MomentumMethod, ProjectionTransport, RetractionWorkspace,
                           SkewSymMatrix, StiefelLieAlgHorMatrix, StiefelMetric
using KernelAbstractions: KernelAbstractions, get_backend
using LinearAlgebra: LinearAlgebra, I, dot, ldiv!, mul!, norm

const GO = GeometricOptimizers

include("geometry.jl")
include("methods.jl")

end
