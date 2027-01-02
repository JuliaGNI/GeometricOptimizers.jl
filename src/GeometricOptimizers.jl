"""
    GeometricOptimizers

Optimizers on manifolds, and the structured matrices and manifolds they update.

The package supports real element types only. The structured matrices, the retractions and the
symplectic Gram-Schmidt process assume a real field: a complex element type is not rejected, and
some operations give a wrong answer for it.
"""
module GeometricOptimizers

using Base: Callable
using GeometricBase: AbstractProblem, SolverMethod, AbstractSolver, AbstractSolverState
using SimpleSolvers: Options
# qualified, for `LinearSolver`, `LU` and `factorize!` in `retractions/exponential_kernels.jl`:
# `LU` is also a `LinearAlgebra` name, and that file is the only place any of the three is used
using SimpleSolvers: SimpleSolvers
using SimpleSolvers: Linesearch, LinesearchMethod, LinesearchProblem
import SimpleSolvers: outer!
using SimpleSolvers: x_abstol, x_reltol, f_abstol, f_reltol, f_suctol, f_mindec
import SimpleSolvers: Gradient, GradientAutodiff, GradientFiniteDifferences
using SimpleSolvers: HessianAutodiff

import SimpleSolvers: Hessian, GradientFunction, HessianAutodiff, alloc_h
export GradientAutodiff, GradientFunction, GradientFiniteDifferences
# `RiemannianGradient` is this package's own `Gradient`, and exported because it is what `Optimizer`
# stores for a parameter set and therefore what `gradient(opt)` returns. A caller supplying its own
# gradient does not need to wrap it -- `Optimizer` does that -- but does need the name to dispatch on.
# See `utils.jl`.
export RiemannianGradient

# `Static` is exported because it is how a fixed learning rate is specified: the optimizer
# methods only produce a direction, see `default_linesearch`.
using SimpleSolvers: Static, Backtracking, Quadratic, BierlaireQuadratic, Bisection,
                     StrongWolfe
export Static, Backtracking, Quadratic, BierlaireQuadratic, Bisection, StrongWolfe
export DecayingStatic
# `AdamOptimizerWithDecay` is a convenience pairing of `Adam` with `DecayingStatic`, not a method
export AdamOptimizerWithDecay

export Options

import SimpleSolvers: update!, direction, linesearch_problem, compute_new_iterate!, cache
# `l2norm` is `GeometricBase.Utils`', which `SimpleSolvers` imports and does not export. Extended
# here through its owner, so it is the same binding and does not reach through `SimpleSolvers`.
import GeometricBase.Utils: l2norm
import SimpleSolvers: change_precision, solve_with_status
using SimpleSolvers: method, LinesearchStatus, LINESEARCH_UNKNOWN
# The ceiling on the step a line search may return. Read by `DecayingStatic`, which has to honour a
# caller's ceiling itself; supplied by `linesearch_parameters`.
using SimpleSolvers: linesearch_αmax
# `solver_step!` decides whether to keep the step a line search returned, so it needs the outcome
# and not only the step length. See `linesearch_rejected`.
using SimpleSolvers: outcome, steplength
using SimpleSolvers: LINESEARCH_FLOOR, LINESEARCH_EXHAUSTED, LINESEARCH_NO_DESCENT
export update!

using Printf: Printf, @printf

# The solve core of `src/optimization/`. The line searches of `GeometricSolvers` stay qualified, because
# those of `SimpleSolvers` have the same names, and `solve` and `solve!` are the functions of
# `SimpleSolvers` here, which `src/optimization/solver.jl` forwards to those of `CommonSolve`.
using ADTypes: AbstractADType, AutoForwardDiff
using Adapt: Adapt
using CommonSolve: CommonSolve
import CommonSolve: init
using DifferentiationInterface: DifferentiationInterface as DI
using GeometricSolvers: GeometricSolvers

using KernelAbstractions: KernelAbstractions, @index, @kernel, CPU
using Random: Random, AbstractRNG, rand!, randn!
using LinearAlgebra: Adjoint, Transpose, qr, norm, I, mul!, rmul!, dot
using LinearAlgebra: cholesky, cholesky!, issuccess, Symmetric
using LinearAlgebra: Hermitian, eigen, eigen!
using LinearAlgebra: bunchkaufman!, diagind, ldiv!
import LinearAlgebra
import ChainRulesCore
using ChainRulesCore: ProjectTo

# `NeuralNetworkParameters` owns the parameter container and the walks over it. This package supplies
# the leaf protocol for its own structured matrices (`src/parameter_protocol.jl`) and uses the flat
# form everywhere a quasi-Newton method needs coordinates.
#
# Deliberately *not* re-exported: `flatten` and `unflatten` are that package's names, and a downstream
# package doing `using GeometricMachineLearning, GeometricOptimizers` would meet them twice.
# The list is what this package actually uses, so that it says which walks these optimizers are
# written in terms of. `ext/AbstractNeuralNetworksExt.jl` imports `mapstorage` for itself.
using NeuralNetworkParameters: NetworkParameters, params,
                               flatlength,
                               flatten, flatten!, unflatten, unflatten!,
                               FlatParameters,
                               mapparameters, mapparameters!, mapstorage!,
                               foreachparameters,
                               foldparameters, foldstorage,
                               parameter_eltype, ParameterLayout, parameterlayout,
                               parameterrange,
                               register_parameter_type!
import NeuralNetworkParameters: freeparameters, rebuild, parameter_metadata,
                                storage_gradient

# `NetworkParameters` *is* re-exported, and it is the one exception to the paragraph above. It is the
# only shape in which a whole set of parameters enters this package -- see [`OptimizerSolution`](@ref)
# -- so a caller holding a bare `NamedTuple` writes `Optimizer(NetworkParameters(ps), F; ∇F! = …)`,
# and having to reach for a second `using` to say that would make the wrap look like a foreign
# concern rather than this package's own entry condition. The name collides with nothing:
# `AbstractNeuralNetworks`, `SymbolicNeuralNetworks` and `GeometricMachineLearning` all take it from
# `NeuralNetworkParameters` too, so a downstream package meeting it twice meets the same binding.
export NetworkParameters

# The symplectic SR decomposition is here rather than in `SimpleSolvers`, where the other matrix
# factorizations live, because its only consumer is the symplectic Stiefel manifold below: it needs
# the canonical Poisson tensor, which is geometry rather than linear-algebra plumbing. Move it if
# it ever grows a solver-side use.
export sr, sr!
export symplectic_gram_schmidt, symplectic_gram_schmidt!
include("decompositions/symplectic_sr.jl")
include("decompositions/symplectic_gram_schmidt.jl")

# `metric`, `check` and `Ω` join `rgrad` in being public: they are the geometry a caller works in,
# not implementation detail, and a downstream package that defines its own manifold layers on top of
# these types has to be able to extend them.
#
# `check` is `public` and not exported, as `gradient` and `value` below are: all three are names
# that other packages export too (`Zygote` exports `gradient`), and two exports of one name make it
# unusable unqualified in a `Main` that loads both. A name that implements the same concept as the
# other package's may still be exported under that name: `CanonicalMetric`, `EuclideanMetric` and
# `ProjectionTransport` are the metrics and the transport that `Manifolds.jl` exports as well.
# The cost is the same: a `Main` that loads both packages has to qualify these three names.
export Manifold, StiefelManifold, GrassmannManifold, SymplecticStiefelManifold
export BiorthogonalManifold
export rgrad, metric, Ω
# The metric a Stiefel gradient and dot product are taken in, as the last argument of both.
export StiefelMetric, CanonicalMetric, EuclideanMetric
# The second metric of the symplectic Stiefel manifold, as the last argument of both too.
export CanonicalLikeMetric
public check
public resymplectize!
# `orthonormal_columns` is public for the same reason, and for one more: a downstream layer that
# initialises a manifold weight has to orthonormalise it, and `LinearAlgebra.qr!` cannot do that
# on a device. This is the only entry point here that can. `_cholesky_qr2` behind it stays
# private — it answers `nothing` on a breakdown, which is a contract for the redraw above it and
# not one to hand a caller.
export orthonormal_columns
# Its documented failure is public with it: a caller that catches this widens the element type,
# and a bare `ErrorException` cannot be caught without also catching everything else.
export OrthonormalizationFailure
include("manifolds/abstract_manifold.jl")
include("manifolds/stiefel_manifold.jl")
include("manifolds/grassmann_manifold.jl")
include("manifolds/symplectic_stiefel_manifold.jl")
include("manifolds/biorthogonal_manifold.jl")

export SkewSymMatrix, SymmetricMatrix, StrictlyLowerTriangular, StrictlyUpperTriangular
export AbstractTriangular, StiefelProjection
include("special_matrices/skew_symmetric.jl")
include("special_matrices/symmetric.jl")
include("special_matrices/stiefel_projection.jl")
include("special_matrices/triangular.jl")
include("special_matrices/lower_triangular.jl")
include("special_matrices/upper_triangular.jl")
include("special_matrices/vector_storage_matrix.jl")

export StiefelLieAlgHorMatrix, GrassmannLieAlgHorMatrix, SymplecticLieAlgHorMatrix,
       BiorthogonalLieAlgHorMatrix, AbstractLieAlgHorMatrix
include("lie_algebras/abstract_lie_algebra_horizontal.jl")
include("lie_algebras/stiefel_lie_algebra_horizontal.jl")
include("lie_algebras/grassmann_lie_algebra_horizontal.jl")
include("lie_algebras/symplectic_lie_algebra_horizontal.jl")
include("lie_algebras/biorthogonal_lie_algebra_horizontal.jl")
# The method families the lifts share, written once over the block tuple; the file needs the
# concrete types, so it is included after them.
include("lie_algebras/lift_families.jl")
include("lie_algebras/stiefel_projection.jl")

# The `zeros` and `rand` chain over all of the types above.
include("allocators.jl")

# `*`, `+` and `-` on the types above, once all of them and `Sfac` exist. They define no type and
# export nothing; the file's head says what each of them returns and why.
include("ambiguities.jl")

# The leaf protocol, once `Manifold`, `VectorStorageMatrix` and `AbstractLieAlgHorMatrix` all exist.
include("parameter_protocol.jl")

# The whole global-section interface is public. Everything a caller needs in order to take one
# optimizer step by hand — build the section, lift a gradient into `𝔤ʰᵒʳ`, transport the section
# along the step, and evaluate it at the distinct element — is here, and a package that walks a
# parameter tree itself (as `GeometricMachineLearning` does for a neural network) needs all of it.
export GlobalSection, global_section, global_rep
export apply_section, apply_section!, update_section!
include("global_sections/global_sections.jl")
include("global_sections/omega_functions.jl")
include("global_sections/biorthogonal_sections.jl")

# The retraction interface, likewise: `Geodesic` and `Cayley` are what a caller passes as
# `retraction = …`, and `geodesic`/`cayley`/`retraction` are what applies one.
export AbstractRetraction, Geodesic, Cayley
export geodesic, cayley, retraction
# The exponential algorithms are what a caller passes to `Geodesic(…)` to choose how the exponential
# is evaluated, so they are public. They are not exported: a caller imports the one it uses.
public ScaledSquaring, NativePade, AugmentedPade, ProjectedSkew, TaylorSeries
include("retractions/exponential_algorithms.jl")
include("retractions/modified_exponential.jl")
include("retractions/exponential_kernels.jl")
include("retractions/retraction_types.jl")
include("retractions/retractions.jl")
include("retractions/retraction_workspace.jl")
include("retractions/biorthogonal_retractions.jl")

# The Cayley retraction of a Stiefel or Grassmann tangent vector without a global section, and the
# three vector transports along it: `O(Mk²)` per step, and no `M × M` array.
export cayley_direct, cayley_direct!, DirectCayleyWorkspace
export AbstractVectorTransport, ProjectionTransport, RotationTransport,
       DifferentiatedCayleyTransport
export transport, transport!
include("retractions/direct_cayley.jl")
include("retractions/vector_transport.jl")

# The geometry interface and representations of the solve core, included after the geometry half
# and before `optimizer_methods.jl` (where `GradientMethod` types its `representation` field).
public Representation, Lift, Ambient
include("optimization/geometry.jl")
include("optimization/section_geometry.jl")
include("optimization/symplectic_ambient_geometry.jl")

export Optimizer,
       OptimizerProblem,
       OptimizerMethod,
       OptimizerSolution,
       OptimizerState,
       NewtonState,
       HessianAutodiff
export EventLog, PhaseTimer, NoStepObserver, observe_optimizer_phase, step_observer

import SimpleSolvers: solve!, solve
# `Newton`, `BFGS`, `DFP` and `LBFGS` are the optimizer methods, and `BFGSState`/`DFPState` and
# `LBFGSState` are the states that go with them -- as `GradientState`, `MomentumState` and
# `AdamState` are exported with the first-order methods further down, and `NewtonState` above.
# `OptimizerMethod`, their common supertype, is exported above so that a caller can dispatch on "any
# method". `DFPState` is an alias for `BFGSState`. Only the *caches* stay internal, for every method alike: they are
# `solver_step!` scratch, and nothing outside a step should be reading one.
export solve!, solve, Newton, BFGS, DFP, LBFGS, BFGSState, DFPState, LBFGSState
# The two opt-in modifications of `Newton` in a solve of an `OptimizationProblem`.
public GradientRegularization, SpectralModification
public value, gradient
# What `solve!` returns, and the status a caller reads off it. Its accessors `solution`, `status` and
# `trace` stay internal.
public OptimizerResult, OptimizerStatus

include("optimizer_solution.jl")
include("optimizers/optimizer_problems.jl")
include("optimizers/optimizer_methods.jl")

include("optimizers/optimizer_state.jl")
include("optimizers/optimizer_cache.jl")
include("optimizers/optimizer_observer.jl")
include("optimizers/descent_direction.jl")
include("optimizers/optimizer_status.jl")
include("optimizers/optimizer_result.jl")
include("optimizers/iterative_hessians/iterative_hessians.jl")
include("optimizers/newton_optimizer/newton_optimizer_cache.jl")
include("optimizers/newton_optimizer/newton_optimizer_state.jl")

include("optimizers/linesearch_problem.jl")
include("optimizers/decaying_static.jl")

include("optimizers/iterative_hessians/bfgs/bfgs_state.jl")
include("optimizers/iterative_hessians/dfp/dfp_state.jl")

include("optimizers/iterative_hessians/quasi_newton_cache.jl")
include("optimizers/iterative_hessians/lbfgs/lbfgs_state.jl")

include("utils.jl")

include("optimizers/optimizer.jl")

include("optimizers/named_tuple_wrapper.jl")

export GradientMethod, GradientState
export MomentumMethod, MomentumState
export Adam, AdamState, ScalarMomentAdam, ScalarMomentAdamState
# `AdamWithEuclideanDecay` shares `Adam`'s cache and state, so there is no state to export
# alongside it
export AdamWithEuclideanDecay
export CompositeMethod
# The methods that step a `StiefelManifold` in its tangent space, and their states
export DirectMomentum, DirectMomentumState
export DirectScalarMomentAdam, DirectScalarMomentAdamState
export FactoredStiefelAdam, FactoredStiefelAdamState

include("manifold_optimizers/gradient_optimizer.jl")
include("manifold_optimizers/momentum_optimizer.jl")
include("manifold_optimizers/adam_optimizer.jl")
include("manifold_optimizers/scalar_moment_adam_optimizer.jl")
include("manifold_optimizers/adam_with_euclidean_decay_optimizer.jl")
include("manifold_optimizers/direct_momentum_optimizer.jl")
include("manifold_optimizers/direct_scalar_moment_adam_optimizer.jl")
include("manifold_optimizers/factored_stiefel_adam_optimizer.jl")

# The training step: one step per minibatch, with a gradient the caller computed and a fixed or
# scheduled step size. `step_size`, `default_step_size` and `epoch_number` are how that step size
# and the stored epoch index are read and chosen.
export TrainingOptimizer, optimization_step!
public PrecomputedGradient, step_size, default_step_size, epoch_number
include("optimizers/training_optimizer.jl")

# The training optimizer of `CompositeMethod`, which needs everything above.
include("optimizers/composite_method.jl")

# The solve core: a problem of functions with parameters, one state with a valid value and gradient, one
# step under `solve!` and under a caller's loop, and one status with a return code.
export OptimizationProblem, init
export ParameterLeastSquaresProblem, HeldOutStopping
export RiemannianTrustRegion
public OptimizationOptions, OptimizationStatus, OptimizationSolver, step!!
public refresh!
public ParameterLeastSquaresSolver, reset!
public ReturnCode, SUCCESS, STALLED, MAXITERS, NONFINITE, LINESEARCH_FAILED
# The proximal gradient method, its nonsmooth terms, and the functions that a term of a caller extends.
export ProximalGradient
public ProximalTerm, RowNormSum, AbsoluteSum
public term_value, prox!, prox_jacobian!, is_rotation_invariant
include("optimization/problem.jl")
include("optimization/options.jl")
include("optimization/linefunction.jl")
include("optimization/gradient.jl")
include("optimization/first_order.jl")
include("optimization/quasi_newton.jl")
include("optimization/newton.jl")
include("optimization/trust_region.jl")
include("optimization/solver.jl")
include("optimization/proximal_gradient.jl")
include("optimization/heldout.jl")
include("optimization/least_squares.jl")

# The training loop on the solve core: the rules and the schedules of its step size, the step, and the
# state that a caller saves and restores.
export LinearDecay, StochasticPolyak, StochasticArmijo
public export_state, import_state!!
include("optimization/step_rules.jl")
include("optimization/schedules.jl")
include("optimization/training.jl")
include("optimization/training_state.jl")

# The checks of a gradient, a retraction and a Hessian-vector product against difference quotients.
public check_gradient, check_retraction, check_hvp
public OrderCheck, RetractionCheck, HVPCheck
include("optimization/checkers.jl")

# Register parameter types with `NeuralNetworkParameters.load` so deserialisation rebuilds each type
# without a prototype. The registry lives in `NeuralNetworkParameters`, not its HDF5 extension, so
# registration runs with no HDF5 dependency or load cost.
function __init__()
    register_parameter_type!("StiefelManifold", (S, md) -> StiefelManifold(_dense(S)))
    register_parameter_type!("GrassmannManifold", (S, md) -> GrassmannManifold(_dense(S)))
    register_parameter_type!(
        "SymplecticStiefelManifold", (S, md) -> SymplecticStiefelManifold(_dense(S)))
    register_parameter_type!(
        "BiorthogonalManifold", (S, md) -> BiorthogonalManifold(_dense(S)))
    register_parameter_type!("SymmetricMatrix", (S, md) -> SymmetricMatrix(_vector(S, md)...))
    register_parameter_type!("SkewSymMatrix", (S, md) -> SkewSymMatrix(_vector(S, md)...))
    lower = (S, md) -> StrictlyLowerTriangular(_vector(S, md)...)
    upper = (S, md) -> StrictlyUpperTriangular(_vector(S, md)...)
    register_parameter_type!("StrictlyLowerTriangular", lower)
    register_parameter_type!("StrictlyUpperTriangular", upper)
    # The names the two types had before 0.9, which a file written then carries as its leaf's tag.
    register_parameter_type!("LowerTriangular", lower)
    register_parameter_type!("UpperTriangular", upper)
    # These two index positionally where the ones above go by name, because they can: the older layout
    # covered five types and never a lift, so their `storage` is only ever the `Tuple` this protocol
    # wrote, in the order `parent` returned. A `NamedTuple` from that layout records no key order, so
    # anything that might meet one has to reach for a field name.
    register_parameter_type!("StiefelLieAlgHorMatrix",
        (S, md) -> StiefelLieAlgHorMatrix(S[1], S[2], md.N, md.n))
    register_parameter_type!("GrassmannLieAlgHorMatrix",
        (S, md) -> GrassmannLieAlgHorMatrix(S[1], md.N, md.n))
    register_parameter_type!("SymplecticLieAlgHorMatrix",
        (S, md) -> SymplecticLieAlgHorMatrix(S[1], S[2], S[3], S[4], md.N, md.n))
    register_parameter_type!("BiorthogonalLieAlgHorMatrix",
        (S, md) -> BiorthogonalLieAlgHorMatrix(S[1], S[2], S[3], md.N, md.n))
end

end
