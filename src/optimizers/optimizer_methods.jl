"""
    OptimizerMethod <: SolverMethod

The `OptimizerMethod` is used in [`Optimizer`](@ref) and determines the algorithm that is used.
"""
abstract type OptimizerMethod <: SolverMethod end

"""
    QuasiNewtonOptimizerMethod <: OptimizerMethod

Includes [`BFGS`](@ref), [`LBFGS`](@ref) and [`DFP`](@ref).
"""
abstract type QuasiNewtonOptimizerMethod <: OptimizerMethod end

# The defaults of the methods below, collected here so that each one is defined before the
# constructor that uses it as a keyword default. They are written as `Float64` literals so that
# `T(1.0e-3)` is `1.0f-3` for `T = Float32` rather than `Float64(1.0e-3)` rounded twice.
const DEFAULT_MOMENTUM_α = 0.01

const DEFAULT_LEARNING_RATE = 1.0e-3

# the default of [loshchilov2019decoupled](@cite) and of `torch.optim.AdamW`
const DEFAULT_WEIGHT_DECAY = 1.0e-2

@doc raw"""
    GradientRegularization(; H)

The `modification` of [`Newton`](@ref) that solves
``(\nabla^2f(x) + \lambda{}I)s = -\nabla{}f(x)`` with ``\lambda = \sqrt{H\|\nabla{}f(x)\|_2}`` and takes
the unit step, without a line search [mishchenko2023regularized, doikov2024superuniversal](@cite).

`H` is fixed during a solve and has no default, because it scales with the objective: for a convex `f`
with bounded sublevel sets whose Hessian has the Lipschitz constant ``L``, the method converges globally
for ``H \geq L/2``. An `H` that is not positive and finite, in its own type or in the element type of the
iterate, raises an `ArgumentError`, and so does a `Bool`. An integer is converted to floating point.
"""
struct GradientRegularization{T <: AbstractFloat}
    H::T
    function GradientRegularization{T}(H) where {T <: AbstractFloat}
        isconcretetype(T) || throw(ArgumentError(
            "the element type of `GradientRegularization` is a concrete `AbstractFloat`, not $T"))
        H isa Real && !(H isa Bool) || throw(ArgumentError(
            "`H` of a `GradientRegularization` is a positive real number, not $(repr(H))"))
        h = convert(T, H)
        isfinite(h) && h > 0 || throw(ArgumentError(
            "`H` of a `GradientRegularization` is positive and finite in $T, got $H"))
        new{T}(h)
    end
end
function GradientRegularization(; H)
    T = H isa Real ? typeof(float(H)) : Float64
    GradientRegularization{T}(H)
end

@doc raw"""
    SpectralModification()

The `modification` of [`Newton`](@ref) that replaces each eigenvalue ``\lambda_i`` of the Hessian by
``\max(|\lambda_i|, \sqrt{\varepsilon}\max_j|\lambda_j|)`` with the machine epsilon ``\varepsilon`` of the
element type. The modified Hessian is positive definite, so the direction descends also where the Hessian
is indefinite. A zero Hessian gives the direction ``-\nabla{}f(x)``.

It runs in `Float32` and `Float64` only, the element types of the eigenvalue decomposition of LAPACK.
"""
struct SpectralModification end

@doc raw"""
    Newton(; linesearch = nothing, modification = nothing)

Newton's method: the direction solves ``\nabla^2f(x)\delta = -\nabla{}f(x)`` with the exact Hessian.

Unlike [`BFGS`](@ref) and [`DFP`](@ref) this needs no approximation to build up, so it converges in
few iterations, but it also inherits the Hessian's indefiniteness: where ``\nabla^2f`` is not positive
definite the direction can ascend, and the steepest-descent direction then replaces it.

Runs on an `AbstractVector` and on nothing else. The exact Hessian is what makes it Newton's method:
a bare [`Manifold`](@ref) has no Riemannian Hessian to build, and for a
[`NeuralNetworkParameters.NetworkParameters`](@extref) the Hessian is not built over the flattening.

# In a solve of an `OptimizationProblem`

The start is an `AbstractVector` on the host. The Hessian is evaluated once per step, at the iterate: by
the keyword `hessian` of the [`OptimizationProblem`](@ref) where it has one, and by `AutoForwardDiff`
otherwise. Without a `hessian`, `f` must accept dual numbers, also where the problem has a `gradient`. Where
the Hessian of a step is not finite, the solve ends with [`GeometricOptimizers.NONFINITE`](@ref); a solve
whose start meets the gradient test takes no step and ends with [`GeometricOptimizers.SUCCESS`](@ref).

`modification` selects the direction:

- `nothing`: the solution of the Newton equation where it descends, ``\nabla{}f(x)^T\delta < 0``, and
  ``-\nabla{}f(x)`` elsewhere, as for a singular Hessian. An indefinite Hessian whose solution descends
  keeps it.
- [`GeometricOptimizers.SpectralModification`](@ref)`()`: the Hessian with the absolute values of its
  eigenvalues, bounded away from zero.
- [`GeometricOptimizers.GradientRegularization`](@ref)`(; H)`: the Hessian shifted by
  ``\sqrt{H\|\nabla{}f(x)\|_2}``, and the unit step. Where the shifted Hessian is not positive definite,
  or the value at the unit step is above ``f(x) + 4\varepsilon|f(x)|``, the assumptions of the method do
  not hold; the solve then ends with [`GeometricOptimizers.LINESEARCH_FAILED`](@ref) at the iterate.

For a strongly convex `f` with a Lipschitz continuous Hessian, the first two converge locally
quadratically where the line search accepts the unit step, the second one only where no eigenvalue is
raised to its lower bound, and the third one superlinearly with the order 3/2. For a convex `f` with
bounded sublevel sets whose Hessian has the Lipschitz constant ``2H``, the third one converges globally
with ``f(x_k) - \min f = O(1/k^2)`` [mishchenko2023regularized](@cite).

`linesearch` is a line search of GeometricSolvers, whose numbers the solve converts to the element type of
its iterate, and `nothing` stands for `StrongWolfe(; approximate = true)`. Any other object raises an
`ArgumentError`, and so does a line search beside a `GradientRegularization`, which takes none.

# In an `Optimizer`

[`SimpleSolvers.HessianAutodiff`](@extref) supplies the Hessian, and [`ensure_descent!`](@ref) replaces a
direction that does not descend. [`Optimizer`](@ref) takes a line search of its own, so it refuses a
`Newton` that holds either option. It rejects a manifold point or a parameter set at construction, as
[`OptimizerState`](@ref) does; [`BFGS`](@ref) and [`DFP`](@ref) take all three.
"""
struct Newton{
    L <: Union{Nothing, GeometricSolvers.LineSearch},
    M <: Union{Nothing, GradientRegularization, SpectralModification}
} <: OptimizerMethod
    linesearch::L
    modification::M
    function Newton(; linesearch = nothing, modification = nothing)
        _check_core_linesearch(linesearch)
        modification isa Union{Nothing, GradientRegularization, SpectralModification} ||
            throw(ArgumentError(
                "`modification` is a `GradientRegularization(; H)` or a " *
                "`SpectralModification()`, not a $(typeof(modification))"))
        modification isa GradientRegularization && linesearch !== nothing &&
            throw(ArgumentError(
                "a `Newton` with a `GradientRegularization` takes the unit step and no " *
                "`linesearch`, got $linesearch"))
        new{typeof(linesearch), typeof(modification)}(linesearch, modification)
    end
end

function Hessian(::Newton, ForOBJ::Union{Callable, OptimizerProblem}, x::AbstractVector)
    HessianAutodiff(ForOBJ, x)
end
HessianAutodiff(F::OptimizerProblem, x) = HessianAutodiff(F.F, x)

@doc raw"""
    DFP(; linesearch = nothing, representation = nothing)

The Davidon–Fletcher–Powell method, from [nocedal2006numerical](@cite): the direction is
``-Q\nabla{}f(x)`` for an approximate *inverse* Hessian ``Q``, updated from the secant pair
``\delta = x^{(k)} - x^{(k-1)}``, ``\gamma = \nabla{}f^{(k)} - \nabla{}f^{(k-1)}`` by
```math
Q \gets Q - \frac{Q\gamma\gamma^TQ}{\gamma^TQ\gamma} + \frac{\delta\delta^T}{\delta^T\gamma}
```
(equation 6.15 there). Its state is [`BFGSState`](@ref), under the alias [`DFPState`](@ref), and the
update itself lives in [`QuasiNewtonCache`](@ref), which symmetrizes ``Q\gamma\gamma^TQ`` explicitly and
skips the update when the secant pair fails [`curvature_is_usable`](@ref).

[`BFGS`](@ref) is the default `algorithm` of [`Optimizer`](@ref). `DFP` is here because it is
the other classical member of the family and because the two differ in exactly the way that shows
what the line search is doing: DFP's direction is systematically *under*-scaled, so it wants a
median ``\alpha`` well above 1 and is starved by a search that cannot exceed it. See
[`default_linesearch`](@ref): `DFP` converges under the default expanding `Backtracking`, and the
note there says which `c₂` to pass with `StrongWolfe`.

Like every [`OptimizerMethod`](@ref) it only produces a direction, and how far the optimizer travels
along it is the line search's business.

# In a solve of an [`OptimizationProblem`](@ref)

`linesearch` is `Static`, `Backtracking`, `Bisection` or `StrongWolfe` of GeometricSolvers, whose
numbers the solve converts to the element type of its iterate. `nothing` stands for
`StrongWolfe(; c₂ = 0.1, approximate = true)`. The step ``-\nabla{}f`` and the directions of `DFP` can
be much too short, and the small `c₂` makes the search lengthen them.

`representation` is `nothing` or [`GeometricOptimizers.Lift`](@ref) on a manifold, because ``Q`` needs
coordinates. A start that holds a manifold with [`GeometricOptimizers.Ambient`](@ref) raises an
`ArgumentError`.

The secant pairs, the memory, the restart and the test that keeps ``Q`` follow the rules of
[`BFGS`](@ref), and the update also needs ``\gamma^TQ\gamma > 0``. On a
[`SymplecticStiefelManifold`](@ref) and a [`BiorthogonalManifold`](@ref), ``\gamma`` is a difference of
derivatives, ``Q`` starts from the inverse ``M^{-1}`` of the metric, and a pair that fails the curvature
test or the cautious test resets ``Q``. The transport changes the inner product there, and with `Cayley`
the Wolfe conditions do not imply ``\delta^T\gamma > 0``. The path depends on the section only where
round-off in ``Q`` resets it. The docstring of `BFGS` has the details, and the manual page
[Optimization Problems](@ref) derives the formulas.

[`Optimizer`](@ref) takes a line search of its own and no `representation`, so it refuses a `DFP` that
holds either.

```jldoctest; setup = :(using GeometricOptimizers)
julia> prob = OptimizationProblem((x, p) -> (x[1] - 1)^2 + 10 * (x[2] + 2)^2);

julia> x, status = solve(prob, [0.0, 0.0], DFP());

julia> status.code, round.(x; digits = 4)
(GeometricSolvers.SUCCESS, [1.0, -2.0])

julia> distance = OptimizationProblem((Y, C) -> sum(abs2, Y .- C) / 2);

julia> Y₀ = BiorthogonalManifold([1.0 1.0; 0.0 1.0]);

julia> Y, status = solve(distance, Y₀, DFP(), [2.0 1.0; 0.0 1.0]);

julia> status.code, round(status.f; digits = 4)
(GeometricSolvers.SUCCESS, 0.0919)
```
"""
struct DFP{
    L <: Union{Nothing, GeometricSolvers.LineSearch},
    R <: Union{Nothing, Representation}
} <: QuasiNewtonOptimizerMethod
    linesearch::L
    representation::R

    function DFP(; linesearch = nothing, representation = nothing)
        _check_core_linesearch(linesearch)
        _check_core_representation(representation)
        new{typeof(linesearch), typeof(representation)}(linesearch, representation)
    end
end

@doc raw"""
    BFGS(; linesearch = nothing, representation = nothing)

The Broyden–Fletcher–Goldfarb–Shanno method, from [nocedal2006numerical](@cite), and the default
`algorithm` of [`Optimizer`](@ref). The direction is ``-Q\nabla{}f(x)`` for an approximate *inverse*
Hessian ``Q``, updated from the secant pair ``\delta = x^{(k)} - x^{(k-1)}``,
``\gamma = \nabla{}f^{(k)} - \nabla{}f^{(k-1)}`` by
```math
Q \gets Q - \frac{\delta\gamma^TQ + Q\gamma\delta^T
    - \left(1 + \frac{\gamma^TQ\gamma}{\delta^T\gamma}\right)\delta\delta^T}{\delta^T\gamma}
```
Its state is [`BFGSState`](@ref) and the update itself lives in [`QuasiNewtonCache`](@ref), which skips the
update when the secant pair fails [`curvature_is_usable`](@ref) — the condition that keeps ``Q``
positive definite. [`restart!(::BFGSState)`](@ref) discards ``Q`` when a line search reports that it
could not decrease the merit.

Unlike [`Newton`](@ref) this builds its curvature up over the iterations rather than evaluating a
Hessian, so it takes more of them; unlike [`DFP`](@ref) it produces a direction already scaled like
a Newton step, and accepts ``\alpha = 1`` on most of them. Both run on an `AbstractVector`, a
`NamedTuple` of parameters and a bare `Manifold` alike: ``Q`` is sized by the *intrinsic* dimension
and the secant pair is taken in the horizontal lift, so nothing in the update needs a vector-valued
point.

Like every [`OptimizerMethod`](@ref) it only produces a direction, and how far the optimizer travels
along it is the line search's business.

# In a solve of an [`OptimizationProblem`](@ref)

`linesearch` is `Static`, `Backtracking`, `Bisection` or `StrongWolfe` of GeometricSolvers, whose
numbers the solve converts to the element type of its iterate. `nothing` stands for
`StrongWolfe(; approximate = true)`.

`representation` is `nothing` or [`GeometricOptimizers.Lift`](@ref) on a manifold, because ``Q`` needs
coordinates. A start that holds a manifold with [`GeometricOptimizers.Ambient`](@ref) raises an
`ArgumentError`. In exact arithmetic the iterates on a [`StiefelManifold`](@ref) and a
[`GrassmannManifold`](@ref) do not depend on the section.

- The first step is ``-\nabla{}f``, with ``Q = I``. The solve holds one ``d\times{}d`` matrix for ``d``
  intrinsic coordinates.
- A pair is used only where ``\delta^T\gamma > 10^{-8}\|\delta\|\|\gamma\|``.
- ``Q`` stays where ``g^TQg \geq \epsilon\|Q\|_F\|g\|^2``, with ``g = \nabla{}f`` and the machine
  precision ``\epsilon``. Below that bound round-off can decide the direction, and the step sets
  ``Q = I`` and uses ``-\nabla{}f``. The next pair in use then updates ``\theta{}I`` in place of ``I``,
  with ``\theta = \delta^T\gamma / \gamma^T\gamma``. A zero gradient keeps ``Q``.
- Where a line search along another direction than ``-\nabla{}f`` fails, ``Q`` becomes ``I`` and the step
  searches once more, along ``-\nabla{}f``.
- A change of a manifold leaf of the iterate by the caller resets ``Q``. A change of the parameters
  by [`GeometricOptimizers.step!!`](@ref) does not.

On a [`SymplecticStiefelManifold`](@ref) and a [`BiorthogonalManifold`](@ref), also for one leaf of a
tree, the matrix ``M`` of the metric in the coordinates is not ``I``. These rules differ there:

- ``\gamma`` is the difference of the derivatives with respect to the coordinates, and ``g`` in the test of
  ``Q`` is the derivative too.
- ``M^{-1}`` at the start of the step of the first pair in use takes the place of ``I``, and
  ``\theta = \delta^T\gamma / \gamma^TM^{-1}\gamma``. Until that pair the direction is ``-\nabla{}f``.
- A pair needs ``\delta^T\gamma > 10^{-8}\|\delta\|\sqrt{\gamma^TM^{-1}\gamma}`` and the cautious test
  ``\delta^T\gamma \geq 10^{-4}\|\mathrm{grad} f(x_k)\|\|\delta\|^2``, with the norms in the metric. A pair
  that fails one of them resets ``Q``, and the next step is ``-\nabla{}f``. The next pair in use then
  updates ``M^{-1}`` without ``\theta``.
- The transport changes the inner product, and the theorem of [huang2018riemannian](@cite) assumes that
  it does not. With `Cayley` the Wolfe conditions do not imply ``\delta^T\gamma > 0``, because
  ``\delta^T\gamma`` is not the change of the slope along the curve.
- The iterates do not depend on the section, except where the test of ``Q`` against round-off resets
  ``Q``, because it reads the stored entries.

The manual page [Optimization Problems](@ref) derives the formulas.

[`Optimizer`](@ref) takes a line search of its own and no `representation`, so it refuses a `BFGS` that
holds either.

```jldoctest; setup = :(using GeometricOptimizers)
julia> prob = OptimizationProblem((x, p) -> (x[1] - 1)^2 + 10 * (x[2] + 2)^2);

julia> x, status = solve(prob, [0.0, 0.0], BFGS());

julia> status.code, round.(x; digits = 4)
(GeometricSolvers.SUCCESS, [1.0, -2.0])

julia> distance = OptimizationProblem((U, C) -> sum(abs2, U .- C) / 2);

julia> U₀ = SymplecticStiefelManifold([1.0 2.0; 0.0 1.0]);

julia> U, status = solve(distance, U₀, BFGS(), [2.0 2.0; 0.0 1.0]);

julia> status.code, round(status.f; digits = 4)
(GeometricSolvers.SUCCESS, 0.0578)
```
"""
struct BFGS{
    L <: Union{Nothing, GeometricSolvers.LineSearch},
    R <: Union{Nothing, Representation}
} <: QuasiNewtonOptimizerMethod
    linesearch::L
    representation::R

    function BFGS(; linesearch = nothing, representation = nothing)
        _check_core_linesearch(linesearch)
        _check_core_representation(representation)
        new{typeof(linesearch), typeof(representation)}(linesearch, representation)
    end
end

@doc raw"""
    LBFGS(; memory = 10, initial = :scaled, linesearch = nothing, representation = nothing)

Limited-memory [`BFGS`](@ref) [nocedal2006numerical; Section 7.2](@cite). It runs in the framework
and the coordinates of `BFGS`: the same gradient [`GeometricOptimizers.gradient_rep!`](@ref), the same
secant pairs ``(\delta, \gamma)`` in the flattened coordinates of the lift, the same
[`curvature_is_usable`](@ref) test that skips a pair, the same line search, retraction and restart.
The one difference is that the inverse Hessian ``Q`` is never formed: the direction ``-Q\nabla{}f``
comes from the two-loop recursion (Algorithm 7.4 there) over the last `memory` pairs, applied to an
initial matrix ``H_0``. Its state is [`LBFGSState`](@ref).

# Memory

On parameters whose lift has ``d`` free entries, dense `BFGS` holds ``Q`` and five ``d\times{}d``
scratch matrices, ``6d^2`` numbers. `LBFGS` holds `memory` pairs of flat vectors and two more
vectors of length ``d``, ``(2\,\mathtt{memory} + 2)d`` numbers, and ``7d`` more for the
conjugate-gradient solve below where the metric is not the identity, besides the iterates, the
gradients and the sections every method holds. For ``d = 4\cdot10^5`` and `memory = 10` that is
``8.8\cdot10^6`` numbers (70 MB in `Float64`), against ``1.6\cdot10^{11}`` (1.3 TB) for ``Q``
alone.

# The initial matrix

``H_0 = \theta{}M^{-1}``, where ``M`` is the Gram matrix of the metric in the coordinates of the
lift; see [`GeometricOptimizers._metric_inverse!`](@ref). ``M^{-1}`` is where `BFGS` starts ``Q``
and puts it back at a restart. It is the identity on a vector space, a [`StiefelManifold`](@ref) and
a [`GrassmannManifold`](@ref). On a [`SymplecticStiefelManifold`](@ref) and a
[`BiorthogonalManifold`](@ref) it depends on the section, and it is applied by the
conjugate-gradient method with [`GeometricOptimizers._metric_apply!`](@ref), so ``M`` is not
formed either.

- `initial = :scaled`, the default: ``\theta = \delta^T\gamma/(\gamma^TM^{-1}\gamma)`` from the
  newest pair, the choice (7.20) of [nocedal2006numerical](@cite) in the metric, and ``\theta = 1``
  before the first pair, with ``M`` at the section of the current iterate.
- `initial = :bfgs`: ``\theta = 1`` and ``M`` at the section of the start of the solve or of the
  last restart, so ``H_0`` is the initial ``Q`` of `BFGS`. With `memory` at least the number of
  accepted pairs, `LBFGS` then takes the iterates of `BFGS`, up to round-off. On the vector spaces,
  the Stiefel and the Grassmann manifold ``H_0`` is the identity.

The section matters only where ``M`` depends on it. ``M`` at the start is what `BFGS` corrects with
every update of ``Q``, and a few pairs cannot. On the problem of
`test/integration/biorthogonal_optimizer_tests.jl`, over the seeds 1 to 4 of the global random
number generator, from which `global_section` draws, `LBFGS(; memory = 10)` converges in 305 to 336
iterations with `Geodesic` and in 253 to 284 with `Cayley`, `BFGS` in 222 to 223 and in 275, and
`LBFGS(; memory = 10, initial = :bfgs)` in 2449 to 2771 with `Geodesic` and not in 5000 with
`Cayley`. The counts depend on round-off, so another platform or Julia version can give others.

A pair is pushed only where [`curvature_is_usable`](@ref) holds, as `BFGS` updates ``Q`` only there;
the oldest pair is dropped when `memory` pairs are held. [`restart!(::LBFGSState)`](@ref) empties the
memory, as `restart!(::BFGSState)` resets ``Q``.

# In a solve of an [`OptimizationProblem`](@ref)

The sections above describe an [`Optimizer`](@ref). In a solve of an `OptimizationProblem`,
`linesearch` is `Static`, `Backtracking`, `Bisection` or `StrongWolfe` of GeometricSolvers, whose
numbers the solve converts to the element type of its iterate, and `nothing` stands for
`StrongWolfe(; approximate = true)`.

`representation` is [`GeometricOptimizers.Lift`](@ref), for which `nothing` stands, or
[`GeometricOptimizers.Ambient`](@ref), which holds no section. In exact arithmetic the iterates on a
[`StiefelManifold`](@ref) and a [`GrassmannManifold`](@ref) do not depend on the section, and
`Lift(; retraction = Cayley())` and
`Ambient(; metric = CanonicalMetric(), transport = RotationTransport())` give the same ones. On
`StiefelManifold`, `Lift(; retraction = Geodesic())` and `Ambient(; retraction = Geodesic())` agree in
the same way. A start that holds a [`SymplecticStiefelManifold`](@ref) or a
[`BiorthogonalManifold`](@ref) with `Ambient` raises an `ArgumentError`.

On arrays, [`StiefelManifold`](@ref) and [`GrassmannManifold`](@ref) the pairs are tangent vectors, with
the metric as their inner product, and ``M = I``. A rejected pair changes neither the memory nor
``\theta`` there. On every start, the solve holds `memory` pairs and the buffers of one more. The
curvature test, the restart and a change of the iterate or of the parameters follow the rules of
[`BFGS`](@ref), with an empty memory in place of ``Q = I``. Where the direction does not descend, the
step uses the negative gradient and the memory stays.

The keyword `preconditioner` of [`init`](@ref CommonSolve.init) and `solve` gives a symmetric positive
definite ``P`` for ``M``, on a plain array. Then ``\theta = \delta^T\gamma/(\gamma^TP^{-1}\gamma)`` with
`initial = :scaled`, and the first step is ``-P^{-1}\nabla{}f``. ``P`` belongs to the solve and not to the
method.

With `Ambient`, each accepted step transports the stored pairs to the new point. Two more rules hold
for a transport that changes the inner product, such as [`ProjectionTransport`](@ref):

- a stored pair that fails the curvature test at the new point has no effect there;
- a new pair also needs ``\delta^T\gamma \geq 10^{-4}\|\mathrm{grad} f(x_k)\|\|\delta\|^2``, the
  cautious test of [li2001global](@cite) in the Riemannian form of
  [huang2018riemannian](@cite). The constant ``10^{-4}`` is a choice of this package and not of these
  papers.

On a [`SymplecticStiefelManifold`](@ref) and a [`BiorthogonalManifold`](@ref), also for one leaf of a
tree, ``\gamma`` is a difference of derivatives, and the tests of a pair are those of `BFGS` there. A pair
that fails one of them empties the memory. The initial matrix is ``\theta{}M^{-1}``, from a closed form and
not from a linear solver:

- `initial = :scaled`: ``M`` is the metric at the iterate, and ``\theta`` comes from the newest pair as
  above, with ``M`` at the new point of that pair.
- `initial = :bfgs`: ``\theta = 1``, and ``M`` is the metric at the start of the step that gave the first
  pair after the memory was last empty. The solve holds a copy of that point. For the first pair, `BFGS`
  and `DFP` also require a finite ``\gamma^TM^{-1}\gamma > 0`` with the ``M`` at the start of its step.
  `LBFGS(; initial = :bfgs)` tests each pair with ``M`` at the new point only. The two can differ at a
  point that is so ill-conditioned that round-off decides the sign.

The iterates do not depend on the section in exact arithmetic. The transport changes the inner product,
and the theorem of [huang2018riemannian](@cite) assumes that it does not. With `Cayley` the Wolfe
conditions do not imply ``\delta^T\gamma > 0``.

The manual page [Optimization Problems](@ref) derives the formulas.

`Optimizer` takes a line search of its own and no `representation`, so it refuses an `LBFGS` that
holds either.

```jldoctest; setup = :(using GeometricOptimizers)
julia> prob = OptimizationProblem((x, p) -> (x[1] - 1)^2 + 10 * (x[2] + 2)^2);

julia> x, status = solve(prob, [0.0, 0.0], LBFGS(; memory = 5));

julia> status.code, round.(x; digits = 4)
(GeometricSolvers.SUCCESS, [1.0, -2.0])

julia> distance = OptimizationProblem((Y, C) -> sum(abs2, Y .- C) / 2);

julia> Y₀ = BiorthogonalManifold([1.0 1.0; 0.0 1.0]);

julia> Y, status = solve(distance, Y₀, LBFGS(), [2.0 1.0; 0.0 1.0]);

julia> status.code, round(status.f; digits = 4)
(GeometricSolvers.SUCCESS, 0.0919)
```
"""
struct LBFGS{
    I,
    L <: Union{Nothing, GeometricSolvers.LineSearch},
    R <: Union{Nothing, Representation}
} <: QuasiNewtonOptimizerMethod
    memory::Int
    linesearch::L
    representation::R

    # Constant propagation carries a literal `initial` into the type.
    Base.@constprop :aggressive function LBFGS(;
            memory::Integer = 10, initial::Symbol = :scaled,
            linesearch = nothing, representation = nothing)
        memory ≥ 1 || throw(ArgumentError("LBFGS needs `memory ≥ 1`, got $(memory)."))
        initial ∈ (:scaled, :bfgs) ||
            throw(ArgumentError("LBFGS takes `initial = :scaled` or `:bfgs`, got `:$(initial)`."))
        _check_core_linesearch(linesearch)
        _check_core_representation(representation)
        new{initial, typeof(linesearch), typeof(representation)}(
            memory, linesearch, representation)
    end
end

# `initial` is a type parameter, so that the method is `isbits`.
@inline function Base.getproperty(method::LBFGS{I}, name::Symbol) where {I}
    name === :initial ? I : getfield(method, name)
end
Base.propertynames(::LBFGS) = (:memory, :initial, :linesearch, :representation)

# The range checks of method coefficients on `given` converted to `T`. Where the conversion takes
# `given` out of its range, the message says so.
function _check_not_bool(name, given)
    given isa Bool && throw(ArgumentError(
        "$(name) must be a real number, not a Bool ($(given))"))
    nothing
end
function _check_unit_interval(name, ::Type{T}, given) where {T}
    _check_not_bool(name, given)
    x = T(given)
    0 ≤ x < 1 ||
        throw(ArgumentError(_range_message(
            "$(name) must satisfy 0 ≤ $(name) < 1", name, x, given)))
    nothing
end
function _check_positive(name, ::Type{T}, given) where {T}
    _check_not_bool(name, given)
    x = T(given)
    x > 0 ||
        throw(ArgumentError(_range_message("$(name) must be positive", name, x, given)))
    nothing
end
function _check_nonnegative(name, ::Type{T}, given) where {T}
    _check_not_bool(name, given)
    x = T(given)
    isfinite(x) && x ≥ 0 ||
        throw(ArgumentError(_range_message(
            "$(name) must be finite and nonnegative", name, x, given)))
    nothing
end
function _range_message(text, name, x, given)
    isequal(x, given) ? text : "$(name) = $(given) is $(x) in $(typeof(x)), and $(text)"
end

function _check_core_linesearch(linesearch)
    linesearch isa Union{Nothing, GeometricSolvers.LineSearch} || throw(ArgumentError(
        "`linesearch` is a line search of GeometricSolvers, such as " *
        "`GeometricSolvers.Backtracking()`, not a $(typeof(linesearch))"))
    nothing
end

function _check_core_representation(representation)
    representation isa Union{Nothing, Representation} || throw(ArgumentError(
        "`representation` is a `Representation` (`Lift()` or `Ambient()`), not a " *
        "$(typeof(representation))"))
    nothing
end

@doc raw"""
    GradientMethod(; linesearch = nothing, representation = nothing)

The gradient descent algorithm: the steepest descent with respect to the metric of the manifold.
The gradient it holds is [`global_rep`](@ref) of the Riemannian gradient [`rgrad`](@ref), whose
tangent vector ``\lambda(Y)BE`` is the same whatever section ``\lambda(Y)`` is used.

[`MomentumMethod`](@ref) holds the same gradient, as does [`Adam`](@ref) everywhere but on a
[`BiorthogonalManifold`](@ref) and a [`SymplecticStiefelManifold`](@ref), and [`BFGS`](@ref) and
[`DFP`](@ref) start from its direction. On a [`SymplecticStiefelManifold`](@ref) it is the descent of
the metric [`metric(::SymplecticStiefelManifold, ::AbstractMatrix, ::AbstractMatrix)`](@ref), or of a
[`CanonicalLikeMetric`](@ref) that [`GeometricOptimizers.Ambient`](@ref) holds, and the path of
`GradientMethod` does not depend on the section; see
[`GeometricOptimizers.gradient_rep!`](@ref). On a [`BiorthogonalManifold`](@ref) it is the descent of
the metric the pairs inherit from ``\mathbb{R}^{N\times2n}``, whose path does not depend on the
section either.

`linesearch` is the line search of a solve of an [`OptimizationProblem`](@ref): `Static`,
`Backtracking`, `Bisection` or `StrongWolfe` of GeometricSolvers, whose numbers the solve converts to
the element type of its iterate. `nothing` stands for `StrongWolfe(; approximate = true)`. Any other
object raises an `ArgumentError`, the line searches that this package exports from SimpleSolvers among
them.

`representation` is the [`GeometricOptimizers.Representation`](@ref) of a manifold solve of an
[`OptimizationProblem`](@ref): [`GeometricOptimizers.Lift`](@ref) or
[`GeometricOptimizers.Ambient`](@ref). `nothing` stands for `Lift()` (horizontal lifts with
[`Cayley`](@ref) retraction). `Ambient` is refused on a [`BiorthogonalManifold`](@ref). In exact
arithmetic, the iterates of `GradientMethod` do not depend on the section chosen for `Lift`, on any of
the four manifolds.

[`Optimizer`](@ref) and [`TrainingOptimizer`](@ref)`(x; …)` take a line search of their own and do not accept
a `representation`, so they refuse a `GradientMethod` that holds either.
"""
struct GradientMethod{
    L <: Union{Nothing, GeometricSolvers.LineSearch},
    R <: Union{Nothing, Representation}
} <: OptimizerMethod
    linesearch::L
    representation::R
    function GradientMethod(; linesearch = nothing, representation = nothing)
        _check_core_linesearch(linesearch)
        _check_core_representation(representation)
        new{typeof(linesearch), typeof(representation)}(linesearch, representation)
    end
end

@doc raw"""
    MomentumMethod(; α = DEFAULT_MOMENTUM_α, linesearch = nothing, representation = nothing)

The gradient descent algorithm with momentum, i.e. the *heavy ball* method. It holds the gradient
of [`GradientMethod`](@ref).

Stores the *momentum coefficient* `α` (`0 ≤ α < 1`). The momentum is accumulated as
```math
    p \gets \alpha{}p + \nabla{}L
```
and the direction is ``-p``.

`linesearch` is the line search of a solve of an [`OptimizationProblem`](@ref): `Static`,
`Backtracking`, `Bisection` or `StrongWolfe` of GeometricSolvers, whose numbers the solve converts to
the element type of its iterate. `nothing` stands for `GeometricSolvers.Backtracking(; expand = true)`.
When a searching line search rejects a momentum direction, the solve retries with steepest descent. A
step taken there restarts the momentum from `p = 0`, and a failed retry keeps `p` as it was.

`representation` is the [`GeometricOptimizers.Representation`](@ref) of a manifold solve of an
[`OptimizationProblem`](@ref): [`GeometricOptimizers.Lift`](@ref) or
[`GeometricOptimizers.Ambient`](@ref). `nothing` stands for `Lift()`. The iterates of `MomentumMethod`
do not depend on the section chosen for `Lift` in exact arithmetic, on any of the four manifolds. On
[`StiefelManifold`](@ref), [`GrassmannManifold`](@ref) and [`SymplecticStiefelManifold`](@ref),
`Lift(; retraction = Cayley())` agrees with
`Ambient(; metric = CanonicalMetric(), transport = RotationTransport())`. On `StiefelManifold` and
`SymplecticStiefelManifold`, `Lift(; retraction = Geodesic())` agrees with
`Ambient(; retraction = Geodesic())` in the same way. A [`BiorthogonalManifold`](@ref) refuses `Ambient`.
On it and on a `SymplecticStiefelManifold`, the norm of `p` in the metric can change along a step, which
nothing corrects. The direction ``-p`` can ascend; a fixed step has no guard against it.

[`Optimizer`](@ref) and [`TrainingOptimizer`](@ref)`(x; …)` take a line search of their own and do not accept
a `representation`, so they refuse a `MomentumMethod` that holds either.
"""
struct MomentumMethod{
    T,
    L <: Union{Nothing, GeometricSolvers.LineSearch},
    R <: Union{Nothing, Representation}
} <: OptimizerMethod
    α::T
    linesearch::L
    representation::R

    function MomentumMethod{T}(α, linesearch = nothing, representation = nothing) where {T}
        _check_unit_interval("α", T, α)
        _check_core_linesearch(linesearch)
        _check_core_representation(representation)
        new{T, typeof(linesearch), typeof(representation)}(T(α), linesearch, representation)
    end
end

function MomentumMethod(;
        α = DEFAULT_MOMENTUM_α, linesearch = nothing, representation = nothing)
    _check_not_bool("α", α)
    αf = float(α)
    MomentumMethod{typeof(αf)}(αf, linesearch, representation)
end

@doc raw"""
    Adam(; β₁ = 9.0e-1, β₂ = 9.9e-1, δ = 1.0e-8, linesearch = nothing, representation = nothing)

The Adam optimizer, with the defaults of the experiments in [Brantner:2023](@cite).
[kingma2014adam](@cite) and [goodfellow2016deep; Algorithm 8.7](@cite) suggest ``\beta_2 = 0.999``.
The moments below are taken of the gradient ``\nabla{}L`` of [`GradientMethod`](@ref), except on a
[`BiorthogonalManifold`](@ref) and a [`SymplecticStiefelManifold`](@ref): there they are taken of
[`GeometricOptimizers.gradient_rep!`](@ref), the derivative of the loss with respect to the stored
blocks of the lift, because an entrywise rescaling of the gradient of `GradientMethod` need not
descend there; see [The Biorthogonal Manifold](@ref "Adam on the biorthogonal manifold").

The cache consists of a first and a second moment, stored in *bias-corrected* form, i.e.
updated in the ``t``-th iteration (counted from ``t = 1``) as
```math
m_1 \gets \frac{\beta_1 - \beta_1^t}{1 - \beta_1^t}m_1 + \frac{1 - \beta_1}{1 - \beta_1^t}\nabla{}L,
```
```math
m_2 \gets \frac{\beta_2 - \beta_2^t}{1 - \beta_2^t}m_2 + \frac{1 - \beta_2}{1 - \beta_2^t}\nabla{}L\odot\nabla{}L,
```
from which the direction is computed as ``-m_1/(\sqrt{m_2} + \delta)``.

The coefficients carry no element type of the parameters: [`Optimizer`](@ref) and
[`TrainingOptimizer`](@ref) convert them once, with `change_precision`, to the element type of the
parameters they are given. `Adam()` optimizes `Float32` and `Float64` parameters alike.

!!! info "A searching line search is not the way to make this converge"
    Because the direction has magnitude ``\approx{}1`` per component whatever the gradient is,
    a step that does not shrink leaves `Adam` circling the minimiser at that distance rather
    than settling on it. A *searching* line search does not fix that — it picks each step from
    the merit and has no reason to drive the sequence to zero — it only sets the length of each
    step: on the two-sphere problem of `test/integration/manifold_linesearch_tests.jl` the searching
    options need 251–331 iterations where [`GradientMethod`](@ref) and [`MomentumMethod`](@ref)
    need 9–64. [`DecayingStatic`](@ref) is the setting under which `Adam` terminates on a
    criterion by construction, because its schedule drives the step to zero itself.

!!! info "The learning rate is not stored here"
    `Adam` only produces a direction, of magnitude ``\approx{}1`` per component; the learning
    rate ``\eta`` is the line search's `α`, i.e. it is passed as `linesearch = η` or
    `linesearch = Static(η)`, and [`default_linesearch`](@ref) is the default. `β₁`, `β₂` and `δ`
    are keyword arguments, so that a positional `Adam(1e-3)` meant as a learning rate fails instead
    of setting `β₁`.

!!! warning "On a manifold, the iterates depend on the section"
    The moments are taken of the lift in ``\mathfrak{g}^\mathrm{hor}``, and the section
    ``\lambda(Y)`` that defines the lift is unique only up to ``\lambda\mapsto\lambda{}h`` with ``h``
    in the isotropy group, under which the lift goes to ``h^{-1}Bh``, and the derivative `Adam` holds
    on a [`BiorthogonalManifold`](@ref) and a [`SymplecticStiefelManifold`](@ref) to
    ``h^TBh^{-T}``. ``m_1`` transforms the same way,
    but the entrywise ``\nabla{}L\odot\nabla{}L``, ``\sqrt{m_2}`` and the division do not, so the
    direction and the path depend on the section. This holds on every manifold of this package,
    where those of [`GradientMethod`](@ref) and [`MomentumMethod`](@ref) at a fixed step size do
    not. Only an ``h`` that permutes coordinates and flips their signs leaves `Adam` alone, which is
    all a Stiefel point with at most one complementary column (``N - n \leq 1``) admits; a
    full-width point of the [`SymplecticStiefelManifold`](@ref) (``n = N``) has an empty
    completion and a trivial isotropy group. On a
    Grassmann point the isotropy group also rotates the representative, ``Y\mapsto{}YQ``, and for
    ``n \geq 2`` that moves `Adam` for ``N - n = 1`` too; for ``n = 1`` the rotation is a sign
    (`scripts/adam_section_exceptions.jl`). On a [`StiefelManifold`](@ref) and a
    [`GrassmannManifold`](@ref),
    [`global_section`](@ref) draws the completion at random from the global RNG, so for
    ``N - n \geq 2`` the iterates of `Adam` depend on that draw (issue #223). On a
    `SymplecticStiefelManifold` below full width, `global_section` is deterministic, but the
    iterates of `Adam` still depend on the completion it chooses and on the transported section
    (issue #230). Euclidean parameters are not affected. Which
    section `Adam` should take is open; [Weights on Manifolds](@ref) has the measurement on the
    Stiefel manifold.

In a solve of an [`OptimizationProblem`](@ref), `linesearch = nothing` stands for
`GeometricSolvers.Static(1e-3)` and `representation = nothing` stands for
[`GeometricOptimizers.Lift`](@ref)`()`. [`GeometricOptimizers.Ambient`](@ref) is refused on
manifolds with an `ArgumentError`, because entrywise second moments require lift coordinates.
[`Optimizer`](@ref) and [`TrainingOptimizer`](@ref)`(x; …)` refuse an `Adam` with non-`nothing`
`linesearch` or `representation`.
"""
struct Adam{
    T,
    L <: Union{Nothing, GeometricSolvers.LineSearch},
    R <: Union{Nothing, Representation}
} <: OptimizerMethod
    β₁::T
    β₂::T
    δ::T
    linesearch::L
    representation::R

    function Adam{T}(β₁, β₂, δ, linesearch = nothing, representation = nothing) where {T}
        _check_unit_interval("β₁", T, β₁)
        _check_unit_interval("β₂", T, β₂)
        _check_nonnegative("δ", T, δ)
        _check_core_linesearch(linesearch)
        _check_core_representation(representation)
        new{T, typeof(linesearch), typeof(representation)}(
            T(β₁), T(β₂), T(δ), linesearch, representation)
    end
end

# The defaults are `Float64` literals, so that `change_precision(Float32, Adam())` holds `0.9f0` and
# not a `Float32` rounded from a `Float32` literal.
function Adam(; β₁ = 9.0e-1, β₂ = 9.9e-1, δ = 1.0e-8,
        linesearch = nothing, representation = nothing)
    _check_not_bool("β₁", β₁)
    _check_not_bool("β₂", β₂)
    _check_not_bool("δ", δ)
    β₁, β₂, δ = promote(float(β₁), float(β₂), float(δ))
    Adam{typeof(δ)}(β₁, β₂, δ, linesearch, representation)
end

@doc raw"""
    ScalarMomentAdam(; β₁ = 9.0e-1, β₂ = 9.9e-1, δ = 1.0e-8, ambient_norm = false,
        α_max = nothing, linesearch = nothing, representation = nothing)

*Cayley ADAM*, [li2020efficient; Algorithm 2](@cite), as an experimental baseline for
[`Adam`](@ref).

The moments are stored in *bias-corrected* form, as [`Adam`](@ref)'s are, but the second one is a
**scalar**:
```math
m_1 \gets \frac{\beta_1 - \beta_1^t}{1 - \beta_1^t}m_1 + \frac{1 - \beta_1}{1 - \beta_1^t}\bar{G},
```
```math
m_2 \gets \frac{\beta_2 - \beta_2^t}{1 - \beta_2^t}m_2 + \frac{1 - \beta_2}{1 - \beta_2^t}\lVert\bar{G}\rVert^2,
```
where ``\bar{G}\in\mathfrak{g}^\mathrm{hor}`` is the gradient in the [global tangent space
representation](@ref "Global Tangent Spaces"), and the direction is
``-m_1/\sqrt{m_2 + \delta}``.

That one scalar is the entire difference from [`Adam`](@ref), and it is what the name says:
``\lVert\bar{G}\rVert^2`` is a squared gradient *norm* where Adam's ``m_2`` is a squared *gradient*,
so the second moment carries no direction and the method assigns one adaptive learning rate to the
whole matrix instead of one per coordinate. That is a reproduction of a published algorithm, and
which of it and [`Adam`](@ref) reaches a lower loss depends on the objective, the step size and the
number of steps.

Under [`Optimizer`](@ref) and [`TrainingOptimizer`](@ref)`(x; …)`, only a single `StiefelManifold{T}`
solution is supported; ordinary arrays, `NamedTuple`s, Grassmann solutions and mixed parameter trees
throw a `MethodError`. As for [`Adam`](@ref), the coefficients carry no element type of the
parameters, and [`Optimizer`](@ref) converts them.

!!! info "The Cayley transform is the retraction here, and it is exact"
    The source's lines 12–14 approximate the Cayley transform with two fixed-point iterations, and
    its line 11 caps the step length to keep that iteration contractive. Neither is ported: this
    package retracts exactly — [`Cayley`](@ref), the default, evaluates the transform through the
    Sherman-Morrison-Woodbury formula — and it admits any other [`AbstractRetraction`](@ref),
    [`Geodesic`](@ref) included. The step is bounded, but by [`step_αmax`](@ref) and for a different
    reason; `step_ceiling = 1/2π` recovers the source's bound up to its use of the induced 1-norm.

!!! warning "The direction has magnitude ``\approx{}1`` *in total*, not per component"
    This is where the shared default learning rate stops meaning the same thing in both methods, and
    it matters for the comparison this one exists for. [`Adam`](@ref)'s direction is
    ``-m_1/(\sqrt{m_2}+\delta)`` **componentwise**, so every entry has magnitude ``\approx{}1`` and
    ``\lVert\delta\rVert \approx \sqrt{\dim}``. Here the divisor is one number chosen to normalize
    the *whole* lift, so ``\lVert\delta\rVert \approx 1`` and each component is ``\approx{}1/\sqrt{\dim}``.

    Both methods take [`default_linesearch`](@ref)'s `Static(DEFAULT_LEARNING_RATE)`, so the same
    ``\eta`` buys a step ``\sqrt{\dim}`` times shorter here than it does for [`Adam`](@ref). Scale
    ``\eta`` accordingly before reading anything into a side-by-side run. It also means
    [`step_αmax`](@ref)'s ``2\pi{}c/\lVert\delta\rVert`` is ``\approx 2\pi{}c`` and so essentially
    never binds on this method.

!!! info "The learning rate is not stored here"
    As for [`Adam`](@ref), the source's learning rate ``l`` is the line search's `α`, i.e. it is
    passed as `linesearch = Static(η)`, which is also the default.

# Arguments

`β₁`, `β₂` and `δ` are the source's ``\beta_1``, ``\beta_2`` and ``\varepsilon``, with
``0 \le \beta_1, \beta_2 < 1`` and ``\delta \ge 0`` validated. `ambient_norm` selects which
``\lVert\cdot\rVert^2`` the second moment accumulates and defaults to `false`; see
[`GeometricOptimizers._squared_gradient_norm`](@ref), which is also where the reason the two choices
are not interchangeable up to a constant is written down.

# Extended help

The source's Algorithm 2, a table mapping each of its symbols onto the code, the derivation that makes
its lines 8–10 *be* [`global_rep`](@ref), and the two departures above with their reasons are on the
[Optimizer Methods](@ref "Standard Neural Network Optimizers") page. The third departure is the
momentum's transport: the source re-projects ``M_k`` onto the tangent space at the new iterate (its
equation (6)) where [`update_section!`](@ref) carries the lift here, which agrees for a Lie group and
differs on a proper homogeneous space — the one departure that changes the iterates against the
authors' implementation on the same objective and seed.

What is recorded only here is three discrepancies *between* the source and its own implementation,
which are not departures of this port:

  - **``v_1``.** Its line 2 initializes it to ``1``, `stiefel_optimizer.py` to ``0``
    (`v_buffer = torch.zeros([1])`), and line 6's ``1 - \beta_2^k`` is ``0`` at the ``k = 0`` its loop
    starts from. ``0`` is followed, which is also [`Adam`](@ref)'s convention here and which makes the
    first direction a normalized gradient step.
  - **``\varepsilon`` inside or outside the root.** Its line 7 and its implementation
    (`vnew_hat.add(epsilon).sqrt()`) both put it inside; [`Adam`](@ref) here puts it outside,
    ``\sqrt{m_2}+\delta``. The source's placement is used, so this is the one convention
    `ScalarMomentAdam` does *not* share with [`Adam`](@ref).
  - **``s``, the number of fixed-point iterations.** Its line 1 gives ``s = 2``; `Cayley_loop` in
    `gutils.py` runs `for i in range(5)`. Neither number reaches this method, because the iteration
    they count is the approximation of the Cayley transform that the admonition above says is not
    ported — [`Cayley`](@ref) is evaluated exactly. It is recorded because a reader comparing this
    port against the authors' code will meet it.

# Solve core (`OptimizationProblem`)

In a solve of an [`OptimizationProblem`](@ref), `ScalarMomentAdam` runs on plain `AbstractArray`s,
[`StiefelManifold`](@ref), [`GrassmannManifold`](@ref), and
[`NeuralNetworkParameters.NetworkParameters`](@extref) trees. `linesearch = nothing` stands for
`GeometricSolvers.Static(1e-3)` and `representation = nothing` stands for
`Ambient(; transport = RotationTransport())`, which holds no ``N \times N`` [`GlobalSection`](@ref).
It also runs on a [`SymplecticStiefelManifold`](@ref) and a [`BiorthogonalManifold`](@ref), where
`nothing` stands for `Lift()`. A `BiorthogonalManifold` refuses `Ambient`. On a tree, `nothing` is
resolved for each leaf, and a given representation holds for all leaves. `α_max` is a finite positive
number, which additionally caps the step length by `α_max / (riemannian_norm(geo, pt, ξ) + δ)`, or
`nothing`, the default, for no cap. The iterates do not depend on the section chosen for `Lift` in exact
arithmetic, on any of the four manifolds. On [`StiefelManifold`](@ref), [`GrassmannManifold`](@ref) and
`SymplecticStiefelManifold`, `Ambient(; metric = CanonicalMetric(), transport = RotationTransport())`
agrees with `Lift(; retraction = Cayley())`. On `StiefelManifold` and `SymplecticStiefelManifold`,
`Ambient(; retraction = Geodesic())` agrees with `Lift(; retraction = Geodesic())` in the same way.
[`Optimizer`](@ref) and [`TrainingOptimizer`](@ref)`(x; …)` refuse a `ScalarMomentAdam` with
non-`nothing` `α_max`, `linesearch` or `representation`.
"""
struct ScalarMomentAdam{
    T,
    A <: Union{Nothing, T},
    L <: Union{Nothing, GeometricSolvers.LineSearch},
    R <: Union{Nothing, Representation}
} <: OptimizerMethod
    β₁::T
    β₂::T
    δ::T
    ambient_norm::Bool
    α_max::A
    linesearch::L
    representation::R

    function ScalarMomentAdam{T}(β₁, β₂, δ, ambient_norm::Bool, α_max = nothing,
            linesearch = nothing, representation = nothing) where {T <: AbstractFloat}
        _check_unit_interval("β₁", T, β₁)
        _check_unit_interval("β₂", T, β₂)
        _check_nonnegative("δ", T, δ)
        α_max_T = if α_max === nothing
            nothing
        else
            (α_max isa Real && !(α_max isa Bool)) || throw(ArgumentError(
                "`α_max` must be a finite positive real number or `nothing`, got a $(typeof(α_max))"))
            _check_positive("α_max", T, α_max)
            isfinite(T(α_max)) || throw(ArgumentError(_range_message(
                "α_max must be finite", "α_max", T(α_max), α_max)))
            T(α_max)
        end
        _check_core_linesearch(linesearch)
        _check_core_representation(representation)
        new{T, typeof(α_max_T), typeof(linesearch), typeof(representation)}(
            T(β₁), T(β₂), T(δ), ambient_norm, α_max_T, linesearch, representation)
    end
end

function ScalarMomentAdam(; β₁ = 9.0e-1, β₂ = 9.9e-1, δ = 1.0e-8,
        ambient_norm::Bool = false, α_max = nothing,
        linesearch = nothing, representation = nothing)
    _check_not_bool("β₁", β₁)
    _check_not_bool("β₂", β₂)
    _check_not_bool("δ", δ)
    if α_max === nothing
        β₁, β₂, δ = promote(float(β₁), float(β₂), float(δ))
        ScalarMomentAdam{typeof(δ)}(
            β₁, β₂, δ, ambient_norm, nothing, linesearch, representation)
    else
        (α_max isa Real && !(α_max isa Bool)) || throw(ArgumentError(
            "`α_max` must be a finite positive real number or `nothing`, got a $(typeof(α_max))"))
        β₁, β₂, δ, α_max_f = promote(float(β₁), float(β₂), float(δ), float(α_max))
        ScalarMomentAdam{typeof(δ)}(
            β₁, β₂, δ, ambient_norm, α_max_f, linesearch, representation)
    end
end

@doc raw"""
    AdamWithEuclideanDecay(; β₁ = 9.0e-1, β₂ = 9.9e-1, δ = 1.0e-8, λ = DEFAULT_WEIGHT_DECAY,
        linesearch = nothing, representation = nothing)

[`Adam`](@ref) with the *decoupled* weight decay of [loshchilov2019decoupled](@cite), which is
the **Euclidean** ``\lambda{}x`` and therefore acts on the unconstrained weights only.

The moments are the ones of [`Adam`](@ref) — this method shares its cache and its state — and
the decay is applied to the *direction* instead of to the gradient, i.e. the direction is
```math
-\left(\frac{m_1}{\sqrt{m_2} + \delta} + \lambda{}x\right)
```
so that a step with learning rate ``\eta`` (see below) is
```math
x \gets x - \eta\frac{m_1}{\sqrt{m_2} + \delta} - \eta\lambda{}x.
```
That is what *decoupled* means: ``\lambda{}x`` never enters ``m_1`` or ``m_2``, so the amount
by which a weight is shrunk does not depend on the size of its gradient. Adding ``\lambda{}x``
to the gradient instead — ``L^2`` regularization, which is what plain [`Adam`](@ref) on a
penalized objective does — is *not* the same thing, because the second moment then rescales the
penalty away.

# Why the name says *Euclidean*

``\lambda{}x`` is the gradient of ``\frac{\lambda}{2}||x||^2``, which is *constant* on the
[`StiefelManifold`](@ref) and the [`GrassmannManifold`](@ref) — both are compact, with
``||Y||_F^2 = \mathrm{tr}(Y^TY) = n`` — so its Riemannian gradient
``\mathtt{rgrad}(Y, \lambda{}Y)`` vanishes identically and the decay does nothing at all to a
manifold weight. The method therefore decays the ordinary arrays of a `NamedTuple` of parameters
and leaves the [`Manifold`](@ref)s in it alone — which is the case it exists for, a network that
keeps Stiefel weights next to unconstrained ones — and on a *bare* [`Manifold`](@ref) it *is*
[`Adam`](@ref), for every ``\lambda``. Passing a nonzero `λ` together with parameters that are
entirely manifolds is therefore warned about rather than silently ignored.

The derivation and the Grassmann case are in the [Weight Decay on Manifolds](@ref) page. Whether
a *Riemannian* decay is called for is an open question.

# Arguments

As for [`Adam`](@ref), the coefficients carry no element type of the parameters, and the learning
rate ``\eta`` is *not* stored here: it is the `α` of the line search, i.e. `linesearch = η`, and
[`default_linesearch`](@ref) is the default. `λ` is hence multiplied by ``\eta``,
exactly as in [loshchilov2019decoupled](@cite), where the two are decoupled from each other but
the decay is still scaled by the schedule.

!!! warning "A searching line search changes what `λ` means"
    The merit the line search minimizes is the *bare* objective ``f`` and not
    ``f + \frac{\lambda}{2}||x||^2``: the penalty is never assembled anywhere, which is what
    *decoupled* means. So the search picks its ``\alpha`` to undo the decay's contribution to ``f``
    as far as it can. The decay per step is ``\alpha\lambda``, so an ``\alpha`` that varies from
    step to step makes the effective regularization strength whatever the search picked on that
    step. This holds in addition to what the docstring of [`Adam`](@ref) says about searching
    along its direction.

    A fixed `Static(η)` — the default — is the setting in which ``\lambda`` means what
    [loshchilov2019decoupled](@cite) says it means. [`DecayingStatic`](@ref) is also well defined
    and is the analogue of AdamW's schedule: it shrinks the decay along with the step, so
    ``\lambda`` keeps its interpretation relative to ``\eta`` while both go to zero.

In a solve of an [`OptimizationProblem`](@ref), `linesearch = nothing` stands for
`GeometricSolvers.Static(1e-3)` and `representation = nothing` stands for
[`GeometricOptimizers.Lift`](@ref)`()`. [`GeometricOptimizers.Ambient`](@ref) is refused on
manifolds with an `ArgumentError`, and the iterates on manifolds depend on the section as in
[`Adam`](@ref). A [`SymplecticStiefelManifold`](@ref) or a [`BiorthogonalManifold`](@ref) in the start is
refused too: neither is compact, so ``\|x\|^2`` is not constant there. [`Optimizer`](@ref) and
[`TrainingOptimizer`](@ref)`(x; …)` refuse an
`AdamWithEuclideanDecay` with non-`nothing` `linesearch` or `representation`.
"""
struct AdamWithEuclideanDecay{
    T,
    L <: Union{Nothing, GeometricSolvers.LineSearch},
    R <: Union{Nothing, Representation}
} <: OptimizerMethod
    β₁::T
    β₂::T
    δ::T
    λ::T
    linesearch::L
    representation::R

    function AdamWithEuclideanDecay{T}(β₁, β₂, δ, λ, linesearch = nothing,
            representation = nothing) where {T}
        _check_unit_interval("β₁", T, β₁)
        _check_unit_interval("β₂", T, β₂)
        _check_nonnegative("δ", T, δ)
        _check_nonnegative("λ", T, λ)
        _check_core_linesearch(linesearch)
        _check_core_representation(representation)
        new{T, typeof(linesearch), typeof(representation)}(
            T(β₁), T(β₂), T(δ), T(λ), linesearch, representation)
    end
end

# see the remark on the `Float64` literals in `Adam`
function AdamWithEuclideanDecay(;
        β₁ = 9.0e-1, β₂ = 9.9e-1, δ = 1.0e-8, λ = DEFAULT_WEIGHT_DECAY,
        linesearch = nothing, representation = nothing)
    _check_not_bool("β₁", β₁)
    _check_not_bool("β₂", β₂)
    _check_not_bool("δ", δ)
    _check_not_bool("λ", λ)
    β₁, β₂, δ, λ = promote(float(β₁), float(β₂), float(δ), float(λ))
    AdamWithEuclideanDecay{typeof(δ)}(β₁, β₂, δ, λ, linesearch, representation)
end

# The checks of the coefficients that `DirectScalarMomentAdam` and `FactoredStiefelAdam` share.
function _check_adam_coefficients(::Type{T}, β₁, β₂, δ, α_max) where {T}
    _check_unit_interval("β₁", T, β₁)
    _check_unit_interval("β₂", T, β₂)
    _check_positive("δ", T, δ)
    _check_positive("α_max", T, α_max)
end

@doc raw"""
    DirectMomentum(; α = DEFAULT_MOMENTUM_α, metric = CanonicalMetric(), transport = ProjectionTransport())

Riemannian gradient descent with momentum on a [`StiefelManifold`](@ref), in the tangent space
``T_Y\mathrm{St}(k, M)`` itself: no [`GlobalSection`](@ref), no ``M\times{}M`` matrix and no
orthogonal complement of ``Y``.

With ``G_\mathcal{R} = \mathtt{rgrad}(Y, G, \mathtt{metric})`` for the Euclidean gradient ``G`` and
the step size ``\eta`` of the line search, a step is
```math
p \gets \alpha\,\mathcal{T}(p) + G_\mathcal{R}, \qquad \Delta = -\eta{}p, \qquad
Y \gets \mathtt{cayley\_direct}(Y, \Delta),
```
where ``\mathcal{T}`` is the vector transport `transport` ([`ProjectionTransport`](@ref) or
[`DifferentiatedCayleyTransport`](@ref)) that carries the momentum of the previous step to the tangent
space at ``Y``. `metric` is [`CanonicalMetric`](@ref) or [`EuclideanMetric`](@ref).

`α` satisfies ``0 \le \alpha < 1``; another value is an `ArgumentError`. As for
[`MomentumMethod`](@ref), it carries no element type of the parameters, and the step size is not
stored here: [`TrainingOptimizer`](@ref) converts `α` once, with `change_precision`, and takes
``\eta`` as its `linesearch`. Only a single `StiefelManifold` is a leaf of this method, and only
[`TrainingOptimizer`](@ref) steps it, with the retraction [`cayley_direct!`](@ref).

The step has no cap. A finite gradient whose step has ``\lVert\Delta\rVert_F`` above about
``\sqrt{\mathrm{floatmax}(T)}``, ``1.8\cdot10^{19}`` in `Float32`, makes the factorization of
[`cayley_direct!`](@ref) overflow, and the step raises `ArgumentError: matrix contains Infs or
NaNs`, as a step of [`MomentumMethod`](@ref) does. The momentum ``p`` and the point are written
only after the retraction, with the iteration number, so they stay as they were.
"""
struct DirectMomentum{T, MT <: StiefelMetric, TT <: AbstractVectorTransport} <:
       OptimizerMethod
    α::T
    metric::MT
    transport::TT

    function DirectMomentum{T}(α, metric::StiefelMetric,
            transport::AbstractVectorTransport) where {T}
        _check_unit_interval("α", T, α)
        new{T, typeof(metric), typeof(transport)}(T(α), metric, transport)
    end
end

function DirectMomentum(;
        α = DEFAULT_MOMENTUM_α, metric::StiefelMetric = CanonicalMetric(),
        transport::AbstractVectorTransport = ProjectionTransport())
    _check_not_bool("α", α)
    DirectMomentum{typeof(float(α))}(float(α), metric, transport)
end

@doc raw"""
    DirectScalarMomentAdam(; β₁ = 9.0e-1, β₂ = 9.9e-1, δ = 1.0e-8, α_max = 1.0, metric = CanonicalMetric(), transport = ProjectionTransport())

*Cayley ADAM* of [li2020efficient](@cite), with a scalar second moment, in the tangent space
``T_Y\mathrm{St}(k, M)`` of a [`StiefelManifold`](@ref) itself. Where [`ScalarMomentAdam`](@ref) in
an [`Optimizer`](@ref) or a [`TrainingOptimizer`](@ref) steps in ``\mathfrak{g}^\mathrm{hor}`` through
a [`GlobalSection`](@ref), this method needs no ``M\times{}M`` matrix and no orthogonal complement of
``Y``.

With ``G_\mathcal{R} = \mathtt{rgrad}(Y, G, \mathtt{metric})``, the step size ``\alpha`` of the line
search and the iteration ``t``, the moments are stored in bias-corrected form, as [`Adam`](@ref)'s are:
```math
B_1 \gets \frac{\beta_1 - \beta_1^t}{1 - \beta_1^t}\mathcal{T}(B_1) + \frac{1 - \beta_1}{1 - \beta_1^t}G_\mathcal{R},
\qquad
v \gets \frac{\beta_2 - \beta_2^t}{1 - \beta_2^t}v + \frac{1 - \beta_2}{1 - \beta_2^t}\lVert{}G_\mathcal{R}\rVert_F^2,
```
and the step is
```math
D = \frac{B_1}{\sqrt{v} + \delta}, \qquad
\Delta = -\min\Bigl(\alpha, \frac{\alpha_\mathrm{max}}{\lVert{}D\rVert_F + \delta}\Bigr)D, \qquad
Y \gets \mathtt{cayley\_direct}(Y, \Delta).
```
``\mathcal{T}`` is the vector transport `transport` that carries ``B_1`` from the previous point.
The ``\delta`` is outside the square root, as in [`Adam`](@ref) and [`FactoredStiefelAdam`](@ref);
[`ScalarMomentAdam`](@ref) puts it inside. The cap ``\alpha_\mathrm{max}`` bounds the Frobenius norm
of the step, and `α_max = Inf` switches it off.

``0 \le \beta_1, \beta_2 < 1``, ``\delta > 0`` and ``\alpha_\mathrm{max} > 0``; another value is an
`ArgumentError`, also where the conversion of a coefficient to the element type of the parameters
takes it out of its range. The coefficients carry no element type of the parameters, and the
learning rate is the `linesearch` of [`TrainingOptimizer`](@ref), which is the only optimizer that
steps this method. Only a single `StiefelManifold` is a leaf of it.

``\lVert{}D\rVert_F \approx 1``, so at the step size of [`Adam`](@ref), whose direction has
``\lVert{}D\rVert_F \approx \sqrt{Mk}``, a step is about ``\sqrt{Mk}`` times shorter, as for
[`ScalarMomentAdam`](@ref). Scale the learning rate before comparing this method with
[`Adam`](@ref).

The second moment holds the squares of the gradient in the element type `T` of the parameters, so a
gradient with ``\lVert{}G_\mathcal{R}\rVert_F`` above about ``\sqrt{\mathrm{floatmax}(T)}``,
``1.8\cdot10^{19}`` in `Float32`, makes it infinite. For ``\beta_2 > 0`` it stays infinite, so
that step and every later step are zero.
"""
struct DirectScalarMomentAdam{T, MT <: StiefelMetric, TT <: AbstractVectorTransport} <:
       OptimizerMethod
    β₁::T
    β₂::T
    δ::T
    α_max::T
    metric::MT
    transport::TT

    function DirectScalarMomentAdam{T}(β₁, β₂, δ, α_max, metric::StiefelMetric,
            transport::AbstractVectorTransport) where {T}
        _check_adam_coefficients(T, β₁, β₂, δ, α_max)
        new{T, typeof(metric), typeof(transport)}(
            T(β₁), T(β₂), T(δ), T(α_max), metric, transport)
    end
end

function DirectScalarMomentAdam(; β₁ = 9.0e-1, β₂ = 9.9e-1, δ = 1.0e-8, α_max = 1.0,
        metric::StiefelMetric = CanonicalMetric(),
        transport::AbstractVectorTransport = ProjectionTransport())
    _check_not_bool("β₁", β₁)
    _check_not_bool("β₂", β₂)
    _check_not_bool("δ", δ)
    _check_not_bool("α_max", α_max)
    β₁, β₂, δ, α_max = promote(float(β₁), float(β₂), float(δ), float(α_max))
    DirectScalarMomentAdam{typeof(δ)}(β₁, β₂, δ, α_max, metric, transport)
end

@doc raw"""
    FactoredStiefelAdam(; β₁ = 9.0e-1, β₂ = 9.9e-1, δ = 1.0e-8, α_max = 1.0,
        metric = CanonicalMetric(), transport = ProjectionTransport(), linesearch = nothing)

Adam on a [`StiefelManifold`](@ref) with one adaptive learning rate per mode, in the tangent space
``T_Y\mathrm{St}(k, M)`` itself: no [`GlobalSection`](@ref), no ``M\times{}M`` matrix and no
orthogonal complement of ``Y``.

A tangent vector ``X`` at ``Y`` splits into a vertical part
``P_V(Y)X = Y\cdot\tfrac{1}{2}(Y^TX - X^TY)`` and a horizontal part ``P_H(Y)X = X - Y(Y^TX)``.
The first moment ``B_1`` is a tangent vector. The second moment is a ``k\times{}k`` matrix
``V_W`` for the vertical part, and a vector ``v_K \in \mathbb{R}^k`` of the squared column norms of
the horizontal part. With ``G_\mathcal{R} = \mathtt{rgrad}(Y, G, \mathtt{metric})``, the step size
``\alpha`` of the line search, the iteration ``t`` and the weights
``c_{i1} = (\beta_i - \beta_i^t)/(1 - \beta_i^t)``, ``c_{i2} = (1 - \beta_i)/(1 - \beta_i^t)`` of
the bias-corrected form of [`Adam`](@ref), a step is
```math
\begin{aligned}
B_1 &\gets c_{11}\mathcal{T}_s(B_1) + c_{12}G_\mathcal{R}, &
A &= \tfrac{1}{2}(Y^TG_\mathcal{R} - G_\mathcal{R}^TY), &
K &= P_H(Y)G_\mathcal{R}, \\
V_W &\gets c_{21}V_W + c_{22}A\odot{}A, &
(v_K)_j &\gets c_{21}(v_K)_j + c_{22}\lVert{}K_{:,j}\rVert_2^2, &
\varepsilon &= \sqrt{\mathrm{eps}(T)}
    \Bigl(\textstyle\sum_{ij}(V_W)_{ij} + \sum_j(v_K)_j\Bigr)^{1/2}, \\
\tilde{A} &= \tfrac{1}{2}(Y^TB_1 - B_1^TY) \oslash (\sqrt{V_W} + \delta + \varepsilon), &
\tilde{K}_{:,j} &= \frac{(P_H(Y)B_1)_{:,j}}{\sqrt{(v_K)_j} + \delta + \varepsilon},
\end{aligned}
```
```math
D = Y\tilde{A} + \tilde{K}, \qquad
\Delta = -\min\Bigl(\alpha, \frac{\alpha_\mathrm{max}}{\lVert{}D\rVert_F + \delta}\Bigr)D, \qquad
Y \gets \mathtt{cayley\_direct}(Y, \Delta).
```
``\mathcal{T}_s`` carries ``B_1`` from the previous point ``Y_\mathrm{prev}`` with the vector
transport ``\mathcal{T}`` of `transport`, one part at a time, and puts each part back into its own
subspace at ``Y``:
```math
\mathcal{T}_s(B_1) = P_V(Y)\mathcal{T}(P_V(Y_\mathrm{prev})B_1)
    + P_H(Y)\mathcal{T}(P_H(Y_\mathrm{prev})B_1).
```

``V_W`` is symmetric, so ``\tilde{A}`` is skew-symmetric, and every column of ``\tilde{K}`` is
orthogonal to ``Y``: ``\Delta`` is a tangent vector with no projection after it. Each ``P_H`` is
two passes of ``K \gets K - Y(Y^TK)``: one pass leaves a part of the order of
``\mathrm{eps}(T)\lVert{}X\rVert`` along ``Y``, and the scaling of a column with a small norm would
make it large. A part of
``B_1`` whose own second moment is zero holds only round-off; the floor ``\varepsilon``, relative to
both second moments and with ``T`` the element type of the parameters, keeps it small, and the split
transport keeps the one part out of the other.
For ``G = 0``, ``\varepsilon = 0``. Every operation commutes with ``Y \mapsto QY``, ``G \mapsto QG``
for ``Q \in O(M)``, so the iterates are left ``O(M)``-equivariant.

The constraints on the coefficients, their element type and the learning rate are those of
[`DirectScalarMomentAdam`](@ref). Only a single `StiefelManifold` is a leaf of this method; outside
[`OptimizationProblem`](@ref), only [`TrainingOptimizer`](@ref) steps it.

Each off-diagonal entry of ``\tilde{A}`` and each column of ``\tilde{K}`` has a magnitude of about
``1``, so ``\lVert{}D\rVert_F \approx k``. At the step size of [`Adam`](@ref), whose direction has
``\lVert{}D\rVert_F \approx \sqrt{Mk}``, a step is about ``\sqrt{M/k}`` times shorter.

The second moments hold the squares of the entries of ``A`` and of the column norms of ``K`` in
`T`, so an entry of ``A`` or a column norm of ``K`` above about ``\sqrt{\mathrm{floatmax}(T)}``,
``1.8\cdot10^{19}`` in `Float32`, makes one of them infinite, and ``\varepsilon`` and every
denominator with it. For ``\beta_2 > 0`` it stays infinite, so that step and every later step are
zero. A gradient whose norm is above that limit while every entry of ``A`` and every column norm of
``K`` is below it does not stop the method: ``\varepsilon`` is infinite at most while the sum of the
second moments overflows.

In a solve of an [`OptimizationProblem`](@ref), `FactoredStiefelAdam` runs on
[`StiefelManifold`](@ref) only (in its ambient tangent space with `metric` and `transport`,
supporting [`ProjectionTransport`](@ref), [`DifferentiatedCayleyTransport`](@ref), and
[`RotationTransport`](@ref)), with `linesearch = nothing` standing for
`GeometricSolvers.Static(1e-3)`. It holds no [`GlobalSection`](@ref), so its iterates are
section-free and left ``O(M)``-equivariant. [`TrainingOptimizer`](@ref)`(x; …)` refuses a
`FactoredStiefelAdam` with non-`nothing` `linesearch`.
"""
struct FactoredStiefelAdam{
    T,
    MT <: StiefelMetric,
    TT <: AbstractVectorTransport,
    L <: Union{Nothing, GeometricSolvers.LineSearch}
} <: OptimizerMethod
    β₁::T
    β₂::T
    δ::T
    α_max::T
    metric::MT
    transport::TT
    linesearch::L

    function FactoredStiefelAdam{T}(β₁, β₂, δ, α_max, metric::StiefelMetric,
            transport::AbstractVectorTransport, linesearch = nothing) where {T}
        _check_adam_coefficients(T, β₁, β₂, δ, α_max)
        _check_core_linesearch(linesearch)
        new{T, typeof(metric), typeof(transport), typeof(linesearch)}(
            T(β₁), T(β₂), T(δ), T(α_max), metric, transport, linesearch)
    end
end

function FactoredStiefelAdam(; β₁ = 9.0e-1, β₂ = 9.9e-1, δ = 1.0e-8, α_max = 1.0,
        metric::StiefelMetric = CanonicalMetric(),
        transport::AbstractVectorTransport = ProjectionTransport(),
        linesearch = nothing)
    _check_not_bool("β₁", β₁)
    _check_not_bool("β₂", β₂)
    _check_not_bool("δ", δ)
    _check_not_bool("α_max", α_max)
    β₁, β₂, δ, α_max = promote(float(β₁), float(β₂), float(δ), float(α_max))
    FactoredStiefelAdam{typeof(δ)}(β₁, β₂, δ, α_max, metric, transport, linesearch)
end

"""
The three methods that step a [`StiefelManifold`](@ref) in its tangent space, with
[`cayley_direct!`](@ref) and a vector transport: [`DirectMomentum`](@ref),
[`DirectScalarMomentAdam`](@ref) and [`FactoredStiefelAdam`](@ref). Their caches, their states and the
workspace a [`TrainingOptimizer`](@ref) builds for them hold ``O(Mk + k^2)`` numbers.
"""
const DirectStiefelMethod = Union{
    DirectMomentum, DirectScalarMomentAdam, FactoredStiefelAdam}

"""
[`Adam`](@ref) and the methods that build their direction from a pair of bias-corrected moment
averages as it does. What the union selects for is that shared *character* and not a shared
implementation: the direction is a moving average that is deliberately allowed not to descend on an
individual step, which is what [`default_linesearch`](@ref)'s fixed `Static` and the
[`ensure_descent!`](@ref) exemption in [`FirstOrderMethodWithState`](@ref) are about.

The implementation is shared by only some of them, so do not read the union as a promise about the
cache:

- [`AdamWithEuclideanDecay`](@ref) differs only in how the direction is finished off, so it reuses
  [`AdamCache`](@ref) and [`AdamState`](@ref) outright and `OptimizerState(AdamWithEuclideanDecay(), x)`
  returns an `AdamState`.
- [`ScalarMomentAdam`](@ref) has neither, because its second moment is a *number* rather than an
  element of `𝔤ʰᵒʳ` and its recursion is therefore not `Adam`'s. It carries
  `ScalarMomentAdamCache` and [`ScalarMomentAdamState`](@ref) of its own.
- [`DirectScalarMomentAdam`](@ref) and [`FactoredStiefelAdam`](@ref) step in the tangent space of a
  [`StiefelManifold`](@ref) and not in `𝔤ʰᵒʳ`, and carry caches and states of their own.
"""
const AdamFamily = Union{
    Adam, AdamWithEuclideanDecay, ScalarMomentAdam, DirectScalarMomentAdam, FactoredStiefelAdam}

"""
The methods whose `update!` needs the *method* rather than a
[`SimpleSolvers.Hessian`](@extref), because they carry state of their own out of which the
direction is built — a momentum or a pair of moments. The (quasi-)Newton methods are the
complement: their direction comes from the Hessian and the method object carries no state.

[`GradientMethod`](@ref) has no Hessian *and* no state; with these methods it forms the
[`FirstOrderMethod`](@ref)s, whose `update!` takes the method. The three members of
[`GeometricOptimizers.DirectStiefelMethod`](@ref) have no `update!`: the training step of
[`TrainingOptimizer`](@ref) builds their direction from the method, the cache and the state.

[`ensure_descent!`](@ref) has a no-op method for these. It must not apply to them:
a momentum and a moment average are deliberately allowed not to descend on an individual step,
and the decay of [`AdamWithEuclideanDecay`](@ref) tilts the direction further away from the
gradient still.

That exemption is about the direction *before* the search, and not about the restart *after* it —
see [`linesearch_rejected`](@ref). Declining to overrule the direction is not the same as taking the
longest step along it, which is what a rejected search hands back.
"""
const FirstOrderMethodWithState = Union{MomentumMethod, DirectMomentum, AdamFamily}

@doc raw"""
    default_linesearch(T, method)

Return the line search that [`Optimizer`](@ref) uses for `method` if none is supplied.

Everything except [`Adam`](@ref) defaults to
[`SimpleSolvers.Backtracking`](@extref)`(T; expand = true)`: the (quasi-)Newton methods because they
build a direction with a scale of its own, and [`GradientMethod`](@ref) and [`MomentumMethod`](@ref)
because a searching line search is what makes them *converge* rather than merely descend. All produce
genuine descent directions, so a backtracking search always has an `α` to find.

`expand = true` is what lets that search *lengthen* a step as well as shorten it, and it is not the
SimpleSolvers default — see the tip below for why it is the default here.

The [`AdamFamily`](@ref) methods are the exception and keep a fixed `Static(DEFAULT_LEARNING_RATE)`.
[`Adam`](@ref)'s direction is ``-m_1/(\sqrt{m_2} + \delta)`` and [`ScalarMomentAdam`](@ref)'s is
``-m_1/\sqrt{m_2 + \delta}``; either way it is a moving average that is deliberately *not* required to
descend on any individual step, so a sufficient-decrease search has nothing to work with and would
spend every such step reporting that it found no descent direction.

One caveat on sharing the *value* `DEFAULT_LEARNING_RATE` across the family: [`Adam`](@ref) normalizes
componentwise and [`ScalarMomentAdam`](@ref) normalizes the whole lift at once, so the same ``\eta``
is a step ``\sqrt{\dim}`` shorter for the latter. See the warning in its docstring.

For [`AdamWithEuclideanDecay`](@ref) a fixed step is not merely the cheaper choice but the only one
under which ``\lambda`` means what it is documented to mean. Two reasons, and the first is the one
that matters:

 1. The merit the line search minimizes is the *bare* objective ``f``. It is not
    ``f + \frac{\lambda}{2}||x||^2``, because this package regularizes by adding ``-\lambda{}x`` to
    the direction rather than by penalizing the objective — that is what *decoupled* means. So the
    penalty is invisible to the search, which will spend its ``\alpha`` undoing the decay's
    contribution to ``f`` as far as it can. The search is not approximating a line minimum of the
    function the method is actually descending.
 2. The decay per step is ``\alpha\lambda``, so a varying ``\alpha`` makes the effective
    regularization strength whatever the search happened to pick on that step.

[`DecayingStatic`](@ref) is the exception to the exception: it varies ``\alpha`` too, but on a
*schedule* rather than in response to the merit, which is exactly AdamW's own learning-rate
schedule and leaves ``\lambda`` its meaning relative to ``\eta``.

Pass `linesearch = Static(η)` for a fixed learning rate with any method.

!!! tip "Why a backtracking search, and why `expand`"
    `Backtracking` returns the *first* `α` that decreases `f` enough, while `Bisection`,
    [`SimpleSolvers.Quadratic`](@extref) and [`SimpleSolvers.BierlaireQuadratic`](@extref) bracket and
    then refine a line *minimum*, which costs an order of magnitude more merit evaluations per
    iteration. So compare them by objective evaluations, not by iterations.

    A shrink-only backtracking search starts at `α = 1` and can never exceed it. That is right for a
    direction already scaled like a Newton step, and wrong for one that is systematically
    *under*-scaled, such as the direction of [`DFP`](@ref). `expand = true` lengthens an accepted
    *first* trial step while each longer trial satisfies sufficient decrease and improves the merit,
    for at most `nexpand = 3` rounds of at most a factor `q = 10` each. On a well-scaled problem it
    costs no evaluation, because the extrapolation reuses ``\varphi(0)``, ``\varphi'(0)`` and
    ``\varphi(\alpha)``, which are known once the trial step is accepted.

    Use a bracketing method when you pay for iterations rather than evaluations — a very expensive
    objective, or an outer loop bounded in iterations.

!!! note "[`DFP`](@ref) and [`SimpleSolvers.StrongWolfe`](@extref)"
    `DFP` converges under the default, but its direction stays under-scaled.
    To use `StrongWolfe` with `DFP`, pass `c₂ = 0.1` and not its default `0.9`: at `0.9` the strong
    Wolfe conditions hold at `α = 1` on nearly every iteration, so the bracketing phase does not start.
    `0.1` is the value that [nocedal2006numerical](@cite) recommends where a more accurate line search
    is necessary.

The manual page [Linesearches on Manifolds](@ref) gives the iteration and evaluation counts of both
searches on the SVD problem.
"""
default_linesearch(::Type{T}, ::OptimizerMethod) where {T} = Backtracking(T; expand = true)
default_linesearch(::Type{T}, ::AdamFamily) where {T} = Static(T(DEFAULT_LEARNING_RATE))

"""
    FirstOrderMethod

The methods that build their direction from the gradient alone: [`GradientMethod`](@ref) and the
[`FirstOrderMethodWithState`](@ref). These are the methods a
[`TrainingOptimizer`](@ref) takes, alone or two of them in a [`CompositeMethod`](@ref), and the
methods whose `update!(cache, state, gradient, method, x)` takes the method rather than a
[`SimpleSolvers.Hessian`](@extref), except the members of
[`GeometricOptimizers.DirectStiefelMethod`](@ref), which have no `update!`.
"""
const FirstOrderMethod = Union{GradientMethod, FirstOrderMethodWithState}

"""
    AbstractCompositeMethod

A rule that gives each leaf of a parameter tree a method of its own. A subtype adds a method of
`leafmethod(method, leaf)`, which returns the [`GeometricOptimizers.FirstOrderMethod`](@ref) of
`leaf`. The training loop of an [`OptimizationProblem`](@ref) calls it once per leaf, when it is built,
and reads nothing else of the rule.
"""
abstract type AbstractCompositeMethod end

@doc raw"""
    CompositeMethod(; manifold, array)

Two [`FirstOrderMethod`](@ref)s for a parameter set whose leaves are not all of one kind: `manifold`
steps every [`Manifold`](@ref) leaf, and `array` every other leaf.

[`ScalarMomentAdam`](@ref) is the case that needs it: under
[`TrainingOptimizer`](@ref)`(x; …)` it steps a single [`StiefelManifold`](@ref), and no set with a
*scalar* second moment pooled across it. For a network with Stiefel weights beside ordinary `Matrix`
and `Vector` leaves, a composite gives every Stiefel leaf a scalar second moment of its own:

```julia
CompositeMethod(; manifold = ScalarMomentAdam(), array = Adam())
```

The split is by `Manifold` and not by `StiefelManifold`, so a `GrassmannManifold` leaf under
`ScalarMomentAdam` is a `MethodError` when `TrainingOptimizer(x; …)` builds its cache. Any other
method, or a composite, in either place is a `MethodError` at construction.

A composite is for a training loop on a parameter set. Under [`TrainingOptimizer`](@ref)`(x; …)` every
leaf gets a cache and a state of its own method, in the element type of the set, and moves exactly as
it would under a `TrainingOptimizer` of its own; nothing is pooled across leaves. The leaves share the
step size of each step. A composite is not an [`OptimizerMethod`](@ref), so [`Optimizer`](@ref) and
[`solve!`](@ref), whose line search finds one step length for the direction of the whole set, do
not take it.

The training loop of an [`OptimizationProblem`](@ref), `TrainingOptimizer(prob, x₀, method, p)`, takes
a composite as well. There a [`GrassmannManifold`](@ref) leaf under [`ScalarMomentAdam`](@ref) is
stepped, and the start that a method refuses raises an `ArgumentError` that names the leaf.
"""
struct CompositeMethod{M <: FirstOrderMethod, A <: FirstOrderMethod} <:
       AbstractCompositeMethod
    manifold::M
    array::A
end

CompositeMethod(; manifold, array) = CompositeMethod(manifold, array)

# The method that steps the leaf `x`. A parameter set is not a leaf, and is a `MethodError`.
leafmethod(method::CompositeMethod, ::Manifold) = method.manifold
leafmethod(method::CompositeMethod, ::AbstractArray) = method.array

"""
    default_step_size(method)

The fixed step size a [`TrainingOptimizer`](@ref) takes for `method` if its keyword `linesearch`, or
`step_size` for an [`OptimizationProblem`](@ref), is not given: `1e-2` for
[`GradientMethod`](@ref), [`MomentumMethod`](@ref) and [`DirectMomentum`](@ref), and
`DEFAULT_LEARNING_RATE = 1e-3` for the [`AdamFamily`](@ref), whose direction has a magnitude
that does not depend on the gradient. That magnitude differs between the members: ``\\approx{}1``
per component for [`Adam`](@ref), ``\\approx{}1`` in total for [`ScalarMomentAdam`](@ref) and
[`DirectScalarMomentAdam`](@ref), and ``\\approx{}1`` per off-diagonal entry of the vertical part
and per column of the horizontal part for [`FactoredStiefelAdam`](@ref), ``\\approx{}k`` in total on
``\\mathrm{St}(k, M)``. At the same step size, their steps on a [`StiefelManifold`](@ref) are
therefore shorter than [`Adam`](@ref)'s.

A [`CompositeMethod`](@ref) steps all of its leaves at one step size, so its default is the one its
two methods agree on, and an `ArgumentError` asking for the keyword where they disagree. A method that
is none of these has no default and raises an `ArgumentError`.
"""
default_step_size(::Union{GradientMethod, MomentumMethod, DirectMomentum}) = 1.0e-2
default_step_size(::AdamFamily) = DEFAULT_LEARNING_RATE

function default_step_size(method::CompositeMethod)
    (; manifold, array) = method
    η, η′ = default_step_size(manifold), default_step_size(array)
    η == η′ || throw(ArgumentError(
        "the two methods of a CompositeMethod, $(nameof(typeof(manifold))) and " *
        "$(nameof(typeof(array))), have different default step sizes, $(η) and $(η′); " *
        "pass `linesearch`, or `step_size` to the training loop of an `OptimizationProblem`"))
    η
end
function default_step_size(method)
    throw(ArgumentError(
        "$(typeof(method)) has no default step size; pass one with the keyword `step_size`"))
end

function _check_old_core_fields(m)
    name = nameof(typeof(m))
    m.linesearch === nothing || throw(ArgumentError(
        "the line search in a `$(name)` belongs to the solve of an `OptimizationProblem`; " *
        "`Optimizer` and `TrainingOptimizer` take theirs as the keyword `linesearch`"))
    if hasfield(typeof(m), :representation) && m.representation !== nothing
        throw(ArgumentError(
            "the representation in a `$(name)` belongs to the solve of an " *
            "`OptimizationProblem`; `Optimizer` and `TrainingOptimizer` do not accept a `Representation`"))
    end
    nothing
end

# The conversion `Optimizer` and `TrainingOptimizer` apply once, to the element type of the
# parameters. A method without coefficients is returned as it is.
change_precision(::Type, method::OptimizerMethod) = method
function change_precision(::Type, method::Union{GradientMethod, QuasiNewtonOptimizerMethod})
    _check_old_core_fields(method)
    method
end
function change_precision(::Type, method::Newton)
    _check_old_core_fields(method)
    method.modification === nothing || throw(ArgumentError(
        "the modification in a `Newton` belongs to the solve of an `OptimizationProblem`; " *
        "`Optimizer` and `TrainingOptimizer` do not accept one"))
    method
end
function change_precision(::Type{T}, m::MomentumMethod) where {T}
    _check_old_core_fields(m)
    MomentumMethod{T}(m.α)
end
function change_precision(::Type{T}, m::Adam) where {T}
    _check_old_core_fields(m)
    Adam{T}(m.β₁, m.β₂, m.δ)
end
function change_precision(::Type{T}, m::ScalarMomentAdam) where {T}
    _check_old_core_fields(m)
    m.α_max === nothing || throw(ArgumentError(
        "`α_max` in a `ScalarMomentAdam` belongs to the solve of an `OptimizationProblem`; " *
        "`Optimizer` and `TrainingOptimizer` do not accept `α_max` on `ScalarMomentAdam`"))
    ScalarMomentAdam{T}(m.β₁, m.β₂, m.δ, m.ambient_norm)
end
function change_precision(::Type{T}, m::AdamWithEuclideanDecay) where {T}
    _check_old_core_fields(m)
    AdamWithEuclideanDecay{T}(m.β₁, m.β₂, m.δ, m.λ)
end
# The inner constructors of the direct Stiefel methods convert their coefficients to `T`.
function change_precision(::Type{T}, m::DirectMomentum) where {T}
    DirectMomentum{T}(m.α, m.metric, m.transport)
end
function change_precision(::Type{T}, m::DirectScalarMomentAdam) where {T}
    DirectScalarMomentAdam{T}(m.β₁, m.β₂, m.δ, m.α_max, m.metric, m.transport)
end
function change_precision(::Type{T}, m::FactoredStiefelAdam) where {T}
    _check_old_core_fields(m)
    FactoredStiefelAdam{T}(m.β₁, m.β₂, m.δ, m.α_max, m.metric, m.transport)
end
function change_precision(::Type{T}, m::CompositeMethod) where {T}
    CompositeMethod(change_precision(T, m.manifold), change_precision(T, m.array))
end

# The first-order methods below print as a call of their keyword constructor that gives an
# equal method. `repr` keeps the element type of a `Float16` or `Float32` number: `0.9f0`, not `0.9`.
# A `BigFloat` number prints as its digits, which evaluate to a `Float64`.
function _show_core_options(io::IO, alg, has_prior::Bool)
    if alg.linesearch !== nothing
        print(io, has_prior ? ", " : "; ", "linesearch = ", alg.linesearch)
        has_prior = true
    end
    if hasfield(typeof(alg), :representation) && alg.representation !== nothing
        print(io, has_prior ? ", " : "; ", "representation = ", alg.representation)
    end
    nothing
end

function Base.show(io::IO, alg::GradientMethod)
    print(io, "GradientMethod(")
    _show_core_options(io, alg, false)
    print(io, ")")
end
function Base.show(io::IO, alg::MomentumMethod)
    print(io, "MomentumMethod(; α = ", repr(alg.α))
    _show_core_options(io, alg, true)
    print(io, ")")
end
function Base.show(io::IO, alg::Adam)
    print(io, "Adam(; β₁ = ", repr(alg.β₁), ", β₂ = ", repr(alg.β₂), ", δ = ", repr(alg.δ))
    _show_core_options(io, alg, true)
    print(io, ")")
end
function Base.show(io::IO, alg::ScalarMomentAdam)
    print(io, "ScalarMomentAdam(; β₁ = ", repr(alg.β₁), ", β₂ = ", repr(alg.β₂),
        ", δ = ", repr(alg.δ))
    alg.ambient_norm && print(io, ", ambient_norm = true")
    alg.α_max === nothing || print(io, ", α_max = ", repr(alg.α_max))
    _show_core_options(io, alg, true)
    print(io, ")")
end
function Base.show(io::IO, alg::AdamWithEuclideanDecay)
    print(io, "AdamWithEuclideanDecay(; β₁ = ", repr(alg.β₁), ", β₂ = ", repr(alg.β₂),
        ", δ = ", repr(alg.δ), ", λ = ", repr(alg.λ))
    _show_core_options(io, alg, true)
    print(io, ")")
end
function Base.show(io::IO, alg::FactoredStiefelAdam)
    print(io, "FactoredStiefelAdam(; β₁ = ", repr(alg.β₁), ", β₂ = ", repr(alg.β₂),
        ", δ = ", repr(alg.δ), ", α_max = ", repr(alg.α_max),
        ", metric = ", alg.metric, ", transport = ", alg.transport)
    _show_core_options(io, alg, true)
    print(io, ")")
end
function Base.show(io::IO, mod::GradientRegularization)
    print(io, GradientRegularization, "(; H = ", repr(mod.H), ")")
end
function Base.show(io::IO, alg::Newton)
    print(io, "Newton")
    alg.linesearch === nothing && alg.modification === nothing && return nothing
    print(io, "(")
    _show_core_options(io, alg, false)
    if alg.modification !== nothing
        print(io, alg.linesearch === nothing ? "; " : ", ", "modification = ", alg.modification)
    end
    print(io, ")")
end
function Base.show(io::IO, alg::Union{BFGS, DFP})
    print(io, nameof(typeof(alg)))
    alg.linesearch === nothing && alg.representation === nothing && return nothing
    print(io, "(")
    _show_core_options(io, alg, false)
    print(io, ")")
end
function Base.show(io::IO, alg::LBFGS)
    print(io, "LBFGS(memory = ", alg.memory, ", initial = :", alg.initial)
    _show_core_options(io, alg, true)
    print(io, ")")
end
