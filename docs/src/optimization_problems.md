```@meta
CurrentModule = GeometricOptimizers
```

# Optimization Problems

An [`OptimizationProblem`](@ref) is the minimisation of a function `f(x, p)` over an iterate `x`,
with parameters `p`. It holds the functions alone: the start, the method and the parameters are
arguments of the solve. Supported starts are plain `AbstractArray`s, points of a
[`StiefelManifold`](@ref), a [`GrassmannManifold`](@ref), a [`SymplecticStiefelManifold`](@ref) or a
[`BiorthogonalManifold`](@ref), and [`NeuralNetworkParameters.NetworkParameters`](@extref) trees of
them with a uniform concrete floating-point element type and backend.

```@example problem
using GeometricOptimizers
using GeometricOptimizers: GeometricSolvers, step!!

f(x, p) = p[1] * (x[2] - x[1]^2)^2 + (p[2] - x[1])^2
function ∇f!(g, x, p)
    g[1] = -4 * p[1] * x[1] * (x[2] - x[1]^2) - 2 * (p[2] - x[1])
    g[2] = 2 * p[1] * (x[2] - x[1]^2)
end

prob = OptimizationProblem(f; gradient = ∇f!)
x, status = solve(prob, [-1.2, 1.0], GradientMethod(), [10.0, 1.0])
x
```

The gradient can have one of four forms:

- `gradient = ∇f!`, a function that writes the gradient into its first argument;
- `value_and_gradient`, a function `(g, x, p)` that writes the gradient into `g` and returns the value,
  for an objective whose value and gradient share their work;
- `gradient`, a backend of ADTypes such as `AutoZygote()`;
- no keyword, for `AutoForwardDiff()`.

`AutoForwardDiff()` runs on the host and supports plain host arrays as well as host points of the
four manifolds (differentiating with respect to the underlying matrix `Y.A` into a plain Euclidean
gradient buffer `g`); other `ADTypes` backends
such as `AutoZygote()` work on arrays and manifolds through the same wrapper. A start on a device
with `AutoForwardDiff()` or a [`NeuralNetworkParameters.NetworkParameters`](@extref) tree with any
`ADTypes` backend needs a function `gradient` or `value_and_gradient`.

## First-order methods and representations

On a manifold, or on a [`NeuralNetworkParameters.NetworkParameters`](@extref) tree that contains
manifold leaves, `gradient(g, x, p)` writes the **Euclidean** gradient into `g` (a plain matrix
of the shape of `x.A` for a manifold, or a `NetworkParameters` of plain arrays with the same keys
for a tree). The solve core converts it into the Riemannian gradient internally through the geometry
interface.

Every first-order method on the solve core accepts `linesearch` (a line search of GeometricSolvers,
or `nothing` for the method's default) and, except [`FactoredStiefelAdam`](@ref), `representation`
([`GeometricOptimizers.Lift`](@ref) or [`GeometricOptimizers.Ambient`](@ref), or `nothing` for the
method's default):

- [`GeometricOptimizers.Lift`](@ref)`(; retraction = Cayley())`: represents tangent vectors as
  horizontal lifts at a [`GlobalSection`](@ref) and retracts with [`Cayley`](@ref) or
  [`Geodesic`](@ref). Pass `rng = Xoshiro(seed)` to `init` or `solve` to thread a caller's random
  number generator into `GlobalSection` without perturbing `Random.default_rng()`.
- [`GeometricOptimizers.Ambient`](@ref)`(; metric = CanonicalMetric(), transport = RotationTransport())`:
  represents tangent vectors as ambient ``N \times n`` matrices and retracts with
  [`cayley_direct!`](@ref). `StiefelManifold` supports [`CanonicalMetric`](@ref) and
  [`EuclideanMetric`](@ref); `GrassmannManifold` supports [`CanonicalMetric`](@ref) only. There is no
  `Ambient` representation on a [`SymplecticStiefelManifold`](@ref) or a
  [`BiorthogonalManifold`](@ref), where it raises an `ArgumentError`.

The columns of the table on the representations and on the section describe the Stiefel and the
Grassmann manifold. [The symplectic Stiefel and the biorthogonal manifold](@ref) follow below.

| method | default `linesearch` | default `representation` | allowed on manifolds | section invariance |
|:--|:--|:--|:--|:--|
| [`GradientMethod`](@ref) | `StrongWolfe(; approximate = true)` | `Lift()` | `Lift`, `Ambient` | section-invariant; `Lift(Cayley)` matches `Ambient(CanonicalMetric, RotationTransport)` |
| [`MomentumMethod`](@ref) | `Backtracking(; expand = true)` | `Lift()` | `Lift`, `Ambient` | section-invariant; `Lift(Cayley)` matches `Ambient(CanonicalMetric, RotationTransport)` |
| [`Adam`](@ref) | `Static(1e-3)` | `Lift()` | `Lift` only (`Ambient` throws `ArgumentError`) | section-dependent on manifolds with nontrivial isotropy (e.g. Stiefel with ``N - n \ge 2``, Grassmann with ``N - n \ge 2`` or ``n \ge 2``) |
| [`AdamWithEuclideanDecay`](@ref) | `Static(1e-3)` | `Lift()` | `Lift` only (`Ambient` throws `ArgumentError`) | section-dependent as [`Adam`](@ref); decoupled decay acts on Euclidean leaves only |
| [`ScalarMomentAdam`](@ref) | `Static(1e-3)` | `Ambient(; transport = RotationTransport())` | `Ambient`, `Lift` | section-invariant; default `Ambient` holds no ``N \times N`` `GlobalSection` |
| [`FactoredStiefelAdam`](@ref) | `Static(1e-3)` | ambient from `(metric, transport)` | `StiefelManifold` only | section-free and left ``O(M)``-equivariant; supports `ProjectionTransport`, `DifferentiatedCayleyTransport`, and `RotationTransport` |

[`MomentumMethod`](@ref) retries with steepest descent if a searching line search rejects the
momentum direction. A step taken there restarts the momentum from `p = 0`, and a failed retry keeps
the momentum as it was. [`ScalarMomentAdam`](@ref) accepts an optional
`α_max` keyword that caps the step length by `α_max / (riemannian_norm(geo, pt, ξ) + δ)`, and
computes `ambient_norm = true` from the already-held Euclidean gradient without an extra gradient
evaluation.

`solve!(solver)` and `solve!(solver, x, p)` reset the method state before starting a fresh solve.
`step!!(solver, p)` preserves the method state across calls so minibatch loops retain their moments
and step counter. A caller that changes a manifold leaf of `solver.state.x` between two steps resets
the momentum or the tangent moments of that leaf, which belong to the tangent space at the old point.
Where the iterate is a single manifold point, the whole method state is reset, with the step counter.
A change of an array leaf keeps its moments.

In exact arithmetic, `Lift(; retraction = Cayley())` and
`Ambient(; metric = CanonicalMetric(), transport = RotationTransport())` produce the same
`GradientMethod`, `MomentumMethod`, and `ScalarMomentAdam` iterates on the Stiefel and the Grassmann
manifold, independent of the global section chosen for `Lift`.

## The symplectic Stiefel and the biorthogonal manifold

[`GradientMethod`](@ref), [`MomentumMethod`](@ref), [`Adam`](@ref), [`ScalarMomentAdam`](@ref),
[`BFGS`](@ref), [`DFP`](@ref) and [`LBFGS`](@ref) run on a [`SymplecticStiefelManifold`](@ref) and a
[`BiorthogonalManifold`](@ref), as the start and as a leaf of a tree, with
[`GeometricOptimizers.Lift`](@ref) and either retraction. Here the loss is half the squared distance to a
point of the manifold:

```@example problem
using Random: Xoshiro

C = rand(Xoshiro(9), SymplecticStiefelManifold{Float64}, 6, 2)
Y₀ = rand(Xoshiro(109), SymplecticStiefelManifold{Float64}, 6, 2)
distance = OptimizationProblem((Y, p) -> sum(abs2, Y .- p) / 2)
Y, status = solve(distance, Y₀, GradientMethod(), C.A)
status.code, status.f, status.drift
```

The metrics of these two manifolds are not invariant under the group that acts on them. The metric
gradient, the derivative of the loss with respect to the coordinates of a lift, and the inner product
of two lifts are therefore three different things, which
[Derivative and Step Bound of a Lift](@ref) derives. `gnorm` and `stepnorm` are norms in the metric, and
they do not depend on the section.

| method | reads | the path depends on the section |
|:--|:--|:--|
| [`GradientMethod`](@ref) | the gradient in the metric | no |
| [`MomentumMethod`](@ref) | the gradient in the metric | no |
| [`ScalarMomentAdam`](@ref) | the gradient in the metric and its norm | no |
| [`Adam`](@ref) | the derivative with respect to the coordinates | yes for ``n < N``, through its entrywise moments |
| [`BFGS`](@ref), [`DFP`](@ref) | the derivative, and the inverse ``M^{-1}`` of the metric | only where the test of ``Q`` against round-off acts |
| [`LBFGS`](@ref) | the derivative, and the inverse ``M^{-1}`` of the metric | no |

[Metrics that depend on the point](@ref) gives the formulas of the last three methods. "No" holds in exact
arithmetic. With `representation = nothing`, [`ScalarMomentAdam`](@ref) takes the representation of each
leaf from its type: `Ambient(; transport = RotationTransport())` on a Stiefel or a Grassmann leaf and
`Lift()` on these two. A representation that is given holds for all leaves.

These raise an `ArgumentError` on the two manifolds, also for one leaf of a tree:

- [`AdamWithEuclideanDecay`](@ref) and [`FactoredStiefelAdam`](@ref);
- `Ambient`, and `Geodesic(ProjectedSkew())`, whose lift must be skew-symmetric;
- `reorthonormalize_every > 0`, because there is no projection onto these manifolds;
- an element type other than `Float16`, `Float32` and `Float64`;
- a [`SymplecticStiefelManifold`](@ref) on a device, because its section is computed on the host.

**The momentum can ascend.** [`MomentumMethod`](@ref) keeps the coordinates of its momentum ``p`` while
the section moves. The metric is not invariant, so the norm of ``p`` can change on the way, and nothing
rescales it. The direction ``-(g + \alpha p)`` can also point uphill. With a searching line search, the
retry with steepest descent covers this case. A fixed step has no such guard.

**The iterate is never projected.** The drift from the manifold, ``\|U^T \mathbb{J} U - \mathbb{J}\|_F`` or
``\|\Psi^T \Phi - I\|_F``, grows with rounding. Its scale is ``\varepsilon\kappa^2``, for the machine
epsilon ``\varepsilon`` and the condition number ``\kappa`` of the point. This is an order of magnitude
and not a bound, because the rounding of the steps adds up. ``\kappa`` has no bound either, because
neither manifold is compact. A drift below 1 guarantees
that the matrix has full rank and a section, because all singular values of ``\mathbb{J}`` and of ``I``
are 1. A solve uses this bound twice. A finite start with a drift of 1 or more raises an `ArgumentError`,
and a start with a smaller drift is accepted as it is. A step to a point with a drift of 1 or more is not
taken, and the solve ends with `NONFINITE`.

**The symplectic metric has a limit of accuracy.** The norm in the metric of
[`SymplecticStiefelManifold`](@ref) needs the Cholesky factor of ``U^T U``, whose condition number is
``\kappa^2``. Near ``\kappa = 1/\sqrt{\varepsilon}`` the factorisation can fail, or the square of the norm
can round to a negative number. The norm of the gradient or of the step is then `NaN`, and the solve ends
with `NONFINITE` at the last iterate.

**A fixed step can diverge.** The gradient in the metric can grow with the third power of ``\|U\|`` on
the symplectic Stiefel manifold, so a step size that is small enough at one point is too large at another
([#189](https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/189)). The step bound
``\alpha\leq1/\rho(\xi)`` keeps the step away from the poles of the Cayley transform. It does not make
the loss decrease.

## Quasi-Newton methods

[`BFGS`](@ref), [`DFP`](@ref) and [`LBFGS`](@ref) take the direction ``-Q\nabla{}f(x)``, where ``Q``
approximates the inverse of the Hessian. They build ``Q`` from the gradients of the steps, and a step
needs no second derivative. They accept the starts of [`GradientMethod`](@ref), and the keywords
`linesearch` and `representation` of the first-order methods:

| method | default `linesearch` | `representation` on manifolds | memory for ``d`` intrinsic coordinates |
|:--|:--|:--|:--|
| [`BFGS`](@ref) | `StrongWolfe(; approximate = true)` | `Lift` only (`Ambient` throws `ArgumentError`) | one ``d \times d`` matrix |
| [`DFP`](@ref) | `StrongWolfe(; c₂ = 0.1, approximate = true)` | `Lift` only (`Ambient` throws `ArgumentError`) | one ``d \times d`` matrix |
| [`LBFGS`](@ref) | `StrongWolfe(; approximate = true)` | `Lift` (default), `Ambient` | `2 memory` tangent vectors and the two of the next pair |

In exact arithmetic the iterates on a [`StiefelManifold`](@ref) and a [`GrassmannManifold`](@ref) do
not depend on the section of `Lift`, and those of `LBFGS` with `Lift(; retraction = Cayley())` and
with `Ambient(; metric = CanonicalMetric(), transport = RotationTransport())` agree.

### The secant pairs

A step of length ``\alpha`` along ``\xi`` from ``x_k`` to ``x_{k+1}`` gives the pair

```math
\delta = \alpha\xi, \qquad \gamma = \nabla{}f(x_{k+1}) - \nabla{}f(x_k), \qquad \rho = \frac{1}{\delta^T\gamma}.
```

For a quadratic ``f`` with the Hessian ``B``, ``\gamma = B\delta``. So the next ``Q_+`` has to meet the
*secant equation* ``Q_+\gamma = \delta``.

On a manifold both vectors are tangent vectors at ``x_{k+1}``, and the metric replaces the Euclidean
inner product. In `Lift` they are coordinates in the moving frame of the section, which do not change
along the step. In `Ambient` the solve transports ``\xi``, the old gradient and all stored pairs to
``x_{k+1}``. On a [`SymplecticStiefelManifold`](@ref) and a [`BiorthogonalManifold`](@ref), ``\gamma`` is
a difference of derivatives and not a tangent vector, and the matrix ``M^{-1}`` takes the place of ``I``;
see [Metrics that depend on the point](@ref).

### The update of BFGS

The BFGS update is the symmetric ``Q_+`` that meets the secant equation and is nearest to ``Q`` in a
weighted Frobenius norm [nocedal2006numerical; Section 6.1](@cite):

```math
\min_{Q_+} \|W^{1/2}(Q_+ - Q)W^{1/2}\|_F \quad \text{subject to} \quad Q_+ = Q_+^T, \quad Q_+\gamma = \delta,
```

with any symmetric positive definite ``W`` for which ``W\delta = \gamma``. Such a ``W`` exists where
``\delta^T\gamma > 0``. Set ``\hat{Q} = W^{1/2}QW^{1/2}`` and ``v = W^{1/2}\delta = W^{-1/2}\gamma``. The
secant equation becomes ``\hat{Q}_+v = v``. In an orthonormal basis that begins with ``v/\|v\|`` it fixes
the first row and the first column of ``\hat{Q}_+``, and the nearest matrix keeps all other entries of
``\hat{Q}``:

```math
\hat{Q}_+ = P\hat{Q}P + \frac{vv^T}{v^Tv}, \qquad P = I - \frac{vv^T}{v^Tv}.
```

With ``v^Tv = \delta^T\gamma`` and ``W^{-1/2}PW^{1/2} = I - \rho\delta\gamma^T``, this is

```math
Q_+ = (I - \rho\delta\gamma^T)\,Q\,(I - \rho\gamma\delta^T) + \rho\delta\delta^T
    = Q - \rho\left(\delta(Q\gamma)^T + (Q\gamma)\delta^T\right) + \rho\left(1 + \rho\gamma^TQ\gamma\right)\delta\delta^T.
```

The solve evaluates the second form, with one product ``Q\gamma``. The first form shows that ``Q_+`` is
positive definite where ``Q`` is and ``\rho > 0``: ``z^TQ_+z = w^TQw + \rho(\delta^Tz)^2`` with
``w = z - \rho(\delta^Tz)\gamma``, and both terms vanish only for ``z = 0``.

```jldoctest quasi-newton
julia> using GeometricOptimizers

julia> using GeometricOptimizers: Ambient, GeometricSolvers

julia> rosenbrock = OptimizationProblem((x, p) -> 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2);

julia> x, status = solve(rosenbrock, [-1.2, 1.0], BFGS());

julia> status.code, round.(x; digits = 4)
(GeometricSolvers.SUCCESS, [1.0, 1.0])
```

### The update of DFP

DFP solves the same problem for the approximate Hessian ``B = Q^{-1}``, with ``B_+\delta = \gamma``. The
derivation above, with ``\delta`` and ``\gamma`` exchanged, gives

```math
B_+ = (I - \rho\gamma\delta^T)\,B\,(I - \rho\delta\gamma^T) + \rho\gamma\gamma^T,
```

and the Sherman–Morrison–Woodbury formula gives its inverse,

```math
Q_+ = Q - \frac{(Q\gamma)(Q\gamma)^T}{\gamma^TQ\gamma} + \frac{\delta\delta^T}{\delta^T\gamma}.
```

The update also divides by ``\gamma^TQ\gamma``, so a pair with ``\gamma^TQ\gamma \leq 0`` is not used.

```jldoctest quasi-newton
julia> x, status = solve(rosenbrock, [-1.2, 1.0], DFP());

julia> status.code, round.(x; digits = 4)
(GeometricSolvers.SUCCESS, [1.0, 1.0])
```

### The two loops of LBFGS

`LBFGS` holds the last `memory` pairs and applies the ``Q`` that they give from ``Q_0 = \theta{}I``,
without forming it. One BFGS update applied to a vector ``q`` is

```math
Q_+q = z + (a - b)\delta, \qquad a = \rho\delta^Tq, \quad z = Q(q - a\gamma), \quad b = \rho\gamma^Tz.
```

The product with ``Q`` is the same step with the pair before it. So a first loop runs from the newest
pair to the oldest, stores each ``a_i`` and replaces ``q`` by ``q - a_i\gamma_i``. Then ``z = \theta{}q``,
and a second loop runs from the oldest pair to the newest and replaces ``z`` by ``z + (a_i - b_i)\delta_i``
[nocedal2006numerical; Algorithm 7.4](@cite), [nocedal1980updating](@cite).

With `initial = :scaled`, ``\theta`` comes from the newest pair. It is the minimiser of
``\|\theta\gamma - \delta\|``, the scalar that is nearest to the secant equation:

```math
\theta = \frac{\delta^T\gamma}{\gamma^T\gamma}.
```

With `initial = :bfgs`, ``\theta = 1``. In exact arithmetic the directions are then those of `BFGS`, as
long as the memory holds every pair.

```jldoctest quasi-newton
julia> x, status = solve(rosenbrock, [-1.2, 1.0], LBFGS(; memory = 5));

julia> status.code, round.(x; digits = 4)
(GeometricSolvers.SUCCESS, [1.0, 1.0])

julia> rayleigh = OptimizationProblem((Y, p) -> -sum(p .* Y.A .^ 2) / 2);

julia> Y₀ = StiefelManifold(fill(0.5, 4, 1));

julia> Y, status = solve(rayleigh, Y₀, LBFGS(; representation = Ambient()), [1.0, 2.0, 3.0, 4.0]);

julia> status.code, round(status.f; digits = 8)
(GeometricSolvers.SUCCESS, -2.0)
```

### The tests and the restarts

These rules hold where no leaf is on a [`SymplecticStiefelManifold`](@ref) or a
[`BiorthogonalManifold`](@ref). [Metrics that depend on the point](@ref) has the changes for such a leaf.

The first step is ``-\nabla{}f``, with ``Q = I`` or an empty memory. After that:

- **Curvature test.** A pair is used only where ``\delta^T\gamma > 10^{-8}\|\delta\|\|\gamma\|``. The test
  does not depend on the scale of ``f`` or of ``x``. A pair that fails it leaves the memory and
  ``\theta`` as they are. On a vector space a step that meets the curvature condition of `StrongWolfe`
  has ``\delta^T\gamma \geq (1 - c_2)\alpha|\nabla{}f(x_k)^T\xi| > 0``. A step of `Static` or
  `Backtracking` can have a pair of negative curvature.
- **Direction.** In `LBFGS`, a direction that does not descend, or whose slope is `NaN`, gives a step
  along ``-\nabla{}f``, and the memory stays. `BFGS` and `DFP` keep ``Q`` where the gradient
  ``g = \nabla{}f`` in intrinsic coordinates meets
  ``g^TQg \geq \epsilon\|Q\|_F\|g\|^2``, with the machine precision ``\epsilon`` of the element type.
  Otherwise, and where ``g^TQg`` is `NaN`, the step sets ``Q = I`` and takes ``-\nabla{}f``. The next
  pair that passes the tests then updates ``\theta{}I`` in place of ``I``, with the
  ``\theta = \delta^T\gamma / \gamma^T\gamma`` of `LBFGS`. At the start, and where ``Q`` becomes ``I``
  for another reason, the next pair updates ``I``.

  The bound is there because a relative error ``\epsilon`` in the entries of ``Q`` can change
  ``g^TQg`` by as much as ``\epsilon\|Q\|_F\|g\|^2``, and below it round-off can hide the sign. Where
  the eigenvalues of ``Q`` differ by more than the precision, round-off can make one negative, and
  later updates can keep it. A direction that still descends can therefore be replaced. Both sides of
  the bound scale alike with ``f``, so it does not depend on the scale of ``f``. A zero gradient meets
  it, and keeps the memory of all three methods.
- **Restart.** Where the line search along a direction other than ``-\nabla{}f`` does not return
  `SUCCESS`, the step empties the memory and searches once more, along ``-\nabla{}f``. Each failed
  search adds 1 to `status.linesearch_failures`. A search along ``-\nabla{}f`` that returns `STALLED`
  ends the solve with that code. Where the gradient is zero, no search except `Static` returns
  `SUCCESS`, so a `step!!` there also adds 1, although the gradient test holds and its code is `SUCCESS`.
- **Changes by the caller.** Where the caller changes a manifold leaf of `solver.state.x`, the whole
  memory empties, because a pair couples all leaves. A change of an array leaf and a change of the
  parameters by `step!!(solver, p)` keep it. The step evaluates the gradient again first, so both
  gradients of a pair belong to one `p`.

### Transports that change the inner product

[`RotationTransport`](@ref) keeps the inner product of two transported vectors, and a stored pair keeps
its ``\delta^T\gamma``. [`ProjectionTransport`](@ref) and [`DifferentiatedCayleyTransport`](@ref) do not,
and two more rules hold for them in `LBFGS`:

- The solve computes ``\rho`` again after each transport. A stored pair that fails the curvature test at
  the new point has no effect in that step.
- **The cautious guard.** A new pair also has to meet
  ``\delta^T\gamma \geq \varepsilon\|\mathrm{grad} f(x_k)\|\|\delta\|^2`` with ``\varepsilon = 10^{-4}``.
  Li and Fukushima introduce this test on vector spaces [li2001global](@cite), and Huang, Absil and
  Gallivan on manifolds [huang2018riemannian](@cite). The value of ``\varepsilon`` is a choice of this
  package.

### Metrics that depend on the point

On a [`SymplecticStiefelManifold`](@ref) and a [`BiorthogonalManifold`](@ref) the matrix ``M`` of the
metric in the coordinates of a lift is not ``I``, and it changes from point to point. A gradient then has
two forms, the tangent vector ``g`` and the derivative ``d = Mg`` of
[Derivative and Step Bound of a Lift](@ref). In this subsection ``a^Tb`` is the dot product of the
coordinates, and ``\|v\|_x = \sqrt{v^TMv}`` is the norm in the metric at ``x``.

**The pair.** The step ``\delta = \alpha\xi`` is a tangent vector, and
``\gamma = d(x_{k+1}) - d(x_k)`` is a difference of derivatives. So ``\delta^T\gamma`` needs no metric. For
the change of ``f`` to second order, ``\gamma = B\delta`` with a matrix ``B`` that maps a tangent vector to a
derivative, and ``Q`` maps a derivative to a tangent vector. The updates of `BFGS` and `DFP` above hold as
written, and the direction is ``\xi = -Qd``. A change of the section by a matrix ``P`` gives the
coordinates ``P\delta``, ``P^{-T}\gamma`` and ``PQP^T``, and each term of the updates transforms like
``Q``. A difference of ``g`` transforms like ``\delta``, so it cannot take the place of ``\gamma``.

**The initial matrix.** A matrix that maps a derivative to a tangent vector and holds no information on
``f`` is ``M^{-1}``, and ``-M^{-1}d = -g`` is steepest descent. It is ``M^{-1}`` that takes the place of
``I``. Its closed form is in [Derivative and Step Bound of a Lift](@ref), and no linear system is solved
for it. `BFGS` and `DFP` form ``M^{-1}`` when the first pair comes into use, at the start of the step of
that pair. Until then the direction is ``-g`` at the present point.

**The two loops of LBFGS.** The recursion starts from ``q = d``. The first loop subtracts multiples of
``\gamma_i``, so ``q`` stays a derivative. Then ``z = \theta{}M^{-1}q`` is a tangent vector, and the second
loop adds multiples of ``\delta_i``. With `initial = :scaled`, ``M`` is the metric at the present point. With
`initial = :bfgs`, ``\theta = 1`` and ``M`` is the metric at the start of the step that gave the first pair
after the memory was last empty, also where the memory has dropped that pair. The steps are then those of
`BFGS` in exact arithmetic, as long as the memory holds every pair.

**The scale.** The tangent vector of ``\gamma`` is ``M^{-1}\gamma``, and ``\theta`` minimises
``\|\theta{}M^{-1}\gamma - \delta\|_x``. The derivative of the square with respect to ``\theta`` is
``2(\theta\gamma^TM^{-1}\gamma - \delta^T\gamma)``, which vanishes for

```math
\theta = \frac{\delta^T\gamma}{\gamma^TM^{-1}\gamma}.
```

`LBFGS(; initial = :scaled)` takes this ``\theta`` from its newest pair, with ``M`` at the new point of that
pair. `BFGS` and `DFP` take it after the test ``d^TQd \geq \epsilon\|Q\|_F\|d\|^2`` replaced ``Q``, with
``M`` at the start of the step of the next pair. Their update then starts from ``\theta{}M^{-1}``. Where
that pair fails a test below, the first pair in use after it updates ``M^{-1}``.

**Both tests hold for every pair of the three methods**, also in a tree with one such leaf:

- the curvature test ``\delta^T\gamma > 10^{-8}\|\delta\|_{x_{k+1}}\sqrt{\gamma^TM^{-1}\gamma}``, with ``M`` at
  ``x_{k+1}``. By the Cauchy–Schwarz inequality the left side is at most the product of the two norms;
- the cautious guard ``\delta^T\gamma \geq 10^{-4}\|\mathrm{grad} f(x_k)\|_{x_k}\|\delta\|^2_{x_{k+1}}``.

**A pair that fails a test empties the memory**, and the next step is along ``-g``. Elsewhere such a pair
leaves the memory as it is.

With `Cayley`, a step that meets the Wolfe conditions can fail the tests. The pair has
``\delta^T\gamma = \alpha\left(d(x_{k+1})^T\xi - d(x_k)^T\xi\right)``, and the slope of the search at ``\alpha`` is
``d(x_{k+1})^TW(\alpha)`` with the velocity ``W(\alpha)`` of [Derivative and Step Bound of a Lift](@ref),
which in general is not ``\xi``. So ``\delta^T\gamma`` is not ``\alpha`` times the change of the slope, and
the curvature condition does not imply ``\delta^T\gamma > 0``. With `Geodesic`, ``W(\alpha) = \xi`` and it
does, but the cautious guard can still reject the pair.

**Where the path depends on the section.** Every scalar above is the same for all sections, except
``\|Q\|_F`` and ``\|d\|`` in the test ``d^TQd \geq \epsilon\|Q\|_F\|d\|^2`` of `BFGS` and `DFP`. This test
reads the stored entries, because it is about their round-off. Where it replaces ``Q`` for one section and
not for another, the two paths differ. This occurs in `Float32` for two sections that differ by a group
element of condition number 32. The path of `LBFGS` does not depend on the section in exact arithmetic.

```jldoctest quasi-newton
julia> distance = OptimizationProblem((U, C) -> sum(abs2, U .- C) / 2);

julia> U₀ = SymplecticStiefelManifold([1.0 2.0; 0.0 1.0]);

julia> U, status = solve(distance, U₀, LBFGS(), [2.0 2.0; 0.0 1.0]);

julia> status.code, round(status.f; digits = 4), status.drift < 1e-12
(GeometricSolvers.SUCCESS, 0.0578, true)
```

### When the methods converge

Each statement is about exact arithmetic on ``\mathbb{R}^n``, and about step lengths that meet the Wolfe
conditions.

- **BFGS.** Let ``f`` be twice continuously differentiable, with a convex level set of ``x_0`` on which
  the eigenvalues of the Hessian are between two positive constants. Then the iterates converge to the
  minimiser from every symmetric positive definite ``Q_0``
  [nocedal2006numerical; Section 6.4](@cite). Where the Hessian is also Lipschitz continuous at the
  minimiser, and the line search tries ``\alpha = 1`` first, the rate is superlinear
  [nocedal2006numerical; Section 6.4](@cite).
- **DFP.** Byrd, Nocedal and Yuan prove the convergence on such functions for the convex combinations of
  the two updates, but not for DFP itself [byrd1987global](@cite). On a quadratic with a positive
  definite Hessian and with exact line searches, DFP and BFGS end after at most ``n`` steps
  [nocedal2006numerical; Section 6.3](@cite).
- **LBFGS.** Under the conditions of the first item, the iterates converge R-linearly, if the initial
  matrices and their inverses are bounded [liu1989limited](@cite).
- **Functions that are not convex.** None of these statements holds there. Li and Fukushima show
  ``\liminf \|\nabla{}f(x_k)\| = 0`` for BFGS *with the cautious test*, where the level set of ``x_0`` is
  bounded and the gradient is Lipschitz continuous on it [li2001global](@cite). Huang, Absil and
  Gallivan give a Riemannian form, for an isometric transport, a compact level set of ``x_0``, and an
  ``f`` that is Lipschitz continuously differentiable with respect to that transport on the level set
  [huang2018riemannian; Theorem 4.2](@cite). The solve uses the cautious test only for a transport that is
  not isometric, so neither result covers it.
- **The symplectic Stiefel and the biorthogonal manifold.** No statement of this list covers them. The
  result of Li and Fukushima is for vector spaces, where one inner product holds at all points. That of
  Huang, Absil and Gallivan assumes an isometric transport, a compact level set of ``x_0``, and an ``f``
  that is Lipschitz continuously differentiable with respect to that transport on the level set. The
  transport of a solve here keeps the coordinates of a lift, while the metric changes with the point, so
  it does not keep the inner product. The manifolds are not compact either, so the level set of ``x_0``
  need not be compact.

### The range of the objective

The tests solve eleven problems, on vectors, manifolds and a parameter tree, in `Float32` and
`Float64`. `LBFGS` is tested on all of them with the objective multiplied by ``3 \cdot 10^{-8}`` and by
``3 \cdot 10^{8}``. `BFGS` is tested on all of them at ``3 \cdot 10^{8}``, and at
``3 \cdot 10^{-8}`` on the Rosenbrock function.

`BFGS` has a limit at a small scale. The inverse Hessian of ``\sigma{}f`` is that of ``f`` divided by
``\sigma``, so for a small ``\sigma`` the first matrix ``Q_0 = I`` is much smaller than the inverse
Hessian. A solve can then need several times the iterations, and in `Float32` it can end with
`STALLED`. In `LBFGS(; initial = :scaled)` the matrix ``\theta{}I`` takes the place of ``I`` from the
first pair on, and it has the scale of the inverse Hessian.

There is no claim for `DFP`. No method has one for a scaled ``x``: the first step is ``-\nabla{}f``,
whose length depends on the units of ``x`` and ``f``.

## Manifold drift and periodic re-orthonormalisation

`status.drift` reports the distance of the iterate from its manifold constraint: `0` on vector
spaces, ``\|Y^T Y - I\|_F`` on [`StiefelManifold`](@ref) and [`GrassmannManifold`](@ref),
``\|U^T \mathbb{J} U - \mathbb{J}\|_F`` on [`SymplecticStiefelManifold`](@ref),
``\|\Psi^T \Phi - I\|_F`` on [`BiorthogonalManifold`](@ref), and the maximum across leaves on a
[`NeuralNetworkParameters.NetworkParameters`](@extref) tree.

By default (`reorthonormalize_every = 0`), the solver never silently projects an iterate back onto
its manifold. Setting `reorthonormalize_every = m` (`m > 0`) in
[`GeometricOptimizers.OptimizationOptions`](@ref) (or as a keyword to `init`/`solve`) projects every
Stiefel and Grassmann leaf with [`GeometricOptimizers._cholesky_qr2`](@ref) on every `m`-th accepted
step (and re-orthogonalises the `Lift` complement against `Y`), then re-evaluates `(f, g, gnorm)` at the
projected point so `status` holds a consistent triple. If `_cholesky_qr2` fails on a rank-deficient
or non-finite matrix, the solve stops with `NONFINITE`.

## The status and its return codes

`solve` returns the last iterate and an [`GeometricOptimizers.OptimizationStatus`](@ref):

```@example problem
status
```

| code | the solve ended because |
|:--|:--|
| `SUCCESS` | the gradient test holds |
| `STALLED` | it makes no more progress, and the gradient test does not hold |
| `MAXITERS` | it reached `max_iterations` |
| `NONFINITE` | the value or the gradient is not finite at the start, or the iterate, the value or the gradient is not finite at the next step; on the symplectic Stiefel and the biorthogonal manifold also where the next iterate has a drift of 1 or more, and on the symplectic Stiefel manifold where the norm of the gradient or of the step is `NaN` |
| `LINESEARCH_FAILED` | the line search found no step that keeps or lowers the objective |

The gradient test is ``\|\nabla f(x)\| \leq \max(g_\mathrm{abstol}, g_\mathrm{reltol} \|\nabla f(x_0)\|)``
with the start ``x_0`` of the solve. By default `g_abstol` is 0 and `g_reltol` is the square root of
the machine epsilon. The keywords of [`GeometricOptimizers.OptimizationOptions`](@ref) set them, for
`solve` and for `init`:

```@example problem
x, status = solve(prob, [-1.2, 1.0], GradientMethod(), [10.0, 1.0]; g_reltol = 1e-4, max_iterations = 500)
status.code, status.iterations, status.gnorm
```

!!! note "A start near the minimiser"
    The gradient at a start near the minimiser is small, which makes the relative gradient test
    strict: it can lie below the rounding error of the gradient, and the solve then ends with
    `STALLED`. Set `g_abstol` to the gradient norm that the application needs. The same holds for a
    second `solve!` from a solution.

## A caller's loop

`init` prepares a solver, and [`GeometricOptimizers.step!!`](@ref) takes one step and returns the status.
`solve!(solver)` runs the same steps until a stop test holds. A step does not read `max_iterations`, so
the loop has its own cap:

```@example problem
solver = init(prob, [-1.2, 1.0], GradientMethod(), [10.0, 1.0])
for k in 1:500
    step!!(solver).code === GeometricOptimizers.MAXITERS || break
end
solver.state.x, solver.state.iterations
```

`step!!(solver)` starts from the value and the gradient that the step before it left. A loop that changes
the parameters between two steps passes them to the step, which then evaluates the value and the gradient
at the iterate again:

```@example problem
p = [10.0, 1.0]
solver = init(prob, [-1.2, 1.0], GradientMethod(), p)
for k in 1:20
    p[2] = 1 + k / 20
    step!!(solver, p)
end
solver.p, solver.state.x
```

Passing `p` declares the change, so it is needed also for an array that the caller changed in place, as
here, for data that the objective reads from elsewhere, and after a change of `solver.state.x`. The
gradient test of the steps that follow is relative to the gradient at that iterate.

## The line search

The methods on the solve core hold a line search of GeometricSolvers: `Static`,
`Backtracking`, `Bisection` or `StrongWolfe`. The searches that this package exports under the same
names are those of SimpleSolvers, which [`Optimizer`](@ref) takes, so the ones here are qualified:

```@example problem
method = GradientMethod(; linesearch = GeometricSolvers.Backtracking(; expand = true))
x, status = solve(prob, [-1.2, 1.0], method, [10.0, 1.0]; g_reltol = 1e-4)
status.code, status.f_calls, status.g_calls
```

The default for `GradientMethod` is `StrongWolfe(; approximate = true)` (see the tables above for
the defaults of the other methods). The searches differ in what they evaluate at a trial
and in what they can decide:

- `Static` takes a fixed step and evaluates nothing before it. Its step does not adapt to the objective.
- `Backtracking` evaluates values. Where the decrease along the direction is below the rounding error of
  the objective, as with a large constant offset, a comparison of values does not show it.
- `Bisection` evaluates slopes, each from a gradient.
- `StrongWolfe` evaluates values, and a slope where the value passes. With `approximate = true` it also
  accepts a step by its slope where the change of the value is within its rounding error. With a
  `value_and_gradient` it takes both at every trial.

`status.linesearch_failures` counts the searches that did not reach their own condition.

## Reference

```@autodocs
Modules = [GeometricOptimizers]
Pages = ["/optimization/problem.jl", "/optimization/options.jl", "/optimization/geometry.jl",
    "/optimization/section_geometry.jl", "/optimization/linefunction.jl", "/optimization/gradient.jl",
    "/optimization/first_order.jl", "/optimization/quasi_newton.jl", "/optimization/solver.jl"]
```
