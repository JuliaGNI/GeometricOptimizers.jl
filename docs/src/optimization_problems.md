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

[`GradientMethod`](@ref), [`MomentumMethod`](@ref), [`Adam`](@ref) and [`ScalarMomentAdam`](@ref) run
on a [`SymplecticStiefelManifold`](@ref) and a [`BiorthogonalManifold`](@ref), as the start and as a
leaf of a tree, with [`GeometricOptimizers.Lift`](@ref) and either retraction. Here the loss is half the
squared distance to a point of the manifold:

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

"No" holds in exact arithmetic. With `representation = nothing`, [`ScalarMomentAdam`](@ref) takes the
representation of each leaf from its type: `Ambient(; transport = RotationTransport())` on a Stiefel or a
Grassmann leaf and `Lift()` on these two. A representation that is given holds for all leaves.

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

First-order methods on the solve core hold a line search of GeometricSolvers: `Static`,
`Backtracking`, `Bisection` or `StrongWolfe`. The searches that this package exports under the same
names are those of SimpleSolvers, which [`Optimizer`](@ref) takes, so the ones here are qualified:

```@example problem
method = GradientMethod(; linesearch = GeometricSolvers.Backtracking(; expand = true))
x, status = solve(prob, [-1.2, 1.0], method, [10.0, 1.0]; g_reltol = 1e-4)
status.code, status.f_calls, status.g_calls
```

The default for `GradientMethod` is `StrongWolfe(; approximate = true)` (see the table above for
the defaults of the other first-order methods). The searches differ in what they evaluate at a trial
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
    "/optimization/first_order.jl", "/optimization/solver.jl"]
```
