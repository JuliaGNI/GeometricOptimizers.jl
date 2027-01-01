```@meta
CurrentModule = GeometricOptimizers
```

# Optimization Problems

An [`OptimizationProblem`](@ref) is the minimisation of a function `f(x, p)` over an iterate `x`,
with parameters `p`. It holds the functions alone: the start, the method and the parameters are
arguments of the solve. Supported starts are plain `AbstractArray`s, [`StiefelManifold`](@ref) and
[`GrassmannManifold`](@ref) points, and [`NeuralNetworkParameters.NetworkParameters`](@extref) trees of them with a uniform
concrete floating-point element type and backend.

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

`AutoForwardDiff()` runs on the host and supports plain host arrays as well as host
[`StiefelManifold`](@ref) and [`GrassmannManifold`](@ref) starts (differentiating with respect to
the underlying matrix `Y.A` into a plain Euclidean gradient buffer `g`); other `ADTypes` backends
such as `AutoZygote()` work on arrays and manifolds through the same wrapper. A start on a device
with `AutoForwardDiff()` or a [`NeuralNetworkParameters.NetworkParameters`](@extref) tree with any
`ADTypes` backend needs a function `gradient` or `value_and_gradient`.

## First-order methods and representations

On a [`StiefelManifold`](@ref), a [`GrassmannManifold`](@ref), or a [`NeuralNetworkParameters.NetworkParameters`](@extref)
tree containing them, `gradient(g, x, p)` writes the **Euclidean** gradient into `g` (a plain matrix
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
- [`GeometricOptimizers.Ambient`](@ref)`(; metric = CanonicalMetric(), transport = RotationTransport(), retraction = Cayley())`:
  represents tangent vectors as ambient ``N \times n`` matrices and retracts with
  [`cayley_direct!`](@ref), or on `StiefelManifold` with the geodesic of
  [A geodesic step without a section](@ref). `StiefelManifold` supports [`CanonicalMetric`](@ref) and
  [`EuclideanMetric`](@ref); `GrassmannManifold` supports [`CanonicalMetric`](@ref) only.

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
`GradientMethod`, `MomentumMethod`, and `ScalarMomentAdam` iterates, independent of the global
section chosen for `Lift`. The same holds for `Lift(; retraction = Geodesic())` and
`Ambient(; retraction = Geodesic())` on a `StiefelManifold`.

### A geodesic step without a section

`Ambient(; retraction = Geodesic())` steps along ``\exp(\alpha W)Y`` on a [`StiefelManifold`](@ref),
with no `GlobalSection` and no ``N \times N`` array. [`GradientMethod`](@ref),
[`MomentumMethod`](@ref) and [`ScalarMomentAdam`](@ref) take it, for a single point and for the
`StiefelManifold` leaves of a tree:

```@example geodesic
using GeometricOptimizers
using GeometricOptimizers: Ambient
using LinearAlgebra: Diagonal, tr
using Random: Xoshiro

# the plane of the two largest eigenvalues of `M`
M = Diagonal([6.0, 5.0, 3.0, 2.0, 1.0])
rayleigh = OptimizationProblem((Y, p) -> -tr(Y.A' * p * Y.A) / 2;
    gradient = (g, Y, p) -> (g .= -(p * Y.A); nothing))

Y₀ = rand(Xoshiro(1), StiefelManifold{Float64}, 5, 2)
method = GradientMethod(; representation = Ambient(; retraction = Geodesic()))
Y, status = solve(rayleigh, Y₀, method, M)
@assert status.code === GeometricOptimizers.SUCCESS && abs(status.f + 5.5) < 1e-8 # hide
status.code, status.f
```

| `retraction` | `transport` | manifolds | needs of the backend |
|:--|:--|:--|:--|
| `Cayley()` | `RotationTransport()`, `ProjectionTransport()`, `DifferentiatedCayleyTransport()` | `StiefelManifold`, `GrassmannManifold` | an `lu!` and its `ldiv!`, products, broadcasts and reductions |
| `Geodesic()` | `RotationTransport()`, `ProjectionTransport()` | `StiefelManifold` | products, broadcasts and reductions |

Any other combination raises an `ArgumentError` before the objective is evaluated. The limits of the
geodesic step are:

- **Algorithms.** `Geodesic(ScaledSquaring(θ))`, the default, and `Geodesic(NativePade(θ))`, both of
  `GeometricOptimizers`. Any other exponential algorithm raises an `ArgumentError`.
- **Metric.** The curve is the geodesic of [`CanonicalMetric`](@ref). With [`EuclideanMetric`](@ref)
  it is a retraction, and in general not the geodesic of that metric.
- **Step length.** The round-off stays of the order of ten machine epsilons for a step ``\alpha\xi``
  of norm up to ``2\pi``, and no step of `solve` is longer. For a longer step the error can grow much
  faster than the norm, depending on the shape and the direction, and the new point can lie far from
  the manifold. The step is not projected onto the manifold: `status.drift` shows the distance.
  `reorthonormalize_every` projects, but it does not recover the point of the geodesic.

[The Geodesic Step without a Section](@ref) derives the point, the transport and the slope.

## Manifold drift and periodic re-orthonormalisation

`status.drift` reports the distance of the iterate from its manifold constraint: `0` on vector
spaces, ``\|Y^T Y - I\|_F`` on [`StiefelManifold`](@ref) and [`GrassmannManifold`](@ref), and the
maximum across leaves on a [`NeuralNetworkParameters.NetworkParameters`](@extref) tree.

By default (`reorthonormalize_every = 0`), the solver never silently projects an iterate back onto
its manifold. Setting `reorthonormalize_every = m` (`m > 0`) in
[`GeometricOptimizers.OptimizationOptions`](@ref) (or as a keyword to `init`/`solve`) projects every
manifold leaf with [`GeometricOptimizers._cholesky_qr2`](@ref) on every `m`-th accepted step (and
re-orthogonalises the `Lift` complement against `Y`), then re-evaluates `(f, g, gnorm)` at the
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
| `NONFINITE` | the value or the gradient is not finite at the start, or the iterate, the value or the gradient is not finite at the next step |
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
    "/optimization/linefunction.jl", "/optimization/gradient.jl", "/optimization/first_order.jl",
    "/optimization/solver.jl"]
```
