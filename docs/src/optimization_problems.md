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
- neither `gradient` nor `value_and_gradient`, for `AutoForwardDiff()`.

`AutoForwardDiff()` runs on the host and supports plain host arrays as well as host points of the
four manifolds (differentiating with respect to the underlying matrix `Y.A` into a plain Euclidean
gradient buffer `g`); other `ADTypes` backends
such as `AutoZygote()` work on arrays and manifolds through the same wrapper. A start on a device
with `AutoForwardDiff()` or a [`NeuralNetworkParameters.NetworkParameters`](@extref) tree with any
`ADTypes` backend needs a function `gradient` or `value_and_gradient`.

The keyword `hessian` gives [`Newton`](@ref) a Hessian in place of the automatic one, as
[A Hessian from the caller](@ref) describes. The other methods ignore it. The keyword `hvp` gives
[`RiemannianTrustRegion`](@ref) the product of the Hessian with a vector, as [The Trust Region](@ref)
describes, and the other methods ignore it too.

## First-order methods and representations

On a manifold, or on a [`NeuralNetworkParameters.NetworkParameters`](@extref) tree that contains
manifold leaves, `gradient(g, x, p)` writes the **Euclidean** gradient into `g` (a plain matrix
of the shape of `x.A` for a manifold, or a `NetworkParameters` of plain arrays with the same keys
for a tree). The solve core converts it into the Riemannian gradient internally through the geometry
interface.

[`ProximalGradient`](@ref) minimises the sum of `f` and a nonsmooth term on a manifold. It takes neither a
line search nor a representation, and it has a page of its own, [The Proximal Gradient Method](@ref).

Every other first-order method on the solve core accepts `linesearch` (a line search of GeometricSolvers,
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
  [`EuclideanMetric`](@ref); `GrassmannManifold` supports [`CanonicalMetric`](@ref) only. On a
  [`SymplecticStiefelManifold`](@ref), `CanonicalMetric()` stands for the default metric of that
  manifold, [`CanonicalLikeMetric`](@ref) is its second metric, and
  [A symplectic step without a section](@ref) describes the representation. There is no `Ambient`
  representation on a [`BiorthogonalManifold`](@ref), where it raises an `ArgumentError`.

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
manifold, independent of the global section chosen for `Lift`. The same holds for
`Lift(; retraction = Geodesic())` and `Ambient(; retraction = Geodesic())` on a `StiefelManifold`, and
for both retractions on a [`SymplecticStiefelManifold`](@ref).

### A geodesic step without a section

`Ambient(; retraction = Geodesic())` steps along ``\exp(\alpha W)Y`` on a [`StiefelManifold`](@ref),
with no `GlobalSection` and no ``N \times N`` array. [`GradientMethod`](@ref),
[`MomentumMethod`](@ref), [`ScalarMomentAdam`](@ref) and [`LBFGS`](@ref) take it, for a single point
and for the `StiefelManifold` leaves of a tree:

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
| `Cayley()` | `RotationTransport()`, `ProjectionTransport()`, `DifferentiatedCayleyTransport()` | `StiefelManifold`, `GrassmannManifold`, `SymplecticStiefelManifold` | an `lu!` and its `ldiv!`, products, broadcasts and reductions |
| `Geodesic()` | `RotationTransport()`, `ProjectionTransport()` | `StiefelManifold`, `SymplecticStiefelManifold` | products, broadcasts and reductions |

Any other combination raises an `ArgumentError` before the objective is evaluated. The limits of the
geodesic step on a `StiefelManifold` are:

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

## The symplectic Stiefel and the biorthogonal manifold

[`GradientMethod`](@ref), [`MomentumMethod`](@ref), [`Adam`](@ref) and [`ScalarMomentAdam`](@ref) run
on a [`SymplecticStiefelManifold`](@ref) and a [`BiorthogonalManifold`](@ref), as the start and as a
leaf of a tree, with [`GeometricOptimizers.Lift`](@ref) and either retraction. The symplectic Stiefel
manifold also takes [`GeometricOptimizers.Ambient`](@ref), which
[A symplectic step without a section](@ref) describes. Here the loss is half the squared distance to a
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

"No" holds in exact arithmetic. With `representation = nothing`, [`ScalarMomentAdam`](@ref) takes the
representation of each leaf from its type: `Ambient(; transport = RotationTransport())` on a Stiefel or a
Grassmann leaf and `Lift()` on these two. A representation that is given holds for all leaves.

These raise an `ArgumentError` on the two manifolds, also for one leaf of a tree:

- [`AdamWithEuclideanDecay`](@ref) and [`FactoredStiefelAdam`](@ref);
- the [Quasi-Newton methods](@ref) [`BFGS`](@ref), [`DFP`](@ref) and [`LBFGS`](@ref);
- [`Newton`](@ref), which takes vectors only and refuses every manifold;
- `Geodesic(ProjectedSkew())`, whose lift must be skew-symmetric;
- `Ambient` on a [`BiorthogonalManifold`](@ref), and on a [`SymplecticStiefelManifold`](@ref) with
  [`EuclideanMetric`](@ref) or with [`Adam`](@ref), whose entrywise moments need the coordinates of a
  lift;
- `reorthonormalize_every > 0` where the start is or holds a [`BiorthogonalManifold`](@ref), which has
  no projection;
- an element type other than `Float16`, `Float32` and `Float64`;
- a [`SymplecticStiefelManifold`](@ref) on a device with `Lift`, because its section is computed on the
  host.

**The momentum can ascend.** [`MomentumMethod`](@ref) with `Lift` keeps the coordinates of its momentum
``p`` while the section moves, and with `Ambient` it transports ``p``. The metric is not invariant, so
the norm of ``p`` can change on the way, and nothing rescales it. The direction ``-(g + \alpha p)`` can
also point uphill. With a searching line search, the retry with steepest descent covers this case. A
fixed step has no such guard.

**The iterate is not projected by default.** `reorthonormalize_every` projects it on a
[`SymplecticStiefelManifold`](@ref), and nothing does on a [`BiorthogonalManifold`](@ref). The drift from
the manifold, ``\|U^T \mathbb{J} U - \mathbb{J}\|_F`` or ``\|\Psi^T \Phi - I\|_F``, grows with rounding.
Its scale is ``\varepsilon\kappa^2``, for the machine epsilon ``\varepsilon`` and the condition number
``\kappa`` of the point. This is an order of magnitude and not a bound, because the rounding of the steps
adds up. ``\kappa`` has no bound either, because neither manifold is compact. A drift below 1 guarantees
that the matrix has full rank, because all singular values of ``\mathbb{J}`` and of ``I`` are 1. The
section of `Lift` and the metric both need full rank. A solve uses this bound twice. A finite start with
a drift of 1 or more raises an `ArgumentError`, and a start with a smaller drift is accepted as it is. A
step to a point with a drift of 1 or more is not taken, and the solve ends with `NONFINITE`.

**The symplectic metric has a limit of accuracy.** The norm in the default metric of
[`SymplecticStiefelManifold`](@ref) needs the Cholesky factor of ``U^T U``, whose condition number is
``\kappa^2``. Near ``\kappa = 1/\sqrt{\varepsilon}`` the factorisation can fail, or the square of the norm
can round to a negative number. The norm of the gradient or of the step is then `NaN`, and the solve ends
with `NONFINITE` at the last iterate. With [`CanonicalLikeMetric`](@ref) the gradient needs the factor
and the norm does not, and a failed factorisation ends the solve in the same way.

**A fixed step can diverge.** The gradient in either metric can grow with the third power of ``\|U\|`` on
the symplectic Stiefel manifold, so a step size that is small enough at one point is too large at another
([#189](https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/189)). The step bound
``\alpha\leq1/\rho(\xi)`` keeps the step away from the poles of the Cayley transform. It does not make
the loss decrease.

### A symplectic step without a section

[`GradientMethod`](@ref), [`MomentumMethod`](@ref) and [`ScalarMomentAdam`](@ref) take
`representation = Ambient()` on a [`SymplecticStiefelManifold`](@ref), as the start and as a leaf of a
tree, in a solve and in the training loop. A tangent vector is then a ``2N \times 2n`` matrix. The state
holds no [`GlobalSection`](@ref) and no ``2N \times 2N`` array, and a step builds none:

```@example problem
using GeometricOptimizers: Ambient

method = GradientMethod(; representation = Ambient(; retraction = Geodesic()))
Y_ambient, status = solve(distance, Y₀, method, C.A)
@assert status.code === GeometricOptimizers.SUCCESS # hide
status.code, status.f, status.drift
```

A step follows a curve of the generator ``W``, which has a rank of at most ``4n`` and satisfies
``WU = \xi`` for a tangent ``\xi``. With the symplectic adjoint
``M^+ = \mathbb{J}^T M^T \mathbb{J}``, ``A = U^+ \xi`` and ``H = \xi - UA``,

```math
W = \begin{bmatrix} U & H \end{bmatrix} \begin{bmatrix} A U^+ - H^+ \\ U^+ \end{bmatrix}.
```

- **The two curves.** `retraction = Cayley()`, the default, takes ``\mathrm{Cay}(\alpha W)U``.
  `retraction = Geodesic()` takes ``\exp(\alpha W)U``, with [`GeometricOptimizers.ScaledSquaring`](@ref)
  or [`GeometricOptimizers.NativePade`](@ref). That second curve is a geodesic of a pseudo-Riemannian
  metric and not of the metric of the gradient, for which it is a retraction.
- **The three transports.** [`RotationTransport`](@ref), the default, applies the group element of the
  step, ``\mathrm{Cay}(\alpha W)`` or ``\exp(\alpha W)``. [`ProjectionTransport`](@ref) subtracts
  ``\frac{1}{2} U_+ (S + S^+)`` with ``S = U_+^+ \Xi`` at the new point ``U_+``.
  [`DifferentiatedCayleyTransport`](@ref) goes with `Cayley()` only. None of the three preserves the
  inner product in general.
- **`Ambient` and `Lift`.** In exact arithmetic, `Ambient` with `RotationTransport()` and `Lift` with the
  same retraction give the same iterates of the three methods.
- **`metric`.** [`CanonicalMetric`](@ref)`()`, the default, stands for the default metric of the
  manifold, (3.16) of [bendokat2021real](@cite). [`CanonicalLikeMetric`](@ref)`(; ρ = 2)` is described
  below. [`EuclideanMetric`](@ref)`()` raises an `ArgumentError`. The agreement with `Lift` holds for the
  default metric, which is the only one of `Lift`.
- **The three rules on the drift, the accuracy of the metric and the step bound** of this section hold
  unchanged. The drift of 1 is the limit of a start, of an edit of the iterate and of a trial. The norm of
  the gradient is `NaN` where the Cholesky factorisation of ``U^T U`` fails. The longest step is
  ``1/\rho(W)``, with the spectral radius of the lift.
- **Devices.** The start may be on a device. The products and the `lu!` of the Cayley transform run
  there. The Cholesky factorisation of a ``2n \times 2n`` matrix and the eigenvalues of a
  ``4n \times 4n`` matrix are computed on the host.

`representation = nothing` stands for `Lift()` on this manifold, for every method.
[The Symplectic Step without a Section](@ref) derives the generator, the curves, the transports, the
gradient and the slope.

**The canonical-like metric.** [`CanonicalLikeMetric`](@ref)`(; ρ = 2)` is the metric (4.1) and (4.2) of
[gao2021riemannian](@cite) with an orthonormal ``X_\perp``:

```math
g_U(\Delta_1, \Delta_2) = \frac{1}{\rho}\mathrm{tr}(A_1^T A_2) + \mathrm{tr}(H_1^T H_2), \qquad
A_i = U^+ \Delta_i, \quad H_i = \Delta_i - U A_i.
```

```@example problem
method = GradientMethod(; representation = Ambient(; metric = CanonicalLikeMetric(; ρ = 2)))
Y_like, status = solve(distance, Y₀, method, C.A)
@assert status.code === GeometricOptimizers.SUCCESS # hide
status.code, status.f, status.drift
```

- **Methods.** [`GradientMethod`](@ref), [`MomentumMethod`](@ref) and [`ScalarMomentAdam`](@ref) take it
  with both retractions and with each transport. The metric changes the gradient, the inner product,
  `gnorm` and `stepnorm`. It does not change the curve of a given direction or the step bound.
- **The parameter.** `ρ` is that of the paper, and the metric holds ``1/\rho``. It is a real number
  between 1/100 and 100 in ordinary use. A `ρ` that is not finite and positive in the element type of the
  iterate raises an `ArgumentError`.
- **Agreement with the default metric.** For ``\rho = 2``, the default, the two metrics are equal where
  ``U^T U = I``. At other points they differ in general, and so do the iterates.
- **Growth.** For a given Euclidean gradient, both Riemannian gradients can grow like ``\|U\|^2``. Their
  parts ``U^+ \xi`` grow like ``\|U\|^3`` for the default metric and like ``\|U\|`` for this one. For a
  quadratic loss each power is one higher.
- **Limits.** The metric exists on a [`SymplecticStiefelManifold`](@ref) only, and only with `Ambient`.
  A Stiefel, Grassmann or biorthogonal start or leaf with it raises an `ArgumentError`, so a tree that
  also holds one of these cannot use it.

[The Canonical-Like Metric](@ref) derives the gradient and the growth.

## Quasi-Newton methods

[`BFGS`](@ref), [`DFP`](@ref) and [`LBFGS`](@ref) take the direction ``-Q\nabla{}f(x)``, where ``Q``
approximates the inverse of the Hessian. They build ``Q`` from the gradients of the steps, and a step
needs no second derivative. They accept the starts of [`GradientMethod`](@ref) that hold no
[`SymplecticStiefelManifold`](@ref) and no [`BiorthogonalManifold`](@ref), and the keywords `linesearch`
and `representation` of the first-order methods:

| method | default `linesearch` | `representation` on manifolds | memory for ``d`` intrinsic coordinates |
|:--|:--|:--|:--|
| [`BFGS`](@ref) | `StrongWolfe(; approximate = true)` | `Lift` only (`Ambient` throws `ArgumentError`) | one ``d \times d`` matrix |
| [`DFP`](@ref) | `StrongWolfe(; c₂ = 0.1, approximate = true)` | `Lift` only (`Ambient` throws `ArgumentError`) | one ``d \times d`` matrix |
| [`LBFGS`](@ref) | `StrongWolfe(; approximate = true)` | `Lift` (default), `Ambient` | `2 memory` tangent vectors and the two of the next pair |

In exact arithmetic the iterates on a [`StiefelManifold`](@ref) and a [`GrassmannManifold`](@ref) do
not depend on the section of `Lift`, and those of `LBFGS` with `Lift(; retraction = Cayley())` and
with `Ambient(; metric = CanonicalMetric(), transport = RotationTransport())` agree. On a
`StiefelManifold`, so do those with `Lift(; retraction = Geodesic())` and with
`Ambient(; retraction = Geodesic())`.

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
``x_{k+1}``.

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
  Gallivan give a Riemannian form, for a compact level set and an isometric transport
  [huang2018riemannian](@cite). The solve uses the cautious test only for a transport that is not
  isometric, so neither result covers it.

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

## Newton's method

[`Newton`](@ref)`(; linesearch = nothing, modification = nothing)` steps with the exact Hessian
``\nabla^2 f``. Its start is an `AbstractVector` on the host; a matrix, a manifold point, a parameter
tree and a device array raise an `ArgumentError`. The Hessian is evaluated once per step, at the iterate
and with the current parameters: by the `hessian` of the problem where it has one, and by
`AutoForwardDiff` otherwise. Without a `hessian`, `f` must accept dual numbers, also where the problem has
a `gradient`. A step therefore needs one Hessian and, where it takes the unit step, one value and one
gradient.

| `modification` | step ``s`` at the iterate ``x`` with the gradient ``g`` | `linesearch` |
|:--|:--|:--|
| `nothing` (default) | ``\nabla^2 f(x) s = -g`` where it descends, else ``s = -g`` | `StrongWolfe(; approximate = true)` by default |
| [`GeometricOptimizers.SpectralModification`](@ref)`()` | ``B s = -g`` with the modified Hessian ``B`` below | `StrongWolfe(; approximate = true)` by default |
| [`GeometricOptimizers.GradientRegularization`](@ref)`(; H)` | ``(\nabla^2 f(x) + \lambda I) s = -g``, ``\lambda = \sqrt{H \|g\|_2}`` | none: the unit step |

All three run in `Float32` and `Float64`. The first and the third also run in `BigFloat`; the second
uses the eigenvalue decomposition of LAPACK and refuses other element types. Where the Hessian of a step
is not finite, the solve ends with `NONFINITE` at the iterate. A solve whose start meets the gradient test
takes no step, so it evaluates no Hessian and ends with `SUCCESS`.

### Without a modification

The step minimises the quadratic model ``m(s) = f(x) + g^T s + \frac{1}{2} s^T \nabla^2 f(x) s`` where
``\nabla^2 f(x)`` is positive definite, and it then descends, ``g^T s = -s^T \nabla^2 f(x) s < 0``.
Where the Hessian is indefinite, the solution of ``\nabla^2 f(x) s = -g`` is a stationary point of the
model that can ascend. The solve keeps it where ``g^T s`` is finite and negative, and takes ``s = -g``
otherwise, as for a singular Hessian. A solution that descends can still lead to a saddle point.

Near a minimiser ``x_*`` where ``\nabla^2 f \succeq \mu I`` and ``\nabla^2 f`` has the Lipschitz constant
``L``, the unit step gives

```math
x + s - x_* = \nabla^2 f(x)^{-1} \int_0^1 \left(\nabla^2 f(x) - \nabla^2 f(x_* + t (x - x_*))\right)
    (x - x_*) \, \mathrm{d}t ,
\qquad
\|x + s - x_*\| \leq \frac{L}{2\mu} \|x - x_*\|^2 ,
```

which is local quadratic convergence. The line search tries the unit step first.

```jldoctest
julia> using GeometricOptimizers

julia> prob = OptimizationProblem((x, p) -> sum(cosh, x) - p * x[1]);

julia> x, status = solve(prob, [2.0, -1.0], Newton(), 1.0);

julia> x ≈ [asinh(1), 0]
true

julia> status.code
SUCCESS::ReturnCode = 0x00
```

### The spectral modification

With the decomposition ``\nabla^2 f(x) = V \operatorname{diag}(\lambda_i) V^T`` and the machine epsilon
``\varepsilon`` of the element type, the step is

```math
s = -V \operatorname{diag}(d_i)^{-1} V^T g , \qquad
d_i = \max\left(|\lambda_i|, \sqrt{\varepsilon} \, \max_j |\lambda_j|\right) .
```

All ``d_i`` are positive unless the Hessian is zero, and ``\max_i d_i = \max_j |\lambda_j|``, so the step
descends for every ``g \neq 0``, whatever the signs of the ``\lambda_i``:

```math
g^T s = -\sum_i \frac{(v_i^T g)^2}{d_i} \leq -\frac{\|g\|^2}{\max_j |\lambda_j|} < 0 .
```

Along an eigenvector of negative curvature the step has the opposite sign of the Newton step, so it
leads away from a saddle point, and the same length where the lower bound on ``d_i`` is not active. That
bound is relative, so the step does not change when `f` is scaled. A zero Hessian gives ``s = -g``. Where
all ``\lambda_i`` are at least ``\sqrt{\varepsilon} \max_j |\lambda_j|``, the step is the Newton step,
with its local convergence. Each step needs an eigenvalue decomposition of an ``n \times n`` matrix for
``n`` unknowns.

The Hessian of this objective is indefinite at the start, near the saddle point ``(0, 0)``. The
minimisers are ``(0, \pm 1)``:

```jldoctest
julia> using GeometricOptimizers

julia> prob = OptimizationProblem((x, p) -> x[1]^2 + x[2]^4 / 4 - x[2]^2 / 2);

julia> method = Newton(; modification = GeometricOptimizers.SpectralModification());

julia> x, status = solve(prob, [1.0, 0.1], method);

julia> isapprox(x, [0, 1]; atol = 1e-6)
true

julia> status.code
SUCCESS::ReturnCode = 0x00
```

### The gradient regularization

The method of Mishchenko [mishchenko2023regularized](@cite) shifts the Hessian by
``\lambda = \sqrt{H \|g\|_2}`` and takes the unit step. Its assumptions are that `f` is convex and that its
Hessian has the Lipschitz constant ``2H``. Then the third-order remainders of ``f`` and ``\nabla f`` at
``x + s`` are at most ``\frac{H}{3} \|s\|^3`` and ``H \|s\|^2``. From ``\nabla^2 f(x) \succeq 0`` follow
``\|s\| \leq \|g\| / \lambda`` and ``H \|s\| \leq H \|g\| / \lambda = \lambda``, and with
``g = -(\nabla^2 f(x) + \lambda I) s``

```math
f(x + s) \leq f(x) - \frac{1}{2} s^T \nabla^2 f(x) s - \lambda \|s\|^2 + \frac{H}{3} \|s\|^3
    \leq f(x) - \frac{2}{3} \lambda \|s\|^2 .
```

Every unit step therefore lowers `f`, which is why the method needs no line search. Under the same
assumptions, and with a bounded sublevel set of the start, the method converges globally with
``f(x_k) - \min f = O(1/k^2)`` [mishchenko2023regularized](@cite). For a strongly convex `f`,
``\nabla^2 f \succeq \mu I``, also ``\|s\| \leq \|g\| / \mu`` holds, and with
``g + \nabla^2 f(x) s = -\lambda s``

```math
\|\nabla f(x + s)\| \leq \lambda \|s\| + H \|s\|^2
    \leq \frac{\sqrt{H}}{\mu} \|g\|^{3/2} + \frac{H}{\mu^2} \|g\|^2 ,
```

which is local superlinear convergence with the order 3/2. The shift vanishes more slowly than the error
of the quadratic model, so the convergence is not quadratic.

`H` is required and stays fixed during the solve. It scales with `f`: for ``c f`` it is ``c H``. The
smallest `H` that the assumptions allow is half the Lipschitz constant of the Hessian, and a larger one
gives shorter steps. Doikov, Mishchenko and Nesterov [doikov2024superuniversal](@cite) study the shifts
proportional to a power of ``\|g\|`` with an adaptive search for the coefficient, which this
package does not have.

Two tests detect that the assumptions fail at an iterate. The solve ends with `LINESEARCH_FAILED`, one
count in `linesearch_failures` and the iterate unchanged where ``\nabla^2 f(x) + \lambda I`` is not
positive definite, or where ``f(x + s) > f(x) + 4 \varepsilon |f(x)|``. The second term is an allowance for
the rounding error of the two values.

For ``f(x) = \sqrt{1 + x^2}`` the third derivative is at most 0.86 in absolute value, so `H = 0.5` meets
the assumptions. Each step takes one value and one gradient:

```jldoctest
julia> using GeometricOptimizers

julia> prob = OptimizationProblem((x, p) -> sqrt(1 + x[1]^2));

julia> method = Newton(; modification = GeometricOptimizers.GradientRegularization(; H = 0.5));

julia> x, status = solve(prob, [2.0], method);

julia> abs(x[1]) < 1e-7
true

julia> status.code
SUCCESS::ReturnCode = 0x00

julia> status.f_calls == status.g_calls == status.iterations + 1
true
```

### A Hessian from the caller

`OptimizationProblem(f; gradient, hessian)` passes the function `hessian(H, x, p)`, which writes
``\nabla^2 f(x)`` into `H`, a `Matrix` of the element type of `x`. All three variants then use it in place
of the automatic Hessian. Its return value is not read. The formulas above take the symmetric matrix whose
upper triangle, with the diagonal, is that of `H`. The lower triangle is neither read nor tested for
finite values. `H` holds other values before the call, so `hessian` writes every entry of the upper
triangle, also a zero.

With `hessian` and a gradient from functions alone, `f` receives no dual numbers, so it can call code that
accepts `Float64` alone. A backend of `ADTypes` as `hessian` raises an `ArgumentError`. The convergence
statements above hold for the exact Hessian. With an approximation the solve still ends with `SUCCESS`
only where the gradient test holds, but the order of convergence can be lower, and a unit step of
[`GeometricOptimizers.GradientRegularization`](@ref) can raise `f`, which ends the solve with
`LINESEARCH_FAILED`.

One use is an objective that is itself a minimum over inner unknowns ``y``,

```math
f(x) = \min_y F(x, y) = F(x, y(x)) , \qquad \nabla_y F(x, y(x)) = 0 .
```

Where ``F`` is twice continuously differentiable, ``y(x)`` is continuous and ``F_{yy}`` is positive
definite at ``(x, y(x))``, the implicit function theorem gives a differentiable ``y(x)``, and the
derivative of the condition on the right is ``F_{yx} + F_{yy} \, y'(x) = 0``. The gradient has no term with
``y'``, because ``\nabla_y F`` vanishes, and its derivative is the Schur complement of ``F_{yy}`` in the
Hessian of ``F``:

```math
\nabla f(x) = \nabla_x F(x, y(x)) , \qquad
\nabla^2 f(x) = F_{xx} + F_{xy} \, y'(x) = F_{xx} - F_{xy} F_{yy}^{-1} F_{yx} .
```

Here ``F(x, y) = \sum_i \cosh x_i - p^T x + \frac{1}{2} \|x - y\|^2 + \frac{1}{2} y^T C y``, so
``F_{xx} = \operatorname{diag}(\cosh x_i) + I``, ``F_{xy} = -I`` and ``F_{yy} = I + C``:

```jldoctest
julia> using GeometricOptimizers, LinearAlgebra

julia> const Fyy = [3.0 1.0; 1.0 2.0];  # I + C

julia> inner(x) = Fyy \ x;

julia> function f(x::Vector{Float64}, p)
           y = inner(x)
           sum(cosh, x) - dot(p, x) + sum(abs2, x - y) / 2 + dot(y, Fyy - I, y) / 2
       end;

julia> gradient!(g, x, p) = (g .= sinh.(x) .- p .+ x .- inner(x));

julia> hessian!(H, x, p) = (H .= Diagonal(cosh.(x)) + I - inv(Fyy));

julia> prob = OptimizationProblem(f; gradient = gradient!, hessian = hessian!);

julia> x, status = solve(prob, [2.0, -1.0], Newton(), [1.0, 0.5]);

julia> norm(sinh.(x) + x - inner(x) - [1.0, 0.5]) < 1e-6
true

julia> status.code
SUCCESS::ReturnCode = 0x00
```

## The trust-region method

[`RiemannianTrustRegion`](@ref)`(; radius = 1, max_radius = Inf, inner_iterations = nothing)` minimises a
quadratic model inside a ball by conjugate gradients, and accepts a step by the ratio of the decrease of `f`
to that of the model. It takes a plain `AbstractArray` of any shape, also on a device, holds no line search,
and needs products of the Hessian with a vector in place of the matrix. [The Trust Region](@ref) has its
options, its limits and its derivation.

## Manifold drift and periodic re-orthonormalisation

`status.drift` reports the distance of the iterate from its manifold constraint: `0` on vector
spaces, ``\|Y^T Y - I\|_F`` on [`StiefelManifold`](@ref) and [`GrassmannManifold`](@ref),
``\|U^T \mathbb{J} U - \mathbb{J}\|_F`` on [`SymplecticStiefelManifold`](@ref),
``\|\Psi^T \Phi - I\|_F`` on [`BiorthogonalManifold`](@ref), and the maximum across leaves on a
[`NeuralNetworkParameters.NetworkParameters`](@extref) tree.

By default (`reorthonormalize_every = 0`), the solver never silently projects an iterate back onto
its manifold. Setting `reorthonormalize_every = m` (`m > 0`) in
[`GeometricOptimizers.OptimizationOptions`](@ref) (or as a keyword to `init`/`solve`) projects every
manifold leaf on every `m`-th accepted step, then re-evaluates `(f, g, gnorm)` at the projected point so
`status` holds a consistent triple:

- **A Stiefel or Grassmann leaf** is projected with [`GeometricOptimizers._cholesky_qr2`](@ref), which
  fails on a rank-deficient or non-finite matrix.
- **A symplectic Stiefel leaf** is projected with the iteration ``U \leftarrow \frac{1}{2}U(3I - U^+U)`` of
  [`GeometricOptimizers.resymplectize!`](@ref). It converges quadratically from a drift below 1, which
  every iterate of a solve has. It fails where rounding errors keep the drift near 1, as at a very large
  ``\|U\|``. [The Projection onto the Symplectic Stiefel Manifold](@ref) derives the convergence.
- **A biorthogonal start or leaf** raises an `ArgumentError`, because there is no projection onto that
  manifold.

With `Lift`, the complement of the section is projected too, after its part along the point is removed.
If a projection fails, the solve stops with `NONFINITE` at the iterate before the step. The moments of a
method are not projected.

Here a start has a drift of 0.14. Without a projection, the iterates of this solve keep that drift. With
one, the solve ends on the manifold:

```@example problem
off = SymplecticStiefelManifold(1.05 * Y₀.A)
method = GradientMethod(; representation = Ambient())
_, kept = solve(distance, off, method, C.A)
_, projected = solve(distance, off, method, C.A; reorthonormalize_every = 10)
@assert kept.drift > 0.1 && projected.drift < 1e-12 # hide
kept.drift, projected.drift
```

[`GeometricOptimizers.resymplectize!`](@ref)`(U)` applies the iteration to a point outside of a solve.
It raises an `ArgumentError` and leaves `U` unchanged where the drift is 1 or more.

## The status and its return codes

`solve` returns the last iterate and an [`GeometricOptimizers.OptimizationStatus`](@ref):

```@example problem
status
```

| code | the solve ended because |
|:--|:--|
| `SUCCESS` | the gradient test holds |
| `STALLED` | it makes no more progress, and the gradient test does not hold, or [`RiemannianTrustRegion`](@ref) refused the 50 trials of a step and the last value is finite |
| `MAXITERS` | it reached `max_iterations` |
| `NONFINITE` | the value or the gradient is not finite at the start, or the iterate, the value or the gradient is not finite at the next step, or the Hessian of [`Newton`](@ref) or a product of [`RiemannianTrustRegion`](@ref) is not finite at a step (a solve whose start meets the gradient test takes no step and ends with `SUCCESS`), or the latter refused the 50 trials of a step and the last value is not finite; on the symplectic Stiefel and the biorthogonal manifold also where the next iterate has a drift of 1 or more, or where the norm of the gradient or of the step is not finite |
| `LINESEARCH_FAILED` | the line search found no step that keeps or lowers the objective, or [`ProximalGradient`](@ref) found no step size that lowers it enough, or a [`GeometricOptimizers.GradientRegularization`](@ref) refused its unit step |

The gradient test is ``\|\nabla f(x)\| \leq \max(g_\mathrm{abstol}, g_\mathrm{reltol} \|\nabla f(x_0)\|)``
with the start ``x_0`` of the solve. By default `g_abstol` is 0 and `g_reltol` is the square root of
the machine epsilon. The keywords of [`GeometricOptimizers.OptimizationOptions`](@ref) set them, for
`solve` and for `init`. [`ProximalGradient`](@ref) puts its own measure of stationarity in the place of the
gradient norm, in the test and in `status.gnorm`.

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

On the solve core, quasi-Newton methods, first-order methods other than [`ProximalGradient`](@ref), and
[`Newton`](@ref) without a [`GeometricOptimizers.GradientRegularization`](@ref) hold a line search of
GeometricSolvers: `Static`, `Backtracking`, `Bisection` or `StrongWolfe`. The searches that this package
exports under the same names are those of SimpleSolvers, which [`Optimizer`](@ref) takes, so the ones
here are qualified:

```@example problem
method = GradientMethod(; linesearch = GeometricSolvers.Backtracking(; expand = true))
x, status = solve(prob, [-1.2, 1.0], method, [10.0, 1.0]; g_reltol = 1e-4)
status.code, status.f_calls, status.g_calls
```

The default for `GradientMethod`, `BFGS`, `DFP`, `LBFGS`, and `Newton` (without
`GradientRegularization`) is `StrongWolfe(; approximate = true)` (see the tables above for the defaults
of the other methods). The searches differ in what they evaluate at a trial and in what they can decide:

- `Static` takes a fixed step and evaluates nothing before it. Its step does not adapt to the objective.
- `Backtracking` evaluates values. Where the decrease along the direction is below the rounding error of
  the objective, as with a large constant offset, a comparison of values does not show it.
- `Bisection` evaluates slopes, each from a gradient.
- `StrongWolfe` evaluates values, and a slope where the value passes. With `approximate = true` it also
  accepts a step by its slope where the change of the value is within its rounding error. With a
  `value_and_gradient` it takes both at every trial.

`status.linesearch_failures` counts the searches that did not reach their own condition, for
[`ProximalGradient`](@ref) the steps in which no step size lowers the objective enough, and a refused
unit step of a [`GeometricOptimizers.GradientRegularization`](@ref).

## Reference

```@autodocs
Modules = [GeometricOptimizers]
Pages = ["/optimization/problem.jl", "/optimization/options.jl", "/optimization/geometry.jl",
    "/optimization/section_geometry.jl", "/optimization/linefunction.jl", "/optimization/gradient.jl",
    "/optimization/first_order.jl", "/optimization/quasi_newton.jl", "/optimization/newton.jl",
    "/optimization/solver.jl"]
```
