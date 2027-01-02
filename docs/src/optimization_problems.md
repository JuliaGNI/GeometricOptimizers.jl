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
| [`BarzilaiBorwein`](@ref) | `Backtracking(; nonmonotone = 0.85)` | `Ambient(; transport = RotationTransport())` | `Ambient`, `Lift` | section-invariant; `Lift(Cayley)` matches `Ambient(CanonicalMetric, RotationTransport)` |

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
A change of an array leaf keeps its moments. In [`BarzilaiBorwein`](@ref) a change of any manifold leaf
clears the step size of the whole tree.

In exact arithmetic, `Lift(; retraction = Cayley())` and
`Ambient(; metric = CanonicalMetric(), transport = RotationTransport())` produce the same
`GradientMethod`, `MomentumMethod`, `ScalarMomentAdam`, and `BarzilaiBorwein` iterates on the Stiefel and
the Grassmann manifold, independent of the global section chosen for `Lift`. The same holds for
`Lift(; retraction = Geodesic())` and `Ambient(; retraction = Geodesic())` on a `StiefelManifold`.

### A geodesic step without a section

`Ambient(; retraction = Geodesic())` steps along ``\exp(\alpha W)Y`` on a [`StiefelManifold`](@ref),
with no `GlobalSection` and no ``N \times N`` array. [`GradientMethod`](@ref),
[`MomentumMethod`](@ref), [`ScalarMomentAdam`](@ref), [`BarzilaiBorwein`](@ref) and [`LBFGS`](@ref) take
it, for a single point and for the `StiefelManifold` leaves of a tree:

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

## The symplectic Stiefel and the biorthogonal manifold

[`GradientMethod`](@ref), [`MomentumMethod`](@ref), [`Adam`](@ref), [`ScalarMomentAdam`](@ref),
[`BarzilaiBorwein`](@ref), [`BFGS`](@ref), [`DFP`](@ref) and [`LBFGS`](@ref) run on a
[`SymplecticStiefelManifold`](@ref) and a [`BiorthogonalManifold`](@ref), as the start and as a leaf of a tree, with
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
| [`BarzilaiBorwein`](@ref) | the gradient in the metric, and inner products in it | no |
| [`Adam`](@ref) | the derivative with respect to the coordinates | yes for ``n < N``, through its entrywise moments |
| [`BFGS`](@ref), [`DFP`](@ref) | the derivative, and the inverse ``M^{-1}`` of the metric | only where the test of ``Q`` against round-off acts |
| [`LBFGS`](@ref) | the derivative, and the inverse ``M^{-1}`` of the metric | no |

[Metrics that depend on the point](@ref) gives the formulas of the last three methods. "No" holds in exact
arithmetic. With `representation = nothing`, [`ScalarMomentAdam`](@ref) and [`BarzilaiBorwein`](@ref) take
the representation of each leaf from its type: `Ambient(; transport = RotationTransport())` on a Stiefel or
a Grassmann leaf and `Lift()` on these two. A representation that is given holds for all leaves.

These raise an `ArgumentError` on the two manifolds, also for one leaf of a tree:

- [`AdamWithEuclideanDecay`](@ref) and [`FactoredStiefelAdam`](@ref);
- [`Newton`](@ref), which takes vectors only and refuses every manifold;
- [`RiemannianTrustRegion`](@ref), whose curvature term is that of the other two manifolds;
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

## The Barzilai–Borwein step sizes

[`BarzilaiBorwein`](@ref) is steepest descent with a step size from the last step, after Barzilai and
Borwein [barzilai1988two](@cite) and, on a manifold, Iannazzo and Porcelli
[iannazzo2018riemannian](@cite). It reads values and gradients, and keeps one tangent vector and two
numbers from step to step. This example minimises ``f(Y) = -\mathrm{tr}(Y^T A Y)/2``. The columns of the
solution span the plane of the eigenvectors of ``A`` for its two largest eigenvalues, and the minimum value
is ``-(6 + 5)/2``:

```jldoctest barzilaiborwein
julia> using GeometricOptimizers, LinearAlgebra

julia> using Random: Xoshiro

julia> A = Diagonal([6.0, 5.0, 3.0, 2.0, 1.0]);

julia> rayleigh = OptimizationProblem((Y, p) -> -tr(Y.A' * p * Y.A) / 2;
           gradient = (g, Y, p) -> (g .= -(p * Y.A); nothing));

julia> Y₀ = rand(Xoshiro(1), StiefelManifold{Float64}, 5, 2);

julia> Y, status = solve(rayleigh, Y₀, BarzilaiBorwein(), A);

julia> status.code
SUCCESS::ReturnCode = 0x00

julia> isapprox(status.f, -5.5; atol = 1e-8)
true
```

The options select one of the two step sizes, another line search or another representation:

```jldoctest barzilaiborwein
julia> using GeometricOptimizers: GeometricSolvers, Lift

julia> method = BarzilaiBorwein(; variant = :bb2, representation = Lift(),
           linesearch = GeometricSolvers.Backtracking());

julia> Y, status = solve(rayleigh, Y₀, method, A);

julia> isapprox(status.f, -5.5; atol = 1e-8)
true
```

### The two step sizes as least-squares solutions

Let ``x`` be the iterate, ``\xi = -\lambda\,\mathrm{grad} f(x)`` with ``\lambda > 0`` the direction, and
``x_+`` the point after a step of the length ``\alpha`` along it. On a vector space the step and the change
of the gradient are
```math
s = x_+ - x = \alpha\xi , \qquad y = \nabla{}f(x_+) - \nabla{}f(x) .
```
Newton's method takes the direction ``-H^{-1}\nabla{}f`` with the Hessian ``H``, for which ``y \approx Hs``.
A step size ``\lambda`` puts the multiple ``\lambda{}I`` of the identity in the place of ``H^{-1}``. No
multiple of the identity fulfils ``y = \lambda^{-1}s`` or ``s = \lambda{}y`` in general, so each of the two
equations is solved in the sense of least squares.

For the first one, ``\mu = \lambda^{-1}`` minimises
``\|\mu s - y\|^2 = \mu^2\langle s, s \rangle - 2\mu\langle s, y \rangle + \langle y, y \rangle``. The
derivative vanishes at ``\mu = \langle s, y \rangle / \langle s, s \rangle``, and its inverse is
```math
\lambda_\mathrm{BB1} = \frac{\langle s, s \rangle}{\langle s, y \rangle} .
```
For the second one, ``\lambda`` minimises
``\|s - \lambda y\|^2 = \langle s, s \rangle - 2\lambda\langle s, y \rangle + \lambda^2\langle y, y \rangle``,
and the derivative vanishes at
```math
\lambda_\mathrm{BB2} = \frac{\langle s, y \rangle}{\langle y, y \rangle} .
```
Both are positive exactly where ``\langle s, y \rangle > 0``. Then the inequality of Cauchy and Schwarz,
``\langle s, y \rangle^2 \leq \langle s, s \rangle \langle y, y \rangle``, gives
``\lambda_\mathrm{BB2} \leq \lambda_\mathrm{BB1}``.

On a quadratic with a symmetric positive definite Hessian ``H`` it holds that ``y = Hs``, so
``1/\lambda_\mathrm{BB1} = \langle s, Hs \rangle / \langle s, s \rangle`` is the Rayleigh quotient of ``H``
at ``s``, and ``1/\lambda_\mathrm{BB2} = \langle s, H^2s \rangle / \langle s, Hs \rangle`` is the one at
``H^{1/2}s``. Both step sizes therefore lie between the inverses of the largest and of the smallest
eigenvalue of ``H``.

`variant = :alternating`, the default, takes BB1 for the first pair, BB2 for the second, and so on. `:bb1`
and `:bb2` take one of them in every step. The code evaluates
```math
\lambda_\mathrm{BB1} = \frac{\|s\|}{\langle s, y \rangle}\|s\| , \qquad
\lambda_\mathrm{BB2} = \frac{\langle s, y \rangle / \|y\|}{\|y\|} ,
```
which form no square of a norm.

### The transport

On a manifold the gradients at ``x`` and at ``x_+`` are in two tangent spaces, and their difference has no
meaning. A transport ``T`` takes tangent vectors at ``x`` to tangent vectors at ``x_+``, and the pair is
```math
s = \alpha T\xi , \qquad
y = \mathrm{grad} f(x_+) - T\,\mathrm{grad} f(x) = \mathrm{grad} f(x_+) + \lambda^{-1}T\xi .
```
The last form holds because ``T`` is linear and ``\mathrm{grad} f(x) = -\lambda^{-1}\xi``. So one transport,
that of ``\xi``, serves both vectors, and the old gradient is not kept. With ``s`` and ``y`` in one tangent space,
the two least-squares problems and their solutions are those above, with the products in the metric at
``x_+``.

| representation | transport | keeps the inner product |
|:--|:--|:--|
| `Ambient(; transport = RotationTransport())`, the default on a [`StiefelManifold`](@ref) and a [`GrassmannManifold`](@ref) | the rotation of the step | yes |
| `Lift()` on these two | the coordinates of the lift stay as they are | yes |
| `Ambient(; transport = ProjectionTransport())` | the projection onto the tangent space at ``x_+`` | no |
| `Lift()` on a [`SymplecticStiefelManifold`](@ref) and a [`BiorthogonalManifold`](@ref), the default there | the coordinates of the lift stay as they are, and the metric changes with the point | no |

A transport that does not keep the inner product changes the pair, and with it the next ``\lambda``. It
changes nothing else: the direction ``-\lambda\,\mathrm{grad} f`` descends for every ``\lambda > 0``. The
formulas are the same for all transports, without a correction factor.

On a [`NeuralNetworkParameters.NetworkParameters`](@extref) tree each product is the sum over the leaves, and
all leaves share one ``\lambda`` and one ``\alpha``.

### The bounds and the step size without a pair

``\lambda`` is clamped to ``[\alpha_\mathrm{min}, \alpha_\mathrm{max}]``, by default ``[10^{-10}, 10^{10}]``.
A quotient can be very large where ``\langle s, y \rangle`` is small against ``\|s\|^2``, and very small where
``y`` is large. ``\lambda`` has the scale of an inverse curvature of ``f``. Set the two bounds where the
inverse curvatures of a problem leave this interval, as for an objective in very small or very large units.

The geometric bound on the length of a step on a manifold is another one. It limits ``\alpha`` for every
method, also with `Static`.

A pair with ``\langle s, y \rangle \leq 0`` shows no positive curvature along the step, and gives no step size.
Neither does a pair with a product that is not finite. The next step then has
```math
\lambda = \frac{1}{\|\mathrm{grad} f(x)\|} ,
```
clamped to the bounds, as the first step of a solve has. Its full length is 1 where no bound acts. Such a pair
does not count in the alternation.

``\lambda`` is not read again after a change of a manifold leaf by the caller, which clears it for the whole
tree. It stays after a change of the parameters or of an array, because each pair belongs to one step with one
value of the parameters.

### The reference value of the search

A step of this method can raise the objective, and a search that asks for a decrease in every step shortens
it. The default search is therefore `Backtracking(; nonmonotone = 0.85)` of GeometricSolvers, which compares a
trial with an average of the values of the iterates, that of Zhang and Hager [zhang2004nonmonotone](@cite).
With the value ``f_k`` at the iterate ``k`` and the weight ``0 \leq \eta < 1``,
```math
C_0 = f_0 , \quad Q_0 = 1 , \qquad
Q_{k+1} = \eta Q_k + 1 , \quad C_{k+1} = \frac{\eta Q_k C_k + f_{k+1}}{Q_{k+1}} .
```
``Q_k`` is the sum of the weights ``\eta^j`` of the values so far, and ``C_k`` their weighted mean. A trial
passes where
```math
f(R_x(\alpha\xi)) \leq \max(f_k, C_k) + c_1\alpha\langle \mathrm{grad} f(x), \xi \rangle
```
up to round-off, with the retraction ``R_x``, which is ``x + \alpha\xi`` on a vector space. For ``\eta = 0`` it
is ``C_k = f_k``, and the search is monotone. In exact arithmetic a step that passes has
``f_{k+1} \leq C_k``, so that ``f_{k+1} \leq C_{k+1} \leq C_k``, and the maximum is ``C_k``.

Three consequences for a caller:

- The value can rise from one step to the next, so the last iterate, which a solve returns, need not have the
  smallest value.
- `solve`, `solve!` and [`GeometricOptimizers.step!!`](@ref)`(solver, p)` start the average at the value of
  their iterate, because values of two objectives do not compare. A loop that calls only
  `step!!(solver, p)` therefore has a monotone search. `step!!(solver)` continues the average.
- The reference is not a feature of this method alone. Every method that holds a line search passes it to a
  `Backtracking` with `nonmonotone > 0`.

### When the gradient converges to zero

The following statement is about the default search in exact arithmetic on ``\mathbb{R}^n``, without the limit
on its number of trials, continued with `step!!(solver)` or within one solve. Let ``f`` be bounded from below,
and let its gradient be Lipschitz continuous with the constant ``L``. Then ``\nabla{}f(x_k) \to 0``.

The reason is that the clamp and the average each give one bound. With ``g = \nabla{}f(x_k)`` and
``\xi = -\lambda{}g``, the Lipschitz condition gives
```math
f(x_k + \alpha\xi) \leq f_k - \alpha\lambda\|g\|^2 + \frac{L}{2}\alpha^2\lambda^2\|g\|^2 .
```
So every trial with ``\alpha\lambda \leq 2(1 - c_1)/L`` passes, and the more so against ``C_k \geq f_k``. The
search starts from ``\alpha = 1`` and shortens a refused step at most by the factor 10. The step that it takes
has therefore
```math
\alpha\lambda \geq \delta , \qquad \delta = \min\left(\alpha_\mathrm{min}, \frac{2(1 - c_1)}{10L}\right) ,
```
and ``f_{k+1} \leq C_k - c_1\delta\|g\|^2``. With ``Q_{k+1} \leq 1/(1 - \eta)``, the recurrence gives
```math
C_{k+1} = C_k - \frac{C_k - f_{k+1}}{Q_{k+1}} \leq C_k - (1 - \eta)c_1\delta\|\nabla{}f(x_k)\|^2 .
```
``C_k \geq f_k`` is bounded from below, so the sum of the ``\|\nabla{}f(x_k)\|^2`` is finite.

The statement holds for every ``\lambda`` within the bounds, and not only for the quotients. It says nothing
about a rate, about the convergence of the iterates, or about `Static`, which tests no step. It does not cover a
manifold. A convergence result of Iannazzo and Porcelli for their own line search is not carried over to this
one.

### The range and the cost

The iterates do not change where the objective is multiplied by a factor, while the inverse curvatures stay
within the bounds. The tests use the factors ``3 \cdot 10^{-8}`` and ``3 \cdot 10^{8}`` on a quadratic. There is
no claim for a scaled ``x``, because the first step has the length 1 in its units.

``k`` steps without a refused trial evaluate ``k + 1`` values and ``k + 1`` gradients, and each refused trial
one value more. The method does not run in a training loop and raises an `ArgumentError` there, because a pair
needs two gradients with the same parameters. It takes no `preconditioner`.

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

### A preconditioner for LBFGS

The matrix ``Q_0 = \theta{}I`` scales all directions alike. Where the eigenvalues of the Hessian differ by
many orders of magnitude, a few pairs do not correct that. A symmetric positive definite matrix ``P`` that
approximates the Hessian, and whose systems are cheap to solve, gives a better one:

```math
Q_0 = \theta{}P^{-1}, \qquad \theta = \frac{\delta^T\gamma}{\gamma^TP^{-1}\gamma},
```

with the newest pair ``(\delta, \gamma)``. Without a pair, and with `initial = :bfgs`, ``\theta = 1``. The
middle of the two loops is then ``z = \theta{}P^{-1}q``.

**The scalar.** It is again the one that is nearest to the secant equation ``Q_0\gamma = \delta``, in the norm
``\|v\|_P^2 = v^TPv``. The derivative

```math
\frac{1}{2}\frac{\mathrm{d}}{\mathrm{d}\theta}\|\theta{}P^{-1}\gamma - \delta\|_P^2
    = (\theta{}P^{-1}\gamma - \delta)^TP\,P^{-1}\gamma
    = \theta\,\gamma^TP^{-1}\gamma - \delta^T\gamma
```

vanishes at this ``\theta``, which is a minimum because ``\gamma^TP^{-1}\gamma > 0``. For ``P = I`` it is the
``\theta`` above. A factor in ``P`` cancels, so the scale of ``P`` has an effect only where
``\theta = 1``, as in the first step.

**The change of variables.** Write ``P = LL^T`` and ``x = L^{-T}\hat{x}``. In the variable ``\hat{x}`` the pair
is ``\hat{\delta} = L^T\delta``, ``\hat{\gamma} = L^{-1}\gamma``, so

```math
\hat{\delta}^T\hat{\gamma} = \delta^T\gamma, \qquad
\hat{\gamma}^T\hat{\gamma} = \gamma^TP^{-1}\gamma, \qquad
L^{-T}(\hat{\theta}I)L^{-1} = \theta{}P^{-1}.
```

The updates transform in the same way, ``Q = L^{-T}\hat{Q}L^{-1}``. So for a fixed step length the
preconditioned method for ``f(x)`` is the method without a preconditioner for
``\hat{f}(\hat{x}) = f(L^{-T}\hat{x})``, whose Hessian is ``L^{-1}\nabla^2f\,L^{-T}``. It is near ``I`` where
``P`` is near ``\nabla^2f``.

**Use.** The keyword `preconditioner` of `solve` and `init` takes any object with a method
`LinearAlgebra.ldiv!(r, P, q)`, which writes ``P^{-1}q`` into `r`, such as a `Diagonal` or a `Cholesky`
factorisation. The vectors have the shape of the iterate. It needs the method `LBFGS` and a plain array
as the start; every other method and start raises an `ArgumentError`. The solver holds `P` itself and no copy.
A step costs one `ldiv!`, and with `initial = :scaled` two once a pair exists.

```jldoctest quasi-newton
julia> using LinearAlgebra: Diagonal

julia> d = exp10.(range(0, 6; length = 50));

julia> stiff = OptimizationProblem((x, p) -> sum(d .* x .^ 2) / 2; gradient = (g, x, p) -> (g .= d .* x));

julia> P = Diagonal(d .* (1 .+ sin.(1:50) ./ 2));

julia> _, plain = solve(stiff, ones(50), LBFGS(); g_reltol = 1e-4);

julia> _, status = solve(stiff, ones(50), LBFGS(); g_reltol = 1e-4, preconditioner = P);

julia> status.code, 5 * status.iterations < plain.iterations
(GeometricSolvers.SUCCESS, true)
```

**A refresh.** The solver calls [`GeometricOptimizers.refresh!`](@ref)`(P, x, p)` once per step, at the
iterate `x` and before it builds the direction, and never at a trial point of the line search. It does
nothing by default. A method for the type of `P` can change `P` there, and decides itself how often. The
pairs ``(\delta, \gamma)`` are differences of iterates and of gradients and do not depend on ``P``, so the
memory stays valid, and ``\theta`` is computed at each step with the present ``P``.

```jldoctest quasi-newton
julia> using LinearAlgebra: LinearAlgebra

julia> struct HessianDiagonal
           d::Vector{Float64}
       end

julia> LinearAlgebra.ldiv!(r, P::HessianDiagonal, q) = (r .= q ./ P.d);

julia> GeometricOptimizers.refresh!(P::HessianDiagonal, x, p) = (P.d .= p .+ 3 .* x .^ 2; nothing);

julia> quartic = OptimizationProblem((x, p) -> sum(p .* x .^ 2) / 2 + sum(x .^ 4) / 4);

julia> x, status = solve(quartic, [1.0, 2.0], LBFGS(), [1.0, 1e4];
           preconditioner = HessianDiagonal(ones(2)));

julia> status.code, status.preconditioner_failures
(GeometricSolvers.SUCCESS, 0)
```

**A matrix that is not positive definite.** The solver cannot check an opaque object in full. It tests the
products that it computes: where ``\gamma^TP^{-1}\gamma``, ``\theta`` or ``q^T(\theta{}P^{-1})q`` is not
positive and finite, the step goes along ``-\nabla{}f`` and the memory stays.
`status.preconditioner_failures` counts these steps. A count above 0 says that ``P`` is not positive definite,
or that the products leave the range of the element type. A count of 0 does not prove that it is. The
product with ``q = 0`` says nothing about ``P`` and is not tested. The caller checks ``P`` when it builds
it. An error that `ldiv!` raises ends the solve.

### The tests and the restarts

These rules hold where no leaf is on a [`SymplecticStiefelManifold`](@ref) or a
[`BiorthogonalManifold`](@ref). [Metrics that depend on the point](@ref) has the changes for such a leaf.

The first step is ``-\nabla{}f``, with ``Q = I`` or an empty memory, or ``-P^{-1}\nabla{}f`` with a
preconditioner ``P``. After that:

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
- **First trial.** Before each search, except with `Static`, the three methods evaluate ``f`` at the first
  trial step ``\alpha = 1``, or at the ceiling of the search or of the manifold where that is smaller. While
  the value there is `NaN`, `Inf` or `-Inf`, they multiply ``\alpha`` by ``1/10``, at most ten times. So an
  objective that returns such a value out of its domain, as `x[1] > 0 ? x[1] - log(x[1]) : Inf` does, shortens
  the step and does not end the solve. An error of the objective, such as the `DomainError` of `log(-1.0)`, ends
  it. The search starts from the last ``\alpha``. Where that is a shortened one, the search has the ceiling
  ``5\alpha``, which is half of the last step without a finite value. The search does not repeat the
  evaluations. With a step that is not shortened, this costs nothing for `StrongWolfe` and `Backtracking`,
  unless the search raises its first trial to the smallest step whose decrease the rounding error of ``f``
  does not hide. It then costs one value.
  `Bisection` reads slopes. At each trial it evaluates the value first, and the gradient only where the value
  is finite. A trial without a finite value ends the growth of its bracket. So without a `value_and_gradient`
  it costs one value per trial, and the gradient is not called out of the domain. A `value_and_gradient` is
  called there, and its value must not be finite. A `Static` step does not change, and evaluates the
  gradient also where the value is not finite. It then ends the solve with `NONFINITE`, or with the error
  that the gradient raises there.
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
`BFGS` in exact arithmetic, as long as the memory holds every pair. For this metric the solve holds a copy
of that one point with its section, beside the tangent vectors of the table above.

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

`BFGS` and `DFP` also require a finite ``\gamma^TM^{-1}\gamma > 0`` with the ``M^{-1}`` that they form for the
first pair, at ``x_k``. Only overflow and the round-off of an ill-conditioned point violate it.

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

The tests solve the eleven problems of the standard test set, on vectors, the Stiefel and the Grassmann
manifold and a parameter tree, in `Float32` and `Float64`. `LBFGS` is tested on all of them with the
objective multiplied by ``3 \cdot 10^{-8}`` and by ``3 \cdot 10^{8}``. `BFGS` is tested on all of them at
``3 \cdot 10^{8}``, and at ``3 \cdot 10^{-8}`` on the Rosenbrock function. On the symplectic Stiefel and
the biorthogonal manifold, the tests solve one problem each, with `LBFGS` at both scales and with `BFGS`
at ``3 \cdot 10^{8}``.

`BFGS` has a limit at a small scale. The inverse Hessian of ``\sigma{}f`` is that of ``f`` divided by
``\sigma``, so for a small ``\sigma`` the first matrix ``Q_0 = I`` is much smaller than the inverse
Hessian. A solve can then need several times the iterations, and in `Float32` it can end with
`STALLED`. In `LBFGS(; initial = :scaled)` the matrix ``\theta{}I`` takes the place of ``I`` from the
first pair on, and it has the scale of the inverse Hessian.

There is no claim for `DFP`. No method has one for a scaled ``x``: without a preconditioner the first step
is ``-\nabla{}f``, whose length depends on the units of ``x`` and ``f``. The preconditioner ``P`` of `LBFGS`
is tested with its scale multiplied by ``3 \cdot 10^{-8}`` and by ``3 \cdot 10^{8}``, on a quadratic and
with `initial = :scaled`. With `initial = :bfgs` the scale of ``P`` has an effect at every step.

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

[`RiemannianTrustRegion`](@ref) minimises a quadratic model inside a ball by conjugate gradients, and accepts
a step by the ratio of the decrease of `f` to that of the model. It takes a plain `AbstractArray` of any
shape, a [`StiefelManifold`](@ref), a [`GrassmannManifold`](@ref) and a
[`NeuralNetworkParameters.NetworkParameters`](@extref) tree of them, also on a device. It holds no line
search, and needs products of the Hessian with a vector in place of the matrix. [The Trust Region](@ref) has
its options, its limits and its derivation.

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
| `STALLED` | it makes no more progress, and the gradient test does not hold, or [`RiemannianTrustRegion`](@ref) refused the 50 trials of a step and the last value is finite |
| `MAXITERS` | it reached `max_iterations` |
| `NONFINITE` | the value, the gradient or its norm is not finite at the start, or one of them or the iterate is not finite at the next step, or the Hessian of [`Newton`](@ref) or a product of [`RiemannianTrustRegion`](@ref) is not finite at a step (a solve whose start meets the gradient test takes no step and ends with `SUCCESS`), or the latter refused the 50 trials of a step and the last value is not finite; on the symplectic Stiefel and the biorthogonal manifold also where the next iterate has a drift of 1 or more, or where the norm of the gradient or of the step is not finite |
| `LINESEARCH_FAILED` | the line search found no step that keeps or lowers the objective (with a non-monotone `Backtracking`, none at or below its reference value), or [`ProximalGradient`](@ref) found no step size that lowers it enough, or a [`GeometricOptimizers.GradientRegularization`](@ref) refused its unit step |

The gradient test is ``\|\nabla f(x)\| \leq \max(g_\mathrm{abstol}, g_\mathrm{reltol} \|\nabla f(x_0)\|)``
with the start ``x_0`` of the solve. By default `g_abstol` is 0 and `g_reltol` is the square root of
the machine epsilon. The keywords of [`GeometricOptimizers.OptimizationOptions`](@ref) set them, for
`solve` and for `init`. [`ProximalGradient`](@ref) puts its own measure of stationarity in the place of the
gradient norm, in the test and in `status.gnorm`.

```@example problem
x, status = solve(prob, [-1.2, 1.0], GradientMethod(), [10.0, 1.0]; g_reltol = 1e-4, max_iterations = 500)
status.code, status.iterations, status.gnorm
```

The keyword `gradient_norm` of `solve` and `init` replaces the Euclidean norm of the gradient in this test,
at the start ``x_0`` and in `status.gnorm`, for every method on a plain array. It is a function of the
gradient, for example one that weights the entries by their units:

```@example problem
weights = [1.0, 10.0]
x, status = solve(prob, [-1.2, 1.0], LBFGS(), [10.0, 1.0];
    gradient_norm = g -> maximum(abs.(g) ./ weights))
status.code, status.gnorm
```

The function returns a number that is not negative, and does not change its argument. A negative value
raises an `ArgumentError`. Where the value is `NaN` or `Inf`, or the gradient itself is not finite, the
solve ends with `NONFINITE`. A start on a manifold or a parameter tree raises an `ArgumentError`. The norm
changes the stop test and no step.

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
  the objective, as with a large constant offset, a comparison of values does not show it. With
  `nonmonotone > 0` it compares a trial with an average of the values of the iterates, as
  [The reference value of the search](@ref) describes.
- `Bisection` evaluates a value and, where that is finite, a slope at every trial.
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
    "/optimization/barzilai_borwein.jl", "/optimization/solver.jl"]
```
