```@meta
CurrentModule = GeometricOptimizers
```

# Checking Derivatives and Retractions

A solve with a wrong gradient often does not fail: it ends with a failed line search, or stops away
from the minimiser. Three functions test the derivatives before a solve. Each compares the supplied
quantity with a difference quotient over a range of steps and reads the order of the error.

| function | tests | right input |
|:--|:--|:--|
| `check_gradient(prob, x, p)` | the gradient of an [`OptimizationProblem`](@ref) | order 2 |
| `check_retraction(x, ξ)` | a retraction and its differential | order 1 or 2, and order 2 |
| `check_hvp(prob, x, p)` | a Hessian-vector product | order 2, and symmetry |

The functions and the types of their results are public and not exported.

## A right and a wrong gradient

```@example checkers
using GeometricOptimizers
using GeometricOptimizers: check_gradient, check_hvp, check_retraction
using Random: Xoshiro

f(x, p) = sum(cosh, x)
∇f!(g, x, p) = (g .= sinh.(x); nothing)

x = [1.5, -2.0, 0.75]
check_gradient(OptimizationProblem(f; gradient = ∇f!), x; rng = Xoshiro(1))
```

The error falls by the factor 4 from one step to the next until the rounding error takes over. The
`*` marks the window, the three smallest steps that the rounding error leaves readable, and the order
comes from them. A gradient with one wrong entry leaves an error that does not fall:

```@example checkers
function wrong!(g, x, p)
    ∇f!(g, x, p)
    g[1] *= 1.1
    nothing
end
check = check_gradient(OptimizationProblem(f; gradient = wrong!), x; rng = Xoshiro(1))
check.order, check.passed
```

A failed check returns `passed = false` and raises nothing, so a test suite writes
`@test check_gradient(prob, x).passed`. An input that cannot be checked raises an `ArgumentError`:
a start that a solve refuses, a point of a [`SymplecticStiefelManifold`](@ref) or a
[`BiorthogonalManifold`](@ref), a point off its manifold, a direction that is zero or not tangent, or a
point without a tangent direction.

On a Stiefel or a Grassmann point and on a parameter tree the call is the same. The gradient is the
Euclidean one, as in a solve:

```@example checkers
using LinearAlgebra: Diagonal, tr

A, N = Diagonal(1.0:6.0), Diagonal([3.0, 2.0, 1.0])
trace = OptimizationProblem((Y, p) -> -tr(Y.A' * A * Y.A * N);
    gradient = (g, Y, p) -> (g .= -2 .* (A * Y.A * N); nothing))
Y = rand(Xoshiro(2), StiefelManifold{Float64}, 6, 3)
check_gradient(trace, Y; rng = Xoshiro(1)).order
```

## A retraction and a Hessian-vector product

`check_retraction` takes a tangent vector, here the tangent part of a random matrix:

```@example checkers
Z = randn(Xoshiro(3), 6, 3)
ξ = Z - Y.A * (Y.A' * Z + Z' * Y.A) / 2
check = check_retraction(Y, ξ; rng = Xoshiro(1))
check.retraction.order, check.slope.order, check.passed
```

`check_hvp` tests the `hvp` of the problem, a function `hvp(Hv, x, v, p)` that writes the product into
`Hv`. The keyword `hvp` gives another one. The check compares the product with differences of the gradient,
so the gradient is checked first:

```@example checkers
hvp!(Hv, x, v, p) = (Hv .= cosh.(x) .* v; nothing)
check = check_hvp(OptimizationProblem(f; gradient = ∇f!, hvp = hvp!), x; rng = Xoshiro(1))
check.product.order, check.symmetry, check.passed
```

At a manifold point the product is the derivative of the Euclidean gradient along a tangent matrix, without
a term for the curvature of the manifold, as [`RiemannianTrustRegion`](@ref) takes it:

```@example checkers
trace_hvp!(Hv, Y, v, p) = (Hv .= -2 .* (A * v * N); nothing)
check = check_hvp(trace, Y; hvp = trace_hvp!, rng = Xoshiro(1))
check.product.order, check.symmetry, check.passed
```

## Options

| option | of | default | meaning |
|:--|:--|:--|:--|
| `direction` | `check_gradient` | random | the tangent direction, an array of the shape of `x` or a tree with its keys |
| `hvp` | `check_hvp` | that of the problem | the Hessian-vector product to check; the check raises an `ArgumentError` where there is none |
| `v`, `w` | `check_hvp` | random | the directions of the product and of the symmetry test, in the form of `direction` |
| `representation` | all | `Lift()` | [`GeometricOptimizers.Lift`](@ref) or [`GeometricOptimizers.Ambient`](@ref), which sets the curve through a manifold point, and in `check_hvp` also the metric of the symmetry test |
| `rng` | all | `Random.default_rng()` | the source of the random numbers |
| `rtol` | `check_gradient`, `check_hvp` | `eps(T)` | the relative accuracy of the objective, or of the gradient in `check_hvp` |

Only the direction of `direction`, `ξ`, `v` and `w` counts, not their length. A random direction is
scaled leaf by leaf: a manifold leaf has the Riemannian norm 1, and an array leaf has the norm of the
array, or 1 where the array is zero. A given direction gets one factor, so that its largest leaf has
that size.

**An objective with an inner solve, a table or a cancellation is less accurate than `eps(T)`.** Without
a larger `rtol` its rounding error reads as an error of the gradient:

```@example checkers
cancelling = OptimizationProblem((x, p) -> (1024 + x[1]^2 / 2) - 1024;
    gradient = (g, x, p) -> (g .= x; nothing))
check_gradient(cancelling, [1.3]).passed,
check_gradient(cancelling, [1.3]; rtol = 1024 * eps()).passed
```

## Limits

- **One direction sees the error along that direction.** An error of the gradient that is orthogonal to
  the direction does not show. In `Float32` a second direction belongs to a check. The table gives the
  number of checks that pass, over 1000 random directions for each of the eleven problems of the
  standard test set of the package, two of them also in `Ambient`. The wrong gradient has 5 % of the norm
  of the gradient added to its last entry. The run is on Julia 1.13.6, macOS on ARM:

  | | right gradient | wrong gradient |
  |:--|--:|--:|
  | `Float64` | 13000 of 13000 | 0 of 13000 |
  | `Float32` | 12873 of 13000 | 98 of 13000 |

- **A right input can fail in `Float32`.** Where the error counts at one or two steps alone, the check
  fails with an empty `window` and the order `NaN`. For a right retraction this happens mostly in the
  test `slope`. Over 8000 random points with a random tangent vector each, `check_retraction` passes at
  about 99 % of the points of size ``6 \times 3`` and at 89 to 90 % of those of size ``40 \times 8``, on
  both manifolds and with `Lift()` and `Ambient()`. In `Float64` it passes at all of 1000 points. The run
  is on the same machine as the table. Another `rng` or a check in `Float64` decides.
- **An objective that changes only by rounding errors.** Where the objective is constant along the curve
  but its values are not equal, they say nothing about the gradient, and the check fails.
- **Structured matrices.** A start such as a `Diagonal`, a `Tridiagonal` or an `UpperTriangular` matrix
  keeps its structure. A random direction has it, and a given direction with an entry other than 0
  outside it raises an `ArgumentError`. A `Symmetric`, a `Hermitian` and a unit triangular matrix raise
  one as well, as in a solve.
- **Element types.** The checks are for `Float32` and `Float64`. `Float16` has too few steps and gives
  `passed = false`.
- **Steps up to 1.** The largest step moves an array by its own norm. An objective returns `Inf` or `NaN`
  outside its domain, and such a step does not count. An exception of the objective reaches the caller.
- **`gradient` and `value_and_gradient`.** A problem with both has its `gradient` checked. Check the other
  with `OptimizationProblem(f; value_and_gradient)`.
- **A Riemannian gradient in place of the Euclidean one.** On a [`GrassmannManifold`](@ref) the check does
  not see it, and it is harmless, because the projection of the solve leaves it as it is. On a
  [`StiefelManifold`](@ref) the gradient of the canonical metric is seen. That of the Euclidean metric is
  not, and is harmless as well: its product with a tangent vector is that of the Euclidean gradient.
- **A Riemannian product in place of the Euclidean one.** `check_hvp` compares the whole matrix that `hvp`
  writes, its normal part too. A product that already holds the curvature term, or only the tangent part,
  fails.
- **The manifolds are the Stiefel and the Grassmann manifold.** A point of a
  [`SymplecticStiefelManifold`](@ref) or a [`BiorthogonalManifold`](@ref) raises an `ArgumentError`, also
  as a leaf of a tree, although a solve starts from it.
- **Devices.** The random numbers are drawn on the host and copied. [`Cayley`](@ref), the default
  retraction of [`GeometricOptimizers.Lift`](@ref) and [`GeometricOptimizers.Ambient`](@ref), needs an LU
  factorisation on the device of the point; `Lift(; retraction = Geodesic())` and, on a
  [`StiefelManifold`](@ref), `Ambient(; retraction = Geodesic())` need none.

**Evaluations.** For the ``n`` steps of an element type, 24 in `Float32` and 53 in `Float64`,
`check_gradient` evaluates the objective ``2n + 1`` times and the gradient once. `check_hvp` evaluates
the gradient ``2n`` times and the product twice, and the objective never where the gradient is a
function. At a manifold point, or in a tree with one, it evaluates the gradient once more, for the curvature
term of the symmetry test.

## The mathematics

The book of Boumal [boumal2023introduction](@cite) treats numerical checks of derivatives on manifolds and
the retractions of second order.

### The order of a central difference

Let ``R_x`` be the retraction at ``x``, ``\xi`` a tangent vector, and ``\varphi(h) = f(R_x(h\xi))`` with
three continuous derivatives. The Taylor expansions of ``\varphi(h)`` and ``\varphi(-h)`` differ in the
odd terms, so

```math
\frac{\varphi(h) - \varphi(-h)}{2h} = \varphi'(0) + \frac{\varphi'''(0)}{6} h^2 + o(h^2) .
```

`check_gradient` compares the quotient with the slope ``s`` that the supplied gradient gives. For a right
gradient ``s = \varphi'(0)``, and the error is ``|\varphi'''(0)| h^2 / 6``, of order 2. For a wrong one
the error tends to ``|\varphi'(0) - s|``, of order 0. Where ``\varphi'''`` is zero, as for a quadratic
objective on a vector space, the quotient is exact and the error has no order.

The other two central differences have the same expansion. `check_hvp` applies it to the components of
``h \mapsto \nabla f(R_x(hv))``, whose derivative at 0 is the derivative of ``\nabla f`` along ``v``, because
``\mathrm{D}R_x(0)[v] = v``. On an array it is ``\nabla^2 f(x) v``. The test `slope` of
`check_retraction` applies it to ``\psi(\alpha) = \langle C, R_x(\alpha\xi) \rangle`` at
``\alpha = 1/2``, with a random matrix ``C``. The derivative is
``\langle C, \mathrm{D}R_x(\alpha\xi)[\xi] \rangle``, and it contains the differential of the retraction.
At ``\alpha = 0`` that differential is the identity, and a slope without it would pass.

### The order of a retraction

A retraction satisfies ``R_x(0) = x`` and ``\mathrm{D}R_x(0)[\xi] = \xi``. With the geodesic ``\gamma``
along ``\xi`` and ``c(h) = R_x(h\xi)``, the error that `check_retraction` reads is

```math
\frac{1}{h} \left\| c(h) - x - h\xi - \frac{h^2}{2} \gamma''(0) \right\|
= \left\| \frac{h}{2} \left( c''(0) - \gamma''(0) \right) + \frac{h^2}{6} c'''(0) + o(h^2) \right\| .
```

It is of order 1 for a retraction, and of order 2 where ``c''(0) = \gamma''(0)``, that is for a
retraction of second order. A map with ``\mathrm{D}R_x(0)[\xi] \neq \xi`` gives the order 0. The
reading is 2 at most, also for the geodesic itself, because the comparison stops at the term in ``h^2``.

### The second derivative of the geodesic

**An array.** The geodesic is ``x + h\xi``, and ``\gamma''(0) = 0``.

**The Stiefel manifold with the Euclidean metric.** The manifold carries the metric of
``\mathbb{R}^{N \times n}``, so the acceleration of a geodesic is normal to it. The normal space at ``Y``
holds the matrices ``YS`` with a symmetric ``S``. The second derivative of ``\gamma^T\gamma = \mathbb{I}``
at 0 is

```math
\gamma''(0)^T Y + 2\, \Xi^T \Xi + Y^T \gamma''(0) = 0 ,
```

and ``\gamma''(0) = YS`` gives ``S = -\Xi^T\Xi``, so ``\gamma''(0) = -Y\Xi^T\Xi``.

**The Stiefel manifold with the canonical metric.** With ``P = \mathbb{I} - \frac{1}{2}YY^T`` let
``W = P\Xi Y^T - Y\Xi^T P``, which is skew-symmetric. From ``PY = \frac{1}{2}Y`` and
``\Xi^T Y = -Y^T\Xi``,

```math
WY = P\Xi - \frac{1}{2} Y \Xi^T Y = \Xi - \frac{1}{2} YY^T\Xi + \frac{1}{2} YY^T\Xi = \Xi .
```

The geodesic is ``\gamma(h) = \exp(hW)\, Y`` [edelman1998geometry](@cite), and therefore

```math
\gamma''(0) = W^2 Y = W\Xi = P\Xi Y^T\Xi - Y\Xi^T P\Xi .
```

**The Grassmann manifold.** A tangent vector satisfies ``Y^T\Xi = 0``, so ``P\Xi = \Xi``, and the formula
above becomes ``\gamma''(0) = -Y\Xi^T\Xi``.

The Cayley transform ``(\mathbb{I} - \frac{h}{2}W)^{-1}(\mathbb{I} + \frac{h}{2}W)\, Y`` has the
expansion ``Y + hWY + \frac{h^2}{2}W^2Y + O(h^3)``. It agrees with the canonical geodesic to second
order, and [`Cayley`](@ref) and [`Geodesic`](@ref) both read 2. In
`Ambient(; metric = EuclideanMetric())` the retraction is the same Cayley transform and the geodesic is
another one. The two second derivatives differ by ``(\mathbb{I} - YY^T)\, \Xi Y^T \Xi``, and the reading is
1 where this matrix is not zero. The retraction is then of first order, and the check passes. The same
holds with `retraction = Geodesic()`, whose curve ``\exp(hW)\, Y`` is the canonical geodesic.

### The rounding error

The computed ``\varphi(\pm h)`` has two errors. The objective has the relative accuracy
``r``, the option `rtol`. The point ``R_x(\pm h\xi)`` has a rounding error of the relative size of the
machine epsilon, which changes the objective by up to that size times

```math
\pi(h) = \sum_l \|G_l\| \max(\|x_l\|, h\|\xi_l\|)
```

with the Euclidean gradient ``G`` at ``x`` and the sum over the leaves ``l`` of a tree, or the single
term of an array or a manifold point. The sum pairs each gradient with its own leaf, so the scale of one
leaf does not enlarge the size of another one.

The gradient that acts on this error is the one at the trial point, and at a stationary point it is not
zero where ``G`` is. Let ``V(h) = \max(|\varphi(h) - f(x)|, |\varphi(-h) - f(x)|)`` be the change of the
objective over the step. By the mean value theorem ``V(h)/h`` is the modulus of a slope
``\varphi'(\tau)`` with ``|\tau| < h``. It estimates the product of the gradient between ``x`` and the
trial point with ``\xi``, whose size is comparable to that of ``x``. With

```math
S(h) = \max \left( |\varphi(h)|,\; |\varphi(-h)|,\; |f(x)|,\; \pi(h),\; V(h)/h \right)
```

the error of the quotient is a small multiple of ``rS/h``. An error ``e`` *counts* where
``h e > 16\, r S``; the factor 16 is the margin for that multiple. The other tests have the same
rule with other sizes:

| test | size ``S`` | ``r`` |
|:--|:--|:--|
| `check_gradient` | as above | `rtol` |
| `retraction` | ``\|x\|`` | `eps(T)` |
| `slope` | the largest of ``\lvert \psi(\alpha \pm h) \rvert`` and ``\sum_l \|C_l\| \max(\|x_l\|, (\alpha + h) \|\xi_l\|)`` | `eps(T)` |
| `product` | the largest of ``\|\nabla f(R_x(\pm hv))\|`` and ``\|Hv\|``, over all leaves | `rtol` |

On a tree, `check_retraction` reads each leaf in its own size ``c_l``, which is ``\|x_l\|`` for an array,
or 1 where that is zero, and 1 for a manifold point. The norms of ``x``, of ``\xi`` and of the error of
the retraction are ``( \sum_l \|\cdot\|_l^2 / c_l^2 )^{1/2}``, and each random ``C_l`` is divided by
``c_l``. A leaf of a large scale then does not hide the error of another one.

The window holds the three smallest consecutive steps ``4h, 2h, h`` whose errors count, where the
truncation error is smallest against an error of the input. The order is

```math
q = \frac{1}{2} \log_2 \frac{e(4h)}{e(h)} ,
```

and the check passes for ``q \geq q_0/2``, with the order ``q_0`` of a right input.

Without a window the order is `NaN`, and there are three cases:

- **No error counts.** The quotient agrees with the supplied quantity to rounding error. The check
  passes where that says something: where ``16\, r S(h) \leq 0.01\, D(h)`` at the largest step with a
  finite error. Here ``D(h)`` is the change that the step makes, so the rounding error is at most 1 % of
  it. The check also passes where every finite error is 0. An objective with an offset that hides its
  change fails.
- **One or two steps count, or no three consecutive ones.** The check fails, and another direction can
  decide.
- **No error is finite.** The check fails.

In the first case ``D(h)`` is the change ``V(h)`` of the objective for `check_gradient`, which is not zero
at a strict minimiser where the slope is. It is ``h|s|`` with the supplied slope ``s`` for `slope`,
``h\|\xi\|`` for `retraction`, and ``h\|Hv\|`` for `product`.

### The smallest error that a check sees

Let the slope of the supplied gradient be wrong by ``\delta > 0``, and take the error as
``e(h) = |\delta + c h^2|`` with ``c = \varphi'''(0)/6``, without the rounding error itself. Let ``S`` be
the largest ``S(h)`` over the steps. It is finite, because ``V(h)/h`` is at most the largest
``|\varphi'|`` on ``[-1, 1]``. At a step with ``16 |c| h^2 \leq \delta/2`` the errors at ``h``, ``2h``
and ``4h`` all lie between ``\delta/2`` and ``3\delta/2``. Two consequences follow:

- Their ratio is at most 3, so a window there has ``q \leq \frac{1}{2}\log_2 3 < 1``, and the check fails.
- All three count where ``h\delta/2 > 16\, rS``. The steps are powers of 2, so the smallest such step
  satisfies ``h_\star \leq 64\, rS/\delta``, and the window lies at ``h_\star`` or at smaller steps.

The check therefore fails where ``h_\star`` satisfies the first condition and ``4 h_\star \leq 1``. Both
hold for

```math
\delta \geq \max \left( 2^{17/3} \left( |c|\, r^2 S^2 \right)^{1/3} ,\; 256\, rS \right) ,
\qquad 2^{17/3} \approx 51 .
```

An error of the slope above this bound is always seen. The bound falls as ``r^{2/3}``, which is
``3.7 \cdot 10^{-11}`` for the machine epsilon of `Float64` and ``2.4 \cdot 10^{-5}`` for that of
`Float32`. With the factor 51 and a large ``c`` or ``S``, an error of some percent can pass in `Float32`.
In the other direction, where ``c = 0`` an error with ``\delta \leq 16\, rS(h)`` at every step counts at
none, and the check cannot see it. Where such a check passes, ``\delta`` is at most ``0.01\, V(h)/h`` at
the largest step ``h`` with a finite error. Near a stationary point that quotient is larger than the
slope, so an error of more than 1 % of the slope can pass there.

The symmetry test of `check_hvp` compares
``|\langle Hv, w \rangle - \langle v, Hw \rangle|`` with ``\|Hv\| \|w\| + \|v\| \|Hw\|``. The
Cauchy–Schwarz inequality bounds the ratio by 1. The rounding error of an inner product is a multiple of
the machine epsilon times the product of the norms, so the bound ``\sqrt{\epsilon}`` leaves room for a
product that is itself less accurate.

On a manifold the test takes for ``Hv`` the tangent part of the matrix ``Z`` that
[From the Euclidean to the Riemannian Hessian](@ref) derives. Its product ``\langle Z, w \rangle`` with a
tangent matrix ``w`` is the Riemannian Hessian, whose symmetry [`RiemannianTrustRegion`](@ref) needs.

The matrix ``Z`` is the sum of the product ``D`` that `hvp` writes and of a curvature term, and the two can
cancel. For ``f(Y) = \|Y\|^2/2``, which is constant on the manifold, ``D = \Xi`` and ``Z`` holds rounding
error alone. Relative to ``\|Z\|`` the asymmetry of this rounding error is not small. Let ``s`` be the size of
the terms,

```math
s = \Big( \sum_l \left( \|D_l\| + \|G_l\| \|\Xi_l\| \right)^2 \Big)^{1/2} ,
```

with the Euclidean gradient ``G`` and the sum over the manifold leaves ``l``, because an array leaf has no
curvature term. The rounding error of ``\langle Z, w \rangle`` from these terms is a small multiple of
``\epsilon\, s \|w\|``. The test therefore takes ``\max(\|Z\|, 16 \sqrt{\epsilon}\, s)`` in place of
``\|Z\|``, with the margin 16 of the order test. Where both products are below their bound, the test passes
an asymmetry up to ``16\, \epsilon`` times the sizes of the terms and the directions. Where both are above it,
the bound changes nothing.

## Reference

```@autodocs
Modules = [GeometricOptimizers]
Pages = ["/optimization/checkers.jl"]
```
