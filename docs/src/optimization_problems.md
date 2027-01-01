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
- neither `gradient` nor `value_and_gradient`, for `AutoForwardDiff()`.

`AutoForwardDiff()` runs on the host and supports plain host arrays as well as host
[`StiefelManifold`](@ref) and [`GrassmannManifold`](@ref) starts (differentiating with respect to
the underlying matrix `Y.A` into a plain Euclidean gradient buffer `g`); other `ADTypes` backends
such as `AutoZygote()` work on arrays and manifolds through the same wrapper. A start on a device
with `AutoForwardDiff()` or a [`NeuralNetworkParameters.NetworkParameters`](@extref) tree with any
`ADTypes` backend needs a function `gradient` or `value_and_gradient`.

The keyword `hessian` gives [`Newton`](@ref) a Hessian in place of the automatic one, as
[A Hessian from the caller](@ref) describes. The other methods ignore it.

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
| `NONFINITE` | the value or the gradient is not finite at the start, or the iterate, the value or the gradient is not finite at the next step, or the Hessian of [`Newton`](@ref) is not finite at a step (a solve whose start meets the gradient test takes no step and ends with `SUCCESS`) |
| `LINESEARCH_FAILED` | the line search found no step that keeps or lowers the objective, or a [`GeometricOptimizers.GradientRegularization`](@ref) refused its unit step |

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

First-order methods on the solve core, and [`Newton`](@ref) without a
[`GeometricOptimizers.GradientRegularization`](@ref), hold a line search of GeometricSolvers: `Static`,
`Backtracking`, `Bisection` or `StrongWolfe`. The searches that this package exports under the same
names are those of SimpleSolvers, which [`Optimizer`](@ref) takes, so the ones here are qualified:

```@example problem
method = GradientMethod(; linesearch = GeometricSolvers.Backtracking(; expand = true))
x, status = solve(prob, [-1.2, 1.0], method, [10.0, 1.0]; g_reltol = 1e-4)
status.code, status.f_calls, status.g_calls
```

The default for `GradientMethod` and `Newton` is `StrongWolfe(; approximate = true)` (see the first
table above for the defaults of the other first-order methods). The searches differ in what they
evaluate at a trial and in what they can decide:

- `Static` takes a fixed step and evaluates nothing before it. Its step does not adapt to the objective.
- `Backtracking` evaluates values. Where the decrease along the direction is below the rounding error of
  the objective, as with a large constant offset, a comparison of values does not show it.
- `Bisection` evaluates slopes, each from a gradient.
- `StrongWolfe` evaluates values, and a slope where the value passes. With `approximate = true` it also
  accepts a step by its slope where the change of the value is within its rounding error. With a
  `value_and_gradient` it takes both at every trial.

`status.linesearch_failures` counts the searches that did not reach their own condition, and a refused
unit step of a [`GeometricOptimizers.GradientRegularization`](@ref).

## Reference

```@autodocs
Modules = [GeometricOptimizers]
Pages = ["/optimization/problem.jl", "/optimization/options.jl", "/optimization/geometry.jl",
    "/optimization/linefunction.jl", "/optimization/gradient.jl", "/optimization/first_order.jl",
    "/optimization/newton.jl", "/optimization/solver.jl"]
```
