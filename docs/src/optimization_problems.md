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
- [`GeometricOptimizers.Ambient`](@ref)`(; metric = CanonicalMetric(), transport = RotationTransport())`:
  represents tangent vectors as ambient ``N \times n`` matrices and retracts with
  [`cayley_direct!`](@ref). `StiefelManifold` supports [`CanonicalMetric`](@ref) and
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
section chosen for `Lift`.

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
products that it computes: where ``q^TP^{-1}q`` or ``\gamma^TP^{-1}\gamma`` is not positive and finite, or
``\theta`` is not finite, the step goes along ``-\nabla{}f`` and the memory stays.
`status.preconditioner_failures` counts these steps. A count above 0 says that ``P`` is not positive definite,
or that the products leave the range of the element type. A count of 0 does not prove that it is. The
product with ``q = 0`` says nothing about ``P`` and is not tested. The caller checks ``P`` when it builds
it. An error that `ldiv!` raises ends the solve.

### The tests and the restarts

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
  called there, and its value must not be finite. A `Static` step does not change, and ends the solve with
  `NONFINITE` where the value is not finite.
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

There is no claim for `DFP`. No method has one for a scaled ``x``: without a preconditioner the first step
is ``-\nabla{}f``, whose length depends on the units of ``x`` and ``f``. The preconditioner ``P`` of `LBFGS`
is tested with its scale multiplied by ``3 \cdot 10^{-8}`` and by ``3 \cdot 10^{8}``, on a quadratic and
with `initial = :scaled`. With `initial = :bfgs` the scale of ``P`` has an effect at every step.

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
| `NONFINITE` | the value, the gradient or its norm is not finite at the start, or one of them or the iterate is not finite at the next step |
| `LINESEARCH_FAILED` | the line search found no step that keeps or lowers the objective |

The gradient test is ``\|\nabla f(x)\| \leq \max(g_\mathrm{abstol}, g_\mathrm{reltol} \|\nabla f(x_0)\|)``
with the start ``x_0`` of the solve. By default `g_abstol` is 0 and `g_reltol` is the square root of
the machine epsilon. The keywords of [`GeometricOptimizers.OptimizationOptions`](@ref) set them, for
`solve` and for `init`:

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
- `Bisection` evaluates a value and, where that is finite, a slope at every trial.
- `StrongWolfe` evaluates values, and a slope where the value passes. With `approximate = true` it also
  accepts a step by its slope where the change of the value is within its rounding error. With a
  `value_and_gradient` it takes both at every trial.

`status.linesearch_failures` counts the searches that did not reach their own condition.

## Reference

```@autodocs
Modules = [GeometricOptimizers]
Pages = ["/optimization/problem.jl", "/optimization/options.jl", "/optimization/geometry.jl",
    "/optimization/linefunction.jl", "/optimization/gradient.jl", "/optimization/first_order.jl",
    "/optimization/quasi_newton.jl", "/optimization/solver.jl"]
```
