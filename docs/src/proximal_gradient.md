```@meta
CurrentModule = GeometricOptimizers
```

# The Proximal Gradient Method

[`ProximalGradient`](@ref) minimises a sum

```math
F(x) = f(x, p) + h(x)
```

over a [`StiefelManifold`](@ref) or a [`GrassmannManifold`](@ref). The function ``f`` is smooth, and
``h`` is convex and need not be differentiable. Such an ``h`` is the sum of the norms of the rows of a
basis, which favours a basis with few nonzero rows. The method is the manifold proximal gradient method of
[chen2020proximal](@cite), with the changes that [this section](@ref "Where the method departs from the paper")
lists.

A method that steps along a subgradient of ``h`` reaches no exact zero in general, so the support of its
result comes from a threshold. A proximal step sets rows or entries to exactly zero.

## Use

The problem holds ``f`` and its gradient, and the method holds ``h``. Here ``f`` is the objective of
principal component analysis, for a covariance whose two leading directions are close to a plane in the
first three coordinates, and the start is the pair of leading eigenvectors:

```jldoctest proximal
julia> using GeometricOptimizers, LinearAlgebra

julia> using GeometricOptimizers: RowNormSum

julia> U = [1 1; 1 -1; 1 0; 0 0; 0 0; 0 0];

julia> C = U * Diagonal([3, 2]) * U' + 0.1 * [cos(i * j) for i in 1:6, j in 1:6];

julia> prob = OptimizationProblem((x, p) -> -tr(x.A' * C * x.A);
           gradient = (g, x, p) -> (g .= -2 .* (C * x.A)));

julia> λ, Q = eigen(Symmetric(C));

julia> x₀ = GrassmannManifold(Q[:, [6, 5]]);

julia> x, status = solve(prob, x₀, ProximalGradient(RowNormSum(1.0); t = 1 / (2 * λ[6])));

julia> status.code
SUCCESS::ReturnCode = 0x00

julia> [iszero(x.A[i, :]) for i in 1:6]
6-element Vector{Bool}:
 0
 0
 0
 1
 1
 1
```

| argument | default | meaning |
|:--|:--|:--|
| `h` | none | the nonsmooth term, [`GeometricOptimizers.RowNormSum`](@ref), [`GeometricOptimizers.AbsoluteSum`](@ref), or a term of the caller |
| `t` | none, required | the step size at the start of a solve; positive and finite |

`t` scales as ``1/L``, with the Lipschitz constant ``L`` of ``\nabla f``. In the example, ``\nabla f(x) = -2Cx``
gives ``L = 2\lambda_\mathrm{max}(C)``. A larger `t` is halved where a step does not lower ``F`` enough. There
is no default, because a scale from the gradient at the start fails at a start where that gradient vanishes up to
rounding, as it does at the eigenvectors above.

The method takes no line search and no representation. `solve`, `init`, `solve!` and
[`GeometricOptimizers.step!!`](@ref) run it with the options and the status of
[Optimization Problems](@ref), where

- `status.f` is ``F``, and not ``f``;
- `status.gnorm` is the measure ``\|V\|_F/t`` of the [derivation](@ref "The subproblem") below, which the gradient
  test compares with `g_abstol` and with `g_reltol` times its value at the start;
- `status.stepnorm` is ``\|V\|_F``;
- `status.linesearch_failures` counts the steps in which no step size lowers ``F`` enough.

`solver.state.method_state.t` is the step size that a solve has reached. It never grows in a solve, and a new
`solve!` starts again with the `t` of the method.

### Limits

- The start is a [`StiefelManifold`](@ref) or a [`GrassmannManifold`](@ref) on the host, and the supported
  element types are `Float32` and `Float64`. A vector, a matrix, a parameter tree and a device array raise an `ArgumentError`.
- On a [`GrassmannManifold`](@ref), ``h`` must not depend on the basis that represents the subspace.
  `RowNormSum` does not, and `AbsoluteSum` does, so the latter raises an `ArgumentError` there.
- From a start near a minimiser the relative test has no scale, and the solve can end with `STALLED`,
  `MAXITERS` or `LINESEARCH_FAILED`. Set `g_abstol` there.
- A `t` far above ``1/L`` makes ``\|V\|_F/t`` at the start small, and with it the relative test strict. It also
  raises [the smallest step size](@ref "The smallest step size"), so the solve can end with `LINESEARCH_FAILED`.
- ``V`` has a rounding error of about ``\sqrt{n}\,\epsilon``, so that of the measure is about
  ``\sqrt{n}\,\epsilon/t``. For a `t` many orders of magnitude below ``1/L`` this exceeds the measure, and ``V`` can
  round to zero. The solve then reports `SUCCESS` at a point that is not stationary. Choose `t` of the order of
  ``1/L``.
- The method is of first order, and a solve can need many steps, with either term. It then ends with `MAXITERS`
  at the cap, or with `STALLED` where the steps change ``F`` by less than its rounding error. The options
  `max_iterations` and `max_stalls` of [`GeometricOptimizers.OptimizationOptions`](@ref) set how long it goes on.
- Where the iteration for the subproblem ends without a solution, `t` is halved and stays smaller for the rest of
  the solve. `solver.state.method_state.t` shows this. A second `solve!` starts from the iterate with the `t` of the
  method. Without a solution for any `t`, the solve ends with `LINESEARCH_FAILED` and a `gnorm` of `NaN`.
- The acceptance of a step allows a rounding error of ``4\epsilon|f|`` in ``f``. That of an ``f`` that subtracts a
  large constant, or that adds many terms in `Float32`, can be larger. Steps close to the minimiser are then
  rejected, and the solve can end with `LINESEARCH_FAILED`.
- [`Optimizer`](@ref) and [`TrainingOptimizer`](@ref) do not accept the method.

### A term of the caller

A term is a subtype of [`GeometricOptimizers.ProximalTerm`](@ref) with methods for its value, its proximal map
and the product of the generalised Jacobian of that map with a matrix. This one is a sum of absolute values in
which each row has a weight of its own:

```@example proximal_term
using GeometricOptimizers
import GeometricOptimizers: term_value, prox!, prox_jacobian!

struct WeightedRows{W} <: GeometricOptimizers.ProximalTerm
    w::W
end
term_value(h::WeightedRows, x) = sum(h.w .* abs.(x))
prox!(P, h::WeightedRows, Z, t) = (P .= sign.(Z) .* max.(abs.(Z) .- t .* h.w, 0))
prox_jacobian!(W, h::WeightedRows, Z, t, D) = (W .= (abs.(Z) .> t .* h.w) .* D)

prob = OptimizationProblem((x, p) -> sum(abs2, x.A .- p) / 2)
x, status = solve(prob, StiefelManifold([0.6; 0.0; 0.8;;]),
    ProximalGradient(WeightedRows((0.1, 0.5, 1.5)); t = 0.5), [2.0; 1.0; 1.0;;])
status.code, x.A
```

## The subproblem

Let ``x \in \mathbb{R}^{N\times n}`` with ``x^Tx = \mathbb{I}`` be the iterate and ``G = \nabla f(x)`` the
Euclidean gradient. A tangent vector ``V`` at ``x`` is a matrix with

```math
\mathrm{sym}(x^TV) = 0 \quad \text{on } St(n, N), \qquad x^TV = 0 \quad \text{on } Gr(n, N),
```

where ``\mathrm{sym}(A) = (A + A^T)/2``, and a tangent vector of the Grassmann manifold is represented by its
horizontal lift at the basis ``x``. All norms and inner products are those of Frobenius. The step is the solution
of

```math
V = \mathrm{argmin}_V \; q(V), \qquad
q(V) = \langle H, V \rangle + \frac{1}{2t}\|V\|^2 + h(x + V), \qquad V \text{ tangent at } x,
```

with the tangent projection ``H`` of ``G``,

```math
H = G - x\,\mathrm{sym}(x^TG) \quad \text{on } St(n, N), \qquad H = G - x\,x^TG \quad \text{on } Gr(n, N).
```

``G - H`` is orthogonal to the tangent space, so ``\langle G, V \rangle = \langle H, V \rangle``, and ``H`` in place
of ``G`` changes no solution.

``q`` is strongly convex, so its minimiser on the tangent space is unique. Two consequences follow.

**``V = 0`` exactly at a stationary point.** ``V = 0`` is the minimiser if and only if ``-H - S`` is orthogonal to
the tangent space for some subgradient ``S \in \partial h(x)``. This is the first-order condition for a
minimiser of ``F`` on the manifold. The gradient of ``f`` does not vanish there, so the measure of stationarity
is ``\|V\|/t``. For ``h = 0`` it is ``V = -tH`` and the measure is ``\|H\|``, the norm of the Riemannian gradient in
the Euclidean metric.

**``V`` is a direction of descent.** The function ``q`` is strongly convex with the constant ``1/t``, and ``V``
minimises it on a linear space that holds 0. So ``q(0) \geq q(V) + \|V\|^2/(2t)``, which is

```math
\langle H, V \rangle + h(x + V) - h(x) \leq -\frac{1}{t}\|V\|^2. \tag{1}
```

## The multiplier equations

The tangent condition gets a multiplier ``M/t``. On the Stiefel manifold the condition is a symmetric
``n\times n`` matrix, so ``M`` is symmetric, and ``\langle M, \mathrm{sym}(x^TV)\rangle = \langle M, x^TV\rangle``. On
the Grassmann manifold ``M`` is a general ``n\times n`` matrix. In both cases the Lagrange function is, with
``P = x + V``,

```math
\begin{aligned}
\mathcal{L}(P, M)
&= \langle H, P - x\rangle + \frac{1}{2t}\|P - x\|^2 + h(P) + \frac{1}{t}\langle M, x^T(P - x) \rangle \\
&= \frac{1}{t}\Big( \frac{1}{2}\|P - Z\|^2 + t\,h(P) \Big) + c(M), \qquad Z = x - tH - xM,
\end{aligned}
```

where ``c(M)`` does not depend on ``P``. Its minimiser in ``P`` is the value of the proximal map,

```math
P(M) = \mathrm{prox}_{th}(Z) = \mathrm{argmin}_P \; \frac{1}{2}\|P - Z\|^2 + t\,h(P), \qquad V(M) = P(M) - x.
```

The condition on ``M`` is that ``V(M)`` is tangent. These are the two multiplier equations:

```math
E(M) = \mathrm{sym}\big(x^TV(M)\big) = 0, \; M = M^T \quad \text{on } St(n, N), \qquad
E(M) = x^TV(M) = 0 \quad \text{on } Gr(n, N).
```

The constraint is linear and ``h`` is finite and convex, so a multiplier exists, and ``V(M)`` is the solution of the
subproblem for each of them. ``M`` need not be unique.

### The proximal maps of the two terms

Both terms are sums, so the minimisation splits. With ``\tau = t\gamma``, the map of ``\gamma\sum_i\|x_i\|`` acts on
each row ``z`` of ``Z``, and the map of ``\gamma\sum_{ij}|x_{ij}|`` on each entry ``z``:

```math
\mathrm{prox}(z) = \begin{cases} 0 & \|z\| \leq \tau, \\ (1 - \tau/\|z\|)\,z & \|z\| > \tau, \end{cases}
\qquad
\mathrm{prox}(z) = \begin{cases} 0 & |z| \leq \tau, \\ z - \tau\,\mathrm{sign}(z) & |z| > \tau. \end{cases}
```

For a row, the optimality condition of ``\|p - z\|^2/2 + \tau\|p\|`` at ``p = 0`` is ``z = \tau s`` with
``\|s\| \leq 1``, which is ``\|z\| \leq \tau``. At ``p \neq 0`` it is ``p + \tau p/\|p\| = z``, so ``p`` is a positive
multiple of ``z`` with ``\|p\| = \|z\| - \tau``. The case of an entry is that of a row with one entry. Away from
``\|z\| = \tau`` the maps are differentiable. The derivative is 0 in the first case. In the second case it is, in the
direction ``d``,

```math
\Big(1 - \frac{\tau}{\|z\|}\Big)d + \frac{\tau}{\|z\|^3}\,z\,(z^Td) \quad \text{for a row}, \qquad
d \quad \text{for an entry}.
```

At ``\|z\| = \tau`` the code takes 0, which is a limit of derivatives and so an element of the generalised
Jacobian. For ``\tau = 0`` the map and its derivative are the identity.

## The dual function and its Newton method

``\mathcal{L}(P(M), M)`` is the dual objective, a concave function of ``M``. Multiplied by ``-t``, and without the
terms that do not depend on ``M``, it is

```math
\psi(M) = \langle Z, P\rangle - \frac{1}{2}\|P\|^2 - t\,h(P) + \langle M, x^Tx\rangle, \qquad
Z = x - tH - xM, \quad P = \mathrm{prox}_{th}(Z).
```

To see this, expand ``t\mathcal{L}`` as
``\frac12\|P\|^2 - \langle Z, P\rangle + t\,h(P) + \frac12\|x\|^2 - t\langle H, x\rangle - \langle xM, x\rangle``, with
``\langle xM, x\rangle = \langle M, x^Tx\rangle``. The first three terms of ``\psi`` are the maximum over ``P`` of
functions that are affine in ``M``, so ``\psi`` is convex. At the maximiser the derivative with respect to ``P`` does
not contribute, and

```math
\mathrm{d}\psi = \langle \mathrm{d}Z, P\rangle + \langle \mathrm{d}M, x^Tx\rangle
= -\langle \mathrm{d}M, x^T(P - x)\rangle = -\langle \mathrm{d}M, E(M)\rangle .
```

So ``\nabla\psi = -E``, and the multiplier equation is the minimisation of a convex function of ``n^2``, or of
``n(n+1)/2``, unknowns.

``E`` is not differentiable everywhere. With an element ``D(Z)`` of the generalised Jacobian of the proximal map, a
generalised Hessian of ``\psi`` is

```math
J[d] = x^T D(Z)[x\,d],
```

symmetrised on the Stiefel manifold. A proximal map of a convex function is the gradient of a convex function and
does not increase distances, so ``D(Z)`` is symmetric with eigenvalues in ``[0, 1]``, and ``J`` is symmetric and
positive semidefinite. ``J`` is singular where many rows of ``P`` vanish. The regularised Newton direction is the
solution of

```math
(J + \mu\mathbb{I})\,d = E, \qquad \mu = 0.1\min(0.01, \|E\|).
```

It satisfies ``\langle\nabla\psi, d\rangle = -\langle E, d\rangle < 0`` for ``E \neq 0``, so ``\psi`` decreases along ``d``.
Conjugate gradients solve the system to the relative residual ``\min(0.1, \|E\|)``, in at most ``\max(10, 2n^2)``
products with ``J``. Every iterate of the conjugate gradients from 0 satisfies the same inequality. No product
forms a matrix of more than ``N n`` entries.

The step length along ``d`` starts at 1 and is halved up to 30 times. A step ``\sigma`` is taken where the residual
``\|E\|`` is at most half the last one, or where

```math
\psi(M + \sigma d) \leq \psi(M) - 10^{-4}\,\sigma\,\langle E, d\rangle
+ 4\epsilon\,\big(|\psi(M)| + \|Z(M)\|^2\big),
```

with the machine epsilon ``\epsilon``. The last term is the rounding error of ``\psi``. Close to the solution the
decrease of ``\psi`` is smaller than this error. The iteration starts at ``M = 0`` and ends at
``\|E\| \leq 2\epsilon\sqrt{n}\max(1, \|Z\|)``, after at most ``50 + 10n^2`` steps. Only this test on ``\|E\|``
returns a solution. The method is a regularised semismooth Newton method as in
[xiao2018regularized](@cite), with the line search on ``\psi`` in place of the projection steps there.

The code relies on no rate of this iteration. Where it ends without a solution, the step size ``t`` is halved and
the subproblem is solved again, at most 60 times. Without any solution the measure of stationarity is `NaN`, and
the next step ends with `LINESEARCH_FAILED`.

## The new iterate

The new iterate is

```math
y = (x + V)R^{-1}, \qquad R^TR = (x + V)^T(x + V), \quad R \text{ upper triangular with a positive diagonal.}
```

**The rank.** ``V`` is tangent, so ``x^TV + V^Tx = 0`` on both manifolds, and

```math
(x + V)^T(x + V) = \mathbb{I} + V^TV. \tag{2}
```

Its eigenvalues are at least 1. So ``x + V`` has full rank for every ``V``, ``R`` exists, and ``y^Ty = \mathbb{I}``.
On the Grassmann manifold ``y`` is a basis of the column space of ``x + V``. In floating-point arithmetic the
factorisation can fail for ``\|V\|^2`` near ``1/\epsilon``, where the identity in (2) is lost. This is a rejected
trial.

**The zeros.** Row ``i`` of ``y`` is row ``i`` of ``x + V`` times ``R^{-1}``, computed by triangular solves that do not
mix rows. A row that the proximal map sets to zero has ``V_i = -x_i`` exactly, so ``(x + V)_i`` and ``y_i`` are exactly
zero. A Householder QR and the Cayley transform combine rows, and leave such a row at the level of round-off or
of ``\|V\|^2``. A zero entry of a nonzero row stays exactly zero where every entry to its left is zero, as in the
first column. Elsewhere ``y`` has in general an entry of the order of ``\|V\|^2`` there, which vanishes as the solve
converges.

**The basis.** Let ``h`` be invariant under ``x \mapsto xQ`` with an orthogonal ``Q``, and let ``f`` be a function of the
subspace. At the basis ``xQ`` the projection ``H`` and the solution ``V`` become ``HQ`` and ``VQ``, because ``q`` has the
same values there. Then ``x + V`` becomes ``(x + V)Q``, which spans the same subspace. So the iterates on the
Grassmann manifold do not depend on the basis, up to rounding.

## The step size

The trial ``y`` is accepted where

```math
F(y) \leq F(x) - \frac{1}{2t}\|V\|^2 + 4\epsilon\,\big(|f(x)| + |h(x)|\big). \tag{3}
```

The last term is the rounding error of the two values. It reads ``|f| + |h|`` and not ``|F|``, because ``f`` and ``h``
can cancel. Otherwise ``t`` is halved and the subproblem is solved again. A trial where ``F`` is not finite is rejected
as well.

### Why the halving ends

Let ``\nabla f`` be Lipschitz continuous with the constant ``L`` on the convex hull of the manifold, let ``G_0`` be the
maximum of ``\|\nabla f\|`` on the manifold, and let ``h`` be Lipschitz continuous with the constant ``\ell``. For the
two terms of the package ``\ell = \gamma\sqrt{N}`` and ``\ell = \gamma\sqrt{Nn}``.

*The distance of ``y`` from ``x + V``.* Write ``R = \mathbb{I} + T`` with ``T`` upper triangular. From
``x + V = yR`` follows ``y - (x + V) = -yT``, whose norm is ``\|T\|``. By (2), ``T + T^T + T^TT = V^TV``. The square of
each diagonal entry of ``R`` is a Schur complement of ``\mathbb{I} + V^TV``, hence at least 1, so the diagonal of ``T`` is not
negative. The trace of the equation is ``2\,\mathrm{tr}\,T + \|T\|^2 = \|V\|^2``, so ``\|T\| \leq \|V\|``. For an upper
triangular matrix ``\|T + T^T\|^2 = 2\|T\|^2 + 2\sum_j T_{jj}^2 \geq 2\|T\|^2``. Together,

```math
\sqrt{2}\,\|T\| \leq \|T + T^T\| = \|V^TV - T^TT\| \leq \|V\|^2 + \|T\|^2 \leq 2\|V\|^2 .
```

So ``\|y - x - V\| \leq \sqrt{2}\,\|V\|^2``, and ``\|y - x\| \leq \|V\| + \|T\| \leq 2\|V\|``.

*The decrease.* With these bounds,

```math
\begin{aligned}
f(y) &\leq f(x) + \langle G, y - x\rangle + \frac{L}{2}\|y - x\|^2
      \leq f(x) + \langle H, V\rangle + \big(\sqrt{2}\,G_0 + 2L\big)\|V\|^2, \\
h(y) &\leq h(x + V) + \sqrt{2}\,\ell\,\|V\|^2 .
\end{aligned}
```

The sum of the two and (1) give

```math
F(y) \leq F(x) - \Big(\frac{1}{t} - c\Big)\|V\|^2, \qquad c = \sqrt{2}\,(G_0 + \ell) + 2L .
```

So every ``t \leq 1/(2c)`` passes (3), and a solve that starts with ``t_0`` never goes below
``t_\star = \min(t_0, 1/(4c))``.

### What follows for a solve

Under the same conditions, and in exact arithmetic without the rounding term in (3), the sum of the decreases is
bounded by ``F(x_0) - \min F``, where the minimum exists because the manifold is compact. With the measure
``m_k = \|V_k\|/t_k`` and ``\|V_k\|^2/(2t_k) = t_k m_k^2/2 \geq t_\star m_k^2/2``,

```math
\min_{k < K} m_k \leq \sqrt{\frac{2\,(F(x_0) - \min F)}{t_\star K}} .
```

So ``m_k \to 0``. ``t`` is halved finitely often and is constant from some step on, and for a fixed ``t`` the solution
``V`` depends continuously on ``x``. Every limit point of the iterates is therefore a stationary point of ``F``.

The conditions are the Lipschitz continuity of ``\nabla f`` and of ``h``, the convexity of ``h``, and an exact solution of
each subproblem. The statement says nothing on a *global* minimiser, and the limit can depend on the start.
Theorem 5.5 of [chen2020proximal](@cite) states the same of the limit points on the Stiefel manifold, under the same
conditions on ``f`` and ``h``, for the step control of their Algorithm 1.

### The smallest step size

No halving in a step goes below

```math
t_\mathrm{min} = \frac{\sqrt{n\,\epsilon}}{r},
```

with the measure ``r`` at the start of the solve. The evaluation of the start has no ``r`` yet, and only the number of its
halvings is bounded. The entries of ``V = P - x`` carry a rounding error of the order
``\epsilon`` relative to ``x``, and ``\|x\| = \sqrt{n}``. So the measure ``\|V\|/t`` has an error of about ``\epsilon\sqrt{n}/t``,
which reaches ``\sqrt{\epsilon}\,r``, the default tolerance, at ``t = t_\mathrm{min}``. Below it ``V`` can round to zero at a
point that is not stationary. A step that reaches ``t_\mathrm{min}`` keeps the iterate and ends with
`LINESEARCH_FAILED`, or with `NONFINITE` where the last value of ``F`` is not finite.

## The evaluations

The solution of the subproblem evaluates neither ``f`` nor its gradient. For ``k`` accepted steps and ``r`` rejected
trials that reach an evaluation, a solve makes

| the problem has | values of ``f`` | gradients |
|:--|:--|:--|
| a gradient of its own, or an automatic one | ``1 + k + r`` | ``1 + k`` |
| `value_and_gradient` alone | ``1 + k + r`` | ``1 + k + r`` |

In the second case each request is one call of `value_and_gradient`, and ``f`` alone is not called. Each
re-orthonormalisation (`reorthonormalize_every`) adds one value and one gradient.

The iteration does not depend on the scale of ``F``: for ``s > 0``, the objective ``s f + s h`` with the step size ``t/s``
gives the same iterates up to rounding, because ``tH``, ``th`` and ``M`` do not change.

## Where the method departs from the paper

- **The step control.** Algorithm 1 of [chen2020proximal](@cite) keeps ``t`` and shortens the step to
  ``x + \alpha V`` with ``\alpha \leq 1``, and their Algorithm 2 also changes ``t`` between two steps. Here
  ``\alpha`` is 1 and ``t`` is halved. With the same retraction, and where no trial is rejected, the iterates are those
  of their Algorithm 1. For ``\alpha < 1`` a row of ``x + \alpha V = (1 - \alpha)x + \alpha P`` is in general zero
  only where the rows of both ``x`` and ``P`` are, so a shortened step makes in general no new exact zero.
- **The Grassmann manifold.** The paper treats the Stiefel manifold. The equations for the Grassmann manifold are
  those of this page.
- **The inner line search.** The Newton method for the multiplier decides its step length by the residual and the
  dual function ``\psi``. The one of the paper decides by the residual, with the safeguard step of
  [xiao2018regularized](@cite).

## Reference

```@autodocs
Modules = [GeometricOptimizers]
Pages = ["/optimization/proximal_gradient.jl"]
```

```@raw latex
\begin{comment}
```

## References

```@bibliography
Pages = []
Canonical = false

chen2020proximal
xiao2018regularized
```

```@raw latex
\end{comment}
```
