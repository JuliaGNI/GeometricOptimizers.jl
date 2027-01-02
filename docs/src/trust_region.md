```@meta
CurrentModule = GeometricOptimizers
```

# The Trust Region

[`RiemannianTrustRegion`](@ref) solves an [`OptimizationProblem`](@ref) on a plain `AbstractArray`, a
[`StiefelManifold`](@ref), a [`GrassmannManifold`](@ref) or a
[`NeuralNetworkParameters.NetworkParameters`](@extref) tree of them, on the host or on a device. It reads the
Hessian through products ``\nabla^2 f(x) v`` alone and assembles no matrix. The first part of this page says
how to use it. [The mathematics of a step](@ref) derives each formula that it evaluates, and states the
conditions of convergence. [The mathematics on a manifold](@ref) derives the Riemannian Hessian from the
product that the caller gives.

## Use

The problem can give the product with the keyword `hvp`. `hvp(Hv, x, v, p)` writes
``\nabla^2 f(x) v`` into `Hv`, an array like `x`. Its return value is not read.

```jldoctest trustregion
julia> using GeometricOptimizers, LinearAlgebra

julia> f(x, p) = sum(cosh, x) + sum(abs2, diff(x)) / 2 - dot(p, x);

julia> function laplacian!(y, x)
           for i in eachindex(x)
               left = i == firstindex(x) ? zero(x[i]) : x[i] - x[i - 1]
               right = i == lastindex(x) ? zero(x[i]) : x[i] - x[i + 1]
               y[i] = left + right
           end
           y
       end;

julia> gradient!(g, x, p) = (laplacian!(g, x); g .+= sinh.(x) .- p);

julia> hvp!(Hv, x, v, p) = (laplacian!(Hv, v); Hv .+= cosh.(x) .* v);

julia> p = [1.0, 0.0, 0.0, -2.0];

julia> prob = OptimizationProblem(f; gradient = gradient!, hvp = hvp!);

julia> x, status = solve(prob, [2.0, -1.0, 0.5, 1.0], RiemannianTrustRegion(), p);

julia> status.code
SUCCESS::ReturnCode = 0x00

julia> norm(gradient!(similar(x), x, p)) < 1e-6
true

julia> status.hvp_calls > 0
true

julia> status.g_calls == status.iterations + 1
true
```

Without `hvp` each product is a difference of two gradients, one of which the solve already holds. It
therefore costs one gradient, which `g_calls` counts:

```jldoctest trustregion
julia> prob = OptimizationProblem(f; gradient = gradient!);

julia> y, status = solve(prob, [2.0, -1.0, 0.5, 1.0], RiemannianTrustRegion(), p);

julia> norm(y - x) < 1e-6
true

julia> status.g_calls == status.iterations + 1 + status.hvp_calls
true
```

The gradient can be automatic too. With `OptimizationProblem(f)` alone, each difference takes a gradient of
`AutoForwardDiff()`.

The Hessian can be indefinite. Here the start is near the saddle point ``(0, 0)``, and the minimisers are
``(0, \pm 1)``:

```jldoctest trustregion
julia> saddle = OptimizationProblem((x, p) -> x[1]^2 + x[2]^4 / 4 - x[2]^2 / 2);

julia> x, status = solve(saddle, [1.0, 0.1], RiemannianTrustRegion());

julia> isapprox(x, [0, 1]; atol = 1e-6)
true
```

### Manifolds and parameter trees

At a point of a [`StiefelManifold`](@ref) or a [`GrassmannManifold`](@ref), `hvp(Hv, x, v, p)` writes the
derivative of the *Euclidean* gradient at `x` along `v`, the same derivative as on a plain matrix. `x` is the
manifold point, `v` is a tangent matrix of the shape of `x.A`, and `Hv` is a plain matrix of that shape. The
method adds the term for the curvature of the manifold itself, so an `hvp` without that term is the right one.

This example minimises ``f(Y) = -\mathrm{tr}(Y^T A Y N)``. The columns of the solution are eigenvectors of
``A`` for its three largest eigenvalues, and the minimum value is ``-(3 \cdot 6 + 2 \cdot 5 + 4)``:

```jldoctest trustregion
julia> A, N = Diagonal(1.0:6.0), Diagonal([3.0, 2.0, 1.0]);

julia> trace = OptimizationProblem((Y, p) -> -tr(Y.A' * A * Y.A * N);
           gradient = (g, Y, p) -> (g .= -2 .* (A * Y.A * N)),
           hvp = (Hv, Y, v, p) -> (Hv .= -2 .* (A * v * N)));

julia> Y₀ = StiefelManifold(Matrix(qr([i == j ? 2.0 : 1 / (i + j) for i in 1:6, j in 1:3]).Q)[:, 1:3]);

julia> GeometricOptimizers.check_hvp(trace, Y₀).passed
true

julia> Y, status = solve(trace, Y₀, RiemannianTrustRegion());

julia> status.code
SUCCESS::ReturnCode = 0x00

julia> Y isa StiefelManifold
true

julia> isapprox(status.f, -32; rtol = 1e-12)
true
```

In a [`NeuralNetworkParameters.NetworkParameters`](@extref) tree, `v` and `Hv` are trees of plain arrays with
the keys of `x`. Each leaf of `Hv` is the derivative of the gradient of that leaf along all leaves of `v`, so
an `hvp` that leaves out the coupling between two leaves is wrong. The tree has one radius, and one inner
iteration runs over all leaves.

```jldoctest trustregion
julia> B = [1 / (i + j) for i in 1:6, j in 1:2];

julia> factor = OptimizationProblem((x, p) -> sum(abs2, x.Y.A * x.W - B) / 2;
           gradient = (g, x, p) -> (R = x.Y.A * x.W - B; g.Y .= R * x.W'; g.W .= x.Y.A' * R),
           hvp = (Hv, x, v, p) -> begin
               R, dR = x.Y.A * x.W - B, v.Y * x.W + x.Y.A * v.W
               Hv.Y .= dR * x.W' .+ R * v.W'
               Hv.W .= x.Y.A' * dR .+ v.Y' * R
           end);

julia> using NeuralNetworkParameters: NetworkParameters

julia> x₀ = NetworkParameters((Y = Y₀, W = [1.0 0.0; 0.0 1.0; 0.5 0.5]));

julia> x, status = solve(factor, x₀, RiemannianTrustRegion());

julia> status.code
SUCCESS::ReturnCode = 0x00

julia> norm(x.Y.A * x.W - B) < 1e-6
true
```

The option `representation` selects how the method stores a tangent vector.
[`GeometricOptimizers.Lift`](@ref), the default, holds its coordinates in a frame, and
[`GeometricOptimizers.Ambient`](@ref) holds the matrix. With [`CanonicalMetric`](@ref) and [`Cayley`](@ref)
both give the same iterates up to rounding. `Ambient(; metric = EuclideanMetric())` takes another metric on a
Stiefel point, and with it other iterates. The method moves no tangent vector from one point to another, so it
does not read the `transport` of `Ambient`.

### A preconditioner for the inner iteration

Where the eigenvalues of the Hessian differ by many orders of magnitude, an inner iteration needs many
products. A symmetric positive definite matrix ``P`` that approximates the Hessian, and whose systems are cheap
to solve, lowers their number. The keyword `preconditioner` of `solve` and `init` takes any object with a
method `LinearAlgebra.ldiv!(z, P, r)`, which writes ``P^{-1} r`` into `z`, such as a `Diagonal` or a `Cholesky`
factorisation. Both arrays have the shape of the iterate. The start is a plain array; a manifold point and a
parameter tree raise an `ArgumentError`. The solver holds `P` itself and no copy.

```jldoctest trustregion
julia> d = exp10.(range(0, 6; length = 50));

julia> stiff = OptimizationProblem((x, p) -> sum(d .* x .^ 2) / 2;
           gradient = (g, x, p) -> (g .= d .* x), hvp = (Hv, x, v, p) -> (Hv .= d .* v));

julia> P = Diagonal(d .* (1 .+ sin.(1:50) ./ 2));

julia> _, plain = solve(stiff, ones(50), RiemannianTrustRegion(; radius = 1e4); g_reltol = 1e-4);

julia> _, status = solve(stiff, ones(50), RiemannianTrustRegion(; radius = 1e4); g_reltol = 1e-4,
           preconditioner = P);

julia> status.code, 5 * status.hvp_calls < plain.hvp_calls
(GeometricSolvers.SUCCESS, true)
```

**The radius is a length in the norm of `P`.** With a preconditioner the trust region is
``\|\eta\|_P = \sqrt{\eta^T P \eta} \leq \Delta``, and `radius` and `max_radius` are bounds of ``\|\eta\|_P``.
For a ``P`` near the Hessian, ``\|\eta\|_P^2 / 2`` is near the quadratic part of the model, so a suitable
radius depends on the scale of `f` and no longer on that of `x`. A factor ``\sigma`` in ``P`` changes no inner
iterate, but the ball of ``\sigma P`` with the radius ``\Delta`` is the ball of ``P`` with the radius
``\Delta / \sqrt{\sigma}``. The `stepnorm` of the status stays the Euclidean length of the step.

**A refresh.** The solver calls [`GeometricOptimizers.refresh!`](@ref)`(P, x, p)` once per step, at the iterate
`x` and before the first product, and never at a trial point. It does nothing by default. A refresh keeps the
number ``\Delta``, which is then a length in the norm of the new ``P``.

**The cost.** One inner iteration calls `ldiv!` once at its start and once after each product that does not end
on the boundary.

**A matrix that is not positive definite.** The solver tests the numbers ``r^T P^{-1} r`` that the inner
iteration computes. Where one is negative or not finite, or the first one is 0, the trial starts again without
``P``, and the radius is the same number ``\Delta``, in the Euclidean norm. The products before that stay in
`hvp_calls`. `status.preconditioner_failures` counts these trials, so a step with a refused trial can count
more than one. A count of 0 does not prove that ``P`` is positive definite. An error that `ldiv!` raises ends
the solve.

```jldoctest trustregion
julia> _, status = solve(stiff, ones(50), RiemannianTrustRegion(; radius = 1e4); g_reltol = 1e-4,
           preconditioner = Diagonal(-d));

julia> status.code, status.preconditioner_failures > 0
(GeometricSolvers.SUCCESS, true)
```

[The preconditioned iteration](@ref) has the derivation.

### The options

| keyword | default | meaning |
|:--|:--|:--|
| `radius` | `1` | the radius ``\Delta`` at the start of a solve, positive and finite |
| `max_radius` | `Inf` | the upper bound of ``\Delta``, at least `radius` |
| `inner_iterations` | `nothing` | the largest number of products of one inner iteration, at least 1; with `nothing`, the number of entries of `x`, over all leaves of a tree, which bounds any other value too |
| `representation` | `nothing` | [`GeometricOptimizers.Lift`](@ref) or [`GeometricOptimizers.Ambient`](@ref) for a manifold point; with `nothing`, `Lift()` |

The radius is a length in the space of `x`, on a manifold the length of a tangent vector in the metric of the
representation, and with a preconditioner ``P`` a length in the norm of ``P``. A solve adapts it, but without a
``P`` a default of 1 suits unknowns of the scale 1. Where the unknowns have the scale ``10^6``, the radius
doubles about twenty times before the steps have that length, and where they have the scale ``10^{-6}`` the
first trials can be refused. Set `radius` to the distance that the first step may go. A problem whose unknowns
have different scales needs a change of variables or a preconditioner, because the ball has the same radius in
every direction. With `g_abstol = 0`, the default, a positive factor on the objective changes neither the steps
nor the tests, up to rounding, unless values overflow or underflow.

### The cost of a step

A solve of ``k`` steps without a refused trial evaluates ``k + 1`` values and ``k + 1`` gradients. Each
refused trial adds one value, and one gradient where [the slopes](@ref "The ratio at the round-off floor")
decide or where `value_and_gradient` gives the value. A trial point that overflows is refused and adds
neither. To these come the products, which [`GeometricOptimizers.OptimizationStatus`](@ref) counts in
`hvp_calls`: one inner iteration takes at most as many of them as `x` has entries, and a trial after a refused
one takes its own. A product by a difference also counts in `g_calls`, and in `f_calls` where
`value_and_gradient` is the only gradient.

All products of one step have the same `x`. An `hvp` can therefore keep what depends on `x` alone, such as a
factorisation. The last gradient that the solve evaluated can be one at a refused trial, so a cache that the
gradient fills compares the values of `x` before it is used again.

### Limits

- An [`Optimizer`](@ref) and the training loop of an `OptimizationProblem`, as [The Training Step](@ref)
  describes it, refuse the method.
- The product must be symmetric, ``u^T \nabla^2 f(x) v = v^T \nabla^2 f(x) u``. The method does not test it.
  [`GeometricOptimizers.check_hvp`](@ref)`(prob, x, p)` tests the product of the problem and its symmetry at
  `x` before a solve, as [Checking Derivatives and Retractions](@ref) describes.
- A manifold gives no bound of the radius. The retractions of the package are defined for a step of every
  length, and a step that is too long fails the test of the ratio. The theorem of convergence needs a finite
  `max_radius`, as [Global convergence](@ref) says.
- `Ambient(; metric = EuclideanMetric())` has a retraction of first order.
  [The order of the retraction](@ref) says what follows for the model.
- Without `hvp`, the step ``h`` of the difference grows with the norm over all leaves of a tree. A large array
  leaf makes it too long for a manifold leaf, and the products there lose their accuracy. Such a tree needs an
  `hvp`, or a change of variables that gives the array leaf the scale 1.
- [`Cayley`](@ref) and `Ambient` need an LU factorisation on the device of the point.
  `Lift(; retraction = Geodesic())` needs none.
- A preconditioner needs a plain array as the start.
- The method ignores the keyword `hessian` of the problem.
- A solve ends at a stationary point, which can be a saddle point: a start with ``\nabla f(x_0) = 0``
  takes no step.

A solve ends with `SUCCESS` where the gradient test holds and with `MAXITERS` at the iteration cap. A solve
whose start meets the gradient test takes no step and no product. A solve ends with `NONFINITE` where the value
or the gradient at the start, a product of a step, or the gradient at an accepted trial is not finite, and
where all trials of one step are refused (at most 50, or fewer where the radius underflows to 0) and the value
or evaluated gradient at the last one is not finite. Where they are finite the code is `STALLED`, as after
steps that no longer change the iterate. The iterate is then the last accepted one. The method has no line
search, so `linesearch_failures` stays 0.

## The mathematics of a step

Write ``g = \nabla f(x)`` and ``H = \nabla^2 f(x)``. A step minimises, approximately, the quadratic model
``m`` of ``f(x + \eta) - f(x)`` over the ball of radius ``\Delta``,

```math
\min_{\|\eta\| \leq \Delta} m(\eta) , \qquad m(\eta) = g^T \eta + \frac{1}{2} \eta^T H \eta ,
```

and compares the decrease of ``f`` with that of ``m``.

### The inner iteration

The iteration of Steihaug [steihaug1983conjugate](@cite) is the method of conjugate gradients on ``m``, from
``\eta_0 = 0`` with the residual ``r_0 = g`` and the direction ``p_0 = -g``:

```math
\alpha_j = \frac{\|r_j\|^2}{p_j^T H p_j} , \quad
\eta_{j+1} = \eta_j + \alpha_j p_j , \quad
r_{j+1} = r_j + \alpha_j H p_j , \quad
\beta_j = \frac{\|r_{j+1}\|^2}{\|r_j\|^2} , \quad
p_{j+1} = -r_{j+1} + \beta_j p_j .
```

The residual is the gradient of the model, ``r_j = g + H \eta_j = \nabla m(\eta_j)``. The step length
``\alpha_j`` minimises ``m`` along ``p_j``: the derivative of ``m(\eta_j + \alpha p_j)`` is
``r_j^T p_j + \alpha p_j^T H p_j``, and ``r_j^T p_j = -\|r_j\|^2``, because ``r_j`` is orthogonal to
``p_{j-1}``. The coefficient ``\beta_j`` makes ``p_{j+1}^T H p_j`` vanish: with
``H p_j = (r_{j+1} - r_j) / \alpha_j`` and ``r_{j+1}^T r_j = 0``,

```math
\beta_j = \frac{r_{j+1}^T H p_j}{p_j^T H p_j} = \frac{\|r_{j+1}\|^2}{\alpha_j \, p_j^T H p_j}
    = \frac{\|r_{j+1}\|^2}{\|r_j\|^2} .
```

The code keeps the direction with norm 1, ``d_j = p_j / \|p_j\|``, and the curvature
``\kappa_j = d_j^T H d_j``. The step has the length ``\alpha_j \|p_j\|`` along ``d_j``,

```math
\alpha_j \|p_j\| = \|r_j\| \, \frac{\|r_j\|}{\|p_j\|} \, \frac{1}{\kappa_j} ,
```

which holds no product of two quantities of the scale of ``f``. An objective that is multiplied by a small or
a large constant therefore gives the same steps.

The iteration stops inside the ball at

```math
\|r_j\| \leq \|g\| \min\left(\frac{1}{10}, \frac{\|g\|}{\|g_0\|}\right) ,
```

where ``g_0`` is the gradient at the start of the solve, or at the iterate where the parameters last changed.
It also stops after `inner_iterations` products.

[The preconditioned iteration](@ref) replaces these norms by those of ``P`` and ``P^{-1}``.

### The step to the boundary

Where all curvatures so far are positive, the norms of the iterates increase [steihaug1983conjugate](@cite).
Each residual is orthogonal to all earlier directions, and ``\eta_j`` is a sum of these, so
``\eta_j^T r_j = 0`` and

```math
\eta_j^T p_j = \beta_{j-1} \, \eta_j^T p_{j-1}
    = \beta_{j-1} \left(\eta_{j-1}^T p_{j-1} + \alpha_{j-1} \|p_{j-1}\|^2\right) .
```

With ``\eta_0 = 0``, induction gives ``\eta_j^T p_j > 0`` for ``j \geq 1``, and then

```math
\|\eta_{j+1}\|^2 = \|\eta_j\|^2 + 2 \alpha_j \, \eta_j^T p_j + \alpha_j^2 \|p_j\|^2 > \|\eta_j\|^2 .
```

An iteration that leaves the ball does not return to it, so it ends where the segment from ``\eta_j`` to
``\eta_{j+1}`` meets the sphere.

The same happens along ``d_j`` where ``\kappa_j \leq 0``. The model along ``d_j`` has the slope
``r_j^T d_j = -\|r_j\|^2 / \|p_j\| < 0`` at ``\eta_j`` and a curvature that is not positive, so it decreases
up to the sphere.

The point on the sphere is ``\eta_j + b \Delta \, d_j`` with ``b \geq 0``. With ``a = \|\eta_j\| / \Delta`` and
``c = \eta_j^T d_j / \Delta`` the condition ``\|\eta_j + b \Delta \, d_j\| = \Delta`` is
``b^2 + 2 b c + a^2 - 1 = 0``, and its root that is not negative has the two forms

```math
b = -c + \sqrt{c^2 + 1 - a^2} = \frac{1 - a^2}{c + \sqrt{c^2 + 1 - a^2}} .
```

The code takes the second one for ``c > 0``, where the first one subtracts two numbers that can be nearly
equal.

### The preconditioned iteration

Let ``P`` be symmetric positive definite, write ``P = L L^T``, and take the variable ``y = L^T x``. The objective
``\hat{f}(y) = f(L^{-T} y)`` has the gradient ``\hat{g} = L^{-1} g`` and the Hessian
``\hat{H} = L^{-1} H L^{-T}``, which is near ``\mathbb{I}`` where ``P`` is near ``H``. A step ``\eta`` in `x` is
the step ``\hat{\eta} = L^T \eta`` in ``y``. The two steps have the same model value, and

```math
\hat{g}^T \hat{\eta} + \frac{1}{2} \hat{\eta}^T \hat{H} \hat{\eta} = g^T \eta + \frac{1}{2} \eta^T H \eta ,
\qquad
\|\hat{\eta}\|^2 = \eta^T L L^T \eta = \|\eta\|_P^2 .
```

The preconditioned iteration is the iteration above for ``\hat{f}``, written in the variables of `x`. Its ball is
therefore ``\|\eta\|_P \leq \Delta``. The residual is ``\hat{r} = \hat{g} + \hat{H} \hat{\eta} = L^{-1} r`` with
``r = g + H \eta``, and with ``z = P^{-1} r``

```math
\|\hat{r}\|^2 = r^T L^{-T} L^{-1} r = r^T P^{-1} r = r^T z .
```

A direction ``\hat{p} = L^T p`` has the curvature ``\hat{p}^T \hat{H} \hat{p} = p^T H p``. The update
``\hat{p}_{j+1} = -\hat{r}_{j+1} + \beta_j \hat{p}_j``, multiplied by ``L^{-T}``, has the first term
``L^{-T} L^{-1} r_{j+1} = z_{j+1}``. So neither ``L`` nor a product with ``P`` is needed:

```math
p_0 = -z_0 , \quad
\alpha_j = \frac{r_j^T z_j}{p_j^T H p_j} , \quad
\eta_{j+1} = \eta_j + \alpha_j p_j , \quad
r_{j+1} = r_j + \alpha_j H p_j , \quad
\beta_j = \frac{r_{j+1}^T z_{j+1}}{r_j^T z_j} , \quad
p_{j+1} = -z_{j+1} + \beta_j p_j .
```

**The norms.** The step to the boundary needs ``\|\eta_j\|_P``, ``\|p_j\|_P`` and ``\eta_j^T P p_j``. They come
from recurrences [conn2000trust](@cite), and `P` needs no method for a product. The residual is orthogonal to
the earlier directions, ``r_{j+1}^T p_i = \hat{r}_{j+1}^T \hat{p}_i = 0`` for ``i \leq j``, and so also to
``\eta_{j+1}``, which is a sum of them. With ``P z_{j+1} = r_{j+1}``,

```math
\begin{aligned}
\|p_{j+1}\|_P^2 &= z_{j+1}^T r_{j+1} - 2 \beta_j \, r_{j+1}^T p_j + \beta_j^2 \|p_j\|_P^2
    = r_{j+1}^T z_{j+1} + \beta_j^2 \|p_j\|_P^2 , \\
\eta_{j+1}^T P p_{j+1} &= -\eta_{j+1}^T r_{j+1} + \beta_j \, \eta_{j+1}^T P p_j
    = \beta_j \left(\eta_j^T P p_j + \alpha_j \|p_j\|_P^2\right) , \\
\|\eta_{j+1}\|_P^2 &= \|\eta_j\|_P^2 + 2 \alpha_j \, \eta_j^T P p_j + \alpha_j^2 \|p_j\|_P^2 ,
\end{aligned}
```

from ``\|p_0\|_P^2 = r_0^T z_0`` and ``\eta_0 = 0``. All terms on the right are positive or 0 as long as the
curvatures are positive, so none of these sums cancels.

The code keeps the direction ``d_j = p_j / \|p_j\|_P``, and the numbers ``\delta_j = \|p_j\|_P``,
``\gamma_j = \sqrt{r_j^T z_j}``, ``c_j = \eta_j^T P d_j`` and ``\|\eta_j\|_P``. With the length
``t_j = \alpha_j \delta_j`` of the step along ``d_j`` the recurrences are

```math
\delta_{j+1} = \sqrt{\gamma_{j+1}^2 + (\beta_j \delta_j)^2} , \qquad
c_{j+1} = \frac{\beta_j \delta_j}{\delta_{j+1}} (c_j + t_j) , \qquad
\|\eta_{j+1}\|_P = \sqrt{\|\eta_j\|_P^2 + 2 t_j c_j + t_j^2} .
```

The point on the sphere is the one of [The step to the boundary](@ref) with ``a = \|\eta_j\|_P / \Delta`` and
``c = c_j / \Delta``. Without a ``P`` the code computes these norms and the inner product from the vectors.

**The stop.** The iteration stops inside the ball at

```math
\sqrt{r_j^T P^{-1} r_j} \leq \sqrt{g^T P^{-1} g} \, \min\left(\frac{1}{10}, \frac{\nu}{\nu_0}\right) ,
```

where ``\nu`` is the number that the gradient test reads, by default ``\|g\|``, and ``\nu_0`` is its value at the
start of the solve, or at the iterate where the parameters last changed. The predicted decrease
``-\frac{1}{2} (g + r)^T \eta``, the ratio and the rule of the radius are those without ``P``.

**The change of variables in a solve.** With a fixed ``P``, the iterates for ``f`` with the preconditioner are
therefore the iterates for ``\hat{f}`` without one, mapped by ``x = L^{-T} y``, as long as the
factor ``\nu / \nu_0`` changes no inner stop. That number is ``\|g\| / \|g_0\|`` in `x` and
``\|L^{-1} g\| / \|L^{-1} g_0\|`` in ``y``. With the keyword `gradient_norm = g -> norm(L \ g)` it is the same
number in both.

```jldoctest trustregion
julia> A, L = [3.0 1.0 0.0; 1.0 5.0 2.0; 0.0 2.0 9.0], [2.0 0.0 0.0; 1.0 3.0 0.0; -1.0 1.0 1.5];

julia> φ(x) = dot(x, A * x) / 2 + sum(x .^ 4) / 4 - sum(x);

julia> ∇φ(x) = A * x .+ x .^ 3 .- 1;

julia> in_x = OptimizationProblem((x, p) -> φ(x); gradient = (g, x, p) -> (g .= ∇φ(x)));

julia> in_y = OptimizationProblem((y, p) -> φ(L' \ y); gradient = (g, y, p) -> (g .= L \ ∇φ(L' \ y)));

julia> x, _ = solve(in_x, [3.0, -2.0, 2.0], RiemannianTrustRegion(); max_iterations = 3,
           preconditioner = Cholesky(L, 'L', 0), gradient_norm = g -> norm(L \ g));

julia> y, _ = solve(in_y, L' * [3.0, -2.0, 2.0], RiemannianTrustRegion(); max_iterations = 3);

julia> isapprox(x, L' \ y; rtol = 1e-5)
true
```

**Convergence.** For a fixed ``P``, [Global convergence](@ref) and [Local convergence](@ref) hold for ``\hat{f}``,
with the constants of ``\hat{f}`` and one exception in the local bound. By default the stop above reads
``\nu = \|g\| = \|L \hat{g}\| \leq \sqrt{\|P\|} \, \|\hat{g}\|``, so that bound has
``\sqrt{\|P\|} / \|g_0\|`` in place of ``1 / \|\hat{g}_0\|``. With `gradient_norm = g -> norm(L \ g)` it has
``1 / \|\hat{g}_0\|``. The convergence is quadratic in both cases.

Where a refresh changes ``P``, the bounds of a step hold in the norm of the ``P_k`` of that step. The argument
of [Global convergence](@ref) then still holds if ``\|P_k\|`` and ``\|P_k^{-1}\|`` are bounded over all
steps, because ``\|L_k^{-1} g\| \geq \|g\| / \sqrt{\|P_k\|}`` and
``\|\hat{H}_k\| \leq \|H\| \, \|P_k^{-1}\|``. For a trial that starts again without ``P``, the bounds hold
with ``\mathbb{I}`` in place of ``P_k``.

### A singular Hessian

Let ``H`` be positive semidefinite and singular, and split ``g = g_R + g_N`` into its parts in the range and in
the null space of ``H``. All iterates and directions are in the span of ``g, H g, H^2 g, \dots``

- For ``g_N = 0`` this span is in the range of ``H``, where ``H`` is positive definite. The iteration runs as
  for a definite matrix, and its limit is the minimiser of the model in the range of ``H``. This is the
  minimiser of the least norm, so the one closest to ``x``.
- For ``g_N \neq 0`` the model has no lower bound. The products ``H p_j`` have no part in the null space,
  so every residual keeps the part ``g_N`` and ``\|r_j\| \geq \|g_N\|``. Where ``\|g_N\|`` is above the
  tolerance of the residual, and without a smaller cap, the iteration ends on the boundary.

Neither case divides by zero, because a curvature of 0 leads to the boundary.

### The predicted decrease

The last residual ``r = g + H \eta`` gives ``\eta^T H \eta = \eta^T (r - g)``. The decrease of the model
therefore needs no further product:

```math
-m(\eta) = -g^T \eta - \frac{1}{2} \eta^T (r - g) = -\frac{1}{2} (g + r)^T \eta .
```

It is bounded from below. The first direction is ``d = -g / \|g\|``, with
``m(t d) = -\|g\| t + \frac{1}{2} \kappa t^2``. Where ``\kappa > 0`` and ``\|g\| / \kappa \leq \Delta``, the
first iterate has the decrease ``\|g\|^2 / (2 \kappa) \geq \|g\|^2 / (2 \|H\|)``. Otherwise
``\kappa \Delta \leq \|g\|``, and the step to the boundary has the decrease
``\|g\| \Delta - \frac{1}{2} \kappa \Delta^2 \geq \frac{1}{2} \|g\| \Delta``. Every further segment lowers the
model, so the result of the inner iteration satisfies

```math
-m(\eta) \geq \frac{1}{2} \|g\| \min\left(\Delta, \frac{\|g\|}{\|H\|}\right) .
```

### The ratio and the radius

The trial ``x + \eta`` is judged by

```math
\rho = \frac{f(x) - f(x + \eta)}{-m(\eta)} .
```

| condition | radius | trial |
|:--|:--|:--|
| the trial point or the value there is not finite | ``\|\eta\| / 4`` | refused |
| ``\rho \leq 1/10`` | ``\|\eta\| / 4`` | refused |
| ``1/10 < \rho < 1/4`` | ``\|\eta\| / 4`` | accepted |
| ``\rho > 3/4`` and ``\|\eta\| = \Delta`` | ``\min(2 \Delta, \Delta_{\max})`` | accepted |
| otherwise | ``\Delta`` | accepted |

The shorter radius is a quarter of the length of the step and not of ``\Delta``, because a step inside the
ball that is shorter than ``\Delta / 4`` would otherwise be tried again unchanged. After a refused trial the
same step runs its inner iteration again with the shorter radius, and ends after at most 50 refused trials (or
fewer where the radius underflows to 0). It then restores the radius that it began with.

### The ratio at the round-off floor

Near a minimiser the decrease of ``f`` falls below the rounding error of its values, and a difference of two
values says nothing. Where ``|f(x + \eta) - f(x)| \leq 4 \varepsilon |f(x)|``, with the machine epsilon
``\varepsilon`` of the element type, the numerator of ``\rho`` comes from slopes. With
``\varphi(t) = f(x + t \eta)`` the trapezoidal rule is

```math
f(x) - f(x + \eta) = -\int_0^1 \varphi'(t) \, \mathrm{d}t
    = -\frac{\varphi'(0) + \varphi'(1)}{2} + \frac{\varphi'''(\tau)}{12}
```

for some ``\tau \in (0, 1)``, where ``f`` is three times continuously differentiable. The remainder is of the
order ``\|\eta\|^3``, and it vanishes for a quadratic ``f``. The slopes ``\varphi'(0) = g^T \eta`` and
``\varphi'(1) = \nabla f(x + \eta)^T \eta`` have errors relative to the gradient and not to the value of ``f``.
This replaces the decrease of the value by the slopes as the approximate Wolfe conditions of a line search do.
The gradient at the trial is the one of the next iterate where the trial is accepted.

### The error of the difference

Without `hvp`, a product with a direction ``d`` of norm 1 is

```math
\frac{\nabla f(x + h d) - \nabla f(x)}{h} , \qquad h = \sqrt{\varepsilon} \, (1 + \|x\|) .
```

Let the Hessian have the Lipschitz constant ``L`` on the segment, and each gradient an error of norm at most
``\delta``. With ``\nabla f(x + h d) - \nabla f(x) = \int_0^h \nabla^2 f(x + t d) d \, \mathrm{d}t`` the error
of the product is at most

```math
\frac{1}{h} \int_0^h L t \, \mathrm{d}t + \frac{2 \delta}{h} = \frac{L h}{2} + \frac{2 \delta}{h} .
```

The rounding of ``x + h d``, of the order ``\varepsilon \|x\|``, is one source of ``\delta``: it changes the
gradient by the order ``\varepsilon \|x\| \|H\|``, and the product by the order
``\varepsilon \|x\| \|H\| / h \leq \sqrt{\varepsilon} \, \|H\|``. Where the gradient has no larger error, both
terms are of the order ``\sqrt{\varepsilon}``. An ``h`` without the factor ``\|x\|`` would vanish in the
rounding of a large ``x``, and an ``h`` without the 1 would be 0 at ``x = 0``.

The directions of [The preconditioned iteration](@ref) have the norm 1 in ``P`` and another Euclidean norm. The
code divides ``h`` by ``\|d\|`` there, so that the two points of the difference keep the distance
``\sqrt{\varepsilon} \, (1 + \|x\|)`` for every scale of ``P``.

### Global convergence

The following holds in exact arithmetic, for exact products, and with ``\rho`` from the values alone. Let
``f`` be twice continuously differentiable with ``f \geq f_{\min}`` and ``\|\nabla^2 f\| \leq \beta``. The
remainder of the model is at most ``\beta \|\eta\|^2``. For a trial with ``\rho < 1/4`` the bound on the
predicted decrease gives

```math
\frac{3}{8} \|g\| \min\left(\|\eta\|, \frac{\|g\|}{\beta}\right) \leq \frac{3}{4} \left(-m(\eta)\right)
    < \beta \|\eta\|^2 ,
\qquad \text{so} \qquad \|\eta\| > \frac{3 \|g\|}{8 \beta} .
```

A shortened radius is therefore above ``3 \|g\| / (32 \beta)``. As long as ``\|g\| \geq \delta``, all radii are
at least ``\Delta_\delta = \min(\Delta_0, 3 \delta / (32 \beta))`` with the initial radius ``\Delta_0``, the
trials of a step end with an accepted one, if the cap of 50 permits them, and each step lowers ``f`` by more
than ``\delta \Delta_\delta / 20``. The number of steps with ``\|g\| \geq \delta`` is then at most

```math
\frac{20 \left(f(x_0) - f_{\min}\right)}{\delta \, \Delta_\delta} ,
```

which is of the order ``\delta^{-2}`` for a small ``\delta``. Boumal, Absil and Cartis
[boumal2019global](@cite) prove rates of this form for optimization on manifolds.

An objective such as a quartic has no bound ``\beta`` on the whole space. It is enough that the bound holds on
a set that contains every trial point and the segments to them. The iterates stay in
``\{x : f(x) \leq f(x_0)\}``, so this set is the neighbourhood of that sublevel set with the radius
``\Delta_{\max}``, and **`max_radius` must be finite** for it. For a bounded sublevel set and a finite
`max_radius` the neighbourhood is bounded, and the bound ``\beta`` follows from the continuity of
``\nabla^2 f``. The theorems of Absil, Baker and Gallivan [absil2007trust](@cite), among them the
convergence of ``\nabla f(x_k)`` to 0, also assume a finite bound of the radius. The default
`max_radius = Inf` does not meet this condition.

None of this says that the limit is a minimiser.

### Local convergence

Let the iterates converge to a minimiser ``x_*`` with ``\nabla^2 f(x_*)`` positive definite, let
``\nabla^2 f \succeq \mu I`` with ``\mu > 0`` near ``x_*``, and let ``\nabla^2 f`` have the Lipschitz constant
``L`` there. The products are exact, and `inner_iterations` is `nothing`.

Inside the ball the norms of the inner iterates increase to that of ``-H^{-1} g``, so
``\|\eta\| \leq \|g\| / \mu``. The remainder of the model is at most ``\frac{L}{6} \|\eta\|^3``, and the bound
on the predicted decrease then gives

```math
|\rho - 1| \leq \frac{L \|\eta\|^3}{3 \|g\| \min(\|\eta\|, \|g\| / \beta)}
    \leq \frac{L \beta}{3 \mu^3} \|g\| \longrightarrow 0 .
```

From some step on, no radius is shortened and each step on the boundary doubles it or has the length
``\Delta_{\max}``. The steps tend to 0, so the boundary is no longer reached, and each step ends with the
residual test. Then

```math
\|\nabla f(x + \eta)\| \leq \|g + H \eta\| + \frac{L}{2} \|\eta\|^2
    \leq \left(\frac{1}{\|g_0\|} + \frac{L}{2 \mu^2}\right) \|g\|^2 ,
```

which is local quadratic convergence. With the tolerance ``\|g\| / 10`` alone it would be linear. Products by
differences add an error of the order ``\sqrt{\varepsilon} \, \|\eta\|`` to ``H \eta``, and with it a term of
the order ``\sqrt{\varepsilon} \, \|g\|`` on the right.

## The mathematics on a manifold

At a point ``Y`` of a manifold the step minimises the model in the tangent space,

```math
m(\Xi) = \langle \mathrm{grad} f(Y), \Xi \rangle_Y
    + \frac{1}{2} \langle \mathrm{Hess} f(Y)[\Xi], \Xi \rangle_Y ,
\qquad \|\Xi\|_Y \leq \Delta ,
```

and moves to the retraction ``R_Y(\Xi)``. All formulas of [The mathematics of a step](@ref) hold with the
metric ``\langle \cdot, \cdot \rangle_Y`` in place of ``\cdot^T \cdot`` and with ``R_Y(\Xi)`` in place of
``x + \eta``. What is left is the product ``\mathrm{Hess} f(Y)[\Xi]``.

Write ``G`` for the Euclidean gradient at ``Y`` and ``D`` for its derivative along ``\Xi``, which `hvp`
writes. Both are ``N \times n`` matrices, and ``\langle A, B \rangle = \mathrm{tr}(A^T B)``.

### From the Euclidean to the Riemannian Hessian

The Riemannian Hessian is the symmetric bilinear form whose quadratic form is the second derivative of ``f``
along the geodesic ``\gamma`` with ``\gamma(0) = Y`` and ``\gamma'(0) = \Xi``
[absil2008optimization](@cite):

```math
\langle \mathrm{Hess} f(Y)[\Xi], \Xi \rangle_Y = \frac{\mathrm{d}^2}{\mathrm{d}t^2} f(\gamma(t)) \Big|_{t = 0}
    = \langle D, \Xi \rangle + \langle G, \gamma''(0) \rangle .
```

The second term is the one that the caller does not write. It is not small: for a linear ``f`` the product
``D`` is 0, and the whole Hessian comes from it. The accelerations ``\gamma''(0)`` are derived in
[The second derivative of the geodesic](@ref). Each is a quadratic form in ``\Xi``. Its symmetric bilinear
form, with a second tangent matrix ``H``, gives the matrix ``Z`` with

```math
\langle \mathrm{Hess} f(Y)[\Xi], H \rangle_Y = \langle Z, H \rangle \qquad \text{for every tangent matrix } H .
```

The Riemannian gradient is defined by the same equation with ``G`` in place of ``Z``. The map from ``G`` to
``\mathrm{grad} f(Y)`` therefore also maps ``Z`` to ``\mathrm{Hess} f(Y)[\Xi]``, and it removes the normal part
of ``Z``.

**The Stiefel manifold with the canonical metric.** With ``P = \mathbb{I} - \frac{1}{2} Y Y^T`` and
``W_\Xi = P \Xi Y^T - Y \Xi^T P`` the acceleration is ``\gamma''(0) = W_\Xi \Xi``, and its bilinear form is
``\frac{1}{2} (W_\Xi H + W_H \Xi)``. The two halves are

```math
\langle G, W_\Xi H \rangle = \langle W_\Xi^T G, H \rangle , \qquad
\langle G, W_H \Xi \rangle = \langle G, P H Y^T \Xi \rangle - \langle G, Y H^T P \Xi \rangle
    = \langle P (G \Xi^T - \Xi G^T) Y, H \rangle ,
```

and together

```math
Z = D + \frac{1}{2} \left( W_\Xi^T G + P (G \Xi^T - \Xi G^T) Y \right) .
```

The code forms no ``N \times N`` matrix. With the ``n \times n`` matrices ``S = Y^T \Xi = -S^T`` and
``M = Y^T G``,

```math
W_\Xi^T G = Y (\Xi^T G + S M) - \Xi M , \qquad
P (G \Xi^T - \Xi G^T) Y = -G S - \Xi M^T + \frac{1}{2} Y (M S + S M^T) .
```

**The Stiefel manifold with the Euclidean metric, and the Grassmann manifold.** The acceleration is
``-Y \Xi^T \Xi`` with the bilinear form ``-\frac{1}{2} Y (\Xi^T H + H^T \Xi)``. Its product with ``G`` is
``-\langle \mathrm{sym}(Y^T G), \Xi^T H \rangle`` with ``\mathrm{sym}(M) = \frac{1}{2} (M + M^T)``, so

```math
Z = D - \Xi \, \mathrm{sym}(Y^T G) .
```

On the Grassmann manifold ``f`` depends on the span of ``Y`` alone. In exact arithmetic ``Y^T G`` is then
symmetric, and ``\mathrm{sym}`` changes nothing.

**An array leaf** has ``\gamma''(0) = 0`` and ``Z = D``. **A tree** is the product of its leaves. Its metric is
the sum of the metrics of the leaves, its geodesic runs along a geodesic in each leaf, and so the correction
acts leaf by leaf. The coupling between the leaves is in ``D`` alone.

In `Ambient` the computed gradient and the computed products have a normal part of the size of their rounding
error. The inner iteration makes the residual shorter, but not its normal part. Near a stationary point the
unit direction would then be a normal matrix in large part. The code therefore projects each residual onto the
tangent space, and the direction that `hvp` receives is tangent up to rounding.

### Why not a difference of Riemannian gradients

A product can also come from a difference of two Riemannian gradients, one of which is transported back to
``Y``. In the coordinates of [`GeometricOptimizers.Lift`](@ref) this transport is the identity, and the
difference costs the same. It is not symmetric on the Stiefel manifold, and the method does not use it.

To see this, let ``Q = (Y \; \lambda)`` be the orthogonal matrix of the section, ``E`` the first ``n`` columns
of the identity, and ``F(Q) = f(QE)``. A tangent vector has the coordinates

```math
\hat\xi = \begin{pmatrix} A & -B^T \\ B & 0 \end{pmatrix} , \qquad A^T = -A , \qquad \Xi = Q \hat\xi E ,
```

and the coordinate along ``\hat\eta`` of the gradient at ``Q \exp(s \hat\xi)`` is the derivative of ``F``
along ``Q \exp(s \hat\xi) \exp(t \hat\eta)`` at ``t = 0``. The derivative of the transported gradients is
therefore the bilinear form

```math
N(\xi, \eta) = \frac{\partial^2}{\partial s \, \partial t} F\left(Q \exp(s \hat\xi) \exp(t \hat\eta)\right)
    \Big|_{s = t = 0} ,
\qquad
N(\xi, \eta) - N(\eta, \xi) = \left\langle G, Q [\hat\xi, \hat\eta] E \right\rangle .
```

For ``\eta = \xi`` the curve is the geodesic, so the symmetric part of ``N`` is the Hessian. The commutator of
``(A_1, B_1)`` and ``(A_2, B_2)`` has the first ``n`` columns

```math
[\hat\xi, \hat\eta] E =
\begin{pmatrix} A_1 A_2 - A_2 A_1 - B_1^T B_2 + B_2^T B_1 \\ B_1 A_2 - B_2 A_1 \end{pmatrix} .
```

- On the Stiefel manifold ``Q [\hat\xi, \hat\eta] E`` is a tangent matrix that is in general not 0 for
  ``n > 1``. The difference of ``N(\xi, \eta)`` and ``N(\eta, \xi)`` is then the slope of ``f`` along it. It is
  0 at a stationary point, and elsewhere it has the size of the gradient. Conjugate gradients need a symmetric
  product.
- On the Grassmann manifold ``A_1 = A_2 = 0``, and only ``Y (B_2^T B_1 - B_1^T B_2)`` is left. ``f`` is
  constant along it, because it does not change the span. There the difference is symmetric.

The form ``Z`` above is symmetric on both manifolds for every ``G``, where ``D`` is the derivative of a
gradient.

### The product by a difference

Without `hvp` the method takes

```math
D \approx \frac{G(R_Y(h \Xi)) - G(Y)}{h} , \qquad \|\Xi\|_Y = 1 , \qquad
h = \sqrt{\varepsilon} \, (1 + \|Y\|) ,
```

and then the same correction. ``R_Y(h \Xi) = Y + h \Xi + O(h^2)``, so the error in ``h`` is of the order of
that in [The error of the difference](@ref), with a constant that also holds the second derivative of the
retraction. ``\|Y\|`` is the Frobenius norm, over all leaves of a tree. On a manifold point it is
``\sqrt{n}``.

### The order of the retraction

The model is compared with ``f \circ R_Y``. Where ``R_Y`` agrees with the geodesic to second order, as
[`Cayley`](@ref) and [`Geodesic`](@ref) do for the canonical metric, the model is the Taylor polynomial of
degree 2 of ``f \circ R_Y`` at 0.

`Ambient(; metric = EuclideanMetric())` also retracts with the Cayley transform, which differs from the
geodesic of that metric by ``\frac{1}{2} (\mathbb{I} - Y Y^T) \Xi Y^T \Xi`` at second order. This is a tangent
matrix, so the error of the model at second order is a product with the gradient, at most
``c \, \|\mathrm{grad} f(Y)\| \, \|\Xi\|^2`` with a constant ``c``. The model is exact to second order only at a
stationary point. The argument of [Local convergence](@ref) still holds: the error adds a term of the order
``\|\Xi\|`` to ``|\rho - 1|`` and one of the order ``\|\mathrm{grad} f(Y)\| \, \|\Xi\|`` to the next gradient,
so the local rate is unchanged.

### The iterates do not depend on the section

`Lift` completes ``Y`` with a section ``\lambda``, which is not unique. Another one is ``\lambda O`` with an
orthogonal matrix ``O``. It changes the coordinates ``(A, B)`` of a tangent matrix into ``(A, O^T B)``, which
keeps ``\Xi`` and all inner products. Every quantity of the inner iteration is an inner product or a linear
combination of tangent vectors, so the step is the same matrix ``\Xi`` in both frames, and ``R_Y(\Xi)`` is the
same point. The iterates are therefore the same in exact arithmetic for every `rng` of the solve. With the
canonical metric and the Cayley transform, `Ambient` computes the same matrices without a section.

### Convergence on a manifold

[Global convergence](@ref) carries over with a bound ``\beta`` on the Riemannian Hessian and on the second
derivative of ``f \circ R_Y`` in the ball of radius ``\Delta_{\max}`` of every tangent space. Both are needed
with `Ambient(; metric = EuclideanMetric())`, where the two can differ at ``\Xi = 0``. The Stiefel manifold
and the Grassmann manifold are compact, so for a twice continuously differentiable ``f`` a finite
`max_radius` gives such a bound. In a tree with array leaves those leaves also need the condition on the
sublevel set. The theorems of Absil, Baker and Gallivan [absil2007trust](@cite) are stated on a Riemannian
manifold and assume a finite bound of the radius too. The default `max_radius = Inf` does not meet this
condition.

## Reference

```@autodocs
Modules = [GeometricOptimizers]
Pages = ["/optimization/trust_region.jl"]
```
