```@meta
CurrentModule = GeometricOptimizers
```

# The Trust Region

[`RiemannianTrustRegion`](@ref) solves an [`OptimizationProblem`](@ref) on a plain `AbstractArray`, on the
host or on a device. It reads the Hessian through products ``\nabla^2 f(x) v`` alone and assembles no
matrix. The first half of this page says how to use it. [The mathematics of a step](@ref) derives each
formula that it evaluates, and states the conditions of convergence.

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

### The options

| keyword | default | meaning |
|:--|:--|:--|
| `radius` | `1` | the radius ``\Delta`` at the start of a solve, positive and finite |
| `max_radius` | `Inf` | the upper bound of ``\Delta``, at least `radius` |
| `inner_iterations` | `nothing` | the largest number of products of one inner iteration, at least 1; with `nothing`, the number of entries of `x`, which bounds any other value too |

The radius is a length in the space of `x`. A solve adapts it, but a default of 1 suits unknowns of the
scale 1. Where the unknowns have the scale ``10^6``, the radius doubles about twenty times before the steps
have that length, and where they have the scale ``10^{-6}`` the first trials can be refused. Set `radius` to
the distance that the first step may go. A problem whose unknowns have different scales needs a change of
variables, because the ball has the same radius in every direction. With `g_abstol = 0`, the default, a
positive factor on the objective changes neither the steps nor the tests, up to rounding, unless values
overflow or underflow.

### The cost of a step

A solve of ``k`` steps without a refused trial evaluates ``k + 1`` values and ``k + 1`` gradients. Each
refused trial adds one value, and one gradient where [the slopes](@ref "The ratio at the round-off floor")
decide or where `value_and_gradient` gives the value. A trial point that overflows is refused and adds
neither. To these come the products, which [`GeometricOptimizers.OptimizationStatus`](@ref) counts in
`hvp_calls`: one inner iteration takes at most `length(x)` of them, and a trial after a refused one takes its
own. A product by a difference also counts in `g_calls`, and in `f_calls` where `value_and_gradient` is the
only gradient.

All products of one step have the same `x`. An `hvp` can therefore keep what depends on `x` alone, such as a
factorisation. The last gradient that the solve evaluated can be one at a refused trial, so a cache that the
gradient fills compares the values of `x` before it is used again.

### Limits

- The start is a plain `AbstractArray`. A [`StiefelManifold`](@ref), a [`GrassmannManifold`](@ref) and a
  [`NeuralNetworkParameters.NetworkParameters`](@extref) tree raise an `ArgumentError`. An
  [`Optimizer`](@ref) and the training loop of an `OptimizationProblem`, as [The Training Step](@ref)
  describes it, refuse the method.
- The product must be symmetric, ``u^T \nabla^2 f(x) v = v^T \nabla^2 f(x) u``. The method does not test it.
  [`GeometricOptimizers.check_hvp`](@ref)`(prob, x, p; hvp = prob.hvp)` tests the product of the problem and
  its symmetry at `x` before a solve, as [Checking Derivatives and Retractions](@ref) describes.
- The inner iteration has no preconditioner.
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

## Reference

```@autodocs
Modules = [GeometricOptimizers]
Pages = ["/optimization/trust_region.jl"]
```
