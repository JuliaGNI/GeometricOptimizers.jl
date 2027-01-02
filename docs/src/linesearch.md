## Linesearches for Optimizers

In `GeometricOptimizers` we typically build the search direction by applying the inverse [Hessian](@extref SimpleSolvers Hessians) to the negative gradient. When starting at ``x_k`` we take:

```math
    p_k = -H_{x_k}^{-1}(\nabla_{x_k}f),
```
where ``[H_{x_k}]_{ij} = \frac{\partial^2{}f}{\partial{}x_i\partial{}x_j}\Big|_{x_k}`` is the [Hessian](@extref SimpleSolvers Hessians). Note that we often use approximations of this Hessian in practice (such as the inverse-Hessian approximation of [`BFGS`](@ref)).

The linesearch objective is then built as
```math
f^\mathrm{ls}(\alpha) = f(x_k + \alpha{}p_k).
```

For manifolds [absil2008optimization](@cite) defining a Hessian, equivalently to defining a [gradient](@extref SimpleSolvers Gradients), requires a Riemannian metric and the associated Levi-Civita connection ``\nabla``:

```math
\mathrm{Hess}(f) := \nabla\nabla{}f = \nabla{}df \in \Gamma(T^*\mathcal{M}\otimes{}T^*\mathcal{M}).
```

For specific vector fields ``\xi, \eta \in \Gamma(T\mathcal{M})`` we can write this as:

```math
\langle \mathrm{Hess}(f)[\xi], \eta  \rangle = \xi(\eta{}f) - (\nabla_\xi\eta)f.
```

## Example

We look at the following example:

```@example quadratic
f(x::Union{T, Vector{T}}) where {T<:Number} = exp.(x) .* (x .^ 3 .- 5x .+ 2x) .+ 2one(T)
f!(y::AbstractVector{T}, x::AbstractVector{T}) where {T} = y .= f.(x)
F!(y::AbstractVector{T}, x::AbstractVector{T}, params) where {T} = f!(y, x)
```

We hence use [`linesearch_problem`](@ref GeometricOptimizers.linesearch_problem) not for a [`SimpleSolvers.NewtonSolver`](@extref), but for an [`Optimizer`](@ref):

```@example quadratic
using GeometricOptimizers # hide
using GeometricOptimizers: NewtonOptimizerCache, initialize!, gradient, linesearch_problem, Cayley, rhs # hide
using SimpleSolvers: direction # hide
using LinearAlgebra: dot # hide
# `f` has an inflection point at `x ≈ .75`; the starting point lies to the right of it, so the
# Hessian is positive definite here and the Newton direction descends. See the warning below.
x₀ = [.9, 1., 1.1]
x = copy(x₀)
obj = OptimizerProblem(sum∘f, x₀)
grad = GradientAutodiff{Float64}(obj.F, length(x₀))
_cache = NewtonOptimizerCache(x₀)
state = NewtonState(x₀)
hess = HessianAutodiff(obj, x₀)
update!(state, grad, x₀)
update!(_cache, state, grad, hess, x₀)
params = (x = state.x, state = state)
# the retraction is how a trial step is taken; on an `AbstractVector` like this one it is
# never consulted, but `linesearch_problem` needs it for the manifold case
ls_obj = linesearch_problem(obj, grad, _cache, Cayley())
# `rhs` is `-∇f`, so this is the descent test `∇f⋅p < 0` that `ensure_descent!` applies inside a # hide
# solve (as `_dot`, which agrees with `dot` on an `AbstractVector`). Built by hand as it is here, # hide
# the direction is not passed through that safeguard. # hide
@assert dot(rhs(_cache), direction(_cache)) > 0 # hide

fˡˢ(alpha) = ls_obj.F(alpha, params)
∂fˡˢ∂α(alpha) = ls_obj.D(alpha, params)
nothing # hide
```

```@setup quadratic
using CairoMakie
fig = Figure()
ax = Axis(fig[1, 1])
alpha = -2.:.01:1.
lines!(ax, alpha, fˡˢ.(alpha); label = L"f^\mathrm{ls}_\mathrm{opt}(\alpha)")
axislegend(ax)
save("f_ls_optimizer.png", fig)
nothing # hide
```

![The line search problem of the Newton optimizer as a function of the step length, for steps between -2 and 1.](f_ls_optimizer.png)

!!! info
    Note the different shape of the line search problem in the case of the optimizer, especially that the line search problem can take negative values in this case!

!!! warning "The starting point is chosen so that the direction descends"
    A line search only ever returns a step ``\alpha \geq 0``, so it can minimise ``f^\mathrm{ls}``
    only along a direction that *descends*. The test is ``\nabla{}f\cdot{}p < 0``, and the Newton
    direction ``p = -H^{-1}\nabla{}f`` passes it wherever ``H`` is positive definite. Started from
    ``x_0 = (0, 0.1, 0.2)`` — where ``f''`` is about ``-6`` in every component — this same
    construction gives ``(f^\mathrm{ls})'(0) = +6.45`` and a *concave* ``f^\mathrm{ls}``, which no
    quadratic fit can minimise;
    [`SimpleSolvers.Quadratic`](@extref) reports `LINESEARCH_NO_DESCENT` on it without taking a
    single trial step. Inside a solve that case never reaches the search:
    [`ensure_descent!`](@ref GeometricOptimizers.ensure_descent!) substitutes the steepest-descent
    direction for the step. Building the direction by hand, as this page does, skips that
    safeguard, so the starting point has to supply the descent itself.

We now again want to find the minimum with quadratic line search and repeat the procedure above:

```@example quadratic
p₀ = fˡˢ(0.)
```

```@example quadratic
p₁ = ∂fˡˢ∂α(0.)
```

```@example quadratic
using SimpleSolvers: bracket_minimum_with_fixed_point, compute_new_iterate! # hide
params = (x = state.x, state = state)
# the second return value: the bracket's *right* end. The first is the left end, which is the
# fixed point the bracketing starts from, i.e. `0.` here — and `p₂` divides by `α₀²`.
α₀ = bracket_minimum_with_fixed_point(ls_obj, params, 0.)[2]
@assert α₀ > 0. # hide
y = fˡˢ(α₀)
p₂ = (y - p₀ - p₁*α₀) / α₀^2
p(α) = p₀ + p₁ * α + p₂ * α^2
α₁ = -p₁ / (2p₂)
```

```@setup quadratic
using CairoMakie
mred = RGBf(214 / 256, 39 / 256, 40 / 256)
mpurple = RGBf(148 / 256, 103 / 256, 189 / 256)
mgreen = RGBf(44 / 256, 160 / 256, 44 / 256)
mblue = RGBf(31 / 256, 119 / 256, 180 / 256)
morange = RGBf(255 / 256, 127 / 256, 14 / 256)

fig = Figure()
ax = Axis(fig[1, 1])
lines!(ax, alpha, fˡˢ.(alpha); label = L"f^\mathrm{ls}_\mathrm{opt}(\alpha)")
lines!(ax, alpha, p.(alpha); label = L"p^{(1)}(\alpha)")
scatter!(ax, α₁, p(α₁); color = mred, label = L"\alpha_1")
# the fitted parabola reaches 81 at the left end of the range, which would flatten f^ls out of
# sight; the two curves are only being compared near their minima anyway
ylims!(ax, (-14., 12.))
axislegend(ax)
save("f_ls_opt1.png", fig)
nothing # hide
```

![](f_ls_opt1.png)

We now again move the original ``x`` in the Newton direction with step length ``\alpha_1``:

```@example quadratic
(sum∘f)(x)
```

```@example quadratic
compute_new_iterate!(x, α₁, direction(_cache))
```

```@example quadratic
(sum∘f)(x)
```
