```@meta
CurrentModule = GeometricOptimizers
```

# Row-Sparse Subspaces on the Grassmann Manifold

A subspace of ``\mathbb{R}^N`` is *row-sparse* if it has a basis whose rows vanish outside a few coordinates. In model reduction such a subspace spans a reduced model that reads only those coordinates of the full state. The constrained autoencoders of [otto2023learning](@cite) make the outer weight of their encoder row-sparse with a penalty that is a function on the Grassmann manifold. This page minimizes that penalty, together with a smooth loss, on the [`GrassmannManifold`](@ref) in two ways, and compares them.

## The penalty

For ``\mathcal{V}\in{}Gr(n, N)`` let ``U\in{}St(n, N)`` be a matrix whose columns are an orthonormal basis of ``\mathcal{V}``, and let ``u_i^T`` be the ``i``-th row of ``U``. The penalty of [otto2023learning](@cite) is

```math
R(\mathcal{V}) = \sum_{i=1}^N \lVert u_i \rVert_2 - n.
```

It does not depend on the basis: a second orthonormal basis of ``\mathcal{V}`` is ``UQ`` with ``Q\in{}O(n)``, and ``\lVert Q^Tu_i\rVert_2 = \lVert u_i\rVert_2``. So ``R`` is a function on ``Gr(n, N)``. In [otto2023learning](@cite) the authors show that its minimum ``0`` is attained exactly when ``U`` has ``n`` nonzero rows, and that there is a ``\Gamma\geq0`` such that for ``\gamma > \Gamma`` every minimizer of a loss ``J_0 + \gamma{}R``, with ``J_0`` the rest of the loss, has ``R = 0``. Beyond ``\Gamma`` a larger ``\gamma`` changes the minimizers no further. An ``\ell^1`` penalty on a weight matrix instead keeps decreasing as the matrix shrinks; in an autoencoder whose decoder weight ``\Phi`` and encoder weight ``\Psi`` satisfy ``\Psi^T\Phi = \mathbb{I}``, the decoder weight then grows. Because ``R`` depends on the subspace only, a rescaling of the weight does not change it.

``R`` is not differentiable where a row of ``U`` vanishes, and these are exactly the points it is meant to reach. Near such a point it grows like ``\lVert u_i\rVert_2``, as ``|x|`` grows near ``0``. A gradient method oscillates around a zero row instead of reaching it. The two methods below differ in how they deal with this.

## A planted sparse subspace

The data are ``m = 500`` samples in ``\mathbb{R}^{20}`` that lie close to a plane supported on the first five coordinates:

```@example sparse
using GeometricOptimizers
using LinearAlgebra
import Random

Random.seed!(1)
N, n, s, m = 20, 2, 5, 500

U_planted = zeros(N, n)
U_planted[1:s, :] = Matrix(qr(randn(s, n)).Q)[:, 1:n]
X = U_planted * (randn(n, m) .* [3.0, 2.0]) + 0.3 * randn(N, m)
C = X * X' / m
nothing # hide
```

The smooth part of the loss is the reconstruction error of principal component analysis, up to a constant:

```math
f(U) = -\mathrm{Tr}(U^TCU) = \frac{1}{m}\left(\lVert X - UU^TX\rVert_F^2 - \lVert X\rVert_F^2\right), \qquad C = \frac{1}{m}XX^T,
```

and the loss is ``F_\gamma(U) = f(U) + \gamma{}R(\mathrm{span}(U))``. Both terms depend on ``\mathrm{span}(U)`` only.

```@example sparse
f(U) = -tr(U' * C * U)
∇f(U) = -2 * C * U
rownorms(U) = [norm(U[i, :]) for i in axes(U, 1)]
R(U) = sum(rownorms(U)) - size(U, 2)
F(U, γ) = f(U) + γ * R(U)
support(U) = findall(>(0), rownorms(U))
distance(U) = norm(U * U' - U_planted * U_planted')   # between the orthogonal projections
nothing # hide
```

`distance` is the Frobenius distance of the orthogonal projections onto the two subspaces; it is ``0`` for the planted subspace and at most ``\sqrt{2n} = 2``, for a subspace orthogonal to it. The minimizer of ``f`` alone is the span of the two leading eigenvectors of ``C``. It is close to the planted subspace, but none of its rows vanishes:

```@example sparse
U_pca = eigen(Symmetric(C)).vectors[:, end:-1:(end - n + 1)]
(distance(U_pca), minimum(rownorms(U_pca)))
```

Both methods start from `U_pca`: the loss is first minimized without the penalty, and the penalty is switched on afterwards, as [otto2023learning](@cite) recommend.

## Method A: a Riemannian gradient method, then a threshold

The first method treats ``R`` as if it were smooth. Away from the zero rows its Euclidean gradient is the matrix whose ``i``-th row is ``u_i^T/\lVert u_i\rVert_2``; at a zero row we take the zero row, which is a subgradient. [`Adam`](@ref) steps on the Grassmann manifold with the Riemannian gradient computed from this matrix, as it would with any other loss. Afterwards every row whose norm is below a threshold ``\tau`` is set to zero, and the result is orthonormalized again, by a CholeskyQR2 that keeps the zero rows (see method B below):

```@example sparse
function ∂R(U)
    G = zero(U)
    for i in axes(U, 1)
        ρ = norm(U[i, :])
        ρ > 0 && (G[i, :] = U[i, :] / ρ)
    end
    G
end

# an orthonormal basis YR⁻¹ of span(Y), by CholeskyQR2
function orthonormal_basis(Y)
    Q = Y / cholesky(Symmetric(Y' * Y)).U
    Q / cholesky(Symmetric(Q' * Q)).U
end

function adam_then_threshold(U₀, γ; steps = 3000, η = 1e-2, τ = 1e-2)
    Y = GrassmannManifold(copy(U₀))
    opt = TrainingOptimizer(Y; algorithm = Adam(), linesearch = η)
    for _ in 1:steps
        optimization_step!(Y, opt, ∇f(Y.A) + γ * ∂R(Y.A))
    end
    U_trained = Matrix(Y.A)
    U = copy(U_trained)
    U[rownorms(U) .< τ, :] .= 0
    U_trained, orthonormal_basis(U)
end

U_trained, U_a = adam_then_threshold(U_pca, 0.3)
(support(U_a), maximum(rownorms(U_trained)[6:N]), distance(U_a))
```

The rows that should vanish do not: after ``3000`` steps they oscillate with norms of a few times ``10^{-3}``, of the order of the step size ``\eta = 10^{-2}``. The threshold makes them zero. It has to lie between the amplitude of this oscillation and the smallest row that should stay, and the support it returns depends on it:

```@example sparse
[τ => support(adam_then_threshold(U_pca, 0.3; τ = τ)[2]) for τ in (1e-3, 1e-2, 1e-1)]
```

With ``\tau = 10^{-3}`` some of the oscillating rows survive. ``\tau = 10^{-2}`` and ``\tau = 10^{-1}`` return the planted support here; a ``\tau`` above the smallest row of the planted support would remove that row as well.

## Method B: a proximal gradient method on the Grassmann manifold

The second method is the manifold proximal gradient method (ManPG) of [chen2020proximal](@cite), which the authors state for the Stiefel manifold, adapted here to the Grassmann manifold. At an iterate ``U`` with Euclidean gradient ``G = \nabla{}f(U)`` and a step size ``t>0``, the direction ``V`` solves the proximal gradient step restricted to the horizontal space,

```math
\min_{V\in\mathbb{R}^{N\times{}n}} \; \mathrm{Tr}(G^TV) + \frac{1}{2t}\lVert V\rVert_F^2 + \gamma\sum_{i=1}^N\lVert u_i + v_i\rVert_2 \quad\text{subject to}\quad U^TV = \mathbb{O},
```

where ``v_i^T`` is the ``i``-th row of ``V``. The constraint ``U^TV = \mathbb{O}`` says that ``V`` is in the horizontal space at ``U``, the space in which [`rgrad(::GrassmannManifold, ::AbstractMatrix)`](@ref) represents the tangent vectors of the Grassmann manifold. On the Stiefel manifold the constraint is the tangent space ``U^TV + V^TU = \mathbb{O}``, whose multiplier is a symmetric matrix; here it is a general ``n\times{}n`` matrix. The problem is strongly convex on a linear subspace, so it has a unique solution. With a multiplier ``\Lambda\in\mathbb{R}^{n\times{}n}`` for the constraint, its optimality conditions are

```math
V(\Lambda) = \mathrm{prox}_{t\gamma}\big(U - t(G + U\Lambda)\big) - U, \qquad E(\Lambda) := U^TV(\Lambda) = \mathbb{O},
```

where ``\mathrm{prox}_{\lambda}`` shrinks each row ``y_i^T`` of its argument to ``\max(0, 1 - \lambda/\lVert y_i\rVert_2)\,y_i^T``. A row whose norm is at most ``t\gamma`` becomes exactly zero. ``E`` is ``n^2`` equations in the ``n^2`` unknowns of ``\Lambda``, and it is piecewise smooth, so we solve it with a semismooth Newton method. The derivative of a shrunk row in the direction ``\delta{}y_i`` is ``(1 - \lambda/\lVert y_i\rVert_2)\,\delta{}y_i + \lambda\,y_i(y_i^T\delta{}y_i)/\lVert y_i\rVert_2^3`` if ``\lVert y_i\rVert_2>\lambda``, and zero otherwise. A row that the prox sets to zero contributes nothing, so the Jacobian ``J`` can be singular, for example when fewer than ``n`` rows survive. ``-J`` is positive semidefinite, and [chen2020proximal](@cite) solve the subproblem with an adaptive regularized semismooth Newton method, which adds a multiple of the identity to the Jacobian. Here each Newton step solves ``(J - \mu\mathbb{I})\,\delta = -E`` with ``\mu = \lVert E\rVert_F``, a choice of this page, and is followed by a backtracking line search on ``\lVert E\rVert_F``. As in [chen2020proximal](@cite), each solve starts from the multiplier of the previous one.

```@example sparse
function prox(Y, λ)
    P = copy(Y)
    for i in axes(Y, 1)
        ρ = norm(Y[i, :])
        P[i, :] .*= ρ > λ ? 1 - λ / ρ : 0
    end
    P
end

# V(Λ), E(Λ) and the Jacobian of Λ ↦ vec(E(Λ))
function residual(U, G, t, λ, Λ)
    n = size(U, 2)
    Y = U - t * (G + U * Λ)
    V = prox(Y, λ) - U
    J = zeros(n^2, n^2)
    for k in 1:(n^2)
        dΛ = zeros(n, n)
        dΛ[k] = 1
        dY = -t * U * dΛ
        dP = zero(dY)
        for i in axes(Y, 1)
            ρ = norm(Y[i, :])
            ρ > λ || continue
            y = Y[i, :]
            dP[i, :] = (1 - λ / ρ) * dY[i, :] + λ * y * (y' * dY[i, :]) / ρ^3
        end
        J[:, k] = vec(U' * dP)
    end
    V, U' * V, J
end

function manpg_direction(U, G, t, γ, Λ; tol = 1e-12, maxiter = 100)
    n = size(U, 2)
    for _ in 1:maxiter
        V, E, J = residual(U, G, t, t * γ, Λ)
        norm(E) < tol && return V, Λ
        δ = reshape(-((J - norm(E) * I) \ vec(E)), n, n)
        β = 1.0
        while norm(residual(U, G, t, t * γ, Λ + β * δ)[2]) > (1 - 1e-4 * β) * norm(E)
            β /= 2
            β < 1e-10 && error("the line search of the semismooth Newton method failed")
        end
        Λ = Λ + β * δ
    end
    error("the semismooth Newton method did not converge in $maxiter iterations")
end
nothing # hide
```

The new iterate is ``\mathrm{span}(U + \alpha{}V)``, with the orthonormal basis `orthonormal_basis` computes. As in the line search of [chen2020proximal](@cite), ``\alpha`` is halved from ``1`` until ``F_\gamma`` decreases by at least ``\alpha\lVert V\rVert_F^2/(2t)``. ``V = \mathbb{O}`` exactly at a stationary point of ``F_\gamma``, and the method stops when ``\lVert V/t\rVert_F^2\leq10^{-8}Nn``, the criterion of the experiments in [chen2020proximal](@cite). The step size ``t = 1/(2\lVert C\rVert_2)`` is the inverse of the Lipschitz constant ``2\lVert C\rVert_2`` of ``\nabla{}f``:

```@example sparse
function manpg(U₀, γ; t = 1 / (2 * opnorm(C)), maxiter = 1000)
    U = copy(U₀)
    N, n = size(U)
    Λ = zeros(n, n)
    for k in 1:maxiter
        V, Λ = manpg_direction(U, ∇f(U), t, γ, Λ)
        norm(V / t)^2 ≤ 1e-8 * N * n && return U, k
        α = 1.0
        while F(orthonormal_basis(U + α * V), γ) > F(U, γ) - α * norm(V)^2 / (2t)
            α /= 2
            α < 1e-12 && error("the line search of ManPG failed at ‖V‖/t = $(norm(V) / t)")
        end
        U = orthonormal_basis(U + α * V)
    end
    error("ManPG did not converge in $maxiter iterations")
end

U_b, iterations = manpg(U_pca, 0.3)
(support(U_b), iterations, distance(U_b))
```

The rows outside the support are exactly zero, without a threshold. Two properties give this. First, ``U + V = \mathrm{prox}_{t\gamma}(\cdots)`` has exact zero rows, and so has ``U + \alpha{}V`` wherever both ``U`` and ``V`` have them. Second, `orthonormal_basis` keeps them: it returns ``YR^{-1}`` for an upper triangular ``R``, computed by two triangular solves from the right (CholeskyQR2, as in the package's internal `_cholesky_qr2`), so each row of the result is computed from the same row of ``Y`` alone, and a zero row stays exactly zero. A Householder QR, `qr(Y)`, returns the same basis up to signs in exact arithmetic, but not in floating point: a zero row among the first ``n`` rows of ``Y`` can come back at the level of round-off, about ``10^{-17}``, and is then no longer zero. The polar retraction ``(U + V)(\mathbb{I} + V^TV)^{-1/2}``, which [chen2020proximal](@cite) list besides the QR retraction, also multiplies ``U + V`` from the right and keeps the zero rows for the same reason. The map ``(U, V)\mapsto\mathrm{span}(U + V)`` is a retraction on ``Gr(n, N)``, but not one of the retractions of `GeometricOptimizers`. The [`Geodesic`](@ref) and the [`Cayley`](@ref) retraction agree with it to first order in ``V``, as any two retractions do, and do not keep zero rows. A step of [`GradientMethod`](@ref) with step size ``1`` and the Euclidean gradient ``-V`` retracts ``V`` itself, since ``V`` is horizontal; after the first ManPG direction from `U_pca`, the rows that ``U + V`` sets to zero are not zero after such a step:

```@example sparse
t = 1 / (2 * opnorm(C))
V, _ = manpg_direction(U_pca, ∇f(U_pca), t, 0.3, zeros(n, n))
zero_rows = findall(iszero, rownorms(U_pca + V))
map((Geodesic(), Cayley())) do retraction
    Y = GrassmannManifold(copy(U_pca))
    opt = TrainingOptimizer(Y; algorithm = GradientMethod(), linesearch = 1.0, retraction = retraction)
    optimization_step!(Y, opt, -V)
    nameof(typeof(retraction)) => maximum(rownorms(Matrix(Y.A))[zero_rows])
end
```

## Both methods across ``\gamma``

```@example sparse
γs = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
results = map(γs) do γ
    U_a = adam_then_threshold(U_pca, γ)[2]
    U_b = manpg(U_pca, γ)[1]
    (γ = γ, support_a = length(support(U_a)), support_b = length(support(U_b)),
     F_a = round(F(U_a, γ); digits = 4), F_b = round(F(U_b, γ); digits = 4),
     distance_b = round(distance(U_b); digits = 3))
end
foreach(println, results)
```

For ``\gamma = 0.3`` and ``\gamma = 1`` both methods return the planted support, the first five rows. For ``\gamma\geq10`` both return ``n = 2`` rows, the minimum of ``R``, and the loss does not change between ``\gamma = 10`` and ``\gamma = 30``. This is the behavior that [otto2023learning](@cite) prove for ``\gamma`` above the threshold ``\Gamma``. The two rows span a coordinate plane, far from the planted plane: ``\gamma`` is then large enough that the penalty outweighs the variance lost by dropping three of the five coordinates.

For ``\gamma\leq0.1`` the methods differ. The minimizer that ManPG finds keeps most of the rows, because the penalty is too weak to remove them, and its loss is lower than that of method A. Method A still returns a sparse support, because its threshold removes every row below ``\tau = 10^{-2}``, whatever ``\gamma``. For small ``\gamma`` its sparsity therefore comes from ``\tau`` and not from the loss.

```@setup sparse
using CairoMakie

julia_blue = RGBf(0x40 / 255, 0x63 / 255, 0xD8 / 255)
julia_green = RGBf(0x38 / 255, 0x98 / 255, 0x26 / 255)
julia_purple = RGBf(0x95 / 255, 0x58 / 255, 0xB2 / 255)
julia_red = RGBf(0xCB / 255, 0x3C / 255, 0x33 / 255)

function plot_rownorms(; theme = :light)
    text_color = theme == :dark ? :white : :black
    fig = Figure(; backgroundcolor = :transparent)
    ax = Axis(fig[1, 1]; backgroundcolor = :transparent, yscale = log10,
        xlabel = "row i", ylabel = "row norm",
        xlabelcolor = text_color, ylabelcolor = text_color,
        xticklabelcolor = text_color, yticklabelcolor = text_color,
        bottomspinecolor = text_color, leftspinecolor = text_color,
        topspinecolor = text_color, rightspinecolor = text_color)
    hlines!(ax, [1e-2]; color = julia_red, linestyle = :dash, label = "threshold τ")
    scatter!(ax, 1:N, rownorms(U_pca); color = julia_blue, label = "PCA")
    scatter!(ax, 1:N, rownorms(U_trained); color = julia_purple, marker = :utriangle,
        label = "Adam, before the threshold")
    scatter!(ax, support(U_b), rownorms(U_b)[support(U_b)]; color = julia_green,
        marker = :diamond, label = "ManPG")
    axislegend(ax; position = :rt, backgroundcolor = :transparent, labelcolor = text_color)
    fig
end

CairoMakie.save("sparse_grassmann_rownorms_light.png", plot_rownorms(; theme = :light); px_per_unit = 1.5)
CairoMakie.save("sparse_grassmann_rownorms_dark.png", plot_rownorms(; theme = :dark); px_per_unit = 1.5)
```

![The row norms at γ = 0.3 of the PCA basis, of the iterate of Adam before the threshold, and of the minimizer that ManPG finds. ManPG's rows 6 to 20 are exactly zero and have no point on the logarithmic axis.](sparse_grassmann_rownorms_light.png)
![The row norms at γ = 0.3 of the PCA basis, of the iterate of Adam before the threshold, and of the minimizer that ManPG finds. ManPG's rows 6 to 20 are exactly zero and have no point on the logarithmic axis.](sparse_grassmann_rownorms_dark.png)

## Comparison

|                          | Method A: Adam, then a threshold                  | Method B: ManPG                                          |
|:-------------------------|:--------------------------------------------------|:---------------------------------------------------------|
| what it minimizes        | ``F_\gamma``, with a subgradient where ``R`` is not differentiable | ``F_\gamma``, with the nonsmooth part in a proximal step |
| zero rows                | set by the threshold ``\tau`` after training      | exact, from the proximal step                            |
| parameters               | ``\eta``, the number of steps, ``\tau``           | ``t`` and the stopping tolerance                         |
| what it needs from `GeometricOptimizers` | the existing optimizers and retractions | the retraction ``\mathrm{span}(U + V)``, with a basis that keeps zero rows, which `GeometricOptimizers` does not have |
| what it needs per step   | a gradient                                        | a gradient, the values of ``F_\gamma`` for the line search, and a semismooth Newton solve in ``n^2`` unknowns |
| stochastic gradients     | yes                                               | no, the line search needs exact values of ``F_\gamma``   |

```@raw latex
\begin{comment}
```

## References

```@bibliography
Pages = []
Canonical = false

otto2023learning
chen2020proximal
```

```@raw latex
\end{comment}
```
