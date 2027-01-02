```@meta
CurrentModule = GeometricOptimizers
```

# Row-Sparse Subspaces on the Grassmann Manifold

A subspace of ``\mathbb{R}^N`` is *row-sparse* if it has a basis whose rows vanish outside a few coordinates. In model reduction such a subspace spans a reduced model that reads only those coordinates of the full state. The constrained autoencoders of [otto2023learning](@cite) make the weight of the input layer of their encoder, the layer that reads the state, row-sparse with a penalty that is a function on the Grassmann manifold. This page minimizes that penalty, together with a smooth loss, on the [`GrassmannManifold`](@ref), once with [`Adam`](@ref) and a threshold and once with [`ProximalGradient`](@ref).

## The penalty

For ``\mathcal{V}\in{}Gr(n, N)`` let ``U\in{}St(n, N)`` be a matrix whose columns are an orthonormal basis of ``\mathcal{V}``, and let ``u_i^T`` be the ``i``-th row of ``U``. The penalty of [otto2023learning](@cite) is

```math
R(\mathcal{V}) = \sum_{i=1}^N \lVert u_i \rVert_2 - n.
```

It does not depend on the basis: a second orthonormal basis of ``\mathcal{V}`` is ``UQ`` with ``Q\in{}O(n)``, and ``\lVert Q^Tu_i\rVert_2 = \lVert u_i\rVert_2``. So ``R`` is a function on ``Gr(n, N)``. In [otto2023learning](@cite) the authors show that its minimum ``0`` is attained exactly when ``U`` has ``n`` nonzero rows. They also show that for a loss ``J_0 + \gamma{}R``, where ``J_0`` is non-negative and continuously differentiable and has a compact sublevel set that contains a point with ``R = 0``, there is a ``\Gamma\geq0`` such that for ``\gamma > \Gamma`` every minimizer has ``R = 0``; beyond ``\Gamma`` a larger ``\gamma`` changes the minimizers no further. An ``\ell^1`` penalty on the weight matrix would instead shrink the matrix towards zero, and in their autoencoders, whose decoder weight ``\Phi`` and encoder weight ``\Psi`` satisfy ``\Psi^T\Phi = \mathbb{I}``, push the decoder weight towards infinity [otto2023learning](@cite). Because ``R`` depends on the subspace only, a rescaling of the weight does not change it.

``R`` is not differentiable where a row of ``U`` vanishes, and these are exactly the points it is meant to reach: the term ``\lVert u_i\rVert_2`` of such a row behaves like ``|x|`` near ``0``, and near its minimizers ``R`` increases sharply, "in much the same way as ``x\mapsto|x|``" [otto2023learning](@cite).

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

and the loss is ``F_\gamma(U) = f(U) + \gamma{}R(\mathrm{span}(U))``. Both terms depend on ``\mathrm{span}(U)`` only. ``f + \mathrm{Tr}(C) = \mathrm{Tr}\big(C(\mathbb{I} - UU^T)\big)`` is non-negative and has the same minimizers as ``f``, and ``Gr(n, N)`` is compact and contains the subspaces spanned by ``n`` coordinate vectors, on which ``R = 0``. So the result of [otto2023learning](@cite) applies: for a large enough ``\gamma``, every minimizer of ``F_\gamma`` has exactly ``n`` nonzero rows.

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

The optimization starts from `U_pca`: the loss is first minimized without the penalty, and the penalty is switched on afterwards, as [otto2023learning](@cite) recommend.

## Adam on a subgradient, then a threshold

Away from the zero rows the Euclidean gradient of ``R`` is the matrix whose ``i``-th row is ``u_i^T/\lVert u_i\rVert_2``; at a zero row we take the zero row, which is a subgradient. [`Adam`](@ref) steps on the Grassmann manifold with the Riemannian gradient computed from this matrix, as it would with any other loss. Afterwards every row whose norm is below a threshold ``\tau`` is set to zero, and the result is orthonormalized again:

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

function train(U₀, γ; steps = 3000, η = 1e-2)
    Y = GrassmannManifold(copy(U₀))
    opt = TrainingOptimizer(Y; algorithm = Adam(), linesearch = η)
    for _ in 1:steps
        optimization_step!(Y, opt, ∇f(Y.A) + γ * ∂R(Y.A))
    end
    Matrix(Y.A)
end

function threshold(U_trained, τ)
    U = copy(U_trained)
    U[rownorms(U) .< τ, :] .= 0
    # CholeskyQR2 needs a well-conditioned basis; a τ that removes too much leaves none
    κ = cond(U)
    κ < 1e6 || error("after the threshold τ = $τ the remaining rows do not span an " *
                     "$(size(U, 2))-dimensional subspace well (condition number $κ)")
    orthonormal_basis(U)
end

U_trained = train(U_pca, 0.3)
U_a = threshold(U_trained, 1e-2)
(support(U_a), maximum(rownorms(U_trained)[6:N]), distance(U_a))
```

```@setup sparse
@assert support(U_a) == 1:5
```

The orthonormalization is ``YR^{-1}`` for an upper triangular ``R``, computed by two triangular solves from the right (CholeskyQR2, as the package's internal `_cholesky_qr2` does), so each row of the result is computed from the same row of ``Y`` alone, and a zero row stays exactly zero. A Householder QR, `qr(Y)`, returns the same basis up to signs in exact arithmetic, but not in floating point: a zero row among the first ``n`` rows of ``Y`` can come back at the level of round-off, about ``10^{-17}``, and is then no longer zero.

The rows that should vanish do not: after ``3000`` steps their norms are at most about ``3\cdot10^{-3}``, and they keep oscillating at the scale of the step size ``\eta = 10^{-2}``. The threshold makes them zero. It has to lie between the amplitude of this oscillation and the smallest row that should stay. The amplitude is not far below ``\tau = 10^{-2}``, so which rows survive can depend on the step at which the training stops. On the same trained iterate, the support that the threshold returns depends on ``\tau``:

```@example sparse
[τ => support(threshold(U_trained, τ)) for τ in (1e-3, 1e-2, 1e-1)]
```

```@setup sparse
@assert length(support(threshold(U_trained, 1e-3))) > 5
@assert support(threshold(U_trained, 1e-1)) == 1:5
```

With ``\tau = 10^{-3}`` some of the oscillating rows survive. ``\tau = 10^{-2}`` and ``\tau = 10^{-1}`` return the planted support here; a ``\tau`` above the smallest row of the planted support would remove that row as well.

```@setup sparse
using CairoMakie

julia_blue = RGBf(0x40 / 255, 0x63 / 255, 0xD8 / 255)
julia_purple = RGBf(0x95 / 255, 0x58 / 255, 0xB2 / 255)
julia_red = RGBf(0xCB / 255, 0x3C / 255, 0x33 / 255)

function plot_rownorms(; theme = :light)
    text_color = theme == :dark ? :white : :black
    fig = Figure(; backgroundcolor = :transparent)
    ax = Axis(fig[1, 1]; backgroundcolor = :transparent, yscale = log10,
        xlabel = "row i", ylabel = "row norm",
        xlabelcolor = text_color, ylabelcolor = text_color,
        xticklabelcolor = text_color, yticklabelcolor = text_color,
        xtickcolor = text_color, ytickcolor = text_color,
        bottomspinecolor = text_color, leftspinecolor = text_color,
        topspinecolor = text_color, rightspinecolor = text_color)
    hlines!(ax, [1e-2]; color = julia_red, linestyle = :dash, label = "threshold τ")
    scatter!(ax, 1:N, rownorms(U_pca); color = julia_blue, label = "PCA")
    scatter!(ax, 1:N, rownorms(U_trained); color = julia_purple, marker = :utriangle,
        label = "Adam, before the threshold")
    axislegend(ax; position = :rt, backgroundcolor = :transparent, labelcolor = text_color,
        framecolor = text_color)
    fig
end

CairoMakie.save("sparse_grassmann_rownorms_light.png", plot_rownorms(; theme = :light); px_per_unit = 1.5)
CairoMakie.save("sparse_grassmann_rownorms_dark.png", plot_rownorms(; theme = :dark); px_per_unit = 1.5)
```

![The row norms at γ = 0.3 of the PCA basis and of the iterate of Adam before the threshold.](sparse_grassmann_rownorms_light.png)
![The row norms at γ = 0.3 of the PCA basis and of the iterate of Adam before the threshold.](sparse_grassmann_rownorms_dark.png)

## Across ``\gamma``

```@example sparse
γs = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
results = map(γs) do γ
    U = threshold(train(U_pca, γ), 1e-2)
    (γ = γ, rows = length(support(U)), F = round(F(U, γ); digits = 4),
     distance = round(distance(U); digits = 3))
end
foreach(println, results)
```

```@setup sparse
@assert [r.rows for r in results if r.γ in (0.3, 1.0)] == [5, 5]
@assert all(r.rows == n for r in results if r.γ ≥ 10)
@assert results[end - 1].F == results[end].F
@assert all(r.distance > 1 for r in results if r.γ ≥ 10)
```

For ``\gamma = 0.3`` and ``\gamma = 1`` the threshold returns the planted support, the first five rows. For ``\gamma\geq10`` it returns ``n = 2`` rows, the minimum of ``R``, and the loss is the same at ``\gamma = 10`` and ``\gamma = 30``, because both runs end on the same two rows, where ``R = 0``. This is consistent with the result of [otto2023learning](@cite) for ``\gamma`` above ``\Gamma``, but does not show it: the result is about the minimizers of ``F_\gamma``, and these are thresholded iterates of `Adam`. The two rows span a coordinate plane, far from the planted plane: ``\gamma`` is then large enough that the penalty outweighs the variance lost by dropping three of the five coordinates. For small ``\gamma`` the support can come from ``\tau`` rather than from the loss: the threshold removes every row below ``\tau``, whatever ``\gamma``.

!!! tip "Remark"
    No point that `Adam` reaches here has an exact zero row, so the threshold is part of the method, and it is a third parameter besides ``\eta`` and the number of steps.

## A proximal step, without a threshold

[`ProximalGradient`](@ref) treats the nonsmooth term in a proximal step, which sets rows exactly to zero. It follows the manifold proximal gradient method of [chen2020proximal](@cite) for the Stiefel manifold, and [The Proximal Gradient Method](@ref) derives its form on the Grassmann manifold. The problem holds the smooth part ``f`` and its gradient, and the method holds ``\gamma\sum_i\lVert u_i\rVert_2``, which is ``\gamma{}R`` up to the constant ``\gamma{}n``. The step size is ``1/L`` with the Lipschitz constant ``L = 2\lambda_\mathrm{max}(C)`` of ``\nabla{}f``:

```@example sparse
using GeometricOptimizers: RowNormSum

problem = OptimizationProblem((Y, p) -> f(Y.A); gradient = (G, Y, p) -> (G .= ∇f(Y.A)))
L = 2 * eigmax(Symmetric(C))

function proximal(γ)
    solve(problem, GrassmannManifold(copy(U_pca)), ProximalGradient(RowNormSum(γ); t = 1 / L))
end

Y, status = proximal(0.3)
(status.code, status.iterations, support(Y.A), distance(Y.A))
```

```@setup sparse
@assert status.code === GeometricOptimizers.SUCCESS
@assert support(Y.A) == 1:5
```

`support` lists the rows with a norm above ``0``, and no threshold enters: the other rows are exactly zero. The solve ends with its test of stationarity instead of after a fixed number of steps. Across ``\gamma`` the same call gives

```@example sparse
proximal_results = map(γs) do γ
    Y, status = proximal(γ)
    (γ = γ, code = status.code, rows = length(support(Y.A)),
     F = round(F(Y.A, γ); digits = 4), distance = round(distance(Y.A); digits = 3))
end
foreach(println, proximal_results)
```

```@setup sparse
@assert all(r.code === GeometricOptimizers.SUCCESS for r in proximal_results)
@assert [r.rows for r in proximal_results if r.γ in (0.3, 1.0)] == [5, 5]
@assert all(r.rows > 5 for r in proximal_results if r.γ ≤ 0.1)
@assert all(r.rows == n for r in proximal_results if r.γ ≥ 10)
```

The support is a property of the loss and its ``\gamma`` alone here, at a stationary point that the solve reaches from `U_pca`. For ``\gamma\leq0.1`` rows outside the planted support stay, because the penalty does not outweigh the noise of the data there; a threshold would hide these rows. For ``\gamma = 0.3`` and ``\gamma = 1`` the support is the planted one, and for ``\gamma\geq10`` it has ``n = 2`` rows. A solve reaches a stationary point of ``F_\gamma``, which need not be a minimizer.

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
