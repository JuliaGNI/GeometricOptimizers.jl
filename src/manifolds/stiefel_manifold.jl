@doc raw"""
    StiefelManifold <: Manifold

An implementation of the Stiefel manifold [hairer2006geometric](@cite). The Stiefel manifold is the collection of all matrices ``Y\in\mathbb{R}^{N\times{}n}`` whose columns are orthonormal, i.e.

```math
    St(n, N) = \{Y: Y^TY = \mathbb{I}_n \}.
```

The Stiefel manifold can be shown to have manifold structure (as the name suggests) and this is heavily used in `GeometricOptimizers.jl`. It is further a compact space.
More information can be found in the docstrings for [`rgrad(::StiefelManifold, ::AbstractMatrix)`](@ref) and [`metric(::StiefelManifold, ::AbstractMatrix, ::AbstractMatrix)`](@ref).
"""
struct StiefelManifold{T, AT <: AbstractMatrix{T}} <: Manifold{T}
    A::AT
end

@doc raw"""
    rgrad(Y::StiefelManifold, ∇L::AbstractMatrix)

Compute the Riemannian gradient for the Stiefel manifold at `Y` based on `∇L`.

Here ``Y\in{}St(N,n)`` and ``\nabla{}L\in\mathbb{R}^{N\times{}n}`` is the Euclidean gradient.

The function computes the Riemannian gradient with respect to the canonical metric:
[`metric(::StiefelManifold, ::AbstractMatrix, ::AbstractMatrix)`](@ref).

The precise form of the mapping is:
```math
\mathtt{rgrad}(Y, \nabla{}L) \mapsto \nabla{}L - Y(\nabla{}L)^TY
```

Note the property ``Y^T\mathtt{rgrad}(Y, \nabla{}L)\in\mathcal{S}_\mathrm{skew}(n).``

# Examples

```jldoctest
using GeometricOptimizers

Y = StiefelManifold([1 0 ; 0 1 ; 0 0; 0 0])
Δ = [1 2; 3 4; 5 6; 7 8]
rgrad(Y, Δ)

# output

4×2 Matrix{Int64}:
 0  -1
 1   0
 5   6
 7   8
```
"""
rgrad(Y::StiefelManifold, ∇L::AbstractMatrix) = rgrad(Y, ∇L, CanonicalMetric())

@doc raw"""
    StiefelMetric

A Riemannian metric on the Stiefel manifold, passed as the last argument of [`rgrad`](@ref) and
[`metric`](@ref). The two metrics are [`CanonicalMetric`](@ref) and [`EuclideanMetric`](@ref).
"""
abstract type StiefelMetric end

@doc raw"""
    CanonicalMetric <: StiefelMetric

The canonical metric of the Stiefel manifold,
``g_Y(\Delta_1, \Delta_2) = \mathrm{Tr}(\Delta_1^T(\mathbb{I} - \frac{1}{2}YY^T)\Delta_2)``.
The two-argument form of [`rgrad`](@ref) and the three-argument form of [`metric`](@ref) use it.
"""
struct CanonicalMetric <: StiefelMetric end

@doc raw"""
    EuclideanMetric <: StiefelMetric

The metric that the Stiefel manifold inherits from ``\mathbb{R}^{N\times{}n}``,
``g_Y(\Delta_1, \Delta_2) = \mathrm{Tr}(\Delta_1^T\Delta_2)``.
"""
struct EuclideanMetric <: StiefelMetric end

# The size guard of the metric methods and of the direct retraction and transports: every matrix
# argument has the shape of the point.
function _check_point_size(Y::StiefelManifold, X::AbstractMatrix)
    size(X) == size(Y.A) || throw(DimensionMismatch(
        "a matrix of size $(size(X)) at a point of size $(size(Y.A))"))
    nothing
end

@doc raw"""
    rgrad(Y::StiefelManifold, ∇L::AbstractMatrix, ::CanonicalMetric)
    rgrad(Y::StiefelManifold, ∇L::AbstractMatrix, ::EuclideanMetric)

The Riemannian gradient at `Y` for the given metric, from the Euclidean gradient `∇L`:

```math
\nabla{}L - Y(\nabla{}L)^TY \quad\text{(canonical)}, \qquad
\nabla{}L - \frac{1}{2}Y(Y^T\nabla{}L + (\nabla{}L)^TY) \quad\text{(Euclidean)}.
```

The Euclidean form is the orthogonal projection of `∇L` onto the tangent space at `Y`. Both forms
satisfy ``\mathtt{metric}(Y, \mathtt{rgrad}(Y, \nabla{}L, m), \Delta, m) = \mathrm{Tr}((\nabla{}L)^T\Delta)``
for every tangent vector ``\Delta``. A `∇L` of another size than `Y` raises a `DimensionMismatch`.
"""
function rgrad(Y::StiefelManifold, ∇L::AbstractMatrix, ::CanonicalMetric)
    _check_point_size(Y, ∇L)
    _check_gradient_backend(Y, ∇L)
    ∇L - Y.A * (∇L' * Y.A)
end

function rgrad(Y::StiefelManifold, ∇L::AbstractMatrix, ::EuclideanMetric)
    _check_point_size(Y, ∇L)
    _check_gradient_backend(Y, ∇L)
    YᵀG = Y.A' * ∇L
    ∇L - Y.A * ((YᵀG + YᵀG') / 2)
end

# `rgrad(Y, ∇L)` written into the `N × n` matrix `Δ`, with `scratch` the `n × n` product `∇Lᵀ Y`. A
# training step keeps both in its `RiemannianGradientBuffer`.
function rgrad!(Δ::AbstractMatrix, scratch::AbstractMatrix, Y::StiefelManifold, ∇L::AbstractMatrix)
    _check_gradient_backend(Y, ∇L)
    mul!(scratch, ∇L', Y.A)
    copyto!(Δ, ∇L)
    mul!(Δ, Y.A, scratch, -1, 1)
end

@doc raw"""
    metric(Y::StiefelManifold, Δ₁::AbstractMatrix, Δ₂::AbstractMatrix)

Compute the dot product for `Δ₁` and `Δ₂` at `Y`.

This uses the canonical Riemannian metric for the Stiefel manifold:
```math
g_Y: (\Delta_1, \Delta_2) \mapsto \mathrm{Tr}(\Delta_1^T(\mathbb{I} - \frac{1}{2}YY^T)\Delta_2).
```
"""
function metric(Y::StiefelManifold{T}, Δ₁::AbstractMatrix, Δ₂::AbstractMatrix) where {T}
    LinearAlgebra.tr(Δ₁' * Δ₂) - (T(1) / 2) * LinearAlgebra.tr((Δ₁' * Y.A) * (Y.A' * Δ₂))
end

@doc raw"""
    metric(Y::StiefelManifold, Δ₁::AbstractMatrix, Δ₂::AbstractMatrix, ::CanonicalMetric)
    metric(Y::StiefelManifold, Δ₁::AbstractMatrix, Δ₂::AbstractMatrix, ::EuclideanMetric)

The dot product of `Δ₁` and `Δ₂` at `Y` in the given metric: the canonical one of
[`metric(::StiefelManifold, ::AbstractMatrix, ::AbstractMatrix)`](@ref), or
``\mathrm{Tr}(\Delta_1^T\Delta_2)``. A `Δ₁` or `Δ₂` of another size than `Y` raises a
`DimensionMismatch`.
"""
function metric(Y::StiefelManifold, Δ₁::AbstractMatrix, Δ₂::AbstractMatrix, ::CanonicalMetric)
    _check_point_size(Y, Δ₁)
    _check_point_size(Y, Δ₂)
    metric(Y, Δ₁, Δ₂)
end

function metric(Y::StiefelManifold, Δ₁::AbstractMatrix, Δ₂::AbstractMatrix, ::EuclideanMetric)
    _check_point_size(Y, Δ₁)
    _check_point_size(Y, Δ₂)
    dot(Δ₁, Δ₂)
end

@doc raw"""
    global_section(Y::StiefelManifold)
    global_section(rng::AbstractRNG, Y::StiefelManifold)

Compute a matrix of size ``N\times(N-n)`` whose columns are orthogonal to the columns in `Y`.
When `rng` is omitted it defaults to `Random.default_rng()`.

This matrix is also called ``Y_\perp`` [absil2004riemannian, absil2008optimization, bendokat2020grassmann](@cite).

# Examples

```jldoctest
using GeometricOptimizers
using GeometricOptimizers: global_section
import Random

Random.seed!(123)

Y = StiefelManifold([1. 0.; 0. 1.; 0. 0.; 0. 0.])

round.(global_section(Y); digits = 3)

# output

4×2 Matrix{Float64}:
  0.0     0.0
  0.0     0.0
 -0.936   0.353
 -0.353  -0.936
```

# Implementation

Internally we do:

```julia
λ = orthonormal_columns() do
    A = KernelAbstractions.allocate(backend, T, N, N - n)
    Random.randn!(rng, A)
    A - Y.A * (Y.A' * A)
end
_cholesky_qr2(λ - Y.A * (Y.A' * λ))
```

**The projection and the orthonormalization are done twice.** The first projection leaves a
rounding error in the span of `Y`, and the orthonormalization multiplies it by the condition number
of the projected draw, which has a heavy tail. Once only, the worst of a few thousand draws gives
``\|Y^T\lambda\|`` of `3e-3` to `7e-2` in `Float32`, depending on the size. The first result is
orthonormal, so the second orthonormalization amplifies nothing, and ``\|Y^T\lambda\|`` stays at
rounding level: measured over 20000 draws at ``6\times3`` and 2000 at ``50\times3`` and
``200\times10``, at most `6.1e-7` in `Float32` and `1.1e-15` in `Float64`, at twice the cost.
Projecting twice before one orthonormalization does not do this, because the amplification comes
after it.

The orthonormalization is **CholeskyQR2 and not `LinearAlgebra.qr!`**, on every backend — see
[`_cholesky_qr2`](@ref GeometricOptimizers._cholesky_qr2). `qr!` is a host factorization here:
`Metal` implements no `qr` for its array type at all, so a `qr!` in this function puts
`GlobalSection(Y)` and `Optimizer(Y, F)` out of reach on a device — and this function is on the path
[`geodesic`](@ref) and [`cayley`](@ref) take on every step.

`A` is square inside the complement of `Y`, so its condition number has a square Gaussian's heavy
tail and CholeskyQR2 breaks down on it about once in a hundred and twenty in `Float32`. A draw it
cannot orthonormalize is *replaced* — see
[`orthonormal_columns`](@ref GeometricOptimizers.orthonormal_columns) for the measurement and for
why a redraw rather than a repair is the honest answer.
"""
global_section(Y::StiefelManifold) = global_section(Random.default_rng(), Y)

function global_section(rng::AbstractRNG, Y::StiefelManifold)
    λ = _complement_columns(rng, Y.A)

    # The section's storage array has to be the *point's* array type, which `test/integration/device_copyto.jl`
    # relies on to move a section between two of them. It already is for every `KernelAbstractions`
    # backend, and the branch folds away there; the projection above only loses the point's type for
    # a wrapper `allocate` does not know how to produce. An unconditional `typeof(Y.A)(…)` would copy
    # even where the two already agree, which is why the branch is here. `convert` is not the
    # spelling: an `AbstractMatrix` outside `Base`'s hierarchy need define no method for it.
    λ isa typeof(Y.A) ? λ : typeof(Y.A)(λ)
end

# Orthonormal columns spanning the complement of the columns of `Y`, for `global_section` of either
# manifold; its docstring says why both steps are done twice. The first result is orthonormal, so
# the second `_cholesky_qr2` cannot break down, and `something` raises if it ever does.
function _complement_columns(rng::AbstractRNG, Y::AbstractMatrix{T}) where {T}
    N, n = size(Y)
    backend = KernelAbstractions.get_backend(Y)
    λ = orthonormal_columns() do
        A = KernelAbstractions.allocate(backend, T, N, N - n)
        Random.randn!(rng, A)
        A - Y * (Y' * A)
    end
    something(_cholesky_qr2(λ - Y * (Y' * λ)))
end

# The zero horizontal lift at `Y`, on the backend of `Y`: the zero tangent vector the optimizer
# caches are sized by. Not `Base.zero`, which is a point's own shape and not a tangent.
function zero_tangent(Y::StiefelManifold{T}) where {T}
    N, n = size(Y)
    backend = KernelAbstractions.get_backend(Y.A)
    zeros(backend, StiefelLieAlgHorMatrix{T}, N, n)
end

# The zero matrix of the point's own shape, on the point's backend: `Base`'s fallback would allocate
# it on the host.
Base.zero(Y::StiefelManifold) = zero(Y.A)
