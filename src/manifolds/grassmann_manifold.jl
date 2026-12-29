"""
    GrassmannManifold <: Manifold

The `GrassmannManifold` is based on the [`StiefelManifold`](@ref).
"""
struct GrassmannManifold{T, AT <: AbstractMatrix{T}} <: Manifold{T}
    A::AT
end

@doc raw"""
    rgrad(Y::GrassmannManifold, ∇L::AbstractMatrix)

Compute the Riemannian gradient for the Grassmann manifold at `Y` based on `∇L`.

Here ``Y`` is a representation of ``\mathrm{span}(Y)\in{}Gr(n, N)`` and ``\nabla{}L\in\mathbb{R}^{N\times{}n}`` is the Euclidean gradient.

This gradient has the property that it is orthogonal to the space spanned by ``Y``.

The precise form of the mapping is:
```math
\mathtt{rgrad}(Y, \nabla{}L) \mapsto \nabla{}L - YY^T\nabla{}L.
```

Note the property ``Y^T\mathrm{rgrad}(Y, \nabla{}L) = \mathbb{O}.``

Also see [`rgrad(::StiefelManifold, ::AbstractMatrix)`](@ref).

# Examples

```jldoctest
using GeometricOptimizers

Y = GrassmannManifold([1 0 ; 0 1 ; 0 0; 0 0])
Δ = [1 2; 3 4; 5 6; 7 8]
rgrad(Y, Δ)

# output

4×2 Matrix{Int64}:
 0  0
 0  0
 5  6
 7  8
```
"""
function rgrad(Y::GrassmannManifold, ∇L::AbstractMatrix)
    _check_gradient_backend(Y, ∇L)

    # Through the representative, as `rgrad(::StiefelManifold, …)` also does.
    ∇L - Y.A * (Y.A' * ∇L)
end

# `rgrad(Y, ∇L)` written into the `N × n` matrix `Δ`, with `scratch` the `n × n` product `Yᵀ ∇L`.
function rgrad!(Δ::AbstractMatrix, scratch::AbstractMatrix, Y::GrassmannManifold, ∇L::AbstractMatrix)
    _check_gradient_backend(Y, ∇L)
    mul!(scratch, Y.A', ∇L)
    copyto!(Δ, ∇L)
    mul!(Δ, Y.A, scratch, -1, 1)
end

@doc raw"""
    metric(Y::GrassmannManifold, Δ₁::AbstractMatrix, Δ₂::AbstractMatrix)

Compute the metric for vectors `Δ₁` and `Δ₂` at `Y`.

The representation of the Grassmann manifold is realized as a *quotient space of the Stiefel manifold*.

The metric for the Grassmann manifold is:

```math
g^{Gr}_Y(\Delta_1, \Delta_2) = g^{St}_Y(\Delta_1, \Delta_2) = \mathrm{Tr}(\Delta_1^T (\mathbb{I} - Y Y^T) \Delta_2) = \mathrm{Tr}(\Delta_1^T \Delta_2),
```
where we used that ``Y^T\Delta_i`` for ``i = 1, 2.``
"""
function metric(::GrassmannManifold, Δ₁::AbstractMatrix, Δ₂::AbstractMatrix)
    LinearAlgebra.tr(Δ₁' * Δ₂)
end

@doc raw"""
    global_section(Y::GrassmannManifold)
    global_section(rng::AbstractRNG, Y::GrassmannManifold)

Compute a matrix of size ``N\times(N-n)`` whose columns are orthogonal to the columns in `Y`.
When `rng` is omitted it defaults to `Random.default_rng()`.

The method `global_section` for the Grassmann manifold is equivalent to that for the [`StiefelManifold`](@ref) (we represent the Grassmann manifold as an embedding in the Stiefel manifold).

See the documentation for [`global_section(Y::StiefelManifold{T}) where T`](@ref).
"""
global_section(Y::GrassmannManifold) = global_section(Random.default_rng(), Y)

function global_section(rng::AbstractRNG, Y::GrassmannManifold)
    λ = _complement_columns(rng, Y.A)

    # the storage-type branch of `global_section(::StiefelManifold)`, for the reason given there
    λ isa typeof(Y.A) ? λ : typeof(Y.A)(λ)
end

# See `zero_tangent(::StiefelManifold)`.
function zero_tangent(Y::GrassmannManifold{T}) where {T}
    N, n = size(Y)
    backend = KernelAbstractions.get_backend(Y.A)
    zeros(backend, GrassmannLieAlgHorMatrix{T}, N, n)
end

# See `Base.zero(::StiefelManifold)`.
Base.zero(Y::GrassmannManifold) = zero(Y.A)
