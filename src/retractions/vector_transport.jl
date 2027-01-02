@doc raw"""
    AbstractVectorTransport

A vector transport on the Stiefel or Grassmann manifold: it moves a vector ``\Xi`` at ``Y`` to the
tangent space at ``Y_\mathrm{new}``, the retraction of a step ``\Delta`` at ``Y``: the Cayley
retraction in [`transport!`](@ref), and the `retraction` of [`GeometricOptimizers.Ambient`](@ref) in
the solve core. See [`ProjectionTransport`](@ref), [`RotationTransport`](@ref) and
[`DifferentiatedCayleyTransport`](@ref).

In the solve core the three also run on the [`SymplecticStiefelManifold`](@ref), with the forms of
[The Symplectic Step without a Section](@ref). There none of them preserves the metric in general.
[`transport!`](@ref) does not take a point of that manifold.
"""
abstract type AbstractVectorTransport end

@doc raw"""
    ProjectionTransport <: AbstractVectorTransport

The transport by orthogonal projection onto the tangent space at ``Y_\mathrm{new}``:

```math
\Xi_\mathrm{out} = \Xi - \frac{1}{2}Y_\mathrm{new}(Y_\mathrm{new}^T\Xi + \Xi^TY_\mathrm{new})
\quad\text{(Stiefel)}, \qquad
\Xi_\mathrm{out} = \Xi - Y_\mathrm{new}(Y_\mathrm{new}^T\Xi) \quad\text{(Grassmann)}.
```

It reads neither ``Y`` nor ``\Delta``. On the [`SymplecticStiefelManifold`](@ref), in the solve core, it is
``\Xi - \frac{1}{2}Y_\mathrm{new}(S + S^+)`` with ``S = Y_\mathrm{new}^+\Xi`` and the symplectic adjoint
``M^+ = \mathbb{J}^TM^T\mathbb{J}``. That is a projection onto the tangent space and not an orthogonal one.
"""
struct ProjectionTransport <: AbstractVectorTransport end

@doc raw"""
    RotationTransport <: AbstractVectorTransport

The transport by the group element of the step ``\Delta`` at ``Y``. For the Cayley retraction it is the
orthogonal Cayley matrix:

```math
\Xi_\mathrm{out} = \mathrm{Cay}(W(\Delta))\Xi
= \left(\mathbb{I}_M - \tfrac{1}{2}W(\Delta)\right)^{-1}
  \left(\mathbb{I}_M + \tfrac{1}{2}W(\Delta)\right)\Xi
= \Xi + U M_{2k}^{-1} (V \Xi),
```

with ``W(\Delta) = UV`` and ``M_{2k} = \mathbb{I}_{2k} - \frac{1}{2}VU`` from
[`cayley_direct!`](@ref) (the Stiefel or Grassmann generator for `Y`).

It applies ``\mathrm{Cay}(W(\Delta))`` directly to ``\Xi`` without projecting ``\Xi`` first. For
any tangent ``\Xi`` at ``Y``, the result lies in the tangent space at ``Y_\mathrm{new}``, matches
the global-section lift transport, and preserves [`CanonicalMetric`](@ref) and
[`EuclideanMetric`](@ref) on [`StiefelManifold`](@ref) as well as [`metric`](@ref) on
[`GrassmannManifold`](@ref). It costs ``O(Mk^2)`` and reads only the size of `Y_new`. Its solve is
the `lu!` of [`cayley_direct!`](@ref), with the same backend limit.

In the solve core it stands for the group element of the step that
[`GeometricOptimizers.Ambient`](@ref) takes: ``\mathrm{Cay}(W(\Delta))`` with
`retraction = Cayley()`, and with `retraction = Geodesic()` the orthogonal matrix

```math
\exp(W(\Delta)) = \mathbb{I}_M + U\,\mathfrak{A}(VU)\,V,
```

which carries the tangent space at ``Y`` to that at ``\exp(W(\Delta))Y`` and preserves both metrics.
It reuses the ``\mathfrak{A}(VU)`` of the step and needs no solve. On the
[`SymplecticStiefelManifold`](@ref) the group element is symplectic and in general not orthogonal:
the result is tangent and matches the lift transport, and its norm can change. [`transport!`](@ref) always
applies ``\mathrm{Cay}(W(\Delta))``.
"""
struct RotationTransport <: AbstractVectorTransport end

@doc raw"""
    DifferentiatedCayleyTransport <: AbstractVectorTransport

The differential of the Cayley retraction at ``\Delta`` in the direction ``\Xi``:

```math
\mathcal{T}_\Delta(\Xi) = (\mathbb{I}_M - \tfrac{1}{2}W(\Delta))^{-1} W(P_Y\Xi)
(\mathbb{I}_M - \tfrac{1}{2}W(\Delta))^{-1} Y,
```

with ``W`` the generator of [`cayley_direct!`](@ref) and ``P_Y`` the tangent projection at ``Y``
(``\Xi - \tfrac{1}{2}Y(Y^T\Xi + \Xi^TY)`` on [`StiefelManifold`](@ref), ``\Xi - Y(Y^T\Xi)`` on
[`GrassmannManifold`](@ref)). On [`GrassmannManifold`](@ref), the result is further projected
horizontally at ``Y_\mathrm{step} = \mathrm{Cay}(W(\Delta))Y`` by
``(\mathbb{I}_M - Y_\mathrm{step}Y_\mathrm{step}^T)``. Any ``\Xi`` is accepted, and its part off
the tangent space at ``Y`` is dropped; at ``\Delta = 0`` the result is ``P_Y\Xi``.

It is computed in ``O(Mk^2)``, with the matrix ``M_{2k}`` of the retraction and the factors
``U_\Xi V_\Xi = W(P_Y\Xi)``, as

```math
\bigl(U_\Xi + \tfrac{1}{2}UM_{2k}^{-1}(VU_\Xi)\bigr)(V_\Xi W_+), \qquad
W_+ = (\mathbb{I}_M - \tfrac{1}{2}W(\Delta))^{-1}Y = Y + \tfrac{1}{2}UM_{2k}^{-1}VY.
```

Both ``W_+`` and ``Y_\mathrm{step} = W_+ + \tfrac{1}{2}UM_{2k}^{-1}VY`` come from the factorization
of the step, so the result does not read the entries of ``Y_\mathrm{new}``. Its solve is the `lu!`
of [`cayley_direct!`](@ref), with the same backend limit.
"""
struct DifferentiatedCayleyTransport <: AbstractVectorTransport end

function _transport_checked!(Ξ_out::AbstractMatrix,
        Y_new::Union{StiefelManifold, GrassmannManifold},
        Y::Union{StiefelManifold, GrassmannManifold},
        Δ::AbstractMatrix, Ξ::AbstractMatrix, tr::AbstractVectorTransport,
        ws::DirectCayleyWorkspace)
    _check_point_size(Y, Ξ_out)
    _check_point_size(Y, Y_new.A)
    _check_point_size(Y, Δ)
    _check_point_size(Y, Ξ)
    _check_workspace_size(ws, Y)
    _transport!(Ξ_out, Y_new, Y, Δ, Ξ, tr, ws)
end

@doc raw"""
    transport!(Ξ_out, Y_new::StiefelManifold, Y::StiefelManifold, Δ, Ξ, tr::AbstractVectorTransport, ws::DirectCayleyWorkspace)
    transport!(Ξ_out, Y_new::GrassmannManifold, Y::GrassmannManifold, Δ, Ξ, tr::AbstractVectorTransport, ws::DirectCayleyWorkspace)

Write the transport `tr` of `Ξ` from `Y` to `Y_new = cayley_direct(Y, Δ)` into `Ξ_out`, and return
`Ξ_out`. `Ξ_out` may be `Ξ`, and must not be `Y_new.A`. A `Ξ_out`, `Y_new`, `Δ`, `Ξ` or `ws` of
another size than `Y` raises a `DimensionMismatch` before anything is written.
"""
function transport!(Ξ_out::AbstractMatrix, Y_new::StiefelManifold, Y::StiefelManifold,
        Δ::AbstractMatrix, Ξ::AbstractMatrix, tr::AbstractVectorTransport,
        ws::DirectCayleyWorkspace)
    _transport_checked!(Ξ_out, Y_new, Y, Δ, Ξ, tr, ws)
end

function transport!(Ξ_out::AbstractMatrix, Y_new::GrassmannManifold, Y::GrassmannManifold,
        Δ::AbstractMatrix, Ξ::AbstractMatrix, tr::AbstractVectorTransport,
        ws::DirectCayleyWorkspace)
    _transport_checked!(Ξ_out, Y_new, Y, Δ, Ξ, tr, ws)
end

# Apply the already-factored Cayley transform `Cay(W(Δ)) Ξ = Ξ + U M₂ₖ⁻¹ (V Ξ)` using `ws.U`,
# `ws.Vᵗ` and the LU factorization `F` from `_cayley_system!`. Supports `Ξ_out === Ξ`.
function _rotation_transport!(Ξ_out::AbstractMatrix, ws::DirectCayleyWorkspace{T},
        F, Ξ::AbstractMatrix) where {T}
    mul!(ws.VY, ws.Vᵗ', Ξ)
    LinearAlgebra.ldiv!(F, ws.VY)
    copyto!(Ξ_out, Ξ)
    mul!(Ξ_out, ws.U, ws.VY, one(T), one(T))
    Ξ_out
end

# Apply `exp(W(Δ)) Ξ = Ξ + U 𝔄(VU) (V Ξ)` with the matrix `𝔄X = 𝔄(VU)` of a geodesic step. Supports
# `Ξ_out === Ξ`.
function _rotation_transport!(Ξ_out::AbstractMatrix, ws::DirectCayleyWorkspace{T},
        𝔄X::AbstractMatrix, Ξ::AbstractMatrix) where {T}
    mul!(ws.VY, ws.Vᵗ', Ξ)
    mul!(ws.D, 𝔄X, ws.VY)
    copyto!(Ξ_out, Ξ)
    mul!(Ξ_out, ws.U, ws.D, one(T), one(T))
    Ξ_out
end

function _transport!(Ξ_out, Y_new::StiefelManifold{T}, Y, Δ, Ξ, ::ProjectionTransport,
        ws::DirectCayleyWorkspace{T}) where {T}
    mul!(ws.YᵀX, Y_new.A', Ξ)
    ws.A .= (ws.YᵀX .+ ws.YᵀX') ./ 2
    copyto!(Ξ_out, Ξ)
    mul!(Ξ_out, Y_new.A, ws.A, -one(T), one(T))
    Ξ_out
end

function _transport!(Ξ_out, Y_new::GrassmannManifold{T}, Y, Δ, Ξ, ::ProjectionTransport,
        ws::DirectCayleyWorkspace{T}) where {T}
    mul!(ws.YᵀX, Y_new.A', Ξ)
    copyto!(Ξ_out, Ξ)
    mul!(Ξ_out, Y_new.A, ws.YᵀX, -one(T), one(T))
    Ξ_out
end

function _transport!(Ξ_out, Y_new::Union{StiefelManifold{T}, GrassmannManifold{T}},
        Y::Union{StiefelManifold{T}, GrassmannManifold{T}}, Δ, Ξ,
        ::RotationTransport, ws::DirectCayleyWorkspace{T}) where {T}
    F = _cayley_system!(ws, Y, Δ)
    _rotation_transport!(Ξ_out, ws, F, Ξ)
end

function _differentiated_cayley_transport!(Ξ_out::AbstractMatrix, Y::AmbientManifold{T},
        Ξ::AbstractMatrix, ws::DirectCayleyWorkspace{T}, F) where {T}
    _cayley_factors!(ws.U_Ξ, ws.Vᵗ_Ξ, ws.YᵀX, ws.A, Y, Ξ)
    # `M₂ₖ⁻¹(VU_Ξ)`
    mul!(ws.VU_Ξ, ws.Vᵗ', ws.U_Ξ)
    LinearAlgebra.ldiv!(F, ws.VU_Ξ)
    # `C = V_Ξ W₊`, with `W₊ = Y + UM₂ₖ⁻¹(VY)/2` from the factorization of the step
    mul!(ws.VY, ws.Vᵗ', Y.A)
    LinearAlgebra.ldiv!(F, ws.VY)
    copyto!(ws.Y_out, Y.A)
    mul!(ws.Y_out, ws.U, ws.VY, one(T) / 2, one(T))
    mul!(ws.C, ws.Vᵗ_Ξ', ws.Y_out)
    mul!(ws.D, ws.VU_Ξ, ws.C)
    mul!(Ξ_out, ws.U_Ξ, ws.C)
    mul!(Ξ_out, ws.U, ws.D, one(T) / 2, one(T))
    if Y isa GrassmannManifold
        # `Y_step = W₊ + UM₂ₖ⁻¹(VY)/2 = Y + UM₂ₖ⁻¹(VY)`: project horizontally at `Y_step`
        mul!(ws.Y_out, ws.U, ws.VY, one(T) / 2, one(T))
        mul!(ws.YᵀX, ws.Y_out', Ξ_out)
        mul!(Ξ_out, ws.Y_out, ws.YᵀX, -one(T), one(T))
    end
    Ξ_out
end

function _transport!(Ξ_out, Y_new::Union{StiefelManifold{T}, GrassmannManifold{T}},
        Y::Union{StiefelManifold{T}, GrassmannManifold{T}}, Δ, Ξ,
        ::DifferentiatedCayleyTransport, ws::DirectCayleyWorkspace{T}) where {T}
    F = _cayley_system!(ws, Y, Δ)
    _differentiated_cayley_transport!(Ξ_out, Y, Ξ, ws, F)
end

@doc raw"""
    transport(Y_new::StiefelManifold, Y::StiefelManifold, Δ, Ξ, tr::AbstractVectorTransport)
    transport(Y_new::GrassmannManifold, Y::GrassmannManifold, Δ, Ξ, tr::AbstractVectorTransport)

The transport `tr` of `Ξ` from `Y` to `Y_new = cayley_direct(Y, Δ)`, in a new matrix of the array
type of `Y.A`. See [`transport!`](@ref).
"""
function transport(Y_new::StiefelManifold, Y::StiefelManifold, Δ::AbstractMatrix,
        Ξ::AbstractMatrix, tr::AbstractVectorTransport)
    _check_point_size(Y, Y_new.A)
    _check_point_size(Y, Δ)
    _check_point_size(Y, Ξ)
    transport!(similar(Y.A), Y_new, Y, Δ, Ξ, tr, DirectCayleyWorkspace(Y))
end

function transport(Y_new::GrassmannManifold, Y::GrassmannManifold, Δ::AbstractMatrix,
        Ξ::AbstractMatrix, tr::AbstractVectorTransport)
    _check_point_size(Y, Y_new.A)
    _check_point_size(Y, Δ)
    _check_point_size(Y, Ξ)
    transport!(similar(Y.A), Y_new, Y, Δ, Ξ, tr, DirectCayleyWorkspace(Y))
end
