# The `Ambient` geometry of `SymplecticStiefelManifold`. A tangent vector is a `2N × 2n` matrix, and the
# generator of a step has a rank of at most `4n`. Its factors take the place of those of the Stiefel
# generator in `DirectCayleyWorkspace`, so the step, the rotation and the differential of the Cayley
# transform are the kernels of `direct_cayley.jl` and `vector_transport.jl`. `M⁺ = 𝕁ᵀMᵀ𝕁` takes the place
# of `Mᵀ`.

# `𝕁ᵀM𝕁`, whose transpose is `M⁺`, into `D`.
function _symplectic_dual!(D::AbstractMatrix, M::AbstractMatrix)
    N, n = size(M) .÷ 2
    @views begin
        D[1:N, 1:n] .= M[(N + 1):(2N), (n + 1):(2n)]
        D[1:N, (n + 1):(2n)] .= .-M[(N + 1):(2N), 1:n]
        D[(N + 1):(2N), 1:n] .= .-M[1:N, (n + 1):(2n)]
        D[(N + 1):(2N), (n + 1):(2n)] .= M[1:N, 1:n]
    end
    D
end

# `𝕁ᵀM` into `D`.
function _poisson_tmul!(D::AbstractMatrix, M::AbstractMatrix)
    N = size(M, 1) ÷ 2
    @views begin
        D[1:N, :] .= .-M[(N + 1):(2N), :]
        D[(N + 1):(2N), :] .= M[1:N, :]
    end
    D
end

# The factors `U = [Y H]` and `Vᵀ` of the generator `W = [Y H][AY⁺ - H⁺; Y⁺]` at `Y` along `X`, with
# `H = X - Y(Y⁺X)` and the Hamiltonian part `A = (Y⁺X - (Y⁺X)⁺)/2`. For a tangent `X`, `WY = X`. The
# transposes of the two rows are `ŶAᵀ - Ĥ` and `Ŷ`, with `M̂ = 𝕁ᵀM𝕁`. `Y⁺X` and `A` are scratch.
function _cayley_factors!(U, Vᵗ, Y⁺X, A, Y::SymplecticStiefelManifold{T},
        X::AbstractMatrix{T}) where {T}
    k = size(Y.A, 2)
    @views begin
        H, Ĥ, Ŷ = U[:, (k + 1):(2k)], Vᵗ[:, 1:k], Vᵗ[:, (k + 1):(2k)]
        _symplectic_dual!(Ŷ, Y.A)
        mul!(Y⁺X, Ŷ', X)
        _symplectic_adjoint!(A, Y⁺X)
        A .= (Y⁺X .- A) ./ 2
        copyto!(U[:, 1:k], Y.A)
        copyto!(H, X)
        mul!(H, Y.A, Y⁺X, -one(T), one(T))
        _symplectic_dual!(Ĥ, H)
        mul!(Ĥ, Ŷ, A', one(T), -one(T))
    end
    nothing
end

function geometry(Y::SymplecticStiefelManifold{T}, rep::Ambient) where {T}
    _check_section_eltype(Y)
    rep.metric isa Union{CanonicalMetric, CanonicalLikeMetric} || throw(ArgumentError(
        "`Ambient` on `SymplecticStiefelManifold` supports `CanonicalMetric()`, which stands for " *
        "the default metric of the manifold, and `CanonicalLikeMetric(; ρ)`, not $(rep.metric)"))
    metric = rep.metric isa CanonicalLikeMetric ? _metric_in(T, Y, rep.metric) : rep.metric
    _ambient_geometry(Y, Ambient(; metric, rep.transport, rep.retraction))
end

## Points

function point(geo::SymplecticAmbientGeometry{T}, Y::SymplecticStiefelManifold{T},
        ::AbstractRNG = Random.default_rng()) where {T}
    pt = _ambient_point(geo, Y)
    _check_point(geo, pt)
    pt
end

# A method without a state has no `ref` and nothing to clear. Its iterate is then checked at each call, as
# an edit may have changed it.
function _refresh_point_changed!!(pt::SymplecticStiefelManifold,
        geo::SymplecticAmbientGeometry, ::AbstractRNG, ref)
    ref !== nothing && pt.A == ref.A && return false
    _check_point(geo, pt)
    true
end

# The caller checks `x`, before any leaf of a tree changes.
function _reset_point!!(pt::SymplecticStiefelManifold, ::SymplecticAmbientGeometry,
        x::SymplecticStiefelManifold, ::AbstractRNG, ref)
    copyto!(pt.A, x.A)
    pt
end

function drift(geo::SymplecticAmbientGeometry{T}, U::SymplecticStiefelManifold) where {T}
    (; S) = geo
    mul!(S, _poisson_tmul!(geo.slope_ws.Y_out, U.A)', U.A)
    k = size(S, 1) ÷ 2
    view(S, LinearAlgebra.diagind(S, k)) .-= one(T)
    view(S, LinearAlgebra.diagind(S, -k)) .+= one(T)
    T(norm(S))
end

# A drift below 1 proves that `U` has full rank, which the metric needs. A fixed step can otherwise go on
# along a diverging drift.
function _finite_point(geo::SymplecticAmbientGeometry, pt::SymplecticStiefelManifold)
    all(isfinite, pt.A) && drift(geo, pt) < 1
end

function _reorthonormalize_plan(::SymplecticAmbientGeometry, pt::SymplecticStiefelManifold)
    _symplectic_iteration(pt.A)
end

## Gradient and inner product

# The gradient in the metric of `geo`, which for the default one is `G(UᵀU) + X(GᵀX)` with `X = 𝕁ᵀU`.
function gradient_rep!!(ξ::AbstractMatrix, geo::SymplecticAmbientGeometry{T},
        x::SymplecticStiefelManifold, G) where {T}
    check_gradient(geo, x, G)
    (; Y_out, YᵀX, A) = geo.slope_ws
    geo.metric isa CanonicalLikeMetric &&
        return _canonical_like_gradient!(ξ, Y_out, YᵀX, A, x, G, geo.metric)
    mul!(ξ, G, mul!(YᵀX, x.A', x.A))
    X = _poisson_tmul!(Y_out, x.A)
    mul!(ξ, X, mul!(A, G', X), one(T), one(T))
    ξ
end

function inner(
        geo::SymplecticAmbientGeometry{T}, x::SymplecticStiefelManifold, ξ::AbstractMatrix,
        η::AbstractMatrix) where {T}
    geo.metric isa CanonicalLikeMetric && return T(metric(x, ξ, η, geo.metric))
    T(_metric_inner(x, ξ, η))
end

function riemannian_norm(geo::SymplecticAmbientGeometry{T}, x::SymplecticStiefelManifold,
        ξ::AbstractMatrix) where {T}
    geo.metric isa CanonicalLikeMetric && return T(_metric_norm(x, ξ, geo.metric))
    _metric_norm!(x, copyto!(geo.vel, ξ))
end

# The group element of a step is symplectic and not orthogonal, and neither metric is invariant under it:
# it keeps `U⁺ξ`, the first part of the canonical-like metric, and not the second.
keeps_inner(::SymplecticAmbientGeometry) = false

## Retraction, transport, slope and step bound

function retract!!(y::SymplecticStiefelManifold{T}, geo::SymplecticAmbientGeometry{T},
        x::SymplecticStiefelManifold{T}, ξ::AbstractMatrix, α) where {T}
    _ambient_retract!!(y, geo, x, ξ, α)
end

# `Ξ - Y₊(S + S⁺)/2` with `S = Y₊⁺Ξ`, whose product `Y₊⁺Ξ_out` is Hamiltonian.
function _transport!(
        Ξ_out, Y_new::SymplecticStiefelManifold{T}, Y, Δ, Ξ, ::ProjectionTransport,
        ws::DirectCayleyWorkspace{T}) where {T}
    S = mul!(ws.YᵀX, _symplectic_dual!(ws.Y_out, Y_new.A)', Ξ)
    _symplectic_adjoint!(ws.A, S)
    ws.A .= (S .+ ws.A) ./ 2
    copyto!(Ξ_out, Ξ)
    mul!(Ξ_out, Y_new.A, ws.A, -one(T), one(T))
    Ξ_out
end

# `⟨G, v⟩` with the velocity `v` of the step, and no solve with the metric. `v` is `exp(αW)WU` or the
# derivative of the Cayley transform. Both take `WU` from the factors of `W`: at a point with a drift it is
# not `ξ`, also for `α = 0`. An `x` or `ξ` that is not finite gives no step factor.
function slope(geo::SymplecticAmbientGeometry{T}, x::SymplecticStiefelManifold,
        ξ::AbstractMatrix, α, y::SymplecticStiefelManifold, G) where {T}
    check_gradient(geo, y, G)
    (isfinite(α) && all(isfinite, G) && all(isfinite, y.A)) || return T(NaN)
    (; slope_ws, vel) = geo
    geo.slope_scaled .= T(α) .* ξ
    F = _checked_step_factor!(
        geo.retraction, slope_ws, geo.slope_scratch, x, geo.slope_scaled)
    F === nothing && return T(NaN)
    if geo.retraction isa Geodesic
        _cayley_factors!(slope_ws.U_Ξ, slope_ws.Vᵗ_Ξ, slope_ws.YᵀX, slope_ws.A, x, ξ)
        mul!(vel, slope_ws.U_Ξ, mul!(slope_ws.C, slope_ws.Vᵗ_Ξ', x.A))
        _rotation_transport!(vel, slope_ws, F, vel)
    else
        _differentiated_cayley_transport!(vel, x, ξ, slope_ws, F)
    end
    all(isfinite, vel) || return T(NaN)
    T(dot(G, vel))
end

# `1/ρ(W)` for the spectral radius `ρ` of the generator, which is similar to the lift of `ξ`. Its nonzero
# eigenvalues are those of the small matrix `VU`. The division by the largest entry `m` keeps `VU` from an
# overflow. It makes `VU` non-finite for a `ξ` that is zero or not finite, which has no bound.
function αmax(geo::SymplecticAmbientGeometry{T}, x::SymplecticStiefelManifold,
        ξ::AbstractMatrix) where {T}
    m = T(maximum(abs, ξ))
    (; U, Vᵗ, YᵀX, A) = geo.slope_ws
    geo.slope_scaled .= ξ ./ m
    _cayley_factors!(U, Vᵗ, YᵀX, A, x, geo.slope_scaled)
    VU = Array(Vᵗ' * U)
    all(isfinite, VU) || return T(Inf)
    inv(T(maximum(abs, LinearAlgebra.eigvals(VU)))) / m
end
