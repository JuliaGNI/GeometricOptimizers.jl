# The `Lift` geometry of `SymplecticStiefelManifold` and `BiorthogonalManifold`. Neither metric is
# invariant under the group that acts on its manifold. So the gradient in the metric, the derivative
# with respect to the coordinates of a lift and the inner product are three different things here, and
# the coordinates of one tangent vector differ between two sections.

"""
    SectionGeometry

Geometry and scratch workspaces of the [`GeometricOptimizers.Lift`](@ref) representation on a
[`SymplecticStiefelManifold`](@ref) or a [`BiorthogonalManifold`](@ref). A point is a
[`GlobalSection`](@ref)`(Y, λ)`, and a tangent vector is a [`GeometricOptimizers.LiftVector`](@ref).
"""
struct SectionGeometry{MT <: SectionManifold, T <: AbstractFloat, R <: AbstractRetraction,
    AT <: AbstractMatrix{T}, LV <: LiftVector{T}} <: AbstractLiftGeometry{MT, T}
    retraction::R
    ws::RetractionWorkspace{T, AT}
    S::AT
    scaled::LV
    diff::LV
    grad_tmp::LV
end

# The sizes of the group and of the distinguished block: a lift at `Y` is `N × N` with `n` columns.
_lift_size(Y::SymplecticStiefelManifold) = size(Y)
_lift_size(Y::BiorthogonalManifold) = _pair_size(Y)

function _check_section_eltype(Y::SectionManifold{T}) where {T}
    T in (Float16, Float32, Float64) || throw(ArgumentError(
        "`geometry` on `$(nameof(typeof(Y)))` needs the element type `Float16`, `Float32` or " *
        "`Float64`, which its eigenvalue decompositions support, got $T"))
    nothing
end

function geometry(Y::MT, rep::Lift = Lift()) where {T, MT <: SectionManifold{T}}
    name = nameof(MT)
    _check_section_eltype(Y)
    rep.retraction isa Geodesic && rep.retraction.algorithm isa ProjectedSkew &&
        throw(ArgumentError(
            "`ProjectedSkew` needs a skew-symmetric lift, and that of `$name` is not; use " *
            "`Geodesic()` or `Cayley()`"))
    backend = _geo_backend(Y)
    if Y isa SymplecticStiefelManifold && !(backend isa CPU)
        throw(ArgumentError(
            "the section of `$name` is computed on the host; move the start there from $backend, " *
            "or use `Ambient()`, which needs no section"))
    end
    N, n = _lift_size(Y)
    ws = RetractionWorkspace(backend, T, N, n, rep.retraction)
    lift() = _lift_vector(backend, MT, T, N, n)
    scaled = lift()
    SectionGeometry{MT, T, typeof(rep.retraction), typeof(ws.unit), typeof(scaled)}(
        rep.retraction, ws, _backend_zeros(backend, T, n, n), scaled, lift(), lift())
end

function geometry(::BiorthogonalManifold, ::Ambient)
    throw(ArgumentError("`BiorthogonalManifold` has no `Ambient` representation; use `Lift()`"))
end
geometry(Y::SectionManifold, ::RepresentationPerLeaf) = geometry(Y, Lift())

function _lift_vector(
        backend, ::Type{<:SymplecticStiefelManifold}, ::Type{T}, N::Int, n::Int) where {T}
    # the three blocks for `k = n/2` hold `k² + k(k + 1) = n(n + 1)/2` numbers
    v = _backend_zeros(backend, T, n * (n + 1) ÷ 2 + (N - n) * n)
    LiftVector(v, SymplecticLieAlgHorMatrix(v, N, n))
end
function _lift_vector(
        backend, ::Type{<:BiorthogonalManifold}, ::Type{T}, N::Int, n::Int) where {T}
    v = _backend_zeros(backend, T, n^2 + 2 * (N - n) * n)
    LiftVector(v, BiorthogonalLieAlgHorMatrix(v, N, n))
end

_manifold_size(geo::SectionGeometry{<:BiorthogonalManifold}) = (geo.ws.N, 2 * geo.ws.n)

# Whether the geometry is or contains a `SectionGeometry`.
_has_section_leaf(_) = false
_has_section_leaf(::SectionGeometry) = true
function _has_section_leaf(geo::TreeGeometry{<:Any, <:NamedTuple{K}}) where {K}
    _tree_fold(|, false, _has_section_leaf, Val(K), geo.leaves)
end

## Points

# `𝕁` and `𝕀` have all singular values 1, so a matrix without full rank has a drift of at least 1, and a
# drift below 1 is enough for a section and for the metric.
function _check_section_point(
        geo::Union{SectionGeometry, SymplecticAmbientGeometry}, Y::SectionManifold)
    all(isfinite, Y.A) || return nothing
    d = drift(geo, Y)
    d < 1 || throw(ArgumentError(
        "the matrix is no point of `$(nameof(typeof(Y)))`: it has the drift $d from the manifold, " *
        "and a solve needs one below 1; start from a point of the manifold, such as one of `rand`"))
    nothing
end
function _check_point(
        geo::Union{SectionGeometry{<:SymplecticStiefelManifold}, SymplecticAmbientGeometry},
        Y::SymplecticStiefelManifold)
    _check_section_point(geo, Y)
end
function _check_point(
        geo::SectionGeometry{<:BiorthogonalManifold}, Y::BiorthogonalManifold)
    _check_section_point(geo, Y)
end

# The section of `Y`, which is `NaN` where `Y` is not finite.
function _complete_section(geo::SectionGeometry{MT, T}, Y, rng::AbstractRNG) where {MT, T}
    _check_point(geo, Y)
    (; N, n) = geo.ws
    λ = similar(Y.A, N, Y isa BiorthogonalManifold ? 2 * (N - n) : N - n)
    all(isfinite, Y.A) ? copyto!(λ, global_section(rng, Y)) : fill!(λ, T(NaN))
end

function _section_point(geo::SectionGeometry{MT, T}, Y, rng::AbstractRNG) where {MT, T}
    size(Y) == _manifold_size(geo) || throw(DimensionMismatch(
        "point of size $(size(Y)) does not match geometry size $(_manifold_size(geo))"))
    Y_owned = _wrap_manifold(Y, copy(Y.A))
    _global_section_unchecked(Y_owned, _complete_section(geo, Y_owned, rng))
end
function point(geo::SectionGeometry{<:SymplecticStiefelManifold, T},
        Y::SymplecticStiefelManifold{T},
        rng::AbstractRNG = Random.default_rng()) where {T}
    _section_point(geo, Y, rng)
end
function point(geo::SectionGeometry{<:BiorthogonalManifold, T},
        Y::BiorthogonalManifold{T},
        rng::AbstractRNG = Random.default_rng()) where {T}
    _section_point(geo, Y, rng)
end

# The section of a point is never tested for validity: the round-off of many steps is no edit, and a new
# section would change the coordinates that the moments of a method are in.
function _refresh_point_changed!!(pt::GlobalSection, geo::SectionGeometry, rng::AbstractRNG, ref)
    ref !== nothing && pt.Y.A == ref.Y.A && pt.λ == ref.λ && return false
    copyto!(pt.λ, _complete_section(geo, pt.Y, rng))
    true
end

function _reset_section_point!!(
        pt::GlobalSection, geo::SectionGeometry, x::SectionManifold, rng::AbstractRNG, ref)
    copyto!(pt.Y.A, x.A)
    _refresh_point_changed!!(pt, geo, rng, ref)
    pt
end
function _reset_point!!(pt::GlobalSection{T, <:SymplecticStiefelManifold},
        geo::SectionGeometry{<:SymplecticStiefelManifold, T},
        x::SymplecticStiefelManifold{T}, rng::AbstractRNG, ref) where {T}
    _reset_section_point!!(pt, geo, x, rng, ref)
end
function _reset_point!!(pt::GlobalSection{T, <:BiorthogonalManifold},
        geo::SectionGeometry{<:BiorthogonalManifold, T},
        x::BiorthogonalManifold{T}, rng::AbstractRNG, ref) where {T}
    _reset_section_point!!(pt, geo, x, rng, ref)
end

function drift(geo::SectionGeometry{<:SymplecticStiefelManifold, T},
        U::SymplecticStiefelManifold) where {T}
    mul!(geo.S, U.A', _poisson_mul(U.A))
    k = geo.ws.n ÷ 2
    @views begin
        geo.S[1:k, (k + 1):(2k)] .-= geo.ws.unit[1:k, 1:k]
        geo.S[(k + 1):(2k), 1:k] .+= geo.ws.unit[1:k, 1:k]
    end
    T(norm(geo.S))
end
function drift(geo::SectionGeometry{<:BiorthogonalManifold, T},
        Y::BiorthogonalManifold) where {T}
    Φ, Ψ = _biorthogonal_halves(Y)
    mul!(geo.S, Ψ', Φ)
    geo.S .-= geo.ws.unit
    T(norm(geo.S))
end
drift(geo::SectionGeometry, x::GlobalSection) = drift(geo, x.Y)

# A trial that left the manifold is refused like one that is not finite, whose drift is not finite. Its
# section no longer completes it, and a fixed step can otherwise go on along a diverging drift.
function _finite_point(geo::SectionGeometry, pt::GlobalSection)
    all(isfinite, pt.λ) && drift(geo, pt) < 1
end

# The projection of `U` and of its section. `U⁺λ = 0` holds for the section of a point, and the second
# pass removes the rounding error of the first.
function _reorthonormalize_plan(
        ::SectionGeometry{<:SymplecticStiefelManifold}, pt::GlobalSection)
    U = _symplectic_iteration(pt.Y.A)
    U === nothing && return nothing
    Û = _symplectic_dual!(similar(U), U)
    λ₁ = pt.λ - U * (Û' * pt.λ)
    λ₂ = _symplectic_iteration(λ₁ - U * (Û' * λ₁))
    λ₂ === nothing && return nothing
    (U, λ₂)
end

## Gradient, derivative and inner product

function gradient_rep!!(ξ::LiftVector, geo::SectionGeometry{MT, T}, x::GlobalSection, G) where {
        MT, T}
    check_gradient(geo, x, G)
    # the decompositions in `rgrad` throw for a Gram matrix that is not finite
    isfinite(sum(abs2, x.Y.A)) || return (fill!(ξ.v, T(NaN)); ξ)
    global_rep!(ξ.D, x, rgrad(x.Y, G))
    ξ
end

# `⟨d, B⟩ = ⟨G, λ(Y)BE⟩` for every lift `B`. It takes the Euclidean gradient and solves no system with the
# metric, so it keeps its accuracy at an ill-conditioned point.
function _derivative_rep!!(
        geo::SectionGeometry{<:SymplecticStiefelManifold}, x::GlobalSection, G)
    check_gradient(geo, x, G)
    d = geo.grad_tmp
    _hamiltonian_derivative!(d.D, mul!(geo.S, x.Y.A', G))
    mul!(d.D.B, x.λ', G)
    d
end
function _derivative_rep!!(geo::SectionGeometry{<:BiorthogonalManifold}, x::GlobalSection, G)
    check_gradient(geo, x, G)
    gradient_rep!(geo.grad_tmp.D, x, G)
    geo.grad_tmp
end

# A Euclidean gradient whose derivative form is `c`: `⟨G, λ(Y)BE⟩ = ⟨c, B⟩` for every lift `B`. A
# symplectic `c` leaves the block `X₂₂` of `X` free, and an off-diagonal entry of a symmetric block of a
# lift is stored once and occurs twice, so `X` holds half of it.
function _euclidean_covector(x::GlobalSection, c::SymplecticLieAlgHorMatrix)
    function symmetric(S)
        M = Matrix(S)
        (M .+ LinearAlgebra.Diagonal(LinearAlgebra.diag(M))) ./ 2
    end
    X = vcat(hcat(c.A₁, symmetric(c.B₁)), hcat(symmetric(c.C₁), zero(c.A₁)))
    _poisson_mul(x.Y.A * _poisson_tmul(X) .+ x.λ * _poisson_tmul(Matrix(c.B)))
end
function _euclidean_covector(x::GlobalSection, c::BiorthogonalLieAlgHorMatrix)
    _, Ψ = _biorthogonal_halves(x.Y)
    K, K̃ = _biorthogonal_halves(x.λ)
    hcat(Ψ * c.A .+ K̃ * c.B, .-(K * transpose(c.C)))
end

# `M⁻¹c` for the matrix `M` of the metric at `x` in the coordinates of a lift: the tangent vector whose
# inner product with every lift is the dot product of the coordinates with those of `c`. It is the
# gradient of the metric for the derivative `c`, so it needs no linear solver. The result is in the
# scratch tangent of `geo`, or is `c` itself where `M` is the identity.
_metric_inverse!!(geo, x, c) = c
function _metric_inverse!!(geo::SectionGeometry, x::GlobalSection, c::LiftVector)
    gradient_rep!!(geo.grad_tmp, geo, x, _euclidean_covector(x, c.D))
end
function _metric_inverse!!(geo::TreeGeometry{<:Any, <:NamedTuple{K}}, x, c) where {K}
    _tree_map(_metric_inverse!!, Val(K), geo.leaves, _check_tree_container(Val(K), x), c)
end

function inner(::SectionGeometry{MT, T}, x::GlobalSection, ξ::LiftVector,
        η::LiftVector) where {MT, T}
    Δ₁ = _section_tangent(x, ξ.D)
    T(_metric_inner(x.Y, Δ₁, ξ === η ? Δ₁ : _section_tangent(x, η.D)))
end

function riemannian_norm(::SectionGeometry, x::GlobalSection, ξ::LiftVector)
    _metric_norm!(x.Y, _section_tangent(x, ξ.D))
end

# The norm of the tangent vector `Δ` at a point, for both representations. It overwrites `Δ`, which it
# divides by the largest entry first, so that no square overflows or underflows.
function _metric_norm!(::BiorthogonalManifold, Δ::AbstractMatrix{T}) where {T}
    isempty(Δ) && return zero(T)
    m = T(maximum(abs, Δ))
    iszero(m) && return m
    Δ ./= m
    s = T(dot(Δ, Δ))
    s > 0 ? m * sqrt(s) : T(NaN)
end

# Scales `Δ` by its largest entry and `E = ΔR⁻¹` by its norm before squaring so that a small singular value
# of `U` near `1/√floatmax(T)` does not overflow `dot(E, E)` while the Riemannian norm fits in `T`. Where the
# condition number of `U` is near `1/√eps(T)`, the Cholesky factor can be so inaccurate that `1 - ‖F‖²/2`
# is not positive, and then the norm is `NaN`, as where the factorisation fails.
function _metric_norm!(U::SymplecticStiefelManifold, Δ::AbstractMatrix{T}) where {T}
    isempty(Δ) && return zero(T)
    m = T(maximum(abs, Δ))
    iszero(m) && return m
    isfinite(m) || return T(NaN)
    Δ ./= m
    C = _gram_factor(U)
    issuccess(C) || return T(NaN)
    E = _divide_by_factor(Δ, C.U)
    nE = T(norm(E))
    (isfinite(nE) && nE > 0) || return iszero(nE) ? zero(T) : T(NaN)
    E ./= nE
    F = C.L \ Array(_poisson_tmul(U.A)' * E)
    r = T(norm(F))
    s = one(T) - r^2 / 2
    s > 0 ? (nE >= 1 ? m * (nE * sqrt(s)) : (m * nE) * sqrt(s)) : T(NaN)
end

# The metrics of the two manifolds. That of `SymplecticStiefelManifold` is
# `tr(P(Δ₁ᵀΔ₂ - ½(Δ₁ᵀX)P(XᵀΔ₂)))` with `P = (UᵀU)⁻¹` and `X = 𝕁ᵀU`. With the Cholesky factor
# `UᵀU = RᵀR` and `E = ΔR⁻¹` it is `⟨E₁, E₂⟩ - ½⟨R⁻ᵀXᵀE₁, R⁻ᵀXᵀE₂⟩`. A factorisation that fails
# gives `NaN`. It is computed on the host, as are the solves with the small matrices.
_metric_inner(::BiorthogonalManifold, Δ₁, Δ₂) = dot(Δ₁, Δ₂)
function _metric_inner(U::SymplecticStiefelManifold, Δ₁, Δ₂)
    C = _gram_factor(U)
    issuccess(C) || return eltype(Δ₁)(NaN)
    X = _poisson_tmul(U.A)
    function factors(Δ)
        E = _divide_by_factor(Δ, C.U)
        (E, C.L \ Array(X' * E))
    end
    E₁, F₁ = factors(Δ₁)
    E₂, F₂ = Δ₁ === Δ₂ ? (E₁, F₁) : factors(Δ₂)
    dot(E₁, E₂) - dot(F₁, F₂) / 2
end

# The Cholesky factorisation of `UᵀU`, on the host also for a `U` on a device.
function _gram_factor(U::SymplecticStiefelManifold)
    cholesky(Symmetric(Array(U.A' * U.A)); check = false)
end

# `ΔR⁻¹` for a triangular `R` on the host. A `Δ` on a device is multiplied there by a copy of `R⁻¹`.
_divide_by_factor(Δ::Array, R) = Δ / R
function _divide_by_factor(Δ::AbstractMatrix, R)
    Δ * copyto!(similar(Δ, size(R)...), Matrix(inv(R)))
end

keeps_inner(::SectionGeometry) = false

## Retraction, slope and step bound

# The frame `[Φ K]` moves by `g` and the dual frame `[Ψ K̃]` by `g⁻ᵀ`.
function _retract_section!(
        y::GlobalSection, geo::SectionGeometry{<:BiorthogonalManifold}, x::GlobalSection)
    (; ws, retraction, scaled) = geo
    N, n = ws.N, ws.n
    Φ₀, Ψ₀ = _biorthogonal_halves(x.Y)
    K₀, K̃₀ = _biorthogonal_halves(x.λ)
    Φ, Ψ = _biorthogonal_halves(y.Y)
    K, K̃ = _biorthogonal_halves(y.λ)

    g = ws.retracted
    _checked_retraction_matrix!(ws, retraction, scaled.D) || return false
    @views _move_frame!(Φ, K, ws, Φ₀, K₀, g[1:n, :], g[(n + 1):N, :])
    _checked_inverse_matrix!(ws, retraction, scaled) || return false
    @views _move_frame!(
        Ψ, K̃, ws, Ψ₀, K̃₀, transpose(g[:, 1:n]), transpose(g[:, (n + 1):N]))
    true
end

# The inverse of the group element of the lift `B`, in `ws.retracted`, or `false` where it is not finite.
# For `Cayley` and `Geodesic` it is the element of `-B`.
function _checked_inverse_matrix!(ws::RetractionWorkspace, R::Union{Cayley, Geodesic},
        B::LiftVector)
    B.v .*= -1
    _checked_retraction_matrix!(ws, R, B.D)
end
function _checked_inverse_matrix!(ws::RetractionWorkspace, R::AbstractRetraction, B::LiftVector)
    _inverse_retraction_matrix!(ws, R, B.D)
    all(isfinite, ws.retracted)
end

# The differential of the Cayley transform is `X(𝕀 - a²X²)⁻¹` for the lift `X = B̂B̄ᵗ` and `a = α/2`,
# which is `B̂(𝕀 - (aG)²)⁻¹B̄ᵗ` with `G = B̄ᵗB̂`. The horizontal part needs its first `n` rows too, and
# not only its first `n` columns.
function _checked_differential!(D::BiorthogonalLieAlgHorMatrix, ws::RetractionWorkspace{T},
        ::Cayley, B::BiorthogonalLieAlgHorMatrix, α) where {T}
    N, n = ws.N, ws.n
    lift_factors!(ws, B)
    aG = (T(α) / 2) .* (ws.B̄ᵗ * ws.B̂)
    copyto!(ws.M, ws.𝕀_small2)
    mul!(ws.M, aG, aG, -one(T), one(T))
    F = LinearAlgebra.lu!(ws.M; check = false)
    issuccess(F) || return false
    mul!(ws.product, ws.B̂, LinearAlgebra.ldiv!(F, copy(ws.B̄ᵗ)))
    @views begin
        D.A .= ws.product[1:n, 1:n]
        D.B .= ws.product[(n + 1):N, 1:n]
        D.C .= ws.product[1:n, (n + 1):N]
    end
    true
end

# `1/ρ(ξ)` for the spectral radius `ρ` of the lift. The Cayley transform has its first pole at twice this
# step or later. The nonzero eigenvalues of `B̂B̄ᵗ` are those of the small matrix `B̄ᵗB̂`. For a nilpotent
# lift `ρ` is zero and the bound is `Inf` in exact arithmetic. Where such a lift is not triangular, its
# computed eigenvalues can be rounding errors, and the bound is then large and finite.
function αmax(geo::SectionGeometry{MT, T}, x, ξ::LiftVector) where {MT, T}
    (; ws, scaled) = geo
    m = T(maximum(abs, ξ.v))
    (isfinite(m) && m > 0) || return T(Inf)
    scaled.v .= ξ.v ./ m
    lift_factors!(ws, scaled.D)
    ρ = T(maximum(abs, LinearAlgebra.eigvals(Array(ws.B̄ᵗ * ws.B̂))))
    inv(ρ) / m
end
