# First-order methods on the solve core: `MomentumMethod`, `Adam`, `ScalarMomentAdam`,
# `AdamWithEuclideanDecay`, and `FactoredStiefelAdam`.

## Shared tangent and tree helpers

function _zero_tangent!!(v::AbstractArray, ::Union{EuclideanGeometry, AmbientGeometry})
    fill!(v, zero(eltype(v)))
    v
end
function _zero_tangent!!(v::LiftVector, ::LiftGeometry)
    fill!(v.v, zero(eltype(v.v)))
    v
end
function _zero_tangent!!(v, geo::TreeGeometry{<:Any, <:NamedTuple{K}}) where {K}
    v_nt = _check_tree_container(Val(K), v)
    _tree_foreach(_zero_tangent!!, Val(K), v_nt, geo.leaves)
    v
end

_similar_tangent(v::AbstractArray) = similar(v)
function _similar_tangent(v::LiftVector{T, VT, <:StiefelLieAlgHorMatrix}) where {T, VT}
    buf = similar(v.v)
    LiftVector(buf, StiefelLieAlgHorMatrix(buf, v.D.N, v.D.n))
end
function _similar_tangent(v::LiftVector{T, VT, <:GrassmannLieAlgHorMatrix}) where {T, VT}
    buf = similar(v.v)
    LiftVector(buf, GrassmannLieAlgHorMatrix(reshape(buf, v.D.N - v.D.n, v.D.n), v.D.N, v.D.n))
end
function _similar_tangent(v::NamedTuple{K}) where {K}
    _tree_map(_similar_tangent, Val(K), v)
end

_copy_tangent!!(dest::AbstractArray, src::AbstractArray) = (copyto!(dest, src); dest)
_copy_tangent!!(dest::LiftVector, src::LiftVector) = (copyto!(dest.v, src.v); dest)
function _copy_tangent!!(dest::NamedTuple{K}, src::NamedTuple{K}) where {K}
    _tree_foreach(_copy_tangent!!, Val(K), dest, src)
    dest
end

_grad_rep_tmp!!(::EuclideanGeometry, pt, G) = G
function _grad_rep_tmp!!(geo::Union{LiftGeometry, AmbientGeometry, TreeGeometry}, pt, G)
    gradient_rep!!(geo.grad_tmp, geo, pt, G)
end

function _core_bias_weights(β::T, t::Int) where {T <: AbstractFloat}
    βt = β^t
    denom = one(T) - βt
    ((β - βt) / denom, (one(T) - β) / denom)
end

_start_has_manifold(::AbstractArray) = false
_start_has_manifold(::Manifold) = true
_start_has_manifold(ps::NetworkParameters) = _nt_has_manifold(params(ps))
function _nt_has_manifold(nt::NamedTuple)
    any(v -> v isa NamedTuple ? _nt_has_manifold(v) : _start_has_manifold(v), values(nt))
end

## `core_method`, `_method_representation`, and `_check_method_start`

function core_method(::Type{T}, method::MomentumMethod) where {T}
    ls = Adapt.adapt(ToEltype{T}(),
        method.linesearch === nothing ? GeometricSolvers.Backtracking(; expand = true) :
        method.linesearch)
    rep = _representation(method.representation)
    MomentumMethod{T}(method.α, ls, rep)
end

function core_method(::Type{T}, method::Adam) where {T}
    ls = Adapt.adapt(ToEltype{T}(),
        method.linesearch === nothing ? GeometricSolvers.Static(T(DEFAULT_LEARNING_RATE)) :
        method.linesearch)
    rep = _representation(method.representation)
    Adam{T}(method.β₁, method.β₂, method.δ, ls, rep)
end

function core_method(::Type{T}, method::ScalarMomentAdam) where {T}
    ls = Adapt.adapt(ToEltype{T}(),
        method.linesearch === nothing ? GeometricSolvers.Static(T(DEFAULT_LEARNING_RATE)) :
        method.linesearch)
    rep = method.representation === nothing ?
          Ambient(; transport = RotationTransport()) : method.representation
    ScalarMomentAdam{T}(
        method.β₁, method.β₂, method.δ, method.ambient_norm, method.α_max, ls, rep)
end

function core_method(::Type{T}, method::AdamWithEuclideanDecay) where {T}
    ls = Adapt.adapt(ToEltype{T}(),
        method.linesearch === nothing ? GeometricSolvers.Static(T(DEFAULT_LEARNING_RATE)) :
        method.linesearch)
    rep = _representation(method.representation)
    AdamWithEuclideanDecay{T}(method.β₁, method.β₂, method.δ, method.λ, ls, rep)
end

function core_method(::Type{T}, method::FactoredStiefelAdam) where {T}
    ls = Adapt.adapt(ToEltype{T}(),
        method.linesearch === nothing ? GeometricSolvers.Static(T(DEFAULT_LEARNING_RATE)) :
        method.linesearch)
    FactoredStiefelAdam{T}(
        method.β₁, method.β₂, method.δ, method.α_max, method.metric, method.transport, ls)
end

function _method_representation(method::Union{MomentumMethod, Adam, AdamWithEuclideanDecay})
    _representation(method.representation)
end
function _method_representation(method::ScalarMomentAdam)
    method.representation === nothing ? Ambient(; transport = RotationTransport()) :
    method.representation
end
function _method_representation(method::FactoredStiefelAdam)
    Ambient(; metric = method.metric, transport = method.transport)
end

function _check_method_start(method::Union{Adam, AdamWithEuclideanDecay}, x₀)
    if method.representation isa Ambient && _start_has_manifold(x₀)
        throw(ArgumentError(
            "`$(nameof(typeof(method)))` requires `Lift()` on manifolds (entrywise second " *
            "moments need lift coordinates), not `$(method.representation)`"))
    end
    nothing
end

function _check_method_start(::FactoredStiefelAdam, x₀)
    x₀ isa StiefelManifold || throw(ArgumentError(
        "`FactoredStiefelAdam` runs on `StiefelManifold` only, not `$(typeof(x₀))`"))
    nothing
end

## `MomentumMethod`

"""
    MomentumMethodState

Per-solve momentum state for [`MomentumMethod`](@ref) on the solve core, holding the tangent
momentum vector `p` in the geometry's representation.
"""
mutable struct MomentumMethodState{V}
    const p::V
    has_momentum::Bool
    restarted::Bool
end

function init_method_state(::MomentumMethod, geo, pt)
    MomentumMethodState(zero_vector(geo, pt), false, false)
end

function reset_method!!(state, ::MomentumMethod)
    ms = state.method_state
    _zero_tangent!!(ms.p, state.geo)
    ms.has_momentum = false
    ms.restarted = false
    state
end

function _alloc_method_state_like(ms::MomentumMethodState)
    MomentumMethodState(_similar_tangent(ms.p), ms.has_momentum, ms.restarted)
end

function _copy_method_state!!(dest::MomentumMethodState, src::MomentumMethodState)
    _copy_tangent!!(dest.p, src.p)
    dest.has_momentum = src.has_momentum
    dest.restarted = src.restarted
    dest
end

function direction!!(state, method::MomentumMethod)
    ms = state.method_state
    state.ξ = gradient_rep!!(state.ξ, state.geo, state.pt, state.g)
    state.ξ = axpby!!(state.ξ, state.geo, method.α, ms.p, one(state.f))
    state.ξ = scale!!(state.ξ, state.geo, -one(state.f))
    state
end

function accept!!(state, method::MomentumMethod, prob, p)
    (; geo, pt, ξ, g, f) = state
    result = GeometricSolvers.linesearch(method.linesearch, ObjectiveLine(state, prob, p),
        slope(geo, pt, ξ, zero(f), pt, g), f, one(f), αmax(geo, pt, ξ))
    if result.code === SUCCESS
        return take_step!!(state, method, prob, p, result.α, result.φ)
    end
    state.linesearch_failures += 1
    if result.evaluations > 0 && isfinite(result.φ) && result.φ ≤ f
        return take_step!!(state, method, prob, p, result.α, result.φ)
    end
    ms = state.method_state
    if !iszero(method.α) && (ms.has_momentum || !iszero(riemannian_norm(geo, pt, ms.p)))
        # Reset momentum to steepest descent and retry the line search along `-g_tan`.
        state.ξ = gradient_rep!!(state.ξ, geo, pt, g)
        state.ξ = scale!!(state.ξ, geo, -one(f))
        clear_trials!!(state)
        result = GeometricSolvers.linesearch(
            method.linesearch, ObjectiveLine(state, prob, p),
            slope(geo, pt, state.ξ, zero(f), pt, g), f, one(f), αmax(geo, pt, state.ξ))
        if result.code !== SUCCESS
            state.linesearch_failures += 1
            result.evaluations == 0 && return result.code
            isfinite(result.φ) || return NONFINITE
            result.φ ≤ f || return result.code
        end
        ms.restarted = true
        try
            return take_step!!(state, method, prob, p, result.α, result.φ)
        finally
            ms.restarted = false
        end
    end
    result.evaluations == 0 && return result.code
    isfinite(result.φ) || return NONFINITE
    result.code
end

function update_method!!(state, method::MomentumMethod, α, step, prev_pt, prev_g)
    ms = state.method_state
    g_tan = _grad_rep_tmp!!(state.geo, prev_pt, prev_g)
    if ms.restarted
        copy!!(ms.p, state.geo, g_tan)
        ms.restarted = false
    else
        axpby!!(ms.p, state.geo, one(state.f), g_tan, method.α)
    end
    transport!!(ms.p, state.geo, prev_pt, step, state.pt)
    ms.has_momentum = true
    state
end

## `Adam` and `AdamWithEuclideanDecay`

"""
    AdamMethodState

Per-solve bias-corrected first and second moment state shared by [`Adam`](@ref) and
[`AdamWithEuclideanDecay`](@ref) on the solve core.
"""
mutable struct AdamMethodState{V}
    const m₁::V
    const m₂::V
    t::Int
end

function init_method_state(::Union{Adam, AdamWithEuclideanDecay}, geo, pt)
    AdamMethodState(zero_vector(geo, pt), zero_vector(geo, pt), 0)
end

function reset_method!!(state, ::Union{Adam, AdamWithEuclideanDecay})
    ms = state.method_state
    _zero_tangent!!(ms.m₁, state.geo)
    _zero_tangent!!(ms.m₂, state.geo)
    ms.t = 0
    state
end

function _alloc_method_state_like(ms::AdamMethodState)
    AdamMethodState(_similar_tangent(ms.m₁), _similar_tangent(ms.m₂), ms.t)
end

function _copy_method_state!!(dest::AdamMethodState, src::AdamMethodState)
    _copy_tangent!!(dest.m₁, src.m₁)
    _copy_tangent!!(dest.m₂, src.m₂)
    dest.t = src.t
    dest
end

function _adam_dir_array!(ξ::AbstractArray, m₁::AbstractArray, m₂::AbstractArray,
        g::AbstractArray, c₁₁::T, c₁₂::T, c₂₁::T, c₂₂::T, δ::T) where {T}
    ξ .= .-((c₁₁ .* m₁ .+ c₁₂ .* g) ./ (sqrt.(c₂₁ .* m₂ .+ c₂₂ .* g .^ 2) .+ δ))
    ξ
end

function _adam_direction!!(ξ::AbstractArray, ::EuclideanGeometry, m₁::AbstractArray,
        m₂::AbstractArray, g::AbstractArray, c₁₁::T, c₁₂::T, c₂₁::T, c₂₂::T, δ::T) where {T}
    _adam_dir_array!(ξ, m₁, m₂, g, c₁₁, c₁₂, c₂₁, c₂₂, δ)
end
function _adam_direction!!(ξ::LiftVector, ::LiftGeometry, m₁::LiftVector, m₂::LiftVector,
        g::LiftVector, c₁₁::T, c₁₂::T, c₂₁::T, c₂₂::T, δ::T) where {T}
    _adam_dir_array!(ξ.v, m₁.v, m₂.v, g.v, c₁₁, c₁₂, c₂₁, c₂₂, δ)
    ξ
end
function _adam_direction!!(ξ, geo::TreeGeometry{<:Any, <:NamedTuple{K}}, m₁, m₂, g,
        c₁₁::T, c₁₂::T, c₂₁::T, c₂₂::T, δ::T) where {K, T}
    ξ_nt = _check_tree_container(Val(K), ξ)
    m₁_nt = _check_tree_container(Val(K), m₁)
    m₂_nt = _check_tree_container(Val(K), m₂)
    g_nt = _check_tree_container(Val(K), g)
    _tree_foreach(
        (ξᵢ, geoᵢ, m₁ᵢ, m₂ᵢ, gᵢ) -> _adam_direction!!(
            ξᵢ, geoᵢ, m₁ᵢ, m₂ᵢ, gᵢ, c₁₁, c₁₂, c₂₁, c₂₂, δ),
        Val(K), ξ_nt, geo.leaves, m₁_nt, m₂_nt, g_nt)
    ξ
end

function _adam_upd_array!(m₁::AbstractArray, m₂::AbstractArray, g::AbstractArray,
        c₁₁::T, c₁₂::T, c₂₁::T, c₂₂::T) where {T}
    m₁ .= c₁₁ .* m₁ .+ c₁₂ .* g
    m₂ .= c₂₁ .* m₂ .+ c₂₂ .* g .^ 2
    nothing
end

function _adam_update!!(m₁::AbstractArray, m₂::AbstractArray, ::EuclideanGeometry,
        g::AbstractArray, c₁₁::T, c₁₂::T, c₂₁::T, c₂₂::T) where {T}
    _adam_upd_array!(m₁, m₂, g, c₁₁, c₁₂, c₂₁, c₂₂)
end
function _adam_update!!(m₁::LiftVector, m₂::LiftVector, ::LiftGeometry, g::LiftVector,
        c₁₁::T, c₁₂::T, c₂₁::T, c₂₂::T) where {T}
    _adam_upd_array!(m₁.v, m₂.v, g.v, c₁₁, c₁₂, c₂₁, c₂₂)
end
function _adam_update!!(m₁, m₂, geo::TreeGeometry{<:Any, <:NamedTuple{K}}, g,
        c₁₁::T, c₁₂::T, c₂₁::T, c₂₂::T) where {K, T}
    m₁_nt = _check_tree_container(Val(K), m₁)
    m₂_nt = _check_tree_container(Val(K), m₂)
    g_nt = _check_tree_container(Val(K), g)
    _tree_foreach(
        (m₁ᵢ, m₂ᵢ, geoᵢ, gᵢ) -> _adam_update!!(m₁ᵢ, m₂ᵢ, geoᵢ, gᵢ, c₁₁, c₁₂, c₂₁, c₂₂),
        Val(K), m₁_nt, m₂_nt, geo.leaves, g_nt)
    nothing
end

function _apply_euclidean_decay!!(ξ::AbstractArray, ::EuclideanGeometry, pt::AbstractArray, λ)
    ξ .-= λ .* pt
    ξ
end
_apply_euclidean_decay!!(ξ::LiftVector, ::LiftGeometry, pt, λ) = ξ
function _apply_euclidean_decay!!(
        ξ, geo::TreeGeometry{<:Any, <:NamedTuple{K}}, pt, λ) where {K}
    ξ_nt = _check_tree_container(Val(K), ξ)
    pt_nt = _check_tree_container(Val(K), pt)
    _tree_foreach(
        (ξᵢ, geoᵢ, ptᵢ) -> _apply_euclidean_decay!!(ξᵢ, geoᵢ, ptᵢ, λ),
        Val(K), ξ_nt, geo.leaves, pt_nt)
    ξ
end

function direction!!(state, method::Adam)
    ms = state.method_state
    t = ms.t + 1
    c₁₁, c₁₂ = _core_bias_weights(method.β₁, t)
    c₂₁, c₂₂ = _core_bias_weights(method.β₂, t)
    g_tan = _grad_rep_tmp!!(state.geo, state.pt, state.g)
    _adam_direction!!(state.ξ, state.geo, ms.m₁, ms.m₂, g_tan, c₁₁, c₁₂, c₂₁, c₂₂, method.δ)
    state
end

function direction!!(state, method::AdamWithEuclideanDecay)
    ms = state.method_state
    t = ms.t + 1
    c₁₁, c₁₂ = _core_bias_weights(method.β₁, t)
    c₂₁, c₂₂ = _core_bias_weights(method.β₂, t)
    g_tan = _grad_rep_tmp!!(state.geo, state.pt, state.g)
    _adam_direction!!(state.ξ, state.geo, ms.m₁, ms.m₂, g_tan, c₁₁, c₁₂, c₂₁, c₂₂, method.δ)
    _apply_euclidean_decay!!(state.ξ, state.geo, state.pt, method.λ)
    state
end

function update_method!!(state, method::Union{Adam, AdamWithEuclideanDecay},
        α, step, prev_pt, prev_g)
    ms = state.method_state
    t = ms.t + 1
    c₁₁, c₁₂ = _core_bias_weights(method.β₁, t)
    c₂₁, c₂₂ = _core_bias_weights(method.β₂, t)
    g_tan = _grad_rep_tmp!!(state.geo, prev_pt, prev_g)
    _adam_update!!(ms.m₁, ms.m₂, state.geo, g_tan, c₁₁, c₁₂, c₂₁, c₂₂)
    ms.t = t
    state
end

## `ScalarMomentAdam`

"""
    ScalarMomentAdamMethodState

Per-solve state for [`ScalarMomentAdam`](@ref) on the solve core: bias-corrected tangent first
moment `m₁`, scalar second moment `m₂`, and step counter `t`.
"""
mutable struct ScalarMomentAdamMethodState{T <: AbstractFloat, V}
    const m₁::V
    m₂::T
    t::Int
end

function init_method_state(::ScalarMomentAdam, geo, pt)
    T = _geo_eltype(geo)
    ScalarMomentAdamMethodState(zero_vector(geo, pt), zero(T), 0)
end

function reset_method!!(state, ::ScalarMomentAdam)
    ms = state.method_state
    _zero_tangent!!(ms.m₁, state.geo)
    ms.m₂ = zero(ms.m₂)
    ms.t = 0
    state
end

function _alloc_method_state_like(ms::ScalarMomentAdamMethodState)
    ScalarMomentAdamMethodState(_similar_tangent(ms.m₁), ms.m₂, ms.t)
end

function _copy_method_state!!(
        dest::ScalarMomentAdamMethodState, src::ScalarMomentAdamMethodState)
    _copy_tangent!!(dest.m₁, src.m₁)
    dest.m₂ = src.m₂
    dest.t = src.t
    dest
end

function _squared_euclidean_norm(::EuclideanGeometry{T}, G::AbstractArray) where {T}
    T(sum(abs2, G))
end
function _squared_euclidean_norm(
        ::Union{LiftGeometry{<:Any, T}, AmbientGeometry{<:Any, T}},
        G::AbstractMatrix) where {T}
    T(sum(abs2, G))
end
function _squared_euclidean_norm(geo::TreeGeometry{T, <:NamedTuple{K}}, G) where {T, K}
    G_nt = _check_tree_container(Val(K), G)
    _tree_fold(+, zero(T), _squared_euclidean_norm, Val(K), geo.leaves, G_nt)
end

function _method_αmax(state, method::ScalarMomentAdam{T, T}) where {T}
    n = riemannian_norm(state.geo, state.pt, state.ξ)
    denom = n + method.δ
    (isfinite(n) && denom > zero(T)) ? method.α_max / denom : typemax(T)
end

function direction!!(state, method::ScalarMomentAdam{T}) where {T}
    ms = state.method_state
    t = ms.t + 1
    c₁₁, c₁₂ = _core_bias_weights(method.β₁, t)
    c₂₁, c₂₂ = _core_bias_weights(method.β₂, t)
    state.ξ = gradient_rep!!(state.ξ, state.geo, state.pt, state.g)
    r = method.ambient_norm ? zero(T) : riemannian_norm(state.geo, state.pt, state.ξ)
    s = method.ambient_norm ? _squared_euclidean_norm(state.geo, state.g) : r * r
    m₂_new = c₂₁ * ms.m₂ + c₂₂ * s
    denom = sqrt(m₂_new + method.δ)
    if iszero(denom) && iszero(ms.m₂) && iszero(method.δ) && !method.ambient_norm &&
       r > zero(T)
        denom = sqrt(c₂₂) * r
    end
    state.ξ = axpby!!(state.ξ, state.geo, c₁₁, ms.m₁, c₁₂)
    if iszero(denom)
        _zero_tangent!!(state.ξ, state.geo)
    else
        state.ξ = scale!!(state.ξ, state.geo, -one(T) / denom)
    end
    state
end

function update_method!!(
        state, method::ScalarMomentAdam{T}, α, step, prev_pt, prev_g) where {T}
    ms = state.method_state
    t = ms.t + 1
    c₁₁, c₁₂ = _core_bias_weights(method.β₁, t)
    c₂₁, c₂₂ = _core_bias_weights(method.β₂, t)
    g_tan = _grad_rep_tmp!!(state.geo, prev_pt, prev_g)
    s = if method.ambient_norm
        _squared_euclidean_norm(state.geo, prev_g)
    else
        r = riemannian_norm(state.geo, prev_pt, g_tan)
        r * r
    end
    axpby!!(ms.m₁, state.geo, c₁₂, g_tan, c₁₁)
    ms.m₂ = c₂₁ * ms.m₂ + c₂₂ * s
    transport!!(ms.m₁, state.geo, prev_pt, step, state.pt)
    ms.t = t
    state
end

## `FactoredStiefelAdam`

"""
    FactoredStiefelAdamMethodState

Per-solve state for [`FactoredStiefelAdam`](@ref) on the solve core: split vertical skew-symmetric
first moment `A₁` (`k × k`), horizontal first moment `K₁` (`M × k`, `YᵀK₁ = 0`), vertical second
moment `V_W` (`k × k`), horizontal second moment `v_K` (`k`), preallocated scratch buffers, and step
counter `t`. Total storage is `O(M·k + k²)` with no [`GlobalSection`](@ref).
"""
mutable struct FactoredStiefelAdamMethodState{
    T <: AbstractFloat, AT <: AbstractMatrix{T}, ST <: AbstractMatrix{T},
    VT <: AbstractVector{T}}
    const A₁::ST
    const K₁::AT
    const V_W::ST
    const v_K::VT
    const S::ST
    const A::ST
    const Ã::ST
    const K::AT
    const n²::VT
    const d::VT
    const A₁_tmp::ST
    const V_W_tmp::ST
    const v_K_tmp::VT
    t::Int
end

function init_method_state(
        ::FactoredStiefelAdam, geo::AmbientGeometry{<:StiefelManifold, T},
        pt::StiefelManifold{T}) where {T}
    M, k = size(pt)
    backend = _geo_backend(pt)
    small() = _geo_zeros(backend, T, k, k)
    mat() = _geo_zeros(backend, T, M, k)
    veck() = _geo_zeros(backend, T, k)
    A₁ = small()
    K₁ = mat()
    V_W = small()
    v_K = veck()
    FactoredStiefelAdamMethodState{T, typeof(K₁), typeof(A₁), typeof(v_K)}(
        A₁, K₁, V_W, v_K, small(), small(), small(), mat(), veck(), veck(),
        small(), small(), veck(), 0)
end

function reset_method!!(state, ::FactoredStiefelAdam)
    ms = state.method_state
    T = eltype(ms.A₁)
    fill!(ms.A₁, zero(T))
    fill!(ms.K₁, zero(T))
    fill!(ms.V_W, zero(T))
    fill!(ms.v_K, zero(T))
    ms.t = 0
    state
end

function _alloc_method_state_like(ms::FactoredStiefelAdamMethodState{
        T, AT, ST, VT}) where {
        T, AT, ST, VT}
    FactoredStiefelAdamMethodState{T, AT, ST, VT}(
        similar(ms.A₁), similar(ms.K₁), similar(ms.V_W), similar(ms.v_K),
        similar(ms.S), similar(ms.A), similar(ms.Ã), similar(ms.K),
        similar(ms.n²), similar(ms.d), similar(ms.A₁_tmp), similar(ms.V_W_tmp),
        similar(ms.v_K_tmp), ms.t)
end

function _copy_method_state!!(
        dest::FactoredStiefelAdamMethodState, src::FactoredStiefelAdamMethodState)
    copyto!(dest.A₁, src.A₁)
    copyto!(dest.K₁, src.K₁)
    copyto!(dest.V_W, src.V_W)
    copyto!(dest.v_K, src.v_K)
    dest.t = src.t
    dest
end

function _factored_grad_parts!(A, K, S, Y::StiefelManifold{T}, G, metric) where {T}
    mul!(S, Y.A', G)
    A .= (S .- S') .* _vertical_weight(metric, T)
    copyto!(K, G)
    _horizontal_part!(K, S, Y.A)
    nothing
end

function _method_αmax(state, method::FactoredStiefelAdam{T}) where {T}
    n² = sum(abs2, state.ξ)
    n = floatmin(n²) ≤ n² < typemax(T) ? sqrt(n²) : T(norm(state.ξ))
    denom = n + method.δ
    (isfinite(n) && denom > zero(T)) ? method.α_max / denom : typemax(T)
end

function direction!!(state, method::FactoredStiefelAdam{T}) where {T}
    ms = state.method_state
    t = ms.t + 1
    c₁₁, c₁₂ = _core_bias_weights(method.β₁, t)
    c₂₁, c₂₂ = _core_bias_weights(method.β₂, t)
    Y = state.pt
    _factored_grad_parts!(ms.A, ms.K, ms.S, Y, state.g, method.metric)
    ms.V_W_tmp .= c₂₁ .* ms.V_W .+ c₂₂ .* ms.A .^ 2
    sum!(abs2, transpose(ms.n²), ms.K)
    ms.v_K_tmp .= c₂₁ .* ms.v_K .+ c₂₂ .* ms.n²
    ε = sqrt(eps(T)) * sqrt(sum(ms.V_W_tmp) + sum(ms.v_K_tmp))
    ms.A₁_tmp .= c₁₁ .* ms.A₁ .+ c₁₂ .* ms.A
    ms.Ã .= ms.A₁_tmp ./ (sqrt.(ms.V_W_tmp) .+ method.δ .+ ε)
    ms.d .= inv.(sqrt.(ms.v_K_tmp) .+ method.δ .+ ε)
    state.ξ .= (c₁₁ .* ms.K₁ .+ c₁₂ .* ms.K) .* transpose(ms.d)
    mul!(state.ξ, Y.A, ms.Ã, one(T), one(T))
    state.ξ .*= -one(T)
    state
end

function update_method!!(state, method::FactoredStiefelAdam{T}, α, step::AmbientStep,
        prev_pt::StiefelManifold{T}, prev_g) where {T}
    ms = state.method_state
    t = ms.t + 1
    c₁₁, c₁₂ = _core_bias_weights(method.β₁, t)
    c₂₁, c₂₂ = _core_bias_weights(method.β₂, t)
    _factored_grad_parts!(ms.A, ms.K, ms.S, prev_pt, prev_g, method.metric)
    ms.V_W .= c₂₁ .* ms.V_W .+ c₂₂ .* ms.A .^ 2
    sum!(abs2, transpose(ms.n²), ms.K)
    ms.v_K .= c₂₁ .* ms.v_K .+ c₂₂ .* ms.n²
    ms.A₁ .= c₁₁ .* ms.A₁ .+ c₁₂ .* ms.A
    ms.K₁ .= c₁₁ .* ms.K₁ .+ c₁₂ .* ms.K
    if method.transport isa RotationTransport
        # `Cay(W(Δ))(Y A₁) = Y_new A₁`, so the vertical skew-symmetric factor is invariant.
        copyto!(ms.S, ms.A₁)
        ms.A₁ .= (ms.S .- ms.S') ./ 2
        _rotation_transport!(ms.K₁, state.geo.ws, step.F, ms.K₁)
    else
        mul!(ms.A, state.pt.A', prev_pt.A)
        _transport_vertical!(ms.A₁, ms.S, ms.A, method.transport)
        _transport_horizontal!(
            ms.K₁, state.pt, prev_pt, step.Δ, method.transport, state.geo.ws)
    end
    mul!(ms.S, state.pt.A', ms.K₁)
    _horizontal_part!(ms.K₁, ms.S, state.pt.A)
    ms.t = t
    state
end
