# Quasi-Newton methods on the solve core: `BFGS`, `DFP` and `LBFGS`.

## `core_method`, `_method_representation`, and `_check_own_start`

function _method_representation(method::QuasiNewtonOptimizerMethod)
    _representation(method.representation)
end

_default_search(::Union{BFGS, LBFGS}) = GeometricSolvers.StrongWolfe(; approximate = true)
# With `c₂ = 0.9` a step that is much too short meets the curvature condition, and the directions of
# `DFP` are often too short.
_default_search(::DFP) = GeometricSolvers.StrongWolfe(; c₂ = 0.1, approximate = true)

function _core_options(::Type{T}, method) where {T}
    (; linesearch = _adapt_linesearch(T, method.linesearch, _default_search(method)),
        representation = _method_representation(method))
end
core_method(::Type{T}, method::BFGS) where {T} = BFGS(; _core_options(T, method)...)
core_method(::Type{T}, method::DFP) where {T} = DFP(; _core_options(T, method)...)
function core_method(::Type{T}, method::LBFGS) where {T}
    LBFGS(; memory = method.memory, initial = method.initial, _core_options(T, method)...)
end

_is_plain_array(x₀) = x₀ isa AbstractArray && !(x₀ isa Manifold)

_check_preconditioner(::Nothing, method, x₀) = nothing
function _check_preconditioner(_, method, x₀)
    method isa LBFGS || throw(ArgumentError(
        "`preconditioner` needs the method `LBFGS`, not `$(nameof(typeof(method)))`"))
    _is_plain_array(x₀) || throw(ArgumentError(
        "`preconditioner` needs a plain array start, not a $(nameof(typeof(x₀)))"))
    nothing
end
function _check_section_method(method::QuasiNewtonOptimizerMethod, name)
    method.representation isa Ambient && throw(ArgumentError(
        "`$(nameof(typeof(method)))` on `$name` requires `Lift()`, not " *
        "`$(method.representation)`"))
    nothing
end
function _check_own_start(method::Union{BFGS, DFP}, x₀)
    if method.representation isa Ambient && _start_has_manifold(x₀)
        throw(ArgumentError(
            "`$(nameof(typeof(method)))` requires `Lift()` on manifolds (its dense matrix needs " *
            "lift coordinates), not `$(method.representation)`"))
    end
    nothing
end

## Flat coordinates

# The intrinsic coordinates of a tangent vector as one flat vector: the entries of an array, the free
# entries of a lift, and those of the leaves of a tree one after the other. The Euclidean inner product
# of two flat vectors is `inner` of the tangent vectors, except on a `SectionGeometry`.
_coordinates(v::AbstractArray) = v
_coordinates(v::LiftVector) = v.v

_tangent_length(v) = length(_coordinates(v))
function _tangent_length(v::NamedTuple{K}) where {K}
    _tree_fold(+, 0, _tangent_length, Val(K), v)
end

# Copy between a tangent vector and the entries of `w` after the first `offset`, and return the offset
# behind them.
function _pack!(w, offset::Int, v)
    c = _coordinates(v)
    copyto!(w, offset + 1, c, 1, length(c))
    offset + length(c)
end
function _pack!(w, offset::Int, v::NamedTuple{K}) where {K}
    _tree_fold((o, vᵢ) -> _pack!(w, o, vᵢ), offset, identity, Val(K), v)
end
function _unpack!(v, w, offset::Int)
    c = _coordinates(v)
    copyto!(c, 1, w, offset + 1, length(c))
    offset + length(c)
end
function _unpack!(v::NamedTuple{K}, w, offset::Int) where {K}
    _tree_fold((o, vᵢ) -> _unpack!(vᵢ, w, o), offset, identity, Val(K), v)
end

_same_tangent(v, w) = _coordinates(v) == _coordinates(w)
function _same_tangent(v::NamedTuple{K}, w::NamedTuple{K}) where {K}
    _tree_fold(&, true, _same_tangent, Val(K), v, w)
end

## Derivatives and tangent vectors

# A secant pair is a step `s`, which is a tangent vector, and a difference `y` of derivatives, which
# `_derivative_rep!!` gives. The approximate inverse Hessian maps a derivative to a tangent vector, and
# `M⁻¹` of the metric does too. On a `SectionGeometry`, `M` is not the identity. Everywhere else a
# derivative is the gradient itself, and the functions of this section reduce to `inner`, to
# `riemannian_norm` and to the identity.

# `⟨y, v⟩` of a derivative and a tangent vector at `pt`, in either order.
_pairing(geo, pt, y, v) = inner(geo, pt, y, v)
_pairing(::SectionGeometry, pt, y::LiftVector, v::LiftVector) = dot(y.v, v.v)
function _pairing(geo::TreeGeometry{T, <:NamedTuple{K}}, pt, y, v) where {T, K}
    _tree_fold(
        +, zero(T), _pairing, Val(K), geo.leaves, _check_tree_container(Val(K), pt), y, v)
end

# The norm `√⟨y, M⁻¹y⟩` of a derivative `y` at `pt`, or `NaN` where its square is not positive.
# On a `SectionGeometry`, `y` is scaled by an exact power of two first so that intermediate squaring
# neither overflows nor underflows while keeping every normal mantissa bit unchanged.
_derivative_norm(geo, pt, y) = riemannian_norm(geo, pt, y)
function _derivative_norm(
        geo::SectionGeometry{MT, T}, pt::GlobalSection, y::LiftVector) where {MT, T}
    isempty(y.v) && return zero(T)
    m = T(maximum(abs, y.v))
    (iszero(m) || !isfinite(m)) && return m
    e = clamp(exponent(m), exponent(floatmin(T)), -exponent(floatmin(T)))
    geo.scaled.v .= y.v .* ldexp(one(T), -e)
    square = _pairing(geo, pt, geo.scaled, _metric_inverse!!(geo, pt, geo.scaled))
    square > 0 ? T(ldexp(sqrt(square), e)) : T(NaN)
end
function _derivative_norm(geo::TreeGeometry{T, <:NamedTuple{K}}, pt, y) where {T, K}
    _tree_fold((acc, r) -> T(hypot(acc, r)), zero(T), _derivative_norm, Val(K),
        geo.leaves, _check_tree_container(Val(K), pt), y)
end

# Write the matrix `M⁻¹` at `pt` into `Q`. It has one block per leaf, and only that of a
# `SectionGeometry` is not the identity: its columns are `M⁻¹` of the unit derivatives.
function _set_metric_inverse!(Q, geo, pt)
    _set_identity!(Q)
    _set_metric_inverse_block!(Q, 0, geo, pt, zero_vector(geo, pt))
    Q
end
_set_metric_inverse_block!(Q, offset::Int, geo, pt, e) = offset + _tangent_length(e)
function _set_metric_inverse_block!(Q, offset::Int, geo::SectionGeometry, pt, e::LiftVector)
    d = length(e.v)
    block = similar(Q, d, d)
    for j in 1:d
        fill!(e.v, zero(eltype(Q)))
        view(e.v, j:j) .= one(eltype(Q))
        view(block, :, j) .= _metric_inverse!!(geo, pt, e).v
    end
    range = (offset + 1):(offset + d)
    view(Q, range, range) .= (block .+ transpose(block)) ./ 2
    offset + d
end
function _set_metric_inverse_block!(
        Q, offset::Int, geo::TreeGeometry{<:Any, <:NamedTuple{K}}, pt, e) where {K}
    _tree_fold(
        (o, (geoᵢ, ptᵢ, eᵢ)) -> _set_metric_inverse_block!(Q, o, geoᵢ, ptᵢ, eᵢ), offset,
        tuple, Val(K), geo.leaves, _check_tree_container(Val(K), pt), e)
end

## What the three methods share

# Whether a secant pair has enough positive curvature, from `⟨s, y⟩`, `‖s‖` and `‖y‖`. A `NaN` fails.
_usable_curvature(sy::T, ns::T, ny::T) where {T} = sy > T(CURVATURE_TOLERANCE) * ns * ny

function _steepest_direction!!(state)
    state.ξ = gradient_rep!!(state.ξ, state.geo, state.pt, state.g)
    state.ξ = scale!!(state.ξ, state.geo, -one(state.f))
    state.method_state.steepest = true
    state
end

# A pair couples all leaves, so a changed frame of one leaf empties the memory.
function _invalidate_method_frame!!(state, method::QuasiNewtonOptimizerMethod, changed)
    _any_changed(changed) ? reset_method!!(state, method) : state
end

function _search(state, method, prob, p)
    (; geo, pt, ξ, g, f) = state
    (; linesearch) = method
    line = ObjectiveLine(state, prob, p)
    d₀ = slope(geo, pt, ξ, zero(f), pt, g)
    α, ceiling = _first_trial(linesearch, line, d₀, αmax(geo, pt, ξ))
    GeometricSolvers.linesearch(linesearch, line, d₀, f, α, ceiling)
end

# The first trial step of the search along `line` with the slope `d₀`, and the ceiling of the search. With
# `α₀ = 1`, or the smallest ceiling where that is below 1, the step is the first of `α₀`, `α₀/10`, …,
# `1e-10 α₀` whose value is finite, or the last of them, which the search judges. A shortened step has the
# ceiling `5α`, half of the last step without a finite value. The state holds the record of the trial, so
# the search does not evaluate it again.
_first_trial(::GeometricSolvers.Static, line, d₀, ceiling) = (one(d₀), ceiling)
function _first_trial(linesearch, line, d₀::T, ceiling) where {T}
    α = min(one(T), ceiling, _own_ceiling(linesearch, T))
    # a search refuses any other slope and evaluates nothing
    isfinite(d₀) && d₀ < 0 || return α, ceiling
    shortened = false
    for _ in 1:10
        isfinite(_first_value(linesearch, line, α)) && break
        α *= T(0.1)
        shortened = true
    end
    # after a shortening `5α` is at most half of `ceiling`
    α, shortened ? 5 * α : ceiling
end

_own_ceiling(_, ::Type{T}) where {T} = T(Inf)
function _own_ceiling(
        ls::Union{GeometricSolvers.StrongWolfe, GeometricSolvers.Bisection}, ::Type)
    ls.αmax
end

# `Backtracking` reads values alone. The other searches read the slope too, and a combined function
# gives both in one call.
_first_value(_, line, α) = first(GeometricSolvers.φφ′(line, α))
_first_value(::GeometricSolvers.Backtracking, line, α) = GeometricSolvers.φ(line, α)

# A failed search along another direction than `-g` is evidence against the memory, so the step empties
# it and searches along `-g`.
function accept!!(state, method::QuasiNewtonOptimizerMethod, prob, p)
    result = _search(state, method, prob, p)
    if result.code !== SUCCESS && !state.method_state.steepest
        state.linesearch_failures += 1
        reset_method!!(state, method)
        _steepest_direction!!(state)
        clear_trials!!(state)
        result = _search(state, method, prob, p)
    end
    if result.code !== SUCCESS
        state.linesearch_failures += 1
        lowers = result.evaluations > 0 && isfinite(result.φ) && result.φ ≤ state.f
        (result.code === STALLED || !lowers) && return _ls_failure_code(result, state.f)
    end
    take_step!!(state, method, prob, p, result.α, result.φ)
end

## `BFGS` and `DFP`

"""
    DenseMethodState

Per-solve state of [`BFGS`](@ref) and [`DFP`](@ref) on the solve core: the approximate inverse Hessian
`Q`, a `d × d` matrix in the `d` intrinsic coordinates of the iterate, and three vectors of length `d`
for the update. `steepest` says whether the current direction is the negative gradient. `scale_due` says
that `Q = I` replaced a matrix whose direction round-off can decide, and that the next pair in use
scales it.

`fresh` says that no pair is in use. Only an iterate with a leaf on a
[`SymplecticStiefelManifold`](@ref) or a [`BiorthogonalManifold`](@ref) reads it: `Q` starts there from
the inverse ``M^{-1}`` of the metric, which the first pair in use forms, and until then the direction is
the negative gradient.
"""
mutable struct DenseMethodState{MT <: AbstractMatrix, VT <: AbstractVector}
    const Q::MT
    const s::VT
    const y::VT
    const Qy::VT
    steepest::Bool
    scale_due::Bool
    fresh::Bool
end

function _set_identity!(Q)
    fill!(Q, zero(eltype(Q)))
    view(Q, LinearAlgebra.diagind(Q)) .= one(eltype(Q))
    Q
end

function init_method_state(::Union{BFGS, DFP}, geo, pt)
    T = _geo_eltype(geo)
    d = _tangent_length(zero_vector(geo, pt))
    backend = _geo_leaf_backend(geo, _point_view(geo, pt))
    flat() = _backend_zeros(backend, T, d)
    DenseMethodState(
        _set_identity!(_backend_zeros(backend, T, d, d)), flat(), flat(), flat(), true, false, true)
end

function reset_method!!(state, ::Union{BFGS, DFP})
    _set_identity!(state.method_state.Q)
    state.method_state.scale_due = false
    state.method_state.fresh = true
    state
end

function _alloc_method_state_like(ms::DenseMethodState)
    DenseMethodState(similar(ms.Q), similar(ms.s), similar(ms.y), similar(ms.Qy),
        ms.steepest, ms.scale_due, ms.fresh)
end
function _copy_method_state!!(dest::DenseMethodState, src::DenseMethodState)
    copyto!(dest.Q, src.Q)
    dest.steepest = src.steepest
    dest.scale_due = src.scale_due
    dest.fresh = src.fresh
    dest
end

# In exact arithmetic the updates keep `Q` positive definite. Round-off can give it a negative eigenvalue
# where its entries differ by more than the precision, and later updates can keep that eigenvalue. Below
# the bound of the test the round-off of the entries of `Q` hides the sign of `yᵀQy`, so the step
# replaces a matrix whose direction round-off can decide. A zero gradient meets the bound and keeps `Q`,
# and a `NaN` fails it. The matrix `I` has no relation to the scale of the objective, so the next pair in
# use scales it. On an iterate with a `SectionGeometry`, `M⁻¹` takes the place of `I`.
function direction!!(state, method::Union{BFGS, DFP})
    (; Q, s, y, Qy) = ms = state.method_state
    sec = _has_section_leaf(state.geo)
    sec && ms.fresh && return _steepest_direction!!(state)
    _pack!(y, 0, _derivative_rep!!(state.geo, state.pt, state.g))
    ny = norm(y)
    nQ = norm(Q)
    if iszero(ny)
        if !isfinite(nQ)
            reset_method!!(state, method)
            ms.scale_due = true
            return _steepest_direction!!(state)
        end
        fill!(Qy, zero(eltype(Q)))
        _unpack!(state.ξ, Qy, 0)
        ms.steepest = true
        return state
    end
    # Scale `y` to unit norm so `yᵀQy` and `‖y‖²` neither underflow to `±0` nor overflow.
    if isfinite(ny) && isfinite(nQ)
        s .= y ./ ny
        mul!(Qy, Q, s)
        sQy = dot(s, Qy)
    else
        sQy = eltype(Q)(NaN)
    end
    if !(isfinite(sQy) && sQy > 0 && sQy ≥ eps(eltype(Q)) * nQ)
        reset_method!!(state, method)
        ms.scale_due = true
        return _steepest_direction!!(state)
    end
    # the negative gradient is `-M⁻¹y` on a `SectionGeometry`, and no comparison with `y` shows it
    ms.steepest = !sec && s == Qy
    Qy .*= ny
    _unpack!(state.ξ, Qy, 0)
    state.ξ = scale!!(state.ξ, state.geo, -one(state.f))
    state
end

function update_method!!(state, method::Union{BFGS, DFP}, α, step, prev_pt, prev_g)
    (; geo, pt) = state
    (; Q, s, y, Qy) = ms = state.method_state
    # The coordinates of a lift do not change along the step, so the two derivatives subtract.
    _pack!(Qy, 0, _derivative_rep!!(geo, prev_pt, prev_g))
    _pack!(y, 0, _derivative_rep!!(geo, pt, state.g))
    y .-= Qy
    _pack!(s, 0, state.ξ)
    s .*= α
    sy = dot(s, y)
    _has_section_leaf(geo) &&
        return _update_section_method!!(state, method, α, sy, prev_pt, prev_g)
    ns, ny = norm(s), norm(y)
    _usable_curvature(sy, ns, ny) || return state
    if ms.scale_due
        # the scale of `LBFGS`
        Q .*= (sy / ny) / ny
        ms.scale_due = false
    end
    mul!(Qy, Q, y)
    _update_inverse!(method, Q, s, y, Qy, sy)
    state
end

# The update with the pair in `s` and `y` where the geometry holds a `SectionGeometry`. A pair that is not
# used empties the memory. The first pair in use forms `M⁻¹` at the start `prev_pt` of its step, where the
# direction was the negative gradient.
function _update_section_method!!(state, method, α, sy, prev_pt, prev_g)
    (; geo, pt) = state
    (; Q, s, y, Qy) = ms = state.method_state
    ns = α * riemannian_norm(geo, pt, state.ξ)
    y_tan = zero_vector(geo, pt)
    _unpack!(y_tan, y, 0)
    usable = _usable_curvature(sy, ns, _derivative_norm(geo, pt, y_tan)) &&
             _is_cautious(sy, ns, _riemannian_gradient_norm(geo, prev_pt, prev_g))
    usable || return reset_method!!(state, method)
    if ms.fresh
        _set_metric_inverse!(Q, geo, prev_pt)
        yQy = dot(y, mul!(Qy, Q, y))
        isfinite(yQy) && yQy > 0 || return reset_method!!(state, method)
        if ms.scale_due
            θ = sy / yQy
            Q .*= θ
            Qy .*= θ
        end
        ms.scale_due = false
        ms.fresh = false
    else
        mul!(Qy, Q, y)
    end
    _update_inverse!(method, Q, s, y, Qy, sy)
    state
end

# Each sum is symmetric in its two indices, so `Q` stays symmetric.
function _update_inverse!(::BFGS, Q, s, y, Qy, sy)
    c = one(sy) + dot(y, Qy) / sy
    Q .-= (s .* Qy' .+ Qy .* s' .- c .* (s .* s')) ./ sy
    Q
end
function _update_inverse!(::DFP, Q, s, y, Qy, sy)
    yQy = dot(y, Qy)
    yQy > 0 || return Q
    Q .+= (s .* s') ./ sy .- (Qy .* Qy') ./ yQy
    Q
end

## `LBFGS`

"""
    LimitedMethodState

Per-solve state of [`LBFGS`](@ref) on the solve core. `S` and `Y` are a ring of `memory + 1` tangent
vectors each: `npairs` secant pairs that end at the index `newest`, and a free slot for the pair of the
next step. `ρ` holds the ``1/\\langle{}s_i, y_i\\rangle``, with 0 for a pair without effect at the
current point, `a` the coefficients of the first loop, and `γ` the scale of the initial matrix of a
solve without a preconditioner. `steepest` says whether the current direction is the negative gradient.

`base` is the point whose metric gives the initial matrix ``\\gamma{}M^{-1}`` with `initial = :bfgs`: the
start of the step that gave the first pair after the memory was last empty. It is `nothing` with
`initial = :scaled`, which takes the metric at the iterate, and where ``M = I``.
"""
mutable struct LimitedMethodState{T <: AbstractFloat, V, P}
    const S::Vector{V}
    const Y::Vector{V}
    const ρ::Vector{T}
    const a::Vector{T}
    base::P
    γ::T
    newest::Int
    npairs::Int
    steepest::Bool
end

function init_method_state(method::LBFGS, geo, pt)
    T = _geo_eltype(geo)
    m = method.memory + 1
    vectors() = [zero_vector(geo, pt) for _ in 1:m]
    base = method.initial === :bfgs && _has_section_leaf(geo) ? _alloc_point_like(geo, pt) :
           nothing
    LimitedMethodState(
        vectors(), vectors(), zeros(T, m), zeros(T, m), base, one(T), m, 0, true)
end

function reset_method!!(state, ::LBFGS)
    # without a pair `γ` has no effect, and the next pair sets it
    state.method_state.npairs = 0
    state
end

# Only a step with a re-orthonormalisation copies the state. A copy shares `base`, because
# `update_method!!` replaces that point and never writes into it.
function _alloc_method_state_like(ms::LimitedMethodState)
    LimitedMethodState(map(_similar_tangent, ms.S), map(_similar_tangent, ms.Y),
        similar(ms.ρ), similar(ms.a), ms.base, ms.γ, ms.newest, ms.npairs, ms.steepest)
end
function _copy_method_state!!(dest::LimitedMethodState, src::LimitedMethodState)
    foreach(_copy_tangent!!, dest.S, src.S)
    foreach(_copy_tangent!!, dest.Y, src.Y)
    copyto!(dest.ρ, src.ρ)
    dest.base = src.base
    dest.γ = src.γ
    dest.newest = src.newest
    dest.npairs = src.npairs
    dest.steepest = src.steepest
    dest
end

# The index of the pair `i` steps before the newest one.
_pair_index(ms, i) = mod1(ms.newest - i, length(ms.S))

"""
    refresh!(P, x, p)

Update the preconditioner `P` of a solve in place at the iterate `x`, with the parameters `p` of the
solve. The default method does nothing. Define a method for the type of `P`:

```julia
GeometricOptimizers.refresh!(P::MyPreconditioner, x, p) = …
```

The solver calls it once per step, before it builds the direction, and never at a trial point of the
line search. The method decides whether it changes `P`. The solver ignores what it returns. `x` is the
iterate of the solver, so the method reads it and does not change it. [`LBFGS`](@ref) keeps its secant
pairs after a refresh, because they do not depend on `P`.

`GeometricSolvers.refresh!(P, prob, x, Fx, p)` is another function, for the preconditioners of linear
solvers. The solver of an [`OptimizationProblem`](@ref) does not call a method of it.
"""
refresh!(P, x, p) = nothing

# A preconditioner that is not positive definite, or whose inverse is not finite, fails this.
_is_positive(a) = a > 0 && isfinite(a)

# Replace the vector `q` in `state.ξ` by `H₀q`, and return whether `H₀` is usable. Without a
# preconditioner `H₀ = γI`, and with `P` it is `γP⁻¹` with the scale of the newest pair in the metric of
# `P⁻¹`. The products with `q = 0` say nothing about `P`. Each product has one factor of unit norm, because
# `yᵀP⁻¹y` and `qᵀH₀q` can underflow to 0 or overflow for a usable `P`.
function _initial_inverse!!(state, method::LBFGS)
    (; geo, pt, preconditioner) = state
    ms = state.method_state
    if preconditioner === nothing
        state.ξ = scale!!(state.ξ, geo, ms.γ)
        return true
    end
    (; P, z) = preconditioner
    γ = one(ms.γ)
    if method.initial === :scaled && ms.npairs > 0
        s, y = ms.S[ms.newest], ms.Y[ms.newest]
        ny = riemannian_norm(geo, pt, y)
        LinearAlgebra.ldiv!(z, P, y)
        z ./= ny
        yz = inner(geo, pt, y, z)
        γ = (inner(geo, pt, s, y) / ny) / yz
        _is_positive(yz) && _is_positive(γ) || return false
    end
    iszero(state.ξ) && return true
    LinearAlgebra.ldiv!(z, P, state.ξ)
    z = scale!!(z, geo, γ)
    state.ξ ./= riemannian_norm(geo, pt, state.ξ)
    _is_positive(inner(geo, pt, state.ξ, z)) || return false
    state.ξ = copy!!(state.ξ, geo, z)
    true
end

# The two-loop recursion on the gradient, in `state.ξ`.
function direction!!(state, method::LBFGS)
    ms = state.method_state
    ms.npairs == 0 && state.preconditioner === nothing &&
        return _steepest_direction!!(state)
    (; geo, pt) = state
    (; S, Y, ρ, a, base, γ) = ms
    sec = _has_section_leaf(geo)
    state.ξ = copy!!(state.ξ, geo, _derivative_rep!!(geo, pt, state.g))
    for i in 0:(ms.npairs - 1)
        j = _pair_index(ms, i)
        a[j] = ρ[j] * _pairing(geo, pt, S[j], state.ξ)
        state.ξ = axpby!!(state.ξ, geo, -a[j], Y[j], one(γ))
    end
    if sec
        state.ξ = copy!!(
            state.ξ, geo, _metric_inverse!!(geo, base === nothing ? pt : base, state.ξ))
    end
    if !_initial_inverse!!(state, method)
        state.preconditioner.failures += 1
        return _steepest_direction!!(state)
    end
    for i in (ms.npairs - 1):-1:0
        j = _pair_index(ms, i)
        b = ρ[j] * _pairing(geo, pt, Y[j], state.ξ)
        state.ξ = axpby!!(state.ξ, geo, a[j] - b, S[j], one(γ))
    end
    d = _derivative_rep!!(geo, pt, state.g)
    _pairing(geo, pt, d, state.ξ) > 0 || return _steepest_direction!!(state)
    ms.steepest = !sec && _same_tangent(d, state.ξ)
    state.ξ = scale!!(state.ξ, geo, -one(γ))
    state
end

function update_method!!(state, method::LBFGS, α, step, prev_pt, prev_g)
    (; geo, pt) = state
    ms = state.method_state
    (; S, Y, ρ) = ms
    sec = _has_section_leaf(geo)
    isometric = keeps_inner(geo)
    for i in 0:(ms.npairs - 1)
        j = _pair_index(ms, i)
        S[j] = transport!!(S[j], geo, prev_pt, step, pt)
        Y[j] = transport!!(Y[j], geo, prev_pt, step, pt)
        # the transport of a lift keeps the coordinates, and with them the pairing of `s` and `y`
        (isometric || sec) && continue
        sy, _, _, usable = _pair_curvature(geo, pt, S[j], Y[j])
        ρ[j] = usable ? inv(sy) : zero(sy)
    end
    # the pair of this step, in the free slot behind the newest one
    j = _pair_index(ms, -1)
    S[j] = scale!!(copy!!(S[j], geo, state.ξ), geo, α)
    Y[j] = copy!!(Y[j], geo, _derivative_rep!!(geo, prev_pt, prev_g))
    S[j] = transport!!(S[j], geo, prev_pt, step, pt)
    Y[j] = transport!!(Y[j], geo, prev_pt, step, pt)
    Y[j] = axpby!!(Y[j], geo, one(α), _derivative_rep!!(geo, pt, state.g), -one(α))
    sy, ns, ny, usable = _pair_curvature(geo, pt, S[j], Y[j])
    usable = usable && (isometric ||
              _is_cautious(sy, ns, _riemannian_gradient_norm(geo, prev_pt, prev_g)))
    # a pair that is not used empties the memory on a `SectionGeometry` and leaves it elsewhere
    usable || return sec ? reset_method!!(state, method) : state
    if ms.npairs == 0 && ms.base !== nothing
        ms.base = copy_point!!(_alloc_point_like(geo, prev_pt), geo, prev_pt)
    end
    ρ[j] = inv(sy)
    ms.newest = j
    ms.npairs = min(ms.npairs + 1, method.memory)
    if method.initial === :scaled
        ms.γ = (sy / ny) / ny
    end
    state
end

# `⟨s, y⟩`, `‖s‖`, `‖y‖` at `pt`, and whether the pair passes the curvature test there.
function _pair_curvature(geo, pt, s, y)
    sy = _pairing(geo, pt, s, y)
    ns = riemannian_norm(geo, pt, s)
    ny = _derivative_norm(geo, pt, y)
    sy, ns, ny, _usable_curvature(sy, ns, ny)
end

const CAUTIOUS_TOLERANCE = 1.0e-4

# The cautious test `⟨s, y⟩ / ‖s‖² ≥ ε ‖grad f(x_k)‖` of a new pair, where `gnorm` is the norm of the
# gradient at the start of the step.
function _is_cautious(sy::T, ns::T, gnorm::T) where {T}
    (sy / ns) / ns ≥ T(CAUTIOUS_TOLERANCE) * gnorm
end
