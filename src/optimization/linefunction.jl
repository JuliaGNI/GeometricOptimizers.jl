# The state of a solve, the counted evaluations of its problem, and the objective along a direction as
# the line function of a search of GeometricSolvers.

# What is known at one step length `α` along the current direction. `α = NaN` marks an empty record,
# because no step length equals it.
mutable struct TrialRecord{T, X}
    α::T
    f::T
    slope::T
    has_f::Bool
    has_g::Bool
    g::X
end
function TrialRecord(::Type{T}, g) where {T}
    TrialRecord(T(NaN), T(NaN), T(NaN), false, false, g)
end

# Compute a concrete dummy step value for `geo` so `OptimizationState` binds the concrete
# `y_step` type parameter `ST` across CPU, `Metal`, and parameter trees without abstract fields.
_dummy_step(::EuclideanGeometry) = nothing
_dummy_step(::AbstractLiftGeometry) = nothing
_dummy_step(geo::AmbientGeometry) = AmbientStep(geo.scaled, _placeholder_factor!(geo))
function _dummy_step(geo::TreeGeometry{<:Any, <:NamedTuple{K}}) where {K}
    _tree_map(_dummy_step, Val(K), geo.leaves)
end

# The preconditioner `P` of the caller, the buffer `z` for its products, and the number of steps at which
# `P` was not usable. A solve without a preconditioner holds `nothing` in its place.
mutable struct PreconditionerState{P, V}
    const P::P
    const z::V
    failures::Int
end

_preconditioner_failures(::Nothing) = 0
_preconditioner_failures(pc::PreconditionerState) = pc.failures
_reset_preconditioner!(::Nothing) = nothing
_reset_preconditioner!(pc::PreconditionerState) = (pc.failures = 0; nothing)
_refresh_preconditioner!(::Nothing, x, p) = nothing
_refresh_preconditioner!(pc::PreconditionerState, x, p) = (refresh!(pc.P, x, p); nothing)

"""
    OptimizationState(geo, pt, ad, method_state = nothing;
        preconditioner = nothing, gradient_norm = nothing)

What a solve carries from step to step: the user-facing iterate view `x` backed by the internal
geometry point `pt`, with its value `f` and Euclidean gradient `g`, which are valid where `held` is
`true`; `needs_refresh`, which is `true` while a point refresh is pending; the tangent direction
`ξ`; the geometry buffer object `geo`; the method-specific state `method_state`, with `prev_pt`, a copy
of the point it belongs to, which shows a change of `x` by the caller (both are `nothing` for a method
without state); the `preconditioner` of the caller with its buffer and its count of failures, or `nothing`;
the caller's `gradient_norm`, or `nothing`; the counters; the reference values of the stop tests; and the
average `merit` of the values of the iterates with its `weight`, which a non-monotone line search compares its
trials with. They are the ``C`` and the ``Q`` of Zhang and Hager, and `merit` is `f` for a monotone search.
`gnorm` is the norm of the gradient that the stop test reads. `ad` is the preparation of an automatic
gradient, or `nothing`.

The two [`TrialRecord`](@ref GeometricOptimizers.trial!!)s, the trial point `y` (with its
user-facing view `y_x`), reached with the step `yα` and retraction factors `y_step`, belong to the
line function. An accepted trial becomes the new triple by an exchange of its gradient with `g`, so
`g` is read from the state after each step and never kept.
"""
mutable struct OptimizationState{T, X, PT, G, V, GEO, D, ST, PPT, MS, PC, GN}
    const x::X
    const pt::PT
    f::T
    g::G
    gnorm::T
    held::Bool
    needs_refresh::Bool
    ξ::V
    y::PT
    const y_x::X
    yα::T
    y_step::Union{Nothing, ST}
    const prev_pt::PPT
    last::TrialRecord{T, G}
    best::TrialRecord{T, G}
    const geo::GEO
    const ad::D
    method_state::MS
    const preconditioner::PC
    const gradient_norm::GN
    iterations::Int
    f_calls::Int
    g_calls::Int
    hvp_calls::Int
    linesearch_failures::Int
    stepnorm::T
    measure::T
    reference::T
    smallest::T
    stalls::Int
    merit::T
    weight::T
end

function OptimizationState(geo, pt, ad, method_state = nothing;
        preconditioner = nothing, gradient_norm = nothing)
    T = _geo_eltype(geo)
    nan = T(NaN)
    x = _point_view(geo, pt)
    y = _alloc_point_like(geo, pt)
    y_x = _point_view(geo, y)
    prev_pt = method_state === nothing ? nothing :
              copy_point!!(_alloc_point_like(geo, pt), geo, pt)
    ST = typeof(_dummy_step(geo))
    g = _euclidean_gradient(geo, x)
    ξ = zero_vector(geo, pt)
    pc = preconditioner === nothing ? nothing :
         PreconditionerState(preconditioner, zero_vector(geo, pt), 0)
    OptimizationState{
        T, typeof(x), typeof(pt), typeof(g), typeof(ξ), typeof(geo), typeof(ad), ST,
        typeof(prev_pt), typeof(method_state), typeof(pc), typeof(gradient_norm)}(
        x, pt, nan, g, nan, false, false, ξ, y, y_x, nan, nothing, prev_pt,
        TrialRecord(T, _euclidean_gradient(geo, x)),
        TrialRecord(T, _euclidean_gradient(geo, x)),
        geo, ad, method_state, pc, gradient_norm, 0, 0, 0, 0, 0, zero(T), nan, nan, nan, 0,
        nan, one(T))
end

# The value that a line search compares its trials with. An average below `f` does not count, so that a step
# that keeps `f` passes.
_reference(state) = max(state.f, state.merit)

## Counted evaluations

# Each request is counted before the call, so that one that throws is counted too.
function value_at(state, prob, y, p)
    state.f_calls += 1
    objective(prob, y, p)
end

# Write the gradient at `y` into `g`, and return the value where the call gives it, else `nothing`.
function gradient_at!!(g, state, prob, y, p)
    prob.gradient === nothing && return both_at!!(g, state, prob, y, p)
    state.g_calls += 1
    gradient!!(g, prob, y, p, state.ad)
    nothing
end

# Write the gradient at `y` into `g`, and return the value.
function both_at!!(g, state, prob, y, p)
    if prob.value_and_gradient === nothing
        f = value_at(state, prob, y, p)
        gradient_at!!(g, state, prob, y, p)
        return f
    end
    state.f_calls += 1
    state.g_calls += 1
    value_and_gradient!!(g, prob, y, p)
end

# The norm of the Euclidean gradient `g` at `pt` that the stop test reads: the one of the geometry, or
# the caller's. A gradient that is not finite has a norm that is not finite, whatever the caller's says.
function _stop_norm(state, pt, g)
    gnorm = _riemannian_gradient_norm(state.geo, pt, g)
    state.gradient_norm === nothing || !isfinite(gnorm) ? gnorm :
    _caller_norm(state.gradient_norm, g, gnorm)
end
function _caller_norm(gradient_norm, g, ::T) where {T}
    value = gradient_norm(g)
    value < 0 && throw(ArgumentError(
        "`gradient_norm` returned $value, and a norm is not negative"))
    convert(T, value)::T
end

## The trials along one direction

# Forget the trials of the last direction.
function clear_trials!!(state)
    state.last.α = state.best.α = state.yα = oftype(state.yα, NaN)
    state.y_step = nothing
    state
end

"""
    trial!!(state, α, slopes)

The record of the trial at the step `α` along the current direction, an empty one where there is none.

A search returns its last trial, the lower end of its bracket, or no trial. The state therefore keeps two
records: that of the last trial, and that of the best one before it with a gradient. For a search that
asks for slopes alone, `slopes = true`, the best one is the last with a finite negative slope, as
`Bisection` returns the lower end of its bracket. For every other search it is the one with the lowest
value, and the later one of two equal values.

`StrongWolfe` can go back to the lower end of its bracket after a trial whose value equals that one
within its rounding error has replaced the record. The step then has no record and is evaluated again.
"""
function trial!!(state, α, slopes)
    state.last.α == α && return state.last
    state.best.α == α && return state.best
    if _is_best(state.last, state.best, slopes)
        state.last, state.best = state.best, state.last
    end
    trial = state.last
    trial.α = α
    trial.has_f = trial.has_g = false
    trial
end

function _is_best(last, best, slopes)
    # a record with a gradient has a value, which is finite or `Inf`
    isnan(last.α) || !last.has_g ? false :
    slopes ? isfinite(last.slope) && last.slope < 0 :
    isnan(best.α) || last.f ≤ best.f
end

# The point at the step of `trial`, returned as the user-facing iterate view `state.y_x`.
function trial_point!!(state, trial)
    if state.yα != trial.α
        y_new, step = retract!!(state.y, state.geo, state.pt, state.ξ, trial.α)
        if y_new !== state.y
            state.y = y_new
            solution!!(state.y_x, state.geo, state.y)
        end
        state.yα = trial.α
        state.y_step = step
    end
    state.y_x
end

# A value that is not finite is recorded as `Inf`, so that no search takes `-Inf` for a decrease.
_record_value!!(trial, ::Nothing) = trial
function _record_value!!(trial, f)
    trial.f = isfinite(f) ? f : oftype(trial.f, Inf)
    trial.has_f = true
    trial
end

# Beside a value that is not finite the slope is recorded as `NaN`, so that no search takes such a step
# for a descending one.
function _record_slope!!(state, trial)
    trial.has_g = true
    trial.slope = isfinite(trial.f) ?
                  slope(state.geo, state.pt, state.ξ, trial.α, state.y, trial.g) :
                  oftype(trial.slope, NaN)
end

# Complete `trial` with its gradient and, where it has none, its value.
function complete!!(state, trial, prob, p)
    trial.has_g && return trial
    y = trial_point!!(state, trial)
    f = trial.has_f ? gradient_at!!(trial.g, state, prob, y, p) :
        both_at!!(trial.g, state, prob, y, p)
    _record_value!!(trial, f)
    _record_slope!!(state, trial)
    trial
end

"""
    ObjectiveLine(state, prob, p)

The objective of `prob` along the direction of `state`, as a line function of GeometricSolvers. It
evaluates the value and the gradient at most once per step length, except at a step whose record
[`GeometricOptimizers.trial!!`](@ref) has replaced, and keeps in `state` what
[`GeometricOptimizers.take_step!!`](@ref) needs at the step that the search returns. At a step whose
value is not finite the value is `Inf` and the slope is `NaN`.
"""
struct ObjectiveLine{S, P, Q}
    state::S
    prob::P
    p::Q
end

function GeometricSolvers.φ(line::ObjectiveLine, α)
    (; state, prob, p) = line
    trial = trial!!(state, α, false)
    trial.has_f && return trial.f
    _record_value!!(trial, value_at(state, prob, trial_point!!(state, trial), p))
    trial.f
end

# The slope is `NaN` where the value is not finite, and `Bisection` keeps its bracket below such a step.
# Without a combined function the value comes first, because the gradient can raise an error there.
function GeometricSolvers.φ′(line::ObjectiveLine, α)
    (; state, prob, p) = line
    trial = trial!!(state, α, true)
    prob.value_and_gradient === nothing && GeometricSolvers.φ(line, α)
    trial.has_f && !isfinite(trial.f) && return oftype(trial.f, NaN)
    complete!!(state, trial, prob, p).slope
end

# Only the combined function gives a slope with the value. An automatic gradient costs a multiple of
# the value, and most rejected trials need no slope.
function GeometricSolvers.φφ′(line::ObjectiveLine, α)
    line.prob.value_and_gradient === nothing &&
        return (GeometricSolvers.φ(line, α), nothing)
    trial = complete!!(line.state, trial!!(line.state, α, false), line.prob, line.p)
    (trial.f, trial.slope)
end

_finite_point(::EuclideanGeometry, pt::AbstractArray) = all(isfinite, pt)
function _finite_point(
        ::AmbientGeometry, pt::Union{StiefelManifold, GrassmannManifold})
    all(isfinite, pt.A)
end
function _finite_point(::AbstractLiftGeometry, pt::GlobalSection)
    all(isfinite, pt.Y.A) && all(isfinite, pt.λ)
end
function _finite_point(geo::TreeGeometry{<:Any, <:NamedTuple{K}}, pt) where {K}
    pt_nt = _check_tree_container(Val(K), pt)
    _tree_fold(&, true, _finite_point, Val(K), geo.leaves, pt_nt)
end

"""
    take_step!!(state, prob, p, α, φα = NaN)
    take_step!!(state, method, prob, p, α, φα = NaN)

Move `state` to the point at the step `α` along its direction, update `state.method_state` via
[`GeometricOptimizers.update_method!!`](@ref) when `method` carries state, and return the
`ReturnCode`: `SUCCESS`, or [`NONFINITE`](@ref GeometricOptimizers.NONFINITE) where the trial point,
value, or gradient there is not finite, the trial point is too far from its manifold, or the norm of the
gradient there or of the step is not finite, which leaves both the iterate and `state.method_state` as they were.

The value and the gradient of the trial at `α` become those of the new iterate, and what no trial has is
evaluated. `φα` is the value at `α` where a search returned it, and `NaN` otherwise.
"""
function take_step!!(state, method, prob, p, α, φα = oftype(α, NaN))
    trial = trial!!(state, α, false)
    trial.has_f || isnan(φα) || _record_value!!(trial, φα)
    trial_point!!(state, trial)
    _finite_point(state.geo, state.y) || return NONFINITE
    complete!!(state, trial, prob, p)
    gnorm = _stop_norm(state, state.y, trial.g)
    isfinite(trial.f) && isfinite(gnorm) || return NONFINITE
    stepnorm = α * riemannian_norm(state.geo, state.pt, state.ξ)
    isfinite(stepnorm) || return NONFINITE
    state.stepnorm = stepnorm
    if state.method_state !== nothing
        copy_point!!(state.prev_pt, state.geo, state.pt)
    end
    copy_point!!(state.pt, state.geo, state.y)
    state.g, trial.g = trial.g, state.g
    state.f = trial.f
    state.gnorm = gnorm
    if state.method_state !== nothing
        update_method!!(state, method, α, state.y_step, state.prev_pt, trial.g)
        copy_point!!(state.prev_pt, state.geo, state.pt)
    end
    SUCCESS
end

function take_step!!(state, prob::OptimizationProblem, p, α, φα = oftype(α, NaN))
    take_step!!(state, nothing, prob, p, α, φα)
end
