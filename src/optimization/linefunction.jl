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

"""
    OptimizationState(geo, pt, ad)

What a solve carries from step to step: the user-facing iterate view `x` backed by the internal
geometry point `pt`, with its value `f` and Euclidean gradient `g`, which are valid where `held` is
`true`; `needs_refresh`, which is `true` while a point refresh is pending; the tangent direction
`ξ`; the geometry buffer object `geo`; the counters; and the reference values of the stop tests.
`ad` is the preparation of an automatic gradient, or `nothing`.

The two [`TrialRecord`](@ref GeometricOptimizers.trial!!)s and the trial point `y` (with its
user-facing view `y_x`), reached with the step `yα`, belong to the line function. An accepted trial
becomes the new triple by an exchange of its gradient with `g`, so `g` is read from the state after
each step and never kept.
"""
mutable struct OptimizationState{T, X, PT, G, V, GEO, D}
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
    last::TrialRecord{T, G}
    best::TrialRecord{T, G}
    const geo::GEO
    const ad::D
    iterations::Int
    f_calls::Int
    g_calls::Int
    linesearch_failures::Int
    stepnorm::T
    measure::T
    reference::T
    smallest::T
    stalls::Int
end

function OptimizationState(geo, pt, ad)
    T = _geo_eltype(geo)
    nan = T(NaN)
    x = _point_view(geo, pt)
    y = _alloc_point_like(geo, pt)
    y_x = _point_view(geo, y)
    g = _euclidean_gradient(geo, x)
    ξ = zero_vector(geo, pt)
    OptimizationState(x, pt, nan, g, nan, false, false, ξ, y, y_x, nan,
        TrialRecord(T, _euclidean_gradient(geo, x)),
        TrialRecord(T, _euclidean_gradient(geo, x)),
        geo, ad, 0, 0, 0, 0, zero(T), nan, nan, nan, 0)
end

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

## The trials along one direction

# Forget the trials of the last direction.
function clear_trials!!(state)
    state.last.α = state.best.α = state.yα = oftype(state.yα, NaN)
    state
end

"""
    trial!!(state, α, slopes)

The record of the trial at the step `α` along the current direction, an empty one where there is none.

A search returns its last trial, the lower end of its bracket, or no trial. The state therefore keeps two
records: that of the last trial, and that of the best one before it with a gradient. For a search that
asks for slopes alone, `slopes = true`, the best one is the last with a finite negative slope, as
`Bisection` returns the lower end of its bracket. For every other search it is the one with the lowest
finite value, and the later one of two equal values.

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
    isnan(last.α) || !last.has_g ? false :
    slopes ? isfinite(last.slope) && last.slope < 0 :
    last.has_f && isfinite(last.f) &&
    (isnan(best.α) || !best.has_f || !isfinite(best.f) || last.f ≤ best.f)
end

# The point at the step of `trial`, returned as the user-facing iterate view `state.y_x`.
function trial_point!!(state, trial)
    if state.yα != trial.α
        y_new, _ = retract!!(state.y, state.geo, state.pt, state.ξ, trial.α)
        if y_new !== state.y
            state.y = y_new
            solution!!(state.y_x, state.geo, state.y)
        end
        state.yα = trial.α
    end
    state.y_x
end

_record_value!!(trial, ::Nothing) = trial
_record_value!!(trial, f) = (trial.f = f; trial.has_f = true; trial)

function _record_slope!!(state, trial)
    trial.has_g = true
    trial.slope = slope(state.geo, state.pt, state.ξ, trial.α, state.y, trial.g)
end

# Complete `trial` with its gradient and, where it has none, its value.
function complete!!(state, trial, prob, p)
    if !trial.has_g
        y = trial_point!!(state, trial)
        f = trial.has_f ? gradient_at!!(trial.g, state, prob, y, p) :
            both_at!!(trial.g, state, prob, y, p)
        _record_value!!(trial, f)
        _record_slope!!(state, trial)
    elseif !trial.has_f
        _record_value!!(trial, value_at(state, prob, trial_point!!(state, trial), p))
    end
    trial
end

"""
    ObjectiveLine(state, prob, p)

The objective of `prob` along the direction of `state`, as a line function of GeometricSolvers. It
evaluates the value and the gradient at most once per step length, except at a step whose record
[`GeometricOptimizers.trial!!`](@ref) has replaced, and keeps in `state` what
[`GeometricOptimizers.take_step!!`](@ref) needs at the step that the search returns.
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
    f = value_at(state, prob, trial_point!!(state, trial), p)
    _record_value!!(trial, f)
    f
end

function GeometricSolvers.φ′(line::ObjectiveLine, α)
    (; state, prob, p) = line
    trial = trial!!(state, α, true)
    if !trial.has_g
        y = trial_point!!(state, trial)
        _record_value!!(trial, gradient_at!!(trial.g, state, prob, y, p))
        _record_slope!!(state, trial)
    end
    trial.slope
end

# Only the combined function gives a slope with the value. An automatic gradient costs a multiple of
# the value, and most rejected trials need no slope.
function GeometricSolvers.φφ′(line::ObjectiveLine, α)
    line.prob.value_and_gradient === nothing &&
        return (GeometricSolvers.φ(line, α), nothing)
    trial = complete!!(line.state, trial!!(line.state, α, false), line.prob, line.p)
    (trial.f, trial.slope)
end

"""
    take_step!!(state, prob, p, α, φα = NaN)

Move `state` to the point at the step `α` along its direction, and return the `ReturnCode`: `SUCCESS`,
or `NONFINITE` where the value or the gradient there is not finite, which leaves the iterate as it is.

The value and the gradient of the trial at `α` become those of the new iterate, and what no trial has is
evaluated. `φα` is the value at `α` where a search returned it, and `NaN` otherwise.
"""
function take_step!!(state, prob, p, α, φα = oftype(α, NaN))
    trial = trial!!(state, α, false)
    trial.has_f || isnan(φα) || _record_value!!(trial, φα)
    complete!!(state, trial, prob, p)
    trial_point!!(state, trial)
    gnorm = _riemannian_gradient_norm(state.geo, state.y, trial.g)
    isfinite(trial.f) && isfinite(gnorm) || return NONFINITE
    state.stepnorm = α * riemannian_norm(state.geo, state.pt, state.ξ)
    copy_point!!(state.pt, state.geo, state.y)
    state.g, trial.g = trial.g, state.g
    state.f = trial.f
    state.gnorm = gnorm
    SUCCESS
end
