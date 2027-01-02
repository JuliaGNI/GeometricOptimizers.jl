# What a method supplies to the solve core, and `GradientMethod` in it.

# The conversion of the numbers of a line search to `T`. `Adapt` rebuilds a search with its options.
struct ToEltype{T <: AbstractFloat} end
Adapt.adapt_storage(::ToEltype{T}, a::AbstractFloat) where {T} = convert(T, a)

"""
    core_method(T, method)

The `method` as the solve core runs it on an iterate with the element type `T`: its numbers in `T` and
its defaults filled in. Every method of the core has a method of this function, and any other raises an
`ArgumentError`.
"""
function core_method(::Type{T}, method) where {T}
    throw(ArgumentError(
        "a solve of an `OptimizationProblem` runs a first-order method " *
        "(`GradientMethod`, `MomentumMethod`, `Adam`, `ScalarMomentAdam`, " *
        "`AdamWithEuclideanDecay`, `FactoredStiefelAdam`, or `ProximalGradient`), a quasi-Newton " *
        "method (`BFGS`, `DFP`, or `LBFGS`), `Newton`, or `RiemannianTrustRegion`, not $method"))
end
function core_method(::Type{T}, method::GradientMethod) where {T}
    GradientMethod(;
        linesearch = Adapt.adapt(ToEltype{T}(), _line_search(method.linesearch)),
        representation = _representation(method.representation))
end

_line_search(linesearch) = linesearch
# The default. Its slope test decides where the change of the objective is within its rounding error, so
# it serves the relative gradient test for an objective with a large offset.
_line_search(::Nothing) = GeometricSolvers.StrongWolfe(; approximate = true)

_representation(::Nothing) = Lift()
_representation(rep::Representation) = rep

_method_representation(method::GradientMethod) = _representation(method.representation)
_method_representation(_) = Lift()

_check_method_start(_, _) = nothing

# Method-state lifecycle hooks. Stateless methods (`GradientMethod`) use `nothing` with zero-overhead
# no-op defaults.
"""
    init_method_state(method, geo, pt)

Allocate and initialise the per-solve state of `method` on `geo` at `pt`, or return `nothing` for
stateless methods.
"""
init_method_state(_, geo, pt) = nothing

"""
    reset_method!!(state, method)

Reset `state.method_state` to its initial values at the start of a new `solve!`. A `step!!(solver, p)`
that changes the parameters alone does not reset it, so minibatch training preserves moments across
steps.
"""
reset_method!!(state, _) = state

"""
    update_method!!(state, method, α, step, prev_pt, prev_g)

Update `state.method_state` after an accepted step of length `α` from `prev_pt` (with Euclidean
gradient `prev_g`) to `state.pt` along retraction factors `step`.
"""
update_method!!(state, _, α, step, prev_pt, prev_g) = state

_alloc_method_state_like(::Nothing) = nothing
_copy_method_state!!(::Nothing, ::Nothing) = nothing
_invalidate_method_frame!!(state, _, changed) = state

_method_αmax(state, _) = typemax(state.f)

"""
    direction!!(state, method)

Write the direction of the next step into `state.ξ`, from the triple that `state` holds.
"""
function direction!!(state, ::GradientMethod)
    state.ξ = gradient_rep!!(state.ξ, state.geo, state.pt, state.g)
    state.ξ = scale!!(state.ξ, state.geo, -one(state.f))
    state
end

"""
    accept!!(state, method, prob, p)

Find the next iterate along the direction of `state`, move `state` there with its value and gradient,
and return a `ReturnCode`: `SUCCESS` for a step taken, and otherwise the code with which a solve ends,
with the iterate as it was.

The default runs the line search `method.linesearch` from the trial step 1. It takes the step that the
search accepts, and also the step of a search that ends with another code where that step keeps or lowers
the objective; `linesearch_failures` counts every such search. A method with a rule of its own, such as
the ratio of the actual to the predicted decrease, adds a method for its type and moves `state` with
[`GeometricOptimizers.take_step!!`](@ref). `state` holds no trial at the call. A method that changes the
direction `state.ξ` after a trial calls `clear_trials!!(state)` before the next one.
"""
function accept!!(state, method, prob, p)
    (; geo, pt, ξ, g, f) = state
    α_bound = min(αmax(geo, pt, ξ), _method_αmax(state, method))
    result = GeometricSolvers.linesearch(method.linesearch, ObjectiveLine(state, prob, p),
        slope(geo, pt, ξ, zero(f), pt, g), f, one(f), α_bound)
    if result.code !== SUCCESS
        state.linesearch_failures += 1
        # a search that evaluated nothing refused the slope, and its code says why
        result.evaluations == 0 && return result.code
        isfinite(result.φ) || return NONFINITE
        result.φ ≤ f || return result.code
    end
    take_step!!(state, method, prob, p, result.α, result.φ)
end

"""
    stationarity(state, method)

The measure of stationarity at the iterate of `state`, which the gradient test and the status read. The
default is the norm of the gradient. A method whose gradient does not vanish at the minimiser adds a
method for its type.
"""
stationarity(state, method) = state.gnorm
