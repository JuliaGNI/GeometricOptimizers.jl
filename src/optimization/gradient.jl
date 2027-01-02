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
        "`AdamWithEuclideanDecay`, `FactoredStiefelAdam`, `ProximalGradient`, or " *
        "`BarzilaiBorwein`), a quasi-Newton method (`BFGS`, `DFP`, or `LBFGS`), `Newton`, or " *
        "`RiemannianTrustRegion`, not $method"))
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

# Raise an `ArgumentError` for a method that does not run from `x₀`: first for the manifolds of
# `SectionManifold`, and then for the requirements of the method. `Newton`, which takes vectors only, has a
# method of its own.
function _check_method_start(method, x₀)
    name = _section_manifold_name(x₀)
    name === nothing || _check_section_method(method, name)
    _check_own_start(method, x₀)
end
_check_own_start(_, _) = nothing

# The name of the first `SectionManifold` leaf of a start, or `nothing`.
_section_manifold_name(_) = nothing
_section_manifold_name(x::SectionManifold) = nameof(typeof(x))
_section_manifold_name(x::NetworkParameters) = _section_manifold_name(params(x))
function _section_manifold_name(x::NamedTuple)
    for v in values(x)
        name = _section_manifold_name(v)
        name === nothing || return name
    end
    nothing
end

function _check_section_method(method, name)
    _method_representation(method) isa Ambient && throw(ArgumentError(
        "`$name` has no `Ambient` representation; give the `$(nameof(typeof(method)))` the " *
        "representation `Lift()`"))
    nothing
end

# Method-state lifecycle hooks. `GradientMethod` has no memory and uses the no-op defaults, except that
# its state on a `SectionGeometry` is the empty `(;)`.
"""
    init_method_state(method, geo, pt)

Allocate and initialise the per-solve state of `method` on `geo` at `pt`, or return `nothing` for
stateless methods. A solve keeps a copy of its iterate, `state.prev_pt`, only for a method with a state.
"""
init_method_state(_, geo, pt) = nothing
# A section is completed again only after an edit, which the comparison with `state.prev_pt` shows.
function init_method_state(::GradientMethod, geo, pt)
    _has_section_leaf(geo) ? (;) : nothing
end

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
the objective; `linesearch_failures` counts every such search. With a non-monotone `Backtracking` the larger
of the objective and the average `state.merit` takes the place of the objective in both tests. A method
with a rule of its own, such as the ratio of the actual to the predicted decrease, adds a method for its
type and moves `state` with [`GeometricOptimizers.take_step!!`](@ref). `state` holds no trial at the call.
A method that changes the direction `state.ξ` after a trial calls `clear_trials!!(state)` before the next
one.
"""
function accept!!(state, method, prob, p)
    (; geo, pt, ξ, g, f) = state
    α_bound = min(αmax(geo, pt, ξ), _method_αmax(state, method))
    result = GeometricSolvers.linesearch(method.linesearch, ObjectiveLine(state, prob, p),
        slope(geo, pt, ξ, zero(f), pt, g), f, one(f), α_bound, _reference(state))
    if result.code !== SUCCESS
        state.linesearch_failures += 1
        # a search that evaluated nothing refused the slope, and its code says why
        result.evaluations == 0 && return result.code
        isfinite(result.φ) || return NONFINITE
        result.φ ≤ _reference(state) || return result.code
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
