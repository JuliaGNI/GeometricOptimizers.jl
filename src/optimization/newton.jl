# `Newton` on the solve core: the direction from the exact Hessian on a host vector, in the three variants
# that its `modification` selects.

function core_method(::Type{T}, method::Newton) where {T}
    modification = _core_modification(T, method.modification)
    modification isa GradientRegularization && return Newton(; modification)
    Newton(; linesearch = Adapt.adapt(ToEltype{T}(), _line_search(method.linesearch)),
        modification)
end

_core_modification(::Type, modification) = modification
function _core_modification(::Type{T}, modification::GradientRegularization) where {T}
    GradientRegularization{T}(modification.H)
end

function _check_method_start(method::Newton, x₀)
    x₀ isa AbstractVector || throw(ArgumentError(
        "Newton optimizes an AbstractVector only, because it builds the Hessian with respect to " *
        "the entries of a vector, not a $(typeof(x₀))"))
    _geo_backend(similar(x₀, 0)) isa CPU || throw(ArgumentError(
        "Newton runs on the host, where it holds and factorises its Hessian, and the start is a " *
        "$(nameof(typeof(x₀)))"))
    method.modification isa SpectralModification &&
        !(eltype(x₀) in (Float32, Float64)) &&
        throw(ArgumentError(
            "a `SpectralModification` runs in Float32 and Float64, the element types of the " *
            "LAPACK `eigen`, not in $(eltype(x₀))"))
    nothing
end

"""
    NewtonMethodState

The scratch of [`Newton`](@ref) on the solve core: the matrix that each step writes the Hessian into. It
carries nothing from one step to the next.
"""
struct NewtonMethodState{T}
    hessian::Matrix{T}
end

function init_method_state(::Newton, ::EuclideanGeometry{T}, pt) where {T}
    NewtonMethodState(zeros(T, length(pt), length(pt)))
end

# The direction needs the Hessian, and with it the problem and the parameters, which only `accept!!`
# receives.
direction!!(state, ::Newton) = state

@doc raw"""
    accept!!(state, method::Newton, prob, p)

Evaluate the Hessian at the iterate, by the `hessian` of `prob` where it has one, write the direction of
`method` into `state.ξ`, and take the step: that of the line search, or the unit step for a
[`GeometricOptimizers.GradientRegularization`](@ref). Returns `NONFINITE` where the Hessian is not finite.
"""
function accept!!(state, method::Newton, prob, p)
    H = hessian!!(state.method_state.hessian, prob, state.x, p)
    # the triangle that the directions read
    all(isfinite, Symmetric(H)) || return NONFINITE
    _newton_step!!(state, method, method.modification, prob, p)
end

function _newton_step!!(state, method, modification, prob, p)
    _newton_direction!!(state, modification)
    invoke(accept!!, Tuple{Any, Any, Any, Any}, state, method, prob, p)
end

# The factorisation of a singular matrix divides by zero, and the test on the slope refuses the entries
# that are not finite.
function _newton_direction!!(state, ::Nothing)
    (; ξ, g) = state
    ldiv!(ξ, bunchkaufman!(Symmetric(state.method_state.hessian); check = false), g)
    ξ .*= -1
    dφ₀ = dot(g, ξ)
    isfinite(dφ₀) && dφ₀ < 0 || (ξ .= .-g)
    state
end

function _newton_direction!!(state, ::SpectralModification)
    (; ξ, g, f) = state
    λ, V = eigen!(Symmetric(state.method_state.hessian))
    # 0 for an empty iterate
    λmax = maximum(abs, λ)
    λmin = sqrt(eps(typeof(f))) * λmax
    if iszero(λmin)
        ξ .= .-g
    else
        ξ .= .-(V * ((V' * g) ./ max.(abs.(λ), λmin)))
    end
    state
end

function _newton_step!!(state, method, modification::GradientRegularization, prob, p)
    (; ξ, g, f) = state
    H = state.method_state.hessian
    # the Euclidean norm, which `state.gnorm` is not with a `gradient_norm` of the caller
    view(H, diagind(H)) .+= sqrt(
        modification.H * _riemannian_gradient_norm(state.geo, state.pt, g))
    factorization = cholesky!(Symmetric(H); check = false)
    issuccess(factorization) || return _refuse_unit_step!!(state)
    ldiv!(ξ, factorization, g)
    ξ .*= -1
    α = one(f)
    trial = trial!!(state, α, false)
    trial_point!!(state, trial)
    _finite_point(state.geo, state.y) || return NONFINITE
    f_trial, _ = GeometricSolvers.φφ′(ObjectiveLine(state, prob, p), α)
    isfinite(f_trial) || return NONFINITE
    f_trial ≤ f + 4 * eps(typeof(f)) * abs(f) || return _refuse_unit_step!!(state)
    take_step!!(state, method, prob, p, α, f_trial)
end

function _refuse_unit_step!!(state)
    state.linesearch_failures += 1
    LINESEARCH_FAILED
end
