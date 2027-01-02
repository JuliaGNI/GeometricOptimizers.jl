# `RiemannianTrustRegion` on the solve core: a truncated conjugate-gradient step on Hessian-vector products
# inside a ball, accepted by the ratio of the actual to the predicted decrease of the objective.

@doc raw"""
    RiemannianTrustRegion(; radius = 1, max_radius = Inf, inner_iterations = nothing)

The trust-region method with truncated conjugate gradients [steihaug1983conjugate, absil2007trust](@cite)
for a solve of an [`OptimizationProblem`](@ref) on a plain `AbstractArray`, on the host or on a device.

Each step minimises the quadratic model ``m(\eta) = \nabla{}f(x)^T\eta + \frac12\eta^T\nabla^2f(x)\eta``
approximately over ``\|\eta\| \leq \Delta`` and moves to ``x + \eta`` where the objective decreases by more
than a tenth of ``-m(\eta)``. Otherwise it shortens ``\Delta`` and tries again. The manual page
[The Trust Region](@ref) has the derivations and the conditions of convergence.

# Options

- `radius`: the radius ``\Delta`` at the start of a solve, positive and finite, also in the element type of
  the iterate. It is a length in the space of `x`, so a problem whose unknowns are far from the scale 1 needs
  another one than the default.
- `max_radius`: the upper bound of ``\Delta``, at least `radius`. It can be `Inf`.
- `inner_iterations`: the cap on the products of one inner iteration, at least 1. With `nothing` the cap is
  the number of entries of `x`, which also bounds a larger value.

Any other value, and a `Bool`, raises an `ArgumentError`.

# The Hessian-vector product

The method reads the Hessian through products alone. They come from the keyword `hvp` of the
[`OptimizationProblem`](@ref), or from a difference of two gradients,
``(\nabla{}f(x + hd) - \nabla{}f(x))/h`` with ``\|d\| = 1`` and ``h = \sqrt\varepsilon(1 + \|x\|)``. A
difference costs one gradient, and one value more where `value_and_gradient` is the only gradient. The
keyword `hessian` is ignored, and no Hessian is assembled.

The method assumes that the product is symmetric, ``u^T\nabla^2f(x)v = v^T\nabla^2f(x)u``, and does not test
it. [`GeometricOptimizers.check_hvp`](@ref) tests an `hvp` and its symmetry.

All products of one step have the same `x`, so an `hvp` can reuse work that depends on `x` alone. The last
gradient that the solve evaluated can be one at a refused trial, so a cache of the caller compares the values
of `x`.

# How a solve ends

With `SUCCESS`, `STALLED`, `MAXITERS` or `NONFINITE`. Where a product of a step or the gradient at an accepted
trial is not finite, the solve ends with [`GeometricOptimizers.NONFINITE`](@ref); a solve whose start meets
the gradient test takes no step and ends with [`GeometricOptimizers.SUCCESS`](@ref). A step whose trials are
all refused (at most 50, or fewer where the radius underflows to 0) ends the solve with `NONFINITE` where the
value or evaluated gradient at the last one is not finite, and with [`GeometricOptimizers.STALLED`](@ref)
where they are. Only ``\Delta`` passes from one step to the next:
[`GeometricOptimizers.step!!`](@ref)`(solver, p)` keeps it, and a new solve starts from `radius`.

A [`StiefelManifold`](@ref), a [`GrassmannManifold`](@ref) and a
[`NeuralNetworkParameters.NetworkParameters`](@extref) tree raise an `ArgumentError`, and so do an
[`Optimizer`](@ref) and the training loop [`TrainingOptimizer`](@ref)`(prob, x₀, method, p)` with this method.
"""
struct RiemannianTrustRegion{T <: AbstractFloat, I <: Union{Nothing, Int}} <:
       OptimizerMethod
    radius::T
    max_radius::T
    inner_iterations::I
    function RiemannianTrustRegion{T}(
            radius, max_radius, inner_iterations) where {T <: AbstractFloat}
        isconcretetype(T) || throw(ArgumentError(
            "the element type of `RiemannianTrustRegion` is a concrete `AbstractFloat`, not $T"))
        for (name, value) in (("radius", radius), ("max_radius", max_radius))
            value isa Real && !(value isa Bool) || throw(ArgumentError(
                "`$name` of a `RiemannianTrustRegion` is a real number, not $(repr(value))"))
        end
        Δ, Δmax = convert(T, radius), convert(T, max_radius)
        isfinite(Δ) && Δ > 0 || throw(ArgumentError(
            "`radius` of a `RiemannianTrustRegion` is positive and finite in $T, got $radius"))
        Δmax ≥ Δ || throw(ArgumentError(
            "`max_radius` of a `RiemannianTrustRegion` is at least its `radius` $radius, got " *
            "$max_radius"))
        inner_iterations === nothing ||
            inner_iterations isa Integer &&
            !(inner_iterations isa Bool) &&
            inner_iterations ≥ 1 ||
            throw(ArgumentError(
                "`inner_iterations` of a `RiemannianTrustRegion` is `nothing` or an integer of at " *
                "least 1, got $(repr(inner_iterations))"))
        cap = inner_iterations === nothing ? nothing :
              Int(min(inner_iterations, typemax(Int)))
        new{T, typeof(cap)}(Δ, Δmax, cap)
    end
end
function RiemannianTrustRegion(;
        radius = 1, max_radius = Inf, inner_iterations = nothing)
    T = radius isa Real && max_radius isa Real ?
        typeof(float(one(promote_type(typeof(radius), typeof(max_radius))))) : Float64
    RiemannianTrustRegion{T}(radius, max_radius, inner_iterations)
end

function change_precision(::Type, ::RiemannianTrustRegion)
    throw(ArgumentError(
        "`RiemannianTrustRegion` solves an `OptimizationProblem`, through `solve` or `init`, and no " *
        "`Optimizer`"))
end

function core_method(::Type{T}, method::RiemannianTrustRegion) where {T}
    RiemannianTrustRegion{T}(method.radius, method.max_radius, method.inner_iterations)
end

function _check_method_start(::RiemannianTrustRegion, x₀)
    x₀ isa AbstractArray && !(x₀ isa Manifold) || throw(ArgumentError(
        "`RiemannianTrustRegion` optimizes a plain `AbstractArray`, not a " *
        "$(nameof(typeof(x₀)))"))
    nothing
end

"""
    TrustRegionState

The state of [`RiemannianTrustRegion`](@ref) on the solve core. Only `radius` passes from one step to the
next. The residual `r` of the inner iteration, its unit direction `d` and the product `Hd` are scratch.
"""
mutable struct TrustRegionState{T <: AbstractFloat, V}
    radius::T
    const r::V
    const d::V
    const Hd::V
end

function init_method_state(
        method::RiemannianTrustRegion, geo::EuclideanGeometry, pt)
    TrustRegionState(method.radius, (zero_vector(geo, pt) for _ in 1:3)...)
end

function reset_method!!(state, method::RiemannianTrustRegion)
    state.method_state.radius = method.radius
    state
end

# The step needs products of the Hessian, and with them the problem and the parameters, which only
# `accept!!` receives.
direction!!(state, ::RiemannianTrustRegion) = state

"""
    product_at!!(Hv, state, prob, v, p)

Write the product of the Hessian at the iterate of `state` with the vector `v` of norm 1 into `Hv`: by the
`hvp` of `prob`, or by a difference of gradients where it has none. The difference overwrites the trial point
and the gradient of a trial, so `clear_trials!!(state)` follows before the next trial.
"""
function product_at!!(Hv, state, prob, v, p)
    state.hvp_calls += 1
    if prob.hvp === nothing
        h = sqrt(eps(typeof(state.f))) * (1 + norm(state.x))
        retract!!(state.y, state.geo, state.pt, v, h)
        g = state.last.g
        gradient_at!!(g, state, prob, state.y_x, p)
        Hv .= (g .- state.g) ./ h
    else
        prob.hvp(Hv, state.x, v, p)
    end
    Hv
end

# The trials of one step. Each refusal divides the radius by at least 4, so the last one is below the
# rounding error of an iterate of its scale.
const TRUST_REGION_TRIALS = 50

@doc raw"""
    accept!!(state, method::RiemannianTrustRegion, prob, p)

Take one step of the trust region: minimise the model inside the radius, compare the decrease of the
objective with that of the model, and repeat with a shorter radius where the trial is refused. Returns
`NONFINITE` where a product or the gradient at an accepted trial is not finite, and when all trials are refused
(at most 50, or fewer where the radius underflows to 0) `NONFINITE` or `STALLED`. A step that returns one of
these codes leaves the radius as it was. Where a function
of the problem throws, the iterate stays, and the radius keeps the changes of the trials before the throw,
until a new solve.

A trial point that is not finite, which an overflow gives, is refused without an evaluation there.

Where the two values differ by at most ``4\varepsilon|f(x)|``, the slopes along the step replace the
difference of the values.
"""
function accept!!(state, method::RiemannianTrustRegion, prob, p)
    # a stationary point, which an empty iterate always is, needs no product
    iszero(_riemannian_gradient_norm(state.geo, state.pt, state.g)) && return STALLED
    ms = state.method_state
    radius = ms.radius
    code = _trust_region_step!!(state, method, prob, p)
    code === SUCCESS || (ms.radius = radius)
    code
end

function _trust_region_step!!(state, method, prob, p)
    (; geo, pt, g, f) = state
    ms = state.method_state
    α = one(f)
    line = ObjectiveLine(state, prob, p)
    code = STALLED
    for _ in 1:TRUST_REGION_TRIALS
        ms.radius > 0 || break
        finite, steplength, on_boundary = _truncated_cg!!(state, method, prob, p)
        finite || return NONFINITE
        clear_trials!!(state)
        trial_point!!(state, trial!!(state, α, false))
        f₊ = _finite_point(geo, state.y) ? first(GeometricSolvers.φφ′(line, α)) :
             oftype(f, NaN)
        φ′₀ = slope(geo, pt, state.ξ, zero(f), pt, g)
        # `−⟨g + r, ξ⟩/2` with the residual `r = g + Hξ`
        predicted = -(φ′₀ + inner(geo, pt, ms.r, state.ξ)) / 2
        finite_trial = isfinite(f₊)
        actual = if !finite_trial
            oftype(f, NaN)
        elseif abs(f₊ - f) ≤ 4 * eps(typeof(f)) * abs(f)
            φ′₁ = GeometricSolvers.φ′(line, α)
            finite_trial = isfinite(φ′₁)
            -(φ′₀ + φ′₁) / 2
        else
            f - f₊
        end
        ρ = predicted > 0 ? actual / predicted : oftype(f, NaN)
        # `NaN` shortens the radius and refuses the trial
        if !(ρ ≥ 1 // 4)
            ms.radius = steplength / 4
        elseif ρ > 3 // 4 && on_boundary
            ms.radius = min(2 * ms.radius, method.max_radius, floatmax(typeof(ms.radius)))
        end
        ρ > 1 // 10 && return take_step!!(state, method, prob, p, α, f₊)
        code = finite_trial ? STALLED : NONFINITE
    end
    code
end

# Conjugate gradients on the model from `ξ = 0`, which stop at the residual `target` or at the boundary of
# the trust region. They write the step into `state.ξ` and its residual `g + Hξ` into `r`, and return whether
# all products were finite, the length of the step and whether it ends on the boundary. The direction `d` is
# the one of the textbook divided by its norm `dnorm`, and lengths enter the boundary test divided by the
# radius, so that no product of two quantities of the scale of `f` or of the radius occurs.
function _truncated_cg!!(state, method, prob, p)
    (; geo, pt, ξ) = state
    # the Euclidean norm, which `state.gnorm` is not with a `gradient_norm` of the caller
    gnorm = _riemannian_gradient_norm(geo, pt, state.g)
    (; radius, r, d, Hd) = state.method_state
    target = gnorm * min(one(gnorm) / 10, state.measure / state.reference)
    _zero_tangent!!(ξ, geo)
    gradient_rep!!(r, geo, pt, state.g)
    d .= .-r ./ gnorm
    rnorm = dnorm = gnorm
    steplength = zero(gnorm)
    for _ in 1:min(something(method.inner_iterations, typemax(Int)), length(state.x))
        product_at!!(Hd, state, prob, d, p)
        κ = inner(geo, pt, d, Hd)
        isfinite(κ) || return (false, steplength, false)
        α = rnorm * (rnorm / dnorm) / κ
        a, b, c = steplength / radius, α / radius, inner(geo, pt, ξ, d) / radius
        if κ ≤ 0 || a^2 + b * (2 * c + b) ≥ 1
            α = radius * _to_unit_sphere(a, c)
            axpby!!(ξ, geo, α, d, one(α))
            axpby!!(r, geo, α, Hd, one(α))
            return (true, radius, true)
        end
        axpby!!(ξ, geo, α, d, one(α))
        axpby!!(r, geo, α, Hd, one(α))
        steplength = riemannian_norm(geo, pt, ξ)
        rnorm₊ = riemannian_norm(geo, pt, r)
        rnorm₊ ≤ target && break
        axpby!!(d, geo, -one(α), r, (rnorm₊ / rnorm)^2 * dnorm)
        dnorm = riemannian_norm(geo, pt, d)
        d ./= dnorm
        rnorm = rnorm₊
    end
    (true, steplength, false)
end

# The `b ≥ 0` with `a² + 2bc + b² = 1` for `0 ≤ a ≤ 1`, in the form that does not cancel for the sign of
# `c`. A rounding error can leave `a` above 1.
function _to_unit_sphere(a, c)
    q = max((1 - a) * (1 + a), zero(a))
    root = sqrt(c^2 + q)
    c > 0 ? q / (c + root) : root - c
end
