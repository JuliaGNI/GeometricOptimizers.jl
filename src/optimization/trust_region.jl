# `RiemannianTrustRegion` on the solve core: a truncated conjugate-gradient step on Hessian-vector products
# inside a ball, accepted by the ratio of the actual to the predicted decrease of the objective.

@doc raw"""
    RiemannianTrustRegion(; radius = 1, max_radius = Inf, inner_iterations = nothing,
        representation = nothing)

The trust-region method with truncated conjugate gradients [steihaug1983conjugate, absil2007trust](@cite)
for a solve of an [`OptimizationProblem`](@ref) on a plain `AbstractArray`, a [`StiefelManifold`](@ref), a
[`GrassmannManifold`](@ref) or a [`NeuralNetworkParameters.NetworkParameters`](@extref) tree of them, on the
host or on a device.

Each step minimises the quadratic model ``m(\eta) = \nabla{}f(x)^T\eta + \frac12\eta^T\nabla^2f(x)\eta``
approximately over ``\|\eta\| \leq \Delta`` and moves to ``x + \eta`` where the objective decreases by more
than a tenth of ``-m(\eta)``. Otherwise it shortens ``\Delta`` and tries again. On a manifold ``\eta`` is a
tangent vector, the products are those of the metric with the Riemannian gradient and Hessian, and the step
moves to the retraction of ``\eta``. A tree has one ``\Delta`` and one inner iteration for all its leaves.
The manual page [The Trust Region](@ref) has the derivations and the conditions of convergence.

# Options

- `radius`: the radius ``\Delta`` at the start of a solve, positive and finite, also in the element type of
  the iterate. It is a length in the space of `x`, so a problem whose unknowns are far from the scale 1 needs
  another one than the default. With a preconditioner `P` it is a length in the norm of `P`.
- `max_radius`: the upper bound of ``\Delta``, at least `radius`. It can be `Inf`. The theorems of
  convergence need a finite one, also on a manifold.
- `inner_iterations`: the cap on the products of one inner iteration, at least 1. With `nothing` the cap is
  the number of entries of `x`, over all leaves of a tree, which also bounds a larger value.
- `representation`: [`GeometricOptimizers.Lift`](@ref) or [`GeometricOptimizers.Ambient`](@ref), the form of
  a tangent vector on a manifold. `nothing` is `Lift()`. The `transport` of `Ambient` is not read. With
  `Ambient(; metric = EuclideanMetric())` the retraction is of first order, and the model is exact to second
  order only at a stationary point.

Any other value, and a `Bool`, raises an `ArgumentError`.

The iterates do not depend on the section that `Lift` completes a manifold point with, and so not on the
`rng` of the solve, up to rounding. With the canonical metric and [`Cayley`](@ref), `Lift` and `Ambient` give
the same iterates.

# The Hessian-vector product

The method reads the Hessian through products alone. They come from the keyword `hvp` of the
[`OptimizationProblem`](@ref), or from a difference of two gradients,
``(\nabla{}f(x + hd) - \nabla{}f(x))/h`` with ``h = \sqrt\varepsilon(1 + \|x\|)/\|d\|``, where
``\|d\| = 1`` without a preconditioner. A difference costs one gradient, and one value more where
`value_and_gradient` is the only gradient. The keyword `hessian` is ignored, and no Hessian is assembled.

On a manifold `hvp` writes the derivative of the *Euclidean* gradient along a tangent matrix, and a
difference runs along the retraction. The method adds the curvature term of the metric to both, so `hvp` does
not hold it. ``\|x\|`` is the Frobenius norm over all leaves.

The method assumes that the product is symmetric, ``u^T\nabla^2f(x)v = v^T\nabla^2f(x)u``, and does not test
it. [`GeometricOptimizers.check_hvp`](@ref) tests an `hvp` and its symmetry.

All products of one step have the same `x`, so an `hvp` can reuse work that depends on `x` alone. The last
gradient that the solve evaluated can be one at a refused trial, so a cache of the caller compares the values
of `x`.

# The preconditioner

The keyword `preconditioner` of [`init`](@ref CommonSolve.init) and `solve` gives a symmetric positive
definite ``P`` that approximates the Hessian, on a plain array. The inner iteration then runs with
``P^{-1}`` [conn2000trust](@cite), and the trust region is ``\sqrt{\eta^TP\eta} \leq \Delta``. ``P`` needs the
method `LinearAlgebra.ldiv!(z, P, r)` alone. [`GeometricOptimizers.refresh!`](@ref) can change it once per
step, which keeps the number ``\Delta``. A trial that finds a negative or not finite ``r^TP^{-1}r``, or a zero at
its start, starts again without ``P``, and `preconditioner_failures` of the status counts it.

# How a solve ends

With `SUCCESS`, `STALLED`, `MAXITERS` or `NONFINITE`. Where a product of a step or the gradient at an accepted
trial is not finite, the solve ends with [`GeometricOptimizers.NONFINITE`](@ref); a solve whose start meets
the gradient test takes no step and ends with [`GeometricOptimizers.SUCCESS`](@ref). A step whose trials are
all refused (at most 50, or fewer where the radius underflows to 0) ends the solve with `NONFINITE` where the
value or evaluated gradient at the last one is not finite, and with [`GeometricOptimizers.STALLED`](@ref)
where they are. Only ``\Delta`` passes from one step to the next:
[`GeometricOptimizers.step!!`](@ref)`(solver, p)` keeps it, and a new solve starts from `radius`.

An [`Optimizer`](@ref) and the training loop [`TrainingOptimizer`](@ref)`(prob, x₀, method, p)` raise an
`ArgumentError` with this method.
"""
struct RiemannianTrustRegion{T <: AbstractFloat, I <: Union{Nothing, Int},
    R <: Union{Nothing, Representation}} <: OptimizerMethod
    radius::T
    max_radius::T
    inner_iterations::I
    representation::R
    function RiemannianTrustRegion{T}(radius, max_radius, inner_iterations,
            representation = nothing) where {T <: AbstractFloat}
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
        _check_core_representation(representation)
        cap = inner_iterations === nothing ? nothing :
              Int(min(inner_iterations, typemax(Int)))
        new{T, typeof(cap), typeof(representation)}(Δ, Δmax, cap, representation)
    end
end
function RiemannianTrustRegion(;
        radius = 1, max_radius = Inf, inner_iterations = nothing, representation = nothing)
    T = radius isa Real && max_radius isa Real ?
        typeof(float(one(promote_type(typeof(radius), typeof(max_radius))))) : Float64
    RiemannianTrustRegion{T}(radius, max_radius, inner_iterations, representation)
end

function change_precision(::Type, ::RiemannianTrustRegion)
    throw(ArgumentError(
        "`RiemannianTrustRegion` solves an `OptimizationProblem`, through `solve` or `init`, and no " *
        "`Optimizer`"))
end

function core_method(::Type{T}, method::RiemannianTrustRegion) where {T}
    RiemannianTrustRegion{T}(method.radius, method.max_radius, method.inner_iterations,
        _method_representation(method))
end

function _method_representation(method::RiemannianTrustRegion)
    _representation(method.representation)
end

# The curvature term of the product is that of the Stiefel and the Grassmann manifold.
function _check_section_method(::RiemannianTrustRegion, name)
    throw(ArgumentError(
        "`RiemannianTrustRegion` does not run on `$name`; use `GradientMethod`, `MomentumMethod`, " *
        "`Adam` or `ScalarMomentAdam`"))
end

"""
    TrustRegionState

The state of [`RiemannianTrustRegion`](@ref) on the solve core. Only `radius` passes from one step to the
next; the other fields are scratch. They are the residual `r` of the inner iteration, its direction `d` of
norm 1 (in the norm of `P` with a preconditioner `P`) and the product `Hd` in the representation of the
method, the direction `Ξ` and the product `D` as plain arrays, and the matrices `small` of the curvature
term. `Ξ` and `D` are `nothing` on a plain array, whose representation is the array itself.
"""
mutable struct TrustRegionState{T <: AbstractFloat, V, A, S}
    radius::T
    const r::V
    const d::V
    const Hd::V
    const Ξ::A
    const D::A
    const small::S
end

function init_method_state(method::RiemannianTrustRegion, geo, pt)
    r, d, Hd = (zero_vector(geo, pt) for _ in 1:3)
    x = _point_view(geo, pt)
    TrustRegionState(method.radius, r, d, Hd, _ambient_scratch(geo, x),
        _ambient_scratch(geo, x), _curvature_scratch(geo))
end

_ambient_scratch(::EuclideanGeometry, x) = nothing
_ambient_scratch(geo, x) = _euclidean_gradient(geo, x)

function reset_method!!(state, method::RiemannianTrustRegion)
    state.method_state.radius = method.radius
    state
end

# A saved state holds the radius alone: no step reads the scratch of an earlier one.
function _alloc_method_state_like(ms::TrustRegionState)
    TrustRegionState(ms.radius, ms.r, ms.d, ms.Hd, ms.Ξ, ms.D, ms.small)
end
function _copy_method_state!!(dest::TrustRegionState, src::TrustRegionState)
    dest.radius = src.radius
    dest
end

## The Hessian-vector product

# Write the tangent vector `ξ` at `pt` as a plain array into `Ξ`, leaf by leaf.
_to_ambient!!(Ξ, ::Union{EuclideanGeometry, AmbientGeometry}, pt, ξ) = copyto!(Ξ, ξ)
function _to_ambient!!(Ξ, geo::LiftGeometry{MT, T}, pt, ξ) where {MT, T}
    if MT <: StiefelManifold
        mul!(Ξ, pt.Y.A, _dense_skew!(geo.S, ξ.D.A, geo.ws.unit))
    else
        fill!(Ξ, zero(T))
    end
    isempty(ξ.D.B) || mul!(Ξ, pt.λ, ξ.D.B, one(T), one(T))
    Ξ
end
function _to_ambient!!(Ξ, geo::TreeGeometry{<:Any, <:NamedTuple{K}}, pt, ξ) where {K}
    _tree_foreach(
        _to_ambient!!, Val(K), _check_tree_container(Val(K), Ξ), geo.leaves, pt, ξ)
    Ξ
end

# `D = (g₊ − g)/h` at each leaf.
_difference!!(D, geo, g₊, g, h) = (D .= (g₊ .- g) ./ h)
function _difference!!(D, geo::TreeGeometry{<:Any, <:NamedTuple{K}}, g₊, g, h) where {K}
    _tree_foreach((Dᵢ, gᵢ, aᵢ, bᵢ) -> _difference!!(Dᵢ, gᵢ, aᵢ, bᵢ, h), Val(K),
        _check_tree_container(Val(K), D), geo.leaves, _check_tree_container(Val(K), g₊),
        _check_tree_container(Val(K), g))
    D
end

# Three `n × n` matrices for each manifold leaf.
_curvature_scratch(::EuclideanGeometry) = nothing
function _curvature_scratch(geo::Union{LiftGeometry, AmbientGeometry})
    (similar(geo.S), similar(geo.S), similar(geo.S))
end
function _curvature_scratch(geo::TreeGeometry{<:Any, <:NamedTuple{K}}) where {K}
    _tree_map(_curvature_scratch, Val(K), geo.leaves)
end

@doc raw"""
    add_curvature!!(D, geo, x, Ξ, G, small)

Add the curvature term of the metric of `geo` to `D`, the derivative of the Euclidean gradient along the
tangent matrix `Ξ` at `x`. `gradient_rep!!` maps the sum to the product of the Riemannian Hessian with `Ξ`.
`G` is the Euclidean gradient at `x`, and `small` comes from `_curvature_scratch`.

With ``P = I - YY^T/2`` the term is ``\frac12(W^TG + P(G\Xi^T - \Xi{}G^T)Y)``, ``W = P\Xi{}Y^T - Y\Xi^TP``,
for the canonical metric of a Stiefel point, and ``-\Xi\,\mathrm{sym}(Y^TG)`` for the Euclidean metric and on
the Grassmann manifold. Only ``n \times n`` matrices occur. An array leaf has no term.
"""
add_curvature!!(D, ::EuclideanGeometry, x, Ξ, G, small) = D
function add_curvature!!(
        D, geo::Union{LiftGeometry{MT, T}, AmbientGeometry{MT, T}}, Y, Ξ, G,
        small) where {MT, T}
    YᵀΞ, YᵀG, S = small
    mul!(YᵀG, Y.A', G)
    half = one(T) / 2
    if MT <: GrassmannManifold || _metric(geo) isa EuclideanMetric
        S .= YᵀG .+ YᵀG'
        mul!(D, Ξ, S, -half, one(T))
        return D
    end
    mul!(YᵀΞ, Y.A', Ξ)
    # `(WᵀG + PK)/2` with `K = −G YᵀΞ − Ξ GᵀY` and `PK = K − Y(YᵀK)/2`:
    # `Y(ΞᵀG + YᵀΞ YᵀG + (YᵀG YᵀΞ + YᵀΞ GᵀY)/2)/2 − Ξ(YᵀG + GᵀY)/2 − G(YᵀΞ)/2`.
    mul!(S, Ξ', G)
    mul!(S, YᵀΞ, YᵀG, one(T), one(T))
    mul!(S, YᵀG, YᵀΞ, half, one(T))
    mul!(S, YᵀΞ, YᵀG', half, one(T))
    mul!(D, Y.A, S, half, one(T))
    S .= YᵀG .+ YᵀG'
    mul!(D, Ξ, S, -half, one(T))
    mul!(D, G, YᵀΞ, -half, one(T))
end
function add_curvature!!(
        D, geo::TreeGeometry{<:Any, <:NamedTuple{K}}, x, Ξ, G, small) where {K}
    _tree_foreach(add_curvature!!, Val(K), _check_tree_container(Val(K), D), geo.leaves,
        _check_tree_container(Val(K), x), _check_tree_container(Val(K), Ξ),
        _check_tree_container(Val(K), G), small)
    D
end

# The Frobenius norm and the number of entries of a point or of a tree of arrays, over all leaves.
_frobenius_norm(geo, x) = _geo_eltype(geo)(norm(_storage(x)))
function _frobenius_norm(geo::TreeGeometry{T, <:NamedTuple{K}}, x) where {T, K}
    _tree_fold((a, b) -> T(hypot(a, b)), zero(T), _frobenius_norm, Val(K), geo.leaves,
        _check_tree_container(Val(K), x))
end
_entries(geo, x) = length(x)
function _entries(geo::TreeGeometry{<:Any, <:NamedTuple{K}}, x) where {K}
    _tree_fold(+, 0, _entries, Val(K), geo.leaves, _check_tree_container(Val(K), x))
end

# The distance between the two points of a difference of gradients.
function _difference_step(state)
    sqrt(eps(typeof(state.f))) * (1 + _frobenius_norm(state.geo, state.x))
end

# The step needs products of the Hessian, and with them the problem and the parameters, which only
# `accept!!` receives.
direction!!(state, ::RiemannianTrustRegion) = state

"""
    product_at!!(Hv, state, prob, v, p, vnorm = 1)

Write the product of the Riemannian Hessian at the iterate of `state` with the tangent vector `v` of the
metric norm `vnorm` into `Hv`, and return `Hv`. The derivative of the Euclidean gradient along `v` comes from
the `hvp` of `prob`, or from a difference of gradients along the retraction where it has none, and
[`GeometricOptimizers.add_curvature!!`](@ref) completes it. The step of the difference is divided by `vnorm`.
The difference overwrites the trial point and the gradient of a trial, so `clear_trials!!(state)` follows
before the next trial.
"""
function product_at!!(Hv, state, prob, v, p, vnorm = one(state.f))
    state.hvp_calls += 1
    (; geo, pt, x, g) = state
    (; Ξ, D, small) = state.method_state
    # on a plain array `v` and `Hv` are the arrays of the problem
    D = D === nothing ? Hv : D
    Ξ = Ξ === nothing ? v : _to_ambient!!(Ξ, geo, pt, v)
    if prob.hvp === nothing
        h = _difference_step(state) / vnorm
        retract!!(state.y, geo, pt, v, h)
        g₊ = state.last.g
        gradient_at!!(g₊, state, prob, state.y_x, p)
        _difference!!(D, geo, g₊, g, h)
    else
        prob.hvp(D, x, Ξ, p)
    end
    gradient_rep!!(Hv, geo, pt, add_curvature!!(D, geo, x, Ξ, g, small))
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

# Remove the normal part of the matrix `ξ` at each `Ambient` leaf. The gradient and the products hold one of
# the size of their rounding error. The inner iteration shortens the residual and not its normal part, which
# would then grow to the size of the unit direction. The coordinates of `Lift` have no normal part.
_project_tangent!!(ξ, ::Union{EuclideanGeometry, LiftGeometry}, pt) = ξ
function _project_tangent!!(ξ, geo::AmbientGeometry, pt)
    _transport!(ξ, pt, pt, ξ, ξ, ProjectionTransport(), geo.ws)
end
function _project_tangent!!(ξ, geo::TreeGeometry{<:Any, <:NamedTuple{K}}, pt) where {K}
    _tree_foreach(_project_tangent!!, Val(K), ξ, geo.leaves, pt)
    ξ
end

# Write the preconditioned residual `z = P⁻¹r/s` into the buffer of `P`, with the metric norm `s` of `r`, and
# return `z`, `s` and `√⟨r, P⁻¹r⟩`. The root is `NaN` where the product under it is negative or not finite. It
# is formed from two factors, because the product itself can leave the range for a usable `P`.
# Without a preconditioner `z = r` and `s = 1`.
_precondition!!(::Nothing, geo, pt, r, rnorm) = (r, one(rnorm), rnorm)
function _precondition!!(pc::PreconditionerState, geo, pt, r, rnorm)
    (; P, z) = pc
    LinearAlgebra.ldiv!(z, P, r)
    s = iszero(rnorm) ? one(rnorm) : rnorm
    z ./= s
    rz = inner(geo, pt, r, z)
    (z, s, 0 ≤ rz < Inf ? sqrt(s) * sqrt(rz) : oftype(rz, NaN))
end

# The inner iteration of a trial. Where a product with the preconditioner shows that it is not positive
# definite, or is not finite, the iteration starts again without one.
function _truncated_cg!!(state, method, prob, p)
    result = _truncated_cg!!(state, method, prob, p, state.preconditioner)
    result === nothing || return result
    state.preconditioner.failures += 1
    _truncated_cg!!(state, method, prob, p, nothing)
end

# Conjugate gradients on the model from `ξ = 0`, which stop at the residual `target` or at the boundary of
# the trust region. They write the step into `state.ξ` and its residual `g + Hξ` into `r`, and return whether
# all products were finite, the length of the step and whether it ends on the boundary. The direction `d` is
# the one of the textbook divided by its norm `dnorm`, and lengths enter the boundary test divided by the
# radius, so that no product of two quantities of the scale of `f` or of the radius occurs.
#
# With a preconditioner `P` all lengths are in the norm of `P`, and `rnorm` is the norm of the residual in
# that of `P⁻¹`. `P` itself is never applied: `dnorm`, `steplength` and `along = ⟨ξ, d⟩` come from
# recurrences. The result is `nothing` where a product with `P⁻¹` shows that `P` is not positive definite, or
# is not finite.
function _truncated_cg!!(state, method, prob, p, pc)
    (; geo, pt, ξ) = state
    # the Euclidean norm, which `state.gnorm` is not with a `gradient_norm` of the caller
    gnorm = _riemannian_gradient_norm(geo, pt, state.g)
    (; radius, r, d, Hd) = state.method_state
    _zero_tangent!!(ξ, geo)
    gradient_rep!!(r, geo, pt, state.g)
    _project_tangent!!(r, geo, pt)
    z, s, rnorm = _precondition!!(pc, geo, pt, r, gnorm)
    pc === nothing || rnorm > 0 || return nothing
    target = rnorm * min(one(rnorm) / 10, state.measure / state.reference)
    copy!!(d, geo, z)
    # a division, because the inverse of a subnormal norm overflows
    _neg_div_tangent!!(d, geo, rnorm / s)
    dnorm = rnorm
    steplength = along = zero(rnorm)
    for _ in 1:min(something(method.inner_iterations, typemax(Int)), _entries(geo, state.x))
        product_at!!(Hd, state, prob, d, p,
            pc === nothing ? one(rnorm) : riemannian_norm(geo, pt, d))
        κ = inner(geo, pt, d, Hd)
        isfinite(κ) || return (false, steplength, false)
        α = rnorm * (rnorm / dnorm) / κ
        pc === nothing && (along = inner(geo, pt, ξ, d))
        a, b, c = steplength / radius, α / radius, along / radius
        if κ ≤ 0 || a^2 + b * (2 * c + b) ≥ 1
            α = radius * _to_unit_sphere(a, c)
            axpby!!(ξ, geo, α, d, one(α))
            axpby!!(r, geo, α, Hd, one(α))
            return (true, radius, true)
        end
        axpby!!(ξ, geo, α, d, one(α))
        axpby!!(r, geo, α, Hd, one(α))
        _project_tangent!!(r, geo, pt)
        steplength = pc === nothing ? riemannian_norm(geo, pt, ξ) :
                     hypot(steplength, α, sqrt(2 * α) * sqrt(along))
        z, s, rnorm₊ = _precondition!!(pc, geo, pt, r, riemannian_norm(geo, pt, r))
        pc === nothing || rnorm₊ ≥ 0 || return nothing
        rnorm₊ ≤ target && break
        β = (rnorm₊ / rnorm)^2 * dnorm
        axpby!!(d, geo, -s, z, β)
        dnorm = pc === nothing ? riemannian_norm(geo, pt, d) : hypot(rnorm₊, β)
        _neg_div_tangent!!(d, geo, -dnorm)
        along = β / dnorm * (along + α)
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
