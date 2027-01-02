# `ProximalGradient`: the minimisation of a smooth function plus a nonsmooth term on the Stiefel and the
# Grassmann manifold.

## The nonsmooth term

"""
    ProximalTerm

The supertype of the convex nonsmooth terms `h` of [`ProximalGradient`](@ref). `h` is a sum over the
rows or over the entries of an ``N \\times n`` matrix. The package has
[`GeometricOptimizers.RowNormSum`](@ref) and [`GeometricOptimizers.AbsoluteSum`](@ref). A term of a caller
is a subtype with methods of

- [`GeometricOptimizers.term_value`](@ref), its value;
- [`GeometricOptimizers.prox!`](@ref), its proximal map;
- [`GeometricOptimizers.prox_jacobian!`](@ref), the product of the generalised Jacobian of that map with
  a matrix;
- [`GeometricOptimizers.is_rotation_invariant`](@ref), where the value does not depend on the basis of
  the column space. The default is `false`.

A solve converts the numbers of the two terms of the package to the element type of its iterate. It takes
those of any other term as they are, unless the term has a method of `Adapt.adapt_structure`.
"""
abstract type ProximalTerm end

"""
    term_value(h::GeometricOptimizers.ProximalTerm, x::AbstractMatrix)

The value of the nonsmooth term `h` at the matrix `x`, which can have no columns.
"""
function term_value end

"""
    prox!(P, h::GeometricOptimizers.ProximalTerm, Z, t)

Write the proximal map of `t h` at the matrix `Z`, the minimiser of
``\\|P - Z\\|_F^2 / 2 + t h(P)``, into `P` and return `P`. `P` and `Z` are two arrays.
"""
function prox! end

"""
    prox_jacobian!(W, h::GeometricOptimizers.ProximalTerm, Z, t, D)

Write the product of a generalised Jacobian at `Z` of the proximal map of `t h` with the matrix `D` into
`W` and return `W`. The Jacobian is symmetric with eigenvalues in ``[0, 1]``. `W`, `Z` and `D` are three
arrays.
"""
function prox_jacobian! end

"""
    is_rotation_invariant(h::GeometricOptimizers.ProximalTerm)

Return `true` where `h(x Q) = h(x)` for every orthogonal matrix `Q`, and `false` otherwise, which is the
default. Only an invariant term is a function on a [`GrassmannManifold`](@ref).
"""
is_rotation_invariant(::ProximalTerm) = false

function _check_term_weight(γ)
    T = float(typeof(γ))
    _check_nonnegative("γ", T, γ)
    T(γ)
end

"""
    RowNormSum(γ)

The [`GeometricOptimizers.ProximalTerm`](@ref) ``h(x) = \\gamma \\sum_i \\|x_i\\|_2`` with the rows ``x_i``
of `x`. Its proximal map sets a whole row to zero. It does not depend on the basis of the column space.
`γ` is finite and not negative.
"""
struct RowNormSum{T <: AbstractFloat} <: ProximalTerm
    γ::T
    function RowNormSum(γ::Real)
        weight = _check_term_weight(γ)
        new{typeof(weight)}(weight)
    end
end

"""
    AbsoluteSum(γ)

The [`GeometricOptimizers.ProximalTerm`](@ref) ``h(x) = \\gamma \\sum_{ij} |x_{ij}|``. Its proximal map sets
single entries to zero. It depends on the basis of the column space, so it is no function on a
[`GrassmannManifold`](@ref). `γ` is finite and not negative.
"""
struct AbsoluteSum{T <: AbstractFloat} <: ProximalTerm
    γ::T
    function AbsoluteSum(γ::Real)
        weight = _check_term_weight(γ)
        new{typeof(weight)}(weight)
    end
end

Adapt.adapt_structure(to, h::RowNormSum) = RowNormSum(Adapt.adapt(to, h.γ))
Adapt.adapt_structure(to, h::AbsoluteSum) = AbsoluteSum(Adapt.adapt(to, h.γ))

function Base.show(io::IO, h::Union{RowNormSum, AbsoluteSum})
    print(io, "GeometricOptimizers.", nameof(typeof(h)), "(", repr(h.γ), ")")
end

is_rotation_invariant(::RowNormSum) = true

# `sum` over `axes(x, 1)` without `init` is pairwise and allocates nothing, so its rounding error stays below
# the band of the acceptance test for many rows. `sum(norm, eachrow(x))` adds the terms sequentially and
# throws for a matrix without rows.
function term_value(h::RowNormSum, x::AbstractMatrix)
    isempty(axes(x, 1)) && return h.γ * zero(real(float(eltype(x))))
    h.γ * sum(i -> norm(view(x, i, :)), axes(x, 1))
end
term_value(h::AbsoluteSum, x::AbstractMatrix) = h.γ * sum(abs, x)

# The comparison with the threshold `τ` is false for `NaN`, so that a `NaN` stays in the result.
function prox!(P, h::RowNormSum, Z, t)
    τ = t * h.γ
    for (p, z) in zip(eachrow(P), eachrow(Z))
        ρ = norm(z)
        if ρ ≤ τ
            fill!(p, zero(eltype(P)))
        else
            p .= (1 - τ / ρ) .* z
        end
    end
    P
end
function prox!(P, h::AbsoluteSum, Z, t)
    τ = t * h.γ
    P .= ifelse.(abs.(Z) .≤ τ, zero(eltype(P)), Z .- copysign.(τ, Z))
    P
end

# For `τ = 0` the map is the identity, also at a zero of `Z`.
function prox_jacobian!(W, h::RowNormSum, Z, t, D)
    τ = t * h.γ
    iszero(τ) && return copyto!(W, D)
    for (w, z, d) in zip(eachrow(W), eachrow(Z), eachrow(D))
        ρ = norm(z)
        if ρ ≤ τ
            fill!(w, zero(eltype(W)))
        else
            c = τ / ρ
            a = c * (dot(z, d) / ρ) / ρ
            w .= (1 - c) .* d .+ a .* z
        end
    end
    W
end
function prox_jacobian!(W, h::AbsoluteSum, Z, t, D)
    τ = t * h.γ
    iszero(τ) && return copyto!(W, D)
    W .= ifelse.(abs.(Z) .≤ τ, zero(eltype(W)), D)
    W
end

## The method

@doc raw"""
    ProximalGradient(h; t)

The manifold proximal gradient method for the minimisation of ``F = f + h`` over a
[`StiefelManifold`](@ref) or a [`GrassmannManifold`](@ref), with the smooth objective ``f`` of an
[`OptimizationProblem`](@ref) and a convex nonsmooth term ``h``, a
[`GeometricOptimizers.ProximalTerm`](@ref) such as [`GeometricOptimizers.RowNormSum`](@ref) or
[`GeometricOptimizers.AbsoluteSum`](@ref). The problem holds ``f`` and its gradient, and the method holds
``h``.

Each step solves a proximal subproblem in the tangent space at the iterate ``x``,
```math
    V = \mathrm{argmin}_V\; \langle \nabla f(x), V \rangle + \frac{1}{2t} \|V\|_F^2 + h(x + V),
```
and moves to ``(x + V)R^{-1}`` with the Cholesky factor ``R`` of ``(x + V)^T(x + V)``. This map computes
each row from the same row of ``x + V``, so a row that the proximal map sets to zero is exactly zero in the
next iterate. A zero entry of a nonzero row stays exactly zero where every entry to its left is zero, and in
general only there, because ``R^{-1}`` adds multiples of the earlier columns to each later one.

# The step size

`t` is required, positive and finite. It scales as ``1/L``, with the Lipschitz constant ``L`` of
``\nabla f``. The solve accepts a step where
```math
    F(y) \leq F(x) - \frac{1}{2t}\|V\|_F^2
```
holds up to the rounding error of ``f`` and ``h``. Otherwise it halves `t` and solves the subproblem
again. `t` never grows in a solve, and `solve!` starts again with the `t` given here. The halving ends at
``\sqrt{n\,\epsilon}/r``, with the machine epsilon ``\epsilon`` and the measure ``r`` of the next section at
the start. The step then fails with [`GeometricOptimizers.LINESEARCH_FAILED`](@ref), or with
[`GeometricOptimizers.NONFINITE`](@ref) where the last value of ``F`` is not finite.

# The status

- `gnorm` is the measure of stationarity ``\|V\|_F/t``, because the gradient of ``f`` does not vanish at a
  minimiser of ``F``. The gradient test compares it with `g_abstol`, and with `g_reltol` times its value
  at the start.
- `f` is ``F``, and `stepnorm` is ``\|V\|_F``.
- `linesearch_failures` counts the steps in which no step size lowers ``F`` enough.

# Limits

- The start is a manifold point on the host, and the supported element types are `Float32` and `Float64`.
  On a `GrassmannManifold`, ``h`` is invariant under a change of the basis, see
  [`GeometricOptimizers.is_rotation_invariant`](@ref). A start that is no such point, one on a device,
  and a term that is not invariant raise an `ArgumentError`. The iterates on a `GrassmannManifold` do not
  depend on the basis that represents a subspace, up to rounding.
- At a start near a minimiser the measure has no scale, and the relative test is strict. The solve can then
  end with [`GeometricOptimizers.STALLED`](@ref), [`GeometricOptimizers.MAXITERS`](@ref) or
  `LINESEARCH_FAILED`: set `g_abstol`.
- A `t` far above ``1/L`` makes the measure ``r`` at the start small. The relative test is then strict, and
  the halving ends at a larger `t`, so the solve can end with `LINESEARCH_FAILED`.
- ``V`` has a rounding error of about ``\sqrt{n}\,\epsilon``, so that of the measure is about
  ``\sqrt{n}\,\epsilon/t``. For a `t` many orders of magnitude below ``1/L`` this exceeds the measure, and
  ``V`` can round to zero. The solve then reports `SUCCESS` at a point that is not stationary. Choose `t` of
  the order of ``1/L``.
- The method is of first order, and a solve can need many steps, with either term. It then ends with
  `MAXITERS` at the cap, or with `STALLED` where the steps change ``F`` by less than its rounding error.
  `max_iterations` and `max_stalls` set how long it goes on.
- Where the iteration for the subproblem ends without a solution, `t` is halved and stays smaller for the
  rest of the solve. `solver.state.method_state.t` shows this. A second `solve!` starts from the iterate with
  the `t` of the method. Without a solution for any `t`, the solve ends with `LINESEARCH_FAILED` and a `gnorm`
  of `NaN`.
- The acceptance of a step allows a rounding error of ``4\epsilon|f|`` in ``f``. That of an ``f`` that
  subtracts a large constant, or that adds many terms in `Float32`, can be larger. Steps close to the
  minimiser are then rejected, and the solve can end with `LINESEARCH_FAILED`.
- [`Optimizer`](@ref) and [`TrainingOptimizer`](@ref) do not accept the method.

# Example

```jldoctest
julia> using GeometricOptimizers: RowNormSum

julia> prob = OptimizationProblem((x, p) -> sum(abs2, x.A .- p) / 2);

julia> x, status = solve(prob, StiefelManifold([0.6; 0.8; 0.0;;]),
           ProximalGradient(RowNormSum(0.5); t = 0.5), [2.0; 0.2; 0.1;;]);

julia> status.code
SUCCESS::ReturnCode = 0x00

julia> x[2] == x[3] == 0
true
```
"""
struct ProximalGradient{H <: ProximalTerm, T <: AbstractFloat} <: OptimizerMethod
    h::H
    t::T
    function ProximalGradient(h::ProximalTerm; t::Real)
        T = float(typeof(t))
        _check_not_bool("t", t)
        _check_proximal_step(T, t)
        new{typeof(h), T}(h, T(t))
    end
end

function _check_proximal_step(::Type{T}, t) where {T}
    x = T(t)
    isfinite(x) && x > 0 || throw(ArgumentError(
        _range_message("t must be finite and positive", "t", x, t)))
    nothing
end

function Base.show(io::IO, method::ProximalGradient)
    print(io, "ProximalGradient(", repr(method.h), "; t = ", repr(method.t), ")")
end

function change_precision(::Type, ::ProximalGradient)
    throw(ArgumentError(
        "`ProximalGradient` runs in a solve of an `OptimizationProblem`; `Optimizer` and " *
        "`TrainingOptimizer` do not accept it"))
end

function core_method(::Type{T}, method::ProximalGradient) where {T}
    _check_proximal_step(T, method.t)
    ProximalGradient(Adapt.adapt(ToEltype{T}(), method.h); t = T(method.t))
end

_method_representation(::ProximalGradient) = Ambient()

function _check_method_start(method::ProximalGradient, x₀)
    x₀ isa Union{StiefelManifold, GrassmannManifold} || throw(ArgumentError(
        "`ProximalGradient` runs on a `StiefelManifold` or a `GrassmannManifold`, not on a " *
        "$(nameof(typeof(x₀)))"))
    _geo_backend(x₀) isa CPU || throw(ArgumentError(
        "`ProximalGradient` runs on the host, and the start is on $(_geo_backend(x₀))"))
    x₀ isa GrassmannManifold && !is_rotation_invariant(method.h) &&
        throw(ArgumentError(
            "$(method.h) is not invariant under a change of the basis of a subspace, so it is no " *
            "function on a `GrassmannManifold`"))
    nothing
end

## The composite objective

# `f + h` as the objective of the solve core. The gradient of the problem stays that of `f`.
struct CompositeObjective{F, H <: ProximalTerm}
    f::F
    h::H
end
(c::CompositeObjective)(x, p) = c.f(x, p) + term_value(c.h, x.A)

struct CompositeValueAndGradient{VG, H <: ProximalTerm}
    value_and_gradient::VG
    h::H
end
function (c::CompositeValueAndGradient)(g, x, p)
    c.value_and_gradient(g, x, p) + term_value(c.h, x.A)
end

_composite(::Nothing, h) = nothing
_composite(value_and_gradient, h) = CompositeValueAndGradient(value_and_gradient, h)

# An automatic gradient differentiates `f` alone.
_manifold_objective(c::CompositeObjective, x::StiefelManifold) = _manifold_objective(c.f, x)
function _manifold_objective(c::CompositeObjective, x::GrassmannManifold)
    _manifold_objective(c.f, x)
end

function init(
        prob::OptimizationProblem, x₀, method::ProximalGradient, p = nothing; kwargs...)
    check_start(prob, x₀)
    _check_method_start(method, x₀)
    core = core_method(_leaf_eltype(x₀), method)
    composite = OptimizationProblem(CompositeObjective(prob.f, core.h);
        gradient = prob.gradient,
        value_and_gradient = _composite(prob.value_and_gradient, core.h))
    @invoke init(composite::OptimizationProblem, x₀::Any, core::Any, p::Any; kwargs...)
end

## The subproblem in the tangent space

# The arrays of one solution of the subproblem: `N × n` matrices, then `n × n` matrices.
struct ProximalWorkspace{A <: AbstractMatrix}
    H::A    # the tangent projection of the gradient
    Z::A    # the argument of the proximal map
    P::A    # its value
    xD::A
    W::A
    M::A    # the multiplier of the tangent condition, and its trial
    M_trial::A
    E::A    # the residual of the tangent condition
    xᵀx::A
    d::A    # the Newton direction, and the vectors of the conjugate gradients
    r::A
    q::A
    Jq::A
end

"""
    ProximalGradientState

The state of a [`ProximalGradient`](@ref) solve: the step size `t`, and the solution `V` of the subproblem
at the iterate with its norm `vnorm`, which is `NaN` where the subproblem has no solution there.
"""
mutable struct ProximalGradientState{T <: AbstractFloat, A <: AbstractMatrix{T}}
    const V::A
    t::T
    vnorm::T
    const ws::ProximalWorkspace{A}
end

function init_method_state(method::ProximalGradient, geo, pt)
    n = size(pt, 2)
    ws = ProximalWorkspace(ntuple(_ -> similar(pt.A), 5)..., ntuple(_ -> similar(pt.A, n, n), 8)...)
    ProximalGradientState(fill!(similar(pt.A), 0), method.t, oftype(method.t, NaN), ws)
end

function reset_method!!(state, method::ProximalGradient)
    state.method_state.t = method.t
    state
end

# A copy shares the workspace, which holds nothing between two solutions.
function _alloc_method_state_like(ms::ProximalGradientState)
    ProximalGradientState(similar(ms.V), ms.t, ms.vnorm, ms.ws)
end
function _copy_method_state!!(dest::ProximalGradientState, src::ProximalGradientState)
    copyto!(dest.V, src.V)
    dest.t, dest.vnorm = src.t, src.vnorm
    dest
end

# The tangent condition at `x` is `sym(xᵀV) = 0` on the Stiefel manifold, and `xᵀV = 0` on the Grassmann
# manifold. `_constrained!` maps `xᵀV` to the left-hand side.
_constrained!(E, ::GrassmannManifold) = E
function _constrained!(E, ::StiefelManifold)
    for j in axes(E, 2), i in 1:j

        E[i, j] = E[j, i] = (E[i, j] + E[j, i]) / 2
    end
    E
end

# Write the tangent projection of `G` in the Euclidean metric into `H`. `S` is scratch.
function _tangent_projection!(H, S, x, G)
    _constrained!(mul!(S, x.A', G), x)
    copyto!(H, G)
    mul!(H, x.A, S, -one(eltype(H)), one(eltype(H)))
end

# Evaluate the residual `E` of the tangent condition at the multiplier `M`, with `Z`, `P` and `V`, and
# return its norm.
function _residual!(V, ws, x, h, t, M)
    (; H, Z, P, E) = ws
    Z .= x.A .- t .* H
    mul!(Z, x.A, M, -one(t), one(t))
    prox!(P, h, Z, t)
    V .= P .- x.A
    _constrained!(mul!(E, x.A', V), x)
    norm(E)
end

# The dual function, whose gradient is `-E`, at the multiplier `M` of the last `_residual!`.
function _dual_value(ws, h, t::T, M) where {T}
    (; Z, P, xᵀx) = ws
    T(dot(Z, P) - dot(P, P) / 2 - t * term_value(h, P) + dot(M, xᵀx))
end

# Solve `(J + μI) d = E` by conjugate gradients, with `J[d] = xᵀ D(Z)[x d]` and the generalised Jacobian `D`
# of the proximal map.
function _newton_direction!(ws, x, h, t, e)
    (; Z, xD, W, E, d, r, q, Jq) = ws
    μ = oftype(t, 0.1) * min(oftype(t, 0.01), e)
    target = min(oftype(t, 0.1), e) * e
    fill!(d, zero(t))
    copyto!(r, E)
    copyto!(q, r)
    ρ = dot(r, r)
    for _ in 1:max(10, 2 * length(E))
        prox_jacobian!(W, h, Z, t, mul!(xD, x.A, q))
        _constrained!(mul!(Jq, x.A', W), x)
        Jq .+= μ .* q
        α = ρ / dot(q, Jq)
        d .+= α .* q
        r .-= α .* Jq
        ρ_new = dot(r, r)
        sqrt(ρ_new) ≤ target && break
        q .= r .+ (ρ_new / ρ) .* q
        ρ = ρ_new
    end
    d
end

# Solve the subproblem at `x` with the step size `t` by a regularised semismooth Newton method for the
# multiplier, from the multiplier 0. `ws.H` holds the gradient. Write the solution into `V` and return
# whether it satisfies the tangent condition.
function _solve_subproblem!(V, ws, x, h, t::T) where {T}
    (; Z, M, M_trial, E, xᵀx, d) = ws
    mul!(xᵀx, x.A', x.A)
    fill!(M, zero(T))
    e = _residual!(V, ws, x, h, t, M)
    cap = 50 + 10 * length(M)
    for step in 0:cap
        z_norm = norm(Z)
        isfinite(e) && isfinite(z_norm) || return false
        e ≤ 2 * eps(T) * sqrt(T(size(x, 2))) * max(one(T), z_norm) && return true
        step < cap || return false
        ψ = _dual_value(ws, h, t, M)
        # the rounding error of `ψ`, which exceeds its decrease close to the solution
        band = 4 * eps(T) * (abs(ψ) + dot(Z, Z))
        _newton_direction!(ws, x, h, t, e)
        descent = dot(E, d)
        σ = one(T)
        accepted = false
        for _ in 0:30
            M_trial .= M .+ σ .* d
            e_trial = _residual!(V, ws, x, h, t, M_trial)
            if e_trial ≤ e / 2 ||
               _dual_value(ws, h, t, M_trial) ≤ ψ - T(1e-4) * σ * descent + band
                e = e_trial
                accepted = true
                break
            end
            σ /= 2
        end
        accepted || return false
        copyto!(M, M_trial)
    end
    false
end

# Solve the subproblem at the iterate of `state` with the step size `t`, halved up to 60 times where it has
# no solution, but not below `t_min`. Without a solution the step size of the state stays, and `vnorm` is
# `NaN`.
function _solve_tangent_step!(state, method, t, t_min)
    (; pt, g) = state
    ms = state.method_state
    ms.vnorm = oftype(t, NaN)
    _tangent_projection!(ms.ws.H, ms.ws.E, pt, g)
    for _ in 0:60
        if _solve_subproblem!(ms.V, ms.ws, pt, method.h, t)
            vnorm = norm(ms.V)
            if isfinite(vnorm / t)
                ms.t = t
                ms.vnorm = vnorm
            end
            break
        end
        t /= 2
        t > zero(t) && t ≥ t_min || break
    end
    state
end

# The smallest step size of a solve. Below it the rounding error of `‖V‖/t` exceeds `√eps(T)` times the
# measure at the start, and `V` can round to zero at a point that is not stationary.
function _smallest_step(state)
    T = typeof(state.f)
    sqrt(size(state.pt, 2) * eps(T)) / state.reference
end

## The hooks of the solve core

# The core calls this once per iterate, after it has set the point and the gradient, so the subproblem is
# solved here, and `direction!!` takes its solution. `held` is `false` only in the evaluation of a start,
# which has no reference measure yet.
function stationarity(state, method::ProximalGradient)
    ms = state.method_state
    t_min = state.held ? _smallest_step(state) : zero(state.f)
    _solve_tangent_step!(state, method, ms.t, t_min)
    ms.vnorm / ms.t
end

function direction!!(state, ::ProximalGradient)
    copyto!(state.ξ, state.method_state.V)
    state
end

# Write `(x + V) R⁻¹` into the trial point, and return whether the factorisation succeeds.
function _proximal_trial_point!!(state)
    (; V, ws) = state.method_state
    ws.xD .= state.pt.A .+ V
    Q = _cholesky_qr2(ws.xD)
    Q === nothing && return false
    copyto!(state.y.A, Q)
    state.yα = one(state.yα)
    true
end

# Evaluate the trial point into the record of the step 1, and return its value. The gradient comes with the
# value only where the problem has no other source of it. The slope stays empty: the one of the geometry
# belongs to another retraction.
function _evaluate_trial!!(state, prob, p)
    trial = trial!!(state, one(state.f), false)
    if prob.gradient === nothing
        _record_value!!(trial, both_at!!(trial.g, state, prob, state.y_x, p))
        trial.has_g = true
    else
        _record_value!!(trial, value_at(state, prob, state.y_x, p))
    end
    trial.f
end

function accept!!(state, method::ProximalGradient, prob, p)
    ms = state.method_state
    F = state.f
    T = typeof(F)
    # the rounding error of the value, from `|f| + |h|`, because `f` and `h` can cancel
    h = T(term_value(method.h, state.pt.A))
    band = 4 * eps(T) * (abs(F - h) + abs(h))
    t_min = _smallest_step(state)
    F_trial = F
    while !isnan(ms.vnorm)
        if _proximal_trial_point!!(state)
            F_trial = _evaluate_trial!!(state, prob, p)
            if isfinite(F_trial) && F_trial ≤ F - ms.vnorm * (ms.vnorm / ms.t) / 2 + band
                trial = trial!!(state, one(T), false)
                if !trial.has_g
                    gradient_at!!(trial.g, state, prob, state.y_x, p)
                    trial.has_g = true
                end
                code = take_step!!(state, method, prob, p, one(T))
                code === SUCCESS && (state.stepnorm = ms.vnorm)
                return code
            end
        end
        ms.t / 2 ≥ t_min || break
        _solve_tangent_step!(state, method, ms.t / 2, t_min)
        direction!!(state, method)
        clear_trials!!(state)
    end
    state.linesearch_failures += 1
    isfinite(F_trial) ? LINESEARCH_FAILED : NONFINITE
end
