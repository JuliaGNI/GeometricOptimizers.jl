# `BarzilaiBorwein` on the solve core: steepest descent whose step size is a quotient of inner products of
# the last step and the change of the gradient along it.

@doc raw"""
    BarzilaiBorwein(; variant = :alternating, α_min = 1e-10, α_max = 1e10, linesearch = nothing,
        representation = nothing)

Steepest descent with the step sizes of Barzilai and Borwein [barzilai1988two](@cite), on a manifold in the
form of Iannazzo and Porcelli [iannazzo2018riemannian](@cite), for a solve of an
[`OptimizationProblem`](@ref) on a plain `AbstractArray`, a [`StiefelManifold`](@ref), a
[`GrassmannManifold`](@ref), a [`SymplecticStiefelManifold`](@ref), a [`BiorthogonalManifold`](@ref) or a
[`NeuralNetworkParameters.NetworkParameters`](@extref) tree of them. It runs on the host and, without a
[`SymplecticStiefelManifold`](@ref), on a device.

The direction is ``\xi = -\lambda\,\mathrm{grad} f(x)``. A step of the length ``\alpha`` along it leads to
``x_+``, and with the transport ``T`` of tangent vectors from ``x`` to ``x_+`` it gives the pair
```math
s = \alpha T\xi , \qquad y = \mathrm{grad} f(x_+) - T\,\mathrm{grad} f(x) .
```
The next ``\lambda`` is one of the two quotients
```math
\lambda_\mathrm{BB1} = \frac{\langle s, s \rangle}{\langle s, y \rangle} , \qquad
\lambda_\mathrm{BB2} = \frac{\langle s, y \rangle}{\langle y, y \rangle} ,
```
in the metric at ``x_+``, clamped to ``[\alpha_\mathrm{min}, \alpha_\mathrm{max}]``. A step keeps one tangent
vector and two scalars. A tree has one ``\lambda`` and one ``\alpha`` for all its leaves, from the products
summed over them. The section [The Barzilai–Borwein step sizes](@ref) of the manual derives the quotients.

# Options

- `variant`: `:bb1` and `:bb2` take the quotient of that name in every step. `:alternating` takes BB1 for the
  first pair, BB2 for the second, and so on. Any other symbol raises an `ArgumentError`.
- `α_min`, `α_max`: the bounds of ``\lambda``, with `0 < α_min ≤ α_max < Inf` also in the element type of the
  iterate; anything else raises an `ArgumentError`. ``\lambda`` approximates an inverse curvature of `f`, so a
  problem whose inverse curvatures leave `[1e-10, 1e10]` needs other bounds than the defaults. In `Float16`
  the defaults are out of range.
- `linesearch`: `Static`, `Backtracking`, `Bisection` or `StrongWolfe` of GeometricSolvers, which starts from
  the step ``\alpha = 1``. `nothing` is `Backtracking(; nonmonotone = 0.85)`.
- `representation`: [`GeometricOptimizers.Lift`](@ref) or [`GeometricOptimizers.Ambient`](@ref), the form of a
  tangent vector on a manifold, and with it the transport. `nothing` is
  `Ambient(; transport = RotationTransport())` on a [`StiefelManifold`](@ref) and a
  [`GrassmannManifold`](@ref), and `Lift()` on a [`SymplecticStiefelManifold`](@ref) and a
  [`BiorthogonalManifold`](@ref), which have no `Ambient`.

# The step size without a pair

The first step has ``\lambda = 1/\|\mathrm{grad} f(x)\|`` in the metric, clamped to the bounds, so its full
length is 1 where no bound acts. So has a step after a pair with ``\langle s, y \rangle \leq 0`` or a product
that is not finite. Such a pair does not count in the alternation.

``\lambda`` survives new parameters and an edit of an array iterate. An edit of a manifold leaf between two
steps clears ``\lambda`` and the alternation for the whole tree, and so does a new solve.

# The non-monotone search

The default search compares a trial with a reference value, a weighted average of the values of the earlier
iterates [zhang2004nonmonotone](@cite), so `f` can rise from one step to the next. The result of a solve is
therefore the last iterate, and not the one with the smallest value.
[`GeometricOptimizers.step!!`](@ref)`(solver, p)` starts the average again, so a loop that calls only this form
has a monotone search.

The iterates do not depend on the section that `Lift` completes a manifold point with, and so not on the
`rng` of the solve, up to rounding. With the canonical metric and [`Cayley`](@ref), `Lift` and
`Ambient(; transport = RotationTransport())` give the same iterates.

An [`Optimizer`](@ref), a [`CompositeMethod`](@ref) and the training loop
[`TrainingOptimizer`](@ref)`(prob, x₀, method, p)` do not take this method. A pair needs two gradients with the
same parameters, which a training loop does not evaluate.

```jldoctest; setup = :(using GeometricOptimizers)
julia> prob = OptimizationProblem((x, p) -> (x[1] - 1)^2 + 10 * (x[2] + 2)^2);

julia> x, status = solve(prob, [0.0, 0.0], BarzilaiBorwein());

julia> status.code, round.(x; digits = 4)
(GeometricSolvers.SUCCESS, [1.0, -2.0])
```
"""
struct BarzilaiBorwein{V, T <: AbstractFloat,
    L <: Union{Nothing, GeometricSolvers.LineSearch},
    R <: Union{Nothing, Representation}} <: OptimizerMethod
    α_min::T
    α_max::T
    linesearch::L
    representation::R
    function BarzilaiBorwein{V, T}(α_min, α_max, linesearch = nothing,
            representation = nothing) where {V, T <: AbstractFloat}
        V in (:alternating, :bb1, :bb2) || throw(ArgumentError(
            "`variant` of a `BarzilaiBorwein` is `:alternating`, `:bb1` or `:bb2`, got `$(repr(V))`"))
        for (name, value) in (("α_min", α_min), ("α_max", α_max))
            value isa Real && !(value isa Bool) || throw(ArgumentError(
                "`$name` of a `BarzilaiBorwein` is a real number, not $(repr(value))"))
        end
        0 < T(α_min) ≤ T(α_max) < Inf || throw(ArgumentError(
            "`BarzilaiBorwein` needs `0 < α_min ≤ α_max < Inf` in $T, got `α_min = $α_min` and " *
            "`α_max = $α_max`"))
        _check_core_linesearch(linesearch)
        _check_core_representation(representation)
        new{V, T, typeof(linesearch), typeof(representation)}(
            α_min, α_max, linesearch, representation)
    end
end

# Constant propagation carries a literal `variant` into the type.
Base.@constprop :aggressive function BarzilaiBorwein(;
        variant::Symbol = :alternating, α_min = 1e-10, α_max = 1e10,
        linesearch = nothing, representation = nothing)
    T = α_min isa Real && α_max isa Real ?
        typeof(float(one(promote_type(typeof(α_min), typeof(α_max))))) : Float64
    BarzilaiBorwein{variant, T}(α_min, α_max, linesearch, representation)
end

# `variant` is a type parameter, so that the method is `isbits`.
@inline function Base.getproperty(method::BarzilaiBorwein{V}, name::Symbol) where {V}
    name === :variant ? V : getfield(method, name)
end
function Base.propertynames(::BarzilaiBorwein)
    (:variant, :α_min, :α_max, :linesearch, :representation)
end

function change_precision(::Type, ::BarzilaiBorwein)
    throw(ArgumentError(
        "`BarzilaiBorwein` solves an `OptimizationProblem`, through `solve` or `init`, and no " *
        "`Optimizer`"))
end

function core_method(::Type{T}, method::BarzilaiBorwein{V}) where {T, V}
    ls = _adapt_linesearch(
        T, method.linesearch, GeometricSolvers.Backtracking(; nonmonotone = 0.85))
    BarzilaiBorwein{V, T}(method.α_min, method.α_max, ls, method.representation)
end

function _method_representation(method::BarzilaiBorwein)
    something(method.representation, RepresentationPerLeaf())
end

"""
    BarzilaiBorweinState

The state of [`BarzilaiBorwein`](@ref) on the solve core: the step size `λ`, and `bb1`, which says whether the
next pair of the alternating variant gives BB1. A positive `λ` comes from a pair. Any other says that there is
no pair, and the step then writes the negative of its own step size there. `y` is scratch for the change of the
gradient.
"""
mutable struct BarzilaiBorweinState{T <: AbstractFloat, V}
    const y::V
    λ::T
    bb1::Bool
end

function init_method_state(::BarzilaiBorwein, geo, pt)
    BarzilaiBorweinState(zero_vector(geo, pt), zero(_geo_eltype(geo)), true)
end

function reset_method!!(state, ::BarzilaiBorwein)
    ms = state.method_state
    ms.λ = zero(ms.λ)
    ms.bb1 = true
    state
end

# A saved state holds the two scalars alone: no step reads the scratch of an earlier one.
function _alloc_method_state_like(ms::BarzilaiBorweinState)
    BarzilaiBorweinState(ms.y, ms.λ, ms.bb1)
end
function _copy_method_state!!(dest::BarzilaiBorweinState, src::BarzilaiBorweinState)
    dest.λ = src.λ
    dest.bb1 = src.bb1
    dest
end

# One step size serves all leaves, so a changed manifold leaf clears it for the whole tree.
function _invalidate_method_frame!!(state, method::BarzilaiBorwein, changed)
    _any_changed(changed) ? reset_method!!(state, method) : state
end

function direction!!(state, method::BarzilaiBorwein)
    (; geo, pt) = state
    ms = state.method_state
    state.ξ = gradient_rep!!(state.ξ, geo, pt, state.g)
    if !(ms.λ > 0)
        ms.λ = -clamp(
            inv(riemannian_norm(geo, pt, state.ξ)), method.α_min, method.α_max)
    end
    state.ξ = scale!!(state.ξ, geo, -abs(ms.λ))
    state
end

# The transported direction `Tξ` holds both halves of the pair: `s = αTξ`, and the old gradient is
# `−ξ/λ`, so that `y = grad f(x₊) + Tξ/λ`.
function update_method!!(
        state, method::BarzilaiBorwein{V}, α, step, prev_pt, prev_g) where {V}
    (; geo, pt) = state
    ms = state.method_state
    λ = abs(ms.λ)
    ξ = state.ξ = transport!!(state.ξ, geo, prev_pt, step, pt)
    copy!!(ms.y, geo, ξ)
    axpby!!(ms.y, geo, one(λ), _grad_rep_tmp!!(geo, pt, state.g), inv(λ))
    ms.λ = _pair_step_size(V === :bb1 || V === :alternating && ms.bb1,
        α * riemannian_norm(geo, pt, ξ), α * inner(geo, pt, ξ, ms.y),
        riemannian_norm(geo, pt, ms.y), method.α_min, method.α_max)
    ms.λ > 0 && (ms.bb1 = !ms.bb1)
    state
end

# The step size of a pair from `‖s‖`, `⟨s, y⟩` and `‖y‖`: BB1 or BB2 within the bounds, and 0 where the pair
# is not usable. The quotients are formed without the squares of the norms.
function _pair_step_size(bb1::Bool, ns::T, sy::T, ny::T, α_min::T, α_max::T) where {T}
    0 < sy < T(Inf) || return zero(T)
    λ = bb1 ? (ns / sy) * ns : (sy / ny) / ny
    isnan(λ) ? zero(T) : clamp(λ, α_min, α_max)
end
