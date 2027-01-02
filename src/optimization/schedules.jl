# The step-size schedules of the training loop: `isbits` callables from the schedule index to the step
# size.

@doc raw"""
    LinearDecay(; η, n, warmup = 0)

The linear decay schedule of [defazio2023optimal; Equation (1)](@cite), with an optional linear
warm-up. It maps the schedule index ``t = 1, \ldots, n`` to the step size
```math
\alpha(t) = \begin{cases}
    \eta\,t/w, & t < w, \\
    \eta\,(n + 1 - t)/(n + 1 - w), & t \geq w,
\end{cases}
\qquad w = \mathtt{warmup},
```
which is ``\eta\,(1 - t/(n + 1))`` without a warm-up. With a warm-up it grows linearly to ``\eta`` at
``t = w`` and decays linearly from there. The last index `n` still takes a step, of length
``\eta/(n + 1 - w)``.

- `η`: the largest step size with a warm-up, and the limit ``\alpha(0)`` without one; finite and
  positive.
- `n`: the last index, at least 1. An index outside `1:n` raises an `ArgumentError`, because a step
  size of 0 trains nothing and says nothing.
- `warmup`: the index at which the warm-up ends, `0 ≤ warmup ≤ n`. With `1` the schedule starts at
  `η`, and with `0` at ``\eta\,n/(n + 1)``.

A `Bool` raises an `ArgumentError` for each of them. [`TrainingOptimizer`](@ref) converts `η` to the
element type of the parameters. *The Training Step* in the manual derives the formula and states what
the paper proves.

# Examples

```jldoctest; setup = :(using GeometricOptimizers)
schedule = LinearDecay(; η = 1.0, n = 5, warmup = 2)
schedule.(1:5)

# output

5-element Vector{Float64}:
 0.5
 1.0
 0.75
 0.5
 0.25
```
"""
struct LinearDecay{T <: AbstractFloat}
    η::T
    n::Int
    warmup::Int

    function LinearDecay{T}(η, n, warmup) where {T <: AbstractFloat}
        _check_step_size("η", T, η)
        _check_not_bool("n", n)
        _check_not_bool("warmup", warmup)
        # `n + 1` is formed in `Int`
        1 ≤ n < typemax(Int) ||
            throw(ArgumentError("n must satisfy 1 ≤ n < typemax(Int), got $(n)"))
        0 ≤ warmup ≤ n ||
            throw(ArgumentError("warmup must satisfy 0 ≤ warmup ≤ n = $(n), got $(warmup)"))
        new{T}(T(η), Int(n), Int(warmup))
    end
end

function LinearDecay(; η::Real, n::Integer, warmup::Integer = 0)
    LinearDecay{typeof(float(η))}(η, n, warmup)
end

function (s::LinearDecay{T})(t::Integer) where {T}
    _check_not_bool("t", t)
    (; η, n, warmup) = s
    1 ≤ t ≤ n || throw(ArgumentError(
        "the schedule index $(t) is outside 1:$(n), the horizon of this `LinearDecay`"))
    t < warmup ? η * (T(t) / T(warmup)) : η * (T(n + 1 - t) / T(n + 1 - warmup))
end

# A step size given at construction, as `T` holds it.
function _check_step_size(name, ::Type{T}, given) where {T}
    _check_not_bool(name, given)
    x = T(given)
    isfinite(x) && x > 0 ||
        throw(ArgumentError(_range_message("$(name) must be finite and positive", name, x, given)))
    nothing
end

# The schedule of a training loop on parameters of the element type `T`: a number is a constant
# schedule, and a schedule of this package holds its numbers in `T`.
function _schedule(::Type{T}, step_size) where {T}
    s = _convert_schedule(T, step_size)
    isbits(s) || throw(ArgumentError(
        "a step-size schedule is an `isbits` callable, because the saved state does not hold it; " *
        "a $(typeof(s)) is not"))
    applicable(s, 1) || throw(ArgumentError(
        "`step_size` is a number or a callable from the schedule index to the step size, or a rule " *
        "such as `StochasticPolyak`, not a $(typeof(s))"))
    s
end
# A rule is no callable: a step gets its length from the rule after the evaluation of its batch.
_schedule(::Type{T}, rule::StepSizeRule) where {T} = _convert_rule(T, rule)
function _convert_schedule(::Type{T}, η::Real) where {T}
    _check_step_size("step_size", T, η)
    Returns(T(η))
end
_convert_schedule(::Type{T}, s::DecayingStatic) where {T} = change_precision(T, s)
_convert_schedule(::Type{T}, s::LinearDecay) where {T} = LinearDecay{T}(s.η, s.n, s.warmup)
_convert_schedule(::Type, s) = s

# The step size of `schedule` at the index `t` in `T`. Zero is a step of length 0: a decaying schedule
# reaches it by underflow.
function _step_size_at(::Type{T}, schedule::S, t::Int) where {T, S}
    η = schedule(t)
    η isa Real && !(η isa Bool) || throw(ArgumentError(
        "the step size at the schedule index $(t) is a number, not $(repr(η))"))
    α = T(η)
    isfinite(α) && α ≥ 0 || throw(ArgumentError(
        "the step size at the schedule index $(t) must be finite and nonnegative in $(T), got $(η)"))
    α
end
_step_size_at(::Type, rule::StepSizeRule, ::Int) = rule
