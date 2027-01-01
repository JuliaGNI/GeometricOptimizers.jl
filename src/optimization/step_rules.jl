# The step-size rules of the training loop: `isbits` options from which a step finds its length after the
# evaluation of its batch.

# A rule has a method of `_convert_rule` and one of `_take_step!!`. It is no schedule: it is not callable,
# and it does not read the schedule index.
abstract type StepSizeRule end

@doc raw"""
    StochasticPolyak(; α_max, c = 1/2, f_min = 0)

The bounded stochastic Polyak step size of [loizou2021stochastic](@cite), for the keyword `step_size` of
[`TrainingOptimizer`](@ref)`(prob, x₀, method, p)`. On a batch with the loss ``f`` and its Riemannian
gradient at the iterate ``x`` the step size is
```math
\alpha = \min\left(\frac{f(x) - f_{\min}}{c\,\lVert\operatorname{grad} f(x)\rVert_x^2},\ \alpha_{\max}\right).
```
It needs no evaluation beyond the value and the gradient of the step. On a parameter tree it is one
number for all leaves, from the loss of the batch and the [`GeometricOptimizers.riemannian_norm`](@ref)
of the gradient over the whole tree. The cap `α_max` of a method then shortens the step of its own leaf,
as for a schedule.

- `α_max`: the largest step size; positive, and `Inf` for none. It has no default, because it depends on
  the scale of the loss. Where the loss does not reach `f_min`, a step without a bound becomes long near
  the minimizer: `1 + x^2/2` at `x = 0.01` gives a step to about `-200`.
- `c`: finite and positive. The paper states a rate for `c ≥ 1/2` and for `c = 1`.
- `f_min`: a lower bound of the loss of every batch, finite, and possibly negative. Where the loss of a
  batch is at or below it, the step has length 0. An `f_min` above the loss of every batch therefore stops
  the iterate, and a `stepnorm` of 0 in the status shows it.

A step of length 0, also at a zero gradient, counts and updates the memory of the method. The rule reads
the gradient and not the direction of the method.

**Assumptions.** The formula minimizes a bound that holds for a convex ``f`` and the step of
[`GradientMethod`](@ref) on a vector space. The rates of the paper lead to the solution under
interpolation, where one point minimizes the loss of every batch, and without it to a neighborhood that
grows with `α_max`. None covers a manifold leaf or a method with memory. *The Training Step* in the
manual has the derivation and the conditions.

A `Bool`, a `NaN`, and a number that leaves its range in the element type of the parameters raise an
`ArgumentError`.

# Examples

```jldoctest; setup = :(using GeometricOptimizers)
loss = OptimizationProblem((x, batch) -> sum(abs2, x .- batch) / 2)
opt = TrainingOptimizer(loss, [0.0], GradientMethod(), 2.0;
    step_size = StochasticPolyak(; α_max = 10, c = 1))
GeometricOptimizers.step!!(opt, 2.0)
opt.solver.state.x

# output

1-element Vector{Float64}:
 1.0
```
"""
struct StochasticPolyak{T <: AbstractFloat} <: StepSizeRule
    c::T
    f_min::T
    α_max::T

    function StochasticPolyak{T}(c, f_min, α_max) where {T <: AbstractFloat}
        _check_positive("α_max", T, α_max)
        isinf(α_max) || _check_step_size("α_max", T, α_max)
        _check_step_size("c", T, c)
        _check_not_bool("f_min", f_min)
        f = T(f_min)
        isfinite(f) || throw(ArgumentError(
            _range_message("f_min must be finite", "f_min", f, f_min)))
        new{T}(T(c), f, T(α_max))
    end
end

function StochasticPolyak(; α_max::Real, c::Real = 1 / 2, f_min::Real = 0)
    T = float(promote_type(typeof(α_max), typeof(c), typeof(f_min)))
    StochasticPolyak{T}(c, f_min, α_max)
end

@doc raw"""
    StochasticArmijo(; α_max, c = 1/10)

The stochastic Armijo line search of [vaswani2019painless](@cite), for the keyword `step_size` of
[`TrainingOptimizer`](@ref)`(prob, x₀, method, p)`. Each step searches along the direction ``\xi`` of the
method, with the loss ``f`` of its own batch, for a step size that passes the test
```math
f(R_x(\alpha\xi)) \leq f(x) + c\,\alpha\,\langle \operatorname{grad} f(x), \xi \rangle_x,
```
where ``R`` is the retraction. The search is `GeometricSolvers.Backtracking` with `expand = true`. Each
trial costs one value of the loss, and no gradient.

- `α_max`: the largest step size and the start of the first search; finite and positive. It has no
  default, because it depends on the scale of the loss.
- `c`: `0 < c < 1`. The default is the value of the experiments in the paper.

Each later search starts at the last step that a search accepted with `SUCCESS`, and lengthens it in at
most three more trials, each by a factor of at most 10. The ceiling of a search is the smallest of `α_max`,
the bound [`GeometricOptimizers.αmax`](@ref) of the retraction, and the caps of the methods of all leaves,
because one search has one step for the whole iterate.

`linesearch_failures` of the status counts the searches without `SUCCESS`, and the start of the next
search stays after one. Where the direction does not descend, or the last trial raises the loss, the step
has length 0; it still counts, and the method updates its memory. A last trial that keeps or lowers the
loss is taken. Where the slope or the last trial is not finite, the code is `NONFINITE` and the
iterate stays.

**Assumptions.** Each step lowers the loss of its batch and says nothing about the other batches. The rates
of the paper are for stochastic gradient descent on a vector space, for convex losses with interpolation,
where one point minimizes the loss of every batch, and for another search: it starts at `α_max` each time
and takes the largest step that passes. A method with memory, such as [`Adam`](@ref), runs with the rule,
and can diverge with a large `α_max`. *The Training Step* in the manual has a measurement and the
conditions of the theorems.

A `Bool`, a `NaN`, and a number that leaves its range in the element type of the parameters raise an
`ArgumentError`. The rule is no `linesearch` of a method.

# Examples

```jldoctest; setup = :(using GeometricOptimizers)
loss = OptimizationProblem((x, batch) -> 2 * sum(abs2, x .- batch))
opt = TrainingOptimizer(loss, [0.0], GradientMethod(), 2.0; step_size = StochasticArmijo(; α_max = 1))
status = GeometricOptimizers.step!!(opt, 2.0)
opt.solver.state.x, status.f_calls, status.g_calls

# output

([2.0], 3, 1)
```
"""
struct StochasticArmijo{T <: AbstractFloat} <: StepSizeRule
    c::T
    α_max::T

    function StochasticArmijo{T}(c, α_max) where {T <: AbstractFloat}
        _check_step_size("α_max", T, α_max)
        _check_not_bool("c", c)
        0 < T(c) < 1 || throw(ArgumentError(
            _range_message("c must satisfy 0 < c < 1", "c", T(c), c)))
        new{T}(T(c), T(α_max))
    end
end

function StochasticArmijo(; α_max::Real, c::Real = 1 / 10)
    StochasticArmijo{float(promote_type(typeof(α_max), typeof(c)))}(c, α_max)
end

function _convert_rule(::Type{T}, r::StochasticPolyak) where {T}
    StochasticPolyak{T}(r.c, r.f_min, r.α_max)
end
_convert_rule(::Type{T}, r::StochasticArmijo) where {T} = StochasticArmijo{T}(r.c, r.α_max)

# The step at which the first search starts. Only a `StochasticArmijo` has a search.
_first_search_start(::Type{T}, _) where {T} = T(NaN)
_first_search_start(::Type{T}, rule::StochasticArmijo) where {T} = rule.α_max

"""
    _take_step!!(opt, step_size, p)

Move the iterate of the training loop `opt` along the direction that its state holds, by the number
`step_size` or by the step that the rule `step_size` finds on the batch `p`. Return `MAXITERS`, or
`NONFINITE` where the iterate and the memory of the method stay as they were.
"""
function _take_step!!(opt, α::AbstractFloat, _)
    (; state, method) = opt.solver
    _cap_direction!!(state, method, α)
    _move!!(state, method, α)
end

function _take_step!!(opt, rule::StochasticPolyak, p)
    (; f, gnorm) = opt.solver.state
    _take_step!!(opt, _polyak_step(rule, f, gnorm), p)
end

# The square of the norm is not formed, because it leaves the range of `T` before the quotient does.
function _polyak_step(rule, f, gnorm)
    gap = f - rule.f_min
    gap > 0 && gnorm > 0 || return zero(f)
    min((gap / gnorm) / (rule.c * gnorm), rule.α_max)
end

function _take_step!!(opt, rule::StochasticArmijo, p)
    (; state, method, prob) = opt.solver
    (; geo, pt, ξ, g, f) = state
    clear_trials!!(state)
    ceiling = min(rule.α_max, αmax(geo, pt, ξ), _method_αmax(state, method))
    search = GeometricSolvers.Backtracking(;
        c₁ = rule.c, p = oftype(rule.c, 1 / 2), expand = true)
    result = GeometricSolvers.linesearch(search, ObjectiveLine(state, prob, p),
        slope(geo, pt, ξ, zero(f), pt, g), f, opt.search_start, ceiling)
    accepted = result.code === SUCCESS
    α = result.α
    if !accepted
        state.linesearch_failures += 1
        if result.evaluations == 0
            # the search refused the slope, and its code says why
            result.code === NONFINITE && return NONFINITE
            α = zero(f)
        else
            isfinite(result.φ) || return NONFINITE
            result.φ ≤ f || (α = zero(f))
        end
    end
    code = _move!!(state, method, α)
    accepted && code !== NONFINITE && (opt.search_start = α)
    code
end
