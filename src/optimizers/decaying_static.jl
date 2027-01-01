@doc raw"""
    DecayingStatic(; η₁, η₂, n)

A [`SimpleSolvers.LinesearchMethod`](@extref) that takes no search at all, like
[`SimpleSolvers.Static`](@extref), but whose step size decays geometrically with the iteration
number:

```math
\alpha(t) = \gamma^t\eta_1, \qquad \gamma = \exp(\log(\eta_2/\eta_1)/n),
```

so that ``\alpha(0) = \eta_1`` and ``\alpha(n) = \eta_2``. It keeps decaying past `n`; the decay is
not floored at ``\eta_2``, because a floor is exactly what stops the iteration from converging (see
below).

``\alpha(0)`` is a limit of the schedule and not a step a solve takes: [`solve!`](@ref) calls
`increase_iteration_number!` before [`solver_step!`](@ref), so the first step is ``\alpha(1) =
\gamma\eta_1``, the ``k``-th is ``\alpha(k)``, and the horizon is reached exactly at iteration `n`
rather than one before it. ``\eta_1`` is therefore an upper bound on the step rather than the first
one — by a factor of ``\gamma``, which for the defaults is 0.9908. The offset is deliberate: it is
also how `GeometricMachineLearning`'s `AdamOptimizerWithDecay` counts, which is what makes
[`AdamOptimizerWithDecay`](@ref) reproduce it step for step (`test/optimizers/decaying_static.jl`
asserts this against a live solve).

In a training loop that calls [`optimization_step!`](@ref)`(x, opt, dp, epoch)` with an explicit
epoch index counted from `1`, the schedule reads `epoch` instead of the iteration number: every
minibatch of epoch `k` takes ``\alpha(k) = \gamma^k\eta_1``, the first epoch runs at
``\gamma\eta_1``, and epoch `n` runs at ``\eta_2``. The stored epoch index on `opt`, read by
[`epoch_number`](@ref)`(opt)`, starts at `0` and advances at the start of an epoch (on its first
successful epoch-indexed step), so a second training call on the same `opt` resumes at
`epoch_number(opt) + 1`. A direct 3-argument `optimization_step!(x, opt, dp)` without an index
reads the iteration number and leaves the stored epoch index unchanged.

# Why this exists

[`Adam`](@ref) produces a direction of magnitude ``\approx{}1`` per component whatever the gradient
is — that scale-freeness is the point of it. With a constant step ``\alpha`` the iterate therefore
does not converge to the minimizer but circles it at a distance of order ``\alpha``, so no
gradient-based stopping criterion is ever met and the solve runs to `max_iterations`. A step size
that goes to zero is what turns it back into a convergent iteration.

The step size is the business of the line search, not of the [`OptimizerMethod`](@ref), so the
schedule is a `LinesearchMethod`; it composes with [`GradientMethod`](@ref) and
[`MomentumMethod`](@ref) as well.

# Examples

```jldoctest; setup = :(using GeometricOptimizers)
ls = DecayingStatic(; η₁ = 1e-2, η₂ = 1e-6, n = 1000)

# output

DecayingStatic from α = 0.01 to α = 1.0e-6 over 1000 iterations.
```

The schedule carries no element type of the parameters: [`Optimizer`](@ref) and
[`TrainingOptimizer`](@ref) convert it once, with `change_precision`, which computes ``\gamma`` in
the element type of the parameters.

!!! info "The iteration number comes from the state"
    `solve_with_status` reads `iteration_number(params.state)`, which [`solver_step!`](@ref) puts into
    the line search's parameters. A `DecayingStatic` handed a `params` without a `state` therefore
    cannot work, and says so.

!!! info "A caller's ceiling still binds"
    Like [`SimpleSolvers.Static`](@extref), this has no `αmax` field of its own — the schedule is the
    caller's to fix — but a `params.αmax` clamps the step it hands back. On a manifold
    [`solver_step!`](@ref) supplies one; see [`linesearch_parameters`](@ref).
"""
struct DecayingStatic{T <: Number} <: LinesearchMethod{T}
    η₁::T
    η₂::T
    γ::T
    n::Int

    function DecayingStatic{T}(η₁::T, η₂::T, n::Integer) where {T}
        @assert η₁ > 0 && η₂ > 0 "the step sizes have to be positive, got η₁ = $(η₁) and η₂ = $(η₂)"
        @assert η₂ ≤ η₁ "this decays, so η₂ = $(η₂) has to be at most η₁ = $(η₁)"
        @assert n > 0 "the decay horizon has to be positive, got n = $(n)"
        new{T}(η₁, η₂, T(exp(log(η₂ / η₁) / n)), Int(n))
    end
end

function DecayingStatic(; η₁ = 1.0e-2, η₂ = 1.0e-6, n::Integer = 1000)
    η₁, η₂ = promote(float(η₁), float(η₂))
    DecayingStatic{typeof(η₁)}(η₁, η₂, n)
end

"""
    step_size(schedule, t)

The step size at schedule index `t`, counted from `1` — the iteration number in [`solve!`](@ref)
and in a direct 3-argument [`optimization_step!`](@ref), or the epoch index passed to
`optimization_step!(x, opt, dp, epoch)`.

For a [`SimpleSolvers.Static`](@extref) this is its `α` at every `t`. For a [`DecayingStatic`](@ref)
it is ``\\gamma^t\\eta_1``, and `t = 0` evaluates the schedule at a point no solve asks for (see the
remark on ``\\alpha(0)`` there).
"""
step_size(method::DecayingStatic{T}, t::Integer) where {T} = method.γ^t * method.η₁
step_size(method::Static, ::Integer) = method.α

# The schedule as the training loop of an `OptimizationProblem` calls it.
(method::DecayingStatic)(t::Integer) = step_size(method, t)

# `solve_with_status` and not `solve`: a `LinesearchMethod` implements this one and gets `solve` —
# the call plus `linesearch_warnings` — derived from it. The generic
# `solve_with_status` raises rather than deriving itself from `solve`, so a method that implements
# only the latter is reached through the reporting path from inside every iteration of a solve, which
# is the one thing the `LinesearchMethod` contract promises does not happen.
#
# The outcome is `LINESEARCH_UNKNOWN`, as it is for `Static`: nothing is searched and no merit is ever
# evaluated, so no decrease has been established to report.
#
# `min(…, linesearch_αmax(…))` is clause 6 of that contract. `DecayingStatic` has no ceiling of its
# own — the schedule is the caller's to fix, exactly as `Static`'s `α` is — so only a caller's
# `params.αmax` can bind here, and a caller that says no step above a given length is admissible means
# a scheduled one too. See `linesearch_parameters`, which is what supplies it on a manifold.
function solve_with_status(ls::Linesearch{T, <:DecayingStatic}, ::T, params) where {T}
    hasproperty(params, :state) ||
        error("DecayingStatic needs the iteration number and therefore the `state` in the line " *
              "search parameters; `solver_step!` passes it, a bare `solve(ls, α)` does not.")
    α = min(step_size(method(ls), iteration_number(params.state)),
        linesearch_αmax(method(ls), params))
    LinesearchStatus(α, LINESEARCH_UNKNOWN)
end

function change_precision(::Type{T}, method::DecayingStatic) where {T}
    T ≠ eltype(method) || return method
    DecayingStatic{T}(T(method.η₁), T(method.η₂), method.n)
end

function Base.show(io::IO, alg::DecayingStatic)
    print(io, "DecayingStatic from α = ", alg.η₁, " to α = ",
        alg.η₂, " over ", alg.n, " iterations.")
end

@doc raw"""
    AdamOptimizerWithDecay(n_epochs; η₁, η₂, kwargs...)

[`Adam`](@ref) paired with a [`DecayingStatic`](@ref) line search whose learning rate decays
geometrically from `η₁` to `η₂` over `n_epochs`, returned as a `NamedTuple` to splat into
[`Optimizer`](@ref) or [`TrainingOptimizer`](@ref):

```julia
method = AdamOptimizerWithDecay(1000)
opt    = Optimizer(x, problem; method...)
solve!(x, OptimizerState(method.algorithm, x), opt)
```

The state has to be built from `method.algorithm`, so the pairing is worth binding to a name rather
than splatting it twice.

There is no new type here and no schedule of its own: this is exactly `Adam()` and
`DecayingStatic(; η₁, η₂, n = n_epochs)`, under the name of `GeometricMachineLearning`'s pairing.
Neither carries the element type of the parameters; the optimizer converts both. In a training loop
that passes the epoch index to [`optimization_step!`](@ref)`(x, opt, dp, epoch)`, the schedule
advances once per epoch, holds the step size constant across the minibatches of an epoch, and
reaches `η₂` at epoch `n_epochs`, while Adam's bias correction continues to count minibatch steps.
In [`solve!`](@ref) or a direct 3-argument `optimization_step!(x, opt, dp)`, the schedule advances
once per step.

# Why it exists

The name comes from `GeometricMachineLearning`, for Adam's `ρ₁`, `ρ₂`, `δ` together with a
learning-rate schedule `η₁`, `η₂`, `n_epochs` and the same ``\gamma = \exp(\log(\eta_2/\eta_1)/n)``.
Here the two halves live in different places — the direction in an [`OptimizerMethod`](@ref), the
step size in a `SimpleSolvers.LinesearchMethod` — and this function is the one name that holds both.

!!! warning "This decays the learning rate, not the weights"
    Despite the shared word, this has nothing to do with [`AdamWithEuclideanDecay`](@ref). That one
    decays the *weights*, by ``\lambda{}x``, and leaves the learning rate alone; this one decays the
    *learning rate* and never touches a weight. They compose, and neither implies the other — see
    the *Two unrelated decays* section of the weight-decay page.

# Arguments

`η₁`, `η₂` and `n_epochs` go to the line search; everything else is forwarded to [`Adam`](@ref), so
`β₁`, `β₂` and `δ` — GML's `ρ₁`, `ρ₂` and `δ` — keep `Adam`'s own defaults rather than a second copy
of them.

!!! note "What a call migrated from `GeometricMachineLearning` has to change"
    GML's signature is
    `AdamOptimizerWithDecay(n_epochs, η₁ = 1f-2, η₂ = 1f-6, ρ₁ = 9f-1, ρ₂ = 9.9f-1, δ = 1f-8; T = typeof(η₁))`.
    The step sizes and moment coefficients are keywords here, not positional arguments, and the
    coefficients are spelled `β₁`, `β₂` as everywhere else in this package. GML's
    `AdamOptimizerWithDecay(1000, 1f-3, 1f-8)` becomes
    `AdamOptimizerWithDecay(1000; η₁ = 1e-3, η₂ = 1e-8)`.

# Examples

```jldoctest; setup = :(using GeometricOptimizers)
AdamOptimizerWithDecay(1000).linesearch

# output

DecayingStatic from α = 0.01 to α = 1.0e-6 over 1000 iterations.
```
"""
function AdamOptimizerWithDecay(n_epochs::Integer; η₁ = 1.0e-2, η₂ = 1.0e-6, kwargs...)
    (algorithm = Adam(; kwargs...), linesearch = DecayingStatic(; η₁, η₂, n = n_epochs))
end
