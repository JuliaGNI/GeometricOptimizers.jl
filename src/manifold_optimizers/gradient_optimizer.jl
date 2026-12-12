function OptimizerCache(::GradientMethod, x::OptimizerSolution)
    GradientCache(_copy(x), _zero(x), _zero(x))
end
function Hessian(::GradientMethod, ::OptimizerProblem, ::OptimizerSolution{T}) where {T}
    NoHessian{T}()
end

# The placeholder of every method that builds no Hessian: the first-order methods, `BFGS` and `DFP`.
struct NoHessian{T} <: Hessian{T} end

# The type parameters are deliberately unbounded; see the warning in `optimizer_solution.jl`.
# The invariant is enforced by the outer constructors below.
"""
    GradientCache <: OptimizerCache

Cache for the gradient optimizer.

# Fields
- `x::`[`Manifold`](@ref): the solution,
- `g`: the gradient (for the *manifold case* this is in [`AbstractLieAlgHorMatrix`](@ref) form),
- `δ`: the direction,
- `Δg`: difference in gradients,
- `g̃`: scratch for [`latest_gradient`](@ref),
- `g̃_is_current`: whether `g̃` is the gradient at `x`; see [`store_gradient!`](@ref),
- `g̃_norm`: the Riemannian norm of the gradient at `x`; see [`latest_gradient_norm`](@ref),
- `section`: the [`GlobalSection`](@ref).

# Implementation

!!! info "Why `g̃` is a field and not an alias for `g`"
    The line search evaluates ``\\varphi'(\\alpha)`` *into* an array of the cache — that is what makes
    [`trial_slope`](@ref) allocation-free — and [`solver_step!`](@ref) refreshes the same array at the
    accepted iterate. Neither may land in `g`, because `g` is ``\\nabla{}f(x_k)`` at the iterate the
    direction was built from and the state updates read it afterwards: `update!(::MomentumState, ...)`
    accumulates it into the momentum, and with `g` shared that recursion would take the gradient at
    the last trial step of the search. [`MomentumCache`](@ref) and [`AdamCache`](@ref) carry the
    same field for the same reason.
"""
struct GradientCache{T, MT, VT, ST} <: OptimizerCache{T}
    x::MT
    g::VT
    δ::VT
    Δg::VT
    g̃::VT
    g̃_is_current::Base.RefValue{Bool}
    g̃_norm::Base.RefValue{T}
    section::ST
end

function GradientCache(x::OptimizerSolution{T}, g::AT, δ::AT, Δg::AT) where {
        T, AT <: GradientStorage{T}}
    sec = GlobalSection(_copy(x))
    g̃ = _similar(g)
    _fill!(g̃, T(NaN))
    GradientCache{T, typeof(x), typeof(g), typeof(sec)}(
        x, g, δ, Δg, g̃, Ref(false), Ref(T(NaN)), sec)
end

function GradientCache(x::OptimizerSolution{T}, g::AT, δ::AT) where {
        T, AT <: GradientStorage{T}}
    Δg = _similar(g)
    _fill!(Δg, T(NaN))
    GradientCache(x, g, δ, Δg)
end

function GradientCache(x::OptimizerSolution{T}, g::GradientStorage{T}) where {T}
    δ = _similar(g)
    _fill!(δ, T(NaN))
    GradientCache(x, g, δ)
end

function GradientCache(x::OptimizerSolution{T}) where {T}
    g = _zero(x)
    _fill!(g, T(NaN))
    GradientCache(x, g)
end

direction(cache::GradientCache) = cache.δ
rhs(cache::GradientCache) = direction(cache)

# The type parameters are deliberately unbounded; see the warning in `optimizer_solution.jl`.
# The invariant is enforced by the outer constructors below.
"""
    GradientState <: OptimizerState

State for the gradient optimizer.
"""
mutable struct GradientState{T, OT, GS, VT} <: OptimizerState{T}
    section::GS
    iterations::Int

    x::OT
    x̄::OT
    g::VT
    ḡ::VT
    f::T
    f̄::T
end

function GradientState(x::OST, g::GradientStorage{T}) where {T, OST <: OptimizerSolution{T}}
    _x = _copy(x)
    _g = _copy(g)
    gs = GlobalSection(_x)
    GradientState{T, typeof(_x), typeof(gs), typeof(_g)}(
        gs, 0, _x, _similar(_x), _g, _similar(_g), T(NaN), T(NaN))
end

GradientState(x::OptimizerSolution) = GradientState(x, _zero(x))

OptimizerState(::GradientMethod, x...) = GradientState(x...)

@doc raw"""
    advance_state!(state, cache, method)

Carry `state` over to the step `cache` has just taken, without evaluating anything: the section
becomes the cache's, and the method's own memory advances — the momentum ``p \gets \alpha{}p +
\nabla{}L`` of [`MomentumMethod`](@ref), the moments of the [`AdamFamily`](@ref).

This is the half of a state update that needs no objective, which is why it is the whole of the state
update in [`optimization_step!`](@ref). [`solve!`](@ref)'s `update!(state, opt, x, f)` calls it
after it has recorded the iterate, its gradient and its objective value.

`section(cache)` is `update_section!(section(state), direction, retraction)` once the step is taken,
so it is copied and not retracted a second time. On a manifold the retraction is ``O(N^2n)``, and
`update_section!` then transports the ``N\times{}(N-n)`` block of the section by a product with an
``(N-n)\times{}N`` block, which is ``O(N^2(N-n))``, i.e. ``O(N^3)`` for ``n \ll N``, where the
copy is ``O(N^2)``.
"""
function advance_state!(state::GradientState, cache::GradientCache, ::GradientMethod)
    _copyto!(section(state), section(cache))
    state
end

# `solve!`'s `update!(state, opt, x, f)` for the four first-order states is in
# `scalar_moment_adam_optimizer.jl`, the first file where all four state types exist.

function update!(cache::GradientCache{T}, state::GradientState{T},
        gradient::Gradient{T}, method::GradientMethod, x::OptimizerSolution{T}) where {T}
    # first, and before the two `_copyto!`s below: it compares `solution(cache)` against `x` and
    # `section(cache)` against `section(state)`, which those overwrite
    store_gradient!(cache, state, gradient, x, method)
    _copyto!(section(cache), section(state))
    _copyto!(solution(cache), x)
    _copyto!(direction(cache), gradient_array(cache))
    _rmul!(direction(cache), -1)

    cache
end

# `solve!`'s `update!(state, opt, x[, f])` for `BFGSState` and `LBFGSState`. Both methods take an
# `Optimizer`, so they come after `optimizer.jl`, which `bfgs_state.jl` precedes.
function update!(state::Union{BFGSState{T}, LBFGSState{T}}, opt::Optimizer{T},
        x::OptimizerSolution{T}, f) where {T}
    update!(state, direction(cache(opt)), gradient(opt), x, f, opt.retraction,
        step_observer(opt), retraction_workspace(opt))
end

function update!(state::Union{BFGSState{T}, LBFGSState{T}}, opt::Optimizer{T},
        x::OptimizerSolution{T}) where {T}
    f = observe_optimizer_phase(step_observer(opt), :objective) do
        problem(opt).F(x)
    end
    update!(state, opt, x, f)
end

function update!(state::Union{BFGSState{T}, LBFGSState{T}}, direction::GradientStorage{T},
        gradient::Gradient, x::XT, f::T, retraction,
        observer = NoStepObserver(), workspace = nothing) where {
        T, XT <: OptimizerSolution{T}}
    _copyto!(state.x̄, state.x)
    _copyto!(state.x, x)
    # `ḡ` is deliberately *not* refreshed here. This runs at the end of the iteration, at the same
    # iterate `x` that the next `Δg = ∇f(x) - ḡ` is formed at, so writing `∇f(x)` here would make
    # `Δg` identically zero and the quasi-Newton `Q` update would never fire. The quasi-Newton cache
    # advances `ḡ` itself, right after it has used it.
    state.f̄ = state.f
    state.f = f

    _copyto!(state.s, direction)
    observe_optimizer_phase(observer, :retraction_application) do
        update_section!(section(state), state.s, retraction, workspace)
    end
    _copyto!(state.section, x)

    state
end
