# Nonlinear least-squares fits over Euclidean `NetworkParameters` trees, backed by
# `GeometricSolvers.LeastSquaresProblem` and `GeometricSolvers.VariableProjection`.

function _normalize_linear_leaf(s::Symbol)
    return (s,)
end
function _normalize_linear_leaf(t::Tuple)
    isempty(t) && throw(ArgumentError(
        "ParameterLeastSquaresProblem: each path in `linear_leaves` must be non-empty, got `()`"))
    first(t) isa Symbol || throw(ArgumentError(
        "ParameterLeastSquaresProblem: each tuple path in `linear_leaves` must start with a `Symbol`, got $(repr(t))"))
    return map(t) do step
        if step isa Symbol
            step
        elseif step isa Integer && !(step isa Bool) && 1 <= step <= typemax(Int)
            Int(step)
        else
            throw(ArgumentError(
                "ParameterLeastSquaresProblem: each path step in `linear_leaves` must be a `Symbol` or positive `Int`-range integer, got $(repr(step)) in $(repr(t))"))
        end
    end
end
function _normalize_linear_leaf(other)
    throw(ArgumentError(
        "ParameterLeastSquaresProblem: each element of `linear_leaves` must be a `Symbol` or a non-empty path tuple, got $(repr(other))"))
end

_normalize_linear_leaves(::Nothing) = nothing
_normalize_linear_leaves(s::Symbol) = ((s,),)
function _normalize_linear_leaves(leaves::Union{Tuple, AbstractVector})
    isempty(leaves) && throw(ArgumentError(
        "ParameterLeastSquaresProblem: `linear_leaves` must be non-empty, got $(repr(leaves))"))
    return Tuple(_normalize_linear_leaf(x) for x in leaves)
end
function _normalize_linear_leaves(other)
    throw(ArgumentError(
        "ParameterLeastSquaresProblem: `linear_leaves` must be `nothing`, a `Symbol`, or a non-empty `Tuple`/`AbstractVector` of keys or path tuples, got $(repr(other))"))
end

"""
    ParameterLeastSquaresProblem(r!, m::Integer;
        jacobian = nothing, weight_decay::Real = 0, linear_leaves = nothing)

Nonlinear least-squares problem ``\\min_{\\theta} \\tfrac{1}{2}\\|r(\\theta, p)\\|_2^2`` over a
Euclidean [`NeuralNetworkParameters.NetworkParameters`](@extref) tree ``\\theta``, solved through
`GeometricSolvers.LeastSquaresProblem`.

- `r!(res, ps, p)` writes `m` residuals into `res` for `NetworkParameters` `ps` and parameters `p`.
- `m`: residual length (`m >= 1`). With `weight_decay == 0`, `m >= flatlength(ps₀)` is required.
- `jacobian`: optional in-place Jacobian `J!(J, ps, p)` writing the `m × n` Jacobian into `J`, or
  `nothing` to differentiate `r!` automatically through the solver `method`'s Jacobian backend
  (`AutoForwardDiff` by default, costing `cld(n, N)` dual residual evaluations per Jacobian for
  chunk size `N`). Pass AD backends via `method` (e.g.
  `GeometricSolvers.GaussNewton(; jacobian = AutoForwardDiff(; chunksize = 4))`), not here; passing
  an explicit AD `jacobian` on `method` overrides `prob.jacobian`.
- `weight_decay`: finite non-negative `Real` ``\\lambda``. When ``\\lambda > 0``, ``n`` rows
  ``\\sqrt{\\lambda}\\,v`` are appended to the residual (minimising
  ``\\tfrac{1}{2}\\|r(\\theta, p)\\|_2^2 + \\tfrac{1}{2}\\lambda\\|v\\|_2^2`` over the flat parameter
  vector ``v``), making underdetermined fits (`m < n`) admissible.
- `linear_leaves`: optional leaf or subtree selector for variable projection
  (`GeometricSolvers.VariableProjection(..., inner; linear_inner = Val(true))`). Accepts `nothing`,
  a single `Symbol`, or a non-empty `Tuple` or `AbstractVector` whose elements are each a `Symbol`
  or a non-empty nested path tuple `(key::Symbol, step...)` with `Symbol` keys and positive `Int`
  tuple indices.

Only Euclidean `NetworkParameters` trees (arrays,
[`VectorStorageMatrix`](@ref GeometricOptimizers.VectorStorageMatrix) and
[`AbstractLieAlgHorMatrix`](@ref) leaves) with a uniform concrete `AbstractFloat` element type and
uniform backend are supported. [`Manifold`](@ref) leaves and scalar leaves are refused with an
`ArgumentError`.

# Example

```jldoctest
julia> r!(res, ps, p) = (res .= ps.a .* p .- 2; res);

julia> prob = ParameterLeastSquaresProblem(r!, 2);

julia> ps, status = solve(prob, NetworkParameters((a = [0.5, 0.5],)), nothing, [1.0, 2.0]);

julia> status.code
SUCCESS::ReturnCode = 0x00

julia> ps.a ≈ [2.0, 1.0]
true
```
"""
struct ParameterLeastSquaresProblem{R, J, W <: Real, LL}
    r!::R
    m::Int
    jacobian::J
    weight_decay::W
    linear_leaves::LL
    function ParameterLeastSquaresProblem(
            r!::R, m::Integer;
            jacobian::J = nothing,
            weight_decay::W = 0,
            linear_leaves = nothing) where {R, J, W <: Real}
        !(m isa Bool) && 1 <= m <= typemax(Int) || throw(ArgumentError(
            "ParameterLeastSquaresProblem: `m` must be a positive integer in 1:$(typemax(Int)), got $(repr(m))"))
        !(weight_decay isa Bool) &&
        weight_decay isa Union{AbstractFloat, Integer, Rational, AbstractIrrational} &&
        isfinite(weight_decay) && weight_decay >= 0 ||
            throw(ArgumentError(
                "ParameterLeastSquaresProblem: `weight_decay` must be a finite non-negative standard `Real` (not `Bool`), got $(repr(weight_decay))"))
        jacobian isa AbstractADType && throw(ArgumentError(
            "ParameterLeastSquaresProblem: `jacobian` takes an in-place function `J!(J, ps, p)` or `nothing`, not an AD backend `$(typeof(jacobian))`; pass AD backends via `method`'s `jacobian` keyword"))
        ll = _normalize_linear_leaves(linear_leaves)
        return new{R, J, W, typeof(ll)}(r!, Int(m), jacobian, weight_decay, ll)
    end
end

# --- Residual and Jacobian wrappers over `ParameterLayout` ---

struct _ParameterResidual{R, L <: ParameterLayout}
    r!::R
    layout::L
end

function (f::_ParameterResidual)(res, v, p)
    ps = unflatten(f.layout, v)
    f.r!(res, ps, p)
    return res
end

struct _WeightedParameterResidual{R, L <: ParameterLayout, T <: AbstractFloat}
    r!::R
    layout::L
    m::Int
    sqrt_λ::T
end

function (f::_WeightedParameterResidual)(res, v, p)
    ps = unflatten(f.layout, v)
    m = f.m
    n = length(v)
    @views begin
        f.r!(res[1:m], ps, p)
        res[(m + 1):(m + n)] .= f.sqrt_λ .* v
    end
    return res
end

struct _ParameterJacobian{J, L <: ParameterLayout}
    J!::J
    layout::L
end

function (jf::_ParameterJacobian)(J, v, p)
    ps = unflatten(jf.layout, v)
    jf.J!(J, ps, p)
    return J
end

struct _WeightedParameterJacobian{J, L <: ParameterLayout, T <: AbstractFloat}
    J!::J
    layout::L
    m::Int
    sqrt_λ::T
end

@kernel function _weighted_diag_kernel!(J_bot, sqrt_λ)
    i, j = @index(Global, NTuple)
    @inbounds J_bot[i, j] = i == j ? sqrt_λ : zero(sqrt_λ)
end

function (jf::_WeightedParameterJacobian)(J, v, p)
    ps = unflatten(jf.layout, v)
    m = jf.m
    n = length(v)
    @views begin
        jf.J!(J[1:m, :], ps, p)
        J_bot = J[(m + 1):(m + n), :]
        backend = KernelAbstractions.get_backend(J_bot)
        _weighted_diag_kernel!(backend)(J_bot, jf.sqrt_λ; ndrange = (n, n))
    end
    return J
end

# --- Parameter tree and option validation ---

_format_leaf_path(path::Tuple) = join(path, ".")

function _check_lsq_storage(s, path::Tuple, acc)
    if s isa Tuple
        for child in s
            acc = _check_lsq_storage(child, path, acc)
        end
        return acc
    elseif s isa NamedTuple
        for child in values(s)
            acc = _check_lsq_storage(child, path, acc)
        end
        return acc
    elseif s isa Manifold
        throw(ArgumentError(
            "ParameterLeastSquaresProblem: manifold leaf `$(_format_leaf_path(path))` of type $(nameof(typeof(s))) is not supported; only Euclidean parameter trees are supported"))
    elseif s isa Number
        throw(ArgumentError(
            "ParameterLeastSquaresProblem: scalar leaf `$(_format_leaf_path(path))` of type $(typeof(s)) is not supported; wrap scalar parameters in an array"))
    end
    inner = freeparameters(s)
    if inner !== s
        return _check_lsq_storage(inner, path, acc)
    end
    if !(s isa StridedArray)
        throw(ArgumentError(
            "ParameterLeastSquaresProblem: leaf `$(_format_leaf_path(path))` of type $(typeof(s)) is not supported; expected a dense or strided mutable array"))
    end
    Base.has_offset_axes(s) && throw(ArgumentError(
        "ParameterLeastSquaresProblem: leaf `$(_format_leaf_path(path))` must have 1-based indexing, got axes $(axes(s))"))
    T = eltype(s)
    (T <: AbstractFloat && isconcretetype(T)) || throw(ArgumentError(
        "ParameterLeastSquaresProblem: leaf `$(_format_leaf_path(path))` has unsupported element type `$T`; expected a concrete `AbstractFloat`"))
    bk = KernelAbstractions.get_backend(s)
    if acc === nothing
        return (T, bk, s)
    end
    T₀, bk₀, _ = acc
    T === T₀ || throw(ArgumentError(
        "ParameterLeastSquaresProblem: leaf `$(_format_leaf_path(path))` has element type `$T`, expected uniform `$T₀`"))
    bk == bk₀ || throw(ArgumentError(
        "ParameterLeastSquaresProblem: leaf `$(_format_leaf_path(path))` is on backend `$bk`, expected uniform backend `$bk₀`"))
    return acc
end

function _walk_lsq_tree(node, path::Tuple, acc)
    if node isa NamedTuple
        for (k, v) in pairs(node)
            acc = _walk_lsq_tree(v, (path..., k), acc)
        end
        return acc
    elseif node isa Tuple
        for (i, v) in enumerate(node)
            acc = _walk_lsq_tree(v, (path..., i), acc)
        end
        return acc
    else
        return _check_lsq_storage(node, path, acc)
    end
end

# Separate tuple-peeling pass so `_validate_lsq_tree` infers `eltype` and `backend` concretely.
_first_lsq_storage(t::NamedTuple) = _first_lsq_storage(values(t))
_first_lsq_storage(::Tuple{}) = nothing
function _first_lsq_storage(t::Tuple)
    s = _first_lsq_storage(first(t))
    return s === nothing ? _first_lsq_storage(Base.tail(t)) : s
end
function _first_lsq_storage(x)
    inner = freeparameters(x)
    inner !== x && return _first_lsq_storage(inner)
    return x isa AbstractArray ? x : nothing
end

function _validate_lsq_tree(ps)
    ps isa NetworkParameters || throw(ArgumentError(
        "ParameterLeastSquaresProblem: start must be a `NetworkParameters`, got $(typeof(ps))"))
    acc = _walk_lsq_tree(params(ps), (), nothing)
    layout = parameterlayout(ps)
    n = length(layout)
    first_storage = _first_lsq_storage(params(ps))
    (acc !== nothing && first_storage !== nothing && n >= 1) || throw(ArgumentError(
        "ParameterLeastSquaresProblem: parameter tree is empty (0 free parameters)"))
    return eltype(first_storage), KernelAbstractions.get_backend(first_storage),
    first_storage, layout
end

function _weight_decay_scale(::Type{T}, weight_decay::Real) where {T <: AbstractFloat}
    iszero(weight_decay) && return zero(T)
    λ = T(weight_decay)
    s = sqrt(λ)
    (isfinite(λ) && λ > zero(T) && isfinite(s) && s > zero(T)) || throw(ArgumentError(
        "ParameterLeastSquaresProblem: `weight_decay = $(weight_decay)` cannot be represented with a positive finite `sqrt($T(weight_decay))` (got `$s`)"))
    return s
end

function _resolve_linear_leaves(::Nothing, ps₀, layout)
    return nothing
end

function _resolve_linear_leaves(linear_leaves::Tuple, ps₀::NetworkParameters, layout)
    n = length(layout)
    seen = falses(n)
    inner = Int[]
    for path in linear_leaves
        cur_ps = params(ps₀)
        cur_layout = layout.inner
        for (depth, step) in enumerate(path)
            if cur_ps isa NamedTuple
                step isa Symbol || throw(ArgumentError(
                    "ParameterLeastSquaresProblem: `linear_leaves` path $(path) expects a `Symbol` key at step $depth, got $(repr(step))"))
                haskey(cur_ps, step) || throw(ArgumentError(
                    "ParameterLeastSquaresProblem: `linear_leaves` key `$(step)` not found in path $(path); available keys are $(keys(cur_ps))"))
                cur_ps = getfield(cur_ps, step)
                cur_layout = getfield(cur_layout.children, step)
            elseif cur_ps isa Tuple
                step isa Int || throw(ArgumentError(
                    "ParameterLeastSquaresProblem: `linear_leaves` path $(path) expects an integer index for tuple branch at step $depth, got $(repr(step))"))
                1 <= step <= length(cur_ps) || throw(ArgumentError(
                    "ParameterLeastSquaresProblem: `linear_leaves` tuple index $(step) out of bounds 1:$(length(cur_ps)) in path $(path)"))
                cur_ps = cur_ps[step]
                cur_layout = cur_layout.children[step]
            else
                throw(ArgumentError(
                    "ParameterLeastSquaresProblem: `linear_leaves` path $(path) descends into leaf of type $(typeof(cur_ps)) at step $depth"))
            end
        end
        r = parameterrange(cur_layout)
        isempty(r) && throw(ArgumentError(
            "ParameterLeastSquaresProblem: `linear_leaves` path $(path) selects an empty leaf (0 parameters)"))
        for idx in r
            seen[idx] && throw(ArgumentError(
                "ParameterLeastSquaresProblem: `linear_leaves` path $(path) duplicates or overlaps an earlier selection at flat index $(idx)"))
            seen[idx] = true
            push!(inner, idx)
        end
    end
    length(inner) < n || throw(ArgumentError(
        "ParameterLeastSquaresProblem: `linear_leaves` selects all $(n) parameters; variable projection requires at least one nonlinear parameter"))
    return inner
end

function _default_lsq_method(backend)
    if backend isa CPU
        return GeometricSolvers.GaussNewton(;
            globalization = GeometricSolvers.LevenbergMarquardt())
    else
        return GeometricSolvers.GaussNewton(;
            linsolve = GeometricSolvers.SVDFactorization(),
            globalization = GeometricSolvers.LevenbergMarquardt())
    end
end

function _validate_heldout(heldout, stopping)
    if heldout === nothing && stopping === nothing
        return false
    end
    if heldout === nothing || stopping === nothing
        throw(ArgumentError(
            "ParameterLeastSquaresProblem: `heldout` and `stopping` must be given together or both omitted"))
    end
    stopping isa HeldOutStopping || throw(ArgumentError(
        "ParameterLeastSquaresProblem: `stopping` must be a `HeldOutStopping`, got $(typeof(stopping))"))
    return true
end

function _same_leaf_types(a::NamedTuple{K}, b::NamedTuple{K}) where {K}
    for k in K
        _same_leaf_types(getfield(a, k), getfield(b, k)) || return false
    end
    return true
end
_same_leaf_types(::NamedTuple, ::NamedTuple) = false
function _same_leaf_types(a::Tuple, b::Tuple)
    length(a) == length(b) || return false
    for i in eachindex(a, b)
        _same_leaf_types(a[i], b[i]) || return false
    end
    return true
end
function _same_leaf_types(a, b)
    if a isa Union{VectorStorageMatrix, AbstractLieAlgHorMatrix} ||
       b isa Union{VectorStorageMatrix, AbstractLieAlgHorMatrix}
        return nameof(typeof(a)) === nameof(typeof(b)) && size(a) == size(b)
    end
    return a isa AbstractArray && b isa AbstractArray
end

function _collect_nonempty_storage!(out::Vector{AbstractArray}, node)
    if node isa NamedTuple
        for v in values(node)
            _collect_nonempty_storage!(out, v)
        end
    elseif node isa Tuple
        for v in node
            _collect_nonempty_storage!(out, v)
        end
    else
        inner = freeparameters(node)
        if inner !== node
            _collect_nonempty_storage!(out, inner)
        elseif node isa AbstractArray && !isempty(node)
            push!(out, node)
        end
    end
    return out
end

function _check_no_aliased_leaves(ps::NetworkParameters, solver_ps::NetworkParameters)
    storages = AbstractArray[]
    _collect_nonempty_storage!(storages, params(ps))
    for i in eachindex(storages)
        si = storages[i]
        for j in (i + 1):lastindex(storages)
            Base.mightalias(si, storages[j]) && throw(ArgumentError(
                "solve!: parameter tree has leaves sharing overlapping storage; target leaves for in-place `solve!` must be disjoint"))
        end
    end
    if ps !== solver_ps
        solver_storages = AbstractArray[]
        _collect_nonempty_storage!(solver_storages, params(solver_ps))
        for i in eachindex(storages)
            si = storages[i]
            for j in eachindex(solver_storages)
                (i == j && si === solver_storages[j]) && continue
                Base.mightalias(si, solver_storages[j]) && throw(ArgumentError(
                    "solve!: parameter tree has leaves sharing overlapping storage with `solver.ps`; target leaves for in-place `solve!` must be disjoint"))
            end
        end
    end
    return nothing
end

# --- Held-out callback adapter ---

mutable struct _HeldOutCallback{
    H, L <: ParameterLayout, V <: AbstractVector, T <: AbstractFloat}
    const heldout::H
    const stopping::HeldOutStopping
    const layout::L
    const v_best::V
    fnorm_best::T
    has_best::Bool
    stopped_early::Bool
end

function (cb::_HeldOutCallback)(x, _Fx, status)
    ps = unflatten(cb.layout, x)
    loss = cb.heldout(ps)
    stop = cb.stopping(loss)
    if cb.stopping.checks_since_best == 0
        copyto!(cb.v_best, x)
        cb.fnorm_best = status.fnorm
        cb.has_best = true
    end
    if stop && status.code !== GeometricSolvers.STALLED
        cb.stopped_early = true
    end
    return stop
end

@inline function _with_fnorm(
        status::GeometricSolvers.SolverStatus{T}, fnorm::T) where {T}
    return GeometricSolvers.SolverStatus{T}(
        status.code, status.f_calls, status.iterations, fnorm, status.stepnorm,
        status.step_failures, status.promoted, status.stationary, status.jvp_calls,
        status.rank, status.nullnorm, status.gradratio, status.rate, status.contracted,
        status.reused)
end

# --- Solver type and CommonSolve / exported entry points ---

"""
    ParameterLeastSquaresSolver

Prepared solver for a [`ParameterLeastSquaresProblem`](@ref), returned by
[`init`](@ref CommonSolve.init). Holds the problem `prob`, the `ParameterLayout` `layout`, the
working parameter tree `ps`, the inner `GeometricSolvers.NonlinearSolver` `inner`, the `backend`,
and the problem parameters `p`.

Call `solve!(solver)` to solve from `solver.ps`, or `solve!(solver, ps, p)` to reuse the workspace
with a new starting tree `ps` and parameters `p`.
"""
mutable struct ParameterLeastSquaresSolver{
    PR <: ParameterLeastSquaresProblem,
    L <: ParameterLayout,
    PS <: NetworkParameters,
    S,
    T <: AbstractFloat,
    B,
    P
}
    const prob::PR
    const layout::L
    const ps::PS
    const inner::S
    const backend::B
    p::P
end

"""
    init(prob::ParameterLeastSquaresProblem, ps₀; options = nothing, kwargs...)
    init(prob::ParameterLeastSquaresProblem, ps₀, method, p = nothing; options = nothing, kwargs...)

Prepare a [`GeometricOptimizers.ParameterLeastSquaresSolver`](@ref) for `prob` starting from the
Euclidean [`NeuralNetworkParameters.NetworkParameters`](@extref) tree `ps₀`.

When `method` is omitted (or `nothing`), defaults to
`GeometricSolvers.GaussNewton(; globalization = GeometricSolvers.LevenbergMarquardt())` on `CPU()`
and `GeometricSolvers.GaussNewton(; linsolve = GeometricSolvers.SVDFactorization(),
globalization = GeometricSolvers.LevenbergMarquardt())` on a GPU backend. Remaining keywords and
`options` are forwarded to `GeometricSolvers.init`.
"""
function init(prob::ParameterLeastSquaresProblem, ps₀; options = nothing, kwargs...)
    return init(prob, ps₀, nothing, nothing; options = options, kwargs...)
end

function init(prob::ParameterLeastSquaresProblem, ps₀, method, p = nothing;
        options = nothing, kwargs...)
    T, backend, first_storage, layout = _validate_lsq_tree(ps₀)
    sqrt_λ = _weight_decay_scale(T, prob.weight_decay)
    inner_idx = _resolve_linear_leaves(prob.linear_leaves, ps₀, layout)
    n = length(layout)
    v₀ = similar(first_storage, T, n)
    flatten!(v₀, ps₀, layout)
    ps_copy = unflatten(layout, v₀)

    use_wd = !iszero(sqrt_λ)
    if use_wd && prob.m > typemax(Int) - n
        throw(ArgumentError(
            "ParameterLeastSquaresProblem: augmented residual length `m + n` overflows `Int` (m = $(prob.m), n = $n)"))
    end
    m_eff = use_wd ? prob.m + n : prob.m
    F_inner = use_wd ?
              _WeightedParameterResidual(prob.r!, layout, prob.m, sqrt_λ) :
              _ParameterResidual(prob.r!, layout)
    J_inner = prob.jacobian === nothing ? nothing :
              (use_wd ?
               _WeightedParameterJacobian(prob.jacobian, layout, prob.m, sqrt_λ) :
               _ParameterJacobian(prob.jacobian, layout))
    lsq = GeometricSolvers.LeastSquaresProblem(F_inner, J_inner, m_eff)
    inner_prob = inner_idx === nothing ? lsq :
                 GeometricSolvers.VariableProjection(lsq, inner_idx; linear_inner = Val(true))
    m_resolved = method === nothing ? _default_lsq_method(backend) : method
    inner_solver = CommonSolve.init(inner_prob, v₀, m_resolved, p;
        options = options, kwargs...)
    return ParameterLeastSquaresSolver{
        typeof(prob), typeof(layout), typeof(ps_copy), typeof(inner_solver),
        T, typeof(backend), typeof(p)}(
        prob, layout, ps_copy, inner_solver, backend, p)
end

function _run_lsq_solve!(
        solver::ParameterLeastSquaresSolver{PR, L, PS, S, T, B, P},
        ps_target, p, write_target::Bool;
        heldout = nothing, stopping = nothing,
        options = solver.inner.options, refactorize::Bool = false) where {
        PR, L, PS, S, T, B, P}
    use_heldout = _validate_heldout(heldout, stopping)
    opts = options === nothing ? solver.inner.options : options
    opts isa GeometricSolvers.Options{T} || throw(ArgumentError(
        "solve!: `options` must be a `GeometricSolvers.Options{$T}` or `nothing`, got $(typeof(opts))"))
    v_start = similar(solver.inner.x)
    flatten!(v_start, ps_target, solver.layout)
    cb = if use_heldout
        _HeldOutCallback(
            heldout, stopping, solver.layout, similar(v_start), T(NaN), false, false)
    else
        nothing
    end
    use_heldout && reset!(stopping)
    v_out, status = CommonSolve.solve!(
        solver.inner, v_start, p;
        options = opts, refactorize = refactorize, callback = cb)
    solver.p = p
    if cb !== nothing && cb.stopped_early &&
       status.code === GeometricSolvers.STALLED && cb.has_best
        copyto!(v_out, cb.v_best)
        status = _with_fnorm(status, cb.fnorm_best)
    end
    unflatten!(solver.ps, solver.layout, v_out)
    if write_target
        unflatten!(ps_target, solver.layout, v_out)
        return ps_target, status
    end
    return solver.ps, status
end

"""
    solve!(solver::ParameterLeastSquaresSolver;
        heldout = nothing, stopping = nothing, options = solver.inner.options, refactorize = false)
    solve!(solver::ParameterLeastSquaresSolver, ps, p = solver.p;
        heldout = nothing, stopping = nothing, options = solver.inner.options, refactorize = false)

Run a least-squares solve using `solver` and return `(ps, status)`, where `status` is a
`GeometricSolvers.SolverStatus{T}`.

`solve!(solver)` solves from `solver.ps` in place. `solve!(solver, ps, p)` validates `ps` (layout,
element type, backend, non-overlapping leaf storage, and absence of manifold leaves) and `p` before
mutating `solver`, `ps`, or `stopping`, writes the solution into `ps`, and returns `(ps, status)`.
Passing `options = nothing` uses `solver.inner.options`; passing a `GeometricSolvers.Options{T}`
overrides the solver options for that call.

When both `heldout` and `stopping::HeldOutStopping` are given, `stopping` is reset at the start of
the solve and `heldout(ps)` is evaluated after each accepted step. If `stopping` triggers an early
stop, the solve ends with `GeometricOptimizers.STALLED` and restores both the parameters and
`status.fnorm` from the best finite held-out step.
"""
function CommonSolve.solve!(solver::ParameterLeastSquaresSolver;
        heldout = nothing, stopping = nothing,
        options = solver.inner.options, refactorize::Bool = false)
    return _run_lsq_solve!(
        solver, solver.ps, solver.p, false;
        heldout = heldout, stopping = stopping, options = options,
        refactorize = refactorize)
end

function CommonSolve.solve!(
        solver::ParameterLeastSquaresSolver{PR, L, PS, S, T, B, P},
        ps, p = solver.p;
        heldout = nothing, stopping = nothing,
        options = solver.inner.options, refactorize::Bool = false) where {
        PR, L, PS, S, T, B, P}
    _validate_heldout(heldout, stopping)
    T_ps, backend_ps, _, layout_ps = _validate_lsq_tree(ps)
    T_ps === T || throw(ArgumentError(
        "solve!: parameter tree has element type `$T_ps`, expected `$T` as given to `init`"))
    backend_ps == solver.backend || throw(ArgumentError(
        "solve!: parameter tree is on backend `$backend_ps`, expected `$(solver.backend)` as given to `init`"))
    (layout_ps == solver.layout && _same_leaf_types(params(ps), params(solver.ps))) ||
        throw(ArgumentError(
            "solve!: parameter tree layout does not match the layout given to `init`"))
    p isa P || throw(ArgumentError(
        "solve!: parameters have type `$(typeof(p))`, expected `$P` as given to `init`"))
    _check_no_aliased_leaves(ps, solver.ps)
    return _run_lsq_solve!(
        solver, ps, p, true;
        heldout = heldout, stopping = stopping, options = options,
        refactorize = refactorize)
end

"""
    solve(prob::ParameterLeastSquaresProblem, ps₀;
        options = nothing, heldout = nothing, stopping = nothing, kwargs...)
    solve(prob::ParameterLeastSquaresProblem, ps₀, method, p = nothing;
        options = nothing, heldout = nothing, stopping = nothing, kwargs...)

Solve `prob` from `ps₀` without mutating `ps₀`, returning `(ps, status)` where `ps` is a
[`NeuralNetworkParameters.NetworkParameters`](@extref) matching `ps₀` and `status` is a
`GeometricSolvers.SolverStatus{T}`.

Accepts the same keywords as [`init`](@ref CommonSolve.init) together with optional `heldout` and
`stopping::HeldOutStopping` for early stopping on held-out loss.
"""
function CommonSolve.solve(prob::ParameterLeastSquaresProblem, ps₀;
        options = nothing, heldout = nothing, stopping = nothing, kwargs...)
    return CommonSolve.solve(prob, ps₀, nothing, nothing;
        options = options, heldout = heldout, stopping = stopping, kwargs...)
end

function CommonSolve.solve(prob::ParameterLeastSquaresProblem, ps₀, method, p = nothing;
        options = nothing, heldout = nothing, stopping = nothing, kwargs...)
    _validate_heldout(heldout, stopping)
    solver = init(prob, ps₀, method, p; options = options, kwargs...)
    return CommonSolve.solve!(solver; heldout = heldout, stopping = stopping)
end

# Forward the exported `solve` and `solve!` (SimpleSolvers' generics) to `CommonSolve`.
function solve(prob::ParameterLeastSquaresProblem, args...; kwargs...)
    return CommonSolve.solve(prob, args...; kwargs...)
end
function solve!(solver::ParameterLeastSquaresSolver, args...; kwargs...)
    return CommonSolve.solve!(solver, args...; kwargs...)
end
