# The solver of the core and its entry points. `solve!` and a caller's loop run the same `step!!`.

"""
    OptimizationSolver

A solve that [`init`](@ref CommonSolve.init) prepared: the problem `prob`, the `method` and the
`options` in the element type of the iterate, the parameters `p`, and the `state`. The iterate is
`solver.state.x`.
"""
mutable struct OptimizationSolver{
    PR <: OptimizationProblem, M, O <: OptimizationOptions, S, P, RNG <: AbstractRNG}
    const prob::PR
    const method::M
    const options::O
    const state::S
    p::P
    const rng::RNG
end

"""
    init(prob::OptimizationProblem, x₀, method, p = nothing;
        preconditioner = nothing, gradient_norm = nothing,
        options = nothing, rng = Random.default_rng(), kwargs...)

Prepare an [`GeometricOptimizers.OptimizationSolver`](@ref) for the minimisation of `prob` from `x₀` with
`method` and the parameters `p`. It holds a copy of `x₀` and evaluates neither the objective nor its
gradient; the preparation of an automatic gradient by another backend than `AutoForwardDiff` can call
the objective.

`x₀` is a plain `AbstractArray`, a [`StiefelManifold`](@ref), a [`GrassmannManifold`](@ref), a
[`SymplecticStiefelManifold`](@ref), a [`BiorthogonalManifold`](@ref), or a
[`NeuralNetworkParameters.NetworkParameters`](@extref) tree of them with a uniform concrete floating-point element type and
backend; any other start raises an `ArgumentError`. So does a finite matrix of the last two manifolds
whose [`GeometricOptimizers.drift`](@ref) is 1 or more, and a method or an option that they have no form
of. A smaller drift is kept as it is, and the status reports it. On a manifold in
[`GeometricOptimizers.Lift`](@ref), `rng` is threaded into [`GlobalSection`](@ref) without
perturbing `Random.default_rng()`. The stop tests are `options`, an
[`GeometricOptimizers.OptimizationOptions`](@ref) in the element type of `x₀`, or the keywords of its
constructor, not both. The numbers of `method` are converted to that element type.

Two keywords need a plain `AbstractArray` start, and any other raises an `ArgumentError`:

- `preconditioner`: an object `P` that approximates the Hessian, for the method [`LBFGS`](@ref) alone. It
  has a method `LinearAlgebra.ldiv!(r, P, q)`, which writes ``P^{-1}q`` into `r`, for arrays of the
  shape of `x₀`. `P` is symmetric positive definite. The solver cannot check that in full: a step at which
  it finds a product ``q^TP^{-1}q`` that is not positive goes along the negative gradient, and
  `preconditioner_failures` of the status counts it. `P` is not copied.
  [`GeometricOptimizers.refresh!`](@ref) can change it at each step.
- `gradient_norm`: a function of the gradient that replaces its Euclidean norm in the gradient test, in
  the reference value of that test and in `gnorm` of the status. It does not change its argument. A
  negative value raises an `ArgumentError`, and one that is not finite gives `NONFINITE`.

`solve!(solver)` runs the solve, and [`GeometricOptimizers.step!!`](@ref) takes one step of it.
"""
function init(
        prob::OptimizationProblem, x₀, method, p = nothing;
        preconditioner = nothing, gradient_norm = nothing,
        options = nothing, rng::AbstractRNG = Random.default_rng(), kwargs...)
    check_start(prob, x₀)
    T = _leaf_eltype(x₀)
    core = core_method(T, method)
    _check_method_start(core, x₀)
    _check_preconditioner(preconditioner, core, x₀)
    gradient_norm === nothing || _is_plain_array(x₀) ||
        throw(ArgumentError(
            "`gradient_norm` needs a plain array start, not a $(nameof(typeof(x₀)))"))
    opts = _solve_options(T, options; kwargs...)
    name = _section_manifold_name(x₀)
    if name !== nothing && opts.reorthonormalize_every > 0
        throw(ArgumentError(
            "`$name` has no re-orthonormalisation; use `reorthonormalize_every = 0`"))
    end
    geo = geometry(x₀, _method_representation(core))
    pt = point(geo, x₀, rng)
    x = _point_view(geo, pt)
    ms = init_method_state(core, geo, pt)
    state = OptimizationState(
        geo, pt, prepare_gradient(prob, x, p), ms; preconditioner, gradient_norm)
    OptimizationSolver(prob, core, opts, state, p, rng)
end

"""
    solve(prob::OptimizationProblem, x₀, method, p = nothing;
        preconditioner = nothing, gradient_norm = nothing,
        options = nothing, rng = Random.default_rng(), kwargs...)

Minimise `prob` from `x₀` and return `(x, status)`, where `status` is an
[`GeometricOptimizers.OptimizationStatus`](@ref). The arguments are those of
[`init`](@ref CommonSolve.init), and `x₀` keeps its values.
"""
function CommonSolve.solve(prob::OptimizationProblem, x₀, method, p = nothing; kwargs...)
    _solve_loop!(init(prob, x₀, method, p; kwargs...); refresh = false)
end

"""
    solve!(solver::OptimizationSolver)
    solve!(solver::OptimizationSolver, x, p = solver.p)

Run a new solve and return `(x, status)`, where `status` is an
[`GeometricOptimizers.OptimizationStatus`](@ref). The solve evaluates its start afresh and counts from 0.

`solve!(solver)` starts at the iterate that `solver` holds and returns it. `solve!(solver, x, p)`
starts at `x`, which receives the solution. An `x` of another type, size or key layout than the iterate
`solver.state.x`, a `NetworkParameters` `x` with overlapping leaf storage (within `x` or across
different leaves of `solver.state.x`), a drift of `x` that [`init`](@ref CommonSolve.init) refuses, or a
`p` of another type than that of `init`, raises an `ArgumentError` and changes neither `solver` nor `x`.
The iterate is a copy of the start and can have another type: that of a view of a `Vector` is a
`Vector`. On a [`SymplecticStiefelManifold`](@ref) and a [`BiorthogonalManifold`](@ref), an `x` equal to
the iterate keeps its [`GlobalSection`](@ref), and any other `x` gets a new one.

A second solve from a solution measures its gradient test against the small gradient there, and can end
with `STALLED`; `g_abstol` avoids that.
"""
function CommonSolve.solve!(solver::OptimizationSolver)
    _solve_loop!(solver; refresh = true)
end

function _solve_loop!(solver::OptimizationSolver; refresh::Bool)
    (; state, method, options) = solver
    state.iterations = state.f_calls = state.g_calls = state.hvp_calls = 0
    state.linesearch_failures = 0
    _reset_preconditioner!(state.preconditioner)
    state.stepnorm = zero(state.stepnorm)
    reset_method!!(state, method)
    evaluate!!(solver; refresh)
    status = current_status(solver, SUCCESS)
    for _ in 1:(options.max_iterations)
        status.code === MAXITERS || break
        status = step!!(solver)
    end
    state.x, status
end

function _check_same_iterate(state_x::AbstractArray, x)
    typeof(x) === typeof(state_x) && axes(x) == axes(state_x) || throw(ArgumentError(
        "the iterate of this solver is a $(typeof(state_x)) of size $(size(state_x)), not a " *
        "$(typeof(x))" * (x isa AbstractArray ? " of size $(size(x))" : "")))
    nothing
end
function _check_same_iterate(state_x::NetworkParameters, x)
    x isa NetworkParameters || throw(ArgumentError(
        "the iterate of this solver is a $(typeof(state_x)), not a $(typeof(x))"))
    _check_same_tree(params(state_x), params(x))
    nothing
end
function _check_same_tree(ref::NamedTuple{K}, got::NamedTuple) where {K}
    ks = keys(got)
    if length(ks) != length(K) || !all(k -> haskey(got, k), K)
        throw(ArgumentError(
            "the iterate of this solver has keys $(K), not $(ks)"))
    end
    for k in K
        r = getfield(ref, k)
        g = getfield(got, k)
        if r isa NamedTuple
            g isa NamedTuple || throw(ArgumentError(
                "the iterate of this solver has a nested `NamedTuple` at key :$k, not " *
                "$(typeof(g))"))
            _check_same_tree(r, g)
        else
            _check_same_iterate(r, g)
        end
    end
    nothing
end

_leaf_storage(x::Manifold) = x.A
_leaf_storage(x::AbstractArray) = x

@inline function _storages_alias(a::AbstractArray, b::AbstractArray)
    !isempty(a) && !isempty(b) && Base.mightalias(a, b)
end

@generated function _flatten_leaf_storages(ref::NamedTuple{K}, got::NamedTuple) where {K}
    stmts = Expr[]
    rex = Expr[]
    gex = Expr[]
    for (i, k) in enumerate(K)
        qk = QuoteNode(k)
        if fieldtype(ref, k) <: NamedTuple
            v = Symbol(:sub_, i)
            push!(stmts,
                :($v = _flatten_leaf_storages(getfield(ref, $qk), getfield(got, $qk))))
            push!(rex, :($v[1]...))
            push!(gex, :($v[2]...))
        else
            push!(rex, :(_leaf_storage(getfield(ref, $qk))))
            push!(gex, :(_leaf_storage(getfield(got, $qk))))
        end
    end
    push!(stmts, :(return (($(rex...),), ($(gex...),))))
    Expr(:block, stmts...)
end

_check_disjoint_iterate(::AbstractArray, _) = nothing
function _check_disjoint_iterate(state_x::NetworkParameters, x::NetworkParameters)
    state_x === x && return nothing
    refs, xs = _flatten_leaf_storages(params(state_x), params(x))
    n = length(xs)
    for i in 1:n
        xi = xs[i]
        for j in (i + 1):n
            _storages_alias(xi, xs[j]) && throw(ArgumentError(
                "solve!: parameter tree has leaves sharing overlapping storage; " *
                "target leaves for in-place `solve!` must be disjoint"))
        end
    end
    for i in 1:n
        xi = xs[i]
        for j in 1:n
            rj = refs[j]
            (i == j && xi === rj) && continue
            _storages_alias(xi, rj) && throw(ArgumentError(
                "solve!: parameter tree has leaves sharing overlapping storage with " *
                "`solver.state.x`; target leaves for in-place `solve!` must be disjoint"))
        end
    end
    nothing
end

function CommonSolve.solve!(solver::OptimizationSolver, x, p = solver.p)
    state = solver.state
    _check_same_iterate(state.x, x)
    _check_disjoint_iterate(state.x, x)
    _check_parameters(solver, p)
    _check_point(state.geo, x)
    state.held = false
    state.needs_refresh = true
    ref = state.method_state === nothing ? nothing : state.prev_pt
    _reset_point!!(state.pt, state.geo, x, solver.rng, ref)
    if state.method_state !== nothing
        copy_point!!(state.prev_pt, state.geo, state.pt)
    end
    state.needs_refresh = false
    solver.p = p
    _, status = _solve_loop!(solver; refresh = false)
    solution!!(x, state.geo, state.pt)
    x, status
end

# The exported `solve` and `solve!` are the functions of SimpleSolvers.
function solve(prob::OptimizationProblem, args...; kwargs...)
    CommonSolve.solve(prob, args...; kwargs...)
end
solve!(solver::OptimizationSolver, args...) = CommonSolve.solve!(solver, args...)

function _check_parameters(
        ::OptimizationSolver{PR, M, O, S, P, RNG}, p) where {PR, M, O, S, P, RNG}
    p isa P || throw(ArgumentError(
        "the parameters of this solver are of type $P, with which it was built, not $(typeof(p))"))
    nothing
end

function _restore_step!(state, prev_pt, prev_g, prev_f, prev_gnorm, prev_stepnorm, prev_ms)
    copy_point!!(state.pt, state.geo, prev_pt)
    if state.method_state !== nothing
        copy_point!!(state.prev_pt, state.geo, prev_pt)
    end
    _copy_euclidean!!(state.g, state.geo, prev_g)
    _copy_method_state!!(state.method_state, prev_ms)
    state.f = prev_f
    state.gnorm = prev_gnorm
    state.stepnorm = prev_stepnorm
    state.held = true
    state
end

function _accept_and_reorthonormalize!!(solver::OptimizationSolver)
    (; state, method, prob) = solver
    prev_pt = copy_point!!(_alloc_point_like(state.geo, state.pt), state.geo, state.pt)
    prev_g = _copy_euclidean!!(_euclidean_gradient(state.geo, state.x), state.geo, state.g)
    prev_ms = _alloc_method_state_like(state.method_state)
    _copy_method_state!!(prev_ms, state.method_state)
    prev_f = state.f
    prev_gnorm = state.gnorm
    prev_stepnorm = state.stepnorm
    code = accept!!(state, method, prob, solver.p)
    code === SUCCESS || return code
    state.held = false
    try
        if reorthonormalize!!(state.pt, state.geo) === nothing
            _restore_step!(
                state, prev_pt, prev_g, prev_f, prev_gnorm, prev_stepnorm, prev_ms)
            return NONFINITE
        end
        f_proj = both_at!!(state.g, state, prob, state.x, solver.p)
        gnorm_proj = _riemannian_gradient_norm(state.geo, state.pt, state.g)
        if !(isfinite(f_proj) && isfinite(gnorm_proj) &&
             isfinite(drift(state.geo, state.pt)))
            _restore_step!(
                state, prev_pt, prev_g, prev_f, prev_gnorm, prev_stepnorm, prev_ms)
            return NONFINITE
        end
        state.f = f_proj
        state.gnorm = gnorm_proj
        if state.method_state !== nothing
            copy_point!!(state.prev_pt, state.geo, state.pt)
        end
        state.held = true
    catch
        _restore_step!(state, prev_pt, prev_g, prev_f, prev_gnorm, prev_stepnorm, prev_ms)
        rethrow()
    end
    SUCCESS
end

"""
    step!!(solver::OptimizationSolver)
    step!!(solver::OptimizationSolver, p)

Take one step and return the [`GeometricOptimizers.OptimizationStatus`](@ref) that a solve would return
if it stopped there, with the code `MAXITERS` where no stop test holds. A step does not read
`max_iterations`.

`step!!(solver)` steps from the value and the gradient that the last step left, and evaluates them first
only where the solver holds none, as after [`init`](@ref CommonSolve.init). It relies on the objective,
the parameters and the iterate of that evaluation.

`step!!(solver, p)` declares a change of any of the three: of the parameters, also of an array `p` that
the caller changed in place; of what the objective reads; or of the iterate `solver.state.x`. It stores
`p` and evaluates the value and the gradient at the iterate again before the step, whatever `p` is, at
the cost of one value and one gradient. The gradient there becomes the reference of the relative gradient
test, and the count of stalled iterations starts again, because the values of two objectives do not
compare. For the same reason the reference value of a non-monotone `Backtracking` becomes the value there,
so a loop that calls only this form has a monotone search. A caller that changed the objective alone passes
`solver.p`. A `p` of another type than that of [`init`](@ref CommonSolve.init), and a changed iterate with a
drift that `init` refuses, raise an `ArgumentError`.
"""
function step!!(solver::OptimizationSolver)
    (; state, method, options, prob) = solver
    state.held || evaluate!!(solver; refresh = false)
    _is_finite(state) || return current_status(solver, NONFINITE)
    f = state.f
    _refresh_preconditioner!(state.preconditioner, state.x, solver.p)
    direction!!(state, method)
    clear_trials!!(state)
    m = options.reorthonormalize_every
    code = if m > 0 && _has_manifold(state.geo) && (state.iterations + 1) % m == 0
        _accept_and_reorthonormalize!!(solver)
    else
        accept!!(state, method, prob, solver.p)
    end
    code === SUCCESS && record_step!!(state, method, f)
    current_status(solver, code)
end

function step!!(solver::OptimizationSolver, p)
    _check_parameters(solver, p)
    solver.p = p
    evaluate!!(solver; refresh = true)
    step!!(solver)
end

# Take up an edit of the iterate by the caller: complete the section of an edited leaf, and clear what
# the method holds in the old frame.
function _refresh_iterate!!(solver::OptimizationSolver)
    (; state, method) = solver
    state.needs_refresh = true
    ref = state.method_state === nothing ? nothing : state.prev_pt
    changed = _refresh_point_changed!!(state.pt, state.geo, solver.rng, ref)
    _invalidate_method_frame!!(state, method, changed)
    if state.method_state !== nothing
        copy_point!!(state.prev_pt, state.geo, state.pt)
    end
    state.needs_refresh = false
    solver
end

# Evaluate the value and the gradient at the iterate, and start the stop tests there. `held` is set
# last, so that an objective that throws leaves a state that the next step evaluates again.
function evaluate!!(solver::OptimizationSolver; refresh::Bool = true)
    (; state, method, prob, p) = solver
    state.held = false
    (refresh || state.needs_refresh) && _refresh_iterate!!(solver)
    state.f = both_at!!(state.g, state, prob, state.x, p)
    state.gnorm = _stop_norm(state, state.pt, state.g)
    state.measure = state.reference = state.smallest = stationarity(state, method)
    state.stalls = 0
    state.merit = state.f
    state.weight = one(state.f)
    state.held = true
    state
end

function _is_finite(state)
    isfinite(state.f) && isfinite(state.gnorm) && isfinite(drift(state.geo, state.pt))
end

# Count a step taken from the value `f`, and whether it is a stall: a change of the value within its
# rounding error without a new smallest measure of stationarity. A step that lowers that measure is
# progress that the value cannot show. Advance the reference value of the line search.
function record_step!!(state, method, f)
    state.iterations += 1
    state.measure = stationarity(state, method)
    flat = abs(state.f - f) ≤ 4 * eps(typeof(f)) * abs(f)
    lower = state.measure < state.smallest
    state.stalls = flat && !lower ? state.stalls + 1 : 0
    lower && (state.smallest = state.measure)
    _advance_reference!!(state, oftype(state.f, _nonmonotone(method)))
end

# The weight `η` of the earlier values in the reference of the line search of `method`. Only `Backtracking`
# reads a reference, and with 0 the reference is the value at the iterate.
function _nonmonotone(method)
    hasfield(typeof(method), :linesearch) ? _search_nonmonotone(method.linesearch) : 0
end
_search_nonmonotone(_) = 0
_search_nonmonotone(linesearch::GeometricSolvers.Backtracking) = linesearch.nonmonotone

# The recurrence of Zhang and Hager for the average `merit` and its `weight`, with the value at the new
# iterate: `Q₊ = ηQ + 1` and `C₊ = (ηQC + f₊)/Q₊`.
function _advance_reference!!(state, η)
    weight = η * state.weight + 1
    old = η * state.weight / weight
    state.merit = old * state.merit + (1 - old) * state.f
    state.weight = weight
    state
end

# The gradient test. Each tolerance is compared by itself, because the relative one is `NaN` for an
# infinite `g_reltol` at a zero gradient.
function _is_stationary(state, options)
    state.measure ≤ options.g_abstol || state.measure ≤ options.g_reltol * state.reference
end

# The status at the iterate after a step that ended with `code`.
function current_status(solver::OptimizationSolver, code)
    (; state, options) = solver
    d = drift(state.geo, state.pt)
    finite = isfinite(state.f) && isfinite(state.gnorm) && isfinite(d)
    code = (code === NONFINITE || !finite) ? NONFINITE :
           _is_stationary(state, options) ? SUCCESS :
           code !== SUCCESS ? code :
           state.stalls ≥ options.max_stalls ? STALLED : MAXITERS
    OptimizationStatus(code, state.iterations, state.f_calls, state.g_calls,
        state.hvp_calls, state.linesearch_failures, _preconditioner_failures(state.preconditioner),
        state.f, state.measure, state.stepnorm, d)
end
