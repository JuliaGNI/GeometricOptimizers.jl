# Save and restore the state of a training loop as host arrays and numbers.

"""
    export_state(opt::TrainingSolver)

The state of a training loop as a `NamedTuple` `(; x, method, iterations, epoch, f_calls, g_calls)` of
host `Array`s, numbers and nested `NamedTuple`s. It shares no array with `opt`, and the caller chooses
the file format. [`GeometricOptimizers.import_state!!`](@ref) reads it back, and every accepted step and
all subsequent steps after it equal those of `opt` bit for bit, on the same machine and package versions
(`stepnorm` resets to zero on import, so any `NONFINITE` batch before the next accepted step reports
`stepnorm = 0`).

- `x` has the keys of the iterate. A manifold leaf in [`GeometricOptimizers.Lift`](@ref) is `(; Y, λ)`,
  the point and its complement; a packed leaf is the vector of its storage; every other leaf is its
  array.
- `method` is the memory of the method: `(;)` for [`GradientMethod`](@ref), `p` for
  [`MomentumMethod`](@ref), `m₁`, `rms₂` and `t` for [`Adam`](@ref), [`AdamWithEuclideanDecay`](@ref) and
  [`ScalarMomentAdam`](@ref), and `A₁`, `K₁`, `V_W`, `v_K` and `t` for [`FactoredStiefelAdam`](@ref). For
  a [`CompositeMethod`](@ref) it is the tree of these.
- With a [`StochasticArmijo`](@ref) the state has one more key, `step_size = (; α, linesearch_failures)`:
  the step at which the next search starts, and the count of the status. A schedule and a
  [`StochasticPolyak`](@ref) have no state, and the key is absent.

**Not saved:** the method and its coefficients, the schedule or the rule, the problem, `rng`, and a
[`HeldOutStopping`](@ref). The caller builds the optimizer for the import with the same ones. `rng`
matters only after an edit of a leaf in `Lift`.

An edit of the iterate since the last step is taken up first, as the next step would do it: the moments
of an edited manifold leaf start again.
"""
function export_state(opt::TrainingSolver)
    _refresh_iterate!!(opt.solver)
    _to_host(_live_state(opt))
end

"""
    import_state!!(opt::TrainingSolver, s)

Set `opt` to the state `s` of [`GeometricOptimizers.export_state`](@ref) and return it. `opt` comes from
the same problem, method, schedule or rule, and shapes of the parameters as the exported one; its own
iterate and `rng` do not matter. `s` keeps its arrays.

The entries are paired by key. A missing or an extra key, another size and another element type raise an
`ArgumentError`, and `opt` stays as it was. This refuses the state of a method with another layout, and a
state with the key `step_size` where `opt` has no [`StochasticArmijo`](@ref), or the reverse. The
state does not name its method, so an import cannot tell two methods with one layout apart:
[`Adam`](@ref) and [`AdamWithEuclideanDecay`](@ref) each take the state of the other. The caller makes
sure that the method and its coefficients are the same. The values are not tested: after the import of a
`NaN` the next step returns `NONFINITE`. Two exceptions hold: a `NaN` only in the complement `λ` of a leaf
in `Lift` (the next step takes it for an edit, completes the point with a new `λ` from `rng`, and starts
the moments of the leaf again), and a `NaN` in `step_size.α` of a [`StochasticArmijo`](@ref) (the next
search replaces it with `min(1, ceiling)` and runs from there). `stepnorm` is reset to zero on import, so
any `NONFINITE` batch before the next accepted step reports `stepnorm = 0`, while every accepted step and
all subsequent steps match bit for bit.
"""
function import_state!!(opt::TrainingSolver, s)
    (; state, method) = opt.solver
    # everything is checked before the first write
    saved = _checked_state(_live_state(opt), s, ())
    _write_arrays!(_live_point(state.geo, state.pt), saved.x)
    copy_point!!(state.prev_pt, state.geo, state.pt)
    _write_method!(method, state.method_state, saved.method)
    _write_step_size!(opt, opt.step_size, saved)
    state.iterations = saved.iterations
    state.f_calls = saved.f_calls
    state.g_calls = saved.g_calls
    opt.epoch = saved.epoch
    state.stepnorm = zero(state.stepnorm)
    opt
end

## The layout: the live arrays and numbers of `opt` under the keys of the exported state

function _live_state(opt::TrainingSolver)
    (; state, method) = opt.solver
    (; x = _live_point(state.geo, state.pt),
        method = _live_method(method, state.method_state),
        iterations = state.iterations, epoch = opt.epoch,
        f_calls = state.f_calls, g_calls = state.g_calls,
        _live_step_size(opt, opt.step_size)...)
end

# The state of the step size: none for a schedule and for a rule that reads only its batch.
_live_step_size(_, _) = (;)
function _live_step_size(opt, ::StochasticArmijo)
    (; step_size = (;
        α = opt.search_start, opt.solver.state.linesearch_failures))
end

_live_point(::EuclideanGeometry, pt) = pt
_live_point(::AmbientGeometry, pt) = pt.A
_live_point(::AbstractLiftGeometry, pt) = (; Y = pt.Y.A, λ = pt.λ)
function _live_point(geo::TreeGeometry{<:Any, <:NamedTuple{K}}, pt) where {K}
    _tree_map(_live_point, Val(K), geo.leaves, _align_nt(Val(K), pt))
end

_live_tangent(v) = v
_live_tangent(v::LiftVector) = v.v
_live_tangent(v::NamedTuple) = map(_live_tangent, v)

# The fields of a method state that a later step reads.
_saved_fields(::NamedTuple{()}) = ()
_saved_fields(::MomentumMethodState) = (:p,)
_saved_fields(::Union{AdamMethodState, ScalarMomentAdamMethodState}) = (:m₁, :rms₂, :t)
_saved_fields(::FactoredStiefelAdamMethodState) = (:A₁, :K₁, :V_W, :v_K, :t)

function _live_method(_, ms)
    K = _saved_fields(ms)
    NamedTuple{K}(map(k -> _live_tangent(getfield(ms, k)), K))
end
_live_method(m::LeafMethods, ms) = _live_method(m.methods, ms)
function _live_method(methods::NamedTuple{K}, ms) where {K}
    _tree_map(_live_method, Val(K), methods, ms)
end

_to_host(x::Number) = x
_to_host(x::AbstractArray) = Array(x)
_to_host(x::NamedTuple) = map(_to_host, x)

## The import

# `got` in the key order of the live `ref`, with every array as an `Array`, or an `ArgumentError`.
function _checked_state(ref::NamedTuple{K}, got, path) where {K}
    got isa NamedTuple && issetequal(keys(got), K) || throw(ArgumentError(
        "$(_entry(path)) has the keys $(K), not " *
        (got isa NamedTuple ? "$(keys(got))" : "a $(typeof(got))")))
    NamedTuple{K}(map(k -> _checked_state(ref[k], got[k], (path..., k)), K))
end
function _checked_state(ref::AbstractArray, got, path)
    got isa AbstractArray && eltype(got) === eltype(ref) && size(got) == size(ref) ||
        throw(ArgumentError(
            "$(_entry(path)) is an array of $(eltype(ref)) of size $(size(ref)), not " *
            (got isa AbstractArray ? "one of $(eltype(got)) of size $(size(got))" :
             "a $(typeof(got))")))
    got isa Array ? got : Array(got)
end
function _checked_state(ref::Number, got, path)
    typeof(got) === typeof(ref) || throw(ArgumentError(
        "$(_entry(path)) is a $(typeof(ref)), not a $(typeof(got))"))
    got
end
function _entry(path)
    isempty(path) ? "the exported state" :
    "the entry `$(join(path, '.'))` of the exported state"
end

_write_arrays!(live::AbstractArray, saved) = (copyto!(live, saved); nothing)
function _write_arrays!(live::NamedTuple{K}, saved::NamedTuple{K}) where {K}
    foreach(k -> _write_arrays!(live[k], saved[k]), K)
end

_write_step_size!(_, _, _) = nothing
function _write_step_size!(opt, ::StochasticArmijo, saved)
    opt.search_start = saved.step_size.α
    opt.solver.state.linesearch_failures = saved.step_size.linesearch_failures
    nothing
end

function _write_method!(_, ms, saved::NamedTuple{K}) where {K}
    for k in K
        if saved[k] isa Number
            setfield!(ms, k, saved[k])
        else
            _write_arrays!(_live_tangent(getfield(ms, k)), saved[k])
        end
    end
end
_write_method!(m::LeafMethods, ms, saved::NamedTuple) = _write_method!(m.methods, ms, saved)
function _write_method!(methods::NamedTuple{K}, ms, saved::NamedTuple{K}) where {K}
    foreach(k -> _write_method!(methods[k], ms[k], saved[k]), K)
end
