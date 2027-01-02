# The training loop on the solve core: one step per batch, with a step size from a schedule or a rule and
# no stop test, and a method for the whole iterate or one per leaf of a parameter tree.

"""
    TrainingSolver

The training loop that [`TrainingOptimizer`](@ref)`(prob, x₀, method, p)` prepares: an
[`GeometricOptimizers.OptimizationSolver`](@ref) `solver`, whose iterate is `solver.state.x`, the
schedule or the rule `step_size`, the last `epoch` that a step was given, and `search_start`, the step at
which the next search of a [`StochasticArmijo`](@ref) starts, and `NaN` for any other `step_size`.
"""
mutable struct TrainingSolver{S <: OptimizationSolver, H, T <: AbstractFloat}
    const solver::S
    const step_size::H
    epoch::Int
    search_start::T
end

"""
    TrainingOptimizer(prob::OptimizationProblem, x₀, method, p = nothing;
        step_size = default_step_size(method), rng = Random.default_rng())

Prepare the training of the parameters `x₀` on the loss `prob`, with one
[`GeometricOptimizers.step!!`](@ref) per batch. A batch is a value of the parameters `p` of
[`OptimizationProblem`](@ref). `p` here is a first batch and fixes the type of every later one. The
constructor evaluates neither the objective nor its gradient; the preparation of an automatic gradient
by another backend than `AutoForwardDiff` can call the objective. The result holds a copy of `x₀`, and
its iterate is `opt.solver.state.x`.

- `x₀` is a start of `solve`. A [`NeuralNetworkParameters.NetworkParameters`](@extref) tree can also
  hold a [`SymmetricMatrix`](@ref), a [`SkewSymMatrix`](@ref), a [`StrictlyLowerTriangular`](@ref) or
  a [`StrictlyUpperTriangular`](@ref). Such a packed leaf is stepped as the vector of its storage: the
  objective reads the matrix, and the gradient buffer of the leaf is a plain vector that takes the
  derivative with respect to the storage, not the cotangent of the dense matrix.
- `method` is a [`GradientMethod`](@ref), [`MomentumMethod`](@ref), [`Adam`](@ref),
  [`ScalarMomentAdam`](@ref), [`AdamWithEuclideanDecay`](@ref) or [`FactoredStiefelAdam`](@ref), or, on
  a tree, a [`CompositeMethod`](@ref). Its `representation` holds the retraction. A `method` with a
  `linesearch` raises an `ArgumentError`. The first four run on a [`SymplecticStiefelManifold`](@ref) and
  a [`BiorthogonalManifold`](@ref) too.
- `step_size` is a finite positive number, a schedule or a rule. A schedule is an `isbits` callable from
  the schedule index to the step size, such as [`LinearDecay`](@ref) or [`DecayingStatic`](@ref). A rule
  finds the step size from the batch of the step: [`StochasticPolyak`](@ref) or
  [`StochasticArmijo`](@ref). All leaves take the same step size. The cap `α_max` of a method shortens the
  step of its own leaf; that of a single method on a tree shortens the step of the whole tree. Under a
  `StochasticArmijo`, each of these caps bounds the one step of all leaves.
- `rng` completes the sections of [`GeometricOptimizers.Lift`](@ref).

A start that the loop or a method does not take raises an `ArgumentError`, which names the leaf of a
tree that causes it.

A single [`Adam`](@ref) or [`ScalarMomentAdam`](@ref) on a tree has one step counter for all leaves. In
a `CompositeMethod` each leaf has a state and a counter of its own, so a manifold leaf that the caller
edits restarts alone.

# Examples

```jldoctest; setup = :(using GeometricOptimizers)
loss = OptimizationProblem((x, batch) -> sum(abs2, x .- batch) / 2)
opt = TrainingOptimizer(loss, [0.0], GradientMethod(), 2.0; step_size = 0.5)
GeometricOptimizers.step!!(opt, 2.0)
GeometricOptimizers.step!!(opt, 4.0)
opt.solver.state.x

# output

1-element Vector{Float64}:
 2.5
```
"""
function TrainingOptimizer(prob::OptimizationProblem, x₀, method, p = nothing;
        step_size = default_step_size(method), rng::AbstractRNG = Random.default_rng())
    _check_training_start(prob, x₀)
    T = _leaf_eltype(x₀)
    core, geo = _training_method(T, method, x₀)
    schedule = _schedule(T, step_size)
    pt = point(geo, x₀, rng)
    ad = prepare_gradient(prob, _point_view(geo, pt), p)
    state = OptimizationState(geo, pt, ad, _training_state(core, geo, pt))
    TrainingSolver(OptimizationSolver(prob, core, OptimizationOptions(T), state, p, rng),
        schedule, 0, _first_search_start(T, schedule))
end

"""
    epoch_number(opt::TrainingSolver)

The last epoch that a step of `opt` was given and took, and `0` before the first one. A second training
loop on `opt` resumes at `epoch_number(opt) + 1`.
"""
epoch_number(opt::TrainingSolver) = opt.epoch

## The start

# Run `f` for the leaf at `path`, and name the leaf in the `ArgumentError` of a refusal.
function _at_leaf(f, path)
    try
        f()
    catch e
        e isa ArgumentError || rethrow()
        throw(ArgumentError("leaf `$(join(path, '.'))`: $(e.msg)"))
    end
end

# Raise an `ArgumentError` for a start that the training loop does not take. The leaves of a tree have one
# element type, because a `NetworkParameters` cannot hold two.
_check_training_start(prob, x₀) = check_start(prob, x₀)
function _check_training_start(prob, x₀::NetworkParameters)
    _check_training_leaves(params(x₀), (), nothing)
    # the checks of a solve that concern the whole tree, with the storage of each packed leaf
    check_start(prob, NetworkParameters(_tree_coordinates(params(x₀))))
end

_tree_coordinates(nt::NamedTuple) = map(_tree_coordinates, nt)
_tree_coordinates(x) = x
_tree_coordinates(x::VectorStorageMatrix) = _storage_coordinates(x)

# Check each leaf by itself and against the backend of those before it, which the walk returns.
function _check_training_leaves(nt::NamedTuple, path, backend)
    for (k, x) in pairs(nt)
        pathₖ = (path..., k)
        backend = _at_leaf(pathₖ) do
            x === (;) && throw(ArgumentError("a nested `NamedTuple` cannot be empty"))
            x isa NamedTuple ? backend : _check_tree_leaf(_tree_coordinates(x), backend)
        end
        x isa NamedTuple && (backend = _check_training_leaves(x, pathₖ, backend))
    end
    backend
end

## The method of the whole iterate, or of each leaf

"""
    LeafMethods(methods)

One method per leaf of a parameter tree, in a `NamedTuple` of the shape of the tree: a
[`GeometricOptimizers.AbstractCompositeMethod`](@ref) as the training loop runs it. Each leaf has a
method state of its own.
"""
struct LeafMethods{M <: NamedTuple}
    methods::M
end

# The method as the training loop runs it, and the geometry of the iterate under it.
function _training_method(::Type{T}, method, x₀) where {T}
    core = _core_training_method(T, method)
    _check_method_start(core, x₀)
    core, geometry(x₀, _method_representation(core))
end
function _training_method(::Type{T}, method, x₀::NetworkParameters) where {T}
    core = _core_training_method(T, method)
    geo = _training_geometry(T, core, params(x₀), ())
    _check_method_start(core, x₀)
    core, geo
end
function _training_method(::Type{T}, method::AbstractCompositeMethod, x₀) where {T}
    throw(ArgumentError(
        "a $(nameof(typeof(method))) steps the leaves of a `NetworkParameters` tree, not a " *
        "$(typeof(x₀)), which takes one method"))
end
function _training_method(
        ::Type{T}, method::AbstractCompositeMethod, x₀::NetworkParameters) where {T}
    methods = _leaf_methods(T, method, params(x₀), ())
    LeafMethods(methods), _training_geometry(T, methods, params(x₀), ())
end

# The loop evaluates the gradient once per step, at the iterate. A quasi-Newton method would read the same
# gradient at both ends of a step, and `Newton` forms its direction where a solve accepts a trial. Every
# method is therefore refused that is not known to run on one gradient.
function _core_training_method(::Type{T}, method) where {T}
    throw(ArgumentError(
        "a training step runs `GradientMethod`, `MomentumMethod`, `Adam`, `ScalarMomentAdam`, " *
        "`AdamWithEuclideanDecay` or `FactoredStiefelAdam`, and not a `$(nameof(typeof(method)))`, " *
        "whose step belongs to `solve`"))
end
function _core_training_method(::Type{T}, method::FirstOrderMethod) where {T}
    hasproperty(method, :linesearch) && method.linesearch !== nothing &&
        throw(ArgumentError(
            "a training step does not run the `linesearch` of a `$(nameof(typeof(method)))`: give " *
            "the step size, or a rule for it, with the keyword `step_size`"))
    core_method(T, method)
end

function _leaf_methods(
        ::Type{T}, method, nt::NamedTuple{K}, path) where {T, K}
    NamedTuple{K}(map(K) do k
        x = nt[k]
        x isa NamedTuple ? _leaf_methods(T, method, x, (path..., k)) :
        _at_leaf(() -> _core_training_method(T, leafmethod(method, x)), (path..., k))
    end)
end

_method_at(method, _) = method
_method_at(methods::NamedTuple, k) = methods[k]

# The geometry of a tree, where `methods` is the method of every leaf or the tree of their methods.
function _training_geometry(::Type{T}, methods, nt::NamedTuple{K}, path) where {T, K}
    leaves = NamedTuple{K}(map(K) do k
        x, method = nt[k], _method_at(methods, k)
        x isa NamedTuple && return _training_geometry(T, method, x, (path..., k))
        _at_leaf((path..., k)) do
            _check_method_start(method, x)
            x isa VectorStorageMatrix && return _packed_geometry(x)
            geo = _leaf_geometry(x, _method_representation(method))
            _check_point(geo, x)
            geo
        end
    end)
    grad_tmp = _tree_grad_tmp_nt(Val(K), leaves, nt)
    TreeGeometry{T, typeof(leaves), typeof(grad_tmp)}(leaves, grad_tmp)
end

# The state of the method. That of a method without one is `(;)` and not `nothing`, so that the
# iterate has a `prev_pt`, which tells an edit by the caller from the round-off of the steps.
_training_state(method, geo, pt) = something(init_method_state(method, geo, pt), (;))
_training_state(m::LeafMethods, geo, pt) = _training_state(m.methods, geo, pt)
function _training_state(methods::NamedTuple{K}, geo::TreeGeometry, pt) where {K}
    _tree_map(_training_state, Val(K), methods, geo.leaves, _align_nt(Val(K), pt))
end

## The hooks of `LeafMethods`

# What the hooks of a method read of an `OptimizationState`, for one leaf of it.
mutable struct LeafState{T, GEO, PT, G, V, MS}
    const f::T
    const geo::GEO
    const pt::PT
    const g::G
    ξ::V
    const method_state::MS
end

# Call `hook(leafstate, method, extrasᵢ...)` for every leaf, where each of `extras` is a tree of the
# shape of the iterate. The hooks write the arrays of `ξ` and of the method state in place.
function _foreach_leaf(hook::F, state, m::LeafMethods, extras...) where {F}
    _foreach_leaf(hook, state.f, m.methods, state.geo, state.pt, state.g, state.ξ,
        state.method_state, extras...)
    state
end
function _foreach_leaf(hook::F, f, methods::NamedTuple{K}, geo::TreeGeometry,
        trees...) where {F, K}
    nts = map(t -> _check_tree_container(Val(K), t), trees)
    _tree_foreach((mᵢ, geoᵢ, treesᵢ...) -> _foreach_leaf(hook, f, mᵢ, geoᵢ, treesᵢ...),
        Val(K), methods, geo.leaves, nts...)
end
function _foreach_leaf(hook::F, f, method, geo, pt, g, ξ, ms, extras...) where {F}
    hook(LeafState(f, geo, pt, g, ξ, ms), method, extras...)
end

direction!!(state, m::LeafMethods) = _foreach_leaf(direction!!, state, m)
function _invalidate_method_frame!!(state, m::LeafMethods, changed)
    _foreach_leaf(_invalidate_method_frame!!, state, m, changed)
end
function update_method!!(state, m::LeafMethods, α, step, prev_pt, prev_g)
    _foreach_leaf((s, mᵢ, stepᵢ, prevᵢ, gᵢ) -> update_method!!(s, mᵢ, α, stepᵢ, prevᵢ, gᵢ),
        state, m, step, prev_pt, prev_g)
end
# The smallest cap of all leaves, for one step of the whole tree.
function _method_αmax(state, m::LeafMethods)
    cap = Ref(typemax(state.f))
    _foreach_leaf((s, mᵢ) -> (cap[] = min(cap[], _method_αmax(s, mᵢ))), state, m)
    cap[]
end

# The largest cap of all leaves: a finite upper bound where every leaf has a cap.
function _max_method_αmax(state, m::LeafMethods)
    cap = Ref(zero(state.f))
    _foreach_leaf((s, mᵢ) -> (cap[] = max(cap[], _method_αmax(s, mᵢ))), state, m)
    cap[]
end

# Shorten the direction of each method whose step `α` is above its cap.
function _cap_direction!!(state, method, α)
    cap = _method_αmax(state, method)
    cap < α && (state.ξ = scale!!(state.ξ, state.geo, cap / α))
    state
end
function _cap_direction!!(state, m::LeafMethods, α)
    _foreach_leaf((s, mᵢ) -> _cap_direction!!(s, mᵢ, α), state, m)
end

# Move `state` by `α`, capping a single method directly and scaling only leaves below the tree's bound.
function _take_capped_step!!(state, method, α)
    _move!!(state, method, min(α, _method_αmax(state, method)))
end
function _take_capped_step!!(state, method::LeafMethods, α)
    α_eff = min(α, _max_method_αmax(state, method))
    _cap_direction!!(state, method, α_eff)
    _move!!(state, method, α_eff)
end

## The step

"""
    step!!(opt::TrainingSolver, p)
    step!!(opt::TrainingSolver, p, epoch)

Take one training step on the batch `p` and return its
[`GeometricOptimizers.OptimizationStatus`](@ref).

The step size is that of the schedule at the index `epoch`, or, without one, at the number of the step,
`iterations + 1`. [`epoch_number`](@ref)`(opt)` then returns `epoch`. A [`StochasticPolyak`](@ref) or a
[`StochasticArmijo`](@ref) finds the step size from `p` and does not read the index.

A step evaluates the value and the gradient once, at the iterate and with `p`. Only a `StochasticArmijo`
evaluates more: the value at each trial of its search, with the same `p`. `f` and `gnorm` of the status
therefore belong to the iterate before the step, and `stepnorm` and `drift` to the step.
`linesearch_failures` counts the searches that ended without `SUCCESS`. The code is `MAXITERS`, also at a
zero gradient, because the loop has no stop test. Where the value, the gradient or the new point is not
finite, the code is `NONFINITE`, and the iterate, the state of the method, `iterations` and the epoch stay
as they were; the next batch continues from there. The same holds for a new point on a
[`SymplecticStiefelManifold`](@ref) or a [`BiorthogonalManifold`](@ref) whose
[`GeometricOptimizers.drift`](@ref) is 1 or more, for a gradient or a step whose norm is not finite, and
for a search whose slope or last trial is not finite. They also stay where the objective throws. In a
status with the code `NONFINITE`, `stepnorm` is that of the last step taken (or zero after
[`GeometricOptimizers.import_state!!`](@ref) until the next accepted step), and `drift` that of the
iterate.

An `epoch` below 1, a schedule that gives no finite nonnegative number, and a `p` of another type than
that of the constructor raise an `ArgumentError` before the evaluation. The caller may edit the iterate
between two steps; the moments of an edited manifold leaf start again. The next step takes up the edit
before it reads the batch, so these moments start again also where that step returns `NONFINITE` or the
objective throws. An edit with a drift that the constructor refuses raises an `ArgumentError` there.
"""
function step!!(opt::TrainingSolver, p, epoch::Union{Nothing, Integer} = nothing)
    (; solver) = opt
    (; state, method) = solver
    e = _check_epoch(epoch)
    t = e === nothing ? state.iterations + 1 : e
    step_size = _step_size_at(typeof(state.f), opt.step_size, t)
    _check_parameters(solver, p)
    solver.p = p
    evaluate!!(solver; refresh = true)
    # the value and the gradient belong to this batch, and the next step has another one
    state.held = false
    _is_finite(state) || return _training_status(state, NONFINITE)
    direction!!(state, method)
    code = _take_step!!(opt, step_size, p)
    if code !== NONFINITE
        state.iterations += 1
        e === nothing || (opt.epoch = e)
    end
    _training_status(state, code)
end

# Move `state` by `α` along its direction, or return `NONFINITE` and leave it where `_finite_point`
# refuses the new point or the norm of the step is not finite.
function _move!!(state, method, α)
    (; geo, pt, prev_pt, ξ) = state
    state.y, step = retract!!(state.y, geo, pt, ξ, α)
    _finite_point(geo, state.y) || return NONFINITE
    stepnorm = α * riemannian_norm(geo, pt, ξ)
    isfinite(stepnorm) || return NONFINITE
    state.stepnorm = stepnorm
    copy_point!!(prev_pt, geo, pt)
    copy_point!!(pt, geo, state.y)
    update_method!!(state, method, α, step, prev_pt, state.g)
    copy_point!!(prev_pt, geo, pt)
    MAXITERS
end

function _training_status(state, code)
    # a training step has no preconditioner, so its count of failures is 0
    OptimizationStatus(code, state.iterations, state.f_calls, state.g_calls,
        state.hvp_calls, state.linesearch_failures, 0, state.f, state.gnorm, state.stepnorm,
        drift(state.geo, state.pt))
end
