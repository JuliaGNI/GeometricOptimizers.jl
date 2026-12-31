# The problem of the solve core: the objective, its gradient, and how the core evaluates them.

"""
    OptimizationProblem(f; gradient = nothing, value_and_gradient = nothing)

The minimisation of `f(x, p)` over `x`, with the parameters `p` given to the solve. The problem holds
functions and an automatic-differentiation backend, and no array, parameter or counter.

- `f(x, p)` returns the value, which is converted to the element type of `x`.
- `gradient(g, x, p)` writes the Euclidean gradient at `x` into `g`. Its return value is not read.
  On a [`StiefelManifold`](@ref) or [`GrassmannManifold`](@ref), `g` is a plain matrix of the shape
  of `x.A`; on a [`NeuralNetworkParameters.NetworkParameters`](@extref) tree, `g` is a `NetworkParameters` of plain arrays with
  the same keys. `gradient` can also be a backend of `ADTypes`, which differentiates `f` through
  `DifferentiationInterface`.
- `value_and_gradient(g, x, p)` writes the Euclidean gradient into `g` and returns the value, for an
  objective whose value and gradient share their work, such as one with a reverse-mode gradient.

With neither keyword the gradient comes from `AutoForwardDiff()`, which supports host arrays and
host [`StiefelManifold`](@ref)/[`GrassmannManifold`](@ref) starts. A start on a device or a
[`NeuralNetworkParameters.NetworkParameters`](@extref) tree has no `AutoForwardDiff()` gradient and needs one of the two
keywords.

`f`, `gradient` and `value_and_gradient` are functions of their arguments. A solve keeps the value and
the gradient at its iterate and does not evaluate them again there, so a caller that changes what the
functions read passes `p` to [`GeometricOptimizers.step!!`](@ref).

# Which function a solve calls

A line search asks for a value, for a slope, or for both at a trial. A value alone comes from `f`, and
a gradient alone from `gradient` where the problem has one. `value_and_gradient` serves every request
for both, and also a request for a gradient alone where it is the only gradient. In that last case the
value comes with the gradient: a search that asks for values only, such as `Backtracking` of
GeometricSolvers, then receives the value at the accepted step twice, once from `f` and once from
`value_and_gradient`. With `gradient` beside `value_and_gradient` it receives that value once.

# Example

```jldoctest
julia> prob = OptimizationProblem((x, p) -> sum(abs2, x .- p));

julia> x, status = solve(prob, [3.0, 4.0], GradientMethod(), 1.0);

julia> x ≈ [1, 1]
true

julia> status.code
SUCCESS::ReturnCode = 0x00
```
"""
struct OptimizationProblem{F, G, VG}
    f::F
    gradient::G
    value_and_gradient::VG
    # the only constructor, so that every problem has a source of its gradient
    function OptimizationProblem(f; gradient = nothing, value_and_gradient = nothing)
        source = _gradient_source(gradient, value_and_gradient)
        new{typeof(f), typeof(source), typeof(value_and_gradient)}(f, source, value_and_gradient)
    end
end

_gradient_source(gradient, value_and_gradient) = gradient
_gradient_source(::Nothing, ::Nothing) = AutoForwardDiff()

# Concrete objective wrappers for `AutoForwardDiff()` on CPU `StiefelManifold` and
# `GrassmannManifold` starts, differentiating with respect to the plain underlying matrix `Y.A`.
struct _StiefelObjective{F}
    f::F
end
(mf::_StiefelObjective)(A, p) = mf.f(StiefelManifold(A), p)

struct _GrassmannObjective{F}
    f::F
end
(mf::_GrassmannObjective)(A, p) = mf.f(GrassmannManifold(A), p)

_manifold_objective(f, ::StiefelManifold) = _StiefelObjective(f)
_manifold_objective(f, ::GrassmannManifold) = _GrassmannObjective(f)

_leaf_eltype(x::AbstractArray{T}) where {T} = T
_leaf_eltype(x::NetworkParameters) = _leaf_eltype(params(x))
_leaf_eltype(x::NamedTuple) = _leaf_eltype(first(x))

# The value at `x`, in the element type of `x`.
objective(prob::OptimizationProblem, x, p) = convert(_leaf_eltype(x), prob.f(x, p))

# Write the gradient at `x` into `g`. `ad` is the preparation of `prepare_gradient`.
gradient!!(g, prob::OptimizationProblem, x, p, ::Nothing) = (prob.gradient(g, x, p); g)
gradient!!(g, prob::OptimizationProblem, x, p, ad) = _ad_gradient!!(g, prob, x, p, ad)

function _ad_gradient!!(g, prob::OptimizationProblem, x, p, ad)
    DI.gradient!(prob.f, g, ad, prob.gradient, x, DI.Constant(p))
end
function _ad_gradient!!(g, prob::OptimizationProblem{F, G, VG},
        x::Union{StiefelManifold, GrassmannManifold}, p, ad) where {
        F, G <: AutoForwardDiff, VG}
    DI.gradient!(_manifold_objective(prob.f, x), g, ad, prob.gradient, x.A, DI.Constant(p))
end

"""
    value_and_gradient!!(g, prob, x, p)

Write the gradient of `prob` at `x` into `g` with one call of its `value_and_gradient`, and return the
value in the element type of `x`.
"""
function value_and_gradient!!(g, prob::OptimizationProblem, x, p)
    convert(_leaf_eltype(x), prob.value_and_gradient(g, x, p))
end

# The preparation of an automatic gradient, for iterates like `x` and parameters of the type of `p`.
# That of `AutoForwardDiff` does not call `f`; another backend can call it here.
prepare_gradient(prob::OptimizationProblem, x, p) = nothing
function prepare_gradient(prob::OptimizationProblem{<:Any, <:AbstractADType}, x, p)
    DI.prepare_gradient(prob.f, prob.gradient, x, DI.Constant(p))
end
function prepare_gradient(prob::OptimizationProblem{<:Any, <:AutoForwardDiff},
        x::Union{StiefelManifold, GrassmannManifold}, p)
    DI.prepare_gradient(_manifold_objective(prob.f, x), prob.gradient, x.A, DI.Constant(p))
end

const UNSUPPORTED_START = "a start is an `AbstractArray`, a `StiefelManifold`, a " *
                          "`GrassmannManifold`, or a `NetworkParameters` tree of them with a " *
                          "uniform concrete `AbstractFloat` element type and backend"

"""
    check_start(prob, x₀)

Raise an `ArgumentError` for a start that the solve core does not support. Supported starts are
plain `AbstractArray`s, [`StiefelManifold`](@ref) and [`GrassmannManifold`](@ref) points, and
[`NeuralNetworkParameters.NetworkParameters`](@extref) trees whose leaves are strided `AbstractArray`s, `StiefelManifold`s or
`GrassmannManifold`s sharing one concrete `AbstractFloat` element type and one backend.
[`SymplecticStiefelManifold`](@ref), [`BiorthogonalManifold`](@ref),
[`GeometricOptimizers.VectorStorageMatrix`](@ref), [`AbstractLieAlgHorMatrix`](@ref), scalar
leaves, empty parameter trees, non-`AbstractFloat` or abstract element types, mixed element types,
mixed backends, and `AutoForwardDiff()` on device arrays or `NetworkParameters` trees are refused.
"""
function check_start(prob::OptimizationProblem, x₀::AbstractArray{T}) where {T}
    T <: AbstractFloat && isconcretetype(T) ||
        throw(ArgumentError("$UNSUPPORTED_START, not a $(typeof(x₀))"))
    _check_device(prob, x₀)
end
function check_start(prob::OptimizationProblem,
        x₀::Union{StiefelManifold{T}, GrassmannManifold{T}}) where {T}
    T <: AbstractFloat && isconcretetype(T) ||
        throw(ArgumentError("$UNSUPPORTED_START, not a $(typeof(x₀))"))
    size(x₀, 1) ≥ size(x₀, 2) || throw(ArgumentError(
        "a `$(nameof(typeof(x₀)))` start requires rows ≥ columns, got size $(size(x₀))"))
    _check_device(prob, x₀)
end
function check_start(::OptimizationProblem,
        x₀::Union{Manifold, VectorStorageMatrix, AbstractLieAlgHorMatrix})
    throw(ArgumentError("$UNSUPPORTED_START; a $(nameof(typeof(x₀))) is not supported, and is not " *
                        "treated as a plain matrix"))
end
function check_start(prob::OptimizationProblem, x₀::NetworkParameters)
    if prob.gradient isa AutoForwardDiff
        throw(ArgumentError(
            "a parameter tree has no automatic gradient with `AutoForwardDiff`, so its problem " *
            "needs the keyword `gradient` or `value_and_gradient`"))
    end
    _check_tree_start(params(x₀), nothing, nothing)
    nothing
end
function check_start(::OptimizationProblem, x₀)
    throw(ArgumentError("$UNSUPPORTED_START, not a $(nameof(typeof(x₀)))"))
end

function _check_tree_leaf(leaf, T_ref, backend_ref)
    if leaf isa Union{StiefelManifold, GrassmannManifold}
        T = eltype(leaf)
        T <: AbstractFloat && isconcretetype(T) || throw(ArgumentError(
            "$UNSUPPORTED_START, not a tree leaf $(typeof(leaf))"))
        size(leaf, 1) ≥ size(leaf, 2) || throw(ArgumentError(
            "a `$(nameof(typeof(leaf)))` tree leaf requires rows ≥ columns, got size " *
            "$(size(leaf))"))
        b = _geo_backend(leaf.A)
    elseif leaf isa Union{Manifold, VectorStorageMatrix, AbstractLieAlgHorMatrix}
        throw(ArgumentError(
            "$UNSUPPORTED_START; tree leaf $(nameof(typeof(leaf))) is not supported"))
    elseif leaf isa StridedArray
        T = eltype(leaf)
        T <: AbstractFloat && isconcretetype(T) || throw(ArgumentError(
            "$UNSUPPORTED_START, not a tree leaf $(typeof(leaf))"))
        b = _geo_backend(leaf)
    else
        throw(ArgumentError(
            "$UNSUPPORTED_START, not a tree leaf $(typeof(leaf))"))
    end
    if T_ref !== nothing && T !== T_ref
        throw(ArgumentError(
            "mixed element types in `NetworkParameters` start: $(T_ref) and $(T)"))
    end
    if backend_ref !== nothing && b != backend_ref
        throw(ArgumentError(
            "mixed backends in `NetworkParameters` start: $(backend_ref) and $(b)"))
    end
    (T, b)
end

function _check_tree_start(nt::NamedTuple, T_ref, backend_ref)
    isempty(nt) && throw(ArgumentError("a `NetworkParameters` start cannot be empty"))
    for v in values(nt)
        if v isa NamedTuple
            T_ref, backend_ref = _check_tree_start(v, T_ref, backend_ref)
        else
            T_ref, backend_ref = _check_tree_leaf(v, T_ref, backend_ref)
        end
    end
    (T_ref, backend_ref)
end

_check_device(prob, x₀) = nothing
# The backend is that of an empty array like `x₀`, because a range or an array type of the caller has no
# method of `get_backend`. For a `Manifold`, inspect `x₀.A` directly (`similar(::Manifold)` throws).
function _check_device(::OptimizationProblem{<:Any, <:AutoForwardDiff}, x₀::AbstractArray)
    KernelAbstractions.get_backend(similar(x₀, 0)) isa CPU || throw(ArgumentError(
        "`AutoForwardDiff` runs on the host, and the start is a $(nameof(typeof(x₀))): give " *
        "`OptimizationProblem` the keyword `gradient` or `value_and_gradient`"))
    nothing
end
function _check_device(::OptimizationProblem{<:Any, <:AutoForwardDiff},
        x₀::Union{StiefelManifold, GrassmannManifold})
    KernelAbstractions.get_backend(x₀.A) isa CPU || throw(ArgumentError(
        "`AutoForwardDiff` runs on the host, and the start is on " *
        "$(KernelAbstractions.get_backend(x₀.A)): give `OptimizationProblem` the keyword " *
        "`gradient` or `value_and_gradient`"))
    nothing
end
