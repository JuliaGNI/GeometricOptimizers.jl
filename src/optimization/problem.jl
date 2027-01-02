# The problem of the solve core: the objective, its gradient, its Hessian and the product with it, and how the
# core evaluates them.

"""
    OptimizationProblem(f; gradient = nothing, value_and_gradient = nothing, hessian = nothing,
        hvp = nothing)

The minimisation of `f(x, p)` over `x`, with the parameters `p` given to the solve. The problem holds
functions and an automatic-differentiation backend, and no array, parameter or counter.

- `f(x, p)` returns the value, which is converted to the element type of `x`.
- `gradient(g, x, p)` writes the Euclidean gradient at `x` into `g`. Its return value is not read.
  On a manifold, `g` is a plain matrix of the shape of `x.A`; on a
  [`NeuralNetworkParameters.NetworkParameters`](@extref) tree, `g` is a `NetworkParameters` of plain
  arrays with the same keys. `gradient` can also be a backend of `ADTypes`, which differentiates `f` through
  `DifferentiationInterface`.
- `value_and_gradient(g, x, p)` writes the Euclidean gradient into `g` and returns the value, for an
  objective whose value and gradient share their work, such as one with a reverse-mode gradient.
- `hessian(H, x, p)` writes the Hessian at `x` into `H`, a `Matrix` of the element type of `x`, for
  [`Newton`](@ref). Its return value is not read. Only the upper triangle of `H` with the diagonal is
  read, so `hessian` writes each entry there, also a zero: `H` holds other values before the call.
  Without `hessian`, `Newton` takes the Hessian of `AutoForwardDiff()`. A backend of `ADTypes` raises an
  `ArgumentError`. A method that needs no Hessian ignores `hessian`.
- `hvp(Hv, x, v, p)` writes the derivative of the Euclidean gradient at `x` along `v` into `Hv`, for
  [`RiemannianTrustRegion`](@ref). On an array this is the product of the Hessian with `v`. `Hv` and `v`
  have the form of the gradient `g`: arrays like `x`, plain matrices on a [`StiefelManifold`](@ref) or
  [`GrassmannManifold`](@ref), where `v` is a tangent matrix, and trees of plain arrays on a
  [`NeuralNetworkParameters.NetworkParameters`](@extref) tree. The method adds the curvature term of a
  manifold, so `hvp` does not. `Hv` holds other values before the call, and the return value is not read.
  Without `hvp`, the method takes differences of the gradient. A backend of `ADTypes` raises an
  `ArgumentError`. Every other method ignores `hvp`. [`GeometricOptimizers.check_hvp`](@ref) tests such a
  product.

With neither `gradient` nor `value_and_gradient` the gradient comes from `AutoForwardDiff()`, which
supports starts on the host: arrays, and points of a [`StiefelManifold`](@ref), a
[`GrassmannManifold`](@ref), a [`SymplecticStiefelManifold`](@ref) or a [`BiorthogonalManifold`](@ref). A
start on a device needs a device-compatible gradient, and a
[`NeuralNetworkParameters.NetworkParameters`](@extref) tree has no automatic gradient and needs
`gradient` or `value_and_gradient` as a function.

`f`, `gradient`, `value_and_gradient`, `hessian` and `hvp` are functions of their arguments. A solve keeps
the value and the gradient at its iterate and does not evaluate them again there, so a caller that changes
what the functions read passes `p` to [`GeometricOptimizers.step!!`](@ref).

# Which function a solve calls

A line search asks for a value, for a slope, or for both at a trial. A slope needs the value too, because
it counts only where the value is finite. A value alone comes from `f`, and a gradient alone from
`gradient` where the problem has one. `value_and_gradient` serves every request for both, and also a
request for a gradient alone where it is the only gradient. In that last case the value comes with the
gradient: a search that asks for values only, such as `Backtracking` of GeometricSolvers, then receives
the value at the accepted step twice, once from `f` and once from `value_and_gradient`. With `gradient`
beside `value_and_gradient` it receives that value once.

Each step of `Newton` calls `hessian` once, at its iterate and with the parameters of the step. With
`hessian` and a gradient from functions alone, no dual number reaches `f`.

A trial of `RiemannianTrustRegion` calls `value_and_gradient` where the problem has one, and `f` otherwise.
A difference of gradients calls `gradient` where the problem has one.

# Examples

```jldoctest
julia> prob = OptimizationProblem((x, p) -> sum(abs2, x .- p));

julia> x, status = solve(prob, [3.0, 4.0], GradientMethod(), 1.0);

julia> x ≈ [1, 1]
true

julia> status.code
SUCCESS::ReturnCode = 0x00
```

With a Hessian for `Newton`:

```jldoctest
julia> f(x, p) = (x[1] - x[2])^2 + cosh(x[2] - p);

julia> gradient!(g, x, p) = (g[1] = 2 * (x[1] - x[2]); g[2] = -g[1] + sinh(x[2] - p));

julia> hessian!(H, x, p) = (H[1, 1] = 2; H[1, 2] = -2; H[2, 2] = 2 + cosh(x[2] - p));

julia> prob = OptimizationProblem(f; gradient = gradient!, hessian = hessian!);

julia> x, status = solve(prob, [3.0, 2.0], Newton(), 1.0);

julia> isapprox(x, [1, 1]; atol = 1e-6)
true

julia> status.code
SUCCESS::ReturnCode = 0x00
```
"""
struct OptimizationProblem{F, G, VG, H, HV}
    f::F
    gradient::G
    value_and_gradient::VG
    hessian::H
    hvp::HV
    # the only constructor, so that every problem has a source of its gradient
    function OptimizationProblem(f; gradient = nothing, value_and_gradient = nothing,
            hessian = nothing, hvp = nothing)
        hessian isa AbstractADType && throw(ArgumentError(
            "`hessian` is a function `hessian(H, x, p)` or `nothing`, which takes the Hessian of " *
            "`AutoForwardDiff()`, not the backend $(typeof(hessian))"))
        hvp isa AbstractADType && throw(ArgumentError(
            "`hvp` is a callable `hvp(Hv, x, v, p)` or `nothing`, which takes differences of the " *
            "gradient, not the backend $(typeof(hvp))"))
        source = _gradient_source(gradient, value_and_gradient)
        new{typeof(f), typeof(source), typeof(value_and_gradient), typeof(hessian),
            typeof(hvp)}(f, source, value_and_gradient, hessian, hvp)
    end
end

_gradient_source(gradient, value_and_gradient) = gradient
_gradient_source(::Nothing, ::Nothing) = AutoForwardDiff()

# The manifolds of the solve core.
const SupportedManifold{T} = Union{
    StiefelManifold{T}, GrassmannManifold{T}, SectionManifold{T}}

# The objective of a start on a manifold as a function of the stored matrix `Y.A`, with respect to which
# a backend of `ADTypes` differentiates it. `MT` is the manifold type without its parameters.
struct _ManifoldObjective{MT, F}
    f::F
    _ManifoldObjective{MT}(f::F) where {MT, F} = new{MT, F}(f)
end
(mf::_ManifoldObjective{MT})(A, p) where {MT} = mf.f(MT(A), p)

_manifold_objective(f, ::StiefelManifold) = _ManifoldObjective{StiefelManifold}(f)
_manifold_objective(f, ::GrassmannManifold) = _ManifoldObjective{GrassmannManifold}(f)
function _manifold_objective(f, ::SymplecticStiefelManifold)
    _ManifoldObjective{SymplecticStiefelManifold}(f)
end
_manifold_objective(f, ::BiorthogonalManifold) = _ManifoldObjective{BiorthogonalManifold}(f)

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
function _ad_gradient!!(g, prob::OptimizationProblem{F, G, VG}, x::SupportedManifold, p,
        ad) where {F, G <: AbstractADType, VG}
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

# Write the Hessian at `x` into `H`, of which a function of the caller can leave the lower triangle
# unwritten.
hessian!!(H, prob::OptimizationProblem, x, p) = (prob.hessian(H, x, p); H)
function hessian!!(H, prob::OptimizationProblem{<:Any, <:Any, <:Any, Nothing}, x, p)
    DI.hessian!(prob.f, H, AutoForwardDiff(), x, DI.Constant(p))
end

# The preparation of an automatic gradient, for iterates like `x` and parameters of the type of `p`.
# That of `AutoForwardDiff` does not call `f`; another backend can call it here.
prepare_gradient(prob::OptimizationProblem, x, p) = nothing
function prepare_gradient(prob::OptimizationProblem{<:Any, <:AbstractADType}, x, p)
    DI.prepare_gradient(prob.f, prob.gradient, x, DI.Constant(p))
end
function prepare_gradient(
        prob::OptimizationProblem{<:Any, <:AbstractADType}, x::SupportedManifold, p)
    DI.prepare_gradient(_manifold_objective(prob.f, x), prob.gradient, x.A, DI.Constant(p))
end

const UNSUPPORTED_START = "a start is an `AbstractArray`, a `StiefelManifold`, a " *
                          "`GrassmannManifold`, a `SymplecticStiefelManifold`, a " *
                          "`BiorthogonalManifold`, or a `NetworkParameters` tree of them with a " *
                          "uniform concrete `AbstractFloat` element type and backend"

# A point of the orthonormal manifolds has at least as many rows as columns. The stored matrix of a
# biorthogonal pair need not, and the constructor of a symplectic point checks it.
_has_valid_shape(x::Union{StiefelManifold, GrassmannManifold}) = size(x, 1) ≥ size(x, 2)
_has_valid_shape(::SectionManifold) = true

"""
    check_start(prob, x₀)

Raise an `ArgumentError` for a start that the solve core does not support. Supported starts are
plain `AbstractArray`s, points of a [`StiefelManifold`](@ref), a [`GrassmannManifold`](@ref), a
[`SymplecticStiefelManifold`](@ref) or a [`BiorthogonalManifold`](@ref), and
[`NeuralNetworkParameters.NetworkParameters`](@extref) trees whose leaves are strided `AbstractArray`s or such points
sharing one concrete `AbstractFloat` element type and one backend.
[`GeometricOptimizers.VectorStorageMatrix`](@ref), [`AbstractLieAlgHorMatrix`](@ref), scalar
leaves, empty parameter trees, non-`AbstractFloat` or abstract element types, mixed element types,
mixed backends, `AutoForwardDiff()` on device arrays, and `AbstractADType` backends on
`NetworkParameters` trees are refused.
"""
function check_start(prob::OptimizationProblem, x₀::AbstractArray{T}) where {T}
    T <: AbstractFloat && isconcretetype(T) ||
        throw(ArgumentError("$UNSUPPORTED_START, not a $(typeof(x₀))"))
    _check_device(prob, x₀)
end
function check_start(prob::OptimizationProblem, x₀::SupportedManifold{T}) where {T}
    T <: AbstractFloat && isconcretetype(T) ||
        throw(ArgumentError("$UNSUPPORTED_START, not a $(typeof(x₀))"))
    _has_valid_shape(x₀) || throw(ArgumentError(
        "a `$(nameof(typeof(x₀)))` start requires rows ≥ columns, got size $(size(x₀))"))
    _check_device(prob, x₀)
end
function check_start(::OptimizationProblem,
        x₀::Union{Manifold, VectorStorageMatrix, AbstractLieAlgHorMatrix})
    throw(ArgumentError("$UNSUPPORTED_START; a $(nameof(typeof(x₀))) is not supported, and is not " *
                        "treated as a plain matrix"))
end
function check_start(prob::OptimizationProblem, x₀::NetworkParameters)
    if prob.gradient isa AbstractADType
        throw(ArgumentError(
            "a parameter tree has no automatic gradient with `$(typeof(prob.gradient))`, so its " *
            "problem needs the keyword `gradient` or `value_and_gradient`"))
    end
    _check_tree_start(params(x₀), nothing)
    nothing
end
function check_start(::OptimizationProblem, x₀)
    throw(ArgumentError("$UNSUPPORTED_START, not a $(nameof(typeof(x₀)))"))
end

function _check_tree_leaf(leaf, backend_ref)
    if leaf isa SupportedManifold
        T = eltype(leaf)
        T <: AbstractFloat && isconcretetype(T) || throw(ArgumentError(
            "$UNSUPPORTED_START, not a tree leaf $(typeof(leaf))"))
        _has_valid_shape(leaf) || throw(ArgumentError(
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
    if backend_ref !== nothing && b != backend_ref
        throw(ArgumentError(
            "mixed backends in `NetworkParameters` start: $(backend_ref) and $(b)"))
    end
    b
end

function _check_tree_start(nt::NamedTuple, backend_ref)
    isempty(nt) && throw(ArgumentError("a `NetworkParameters` start cannot be empty"))
    for v in values(nt)
        if v isa NamedTuple
            backend_ref = _check_tree_start(v, backend_ref)
        else
            backend_ref = _check_tree_leaf(v, backend_ref)
        end
    end
    backend_ref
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
function _check_device(::OptimizationProblem{<:Any, <:AutoForwardDiff}, x₀::SupportedManifold)
    KernelAbstractions.get_backend(x₀.A) isa CPU || throw(ArgumentError(
        "`AutoForwardDiff` runs on the host, and the start is on " *
        "$(KernelAbstractions.get_backend(x₀.A)): give `OptimizationProblem` the keyword " *
        "`gradient` or `value_and_gradient`"))
    nothing
end
