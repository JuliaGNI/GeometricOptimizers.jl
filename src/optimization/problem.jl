# The problem of the solve core: the objective, its gradient, and how the core evaluates them.

"""
    OptimizationProblem(f; gradient = nothing, value_and_gradient = nothing)

The minimisation of `f(x, p)` over `x`, with the parameters `p` given to the solve. The problem holds
functions and an automatic-differentiation backend, and no array, parameter or counter.

- `f(x, p)` returns the value, which is converted to the element type of `x`.
- `gradient(g, x, p)` writes the gradient at `x` into `g`. Its return value is not read. `gradient`
  can also be a backend of `ADTypes`, which differentiates `f` through `DifferentiationInterface`.
- `value_and_gradient(g, x, p)` writes the gradient into `g` and returns the value, for an objective
  whose value and gradient share their work, such as one with a reverse-mode gradient.

With neither keyword the gradient comes from `AutoForwardDiff()`. A start on a device has no such
gradient and needs one of the two keywords.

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

# The value at `x`, in the element type of `x`.
objective(prob::OptimizationProblem, x, p) = convert(eltype(x), prob.f(x, p))

# Write the gradient at `x` into `g`. `ad` is the preparation of `prepare_gradient`.
gradient!!(g, prob::OptimizationProblem, x, p, ::Nothing) = (prob.gradient(g, x, p); g)
function gradient!!(g, prob::OptimizationProblem, x, p, ad)
    DI.gradient!(prob.f, g, ad, prob.gradient, x, DI.Constant(p))
end

"""
    value_and_gradient!!(g, prob, x, p)

Write the gradient of `prob` at `x` into `g` with one call of its `value_and_gradient`, and return the
value in the element type of `x`.
"""
function value_and_gradient!!(g, prob::OptimizationProblem, x, p)
    convert(eltype(x), prob.value_and_gradient(g, x, p))
end

# The preparation of an automatic gradient, for iterates like `x` and parameters of the type of `p`.
# That of `AutoForwardDiff` does not call `f`; another backend can call it here.
prepare_gradient(prob::OptimizationProblem, x, p) = nothing
function prepare_gradient(prob::OptimizationProblem{<:Any, <:AbstractADType}, x, p)
    DI.prepare_gradient(prob.f, prob.gradient, x, DI.Constant(p))
end

const UNSUPPORTED_START = "a start is an `AbstractArray` whose element type is a concrete " *
                          "`AbstractFloat`, such as a `Vector{Float64}` or a `Matrix{Float32}`"

"""
    check_start(prob, x₀)

Raise an `ArgumentError` for a start that the solve core does not support. A supported start is an array
with a concrete floating-point element type whose `similar` can be written at every index. This check does
not see the last condition, which a `Symmetric` matrix fails. A [`Manifold`](@ref) point and the
structured matrices of this package are refused although they are arrays, and so is a device array for a
problem whose gradient is `AutoForwardDiff`.
"""
function check_start(prob::OptimizationProblem, x₀::AbstractArray{T}) where {T}
    T <: AbstractFloat && isconcretetype(T) ||
        throw(ArgumentError("$UNSUPPORTED_START, not a $(typeof(x₀))"))
    _check_device(prob, x₀)
end
function check_start(::OptimizationProblem,
        x₀::Union{Manifold, VectorStorageMatrix, AbstractLieAlgHorMatrix})
    throw(ArgumentError("$UNSUPPORTED_START; a $(nameof(typeof(x₀))) is not supported, and is not " *
                        "treated as a plain matrix"))
end
function check_start(::OptimizationProblem, x₀)
    throw(ArgumentError("$UNSUPPORTED_START, not a $(nameof(typeof(x₀)))"))
end
function check_start(::OptimizationProblem{<:Any, <:AutoForwardDiff}, x₀::NetworkParameters)
    throw(ArgumentError("a parameter tree has no automatic gradient, so its problem needs the " *
                        "keyword `gradient`; $UNSUPPORTED_START, not a $(nameof(typeof(x₀)))"))
end

_check_device(prob, x₀) = nothing
# The backend is that of an empty array like `x₀`, because a range or an array type of the caller has no
# method of `get_backend`.
function _check_device(::OptimizationProblem{<:Any, <:AutoForwardDiff}, x₀)
    KernelAbstractions.get_backend(similar(x₀, 0)) isa CPU || throw(ArgumentError(
        "`AutoForwardDiff` runs on the host, and the start is a $(nameof(typeof(x₀))): give " *
        "`OptimizationProblem` the keyword `gradient` or `value_and_gradient`"))
    nothing
end
