# The options of a solve, its return codes and its status.

"""
    ReturnCode

Why a solve ended, the enumeration of GeometricSolvers. A solve of an [`OptimizationProblem`](@ref)
ends with [`GeometricOptimizers.SUCCESS`](@ref), [`GeometricOptimizers.STALLED`](@ref),
[`GeometricOptimizers.MAXITERS`](@ref), [`GeometricOptimizers.NONFINITE`](@ref) or
[`GeometricOptimizers.LINESEARCH_FAILED`](@ref).
"""
const ReturnCode = GeometricSolvers.ReturnCode

"""
    SUCCESS

The [`GeometricOptimizers.ReturnCode`](@ref) of a solve whose gradient test holds at the iterate it
returns: `‖∇f(x)‖ ≤ max(g_abstol, g_reltol · ‖∇f(x₀)‖)`. No other test gives it. A method with its own
[`GeometricOptimizers.stationarity`](@ref), such as [`ProximalGradient`](@ref), puts that measure in
place of `‖∇f‖`.
"""
const SUCCESS = GeometricSolvers.SUCCESS

"""
    STALLED

The [`GeometricOptimizers.ReturnCode`](@ref) of a solve that makes no more progress while its gradient
test fails: `max_stalls` consecutive iterations changed `f` within its rounding error and did not lower
the smallest measure of stationarity, by default the gradient norm, or the line search found no decrease
above that error, or a [`RiemannianTrustRegion`](@ref) refused all trials of a step. A non-monotone
`Backtracking` measures the decrease from its reference value, which can be above `f`. `gnorm` of the
status says how far the gradient test is from holding.
"""
const STALLED = GeometricSolvers.STALLED

"""
    MAXITERS

The [`GeometricOptimizers.ReturnCode`](@ref) of a solve that reached `max_iterations` before a test
held, and of a [`GeometricOptimizers.step!!`](@ref) after which no test holds.
"""
const MAXITERS = GeometricSolvers.MAXITERS

"""
    NONFINITE

The [`GeometricOptimizers.ReturnCode`](@ref) of a solve whose value, gradient or gradient norm is not
finite at the start, or whose next step has no finite iterate, value, gradient and gradient norm. With
[`Newton`](@ref) it is also the code where the Hessian of a step is not finite, and with
[`RiemannianTrustRegion`](@ref) where a Hessian-vector product of a step is not finite (a solve whose start
meets the gradient test takes no step and ends with `SUCCESS`), or where the 50 trials of a step are refused
and the last value is not finite. The iterate is the last finite one.

On a [`SymplecticStiefelManifold`](@ref) and a [`BiorthogonalManifold`](@ref), a step to a point whose
[`GeometricOptimizers.drift`](@ref) is 1 or more gives this code too, and is not taken. On a
[`SymplecticStiefelManifold`](@ref) so does a gradient or a step whose norm in the metric is `NaN` at an
ill-conditioned point.
"""
const NONFINITE = GeometricSolvers.NONFINITE

"""
    LINESEARCH_FAILED

The [`GeometricOptimizers.ReturnCode`](@ref) of a solve whose line search found no step that keeps or
lowers `f`, such as one along a direction that does not descend, and of a [`ProximalGradient`](@ref)
solve in which no step size gives an accepted step. For a non-monotone `Backtracking` the step is at or
below its reference value, in place of `f`. A [`Newton`](@ref) with a
[`GeometricOptimizers.GradientRegularization`](@ref) has no line search: the code says that its shifted
Hessian is not positive definite, or that its unit step raises `f` by more than the rounding error.
"""
const LINESEARCH_FAILED = GeometricSolvers.LINESEARCH_FAILED

"""
    OptimizationOptions(T = Float64; g_abstol = 0, g_reltol = √eps(T), max_iterations = 1000,
        max_stalls = 10, reorthonormalize_every = 0)

The stop tests and periodic manifold maintenance of a solve in the element type `T` of its iterate.

- `g_abstol`, `g_reltol`: the solve ends with `SUCCESS` where
  `‖∇f(x)‖ ≤ max(g_abstol, g_reltol · ‖∇f(x₀)‖)`. From a start near a minimiser `‖∇f(x₀)‖` is small
  and the relative test is strict; set `g_abstol` there. The keyword `gradient_norm` of
  [`init`](@ref CommonSolve.init) replaces the norm. [`ProximalGradient`](@ref) compares its own
  measure of stationarity in place of `‖∇f‖`.
- `max_iterations`: the cap on the iterations, `MAXITERS`.
- `max_stalls`: the solve ends with `STALLED` after this many consecutive iterations that change `f` by
  at most `4 eps(T) |f|` and do not lower the smallest measure of stationarity of the solve, by default
  the gradient norm.
- `reorthonormalize_every`: when `0` (default), manifold iterates are never silently projected back
  onto their manifold; when `m > 0`, every `m`-th accepted step projects manifold leaves with
  [`GeometricOptimizers._cholesky_qr2`](@ref) (and re-orthogonalises the [`GlobalSection`](@ref)
  complement in [`GeometricOptimizers.Lift`](@ref)) and re-evaluates `(f, g, gnorm)` at the
  projected point. `m > 0` raises an `ArgumentError` in a solve on a
  [`SymplecticStiefelManifold`](@ref) or a [`BiorthogonalManifold`](@ref), which have no projection.

A negative or `NaN` tolerance, a negative `max_iterations`, a `max_stalls` below 1, and a negative
or `Bool` `reorthonormalize_every` raise an `ArgumentError`.
"""
struct OptimizationOptions{T <: AbstractFloat}
    g_abstol::T
    g_reltol::T
    max_iterations::Int
    max_stalls::Int
    reorthonormalize_every::Int
    function OptimizationOptions(::Type{T} = Float64; g_abstol::Real = zero(T),
            g_reltol::Real = sqrt(eps(T)), max_iterations::Integer = 1000,
            max_stalls::Integer = 10, reorthonormalize_every::Integer = 0) where {
            T <: AbstractFloat}
        isconcretetype(T) || throw(ArgumentError(
            "the element type of `OptimizationOptions` is a concrete `AbstractFloat`, not $T"))
        g_abstol ≥ 0 || throw(ArgumentError("`g_abstol` is not negative, got $g_abstol"))
        g_reltol ≥ 0 || throw(ArgumentError("`g_reltol` is not negative, got $g_reltol"))
        max_iterations ≥ 0 ||
            throw(ArgumentError("`max_iterations` is not negative, got $max_iterations"))
        max_stalls ≥ 1 ||
            throw(ArgumentError("`max_stalls` is at least 1, got $max_stalls"))
        !(reorthonormalize_every isa Bool) && reorthonormalize_every ≥ 0 ||
            throw(ArgumentError(
                "`reorthonormalize_every` is a non-negative integer (not `Bool`), got " *
                "$(repr(reorthonormalize_every))"))
        new{T}(g_abstol, g_reltol, max_iterations, max_stalls, Int(reorthonormalize_every))
    end
end

# The options of a solve in `T`: those that the caller built, or those of the keywords.
function _solve_options(::Type{T}, ::Nothing; kwargs...) where {T}
    OptimizationOptions(T; kwargs...)
end
function _solve_options(::Type{T}, options::OptimizationOptions{T}; kwargs...) where {T}
    isempty(kwargs) || throw(ArgumentError(
        "give either `options` or the keywords $(join(keys(kwargs), ", ")), not both"))
    options
end
function _solve_options(::Type{T}, options; kwargs...) where {T}
    throw(ArgumentError(
        "`options` is an `OptimizationOptions` in the element type $T of the start, " *
        "`OptimizationOptions($T; …)`, not a $(typeof(options))"))
end

"""
    OptimizationStatus

How a solve ended, or where a [`GeometricOptimizers.step!!`](@ref) left it.

- `code`: the [`GeometricOptimizers.ReturnCode`](@ref).
- `iterations`: the steps taken. A step that finds no new iterate is not counted.
- `f_calls`, `g_calls`: the requests for a value of `f` and for a gradient. A call of the combined
  `value_and_gradient` counts once in each, and an automatic gradient counts once in `g_calls`.
- `hvp_calls`: the products of the Hessian with a vector, which [`RiemannianTrustRegion`](@ref) takes. A
  product by a difference of gradients also counts its evaluation in `g_calls`.
- `linesearch_failures`: the line searches that ended with another code than `SUCCESS`. The solve goes
  on where the step of such a search keeps or lowers `f`, or is at or below the reference value of a
  non-monotone `Backtracking`. [`ProximalGradient`](@ref) counts here
  the steps in which no step size lowers `f` enough. A refused unit step of a
  [`GeometricOptimizers.GradientRegularization`](@ref) counts too, and ends the solve.
- `preconditioner_failures`: the steps of [`LBFGS`](@ref) at which the preconditioner was not positive
  definite or gave a scale or product that is not positive and finite. Such a step goes along the negative
  gradient.
- `f`: the value at the iterate, with the nonsmooth term for [`ProximalGradient`](@ref).
- `gnorm`: the measure of stationarity that the gradient test reads, by default the norm of the
  gradient at the iterate, the caller's `gradient_norm` of it, or ``\\|V\\|_F/t`` for
  [`ProximalGradient`](@ref).
- `stepnorm`: the length of the last step, 0 before the first one.
- `drift`: the distance of the iterate from its manifold constraint (`0` on vector spaces,
  ``\\|Y^T Y - I\\|_F`` on [`StiefelManifold`](@ref) and [`GrassmannManifold`](@ref),
  ``\\|U^T \\mathbb{J} U - \\mathbb{J}\\|_F`` on [`SymplecticStiefelManifold`](@ref),
  ``\\|\\Psi^T \\Phi - I\\|_F`` on [`BiorthogonalManifold`](@ref), and the maximum across leaves on a
  [`NeuralNetworkParameters.NetworkParameters`](@extref) tree).
"""
struct OptimizationStatus{T <: AbstractFloat}
    code::ReturnCode
    iterations::Int
    f_calls::Int
    g_calls::Int
    hvp_calls::Int
    linesearch_failures::Int
    preconditioner_failures::Int
    f::T
    gnorm::T
    stepnorm::T
    drift::T
end
