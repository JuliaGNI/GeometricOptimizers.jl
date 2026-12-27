@doc raw"""
    trial_iterate!(cache, params, α, retraction, workspace = nothing, scaled = <a new buffer>)

Write the iterate a step of length `α` along the current direction would produce into
`solution(cache)`, and return it. This is what the merit function of the line search evaluates.
On a manifold the scaled direction is written into `scaled`, which [`linesearch_problem`](@ref)
builds once per search; a call without it allocates one.

# Implementation

There are two methods, chosen on the type of the solution.

For an `AbstractVector` the iterate is ``x_k + \alpha{}p_k``, i.e.
[`SimpleSolvers.compute_new_iterate!`](@extref).

For a [`Manifold`](@ref) — or a `NamedTuple` that contains one — that is both undefined and wrong:
adding ``\alpha{}p_k`` to a point of ``St(N, n)`` leaves the manifold, and the direction is an
[`AbstractLieAlgHorMatrix`](@ref) of a different shape than the point to begin with. The step has to
go through the `retraction`, exactly as [`solver_step!`](@ref) does once the line search has picked
its `α`, so this reproduces that: scale the direction, push the *state's* section through the
retraction into the cache's section, and read the point back out.

!!! info "Which section is which"
    `section(params.state)` is the base and has to survive unchanged across the trial steps of one
    line search; `section(cache)` is scratch. `solver_step!` uses the same pair the same way, both in
    its `NaN` loop and for the accepted step, so the line search leaves nothing behind that it does
    not overwrite itself.
"""
trial_iterate!(cache::OptimizerCache, params, α, retraction, workspace = nothing,
    scaled = _direction_buffer(solution(cache), direction(cache))) = _trial_iterate!(
    solution(cache), cache, params, α, retraction, workspace, scaled)

function _trial_iterate!(
        ::AbstractVector, cache::OptimizerCache, params, α, ::AbstractRetraction, _, _)
    compute_new_iterate!(solution(cache), params.x, α, direction(cache))
end

# The `Manifold`/parameter-set arm: the direction is scaled by `α` into `scaled` and the *state's*
# section is pushed through the retraction into the cache's section, from which the trial point is
# read back. `direction(cache)` itself has to stay intact for the next trial step.
function _trial_iterate!(
        ::Union{Manifold, NetworkParameters}, cache::OptimizerCache, params, α, retraction,
        workspace, scaled)
    # `params` is a concrete `NamedTuple` here, so this is constant-folded away rather than checked on
    # every merit evaluation. Without it a missing `state` surfaces as `has no field state`.
    hasproperty(params, :state) ||
        error("a trial step on a manifold retracts from `section(params.state)`, so the line " *
              "search parameters have to carry the `state`; `solver_step!` passes it, a bare " *
              "`(x = x,)` does not.")
    update_section!(
        section(cache), section(params.state), _mul!(scaled, α, direction(cache)),
        retraction, workspace)
    _copyto!(solution(cache), section(cache))
end

@doc raw"""
    step_αmax(c, δ)

The ceiling on the line search's ``\alpha`` that a step ceiling of `c` imposes on the direction `δ`:
``c\,2\pi/\|\delta\|`` for an orthogonal lift ([`StiefelLieAlgHorMatrix`](@ref) and
[`GrassmannLieAlgHorMatrix`](@ref)) and ``c/\rho(\delta)`` for a [`SymplecticLieAlgHorMatrix`](@ref)
and a [`BiorthogonalLieAlgHorMatrix`](@ref), with ``\rho`` the spectral radius.

`c` is in multiples of the scale the *geometry* of the lift supplies:

- Retracting an orthogonal horizontal lift is a rotation, so ``\alpha\mapsto\mathrm{retract}(\alpha\bar{B})``
  has nothing left to reach once ``\|\alpha\bar{B}\|`` passes ``2\pi`` — [`Cayley`](@ref) has converged to
  a fixed rotation by then and [`Geodesic`](@ref) is periodic. Everything past it is round-off, and on the
  SVD problem enough of it to leave the manifold; see [`DEFAULT_STEP_CEILING`](@ref).
- Retracting a [`SymplecticLieAlgHorMatrix`](@ref) acts in the non-compact group ``Sp(2N)``, where a
  Hamiltonian lift ``B`` can have real eigenvalues. [`Cayley`](@ref) has a real pole
  ``\det(\mathbb{I} - \frac{\alpha}{2}B) = 0`` at ``\alpha = 2/\mu`` for every real eigenvalue
  ``\mu > 0`` of ``B``, so at no ``\alpha < 2/\rho(B)``, and [`Geodesic`](@ref) stretches a mode of
  ``B`` by at most ``\exp(\alpha\rho(B))``. Any ``c < 2`` keeps every `Cayley` trial step short of the
  pole, and ``c = 1`` stops at half the distance to the nearest pole that ``\rho(B)`` allows, with a
  stretch of a mode by at most ``e``. The scale is ``\rho(B)`` and not ``\|\delta\|``: a change of the
  section ``\lambda\mapsto\lambda h`` takes the lift to ``h^{-1}Bh``, which has the eigenvalues of
  ``B`` but another norm, so a ceiling in ``\|\delta\|`` would make the path of the optimizer depend on
  the section. ``\rho(B) \leq \|B\|_F/\sqrt{2} \leq \|\delta\|``, so this ceiling is never lower than
  ``c/\|\delta\|``. A nonzero nilpotent lift has ``\rho(B) = 0`` and no ceiling: its retraction is
  polynomial in ``\alpha`` and has no pole.
- Retracting a [`BiorthogonalLieAlgHorMatrix`](@ref) acts in ``GL(N)``, which is not compact either,
  and the reasons above carry over: a real eigenvalue ``\mu`` of the lift puts a pole of
  ``\mathrm{Cayley}(\alpha{}B)`` at ``\alpha = 2/\mu`` for ``\mu > 0`` and of its inverse
  ``\mathrm{Cayley}(-\alpha{}B)`` at ``\alpha = 2/|\mu|`` for ``\mu < 0``, and a change of the section
  ``\lambda\mapsto\lambda\,\mathrm{diag}(\mathbb{I}, h)``, ``h\in{}GL(N - n)``, takes the lift to
  ``\mathrm{diag}(\mathbb{I}, h)^{-1}B\,\mathrm{diag}(\mathbb{I}, h)``, which keeps its eigenvalues.
  Here ``\rho(B)`` is bounded by the Frobenius norm of the dense lift, which is ``\|\delta\|``.

`δ` is one direction and not a `NamedTuple` of them: a solution built of several blocks needs one ceiling
per block and the smallest of them, which is [`_manifold_αmax`](@ref)'s job. See
[`linesearch_parameters`](@ref).

# Implementation

A direction whose norm is zero or not finite yields `Inf`, which
[`SimpleSolvers.linesearch_αmax`](@extref) reads as *"the caller has no scale of its own"* and which
leaves the method's own ceiling standing. That is a guard and not a formality: upstream raises an
`ArgumentError` on a `NaN` or non-positive `params.αmax` before it evaluates the merit — correctly,
since silently ignoring one would hand back exactly the unbounded step the caller was ruling out — so
a vanishing direction has to be special-cased here rather than there.
"""
function step_αmax(c, δ)
    n = l2norm(δ)
    T = promote_type(typeof(c), typeof(n))
    (isfinite(n) && n > zero(n)) ? T(c) * T(2π) / T(n) : T(Inf)
end

function step_αmax(c,
        δ::Union{SymplecticLieAlgHorMatrix, BiorthogonalLieAlgHorMatrix})
    n = l2norm(δ)
    T = promote_type(typeof(c), typeof(n))
    (isfinite(n) && n > zero(n)) || return T(Inf)
    ρ = _spectral_radius(δ)
    ρ > zero(ρ) ? T(c) / T(ρ) : T(Inf)
end

# `ρ(B)` from the factors `B = B̂B̄ᵗ` of `lift_factors`: `B̄ᵗB̂` is `4n × 4n` for a symplectic lift and
# `2n × 2n` for a biorthogonal one, and has the nonzero eigenvalues of `B`. On the host, as the
# matrix is small.
function _spectral_radius(B::Union{SymplecticLieAlgHorMatrix, BiorthogonalLieAlgHorMatrix})
    B̂, B̄ = lift_factors(B)
    maximum(abs, LinearAlgebra.eigvals(Array(B̄' * B̂)))
end

@doc raw"""
    _manifold_αmax(solution, direction, c)

The ceiling a step ceiling of `c` imposes on a solution made of several blocks: the smallest of the
per-block [`step_αmax`](@ref) over the blocks that live on a [`Manifold`](@ref), and `Inf` where none
does.

One `\alpha` is applied to every block, so each manifold block imposes its own [`step_αmax`](@ref)`(c, δᵢ)`
(`2πc / ‖δᵢ‖` on compact orthogonal lifts, `c / ρ(δᵢ)` on symplectic lifts) and the binding one is the
smallest of them. A block that is an ordinary array contributes nothing: a vector space has no geometric
step scale of its own, so it must neither impose a ceiling nor inflate the norm that sets one for its
neighbours. A ceiling of `step_αmax(c, direction(cache))` over the whole direction would do both: its
`l2norm` combines the blocks in quadrature.

# Implementation

`NeuralNetworkParameters.foldparameters` over the two trees in lockstep keeps a *heterogeneous*
`NamedTuple` — a `StiefelManifold` beside a `Matrix` beside a `Vector` — inferable, and its compile
time linear in the number of blocks. This function is on the per-iteration path, through
[`linesearch_parameters`](@ref).

`foldparameters` and not `foldstorage`: `_block_αmax` dispatches on the *whole* leaf, because a
`Manifold` is the only kind that imposes a ceiling. A descent into the numbers that a leaf stores
would make every manifold block an ordinary array and give back `Inf`.

`min` is associative and commutative, so the direction of the fold does not matter. A set with no
manifold in it gives `Inf` through the `_block_αmax(::Any, …)` method, and a set with no blocks
through the initial value `T(Inf)`.

The fold pairs the blocks by key and checks the widths: `δ` follows the solution block by block, but
not always as the same kind of branch, because a container solution can be paired with the plain
`NamedTuple` of its `GlobalSection` tree.

The signature takes `y::NetworkParameters` and not an unconstrained `y`. Upstream pairs the children of
a keyed branch by key, and the children of a `Tuple` branch **positionally**, so
`_manifold_αmax(values(sol), values(δ), c)` would fold crossed keys without an error. Every caller
passes a whole set of parameters.
"""
_manifold_αmax(y::NetworkParameters, δ, c::T) where {T} = foldparameters(
    (acc, yᵢ, δᵢ) -> min(acc, _block_αmax(yᵢ, δᵢ, c)), T(Inf), y, δ)

_block_αmax(::Manifold, δ, c) = step_αmax(c, δ)
_block_αmax(::Any, ::Any, c::T) where {T} = T(Inf)

@doc raw"""
    linesearch_parameters(cache, x, state, c)

The parameters [`solver_step!`](@ref) hands the line search: the iterate `x`, the `state` whose
section the trial steps retract from, and — where a manifold supplies a scale — the step ceiling
`αmax`.

# Implementation

Three methods, chosen on the type of the solution, as [`trial_iterate!`](@ref)'s two are.

For a [`Manifold`](@ref), `αmax` is [`step_αmax`](@ref)`(c, direction(cache))`. It is built again
at every solver step, because ``\|\delta\|`` changes at every solver step — also between the two
searches of one `solver_step!`, where the second runs on the direction that
[`steepest_descent!`](@ref) has replaced.

For a `NamedTuple` it is [`_manifold_αmax`](@ref) over the blocks, i.e. the same quantity derived per
block and minimised over the manifold ones. A `NamedTuple` carrying no manifold block therefore gets
`Inf`, which is what upstream reads as *"the caller has no scale of its own"*
([`SimpleSolvers.linesearch_αmax`](@extref)) and is equivalent to the omission below.

For an `AbstractVector` the field is **omitted**. Upstream reads it through a `hasproperty` guard
that constant-folds, so a caller that supplies nothing pays nothing. A Euclidean
``f(x + \alpha{}p)`` *grows* with ``\alpha``, so the sufficient-decrease test of the search rejects
an over-long step. There is no geometric scale to supply, and the method's own
`SimpleSolvers.DEFAULT_LINESEARCH_αmax` is the whole of the bound.

Every branch returns a concrete `NamedTuple`, so the merit closures stay type-stable. That is why the
manifold-free `NamedTuple` passes `Inf` rather than joining the `AbstractVector` branch: deciding the
*shape* of the parameters on the block types makes the return type a `Union` of two `NamedTuple`s,
which the merit closures then pay for on every evaluation.
"""
linesearch_parameters(cache::OptimizerCache, x, state, c) = _linesearch_parameters(
    solution(cache), cache, x, state, c)

function _linesearch_parameters(::AbstractVector, ::OptimizerCache, x, state, _)
    (x = x, state = state)
end

function _linesearch_parameters(::Manifold, cache::OptimizerCache, x, state, c)
    (x = x, state = state, αmax = step_αmax(c, direction(cache)))
end

function _linesearch_parameters(sol::NetworkParameters, cache::OptimizerCache, x, state, c)
    (x = x, state = state,
        αmax = _manifold_αmax(sol, direction(cache), c))
end

# The ceiling a `linesearch_parameters` actually carries, read back by `solver_step!` so that it can
# recognise a step of its own making; see `linesearch_rejected`. This mirrors
# SimpleSolvers' `caller_αmax`, which is what reads the field on the other side: `Inf` where the
# field is absent, and `hasproperty` on a concrete `NamedTuple` constant-folds either way.
function _caller_αmax(::Type{T}, params) where {T}
    hasproperty(params, :αmax) ? T(params.αmax) : T(Inf)
end

@doc raw"""
    trial_slope(gradient_instance, cache, retraction, α, differential, workspace,
        lift = <a new buffer>)

Return ``\varphi'(\alpha) = \langle\nabla{}f(x(\alpha)), D(\alpha)\rangle`` at the iterate currently
held in `solution(cache)`, for the derivative of the line search's merit. ``D(\alpha)`` is
[`retraction_differential`](@ref)`(retraction, direction(cache), α)`, written into `differential`
by [`retraction_differential!`](@ref) in `workspace`, and the gradient is lifted into `lift`;
[`linesearch_problem`](@ref) builds both once, in the shape of the direction, and a call without
`lift` allocates one. On a vector the pairing is with the direction itself, and neither buffer is
read.

# Implementation

On a [`Manifold`](@ref) the gradient that `gradient_instance` produces lives in the tangent space of
the embedding while `direction(cache)` is a horizontal lift, so the two are not even the same shape
and have to be brought together by [`GeometricOptimizers.gradient_rep!`](@ref) first. That is the
map `update!(::GradientCache, …)` applies to the gradient before storing it, and it is
[`global_rep`](@ref) except on a [`SymplecticStiefelManifold`](@ref) and a
[`BiorthogonalManifold`](@ref).

The pairing is then [`_dot`](@ref) and not `dot`: the `α` of the line search parameterizes a curve in
the *intrinsic* coordinates of the lift, and `dot` on a lift is the ambient Frobenius product, which
is twice that. With `dot` the slope is `2\varphi'(\alpha)`, which a curvature condition or a
quadratic fit acts on.

The direction the gradient is paired *with* is [`retraction_differential`](@ref)`(retraction, B, α)`
and not `B` itself. ``\varphi'(\alpha) = \langle\nabla{}f(x(\alpha)), B\rangle`` holds only where
``\alpha \mapsto \mathrm{retract}(\alpha{}B)`` is a one-parameter subgroup, which [`Geodesic`](@ref)
is and [`Cayley`](@ref) is not; under `Cayley` the generator of the curve's velocity turns with the
step, and the differential supplies it. The slope agrees with a central difference of the merit for
both retractions at every ``\alpha``.

At `α = 0` the differential is `B`, copied into `differential`, so a slope there costs a copy and no
solve. The search of a [`solver_step!`](@ref) does not call this function at `α = 0`: it pairs the
direction with the gradient that `cache` holds, see [`linesearch_problem`](@ref).
"""
trial_slope(
    gradient_instance::Gradient, cache::OptimizerCache, retraction, α, differential,
    workspace, lift = _direction_buffer(solution(cache), direction(cache))) = _trial_slope(
    solution(cache), gradient_instance, cache, retraction, α, differential, workspace, lift)

# These two differ in one respect worth knowing about: the `AbstractVector` method evaluates *into* an
# array of the cache, and so leaves the gradient at the last trial `α` there, while the manifold
# method lifts the gradient into `lift` and leaves the cache alone.
#
# The array it writes into is `latest_gradient(cache)` and not `gradient(cache)`, on every cache, for
# two reasons. On the three first-order caches a shared array corrupts the *state*:
# `update!(::MomentumState, ...)` runs `p ← αp + ∇f(xₖ)` from `gradient_array(cache)` *after* the
# search, so the momentum would take the gradient at the last trial step of the search. On the
# quasi-Newton caches a shared array would make `rg` a statement about the last point that the line
# search probed, not about the iterate that the solve returns. `Backtracking` reads `φ'` at `α = 0`
# only, which a step takes from the held gradient, so it is exact either way.
function _trial_slope(::AbstractVector, gradient_instance::Gradient,
        cache::OptimizerCache, ::AbstractRetraction, α, _, _, _)
    gradient_instance(latest_gradient(cache), solution(cache))
    _dot(latest_gradient(cache), direction(cache))
end

function _trial_slope(::Union{Manifold, NetworkParameters}, gradient_instance::Gradient,
        cache::OptimizerCache, retraction::AbstractRetraction, α, differential, workspace,
        lift)
    _dot(gradient_rep!(lift, section(cache), gradient_instance(solution(cache))),
        retraction_differential!(differential, workspace, retraction, direction(cache), α))
end

# A buffer in the shape of the direction, for the three that a trial step and a trial slope write
# into on a manifold: the scaled direction, the lifted gradient and the retraction's differential.
# The direction itself has to survive the next trial step, so it is not scaled in place. On a vector
# the trial step and the trial slope read no buffer, and this is `nothing`.
_direction_buffer(::AbstractVector, direction) = nothing
_direction_buffer(::Union{Manifold, NetworkParameters}, direction) = _similar(direction)

@doc raw"""
    MeritRecord{T}()

The values of the objective that a step knows along its present direction: `values[i]` is
``\varphi(\alpha)`` at ``\alpha`` = `steps[i]`.

[`solver_step!`](@ref) opens the record at the start of a step and closes it at the end. A closed
record gives no value and takes none, so a line search that runs outside a step evaluates every
point. The key is the step length, so the record holds for one direction from one iterate:
`keep_start!` drops every value but ``\varphi(0)`` when the direction changes.

A value of another type than `T` is not recorded.
"""
mutable struct MeritRecord{T}
    is_open::Bool
    const steps::Vector{T}
    const values::Vector{T}
end

MeritRecord{T}() where {T} = MeritRecord{T}(false, T[], T[])

# A `linesearch_problem` built by hand has no record, which is `nothing`.
_is_open(::Nothing) = false
_is_open(record::MeritRecord) = record.is_open

# Open the record for a new step, where `φ₀` is the objective at the iterate, or `nothing` where it is
# not known.
function open_record!(record::MeritRecord{T}, φ₀) where {T}
    empty!(record.steps)
    empty!(record.values)
    record.is_open = true
    record_value!(record, zero(T), φ₀)
end

close_record!(record::MeritRecord) = (record.is_open = false; nothing)

# The recorded `φ(α)`, or `nothing`.
recorded_value(::Nothing, α) = nothing
function recorded_value(record::MeritRecord, α)
    _is_open(record) || return nothing
    i = findfirst(==(α), record.steps)
    i === nothing ? nothing : record.values[i]
end

record_value!(record, α, φ) = nothing
function record_value!(record::MeritRecord{T}, α::T, φ::T) where {T}
    _is_open(record) || return nothing
    push!(record.steps, α)
    push!(record.values, φ)
    nothing
end

# After a change of the direction, `φ(0)` is the one value that still holds.
function keep_start!(record::MeritRecord{T}) where {T}
    open_record!(record, recorded_value(record, zero(T)))
end

@doc raw"""
    linesearch_problem(problem, gradient, cache, retraction, observer = NoStepObserver(),
        workspace = nothing, record = nothing, method = nothing)

Create a [`SimpleSolvers.LinesearchProblem`](@extref) for the linesearch algorithm.

The variable on which this problem depends is ``\alpha``. The trial iterate is built by
[`trial_iterate!`](@ref), which is what makes this work for manifold parameters and not only for
`AbstractVector`s.

Without a `record`, each call of ``\varphi`` evaluates the objective and each call of ``\varphi'``
the gradient. The [`Optimizer`](@ref) passes its [`GeometricOptimizers.MeritRecord`](@ref) and its
`method`. During a [`solver_step!`](@ref), ``\varphi`` then evaluates the objective once per step
length along one direction, and ``\varphi'(0)`` is the pairing of the direction with the gradient
that `cache` holds, without an evaluation.

# Example

```jldoctest; setup = :(using GeometricOptimizers; using GeometricOptimizers: NewtonOptimizerCache, linesearch_problem, update!, Cayley)
julia> x = [1, 0., 0.]
3-element Vector{Float64}:
 1.0
 0.0
 0.0

julia> f = x -> sum(x .^ 3 / 6 + x .^ 2 / 2);

julia> obj = OptimizerProblem(f, x);

julia> grad = GradientAutodiff{Float64}(obj.F, length(x));

julia> hess = HessianAutodiff{Float64}(obj.F, length(x));

julia> cache = NewtonOptimizerCache(x);

julia> state = NewtonState(x); update!(state, grad, x);

julia> params = (x = state.x, state = state);

julia> update!(cache, state, grad, hess, x);

julia> ls_obj = linesearch_problem(obj, grad, cache, Cayley());

julia> ls_obj.F(0., params)
0.6666666666666666

julia> ls_obj.D(0., params)
-1.125

```

!!! info
    Note that in the example above calling [`update!`](@ref) on the [`NewtonOptimizerCache`](@ref) requires a [`SimpleSolvers.Hessian`](@extref).
"""
function linesearch_problem(problem::OptimizerProblem{T}, gradient_instance::Gradient,
        cache::OptimizerCache{T}, retraction::AbstractRetraction,
        observer = NoStepObserver(), workspace = nothing, record = nothing,
        method = nothing) where {T}
    # built once per problem, and `nothing` for a vector-space problem
    scaled = _direction_buffer(solution(cache), direction(cache))
    lift = _direction_buffer(solution(cache), direction(cache))
    differential = _direction_buffer(solution(cache), direction(cache))

    function f(α, params)
        known = recorded_value(record, α)
        known === nothing || return known
        observe_optimizer_phase(observer, :retraction_application) do
            trial_iterate!(cache, params, α, retraction, workspace, scaled)
        end
        φ = observe_optimizer_phase(observer, :objective) do
            value(problem, solution(cache))
        end
        record_value!(record, α, φ)
        φ
    end

    function d(α, params)
        _is_open(record) && iszero(α) &&
            return _held_slope(cache, section(params.state), lift, method)
        observe_optimizer_phase(observer, :retraction_application) do
            trial_iterate!(cache, params, α, retraction, workspace, scaled)
        end
        observe_optimizer_phase(observer, :retraction_application) do
            trial_slope(
                gradient_instance, cache, retraction, α, differential, workspace, lift)
        end
    end

    LinesearchProblem{T}(f, d)
end
