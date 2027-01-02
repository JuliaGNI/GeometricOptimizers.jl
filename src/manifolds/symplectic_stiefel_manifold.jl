@doc raw"""
    SymplecticStiefelManifold(A)

The symplectic Stiefel manifold, the set of ``2N\times2n`` matrices whose columns span a symplectic
subspace:

```math
Sp(2n, 2N) = \{U \in \mathbb{R}^{2N\times2n} : U^T\mathbb{J}_{2N}U = \mathbb{J}_{2n}\},
```

with ``\mathbb{J}`` the canonical Poisson tensor. Compare [`StiefelManifold`](@ref), whose
constraint is ``Y^TY = \mathbb{I}``: the two agree in form and differ in which bilinear form the
columns preserve.

The default metric and its Riemannian gradient are (3.16) and (3.17) of [bendokat2021real](@cite). The
canonical-like metric of [gao2021riemannian](@cite), [`CanonicalLikeMetric`](@ref), is a different
metric: it agrees with this one at the base point for ``\rho = 2``, and for no ``\rho`` at a general
point.
`scripts/symplectic_metric_attribution.jl` checks both statements. `rand` builds a point through
the symplectic SR decomposition [`sr!`](@ref), which is the construction
[gao2024optimization](@cite) uses for its retraction.

The horizontal space depends on the metric here, in contrast to the Stiefel case. For the Stiefel
manifold, [edelman1998geometry](@cite) gives one horizontal space in its (2.21), with the blocks
``A`` and ``-B^T``, and the canonical metric is half the restriction of the metric of the orthogonal
group to it, (2.22) and (2.39). [bendokat2021real](@cite) gives two. The space below (3.4) is the
complement of the vertical space with respect to the pseudo-Riemannian metric ``h`` of its (2.1),
which is bi-invariant and not positive definite. The space in (3.13) is the complement with respect
to the right-invariant Riemannian metric ``g`` of its (2.2), under a condition that depends on
``U``, and this is the horizontal space of the metric (3.16) that this type implements.

The optimizers step this type through the first of the two, the one subspace of the Lie algebra
that is horizontal at every point: [`SymplecticLieAlgHorMatrix`](@ref) implements it, and
[`global_rep`](@ref) maps a tangent vector into it. [`GradientMethod`](@ref) and
[`MomentumMethod`](@ref) follow the Riemannian gradient of the metric (3.16) by default;
the line search, [`Adam`](@ref), [`BFGS`](@ref) and [`DFP`](@ref) pair the derivative of
the loss with respect to the stored entries of a lift, and the quasi-Newton methods start from the
Riemannian gradient. [`GeometricOptimizers.gradient_rep!`](@ref)
gives each of them. Every first-order
and quasi-Newton method of [`Optimizer`](@ref) and [`TrainingOptimizer`](@ref) takes a point, and a
parameter set with such a leaf, except [`AdamWithEuclideanDecay`](@ref), whose weight decay is not
defined here, and the methods that take a [`StiefelManifold`](@ref) by their signature.

!!! warning "The accuracy degrades with the size, and `Float32` is out of reach"
    A point is only as good as the decomposition it came from, and that decomposition has no
    re-orthogonalization step. The residual `check` reports has a median of `1.3e-14` at `6x4` in
    `Float64` and `6.2e-8` at `40x20`; in `Float32` the median is already `0.014` at `20x10`, and
    at `40x20` some draws return a non-finite residual or throw. Only the medians reproduce: the
    maxima move by orders of magnitude with the draw order, so no particular worst case is quoted
    here. Nothing warns when a draw comes back far from the manifold. `CHANGELOG.md` carries the
    full table and what closing it would take.

# Examples

```jldoctest
using GeometricOptimizers
using GeometricOptimizers: check
import Random

Random.seed!(1234)

check(rand(SymplecticStiefelManifold, 6, 4)) < 1e-5

# output

true
```
"""
struct SymplecticStiefelManifold{T, AT <: AbstractMatrix{T}} <: Manifold{T}
    A::AT
    function SymplecticStiefelManifold(A::AbstractMatrix)
        @assert iseven(size(A, 1))
        @assert iseven(size(A, 2))
        @assert size(A, 1) ≥ size(A, 2)
        new{eltype(A), typeof(A)}(A)
    end
end

# The inner constructor above suppresses the default `SymplecticStiefelManifold{T, AT}(A)`, which
# the generic `Base.copy(::Manifold)` calls — and through it `_similar` and `GlobalSection`, which
# every manifold optimizer goes through. `StiefelManifold` keeps the default because it declares no
# inner constructor.
function SymplecticStiefelManifold{T, AT}(A::AT) where {T, AT <: AbstractMatrix{T}}
    SymplecticStiefelManifold(A)
end

# Writes the two off-diagonal blocks of the Poisson tensor. A kernel is what it takes to write them
# without scalar indexing, for the reason `write_ones_kernel!` and `unit_matrix` give one level up.
@kernel function write_poisson_blocks_kernel!(J::AbstractMatrix{T}, n) where {T}
    i = @index(Global)
    J[i, i + n] = one(T)
    J[i + n, i] = -one(T)
end

# The canonical Poisson tensor, as a dense matrix and nothing more. `GeometricMachineLearning`
# exports a `PoissonTensor` type that carries phase-space `(q, p)` methods on top of this; that
# type belongs with the phase-space machinery it serves, so the plain form is rebuilt here rather
# than depended upon. Unifying the two is a separate change, and it is a breaking one downstream.
#
# Every caller here passes the point it is building the tensor for, because the tensor has to land
# where the point already is: it is multiplied straight into `U`, and a host matrix against a device
# one reaches the generic product and scalar-indexes. The size is a separate argument because
# [`check`](@ref) needs both `2N` and `2n` for the same point.
function _poisson_tensor(U::AbstractMatrix{T}, n2::Integer) where {T}
    _poisson_tensor(KernelAbstractions.get_backend(U), T, n2)
end

# The host spelling is a loop over a `zeros(T, n2, n2)`, with no backend and no kernel launch.
# Routing it through `KernelAbstractions.zeros` and a kernel launch would make the common case pay
# for the device machinery (the comment on `_zeros` in `allocators.jl`), and
# `scripts/host_allocation_cost.jl` measures it. `StiefelProjection` splits its
# constructor the same way, and this is the same split: the backendless form names the element type
# and places on the host, which is the third of the four call shapes in
# `docs/src/special_matrices.md`.
function _poisson_tensor(::Type{T}, n2::Integer) where {T}
    @assert iseven(n2)
    n = n2 ÷ 2
    J = zeros(T, n2, n2)
    for i in 1:n
        J[i, i + n] = one(T)
        J[i + n, i] = -one(T)
    end
    J
end

_poisson_tensor(::CPU, ::Type{T}, n2::Integer) where {T} = _poisson_tensor(T, n2)

function _poisson_tensor(
        backend::KernelAbstractions.Backend, ::Type{T}, n2::Integer) where {T}
    @assert iseven(n2)
    n = n2 ÷ 2
    J = KernelAbstractions.zeros(backend, T, n2, n2)
    write_poisson_blocks! = write_poisson_blocks_kernel!(backend)
    write_poisson_blocks!(J, n; ndrange = n)

    J
end

@doc raw"""
    rand(::Type{SymplecticStiefelManifold{T}}, N2, n2)

Draw a random point of the ``2N\times2n`` symplectic Stiefel manifold.

The draw is a Gaussian matrix put through the symplectic SR decomposition [`sr!`](@ref); the point
is `n` columns from each half of the symplectic factor. This is the symplectic counterpart of the
orthonormalization `rand(::Type{StiefelManifold}, …)` does, and no orthonormalization will serve
here: an orthonormal factor preserves the Euclidean form, not ``\mathbb{J}``.
"""
Base.rand(::Type{<:SymplecticStiefelManifold}, ::Integer, ::Integer)

# The backend-taking methods belong to this type and not to the generic `Manifold{T}` draw in
# `abstract_manifold.jl`. That draw orthonormalizes, which preserves the Euclidean form and not
# ``\mathbb{J}``, and the inner constructor above asserts shape alone -- so the generic
# method wraps a matrix that is not on this manifold and nothing downstream says so. Both methods
# mirror the generic pair's signature, `MT <: SymplecticStiefelManifold{T}` rather than
# `MT <: Manifold{T}`, so a bare `SymplecticStiefelManifold` still picks up `default_eltype` first
# and arrives here parametrized.
function Base.rand(rng::AbstractRNG, ::CPU, ::Type{MT},
        N2::Integer, n2::Integer) where {T, MT <: SymplecticStiefelManifold{T}}
    _rand_symplectic_stiefel(randn(rng, T, N2, n2), N2, n2)
end

# `sr!` is a host factorization: `_rand_symplectic_stiefel` calls `Matrix` on its factor. A device
# draw is therefore a host draw and a transfer, which is a different operation from the device-native
# one the other two manifolds offer. Refusing says so; returning a host-drawn point from a call that
# named a device would not.
function Base.rand(::AbstractRNG, backend::KernelAbstractions.Backend, ::Type{MT},
        N2::Integer, n2::Integer) where {T, MT <: SymplecticStiefelManifold{T}}
    throw(ArgumentError("$(backend) cannot draw a SymplecticStiefelManifold: the symplectic SR decomposition runs on the host. Draw on the host with rand(SymplecticStiefelManifold{$(T)}, $(N2), $(n2))."))
end

function _rand_symplectic_stiefel(A::AbstractMatrix, N2::Integer, n2::Integer)
    @assert N2 ≥ n2
    N, n = N2 ÷ 2, n2 ÷ 2
    # `Matrix` once rather than slicing the operator: an entry of `Sfac` costs a whole matrix.
    S = Matrix(sr!(A).S)
    SymplecticStiefelManifold(S[1:N2, vcat(1:n, (N + 1):(N + n))])
end

@doc raw"""
    rgrad(U::SymplecticStiefelManifold, ∇L::AbstractMatrix)

The Riemannian gradient of a point of the symplectic Stiefel manifold, for the metric of
[`metric(::SymplecticStiefelManifold, ::AbstractMatrix, ::AbstractMatrix)`](@ref). This is (3.17) of
[bendokat2021real](@cite):

```math
\mathrm{grad}\,L(U) = \nabla{}L\,U^TU + \mathbb{J}_{2N}U(\nabla{}L)^T\mathbb{J}_{2N}U.
```

``\nabla{}L`` is the Euclidean gradient, i.e. the derivative of the loss with respect to the
entries of `U` read as an unconstrained matrix.

The manifold is not compact, and the gradient grows with the point: like ``\|U\|^3`` where
``\nabla{}L`` grows like ``\|U\|``, along a hyperbolic direction such as
``U\,\mathrm{diag}(s\mathbb{I}, s^{-1}\mathbb{I})``. A fixed step size can therefore diverge from an
ill-conditioned start; see
[Global Tangent Space for the Symplectic Stiefel Manifold](@ref "The Global Tangent Space for the Symplectic Stiefel Manifold").
"""
function rgrad(U::SymplecticStiefelManifold, ∇L::AbstractMatrix)
    J = _poisson_tensor(U, size(U, 1))
    ∇L * (U' * U) + J * U * (∇L' * J * U)
end

@doc raw"""
    metric(U::SymplecticStiefelManifold, Δ₁::AbstractMatrix, Δ₂::AbstractMatrix)

The Riemannian metric of the symplectic Stiefel manifold, (3.16) of [bendokat2021real](@cite) with
the factors of the trace in another order:

```math
g_U(\Delta_1, \Delta_2) = \mathrm{tr}\left( P \Delta_1^T \left(\mathbb{I}_{2N} - \frac{1}{2}\mathbb{J}_{2N}^TUPU^T\mathbb{J}_{2N}\right)\Delta_2 \right), \qquad P = (U^TU)^{-1}.
```

# Implementation

Every factor the trace needs is ``2n\times{}2n``, and the expression is evaluated that way:

```math
g_U(\Delta_1, \Delta_2) = \mathrm{tr}\left( P \left( \Delta_1^T\Delta_2 - \frac{1}{2} \left(\Delta_1^T\mathbb{J}_{2N}^TU\right) P \left(U^T\mathbb{J}_{2N}\Delta_2\right) \right) \right).
```

Written as the definition reads, the middle factor is a ``2N\times{}2N`` matrix, and forming it
costs ``O(N^3)`` — a matrix of the ambient dimension to reach a number, on every step the optimizer
takes. Grouped this way no product has two factors of the ambient dimension; the largest is
``\mathbb{J}_{2N}^TU``, and it is formed once, because ``U^T\mathbb{J}_{2N}`` is its adjoint. The
``2N\times{}2N`` identity is not built at all, and ``P`` is inverted once rather than twice.
``\mathbb{J}_{2N}`` is still assembled dense by `_poisson_tensor`, and it is what a call allocates
most of at the larger sizes.
`scripts/symplectic_metric_cost.jl` carries the measurement.
"""
function metric(U::SymplecticStiefelManifold{T}, Δ₁::AbstractMatrix,
        Δ₂::AbstractMatrix) where {T}
    J = _poisson_tensor(U, size(U, 1))
    P = inv(U' * U)

    # `X'` and not a second product: `U'J` is `(J'U)'` entry for entry, conjugation included, so
    # forming both spends one of the two `O(N^2n)` products this expression has left on a matrix
    # already in hand. Measured bitwise equal on `Float64` and on `ComplexF64`.
    X = J' * U
    LinearAlgebra.tr(P * (Δ₁' * Δ₂ - (T(1) / 2) * (Δ₁' * X) * P * (X' * Δ₂)))
end

@doc raw"""
    CanonicalLikeMetric(; ρ = 2)

The canonical-like metric of the symplectic Stiefel manifold, (4.1) and (4.2) of
[gao2021riemannian](@cite) with an orthonormal ``X_\perp``:

```math
g_U(\Delta_1, \Delta_2) = \frac{1}{\rho}\mathrm{tr}(A_1^TA_2) + \mathrm{tr}(H_1^TH_2), \qquad
A_i = U^+\Delta_i, \quad H_i = \Delta_i - UA_i, \quad M^+ = \mathbb{J}^TM^T\mathbb{J}.
```

It is the last argument of [`rgrad`](@ref) and [`metric`](@ref) at a
[`SymplecticStiefelManifold`](@ref), and the `metric` of [`GeometricOptimizers.Ambient`](@ref) there.
The metric that the same calls use without it is (3.16) of [bendokat2021real](@cite). For ``\rho = 2``
the two agree at a point with ``U^TU = \mathbb{I}``, and for no ``\rho`` at a general point.
[The Canonical-Like Metric](@ref) derives the gradient and compares the growth of the two gradients
with ``U``.

`ρ` is the parameter of the paper, a real number between 1/100 and 100 in ordinary use. A `ρ` that is
not finite and positive in the element type of the point raises an `ArgumentError`. This is no
[`StiefelMetric`](@ref), and a [`StiefelManifold`](@ref) or [`GrassmannManifold`](@ref) does not
take it.

# Examples

```jldoctest
using GeometricOptimizers

U = SymplecticStiefelManifold([1.0 2; 0 1; 0 1; 0 0])
∇L = [1.0 0; 0 1; 2 1; 1 -1]
rgrad(U, ∇L, CanonicalLikeMetric()) ≈ [16 1.5; 8 2; 8 1; 1 -0.5]

# output

true
```
"""
struct CanonicalLikeMetric{T <: Real}
    ρ::T
    function CanonicalLikeMetric(; ρ::Real = 2)
        isfinite(ρ) && ρ > 0 || throw(ArgumentError(
            "`ρ` of `CanonicalLikeMetric` is finite and positive in the element type of the " *
            "point, got $ρ"))
        new{typeof(ρ)}(ρ)
    end
end

function Base.show(io::IO, m::CanonicalLikeMetric)
    print(
        io, CanonicalLikeMetric, "(; ρ = ", repr(m.ρ), ")")
end

# The metric `m` at `U` with its parameter in the element type `T` of a result. The constructor checks the
# parameter in the element type of `U` first, which can be a smaller one.
function _metric_in(::Type{T}, U::SymplecticStiefelManifold, m::CanonicalLikeMetric) where {T}
    CanonicalLikeMetric(; ρ = float(eltype(U))(m.ρ))
    CanonicalLikeMetric(; ρ = T(m.ρ))
end

function _check_point_size(U::SymplecticStiefelManifold, X::AbstractMatrix)
    size(X) == size(U.A) || throw(DimensionMismatch(
        "a matrix of size $(size(X)) at a point of size $(size(U.A))"))
    nothing
end

@doc raw"""
    rgrad(U::SymplecticStiefelManifold, ∇L::AbstractMatrix, m::CanonicalLikeMetric)

The Riemannian gradient in the [`CanonicalLikeMetric`](@ref) `m`, (4.10a) of
[gao2021riemannian](@cite):

```math
\mathrm{grad}\,L(U) = \rho\,U\,\frac{S - S^+}{2} + \nabla{}L - Y(U^TU)^{-1}Y^T\nabla{}L, \qquad
S = U^T\nabla{}L, \quad Y = \mathbb{J}_{2N}U.
```

Every entry is `NaN` where the Cholesky factorisation of ``U^TU`` fails, which happens near the
condition number `1/√eps(T)` of `U`. A `∇L` of another size than `U` raises a `DimensionMismatch`.
"""
function rgrad(U::SymplecticStiefelManifold, ∇L::AbstractMatrix, m::CanonicalLikeMetric)
    _check_point_size(U, ∇L)
    T = float(promote_type(eltype(U), eltype(∇L)))
    n = size(U, 2)
    _canonical_like_gradient!(similar(U.A, T), similar(U.A, T), similar(U.A, T, n, n),
        similar(U.A, T, n, n), U, ∇L, _metric_in(T, U, m))
end

# The gradient above into `ξ`, with the scratch matrices `X` of the size of `U` and `S` and `A` of the
# size of `UᵀU`. The sign of `Y` cancels, so `X = 𝕁ᵀU` takes its place.
function _canonical_like_gradient!(
        ξ::AbstractMatrix{T}, X, S, A, U::SymplecticStiefelManifold, ∇L,
        m::CanonicalLikeMetric) where {T}
    C = _gram_factor(U)
    issuccess(C) || return fill!(ξ, T(NaN))
    mul!(S, U.A', ∇L)
    _symplectic_adjoint!(A, S)
    A .= (S .- A) ./ 2
    _poisson_tmul!(X, U.A)
    copyto!(S, C \ Array(mul!(S, X', ∇L)))
    copyto!(ξ, ∇L)
    mul!(ξ, X, S, -one(T), one(T))
    mul!(ξ, U.A, A, m.ρ, one(T))
end

# The two parts `A = U⁺Δ` and `H = Δ - UA` of a tangent vector.
function _tangent_parts(U::SymplecticStiefelManifold, Δ::AbstractMatrix)
    A = _symplectic_dual!(similar(U.A), U.A)' * Δ
    (A, Δ - U.A * A)
end

@doc raw"""
    metric(U::SymplecticStiefelManifold, Δ₁::AbstractMatrix, Δ₂::AbstractMatrix, m::CanonicalLikeMetric)

The dot product of `Δ₁` and `Δ₂` at `U` in the [`CanonicalLikeMetric`](@ref) `m`. It solves no system.
A `Δ₁` or `Δ₂` of another size than `U` raises a `DimensionMismatch`.
"""
function metric(U::SymplecticStiefelManifold, Δ₁::AbstractMatrix, Δ₂::AbstractMatrix,
        m::CanonicalLikeMetric)
    _check_point_size(U, Δ₁)
    _check_point_size(U, Δ₂)
    T = float(promote_type(eltype(U), eltype(Δ₁), eltype(Δ₂)))
    (; ρ) = _metric_in(T, U, m)
    A₁, H₁ = _tangent_parts(U, Δ₁)
    A₂, H₂ = Δ₁ === Δ₂ ? (A₁, H₁) : _tangent_parts(U, Δ₂)
    dot(A₁, A₂) / ρ + dot(H₁, H₂)
end

# The norm of `Δ` in the canonical-like metric, from two norms, so that no square overflows.
function _metric_norm(U::SymplecticStiefelManifold, Δ::AbstractMatrix, m::CanonicalLikeMetric)
    A, H = _tangent_parts(U, Δ)
    hypot(norm(A) / sqrt(m.ρ), norm(H))
end

@doc raw"""
    resymplectize!(U::SymplecticStiefelManifold)

Move the matrix of `U` onto the symplectic Stiefel manifold in place, and return `U`. The iteration is

```math
U \leftarrow \frac{1}{2}U(3\mathbb{I} - U^+U), \qquad U^+ = \mathbb{J}_{2n}^TU^T\mathbb{J}_{2N},
```

which ends where the rounding error stops the decrease of the drift ``d = \|U^+U - \mathbb{I}\|_F``. An
iteration changes ``d`` to at most ``\frac{3}{4}d^2 + \frac{1}{4}d^3``, which is below ``d`` for
``d < 1``. The drift left is of the order of ``\varepsilon\|U\|^2``, for the machine epsilon
``\varepsilon``. The result spans the columns of `U`, and for a symplectic ``R`` the result for ``UR`` is
the result for ``U`` times ``R``. [The Projection onto the Symplectic Stiefel Manifold](@ref) derives
these statements.

`U` does not change, and an `ArgumentError` is raised, where the drift is 1 or more or not finite, or
where rounding errors keep it near 1, as at a very large ``\|U\|``. An element type that is no
`AbstractFloat` raises one too.

[`GeometricOptimizers.OptimizationOptions`](@ref) applies the iteration during a solve with
`reorthonormalize_every`.

# Examples

```jldoctest
using GeometricOptimizers
using GeometricOptimizers: check, resymplectize!

U = SymplecticStiefelManifold(1.1 * [1 2; 0 1; 0 1; 0 0])
resymplectize!(U)
U.A ≈ [1 2; 0 1; 0 1; 0 0], check(U) < 1e-14

# output

(true, true)
```
"""
function resymplectize!(U::SymplecticStiefelManifold{T}) where {T}
    T <: AbstractFloat || throw(ArgumentError(
        "`resymplectize!` needs a floating-point element type, got $T"))
    V = _symplectic_iteration(U.A)
    V === nothing && throw(ArgumentError(
        "`resymplectize!` needs a drift below 1 and a point that is not too ill-conditioned " *
        "for its element type, got the drift $(check(U))"))
    copyto!(U.A, V)
    U
end

# The iteration above from a copy of `A`, or `nothing` where it has no result. The first drift is not
# always at most 1/2, and there the decrease is slow: the comparison with half of the last drift would
# end the iteration too early. From `d = 1 - δ` the distance `δ` grows by a factor of about 9/4, so the
# bound on the iterations stops only a drift that rounding errors keep above 1/2.
function _symplectic_iteration(A::AbstractMatrix{T}; max_iterations = 100) where {T}
    V = copyto!(similar(A), A)
    W, D = similar(V), similar(V)
    E = similar(V, size(V, 2), size(V, 2))
    d = _symplectic_defect!(E, D, V)
    for _ in 1:max_iterations
        d < 1 || return nothing
        copyto!(W, V)
        mul!(V, W, E, -one(T) / 2, one(T))
        last_d, d = d, _symplectic_defect!(E, D, V)
        last_d ≤ 1 / 2 && d ≥ last_d / 2 && return d < 1 ? V : nothing
    end
    nothing
end

# `V⁺V - 𝕀` into `E`, and its norm. `D` has the size of `V`.
function _symplectic_defect!(E, D, V::AbstractMatrix{T}) where {T}
    mul!(E, _symplectic_dual!(D, V)', V)
    view(E, LinearAlgebra.diagind(E)) .-= one(T)
    T(norm(E))
end

@doc raw"""
    check(U::SymplecticStiefelManifold)

How far `U` is from the manifold, as ``\|U^T\mathbb{J}_{2N}U - \mathbb{J}_{2n}\|``.

This replaces the generic [`check(::Manifold)`](@ref), whose residual is the orthonormality one.
"""
function check(U::SymplecticStiefelManifold)
    LinearAlgebra.norm(U' * _poisson_tensor(U, size(U, 1)) * U -
                       _poisson_tensor(U, size(U, 2)))
end

# The zero horizontal lift at `U`, as `zero_tangent(::StiefelManifold)`.
function zero_tangent(U::SymplecticStiefelManifold{T}) where {T}
    N, n = size(U)
    zeros(KernelAbstractions.get_backend(U.A), SymplecticLieAlgHorMatrix{T}, N, n)
end

@doc raw"""
    global_section(U::SymplecticStiefelManifold)
    global_section(rng::AbstractRNG, U::SymplecticStiefelManifold)

A symplectic completion of `U`: ``2N - 2n`` columns ``U^s`` with ``U^T\mathbb{J}_{2N}U^s = \mathbb{O}``
and ``(U^s)^T\mathbb{J}_{2N}U^s = \mathbb{J}_{2N - 2n}``. The result is ``2N\times(2N - 2n)``, as
[`global_section(::StiefelManifold)`](@ref) is ``N\times(N - n)``, and it is what `GlobalSection`
expects: ``[U\ \ U^s]`` is symplectic in the basis [`SymplecticLieAlgHorMatrix`](@ref) describes.
The completion is deterministic and ignores `rng`, which is accepted so every [`Manifold`](@ref)
shares one signature.

# Implementation

The completion spans the symplectic complement ``\{x : U^T\mathbb{J}_{2N}x = 0\}`` of `U`, which is
the orthogonal complement of the range of ``\mathbb{J}_{2N}^TU``. A full QR decomposition of that
matrix gives an orthonormal basis ``Q`` of it, and in this basis the Poisson tensor is the
skew-symmetric ``S = Q^T\mathbb{J}_{2N}Q``. The eigenvectors ``v_j = a_j + ib_j`` of the Hermitian
``iS`` for its ``N - n`` positive eigenvalues ``\sigma_j`` have ``Sa_j = \sigma_jb_j``, and their real and
imaginary parts are orthogonal to each other and of norm ``1/\sqrt{2}``, so

```math
U^s = Q\begin{bmatrix} \frac{\sqrt{2}b_1}{\sqrt{\sigma_1}} & \cdots & \frac{\sqrt{2}a_1}{\sqrt{\sigma_1}} & \cdots \end{bmatrix}
```

satisfies both conditions. This is the Schur-type normal form of a skew-symmetric matrix that
[bendokat2021real](@cite) use to build a point from a projector on the symplectic Grassmann
manifold. Its columns are orthogonal, with norms ``1/\sqrt{\sigma_j}``, so the
condition number of ``U^s`` is ``\sqrt{\sigma_\mathrm{max}/\sigma_\mathrm{min}}``, and ``U^s`` is
orthonormal where `U` is orthosymplectic. The optimizers transport the section from there, and its
conditioning is what the coordinates of the lift, and so the steps of [`Adam`](@ref) and of the
quasi-Newton methods, are measured in. On one ``10\times{}4`` point, a completion drawn at random
and made symplectic by [`sr!`](@ref) gave a section ``[U\ \ U^s]`` with condition number
``6.4\times10^3``, and gradient descent measured in it stalled far from the minimum.

# This one is host-only, and the other three of this type's operations are not

[`rgrad`](@ref), [`metric`](@ref) and [`check`](@ref) run wherever the point is, [`metric`](@ref)
as far as the backend supplies an `lu`, since it forms ``\mathrm{inv}(U^TU)``. This does not: it
needs a full QR decomposition and the eigendecomposition of a Hermitian matrix, which a
`KernelAbstractions` backend is under no obligation to supply, and the points it is applied to are
drawn on the host anyway, because
`rand(::AbstractRNG, ::KernelAbstractions.Backend, ::Type{<:SymplecticStiefelManifold}, …)` refuses
a backend other than the host.

A device-backed point is therefore refused with an `ArgumentError` that says so.
"""
function global_section(U::SymplecticStiefelManifold{T}) where {T}
    global_section(Random.default_rng(), U)
end

function global_section(::AbstractRNG, U::SymplecticStiefelManifold{T}) where {T}
    backend = KernelAbstractions.get_backend(U)
    backend isa CPU ||
        throw(ArgumentError("global_section is host-only for a SymplecticStiefelManifold: the completion needs a full QR decomposition and a Hermitian eigendecomposition, which run on the host, so a section of a $(backend) point would be a host computation with transfers around it. Move the point to the host first. rgrad and check do run on $(backend), and metric does wherever the backend supplies an lu."))

    N2, n2 = size(U)
    m = (N2 - n2) ÷ 2
    # a full-width point has an empty completion, and LAPACK refuses the eigendecomposition of a
    # `0 × 0` matrix
    iszero(m) && return zeros(T, N2, 0)
    # an orthonormal basis of the orthogonal complement of the range of `𝕁ᵀU`
    Q = (qr(_poisson_tensor(U, N2)' * U.A).Q * Matrix{T}(LinearAlgebra.I, N2, N2))[:, (n2 + 1):N2]
    S = Q' * (_poisson_tensor(U, N2) * Q)
    # skew up to round-off; make it exactly so, as `geodesic(::AbstractLieAlgHorMatrix, ::ProjectedSkew)` does
    S = (S - S') / 2
    σ, V = eigen(Hermitian(im .* S))
    # `eigen` sorts ascending, so the positive half is the last `m`
    scale = transpose(sqrt.(T(2) ./ σ[(m + 1):(2m)]))
    @views Q * hcat(imag.(V[:, (m + 1):(2m)]) .* scale, real.(V[:, (m + 1):(2m)]) .* scale)
end
