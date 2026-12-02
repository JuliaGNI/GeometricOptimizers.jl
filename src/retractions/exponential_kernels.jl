@doc raw"""
    ExponentialKernel

What is evaluated at the *scaled* argument inside scaling and modified squaring: the small-argument
approximation of ``\mathfrak{A}`` that [`ScaledSquaring`](@ref) and [`NativePade`](@ref) differ in.

An [`AbstractExponentialAlgorithm`](@ref) is a user-facing choice with a threshold and a docstring;
a kernel is the one step inside it that a choice of algorithm *makes*. The two are separated because
the framework around the kernel — the balancing, the halving count, the recovery recurrence and the
unbalancing — is the same for every one of them, and because there are more kernels worth measuring
than there are algorithms worth shipping. [`GeometricOptimizers._scaled_𝔄!`](@ref) is that framework,
and `benchmarks/ExponentialBenchmarks.jl` runs it over all four kernels below.

Four of them, differing only in how they approximate ``\mathfrak{A}`` and, for the three Padé
kernels, in how the denominator is applied:

| kernel | approximation | denominator | needs |
|:--|:--|:--|:--|
| [`TaylorKernel`](@ref) | the series, to vanishing terms | — | products and reductions |
| [`PadeNewtonSchulz`](@ref) | ``[6/6]`` | five Newton--Schulz steps | products and reductions |
| [`PadeLAPACKLU`](@ref) | ``[6/6]`` | one LAPACK LU | a host `Matrix` of a BLAS element type |
| [`PadeSimpleLU`](@ref) | ``[6/6]`` | one `SimpleSolvers` LU | a host `Matrix` |

The first two are what the shipped algorithms use, and they are the two that stay free of scalar
indexing, so they are the two that run on a `KernelAbstractions` backend. The two LU kernels are
CPU-only and exist for the comparison issue #67 asks for: whether a direct solve beats the iteration
at the denominator, and at what cost.

[`GeometricOptimizers._kernel`](@ref) maps an algorithm to its kernel, and
[`GeometricOptimizers._kernel_scratch`](@ref) allocates what one needs.
"""
abstract type ExponentialKernel end

@doc raw"""
    TaylorKernel <: ExponentialKernel

Sum the series ``\mathfrak{A}(X) = \sum_{n\geq1} X^{n-1}/n!`` until a term falls below `eps`.

[`ScaledSquaring`](@ref)'s kernel. Matrix products and broadcasts only, so no scalar indexing and no
dense LAPACK. Accurate only for a small argument, which is what the scaling around it arranges; see
the warning in [`GeometricOptimizers.𝔄`](@ref)`(A)`.
"""
struct TaylorKernel <: ExponentialKernel end

@doc raw"""
    PadeNewtonSchulz <: ExponentialKernel

The ``[6/6]`` Padé approximant ``q_6^{-1}p_6``, with the denominator applied by five Newton--Schulz
steps.

[`NativePade`](@ref)'s kernel, and the reason that algorithm's `θ` is a ceiling rather than a
preference: the step count is fixed, so the residual is below round-off only while
``\|Y\|_1 \leq 1/2``. Matrix products and broadcasts only, as [`TaylorKernel`](@ref).
"""
struct PadeNewtonSchulz <: ExponentialKernel end

@doc raw"""
    PadeLAPACKLU <: ExponentialKernel

The ``[6/6]`` Padé approximant with the denominator applied by one LAPACK LU factorization,
`getrf!` followed by `getrs!`.

!!! warning "CPU only"
    `getrf!` and `getrs!` take a host `StridedMatrix` of a `LinearAlgebra.BlasFloat` element type —
    `Float32`, `Float64`, `ComplexF32` or `ComplexF64`. A `KernelAbstractions` device array, a
    `Float16` or a `BigFloat` argument has no method. [`TaylorKernel`](@ref) and
    [`PadeNewtonSchulz`](@ref) are the portable two.

One factorization serves all ``2n`` right-hand sides at once, `getrs!` overwriting the numerator in
place. This is the direct solve [`PadeNewtonSchulz`](@ref) avoids, kept for the comparison of
issue #67.
"""
struct PadeLAPACKLU <: ExponentialKernel end

@doc raw"""
    PadeSimpleLU <: ExponentialKernel

The ``[6/6]`` Padé approximant with the denominator applied by
[`SimpleSolvers.LU`](@extref), factorized once and back-substituted for each right-hand side.

!!! warning "CPU only, and column by column"
    `SimpleSolvers`' `LinearSolver` is built around a single right-hand-side vector, so the
    factorization is reused across the ``2n`` columns but each column is a separate `ldiv!`. The
    solver holds a host vector, so this kernel does not run on a device array either.

The package already depends on `SimpleSolvers`, so this is the solve available without reaching for
LAPACK directly. Issue #67 asks what it costs against [`PadeLAPACKLU`](@ref), which is the same
factorization with all the columns in one call.
"""
struct PadeSimpleLU <: ExponentialKernel end

# The kernel each shipped algorithm evaluates. This is the whole of the difference between the two:
# everything else about them is `_scaled_𝔄!`, and their `θ` fields.
_kernel(::ScaledSquaring) = TaylorKernel()
_kernel(::NativePade) = PadeNewtonSchulz()

_kernel_name(::TaylorKernel) = "Taylor"
_kernel_name(::PadeNewtonSchulz) = "Padé+NS"
_kernel_name(::PadeLAPACKLU) = "Padé+LAPACK"
_kernel_name(::PadeSimpleLU) = "Padé+SimpleLU"

@doc raw"""
    _kernel_scratch(X, kernel)

The arrays [`GeometricOptimizers._scaled_𝔄!`](@ref) and `kernel` write into, for a call that has no
[`RetractionWorkspace`](@ref): fresh, and of `X`'s element type, size and backend.

`s₁` holds the balanced argument and is the framework's own; the rest are the kernel's, except that
the recovery loop reuses `s₂` and `s₃` after the kernel has returned. Each kernel takes as many as it
needs and no more — three for [`TaylorKernel`](@ref), eight for [`PadeNewtonSchulz`](@ref), seven
plus a factorization cache for the two LU kernels, which is the pivot vector for
[`PadeLAPACKLU`](@ref) and the solver object for [`PadeSimpleLU`](@ref).

`similar` with an element type and a size, so a structured `X` gets a dense array of its backend.
"""
function _kernel_scratch(X::AbstractMatrix{T}, ::TaylorKernel) where {T}
    m = size(X, 1)
    fresh() = similar(X, T, (m, m))
    (𝔄X = fresh(), 𝕀_small2 = unit_matrix(X), colsum = similar(X, T, (1, m)),
        s₁ = fresh(), s₂ = fresh(), s₃ = fresh())
end

# `s₁` for the framework and `s₂` to `s₇` for `_native_pade_polynomials!`: `X²`, `X⁴`, `inner` and
# `product` in `s₂` to `s₅`, and the two polynomials in `s₆` and `s₇`. What applies the denominator
# comes on top of these, and differs per kernel.
function _pade_scratch(X::AbstractMatrix{T}) where {T}
    m = size(X, 1)
    fresh() = similar(X, T, (m, m))
    (𝔄X = fresh(), 𝕀_small2 = unit_matrix(X), colsum = similar(X, T, (1, m)),
        s₁ = fresh(), s₂ = fresh(), s₃ = fresh(), s₄ = fresh(), s₅ = fresh(),
        s₆ = fresh(), s₇ = fresh())
end

function _kernel_scratch(X::AbstractMatrix{T}, ::PadeNewtonSchulz) where {T}
    m = size(X, 1)
    merge(_pade_scratch(X), (s₈ = similar(X, T, (m, m)),))
end

function _kernel_scratch(X::AbstractMatrix, ::PadeLAPACKLU)
    merge(_pade_scratch(X), (ipiv = zeros(LinearAlgebra.BlasInt, size(X, 1)),))
end

function _kernel_scratch(X::AbstractMatrix{T}, ::PadeSimpleLU) where {T}
    m = size(X, 1)
    solver = SimpleSolvers.LinearSolver(SimpleSolvers.LU(; static = false), zeros(T, m))
    merge(_pade_scratch(X), (lu = solver,))
end

@doc raw"""
    _scaled_kernel!(scratch, X, kernel)
    _scaled_kernel!(scratch, X, algorithm)

Evaluate ``\mathfrak{A}(X)`` for ``\|X\|_1 \leq θ`` into `scratch.𝔄X`, i.e. the small-argument
kernel that [`ScaledSquaring`](@ref) and [`NativePade`](@ref) differ in.

The `algorithm` form is the kernel form at [`GeometricOptimizers._kernel`](@ref)`(algorithm)`.
Everything else the two algorithms do — balancing, choosing the number of halvings, and undoing both
— is the shared framework [`GeometricOptimizers._scaled_𝔄!`](@ref). `scratch` is as there.
"""
function _scaled_kernel!(scratch, X::AbstractMatrix, algorithm::ScaledAlgorithm)
    _scaled_kernel!(scratch, X, _kernel(algorithm))
end

function _scaled_kernel!(scratch, X::AbstractMatrix, ::TaylorKernel)
    _taylor_𝔄!(scratch.𝔄X, X, scratch.𝕀_small2, scratch.s₂, scratch.s₃)
end

# The two polynomials, in `s₆` and `s₇`, with `s₂` to `s₅` as their scratch. Shared by all three
# Padé kernels, which differ only in what they do with the pair.
function _pade_polynomials!(scratch, X::AbstractMatrix)
    _native_pade_polynomials!(scratch.s₆, scratch.s₇, X, scratch.𝕀_small2,
        scratch.s₂, scratch.s₃, scratch.s₄, scratch.s₅)
end

function _scaled_kernel!(scratch, X::AbstractMatrix, ::PadeNewtonSchulz)
    𝕀 = scratch.𝕀_small2
    p, q = _pade_polynomials!(scratch, X)

    # `q₆` differs from the identity by at most `Σ|qₖ|θᵏ = 0.2563… < 0.257` in one-norm, which is
    # what the constructor's bound `θ ≤ 1/2` buys, so the dense solve `q⁻¹p` can be a Newton--Schulz
    # iteration instead: `q⁻¹ ↦ q⁻¹(2𝕀 - q·q⁻¹)` squares the residual `𝕀 - q·q⁻¹` at every step. From
    # `q⁻¹ = 𝕀` the first step is just `2𝕀 - q`, and four more take the residual to `(𝕀 - q)³²` —
    # `1.3e-19`, below `Float64` round-off. Matrix products only, so this is the part that stays
    # portable where a dense solve would not.
    #
    # `s₄` and `s₅` were the polynomials' scratch and are free again: `s₄` holds `2𝕀 - q·q⁻¹`, and
    # `q⁻¹` alternates between `s₈` and `s₅`.
    q⁻¹, next, residual = scratch.s₈, scratch.s₅, scratch.s₄
    q⁻¹ .= 2 .* 𝕀 .- q
    for _ in 1:4
        LinearAlgebra.mul!(residual, q, q⁻¹)
        residual .= 2 .* 𝕀 .- residual
        LinearAlgebra.mul!(next, q⁻¹, residual)
        q⁻¹, next = next, q⁻¹
    end

    LinearAlgebra.mul!(scratch.𝔄X, q⁻¹, p)
end

# One factorization and one `getrs!` for all `2n` right-hand sides, the numerator overwritten in
# place with the solution. `getrf!` reports a zero pivot in its `info`, as `_lu_solve!` of
# `retraction_workspace.jl` does; `q₆` is within `0.257` of the identity at any `θ ≤ 1/2`, so a
# singular denominator means the caller went past the threshold this kernel was handed.
function _scaled_kernel!(scratch, X::AbstractMatrix, ::PadeLAPACKLU)
    p, q = _pade_polynomials!(scratch, X)
    _, _, info = LinearAlgebra.LAPACK.getrf!(q, scratch.ipiv)
    info > 0 && throw(LinearAlgebra.SingularException(info))
    LinearAlgebra.LAPACK.getrs!('N', q, scratch.ipiv, p)
    copyto!(scratch.𝔄X, p)
end

# The same factorization, taken once outside the loop, and `2n` back-substitutions: `SimpleSolvers`'
# `LinearSolver` holds one right-hand-side vector, so the columns go through it one at a time. The
# cost of that against the single `getrs!` above is what issue #67 asks for.
function _scaled_kernel!(scratch, X::AbstractMatrix, ::PadeSimpleLU)
    p, q = _pade_polynomials!(scratch, X)
    SimpleSolvers.factorize!(scratch.lu, q)
    for j in axes(p, 2)
        @views LinearAlgebra.ldiv!(scratch.𝔄X[:, j], scratch.lu, p[:, j])
    end
    scratch.𝔄X
end

@doc raw"""
    _scaled_𝔄!(scratch, X, kernel, θ; balance = true)

``\mathfrak{A}(X)`` by `kernel` inside scaling and modified squaring, written into `scratch.𝔄X`, with
the number of halvings it took: `(W, s)`.

This is the one implementation of the framework. [`GeometricOptimizers.𝔄!`](@ref) calls it with the
kernel of its algorithm, and `benchmarks/ExponentialBenchmarks.jl` with each of the four and with
`balance` on and off; there is no second copy to drift from it.

`X` is balanced to ``X' = D^{-1}XD`` with ``D = \operatorname{diag}(\mathbb{I}, t\mathbb{I})``, then
halved `s` times so that the kernel sees an argument of norm ``\leq θ``, where it is accurate.
Initially ``\exp(B'(B'')^T/2^s) = \mathbb{I} + B'(\mathfrak{A}(X'/2^s)/2^s)(B'')^T``, and squaring
that represented exponential stays low-rank,

```math
(\mathbb{I} + B'W(B'')^T)^2 = \mathbb{I} + B'(2W + WX'W)(B'')^T,
```

so each recovery step is ``W \mapsto 2W + WX'W`` at ``2n\times{}2n`` with the unscaled argument.
After `s` steps ``W = \mathfrak{A}(X')``, and undoing the balancing gives ``\mathfrak{A}(X)``.
Nothing is ever squared at ``N\times{}N``.

`balance = false` skips the similarity and counts the halvings on ``X`` itself, which is the baseline
the balancing is measured against; it is not what any shipped algorithm does.

`scratch` is a [`RetractionWorkspace`](@ref) or the named tuple of
[`GeometricOptimizers._kernel_scratch`](@ref). Nothing here allocates.
"""
function _scaled_𝔄!(scratch, X::AbstractMatrix, kernel::ExponentialKernel, θ;
        balance::Bool = true)
    # `s₁` holds `X′`. The kernel is handed it divided by `2^s`, so the recovery loop, which needs
    # `X′` itself, rebuilds it from the unchanged `X` with the `t` already chosen. Scaling back by
    # `X′ .*= scale` would not do: division by `2^s` is exact, but an entry below `2^s` times the
    # smallest subnormal flushes to zero, and multiplication returns a zero rather than the entry.
    # The recovery would then run on a different matrix, which is issue #207. Rebuilding costs one
    # `copyto!` and two block broadcasts, allocates nothing, and takes no second pair of block norms.
    # `𝔄X` is `W`; the kernel uses `s₂` and `s₃` (`TaylorKernel`) or `s₂` to `s₈` (the Padé kernels),
    # and the recovery step `s₂` and `s₃` again. `WXW` is `(WX)W`, the order `W * X * W` takes for
    # three square matrices of one size.
    X′ = scratch.s₁
    t = balance ? _balance_factor(scratch.colsum, X) : one(real(eltype(X)))
    _apply_balance!(X′, X, t)
    nrm = _opnorm₁!(scratch.colsum, X′)
    s = nrm > θ ? ceil(Int, log2(nrm / θ)) : 0

    # `s = 0` needs neither scaling nor rebuilding, and division by one is exact, so this is the
    # branch below with every no-op dropped.
    iszero(s) && return _unbalance!(_scaled_kernel!(scratch, X′, kernel), t), s

    scale = eltype(X)(2)^s
    X′ ./= scale
    W = _scaled_kernel!(scratch, X′, kernel)
    _apply_balance!(X′, X, t)
    W ./= scale
    for _ in 1:s
        LinearAlgebra.mul!(scratch.s₂, W, X′)
        LinearAlgebra.mul!(scratch.s₃, scratch.s₂, W)
        W .= 2 .* W .+ scratch.s₃
    end

    _unbalance!(W, t), s
end
