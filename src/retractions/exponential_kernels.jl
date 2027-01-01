@doc raw"""
    ExponentialKernel

Internal interface for approximating ``\mathfrak{A}`` at the scaled argument of
[`GeometricOptimizers._scaled_𝔄!`](@ref).

[`TaylorKernel`](@ref) and [`PadeNewtonSchulz`](@ref) are the kernels of [`ScaledSquaring`](@ref) and
[`NativePade`](@ref). [`PadeLAPACKLU`](@ref) and [`PadeSimpleLU`](@ref) are CPU comparison kernels.
[`GeometricOptimizers._kernel_scratch`](@ref) allocates their buffers;
[`GeometricOptimizers._scaled_kernel!`](@ref) evaluates them. The benchmark module calls this same
production interface; [The kernel, the denominator and the balancing](@ref) gives the measurements.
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
``\|Y\|_1 \leq 1/2``. Matrix products and broadcasts only, as [`TaylorKernel`](@ref). See
[Applying the denominator without a matrix solve](@ref) for the residual bound that fixes the count
at five.
"""
struct PadeNewtonSchulz <: ExponentialKernel end

@doc raw"""
    PadeLAPACKLU <: ExponentialKernel

The ``[6/6]`` Padé approximant with the denominator applied by one LAPACK LU factorization,
`getrf!` followed by `getrs!`.

!!! warning "CPU only"
    `getrf!` and `getrs!` take a host `StridedMatrix` of a `LinearAlgebra.BlasFloat` element type,
    that is `Float32`, `Float64`, `ComplexF32` or `ComplexF64`. A `Float16` or a `BigFloat`
    argument has no method. A device array is no host array either: on a `JLArray` with scalar
    indexing forbidden, `getrf!` fails in its finiteness check where that check reads entry by
    entry, and otherwise at the pointer that LAPACK takes.
    [`TaylorKernel`](@ref) and
    [`PadeNewtonSchulz`](@ref) are the portable two.

One factorization serves all ``2n`` right-hand sides at once, `getrs!` overwriting the numerator in
place. This is the direct solve [`PadeNewtonSchulz`](@ref) avoids, kept for the comparison of
issue #67; [The kernel, the denominator and the balancing](@ref) has the result.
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
factorization with all the columns in one call;
[The kernel, the denominator and the balancing](@ref) has the result.
"""
struct PadeSimpleLU <: ExponentialKernel end

@doc raw"""
    _kernel(algorithm)

The [`ExponentialKernel`](@ref) that `algorithm` evaluates at the scaled argument.

This is the whole of the difference between [`ScaledSquaring`](@ref) and [`NativePade`](@ref):
everything else about them is [`GeometricOptimizers._scaled_𝔄!`](@ref), and their `θ` fields.
"""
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
needs and no more: three for [`TaylorKernel`](@ref), eight for [`PadeNewtonSchulz`](@ref), seven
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

Evaluate ``\mathfrak{A}(X)`` for ``\|X\|_1 \leq θ`` into `scratch.𝔄X`, i.e. the small-argument
kernel that [`ScaledSquaring`](@ref) and [`NativePade`](@ref) differ in;
[`GeometricOptimizers._kernel`](@ref) names the kernel of each.
Everything else the two algorithms do, that is the balancing, the choice of the number of halvings,
and the undoing of both, is the shared framework
[`GeometricOptimizers._scaled_𝔄!`](@ref). `scratch` is as there.
"""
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
    # `q⁻¹ = 𝕀` the first step is just `2𝕀 - q`, and four more take the residual to `(𝕀 - q)³²`, at
    # most `1.3e-19` and so below `Float64` round-off. Five is the first count that reaches round-off
    # from `0.257`, which is why it is compiled in rather than tested for; the manual derives it.
    # Matrix products only, so this is the part that stays portable where a dense solve would not.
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

Evaluate ``\mathfrak{A}(X)`` into `scratch.𝔄X` and return `(W, s)`, with `s` the halving count.

Balance ``X' = D^{-1}XD``, evaluate the kernel at ``X'/2^s`` with induced one-norm at most `θ`,
and recover using ``W_k = \mathfrak{A}(X'/2^k)/2^k`` and
``W_{k-1} = 2W_k + W_kX'W_k``. Undo the similarity at the end. `balance = false` skips it, and so
does a balance that would raise ``\|X\|_1``.
[2. Scaling and modified squaring](@ref) derives this recurrence for every square matrix.

`scratch` is a [`RetractionWorkspace`](@ref) or the tuple from
[`GeometricOptimizers._kernel_scratch`](@ref). The framework reuses its buffers; `PadeSimpleLU`
can allocate column views. When `s > 0`, reconstruct the recovery argument from unchanged `X`
using the selected balancing factor, preserving entries lost during scaling (#207).
"""
function _scaled_𝔄!(scratch, X::AbstractMatrix, kernel::ExponentialKernel, θ;
        balance::Bool = true)
    # `s₁` holds `X′`. The kernel is handed it divided by `2^s`, so the recovery loop, which needs
    # `X′` itself, rebuilds it from the unchanged `X` with the `t` already chosen. Scaling back by
    # `X′ .*= scale` would not do: division by `2^s` is exact while the result stays normal, but an
    # entry the division pushes into the subnormal range can round, and a small enough one rounds to
    # zero, which multiplying by `2^s` does not undo. The division therefore loses information for
    # such an entry, and the recovery would run on a matrix that differs from `X′` there, which is
    # issue #207. Rebuilding preserves the recovery argument instead. It costs one
    # `copyto!` and two block broadcasts, allocates nothing, and takes no second pair of block norms.
    # `𝔄X` is `W`; the kernel uses `s₂` and `s₃` (`TaylorKernel`) or `s₂` to `s₈` (the Padé kernels),
    # and the recovery step `s₂` and `s₃` again. `WXW` is `(WX)W`, the order `W * X * W` takes for
    # three square matrices of one size.
    X′ = scratch.s₁
    t = balance ? _balance_factor(scratch.colsum, X) : one(real(eltype(X)))
    _apply_balance!(X′, X, t)
    nrm = _opnorm₁!(scratch.colsum, X′)
    # Equal off-diagonal block norms need not lower the one-norm of a general argument. A balance that
    # raises it buys no halving and can take `2^s` past `floatmax`, so `X` is kept as it is then.
    if !isone(t)
        unbalanced = _opnorm₁!(scratch.colsum, X)
        if unbalanced < nrm
            t = one(t)
            copyto!(X′, X)
            nrm = unbalanced
        end
    end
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
