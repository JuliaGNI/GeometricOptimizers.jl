@doc raw"""
    𝔄(A)

Compute ``\mathfrak{A}(A) := \sum_{n=1}^\infty \frac{1}{n!} (A)^{n-1}.``

# Implementation

The partial sum is accumulated term by term, each term obtained from its predecessor by
``A^{n-1}/n! = (A^{n-2}/(n-1)!)\cdot{}A/n``; the sum stops when the norm of a term falls below
machine precision.
Both start at the identity, which is the ``n = 1`` term. The recurrence and the accumulation are
in place, so the loop allocates nothing.

!!! warning "Only accurate for a small argument"
    The series converges for every `A`, but cancellation can make direct summation inaccurate for
    ``\|A\| \gg 1``, see [`TaylorSeries`](@ref) for what it does at a large argument. This method
    is therefore intended as a small-argument kernel. It is used by [`ScaledSquaring`](@ref) only
    after the argument has been divided to a norm below `θ`. Reach for it directly only if
    you know the argument is small.
"""
function 𝔄(A::AbstractMatrix)
    # the identity is the first term, so it is handed in as both `𝕀` and `term`
    𝕀 = unit_matrix(A)
    _taylor_𝔄!(similar(A), A, 𝕀, 𝕀, similar(A))
end

# The partial sum of `𝔄(A)`, written into `𝔄A` with `term` and `next` as scratch; `𝕀` is the
# identity of `A`'s size, and is read only before `term` is first written, so the two may be one
# array. `𝔄(A)` above hands in fresh arrays, `𝔄!` the workspace's.
function _taylor_𝔄!(𝔄A, A, 𝕀, term, next)
    T = eltype(A)
    copyto!(term, 𝕀)
    fill!(next, zero(T))
    copyto!(𝔄A, term)
    n = 2
    while norm(term) > eps(real(T))
        LinearAlgebra.mul!(next, term, A, T(inv(n)), zero(T))
        term, next = next, term
        𝔄A .+= term
        n += 1
    end
    𝔄A
end

@doc raw"""
    opnorm₁(X)

The induced 1-norm of `X`, i.e. its largest absolute column sum, as a reduction.

`LinearAlgebra.opnorm(X, 1)` is the natural spelling and is *not* used, because
`LinearAlgebra.opnorm1` is a double loop over `X[i, j]`. Scalar indexing is precisely what an array on
a GPU backend cannot serve, and being free of it is why [`ScaledSquaring`](@ref) and
[`NativePade`](@ref) have no dense-LAPACK dependency at all, so the one norm they take has to be
expressible as `sum` and `maximum`. Accelerator execution still depends on the array backend's support
for those reductions.

The two algorithms do not call `opnorm₁`: [`GeometricOptimizers.𝔄!`](@ref) takes the same reduction
with the column sums written into its scratch, of the balanced argument and of its two off-diagonal
blocks, and uses the values only to pick the balancing and the number of halvings
`s = ⌈log₂(‖X′‖₁/θ)⌉`. On a real `X` each value is `opnorm₁`'s to the bit; on a complex `X` the two
can differ in the last bit.

`opnorm₁` and `opnorm1` agree to a few `eps`, not bitwise: `opnorm1` accumulates each column
sequentially in at least `Float64`, whereas `sum` is pairwise and accumulates in `eltype(X)`. So a
difference of an ulp can at most shift `s` by one, and only for an argument that lands exactly on a
power of two.
"""
opnorm₁(X::AbstractMatrix) = isempty(X) ? zero(real(eltype(X))) :
                             maximum(sum(abs, X; dims = 1))

@doc raw"""
    𝔄(X, algorithm)

Compute ``\mathfrak{A}(X)`` with the requested [`AbstractExponentialAlgorithm`](@ref).

All algorithms compute the same function and differ only in accuracy at a large `X`, in cost, and in
which backends they run on. See [`AbstractExponentialAlgorithm`](@ref) for the comparison and
[`ScaledSquaring`](@ref), which is the default.

# Examples

The five agree wherever the unscaled series is still accurate, and only four of them agree beyond
that:

```jldoctest
using GeometricOptimizers
using GeometricOptimizers: 𝔄, ScaledSquaring, NativePade, AugmentedPade, TaylorSeries
import Random
Random.seed!(123)

X = randn(6, 6)

isapprox(𝔄(X, ScaledSquaring()), 𝔄(X, NativePade()); rtol = 1e-12) &&
    isapprox(𝔄(X, NativePade()), 𝔄(X, AugmentedPade()); rtol = 1e-12) &&
    isapprox(𝔄(X, ScaledSquaring()), 𝔄(X, TaylorSeries()); rtol = 1e-12)

# output

true
```
"""
𝔄(X::AbstractMatrix, ::TaylorSeries) = 𝔄(X)

@doc raw"""
    ScaledAlgorithm

The [`AbstractExponentialAlgorithm`](@ref)s built as a small-argument kernel inside scaling and
modified squaring, i.e. [`ScaledSquaring`](@ref) and [`NativePade`](@ref). They share the `θ` field
and the `𝔄!` method below, and differ only in their [`_scaled_kernel!`](@ref).
"""
const ScaledAlgorithm = Union{ScaledSquaring, NativePade}

# The arrays `𝔄!` writes into, for a call that has no `RetractionWorkspace`: the fields of that type
# that `algorithm` reads, fresh. Which they are is the kernel's business, so this is
# `_kernel_scratch` of `exponential_kernels.jl` at the algorithm's kernel.
function _𝔄_scratch(X::AbstractMatrix, algorithm::ScaledAlgorithm)
    _kernel_scratch(X, _kernel(algorithm))
end

function 𝔄(X::AbstractMatrix, algorithm::ScaledAlgorithm)
    𝔄!(_𝔄_scratch(X, algorithm), X, algorithm)
end

# The fields of a `RetractionWorkspace` that `𝔄!` reads for `algorithm`, for that type to build: the
# argument `X`, the result `𝔄X`, the column sums `colsum`, the number of temporaries from `s₁` on, and
# the `4n × 4n` matrix `augmented`. A field this does not name is not read. `ProjectedSkew` reads none,
# because its `_geodesic_matrix!` does not call `𝔄!`, and an algorithm with no method here reads only
# `X` and `𝔄X`, because its `𝔄!` copies the allocating answer in.
_𝔄_uses(::AbstractExponentialAlgorithm) = (X = true, 𝔄X = true)
_𝔄_uses(::ProjectedSkew) = (;)
_𝔄_uses(::ScaledSquaring) = (X = true, 𝔄X = true, colsum = true, temporaries = 3)
_𝔄_uses(::NativePade) = (X = true, 𝔄X = true, colsum = true, temporaries = 8)
_𝔄_uses(::TaylorSeries) = (X = true, 𝔄X = true, temporaries = 2)
_𝔄_uses(::AugmentedPade) = (X = true, 𝔄X = true, augmented = true)

# `opnorm₁` with the column sums written into `colsum`, a `1 × m` array, rather than a fresh one.
# On a real `X`, `sum!` and the `dims = 1` reduction of `opnorm₁` are the same reduction, so the two
# agree bit for bit, and with them the halving count. `colsum` has the element type of `X`, so on a
# complex `X` the sums are complex with a zero imaginary part, and the norm is the largest real part.
# There Base sums into a complex array in another order than into the real array of `opnorm₁`, the
# two can differ in the last bit, and at a norm on a threshold the halving count can shift by one, as
# the `opnorm₁` docstring says of `opnorm1`.
function _opnorm₁!(colsum::AbstractMatrix, X::AbstractMatrix)
    isempty(X) ? zero(real(eltype(X))) : maximum(real, sum!(abs, colsum, X))
end

# `X′ = D⁻¹XD` for `D = diag(𝕀, t𝕀)` with `n × n` blocks, written into `X′`, and `t`. `𝔄` is a power
# series, so `𝔄(X) = D𝔄(X′)D⁻¹`. A reduced argument is `[A/2 𝕀; C A/2]` with `‖C‖` quadratic in the
# lift, so its one-norm is at least one however small the lift and quadratic in it for a large one;
# `t ≈ √(‖C‖₁/‖𝕀‖₁)` gives the two off-diagonal blocks of `X′` the same norm, which is linear in the
# lift. `t` is rounded to a power of two, so that forming `X′` and undoing it round nothing while the
# entries stay normal; an entry pushed into the subnormal range by the division can still round. An
# argument of odd size, with a zero off-diagonal block, or with zero or nonfinite `t` is left as it
# is. Exactly one zero block has no positive equalizing factor; two zero blocks admit any such factor.
#
# The norm is the one-norm and is not a parameter. `θ` is calibrated in it, by the Newton--Schulz
# residual bound `‖𝕀 - q₆(Y)‖₁ ≤ 0.257` of `NativePade` and by the measured `θ` sweep of
# `ScaledSquaring`. The one-norm can be computed by reductions without scalar indexing (see the
# `opnorm₁` docstring). Choosing a different norm would change the sampled scaling counts and would
# need new accuracy and cost measurements.
function _balance_factor(colsum::AbstractMatrix, X::AbstractMatrix)
    T = real(eltype(X))
    m = size(X, 1)
    # the check `sum!` makes on the whole of `colsum`, made before the views of it below
    size(colsum) == (1, m) ||
        throw(DimensionMismatch("colsum has size $(size(colsum)), expected (1, $m)"))
    isodd(m) && return one(T)
    n = m ÷ 2
    @views a = _opnorm₁!(colsum[:, 1:n], X[1:n, (n + 1):m])
    @views b = _opnorm₁!(colsum[:, 1:n], X[(n + 1):m, 1:n])
    (iszero(a) || iszero(b)) && return one(T)
    # the difference of the logarithms, since `b / a` overflows or underflows where they are far apart
    t = exp2(round((log2(b) - log2(a)) / 2))
    isfinite(t) ? t : one(T)
end

# `X′ = D⁻¹XD` for the `t` that `_balance_factor` chose, written into `X′`. Separate from the choice
# of `t` so that `𝔄!` can rebuild `X′` from the unchanged `X` after the kernel has scaled it, without
# taking the two block norms a second time. `t = 1` is the untouched copy, which is the odd-sized,
# zero-block and non-finite-`t` case of `_balance_factor`.
function _apply_balance!(X′::AbstractMatrix, X::AbstractMatrix, t::Real)
    copyto!(X′, X)
    isone(t) && return X′
    n = size(X, 1) ÷ 2
    @views X′[1:n, (n + 1):end] .*= t
    @views X′[(n + 1):end, 1:n] ./= t
    X′
end

function _balance!(X′::AbstractMatrix, colsum::AbstractMatrix, X::AbstractMatrix)
    t = _balance_factor(colsum, X)
    _apply_balance!(X′, X, t)
    t
end

# `W ↦ DWD⁻¹`, the inverse of `_balance!`, in place.
function _unbalance!(W::AbstractMatrix, t::Real)
    isone(t) && return W
    n = size(W, 1) ÷ 2
    @views W[1:n, (n + 1):end] ./= t
    @views W[(n + 1):end, 1:n] .*= t
    W
end

# The shared scaling-and-recovery framework, at this algorithm's kernel and threshold, with the
# balancing every shipped algorithm uses. `_scaled_𝔄!` of `exponential_kernels.jl` is the one
# implementation; it returns the halving count beside the result, which only the benchmarks read.
function 𝔄!(scratch, X::AbstractMatrix, algorithm::ScaledAlgorithm)
    first(_scaled_𝔄!(scratch, X, _kernel(algorithm), algorithm.θ))
end

@doc raw"""
    _native_pade_polynomials(X, 𝕀)

Evaluate the degree-6 numerator ``p_6(X)`` and denominator ``q_6(X)`` used by [`NativePade`](@ref).
It allocates its result and scratch and calls `_native_pade_polynomials!`, which writes into
given arrays.

If ``P^{\exp}_7/Q^{\exp}_6`` is the ``[7/6]`` Padé approximant of the exponential, then

```math
p_6(z)=\frac{P^{\exp}_7(z)-Q^{\exp}_6(z)}{z},
\qquad
q_6(z)=Q^{\exp}_6(z),
```

so ``q_6(X)^{-1}p_6(X)`` agrees with ``\mathfrak{A}(X)`` through the ``X^{12}`` term.
The implementation shares ``X^2`` and ``X^4`` between the two polynomials and groups the remaining
terms to avoid forming every matrix power separately. `𝕀` must be the multiplicative identity with
the same size, element type, and backend as `X`.

This is an internal kernel; [`NativePade`](@ref) supplies scaling, applies the denominator, and undoes
the scaling with modified squaring.
"""
function _native_pade_polynomials(X::AbstractMatrix, 𝕀::AbstractMatrix)
    _native_pade_polynomials!(
        similar(X), similar(X), X, 𝕀, similar(X), similar(X), similar(X),
        similar(X))
end

# Each sum is one broadcast, and a broadcast of `a .+ b .+ c .+ d` adds left to right, as the sum of
# four arrays does; the products are the same products. So this is `p` and `q` as the closed
# expressions
#
#     p = 𝕀 + c₁X + X²(c₂𝕀 + c₃X) + X⁴(c₄𝕀 + c₅X + c₆X²)
#
# and its `q` counterpart write them, to the bit. `p` holds the `X⁴` product up to the last sum, which
# reads it, and `q` likewise.
function _native_pade_polynomials!(
        p, q, X::AbstractMatrix, 𝕀::AbstractMatrix, X², X⁴, inner,
        product)
    T = eltype(X)
    LinearAlgebra.mul!(X², X, X)
    LinearAlgebra.mul!(X⁴, X², X²)

    inner .= T(5 // 156) .* 𝕀 .+ T(1 // 858) .* X
    LinearAlgebra.mul!(product, X², inner)
    inner .= T(1 // 5720) .* 𝕀 .+ T(1 // 205920) .* X .+ T(1 // 8648640) .* X²
    LinearAlgebra.mul!(p, X⁴, inner)
    p .= 𝕀 .+ T(1 // 26) .* X .+ product .+ p

    inner .= T(5 // 52) .* 𝕀 .- T(5 // 429) .* X
    LinearAlgebra.mul!(product, X², inner)
    inner .= T(1 // 1144) .* 𝕀 .- T(1 // 25740) .* X .+ T(1 // 1235520) .* X²
    LinearAlgebra.mul!(q, X⁴, inner)
    q .= 𝕀 .- T(6 // 13) .* X .+ product .+ q

    p, q
end

function 𝔄(X::AbstractMatrix, ::AugmentedPade)
    # exp([X I; 0 0]) == [exp(X) 𝔄(X); 0 I], so Julia's Padé-based, scaling-and-squaring matrix
    # exponential, the most heavily exercised implementation available, returns `𝔄(X)` in the
    # upper-right block. Nothing delicate happens here, which is what makes this the reference.
    m = size(X, 1)
    T = eltype(X)
    augmented = [X one(X); zeros(T, m, m) zeros(T, m, m)]

    exp(augmented)[1:m, (m + 1):(2m)]
end

@doc raw"""
    𝔄!(ws, X, algorithm)

[`GeometricOptimizers.𝔄`](@ref)`(X, algorithm)` written into `ws.𝔄X`, and returned, with the
scratch of the [`RetractionWorkspace`](@ref) `ws` in place of fresh temporaries.

`X` is ``2n\times{}2n`` for the ``n`` that `ws` was built for, and is not one of the buffers the
algorithm writes; `ws.X` is the buffer meant for it. `ws` holds the scratch of `algorithm` if it was
built for `Geodesic(algorithm)` or for no retraction. Every step and every product is the one the
allocating method takes, in the same order, so the two agree bit for bit.

[`ScaledSquaring`](@ref), [`NativePade`](@ref) and [`TaylorSeries`](@ref) then allocate nothing,
with `mul!` and broadcasts only, so no scalar indexing either. [`AugmentedPade`](@ref) writes `X` into
the ``4n\times{}4n`` `ws.augmented`, whose identity and zero blocks were written when `ws` was built,
and calls `Base.exp` on it: it allocates what that `exp` allocates, and nothing besides. Any other
algorithm falls back to the allocating `𝔄` and copies the answer in.
"""
function 𝔄!(ws, X::AbstractMatrix, algorithm::AbstractExponentialAlgorithm)
    copyto!(ws.𝔄X, 𝔄(X, algorithm))
end

𝔄!(ws, X::AbstractMatrix, ::TaylorSeries) = _taylor_𝔄!(ws.𝔄X, X, ws.𝕀_small2, ws.s₁, ws.s₂)

function 𝔄!(ws, X::AbstractMatrix, ::AugmentedPade)
    @assert size(X) == size(ws.𝔄X)
    m = size(X, 1)
    @views begin
        ws.augmented[1:m, 1:m] .= X
        copyto!(ws.𝔄X, exp(ws.augmented)[1:m, (m + 1):(2m)])
    end
end

@doc raw"""
    𝔄(B̂, B̄)
    𝔄(B̂, B̄, algorithm)

Compute ``\mathfrak{A}(B', B'') := \sum_{n=1}^\infty \frac{1}{n!} ((B'')^TB')^{n-1}.``

This expression has the property ``\mathbb{I} +  B'\mathfrak{A}(B', B'')(B'')^T = \exp(B'(B'')^T).``

Note that the argument ``(B'')^TB'`` is only ``2n\times{}2n``, so this is where the cost of a
retraction is set by ``n`` rather than by ``N``.

# Examples

```jldoctest
using GeometricOptimizers
using GeometricOptimizers: 𝔄
import Random
Random.seed!(123)

B = rand(StiefelLieAlgHorMatrix, 10, 2)
B̂ = hcat(vcat(.5 * B.A, B.B), vcat(one(B.A), zero(B.B)))
B̄ = hcat(vcat(one(B.A), zero(B.B)), vcat(-.5 * B.A, -B.B))

one(B̂ * B̄') + B̂ * 𝔄(B̂, B̄) * B̄' ≈ exp(Matrix(B))

# output

true
```
"""
function 𝔄(B̂::AbstractMatrix, B̄::AbstractMatrix)
    𝔄(B̄' * B̂)
end

function 𝔄(B̂::AbstractMatrix, B̄::AbstractMatrix, algorithm::AbstractExponentialAlgorithm)
    𝔄(B̄' * B̂, algorithm)
end
