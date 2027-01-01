@doc raw"""
    AbstractExponentialAlgorithm

Supertype of the algorithms that [`Geodesic`](@ref) can use to evaluate the matrix exponential.

A horizontal lift factors as ``\bar{B} = B'(B'')^T`` into two ``N\times{}2n`` matrices. Since
``(B'(B'')^T)^k = B'X^{k-1}(B'')^T`` for ``X=(B'')^TB'``, substituting into the exponential series
gives

```math
\exp(B'(B'')^T) = \mathbb{I} + B'\,\mathfrak{A}((B'')^TB')\,(B'')^T,
\qquad
\mathfrak{A}(X) = \sum_{n=1}^\infty \frac{X^{n-1}}{n!},
```

Computing ``\mathfrak{A}(X)`` is therefore the central numerical task: it preserves the low-rank
factorization and reduces the matrix function from ``N\times{}N`` to ``2n\times{}2n``.
``\mathfrak{A}`` is the notation of this implementation and of [Brantner:2023](@cite); the
exponential-integrator literature writes the same function ``\varphi_1``
[hochbruck2010exponential; §2.1](@cite).

Four subtypes evaluate that ``2n\times{}2n`` function, while [`ProjectedSkew`](@ref) bypasses it and
exponentiates the lift in a basis of its range. All five target the same exponential map, so the
one-parameter subgroup property [`Geodesic`](@ref) relies on is a property of the map they
approximate, and each of them has it to its own accuracy and no further. They differ in their
approximation kernel, recovery strategy, numerical behaviour, cost, and backend requirements.

[`ScaledSquaring`](@ref) is the default, and the cheapest algorithm with no dense-LAPACK dependency.
Reach for another only if you need what it gives you: [`NativePade`](@ref) an independent direct
calculation, [`ProjectedSkew`](@ref) orthogonality that does not degrade with the size of the lift,
[`AugmentedPade`](@ref) a dense-CPU reference that delegates its numerics to `Base.exp`.
[`TaylorSeries`](@ref) is the unscaled series, kept as a baseline; it is not a usable retraction.

The [Exponential Algorithms](@ref) page derives all five, measures them against each other, and says
which to choose in [Choosing one](@ref). Its tables are recomputed on every documentation build, so
they, and not a figure quoted in a docstring, are what to trust.

A new one has to supply `𝔄(X::AbstractMatrix, ::NewAlgorithm)`; `geodesic` and everything above it
then follow. An algorithm that does not go through ``\mathfrak{A}`` at all, [`ProjectedSkew`](@ref)
is the one such, supplies `geodesic(::AbstractLieAlgHorMatrix, ::NewAlgorithm)` instead.

See [`GeometricOptimizers.𝔄`](@ref) for the implementations.
"""
abstract type AbstractExponentialAlgorithm end

@doc raw"""
    ScaledSquaring(θ = 0.5) <: AbstractExponentialAlgorithm

Evaluate ``\mathfrak{A}(X)`` by a Taylor kernel inside balancing, scaling and modified squaring.

The unscaled Taylor series is accurate only for small arguments. This algorithm:

1. balances ``X`` by a block similarity; see [Balancing the argument](@ref);
2. halves the balanced argument until its induced one-norm is at most `θ`;
3. evaluates the Taylor series and recovers the original value by modified squaring
   [skaflestad2009scaling](@cite).

`θ` must be positive and defaults to `0.5`. Smaller values add recovery steps; larger values can
increase cancellation in the kernel. Products, broadcasts and reductions preserve the array backend
and avoid scalar indexing. This is [`Geodesic`](@ref)'s default algorithm.

[2. Scaling and modified squaring](@ref) gives the recurrence, threshold measurements and error
analysis. [`NativePade`](@ref) uses the same framework with a Padé kernel.
"""
struct ScaledSquaring{T <: Real} <: AbstractExponentialAlgorithm
    θ::T

    function ScaledSquaring(θ::T = 0.5) where {T <: Real}
        @assert θ > zero(T) "the scaling threshold has to be positive, got $(θ)"
        new{T}(θ)
    end
end

@doc raw"""
    NativePade(θ = 0.5) <: AbstractExponentialAlgorithm

Evaluate ``\mathfrak{A}(X)`` with a ``[6/6]`` Padé kernel inside the same balancing, scaling and
modified-squaring framework as [`ScaledSquaring`](@ref).

Five fixed Newton–Schulz steps apply the Padé denominator using matrix products. The constructor
requires ``0 < θ \leq 1/2``: in the induced one-norm this gives an initial inverse residual below
`0.257`, whose fifth residual-squaring bound is below `Float64` round-off. Floating-point evaluation
adds rounding error. The algorithm avoids dense LAPACK and scalar indexing; accelerator support
depends on the backend's products and reductions.

[3. Padé approximation](@ref) derives the polynomials, residual bound and iteration count, and
[The kernel, the denominator and the balancing](@ref) compares the denominator implementations.
"""
struct NativePade{T <: Real} <: AbstractExponentialAlgorithm
    θ::T

    # `𝔄(X, ::NativePade)` runs a *fixed* five Newton--Schulz steps, and their residual `(𝕀 - q₆)³²`
    # is below round-off only while `θ` is small. `ScaledSquaring` takes any positive `θ` because it
    # sums its series to vanishing terms; this one does a fixed amount of work, so it refuses a large
    # `θ`. The docstring above derives the norm bound behind `1/2`.
    function NativePade(θ::T = 0.5) where {T <: Real}
        @assert zero(T) < θ ≤ 1 // 2 "the scaling threshold has to be in (0, 1/2], got $(θ)"
        new{T}(θ)
    end
end

# The constructors take `θ` and no type parameter, so the printed form has none.
Base.show(io::IO, alg::ScaledSquaring) = print(io, ScaledSquaring, "(", repr(alg.θ), ")")
Base.show(io::IO, alg::NativePade) = print(io, NativePade, "(", repr(alg.θ), ")")

@doc raw"""
    AugmentedPade <: AbstractExponentialAlgorithm

Evaluate ``\mathfrak{A}`` as a block of a larger *ordinary* exponential.

This is an independent dense-CPU reference for testing the direct implementations, not the normal
choice for a retraction.

```math
\exp\begin{pmatrix} X & \mathbb{I} \\ \mathbb{O} & \mathbb{O} \end{pmatrix}
= \begin{pmatrix} \exp(X) & \mathfrak{A}(X) \\ \mathbb{O} & \mathbb{I} \end{pmatrix}
```

so one call to `Base.exp` on a ``4n\times{}4n`` matrix returns ``\mathfrak{A}(X)`` in its upper-right
block. That hands the numerics to Julia's own dense matrix exponential, which uses a Padé-based
scaling-and-squaring algorithm [higham2005scaling, almohy2010new](@cite), at the cost of
exponentiating a matrix four times the size and discarding three quarters of it.

Its value is that it introduces no package-specific approximation, which is what makes it the
reference the other algorithms are measured against, both in the test suite and in every accuracy
table on the [Exponential Algorithms](@ref) page. Its accuracy is the same order as
[`ScaledSquaring`](@ref)'s; what it costs is the work it throws away.

!!! warning "CPU only"
    `Base.exp` on a dense matrix needs LAPACK. [`ScaledSquaring`](@ref) and [`NativePade`](@ref)
    avoid that dependency, subject to backend support for their matrix operations.

See [4. `AugmentedPade`](@ref) for the measurements and
[`AbstractExponentialAlgorithm`](@ref) for the alternatives.
"""
struct AugmentedPade <: AbstractExponentialAlgorithm end

@doc raw"""
    ProjectedSkew <: AbstractExponentialAlgorithm

Exponentiate the lift in a basis of its own range, where it is a small *skew-symmetric* matrix.

``\bar{B}`` is skew-symmetric of rank at most ``2n``, so its range and its row space coincide and a
thin QR of ``B'`` gives an ``N\times{}2n`` orthonormal `Q` with ``\bar{B} = QMQ^T`` for
``M = Q^T\bar{B}Q`` skew-symmetric and ``2n\times{}2n``. Then

```math
\exp(\bar{B}) = \mathbb{I} + Q\left(\exp(M) - \mathbb{I}\right)Q^T,
```

and ``\exp(M)`` is formed from an eigendecomposition: ``iM`` is Hermitian for real skew ``M``, so
``M = -iV\Lambda{}V^*`` and ``\exp(M) = \Re\left(V e^{-i\Lambda} V^*\right)``, which is orthogonal by
construction rather than by cancellation.

This is the only algorithm whose `check` does not degrade with the size of the lift, because its
orthogonality is structural, it comes from the eigenvector matrix, not from the accuracy of a series.
The gap is widest in `Float32`, where the other four climb into the ``10^{-5}``s while this one stays
in the ``10^{-6}``s from one end of the norm sweep to the other.

The trade is the forward error against `exp(Matrix(B))`, the largest of the four at all but the very
largest lifts, and a QR plus an eigendecomposition instead of matrix products. Choose it when staying
on the manifold matters more than agreeing with the exponential to the last bit, a long `Float32`
run, for instance, where `check` accumulates over thousands of steps.

!!! warning "Needs the backend's `qr` and `eigen`"
    Every step runs on the lift's own backend, so the backend has to supply a `qr` and an `eigen`
    of a `Hermitian` matrix for its dense arrays. LAPACK does on the host, and CUDA.jl provides
    both through cuSOLVER, which this package does not test. Metal and JLArrays supply neither,
    and there the call raises inside `qr`.
    [`ScaledSquaring`](@ref) needs matrix products only, and [`NativePade`](@ref) a solve besides.

See [5. `ProjectedSkew`](@ref) for the measurements and
[`AbstractExponentialAlgorithm`](@ref) for the alternatives.
"""
struct ProjectedSkew <: AbstractExponentialAlgorithm end

@doc raw"""
    TaylorSeries <: AbstractExponentialAlgorithm

Sum the series for ``\mathfrak{A}`` directly, without scaling. **This is not a usable retraction.**

It is kept so that the working algorithms have a baseline to be compared against, in the test suite
and in the manual. The series is summed on ``X = (B'')^TB'``, and that reduced matrix is far from normal: its
norm is quadratic in ``\|\bar{B}\|_2`` where its spectral radius is exactly ``\|\bar{B}\|_2``. On such
an argument the terms cancel, so stopping when a *term* falls below `eps` leaves an error of size
``\varepsilon\max_m\|S_m\|`` rather than ``\varepsilon\|\mathfrak{A}(X)\|``, where ``S_m`` are the
partial sums. By ``\|\bar{B}\| \approx 79`` the partial sums exceed the result by twenty orders of
magnitude and the "retracted" point is not on the Stiefel manifold in any sense; by ``\|\bar{B}\|
\approx 770`` the summation has overflowed.

The failure is *silent*: nothing reports that the result is off the manifold. [`check`](@ref) is what
detects it, and no optimizer in this package calls it during a run. Making the termination test
relative to the partial sum instead of absolute changes none of it: the loss is in the cancellation,
not in when the summation stops.

Use [`ScaledSquaring`](@ref), which fixes this and is also the cheaper of the two, because the scaled
series converges in a handful of terms where the unscaled one grinds through hundreds.

[1. Direct Taylor series](@ref) derives the failure and tabulates it over the whole norm sweep. See
[`AbstractExponentialAlgorithm`](@ref) for the alternatives.
"""
struct TaylorSeries <: AbstractExponentialAlgorithm end
