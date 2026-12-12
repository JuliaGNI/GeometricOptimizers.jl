```@meta
CurrentModule = GeometricOptimizers
```

# Exponential Algorithms

[`Geodesic`](@ref) is the exponential map, and evaluating a matrix exponential is a numerical
problem rather than a formula one writes down. Since 0.2.0 the retraction therefore carries an
*algorithm* saying how that exponential is evaluated, and there are five of them. They compute the
same map. They differ in accuracy at a large step, in cost, and in which backends they run on.

This page addresses that numerical problem: why the exponential needs an algorithm at all, the two
independent choices any such algorithm makes, what each of the five does, what they measure, and
which one to reach for. The retractions themselves, what they are, and how [`Cayley`](@ref) and
[`Geodesic`](@ref) differ as maps, are on the [Retractions](@ref) page, and the optimizer that uses
them on [Optimization on Homogeneous Spaces](@ref).

## The exponential needs an algorithm

### The notation this page uses

Everything below is stated in the notation of
[Both retractions factor the lift](@ref) on the [Retractions](@ref) page, which is where it is
derived. Briefly:

- ``\bar{B} \in \mathbb{R}^{N\times{}N}`` is the **horizontal lift**, a skew-symmetric matrix of rank
  at most ``2n`` (see [`StiefelLieAlgHorMatrix`](@ref) and [`GrassmannLieAlgHorMatrix`](@ref)). Its
  free entries are the dimension of the manifold, which is a different count. It is the direction an
  [`OptimizerMethod`](@ref) produces and the argument the
  retraction is applied to.
- ``B'`` and ``B''`` are the two ``N\times{}2n`` **thin factors** of that lift, so that
  ``\bar{B} = B'(B'')^T``. [`lift_factors`](@ref) returns them; for the Stiefel manifold they are
  the two matrices in
  ```math
  \begin{bmatrix} A & -B^T \\ B & \mathbb{O} \end{bmatrix}
  = \underbrace{\begin{bmatrix} \tfrac{1}{2}A & \mathbb{I} \\ B & \mathbb{O} \end{bmatrix}}_{B'}
    \underbrace{\begin{bmatrix} \mathbb{I} & \mathbb{O} \\ \tfrac{1}{2}A & -B^T \end{bmatrix}}_{(B'')^T},
  ```
  and for a [`GrassmannLieAlgHorMatrix`](@ref) the same expression with ``A \equiv \mathbb{O}``.
- ``X := (B'')^TB' \in \mathbb{R}^{2n\times{}2n}`` is the **reduced matrix**. It is small even when
  ``N`` is large, and it is the argument every matrix function on this page is evaluated on.
- ``\|M\|_1`` is the **one-norm**, the matrix norm induced by the vector one-norm, which for a matrix
  is its largest absolute column sum,
  ```math
  \|M\|_1 = \max_j \sum_i |M_{ij}|.
  ```
  It is submultiplicative, it is the norm every scaling decision on this page is taken in, and it is
  computed without a factorization or a scalar index: see
  [`GeometricOptimizers.opnorm₁`](@ref), which takes it as a `sum` and a `maximum`. ``\|M\|_2`` is
  the spectral norm and ``\rho(M)`` the spectral radius, and neither is computed by any algorithm
  here; they appear in the analysis only.
- Unsubscripted matrix norms in numerical error and orthogonality measurements are the
  *Frobenius norm*, ``\|M\|_F = (\sum_{i,j}|M_{ij}|^2)^{1/2}``, as returned by `norm(M)`.

### The reduction

The geodesic requires ``\exp(\bar{B})``, but forming and exponentiating the full ``N\times{}N`` lift
would throw away its low-rank structure. Writing ``\bar{B}=B'(B'')^T`` and
``X=(B'')^TB'`` gives, for every ``k\geq 1``,

```math
\left(B'(B'')^T\right)^k = B'X^{k-1}(B'')^T.
```

Substitution into the exponential series therefore gives the exact identity

```math
\exp\left(B'(B'')^T\right) = \mathbb{I} + B'\,\mathfrak{A}(X)\,(B'')^T,
\qquad
\mathfrak{A}(X) = \sum_{k=1}^\infty \frac{X^{k-1}}{k!},
```

so **computing ``\mathfrak{A}(X)`` is the central numerical task**: once it is available, the
``N\times{}N`` exponential is assembled using only the two thin factors, and the only matrix function
evaluated anywhere is ``\mathfrak{A}`` on a ``2n\times{}2n`` argument.[^1] That is what preserves the
cost advantage when ``n\ll N``, and it is why this page is about ``\mathfrak{A}`` throughout rather
than about ``\exp``.

There are two separate algorithmic choices to make in evaluating it:

1. how to approximate ``\mathfrak{A}`` at a **small** argument, the *kernel*; and
2. whether to **scale** a large argument down and recover the original value afterwards, the
   *recovery*.

Taylor and Padé are kernels. Scaling and modified squaring is a framework around a kernel, not a
competing approximation, so the two choices are independent. Classical dense matrix-exponential
routines normally combine a Padé kernel with scaling and squaring
[higham2005scaling, almohy2010new](@cite); Taylor kernels can also be effective when scaling keeps
the argument small [skaflestad2009scaling](@cite).

All five algorithms in this package are:

| Package algorithm | Object evaluated | Kernel | Recovery | Backend |
|---|---|---|---|---|
| [`TaylorSeries`](@ref) | ``\mathfrak{A}(X)`` | Taylor series | none | matrix products and reductions |
| [`ScaledSquaring`](@ref) | ``\mathfrak{A}(X)`` | Taylor series | low-rank modified squaring | matrix products and reductions |
| [`NativePade`](@ref) | ``\mathfrak{A}(X)`` | degree-6 Padé | low-rank modified squaring | matrix products and reductions |
| [`AugmentedPade`](@ref) | ``\mathfrak{A}(X)`` as a block of a ``4n\times{}4n`` exponential | delegated to `Base.exp` | delegated to `Base.exp` | CPU (dense LAPACK) |
| [`ProjectedSkew`](@ref) | ``\exp(M)`` for the ``2n\times{}2n`` skew ``M = Q^T\bar{B}Q`` | eigendecomposition | none | the backend's `qr` and `eigen` (LAPACK, cuSOLVER) |

Note that the two algorithms a reader is most likely to reach for, [`ScaledSquaring`](@ref) and
[`NativePade`](@ref), differ **only in the kernel column**. Both scale the argument down and both
recover it with the same modified-squaring recurrence; the names are historical and unfortunate in
this respect, since `NativePade` scales and squares exactly as much as `ScaledSquaring` does.

The Backend column says what the algorithm needs, not what it is known to run on. The first three
require only matrix products and reductions, so whether they run on a particular accelerator depends
on that backend's support for those operations. [`AugmentedPade`](@ref) calls `Base.exp` on a dense
matrix, which needs dense LAPACK, so it is CPU-only. [`ProjectedSkew`](@ref) is not: it needs a `qr`
and a `Hermitian` `eigen` *from the backend the lift lives on*, which LAPACK supplies on the host
and cuSOLVER supplies through CUDA.jl, untested here, while Metal and JLArrays supply neither. The
requirement is a factorization, not a host.

[`Geodesic`](@ref) makes the choice visible:

```julia
Geodesic(ScaledSquaring())   # the default, and `Geodesic()`
Geodesic(NativePade())
Geodesic(AugmentedPade())    # the dense-CPU reference
Geodesic(ProjectedSkew())
Geodesic(TaylorSeries())     # the pre-0.2.0 behaviour; not a usable retraction
```

All five approximate the same exponential map, whose exact values satisfy the one-parameter subgroup
identity. Floating-point results satisfy it only approximately. Two of the five are not ordinary choices, and both are documented here for a reason beyond
being constructible:

- [`TaylorSeries`](@ref) is the **small-argument kernel that [`ScaledSquaring`](@ref) uses**. The
  section on it is not a deprecation notice but the case for scaling: it is what the kernel does when
  the argument is *not* small, and therefore what the framework of the next section exists to
  prevent.
- [`AugmentedPade`](@ref) is the route that hands ``\mathfrak{A}`` to a **native LAPACK exponential**
  via one embedding. That route is available if wanted, and is strongly discouraged: it exponentiates
  a matrix four times the size needed, discards three quarters of the result, and gives up the
  backend portability of the direct algorithms for no gain in accuracy.

[^1]: In the exponential-integrator literature ``\mathfrak{A}`` is written ``\varphi_1``, the first of
      the ``\varphi``-functions ``\varphi_{k+1}(z) = (\varphi_k(z) - 1/k!)/z`` with
      ``\varphi_0 = \exp`` [hochbruck2010exponential; §2.1](@cite), and its closed form is
      ``\varphi_1(X) = (\exp(X) - \mathbb{I})X^{-1}``. That form is only valid at an invertible ``X``,
      while the series above is not, so this page uses ``\mathfrak{A}`` and the series, which is also
      the notation of the implementation and of
      [Brantner:2023](@cite). The names of the recovery formulas in
      [skaflestad2009scaling](@cite) refer to the ``\varphi``-functions, and that is the only place the
      correspondence is needed here.

```@setup retractions
using GeometricOptimizers
using GeometricOptimizers: geodesic, cayley, check, ScaledSquaring, NativePade, AugmentedPade, ProjectedSkew, TaylorSeries
using GeometricOptimizers: lift_factors, 𝔄, _native_pade_polynomials, unit_matrix, opnorm₁,
                           _balance!
using LinearAlgebra: BLAS, LAPACK, norm, eigvals, opnorm
using Markdown
using Printf
import Random
include(joinpath(@__DIR__, "..", "..", "benchmarks", "ExponentialBenchmarks.jl"))
const EB = ExponentialBenchmarks

# A `Markdown.MD` rather than a string: Documenter renders it as a table instead of as the code
# block a printed string would give.
function table(header, rows)
    io = IOBuffer()
    println(io, "| ", join(header, " | "), " |")
    println(io, "|", repeat("---|", length(header)))
    for row in rows
        println(io, "| ", join(row, " | "), " |")
    end
    Markdown.parse(String(take!(io)))
end

# `TaylorSeries` overflows at the top of the sweep, so both formatters have to survive a `NaN` and
# an `Inf`, a bare `@sprintf` of one is fine, but the guard makes the intent explicit.
sci(x) = isfinite(x) ? (@sprintf "%.2e" x) : string(x)
fixed(x) = isfinite(x) ? (@sprintf "%.2f" x) : string(x)

"""
A sweep of horizontal lifts of increasing norm, all drawn from the same seed, the same eight
`scripts/retraction_accuracy.jl` sweeps, so that every table on this page agrees row for row.
"""
function sweep(T)
    EB.lift_sweep(T)
end

lifts = sweep(Float64)
```

## 1. Direct Taylor series

[`TaylorSeries`](@ref) evaluates ``\mathfrak{A}`` directly from its defining series, without scaling,
and stops when a term falls below `eps`. The series converges for every matrix, but convergence alone
does not guarantee an accurate floating-point sum.

### Why the reduced argument is the hard case

The reduction of the previous section bought a small matrix, and it did so at a price: ``X`` is a
considerably worse argument for a power series than ``\bar{B}`` is. Two facts about the pair say why,
and both are short enough to derive here, because everything the rest of the page does about scaling
follows from them.

#### ``X`` and ``\bar{B}`` have the same nonzero eigenvalues

This is the standard fact that ``MK`` and ``KM`` share their nonzero spectrum
[horn2012matrix](@cite), applied to ``\bar{B} = B'(B'')^T`` and ``X = (B'')^TB'``. In one direction, if
``\bar{B}v = \lambda{}v`` with ``\lambda\neq0``, put ``w := (B'')^Tv``; then

```math
Xw = (B'')^TB'(B'')^Tv = (B'')^T\bar{B}v = \lambda\,(B'')^Tv = \lambda{}w,
```

and ``w\neq0`` because ``B'w = \bar{B}v = \lambda{}v \neq 0``. In the other, if ``Xw = \lambda{}w``
with ``\lambda\neq0``, put ``v := B'w``; then
``\bar{B}v = B'(B'')^TB'w = B'Xw = \lambda{}v``, and ``v\neq0`` because
``(B'')^Tv = Xw = \lambda{}w \neq 0``. Write ``G := (B'')^T`` and ``F := B'`` for the two maps the
constructions use. They are not inverse to each other: ``FG = \bar{B}`` and ``GF = X``, so on the
``\lambda`` eigenspaces each composition is multiplication by ``\lambda``. For ``\lambda\neq0`` that
makes ``F/\lambda`` a two-sided inverse of ``G`` between those two eigenspaces, so the eigenspaces
have the same dimension and the nonzero eigenvalues agree with their multiplicities. Since ``X`` is ``2n\times{}2n`` and ``\bar{B}`` has rank at most ``2n``, that is
the entire spectrum of both, apart from the zeros ``\bar{B}`` carries on its null space.

That pins the spectral radius exactly. ``\bar{B}`` is real skew-symmetric and therefore **normal**,
``\bar{B}^T\bar{B} = -\bar{B}^2 = \bar{B}\bar{B}^T``, so its singular values are the moduli of its
eigenvalues and its spectral radius *is* its two-norm. Writing ``\rho`` for the **spectral radius**,
``\rho(X) := \max_i|\lambda_i(X)|``, the paragraph above gives an equality rather than an estimate:

```math
\rho(X) = \rho(\bar{B}) = \|\bar{B}\|_2.
```

#### The norm of ``X`` is *quadratic* in the norm of ``\bar{B}``

Multiplying out the two thin factors of [The notation this page uses](@ref) gives ``X`` in closed
form:

```math
X = (B'')^TB'
= \begin{bmatrix} \mathbb{I} & \mathbb{O} \\ \tfrac{1}{2}A & -B^T \end{bmatrix}
  \begin{bmatrix} \tfrac{1}{2}A & \mathbb{I} \\ B & \mathbb{O} \end{bmatrix}
= \begin{bmatrix}
    \tfrac{1}{2}A & \mathbb{I} \\
    \tfrac{1}{4}A^2 - B^TB & \tfrac{1}{2}A
  \end{bmatrix}.
```

Every block is linear in the entries of the lift except the lower-left one, which is quadratic.
Replacing ``(A, B)`` by ``(tA, tB)`` therefore multiplies ``\bar{B}`` by ``t`` and that block by
``t^2``, so ``\|X\|`` grows like ``\|\bar{B}\|_2^2``. The constant depends on how the lift's weight is
split between its two blocks, and the two pure cases bracket it:

- with ``B = \mathbb{O}`` the block is ``\tfrac{1}{4}A^2`` and ``\|\bar{B}\|_2 = \|A\|_2``, so
  ``\|X\|_2 \to \tfrac{1}{4}\|\bar{B}\|_2^2``;
- with ``A = \mathbb{O}``, which is every [`GrassmannLieAlgHorMatrix`](@ref), it is ``-B^TB`` and
  ``\|\bar{B}\|_2 = \|B\|_2``, so ``\|X\|_2 \to \|\bar{B}\|_2^2``.

A lift with a full ``B`` block sits at the top of that range, ``B`` being ``(N-n)\times{}n`` against
``A``'s ``n\times{}n``. Both claims are cheap to check, so the sweep checks them, ``\rho(X)`` against
``\|\bar{B}\|_2`` column by column, the eigenvalues themselves against each other, and the quadratic
ratio:

```@example retractions
# The 2n eigenvalues of B̄ of largest modulus, in the same order as `eigvals(X)`: the rest are the
# zeros on its null space.
byᵢₘ(λs) = sort(λs, by = λ -> (imag(λ), real(λ)))
top(λs, k) = byᵢₘ(λs[partialsortperm(abs.(λs), 1:k, rev = true)])

rows = map(lifts) do B
    B′, B′′ = lift_factors(B)
    X = B′′' * B′
    λX = byᵢₘ(eigvals(X))
    λB = top(eigvals(Matrix(B)), length(λX))
    nrm = opnorm(Matrix(B), 2)
    [fixed(nrm), fixed(maximum(abs, λX)), sci(maximum(abs, λX - λB)),
     sci(opnorm₁(X)), fixed(opnorm(X, 2) / nrm^2)]
end

table(["‖B̄‖₂", "ρ(X)", "‖λ(X) − λ(B̄)‖∞", "‖X‖₁", "‖X‖₂/‖B̄‖₂²"], rows)
```

The first two columns are the same number to every digit printed, the equality above, and the third
says the whole spectrum agrees and not just its largest modulus. The last column is the quadratic
constant, and from the second row on it sits at the ``B``-dominant end of ``[\tfrac{1}{4}, 1]``, as it
should for a lift whose ``B`` block is the larger one. The first row is the one place the asymptotic
statement does not apply: ``X`` carries an identity block, so ``\|X\| \geq 1`` however small the lift
is, and a quadratic in ``\|\bar{B}\|_2`` cannot describe a lift of norm ``0.44``. The series itself
needs no help there, but a rule that reads the size of the argument off ``\|X\|_1`` sees a norm of one
at every lift an optimizer takes; [Balancing the argument](@ref) is what removes both that floor and
the quadratic growth.

#### Why that combination is bad for a power series

The two facts together are the difficulty. ``X`` carries the spectrum of a normal matrix while its
norm is the *square* of that spectrum's radius, so

```math
\frac{\rho(X)}{\|X\|_2} \approx \frac{1}{\|\bar{B}\|_2} \longrightarrow 0
\qquad\text{as}\qquad
\|\bar{B}\|_2 \to \infty:
```

the reduction takes a normal matrix and returns one that is as far from normal as its size allows.
That is the sense in which this page and the docstrings call ``X`` "strongly non-normal". The label
matters less than its consequence, which is the subject of [trefethen2005spectra](@cite): for a
non-normal matrix the transient behaviour of powers and of the exponential is governed by the norm
while the asymptotics are governed by the spectrum, and the gap between the two can be arbitrarily
large.

A truncated power series is precisely what that gap breaks. The kernel forms the partial sums

```math
S_m := \sum_{k=1}^{m}\frac{X^{k-1}}{k!},
\qquad m = 1, 2, \ldots, M,
```

and returns ``S_M``, where ``M`` is the first index at which a term falls below `eps`. The individual
terms are sized by ``\|X\|``, while the limit ``\mathfrak{A}(X)`` is of moderate size because it is
sized by the spectrum. The sequence ``S_1, S_2, \ldots, S_M`` therefore *rises to a peak* and cancels
back down to its limit. Rounding error is committed at the scale of the largest partial sum and
survives into an answer of size ``\|\mathfrak{A}(X)\|``, so the decimal digits lost to that
cancellation are about

```math
\text{digits lost} \approx \log_{10}
\frac{\max_{1\leq m\leq M}\|S_m\|}{\|\mathfrak{A}(X)\|}.
```

The maximum is over the finite sequence of partial sums actually formed. The ratio compares its
peak with the limit. A small norm controls the terms and limits cancellation; normality alone does
not provide a small-argument bound. The denominator is approximated independently by
[`AugmentedPade`](@ref), rather than by the computed ``S_M`` whose accuracy is being measured.

Summing the series exactly as [`𝔄`](@ref) does, the same recurrence, the same termination test, and
recording the peak on the way:

```@example retractions
"""
The peak of the partial sums against the value they converge to. The recurrence divides before it
multiplies, as the kernel's does, so no *term* overflows where the sum itself does not.
"""
function cancellation(X)
    term = unit_matrix(X)               # k = 1, i.e. X⁰/1!
    S = copy(term)
    peak = norm(S)
    k = 1
    while norm(term) > eps(eltype(X))
        k += 1
        term = term * X / k             # Xᵏ⁻¹/k!
        S = S + term
        peak = max(peak, norm(S))
    end
    (; terms = k, peak = peak, computed = norm(S))
end

rows = map(lifts) do B
    B′, B′′ = lift_factors(B)
    X = B′′' * B′
    c = cancellation(X)
    reference = 𝔄(X, AugmentedPade())
    [fixed(norm(Matrix(B))), string(c.terms), sci(c.peak), fixed(norm(reference)),
     fixed(log10(c.peak / norm(reference))),
     sci(norm(𝔄(X, TaylorSeries()) - reference) / norm(reference))]
end

table(["‖B̄‖", "terms", "peak ‖Sₘ‖", "‖𝔄(X)‖", "digits lost", "relative error"], rows)
```

The estimate and the measurement track each other: at the fourth lift about eight and a half digits
are predicted lost and the computed series is wrong in the eighth, while by the fifth the predicted loss
passes the sixteen digits `Float64` has and the relative error is above one, no correct digits at all,
rather than a lost digit or two. The number of terms is the number of chances to accumulate that loss,
and it grows with the lift. The termination test cannot see any of it: a *term* below `eps` bounds the
**truncation** error, and what has gone wrong is the **rounding** error, which is of size
``\varepsilon\cdot\max_m\|S_m\|`` where the test is calibrated for
``\varepsilon\cdot\|\mathfrak{A}(X)\|``. That the two coincide at a small argument is the entire reason
the kernel is usable there and nowhere else.

That the direct series is not a method for the matrix exponential has been known since
[moler1978nineteen](@cite), restated with twenty-five more years of evidence in
[moler2003nineteen](@cite). What is specific here is the direction of the effect: the factorisation
that made the problem cheap also made its argument *worse* than the matrix one started with, so this
package meets the failure earlier than a dense implementation would.

What that forward error does to the retraction is the number an optimizer actually cares about.
`check(geodesic(B, TaylorSeries()))`, i.e. ``\|Y^TY - \mathbb{I}\|`` of the retracted point, over the
same sweep:

```@example retractions
table(["‖B̄‖", "`check`"],
      [[fixed(norm(Matrix(B))), sci(check(geodesic(B, TaylorSeries())))] for B in lifts])
```

By ``\|\bar{B}\| \approx 79`` the "retracted" point is not on the Stiefel manifold in any sense, and
at the top of the sweep the series has overflowed outright. The [`Cayley`](@ref) and
[`ScaledSquaring`](@ref) columns of the same sweep, for comparison, are in
[Staying on the manifold](@ref) below and stay at round-off throughout.

!!! danger "This is not a usable retraction"
    `TaylorSeries` is retained as a regression baseline for the pre-0.2.0 implementation, the
    behaviour of every release up to 0.2.0, and of the algorithm as published in earlier versions of
    [Brantner:2023](@cite). It can silently lose orthogonality for large lifts. Do not
    select it for optimization. Its role in the current package is as the small-argument kernel of
    [`ScaledSquaring`](@ref), where the argument it is handed is guaranteed small.

Two things about the failure are worth recording rather than merely deprecating. First, it is
*silent*: an optimizer using it takes a step, gets a matrix back, and nothing anywhere reports that
the matrix is no longer on the manifold. No optimizer in this package currently verifies that a
retracted point is still on its manifold, which is a gap rather than a decision, see
[#76](https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/76). Second, the obvious first fix does
not work: making the termination test relative to the partial sum rather than absolute was measured to
change *none* of the numbers above, at any lift norm, for the reason the displayed ratio gives. The
loss is in the cancellation inside the sum, not in the point at which the summation stops. Making the
argument small is what helps, and that is the next section.

## 2. Scaling and modified squaring

The previous section blames the size of the argument, so the remedy is to evaluate the kernel
somewhere else. Scaling and squaring computes a matrix function at ``X/2^s`` and then reconstructs its
value at ``X``, for ``\exp`` by repeated squaring, ``\exp(X) = (\exp(X/2^s))^{2^s}``. For
``\mathfrak{A}`` the recovery formula is not squaring but a *modified* squaring
[skaflestad2009scaling](@cite), and it is worth deriving because it is the one step of these
algorithms that has no counterpart in the classical dense routine.

### The doubling identity for ``\mathfrak{A}``

Everything follows from one identity. From ``\exp(2Y) - \mathbb{I} = (\exp(Y) -
\mathbb{I})(\exp(Y) + \mathbb{I})`` and ``\exp(Y) = \mathbb{I} + Y\mathfrak{A}(Y)``,

```math
\mathfrak{A}(2Y)
= \frac{\exp(2Y) - \mathbb{I}}{2Y}
= \mathfrak{A}(Y)\,\frac{\exp(Y) + \mathbb{I}}{2}
= \mathfrak{A}(Y)\,\frac{2\mathbb{I} + Y\mathfrak{A}(Y)}{2},
```

that is

```math
\mathfrak{A}(2Y) = \mathfrak{A}(Y) + \tfrac{1}{2}Y\mathfrak{A}(Y)^2.
```

The middle step divides by ``Y``, but the two ends do not: both sides are power series in ``Y``, so
the identity holds as an identity of power series and therefore at every ``Y``, singular or not. It is
an **exact algebraic identity, not an approximation**, the ``\mathfrak{A}`` case of the modified
squaring of [skaflestad2009scaling](@cite).

Now put

```math
W_k := \frac{\mathfrak{A}(X/2^k)}{2^k},
```

which is the object both algorithms below actually carry: not ``\mathfrak{A}`` of anything, but
``\mathfrak{A}`` at the ``k``-times-halved argument, divided by ``2^k``. That scaling is what makes
the recovery step clean. Applying the doubling identity at ``Y = X/2^k`` gives

```math
W_{k-1}
= \frac{\mathfrak{A}(X/2^{k-1})}{2^{k-1}}
= \frac{1}{2^{k-1}}\left(\mathfrak{A}(Y) + \tfrac{1}{2}Y\mathfrak{A}(Y)^2\right)
= 2W_k + W_kXW_k,
```

where the last equality uses ``Y = X/2^k`` to turn ``Y\mathfrak{A}(Y)^2/2^k`` into ``W_kXW_k``. So one
recovery step is one application of

```math
W \longleftarrow 2W + WXW,
```

at ``2n\times{}2n``, with the **original** ``X`` and not the scaled one. Starting from ``W_s`` and
applying it ``s`` times lands on ``W_0 = \mathfrak{A}(X)``, which is what was wanted.[^2]

### Balancing the argument

The number of halvings has to be read off the argument without an eigendecomposition, so it is read
off a norm, and [Why the reduced argument is the hard case](@ref) showed that the one-norm of ``X``
is a poor guide to its spectrum in two separate ways. Write the reduced matrix in the block form
derived there,

```math
X = \begin{bmatrix} \tfrac{1}{2}A & \mathbb{I} \\ C & \tfrac{1}{2}A \end{bmatrix},
\qquad
C := \tfrac{1}{4}A^2 - B^TB .
```

The upper-right block is an identity, so ``\|X\|_1 \geq 1`` however small the lift is, while
``\rho(X) = \|\bar{B}\|_2`` goes to zero with it. The lower-left block ``C`` is quadratic in the
lift, so for a large lift ``\|X\|_1`` grows like ``\|\bar{B}\|_2^2`` where ``\rho(X)`` grows like
``\|\bar{B}\|_2``. Both effects sit in the two off-diagonal blocks, and both disappear under a
similarity that the series does not notice. For any invertible ``D``, every power satisfies
``(D^{-1}XD)^k = D^{-1}X^kD``, so

```math
\mathfrak{A}(D^{-1}XD) = D^{-1}\mathfrak{A}(X)D.
```

With ``D = \operatorname{diag}(\mathbb{I}, t\mathbb{I})`` in the block form of ``X``,

```math
X' = D^{-1}XD = \begin{bmatrix}
    \tfrac{1}{2}A & t\,\mathbb{I} \\
    \tfrac{1}{t}\left(\tfrac{1}{4}A^2 - B^TB\right) & \tfrac{1}{2}A
  \end{bmatrix},
```

and ``t = \|C\|_1^{1/2}`` gives both off-diagonal blocks the one-norm ``\|C\|_1^{1/2}``, which is
linear in ``\|\bar{B}\|_2`` rather than quadratic. The norm used for scaling is the
one-norm of [The notation this page uses](@ref), the largest absolute column sum, which is what
``\|\cdot\|_1`` means throughout. ``X'`` has the spectrum of ``X``, so
``\rho(X') = \|\bar{B}\|_2`` still; only the norm that the halving count reads has changed. Both
scaled algorithms therefore run on ``X'`` and return ``D\mathfrak{A}(X')D^{-1}``.

!!! note "Why only the one-norm"
    The balancing factor ``t`` and the halving count ``s`` are both read off one-norms, and the
    norm is fixed for three reasons.

    1. **``\theta`` is calibrated in it.** The bound ``\|\mathbb{I} - q_6(Y)\|_1 < 0.257`` at
       ``\|Y\|_1 \leq 1/2``, which fixes the five Newton–Schulz steps of [`NativePade`](@ref) and its
       restriction ``\theta \leq 1/2``, is a one-norm bound; see
       [Applying the denominator without a matrix solve](@ref). The default ``\theta = 1/2`` of
       [`ScaledSquaring`](@ref) was measured in it too; see [Sensitivity to the threshold `θ`](@ref).
       Under another norm the same ``\theta`` would select different halving counts, so ``\theta``
       and these bounds would have to be derived and measured again.
    2. **It is cheap on every backend.** It is a column sum of absolute values and a maximum, two
       reductions with no factorization and no scalar indexing
       ([`GeometricOptimizers.opnorm₁`](@ref)). The two-norm, the norm the analysis on this page
       is about, would need a singular value decomposition or an iteration.
    3. **It is the convention.** Julia's dense `exp` also reads its Padé degree and its number of
       squarings off the one-norm of its (balanced) argument.

    The Frobenius and the infinity norm are as cheap. Like the one-norm, each bounds ``\rho(X)``
    from above, and neither is closer to it for every ``X``. Choosing one of them would change the
    calibration without a gain.

The implementation does not assume the block structure. It takes ``a`` and ``b`` as the one-norms of
the upper-right and the lower-left ``n\times{}n`` block of whatever argument it is handed, and ``t``
as the power of two nearest ``\sqrt{b/a}``, computed from ``\log_2 b - \log_2 a`` so that a quotient
of far-apart norms cannot overflow. Rounding to a power of two costs at most a factor ``\sqrt{2}`` in
each block norm. Multiplication or division by ``t`` is exact when the result is finite and normal;
subnormal results can round, including to zero. The implementation divides directly by ``t`` because
its reciprocal need not be representable in the element type.

The implementation uses ``t = 1`` in the following cases.

- **A zero block.** With exactly one zero block, no positive ``t`` equalizes the blocks. If both
  blocks vanish, every positive ``t`` does. The reduced form of a lift reaches this when ``C = 0``, where
  ``\|X\|_1 = 1 + \|A\|_1/2`` exactly, so the identity-block floor stays and at ``\theta = 1/2`` at
  least one halving is taken. This is correct and not optimal: driving ``t`` towards zero would
  shrink the norm, but no value is singled out by the two blocks, so none is chosen.
- **A nonfinite block norm or a rounded ``t`` that is zero or nonfinite in the element type.**
  The argument is handed on unbalanced there too.
- **A balance that raises the one-norm.** Equal off-diagonal block norms need not lower
  ``\|X\|_1`` of a general argument. Where ``\|X'\|_1 > \|X\|_1`` the balance buys no halving, and
  close to the largest finite power of two the extra halving makes ``2^s`` overflow. So whenever
  ``t \neq 1`` the implementation also takes ``\|X\|_1``, one more reduction over the whole
  argument, and keeps ``X`` where it is the smaller.

The cost is two block reductions and four block broadcasts, each over one off-diagonal
``n\times{}n`` block. A *block reduction* is the one-norm of such a block: its ``n`` absolute column
sums, then their maximum. There are two, giving ``a`` and ``b``. A *block broadcast* multiplies or
divides such a block by ``t`` in place. Two of them form ``X'`` from ``X``, and two undo the
similarity on the result, ``W \mapsto DWD^{-1}``. Each operation touches ``n^2`` entries, where a
single ``2n\times{}2n`` product does ``8n^3`` multiply-adds. When ``s > 0``,
recovery also reconstructs ``X'`` from the original input, adding a full matrix copy and, if ``t\neq1``,
two block broadcasts. This preserves entries lost during scaling (#207); it reuses the selected
``t`` and adds no buffer. All block operations are reductions and broadcasts over
block views, so none of them indexes an element, and the algorithms stay runnable on a backend that
forbids scalar indexing.

Balancing by a diagonal similarity is a standard preprocessing step of eigenvalue computations
[parlett1969balancing](@cite). LAPACK's general form, Julia's `LAPACK.gebal!`, chooses one scaling
factor per index. Julia's dense `exp` calls it on its argument before reading the one-norm that
selects the Padé degree and the number of squarings, so [`AugmentedPade`](@ref) balances its
``4n\times{}4n`` matrix too. The balancing above is a special case with a single factor ``t``,
shared by the second ``n`` indices and read off the two off-diagonal blocks. That is why it needs
only block reductions and broadcasts, where `gebal!` is a LAPACK routine on a host matrix. On the
sweep, the one-norm of ``X`` after each:

```@example retractions
rows = map(lifts) do B
    B′, B′′ = lift_factors(B)
    X = B′′' * B′
    X′ = similar(X)
    _balance!(X′, similar(X, 1, size(X, 2)), X)
    X_gebal = copy(X)
    LAPACK.gebal!('S', X_gebal)
    [fixed(opnorm(Matrix(B), 2)), fixed(opnorm₁(X)), fixed(opnorm₁(X′)), fixed(opnorm₁(X_gebal))]
end

table(["‖B̄‖₂", "‖X‖₁", "‖X′‖₁, block", "‖X‖₁, `gebal!`"], rows)
```

Both turn the quadratic growth of ``\|X\|_1`` into a linear one. The single block factor gives the
smaller norm on all but one lift, where the two are within two percent.

Over the sweep, the halving count ``s`` that each norm asks for at ``\theta = 1/2``:

```@example retractions
halvings(nrm, θ = 0.5) = nrm > θ ? ceil(Int, log2(nrm / θ)) : 0
EB.markdown_table(EB.halving_columns(), EB.halving_rows())
```

Balancing roughly halves the count at a large lift, because it turns ``2\log_2\|\bar{B}\|_2`` into
``\log_2\|\bar{B}\|_2``, and each halving saved is two ``2n\times{}2n`` products.

The similarity preserves the spectrum and changes the norm used to select ``s``. The accuracy and
timing tables in [The kernel, the denominator and the balancing](@ref) measure the effect on each
kernel; equalizing the block norms alone proves neither equal accuracy nor improved conditioning.

In some cases balancing removes the need for halving altogether. The unbalanced norm tends to one
as the lift tends to zero. The first ``n`` columns of ``X'`` carry
``\tfrac{1}{2}A`` and ``C/t`` and the last ``n`` carry ``t\,\mathbb{I}`` and ``\tfrac{1}{2}A``, and
the rounding of ``t`` to a power of two leaves both ``t`` and ``\|C\|_1/t`` at most
``\sqrt{2\|C\|_1}``. Hence, for ``C \neq \mathbb{O}``,

```math
\|X'\|_1 \leq \tfrac{1}{2}\|A\|_1 + \sqrt{2\|C\|_1},
```

and ``s = 0`` whenever the right-hand side is at most ``\theta``, provided the selected ``t`` is
positive and representable and the block scalings remain finite and normal. That is the quantitative reading of
"a small lift": it asks ``\|C\|_1``, which is quadratic in the lift, to be small compared with
``\theta^2``, and ``\|A\|_1`` to be small compared with ``\theta``. The steps of the training run
measured in [The kernel, the denominator and the balancing](@ref) are well inside it, with
``\|C\|_1 \leq 5.5\cdot10^{-4}`` and ``\|X\|_1 \approx 1`` to three digits; the sampled norms are
slightly greater than one, requiring two halvings at ``\theta = 1/2``. In the sample kept of them
``\|X'\|_1 \leq 0.017``, so every one of those took two halvings before balancing and takes none
after.

### The framework, and the two algorithms in it

Scaling and modified squaring is a *framework*: it says nothing about how ``W_s`` is obtained, only
how to get from ``W_s`` to ``W_0``. Filling in a kernel gives an algorithm, and this package has two:

| | kernel for ``W_s`` | scaling | recovery | admissible ``\theta`` |
|---|---|---|---|---|
| [`ScaledSquaring`](@ref) | the Taylor series of [1. Direct Taylor series](@ref) | ``s = \max(0, \lceil\log_2(\|X'\|_1/\theta)\rceil)`` | ``W\leftarrow2W+WX'W``, ``s`` times, then ``DWD^{-1}`` | any positive value |
| [`NativePade`](@ref) | the degree-6 Padé kernel of [3. Padé approximation](@ref) | ``s = \max(0, \lceil\log_2(\|X'\|_1/\theta)\rceil)`` | ``W\leftarrow2W+WX'W``, ``s`` times, then ``DWD^{-1}`` | ``0 < \theta \leq 1/2`` |

They differ in one column, the kernel. In particular **[`NativePade`](@ref) scales and squares too**,
with the same rule for ``s`` and the same recurrence; the algorithm names suggest a contrast that does
not exist.

``\theta`` is also **the same quantity in both**, and means the same thing: the ceiling the scaled
argument is brought below, entering each algorithm through the one formula in the scaling column and
nowhere else. Only the *admissible range* differs, and it does so because of the kernel rather than
because of ``\theta``: the Taylor series sums until its terms vanish, so it copes with whatever it is
handed, whereas the Padé kernel does a fixed number of steps that were sized for
``\|Y\|_1\leq1/2`` and is inaccurate above it. Both constructors default to `0.5`, so the same
``\theta`` and the same ``s`` are what the comparisons on this page hold fixed; see
[What a large ``\theta`` costs `NativePade`](@ref native-pade-large-theta) for the measurement behind
the restriction.

The names are a historical record rather than a taxonomy, and they are worth reading carefully because
of what they do *not* offer. `ScaledSquaring` means scaling with a Taylor kernel and `NativePade` means
scaling with a Padé kernel: the two axes are welded together, so there is no way to ask for the
framework with a kernel of your choosing, and in particular `ScaledSquaring` has no Padé support of any
kind. In the code the two axes are separate: [`_scaled_𝔄!`](@ref) holds the framework and
[`_scaled_kernel!`](@ref) dispatches on the kernel type. The internal interface accepts all four
[`ExponentialKernel`](@ref) types, and
[The kernel, the denominator and the balancing](@ref) measures every combination of kernel and
denominator inside it, with the inputs and the machine each figure holds for. The kernel stays an
internal choice, and each shipped algorithm keeps its own.

What scaling buys the Taylor kernel is exactly what [1. Direct Taylor series](@ref) measured, and the
same `cancellation` function measures it, this time on ``X'/2^s``, which is the argument the kernel
is actually handed:

```@example retractions
θ = 0.5   # the default of both algorithms

rows = map(lifts) do B
    B′, B′′ = lift_factors(B)
    X = B′′' * B′
    X′ = similar(X)
    _balance!(X′, similar(X, 1, size(X, 2)), X)
    s = halvings(opnorm₁(X′), θ)
    c = cancellation(X′ / 2^s)
    reference = 𝔄(X, AugmentedPade())
    [fixed(norm(Matrix(B))), string(s), fixed(opnorm₁(X′ / 2^s)), string(c.terms),
     fixed(c.peak / c.computed),
     sci(norm(𝔄(X, ScaledSquaring()) - reference) / norm(reference))]
end

table(["‖B̄‖", "s", "‖X′/2ˢ‖₁", "terms", "cancellation ratio", "relative error"], rows)
```

Every row is summed below ``\theta``, where the terms decrease from the first one: the cancellation
ratio is one to the digits shown instead of the ``10^{20}`` of the unscaled table, twelve or thirteen
terms suffice instead of hundreds, and the relative error of the whole algorithm stays at round-off across a
sweep on which the bare kernel loses every digit it has. In this way the framework makes an otherwise
unusable kernel usable.

### The complete `ScaledSquaring` algorithm

Given the reduced matrix ``X = (B'')^TB'`` and the threshold ``\theta``:

1. **Balance.** Set ``X' = D^{-1}XD`` with ``D = \operatorname{diag}(\mathbb{I}, t\mathbb{I})`` as in
   [Balancing the argument](@ref).
2. **Choose the scaling.** Set ``s = \max(0, \lceil\log_2(\|X'\|_1/\theta)\rceil)``, so that
   ``\|X'/2^s\|_1 \leq \theta``.
3. **Evaluate the kernel.** Sum the Taylor series of [1. Direct Taylor series](@ref) at ``X'/2^s``
   and divide by ``2^s``, giving ``W_s = \mathfrak{A}(X'/2^s)/2^s``.
4. **Recover.** Apply ``W \leftarrow 2W + WX'W`` exactly ``s`` times, with the unscaled ``X'``.
5. **Return** ``DW_0D^{-1} = D\mathfrak{A}(X')D^{-1} = \mathfrak{A}(X)``.

The formulas in steps 1 to 5 are exact identities. Their floating-point evaluation introduces
rounding error; power-of-two scaling is exact only for finite normal results. Every
operation is ``2n\times{}2n``; nothing ``N\times{}N`` is squared, inverted or exponentiated
anywhere.[^2]

!!! note "Which errors the recovery contributes, and which it does not"
    Steps 3 and 4 make errors of two different kinds, and only one of them belongs to the recovery.
    The *approximation* (truncation) error is committed entirely in step 3, by the kernel; step 4
    introduces none, because the doubling identity is exact. What step 4 does contribute is
    **rounding** error. If the input to a recovery step is ``W_k + \Delta_k``, where ``W_k`` is the
    exact value defined above, the exact-arithmetic output error is
    ``2\Delta_k + \Delta_kX'W_k + W_kX'\Delta_k + \Delta_kX'\Delta_k``.
    Its amplification therefore depends on ``X'`` and ``W_k``, in addition to the number of steps;
    a uniform factor ``2^s`` is not an error bound. Floating-point products add further rounding
    error. The tables below measure the resulting forward error.

### The threshold ``\theta``

`θ` defaults to `0.5`. A smaller value performs more scaling steps; a larger value asks the kernel to
handle a larger argument. That default is **not** taken from the literature: the ``\theta_m`` tables of
[higham2005scaling, almohy2010new](@cite) are derived for ``\exp`` rather than for ``\mathfrak{A}``,
and they bound a backward error in ``\|X\|``, the least informative norm available here, for the
reason [Why the reduced argument is the hard case](@ref) gives. How `0.5` was in fact arrived at
differs between the two algorithms:

- For [`NativePade`](@ref) it is **forced**. Its five Newton–Schulz steps are only accurate while
  ``\|I - q_6(Y)\|_1 < 1``, and ``\theta \leq 1/2`` is what guarantees that with room to spare. See
  [Applying the denominator without a matrix solve](@ref) for the bound and
  [What a large ``\theta`` costs `NativePade`](@ref native-pade-large-theta) for the measured
  failures above it.
- For `ScaledSquaring` it is an **empirical choice, and a nearly free one**, because the algorithm
  turns out to be insensitive to it. The measurement is in
  [Sensitivity to the threshold `θ`](@ref) below, recomputed at build time rather than quoted here:
  over the 32-fold range ``\theta \in [0.125, 4]`` both `check` and the forward error move by less
  than a factor of six, and neither is monotone in ``\theta``. Nothing in that table singles out
  `0.5`; it is a reasonable value rather than a tuned one, and it is one lift and one seed rather
  than a general error bound.

The norm that ``\theta`` is read in is fixed at the one-norm and is not a parameter. Both
calibrations above are calibrations *in that norm*: the Newton-Schulz bound is a bound on
``\|I - q_6(Y)\|_1``, and the `ScaledSquaring` sweep varies ``\theta`` with the norm held fixed.
Swapping the norm would change what ``\theta`` means and leave both without support, so it is part
of the algorithm rather than a keyword. Its implementation uses reductions without a scalar index,
which keeps the two native algorithms portable.

**Advantages.** It is the cheapest of the algorithms on the ``\mathfrak{A}`` call itself, and it comes
as close to `exp(Matrix(B))` as [`AugmentedPade`](@ref) does, which is as close as anything here gets;
the two measurements are [What they cost](@ref) and [Agreeing with the exponential](@ref) below. It
needs only matrix products, norms and a kernel-written identity, so it has no dense-LAPACK dependency.
It is the default because it is the cheapest of the algorithms that have none.[^3]

**Disadvantages.** Its orthogonality is the outcome of an arithmetic cancellation rather than a
structural property, so `check` drifts upwards with the size of the lift, by two to three orders of
magnitude over [Staying on the manifold](@ref), and considerably further in [`Float32`](@ref). Only
[`ProjectedSkew`](@ref) avoids that drift.

!!! note "The halving count is still read off a norm"
    `s` is chosen from a **norm**, because that is the quantity available without an
    eigendecomposition, but what limits the kernel is the *spectrum*. Without balancing, ``\|X\|`` is
    quadratic in ``\|\bar{B}\|_2`` where ``\rho(X) = \|\bar{B}\|_2`` exactly, and the rule took about
    twice the halvings it needed; [Balancing the argument](@ref) removes that structural factor, and
    ``\|X'\|_1`` is linear in ``\|\bar{B}\|_2``. It still exceeds ``\rho(X')`` by a constant.

    That gap is the *overscaling* Al-Mohy and Higham identify for the dense exponential
    [almohy2010new; §3](@cite), and their remedy, replacing the norm by estimates of
    ``\|X'^k\|^{1/k}``, which approach ``\rho(X')``, would apply to ``X'`` as well; it is not
    measured here. An eigenvalue computation would not apply: it would forfeit exactly the freedom
    from dense LAPACK that makes this the default. [`NativePade`](@ref) takes ``s`` the same way.

[^2]: The recurrence has an equivalent reading on the assembled exponential, which is where the name
      "squaring" comes from and which is how the implementation comments put it: the low-rank form is
      closed under squaring,
      ``(\mathbb{I} + B'W(B'')^T)^2 = \mathbb{I} + B'(2W + WXW)(B'')^T``, so squaring the
      ``N\times{}N`` exponential *is* the ``2n\times{}2n`` update ``W \mapsto 2W + WXW``. The
      derivation above avoids ``\exp`` because nothing on this page needs it: ``\mathfrak{A}`` is what
      is computed, and the doubling identity is a statement about ``\mathfrak{A}`` alone.

[^3]: "Only matrix products, norms and a kernel-written identity" is a portability requirement rather
      than a stylistic preference, and it is why two apparently redundant helpers exist. A
      `KernelAbstractions` array cannot serve a scalar index, so the norm is taken as the
      reduction [`GeometricOptimizers.opnorm₁`](@ref) describes rather than by
      `LinearAlgebra.opnorm(X, 1)`, whose `LinearAlgebra.opnorm1` is a double loop over `X[i, j]`, and
      identities come from [`GeometricOptimizers.unit_matrix`](@ref) rather than from `Base.one`, whose
      diagonal write is the same hazard one level down. One such call anywhere in the algorithm would
      make it CPU-only, which is the distinction between the first three rows of the table above and
      [`AugmentedPade`](@ref). [`ProjectedSkew`](@ref) is outside that split: package code indexes no
      element there either, and
      what it asks of a backend is a `qr` and a `Hermitian` `eigen`. Whether a given accelerator runs
      any of them still depends on that backend's support for the operations that remain.

## 3. Padé approximation

Scaling is settled. The previous section made the argument small and gave an exact recovery for the
original one, and it did so without committing to any particular kernel. What it did not settle is
*which* approximation to evaluate at the small argument. [`ScaledSquaring`](@ref) evaluates a Taylor
series there because that is what it already had; [`NativePade`](@ref) evaluates a rational function
instead, and this section is why that is a different and defensible choice.

!!! note "`NativePade` is the previous section's framework with a different kernel"
    Everything in [2. Scaling and modified squaring](@ref) applies to `NativePade` unchanged: the same
    balancing, the same ``s = \max(0, \lceil\log_2(\|X'\|_1/\theta)\rceil)``, the same
    ``W_s = \mathfrak{A}(X'/2^s)/2^s`` read as a definition, the same ``s`` applications of
    ``W \leftarrow 2W + WX'W``, and the same doubling identity behind them. Only step 3's *contents*
    differ. The name `NativePade` names the
    kernel, not the algorithm's relationship to scaling; the two are not alternatives, and
    [What scaling buys the Padé kernel](@ref) below measures what happens without it.

A degree-``m`` Taylor polynomial simply keeps the first ``m+1`` terms,

```math
T_m(z)=\sum_{k=0}^m c_kz^k,
\qquad
f(z)-T_m(z)=O(z^{m+1}).
```

Its coefficients are fixed one by one by the series, so matching more terms requires increasing the
polynomial degree. Padé takes a different route: it chooses a numerator *and* a denominator together,
so that their quotient matches more series coefficients without raising the numerator to the same
degree. It is therefore an alternative small-argument kernel, not an alternative to scaling.

To see how this works, first consider a scalar analytic function ``f``. Its ``[m/n]`` Padé
approximant is the rational function

```math
R_{m,n}(z) = \frac{P_m(z)}{Q_n(z)},
\qquad
\deg P_m\leq m,\quad \deg Q_n\leq n,\quad Q_n(0)=1,
```

and is defined by the matching condition

```math
Q_n(z)f(z)-P_m(z)=O\left(z^{m+n+1}\right).
```

Equating powers of ``z`` determines the coefficients of ``P_m`` and ``Q_n``. The denominator is what
makes this different from truncating a Taylor series: when the quotient is expanded again as a power
series, even low-degree ``P_m`` and ``Q_n`` generate infinitely many powers. For example,

```math
\frac{1+z/2}{1-z/2}=1+z+\frac{z^2}{2}+\frac{z^3}{4}+\cdots
```

matches ``e^z`` through degree two, whereas a polynomial with numerator degree one can match only
``1+z``. More generally, a ``[m/n]`` Padé approximant matches through degree ``m+n`` whenever its
matching condition is solvable, for ``e^z`` it always is, as the next section shows. This
is why a rational kernel can capture much more local information than a Taylor polynomial with a
similar polynomial degree [higham2005scaling, higham2008functions](@cite). The scalar variable ``z``
serves only to fix the coefficients; a matrix takes its place once they are known.

### Deriving the coefficients for ``\mathfrak{A}``

Nothing is fitted to ``\mathfrak{A}``, and nothing is fitted numerically. The coefficients come from
the matching condition above, applied to ``f=\exp`` at ``m=7`` and ``n=6``; one subtraction then
converts that approximant into one for ``\mathfrak{A}``. Write its numerator and denominator as
``P^{\exp}_7`` and ``Q^{\exp}_6``:

```math
e^z = \frac{P^{\exp}_7(z)}{Q^{\exp}_6(z)} + O(z^{14}),
\qquad P^{\exp}_7(0)=Q^{\exp}_6(0)=1.
```

Keep ``m`` and ``n`` general for the derivation, since one formula covers every degree:

```math
P_m(z)=\sum_{k=0}^m a_kz^k,
\qquad
Q_n(z)=\sum_{j=0}^n b_jz^j,
\qquad b_0=1.
```

Because ``e^z=\sum_{r\geq0}z^r/r!``, the ``z^k`` coefficient of ``Q_n(z)e^z`` is the **convolution at
degree ``k``**,

```math
c_k := \sum_{j=0}^{n}\frac{b_j}{(k-j)!},
```

reading ``1/(k-j)!`` as zero when ``j>k``. That single quantity is what the rest of the derivation is
about. The matching condition ``Q_ne^z-P_m=O(z^{m+n+1})`` says that the ``z^k`` coefficient of
``Q_ne^z-P_m`` vanishes for every ``k\leq m+n``, and since ``P_m`` has no term above degree ``m``, it
says two different things on the two ranges of ``k``:

```math
a_k=c_k
\quad (k=0,\ldots,m),
\qquad
c_k=0
\quad (k=m+1,\ldots,m+n).
```

Only the right-hand block is a system to be solved: ``n`` equations in the ``n`` unknowns
``b_1,\ldots,b_n``. The left-hand block constrains nothing, since each ``a_k`` occurs in one equation
and nowhere else, with the denominator known it reads the numerator off. The construction is a
statement about the denominator alone. For ``m=7`` and ``n=6`` the ranges are the degrees
``0,\ldots,7`` and ``8,\ldots,13``.

The solution is

```math
a_k=\frac{(m+n-k)!}{(m+n)!}\binom{m}{k},
\qquad
b_k=(-1)^k\frac{(m+n-k)!}{(m+n)!}\binom{n}{k},
```

and one binomial identity settles both blocks at once. Substituting this ``b_j`` into ``c_k``,
clearing ``(m+n)!``, and writing ``d := m+n-k`` turns the convolution into
``(m+n)!\,c_k = d!\sum_{j}(-1)^j\binom{n}{j}\binom{m+n-j}{d}``, using
``(m+n-j)!/(k-j)! = d!\binom{m+n-j}{d}``, a product of ``d`` consecutive integers, since the exponent
difference does not depend on ``j``. What remains is the claim

```math
\sum_{j=0}^n(-1)^j\binom{n}{j}\binom{m+n-j}{d}=\binom{m}{d-n},
```

which is the coefficient of ``x^d`` in
``\sum_j(-1)^j\binom{n}{j}(1+x)^{m+n-j} = (1+x)^m\bigl((1+x)-1\bigr)^n = x^n(1+x)^m``, where ``x`` is
a bookkeeping variable unrelated to the ``z`` of the approximant. The claim splits exactly where the
matching condition splits:

- if ``k\geq m+1``, then ``d-n=m-k<0``, and ``x^n(1+x)^m`` has no ``x^d`` term at all, so ``c_k=0``:
  all ``n`` denominator equations hold;
- if ``k\leq m``, the coefficient is ``\binom{m}{m-k}=\binom{m}{k}``, and restoring the ``d!/(m+n)!``
  gives ``c_k = \frac{(m+n-k)!}{(m+n)!}\binom{m}{k}``, which is the claimed ``a_k``.

The two formulas are one expression with ``m`` and ``n`` interchanged and a sign,
``a_k(m,n)=(-1)^kb_k(n,m)``: the reflection that ``e^{-z}=1/e^z`` induces on the table. They are
classical [higham2005scaling, higham2008functions](@cite); the derivation appears here so the numbers
below are traceable rather than quoted. At ``m=7`` and ``n=6``:

```math
\begin{array}{r|ccc}
k & a_k & b_k & a_k-b_k\\\hline
0 & 1 & 1 & 0\\
1 & \tfrac{7}{13} & -\tfrac{6}{13} & 1\\
2 & \tfrac{7}{52} & \tfrac{5}{52} & \tfrac{1}{26}\\
3 & \tfrac{35}{1716} & -\tfrac{5}{429} & \tfrac{5}{156}\\
4 & \tfrac{7}{3432} & \tfrac{1}{1144} & \tfrac{1}{858}\\
5 & \tfrac{7}{51480} & -\tfrac{1}{25740} & \tfrac{1}{5720}\\
6 & \tfrac{7}{1235520} & \tfrac{1}{1235520} & \tfrac{1}{205920}\\
7 & \tfrac{1}{8648640} & 0 & \tfrac{1}{8648640}
\end{array}
```

The last column is the promised subtraction. Since ``\mathfrak{A}(z)=(e^z-1)/z``,

```math
\begin{aligned}
\mathfrak{A}(z)
&= \frac{e^z-1}{z}\\
&= \frac{P^{\exp}_7(z)-Q^{\exp}_6(z)}{z\,Q^{\exp}_6(z)} + O(z^{13})\\
&= \frac{p_6(z)}{q_6(z)} + O(z^{13}),
\end{aligned}
```

where

```math
p_6(z)=\frac{P^{\exp}_7(z)-Q^{\exp}_6(z)}{z},
\qquad
q_6(z)=Q^{\exp}_6(z).
```

The ``k=0`` entry of that column vanishes, both constant terms being one, so the difference is
divisible by ``z`` and ``p_6`` is a polynomial. Its coefficients are the remaining entries shifted
down one degree, ``(p_6)_k=a_{k+1}-b_{k+1}`` for ``k=0,\ldots,6`` with ``b_7=0``. Numerator and
denominator both have degree six, so this is a ``[6/6]`` approximant of ``\mathfrak{A}``, and it
agrees with

```math
\mathfrak{A}(z)=1+\frac{z}{2!}+\frac{z^2}{3!}+\cdots
```

through the ``z^{12}`` term, where truncating that series after ``z^6`` agrees only through ``z^6``.
The first term missed is small: in exact arithmetic

```math
q_6(z)\mathfrak{A}(z)-p_6(z)=\frac{z^{13}}{149597947699200}+O(z^{14}),
```

so at the scaled argument [`NativePade`](@ref) evaluates, ``|z|\leq1/2``, that term is about
``8\cdot10^{-19}``, the same order as the inverse-iteration residual derived below, and far under the
`Float64` rounding of a result of size one. The polynomials the implementation uses are therefore

```math
\begin{aligned}
p_6(z)={}&1+\frac{z}{26}+\frac{5z^2}{156}+\frac{z^3}{858}
          +\frac{z^4}{5720}+\frac{z^5}{205920}+\frac{z^6}{8648640},\\
q_6(z)={}&1-\frac{6z}{13}+\frac{5z^2}{52}-\frac{5z^3}{429}
          +\frac{z^4}{1144}-\frac{z^5}{25740}+\frac{z^6}{1235520}.
\end{aligned}
```

### From scalar Padé to matrix Padé

The scalar calculation above has done its only job: it has determined the coefficients. Matrix
functions defined by power series use those same scalar coefficients, with each scalar power ``z^k``
replaced by the matrix power ``Y^k``. Thus ``p_6(z)`` and ``q_6(z)`` become the matrix polynomials
``p_6(Y)`` and ``q_6(Y)`` displayed above with ``z`` replaced by ``Y`` and ``1`` replaced by ``I``.
The matching statement also transfers directly: the expansion of the rational matrix function agrees
with

```math
\mathfrak{A}(Y)=I+\frac{Y}{2!}+\frac{Y^2}{3!}+\cdots
```

through the ``Y^{12}`` term.

The quotient is not taken entry by entry. For scalars, ``r=p/q`` means ``qr=p``. For matrices, the
corresponding operation is therefore to solve

```math
q_6(Y)R=p_6(Y),
```

or, when ``q_6(Y)`` is invertible, to write

```math
R=q_6(Y)^{-1}p_6(Y)\approx\mathfrak{A}(Y).
```

Because ``p_6(Y)`` and ``q_6(Y)`` are polynomials in the same matrix, they commute; the order shown is
the one used by the implementation. Notice that no inverse of ``Y`` occurs. Unlike the expression
``(e^Y-I)Y^{-1}``, the Padé formula remains directly usable when ``Y`` is singular. In
[`_native_pade_polynomials`](@ref), the code first forms ``Y^2`` and ``Y^4`` and groups the displayed
polynomials around those shared powers. This evaluates both degree-6 polynomials with matrix products
instead of constructing the powers one by one.

### Applying the denominator without a matrix solve

A conventional evaluation of this rational matrix function would solve

```math
q_6(Y)W=p_6(Y).
```

!!! info "Applying the denominator with LU"
    Pairing a Padé denominator with a Newton–Schulz inverse is a choice specific to this package, and
    it should not be read as the textbook recipe. The Padé coefficients and the Newton–Schulz
    iteration are each entirely standard on their own, the coefficients from
    [higham2005scaling](@cite) and [higham2008functions; §10.3](@cite), and the iteration from
    [schulz1933iterative](@cite), analysed as a matrix-inverse iteration in
    [higham2008functions; §7.2](@cite), but the *conventional* way to apply a Padé denominator, and
    what `Base.exp` and every dense library routine do, is a pivoted LU followed by triangular
    solves. One would not normally form an explicit inverse at all.

    `NativePade` departs from that for one reason: Newton–Schulz needs only matrix multiplication and
    addition, so it keeps the algorithm independent of backend-specific factorization support, which
    is the entire point of having a direct implementation next to [`AugmentedPade`](@ref). It is a
    portability choice and not a faster solver: on a CPU, LAPACK's LU is faster, by the margin that
    [The kernel, the denominator and the balancing](@ref) measures.

    What makes it *viable*, as opposed to merely portable, is that scaling supplies the
    initial-residual bound derived below, which fixes both the iteration count and the resulting
    error in advance. Without scaling there would be no such bound and no fixed count.

To derive the iteration [schulz1933iterative](@cite), analysed in [higham2008functions; §7.2](@cite),
temporarily write
``A=q_6(Y)`` and seek a matrix ``Z`` satisfying ``Z^{-1}-A=0``. The Fréchet derivative of matrix
inversion is

```math
D(Z^{-1})[H]=-Z^{-1}HZ^{-1}.
```

One Newton correction therefore solves

```math
-Z_j^{-1}H_jZ_j^{-1}=A-Z_j^{-1},
```

which gives ``H_j=Z_j-Z_jAZ_j`` and hence

```math
Z_0=I,
\qquad
Z_{j+1}=Z_j+H_j=Z_j\left(2I-AZ_j\right).
```

This rearrangement is Newton's method using no factorization or linear solve. It is not safe from an
arbitrary starting point. Writing ``E_j := I - AZ_j`` for the **inverse residual** at step ``j``, the
condition is that the *initial* one be a contraction in some submultiplicative norm:

```math
\|E_0\| = \|I - AZ_0\| < 1.
```

For the present choice ``A=q_6(Y)`` and ``Z_0=I`` that reads ``\|I-q_6(Y)\|<1``, which is exactly what
scaling will deliver below. Since ``AZ_j=I-E_j`` and ``2I-AZ_j=I+E_j``, the update gives

```math
AZ_{j+1}=(I-E_j)(I+E_j)=I-E_j^2,
\qquad
E_{j+1}=E_j^2.
```

Consequently ``E_j=E_0^{2^j}`` in exact arithmetic and
``\|E_j\|\leq\|E_0\|^{2^j}``: once ``\|E_0\|<1``, the iteration converges quadratically, squaring
the residual at every step, the ordinary local behaviour of Newton's method
[higham2008functions; §7.2](@cite), with ``\|E_0\|<1`` identifying the basin rather than supplying a
contraction constant. The code writes the first step explicitly as ``Z_1=2I-q_6(Y)`` and
performs four more, giving
``E_5=(I-q_6(Y))^{32}``. Scaling ensures ``\|Y\|_1\leq 1/2``; from the displayed coefficients,

```math
\|I-q_6(Y)\|_1
\leq \sum_{k=1}^6 |(q_6)_k|\,\|Y\|_1^k
\leq \sum_{k=1}^6 \frac{|(q_6)_k|}{2^k}
= 0.2563204283419127\ldots
<0.257,
```

so ``\|E_5\|_1 \leq 0.257^{32}<1.3\cdot10^{-19}``.

**Why five, and whether it is fixed.** It is fixed, and it is a design choice of this package read
off the bound above rather than a count recommended anywhere in the literature. The two numbers that
fix it are the largest threshold the constructor admits, ``\theta = 1/2``, and the residual it
yields, ``\|E_0\|_1 < 0.257``. By the residual-squaring identity above, five is the first count whose
bound is below ``Float64`` round-off; the count is compiled in rather than tested at run time.
The same two numbers explain the constructor
restriction ``0 < \theta \leq 1/2``: at a larger ``\theta`` the initial residual is larger, five
steps are no longer guaranteed by this bound to suffice, and nothing in the result reports it. Together they make the solve-free
inverse accurate to approximately `Float64` precision using matrix multiplication alone, and
``1.3\cdot10^{-19}`` is the same order as the ``8\cdot10^{-19}`` kernel truncation error derived
above, so neither half of the accuracy argument is the weaker one.

In `Float32` the bound is more than met at a lower count; the count is not specialized on the
element type, and nothing here measures what a shorter `Float32` iteration would save.

### The complete `NativePade` algorithm

Given the reduced matrix ``X=(B'')^TB'``:

1. Balance, ``X' = D^{-1}XD``, as in [Balancing the argument](@ref); choose
   ``s=\max(0,\lceil\log_2(\|X'\|_1/\theta)\rceil)`` and set ``\alpha=2^s``.
2. Set ``Y=X'/\alpha``, so ``\|Y\|_1\leq\theta\leq1/2``, and evaluate ``p_6(Y)`` and ``q_6(Y)``.
3. Compute ``Z_5\approx q_6(Y)^{-1}`` with the five Newton-Schulz steps above.
4. Form ``W_s=Z_5p_6(Y)/\alpha``, using the definition of ``W_s`` in
   [2. Scaling and modified squaring](@ref).

5. Apply ``W\leftarrow2W+WX'W`` exactly ``s`` times, the low-rank modified-squaring steps of the
   previous section, unchanged and for the same reason, and return
   ``DWD^{-1}\approx\mathfrak{A}(X)``.

Padé is therefore the *small-argument kernel* in `NativePade`, not a replacement for scaling and
squaring. Steps 1 and 5 are shared with [`ScaledSquaring`](@ref) verbatim; steps 2 to 4 are the only
difference between the two algorithms. Scaling makes the rational approximation and its solve-free
denominator application reliable; modified squaring transports that small-argument result back to the
original ``X``.

### What scaling buys the Padé kernel

[1. Direct Taylor series](@ref) is what the Taylor kernel does at an argument that is not small. The
same measurement for the Padé kernel, over the same eight lifts, makes the point that the two kernels
are in the same position: neither is usable on its own.

Two unscaled variants are worth separating, because an unscaled Padé kernel fails in two independent
ways. The first evaluates ``q_6(X)^{-1}p_6(X)`` with a dense LU solve, so its error includes both
the rational approximation error and floating-point evaluation error. This is a comparison
without scaling, and not something `NativePade` could run on a GPU backend anyway. The second is what
`NativePade` would actually compute with ``s=0``: the same rational function with the five
Newton–Schulz steps, which lose their residual bound the moment ``\|Y\|_1`` exceeds ``1/2``. Relative
error against [`AugmentedPade`](@ref):

```@example retractions
# The kernel of the previous subsections on its own, with a dense LU denominator solve, the best an
# unscaled `[6/6]` can do. `\` is a dense LAPACK solve and is used only for this comparison.
function pade_lu_solve(X)
    p, q = _native_pade_polynomials(X, unit_matrix(X))
    q \ p
end

# The same kernel with the denominator applied the way `NativePade` applies it.
function pade_newton_schulz(X)
    𝕀 = unit_matrix(X)
    p, q = _native_pade_polynomials(X, 𝕀)
    q⁻¹ = 2 * 𝕀 - q
    for _ in 1:4
        q⁻¹ = q⁻¹ * (2 * 𝕀 - q * q⁻¹)
    end
    q⁻¹ * p
end

rows = map(lifts) do B
    B′, B′′ = lift_factors(B)
    X = B′′' * B′
    reference = 𝔄(X, AugmentedPade())
    relative(W) = norm(W - reference) / norm(reference)
    [fixed(norm(Matrix(B))), fixed(opnorm₁(X)),
     sci(relative(pade_lu_solve(X))), sci(relative(pade_newton_schulz(X))),
     sci(relative(𝔄(X, NativePade())))]
end

table(["‖B̄‖", "‖X‖₁", "kernel, LU solve", "kernel, Newton–Schulz", "`NativePade`"], rows)
```

The kernel column with the LU solve is accurate at the first lift, has lost half its digits by
``\|X\|_1 \approx 16``, and is wrong by ``O(1)``, a relative error above one, meaning no correct
digits at all, from ``\|X\|_1 \approx 600`` upwards. It does not overflow the way the Taylor kernel
does, because a rational function stays bounded where a truncated series does not; it simply
approximates a different function. The Newton–Schulz column is worse and worse for the separate
reason of the previous subsection: past ``\|Y\|_1 = 1/2`` the residual no longer contracts, so five
squarings of a quantity larger than one amplify rather than converge.

The last column is the same kernel with steps 1 and 5 of the algorithm around it, and it holds
``10^{-14}`` across the sweep. What the framework supplies is the guarantee that the kernel is only
ever asked for ``\|Y\|_1 \leq \theta``, where both failure modes are absent.

### [What a large ``\theta`` costs `NativePade`](@id native-pade-large-theta)

``\theta`` is the same quantity in the two algorithms, the same ceiling on ``\|X/2^s\|_1``, reached
through the same formula for ``s``, as [The framework, and the two algorithms in it](@ref) sets out.
What differs is how much of it the kernel tolerates, and that is the reason `NativePade(θ)`
**rejects** ``\theta > 1/2`` where `ScaledSquaring(θ)` accepts any positive value. `ScaledSquaring`
sums its series until the terms vanish, so a larger ``\theta`` only asks it to sum more terms;
[Sensitivity to the threshold `θ`](@ref) shows what that costs, which is almost nothing over a 32-fold
range. `NativePade` does a *fixed* five Newton–Schulz steps against a fixed rational approximant, and
both were sized for ``\|Y\|_1 \leq 1/2``. Above that, the iteration count is simply too small, and no
quantity the algorithm computes says so.

Worst relative error of the kernel against [`AugmentedPade`](@ref) over 400 random ``6\times6``
arguments of one-norm exactly ``\theta``, that is, the kernel asked for exactly what a threshold of
``\theta`` would hand it:

```@example retractions
Random.seed!(2024)  # nothing else on this page draws after `lifts`, so this is self-contained

worst(θ) = maximum(1:400) do _
    Y = randn(6, 6)
    Y = θ * Y / opnorm₁(Y)
    reference = 𝔄(Y, AugmentedPade())
    norm(pade_newton_schulz(Y) - reference) / norm(reference)
end

θs = [0.5, 1.0, 1.5, 2.0, 3.0]
table(vcat("``\\theta``", string.(θs)), [vcat("worst relative error", sci.(worst.(θs)))])
```

Only the pattern is reproducible, not the digits: these are maxima over a random draw, and the two
rightmost entries move by orders of magnitude between seeds. What does not move is where the
transition happens, full accuracy up to ``\theta = 1``, several digits gone by ``3/2``, none left by
``2``. The default sits a factor of two below the first of those, which is the room the residual bound
of [Applying the denominator without a matrix solve](@ref) quantifies.

Lowering ``\theta`` below ``1/2`` is safe and only adds modified-squaring steps. Raising it is not
available, and that asymmetry is deliberate. It is a restriction on the argument, not a redefinition of
it: a `NativePade(θ)` and a `ScaledSquaring(θ)` built with the same ``\theta`` scale identically and
hand their kernels the same matrix, which is why every comparison on this page can hold ``\theta``
fixed at the shared default.

**Advantages.** It never forms a matrix larger than ``2n\times{}2n`` and uses only reductions, matrix
products and a kernel-written identity, so it is the algorithm [`ScaledSquaring`](@ref) can be checked
against on a backend that forbids scalar indexing. The two share their scaling rule and their recovery
step, but nothing in the kernel: a truncated series against a rational function, and a division by
``2^s`` against a Newton–Schulz inverse. Agreement between them is therefore evidence about the two
kernels, though not about the framework they have in common. Its accuracy is indistinguishable from
[`ScaledSquaring`](@ref)'s and [`AugmentedPade`](@ref)'s in `Float64` throughout
[Agreeing with the exponential](@ref).

**Disadvantages.** Its fixed rational evaluation does the same number of small matrix products
whatever the argument, where the Taylor series stops early on a small one. On a lift of the sweep the
``\mathfrak{A}`` call in [What they cost](@ref) is level with [`ScaledSquaring`](@ref)'s and well below
[`AugmentedPade`](@ref)'s, but on the steps of a training run it is `1.2×`–`1.9×`
[`ScaledSquaring`](@ref)'s, as [The kernel, the denominator and the balancing](@ref) measures. It
allocates nothing in the workspace an optimizer holds, and twice [`ScaledSquaring`](@ref)'s scratch
where `𝔄` is called on its own. In `Float32` its rank among the three changes from lift to lift, on
`check` and on the forward error alike; both are in [`Float32`](@ref) below.

!!! note "What justifies `θ = 1/2`, and what does not"
    Not a backward-error table. The ``\theta_m`` of [higham2005scaling, almohy2010new](@cite) are
    derived for ``\exp`` rather than for ``\mathfrak{A}``, and they bound a backward error in
    ``\|X\|``, the least informative norm available here, since ``\|X\|`` is quadratic in
    ``\|\bar{B}\|_2`` against a spectral radius of exactly ``\|\bar{B}\|_2``. What justifies the
    threshold is narrower, and is stated as such: the Newton-Schulz residual bound above, the
    ``8\cdot10^{-19}`` kernel truncation error, and the measured forward error over the norm sweep and
    over the 400 random arguments tabulated. A backward-error criterion for ``\mathfrak{A}`` on an
    argument this far from normal, see [Why the reduced argument is the hard case](@ref) for how far
    that is, is a genuine gap, and nothing on this page closes it.

## 4. `AugmentedPade`

[`AugmentedPade`](@ref) is the one algorithm here that chooses neither a kernel nor a recovery: it
delegates both. For the ``4n\times{}4n`` augmented matrix,

```math
\exp\begin{pmatrix} X & \mathbb{I} \\ \mathbb{O} & \mathbb{O} \end{pmatrix}
= \begin{pmatrix} \exp(X) & \mathfrak{A}(X) \\ \mathbb{O} & \mathbb{I} \end{pmatrix},
```

which is the standard device for recovering ``\mathfrak{A}`` from a routine that computes only ``\exp``
[sidje1998expokit, higham2008functions](@cite). One call to `Base.exp` therefore returns
``\mathfrak{A}(X)`` in its upper-right block, and the numerics are Julia's own dense matrix
exponential, a Padé approximant with its own scaling and squaring
[higham2005scaling, almohy2010new](@cite). This is the package algorithm that corresponds directly to
the conventional Padé description of scaling and squaring, and the one place a reader can compare the
two sections above against a textbook implementation.

**Advantages.** It introduces no package-specific approximation at all. Everything delicate is done by
the most heavily exercised matrix-exponential implementation available, which is why it is the
reference every accuracy table on this page is measured against. Its accuracy matches
[`ScaledSquaring`](@ref)'s throughout [Agreeing with the exponential](@ref).

**Disadvantages.** It exponentiates a matrix four times the size needed and discards three quarters of
the result, which makes the ``\mathfrak{A}`` call the most expensive of the three, though much less so
once the ``N\times{}N`` assembly around it is counted. It is also the heaviest allocator of the three:
in the workspace an optimizer holds, it allocates what `Base.exp` of the ``4n\times{}4n`` matrix
allocates, where the two native algorithms allocate nothing. And `Base.exp` on a dense matrix needs
LAPACK, so it does not run on a GPU backend.

!!! note "A reference, not a normal choice"
    `AugmentedPade` is constructible and supported, and it is documented here because it is the
    reference the direct implementations are measured against, both in the test suite and in the tables
    below. It is not what to select for an optimization run: it costs more than
    [`ScaledSquaring`](@ref), is no more accurate, and needs dense LAPACK.

## 5. `ProjectedSkew`

[`ProjectedSkew`](@ref) does not go through ``\mathfrak{A}`` at all. It nonetheless exploits the same
rank-``2n`` structure as the other four, and nothing ``N\times{}N`` is exponentiated here either; it
simply reaches that structure by a change of basis rather than by [The reduction](@ref). It
exponentiates the lift in a basis of the lift's own range, where the lift is a small skew-symmetric
matrix.

``\bar{B}`` is skew-symmetric of rank at most ``2n``, so its range and its row space coincide and
both sit inside the range of ``B'``. A thin QR of ``B'`` gives an ``N\times{}2n`` orthonormal ``Q``
with ``\bar{B} = QMQ^T``, where ``M = Q^T\bar{B}Q`` is skew-symmetric and ``2n\times{}2n``, and

```math
\exp(\bar{B}) = \mathbb{I} + Q\left(\exp(M) - \mathbb{I}\right)Q^T.
```

``\exp(M)`` is then formed from an eigendecomposition rather than from a series: ``iM`` is Hermitian
for real skew ``M``, so ``M = -iV\Lambda{}V^*`` with ``V`` unitary and ``\Lambda`` real, and

```math
\exp(M) = \Re\left(V e^{-i\Lambda} V^*\right),
```

which is orthogonal in exact arithmetic, a product of a unitary matrix, a diagonal of unit-modulus
numbers, and a unitary matrix, rather than by the cancellation of a series. That is the property the
whole algorithm exists for, and it is what the measurements below show: the orthogonality of the
result does not depend on how accurately anything was summed.

Unlike the other four, `ProjectedSkew` bypasses ``\mathfrak{A}`` and specialises [`geodesic`](@ref)
directly. It therefore has no `𝔄(X, ProjectedSkew())` method, worth knowing if you call
``\mathfrak{A}`` yourself.

**Advantages.** It is the only algorithm whose `check` does not degrade with the size of the lift: its
column in [Staying on the manifold](@ref) is level where the other four climb by two orders of
magnitude. The gap is widest in [`Float32`](@ref), where the others are at the mercy of the format and
this one is not. That is the case for choosing it: a long `Float32` run, where the departure from the
manifold accumulates over thousands of steps and staying on the manifold matters more than agreeing
with the exponential to the last bit.

**Disadvantages.** It usually has the largest forward error against `exp(Matrix(B))`, in both formats
and at all but the top of the sweep, see [Agreeing with the exponential](@ref). It needs a `qr` and
an `eigen` instead of matrix products, which costs more than [`ScaledSquaring`](@ref) per retraction
in [What they cost](@ref) and narrows the backends it runs on: it needs the backend's own `qr` and
its `eigen` of a `Hermitian` matrix. LAPACK supplies both on the host, and CUDA.jl supplies both
through cuSOLVER, which this package does not test; Metal and JLArrays supply neither, and there the
call raises inside `qr`.

The trade is a real exchange rather than a ranking: orthogonality is structural here and accuracy
against the exponential is not, and the two tables below disagree with each other for exactly that
reason.

## Using them

None of these types is exported, so import the ones you use:

```jldoctest retraction-usage
using GeometricOptimizers
using GeometricOptimizers: Geodesic, Cayley, ScaledSquaring, NativePade, AugmentedPade, ProjectedSkew, check
import Random
Random.seed!(123)

Y = rand(StiefelManifold, 5, 3)
B = GeometricOptimizers.global_rep(GlobalSection(Y), rand(5, 3))

check(Geodesic()(B)) < 1e-14, check(Cayley()(B)) < 1e-14

# output

(true, true)
```

A retraction is passed to [`Optimizer`](@ref) as a keyword argument, and the algorithm travels inside
it:

```julia
optimizer = Optimizer(ps, L; mode       = :autodiff,
                             algorithm  = Adam(),
                             retraction = Geodesic(ProjectedSkew()))
```

`Geodesic()` is `Geodesic(ScaledSquaring())`, and `ScaledSquaring(θ)` accepts a scaling threshold;
the default is `0.5`:

```jldoctest retraction-usage
Geodesic().algorithm == ScaledSquaring(0.5)

# output

true
```

The algorithm reaches the lower-level entry points too. [`geodesic`](@ref) takes it as an optional
last argument, both for a tangent vector at a point and for a horizontal lift:

```jldoctest retraction-usage
using GeometricOptimizers: geodesic, rgrad

Δ = rgrad(Y, rand(5, 3))

check(geodesic(Y, 300 * Δ, ProjectedSkew())) < 1e-13

# output

true
```

and [`GeometricOptimizers.𝔄`](@ref) can be called on a bare matrix, which is the level at which four
of the five algorithms are implemented, [`ProjectedSkew`](@ref) being the exception, as above:

```jldoctest retraction-usage
using GeometricOptimizers: 𝔄
import Random
Random.seed!(123)

X = randn(6, 6)

isapprox(𝔄(X, ScaledSquaring()), 𝔄(X, NativePade()); rtol = 1e-12) &&
    isapprox(𝔄(X, NativePade()), 𝔄(X, AugmentedPade()); rtol = 1e-12)

# output

true
```

If what you want is the exponential itself rather than ``\mathfrak{A}``, it is one line:
``\exp(B'(B'')^T) = \mathbb{I} + B'\mathfrak{A}(B', B'')(B'')^T``, at a cost still set by ``n``
rather than by ``N``, since the only matrix function evaluated is ``\mathfrak{A}`` on the
``2n\times{}2n`` product. It is what [`geodesic`](@ref) computes before wrapping the result in a
[`Manifold`](@ref), with [`ScaledSquaring`](@ref) as `geodesic`'s default:

```jldoctest retraction-usage
using GeometricOptimizers: lift_factors
using LinearAlgebra: I
import Random
Random.seed!(1234)

B = 60 * rand(StiefelLieAlgHorMatrix, 20, 3)      # ‖B̄‖ ≈ 393
B̂, B̄ = lift_factors(B)

isapprox(I + B̂ * 𝔄(B̂, B̄, ScaledSquaring()) * B̄', exp(Matrix(B)); rtol = 1e-10)

# output

true
```

The difference between scaled and unscaled Taylor evaluation becomes visible for a large lift:

```jldoctest
using GeometricOptimizers
using GeometricOptimizers: Geodesic, TaylorSeries, check
import Random
Random.seed!(1234)

B = 60 * rand(StiefelLieAlgHorMatrix, 20, 3)      # ‖B̄‖ ≈ 393

check(Geodesic()(B)) < 1e-12, check(Geodesic(TaylorSeries())(B)) < 1e-12

# output

(true, false)
```

## 6. Numerical comparison

Everything in this section other than the timings is recomputed when this page is built, so the
figures are those of the version of the package the documentation was built from rather than a quote
that can go stale. `scripts/retraction_accuracy.jl` produces the same tables, including the
timings, from the command line.

The figures quoted in the algorithm sections above are read off one build of these tables. They are
there to make each section's argument concrete, and the tables here are what to trust: round-off-level
numbers depend on the BLAS and the machine, so the last digit of a quotation will not always match the
table below it. What does not move is the shape of each column, and that is what the sections claim.

### Staying on the manifold

[`check`](@ref) of the retracted point, ``\|Y^TY - \mathbb{I}\|``, on a random
`StiefelLieAlgHorMatrix(20, 3)` scaled up. This is the quantity a retraction is supposed to keep at
round-off, and it is the one the test suite asserts on. [`Cayley`](@ref) is in the last column as the
reference, since it evaluates no matrix function at all.

```@example retractions
table(["‖B̄‖", "`ScaledSquaring`", "`NativePade`", "`AugmentedPade`", "`ProjectedSkew`", "`TaylorSeries`", "`Cayley`"],
      [[fixed(norm(Matrix(B))),
        sci(check(geodesic(B, ScaledSquaring()))),
        sci(check(geodesic(B, NativePade()))),
        sci(check(geodesic(B, AugmentedPade()))),
        sci(check(geodesic(B, ProjectedSkew()))),
        sci(check(geodesic(B, TaylorSeries()))),
        sci(check(cayley(B)))] for B in lifts])
```

`TaylorSeries` fails by many orders of magnitude and is the column the `!!! danger` above quotes.
Every other column stays at round-off across the whole `Float64` sweep, and only
[`ProjectedSkew`](@ref)'s is *level*. The other four, [`Cayley`](@ref) included, and it is the one
that drifts furthest, grow by two to three orders of magnitude from one end to the other, because
their orthogonality is an arithmetic outcome where [`ProjectedSkew`](@ref)'s is structural. Round-off
at ``\|\bar{B}\| \approx 770`` is still round-off, so this separates the algorithms without
condemning any of the four usable ones.

### Agreeing with the exponential

Relative distance to `exp(Matrix(B))`, i.e. to the exponential of the full ``N\times{}N`` lift. This
is a different question from the one above, a retraction that re-orthonormalised its result would
have a perfect `check` and be wrong here, and the test suite asserts both.

```@example retractions
table(["‖B̄‖", "`ScaledSquaring`", "`NativePade`", "`AugmentedPade`", "`ProjectedSkew`"],
      [begin
           reference = exp(Matrix(B))
           err(algorithm) = norm(Matrix(geodesic(B, algorithm)) - reference) / norm(reference)
           [fixed(norm(Matrix(B))), sci(err(ScaledSquaring())), sci(err(NativePade())),
            sci(err(AugmentedPade())), sci(err(ProjectedSkew()))]
       end for B in lifts])
```

All four grow slowly with the norm of the lift, and the ordering is roughly the reverse of the
previous table: [`ProjectedSkew`](@ref) is the furthest from the exponential at all but the largest of
these norms. [`ScaledSquaring`](@ref), [`NativePade`](@ref) and [`AugmentedPade`](@ref) sit within a
factor of `1.6` of each other on every row, so the trade is between that group and
[`ProjectedSkew`](@ref): one is orthogonal by construction, the others agree with `exp` more closely.
The four converge again at the top of the sweep, where the reference `exp(Matrix(B))` is itself no more
accurate than what is being measured against it. The table reports an experiment, not an error bound;
the ordering can depend on the matrix and the floating-point format, which is what the next section
is for.

### `Float32`

The same orthogonality residual in `Float32`, the format the MNIST example in
[Optimization on Homogeneous Spaces](@ref) actually runs in. Nothing can do better than about
``10^{-6}`` here, but the four do not degrade alike.

```@example retractions
table(["‖B̄‖", "`ScaledSquaring`", "`NativePade`", "`AugmentedPade`", "`ProjectedSkew`"],
      [[fixed(norm(Matrix(B))),
        sci(check(geodesic(B, ScaledSquaring()))),
        sci(check(geodesic(B, NativePade()))),
        sci(check(geodesic(B, AugmentedPade()))),
        sci(check(geodesic(B, ProjectedSkew())))] for B in sweep(Float32)])
```

[`ProjectedSkew`](@ref) is flat here too, and by the top of the sweep it is one to two orders of
magnitude below the others. Which of the other three is worst depends on the lift across the whole
range, and they stay within a factor of `3.4` of each other on every row.

And the forward error in the same format, which gives a different ranking and is worth having next to
it. The reference is `exp` of the lift promoted to `Float64`, with the difference taken there as well:
`exp` of a `Float32` matrix is itself only `Float32`-accurate, so comparing against it would measure
the reference as much as the algorithm.

```@example retractions
table(["‖B̄‖", "`ScaledSquaring`", "`NativePade`", "`AugmentedPade`", "`ProjectedSkew`"],
      [begin
           reference = exp(Matrix{Float64}(Matrix(B)))
           err(algorithm) = norm(Matrix{Float64}(Matrix(geodesic(B, algorithm))) - reference) /
                            norm(reference)
           [fixed(norm(Matrix(B))), sci(err(ScaledSquaring())), sci(err(NativePade())),
            sci(err(AugmentedPade())), sci(err(ProjectedSkew()))]
       end for B in sweep(Float32)])
```

Here [`ProjectedSkew`](@ref) is the *worst* of the four at every norm, above the best of the others
by `1.4×` to `4.9×` over most of the sweep and by `22×` at the smallest lift, where it is the only one
not at `Float32` round-off, and the three ``\mathfrak{A}`` algorithms are within `2.7×` of each other
throughout. Taken together the two
tables say what the trade actually is in `Float32`: [`ProjectedSkew`](@ref) buys orthogonality at the
price of agreement, and it is the only one of the four for which that is a structural exchange rather
than an accident of the arithmetic. Whether it matters in an optimization run depends on how the two
errors accumulate in that application.

### Sensitivity to the threshold `θ`

[`ScaledSquaring`](@ref)'s only parameter, swept over a 32-fold range on one lift:

```@example retractions
Random.seed!(99)
B = 30 * rand(StiefelLieAlgHorMatrix{Float64}, 20, 3)
reference = exp(Matrix(B))

table(["θ", "`check`", "error vs `exp`"],
      [begin
           Y = geodesic(B, ScaledSquaring(θ))
           [string(θ), sci(check(Y)), sci(norm(Matrix(Y) - reference) / norm(reference))]
       end for θ in (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)])
```

Both columns move by less than a factor of six across the whole 32-fold range, and not monotonically.
The default `0.5` sits inside that band and nothing in the measurement singles it out, which is the
point: it needs no tuning because no value in the range does appreciably better. This is one lift and
one seed, so it supports `0.5` as a reasonable default rather than establishing an optimal threshold,
and it says nothing about [`NativePade`](@ref), whose `θ` is a ceiling and not a preference.

### What they cost

Unlike everything above, these are timings and therefore machine-dependent, so they are quoted rather
than measured at build time. `minimum` of 50 repetitions, a single BLAS thread, on an Apple M-series
laptop; `julia --project=. scripts/retraction_accuracy.jl` reproduces them on yours, and every figure
in this section comes from one run of it. They are illustrative, and the only sound way to use them is
to remeasure on the target hardware.

The ``\mathfrak{A}`` call on its own, at ``N = 200``, ``n = 10``, is what separates the three
algorithms that evaluate it. The first two rows call the allocating `𝔄`; the last two call
[`GeometricOptimizers.𝔄!`](@ref) in a [`RetractionWorkspace`](@ref), which is what a geodesic step of
[`solve!`](@ref) pays:

| | `ScaledSquaring` | `NativePade` | `AugmentedPade` |
|---|---|---|---|
| runtime, `𝔄` | `0.016 ms` | `0.014 ms` | `0.048 ms` |
| allocated, `𝔄` | `18.1 KiB` | `36.0 KiB` | `103.5 KiB` |
| runtime, `𝔄!` | `0.016 ms` | `0.013 ms` | `0.046 ms` |
| allocated, `𝔄!` | `0` | `0` | `76.4 KiB` |

The allocation rows are machine-dependent too, though less than the timings: the bytes `Base.exp`
allocates differ between platforms, and on Windows by tens of bytes between calls.
Both native algorithms work in a fixed set of ``2n\times{}2n`` buffers, five for
`ScaledSquaring` and ten for `NativePade`: the allocating call allocates those buffers once, and the
call in a workspace allocates nothing.
[`AugmentedPade`](@ref) builds a ``4n\times{}4n`` matrix and discards three quarters of the result;
in a workspace that matrix is the workspace's, and what remains is the allocation of `Base.exp`
itself. That is the order in `Float32` too: in a workspace, on a ``20\times{}20`` argument,
`ScaledSquaring` and `NativePade` allocate nothing and `AugmentedPade` allocates 44 224 bytes in
`Float32` and 87 472 in `Float64`, which `scripts/in_place_retraction_cost.jl` measures. On a backend
where an allocation costs a synchronisation rather than a `malloc`, that is worth knowing about the
two algorithms whose whole purpose is to be portable.

One whole allocating [`geodesic`](@ref), which adds the ``N\times{}N`` assembly they all share, in
milliseconds:

| ``N``, ``n`` | 10, 2 | 20, 3 | 50, 5 | 100, 5 | 200, 10 | 500, 10 | 500, 50 | 1000, 20 |
|---|---|---|---|---|---|---|---|---|
| `Geodesic(ScaledSquaring())` | 0.002 | 0.003 | 0.008 | 0.015 | 0.086 | 0.291 | 2.64 | 1.95 |
| `Geodesic(NativePade())` | 0.002 | 0.003 | 0.008 | 0.011 | 0.082 | 0.288 | 2.66 | 1.93 |
| `Geodesic(AugmentedPade())` | 0.002 | 0.005 | 0.014 | 0.020 | 0.116 | 0.324 | 5.70 | 2.17 |
| `Geodesic(ProjectedSkew())` | 0.004 | 0.006 | 0.015 | 0.024 | 0.125 | 0.379 | 3.91 | 2.45 |
| `Geodesic(TaylorSeries())` | 0.002 | 0.004 | 0.015 | 0.022 | 0.143 | 0.385 | 13.5 | 2.85 |
| `Cayley()` | 0.001 | 0.001 | 0.004 | 0.011 | 0.074 | 0.276 | 1.53 | 1.88 |

and the same in KiB allocated:

| ``N``, ``n`` | 10, 2 | 20, 3 | 50, 5 | 100, 5 | 200, 10 | 500, 10 | 500, 50 | 1000, 20 |
|---|---|---|---|---|---|---|---|---|
| `Geodesic(ScaledSquaring())` | 3.7 | 9.4 | 38.6 | 127 | 438 | 2296 | 3850 | 8883 |
| `Geodesic(NativePade())` | 4.7 | 11.2 | 43.2 | 131 | 456 | 2314 | 4330 | 8946 |
| `Geodesic(AugmentedPade())` | 8.0 | 18.3 | 63.3 | 151 | 524 | 2381 | 5997 | 9321 |
| `Geodesic(ProjectedSkew())` | 11.6 | 23.3 | 72.6 | 173 | 601 | 2652 | 6339 | 10064 |
| `Geodesic(TaylorSeries())` | 3.2 | 8.5 | 36.5 | 125 | 431 | 2289 | 3657 | 8858 |
| `Cayley()` | 5.0 | 10.9 | 39.9 | 128 | 434 | 2292 | 3530 | 8853 |

[`ScaledSquaring`](@ref) and [`NativePade`](@ref) are level on runtime to within the run-to-run noise
at every size, including ``n = 50``, the one column where the ``2n\times{}2n`` argument is large
enough to show through the assembly: `2.64` against `2.66`, with [`AugmentedPade`](@ref)'s `5.70` as
it pays for the ``4n\times{}4n`` embedding. `NativePade` allocates more, for its five extra
``2n\times{}2n`` buffers. [`ProjectedSkew`](@ref) stays within about `1.5×` of them from ``N = 200``
on, a QR and an eigendecomposition of a ``2n\times{}2n`` matrix not being expensive things.
[`Cayley`](@ref) is the cheapest of the six at every size in this table, and within `5%` of the
exponential at ``N = 1000``. Every column allocates the ``N\times{}N`` result, which is the bulk of it from
``N = 100`` on; inside [`solve!`](@ref) that result is written into the workspace instead.

### The kernel, the denominator and the balancing

The two native algorithms leave three choices open inside one framework: the kernel (Taylor or the
``[6/6]`` Padé approximant), how the Padé denominator is applied (five Newton–Schulz steps, or an LU
solve of ``q_6(Y)W = p_6(Y)``, either LAPACK's or the native `SimpleSolvers.LU` column by column), and
whether the argument is balanced first. `julia --project=. scripts/exponential_kernels.jl` runs every
combination in one copy of the framework, which agrees to the bit with
[`GeometricOptimizers.𝔄!`](@ref) for the two combinations the package ships, on two sets of
arguments:

- the eight lifts of the sweep on this page, at ``\mathrm{St}(20, 3)``, ``\mathrm{St}(200, 10)`` and
  ``\mathrm{St}(500, 50)``;
- the arguments ``\mathfrak{A}`` was actually handed while the symplectic autoencoder of the
  linear-wave experiment in `scripts/linear_wave/` of GMLDatasets.jl trained, with Adam at
  ``\eta = 10^{-3}`` and `Geodesic(ScaledSquaring())` in place of [`Cayley`](@ref), for 200 epochs at
  ``2n = 4, 10, 20, 30``. `scripts/linear_wave_lifts.jl` records them, and a sample of 32 per
  dimension is in `scripts/data/`.

The recorded steps are small: over all 3200 calls per dimension, ``\|C\|_1 \leq 5.5\cdot10^{-4}``
for the quadratic block, so ``\|\bar{B}\|_2 \lesssim 0.03``, against ``\|X\|_1 = 1`` to three digits
throughout. Each took two
halvings unbalanced and takes none balanced. In accuracy the combinations cannot be told apart where
it is measured: in `Float64` on both sets and in `Float32` on the sweep, every one is within a small
factor of every other, and on the sweep so is the orthogonality of the retracted point. The recorded
arguments are measured in `Float64` only, and not for orthogonality. The one outlier is the
reference. Against the series summed in
256-bit arithmetic, every combination is within ``3.2\cdot10^{-16}`` on the recorded arguments, and
[`AugmentedPade`](@ref) is at ``5.7\cdot10^{-14}``, both as the relative error of
``\mathfrak{A}(X)``: on the arguments an optimizer produces, the reference the test suite measures
against has a relative error two orders of magnitude above what it is measured against.

How much of that reaches a retraction depends on where in ``\mathfrak{A}(X)`` it sits. Write
``\mathcal{E}`` for the error in ``\mathfrak{A}(X)``, in ``n\times{}n`` blocks
``\mathcal{E}_{ij}``, and keep ``E`` for the canonical projection
[`StiefelProjection`](@ref) as the rest of these pages do. The assembled ``N\times{}N`` exponential
carries it as ``\exp(\bar{B}) \mapsto \exp(\bar{B}) + B'\mathcal{E}(B'')^T``, and the retracted point
is that matrix acting on the frame, so its error is ``B'\mathcal{E}(B'')^TE``. These formulas hold
with the lift factors and frame fixed; they describe only error in ``\mathfrak{A}``. Multiplying out the
two thin factors of [The notation this page uses](@ref) gives

```math
B'\mathcal{E}(B'')^T = \begin{bmatrix}
  \tfrac{1}{2}A\mathcal{E}_{11} + \mathcal{E}_{21}
    + \left(\tfrac{1}{2}A\mathcal{E}_{12} + \mathcal{E}_{22}\right)\tfrac{1}{2}A
  & -\left(\tfrac{1}{2}A\mathcal{E}_{12} + \mathcal{E}_{22}\right)B^T \\
  B\mathcal{E}_{11} + B\mathcal{E}_{12}\tfrac{1}{2}A & -B\mathcal{E}_{12}B^T
\end{bmatrix},
```

in which ``\mathcal{E}_{21}``, the lower-left block, is the only term carrying no factor of ``A`` or
``B``. Every other block of ``\mathcal{E}`` is damped by the lift, and the lift is small here. So the
relative error of ``\mathfrak{A}(X)`` alone does not bound the relative retraction error. In absolute
Frobenius norm, ``\|B'\mathcal{E}(B'')^TE\|_F \leq
\|B'\|_2\|\mathcal{E}\|_F\|(B'')^TE\|_2``; the accuracy tables earlier on this page measure
the retracted point directly.

The tables below use `benchmarks/ExponentialBenchmarks.jl`, the same collectors and renderers as
`scripts/exponential_kernels.jl`. Collectors return numerical named-tuple rows; `Column` selects and
formats a field for text or Markdown output. They accept sizes, thresholds, seeds, input directories
and variants as keyword settings. Importing the module runs no experiment. Accuracy collection is
separate from timing collection, uses a local random stream, and leaves BLAS thread settings intact.

The stored sample, with the ranges of its norms and its halving counts:

```@example retractions
using .ExponentialBenchmarks: Column
columns = [Column("2n", r -> r.dimension, EB.plain),
           Column("sampled", r -> r.sampled, EB.plain),
           Column("‖X‖₁", r -> r.norm, EB.span),
           Column("‖C‖₁", r -> r.block_norm, EB.span),
           Column("‖X′‖₁", r -> r.balanced_norm, EB.span),
           Column("s", r -> r.halvings, EB.plain),
           Column("s, bal.", r -> r.balanced_halvings, EB.plain)]
EB.markdown_table(columns, EB.recorded_summary_rows())
```

Worst relative Frobenius error of ``\mathfrak{A}(X)`` on that sample, measured against its defining
series summed at 256 bits. The last column measures the reference used elsewhere on this page:

```@example retractions
columns = [Column("2n", r -> r.dimension, EB.plain),
           EB.variant_columns(:errors)...,
           Column("AugmentedPade", r -> r.augmented_pade)]
EB.markdown_table(columns, EB.recorded_accuracy_rows())
```

Relative Frobenius error on the eight sweep lifts at ``\mathrm{St}(200,10)``, against
`AugmentedPade` in `Float64`, for each precision:

```@example retractions
columns = [Column("‖B̄‖F", r -> r.lift_norm, EB.fixed),
           EB.variant_columns(:errors)...]
EB.markdown_table(columns, EB.accuracy_rows(Float64; N = 200, n = 10))
```

```@example retractions
EB.markdown_table(columns, EB.accuracy_rows(Float32; N = 200, n = 10))
```

The denominator measurements use the argument returned by the production scaling rule. Its
condition number and relative residuals are in the induced one-norm:

```@example retractions
columns = [Column("‖B̄‖F", r -> r.lift_norm, EB.fixed),
           Column("‖Y‖₁", r -> r.scaled_norm, EB.fixed),
           Column("cond₁(q₆)", r -> r.condition, EB.fixed),
           EB.indexed("NS residual", :residuals, 1),
           EB.indexed("LAPACK residual", :residuals, 2),
           EB.indexed("SimpleLU residual", :residuals, 3)]
EB.markdown_table(columns, EB.denominator_rows())
```

The LU variants permit thresholds above `NativePade`'s supported range. This sweep measures the
resulting error, with balancing, on the sixth lift at ``\mathrm{St}(200,10)``:

```@example retractions
columns = [Column("kernel", r -> r.kernel, EB.plain), Column("θ", r -> r.θ, EB.fixed),
           Column("s", r -> r.halvings, EB.plain), Column("relative error", r -> r.error)]
EB.markdown_table(columns, EB.theta_rows())
```

The cost of one ``\mathfrak{A}`` call, in microseconds, is the minimum of 50 warmed calls per input,
averaged over the 32 inputs for each recorded dimension. BLAS uses one thread during collection and
the previous setting is restored afterwards. These figures depend on the machine and are rebuilt
here; the deterministic rows can also vary with Julia, BLAS and floating-point reduction order.

```@example retractions
Markdown.parse("Measured with Julia $(VERSION), $(Sys.CPU_NAME), BLAS `$(BLAS.get_config())`.")
```

```@example retractions
columns = [Column("input", r -> r.input, EB.plain),
           EB.variant_columns(:times; format = EB.fixed)...]
EB.markdown_table(columns, EB.timing_rows())
```

The defaults do not change: Taylor stays the kernel of `ScaledSquaring`, and Newton–Schulz keeps the
products-only path of `NativePade`. Padé with a LAPACK solve requires host arrays. `SimpleSolvers.LU`
reuses one factorization across all columns; its separate vector solves incur view allocations,
measured below. The timings hold for the sampled inputs on the machine named above.

Allocation measurements discard the framework's returned tuple through a function barrier, so an
escaping tuple is not counted as an allocated matrix buffer:

```@example retractions
columns = [Column("variant", r -> r.variant, EB.plain), Column("bytes", r -> r.bytes, EB.plain)]
EB.markdown_table(columns, EB.allocation_rows())
```

## Choosing one

[`Cayley`](@ref) remains the package default. It requires only a small linear solve and is robust for
large steps. [`Geodesic`](@ref) computes the exponential map and has the one-parameter subgroup
property. In the measurements above it costs no less than [`Cayley`](@ref) at any size. Choose between
them according to which map the algorithm needs, then benchmark representative problem sizes if cost
matters.

For the algorithm: **[`ScaledSquaring`](@ref), i.e. the default, unless one of the alternatives has
the property you specifically need.**

| | choose it when | at the price of |
|---|---|---|
| [`ScaledSquaring`](@ref) | almost always; it is the default | `check` drifting up with the size of the lift |
| [`NativePade`](@ref) | you want an independent direct calculation on a backend that forbids scalar indexing | `1.2×`–`1.9×` the ``\mathfrak{A}`` runtime on the steps of a training run, twice the ``2n\times{}2n`` buffers, the same accuracy in `Float64` and `Float32`, and `θ` bounded by `1/2` |
| [`ProjectedSkew`](@ref) | staying on the manifold matters more than the last bit of the exponential, as in a long `Float32` run, where `check` accumulates over thousands of steps | `1.2×`–`2.3×` the cost, the largest forward error in either format, and a backend that supplies `qr` and a `Hermitian` `eigen`, which Metal and JLArrays do not |
| [`AugmentedPade`](@ref) | you want a second opinion from an implementation that introduces no numerics of its own | roughly `3×` the cost of the ``\mathfrak{A}`` call and the allocations of `exp` in a workspace, no better than [`ScaledSquaring`](@ref) on accuracy, CPU only |
| [`TaylorSeries`](@ref) | never; it exists so the pre-0.2.0 regression stays reproducible | leaving the manifold silently above ``\Vert\bar{B}\Vert \approx 50`` |

[`ScaledSquaring`](@ref), [`NativePade`](@ref) and [`TaylorSeries`](@ref) avoid dense LAPACK and scalar
indexing in package code; [`AugmentedPade`](@ref) does not, and [`ProjectedSkew`](@ref) needs the
backend's own `qr` and `eigen`. Whether any of
the first three runs on a particular accelerator depends on that backend's matrix-multiplication and
reduction support. [`ScaledSquaring`](@ref) is the default among them because it does less work, and
[`NativePade`](@ref) is the independent cross-check that was previously missing there.

## Adding one

A new algorithm is a subtype of [`AbstractExponentialAlgorithm`](@ref) that supplies

```julia
GeometricOptimizers.𝔄(X::AbstractMatrix, ::NewAlgorithm)
```

Everything above it, [`geodesic`](@ref) for lifts and for tangent vectors, `retraction`,
`update_section!`, the optimizer, then follows, for every manifold, with no further methods. An
algorithm that does not evaluate ``\mathfrak{A}`` at all supplies

```julia
GeometricOptimizers.geodesic(B::AbstractLieAlgHorMatrix, ::NewAlgorithm)
```

instead, which is what [`ProjectedSkew`](@ref) does. A new *retraction* is a subtype of
[`AbstractRetraction`](@ref) supplying `retraction(::NewRetraction, x)`; the callable form `R(x)`
comes for free.

Whichever it is, `test/retractions/exponential_accuracy.jl` is where it earns its place: the sweep
there asserts that a retracted point stays on the manifold at every lift norm *and* that it still
agrees with `exp(Matrix(B))`, which together rule out both of the ways an exponential can be wrong
here.



## Reference

```@bibliography
Pages = ["exponential_algorithms.md"]
Canonical = false
```
