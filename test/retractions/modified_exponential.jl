# `𝔄!`, the in-place `𝔄` the retraction workspace evaluates a geodesic with (issue #77).
#
# Three properties, each in both precisions:
#
#   * the answer is the allocating algorithm's to the bit, against the copy of the allocating bodies
#     in `test/helpers/reference_retractions.jl`, at an argument that needs no halving (`s = 0`) and
#     at one that needs several (`s ≥ 1`), where the recovery step runs;
#   * `ScaledSquaring`, `NativePade` and `TaylorSeries` allocate nothing, on the `20 × 20` argument
#     of issue #77;
#   * `AugmentedPade` allocates what `exp` of its `4n × 4n` matrix allocates, and nothing besides, to
#     a tolerance far below one extra buffer.
#
# The first holds on a real argument. On a complex argument `ScaledSquaring` and `NativePade` agree
# with the reference copy to `rtol = 10eps`, not to the bit: the norm that picks the halving count
# can differ in the last bit there, so at a norm on a threshold the count can shift by one. They
# still agree to the bit with the allocating `𝔄` of `src/`, which runs `𝔄!` in fresh scratch.
# `geodesic` of a complex lift with either is `exp` of the lift.
#
# `@allocated` is inside a function whose arguments are its parameters, and the call is made once
# before it is measured, for the reason the head of `test/integration/flat_buffer_allocations.jl` gives.

using GeometricOptimizers
using GeometricOptimizers: 𝔄, 𝔄!, RetractionWorkspace, ScaledSquaring, NativePade,
                           AugmentedPade, TaylorSeries, opnorm₁, geodesic, lift_factors,
                           _balance!, _𝔄_scratch, StiefelLieAlgHorMatrix,
                           GrassmannLieAlgHorMatrix, SkewSymMatrix
using LinearAlgebra: Diagonal, I, norm
using KernelAbstractions: CPU
using JLArrays: JLArray, JLBackend
import JLArrays
using Test
import Random

include("../helpers/eltypes.jl")
include("../helpers/reference_retractions.jl")
include("../helpers/allocations.jl")

# a `2n × 2n` argument with one-norm `nrm`
function argument(::Type{T}, n, nrm, seed) where {T}
    X = randn(Random.Xoshiro(seed), T, 2n, 2n)
    X .*= T(nrm) / opnorm₁(X)
    X
end

workspace(::Type{T}, n) where {T} = RetractionWorkspace(CPU(), T, 2n, n)

_measured_𝔄!(ws, X, algorithm) = (𝔄!(ws, X, algorithm); @allocated 𝔄!(ws, X, algorithm))
_measured_𝔄(X, algorithm) = (𝔄(X, algorithm); @allocated 𝔄(X, algorithm))
_measured_exp(A) = (exp(A); @allocated exp(A))

reference(X, algorithm) = reference_𝔄(X, algorithm)
reference(X, ::TaylorSeries) = reference_𝔄(X)

const ALGORITHMS = (ScaledSquaring(), NativePade(), AugmentedPade(), TaylorSeries())

# `0.1` is below every `θ`, so `s = 0`; `40` needs `s = 6` or `7` at the default `θ = 1/2`, after the
# balancing.
const NORMS = (0.1, 40.0)

@testset "𝔄! is the allocating 𝔄 to the bit, $T" for T in REAL_ELTYPES
    for algorithm in ALGORITHMS, n in (1, 3, 10), (k, nrm) in enumerate(NORMS)
        ws = workspace(T, n)
        X = argument(T, n, nrm, 100n + k)
        result = 𝔄!(ws, X, algorithm)

        @test result === ws.𝔄X
        @test eltype(result) == T
        @test result == reference(X, algorithm)
        # the allocating method of `src/`, which delegates to `𝔄!` for three of the four
        @test result == 𝔄(X, algorithm)
    end
end

# The fixtures of the test above do reach the recovery step: a dropped step would otherwise pass. The
# halving count reads the norm of the balanced argument.
@testset "the large argument needs halving, $T" for T in REAL_ELTYPES
    for n in (1, 3, 10)
        X = argument(T, n, last(NORMS), 100n + 2)
        X′ = similar(X)
        _balance!(X′, similar(X, 1, 2n), X)
        @test eltype(opnorm₁(X′)) == T
        @test opnorm₁(X′) > ScaledSquaring().θ
        @test opnorm₁(X′) > NativePade().θ
    end
end

# The balancing `X′ = D⁻¹XD`, `D = diag(𝕀, t𝕀)`, on the reduced argument of a lift, where it matters:
# the identity block gives `‖X‖₁ ≥ 1` however small the lift, and the lower-left block is quadratic in
# the lift. `t` is a power of two, so `X′` is `D⁻¹XD` to the bit; it is within `√2` of balancing the
# two off-diagonal blocks, so their norms are within a factor of two; and it takes `‖X′‖₁` below `θ`
# for a small lift, and an order of magnitude below `‖X‖₁` for a large one.
@testset "the balancing of a reduced argument, $T" for T in REAL_ELTYPES
    for LT in (StiefelLieAlgHorMatrix, GrassmannLieAlgHorMatrix),
        (k, scale) in enumerate((1e-3, 1.0, 100.0))

        B = T(scale) * rand(Random.Xoshiro(600 + k), LT{T}, 20, 3)
        B̂, B̄ = lift_factors(B)
        X = B̄' * B̂
        X′ = similar(X)
        t = _balance!(X′, similar(X, 1, 6), X)

        @test t isa T
        @test significand(t) == 1
        @test X′ == Diagonal([1, 1, 1, t, t, t]) \ X * Diagonal([1, 1, 1, t, t, t])
        a, b = opnorm₁(X′[1:3, 4:6]), opnorm₁(X′[4:6, 1:3])
        @test 1 / 2 ≤ a / b ≤ 2
        @test opnorm₁(X) ≥ 1
        scale < 1 && @test opnorm₁(X′) < ScaledSquaring().θ
        scale > 1 && @test opnorm₁(X′) < opnorm₁(X) / 10
    end
end

@testset "an argument balancing leaves as it is, $T" for T in REAL_ELTYPES
    odd = argument(T, 3, 40, 700)[1:5, 1:5]
    zero_block = argument(T, 3, 40, 701)
    zero_block[4:6, 1:3] .= 0
    for X in (odd, zero_block)
        X′ = similar(X)
        @test _balance!(X′, similar(X, 1, size(X, 2)), X) === one(T)
        @test X′ == X
    end
end

# A closed form for `𝔄` of a `2 × 2` matrix, independent of everything in `src/`.
#
# Why it is a closed form and not an approximation: by Cayley--Hamilton every power of a `2 × 2`
# matrix is a linear combination of `𝕀` and `X`, so the whole series is `c₀𝕀 + c₁X`, and the two
# coefficients are fixed by `𝔄` agreeing with `φ(x) = (eˣ - 1)/x` at the two eigenvalues. The
# formulas below are that Lagrange interpolant, with `h` the half-trace and `r = √(h² - det)`, so
# `μ₁, μ₂ = h ± r`.
#
# Its domain is the `2 × 2` matrices with two *distinct* eigenvalues: `c₀` and `c₁` divide by
# `μ₁ - μ₂ = 2r`, which the confluent (repeated-eigenvalue) case would have to replace by a
# derivative of `φ`. `r` is also taken as a real square root, so `h² > det` is required. Every
# fixture below has `h = 0.15`, and `det ≈ 0.02` where the two off-diagonal entries multiply to
# about zero or `-0.98` where they multiply to about one, hence `r ≈ 0.05` or `r ≈ 1.0`: real and
# nonzero in both cases, so each fixture is inside the domain.
#
# It is exact in exact arithmetic and finite-precision here: it is evaluated at 256 bits, where the
# cancellation in `φ(μ₁) - φ(μ₂)` and in the differences above costs a bounded number of digits and
# leaves far more than `Float64` carries. That margin is why it can serve as the oracle for a
# `Float32` or `Float64` result at `8eps(T)`, and it is not an argument that it is exact to 256 bits.
function two_by_two_𝔄(X)
    setprecision(BigFloat, 256) do
        A = big.(X)
        h = (A[1, 1] + A[2, 2]) / 2
        r = sqrt(h^2 - (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1]))
        μ₁, μ₂ = h + r, h - r
        φ(x) = expm1(x) / x
        c₁ = (φ(μ₁) - φ(μ₂)) / (μ₁ - μ₂)
        c₀ = (μ₁ * φ(μ₂) - μ₂ * φ(μ₁)) / (μ₁ - μ₂)
        c₀ * [1 0; 0 1] + c₁ * A
    end
end

# Off-diagonal blocks so far apart that `b / a` overflows to `Inf` (the first two) or underflows to
# `0` (the last two) in the element type, which `t` avoids by taking the difference of the
# logarithms. Every entry is then within `1.9eps(T)` of the closed form above, relative; the test
# allows `8eps(T)`. The last argument has a subnormal block norm, which puts `t` beyond the largest
# finite power of two of `Float32`, so it is left unbalanced. Dividing `X′` by `2ˢ` for the kernel
# then rounds that subnormal entry to zero, and multiplying back by `2ˢ` does not return it; the
# recovery argument is rebuilt from `X` rather than scaled back (issue #207), so the entry is there
# again for the recovery and the answer is the reference's to the bit.
@testset "the balancing of blocks of very different norms, $(nameof(typeof(algorithm)))" for algorithm in (
    ScaledSquaring(), NativePade())
    for X in (Float32[0.1 1.0f-30; 1.0f10 0.2], [0.1 1e-300; 1e10 0.2],
        Float32[0.1 1.0f30; 1.0f-30 0.2], [0.1 1e300; 1e-300 0.2])
        T = eltype(X)
        t = _balance!(similar(X), similar(X, 1, 2), X)
        @test isfinite(t) && !iszero(t)
        result = 𝔄(X, algorithm)
        @test result == reference(X, algorithm)
        @test all(isapprox.(result, two_by_two_𝔄(X); rtol = 8eps(T)))
    end

    X = Float32[0.1 nextfloat(0.0f0); 1.0f32 0.2]
    @test _balance!(similar(X), similar(X, 1, 2), X) === 1.0f0
    result = 𝔄(X, algorithm)
    @test all(isfinite, result)
    @test result == reference(X, algorithm)
    @test isapprox(result, two_by_two_𝔄(X); rtol = 8eps(Float32))
end

# A balance that raises the one-norm is not taken. Here `t = 1/4` takes `‖X‖₁` from `15.5q` to `17q`,
# which asks for one halving more, and at this `q` that one more makes `2ˢ` overflow, so the scaled
# argument and the scaled result are zero. The eigenvalues of `[-15 8; -0.5 0]` are both negative and
# of order one, so `exp(X)` is below `exp(-q/4)` and `𝔄(X) = (exp(X) - 𝕀)X⁻¹` is `-X⁻¹` to far below
# round-off: an independent reference. With the balance taken the answer is zero, a relative error of
# one.
@testset "a balance that raises the norm is not taken, $T" for T in REAL_ELTYPES
    q = ldexp(one(T), exponent(floatmax(T)) - 5)   # `2¹²²` in `Float32`, `2¹⁰¹⁸` in `Float64`
    X = q * T[-15 8; -0.5 0]
    X′ = similar(X)
    @test _balance!(X′, similar(X, 1, 2), X) == T(1 // 4)
    @test opnorm₁(X′) > opnorm₁(X)
    expected = setprecision(BigFloat, 256) do
        -inv(big.(X))
    end
    for algorithm in (ScaledSquaring(), NativePade())
        result = 𝔄(X, algorithm)
        @test result == reference(X, algorithm)
        @test Float64(norm(big.(result) - expected) / norm(expected)) < 8eps(T)
    end
end

# Issue #207: which argument the recovery loop runs on.
#
# `𝔄!` divides `X′` by `2ˢ` for the kernel, and the `s` recovery steps `W ↦ 2W + WX′W` need `X′`
# itself back. Multiplying by `2ˢ` does not return it. The division rounds nothing while the result
# stays normal, but an entry it pushes into the subnormal range can round, and a small enough one
# rounds to zero, which multiplying by `2ˢ` does not undo: the recovery would then run on a matrix
# that differs from `X′` in that entry. Scaling can lose information, and rebuilding is what
# preserves the recovery argument. `𝔄!` rebuilds `X′` from the unchanged `X` with the `t` it already
# chose, which is what these fixtures pin.
#
# They are arguments whose entries span the exponent range, which neither the random sweeps above nor
# the lift sweeps of `exponential_accuracy.jl` reach: at `s = 101` (`Float32`) and `s = 998`
# (`Float64`) the scaling drops an entry that the recovery needs. Measured relative error against the
# series below, for both algorithms: `8.3e-4` while the argument was scaled back, and `1.1e-7`
# (`Float32`) or `4.0e-14` (`Float64`) once it is rebuilt. The tolerances below sit between the two,
# so deleting the `_apply_balance!` call in `𝔄!` fails every one of them.
#
# The three shapes are the three branches of `_balance_factor`: an odd size and a zero off-diagonal
# block both leave `t = 1`, where rebuilding is the plain `copyto!`, and the third has `t = 8`, where
# it is the block similarity, so this is not confined to the arguments balancing skips.
const UNDERFLOW_SCALES = Dict(Float32 => (1.0f30, 1.0f-32), Float64 => (1e300, 1e-302))

function underflow_fixtures(::Type{T}) where {T}
    huge, tiny = UNDERFLOW_SCALES[T]
    ("odd size, t = 1" => T[0 huge 0; -tiny 0 0; 0 0 0],
        "zero block, t = 1" => T[0 huge 0 0; -tiny 0 0 0; 0 0 0 0; 0 0 0 0],
        "balanced, t = 8" => T[0 huge T(0.01) 0; -tiny 0 0 0; -1 0 0 0; 0 0 0 0])
end

# The defining series summed at 256 bits until a term is below `1e-60`, kept in `BigFloat` until the
# error has been measured against it. This is independent of everything in `src/` and of the copies
# in `test/helpers/reference_retractions.jl`: those reproduce the algorithm, so they would agree with
# a wrong recovery argument exactly as `𝔄!` did.
function series_𝔄(X::AbstractMatrix)
    setprecision(BigFloat, 256) do
        A = big.(X)
        term = Matrix{BigFloat}(I, size(A)...)
        total = copy(term)
        k = 2
        while norm(term) > big"1e-60"
            term = term * A / k
            total += term
            k += 1
        end
        total
    end
end

series_relerr(W, reference) = Float64(norm(big.(W) - reference) / norm(reference))

const UNDERFLOW_RTOL = Dict(Float32 => 2e-6, Float64 => 1e-12)

@testset "the recovery argument survives the scaling, $T" for T in REAL_ELTYPES
    for algorithm in (ScaledSquaring(), NativePade()), (label, X) in underflow_fixtures(T)

        # One nested testset per fixture, so that a failure names the shape it came from. Safe in
        # this file, where every fixture is a literal or carries its own `Xoshiro`, and nothing
        # depends on the global RNG state that `@testset` restores on entry.
        @testset "$(nameof(typeof(algorithm))), $label" begin
            reference = series_𝔄(X)
            original = copy(X)
            m = size(X, 1)

            @test series_relerr(𝔄(X, algorithm), reference) < UNDERFLOW_RTOL[T]
            # `𝔄` must not have written through to its argument, whatever it did to its own copy
            @test X == original

            # The in-place form, and the same scratch a second time: a rebuild that read one of the
            # kernel's own buffers rather than `X` would differ between the two calls. A workspace is
            # `2n × 2n`, so the odd fixture goes through `_𝔄_scratch` instead.
            scratch = iseven(m) ? workspace(T, m ÷ 2) : _𝔄_scratch(X, algorithm)
            first_call = copy(𝔄!(scratch, X, algorithm))
            second_call = copy(𝔄!(scratch, X, algorithm))
            @test first_call == second_call
            @test X == original
            @test series_relerr(first_call, reference) < UNDERFLOW_RTOL[T]
        end
    end
end

# The same rebuild on the arguments a retraction actually hands `𝔄`: the reduced `X = (B″)ᵀB′` of a
# lift, `6 × 6` here, so its blocks are `3 × 3`. Two properties of the fixtures are asserted rather
# than described, because the test means nothing without them.
#
#   * The blocks of `X = [A/2 𝕀; C A/2]` do not commute. If they did, the recovery recurrence and
#     the balancing could both be read off a scalar `2 × 2` calculation, and the fixture would not
#     exercise the matrix recurrence. The assertion is on the commutator of the two blocks that
#     carry the lift, `A/2` and `C`. It is *not* a nonnormality measure of `X`: `‖XXᵀ - XᵀX‖` says
#     nothing about whether two blocks commute, and the two properties are independent.
#   * The two scales are the two regimes. At `1e-3` the balanced argument is already below `θ`, so
#     `s = 0` and the kernel is handed `X′` itself; at `30` it is far above, so `X′` is divided and
#     the recovery loop runs, which is the only path on which the rebuilt argument is read.
#
# The reference is the 256-bit series rather than the copy in `test/helpers/`, so this measures the
# algorithm and not its transcription. Measured worst over thirty seeds and both algorithms:
# `0.6eps(T)` at the small lift and `48eps(T)` (`Float32`) or `94eps(T)` (`Float64`) at the large
# one; the bound leaves a factor of five.
@testset "the rebuilt argument on a reduced argument, $T" for T in REAL_ELTYPES
    for (k, scale) in enumerate((1e-3, 30.0))
        B = T(scale) * rand(Random.Xoshiro(800 + k), StiefelLieAlgHorMatrix{T}, 20, 3)
        B̂, B̄ = lift_factors(B)
        X = B̄' * B̂

        # The bound is the rounding of the two `3 × 3` products, so this fails only if the two
        # blocks commute to within that rounding.
        halfA, C = X[1:3, 1:3], X[4:6, 1:3]
        @test norm(halfA * C - C * halfA) > 8 * eps(T) * norm(halfA) * norm(C)

        # Both algorithms take `s` by the same rule from the same balanced norm, so one count covers
        # the loop below.
        θ = ScaledSquaring().θ
        X′ = similar(X)
        _balance!(X′, similar(X, 1, 6), X)
        s = opnorm₁(X′) > θ ? ceil(Int, log2(opnorm₁(X′) / θ)) : 0
        @test NativePade().θ == θ
        scale < 1 && @test s == 0
        scale > 1 && @test s ≥ 1

        for algorithm in (ScaledSquaring(), NativePade())
            original = copy(X)
            @test series_relerr(𝔄(X, algorithm), series_𝔄(X)) < 512 * eps(T)
            @test X == original
        end
    end
end

# A second call on the same workspace starts from what the first left in the scratch, so a buffer
# that is read before it is written shows here.
@testset "𝔄! does not depend on what the workspace held, $T" for T in REAL_ELTYPES
    for algorithm in ALGORITHMS
        ws = workspace(T, 3)
        large, small = argument(T, 3, 40, 1), argument(T, 3, 0.1, 2)
        𝔄!(ws, large, algorithm)
        result = 𝔄!(ws, small, algorithm)
        @test eltype(result) == T
        @test result == reference(small, algorithm)
    end
end

# A complex argument: its column sums of `abs` are real, but `colsum` has the element type of `X`, so
# the norm is the largest real part. `isless` has no method on two complex numbers. Base sums into
# that complex `colsum` in another order than `opnorm₁` sums into a real array, so the two norms can
# differ in the last bit, and at a norm on a threshold `θ ⋅ 2ˢ` the halving count can shift by one.
# The answer then differs at round-off: at most `3eps` relative in 20 such `ComplexF32` draws for
# either algorithm. The tests allow `10eps`, and check the norm against `opnorm₁` to `2eps`.
#
# The purely imaginary argument has real parts zero, so a norm of the real parts alone is 0 there:
# it halves nothing, and the kernel then sees an argument of norm 40.
const COMPLEX = map(complex, REAL_ELTYPES)

# a purely imaginary `2n × 2n` argument with one-norm `nrm`
function imaginary_argument(::Type{T}, n, nrm, seed) where {T}
    X = T.(im .* randn(Random.Xoshiro(seed), real(T), 2n, 2n))
    X .*= real(T)(nrm) / opnorm₁(X)
    X
end

complex_norm(X) = GeometricOptimizers._opnorm₁!(similar(X, (1, size(X, 2))), X)

@testset "𝔄! is the allocating 𝔄 on a complex argument, $T" for T in COMPLEX
    for algorithm in (ScaledSquaring(), NativePade()),
        X in (argument(T, 3, 0.1, 401), argument(T, 3, 40, 402), imaginary_argument(T, 3, 40, 403))

        ws = workspace(T, 3)
        result = 𝔄!(ws, X, algorithm)

        @test isapprox(complex_norm(X), opnorm₁(X); rtol = 2eps(real(T)))
        @test eltype(result) == T
        @test isapprox(result, reference(X, algorithm); rtol = 10eps(real(T)))
        # the allocating method of `src/` runs `𝔄!` in fresh scratch, with the same norm
        @test result == 𝔄(X, algorithm)
    end
end

# The norm on the threshold `θ ⋅ 2³`, where the halving count of `𝔄!` and of the reference can differ.
# On Julia 1.13 the count differs in 10 of the 200 `ComplexF32` draws, the first at seed 11, and in
# none of the `ComplexF64` draws.
@testset "𝔄! is the allocating 𝔄 on a complex argument at a threshold norm, $T" for T in COMPLEX
    for algorithm in (ScaledSquaring(), NativePade()), seed in 1:200

        ws = workspace(T, 3)
        X = argument(T, 3, algorithm.θ * 8, seed)
        result = 𝔄!(ws, X, algorithm)

        @test isapprox(complex_norm(X), opnorm₁(X); rtol = 2eps(real(T)))
        @test eltype(result) == T
        @test isapprox(result, reference(X, algorithm); rtol = 10eps(real(T)))
        @test result == 𝔄(X, algorithm)
    end
end

# `geodesic` of a complex lift runs `𝔄` through the norm above. The answer is `exp` of the lift.
@testset "geodesic of a complex lift with $(nameof(typeof(algorithm))), $T" for T in COMPLEX,
    algorithm in (ScaledSquaring(), NativePade())

    rng = Random.Xoshiro(500)
    for C in (StiefelLieAlgHorMatrix(SkewSymMatrix(randn(rng, T, 3, 3)), randn(rng, T, 5, 3), 8, 3),
        GrassmannLieAlgHorMatrix(randn(rng, T, 5, 3), 8, 3))
        Y = geodesic(C, algorithm)
        @test eltype(Y) == T
        @test Matrix(Y) ≈ exp(Matrix(C))
    end
end

@testset "𝔄! allocates nothing for $(nameof(typeof(algorithm))), $T" for T in REAL_ELTYPES,
    algorithm in (ScaledSquaring(), NativePade(), TaylorSeries())

    ws = workspace(T, 10)
    for nrm in NORMS
        X = argument(T, 10, nrm, 7)
        @test _measured_𝔄!(ws, X, algorithm) == 0
        result = @inferred 𝔄!(ws, X, algorithm)
        @test result === ws.𝔄X
        @test eltype(result) == T
    end
    # the control: the barrier does see an allocation
    @test _measured_𝔄(argument(T, 10, 0.1, 7), algorithm) > 0
end

# Under a tolerance, for the reason `test/helpers/allocations.jl` gives: on Windows the two readings
# are up to 96 bytes apart. 256 bytes is well below one extra `20 × 20` buffer, 1 600 bytes in
# `Float32`.
@testset "AugmentedPade allocates what exp allocates, $T" for T in REAL_ELTYPES
    ws = workspace(T, 10)
    for nrm in NORMS
        X = argument(T, 10, nrm, 8)
        measured = _measured_𝔄!(ws, X, AugmentedPade())
        @test n_independent(measured, _measured_exp(ws.augmented); tolerance = 256)
        @test measured > 0
        @test eltype(ws.𝔄X) == T
    end
end

# The portable algorithms on a device array, with scalar indexing an error. JLArrays multiplies with
# a generic loop and not with BLAS, so a BLAS may take the sums in another order. On OpenBLAS 0.3.30
# arm64 the two agree to the bit in every row; the test allows `100eps(T)` relative, the rounding of
# a product chain taken in another order. `TaylorSeries` only at the small argument, where its sum
# does not cancel.
@testset "𝔄! runs on a JLArray without scalar indexing, $T" for T in REAL_ELTYPES
    JLArrays.allowscalar(false)
    for (algorithm, nrm) in ((ScaledSquaring(), 0.1), (ScaledSquaring(), 40.0),
        (NativePade(), 0.1), (NativePade(), 40.0), (TaylorSeries(), 0.1))
        X = argument(T, 3, nrm, 9)
        ws = RetractionWorkspace(JLBackend(), T, 6, 3)
        result = 𝔄!(ws, JLArray(X), algorithm)
        @test result isa JLArray{T}
        @test eltype(result) == T
        @test isapprox(Array(result), reference(X, algorithm); rtol = 100eps(T))
    end

    # The random arguments above have off-diagonal blocks of one size, where the balancing factor is
    # one: `_balance!` multiplies the blocks by one and `_unbalance!` skips them. A reduced argument
    # has a factor far from one.
    #
    # `lift_factors` is from `src/` (imported at the top of this file), not a helper of the suite. It
    # returns the two `N × 2n` thin factors of a horizontal lift, `B′` and `B″` of the manual, here
    # named `B̂` and `B̄` as `𝔄(B̂, B̄)` of `src/` names them: `B̄_lift = B′(B″)ᵀ`, and `X = (B″)ᵀB′` is
    # the `2n × 2n` reduced argument that every exponential algorithm is actually evaluated on. See
    # the Exponential Algorithms page, "The notation this page uses".
    B̂, B̄ = lift_factors(T(30) * rand(Random.Xoshiro(10), StiefelLieAlgHorMatrix{T}, 20, 3))
    X = B̄' * B̂
    @test _balance!(similar(X), similar(X, 1, 6), X) != 1
    for algorithm in (ScaledSquaring(), NativePade())
        ws = RetractionWorkspace(JLBackend(), T, 6, 3)
        result = 𝔄!(ws, JLArray(X), algorithm)
        @test result isa JLArray{T}
        @test isapprox(Array(result), reference(X, algorithm); rtol = 100eps(T))
    end
end
