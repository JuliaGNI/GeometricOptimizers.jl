# The four `ExponentialKernel`s and the one scaling-and-recovery framework they run inside.
#
# `src/retractions/exponential_kernels.jl` holds what used to be split between the package and
# `scripts/exponential_kernels.jl`: the Taylor and Padé+Newton--Schulz kernels the shipped algorithms
# use, and the two LU kernels that only the benchmarks ask for. Four properties here:
#
#   * every kernel computes `𝔄` — all four agree with the defining series summed at 256 bits, in both
#     precisions, at a lift needing no halving and one needing the recovery loop;
#   * the three Padé kernels apply the *same* denominator, so each leaves a small residual
#     `‖q₆W - p₆‖₁ / ‖p₆‖₁` at the argument it is handed;
#   * `PadeSimpleLU` factorizes once and back-substitutes each of the `2n` columns, which has to give
#     the same answer as the single `getrs!` of `PadeLAPACKLU` on all of them;
#   * `_kernel_scratch` gives each kernel the buffers it reads, the pivots or the solver included,
#     and the two portable kernels keep their scalar-indexing-free path.
#
# The reference is the series rather than `AugmentedPade`: at the small arguments here
# `AugmentedPade`'s own error is the larger of the two (issue K64 measured it), so it would be the
# thing being measured.

using GeometricOptimizers
using GeometricOptimizers: 𝔄, 𝔄!, ScaledSquaring, NativePade, AugmentedPade,
                           ExponentialKernel, TaylorKernel, PadeNewtonSchulz, PadeLAPACKLU,
                           PadeSimpleLU, _kernel, _kernel_name, _kernel_scratch, _scaled_𝔄!,
                           _scaled_kernel!, _pade_polynomials!, _balance_factor,
                           _apply_balance!, _𝔄_scratch, opnorm₁, lift_factors,
                           StiefelLieAlgHorMatrix
using LinearAlgebra: LinearAlgebra, I, norm, opnorm
using JLArrays: JLArray
import JLArrays
using Test
import Random

include("../helpers/eltypes.jl")

const KERNELS = (TaylorKernel(), PadeNewtonSchulz(), PadeLAPACKLU(), PadeSimpleLU())
const PADE_KERNELS = (PadeNewtonSchulz(), PadeLAPACKLU(), PadeSimpleLU())

# The defining series at 256 bits, until a term is below `1e-60`. Independent of every kernel below
# and of the copies in `test/helpers/reference_retractions.jl`.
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

# The reduced argument `X = (B″)ᵀB′` of a lift, which is what a retraction hands `𝔄`.
function reduced(::Type{T}, scale, seed) where {T}
    B = T(scale) * rand(Random.Xoshiro(seed), StiefelLieAlgHorMatrix{T}, 20, 3)
    B̂, B̄ = lift_factors(B)
    B̄' * B̂
end

# The argument a kernel is handed: `X` balanced and divided by `2ˢ`, which is what the framework does
# before it calls one. Spelled out here so that the denominator tests below can take the polynomials
# at exactly that argument.
function scaled_argument(X::AbstractMatrix{T}, θ) where {T}
    colsum = similar(X, T, (1, size(X, 1)))
    t = _balance_factor(colsum, X)
    X′ = similar(X)
    _apply_balance!(X′, X, t)
    nrm = opnorm₁(X′)
    s = nrm > θ ? ceil(Int, log2(nrm / θ)) : 0
    X′ ./ T(2)^s, s
end

# `1e-3` leaves `s = 0`, `30` needs `s = 9`: the recovery loop runs for the second and not the first,
# so the pair separates the kernel from the framework around it.
const SCALES = (1e-3, 30.0)

# Measured worst relative error over the eight seeds and both scales, for all four kernels:
# `1.4eps(T)` in `Float32` and `12eps(T)` in `Float64`. `512eps(T)` leaves a factor of forty.
@testset "every kernel computes 𝔄, $T" for T in REAL_ELTYPES
    for kernel in KERNELS, (k, scale) in enumerate(SCALES), seed in 1:8
        X = reduced(T, scale, 100k + seed)
        reference = series_𝔄(X)
        scratch = _kernel_scratch(X, kernel)
        W, s = _scaled_𝔄!(scratch, X, kernel, 0.5)

        @test W === scratch.𝔄X
        @test eltype(W) == T
        @test s == (scale < 1 ? 0 : 9)
        @test series_relerr(W, reference) < 512 * eps(T)
    end
end

# The shipped algorithms are the framework at a kernel, so this has to be an identity and not an
# approximation: a `𝔄!` that read another threshold, another kernel or another balancing policy
# would show here.
@testset "the shipped algorithms are the framework at their kernel, $T" for T in REAL_ELTYPES
    for (algorithm, kernel) in ((ScaledSquaring(), TaylorKernel()),
            (NativePade(), PadeNewtonSchulz())),
        (k, scale) in enumerate(SCALES)

        @test _kernel(algorithm) === kernel

        X = reduced(T, scale, 300 + k)
        scratch = _kernel_scratch(X, kernel)
        @test first(_scaled_𝔄!(scratch, X, kernel, algorithm.θ)) == 𝔄(X, algorithm)
        @test _𝔄_scratch(X, algorithm) isa NamedTuple
        @test keys(_𝔄_scratch(X, algorithm)) == keys(scratch)
    end
end

# `q₆⁻¹p₆` is what all three Padé kernels compute, by three different routes, so all three leave a
# small residual at the argument they were handed. Measured worst over the eight seeds:
# `3.8e-7` (`3.2eps`) in `Float32` and `7.0e-16` (`3.2eps`) in `Float64`, for each of the three;
# `32eps(T)` leaves a factor of ten. The residual is relative to `‖p₆‖₁`, as issue #67 asks.
@testset "the Padé denominator is applied, $T" for T in REAL_ELTYPES
    for kernel in PADE_KERNELS, seed in 1:8

        X = reduced(T, 10.0, 400 + seed)
        Y, _ = scaled_argument(X, 0.5)
        @test opnorm₁(Y) ≤ T(0.5)

        scratch = _kernel_scratch(Y, kernel)
        p, q = map(copy, _pade_polynomials!(scratch, Y))
        W = copy(_scaled_kernel!(scratch, Y, kernel))

        @test eltype(W) == T
        @test opnorm(q * W - p, 1) / opnorm(p, 1) < 32 * eps(T)
        # the polynomials are the shared calculation, not three transcriptions of it
        @test (p, q) ==
              map(copy, _pade_polynomials!(_kernel_scratch(Y, PadeNewtonSchulz()), Y))
    end
end

# One factorization, `2n` right-hand sides. `PadeSimpleLU` reuses the factorization across the
# columns and `PadeLAPACKLU` passes all of them to one `getrs!`; the two are the same solve, so they
# agree to the conditioning of `q₆`, which `θ ≤ 1/2` keeps within `0.257` of the identity. Measured
# worst difference over the eight seeds: `2.4eps(T)` in both precisions.
#
# The per-column loop is what could silently go wrong: a factorization taken inside it would still
# give the right answer, and a factorization reused *after* being overwritten would not. The second
# assertion runs the kernel twice on one scratch, which is where a solver left in a spent state shows.
@testset "PadeSimpleLU factorizes once for every right-hand side, $T" for T in REAL_ELTYPES
    for seed in 1:8
        X = reduced(T, 10.0, 500 + seed)
        Y, _ = scaled_argument(X, 0.5)

        simple = _kernel_scratch(Y, PadeSimpleLU())
        lapack = _kernel_scratch(Y, PadeLAPACKLU())
        by_column = copy(_scaled_kernel!(simple, Y, PadeSimpleLU()))
        all_at_once = copy(_scaled_kernel!(lapack, Y, PadeLAPACKLU()))

        @test size(by_column, 2) == 6
        @test isapprox(by_column, all_at_once; rtol = 32 * eps(T))
        # every column, not only the first: a loop that solved one and copied it would pass a
        # norm-based check on a nearly constant answer and fail this
        for j in axes(by_column, 2)
            @test isapprox(by_column[:, j], all_at_once[:, j]; rtol = 32 * eps(T))
        end
        # the same scratch a second time
        @test copy(_scaled_kernel!(simple, Y, PadeSimpleLU())) == by_column
    end
end

# `_kernel_scratch` has to give each kernel exactly the buffers its `_scaled_kernel!` reads. A
# missing one is a `MethodError` on a `NamedTuple` field and not a wrong number, so the assertions
# are on the field names; the calls above are what show that the buffers are the right size.
@testset "each kernel gets the scratch it reads, $T" for T in REAL_ELTYPES
    X = reduced(T, 10.0, 600)
    common = (:𝔄X, :𝕀_small2, :colsum, :s₁, :s₂, :s₃)

    for kernel in KERNELS
        names = keys(_kernel_scratch(X, kernel))
        @test all(in(names), common)
    end

    @test keys(_kernel_scratch(X, TaylorKernel())) == common
    @test :s₈ in keys(_kernel_scratch(X, PadeNewtonSchulz()))
    @test :ipiv in keys(_kernel_scratch(X, PadeLAPACKLU()))
    @test :lu in keys(_kernel_scratch(X, PadeSimpleLU()))

    # the pivot vector is LAPACK's own integer type and as long as the argument
    pivots = _kernel_scratch(X, PadeLAPACKLU()).ipiv
    @test pivots isa Vector{LinearAlgebra.BlasInt}
    @test length(pivots) == size(X, 1)

    # neither LU kernel gets a Newton--Schulz buffer it would not read
    @test !(:s₈ in keys(_kernel_scratch(X, PadeLAPACKLU())))
    @test !(:s₈ in keys(_kernel_scratch(X, PadeSimpleLU())))
end

# The portable two keep the property the shipped algorithms rest on: matrix products and reductions
# only, which a `JLArray` with scalar indexing forbidden is what tests without a GPU. The two LU
# kernels are documented CPU-only, and this is what says so — `getrf!` has no method for a device
# array, and `SimpleSolvers`' solver holds a host vector.
@testset "the portable kernels need no scalar indexing, $T" for T in REAL_ELTYPES
    JLArrays.allowscalar(false)
    X = reduced(T, 10.0, 700)
    reference = series_𝔄(X)

    for kernel in (TaylorKernel(), PadeNewtonSchulz())
        device = JLArray(X)
        scratch = _kernel_scratch(device, kernel)
        W, s = _scaled_𝔄!(scratch, device, kernel, 0.5)
        @test W isa JLArray{T}
        @test s > 0
        # JLArrays multiplies with a generic loop rather than BLAS, so the products can round
        # differently; the bound is the one `modified_exponential.jl` uses for the same comparison
        @test series_relerr(Array(W), reference) < 512 * eps(T)
    end

    for kernel in (PadeLAPACKLU(), PadeSimpleLU())
        device = JLArray(X)
        @test_throws Exception _scaled_𝔄!(_kernel_scratch(device, kernel), device, kernel, 0.5)
    end
end
