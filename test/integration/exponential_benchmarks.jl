# `benchmarks/ExponentialBenchmarks.jl`, the collectors and the renderers behind
# `scripts/exponential_kernels.jl` and the tables of `docs/src/exponential_algorithms.md`. What the
# script and the manual rest on, and what is asserted here:
#
#   * including the file prints nothing and runs no experiment;
#   * a collector returns numbers and renders nothing, and a renderer takes rows it did not
#     collect, so the two are usable apart and the manual can render its own selection;
#   * the settings are settings: the seed, the scales, the threshold, the variants, the sizes and
#     the repetition count reach the rows;
#   * a call leaves the global random stream and the BLAS thread count as it found them, the
#     second even when the body throws;
#   * the numbers are the package's own: the shipped combinations reproduce `𝔄!` to the bit, the
#     diagnostic scaled argument is the one the framework chose, and the 256-bit oracle agrees with
#     an independent reference.
#
# The sizes here are the smallest that still exercise each path; the manual's own settings are
# larger and are the script's business, not this file's.

using GeometricOptimizers
using GeometricOptimizers: 𝔄, AugmentedPade, TaylorKernel, PadeNewtonSchulz, PadeLAPACKLU,
                           PadeSimpleLU, _kernel_scratch, _scaled_𝔄!, opnorm₁
using LinearAlgebra: BLAS, norm
using Markdown
using Test
import Random

# Three draws from the global stream before and after the include, which is how this file watches
# that stream: comparing `Random.default_rng()` objects would compare an implementation detail.
function draws_after(f, seed = 2024)
    Random.seed!(seed)
    value = f()
    (value, rand(3))
end

const INCLUDE_LOG, INCLUDE_DRAWS = let (path, file) = mktemp()
    _, draws = draws_after() do
        redirect_stdout(file) do
            include(joinpath(
                @__DIR__, "..", "..", "benchmarks", "ExponentialBenchmarks.jl"))
        end
    end
    close(file)
    (read(path, String), draws)
end

const EB = ExponentialBenchmarks
const REFERENCE_DRAWS = last(draws_after(() -> nothing))

# A small, fixed set of variants, so that a change to the module's default list does not silently
# change what the assertions below are about.
const TWO = [(TaylorKernel(), true), (PadeNewtonSchulz(), false)]

# Rows this file wrote, not rows a collector returned: the renderers must take them.
const HANDWRITTEN = [(label = "first", value = 1.5, pair = (0.25, 4.0)),
    (label = "second", value = -20.0, pair = (1.0, 1.0))]

# A test-local kernel that stores a fresh copy of `X` into a caller-visible `Ref`, so the positive
# allocation control allocates on every Julia version regardless of escape analysis on views.
struct _AllocatingControlKernel <: GeometricOptimizers.ExponentialKernel
    sink::Base.RefValue{Matrix{Float64}}
end
GeometricOptimizers._kernel_name(::_AllocatingControlKernel) = "AllocatingControl"
function GeometricOptimizers._scaled_kernel!(
        scratch, X::AbstractMatrix, k::_AllocatingControlKernel)
    k.sink[] = copy(X)
    GeometricOptimizers._scaled_kernel!(scratch, X, TaylorKernel())
end

@testset "including the file is quiet and runs nothing" begin
    @test isempty(INCLUDE_LOG)
    @test INCLUDE_DRAWS == REFERENCE_DRAWS
    @test isdefined(EB, :report)
    @test isdefined(EB, :halving_rows)
end

@testset "collecting prints nothing" begin
    path, file = mktemp()
    redirect_stdout(file) do
        EB.halving_rows(; N = 10, n = 2, scales = (1.0,))
        EB.allocation_rows(; N = 10, n = 2, lift = 1, variants = TWO, scales = (1.0,))
    end
    close(file)
    @test isempty(read(path, String))
end

@testset "the settings reach the rows" begin
    sweep = EB.lift_sweep(Float64, 10, 2; seed = 7, scales = (1.0, 3.0))
    @test length(sweep) == 2
    @test size(Matrix(first(sweep))) == (10, 10)
    @test Matrix.(sweep) ==
          Matrix.(EB.lift_sweep(Float64, 10, 2; seed = 7, scales = (1.0, 3.0)))
    @test Matrix(first(sweep)) !=
          Matrix(first(EB.lift_sweep(Float64, 10, 2; seed = 8, scales = (1.0, 3.0))))

    # `θ` is the threshold of the halving rule, so a larger one asks for fewer halvings
    tight = EB.halving_rows(; N = 10, n = 2, θ = 0.25, scales = (3.0, 12.0))
    loose = EB.halving_rows(; N = 10, n = 2, θ = 4.0, scales = (3.0, 12.0))
    @test length(tight) == length(loose) == 2
    @test all(t.balanced_halvings > l.balanced_halvings for (t, l) in zip(tight, loose))
    agreement = EB.agreement_rows(; N = 10, n = 2, θ = 0.25, scales = (3.0,))
    @test all(row -> row.threshold_matches && row.equal, agreement)

    # `variants` selects the entries of every row field that holds one value per variant
    row = only(EB.accuracy_rows(Float32; N = 10, n = 2, variants = TWO, scales = (1.0,)))
    @test length(row.errors) == length(TWO)
    @test row.errors[1] != row.errors[2]
    @test length(only(EB.orthogonality_rows(; N = 10, n = 2, variants = TWO,
        scales = (1.0,))).departures) == length(TWO)
end

@testset "a call leaves the global stream and the BLAS threads as it found them" begin
    _, after = draws_after() do
        EB.halving_rows(; N = 10, n = 2, scales = (1.0,))
        EB.agreement_rows(; N = 10, n = 2, scales = (1.0,))
        EB.allocation_rows(; N = 10, n = 2, lift = 1, variants = TWO, scales = (1.0,))
    end
    @test after == REFERENCE_DRAWS

    # two threads first, so that a `timing_rows` that forgot to restore the setting leaves one
    # here whatever the machine's own count is
    original = BLAS.get_num_threads()
    try
        BLAS.set_num_threads(2)
        rows = EB.timing_rows(; repetitions = 1, threads = 1, variants = TWO,
            sizes = ((10, 2),), lifts = (1,), ns = (), scales = (1.0,))
        @test length(only(rows).times) == length(TWO)
        @test all(isfinite, only(rows).times)
        @test BLAS.get_num_threads() == 2

        @test_throws ErrorException EB.with_blas_threads(() -> error("stop"), 1)
        @test BLAS.get_num_threads() == 2
    finally
        BLAS.set_num_threads(original)
    end
end

@testset "the renderers take rows they did not collect" begin
    columns = [EB.Column("name", row -> row.label, EB.plain),
        EB.Column("value", row -> row.value, EB.fixed),
        EB.Column("span", row -> row.pair, EB.span),
        EB.indexed("low", :pair, 1, EB.sci)]

    lines = split(
        strip(String(take!(EB.text_table(IOBuffer(), columns, HANDWRITTEN;
            title = "a title")))),
        '\n')
    @test length(lines) == 2 + length(HANDWRITTEN)
    @test occursin("a title", lines[1])
    @test occursin("name", lines[2]) && occursin("span", lines[2])
    @test occursin("1.50", lines[3]) && occursin("2.50e-01 – 4.00e+00", lines[3])
    @test occursin("-20.00", lines[4])

    # the same columns and the same rows, as the manual renders them
    markdown = EB.markdown_table(columns, HANDWRITTEN)
    @test markdown isa Markdown.MD
    source = sprint(show, MIME("text/markdown"), markdown)
    @test count("\n", source) == 2 + length(HANDWRITTEN)
    @test occursin("| second |", source)
    @test occursin("-20.00", source)

    # a `Column`'s format is the whole of how a value is written
    @test only(EB.cells([EB.Column("v", row -> row.value, EB.sci)], first(HANDWRITTEN))) ==
          "1.50e+00"
    @test EB.plain((3, 3)) == "3"
    @test EB.plain((3, 7)) == "3–7"
    @test EB.sci(Inf) == "Inf"
end

@testset "the numbers are the package's own" begin
    # the check the script prints first: the framework at a shipped algorithm's kernel is that
    # algorithm. A `false` here is a benchmark measuring something the package does not do.
    agreement = EB.agreement_rows(; N = 10, n = 2, scales = (1.0, 3.0))
    @test length(agreement) == 4
    @test all(row -> row.equal && row.threshold_matches, agreement)

    X = EB.reduced(only(EB.lift_sweep(Float64, 10, 2; scales = (6.0,))))
    scratch = EB.shared_scratch(X)

    # the diagnostic argument is the framework's: the same halving count, and a norm under `θ`
    Y, s = EB.scaled_argument(scratch, X, TaylorKernel(), 0.5)
    @test s == last(_scaled_𝔄!(_kernel_scratch(X, TaylorKernel()), X, TaylorKernel(), 0.5))
    @test opnorm₁(Y) ≤ 0.5
    unbalanced, s_unbalanced = EB.scaled_argument(scratch, X, TaylorKernel(), 0.5;
        balance = false)
    @test s_unbalanced > s
    @test opnorm₁(unbalanced) ≤ 0.5

    # the oracle against a closed form: `𝔄` of a diagonal argument is `(eˣ - 1)/x` entrywise
    diagonal = [0.3 0.0; 0.0 -0.7]
    @test isapprox(EB.series_𝔄(diagonal),
        [expm1(0.3)/0.3 0.0; 0.0 expm1(-0.7)/(-0.7)]; rtol = 8eps(Float64))
    # and on the sweep's own argument, where only `AugmentedPade` is available to check it
    @test norm(EB.series_𝔄(X) - 𝔄(X, AugmentedPade())) / norm(EB.series_𝔄(X)) < 1e-8

    # the shipped combinations allocate nothing in a preallocated scratch, which is the claim the
    # barrier in `discard!` is there to make measurable; `_AllocatingControlKernel` writes a fresh
    # copy of `X` into a caller-visible `Ref`, so the control allocates on every Julia version
    portable = [(kernel, balance)
                for kernel in (TaylorKernel(), PadeNewtonSchulz())
                for balance in (false, true)]
    @test all(row -> row.bytes == 0,
        EB.allocation_rows(; N = 10, n = 2, lift = 1, scales = (6.0,), variants = portable))
    control = _AllocatingControlKernel(Ref(Matrix{Float64}(undef, 0, 0)))
    control_row = only(EB.allocation_rows(; N = 10, n = 2, lift = 1, scales = (6.0,),
        variants = [(control, false)]))
    @test control_row.bytes >= sizeof(X)
    @test size(control.sink[]) == size(X)

    # nothing outside `timing_rows` reads a clock, so a repeated call gives the same rows
    @test EB.halving_rows(; N = 10, n = 2, scales = (3.0,)) ==
          EB.halving_rows(; N = 10, n = 2, scales = (3.0,))
    @test EB.accuracy_rows(Float64; N = 10, n = 2, variants = TWO, scales = (3.0,)) ==
          EB.accuracy_rows(Float64; N = 10, n = 2, variants = TWO, scales = (3.0,))
end

@testset "the recorded arguments are read as they were written" begin
    Xs = EB.recorded_arguments(2)
    @test !isempty(Xs)
    @test all(X -> size(X) == (4, 4), Xs)

    row = only(EB.recorded_summary_rows(; ns = (2,)))
    @test row.dimension == 4
    @test row.sampled == length(Xs)
    @test first(row.norm) ≈ minimum(opnorm₁, Xs)
    @test last(row.norm) ≈ maximum(opnorm₁, Xs)
    @test last(row.balanced_halvings) ≤ last(row.halvings)

    accuracy = only(EB.recorded_accuracy_rows(; ns = (2,), variants = TWO))
    @test length(accuracy.errors) == length(TWO)
    @test all(<(1e-12), accuracy.errors)
    @test accuracy.augmented_pade > 0
end

# What `scripts/exponential_kernels.jl` calls, and the only assembly of the sections there is. One
# variant, because this runs the collectors at the script's own sizes and is the slowest thing in
# this file; the sections themselves are measured above.
@testset "report writes to its io, and quick leaves the timings out" begin
    io = IOBuffer()
    path, file = mktemp()
    redirect_stdout(file) do
        EB.report(io; quick = true, variants = [(TaylorKernel(), true)])
    end
    close(file)
    output = String(take!(io))

    @test isempty(read(path, String))
    @test occursin("bitwise equal", output)
    @test occursin("allocations of one 𝔄", output)
    @test !occursin("machine-dependent", output)
end
