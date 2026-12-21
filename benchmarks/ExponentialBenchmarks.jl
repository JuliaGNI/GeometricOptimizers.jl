"""
    ExponentialBenchmarks

The measurements of ``\\mathfrak{A}`` that issues #52, #63 and #67 ask for: which kernel, which way
of applying the Padé denominator, which threshold `θ`, and whether the argument is balanced before
the halvings are counted.

Every variant runs the package's own `GeometricOptimizers._scaled_𝔄!` at one of the four
`GeometricOptimizers.ExponentialKernel`s, so there is no second implementation of the framework to
drift from the shipped one; `agreement_rows` asserts that the two combinations the package ships
reproduce `GeometricOptimizers.𝔄!` to the bit.

Collecting a measurement and writing it out are separate: every `*_rows` function returns numbers in
a `Vector` of `NamedTuple`s and prints nothing, and `text_table` and `markdown_table` turn a row
vector and a `Column` vector into output. `scripts/exponential_kernels.jl` runs all of them,
and `docs/src/exponential_algorithms.md` renders the deterministic ones into the manual.

Including this file defines these functions and runs no experiment.

Only `timing_rows` measures time, and it is the one function here whose figures are expected to
differ from run to run. The others are deterministic in the sense that repeating a call on one
machine, with one Julia version, one BLAS library and one BLAS thread count, gives the same
numbers: the inputs are drawn from a local, seeded stream and nothing is timed. They are *not*
promised to agree digit for digit with another machine's. The halving counts and the norms of the
inputs are integer or near-integer and do travel; the errors, the residuals and the byte counts
depend on the order BLAS sums a product in and on what the compiler elides, so quote them with the
configuration that produced them.
"""
module ExponentialBenchmarks

using GeometricOptimizers
using GeometricOptimizers: 𝔄, 𝔄!, ScaledSquaring, NativePade, AugmentedPade,
                           ExponentialKernel, TaylorKernel, PadeNewtonSchulz, PadeLAPACKLU,
                           PadeSimpleLU, RetractionWorkspace, StiefelLieAlgHorMatrix,
                           _kernel, _kernel_name, _kernel_scratch, _pade_polynomials!,
                           _scaled_kernel!, _scaled_𝔄!, lift_factors, opnorm₁
using KernelAbstractions: CPU
using LinearAlgebra: LinearAlgebra, BLAS, I, cond, norm, opnorm
using Markdown
using Printf
import Random

export Column, text_table, markdown_table

# ---------------------------------------------------------------------------------------------
# Settings. Every function below takes these as keyword arguments; the constants are the defaults
# that the manual and `scripts/exponential_kernels.jl` share.

"The four kernels, in the order every table writes them."
const KERNELS = (TaylorKernel(), PadeNewtonSchulz(), PadeLAPACKLU(), PadeSimpleLU())

"Kernel and balancing policy: the eight combinations the framework admits."
const VARIANTS = [(kernel, balance) for kernel in KERNELS for balance in (false, true)]

"The threshold both shipped algorithms default to, and the one every comparison holds fixed."
const THETA = 0.5

"The seed of the lift sweep, which is `scripts/retraction_sweep.jl`'s, so the rows agree with it."
const SWEEP_SEED = 1234

"The lift norms of the sweep, as multiples of one random draw. `scripts/retraction_sweep.jl`'s."
const SWEEP_SCALES = (0.1, 1.0, 3.0, 6.0, 12.0, 30.0, 60.0, 120.0)

"The half-dimensions `n` of the recorded linear-wave arguments in `scripts/data/`."
const RECORDED_N = (2, 5, 10, 15)

"Repetitions of a timed call; the figure reported is their minimum."
const REPETITIONS = 50

"Where `scripts/linear_wave_lifts.jl` wrote the recorded arguments."
const DATA_DIR = joinpath(dirname(@__DIR__), "scripts", "data")

variant_label((kernel, balance)) = _kernel_name(kernel) * (balance ? ", bal." : "")

# ---------------------------------------------------------------------------------------------
# The inputs.

@doc """
    lift_sweep(T = Float64, N = 20, n = 3; seed = SWEEP_SEED, scales = SWEEP_SCALES)

The lift sweep of the retraction measurements: one `StiefelLieAlgHorMatrix` per scale, each drawn
after the one before it.

The draws come from a local `Random.Xoshiro(seed)` rather than from the default stream, so a call
leaves the global stream alone. `Xoshiro(seed)` and the default stream after `Random.seed!(seed)`
are the same sequence, so these are the lifts of `scripts/retraction_sweep.jl` and of the sweep
`docs/src/exponential_algorithms.md` draws, row for row.
"""
function lift_sweep(::Type{T} = Float64, N::Integer = 20, n::Integer = 3;
        seed::Integer = SWEEP_SEED, scales = SWEEP_SCALES) where {T}
    rng = Random.Xoshiro(seed)
    [T(s) * rand(rng, StiefelLieAlgHorMatrix{T}, N, n) for s in scales]
end

"""
    reduced(B)

The reduced argument ``X = (B'')^TB'`` of a lift, which is what a retraction hands `𝔄`.
"""
reduced(B) = ((B′, B″) = lift_factors(B); B″' * B′)

"""
    recorded_arguments(n; dir = DATA_DIR)

The arguments `𝔄` was handed while the symplectic autoencoder of the linear-wave experiment trained,
at half-dimension `n`, as `scripts/linear_wave_lifts.jl` wrote them.
"""
function recorded_arguments(n::Integer; dir = DATA_DIR)
    path = joinpath(dir, @sprintf("linear_wave_lifts_n%02d.csv", n))
    map(eachline(path)) do line
        fields = split(line, ',')
        m = parse(Int, fields[2])
        reshape(parse.(Float64, fields[3:end]), m, m)
    end
end

# ---------------------------------------------------------------------------------------------
# Running the framework.

# Every kernel's buffers at once, so one scratch serves a whole row of variants: the Newton--Schulz
# buffer, the pivot vector and the `SimpleSolvers` solver on top of what the Padé polynomials and the
# framework read. A kernel takes the fields it reads and ignores the rest.
function shared_scratch(X::AbstractMatrix)
    merge(_kernel_scratch(X, PadeNewtonSchulz()), _kernel_scratch(X, PadeLAPACKLU()),
        _kernel_scratch(X, PadeSimpleLU()))
end

# The result of one variant, copied out of the scratch it was written into.
function evaluate(scratch, X::AbstractMatrix, kernel::ExponentialKernel, balance::Bool, θ)
    W, s = _scaled_𝔄!(scratch, X, kernel, θ; balance = balance)
    copy(W), s
end

relative_error(W, reference) = norm(W - reference) / norm(reference)

"""
    scaled_argument(scratch, X, kernel = TaylorKernel(), θ = THETA; balance = true)

The argument a kernel is handed inside the framework, and the halving count: `X` balanced and
divided by ``2^s``, with ``\\|X'/2^s\\|_1 \\leq θ``.

The framework does not return that argument, but it does leave the balanced `X′` in `scratch.s₁`:
the recovery loop needs it unscaled, so it is rebuilt there (issue #207). The
halving count is the `s` [`_scaled_𝔄!`](@ref) returned for the same `X`, `kernel`, `θ` and
`balance`, not a second reading of the halving rule, so a change to that rule reaches these rows
instead of being shadowed by a copy of it here.

`scratch` is overwritten, as by any call to the framework.
"""
function scaled_argument(
        scratch, X::AbstractMatrix{T}, kernel::ExponentialKernel = TaylorKernel(),
        θ = THETA; balance::Bool = true) where {T}
    _, s = _scaled_𝔄!(scratch, X, kernel, θ; balance = balance)
    scratch.s₁ ./ T(2)^s, s
end

"""
    series_𝔄(X; precision = 256, tolerance = big"1e-60")

The defining series of ``\\mathfrak{A}`` summed in `precision`-bit arithmetic until a term falls
below `tolerance`, as `Float64`.

An accuracy oracle independent of everything measured here: it sums the same series the Taylor
kernel sums, but far enough below the `Float64` round-off of the values compared against it that
its own error does not enter. On the recorded arguments, whose norm is one and whose powers decay
from the second term on, that is a wide margin; it is why these tables measure against the series
rather than against [`AugmentedPade`](@ref), whose own error is the larger of the two there.
"""
function series_𝔄(X::AbstractMatrix; precision::Integer = 256, tolerance = big"1e-60")
    setprecision(BigFloat, precision) do
        A = big.(X)
        term = Matrix{BigFloat}(I, size(A)...)
        total = copy(term)
        k = 2
        while norm(term) > tolerance
            term = term * A / k
            total += term
            k += 1
        end
        Float64.(total)
    end
end

# ---------------------------------------------------------------------------------------------
# The deterministic rows: norms, halving counts, errors and residuals. None of these measures time.

"""
    agreement_rows(; T = Float64, N = 200, n = 10, θ = THETA, kwargs...)

Whether the framework at a shipped algorithm's kernel reproduces that algorithm's `𝔄!` to the bit,
on every lift of the sweep. A `false` in the `equal` column is a benchmark measuring something the
package does not do.
"""
function agreement_rows(; T::Type = Float64, N::Integer = 200, n::Integer = 10, θ = THETA,
        kwargs...)
    map(Iterators.product(lift_sweep(T, N, n; kwargs...),
        (ScaledSquaring(θ), NativePade(θ)))) do (B, algorithm)
        X = reduced(B)
        ws = RetractionWorkspace(CPU(), T, N, n)
        W, _ = evaluate(
            _kernel_scratch(X, _kernel(algorithm)), X, _kernel(algorithm), true, θ)
        (algorithm = nameof(typeof(algorithm)), lift_norm = norm(Matrix(B)),
            threshold_matches = algorithm.θ == θ, equal = W == 𝔄!(ws, X, algorithm))
    end |> vec
end

"""
    halving_rows(; T = Float64, N = 20, n = 3, θ = THETA, kwargs...)

What the balancing does to the halving count on the sweep: the one-norm of the reduced argument and
of its balanced similar matrix, and the `s` each of the two asks for.
"""
function halving_rows(;
        T::Type = Float64, N::Integer = 20, n::Integer = 3, θ = THETA, kwargs...)
    map(lift_sweep(T, N, n; kwargs...)) do B
        X = reduced(B)
        scratch = _kernel_scratch(X, TaylorKernel())
        _, s = evaluate(scratch, X, TaylorKernel(), false, θ)
        _, s_balanced = evaluate(scratch, X, TaylorKernel(), true, θ)
        balanced = opnorm₁(scratch.s₁)
        (lift_norm = norm(Matrix(B)), norm = opnorm₁(X), halvings = s,
            balanced_norm = balanced, balanced_halvings = s_balanced)
    end
end

"""
    accuracy_rows(T = Float64; N = 20, n = 3, θ = THETA, variants = VARIANTS, kwargs...)

The relative error of every variant on the sweep, against [`AugmentedPade`](@ref) in `Float64`. The
`errors` field holds one value per entry of `variants`, in that order.
"""
function accuracy_rows(::Type{T} = Float64; N::Integer = 20, n::Integer = 3, θ = THETA,
        variants = VARIANTS, kwargs...) where {T}
    map(lift_sweep(Float64, N, n; kwargs...)) do B
        X = reduced(B)
        reference = 𝔄(X, AugmentedPade())
        XT = T.(X)
        scratch = shared_scratch(XT)
        errors = map(variants) do (kernel, balance)
            W, _ = evaluate(scratch, XT, kernel, balance, θ)
            relative_error(Float64.(W), reference)
        end
        _, s = evaluate(scratch, XT, TaylorKernel(), false, θ)
        _, s_balanced = evaluate(scratch, XT, TaylorKernel(), true, θ)
        (lift_norm = norm(Matrix(B)), halvings = s, balanced_halvings = s_balanced,
            errors = errors)
    end
end

"""
    orthogonality_rows(; N = 200, n = 10, θ = THETA, variants = VARIANTS, kwargs...)

``\\|Y^TY - \\mathbb{I}\\|`` of the retracted point ``Y = (\\mathbb{I} + B'W(B'')^T)E``, which is
what `check` measures for a Stiefel point, for every variant on the sweep.
"""
function orthogonality_rows(; N::Integer = 200, n::Integer = 10, θ = THETA,
        variants = VARIANTS, kwargs...)
    E = Matrix{Float64}(I, N, n)
    map(lift_sweep(Float64, N, n; kwargs...)) do B
        B′, B″ = lift_factors(B)
        X = B″' * B′
        scratch = shared_scratch(X)
        departures = map(variants) do (kernel, balance)
            W, _ = evaluate(scratch, X, kernel, balance, θ)
            Y = E + B′ * (W * (B″' * E))
            norm(Y' * Y - I)
        end
        (lift_norm = norm(Matrix(B)), departures = departures)
    end
end

"""
    recorded_summary_rows(; ns = RECORDED_N, θ = THETA, kwargs...)

The recorded linear-wave arguments as the halving rule sees them: the span of the one-norm, of the
one-norm of the quadratic lower-left block, and of the balanced one-norm, with the halving counts
before and after balancing.
"""
function recorded_summary_rows(; ns = RECORDED_N, θ = THETA, kwargs...)
    map(ns) do n
        Xs = recorded_arguments(n; kwargs...)
        scratch = _kernel_scratch(first(Xs), TaylorKernel())
        balanced_norm(X) = (
            evaluate(scratch, X, TaylorKernel(), true, θ); opnorm₁(scratch.s₁))
        halvings(X, balance) = last(evaluate(scratch, X, TaylorKernel(), balance, θ))
        (dimension = 2n, sampled = length(Xs), norm = extrema(opnorm₁, Xs),
            block_norm = extrema(X -> opnorm₁(X[(n + 1):end, 1:n]), Xs),
            balanced_norm = extrema(balanced_norm, Xs),
            halvings = extrema(X -> halvings(X, false), Xs),
            balanced_halvings = extrema(X -> halvings(X, true), Xs))
    end
end

"""
    recorded_accuracy_rows(; ns = RECORDED_N, θ = THETA, variants = VARIANTS, kwargs...)

The worst relative error of every variant over the recorded arguments at each dimension, against
[`series_𝔄`](@ref), with [`AugmentedPade`](@ref)'s own error beside it. This is the measurement
behind known issue K64.
"""
function recorded_accuracy_rows(; ns = RECORDED_N, θ = THETA, variants = VARIANTS, kwargs...)
    map(ns) do n
        Xs = recorded_arguments(n; kwargs...)
        references = map(series_𝔄, Xs)
        scratch = shared_scratch(first(Xs))
        errors = map(variants) do (kernel, balance)
            maximum(zip(Xs, references)) do (X, reference)
                relative_error(first(evaluate(scratch, X, kernel, balance, θ)), reference)
            end
        end
        augmented = maximum(
            ((X, reference),) -> relative_error(𝔄(X, AugmentedPade()), reference),
            zip(Xs, references))
        (dimension = 2n, errors = errors, augmented_pade = augmented)
    end
end

"""
    denominator_rows(; N = 200, n = 10, θ = THETA, kwargs...)

Issue #67 at the argument the kernel is actually handed: the one-norm of that argument, the
one-norm condition number of the Padé denominator there, and the residual
``\\|q_6W - p_6\\|_1/\\|p_6\\|_1`` that each of the three ways of applying it leaves.
"""
function denominator_rows(; N::Integer = 200, n::Integer = 10, θ = THETA,
        kernels = (PadeNewtonSchulz(), PadeLAPACKLU(), PadeSimpleLU()), kwargs...)
    map(lift_sweep(Float64, N, n; kwargs...)) do B
        X = reduced(B)
        scratch = shared_scratch(X)
        Y, _ = scaled_argument(scratch, X, TaylorKernel(), θ)
        p, q = map(copy, _pade_polynomials!(scratch, Y))
        residuals = map(kernels) do kernel
            W = copy(_scaled_kernel!(scratch, Y, kernel))
            opnorm(q * W - p, 1) / opnorm(p, 1)
        end
        (lift_norm = norm(Matrix(B)), scaled_norm = opnorm(Y, 1), condition = cond(q, 1),
            residuals = residuals)
    end
end

"""
    theta_rows(; N = 200, n = 10, lift = 6, thetas = (0.25, 0.5, 1.0, 2.0, 4.0), kwargs...)

What a larger threshold buys and costs, balanced, on one lift of the sweep: the halving count and
the relative error at each `θ`, for the kernels that tolerate one above `1/2`.
[`NativePade`](@ref) refuses `θ > 1/2`, so its kernel is left out.
"""
function theta_rows(; N::Integer = 200, n::Integer = 10, lift::Integer = 6,
        thetas = (0.25, 0.5, 1.0, 2.0, 4.0),
        kernels = (TaylorKernel(), PadeLAPACKLU(), PadeSimpleLU()), kwargs...)
    B = lift_sweep(Float64, N, n; kwargs...)[lift]
    X = reduced(B)
    reference = 𝔄(X, AugmentedPade())
    scratch = shared_scratch(X)
    map(Iterators.product(thetas, kernels)) do (θ, kernel)
        W, s = evaluate(scratch, X, kernel, true, θ)
        (kernel = _kernel_name(kernel), θ = θ, halvings = s,
            error = relative_error(W, reference))
    end |> vec
end

# ---------------------------------------------------------------------------------------------
# Allocations and timings.

# The barrier the allocation figure is measured through. `_scaled_𝔄!` returns `(W, s)`, and that
# tuple is heap-allocated wherever it escapes the call; returning `nothing` from a function the
# compiler may not inline keeps it from escaping, so `@allocated` of a call to this measures the
# matrix buffers the framework asks for and nothing else. Without the barrier every variant reports
# the tuple and reads as allocating.
@noinline function discard!(
        scratch, X::AbstractMatrix, kernel::ExponentialKernel, balance::Bool, θ)
    _scaled_𝔄!(scratch, X, kernel, θ; balance = balance)
    nothing
end

function _min_allocated(n::Int, scratch, X::AbstractMatrix, kernel::ExponentialKernel,
        balance::Bool, θ)
    discard!(scratch, X, kernel, balance, θ)
    bytes = typemax(Int)
    for _ in 1:n
        bytes = min(bytes, @allocated discard!(scratch, X, kernel, balance, θ))
    end
    bytes
end

"""
    allocation_rows(; N = 200, n = 10, lift = 6, θ = THETA, variants = VARIANTS, kwargs...)

The bytes one ``\\mathfrak{A}`` allocates in a preallocated scratch, per variant, as the minimum
of 5 warm readings. Deterministic, and `0` for every variant that the shipped algorithms use.
"""
function allocation_rows(; N::Integer = 200, n::Integer = 10, lift::Integer = 6, θ = THETA,
        variants = VARIANTS, kwargs...)
    X = reduced(lift_sweep(Float64, N, n; kwargs...)[lift])
    scratch = shared_scratch(X)
    map(variants) do (kernel, balance)
        (variant = variant_label((kernel, balance)),
            bytes = _min_allocated(5, scratch, X, kernel, balance, θ))
    end
end

# The best of `repetitions` calls, in μs, after one warm-up call.
function best(f, repetitions::Integer)
    f()
    minimum(1:repetitions) do _
        t₀ = time_ns()
        f()
        (time_ns() - t₀) / 1e3
    end
end

"""
    with_blas_threads(f, threads)

Run `f` with BLAS on `threads` threads and restore the setting afterwards, whatever `f` does.
"""
function with_blas_threads(f, threads::Integer)
    previous = BLAS.get_num_threads()
    BLAS.set_num_threads(threads)
    try
        f()
    finally
        BLAS.set_num_threads(previous)
    end
end

"""
    timing_inputs(; sizes = ((20, 3), (200, 10), (500, 50)), lifts = (2, 6), ns = RECORDED_N)

The labelled argument sets the timings run on: two lifts of the sweep at each Stiefel size, and the
recorded arguments at each dimension.
"""
function timing_inputs(; sizes = ((20, 3), (200, 10), (500, 50)), lifts = (2, 6),
        ns = RECORDED_N, kwargs...)
    inputs = Pair{String, Vector{Matrix{Float64}}}[]
    for (N, n) in sizes
        Bs = lift_sweep(Float64, N, n; kwargs...)
        for lift in lifts
            label = @sprintf("St(%d,%d) ‖B̄‖≈%d", N, n, round(Int, norm(Matrix(Bs[lift]))))
            push!(inputs, label => [reduced(Bs[lift])])
        end
    end
    for n in ns
        push!(inputs, "linear wave, 2n = $(2n)" => recorded_arguments(n))
    end
    inputs
end

"""
    timing_rows(; θ = THETA, repetitions = REPETITIONS, threads = 1, variants = VARIANTS, kwargs...)

The cost of one ``\\mathfrak{A}`` per variant, in μs: the minimum of `repetitions` calls, averaged
over the arguments of each input set, with BLAS on `threads` threads.

**Machine-dependent.** This is the one function here that measures time, and its figures are
illustrative only; every other row vector is reproducible.
"""
function timing_rows(; θ = THETA, repetitions::Integer = REPETITIONS, threads::Integer = 1,
        variants = VARIANTS, kwargs...)
    inputs = timing_inputs(; kwargs...)
    with_blas_threads(threads) do
        map(inputs) do (label, Xs)
            scratch = shared_scratch(first(Xs))
            times = map(variants) do (kernel, balance)
                total = sum(Xs) do X
                    best(() -> discard!(scratch, X, kernel, balance, θ), repetitions)
                end
                total / length(Xs)
            end
            (input = label, times = times)
        end
    end
end

# ---------------------------------------------------------------------------------------------
# Rendering. A `Column` says what to take from a row and how to write it; nothing above knows about
# either.

"""
    Column(header, value, format = sci)

One column of a rendered table: its heading, what it reads from a row, and how that is written.
"""
struct Column{V, F}
    header::String
    value::V
    format::F
end

Column(header, value) = Column(header, value, sci)

"A number in scientific notation, and `Inf` or `NaN` as themselves."
sci(x) = isfinite(x) ? (@sprintf "%.2e" x) : string(x)

"A number with two decimals, and `Inf` or `NaN` as themselves."
fixed(x) = isfinite(x) ? (@sprintf "%.2f" x) : string(x)

"An integer, or a `(low, high)` extremum pair as `low–high`."
plain(x) = string(x)
plain(x::Tuple) = first(x) == last(x) ? string(first(x)) : "$(first(x))–$(last(x))"

"A `(low, high)` extremum pair in scientific notation."
span(x::Tuple) = sci(first(x)) * " – " * sci(last(x))

"""
    indexed(header, field, i, format = sci)

A `Column` reading the `i`-th entry of a row's `field`, for the row fields that hold one value per
variant.
"""
function indexed(header, field::Symbol, i::Integer, format = sci)
    Column(header, row -> getfield(row, field)[i], format)
end

"""
    variant_columns(field; variants = VARIANTS, format = sci)

One `Column` per variant, reading that variant's entry of `field`.
"""
function variant_columns(field::Symbol; variants = VARIANTS, format = sci)
    [indexed(variant_label(variant), field, i, format)
     for (i, variant) in enumerate(variants)]
end

cells(columns, row) = [column.format(column.value(row)) for column in columns]

"""
    text_table(io, columns, rows; title = nothing)

The rows as a fixed-width text table, for a script's output.
"""
function text_table(io::IO, columns, rows; title = nothing)
    title === nothing || println(io, "\n== ", title, " ==")
    body = [cells(columns, row) for row in rows]
    widths = [maximum(length, [column.header; [line[i] for line in body]])
              for (i, column) in enumerate(columns)]
    write_line(values) = println(io, join(lpad.(values, widths), "  "))
    write_line([column.header for column in columns])
    foreach(write_line, body)
    io
end

"""
    markdown_table(columns, rows)

The rows as a `Markdown.MD`, which Documenter renders as a table.
"""
function markdown_table(columns, rows)
    io = IOBuffer()
    println(io, "| ", join((column.header for column in columns), " | "), " |")
    println(io, "|", repeat("---|", length(columns)))
    for row in rows
        println(io, "| ", join(cells(columns, row), " | "), " |")
    end
    Markdown.parse(String(take!(io)))
end

# ---------------------------------------------------------------------------------------------
# The sections, each a title, a column vector and the rows behind them.

"""
    halving_columns()

The columns of [`halving_rows`](@ref), which the manual renders beside the balancing derivation.
"""
function halving_columns()
    [Column("‖B̄‖", row -> row.lift_norm, fixed),
        Column("‖X‖₁", row -> row.norm, fixed),
        Column("s from ‖X‖₁", row -> row.halvings, plain),
        Column("‖X′‖₁", row -> row.balanced_norm, fixed),
        Column("s from ‖X′‖₁", row -> row.balanced_halvings, plain)]
end

"""
    report(io = stdout; θ = THETA, repetitions = REPETITIONS, variants = VARIANTS, quick = false)

Every table, in the order `scripts/exponential_kernels.jl` prints them. The sections that measure no
time come first and the timings last, so `quick = true` skips the timing collector.
"""
function report(io::IO = stdout; θ = THETA, repetitions::Integer = REPETITIONS,
        variants = VARIANTS, quick::Bool = false)
    agreement = agreement_rows(; θ = θ)
    println(io, "== the shipped combinations against 𝔄!(ws, X, algorithm) ==")
    println(io,
        all(row -> row.equal && row.threshold_matches, agreement) ?
        "bitwise equal on all $(length(agreement)) comparisons" :
        "DIFFERS: $(count(row -> !row.equal, agreement)) of $(length(agreement))")

    text_table(io, halving_columns(), halving_rows(; θ = θ);
        title = "the sweep at St(20, 3): halvings before and after balancing, θ = $θ")

    text_table(io,
        [Column("2n", row -> row.dimension, plain),
            Column("sampled", row -> row.sampled, plain),
            Column("‖X‖₁", row -> row.norm, span),
            Column("‖C‖₁", row -> row.block_norm, span),
            Column("‖X′‖₁", row -> row.balanced_norm, span),
            Column("s", row -> row.halvings, plain),
            Column("s, bal.", row -> row.balanced_halvings, plain)],
        recorded_summary_rows(; θ = θ); title = "the recorded linear-wave arguments")

    for T in (Float64, Float32), (N, n) in ((20, 3), (200, 10))

        text_table(io,
            [Column("‖B̄‖", row -> row.lift_norm, fixed),
                Column("s", row -> row.halvings, plain),
                Column("s, bal.", row -> row.balanced_halvings, plain),
                variant_columns(:errors; variants = variants)...],
            accuracy_rows(T; N = N, n = n, θ = θ, variants = variants);
            title = "$T, relative error against AugmentedPade, St($N, $n), θ = $θ")
    end

    text_table(io,
        [Column("‖B̄‖", row -> row.lift_norm, fixed),
            variant_columns(:departures; variants = variants)...],
        orthogonality_rows(; θ = θ, variants = variants);
        title = "‖YᵀY - 𝕀‖ of the retracted point, St(200, 10), θ = $θ")

    text_table(io,
        [Column("2n", row -> row.dimension, plain),
            variant_columns(:errors; variants = variants)...,
            Column("AugmentedPade", row -> row.augmented_pade)],
        recorded_accuracy_rows(; θ = θ, variants = variants);
        title = "recorded arguments: worst relative error against the 256-bit series, θ = $θ")

    text_table(io,
        [Column("‖B̄‖", row -> row.lift_norm, fixed),
            Column("‖Y‖₁", row -> row.scaled_norm, fixed),
            Column("cond₁(q₆)", row -> row.condition, fixed),
            indexed("NS residual", :residuals, 1),
            indexed("LAPACK resid.", :residuals, 2),
            indexed("SimpleLU resid.", :residuals, 3)],
        denominator_rows(; θ = θ);
        title = "the Padé denominator at the scaled argument Y, balanced, θ = $θ")

    text_table(io,
        [Column("kernel", row -> row.kernel, plain), Column("θ", row -> row.θ, fixed),
            Column("s", row -> row.halvings, plain), Column("error", row -> row.error)],
        theta_rows(); title = "the threshold, balanced, St(200, 10) at the sixth lift")

    text_table(io,
        [Column("variant", row -> row.variant, plain),
            Column("bytes", row -> row.bytes, plain)],
        allocation_rows(; θ = θ, variants = variants);
        title = "allocations of one 𝔄 in a preallocated scratch, bytes")

    quick && return io

    text_table(io,
        [Column("input", row -> row.input, plain),
            variant_columns(:times; variants = variants, format = fixed)...],
        timing_rows(; θ = θ, repetitions = repetitions, variants = variants);
        title = "cost of one 𝔄, μs, minimum of $repetitions, 1 BLAS thread, θ = $θ, machine-dependent")

    io
end

end # module
