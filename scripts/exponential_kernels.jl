# Compares ways of evaluating `𝔄` inside scaling and modified squaring, which is what issues #52, #63
# and #67 ask: which kernel (Taylor or Padé), which way to apply the Padé denominator (Newton–Schulz
# or an LU solve), which threshold `θ`, and whether to balance the argument before choosing the
# number of halvings.
#
# Run with the repository as the active project:
#
#     julia --project=. scripts/exponential_kernels.jl
#
# Every variant runs the package's own `_scaled_𝔄!` at one of its four `ExponentialKernel`s, so
# nothing here is a second implementation of the framework; the first line of the output is the
# check that the two combinations the package ships reproduce `𝔄!(ws, X, algorithm)` to the bit.
# `benchmarks/ExponentialBenchmarks.jl` holds the collectors and the renderers, and
# `docs/src/exponential_algorithms.md` renders the deterministic ones into the manual.
#
# Two input sets, both of the arguments `X = (B'')ᵀB'` that `𝔄` is handed:
#
#   * the synthetic sweep of `retraction_sweep.jl`, eight lifts at each of `St(20, 3)`,
#     `St(200, 10)` and `St(500, 50)`, the last two for the cost only;
#   * the arguments recorded while a symplectic autoencoder is trained on the linear wave equation,
#     at `2n = 4, 10, 20, 30`, which `linear_wave_lifts.jl` wrote to `scripts/data/`.
#
# The timings are a `minimum` over repetitions with a single BLAS thread, and are the one part of
# the output that differs from run to run. The rest repeats on one machine with one Julia version,
# one BLAS library and one BLAS thread count. The halving counts and the norms of the inputs travel
# to another machine; the errors, the residuals and the byte counts need not, so quote one with the
# configuration that produced it.

include(joinpath(@__DIR__, "..", "benchmarks", "ExponentialBenchmarks.jl"))

if abspath(PROGRAM_FILE) == @__FILE__
    ExponentialBenchmarks.report(stdout)
end
