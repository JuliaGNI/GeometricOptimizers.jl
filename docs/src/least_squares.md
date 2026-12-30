```@meta
CurrentModule = GeometricOptimizers
```

# Least-Squares Parameter Fits

A [`ParameterLeastSquaresProblem`](@ref) solves a nonlinear least-squares problem

```math
\min_{\theta} \frac{1}{2} \|r(\theta, p)\|_2^2
```

over a Euclidean [`NeuralNetworkParameters.NetworkParameters`](@extref) tree ``\theta`` by delegating to
`GeometricSolvers.LeastSquaresProblem` (Gauss–Newton, Levenberg–Marquardt, and variable
projection).

```@example lsq
using GeometricOptimizers
using GeometricOptimizers: GeometricSolvers

t = collect(range(-2.0, 2.0; length = 21))
y = 1.5 .* tanh.(1.2 .* t .+ 0.3) .- 0.8 .* tanh.(-0.9 .* t .- 0.4)

function r!(res, ps, data)
    t, y = data
    res .= ps.c[1] .* tanh.(ps.w[1] .* t .+ ps.b[1]) .+
           ps.c[2] .* tanh.(ps.w[2] .* t .+ ps.b[2]) .- y
    return res
end

prob = ParameterLeastSquaresProblem(r!, length(t))
ps₀ = NetworkParameters((w = [1.4, -0.8], b = [0.2, -0.3], c = [1.3, -0.7]))
method = GeometricSolvers.GaussNewton(;
    globalization = GeometricSolvers.LevenbergMarquardt())
ps, status = solve(prob, ps₀, method, (t, y))
status.code, status.iterations, round(status.fnorm; sigdigits = 4)
```

When `method` is omitted (or `nothing`), `init` and `solve` default to
`GeometricSolvers.GaussNewton(; globalization = GeometricSolvers.LevenbergMarquardt())` on `CPU()`
and `GeometricSolvers.GaussNewton(; linsolve = GeometricSolvers.SVDFactorization(),
globalization = GeometricSolvers.LevenbergMarquardt())` on a GPU backend.

## Weight decay and underdetermined fits

With `weight_decay == 0`, `GeometricSolvers.LeastSquaresProblem` requires ``m \ge n`` (where ``n``
is `flatlength(ps₀)`) and raises `DimensionMismatch` when ``m < n``.

Passing a positive `weight_decay = λ` appends ``n`` rows ``\sqrt{\lambda}\,v`` to the residual (in
`parameterlayout` order), minimising

```math
\min_{\theta} \frac{1}{2} \|r(\theta, p)\|_2^2 + \frac{1}{2} \lambda \|v(\theta)\|_2^2.
```

The augmented residual has length ``m + n > n``, so any fit with ``m \ge 1`` is admissible.

```@example lsq
prob_wd = ParameterLeastSquaresProblem(r!, length(t); weight_decay = 1e-2)
ps_wd, status_wd = solve(prob_wd, ps₀, method, (t, y))
status_wd.code, status_wd.iterations
```

## Variable projection for linear leaves

When the residual is affine in a subset of leaves (such as the linear output weights `c` above),
pass `linear_leaves` to eliminate those leaves analytically at each outer step via
`GeometricSolvers.VariableProjection(..., inner; linear_inner = Val(true))`:

```@example lsq
prob_vp = ParameterLeastSquaresProblem(r!, length(t); linear_leaves = :c)
ps_vp, status_vp = solve(prob_vp, ps₀, method, (t, y))
status_vp.code, round(status_vp.fnorm; sigdigits = 4)
```

`linear_leaves` accepts a single `Symbol` (a top-level leaf or subtree), or a non-empty `Tuple` or
`AbstractVector` whose elements are `Symbol`s or nested path tuples `(key::Symbol, step...)` with
`Symbol` keys and positive `Int` tuple indices (for example `((:L2, :W), (:L2, :b))` or
`((:layers, 2, :W),)`). The selected parameters must be non-empty, disjoint, and a strict subset of
all ``n`` parameters.

## Early stopping on held-out loss

[`HeldOutStopping`](@ref) tracks a held-out validation metric after each accepted step and stops
the solve early once `patience` consecutive checks fail to strictly lower the best finite held-out
loss. Pass `heldout` and `stopping` together to `solve` or `solve!`:

```@example lsq
t_val = collect(range(-2.5, 2.5; length = 15))
y_val = 1.5 .* tanh.(1.2 .* t_val .+ 0.3) .- 0.8 .* tanh.(-0.9 .* t_val .- 0.4)
heldout(ps) = sum(abs2,
    ps.c[1] .* tanh.(ps.w[1] .* t_val .+ ps.b[1]) .+
    ps.c[2] .* tanh.(ps.w[2] .* t_val .+ ps.b[2]) .- y_val)

stopping = HeldOutStopping(5)
ps_ho, status_ho = solve(prob, ps₀, method, (t, y); heldout = heldout, stopping = stopping)
status_ho.code, stopping.checks
```

When `stopping` triggers an early stop, the solve ends with `GeometricOptimizers.STALLED` and
restores both the `NetworkParameters` and `status.fnorm` from the best finite held-out step.
Non-finite held-out losses (`NaN`, `Inf`, `-Inf`) count as non-improving checks without replacing
the best loss.

## Jacobian cost and parameter-size range

Every `ParameterLeastSquaresProblem` forms a dense ``m \times n`` (or ``(m + n) \times n`` with
`weight_decay > 0`) Jacobian:

- **Default automatic Jacobian (`jacobian = nothing`):** `GeometricSolvers` uses chunked
  `ForwardDiff` (`AutoForwardDiff`), evaluating the residual `cld(n, N)` times with `Dual` numbers
  per Jacobian evaluation, where `N = clamp(ForwardDiff.pickchunksize(n), 1, n)` by default or the
  explicit `chunksize` given via `method` (for example
  `GaussNewton(; jacobian = AutoForwardDiff(; chunksize = 4))`).
- **Analytic Jacobian (`jacobian = J!`):** calls `J!(J, ps, p)` once per Jacobian evaluation, with
  `0` dual calls to `r!`. When `weight_decay > 0`, `J!` receives an ``m \times n`` view of the top
  ``m`` rows and the wrapper fills the bottom ``n \times n`` block with ``\sqrt{\lambda}\,I``.

Because each Gauss–Newton or Levenberg–Marquardt step stores and factorises a dense ``m \times n``
Jacobian at ``O(m n^2)`` arithmetic and ``O(m n)`` memory cost, `ParameterLeastSquaresProblem` is
meant for small- to moderate-sized parameter trees — from a few parameters up to a few hundred and
roughly 1,000 parameters. Larger networks (tens of thousands of parameters or more) are outside the
dense Jacobian regime and should use first-order or quasi-Newton methods (`Adam`, `LBFGS`,
`TrainingOptimizer`).

## Supported parameter trees and devices

`ParameterLeastSquaresProblem` accepts Euclidean `NetworkParameters` trees (nested `NamedTuple`s,
`Tuple` branches, array leaves,
[`VectorStorageMatrix`](@ref GeometricOptimizers.VectorStorageMatrix) leaves, and
[`AbstractLieAlgHorMatrix`](@ref) leaves) with a uniform concrete `AbstractFloat` element type
(`Float32`, `Float64`) and uniform backend (`Array`, `JLArray`, `MtlArray`). [`Manifold`](@ref)
leaves and scalar `Number` leaves are refused with an `ArgumentError`.

## Reference

```@autodocs
Modules = [GeometricOptimizers]
Pages = ["/optimization/heldout.jl", "/optimization/least_squares.jl"]
```
