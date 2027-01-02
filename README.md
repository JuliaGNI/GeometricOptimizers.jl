# GeometricOptimizers

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://JuliaGNI.github.io/GeometricOptimizers.jl/stable/)
[![Latest](https://img.shields.io/badge/docs-latest-blue.svg)](https://JuliaGNI.github.io/GeometricOptimizers.jl/latest/)
[![Build Status](https://github.com/JuliaGNI/GeometricOptimizers.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaGNI/GeometricOptimizers.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/JuliaGNI/GeometricOptimizers.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaGNI/GeometricOptimizers.jl)
[![PkgEval](https://JuliaCI.github.io/NanosoldierReports/pkgeval_badges/G/GeometricOptimizers.svg)](https://JuliaCI.github.io/NanosoldierReports/pkgeval_badges/G/GeometricOptimizers.html)

**GeometricOptimizers.jl** provides optimization algorithms on real vector spaces, matrix manifolds
(Stiefel, Grassmann, symplectic Stiefel, and biorthogonal), and structured `NetworkParameters`
trees. It implements the underlying manifold types, structured matrices, global-section and
direct-Cayley retractions, vector transports, line searches, and first-order, quasi-Newton,
Newton, least-squares, and minibatch training optimizers.

The package supports real element types only: its structured matrices, retractions, and symplectic
factorizations assume a real field. Neural network architectures live in
[GeometricMachineLearning.jl](https://github.com/JuliaGNI/GeometricMachineLearning.jl), which
builds on this package; an optional extension integrates with
[AbstractNeuralNetworks.jl](https://github.com/JuliaGNI/AbstractNeuralNetworks.jl).

## Key Features

- **Matrix manifolds and Riemannian geometry:** `StiefelManifold`, `GrassmannManifold`,
  `SymplecticStiefelManifold`, and `BiorthogonalManifold` with `rgrad`, `metric` (`CanonicalMetric`,
  `EuclideanMetric`), `Ω`, `orthonormal_columns`, and symplectic factorizations (`sr`, `sr!`,
  `symplectic_gram_schmidt`, `symplectic_gram_schmidt!`).
- **Structured matrices and horizontal Lie-algebra lifts:** `SymmetricMatrix`, `SkewSymMatrix`,
  `StrictlyLowerTriangular`, `StrictlyUpperTriangular`, `StiefelProjection`, and
  `AbstractLieAlgHorMatrix` subtypes (`StiefelLieAlgHorMatrix`, `GrassmannLieAlgHorMatrix`,
  `SymplecticLieAlgHorMatrix`, `BiorthogonalLieAlgHorMatrix`) integrated with re-exported
  `NetworkParameters` trees from `NeuralNetworkParameters.jl`.
- **Retractions and vector transports:** `GlobalSection`-based `Geodesic` (with
  `GeometricOptimizers.ScaledSquaring`, `GeometricOptimizers.NativePade`,
  `GeometricOptimizers.AugmentedPade`, `GeometricOptimizers.ProjectedSkew`, and
  `GeometricOptimizers.TaylorSeries` exponential algorithms) and `Cayley` retractions, plus direct
  $O(Mk^2)$ Cayley retractions (`cayley_direct`, `cayley_direct!`) with `ProjectionTransport`,
  `RotationTransport`, and `DifferentiatedCayleyTransport`.
- **Optimizer methods and line searches:** first-order and manifold methods (`GradientMethod`,
  `MomentumMethod`, `Adam`, `ScalarMomentAdam`, `AdamWithEuclideanDecay`, `CompositeMethod`,
  `DirectMomentum`, `DirectScalarMomentAdam`, `FactoredStiefelAdam`) and second-order or
  quasi-Newton methods (`Newton`, `BFGS`, `DFP`, `LBFGS`) paired with `Static`, `DecayingStatic`
  (with the `AdamOptimizerWithDecay` convenience pairing), `Backtracking`, `Quadratic`,
  `BierlaireQuadratic`, `Bisection`, and `StrongWolfe` line searches.
- **Problem interfaces and minibatch training:** `OptimizationProblem` with `init`, `solve`,
  `solve!`, and `GeometricOptimizers.step!!`, `ProximalGradient` for an objective with a convex
  nonsmooth term on a Stiefel or Grassmann manifold, `ADTypes`/`DifferentiationInterface` gradients,
  `GeometricOptimizers.Lift` and `GeometricOptimizers.Ambient` tangent representations, and
  optional periodic re-orthonormalization; the trust-region method `RiemannianTrustRegion` for an
  `OptimizationProblem` on an array, a `StiefelManifold`, a `GrassmannManifold` or a parameter tree;
  the method `BarzilaiBorwein`, with a non-monotone line search, for one on any of these iterates, a
  `SymplecticStiefelManifold` or a `BiorthogonalManifold`;
  `ParameterLeastSquaresProblem` with `HeldOutStopping`,
  weight decay, and variable projection; and `TrainingOptimizer` with `optimization_step!`, or with
  `GeometricOptimizers.step!!` on an `OptimizationProblem`, for minibatch updates, with the
  `LinearDecay` schedule and a saved state.
- **Diagnostics and observability:** `EventLog`, `PhaseTimer`, `NoStepObserver`, and
  `observe_optimizer_phase` for per-phase instrumentation, alongside
  `GeometricOptimizers.OptimizationStatus` (convergence return codes and manifold drift) and
  `GeometricOptimizers.OptimizerResult` (convergence measures and optional iteration traces).

## Installation

GeometricOptimizers.jl requires Julia 1.13 or later. Install it from the Julia REPL:

```julia
using Pkg
Pkg.add("GeometricOptimizers")
```

## Usage Examples

### Problem interface (`OptimizationProblem` and `solve`)

Minimize $-\operatorname{tr}(Y^\top A Y)$ over the $5 \times 2$ Stiefel manifold with
`GradientMethod` in the `Ambient` (or `Lift`) representation; the minimum equals minus the sum of
the two largest eigenvalues of $A$:

```julia
using GeometricOptimizers, LinearAlgebra

A = Symmetric(diagm(0 => [5.0, 4.0, 3.0, 2.0, 1.0]))
f(Y, p) = -tr(Y.A' * p * Y.A)
∇f!(g, Y, p) = (g .= -2 .* (p * Y.A); nothing)

prob = OptimizationProblem(f; gradient = ∇f!)
Y₀ = rand(StiefelManifold, 5, 2)

method = GradientMethod(; representation = GeometricOptimizers.Ambient())
Y, status = solve(prob, Y₀, method, A)
status.code, f(Y, A) ≈ -9
```

### Quasi-Newton optimization (`Optimizer` and `solve!`)

Solve a vector problem and a Stiefel manifold problem with `BFGS`:

```julia
using GeometricOptimizers, LinearAlgebra

F(x) = sum(abs2, x .- 1)
x = zeros(3)
solve!(x, OptimizerState(BFGS(), x), Optimizer(x, F))
x ≈ ones(3)

A = Symmetric(diagm(0 => [5.0, 4.0, 3.0, 2.0, 1.0]))
G(Y) = -tr(Y' * A * Y)
Y = rand(StiefelManifold, 5, 2)
solve!(Y, OptimizerState(BFGS(), Y), Optimizer(Y, G))
G(Y) ≈ -9
```

Minimizing the Brockett objective $-\operatorname{tr}(Y^\top A Y D)$ over $\mathrm{St}(3, 2)$
rotates the orthonormal frame $(y_1, y_2)$ across the unit sphere $S^2$ toward the leading
eigenvectors of $A$. Riemannian `BFGS` reaches machine precision in 10 iterations while
`GradientMethod` decays linearly; both maintain orthonormality $\|Y_k^\top Y_k - I_2\|_F \sim 10^{-15}$
at every step through exact manifold retractions:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://juliagni.github.io/GeometricFigures.jl/animations/optimizers/stiefel_optimization_dark.webp">
  <source media="(prefers-color-scheme: light)" srcset="https://juliagni.github.io/GeometricFigures.jl/animations/optimizers/stiefel_optimization_light.webp">
  <img alt="Riemannian BFGS versus GradientMethod on the Stiefel manifold St(3, 2): the orthonormal frame rotates along the unit sphere toward the target eigenvectors while both methods preserve Y'Y = I to machine precision and BFGS converges superlinearly in 10 iterations." src="https://juliagni.github.io/GeometricFigures.jl/animations/optimizers/stiefel_optimization_light.webp" width="100%">
</picture>

Reproduce this animation from the repository root (requiring `img2webp` on `PATH`, or pass
`--keyframes-only` for static PNGs):

```sh
julia --startup-file=no --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=docs scripts/readme_animations.jl --results-dir results
```

### Minibatch training (`TrainingOptimizer` and `optimization_step!`)

Advance a `NetworkParameters` tree containing a `StiefelManifold` leaf from a minibatch Euclidean
gradient using `Adam`:

```julia
using GeometricOptimizers

x = NetworkParameters((weight = rand(StiefelManifold{Float32}, 5, 2), bias = zeros(Float32, 5)))
opt = TrainingOptimizer(x; algorithm = Adam(), linesearch = 1e-3)

dp = NetworkParameters((weight = ones(Float32, 5, 2), bias = ones(Float32, 5)))
optimization_step!(x, opt, dp)
GeometricOptimizers.check(x.weight) < 1f-5
```

## Documentation

Read the [stable documentation](https://JuliaGNI.github.io/GeometricOptimizers.jl/stable/) or the
[latest documentation](https://JuliaGNI.github.io/GeometricOptimizers.jl/latest/), which cover:

- **Manifolds** and **Special Matrices:** differential geometry, homogeneous spaces, biorthogonal
  manifolds, structured matrix types, and global tangent spaces.
- **Optimizers:**
  [Optimization Problems](https://JuliaGNI.github.io/GeometricOptimizers.jl/latest/optimization_problems/),
  [Least-Squares Parameter Fits](https://JuliaGNI.github.io/GeometricOptimizers.jl/latest/least_squares/),
  [Retractions](https://JuliaGNI.github.io/GeometricOptimizers.jl/latest/retractions/),
  [Optimizer Methods](https://JuliaGNI.github.io/GeometricOptimizers.jl/latest/optimizer_methods/),
  [The Training Step](https://JuliaGNI.github.io/GeometricOptimizers.jl/latest/training_step/), and
  [Observing Optimizer Phases](https://JuliaGNI.github.io/GeometricOptimizers.jl/latest/observers/).
- **Linesearch**, **Examples**, and the **API** reference.

## References

- Brantner, B. *Generalizing Adam To Manifolds For Efficiently Training Transformers*. arXiv
  preprint [arXiv:2305.16901](https://arxiv.org/abs/2305.16901), 2023.

See the full [References](https://JuliaGNI.github.io/GeometricOptimizers.jl/latest/references/)
page in the documentation for the complete bibliography.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for git hooks.
