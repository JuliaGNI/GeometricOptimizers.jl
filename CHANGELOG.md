# Changelog

All notable changes to GeometricOptimizers.jl are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (pre-1.0, so a minor bump is a
breaking release).

## [0.10.4] — 2026-12-22

### Added

- **Per-epoch learning-rate scheduling for `optimization_step!` and stored epoch index on
  `TrainingOptimizer`.** `optimization_step!(x, opt, dp[, epoch])` accepts an optional positive
  integer schedule index `epoch` on every method (`FirstOrderMethod`, `DirectStiefelMethod`,
  `CompositeMethod`, and the element-type mismatch fallback), rejecting non-positive integers and
  `Bool` values with an `ArgumentError` before any state moves. When `epoch` is passed,
  `step_size(opt.linesearch, epoch)` drives the schedule—holding the step size constant across all
  minibatches of an epoch (`γ^k η₁` in epoch `k` and `η₂` at epoch `n` under `DecayingStatic`)—while
  `state.iterations` and Adam's bias correction continue to count minibatch steps.
  `TrainingOptimizer` stores the epoch index, read by `public epoch_number(opt)`: it starts at `0`,
  advances on the first successful epoch-indexed step of an epoch, and stays unchanged on refused
  steps or 3-argument calls, so a second training loop on the same optimizer resumes at
  `epoch_number(opt) + 1`. Both 8-argument positional `TrainingOptimizer` constructors
  (unparameterized and parameterized) remain available and initialize the stored epoch index to
  `0`. Omitting `epoch` (or passing `nothing`) preserves direct step-based
  behavior and iterates, and `solve!` is unchanged; trained results will change once a training
  loop (such as `GeometricMachineLearning.train!`) passes `epoch` rather than letting
  `DecayingStatic` advance per minibatch. This closes **K49** (removed from `KNOWN_ISSUES.md`):
  passing the epoch index resolves the minibatch-versus-epoch mismatch that drove multi-batch
  training loops past the horizon `n`, while the intentional lack of a floor past `n` remains
  documented on `DecayingStatic`.
- **Testsets for the claims of Formal's registry on the BFGS and DFP updates.**
  `test/optimizers/quasi_newton_secant_tests.jl` holds one testset per claim:
  `claim:go:bfgs-update`, `claim:go:dfp-update`, `claim:go:bfgs-secant`, `claim:go:dfp-secant`,
  `claim:go:bfgs-symmetric`, `claim:go:dfp-symmetric`, `claim:go:bfgs-positive-definite` and
  `claim:go:dfp-positive-definite`. Each runs one `update!` of the inverse Hessian in `BigFloat`, on
  integer inputs, and asserts the claim on its result: on a case where the claim holds, and, except
  for `claim:go:bfgs-update`, whose theorem has no hypothesis, on a case where a hypothesis fails
  and the claim fails with it. The two update testsets compare the package's result with the
  updates of Formal's `Formal.Optimisation` namespace; the DFP update of a `Q` that is not
  symmetric differs from it. The positive-definiteness testsets also show that `δᵀγ < 0` leaves `Q`
  unchanged. No source file changes.

### Changed

- **Standardised ExplicitImports quality checks for `GeometricOptimizers` and
  `AbstractNeuralNetworksExt`.** `test/quality/explicit_imports.jl` enables `no_implicit_imports`,
  replaces `all_explicit_imports_are_public = false` and
  `all_qualified_accesses_are_public = false` with explicit non-public ignore lists naming each
  symbol's owner, and checks `AbstractNeuralNetworksExt` through `test_explicit_imports`. No source
  file changes.

### Fixed

- **Version-independent positive allocation control in `test/integration/exponential_benchmarks.jl`
  and allocation-test follow-up.** `test/integration/exponential_benchmarks.jl` replaces the
  `PadeSimpleLU()` positive control—whose `@views` column views Julia 1.14-rc1 and nightly elide
  to `0` bytes—with a test-local `_AllocatingControlKernel` that stores a fresh copy of `X` into a
  caller-visible `Ref`. The non-mutation guards in `test/integration/flat_buffer_allocations.jl`
  (`_euclidean_step`) and `test/manifold_optimizers/direct_stiefel_optimizers.jl`
  (`CompositeMethod`) now also verify `cache(opt).Δg` and the `L2` parameter/state leaves, and
  `scripts/parameter_set_step_cost.jl` drops its redundant outer `minimum(... for _ in 1:5)` around
  `step_allocations`. No source file under `src/` changes.
- **Allocation assertions take the minimum of five warm readings (closes K34).**
  `test/helpers/allocations.jl` defines `min_allocated(n, f, args...; kw...)` (default `n = 5`)
  beside `n_independent`, and all 16 test files with allocation checks plus
  `benchmarks/ExponentialBenchmarks.jl`'s `allocation_rows` measure through it (or a local
  minimum-of-five barrier in `ExponentialBenchmarks`) so a transient runtime or cross-thread spike
  cannot fail a test. Bare `@allocated` calls in `@test` are removed, all `n_independent`
  tolerances are unchanged, and stateful step and state-update measurements
  (`test/helpers/parameter_set_step.jl:step_allocations`,
  `test/manifold_optimizers/direct_stiefel_optimizers.jl`,
  `test/optimizers/iterative_hessians/bfgs/bfgs_state.jl`, and the Euclidean step test of
  `test/integration/flat_buffer_allocations.jl`, whose `vector_problem` adds a quartic term so
  step 2 moves) reset iterates and state between readings so calls 2–5 perform full work. No source
  file under `src/` changes.

## [0.10.3] — 2026-12-13

### Changed

- **The weak dependency admits AbstractNeuralNetworks 0.11.** The `[compat]` bound is
  `AbstractNeuralNetworks = "0.10, 0.11"`, so an environment that needs AbstractNeuralNetworks 0.11
  can load `AbstractNeuralNetworksExt`. The extension needs no change:
  `test/integration/changebackend.jl`, the test file of the extension, passes 149 of 149 tests with
  AbstractNeuralNetworks 0.11.0 and with 0.10.1.

## [0.10.2] — 2026-12-12

### Added

- **An example page, *Row-Sparse Subspaces on the Grassmann Manifold*.** It minimizes a PCA loss
  plus the row-sparsity penalty of Otto, Macchio and Rowley (2023) with `Adam` on a
  `GrassmannManifold`, using a subgradient of the penalty and a threshold on the row norms
  afterwards. The penalty is a function on `Gr(n, N)`. On a plane in `ℝ²⁰` supported on five
  coordinates the threshold returns those five rows for a moderate penalty weight and `n` rows for a
  large one, and the page shows how the support depends on the threshold (#208). No code changes.
- **Limited-memory BFGS, `LBFGS(; memory = 10, initial = :scaled)`, with its state `LBFGSState`.**
  It runs in the framework of `BFGS`: the same gradient `gradient_rep!`, the same secant pairs in
  the flattened coordinates of the lift, the same `curvature_is_usable` test that skips a pair, the
  same line search, retraction, `ensure_descent!` and restart. It never forms the inverse Hessian
  `Q`: the direction comes from the two-loop recursion over the last `memory` pairs, so it holds
  `(2memory + 2)d` numbers where `BFGS` holds `Q` and five `d × d` scratch matrices, `6d²`. The
  initial matrix is `θM⁻¹` for the Gram matrix `M` of the metric in the coordinates of the lift,
  the identity on a vector space, a Stiefel and a Grassmann manifold. On a
  `SymplecticStiefelManifold` and a `BiorthogonalManifold` it is applied by the conjugate-gradient
  method with `_metric_apply!`, so `M` is not formed either. That solve stops after `10d` steps;
  where it stops there without reaching its tolerance, as on an ill-conditioned symplectic point,
  `ensure_descent!` warns once per run at `verbosity ≥ 2`. `initial = :scaled` takes
  `θ = δᵀγ/γᵀM⁻¹γ` of the newest pair and `M` at the current section; `initial = :bfgs` takes
  `θ = 1` and `M` at the section of the start or of the last restart, the initial `Q` of `BFGS`,
  and with a memory that holds every accepted pair reproduces the iterates of `BFGS` to round-off,
  which the tests assert on a vector, a Stiefel and a symplectic Stiefel point and a parameter set
  holding all three. `QuasiNewtonCache` holds `nothing` in place of its `d × d` scratch for `LBFGS`.
  The docs page *Limited-Memory BFGS* states the two-loop recursion and the initial matrix, and
  compares the iterations and the memory of `LBFGS` and `BFGS` on a Stiefel problem. `LBFGS` and
  `BFGS` run one `update!` of the state and one `update!` of the cache, which takes the update of
  the inverse Hessian from the method and its product with the gradient from the state. The
  device sweep `scripts/device_solve.jl`, which the `JLArray` test and the `metal` group run, the
  allocation test and the JET test cover `LBFGS` as they cover `BFGS`.
- **Four kernels share one scaling and recovery framework:** Taylor, Padé with
  Newton–Schulz, Padé with LAPACK LU, and Padé with `SimpleSolvers.LU`. The Taylor and
  Newton–Schulz kernels are those of `ScaledSquaring` and `NativePade`; the two LU variants are
  internal CPU comparison kernels, and the shipped algorithms retain their defaults. Tests cover
  both precisions, independent accuracy references, denominator residuals, workspace reuse,
  backend limits, and one factorization serving all right-hand sides.
- **`benchmarks/ExponentialBenchmarks.jl` supplies reusable numerical collectors and text/Markdown
  renderers.** The small `scripts/exponential_kernels.jl` entry point and the documentation use
  these for comparisons of the kernels, denominators and balancing of `𝔄`, on the lift sweep and
  arguments recorded from that training run, which
  `scripts/linear_wave_lifts.jl` records into `scripts/data/`. Its results are in the new section
  *The kernel, the denominator and the balancing* of the Exponential Algorithms page. The defaults
  are unchanged: `ScaledSquaring` keeps the Taylor kernel (#63) and `NativePade` its portable
  Newton–Schulz denominator (#67). The timings are given with the inputs, the configuration and the
  machine they hold for; collectors preserve the global random stream and restore BLAS thread
  settings.
  The comparison also finds that
  `AugmentedPade`, the reference of the test suite, has a relative error of `𝔄(X)` two orders of
  magnitude above the native algorithms' on those steps.

### Changed

- **`ScaledSquaring` and `NativePade` balance the argument before they count the halvings.** The
  reduced argument `X = (B'')ᵀB'` of a lift is `[A/2 𝕀; C A/2]`, so `‖X‖₁` is at least one from the
  identity block however small the lift, and quadratic in the lift for a large one, while the
  spectral radius is linear. Both now run on `X′ = D⁻¹XD`, `D = diag(𝕀, t𝕀)`, with `t` the power of
  two that comes closest to giving the two off-diagonal blocks the same one-norm, and return
  `D𝔄(X′)D⁻¹`, which is `𝔄(X)`. Power-of-two multiplication and division are exact for finite
  normal results. A balance that would raise `‖X‖₁` is not taken and `X` is kept as it is (`t = 1`):
  it buys no halving, and near the largest finite power of two the extra halving makes `2^s`
  overflow and `𝔄` return a zero matrix. A `Float32` argument `2¹²²[-15 8; -0.5 0]` with
  `t = 1/4` is such a case, where `‖X‖₁` rises from 15.5 to 17 times `2¹²²`. A balance with
  `t ≠ 1` costs one more one-norm of `X` for this check. The block reductions and broadcasts preserve the scalar-indexing-free path
  (checked on a `JLArray`). The stored small-step sample from a linear-wave symplectic-autoencoder
  run takes no halvings after balancing, compared with two before. At large lifts, the count grows
  approximately as `log₂‖B̄‖` instead of `2log₂‖B̄‖`. Accuracy is measured against `AugmentedPade`
  on the sweep and against a 256-bit series on the training steps. The results
  differ from 0.10.1's at round-off wherever `t ≠ 1`. This closes open issue **A6**, that both took
  about twice the squarings they needed. (#52, #63, #67)
- **The test suite runs its files in parallel, with ParallelTestRunner.** `test/runtests.jl`
  takes the parallel form of the test convention: one table `TESTS` of group, label and path, and
  ParallelTestRunner 2.10 runs each file in a worker process, with no retry. `SafeTestsets` leaves
  the test environment. The file of the group `metal` runs after the others. Two groups are new:
  `quality` (Aqua, JET, ExplicitImports and the docstring-attachment check, from `core`) and
  `verification` (the optimizer convergence test, from `slow`). No test file moves; two comments
  that relied on the serial order change. `test/ci-groups.toml` sets `split = false`, so CI runs
  one job per matrix entry with all its groups in place of one job per group, and
  `once = ["quality", "verification"]`, so a pull request and a push to a branch run those two
  groups on Ubuntu with Julia 1 only. The required checks become the four `Julia … - default`
  jobs, the Doctests job and the two Metal jobs, 7 in place of 19.
- **A `BFGS` or `DFP` step forms the outer product `δδᵀ` once, not twice.** The cache's
  `update!(cache, state, x)` formed it on every step, and the update of `Q` formed it again
  before its only use; the first now only loads `x` and `δ`. The iterates are unchanged.

### Fixed

- **Recovery rebuilds the balanced argument from the unchanged input (#207).** Scaling an entry
  into the subnormal range can lose information that multiplication back cannot restore.
  `ScaledSquaring` and `NativePade` reuse the selected balancing factor to reconstruct the
  argument before recovery, with no added buffer or reconstruction on the zero-halving path.
  Regression tests cover Float32/Float64, odd sizes, zero blocks and nontrivial balancing against
  a 256-bit series; restoring the old scale-back operation fails those tests.
- **The header of `.github/workflows/Metal.yml` names the command that installs `CI.yml`.** It
  pointed to an installer script that does not exist, and to the directories of a local checkout.
  The workflow itself is unchanged.

## [0.10.1] — 2026-11-15

### Added

- **The manifold of biorthogonal pairs, `BiorthogonalManifold`, and its global tangent space
  `BiorthogonalLieAlgHorMatrix`.** A point is a pair `(Φ, Ψ)` of `N × n` matrices with `ΨᵀΦ = 𝕀`,
  stored as `[Φ Ψ]`; it is the homogeneous space `GL(N)/GL(N - n)` of the action
  `g⋅(Φ, Ψ) = (gΦ, g⁻ᵀΨ)`, contains the Stiefel manifold as the pairs with `Φ = Ψ`, and makes
  `diag(Φ, Ψ)` a point of the symplectic Stiefel manifold. The lift is the complement `[A C; B 𝕆]` of
  the isotropy algebra in `𝔤𝔩(N)`, and a `GlobalSection` of such a point holds the dual frame
  `[Ψ K̃]` next to the frame `[Φ K]`, so `global_rep`, `gradient_rep!`, `apply_section`, `Ω`, both
  retractions, their workspaces and the transport of the section take products of `N × n` and
  `N × (N - n)` blocks and invert no `N × N` matrix. The retraction of a lift is the pair
  `[g g⁻ᵀ]`, through `R(X)⁻¹ = R(-X)` for `Cayley` and `Geodesic`. `rand`, `check`, `rgrad` and
  `metric` (the Euclidean one, whose gradient is the orthogonal projection through an `n × n`
  Sylvester equation, which `rgrad` solves on the host so that it runs on a device point), the
  parameter protocol (`rebuild`, `storage_gradient`, loading from a file) and
  `retraction_differential` cover it. `GradientMethod`, `MomentumMethod`, `Adam`, `BFGS` and
  `DFP` under `Optimizer`, and the first three under `TrainingOptimizer` and in a
  `CompositeMethod`, take such a point and a parameter set with such a leaf. `BFGS` and `DFP` start
  their inverse Hessian at the inverse of the metric here too: the metric is the Euclidean one, whose
  Gram matrix in the stored blocks is not the identity, not even at a Stiefel point. So under a line
  search the paths of `GradientMethod` and `BFGS` do not depend on the section, which the tests
  assert for a non-orthogonal change of section with condition number 32. `step_αmax(c, δ)` caps a
  step along a biorthogonal lift at `c / ρ(δ)`, as for the symplectic lift, and not at the
  `2πc / ‖δ‖` of a rotation, which can lie past the pole of the `Cayley` transform (`A = [1]`,
  `B = C = 0` has the pole at `α = 2` and the generic cap `2π`). A complex element type is refused
  with an `ArgumentError` by the constructor and by `rand`, because the dual frame uses the transpose,
  which is right for a real pair only. `global_section` of a valid pair whose `Ψ` CholeskyQR2 cannot
  orthonormalize falls back to a Householder `qr` on the host; `Ω` checks the size of the tangent
  with a `DimensionMismatch`. `solution_scale` measures `l2norm(parent(Y))` on this non-compact
  manifold, as on a `SymplecticStiefelManifold`, and `AdamWithEuclideanDecay` refuses it with an
  `ArgumentError`. The result of `Adam` depends on the section here and does not always descend
  (K60). The manual has a new page, *The Biorthogonal Manifold*, with the theory, which comes from
  JuliaGNI/GeometricMachineLearning.jl#390, the use this manifold was added for. K60 and K62
  record what is open.

- **The optimizers step a `SymplecticStiefelManifold`.** The new lift type
  `SymplecticLieAlgHorMatrix` implements the horizontal space that Bendokat and Zimmermann give
  below their (3.4), the one subspace of the symplectic Lie algebra that is horizontal at every
  point, in the basis `[U Uˢ]` that a `GlobalSection` stores. `global_rep`, `apply_section`,
  `Ω`, `zero_tangent`, both retractions and their workspaces, `retraction_differential` and the
  parameter protocol (`rebuild`, `storage_gradient`, loading from a file) cover it. `GradientMethod`,
  `MomentumMethod`, `Adam`, `BFGS` and `DFP` under `Optimizer`, and the first three under
  `TrainingOptimizer` and in a `CompositeMethod`, take such a point and a parameter set with such a
  leaf, where they raised an `ArgumentError` before. `step_αmax(c, δ::SymplecticLieAlgHorMatrix)`
  caps line-search trial steps at `c / ρ(δ)` for the spectral radius `ρ` of the lift, half the
  distance to the nearest real `Cayley` pole that `ρ` allows. A Hamiltonian lift can have real
  eigenvalues, so the `2πc / l2norm(δ)` of a rotation does not apply; `ρ` and not `l2norm(δ)`,
  because a change of the section keeps the eigenvalues of the lift and changes its norm. `ρ` is
  computed from the `4n × 4n` product of the factors of `lift_factors`, and `c / ρ(δ) ≥ c / l2norm(δ)`.
  `solution_scale(U::SymplecticStiefelManifold)` measures `l2norm(parent(U))` on the non-compact
  manifold rather than the compact `√(2n)`. `AdamWithEuclideanDecay` refuses a
  `SymplecticStiefelManifold` leaf (bare or inside a `NetworkParameters`) with an `ArgumentError`,
  and the methods that take a `StiefelManifold` by their signature still have no method for it.
  `Geodesic(ProjectedSkew())` refuses a symplectic lift, which is Hamiltonian and not skew. The
  products and sums of the lift and of its adjoint run on a device, against a plain array and
  against every other owned type; `scripts/device_products.jl` sweeps both. Closes A23, A28 and K56.
- **`GradientMethod`, `MomentumMethod` and `Adam` follow the Riemannian gradient of the manifold's
  metric.** The gradient they hold is `global_rep` of the Riemannian gradient, which is what they
  held before on a vector space, a `StiefelManifold` and a `GrassmannManifold`, so no existing call
  changes. On a `SymplecticStiefelManifold` it is gradient
  descent in the metric (3.16) of Bendokat and Zimmermann, whose path under `GradientMethod` and
  `MomentumMethod`, at a fixed step and under a line search, does not depend on the section
  (`Adam`'s entrywise second moments on `ℬ` still do, K57). The steepest descent of `½tr(XᵀY)` on the
  lifts at the current section is not offered: for `n < N` it is not a Riemannian method and its
  step changes with the section the optimizer has transported along its path. The page on global
  tangent spaces shows why for `n < N` no inner product on the lift gives a Riemannian metric
  through every section, and that the retraction `λ exp(tB) E` is a retraction
  for (3.16) but not its geodesic. It is the geodesic of Nomizu's canonical connection of the second
  kind `∇⁽⁰⁾` (and of the first-kind `∇⁽¹/²⁾`), and `∇⁽⁰⁾`'s parallel transport is the fixed cache;
  transporting cached directions along the geodesic (3.18) of (3.16) cannot keep a lift fixed and has
  to recompute the cache in every step. The same page states when the projection
  `Z ↦ pr(λ⁻¹Zλ)` reduces to conjugation (a bi-invariant metric with metric-orthogonal horizontal
  complements), proves that `Sp(2N)` has no bi-invariant Riemannian metric, and states the
  isomorphism that holds without one (conjugate, then remove the vertical part), which is what
  `global_rep` computes; `scripts/symplectic_metric_invariance.jl` checks both without the package.
  The line search, `BFGS` and `DFP` pair the derivative of the loss with respect to the stored
  entries of a lift, which `gradient_rep!` gives; with it the slope of a line search is the
  derivative of its merit on every manifold. `scripts/symplectic_gradient_options.jl` records the
  choice between these and two other options, and measures what this entry states. The gradient stop
  and `rg` of `OptimizerStatus` read the Riemannian norm of the gradient at the iterate,
  `latest_gradient_norm`, which is the same for every method; on a vector, a `StiefelManifold` and a
  `GrassmannManifold` it is the norm `rg` reported before.
- **`BFGS` and `DFP` start from the inverse of the metric.** Their inverse Hessian starts at `M⁻¹`,
  and a restart puts it back there, for the Gram matrix `M` of the manifold's metric in the stored
  entries of a lift at the section (`_metric_apply!`, `_metric_inverse!`). Their first step, the
  step after a restart and the substitute for a direction that does not descend are therefore
  `-global_rep` of the Riemannian gradient, the `GradientMethod` step, while the secant pairs keep the
  derivative with respect to the stored entries that `gradient_rep!` gives. `M` is the identity on a
  vector space, a `StiefelManifold` and a `GrassmannManifold`, so no existing call changes; on a
  `SymplecticStiefelManifold` the first step no longer depends on the section, where it changed by a
  factor of 89 between two sections over one point. The page on optimization on homogeneous spaces
  states the algorithm on the symplectic Stiefel manifold and why it takes two metrics, the page on
  parallel transport adds the symplectic case, and the citations of (3.19) and (3.9) of Bendokat and
  Zimmermann are corrected (#191). Issues #192 and #193 record two follow-ups.
- **The exponential algorithms and the result of `solve!` are `public`.** `ScaledSquaring`,
  `NativePade`, `AugmentedPade`, `ProjectedSkew` and `TaylorSeries` are what a caller passes to
  `Geodesic(…)` to choose how the exponential is evaluated, and `OptimizerResult` and
  `OptimizerStatus` are what `solve!` returns and what a caller reads off it. The manual and the
  docstrings already showed callers using all seven; they are now part of the stable API, covered
  by semantic versioning. None is exported, so a caller still writes
  `using GeometricOptimizers: ProjectedSkew` or the qualified name; no existing call changes.
  `solution`, `status` and `trace`, the accessors of `OptimizerResult`, stay internal.

### Changed

- **`global_section` of a `SymplecticStiefelManifold` is a well-conditioned completion, and no
  longer random.** It drew a Gaussian matrix, projected it into the symplectic complement of the
  point and made it symplectic with `sr!`, whose factor is not orthogonal: on one `10 × 4` point the
  section `[U Uˢ]` had condition number `6.4e3`, and gradient descent measured in its coordinates
  stalled far from the minimum. It now takes an orthonormal basis of the complement from a full QR
  decomposition and brings the Poisson tensor in that basis to its normal form with a Hermitian
  eigendecomposition. The columns stay orthogonal; the condition number of the completion was at
  most `0.94` times that of the point over 3000 draws at three sizes, and it is `1` where the point
  is orthosymplectic. `sr!` no longer enters, so the `DomainError` of A22 cannot reach it. Closes
  K24.
- **The API reference is an overview and six pages, grouped by topic.** It was one `@autodocs`
  page over the whole package, which had grown past Documenter's 200 KiB `size_threshold`, so
  `docs/make.jl` raised the threshold to 600 KiB, and every new docstring brought the page closer
  to that limit. The overview keeps the old URL, `api/`, and holds the module docstring and the
  index of every docstring. The pages are Manifolds, Special Matrices, Retractions, Optimizers,
  Optimizer Methods and Linesearch, each listing its source files, and the threshold is
  Documenter's default again.
- **The `Adam` docstring and the Weights on Manifolds docs warn that the iterates of `Adam` depend
  on the section.** The entrywise moments do not commute with a change of the section, so on every
  manifold the path of `Adam` depends on the section, except on a Stiefel point with at most one
  complementary column (`N - n ≤ 1`), on `Gr(1, 2)` and on a full-width `SymplecticStiefelManifold`
  point, whose completion is empty; on a Grassmann point with `n ≥ 2` a change of the
  representative `Y ↦ YQ` moves it for every `N - n`; `scripts/adam_section_exceptions.jl` checks
  the Stiefel and Grassmann cases and exits with status 1 when one fails. On `StiefelManifold` and
  `GrassmannManifold`, `global_section` draws the completion at random, so for `N - n ≥ 2` the path
  depends on that draw (A5). On `SymplecticStiefelManifold` below full width the completion is
  deterministic, and the path depends on it and on the transported section (K57).
  `scripts/stiefel_adam_section.jl` gains a third part that measures what this does to the gap to
  the minimum on `St(3, 8)` over 32 sections: the largest gap is 1.05 to 4.0 times the smallest
  while `Adam` still descends, and about 200 times at step size `0.1` after 600 steps. The docs
  page has the table.
- **CI runs the tests as the groups `core`, `backends`, `optimizers` and `slow`, one job each.**
  `test/ci-groups.toml` lists them, and empty `ARGS` still runs all four (and `metal` on Apple
  silicon). The tests on another array backend and `device solve!` move to `backends`; the
  optimizer integration tests move from `slow` to `optimizers`. The `macOS-latest` jobs no longer
  run the `metal` group, and the jobs of the `Metal` workflow become required checks.
  `.github/workflows/CI.yml`, `codecov.yml` and the git hooks in `.githooks/` follow the Harness
  template, which runs one CI job per group and checks the group files.
- **The docstrings and the docs no longer rank one optimization method above another.** The
  docstrings of `DFP`, `Adam` and `ScalarMomentAdam` and the pages Linesearches on Manifolds and
  Weight Decay on Manifolds state what a method does, or which quantity differs and under which
  conditions, in place of ranking words such as "better", "beat", "weaker", "a poor thing to
  search along" and "outperforming". `ScalarMomentAdam` now says that which of
  it and `Adam` reaches a lower loss depends on the objective, the step size and the number of
  steps. The measured comparisons with their conditions stay as they were. The warning against a
  searching line search in the docstring of `AdamWithEuclideanDecay` and the matching item of
  Weight Decay on Manifolds give the same two facts in the same words: the merit of the search is
  the bare objective, so the search undoes the decay, and an `α` that varies from step to step
  makes the regularization strength vary with it.

### Fixed

- **A sandboxed run of the `metal` group records the device skip, with no Metal cache built
  outside the sandbox.** Metal.jl 1.11.1 ran its precompile workload where `Metal.devices()` is
  empty, as in a sandbox, and `using Metal` failed with `Failed to precompile Metal`. Metal.jl
  1.12, which `test/Project.toml` requires since 0.10.0, runs the workload only where a device
  exists (JuliaGPU/Metal.jl#1000). This closes K15. No change to the package code.

- **`apply_section!` has no ambiguous methods on Julia 1.14 and 1.15.** The Stiefel and the
  Grassmann method took a section with any lift, and so met the vector-space method for a section
  whose lift is `nothing`. On Julia 1.14.0-alpha2 and 1.15.0-DEV the test "no ambiguity between two
  of this package's own methods" failed on the two pairs. A section of a Stiefel or a Grassmann
  point always has an array lift, because `global_section` of both returns one, so the two methods
  now take only such a section. No call changes. This closes K43.

## [0.10.0] — 2026-11-09

### Breaking Changes

- **KernelAbstractions 0.10.** `[compat]` takes `KernelAbstractions = "0.10.5"` and no 0.9
  release, so an environment that holds KernelAbstractions 0.9 does not resolve this version. On
  0.10 the `CPU()` backend is PoCL, which compiles every kernel to SPIR-V. For a caller:
  - The kernel-backed operations of the owned matrices on the host refuse an element type that is
    not `isbits` with an `ArgumentError`: the products of `SymmetricMatrix`, `SkewSymMatrix`,
    `StrictlyLowerTriangular` and `StrictlyUpperTriangular` with a matrix, the sum of a
    `SkewSymMatrix` and a matrix, the projections `SymmetricMatrix(A)`, `SkewSymMatrix(A)` and the two triangular ones, and the
    storage gradient of a symmetric or skew leaf. So a `BigFloat` matrix, and a `BigInt` one,
    which projects to `BigFloat`, no longer project; on 0.9 they did. A compiled kernel cannot
    hold such a number.
  - A host operand of those operations that is not an `Array`, or a transpose, adjoint, view or
    reshape of one, is made dense once before the kernel runs: an owned matrix, a view of one, the
    `R` factor of `sr`. The results do not change. On 0.10 such an operand cannot be a kernel
    argument, and `R * SkewSymMatrix`, `SkewSymMatrix(view(W, …))` for a `SkewSymMatrix` `W`, which
    `StiefelLieAlgHorMatrix(W, n)` builds, and the projection of a `SkewSymMatrix` failed to compile.
  - A device backend is a backend that is not `CPU()`. 0.10 deprecates `KernelAbstractions.GPU` as an
    alias of `Backend`, the supertype of `CPU`, so `backend isa GPU` took the host for a device:
    `Optimizer(x, F)` refused a default gradient for a host iterate, which is the doctest failure
    of Dependabot PR #163. The device methods of `rand`, `default_eltype` and the
    `SymplecticStiefelManifold` refusals take a `KernelAbstractions.Backend`, and the CPU methods
    stay more specific.
- **The extension needs AbstractNeuralNetworks 0.10**, its first release on KernelAbstractions
  0.10: the `[weakdeps]` bound is `AbstractNeuralNetworks = "0.10"`.

### Changed

- **The test environment takes the GPU stack of KernelAbstractions 0.10.** `test/Project.toml` has
  `JLArrays = "0.5"`, `Metal = "1.12"`, `GPUArraysCore = "0.2.1"` and `Zygote = "0.7.5"`: the
  first releases that accept KernelAbstractions 0.10 or `GPUArrays` 12, which Metal 1.12 needs.
  Zygote 0.7.0 to 0.7.4 bind `GPUArrays` at 11, so the Downgrade job could not resolve at the
  old floor. JLArrays 0.5 refuses to hand a `JLArray` to LAPACK and BLAS, as a device array does,
  so `test/helpers/jlarray_cholesky.jl` gives the stand-in device the Cholesky factorization a
  real device has from its vendor library. `test/integration/rgrad_backend.jl` states that a
  device gradient at a host point raises in the host BLAS and not in the guard, and
  `test/integration/device_products.jl` that `geodesic(B, ProjectedSkew())` on a `JLArray` raises
  in LAPACK's `qr`; the check that its own steps stay on the device is gone (K55). On Julia 1.15
  the generic `lu` that `cayley` and `metric` reach on a `JLArray` calls LAPACK and does not
  scalar-index, so the tests that pin where they stop accept `Illegal conversion of a JLArray to a
  Ptr` beside `Scalar indexing is disallowed`. CI runs the tests
  with `check_bounds: auto`, as the canonical workflow does.
- **`scripts/cpu_backend_cost.jl` measures the hot paths on `CPU()`.** Against the base commit
  `f593928` (KernelAbstractions 0.9.45), on 0.10.7, Julia 1.13.3, M4 Max, BLAS on one thread, each
  script in two cold processes at a machine load of 9 to 12 (median time of 200 samples, minimum
  `@allocated` of 5 calls):

  | row, `Float64` | 0.9.45 | 0.10.7 |
  |:--|--:|--:|
  | `map_to_Skew`, 8 × 8 | 400 B, 0.12 µs | 288 B, 0.23 µs |
  | `map_to_Skew`, 64 × 64 | 17 808 B, 15 µs | 16 448 B, 2.9 µs |
  | `SkewSymMatrix(64) * B(64 × 8)` | 4 304 B, 15 µs | 4 176 B, 8.7 µs |
  | `mul!(C, SkewSymMatrix(64), B)` | 128 B, 15 µs | 0 B, 8.4 µs |
  | `SymmetricMatrix(64) * B` | 4 304 B, 17 µs | 4 176 B, 8.7 to 9.1 µs |
  | `StrictlyLowerTriangular(64) * B` | 4 304 B, 7 to 11 µs | 4 176 B, 3.8 µs |
  | one `Adam` step, Stiefel `64 × 8` and two `Dense(64, 64)` | 11 312 B, 45 µs | 11 200 B, 47 µs |

  A launch on `CPU()` no longer allocates (128 B less per kernel), an 8 × 8 kernel takes about
  0.1 µs longer, and a 64 × 64 kernel is 2 to 5 times faster. The training steps of
  `GradientMethod`, `MomentumMethod` and `Adam` change by less than the spread of the runs, in both
  precisions.

- **The `metal` test group checks the manifold operations.** The ten rows of
  `scripts/metal_check.jl` that CI did not run, `rand` on the device, `rgrad` and its refusal of a
  host gradient, `metric` and `geodesic` under `ScaledSquaring` and `NativePade`, move to
  `scripts/device_manifolds.jl`. `test/devices/metal.jl` asserts them, and `metal_check()` still
  prints them. The function seeds the global generator, so the `rand` rows draw the same matrices
  on every run.
- **Lower bounds for the merged downgrade check.** The CI Downgrade job resolves `Project.toml`
  and `test/Project.toml` together at their lower bounds and runs the suite there. These floors
  rise so that the suite passes at them on Julia 1.12 (the `KernelAbstractions` floor is under
  Breaking Changes):
  - `Aqua` (test) 0.8 → 0.8.14. Older releases read `TypeName.mt`, which Julia 1.12 no longer
    has, so `Aqua.test_piracies` throws; 0.8.14 reads `Core.methodtable`.
  - `JET` (test), no bound before, now `0.10.1, 0.11, 0.12, 0.13`. JET 0.10.0 throws
    `unhandled LimitedAccuracy` in its captured-variable pass; 0.10.1 calls `ignorelimited` there.
  - `Documenter` (test), no bound before, now `1.8.1`. Without a bound the merged resolve picks
    0.20.0, older than the exported `DocMeta` of 0.23.0; 1.8.1 is the first release whose
    `DocMeta` respects the world age of bindings in Julia 1.12.

### Fixed

- **The Downgrade, `Julia pre` and `Julia nightly` jobs resolve the test environment again.**
  `Metal` 1.11.1 needed `LLVM` 7.2 to 9, so the Downgrade job's `LLVM` 10 could not take it (K23),
  and the `LLVMExtra_jll` of `LLVM` 9.13.2 has no build for the LLVM 23 of Julia 1.14 and 1.15
  (K42). `Metal` 1.12 takes `LLVM` 10.4. The compat floors of `Project.toml` and
  `test/Project.toml` resolve together on Julia 1.12 with `LLVM` 10.4.3, and on Julia
  1.14.0-alpha2 and 1.15.0-DEV.617 (aarch64, macOS) `Metal` 1.12.0 resolves `LLVMExtra_jll` 0.0.56
  and `GPUCompiler` precompiles. This closes K23 and K42.
- **An optimizer on a `SymplecticStiefelManifold` is refused when it is built.** `TrainingOptimizer`
  and `Optimizer` built one for `Adam`, `GradientMethod` and `MomentumMethod`, and `Optimizer` also
  for `BFGS` and `DFP`, and the first step raised a `MethodError` from `global_rep!`, which names
  neither the type nor the reason. They now raise an `ArgumentError` that says the package does not
  implement the symplectic horizontal Lie algebra, and names where Bendokat and Zimmermann give it,
  for such a point and for a parameter set with such a leaf, and `TrainingOptimizer` also under a
  `CompositeMethod`. No working call changes. A23 stays open: the type still cannot be optimized
  over.
- **The metric of `SymplecticStiefelManifold` has the right source.** The docstrings of the type and
  of `metric` gave it as the metric of Gao et al. The code is (3.16) and (3.17) of Bendokat and
  Zimmermann, which has no `ρ` and is the canonical-like metric of Gao et al. only at the base point
  with `ρ = 2`. `rgrad` now names its source, and the code does not change.
  `scripts/symplectic_metric_attribution.jl` checks both statements against the formulas of the two
  papers. The docstring of the type also says which horizontal space belongs to which metric: the
  space below (3.4) of Bendokat and Zimmermann to the pseudo-Riemannian metric, the space in (3.13)
  to the metric that the type implements, against the one space of Edelman et al. on the Stiefel
  manifold.
- **The horizontal lifts are printed with `-Bᵀ`.** The docstrings of `StiefelLieAlgHorMatrix` and
  `GrassmannLieAlgHorMatrix` and the page "Global Tangent Spaces" printed `Bᵀ` in the upper right
  block. That matrix is not skew-symmetric, and `getindex` returns `-Bᵀ` there.
- **The manual printed four formulas that disagree with the code.** The page "Standard Neural
  Network Optimizers" had `ρ₁^t` for `ρ₂^t` in the numerator of the weight of the Adam second
  moment, so its two weights did not sum to one, and `√(B₂ + δ)` for `√B₂ + δ` in the direction.
  The page now states the code, which has `δ` outside the root, and says that Eq. (12) of
  Brantner (2023) has it under the root. The page "Retractions" had an `N × N` matrix for the
  `2n × 2n` matrix `𝕀 - ½(B'')ᵀB'` in the Woodbury line, and a final Cayley formula that does not
  equal the Cayley transform: a missing bracket lost a term `½B̄`. Both lines are now Eq. (37) and
  Eq. (39) of Appendix D of that paper, and the final one, `𝕀 + B'(𝕀 - ½(B'')ᵀB')⁻¹(B'')ᵀ`, is
  what `cayley` computes. The code does not change. `scripts/verify_adam_cayley_manual.jl` checks
  each formula against a run of the code or the dense definition, with the printed form as a
  control that fails.
- **The Adam default `β₂ = 0.99` cites its source.** The docstring of `Adam` and the manual cited
  Goodfellow et al., page 301, which does not mention Adam; Algorithm 8.7 of that book suggests
  `0.999`, as Kingma and Ba do. The value comes from the experiments of Brantner (2023), and both
  places now say so. The default does not change. This closes K48.
- **Three more statements of the manual.** The derivation of the exponential on "Retractions" has
  the transpose of `B''`, which closes K50. Its cost paragraph no longer says that `cayley` ends
  with a product of two `N × N` matrices, which closes K51. "Weight Decay on Manifolds" no longer
  says that `GeometricMachineLearning` defines an `AdamOptimizerWithDecay`: GML re-exports this
  package's. This closes K52.

## [0.9.2]

### Added

- **Stiefel metric traits.** `StiefelMetric`, with `CanonicalMetric` and `EuclideanMetric`, is
  the last argument of `rgrad(Y, G, m)` and `metric(Y, Δ₁, Δ₂, m)`. The Euclidean gradient is
  the tangent projection `G - Y(YᵀG + GᵀY)/2`, and its metric is `tr(Δ₁ᵀΔ₂)`. The two-argument
  `rgrad` and the three-argument `metric` are the canonical metric, as before. `rgrad`, with two
  arguments or three, and the four-argument `metric` raise a `DimensionMismatch` before any work
  when a matrix argument has another size than the point.
- **The direct Cayley retraction `cayley_direct(Y, Δ)` and `cayley_direct!(Y_new, Y, Δ, ws)`.**
  It retracts a tangent matrix `Δ` at `Y ∈ St(k, M)` through the rank-`2k` Sherman–Morrison–Woodbury
  form of the Cayley transform, with one `2k × 2k` solve. It needs no global section, so it does
  not draw the `M × (M - k)` orthogonal complement. `DirectCayleyWorkspace(Y)` holds its
  `O(Mk + k²)` buffers. With a workspace, a call allocates 128 B at both `M = 200` and
  `M = 800` (`k = 4`, `Float32` and `Float64`, a cold process on Julia 1.13). The solve is an
  in-place `LinearAlgebra.lu!`, so the retraction runs on a backend that supplies one, such as
  Metal, and not on `JLArrays`, where it raises a scalar-indexing error.
  `DifferentiatedCayleyTransport` below runs on the same backends.
- **Vector transports along it.** `transport(Y_new, Y, Δ, Ξ, tr)` and `transport!` with
  `ProjectionTransport`, the projection onto the tangent space at `Y_new`, or
  `DifferentiatedCayleyTransport`, the differential of `cayley_direct` in the direction `Ξ`.
  Both are subtypes of `AbstractVectorTransport`. `DifferentiatedCayleyTransport` accepts any
  `Ξ` and drops its part off the tangent space at `Y`.
- **Three Stiefel optimizers that step in the tangent space, with no global section.**
  `DirectMomentum`, `DirectScalarMomentAdam` and `FactoredStiefelAdam` step a `StiefelManifold`
  `Y ∈ St(k, M)` in `T_Y St(k, M)` itself: they retract with `cayley_direct!` and carry their
  first moment to the new point with `ProjectionTransport` or `DifferentiatedCayleyTransport`, so
  no cache, state or workspace of theirs holds an `M × M` array. `DirectMomentum` is gradient
  descent with momentum. `DirectScalarMomentAdam` is the Cayley Adam of Li et al. (2020) with one
  scalar second moment. `FactoredStiefelAdam` has one adaptive learning rate per mode: an
  entrywise second moment of the vertical part `YᵀG` and a columnwise one of the horizontal part
  `(I - YYᵀ)G`, so its step is a tangent vector with no projection after it, and its iterates are
  left `O(M)`-equivariant. It forms each horizontal part with two passes of the projection,
  transports the vertical and the horizontal part of its first moment one at a time, and adds a
  floor `√eps(T)·σ`, relative to the size `σ` of both second moments, to both denominators. So
  the round-off of a part of the gradient that is zero, as for a loss that is invariant under
  `Y ↦ YR`, stays round-off and does not grow into a step of norm `α_max`. Each method takes a
  `metric` and a `transport` keyword; the two Adam methods also cap the Frobenius norm of a step
  at `α_max`. A coefficient out of its range is an `ArgumentError` at construction, and also where
  its conversion to the element type of the parameters takes it out of its range. A gradient with
  an entry that is not finite is an `ArgumentError` before the state moves, and in a
  `CompositeMethod` before any leaf moves. `DirectScalarMomentAdam` and `FactoredStiefelAdam` are
  members of `AdamFamily`. `TrainingOptimizer` steps them, alone on a `StiefelManifold` or as the
  `manifold` method of a `CompositeMethod`, and builds a `DirectCayleyWorkspace` for them; it
  refuses a `retraction` other than `Cayley()` with an `ArgumentError`. `Optimizer` does not take
  them. A step allocates the same at `M = 200` and `M = 800` (`k = 4`, `Float32` and `Float64`, a
  cold process on Julia 1.13): 128 B with `ProjectionTransport`, alone and in a `CompositeMethod`
  with `Adam`, and 256 B with `DifferentiatedCayleyTransport`. Their states,
  `DirectMomentumState`, `DirectScalarMomentAdamState` and `FactoredStiefelAdamState`, are
  exported.

### Changed

- **A training step writes the Riemannian gradient of a Stiefel or a Grassmann leaf into a buffer
  instead of allocating it.** `TrainingOptimizer` holds the buffers, an `N × n` gradient and an
  `n × n` product per such leaf, and passes them to its `PrecomputedGradient`, which fills them
  with the new `rgrad!`. Measured with `scripts/parameter_set_step_cost.jl` (Julia 1.13.2,
  `--check-bounds=auto`, one BLAS thread), one step on model A with a `64 × 8` `StiefelManifold`
  and a `64 × 64` `SymmetricMatrix` weight allocates 5 968 B in `Float32` and 11 312 B in
  `Float64`, against 10 560 B and 20 256 B at the base commit `fa92a28`, for all five first-order
  methods. Model A alone still allocates nothing. `PrecomputedGradient(x, dp)` without buffers
  computes what it did before. `PrecomputedGradient` and `TrainingOptimizer` each gain a type
  parameter and a field, so a caller who names the positional constructor of either passes one
  more argument.

### Fixed

- **A training step of `ScalarMomentAdam(; ambient_norm = true)` raised an `AssertionError` on its
  first step.** The ambient norm called the gradient on the flat storage of the point, which a
  `PrecomputedGradient` answered with `rgrad` of that vector against its `N × n` matrix `dp`, so
  `TrainingOptimizer(Y; algorithm = ScalarMomentAdam(; ambient_norm = true))` could not take a
  step. The ambient norm of a precomputed gradient is now `sum(abs2, dp)`, the norm of the gradient
  the step is given. The testset "a ScalarMomentAdam training step squares the ambient gradient it
  is given" in `test/manifold_optimizers/scalar_moment_adam_optimizer.jl` fails without the fix.
  This closes K44.

## [0.9.1]

### Fixed

- **Files that tag a leaf `LowerTriangular` or `UpperTriangular` load again, which reverses the break 0.9.0 announced.** 0.9.0 renamed the two types to `StrictlyLowerTriangular` and `StrictlyUpperTriangular` and registered only the new names with `NeuralNetworkParameters.register_parameter_type!`. A file carries the name its leaf had when it was written, so `load(NetworkParameters, file)` raised "ArgumentError: the file contains a parameter of type `LowerTriangular`, which is not registered" for a file written by GeometricOptimizers before 0.9, or by GeometricMachineLearning 0.8 and earlier, a saved `VolumePreservingFeedForward` network among them. With a prototype, `load(NetworkParameters, file, prototype)`, this package's layout (a `storage` group) still loaded, but GeometricMachineLearning's older layout (`gml_type`, no `storage`) had no way in. The old names are registered again and rebuild the renamed types. The testset "a file written before the triangular types were renamed still loads" in `test/integration/neural_network_parameters_protocol.jl` has a nested testset per layout, `protocol_layout` and `gml_layout`; each builds a file with the old names and loads it without a prototype. It checks the lookup with files the test writes, not a file an old release wrote.

- **`retraction_differential(::Cayley, B, α)` builds its identity in a way a device cannot serve.**
  `Base._one` writes the diagonal of an `AbstractMatrix` in a scalar-indexed loop, which a
  `KernelAbstractions` backend refuses. On a `JLArray` lift under `allowscalar(false)` the call
  raised `Scalar indexing is disallowed`, and the in-place workspace arm is bound to a host
  `Matrix`, so a device workspace fell through to it. `unit_matrix` answers with a kernel, as
  `geodesic` and `cayley` already do.

- **`Ω` computed a matrix nothing read.** `YY = Y * Y'` was assigned and never used. The shared
  body is `(2Δ - Y(YᵀΔ))Yᵀ`: one `N × N` product and no identity, for both manifolds. At `N = 60`,
  `n = 5` a call allocates 55 584 B, against 317 424 B at the base commit `78f76f4`.

- **The two-argument `NewtonOptimizerCache` constructor is deleted.** No call site reached it, and
  the comment that kept it alive claimed an arity error it did not have: the struct has nine
  fields and the call passes nine values. The real failure, were it ever called, is a
  `MethodError` on `Gradient(problem)`.

- **An out-of-range index answered `0.0` instead of raising.** The last branch of each structured
  matrix's `getindex` is reached for a zero block as well as for an index outside the matrix, so
  `A[1, 100]` on a triangular returned `0.0`; the skew and symmetric matrices raised from inside
  the packed vector's index arithmetic, with a message naming neither the matrix nor the index.
  All four types, and both lifts, now check the index first. The check is `@boundscheck`, so
  `@inbounds` at the call site and `--check-bounds=no` elide it; `-O3` does not.

- **`*(::SkewSymMatrix, ::SkewSymMatrix)` makes its right operand dense without an identity on the
  host.** `A1 * (one(A2) * A2)` built an `N × N` identity in order to reach the dense form. On the
  host the right operand is now copied entrywise by `_dense_skew`; a device, which serves no scalar
  `getindex`, still multiplies by the identity. At `n = 6` the product costs 896 bytes, against
  1 824 bytes at the base commit `78f76f4`.

- **Two properties of the training step have tests of their own**, moved from
  GeometricMachineLearning's suite, in `test/integration/network_parameters_optimizer.jl`. The
  gradient of a `NetworkParameters` with a `StiefelManifold` or `GrassmannManifold` leaf beside
  plain leaves is checked leaf by leaf, in `Float32` and `Float64`: `PrecomputedGradient(ps, dp)(ps)`
  gives `rgrad` on the manifold leaf and the Euclidean gradient, unchanged, on the plain ones. The
  check in `test/integration/training_optimizer.jl` compares the call with `rgrad(ps, dps)`, which
  is how the call is defined, so it cannot fail, and it has no Grassmann leaf. And a `Float64`
  step size on `Float32` parameters is checked as the step it takes: for `Adam` and
  `MomentumMethod`, `linesearch = 0.1` gives the same iterate as `linesearch = Float32(0.1)`, where
  before only the converted step size was compared. No package code changes.

### Added

- Added **`scripts/retraction_records.jl`**, the retraction benchmark of
  `scripts/retraction_accuracy.jl` as machine-readable CSV records instead of tables. Each row
  is one invocation, not a `minimum` over repetitions: a warm-up row at repetition 0, then
  the steady-state rows, each written as soon as it is measured. A row's runtime and
  allocation come from the same call. Host and device allocation are separate metrics, and
  a CUDA path runs beside the host one. A call that throws gives a row with `success=false` and
  `NaN` errors; an error in the transfer or the comparison after the call propagates. The CSV
  has the columns of schema version 1; a change to them bumps the version.

  `--scales` takes a subset of the sweep's eight scales and rejects any other value. Each selected
  scale gets the lift the full sweep draws for it, so a row's `seed` and `scale` identify its
  lift. The four `--source-*` options are required and stamped unchanged into every row; the
  script does not capture the checkout's identity itself. The script runs with one BLAS thread,
  as the tables of `retraction_accuracy.jl` do.

  The lift sweep is shared: `SCALES` and `sweep` live in `scripts/retraction_sweep.jl`, which both
  scripts include. With the default options the sweep draws the same lifts as before, so
  `scripts/retraction_accuracy.jl` prints the same tables. `docs/src/exponential_algorithms.md`
  draws the same sweep, the same seed and the same eight scales, from its own copy of those
  lines; the header of `scripts/retraction_sweep.jl` says so.

- Added **`CompositeMethod(; manifold, array)`**, two first-order methods for one parameter set:
  `manifold` steps every `Manifold` leaf and `array` every other leaf. It is for a network with
  Stiefel weights beside ordinary arrays, which no single method covers, because
  `ScalarMomentAdam` steps a single `StiefelManifold`. `TrainingOptimizer(ps; algorithm =
  composite)` holds the cache, the state and the retraction buffers of every leaf, for the method
  of that leaf and in the element type of `ps`, in trees of the shape of `ps` (`opt.state.L1.weight`
  is the state of that leaf). `optimization_step!` takes the ordinary training step on every leaf,
  so every leaf moves to the bit as under a `TrainingOptimizer` of its own, and a composite of
  `Adam` on both sides moves as `Adam` on the whole set. The leaves share the step size of each
  step: `default_step_size` of a composite is its methods' default where they agree, and an
  `ArgumentError` asking for `linesearch` where they do not. A step refused for a shape or an
  element type moves no leaf.

  Any other method, or a composite, as either argument is a `MethodError`, and so is a composite
  for a single leaf, which takes its method directly. `CompositeMethod` is not an `OptimizerMethod`,
  so `Optimizer` does not take it (a `TypeError` at the keyword): its line search finds one step
  length for the direction of the whole set. A composite step allocates what `Adam` on the whole
  set allocates: nothing on dense leaves, and the retraction of a Stiefel leaf. The step runs a walk
  of NeuralNetworkParameters inside the walk over the leaves, which allocates on 0.5.1, and the
  construction runs a `mapparameters` inside the `mapparameters` over the leaves, whose result type
  is not inferred on 0.5.2. There a caller that builds the optimizer and steps it in one function
  allocates 64 B per step, on a dense set where `Adam` on the whole set allocates nothing. So the
  `[compat]` floor of NeuralNetworkParameters is 0.5.3, and the optimizer of a composite is inferred.

- Added **`observer`** to `TrainingOptimizer`, the same keyword as `Optimizer`, and `step_observer`
  reads it back. Each `optimization_step!` reports one `:retraction_application` phase, around the
  retraction, the copies of the retracted point and `advance_state!`, as `solve!` does in
  `solver_step!` and in `update!` of the state. A `CompositeMethod` reports one per leaf. The
  gradient is the caller's, so a training loop brackets its reverse pass and the step in phases of
  its own (see the observers chapter). Without the keyword the observer is a `NoStepObserver`, and
  the step is the one it was before.

### Changed

- **A manifold solver step allocates the buffers it used to rebuild at every trial.** The line
  search makes a scaled copy of the direction for every trial step, and the slope evaluation lifts
  a fresh horizontal lift out of a fresh ambient gradient. `trial_iterate!` and `trial_slope` each
  take an optional positional buffer, `scaled` and `lift`. The default allocates one; on a vector
  the default is `nothing`, and nothing is allocated. `linesearch_problem` builds the scaled
  direction, the lift and the differential once per problem. Each method has one code path.

  The gradient is lifted in place. One in-place `global_rep!` method serves both lifts: on both it
  writes the `B` block of a lift that already exists, as a `mul!`, and on a Stiefel lift it also
  writes the skew `A` block, as one fused projection kernel. A Grassmann lift has no `A` block to
  write: its `A` block is the zero matrix. The out-of-place `global_rep` writes into a fresh zero
  lift through the same method. The vector-space arm of `global_rep!` covers a plain-vector
  solution; the container form reaches it for every plain-array leaf of a parameter set, and
  `(::Gradient)(g::NetworkParameters, x, state)` writes with `global_rep!` too. The container form
  walks the parameter set with `mapparameters!` and calls `global_rep!` on each leaf.
  `_refresh_latest_gradient!` and `_trial_slope` each keep two methods, one for a plain vector and
  one for a manifold or a parameter set.

  Measured with `scripts/solver_step_allocations.jl` on the base commit `78f76f4` and on this
  branch. The setup is `StiefelManifold{Float64}` at `40 × 5`, an allocation-free objective and
  gradient, Julia 1.13.1, `--check-bounds=auto` and one BLAS thread. Each figure is the median over
  21 steps after 3 warm steps.

  | `solver_step!` | before (`78f76f4`) | after |
  |:--|--:|--:|
  | `BFGS`, default search | 50 688 B | 38 624 B |
  | `GradientMethod`, default search | 50 688 B | 38 624 B |
  | `GradientMethod`, default search, maximum over the 21 steps | 58 752 B | 44 928 B |
  | `GradientMethod`, fixed step `1/50` | 20 880 B | 18 368 B |

  What remains of a step is in part the ambient gradient that the user's gradient functor
  allocates. Removing that needs a `SimpleSolvers` protocol change, because the one-argument form
  allocates its destination and the two-argument form of `GradientFunction` takes only an
  `AbstractVector`. This is K41 in `KNOWN_ISSUES.md`, beside K35 to K37. The rest of what a step
  still allocates is not broken down here.

- **The four dense-to-packed projections build their packed vector in one kernel.** Each took a
  full `n × n` intermediate and then launched one kernel per row to copy the triangle out. One
  kernel over the `n × n` range reads the argument entrywise and writes the packed form, so a call
  allocates the packed result and under 40 kB beyond it. Measured with
  `scripts/solver_step_allocations.jl` at `n = 1024`, on the base commit `78f76f4` and on this
  branch:

  | | before (`78f76f4`) | after |
  |:--|--:|--:|
  | `map_to_S` | 21 111 184 B | 4 210 864 B |
  | `map_to_Skew` | 21 086 368 B | 4 210 864 B |

  In one run on a loaded machine each is about three times faster.

- **`symplectic_gram_schmidt!`, `sr!` and the four `apply_S_*!` functions read their columns as
  views.** The reads they replaced, `A[1:(2N), i]` and `B[row_ind, i]`, copied a whole column per
  read. Measured with `scripts/solver_step_allocations.jl` on the base commit `78f76f4` and on this
  branch: `symplectic_gram_schmidt!` on a copy of an `80 × 80` matrix allocates 11 188 816 B before
  and 6 770 832 B now; `sr!` on `80 × 6` allocates 53 360 B before and 45 808 B now, as its update
  loop now reads its columns as views too; `apply_S_left` on `80 × 3`, against the decomposition of
  an `80 × 6`, allocates 62 080 B before and 50 368 B now. `symplectic_gram_schmidt!` is
  bit-identical to before. `sr!` agrees to round-off, with a relative difference of at most
  2.2e-11 over three sizes, because a view with an index vector sums in a different order.

- **The two horizontal lifts share one file for their common method families.** The families are
  written once in `src/lie_algebras/lift_families.jl`, in one
  `for L in (StiefelLieAlgHorMatrix, GrassmannLieAlgHorMatrix)` block of `@eval`s: the pair
  operations `_owned_add`, `_owned_sub` and `add!`, the unary `-`, the scalar `*` and `mul!`, and
  `zero`, `copy`, `copyto!`, `fill!`, `_round`, `similar` and `similar(A)`. Each method binds both
  arguments to the same concrete lift, so dispatch refuses a mixed pair, and a sum of two lifts of
  different species falls through to the dense `_owned_add(A, B)` in `src/ambiguities.jl`. Outside
  the loop, on `AbstractLieAlgHorMatrix`, only the scalar product with the scalar on the left,
  `mul!` with the scalar first, and `rmul!` remain. `zeros` and `rand` stay in each type's own
  file, because a caller may name the storage arrays as well as the element type.

### Removed

- The commented-out `update_section!` block in `global_sections.jl`, and the `apply_section!` method
  over a section as its destination, which no call site reached.

## [0.9.0]

**This release makes the package the optimizer that GeometricMachineLearning trains with.**
`TrainingOptimizer` and `optimization_step!` take one step per minibatch with a gradient the caller
computes, and an Adam step on a dense parameter set allocates nothing. The methods carry no element
type: `Optimizer` and `TrainingOptimizer` convert them to the element type of the parameters.
`solve!` runs on a device with `GradientMethod`, `MomentumMethod`, `Adam`, `BFGS` and `DFP`, the
owned matrix types share one allocator convention, and every numeric test runs in `Float32` and
`Float64`. The package needs Julia 1.12 and NeuralNetworkParameters 0.5. The entries below carry
the evidence.

### Fixed

- **`storage_gradient` of a `StiefelLieAlgHorMatrix` takes a cotangent of the lift's own type** (closes K20). It indexed the cotangent with ranges, which a lift does not take, and raised a `MethodError`; a block method now doubles the `B` block and gives the `A` block the `SkewSymMatrix` method, which is the storage gradient of the dense `[A -Bᵀ; B 0]`, in the element type of the parameter.

- **The `[compat]` floors of `KernelAbstractions` and `ChainRulesCore` name versions that cannot be installed with the rest of the package.** `KernelAbstractions = "0.9"` allowed 0.9.0, which needs Adapt below 4, while `GPUArraysCore` 0.2 needs Adapt 4 and Metal 1.10 needs `KernelAbstractions` 0.9.38 or later. `ChainRulesCore = "1"` allowed 1.0.0, while `AbstractNeuralNetworks` 0.8 needs `ZygoteRules` 0.2.7, which needs `ChainRulesCore` 1.9 or later. The floors are now `0.9.38` and `1.25.1`. The Downgrade job failed to resolve at the old floors. A resolve of the test environment with every direct dependency at its floor succeeds with the new ones; whether the suite passes there is checked by the Downgrade job.

- **`AdamWithEuclideanDecay` steps a `SkewSymMatrix`, `StrictlyLowerTriangular` or `StrictlyUpperTriangular` leaf.** The decay broadcast into the matrix, and these types define no `setindex!`, so the step raised a `CanonicalIndexError`. The decay now acts on the storage of every structured matrix, `SymmetricMatrix` included; the matrices are linear in their storage, so the step is Adam's step minus `ηλ` times the leaf.

- **`global_section` is orthogonal to the point on every draw**, for the Stiefel and the Grassmann manifold (closes open issue A29). It projected the span of `Y` out of a Gaussian draw once and then orthonormalised, and the orthonormalisation multiplies the rounding error left in that span by the condition number of the projected draw, which has a heavy tail. The worst of a few thousand draws gave `‖Yᵀλ‖` of `3e-3` to `7e-2` in `Float32`, depending on the size, and `9e-12` to `8e-11` in `Float64`, and a `Float32` geodesic that far off the manifold. It now projects and orthonormalises a second time; the first result is orthonormal, so the second pass amplifies nothing. Over 20000 host draws at `6 × 3` and 2000 at the other sizes, the largest `‖Yᵀλ‖` falls from `7.9e-3` to `1.5e-7` at `6 × 3`, from `6.7e-2` to `6.1e-7` at `200 × 10` in `Float32`, and to `1.1e-15` in `Float64`; on Metal it is at most `3.4e-7`. Projecting twice before one orthonormalisation does not fix it (`5e-2` at `200 × 10`). A section now costs about twice as long on the host: `0.71 → 1.5 μs` at `6 × 3` and `563 → 1150 μs` at `200 × 10` in `Float32`, one thread. On Metal (an M4 Max, the median of 100 calls in one warm session) the ratio is `3.0×` at `6 × 3` (`20 → 60 ms`), `1.1×` at `50 × 3` (`32 → 34 ms`) and `3.4×` at `200 × 10` (`23 → 80 ms`); those times are mostly launch and synchronisation latency, and a cold measurement per variant is not done. The second pass draws nothing, so a seeded run consumes the same random numbers and its section moves only by the error this removes. The host figures come from `scripts/global_section_orthogonality.jl`; `scripts/geodesic_section_tail.jl` measures the geodesic, where no retraction of 20000 exceeds `1f-4` any more, on the host or on a JLArray.
- **`StiefelProjection(backend, T, N, n)` with more columns than rows (`n > N`) or with no columns (`n == 0`) builds on a device.** Its kernel launched `n` work items to write the diagonal, and an `N × n` matrix has `min(N, n)` diagonal entries. For `n > N` the call raised a `BoundsError` — on JLArrays from the kernel, on Metal as a `KernelException`; for `n == 0` Metal raised a `DivideError` on the empty launch. The kernel now launches `min(N, n)` work items and is skipped when that is zero. The host constructor was not affected. The docstring states what such a projection is: `Matrix{T}(I, N, n)`, whose columns are orthonormal only for `N ≥ n`.
- **Two tests say what they claim.** The device sweep (`scripts/device_products.jl`, run by `test/integration/device_products.jl`) seeds the global section its retraction rows draw, so a rare section no longer fails the suite once in about 400 runs; the entry on `global_section` above fixes the cause. And the `StiefelProjection` testset that meant to compare the host constructor with the backend one compared the host constructor with itself, because `StiefelProjection(CPU(), …)` routes to it; it reaches the backend constructor through `invoke` now. No package code changes.
- **Symplectic Householder right-multiplication and `symplectic_form` now use `transpose` instead of `adjoint`.** The form is bilinear (aᵀJb), not sesquilinear, and `adjoint` conjugates a complex operand. For a complex operand `‖B*S − B*Matrix(S)‖` was wrong by order 1 or more, growing with the conditioning of S (medians for S of size 4, 6 and 10 being 16.7–17.1, 135–169, 7.9e4–1.3e5); for a real one it was negligible. The operations affected are: `B * Sfac`, `B * inv(Sfac)`, row vectors `v' * S`, and `transpose(v) * S`. Real results are unchanged.
- **`+` against a plain matrix refuses a mixed-backend pair for all ten owned matrix types**, not only for `SkewSymMatrix`, `StiefelLieAlgHorMatrix` and `StiefelProjection`. The other seven answered on whichever backend the argument order picked, or raised `Scalar indexing is disallowed`. A same-backend sum keeps its value and type.
- **Every product, sum, difference and three-argument `mul!` among the owned matrix types now runs on the device and matches a host twin.** Before this change, 612 of the 817 calls in a sweep of operations raised `Scalar indexing is disallowed` on JLArrays with `allowscalar(false)`, or failed inside a device kernel. A sweep of 817 calls (`scripts/device_products.jl`, asserted by `test/integration/device_products.jl`) now passes except the two `cayley` retractions, which stop at JLArrays' missing `lu`; on Metal (an M4 Max) all 817 pass. The types covered are `SkewSymMatrix`, `SymmetricMatrix`, both `AbstractTriangular`s, both horizontal lifts, the Stiefel, Grassmann and symplectic Stiefel points, `StiefelProjection`, and the adjoints of the points, of `StiefelProjection` and of a real `SkewSymMatrix` or lift. The operations covered are `*`, `+`, `-` and `mul!` into a plain destination, between two of these types or between one of them and a plain device array, and a scalar product. A `mul!` into an owned destination still raises, because the packed types have no `setindex!`. Named failures that are fixed: `GrassmannManifold` had no product methods, so `cayley`/`geodesic(Y, Δ)`, `apply_section`, `Y * B` and `Y' * B` failed; `Ω(Y, Δ)` for both Stiefel and Grassmann manifolds (through `Y * Y'`); `mul!(C, d, B)` for triangulars, both lifts and `StiefelProjection`, and `mul!(C, B, d)` for every owned type; `B * d` for both lifts; `StiefelProjection` operations `-`, `2f0 * E`, `-E`, `changebackend`, and `E' * X`; dense `+` and `-` of an owned matrix against a plain one broadcast through `getindex`.
- **`mul!` with two element types no longer raises a `MethodError` from the kernel; it reaches LinearAlgebra's generic product.** A product like `SkewSymMatrix{Float32} * Matrix{Float64}` reaches the five-argument `mul!` fallback instead of raising inside a kernel. The `broken` assertions in `test/ambiguities.jl` for that case are fixed.
- **`Sfac` and the adjoint of a point refuse a mixed-backend pair in `+` and `-` against a plain matrix.** Both are members of the owned union now, so the entry methods check them; before, `Sfac ± JLArray` and `Y' ± JLArray` reached `Base`'s generic `+` and `-`, which took the backend from the argument order. This closes open issue A25.
- **Allocator calls that raised a `MethodError` now return the requested type:** `zeros(SkewSymMatrix{Float32}, Int32(3))`, `rand(SkewSymMatrix{Float32}, Int32(3))`, `zeros(CPU(), SkewSymMatrix{Float32}, Int32(3))`, `rand(CPU(), SkewSymMatrix, 3)`, `rand(CPU(), StiefelLieAlgHorMatrix, 5, 2)`, `zeros(StrictlyLowerTriangular, 3)`. A bare type on a device backend takes `default_eltype(backend)` instead of a hard-coded `Float64`: `zeros(JLBackend(), SkewSymMatrix, 3)` is `Float32`.

- **After `solve!` the state holds the iterate `solve!` returns and its objective, for every method (issue #108).** `value(state) == minimum(result)` and `solution(state) == x`. `solve!` now advances the state with `update!(state, opt, x, f)` before the stop check, not after it. Before, Newton returned `value(state) = 0.1939` (the objective one iterate back) against `minimum(result) = 0.0158` on `sum(x.^4)+sum(x.^2)` from `[1,2,3]`.

- **`Δf` in the status spans one step for every method (closes open issue A24).** The status reads `previous_value(state)` and `previous_gradient(state)` instead of the fields `state.f̄` and `state.ḡ`. `GradientMethod`, `MomentumMethod` and `Adam` gave the two-step difference `f[end] - f[end-2]`. `scripts/optimizer_status_delta_f.jl` now prints "one step" for all six methods. `f_increased` reads the same one-step-back objective.

- **A solve at the round-off floor of `f` stops there instead of cycling.** When the line search rejects its direction with `LINESEARCH_FLOOR` and the steepest-descent retry reports `LINESEARCH_FLOOR` too, `solver_step!` takes no step, so `x_converged` stops the solve. Before, it took the `α = 1` that such a search returns untouched. That step overshoots the minimiser, the next step comes back, and in the round-off 2-cycle that follows no one-step criterion fires; the two-step `Δf` of the first-order methods (the entry above) stopped such a solve only when `f` came back to the same bits. A retry that reports `LINESEARCH_EXHAUSTED` or `LINESEARCH_NO_DESCENT` still has its step taken. On the two-sphere problem of `test/manifold_linesearch_tests.jl`, under the default tolerances, `GradientMethod` with `BierlaireQuadratic` and `Cayley` stops at iteration 18 on Julia 1.11.9 and on 1.13.1, where it stopped at 21 and 19; with one-step `Δf` and the `α = 1` step it ran to 1000 and 36. None of the 28 cases of that testset stops later than before, on either version (`scripts/two_sphere_stop.jl`), and the testset runs with the default `f_reltol`.

- **A state used for a second `solve!` repeats the solve of a fresh state, for every method.** `initialize_state!(state, opt, x, f)` resets the iteration count, the iterate, the section and the objective of every state, and then the memory of the method: the secant pair and `Q` of `BFGS` and `DFP`, the momentum of `MomentumMethod`, the moments of the Adam states, and the gradient at `x` of `Newton`. The first Adam step weighs the stored moments by `0`, but that does not clear a moment that an overflowing solve left at `Inf`. Before, a reused state kept its iteration count and its section, so its first step retracted from the point where the last solve ended, and for `GradientMethod`, `MomentumMethod`, `Adam`, `BFGS` and `DFP` the second solve did not give a fresh state's result. On a manifold, a state that starts at another point gets a frame for its new anchor, and a fresh state keeps the frame its constructor drew, so its solve draws no random number.

- **`Δf` on the first iteration is `f(x₁) − f(x₀)` for every method.** `solve!` records `f(x₀)` in the state before the first step. It was `NaN` for every method but `Newton`.

- **The first-order states store the gradient at the iterate they store (closes open issue A10).** `gradient(state)` is `latest_gradient(cache)`, the gradient `solver_step!` refreshed at the accepted iterate, and not the gradient the step was built from. So `Δf̃ = ⟨previous_gradient(state), δ⟩` pairs the gradient a step was built from with that step. The iterates do not change: nothing reads `gradient(state)` to build a step.

- **`Newton`'s state moves its section to the new iterate, not by the gradient (closes open issue A13).** `solver_step!` no longer calls `update!` on a `NewtonState` a second time (the line marked "this will have to be removed later"). `NewtonState`'s section starts at the point it is built from, and `solve!` initialises the state at the starting point. The cache now reuses the gradient `solver_step!` refreshed (one gradient evaluation fewer per iteration), and the state update evaluates nothing: it records `f` from `solve!` and `latest_gradient(cache)`.

- **`zero` of a `StiefelManifold` or `GrassmannManifold` point is no longer its horizontal lift (GO issue #21).** `zero(Y)` is `zero(Y.A)`, a plain zero matrix of the point's shape on the point's backend, and an internal `zero_tangent(Y)` gives the zero lift on the backend of `Y`; `_zero` calls it.

- **An uninitialised manifold gradient cannot read as zero (GO issue #22).** `_fill!(::Manifold, _)`, which silently returned the point unchanged, is deleted, so filling a point raises `fill!`'s error; the BFGS/DFP initialisation fills the tangents (`s`, `ḡ`), not the points.

- **`warn_iterations` warns through `@warn` instead of `println`.** It prints "Optimizer took N iterations." instead of "WARNING: ...".

- **`solve!` runs on a device with `GradientMethod`, `MomentumMethod`, `Adam`, `BFGS` and `DFP` for a plain device vector, a bare `StiefelManifold` and a `NetworkParameters` with manifold and structured leaves (including one `StiefelLieAlgHorMatrix` leaf and one `GrassmannLieAlgHorMatrix` leaf), each with a supplied `∇F!`, and matches a host twin after ten steps at `rtol = √eps(T)` on JLArrays under `allowscalar(false)`, in Float32 and Float64.** `scripts/device_solve.jl` performs the sweep, and `test/integration/device_solve.jl` runs it; `test/devices/metal.jl` runs it on Metal in Float32. What failed before this change: the bare-manifold gradient read `vec(x)` entry by entry (now `vec(parent(x))`); `GradientFunction(F, ∇F!, ::Manifold)` was a `MethodError` even on the host (now a method; `∇F!(g, v)` gets the flat dense storage, column-major); the parameter-set gradient flattened onto a host `Vector` (now onto the backend of the leaves; the host path is still `flatten`); BFGS kept `Q` and its scratch on the host, and `restart!`/the initial `Q` used `Base.one` (now on the backend of `x`, through `unit_matrix`); in BFGS and DFP `dot(γ, Q, γ)`, and `contains_nonfinite` and `==` read entries one at a time. Before this change, 9 of the 12 JLArray rows of an element type failed (only the three first-order rows of the plain vector passed); DFP's 3 rows per element type (one per iterate) were added after this measurement.

  **A horizontal lift (`StiefelLieAlgHorMatrix` or `GrassmannLieAlgHorMatrix`) as a vector-space parameter leaf raises `CanonicalIndexError: setindex! not defined` at the first step, on the host and on a device.** The Euclidean `update_section!` broadcast into the lift, which has no `setindex!`. `update_section!` now has a method for a lift leaf that adds the step block by block, each block through its own `freeparameters` (the `SkewSymMatrix` block of a Stiefel lift has no `setindex!` either). Test: the (c) rows of `test/integration/device_solve.jl` on the host and on JLArrays, and in the same file a check of the update against the sum of the dense matrices, for both lifts.

  **On Metal the `Adam` rows of the Stiefel point and of the parameter set draw another global section than the host twin** (Metal has its own generator), so `test/devices/metal.jl` compares those rows by a property: the values are finite, the run makes ten iterations, the objective decreases, and the final objective is within 5 % of the host twin's (`UNMATCHED_ADAM_RTOL` in `scripts/device_solve.jl`). The 5 % comes from a measurement: over 40 seeds, two host runs that differ only in the section end up to 3.2 % apart on the Stiefel point and 1.8 % on the parameter set, and on Metal the Stiefel run is up to 1.5 % from its host twin over 6 seeds; the objective falls by about 15 % over the ten steps. Every other Metal row is compared at `rtol = √eps(Float32)`. This closes open issues A19 (`ScaledSquaring` and `NativePade` run on Metal at that large lift and match the host) and A21 (the optimizer holds its parameters, its state and its gradient on the device: row (c), the parameter set, passes on Metal for GradientMethod, MomentumMethod, Adam and BFGS under both retractions).

- **`mode = :finitediff` works on a bare `Manifold` and on a plain vector.** `GradientFiniteDifferences(F, x::Manifold)` uses central differences on the dense storage with `F` evaluated at the rebuilt point, then `rgrad`. On a plain vector it was a `MethodError`. On a `NetworkParameters` SimpleSolvers' method is used. On a host Stiefel point the `:finitediff` solve reaches the `:autodiff` answer within `√eps(T)`. This closes GeometricOptimizers #24 and #27.

- **`default_gradient(problem, ::Manifold)` returns `GradientAutodiff(problem.F, x)`, which rebuilds the point before calling `problem.F`.** This closes open issue A20.

- **The storage gradient of a structured leaf:** GO now has methods of NeuralNetworkParameters' `storage_gradient` hook. For a dense cotangent `G`, a `SymmetricMatrix` gets `G_ij + G_ji` off the diagonal and `G_ii` on it, a `SkewSymMatrix` `G_ij - G_ji`, one kernel each, so a dense matrix, an `Adjoint` and a JLArray take one path; a cotangent of the leaf's own type doubles the off-diagonal storage; a structural tangent passes through. The horizontal lifts get the conversion for their blocks. The triangular types, the Stiefel and the Grassmann leaves need none. So `Zygote.gradient(L, ps)` of a parameter set gives the storage gradient at every leaf: against a Float64 central difference on the storage it agrees at `rtol = 1e-6` in Float32 and Float64, for a loss that uses each leaf once, twice, and once plus a dense read. Before, the ratio of the central difference to the cotangent's storage was `[1, 2, 1, 2, 2, 1]` for a 3×3 symmetric leaf and `[2, 2, 2]` for a skew one. For a cotangent of another precision, the result has the element type of the parameter leaf; test: `test/parameter_protocol.jl`, Float32/Float64 both ways, dense, `Adjoint` and own-type cotangents, host and JLArray. The special-matrices manual page says where the conversion happens. This closes open issue A27.

### Changed

- **Every numeric test runs in `Float32` and in `Float64`, and asserts the element type of its result.** A test loops over `REAL_ELTYPES` from `test/helpers/eltypes.jl`, draws its data in `T`, writes each tolerance in `eps(T)` or `√eps(T)` with its reason, and a convergence test asserts the distance to the known optimum in `√eps(T)`. The JLArray sweep of `scripts/device_products.jl` takes the element type as an argument and runs in both precisions; Metal runs it in `Float32`. The symplectic SR decomposition is tested in `Float32` and in `Float64` at 4×2, 6×4 and 10×6: the median of `‖SᵀJS - J‖` over 20000 draws is 8.0 to 8.5, 136 to 141 and 9820 to 10400 `eps(T)` at those sizes in either precision (Julia 1.13.1, 20000 draws at each of three seeds), and in `Float32` 0, 17 to 23 and 111 to 122 draws in 20000 throw or return a non-finite value (A22), none of them in `Float64`. The test asserts the 500-draw median under twice the recorded median (the 500-draw sample median lies at 0.70 to 1.76 times it over 40 seeds), and the rate of draws above the per-draw threshold under a bound per precision: 1 % in `Float64`, and 1 %, 1.5 % and 7 % in `Float32`. `test/helpers/manifold_tolerance.jl` holds the one manifold tolerance, `4096 eps(T)`, that `test/verification/svd_optim.jl`, `test/integration/manifold_linesearch_tests.jl` and `test/retractions/retractions.jl` used to define each for themselves (closes C13). `svd_optim.jl` runs `DFP` with `Backtracking(expand = true)` (closes C5) and the eight-seed sweep of `scripts/retraction_accuracy.jl` (closes C10, and its table names the one row the script does not run, closes C8); with them `test/verification/svd_optim.jl` is in the `slow` group, and so is `test/ambiguities.jl`. Each of the two takes longer than the 60 s cold budget of a `core` file once it runs in both element types. `test/quality/jet.jl` keeps the reports of `NeuralNetworkParameters`' frames for a fold and of KernelAbstractions' frames for a kernel launch, and analyses the manifold arm of `_manifold_αmax`, and counts the dynamic calls in the optimised IR of the two kernel bodies that write a diagonal (`write_ones_kernel!` and `assign_ones_for_stiefel_projection_kernel!`) and asserts none, in both precisions, which sees a dynamic dispatch on the written array that JET does not report (closes K13 and K14). `test/integration/flat_buffer_allocations.jl` asserts that the BFGS and DFP `_update_inverse_hessian!` allocate nothing (closes K11). The Metal `Adam` rows of `scripts/device_solve.jl` seed `Metal.default_rng()` with the row's seed, so the `metal` group gives the same result on every run (closes K21).
- **`Pkg.test()` no longer runs the doctests.** `test/quality/doctests.jl` is now the group `doctests`, which an empty `ARGS` does not run; `Pkg.test(test_args = ["doctests"])` runs it. In CI the Doctests job stays their runner, so the test matrix no longer runs them a second time.
- **CI uploads coverage from the `Julia 1 - ubuntu-latest` job instead of `Julia min`, and a test job saves the Julia cache only when it succeeds.**
- **The package needs Julia 1.12 or later** (`[compat] julia = "1.12"`, was `"1.11"`). GeometricMachineLearning, which builds on this package, moves to the same floor, because on Julia 1.11 the gradient of its `LNNLoss` overflows the stack in type inference on macOS and Windows (JuliaGNI/GeometricMachineLearning.jl#327). Julia 1.11 is not a long-term-support release, and the `min` CI jobs now run 1.12. Nothing under `src/` changes.
- **The test suite follows the shared layout.** The test dependencies are in `test/Project.toml`, and `Project.toml` has no `[extras]` or `[targets]`; the test-only `[compat]` bounds move with them unchanged, and `Documenter` is a new test dependency. `test/runtests.jl` selects the groups `core`, `slow` and `metal` from `ARGS`, and the next entry gives the groups of a run with empty `ARGS`. `test/aqua_tests.jl` moves to `test/quality/aqua.jl`, `test/optimizer_convergence/svd_optim.jl` to `test/verification/svd_optim.jl`, and `test/metal.jl` to `test/devices/metal.jl`. The Metal file runs in the `metal` group. The four shared files `grassmann_test_help.jl`, `optimizers_problems.jl`, `svd_matrix.jl` and `data/gml_reference.jl` move to `test/helpers/`. The new `test/quality/doctests.jl`, in `slow`, runs `doctest(GeometricOptimizers)` with the manual. `test/optimizer_problems.jl` and `test/special_matrices/stiefel_projection.jl` seed the global RNG. Every test file keeps its test totals.
- **A default test run on an Apple-silicon Mac runs the Metal tests.** When `ARGS` is empty, `test/runtests.jl` runs the groups `core`, `slow` and `metal` on an Apple-silicon Mac and `core` and `slow` everywhere else. Where Metal loads and `Metal.functional()` is `false`, as inside a sandbox, `test/devices/metal.jl` runs no test and records one skip (`@test_skip Metal.functional()`), also under `test_args = ["metal"]`; where no device exists and no Metal cache was built, `using Metal` fails at the precompile instead (K15). The `Metal` workflow keeps the guarantee that the sweep ran: a step before the tests fails that job where Metal is not functional.

- **The top-level test files move to subdirectories of `test/`: a test of one source directory to its mirror, a test across directories to `test/integration/`.** The 38 test files at the top level of `test/` that mirror no source module move with `git mv` into the directories that mirror what they test: 28 to `test/integration/` (each testing files of more than one top-level `src/` directory, or the whole package, or — `neural_network_parameters_protocol.jl` — `src/parameter_protocol.jl` together with `src/optimizer_solution.jl` and `src/optimizers/`), 4 to `test/manifold_optimizers/` (`adam_with_euclidean_decay.jl` becomes `adam_with_euclidean_decay_optimizer.jl`, `scalar_moment_adam.jl` becomes `scalar_moment_adam_optimizer.jl`, and `optimizer_state_initialization.jl` and `optimizer_step_formulas.jl` keep their names), and 6 to `test/optimizers/` (`adam_optimizer_with_decay.jl` becomes `decaying_static.jl`; the other five keep their names). The top level now holds only `runtests.jl`, `ambiguities.jl` and `parameter_protocol.jl`. Every `@safetestset` keeps its label and its group; only the path in `test/runtests.jl` changes. Why it matters: the shared test runner's `affected` selection (the `run-tests.jl` script of the development environment, not part of this repository) selects a top-level test file for every change under `src/`. A change of `src/manifold_optimizers/adam_optimizer.jl` selected 42 of the 68 `core` files before this move and 36 after it; since the four files of the entry below moved to `slow`, it selects 32 of the 64 `core` files.

- **`test/integration/optimizer_tests.jl` ("Optimizers"), `test/integration/manifold_linesearch_tests.jl` ("Manifold Line Search"), `test/integration/grassmann_optimizer_tests.jl` ("Grassmann Optimizers") and `test/integration/device_solve.jl` ("device solve!") run in the `slow` group, not in `core`.** Each costs more than the 60 s that the shared test convention allows a `core` file, cold, compilation included. The times are from a `core` run of the base commit with the shared `run-tests.jl` runner on an Apple M4 Max, on Julia 1.12.7 at a load average of 3.74 at the start and on 1.13.1 at 3.58: `device_solve.jl` 100.7 s and 90.7 s, `manifold_linesearch_tests.jl` 70.7 s and 78.8 s, `optimizer_tests.jl` 65.3 s and 61.1 s, and `grassmann_optimizer_tests.jl` 60.6 s and 65.8 s. A profile of each top-level expression of the file in a fresh process on Julia 1.13.1 puts 97–100 % of every expression above 1 s in compilation: of method × line search × element type in `optimizer_tests.jl`, method × line search × retraction in `manifold_linesearch_tests.jl`, size × retraction × method in `grassmann_optimizer_tests.jl`, and iterate × method in the two testsets "solve! runs on the device and matches the host twin, Float32" and "…, Float64" of `device_solve.jl`. So no faster form of a test keeps every assertion and every combination; the sweeps and the assertions are unchanged. Nothing under `src/` changes.

- **`test/manifold_optimizers/scalar_moment_adam_optimizer.jl` asserts `!method.ambient_norm` directly**, not `== false`, so a non-`Bool` field fails the test. Nothing under `src/` changes.

- **`solve!` passes the objective value it evaluates at the new iterate to the state update.** The state update `update!(state, opt, x, f)` now receives the objective value `f` that `solve!` has already evaluated at the iterate, and records it instead of evaluating the objective again. The first-order states (`GradientState`, `MomentumState`, `AdamState`, `ScalarMomentAdamState`), the quasi-Newton states (`BFGSState`, `DFPState`) and `NewtonState` record `f` directly. The three-argument form `update!(state, opt, x)` persists for callers that drive the solve loop themselves, and evaluates the objective under the `:objective` phase as before. **Effect:** for the first-order states (`GradientState`, `MomentumState`, `AdamState`, `ScalarMomentAdamState`) and the quasi-Newton states (`BFGSState`, `DFPState`), one fewer objective evaluation per iteration except the last, reducing objective event pairs by one per such iteration. With `Static(0.01)` and three iterations, the Float64 objective calls go from 10 to 8 (start, NaN-guard trial point and new iterate per step, end = 2n + 2). `NewtonState` saves more: its state update evaluates neither the objective nor the gradient, and `solver_step!` no longer updates it a second time, so in the same setup its objective calls go from 13 to 8. The recorded values are identical, because both come from `problem(opt).F(x)` at the same `x`. The testset "solve! evaluates the objective once per iterate" covers `GradientMethod`, `MomentumMethod`, `Adam`, `BFGS`, `DFP` and `ScalarMomentAdam` on a Stiefel manifold.

- **Documentation: module docstring and the special-matrices manual page state that the package supports real element types only.** The special-matrices manual page also sets out the two forms of a gradient of a structured matrix: the natural cotangent that `ProjectTo` gives (the Frobenius projection `(dA ± dAᵀ)/2`), and the storage gradient `∂L/∂S`, whose off-diagonal entries are twice as large. A complex element type is not rejected, and some operations give a wrong answer for it: the structured matrices, the retractions and the symplectic Gram-Schmidt process assume a real field.
- **The manual's three TikZ figures now come from GeometricFigures.jl.** The figures `adam_optimizer`, `general_optimization_with_boundary`, and `skew_sym_visualization` are no longer built locally from `.tex` sources; instead, the pages `optimizer_methods.md`, `manifold_optimizers.md`, and `special_matrices.md` link to the light and dark SVGs that GeometricFigures publishes. The `docs/src/tikz/` directory, its Makefile, and the TeX toolchain step in CI are removed. `docs/make.jl` loads `figures.css` from GeometricFigures to hide theme-mismatched images.
- **`*`, `+` and `-` on the owned matrix types go through one `Union` design.** Each operator has entry methods on `(Owned, AbstractMatrix)`, `(AbstractMatrix, Owned)` and `(Owned, Owned)` in `src/ambiguities.jl` (for `*` also a vector and two row-vector methods), and the per-type code is on internal kernels. The pairwise tie-breakers and the 20 per-type row-vector methods are gone, and the four `Sfac`–`Sfac` products are now one method: the package owns 19 methods on `*` instead of 169, and 10 on `+` instead of 18. `detect_ambiguities(GeometricOptimizers)` reports no pair between two of the package's own methods (2 before), and 4 in total in the package's own environment, all against `StaticArrays` (230 before, most of them against `FillArrays` and `ArrayLayouts`). Over 5616 operand pairs between an owned matrix type and another operand, no product, sum or difference changed its value or result type, and none had its inferred return type stop being concrete; 24 pairs that raised now answer, among them `Sfac * SkewSymMatrix{Float32}` and `Sfac + SkewSymMatrix`.
- **`Sfac` and `Rfac` report a backend**, that of their storage, so a sum or difference of an `Sfac` or `Rfac` and an owned matrix type is checked and answers.
- **The second `global_rep` method for a section without a lift is deleted.** It duplicated `global_rep(::GlobalSection{T}, ::AbstractVecOrMat{T})` and was the cause of both ambiguities between two of the package's own methods.
- **`_check_same_backend` runs only in the entry methods of `*`, `+`, `-` and `mul!` in `src/ambiguities.jl`, in `add!`, and in the triangular `/ᵉˡᵉ` and scalar `mul!`.** The check runs at 19 call sites instead of 39. The same-structure sums and differences (`SkewSym ± SkewSym`, `Sym ± Sym`, triangular ± triangular, lift ± lift, lift + `SkewSym`) are internal methods behind the entries; values and result types are unchanged.
- **The package owns `mul!` entry methods for every owned type:** `(C, Owned, Matrix)`, `(C, Matrix, Owned)`, `(C, Owned, Owned)`, `(c, Owned, Vector)`. `detect_ambiguities` still reports 0 own-vs-own pairs and 4 in total, all against `StaticArrays`, as after part G1. The vector entry would be ambiguous with `AbstractNeuralNetworks`' `mul!(out, A, ::ZeroVector)`; a method in the `AbstractNeuralNetworks` extension settles the pair with the zero vector's answer, which is the answer those calls gave before.
- **Host values: products with a Grassmann point, with a point's adjoint on the right (`B * Y'`), and `mul!` with a point or `StiefelProjection` now go through BLAS on the unwrapped array instead of LinearAlgebra's generic loop,** so they differ at round-off level. `2f0 * A'` for a real `SkewSymMatrix` or lift returns a lazy `Adjoint` of the scaled matrix instead of a dense `Matrix` (same values).
- **A plain matrix times a horizontal lift materializes `permutedims(C)` first** (a device product does not serve a view of a `Transpose`). Host cost, measured cold with BLAS on one thread by `scripts/lift_right_multiply_cost.jl`, two runs each, 4×N matrix times an N×N lift: N=6: 0.24 → 0.32 μs, 1472 → 1744 B; N=50: 0.58 → 0.63 μs; N=200: 3.3 → 2.8 μs; N=1000: 38 → 14 μs, 100928 → 133776 B.
- **The retraction workspace takes the geodesic's `𝔄`, the `Cayley` differential, the state section of `BFGS` and `DFP`, and `apply_section!` without allocating** (issues #77 and #73). Figures from `scripts/in_place_retraction_cost.jl`: cold processes, BLAS on one thread, the median of five runs, the time the fastest of 30 batches with the collector off; Julia 1.13.1, SimpleSolvers 0.14.1, NeuralNetworkParameters 0.4.2, Apple M-series. Before (`origin/main` at `4051410`) → after, `Float64` Stiefel unless stated.
  - **`𝔄!`** (internal) evaluates `𝔄` in new scratch fields of `RetractionWorkspace`, and a geodesic in a workspace calls it. On a real argument the answer, in a workspace or not, is the old allocating method's to the bit. On a complex argument the norm that sets the number of halvings is summed in another order, so at a norm on a threshold the count can change by one and the answer moves at round-off: in 10 of 200 `ComplexF32` draws at `θ ⋅ 2³`, and in none of 200 `ComplexF64` draws. On a `20 × 20` argument (`N = 20`, `n = 10`): `ScaledSquaring` 121 152 B, 24.2 µs → 0 B, 15.5 µs; `NativePade` 278 704 B, 22.9 µs → 0 B, 15.3 µs; `AugmentedPade` 116 704 B, 53.4 µs → 87 472 B, 51.3 µs, which is what `exp` of its `4n × 4n` matrix allocates. In `Float32`: 55 600 → 0, 127 840 → 0, 58 352 → 44 224 B. The two native algorithms are now the lighter in both precisions, where `ScaledSquaring` allocated more than `AugmentedPade` in `Float64`; the docs page on the exponential algorithms states the order, and its cost tables are a new run of `scripts/retraction_accuracy.jl`, whose accuracy tables did not move. The whole geodesic retraction in a workspace: `ScaledSquaring` 124 944 B, 22.7 µs → 0 B, 17.0 µs; `NativePade` 282 496 B, 26.4 µs → 0 B, 16.8 µs. The allocating `𝔄` of the two native algorithms runs the same code in fresh scratch, and `lift_factors!` on a host Stiefel lift no longer launches a kernel (128 B → 0). **RetractionWorkspace allocates scratch only for the retraction passed to it, with unused fields as 0×0 arrays.** On a Stiefel manifold at `(6, 3)`, a `Cayley()` workspace takes 4 824 B and `Geodesic()` takes 5 272 B (main 3 024 B); at `(200, 200)`, they take 9 924 520 B and 12 484 536 B (main 6 080 576 B).
  - **`retraction_differential!`** (internal) writes the `Cayley` differential into a lift that `linesearch_problem` builds once, and takes its two `2n × 2n` solves as `LAPACK.getrf!` and `getrs!` in the workspace on a host `Matrix` of a LAPACK element type (`Float32`, `Float64`, `ComplexF32`, `ComplexF64`); every other array type keeps `\`. `trial_slope` takes the lift and the workspace as two more arguments. The slope is the old one to the bit. On `St(6, 3)` at `α = 0.5`: 8 544 B, 2.30 µs → 0 B, 1.13 µs (Grassmann 7 552 B → 0; `Float32` 5 712 and 4 848 B → 0). `trial_slope` now allocates the same at `α = 0.5` as at `α = 0`; the gradient functor and `global_rep` still allocate, and #73 stays open for them. Known issue A12 is updated.
  - **`apply_section!`** with no workspace, into a destination that shares no memory with its inputs, is two `mul!`s: at `N = 400`, 2 588 832 B, 2 495 µs → 0 B, 2 436 µs (`Float32` 1 310 880 B → 0). It agrees with the old products to `100eps(T)`. Into its own input, the `Y === Y₂` that `update_section!` passes without a workspace, it forms the products as before, to the bit.
  - **The `BFGS` and `DFP` state update** passes the optimizer's workspace to `update_section!`, as that function's docstring says every call site on the step path does. One update at `N = 400` under `Geodesic()`: 3 955 952 B, 2 605 µs → 0 B, 2 534 µs, and the same bytes at `N = 40`; under `Cayley()` the update still allocates the `2n × 2n` `inv` of the transform, the same bytes at both `N`. The iterates of a Brockett solve with `n = 3` are the old ones to the bit at `N = 20` and `N = 40` in both precisions and at `N = 400` in `Float32`; at `N = 400` in `Float64` they differ at round-off, because the workspace adds its second product with a five-argument `mul!`.
  - **A whole `solve!`**, `BFGS` with `Geodesic()`, Brockett's `tr(XᵀAXD)` on `N = 20`, `n = 3`: 11 983 736 B, 4 434 µs → 7 991 032 B, 4 033 µs; Grassmann 9 525 016 B, 3 380 µs → 6 752 440 B, 3 088 µs; `Float32` Stiefel 6 231 896 B, 3 813 µs → 4 040 584 B, 3 407 µs; `Float32` Grassmann 3 001 032 B, 1 716 µs → 2 091 448 B, 1 621 µs.
- **`geodesic(B, ProjectedSkew())` keeps every step on the lift's backend.** The thin Q is `qr(B̂).Q` applied to a `StiefelProjection`, the `Diagonal` product is a broadcast, and the identity is `unit_matrix` instead of copying Q to the host with `Matrix`. It runs where the backend supplies `qr` and `eigen` of a `Hermitian` matrix (LAPACK on the host; CUDA.jl's cuSOLVER, untested); on Metal and JLArrays it raises inside `qr`. On the host the result moves at round-off level only.
- **The special-matrices manual page has a section on arithmetic and broadcasting on a device:** the structured matrices define no broadcast style, and manifold points none on purpose.
- **The `n == 1` branch in `SkewSymMatrix` zeros and in `map_to_Skew` is removed.** `KernelAbstractions.zeros` at length 0 works on CPU and Metal, so the special case is not needed.
- **`advance_state!(state, cache, method)` is split out of the first-order state updates:** it copies `section(cache)` into the state and advances the momentum or moments. `solve!`'s `update!(state, opt, x, f)` now copies the section instead of retracting a second time; the iterates of GradientMethod, MomentumMethod and Adam on the SVD problem of test/optimizer_convergence/svd_optim.jl are bit-identical before and after, 1000 steps, Geodesic and Cayley (`scripts/svd_first_order_iterates.jl` prints a hash of the bits). The observer still reports the `:retraction_application` phase for that state update.
- **The `core` tests check the package's imports with ExplicitImports** (`test/quality/explicit_imports.jl`): no stale explicit import, and every explicit import and qualified access through its owner. The unused `Diagonal` import from LinearAlgebra is removed. The discarded `f_converged_strong` in the optimizer status carries a `fatou-ignore unused-binding` suppression, with a comment that says no stop rule reads it and that `KNOWN_ISSUES.md` records the open question, and the ten lint findings in the tests are cleared without a change in behaviour.
- **The `core` tests run JET's `report_opt` in `test/quality/jet.jl`, directly after Aqua.** The file checks each function of `src/` that `test/integration/flat_buffer_allocations.jl` measures with `@allocated` — `_dot`, `l2norm`, `solution_scale`, `_manifold_αmax`, `_flat_secant`, `_flat_mul!`, `retraction_matrix!`, `lift_factors!`, `update_section!`, `𝔄`, and the body of `solve!`'s loop that the file measures — and each function that launches one of the ten KernelAbstractions kernels, at the element types at which the tests reach them. It also checks the body of each kernel, through the `cpu_<kernel>` function that `@kernel` generates, because the analysis of a launcher does not report a defect in a kernel body. JET reports nothing on any of them on Julia 1.13. On a Julia version where JET does not work, the file records one skipped test. JET is a new test dependency, with no `[compat]` bound. The `[compat]` entries of `test/Project.toml` for `AbstractNeuralNetworks`, `GeometricBase`, `KernelAbstractions`, `LinearAlgebra`, `NeuralNetworkParameters`, `Random` and `SimpleSolvers` are removed: each repeated the bound of the root `Project.toml`, which applies to the test environment.

- **One BFGS/DFP initialisation, which every `solve!` repeats.** The sentinels `INITIAL_BFGS_X = 0.12345`, `INITIAL_BFGS_G = 0.54321`, `INITIAL_BFGS_F = 0.23456` are deleted. One NaN routine fills `s`, `ḡ`, `f`, `f̄` with `T(NaN)` and sets `Q = I`; the constructor and `initialize_state!` both call it, so each `solve!` starts with those five reset, and `solve!` then records `f(x₀)` in `f` (see *Fixed*). Measured (one process, one BLAS thread, `svd_optim.jl` problem, all 14 BFGS/DFP × line-search × retraction combinations, plus the quartic and `1 + ‖x‖²` from 0): the trace objectives, the final iterates and the iteration counts are identical (`==`) before and after. Of the final statuses only that of `1 + ‖x‖²` from `x = 0` (already the minimiser) moves: `f_increased = true, x_converged = false` becomes `f_increased = false, x_converged = true`, because iteration 1 does not compare against the sentinel. The iteration-1 status moves for the same reason on other problems too, such as the quartic's `f_increased`.

- **`BFGSCache` and `DFPCache` are unified as `QuasiNewtonCache`.** The inverse-Hessian update is in `_update_inverse_hessian!(::BFGS, …)` and `_update_inverse_hessian!(::DFP, …)`; `update!(cache, state, gradient, method, x)` dispatches on the method, and `BFGS`/`DFP` build the `NoHessian` placeholder. Same iterates (the measurement above).

- **The accessors are defaults on the supertypes.** `solution`, `previous_solution`, `previous_gradient`, `value`, `previous_value` and `section` on `OptimizerState` (and `gradient` on the states that hold a current gradient, which `BFGSState` does not), and `solution`, `gradient`, `gradient_array`, `section`, `latest_gradient`, `refresh_latest_gradient!`, `latest_gradient_is_current`, `invalidate_latest_gradient!` and `gradient_difference!` on `OptimizerCache`; about 60 per-type one-line methods and forwarders are deleted. `BFGSState` gains the fields `x` and `f`, so it answers `value`, `solution` and `previous_solution` too.

- **The elementwise optimizer primitives are one method each on `GradientStorage`.** `_difference!`, `_rmul!` and `_add!` walk to the leaves, refuse a structured destination leaf paired with a leaf of another kind or size (`ArgumentError`), and apply one elementwise operation to the free parameters through `NeuralNetworkParameters.mapstorage!`. The storage `_copyto!` calls each leaf's own `copyto!` through `mapparameters!`, so it keeps that method's species and size refusals. About 30 methods before (array, `VectorStorageMatrix`, horizontal lift and `NetworkParameters` methods per primitive, and the lift `_add!` in `abstract_lie_algebra_horizontal.jl`). `_add!` has the array method only: its scalar method, `_rac!`, `_div!` and `_square!` are removed, and nothing in the package calls them. Deleted as dead or error-only: `scalar_add`, `⊙²`, `racᵉˡᵉ` and `/ᵉˡᵉ` (20 methods on the structured matrices and lifts, and the `/ᵉˡᵉ` testset in `test/integration/mixed_backend_refusal.jl`); the three `compute_new_iterate!` methods of this package (SimpleSolvers' own `compute_new_iterate!` is still what a Euclidean trial step calls); `compute_direction!` with the files `iterative_hessians_direction.jl` and `newton_optimizer_direction.jl` (closes open issue C2); the second `_copyto!(direction(cache), state.s)` in the quasi-Newton `update!`; the forwarders `_mul!` and `_no_state_error`, and `_flat_δ!`, `_flat_γ!` and `_flat_side!`, which one `_flat_secant(cache)` replaces; the `NoHessian` functor, `hessian` and `inverse_hessian` on `QuasiNewtonCache`, and the fallback `OptimizerState(::OptimizerMethod, args...)`, which only raised errors and now give a `MethodError`; `𝔄exp`, which only the tests called, moves into `test/retractions/exponential_accuracy.jl` (closes open issue C14). The two Newton scope checks are one `Union{Manifold, NetworkParameters}` method each on `OptimizerCache` and `OptimizerState`, and keep their `ArgumentError`. The iterates of every method are bit-identical before and after; `scripts/svd_optim_iterates.jl` prints them as hashes.

- **No default gradient on a device:** `Optimizer(x, F)` without `∇F!` (either `mode`), `Optimizer(x, problem)` and the keyword default of the lower-level constructor (both through `default_gradient`) throw an `ArgumentError` that names `∇F!` when the parameters are on a device: ForwardDiff and the finite differences compute on the host. Test: `test/integration/default_gradient.jl`.

- **An unknown `mode` is an `ArgumentError` that names `:autodiff` and `:finitediff`.** Before, any symbol other than `:autodiff` selected finite differences.

- **`contains_nonfinite` and `==` between two manifold points, two structured matrices of one family (`SymmetricMatrix`, `SkewSymMatrix`, the triangulars), or two horizontal lifts of one type compare through the storage or block by block.** The values are those of the entry-wise comparison, which reads one entry at a time and which a device refuses. `==` between two lifts of one type compares their blocks, and the blocks' sizes decide the size. On the host both comparisons infer and allocate nothing (`test/integration/storage_equality.jl`, measured cold: 0 bytes in Float32 and Float64). The test also checks `contains_nonfinite` finding a NaN or ±Inf storage entry in a leaf and in a `NetworkParameters` on the host and on a JLArray.

- **Compat: `ChainRulesCore = "1.25.1"`, `GeometricBase = "0.15"`, `NeuralNetworkParameters = "0.5"`, `SimpleSolvers = "0.14.2"` (0.14.1 is the first release whose `outer!` is a broadcast; 0.14.0's is a scalar loop, and a resolve with 0.14.0 is now refused; 0.14.2 is the first release that admits `NeuralNetworkParameters` 0.5), `AbstractNeuralNetworks = "0.9.1"` (weak; 0.9.1 is the first release that admits `NeuralNetworkParameters` 0.5). `julia = "1.12"` is the floor set above. Zygote (`"0.7"`) is a new test dependency; the `ChainRulesCore` floor is raised to 1.25.1 to support it.**
- **`Adam`, `AdamWithEuclideanDecay` and `AdamOptimizerWithDecay` update their moments in place, so a step no longer copies the parameter set.** The moment update in `update!(::AdamCache, …)` (`src/manifold_optimizers/adam_optimizer.jl`) is one in-place broadcast per leaf that writes both moments and the direction `-m₁/(√m₂ + δ)`; before, it made four `_mul` copies and one `_square` copy of the parameter set per step. One `optimization_step!` of a `TrainingOptimizer` on model A (eight `Dense(64, 64)` layers and one `Dense(64, 1)`, 33 345 parameters) allocates 0 B now in Float32 and Float64, where it allocated 673 360 B and 1 340 240 B on main at 4411f3c. Time per step is measured on model A with `Adam`, in a cold Julia 1.13.1 process per run, with `--check-bounds=auto`, one BLAS thread, 50 warm-up steps and the median of 2000 one-step samples; two runs per tree (three for the new code), at a load average of 5 to 8. Float32: 90.4 and 91.0 μs before, 53.9 to 55.9 μs now. Float64: 143.8 and 144.6 μs before, 78.6 to 81.8 μs now. The before figures are on NeuralNetworkParameters 0.4.2 and the new ones on 0.5, so the comparison includes that dependency change. `AdamWithEuclideanDecay` and `AdamOptimizerWithDecay` move by about the same ratio. The iterates, moments and directions of 20 seeded steps of the three methods are bit-identical to main at 4411f3c, in Float32 and Float64, on model A, on a parameter set with dense, `SymmetricMatrix` and `SkewSymMatrix` leaves, on a set with a `StiefelManifold` leaf, and on a set with `SymmetricMatrix`, `SkewSymMatrix`, `StiefelManifold` and `GrassmannManifold` leaves. `test/integration/adam_step_allocations.jl` checks the recursion itself: the testset "20 Adam steps are the Adam recursion, leaf by leaf" within a few ULPs on dense, `SymmetricMatrix` and `SkewSymMatrix` leaves, and the testset "20 Adam steps are the Adam recursion on Stiefel and Grassmann leaves" compares the moments and the direction on Stiefel and Grassmann lifts after every step (closes K38). A parameter set with a `StiefelManifold` leaf still allocates what a `GradientMethod` step allocates on it (14 016 B in Float32, 25 920 B in Float64); that is open as K35 in `KNOWN_ISSUES.md`.
- **`ScalarMomentAdam` updates its first moment in place, one broadcast per block of the horizontal lift.** One training step on a `64 × 8` `StiefelManifold` leaf allocates 14 016 B in Float32 and 25 920 B in Float64 now, where it allocated 18 688 B and 33 984 B before. Those are the figures of a `GradientMethod` step on the same leaf, which `test/manifold_optimizers/scalar_moment_adam_optimizer.jl` asserts; the remaining allocation is K35.
- **`storage_gradient` of a `SymmetricMatrix`, `SkewSymMatrix`, `StiefelLieAlgHorMatrix` or `GrassmannLieAlgHorMatrix` throws a `DimensionMismatch` for a cotangent of another shape,** where it raised an `AssertionError`. The change covers the seven methods in `src/parameter_protocol.jl`.

- **The comments and docstrings in `src/` and `ext/` carry no release versions, issue or PR numbers, measured timings or byte counts, or history.** The measurement tables that describe current behaviour move to the manual: the line-search evaluation table to "Linesearches on Manifolds" and the device orthonormalization timings to "Global Tangent Spaces". The "changed in 0.2.0" admonitions are out of the docstrings, and the Julia 1.12 compile-time table is out too; it stays in `KNOWN_ISSUES.md` entry D1. The new `test/quality/docstring_attachment.jl` fails when a comment or a blank line separates a docstring from its definition; the same change adds a README example and an explicit `repolink` in `docs/make.jl`. This closes `KNOWN_ISSUES.md` entries K2, K3 and K4.
- **The test file `test/special_matrices/stiefel_projetion.jl` is renamed to `test/special_matrices/stiefel_projection.jl`.**

### Breaking Changes

- **`vec` is `Base`'s for `SkewSymMatrix`, `SymmetricMatrix`, both triangulars and both horizontal lifts.** It returns the entries of the matrix, not the packed storage; for a lift it returned a `LazyArrays.Vcat` of the storage blocks. Code that read the storage through `vec` uses `freeparameters` (which this package extends from `NeuralNetworkParameters`) or `parent`.
- **LazyArrays is no longer a dependency**, and FillArrays and ArrayLayouts leave the environment with it. Its one use was `vec` of a lift.
- **An operand that `KernelAbstractions.get_backend` cannot place raises in a checked `+`, `-`, `*`, or `mul!`**, with `KernelAbstractions`' own `ArgumentError`, instead of being let through unchecked. Of the 5616 operand pairs compared under **Changed**, 445 that answered now raise; every one has a `Bidiagonal`, a FillArrays or a LazyArrays operand, and 42 of them are ambiguities that arise only when FillArrays or LazyArrays is loaded. The same holds, outside those pairs, for `SymTridiagonal`, a range and a StaticArrays matrix; `+` with a StaticArrays matrix raises a `MethodError`, from an ambiguity with StaticArrays' `+(::AbstractArray, ::StaticArray)`, as `-` already did. Convert such an operand with `Matrix` first.
- **One allocator convention for every owned array and manifold type:** `zeros([backend,] X{T}, dims::Integer...)` and `rand([rng,] [backend,] X{T}, dims::Integer...)` (manifold types have `rand` only). A bare `X` means `default_eltype(backend)` (Float64 on CPU, Float32 on a GPU backend); backend defaults to `CPU()`, rng to `Random.default_rng()`. The chain lives in `src/allocators.jl`. The old argument order `rand(backend, rng, X, ...)` is removed and raises `MethodError`. A type that names its storage as well, such as `StrictlyLowerTriangular{Float64, Vector{Float64}}`, is a `MethodError` in every allocator; the triangular allocators accepted it before, and with a named backend returned that backend's storage in place of the one named. `rand(rng, backend, StiefelLieAlgHorMatrix{T}, N, n)` now draws the A block before the B block on every backend, so a seeded device draw of that type gives different numbers than before; for every owned `X`, `rand(Xoshiro(1), CPU(), X{T}, dims...) == rand(Xoshiro(1), X{T}, dims...)`.
- **`LowerTriangular` and `UpperTriangular` are renamed `StrictlyLowerTriangular` and `StrictlyUpperTriangular`** (they store n(n-1)/2 entries). After this change, `using GeometricOptimizers, LinearAlgebra` leaves LinearAlgebra's `LowerTriangular` usable. The NeuralNetworkParameters load registry keys change with the names ("StrictlyLowerTriangular"), so a file saved with the old type name no longer loads.
- **`NewtonOptimizerState` is renamed `NewtonState`.**
- **`gradient`, `value` and `check` are `public`, no longer exported** (Zygote exports `gradient`). Callers write `GeometricOptimizers.check` or `using GeometricOptimizers: check`.
- **`StiefelProjection` takes one argument order:** `StiefelProjection(backend, T, N, n)` and `StiefelProjection(T, N, n)`; `StiefelProjection(N, n, T)` is removed. `StiefelProjection(N, n)` (Float64, host) remains.
- **`_check_supported_eltype` is deleted.** The error type changes: an allocation of a Float64 array on Metal raised the package's `ArgumentError`; it now raises Metal's own `ErrorException("Metal does not support Float64 values, try using Float32 instead")` at allocation time. A caller that caught `ArgumentError` must catch that instead.
- **The methods and schedules carry no element type:** `Adam(; β₁, β₂, δ)`, `MomentumMethod(; α)` (keyword only; `MomentumMethod(0.5)` is a `MethodError`), `ScalarMomentAdam(; β₁, β₂, δ, ambient_norm)`, `AdamWithEuclideanDecay(; β₁, β₂, δ, λ)`, `DecayingStatic(; η₁, η₂, n)`, `AdamOptimizerWithDecay(n_epochs; η₁, η₂, kwargs...)`. `Adam(Float32)`, `DecayingStatic(Float32)`, `AdamOptimizerWithDecay(100, Float32)` etc. are `MethodError`s. `Optimizer` and `TrainingOptimizer` convert the method once with `change_precision(T, method)` to the element type of the parameters, and a `Static` or `DecayingStatic` line search too (γ computed in T). So `Optimizer(Float32[1, 2, 3], F; algorithm = Adam())` solves in Float32 (before, it threw "there is no OptimizerCache for the method Adam{Float64} and parameters of element type Float32"; `AdamWithEuclideanDecay()` threw the same). Migration: drop the type argument; `MomentumMethod(α)` becomes `MomentumMethod(; α)`. This is the GeometricOptimizers half of GeometricMachineLearning#142.
- **Deleted: the fallback `OptimizerCache(::OptimizerMethod, x)` that raised the element-type error, the ScalarMomentAdam element-type message and its three throw sites (`OptimizerState(ScalarMomentAdam(), Float32 Stiefel)` now returns a Float32 state), the `MomentumMethod` special case in `_optimizer`.** `OptimizerCache` for Adam, MomentumMethod, AdamWithEuclideanDecay and ScalarMomentAdam no longer requires the method's element type to match.
- **`update!(cache::GradientCache, state, g, ::GradientMethod, x)` replaces the `::Hessian` form,** so every first-order method is `update!(cache, state, g, method, x)`; `solver_step!` has no branch on the method any more (the Hessian-free methods are selected by dispatch; the ensure_descent! exemption of the moment methods is a method of `ensure_descent!`). The array-form `update!(state::GradientState/MomentumState/AdamState/ScalarMomentAdamState, gradient_array, direction, …, f, retraction)` methods are removed; `update!(state, opt, x)` remains.

- **`HessianBFGS`, `HessianDFP` and `IterativeHessian` are deleted; `BFGSCache`/`DFPCache` are replaced by the internal `QuasiNewtonCache(method, x)`.** Migration: construct the optimizer with `algorithm = BFGS()` or `DFP()`; nothing needs a Hessian object for them.

- **`zero(Y)` on a Stiefel or Grassmann point returns a plain zero matrix on the point's backend, not a horizontal lift.** The zero lift is `GeometricOptimizers.zero_tangent(Y)`, which is internal.

- **`BFGSState` has two more fields (`x`, `f`).**

- **A state used for a second `solve!` starts again:** its iteration count is `0` and its iterate, section and objective are those of the new start (see *Fixed*). Code that counted on a reused state to go on counting its iterations keeps its own count.

- **`initialize_state!(state, opt, x, f)` is the form `solve!` calls.** `initialize_state!(state)` remains. `initialize!(state::NewtonState, x, g, f)` is deleted; `initialize_state!(state, opt, x, f)` starts a `NewtonState` at `x`.

- **`isaOptimizerState` is deleted and no longer exported.** It returned `false` for every state in the package (no state has `hessian`, `problem` or `linesearch` methods), so it checked an interface that does not exist.

- **`AdamW` is deleted and no longer exported.** It only raised an error that pointed to `AdamWithEuclideanDecay`; the name is now undefined (`UndefVarError`). The `AdamW` paragraph of the "Weight Decay on Manifolds" manual page is removed; the docstring of `AdamWithEuclideanDecay` points to issue #28 for a Riemannian decay.

- **`ScalarMomentAdam` on an unsupported solution raises a `MethodError`, not an `ArgumentError`.** The method takes a single `StiefelManifold` by its signatures, so an `AbstractVector`, a parameter set or a `GrassmannManifold` is a `MethodError` in `Optimizer`, `OptimizerState` and `OptimizerCache`, and `ScalarMomentAdamState(Y, g)` takes only a `StiefelLieAlgHorMatrix` gradient. A caller that caught the `ArgumentError` catches the `MethodError` instead.

- **`rgrad` at a point on a device refuses an ambient gradient on another backend.** At a point on a `KernelAbstractions.GPU` backend, `rgrad` raises the "mixed backends" `ArgumentError` for a gradient on another backend, where it used to copy the gradient over; `GeometricOptimizers._match_backend`, which did the copy, and `test/gradient_backend.jl` are deleted. A host point never queries the gradient's backend, so a host gradient that `KernelAbstractions` cannot place keeps working; a device gradient at a host point is not refused (on JLArrays the projection comes back on the device). A `NetworkParameters` with leaves on two backends is refused when the `Optimizer` is built. Test: `test/rgrad_backend.jl`.
- **A parameter set has no default gradient: `Optimizer(ps, F)` without `∇F!` or `mode` throws.** A `NeuralNetworkParameters.NetworkParameters` used to fall back to a forward-mode ForwardDiff gradient. That costs one pass per chunk of twelve parameters: for one gradient of model A, about 2 779 passes, 0.6 s and 4.8 GB. Now `Optimizer(ps, F)` with neither `∇F!` nor `mode` throws an `ArgumentError` that names `∇F!`, `:autodiff` and `:finitediff`; so do `default_gradient(problem, ps)`, `Optimizer(ps, problem)` without `gradient`, and the default of the lower-level constructor. The `mode` keyword of `Optimizer(x, F)` now defaults to `nothing`, which is `:autodiff` for a vector and a `Manifold`, and `mode = :autodiff` builds the forward-mode gradient as before, `mode = :finitediff` the central-difference one. Migration: pass `∇F!` (or `gradient` to `Optimizer(x, problem)`), or add `mode = :autodiff` for a small set.
- **`[compat] NeuralNetworkParameters = "0.5"` (was `"0.4.2"`).** Under NeuralNetworkParameters 0.5 a `NetworkParameters` has one element type: a set of Float32 and Float64 leaves is an `ArgumentError` where it is built. And `storage_gradient` of a structural tangent returns a leaf of the parameter's type around that storage, not the tangent itself.

### Added

- **`cayley(A::AbstractVecOrMat) = A` is documented as the identity by design:** the Euclidean retraction is the addition in `update_section!`. This answers GML #196.
- **The test suite runs the device sweep on Metal.** `test/metal.jl` (now `test/devices/metal.jl`, in the `metal` group only; see the test-layout entry above) runs `scripts/device_products.jl` with `MtlArray` in place of the `JLArrays` stand-in and asserts that every row passes, the two `cayley` rows included, because Metal supplies the `lu` that `JLArrays` lacks. `Pkg.test(test_args = ["metal"])` runs this file; where Metal loads and is not functional, as inside a sandbox, the file records one skip, and where no device exists and no Metal cache was built, `using Metal` fails at the precompile instead (K15). Metal (1.10 or later) is a test dependency on every platform; it installs and precompiles on Linux and Windows, and nothing there loads it. On an Apple M4 Max with Metal 1.11.1 all 817 rows pass, and the testset takes about five minutes.
- **A `Metal` workflow runs the Metal tests on GitHub's `macos-15` runner**, for the `min` and `1` Julia versions. The runner's GPU is Apple's paravirtual device, which Metal.jl supports from 1.10 and on macOS 15 or later. The job is not a required check, and it is the only CI job that fails where Metal is not functional. The `macOS-latest` jobs of CI.yml, which are required checks, also run the `metal` group, so a failing row of the sweep there blocks a merge.
- **`TrainingOptimizer(x; algorithm = Adam(), linesearch = default_step_size(algorithm), retraction = Cayley())` and `optimization_step!(x, opt, dp)` (both exported):** the training step, one step per minibatch with a caller-computed Euclidean gradient `dp` (a `NetworkParameters` of the shape of `x` for a parameter set) and a fixed or scheduled step size. `algorithm` is a first-order method (`GradientMethod`, `MomentumMethod`, `Adam`, `AdamWithEuclideanDecay`, `ScalarMomentAdam`, which steps a single `StiefelManifold` only), converted once to the element type of `x`. `linesearch` is a number (`Static(η)`), a `Static` or a `DecayingStatic`; anything else is an `ArgumentError`, because a training step has no objective to search along. The cache, state and retraction workspace cover the whole parameter set. A manual page "The Training Step" explains why this is not `solve!`.
- **`Optimizer`'s `linesearch` keyword also takes a number, which is `Static(T(η))`,** as in `TrainingOptimizer`. In both, the number has to be finite and positive; `NaN`, `Inf`, `0`, a negative number and a `Bool` raise an `ArgumentError`. The positional `Optimizer(algorithm, problem, hessian, cache, linesearch)` converts the method and the step size as the other constructors do.
- **`optimization_step!` refuses a gradient of another element type than `x` with an `ArgumentError`** that names the gradient type, the parameter type and the optimizer state type, and a gradient of another shape with a `DimensionMismatch`, before the iteration count moves. The check is dispatch: the allocation per step and the inferred return type are unchanged in both precisions (`scripts/training_step_cost.jl`).
- **`PrecomputedGradient(x, dp)` (public):** a `Gradient` holding a computed gradient; calling it on `x` returns `rgrad(x, dp)`.
- **`default_step_size(method)` (public):** `1e-2` for `GradientMethod` and `MomentumMethod`, `1e-3` for the Adam family. `step_size(::Static, t)` returns its `α`, next to `step_size(::DecayingStatic, t)`; `step_size` is public.
- **It reproduces GeometricMachineLearning 0.8's `optimization_step!`:** `test/training_optimizer.jl` compares 3 steps against iterates stored in `test/data/gml_reference.jl`, which `scripts/gml_reference/generate.jl` computes with GML 0.8.0 and GO 0.8.0 in their own environment (GML 0.8 cannot be a test dependency). Six models (StiefelLayer + Dense + GrassmannLayer, MultiHeadAttention(Stiefel = true) + Dense, LASympNet(4), GSympNet(4), VolumePreservingAttention(skew_sym = true), VolumePreservingLower/UpperLayer), GradientMethod / MomentumMethod / Adam, Float32 and Float64. The test copies the reference's random completions of the global sections into the state, because GML 0.8 draws them in a different order (a random x̄ per layer between sections) and because the second orthonormalisation of `global_section` (PR #118, after 0.8.0) moves a completion by round-off. With the completions copied, all 36 entries are bit-identical on the host they were measured on. The test asserts `==` for Adam and for the models without a manifold leaf, and a bound of 4 eps(T) relative for GradientMethod and MomentumMethod on the manifold models.
- **Cost per step, `scripts/training_step_cost.jl` against `scripts/gml_reference/step_cost.jl` (GML 0.8.0),** parameter set of StiefelLayer(64, 8) + 2 × Dense(64, 64), BLAS on one thread, minimum over 5 calls (allocation) and 200 calls (time) after two warm-up steps, three cold runs each, Apple M-series host. Allocation per step (identical in all three runs): GradientMethod 25.4 KiB vs 151.8 KiB (Float64), 13.8 vs 78.7 KiB (Float32); MomentumMethod 25.4 vs 151.9 KiB, 13.8 vs 78.8 KiB; Adam 371.5 vs 498.4 KiB, 189.1 vs 254.6 KiB. Time per step, range of three runs: GradientMethod Float64 32.2–35.9 μs vs 42.4–47.5 μs, Float32 20.8–21.0 vs 27.6–29.2; MomentumMethod Float64 36.0–40.0 vs 40.7–44.7, Float32 21.0–23.4 vs 26.7–29.2; Adam Float64 60.0–65.1 vs 61.3–65.8, Float32 37.8–43.5 vs 38.6–43.1 (Adam: no difference beyond the run-to-run spread).

- **`scripts/device_solve.jl` (`device_solve(todevice, T)`):** the `solve!` sweep of the entry under *Fixed*, one row per method and iterate, for any array type it is handed; `test/device_solve.jl` runs it on JLArrays.

- **`scripts/metal_check.jl`:** runs the construction (`rand(backend, …)` of a Stiefel and a Grassmann point), `rgrad` (with the refusal of a host gradient), `metric`, `geodesic` with `ScaledSquaring` and with `NativePade` on `60 * rand(StiefelLieAlgHorMatrix{Float32}, 20, 3)`, every row of `scripts/device_products.jl`, and `scripts/device_solve.jl` under `Cayley()` and under `Geodesic()`, each against a host twin, on Metal under `allowscalar(false)`, and prints PASS or FAIL per row. Run by hand through a Kaimon session started after the last change to `src/`, on an Apple M4 Max with Julia 1.13.1 and Metal 1.11.1, in Float32: all 857 rows pass, the six DFP rows (three iterates under `Cayley()` and under `Geodesic()`) among them.

- **`scripts/orthonormalization_device_cost.jl`:** measures the CholeskyQR2 device cost with a cold Kaimon session, one warm-up, the median of five runs, `Metal.synchronize()` in the timed region, the host on one BLAS thread, Float32, the N × (N − 3) shape of `global_section`, same machine and versions. N = 20: 7.3 ms on Metal, 46 μs for a host `qr!`, 0.60 ms for the round trip (download, host `qr!`, upload); N = 400: 29 ms, 12 ms, 19 ms. The device time at these sizes is mostly launch and synchronisation latency; CholeskyQR2 on the device keeps the point there, and the round trip is faster. The `_cholesky_qr2` docstring carries these figures.

- **`test/devices/metal.jl` now also runs `scripts/device_solve.jl` on `MtlArray` in Float32, under `Cayley()` and `Geodesic()` (30 rows), after the products sweep.** The `metal` group runs in the `Metal` workflow and, on Apple silicon, in a default test run.
- **`scripts/parameter_set_step_cost.jl` measures the allocations and the time of one training step per method,** on model A and on model A with a `StiefelManifold` and a `SymmetricMatrix` leaf. Given `profile` as its argument, it names the allocating frames with `Profile.Allocs`.


## [0.8.0]

**This release makes the host/device seam and the `LinearAlgebra` contract explicit.** An
operation that mixes two backends is refused by name rather than answering on whichever backend
argument order happens to pick, and the structured matrices keep the return-value contract that
`mul!`, `copyto!` and a matrix-vector product carry everywhere else. Each item below points at its
own entry further down, where the evidence is.

### Breaking Changes

- **A computation across two backends is refused by name.** Most were not refused at all before:
  seven of twelve mixed operations returned an answer, and which backend it landed on depended on
  the argument order. Move one operand first, with `copyto!` or `changebackend`. See *A
  computation across two backends is refused by name* under **Fixed**.
- **`broadcast(f, Y)` on a `Manifold` returns a plain array.** The method that rewrapped the
  result is deleted, because the wrapper claimed an invariant the result does not hold. A caller
  who knows the result is on the manifold writes
  `manifold_constructor(Y)(broadcast(f, Y.A))`, which also keeps a device-backed point on the
  device. Dot syntax never reached the deleted method and is unaffected.
- **An allocator that names a backend refuses an element type that backend cannot hold**, rather
  than failing later inside a kernel. Name a supported element type.
- **`Optimizer` carries ten type parameters, against eight in 0.7.0** — one for the observer and
  one, `WT`, for the retraction workspace, in the order
  `Optimizer{T, ALG, OBJ, GT, HT, OCT, LST, RT, WT, OT}`. Code that spells the type out has to add
  both, and `WT` is not last. The constructors and every accessor are unaffected.
- **`mul!` returns its destination, `copyto!` returns its destination, and `A * b` returns a
  vector**, for `SkewSymMatrix`, `SymmetricMatrix` and both triangulars. The first two returned
  `nothing` and the third returned an ``n\times1`` matrix.
- **`assign!` and `copyto!` reject a mismatched pair** instead of writing part of the destination.
- **`SkewSymMatrix` and `SymmetricMatrix` project an integer matrix into `float(T)`**, not into
  `Float32`. An `Int64` matrix now yields `Float64`.
- **A point and its global section are orthonormalized with CholeskyQR2, not `LinearAlgebra.qr!`.**
  This is what makes a draw on a device work at all, and the factor it returns differs from the
  Householder one in the last digits. A result that depends on the exact section moves with it.
- **`StiefelProjection`'s `N` and `n` are `Int`, not `Integer`.** They were the package's only
  size parameters that were not.
- **A triangular product whose operands differ in storage or element type returns a triangular**
  where it returned a dense `Matrix`, because the method it could not reach before is the one that
  keeps the packed form.
- **`Newton` rejects a `Manifold` solution and a parameter set**, with a message that names the
  method, rather than failing further in.
- **`solve!` does not evaluate the objective a second time** at an iterate it has just evaluated.
  An objective with side effects, or a call counter, sees one call where it saw two.

### Added

- Added the **symplectic Stiefel manifold** `SymplecticStiefelManifold`, the set of ``2N\times2n``
  matrices with ``U^T\mathbb{J}_{2N}U = \mathbb{J}_{2n}``, with `rand`, `rgrad`, `metric`, `check`
  and `global_section`. It joins the Stiefel and Grassmann manifolds as a third case of the
  existing geometry: `Manifold` needs no new abstraction and the five names are the existing
  generics.

  **It is not yet usable with the optimizers, and that is worth stating rather than discovering.**
  `StiefelManifold` also implements `Ω` and `zero`, and this type implements neither: `Ω(U, Δ)` is a
  `MethodError`, and `zero(U)` falls through to `zero(::AbstractMatrix)` and returns a plain
  `Matrix` where `zero(::StiefelManifold)` returns a `StiefelLieAlgHorMatrix`. Both need the
  symplectic horizontal Lie algebra, which does not exist in this package. `check` differs the
  other way: `StiefelManifold` inherits it from `check(::Manifold)` and this type needs its own,
  because the constraint is a different bilinear form. So the manifold lands as a geometric object
  with a metric, a gradient and a global section — not as an optimization target. See *Open Issues*.
- Added the **symplectic SR decomposition** behind it: `sr` and `sr!`, with the unexported operator
  types `Sfac`, `Rfac` and `SR`, plus the exported
  `symplectic_gram_schmidt`/`symplectic_gram_schmidt!` and the unexported two-vector
  `symplectic_form`. `A = SR` with `S` symplectic and `R` symplectic-upper-triangular; the
  algorithm is the SROSH algorithm of [salam2008optimal](@cite). `qr` cannot serve here, because
  its `Q` preserves the Euclidean form rather than ``\mathbb{J}``.

  A product of two of these operators materializes both factors. Without it `S * inv(S)` — the
  most natural thing to write with two of them — is an ambiguous `MethodError`, because `Sfac` is
  itself an `AbstractMatrix` and neither the left nor the right method is more specific in both
  arguments. All four combinations are written out, since one method on `(::Sfac, ::Sfac)` is
  narrower in one argument and wider in the other and so does not resolve it either. Materializing
  is the one resolution that needs no special case, and nothing in this package multiplies two of
  them. `S * inv(S)` is accordingly the identity only up to the roundoff of the two kernels:
  ``\|S S^{-1} - I\|`` is 5.8e-16 at ``2N = 4``, 4.4e-14 at ``2N = 10`` and 1.7e-8 at ``2N = 20``.

  `S` is never formed. All four products go through reflector kernels — `S*x`, `S*B`, `B*S` and
  `B*S⁻¹` — so right-multiplication by the inverse costs what the forward product costs rather
  than falling through to the generic `AbstractMatrix` path, which reaches `Sfac`'s `getindex` and
  rebuilds the whole matrix once per entry. Measured with a 3×2N `B`, minimum of 50 calls in a
  warmed process: `B*S⁻¹` allocates 22 288 bytes at 10×10 and 164 320 at 40×40, matching `B*S`
  byte for byte, against 57 184 and 1 781 424 for materializing the inverse once.

  **These have a numerical limitation that a user has to know before depending on them, and it is
  not small.** `S` is symplectic, not orthogonal, so its condition number is unbounded, and this
  implementation has no re-orthogonalization step. The residual therefore grows with the size of
  the problem rather than staying at machine precision. Measured as
  ``\|U^T\mathbb{J}U - \mathbb{J}\|`` on a point `rand` returned, 200 draws per case, seed 1234,
  counting a non-finite residual and a raised exception separately from a number:

  | | median | max finite | non-finite | threw |
  |:--|--:|--:|--:|--:|
  | `Float64` 6×4 | 1.3e-14 | 3.3e-9 | 0 | 0 |
  | `Float64` 10×6 | 1.5e-13 | 9.7e-7 | 0 | 0 |
  | `Float64` 20×10 | 2.4e-11 | 5.1e-4 | 0 | 0 |
  | `Float64` 40×20 | 6.2e-8 | 0.2 | 0 | 0 |
  | `Float32` 6×4 | 4.2e-6 | 0.23 | 0 | 0 |
  | `Float32` 10×6 | 7.4e-5 | 1.3 | 0 | 0 |
  | `Float32` 20×10 | 0.014 | 8800.0 | 0 | **1** |
  | `Float32` 40×20 | 32.0 | 7.6e5 | **2** | **6** |

  **Only the medians reproduce.** Re-running the same sweep with a different draw order moves the
  maxima by orders of magnitude — `Float64` 40×20 has been seen at 0.2 and at 54.0, and `Float32`
  20×10 has thrown 0 times and 1 time — so the column to read is the median and the *class* of
  failure, never a particular worst case. The medians grow by two to three orders of magnitude per
  doubling of the size, not the three flat that an earlier draft of this entry claimed.

  Three outcomes, and the second is the one that hides:

  - a **large residual**, which a caller who checks will see;
  - a **`NaN`**, which makes `check(U) < tol` silently *false* rather than large — a caller who
    checks is told nothing is wrong;
  - a **`DomainError`** from `sqrt` of a negative argument in `symplectic_householder!`, where
    ``\sqrt{\|b\|^2 - b_1^2 - \nu^2}`` cancels.

  The `sqrt` is the site that raises, but it is not the only one of its class in
  `symplectic_householder!`: `c₁ = 1/(ρ·a[N+1])` and `c₂ = s/(ξ·ν)` divide by quantities that a
  draw can bring arbitrarily close to zero, and those return a non-finite number rather than
  throwing. That is the second outcome above, and it is why the `NaN` case exists at all.

  Nothing warns in the first two cases, because checking each draw would cost a matrix product per
  draw. So: usable in `Float64` at small sizes, and **not usable in `Float32` at any size tested**.
  Closing this means the stabilized variant the literature describes, which is a piece of numerical
  work rather than a repair, and it is why the tests below stop at 10×6 and assert nothing in
  `Float32`.
- Added `test/manifolds/symplectic_stiefel_manifold.jl` and `test/decompositions/symplectic_sr.jl`.
  The assertions are the properties rather than the absence of an error: `A = SR` reconstructs the
  input, `S` is symplectic, `inv(S)` undoes it, `R` has the block-triangular shape that
  distinguishes SR from QR *and* its lower-left block is not zero, `rgrad` lands in the tangent
  space ``\{\Delta : \Delta^T\mathbb{J}U + U^T\mathbb{J}\Delta = 0\}``, the metric is symmetric and
  bilinear, `global_section` returns a completion that is symplectically orthogonal to the point
  and spans the rest of the space with it, and `check` is the symplectic residual and not the
  inherited orthonormality one — which the test states by asserting that ``\|U^TU - \mathbb{I}\|``
  is *large*.

  **No per-draw threshold both discriminates and never fails, so the property is asserted over a
  sweep instead.** Eight seeds of 200 draws are not enough to see this tail: over 20000 draws per
  size the residual ``\|S^T\mathbb{J}S - \mathbb{J}\|`` has median 1.8e-15, 3.2e-14 and 2.4e-12 at
  4×2, 6×4 and 10×6, and maximum 3.8e-6, 1.0e-3 and 7.7e-2 — so the thresholds 1e-6, 1e-5 and 1e-4
  are exceeded by 1, 6 and 21 draws in 20000. The per-draw assertions therefore run on a fixed seed
  and are deterministic, but they are not bounds, and the test file says so. What is asserted as a
  property is the `the residual distribution` sweep: the median over 500 draws against a bound
  three orders above the measured median, and the exceedance rate against ten times the measured
  rate. Both are stable across seeds where a single maximum is not.

  The assertions still discriminate: a point that is genuinely off the manifold gives an ``O(1)``
  residual, measured as 7.6, 38 and 295 for the *wrong* constraint at those three sizes.

  **The algorithm is checked against the paper it implements**, Salam, Al-Aidarous and El Farouk,
  *Optimal symplectic Householder transformations for SR decomposition*, Linear Algebra and its
  Applications 429 (2008) 1334–1353 — now a bibliography entry, `salam2008optimal`, rather than a
  bare DOI in a comment. `scripts/verify_salam2008.jl` checks the correspondence numerically at
  ``2n = 2, 4, 8, 16``: its equations (4.2), (4.3) and (3.4) hold to 3.4e-12 or better, both
  transvections are symplectic, and both coefficients agree with the general expressions of its
  Theorem 3.2 exactly. `symplectic_householder!` returns the ``(c_1, c_2, \rho, \nu, \mu)`` of its
  Theorem 4.5, at the optimal free parameters that paper derives: a scan over ``\rho`` confirms
  ``\rho = \mathrm{sign}(a_1)\|a\|_2`` is the minimizer of ``\kappa_2(T_1)`` in 200 of 200 draws at
  every size, which is its Lemma 4.3. What is adjusted relative to the paper is the application of
  the reflectors, not the mathematics.

  Two presentation differences look like discrepancies and are not, which is why the script exists:
  the reflector vectors are stored negated, and ``T = I + cvv^J`` is quadratic in ``v``; and the
  code's ``c_2 = +s/(\xi\nu)`` appears to contradict Theorem 4.5's ``-1/(\pm\xi u_{n+1})`` until the
  general form is expanded, ``u^J(\mu e_1 + \nu e_{n+1}) = \nu(u_1 - \mu) = -\nu s\xi``.

  The two doctests assert `< 1e-5` rather than `< 1e-10` for the same reason. At 6×4 a threshold of
  1e-10 is exceeded by 557 draws in 20000, so it sits in a fat part of the distribution rather than
  its tail, and the `sr!` doctest cleared it by a factor of only 1.66 — a `Random` or BLAS change
  that moved the draw would turn a required CI job red. At 1e-5 the exceedance is 7 in 20000, and
  the assertion still separates a good factorization from a broken one by six orders.

  **Symmetry and bilinearity do not identify a metric** — every inner product has them, and
  substituting the Frobenius product ``\mathrm{tr}(\Delta_1^T\Delta_2)`` leaves all nine of those
  assertions passing. What pins Gao's form is the property that defines the Riemannian gradient
  against it, ``g_U(\mathrm{rgrad}(U, \nabla L), \Delta) = \mathrm{tr}(\nabla L^T\Delta)``, which is
  asserted separately: the relative residual has median 4.4e-16, 5.4e-15 and 8.7e-14 at the three
  sizes over 200 draws, against 20, 430 and 5300 for the Frobenius substitution.

- Added opt-in optimizer phase observation through the exported `EventLog`, `PhaseTimer`,
  `NoStepObserver`, `observe_optimizer_phase`, and `step_observer` API. `EventLog()` records the
  event trace and `PhaseTimer()` accumulates exclusive nanoseconds without requiring callers to
  implement an observer; both accept optional phase filters. The default `NoStepObserver` preserves
  the existing behavior when no observer is supplied.
- Added the *Observing Optimizer Phases* documentation chapter, which states the measurement problem
  the observer solves — a per-step cost that cannot be decomposed from outside the package, and a
  device timestamp that is meaningless without a synchronization the package must not perform on the
  caller's behalf — and documents the protocol, the phases, and their coverage.
- Added `test/similar_backend.jl`, which pins the allocation backend of the horizontal lifts and the
  block agreement the four-argument cache constructors require, using `JLArray` as the device stand-in.
- Added `test/gradient_backend.jl`, which pins the temporary `_match_backend` shim described below
  and the device path of `rgrad` for both manifolds, again with `JLArray` as the device stand-in.
  Delete it with the shim.
- Added `test/manifolds/broadcast.jl`, which pins that a broadcast over a manifold point returns a
  plain array in both spellings, that `_round` still returns the manifold type, and that `_round`
  keeps a device-backed point on the device while the two broadcast spellings do not — again with
  `JLArray` as the device stand-in. It is what stops the deleted `broadcast(f, ::Manifold)` method
  described below coming back, and what stops `_round` being simplified to `round.(Y)`.
- Added `GeometricOptimizers.default_eltype(backend)`, the element type a `rand` that names a
  backend but no element type draws in, and its docstring, which says why each of the two values is
  what it is. See *Changed*: the values are unchanged.
- Added the manual section *Where a sampled array lands, and what it holds*. `rand` and `zeros`
  here come in four shapes, by whether the call names a backend and whether it names an element
  type, and the shape decides both the placement and the element type. Two of the four place on the
  host without saying so, which mirrors `Base` and cannot corrupt a device computation silently —
  mixing a host array with a device one throws at the first *arithmetic*. `copyto!` and `assign!`
  are the deliberate exception, because they are the transfer itself; that is what the `copyto!`
  entry above and `test/device_copyto.jl` are for. None of it is new
  behaviour. Nothing stated it, and a method list does not show it.
- The `rand(backend, manifold_type, N, n)` docstring now states what a backend has to supply:
  `qr`, for an array of its own type, which is what the draw and `global_section` orthonormalise
  with. `CUDA` supplies it through CUSOLVER. `Metal` does not, so every such draw fails there with
  `Cannot access the contents of a private buffer`, and so do `GlobalSection(Y)` and therefore
  `Optimizer(Y, F)` — measured on real hardware. That is `Metal.jl`'s gap and not this package's,
  but a reader had no way to learn the requirement except by hitting it.
- Added `test/default_eltype.jl`, which pins the element-type rule rather than the two values it
  gives on this machine, and the refusal above, with two stand-in devices that differ only in
  whether they declare `Float64` support.
- Added `scripts/host_allocation_cost.jl`, the archived check behind the byte and time figures
  quoted for host allocation below. An earlier round of those figures came from a measurement
  nobody had kept, and a re-run then disagreed with them; the script is what settles that.
- Added `scripts/row_vector_ambiguity_count.jl`, the archived check behind the ambiguity figures
  quoted for the row-vector tie-breakers below. It deletes the fourteen methods from a running
  session rather than comparing two sessions, because `detect_ambiguities` sees every loaded method
  of `*` and a different dependency set moves the number for reasons that have nothing to do with
  this package. It also lists every tie-breaker the package owns, so the table in
  `src/ambiguities.jl` can be checked against the method table rather than trusted.
- Added `test/backend_eltype_check.jl`, which walks all sixteen backend-and-element-type entry
  points against three stand-in devices: one that carries `Float64`, one that declares it does not,
  and one that declares it does not *and* can allocate nothing at all — so that an `ArgumentError`
  from the third is proof the call was refused before the backend was asked for memory.
- Added backend-taking `zeros` and `rand` for `SymmetricMatrix`, which `SkewSymMatrix` already had.
  A symmetric matrix could not be placed on a device by naming one, although the two types mirror
  each other everywhere else and both are optimizer parameters — the SympNet and
  symplectic-attention layers of `GeometricMachineLearning` are parametrized by both.
- Added a backend-taking `rand` for `GrassmannLieAlgHorMatrix`, which `StiefelLieAlgHorMatrix`
  already had. A Grassmann lift could be zeroed on a device by naming one and not drawn on it.
- **`orthonormal_columns(draw)` is exported.** It is the `_orthonormal_columns` added earlier in
  this release, renamed and made public; the underscore name is not in any release, so nothing
  downstream can be holding it.

  The reason it is public is a caller outside this package. A downstream manifold layer has to
  orthonormalize the weight it initialises, and `LinearAlgebra.qr!` cannot do that on a device —
  `Metal` implements no `qr` for its arrays. `GeometricMachineLearning`'s `StiefelLayer`,
  `GrassmannLayer` and `PSDLayer` each write `assign_columns(typeof(weight)(qr!(weight).Q), …)`
  and so throw at construction on a device, which takes `SymplecticAutoencoder`, `PSDArch` and
  `MultiHeadAttention(…; Stiefel = true)` with them; `assign_columns` is the name this release
  deletes, so those three call sites have to be rewritten against this release whatever else
  happens. That is
  [GeometricMachineLearning#303](https://github.com/JuliaGNI/GeometricMachineLearning.jl/pull/303),
  which will record it as **B13** in that package's open issues, and this export is what it closes
  against.

  Reaching across a package boundary for a name its owner never made public is what
  `assign_columns` already was — private but unprefixed, imported as
  `import GeometricOptimizers: assign_columns` — and it is why this one is not left
  private. `_cholesky_qr2` behind it stays private: it answers `nothing` on a
  breakdown, which is a contract for the redraw above it and not one to hand a
  caller.
- **`OrthonormalizationFailure` is exported.** It is the exception type thrown by
  `orthonormal_columns` when it exhausts its draws, replacing a bare `ErrorException`.
  The message text is unchanged, now delivered through a `Base.showerror` method. The
  type carries one field, `attempts::Int`, the number of draws attempted before failure.
  It is public because the failure is documented behaviour of a public function, and a
  caller that needs to respond to it specifically — for example, by widening the element
  type — must catch it by its own type rather than by catching all `ErrorException`s.
  Swapping the thrown type for a new one would break a caller that catches `ErrorException`,
  but this breaks nobody, because `orthonormal_columns` itself is not in any release.
- **Added `RetractionWorkspace`, the buffers a retraction on a manifold is taken in.** An
  [`Optimizer`](@ref) builds one at construction from the shape of its solution, holds it beside its
  `retraction`, and passes it to every `update_section!` on the step path.
  `GeometricOptimizers.retraction_workspace` is what builds it: a `RetractionWorkspace` for a
  `Manifold`, a `NoWorkspace` where the parameters carry no manifold, and a tree of the two for a
  parameter set, in the shape of its section tree.

  **Why there is a workspace at all.** A step applies a retraction once per line-search trial and
  three times besides — six to fifteen times an iteration, measured on the ``6\times{}3`` Stiefel
  problem — and every one of those calls used to rebuild every matrix it needs. All of them are a
  fixed shape once ``N`` and ``n`` are known. The workspace holds them, and the parts of the
  factorisation that do not depend on the lift are settled once, when it is built: its two
  ``n\times{}n`` identity blocks are written there, and the zero blocks beside them are never
  written at all, `KernelAbstractions.zeros` having already left them zero.

  `update_section!` gains an optional trailing `workspace` argument, defaulting to `nothing`, and so
  do `trial_iterate!` and `linesearch_problem`. Passing nothing is the old behaviour byte for byte,
  so a caller who builds neither is unaffected.

  Bytes per `update_section!` of a `StiefelManifold`, on cold processes with BLAS pinned to one
  thread. **`before` is the commit this change is based on and not the 0.7.0 release**: the `cayley`
  regrouping recorded under *Changed* in this same `[Unreleased]` section had already landed, and
  the figures behind it are its own entry's. The two right-hand columns are the same
  `update_section!` call on this branch, with and without a workspace, from
  `scripts/retraction_step_allocations.jl`. **That script cannot produce the `before` column** —
  it calls `update_section!` with five arguments and `retraction_workspace`, and neither exists on
  the base — so `before` was taken by running the script's own `retraction_table` with the
  workspace column removed, in a second worktree detached at the base commit:

  | retraction | ``N`` | ``n`` | before | regrouped | in a workspace | ratio |
  |:--|--:|--:|--:|--:|--:|--:|
  | `Cayley` | 6 | 3 | 11 120 | 7 040 | 3 792 | 2.9 |
  | `Cayley` | 20 | 3 | 31 696 | 18 896 | 3 792 | 8.4 |
  | `Cayley` | 100 | 5 | 473 232 | 279 040 | 6 432 | 73.6 |
  | `Cayley` | 400 | 5 | 6 689 888 | 3 990 304 | 6 432 | 1040 |
  | `Geodesic` | 6 | 3 | 11 072 | 8 496 | 5 632 | 2.0 |
  | `Geodesic` | 20 | 3 | 31 648 | 20 352 | 5 632 | 5.6 |
  | `Geodesic` | 100 | 5 | 475 936 | 285 168 | 13 504 | 35.2 |
  | `Geodesic` | 400 | 5 | 6 692 592 | 3 996 432 | 13 504 | 496 |

  **The `Cayley` column does not grow with ``N``**, and that is the property rather than the ratio.
  What it allocates is the ``2n\times{}2n`` `inv` plus the kernel launch that densifies the lift's
  ``A`` block, so the figure moves when ``n`` moves and not when ``N`` does: 3 792 bytes at
  ``n = 3`` at each of ``N = 6``, 20, 60 and 200, and 6 432 at ``n = 5`` at both ``N = 100`` and
  ``N = 400``. A Grassmann lift is 3 664 at ``n = 3``, having no ``A`` block and so no launch to
  pay for.

  `test/flat_buffer_allocations.jl` asserts that property rather than any of those numbers, for the
  reason `test/aqua_tests.jl` gives for piracy: a reintroduced ``N\times{}N`` temporary makes the
  two sizes diverge whatever its size, where a ceiling on one of them would have to be loose enough
  to hide it. **It asserts the difference across ``N`` under a 1 024-byte tolerance and not an
  equality**, because the figure is bit-reproducible on Linux and macOS and not on Windows: there
  the same `Cayley` call at ``N = 6`` and ``N = 200`` came back 3 671 and 3 719 bytes, and
  `update_section!` 3 831 and 3 815 — 48 and 16 apart, in *both* directions, so it is quantisation
  inside `inv`'s own allocation rather than a term that grows. The tolerance costs nothing, because
  one reintroduced ``N\times{}N`` `Float64` temporary at ``N = 200`` is 320 000 bytes and one
  ``N\times{}2n`` is 9 600.

  **`Geodesic` is not ``N``-independent and cannot be made so here.** Its residue is
  `GeometricOptimizers.𝔄`'s: `ScaledSquaring` takes its number of squarings from the norm of the
  lift, and a lift's norm grows with the ambient dimension, so `𝔄` allocated 7 040, 13 184 and
  16 256 bytes at ``N = 6``, 60 and 200. That is `log`-like rather than ``N``-like, it is the
  exponential's business and not the workspace's, and the test asserts the identity *the geodesic
  in a workspace costs `lift_factors!` plus `𝔄` and nothing else* instead.

  Per iteration of the `solve!` loop body, medians over 21 repeats. The spread is wide because the
  number of line-search trials is a property of the problem; the min and max columns are in the
  script's output. `before` is again the base commit and not 0.7.0, and here the script's own
  `step_table` produces both columns unchanged — it names no workspace — so this one was taken by
  running that half of the shipped script in the same detached worktree:

  | solution | algorithm | before | this change | ratio |
  |:--|:--|--:|--:|--:|
  | `Vector` | `BFGS`, `GradientMethod` | 0 | 0 | — |
  | `StiefelManifold` | `BFGS` | 162 544 | 77 856 | 2.1 |
  | `StiefelManifold` | `GradientMethod` | 110 304 | 54 928 | 2.0 |
  | `NetworkParameters` | `BFGS` | 139 728 | 91 680 | 1.5 |
  | `NetworkParameters` | `GradientMethod` | 139 664 | 91 616 | 1.5 |

  The parameter-set rows gain least because the retraction is no longer what leads there: with the
  workspace in place the largest attributable site is the `flatten`/`unflatten` round trip per
  gradient at `src/optimizers/named_tuple_wrapper.jl:16` and `:19`. **That is a
  `Profile.Allocs` attribution and no byte figure is quoted for it**, because that instrument's
  *counts* are reliable here and its sizes are not — it reported 176 bytes for a ``6\times{}6``
  `Float64` identity, which holds 288 bytes of data, and its total for a step came out 8% below
  `@allocated`'s. The round trip is untouched by this change either way.

  **Two things the gate itself got wrong first, and CI is what said so.** The Euclidean assertion
  read 16 bytes on Julia 1.11 and 0 on 1.13, because its measuring function both built the optimizer
  and held the `@allocated`: one `Core.Box` the older compiler does not elide. That is the trap the
  head of `test/flat_buffer_allocations.jl` already documents, with the same number, and the fix is
  its documented idiom — a one-line measuring function whose arguments are all parameters.
  `solver_step!` allocates nothing on either version, and neither does `trial_iterate!` with a
  workspace, so there was nothing in `src/` to change. And the cross-``N`` assertion was written as
  an equality, which Windows falsified as described above. Three of the six matrix entries were red
  for those two reasons and nothing else.

  **`NoWorkspace` is a singleton and not `nothing`, and the reason is worth keeping.** A parameter
  set's workspace is a tree walked in lockstep with its section tree, and
  `NeuralNetworkParameters.mapparameters!` reads a `nothing` in that position as *skip this leaf* —
  so a `nothing` at a Euclidean leaf made the walk skip the leaf, the section was never transported,
  and the iterate never moved. The solve then ran to its iteration limit and reported the point it
  started from, with no error anywhere. `test/optimizer_observer.jl`'s *parameter-set gradients
  retain the Riemannian wrapper* is what caught it, on its last assertion.

  **What the workspace does not remove.** The ``2n\times{}2n`` `inv` in `cayley`, and whatever `𝔄`
  allocates for `geodesic`. Both are ``O(n^2)``. `inv` stays an `inv`: `lu!` and `rdiv!` would take
  it in place on the host, and neither is something a `KernelAbstractions` backend is obliged to
  supply, where `inv` is what `cayley` already runs on Metal through.
- Added `scripts/retraction_differential_allocations.jl`, the archived check behind the
  `retraction_differential` figures quoted under *Changed*. It reuses the sizes and the fixture of
  `scripts/retraction_step_allocations.jl`, so the part of the step path the workspace reaches and
  the part it does not can be read side by side. The ``\alpha = 0`` column is load-bearing and not
  decoration: it is what says the default `Backtracking` pays none of this.
- **`value` and `previous_value` now answer for every optimizer state that holds the number.**
  They existed for `AdamState`, `GradientState`, `MomentumState` and `ScalarMomentAdamState` and
  raised a `MethodError` for the other two. `NewtonOptimizerState` gains both, because it carries an
  `f` and an `f̄` field and both are already maintained. `BFGSState` — and therefore `DFPState`,
  which is an alias for it — gains `previous_value` only.

  **The asymmetry is the type's shape and not an oversight, so it is written down rather than
  papered over.** `BFGSState` holds one iterate and one objective, not a pair: `update!` writes `x̄`
  and `f̄` at the end of the iteration, and the next iteration reads them as the previous ones. The
  objective at the current iterate belongs to the solve loop, which hands it to `OptimizerStatus`
  directly and never reads it back off the state. Giving the type an `f` field would not be
  additive — `OptimizerStatus` computes `Δf = f - state.f̄` and reads the field, not the accessor, so
  a second slot changes what `f̄` holds when the status reads it, and with it the `Δf` that
  `f_converged` and `f_increased` rest on. That reaches `BFGS` and `DFP`, which are one type and not
  two; `Newton` has its own state and is untouched by it. The `BFGSState` docstring now says this.

  `test/optimizer_state_accessors.jl` is the first test of either accessor: nothing under `test/`
  called `value(::OptimizerState)` or `previous_value` before, which is why the suite was green with
  two of the six states unable to answer. **Eight of its seventeen assertions fail on the pre-change
  source and nine pin behaviour that already held**, each checked individually rather than as a
  batch. Six of the eight raise a `MethodError`; the two that do not are the sharper pair — see the
  `solution`/`gradient` entry under *Fixed*, where the old methods returned a wrong vector rather
  than no vector. Among the nine is `isempty(methods(value, Tuple{BFGSState}))`, which keeps the
  missing `value` method deliberate rather than a gap that grows back. It is the method table and
  not `applicable`, because a narrower `value(::BFGSState{Float32})` leaves `!applicable` passing on
  a `Float64` state.
- Added `scripts/optimizer_status_delta_f.jl`, the archived check behind the paragraph above and
  behind the `BFGSState` docstring. It asks, per optimizer method, whether the `Δf` the status
  reports is `f[end] - f[end-1]` or `f[end] - f[end-2]`, taking the objective values from a stored
  trace. Exact equality, so it needs no tolerance, no warm-up and no cold process.

  **It reports that `Δf` spans two iterations for `GradientMethod`, `MomentumMethod` and `Adam`,
  and one for `BFGS`, `DFP` and `Newton`.** That is a defect and it is *not* fixed here — it is
  open issue A24 below, beside A10, which is the `ḡ` half of the same ordering. It is recorded here
  as well because it is the reason `BFGSState` gains no `f` field. During monotone descent a
  two-step `Δf` overstates the decrease, so `f_converged` fires late rather than early;
  `f_increased`, which is one of the two `x_converged` guards, compares against a value two
  iterations old. Newton's one step is an accident of the second `update!` at `optimizer.jl:431`,
  whose own comment proposes removing it — this script is what would catch that.
- **Two docstrings now state an answer that had to be read off the source.** `OptimizerResult`
  listed `f` as a field and named no accessor: it gains an *Accessors* section saying that
  `Base.minimum(result)` is the objective, `solution(result)` the point, and why the name is
  `minimum` and not `value` — `value` evaluates an `OptimizerProblem` at a point, which is a
  different question from reading a number a finished solve already holds. `symplectic_gram_schmidt`
  and `symplectic_gram_schmidt!` are exported; nothing under `src/` calls either except where the
  copying version calls the in-place form, because `sr!` builds its symplectic factor from
  `symplectic_householder!` reflectors; the file's head comment now says
  that this is intended and that they are the standalone entry point to the process.

  The `NewtonOptimizerState` docstring listed `f̄` twice in its `# Keys` block and never listed `f`,
  and said the type "is also used for the `BFGS` and the `DFP` optimizer", which the code
  contradicts: `OptimizerState(::Newton, …)` returns a `NewtonOptimizerState`, `BFGS() isa Newton`
  is `false`, and the `<: Newton` guard in `solver_step!` never fires for either. Both corrected
  with the accessors, because that block is what a reader checks to know the fields the new methods
  read — and the false sentence is where this entry's own first draft got the scope of `BFGSState`
  wrong.
- Added `scripts/mixed_backend_seam.jl`, the archived check behind the `_check_same_backend` entry
  under *Fixed*. It enumerates 48 mixed-backend operations across the owned matrix types and reports
  what each one does, and it runs on either side of that change: without the guard it counts how
  many answer anyway, with it how many are refused by name. **The enumeration is the point** — a
  ratio quoted without it cannot be re-measured, because the denominator is entirely a function of
  which operations are listed. The twenty `SymplecticStiefelManifold` pairs are the largest block,
  because that type carries ten of the guard sites, more than any other file.
- Added `scripts/mixed_backend_plain_matrix.jl`, the second enumeration, for the case
  `scripts/mixed_backend_seam.jl` does not reach: an owned matrix paired with a **plain**
  `AbstractMatrix`. Its 80 cases are the ten owned types × `+` and `-` × both argument orders ×
  the structured operand on each side, and the sweep is closed rather than hand-picked, which is
  what lets the count be re-measured. It runs on either side of the `-` guard.
- Added `scripts/metal_backend_refusal.jl`, the same question against a **real** Metal device rather
  than the `JLArrays` stand-in every other figure here uses. `Float32` throughout, because Metal has
  no `Float64`. It skips itself with a message where `Metal.functional()` is `false`, so it is
  runnable anywhere and measures only where there is a device.
- Added three testsets to `test/mixed_backend_refusal.jl`, which goes from 77 assertions to 118: the
  `-` refusal against a plain matrix in both argument orders for all ten owned types, the
  `LinearAlgebra.mul!` species and backend checks on `AbstractTriangular` — which the change that
  added them left with no assertion at all — and `/ᵉˡᵉ`'s species, backend and differing-storage
  cases.

### Fixed

- **`solution` and `gradient` on a `NewtonOptimizerState` returned the previous iterate's
  quantities.** `update!` shifts the barred fields and then writes the unbarred ones, so `x`, `g`
  and `f` are the current iterate's and `x̄`, `ḡ` and `f̄` the previous one's. The two accessors read
  `x̄` and `ḡ`, where the same names on all five other states read the unbarred fields, and the type
  had no `previous_solution` or `previous_gradient` at all — so the previous quantities were
  reachable under the current-quantity name and the current ones were not reachable at all.

  **This change is public through `gradient` and qualified-name-only through `solution`**, so the
  reach is stated plainly rather than buried. `gradient` is exported and `Base.ispublic`, so
  `gradient(::NewtonOptimizerState)` moves a public surface and a caller reaches it after a bare
  `using GeometricOptimizers`. `solution` is neither exported nor `Base.ispublic`, so it is reachable
  only as `GeometricOptimizers.solution`; the same holds for the three `previous_*` names the entry
  above adds. The direction is the same either way: code that called one of the two for the previous
  iterate now gets the current one and wants `previous_solution` or `previous_gradient`. Nothing
  under `src/` called either method — every
  `solution(state)` and `gradient(state)` call site is inside a first-order manifold optimizer's own
  `update!`, dispatching on its own concrete state type — so the in-tree blast radius was zero, and
  the whole family is set at once rather than left half right.

  The likely origin is a copy across a type boundary: both methods took a parameter named `cache`,
  and `solution(::NewtonOptimizerCache)` is `cache.x`, which is correct there because a cache's `x`
  means something else. Discussion of the public contract is in
  [issue #106](https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/106).

  The two regression assertions are the sharpest in the new test file, because on the pre-change
  source they returned a **wrong vector** rather than raising a `MethodError`: `solution(state)`
  gave the previous iterate's vector and compared `false`. A missing method announces itself; a
  wrong answer does not, which is why nothing caught this.
- **A structured matrix minus a plain `AbstractMatrix` crossed backends unguarded, and no owned type
  had such a `-` at all.** The entry below states that the guard covers `-`; it covered `-` between
  two owned operands. Against a plain `AbstractMatrix` there was no owned `-` method anywhere, so
  every such pair fell to `Base`'s generic `-` at `arraymath.jl:6`, which broadcasts and takes its
  backend from the argument order. `SkewSymMatrix(host) + JLArray` was refused; `SkewSymMatrix(host)
  - JLArray` answered on the device.

  Three methods in `src/ambiguities.jl` close it — `(Owned, AbstractMatrix)`,
  `(AbstractMatrix, Owned)` and the `(Owned, Owned)` tie-breaker the first two need, over a new
  `OwnedMatrix` union of the ten types. Each checks and then hands the pair to the same `Base`
  method it would have reached, through `invoke`, so **no same-backend call changes its value, its
  type or its backend**: all 98 ordered `±` pairs over the seven square owned types return the same
  type and the same value as on `origin/main`, and the structure-preserving results
  (`SkewSymMatrix - SkewSymMatrix`, `LowerTriangular - LowerTriangular`, `StiefelLieAlgHorMatrix -
  StiefelLieAlgHorMatrix`) are kept by the concrete same-type methods, which stay more specific than
  the tie-breaker.

  `scripts/mixed_backend_plain_matrix.jl` is the archived check. It enumerates the 80 mixed-backend
  pairings of the ten owned types with a plain `AbstractMatrix` — both operators, both argument
  orders, the structured operand on each side — and runs on either tree:

  | | refused by name | answered anyway | `Scalar indexing is disallowed` |
  |:--|--:|--:|--:|
  | before | 12 | **34** | 34 |
  | after | **52** | 14 | 14 |

  All 40 `-` cases are now refused. **The 28 that remain are `+`, and they are open issue A25**:
  `SkewSymMatrix`, `StiefelLieAlgHorMatrix` and `StiefelProjection` each already own a kernel-backed
  `+(X, ::AbstractMatrix)`, which is narrower in the left argument than an `(AbstractMatrix, Owned)`
  method and wider in the right, so a `Union` method is wider in the slot that standoff is about —
  exactly what the head of `src/ambiguities.jl` says. Adding the `+` triple makes **sixteen** owned
  pairs ambiguous, measured, so `+` needs a tie-breaker per pair and a decision per pair about which
  kernel answers. That is a design change and is not taken here.

  `Test.detect_ambiguities(GeometricOptimizers; recursive = true)` goes from **207 to 209**. The two
  it adds are named below. The comparison is made **inside one process**, by measuring, deleting the
  three methods with `Base.delete_method` and measuring again — that count is a function of which
  packages the process has loaded, so two separate `julia` runs are not comparable and a figure
  quoted without its process is not re-measurable. The package's own gate is unmoved:
  `test/ambiguities.jl` keeps only own-against-own pairs and still reports the two `global_rep`
  ones it asserts.

  **The two are against `StaticArrays`, and they make `-` match `+`.** `StaticArraysCore` carries
  `-(::StaticArray, ::AbstractArray)` and its mirror, each narrower in one argument than the two
  mixed methods above and wider in the other, so `SkewSymMatrix - SMatrix` now raises a
  `MethodError` where it answered. `SkewSymMatrix + SMatrix` already raised it on `main`, for the
  same standoff against the kernel-backed `+` — six methods here are of that shape — so this makes
  the two operators agree rather than introducing an anomaly. `StaticArrays` is not a dependency of
  this package, and `test/aqua_tests.jl:18-22` already excludes this whole class from
  `Aqua.test_ambiguities`.

  **This names a mismatch; it does not make `-` work on a device.** There is no subtraction kernel,
  so a *same-backend* device pair still reaches the same broadcast it always did and still raises
  `Scalar indexing is disallowed` where one operand is a structured type. Each of the three methods
  was checked against `invoke(-, Tuple{AbstractArray, AbstractArray}, …)` directly and gives the
  identical outcome, which is what "pass-through" means here.
- **`/ᵉˡᵉ` on an `AbstractTriangular` kept the whole-type binding the entry below removed from `+`,
  `-`, `add!` and `mul!`.** `/ᵉˡᵉ(A::AT, B::AT) where {AT <: AbstractTriangular}` raised a
  `MethodError` for a same-species pair whose storage arrays were different concrete types — a
  `LowerTriangular{T, Vector{T}}` and a `LowerTriangular{T, SubArray{…}}`. It is the fifth site of
  that defect and takes the same fix: an independent type variable per argument, plus
  `_triangular_species`. It **refuses** a mixed species rather than falling back to a dense path, as
  `add!` does and for a reason of its own: an element-wise quotient of a lower by an upper divides by
  the zeros each keeps outside its own triangle, so there is no dense answer to fall back to. It
  carries `_check_same_backend` with it.
- **Two source comments named a type that disproves the sentence they are in.** `src/utils.jl:53`
  and `src/manifolds/abstract_manifold.jl:18` both cited a `ForwardDiff.Dual` matrix as a type
  `KernelAbstractions.get_backend` cannot place. It is a plain `Array`, `get_backend(::Array)` has no
  element-type restriction, and `get_backend(zeros(ForwardDiff.Dual{Nothing, Float64, 2}, 2, 2))`
  answers `CPU(false)`. The `LazyArrays.ApplyArray` half of both sentences is right and is what the
  guard's leniency actually rests on; the `Dual` half is removed from both. Nothing about the
  behaviour of either function changes — only the justification was wrong.
- **The `arraymath.jl` citation was off by two** and now reads `:6` in both places it appears —
  `src/special_matrices/triangular.jl:15` and the `AbstractTriangular` entry below.
  `-(::AbstractArray, ::AbstractArray)` is at `arraymath.jl:6` on the running 1.13 and on the 1.11
  compat floor; `:8` is the `broadcast_preserving_zero_d` line inside its body.
- **A computation across two backends is refused by name, and most of them were not refused at
  all.** `_check_same_backend` guards the binary arithmetic wherever this package owns the method —
  48 call sites across nine files, covering `+`, `-`, `add!`, `*` and `LinearAlgebra.mul!` on
  `SkewSymMatrix`, `SymmetricMatrix`, both `AbstractTriangular`s, both horizontal lifts,
  `StiefelProjection`, `StiefelManifold` and `SymplecticStiefelManifold` — including the row-vector
  and adjoint product forms — plus the generic `add!` in `src/utils.jl` that every structured `add!`
  unwraps to. The message names both operand types and both backends.

  **"Wherever this package owns the method" is the whole of the claim, and it is narrower than every
  owned type.** A structured matrix paired with a *plain* `AbstractMatrix` reaches an owned method
  only where one was written for that pair. The `-` half of that gap is closed in the entry above;
  the `+` half is open issue A25.

  **The record this closes called it a message problem. It was not only that.**
  `scripts/mixed_backend_seam.jl` enumerates 48 mixed-backend operations across every guarded type
  and reports what each one does, on either side of this change. With `JLArrays` standing in for the
  device and `allowscalar(false)` set:

  | | refused by name | answered anyway | other error |
  |:--|--:|--:|--:|
  | before | 0 | **37** | 11 |
  | after | **48** | 0 | 0 |

  **Fourteen of the 37 answered on the *host***, pulling the device operand off the device and
  saying nothing — every one of them a row-vector or adjoint product, on `StiefelManifold`,
  `StiefelProjection` or `SymplecticStiefelManifold`. The other 23 pushed the host operand onto the
  device. Which side the answer landed on followed the argument order, not the types.

  Of the 11 that raised, 7 said `Scalar indexing is disallowed`, which names neither operand; the
  other 4 are the adjoint-against-adjoint and point-against-point pairs, which no point satisfies
  dimensionally and which raised `DimensionMismatch`. Those four are kept in the enumeration because
  the guard fires before the shape check, which is the right order: a backend mismatch is the more
  fundamental error, and the caller needs to hear about it first.

  On real Metal the whole set fails instead, inside `GPU compilation of MethodInstance for
  …broadcast_linear…`, which names neither backend nor the mismatch. **That is the failure the
  record quotes, and it is the better of the two behaviours**: on a backend that can fall back to
  the host there was no error at all. The Metal half is not re-measured here — this machine has no
  device, and every figure above is `JLArrays`'.

  **The guard refuses only what it can prove.** `KernelAbstractions.get_backend` *raises* rather
  than answering for an array type it has no method for, and a `StiefelLieAlgHorMatrix` built over
  a flat parameter buffer is such a type — its blocks are views into a `LazyArrays.Vcat`. Both
  operands there are on the host and the operation is fine. An unanswerable backend therefore
  returns `nothing` and the pair is let through. Requiring an answer instead broke 24 host-only
  assertions in `test/lie_algebras/stiefel_lie_algebra_horizontal.jl`, and
  `test/mixed_backend_refusal.jl` now pins the leniency, premise included: it asserts that
  `get_backend` really does raise for that type before asserting that the subtraction still works.

  **`copyto!`, `assign!` and `changebackend` are exempt and stay exempt** — a transfer's whole
  purpose is to cross backends, which is the contract `Base` sets for `copyto!`. `_match_backend` in
  `abstract_manifold.jl` is the third exemption and is deliberate: `rgrad` moves the gradient onto
  the point's backend rather than refusing. The new test file holds `copyto!` to that, so a later
  widening of the guard cannot quietly take it.

- **`+`, `-` and `add!` on an `AbstractTriangular` never dispatched for a pair whose storage arrays
  differed.** All three bound one type variable to both arguments
  (`(A::AT, B::AT) where {AT <: AbstractTriangular}`), so a host `LowerTriangular{T, Vector{T}}` and
  a device `LowerTriangular{T, JLArray{T, 1}}` — already different concrete types — could not bind
  `AT` and fell through to `Base`'s generic array `+` at `arraymath.jl:6`. **This is the same
  whole-type binding defect `Manifold`'s `copyto!` had**, and `copyto!(::AbstractTriangular, …)` in
  the same file already carried the fix idiom.

  Each argument now carries its own type, and `_triangular_species` reads
  `Base.typename(typeof(·)).wrapper` so the two can be compared at run time. Without that, an
  `UpperTriangular` added to a `LowerTriangular` would read the upper storage into the lower
  triangle and return a `LowerTriangular`, which is not the sum. **A mixed species goes to the dense
  path rather than being refused**: the sum of a lower and an upper triangular is a general matrix,
  which is what `Base`'s generic `+` returns for the pair and what `*` between the two species
  already returned. `add!` is the exception, and not by choice — it writes into a triangular
  destination that cannot hold the sum of the two species, and there is no dense path to fall back
  to because the caller owns the destination.

  `LinearAlgebra.mul!(C::AbstractTriangular, A::AbstractTriangular, α::Real)` had the same shared
  type variable and is unbound with it. That is the fourth site of this defect in the package:
  `Manifold`'s `copyto!`, `assign!` on the triangulars, these three, and now this one.

  **Three same-backend behaviours change with it, which the dispatch fix makes unavoidable.** A pair
  of one species whose storage types differ — a `Vector` against a `SubArray` — or whose element
  types differ now returns a triangular where it previously returned a dense `Matrix`, because the
  method it could not reach before is the one that keeps the packed form. And `mul!` with a
  destination and a source of differing storage went from raising
  `CanonicalIndexError: setindex! not defined for LowerTriangular` to writing the product, for the
  same reason. Nothing under `src/`, `test/`, `docs/` or `scripts/` depended on either old result.

  **Found by writing the mixed-backend test, not by reading the source** — the guard above was dead
  code for these three methods and nothing said so. A same-backend *device* pair is what tells the
  two situations apart: on one shared type variable that pair dispatched correctly and only the
  mixed pair did not, so the test asserts the device sum's species *and* that its storage is still a
  `JLArray`.

- **The `Test` extra had no `[compat]` bound.** Every other dependency, weak dependency and test
  extra carried one; `Test` did not, so `Aqua.test_deps_compat` failed on that and on nothing else.
  `Test = "1"` is the entry, the same form the three stdlibs among the dependencies already use
  (`LinearAlgebra`, `Printf`, `Random`). A bound that is
  missing is invisible until a resolve picks a version the package was never built against, which
  is why the suite now runs `Aqua.test_deps_compat` beside `Aqua.test_piracies` rather than leaving
  the check to a reader who thinks to run it. The same argument `test/aqua_tests.jl` already makes
  for piracy: a list of the entries goes stale where a check does not.

- **Nine expressions wrote `adjoint` where the identity they rest on is a transpose.**
  `SkewSymMatrix` is the set ``\{M : M^T = -M\}``, `SymmetricMatrix` is ``\{M : M^T = M\}``, a
  horizontal lift's upper-right block is ``-B^T``, and neither triangular constructor projects at
  all — each reads the strict triangle that is there. Every one of those is a statement about the
  transpose, and `A'` is the same expression on a real element type and a different one on a
  complex element type. Nothing in this package is complex, so the whole suite was blind to all
  nine:

  | | was | what it gave, for a complex argument |
  |:--|:--|:--|
  | `SkewSymMatrix(A)` | `(A - A')/2` | neither ``\frac{1}{2}(A - A^T)`` nor ``\frac{1}{2}(A - A^H)``: the strict lower triangle of the skew-**Hermitian** part, mirrored transpose-wise |
  | `SymmetricMatrix(A)` | `(A + A')/2` | likewise, against ``\frac{1}{2}(A + A^T)`` |
  | `*(::AbstractMatrix, ::SkewSymMatrix)` | `(-A * B')'` | ``B \cdot \mathrm{conj}(A)`` |
  | `*(::AbstractMatrix, ::SymmetricMatrix)` | `(A * B')'` | ``B \cdot \mathrm{conj}(A)`` |
  | `+(::StiefelLieAlgHorMatrix, ::AbstractMatrix)` | `- B.B'` | a sum disagreeing with the dense sum, because `getindex` builds that block as `-B.B[j, i]` |
  | `lift_factors(::StiefelLieAlgHorMatrix)` | `-B.B'` | `B̂ * B̄'` reproducing a different matrix from the lift it factorises |
  | `lift_factors(::GrassmannLieAlgHorMatrix)` | `-B.B'` | likewise |
  | `map_to_up` | reads `A'` | `UpperTriangular(A)` storing the **conjugated** strict upper triangle, while `LowerTriangular(A)` is exact — so the two constructors disagreed with each other |
  | `LinearAlgebra.Adjoint(::SymmetricMatrix)` | returns `A` | ``A' = A``, which is true of the transpose and false of the adjoint |

  All nine are settled, and each carries a testset over a complex element type beside the real ones,
  because an edit that put `'` back would restore the wrong answer with nothing else complaining.
  Eight are now `transpose`. The last is bound to `SymmetricMatrix{<:Real}` instead: that is how
  `adjoint(::LowerTriangular{<:Real})` already settles the same question, and the bound does not
  reject a complex argument — it hands it to `LinearAlgebra`'s lazy `Adjoint`, which conjugates and
  is correct.

  **The value is unchanged for a real element type**, where the two spellings are one expression,
  and the documented projections were already ``\frac{1}{2}(A \pm A^T)`` — it is the code that
  disagreed with them. **Two return types do change**: `*(::AbstractMatrix, ::SkewSymMatrix)` and
  `*(::AbstractMatrix, ::SymmetricMatrix)` return a `Transpose` where they returned an `Adjoint`.
  Both are an `AbstractMatrix` holding the same entries, but code that dispatches on `Adjoint` sees
  the difference.

  **Nine is the count of the sites this fixes, not of every `'` in the package.** Three more feed a
  `SkewSymMatrix` from an adjoint expression and are deliberately left alone: `Ω` for a Stiefel and
  for a Grassmann point in `src/global_sections/omega_functions.jl`, and `global_rep` for a Stiefel
  point in `src/global_sections/global_sections.jl`. They belong to the Riemannian geometry, which
  rests on the sesquilinear inner product, so `adjoint` is the right operator there — and the
  horizontal lift of a complex point would be skew-*Hermitian*, which `SkewSymMatrix` cannot hold at
  all. Spelling those three `transpose` would not make the path complex-correct; it would only
  change which answer it gets wrong. The same reasoning leaves `rgrad`, `metric`, `check` and the
  symplectic Householder applications untouched.

  `*(::AbstractMatrix, ::SkewSymMatrix)` also stopped negating its owned operand before the
  product. `-A` builds a second packed vector of ``n(n-1)/2`` entries; the minus is outside the
  product now, which is the same arithmetic. Against one column at ``n = 400``, measured in a fresh
  process: **7 520 bytes, against 642 944**.

- **A row vector times one of this package's matrix types is an ordinary product again, rather than
  an ambiguous `MethodError`.** `v' * Y` and `transpose(v) * Y` raised

  ```
  MethodError: *(::Adjoint{Float64, Vector{Float64}}, ::StiefelManifold{Float64, Matrix{Float64}}) is ambiguous.
  ```

  and so did the same two shapes against a `SymplecticStiefelManifold`, an `Sfac` or its inverse, a
  `SkewSymMatrix`, a `SymmetricMatrix` and either triangular. Each of those types carries a
  `*(::AbstractMatrix, ::Owned)`, and `LinearAlgebra` carries
  `*(::Adjoint{T, <:AbstractVector} where T, ::AbstractMatrix)` and a `Transpose` counterpart. Each
  of those two is narrower in the left argument and wider in the right, so neither wins. The
  standoff is as old as each type's own `*`.

  Fourteen methods separate them, two per product and written beside the product they separate.
  Two pairs of this class were already settled one at a time — `StiefelProjection`'s with the
  device-multiply change under *Changed* below, and `Adjoint{<:SymplecticStiefelManifold}`'s with
  the symplectic-backend fix below — and they are the precedent the rest follow. The class is now
  closed at eighteen methods over nine products, and `src/ambiguities.jl` carries the account of it
  and the list of every site.
  Every one of them repeats the body of the method it separates, so a row vector gets the answer
  any other matrix gets, and gets it the same cheap way — none of those bodies materializes its
  owned operand.

  **The package's own ambiguity test cannot see this class, and that is why it lasted.**
  `test/ambiguities.jl` filters `Test.detect_ambiguities` to pairs whose two methods both belong to
  this package, and one method of each pair here is `LinearAlgebra`'s. Each type's own testset
  covers its pair instead. Over the whole loaded set `detect_ambiguities` drops from 220 to 206,
  one pair per method added. It is a net figure and not a clean sweep: 28 of the 206 that remain
  name one of these methods, all of them against `FillArrays` or `ArrayLayouts`, which carry
  row-vector products narrower still in the left argument. Those pairs are not new — they stood
  against the `*(::AbstractMatrix, ::Owned)` method before and have moved onto the tie-breaker.
  `scripts/row_vector_ambiguity_count.jl` is that measurement, and it lists every site so that the
  account in `src/ambiguities.jl` can be checked against the method table rather than trusted.

  `GrassmannManifold` and the two horizontal lifts were never affected. They define no
  `*(::AbstractMatrix, ::Owned)`, so a row vector against one of them reaches `LinearAlgebra`
  unopposed. What is *not* closed is the same standoff one level in: `FillArrays` and
  `ArrayLayouts` each carry a row-vector product of their own, narrower still in the left argument,
  so `Zeros(n)' * Y` stays ambiguous. It was ambiguous before this change as well, against the
  `*(::AbstractMatrix, ::Owned)` method, and separating it would mean depending on those two
  packages to name their types.

- **A `rand` that names a backend no longer returns a `SymplecticStiefelManifold` point that is not
  on the manifold.** `SymplecticStiefelManifold <: Manifold{T}`, so the backend-taking spellings
  reached the generic draw in `src/manifolds/abstract_manifold.jl`, which orthonormalises a Gaussian
  matrix with `qr` — the Euclidean form, and not ``\mathbb{J}``. The inner constructor asserts shape
  alone, so the result was accepted and nothing downstream said otherwise. At seed `1234` and size
  `(6, 4)` the symplectic residual `check(U)` was `1.4929600168627613`, against `6.32e-13` for the
  host draw at the same seed, while the *orthonormality* residual sat at `7.0e-16` — the point was
  on the Stiefel manifold instead. The host spellings were always correct, and no test covered a
  backend-taking one.

  This type now carries the backend-taking signatures itself. On a `CPU` they are the symplectic
  draw, and give a point bit-identical to the host spelling at the same seed. On a `GPU` they throw
  an `ArgumentError`: the draw is the symplectic SR decomposition `sr!`, a host factorization, so a
  device spelling would be a host draw and a transfer rather than the device-native draw
  `StiefelManifold` and `GrassmannManifold` get. Deciding that for the caller is what the refusal
  avoids.
- **A product or a sum of two of this package's own matrix types no longer raises an ambiguous
  `MethodError`.**
  `StiefelManifold`, `SymplecticStiefelManifold`, `StiefelProjection`, `SkewSymMatrix`,
  `SymmetricMatrix`, `AbstractTriangular`, `StiefelLieAlgHorMatrix` and the `Sfac` operator each
  carry a method that takes one of them beside an `AbstractMatrix`. Every pair of them is then a
  standoff between an `Owned ∘ AbstractMatrix` method and an `AbstractMatrix ∘ Owned` one, and for
  two owned operands neither of the two is more specific, so the call was ambiguous.
  `A * S`, `S * A`, `A * L`, `Y * S`, `S * Y`, `Y' * A` and `E + A` are the shortest witnesses, for
  `A::SkewSymMatrix`, `S::SymmetricMatrix`, `L::LowerTriangular`, `Y::StiefelManifold` and
  `E::StiefelProjection`; there were 52 such pairs across `*`, `+`, `hcat` and `vcat`, and all 52
  now have a method. `Test.detect_ambiguities(GeometricOptimizers)` reported 224 pairs in total and
  54 between two of this package's own methods at `a959d4b`, and reports 172 and 2 with this
  change. The two that remain are the `global_rep` pair recorded in
  `src/optimizers/named_tuple_wrapper.jl`: they intersect at a `GlobalSection` anchored on a
  manifold and carrying no lift, which the constructors cannot build.

  `src/ambiguities.jl` holds the new methods and states what each of them returns. Two rules cover
  all of them. Where an operand is one of the three types that wrap a dense array — the two
  manifolds and `StiefelProjection` — it is unwrapped and the other operand's method runs, so the
  answer is what that method gives for a plain array and nothing is materialized on its account.
  Where both operands compute, the right-hand one is materialized with `B * one(B)` or, for an
  `Sfac`, with `Matrix(B)`, and the result is dense — which is what `*` on two `SkewSymMatrix`,
  two `SymmetricMatrix`, two `AbstractTriangular` or two `Sfac` operands already returned.

  **`+` on a `SkewSymMatrix` and a `StiefelLieAlgHorMatrix` is the one pair that keeps a
  structure.** Both operands are skew-symmetric, so the sum is, and it comes back as a
  `SkewSymMatrix` rather than dense — consistent with the two existing methods for a pair of either
  type. It is built in the packed representation instead of going through
  `SkewSymMatrix(::AbstractMatrix)`, which halves a difference and so would widen an integer
  element type to a float one.

  `test/ambiguities.jl` asserts that the set of pairs between two of this package's own methods is
  empty, rather than that it has some size: a count goes stale the moment a method is added, and an
  empty set also catches the next pair somebody adds. It covers every product and sum of the types
  above against the dense answer. Of its 75 value assertions, 66 raise a `MethodError` on the
  pre-change source and 9 pass there — the 9 are the combinations that already had a method, and
  they pin behaviour rather than reproducing a defect.
- `C + A` for a `StiefelLieAlgHorMatrix` and a structured `A` no longer discards part of the result.
  `+(::StiefelLieAlgHorMatrix, ::AbstractMatrix)` built its destination with `copy(A)`, which keeps
  `A`'s type, and then wrote the lift's three blocks into it through `setindex!`. For
  `A::SymmetricMatrix` that `setindex!` symmetrizes, so the skew part of the lift was folded away
  and the sum came back **silently wrong** — as a `SymmetricMatrix`, differing from the dense sum by
  order 1 for random operands, in both operand orders. For a triangular or a `StiefelManifold` on
  the right the same writes raised a `CanonicalIndexError` instead. The destination is now allocated
  on the operand's backend, as `+(::SkewSymMatrix, ::AbstractMatrix)` already does, and its element
  type is promoted across both operands rather than taken from `A` alone. `SymmetricMatrix` joins
  the summand grid in `test/ambiguities.jl`, which is what pins it: the grid held only the three
  types whose pairs were ambiguous, and this pair is not one of them.
- `Y' * B` for two `StiefelManifold`s now dispatches when their storage types differ. The method
  bound one type parameter to both operands, storage array included, so a point held in a `Matrix`
  times one held in a `SubArray` — or in a device array — missed it and was left to the two generic
  methods, which both apply and neither of which is more specific: an ambiguous `MethodError`. This
  is the same whole-type-binding shape
  that `copyto!(::Manifold, ::Manifold)`, `copyto!(::GlobalSection, …)` and `assign!` on the
  triangulars are fixed for below in this section.
  The element type is not bound across the two operands either, for the same reason.
- `ensure_descent!` now uses `_dot(r, δ)` instead of `LinearAlgebra.dot(r, δ)` to test descent
  for BFGS, DFP, and Newton steps. Wherever the iterate carries a horizontal lift, the ambient `dot`
  computes the Frobenius product by scalar-indexing over the entire matrix: it throws `Scalar
  indexing is disallowed` on any GPU array (confirmed on Metal), is approximately 1221 times slower
  on the host (152.62 µs vs 0.125 µs at N=400), scales O(N²) instead of O(Nn), and disagrees with
  the correct intrinsic metric value. The disagreement is exactly a factor of 2 when both `r` and
  `δ` are `AbstractLieAlgHorMatrix` on a manifold, which cannot change the sign and is why the bug
  went undetected; for a `NetworkParameters` container with a lift leaf beside Euclidean ones it is
  a leaf-dependent factor strictly between 1 and 2 (measured between 1.28 and 1.71 over eight BFGS
  steps), which can select the other branch. Regression tests added with `JLArrays` to catch the
  scalar indexing, and a value assertion (`dot(B1, B2) ≈ 2 * _dot(B1, B2)`) to pin the documented
  factor of 2.
- `metric(::StiefelManifold{T}, Δ₁, Δ₂)` now preserves the element type `T` throughout its
  computation instead of silently promoting to `Float64`. The expression `tr(Δ₁' * (I - 0.5 *
  Y.A * Y.A') * Δ₂)` contained a bare `Float64` literal (`0.5`), so it returned `Float64` for a
  `StiefelManifold{Float32}` (inconsistent with the Grassmann manifold's `metric`, which correctly
  preserves `Float32`). On Metal hardware it failed with `Metal does not support Float64 values`.
  The expression is rewritten to `tr(Δ₁'Δ₂) - (T(1)/2)*tr((Δ₁'Y.A)*(Y.A'Δ₂))` to match the intrinsic
  geometry, and to avoid materializing an N×N matrix, reducing complexity from O(N²n) to
  O(Nn² + n³): 168.2 µs and 2 599 296 B become 3.7 µs and 576 B at N=400, n=3.
  `(T(1)/2)` and not `T(1//2)`: the latter throws `InexactError` for `T = Int`, a type the `rgrad`
  doctest already constructs a `StiefelManifold` of. Regression tests added to assert
  `metric(...) isa T` for `StiefelManifold`, and that an integer-eltype `StiefelManifold` does not
  throw.
- `rgrad(::GrassmannManifold, ∇L)` multiplies through the representative, `Y.A * (Y.A' * ∇L)`, as
  `rgrad(::StiefelManifold, ∇L)` already did. `Y'` is an `Adjoint{…, GrassmannManifold}` and this
  manifold defines no `*` that unwraps one, so the product reached
  `LinearAlgebra._generic_matmatmul_generic!`, which indexes elementwise through
  `getindex(::Manifold, ::Int, ::Int)`: the slow path on the host, and `Scalar indexing is
  disallowed` on a device. `rgrad` on a device-resident `GrassmannManifold` therefore could not run
  at all, independently of where its gradient lived. The two expressions are the same matrix by
  definition.
- `similar(::StiefelLieAlgHorMatrix)` and `similar(::GrassmannLieAlgHorMatrix)` now allocate on the
  backend their argument is on, through the `zeros(::Backend, …)` methods next to them, instead of
  calling the host `zeros`. A lift that lived on a device came back on the host, and because
  `AdamCache(x, g, δ)` builds its fourth block as `Δg = _similar(g)` and forwards to a method whose
  `AT <: GradientStorage{T}` binds `g`, `δ` and `Δg` to one type, that was a `MethodError` at
  `Optimizer(Adam(), network)` for any device-resident network and not a wrong number. Reported from
  the pendulum stage of `GMLDatasets`' revision harness on an RTX 4090 (`GMLDatasets#12`, run
  `20260903T125418Z_smoke`); the image stages of the same run kept their parameters in a host
  container and copied to the device inside the objective, which is why they were unaffected.
  `MomentumCache` and `GradientCache` have the same three- and four-argument shape and were fixed by
  the same change.
- `_similar(::Manifold)` draws its point on the manifold's own backend rather than on the host. This
  is the same defect on the state path: `AdamState` and `MomentumState` declare a single `OT` for `x`
  and `x̄`, and `x̄` is `_similar(x)`, so a device `x` with a host `x̄` did not satisfy it. It is the
  next thing the pendulum stage would have hit. `JLArrays` cannot materialize a QR factor as
  `typeof(A)(qr!(A).Q)`, which `global_section` and the device `rand(::GPU, …)` both do and `CUDA`
  implements, so this half is covered by the harness rather than by the test file.
- The *Linesearches for Optimizers* example now starts where the Newton direction descends. Its
  starting point `(0, 0.1, 0.2)` sat where every diagonal entry of the Hessian is about `-6`, so
  `p = -H⁻¹∇f` pointed uphill: the plotted `fˡˢ` was concave with `(fˡˢ)'(0) = +6.45`, and the
  quadratic drawn beside it was fitted through the *left* end of the bracket, which the ascent
  direction placed at `α = -2.55`. The example starts at `(0.9, 1, 1.1)` instead — past the
  inflection point of `f` — reads the bracket's right end, and asserts the descent test. It is the
  page that was wrong and not the package: inside a solve `ensure_descent!` substitutes the
  steepest-descent direction, and `SimpleSolvers.Quadratic` reports `LINESEARCH_NO_DESCENT` on such
  a direction without taking a trial step. A new warning on the page says both. Reported as
  JuliaGNI/SimpleSolvers.jl#106.
- The same example prints the objective value on either side of the step again. `sum∘f(x)` parses
  as `sum ∘ f(x)`, so both blocks rendered a `ComposedFunction` over the *vector* `f(x)` rather than
  a number; they are parenthesised.
- The same page states the sign of the Newton direction correctly. Its opening formula dropped the
  minus, and the prose above it called the direction the gradient multiplied by a Hessian — both
  name an *ascent* direction, on the page that explains why the direction has to descend. The
  Hessian's own definition beneath them also lost its fraction bar.
- A `Newton` optimizer no longer fails when its gradient is wrapped. `NewtonOptimizerState`'s
  `update!` obtained the objective by reading the gradient's `F` field, which only the three concrete
  `SimpleSolvers.Gradient` subtypes have — so any wrapper threw a `FieldError` on the first step.
  That hit an observed `Newton` on the default path and a caller-supplied `RiemannianGradient`
  before that; the objective is now requested through an accessor that unwraps. An observed `Newton`
  also reports its own `:objective` and `:retraction_application` phases, which it previously
  reported not at all.
- Repaired the documentation build, which was failing on `main`. The theme-specific TikZ figures are
  generated from tracked sources and deliberately not committed, so the workflow now installs the
  TeX toolchain and builds them before Documenter checks links; two malformed cross-references, in
  `BFGSCache` and in the Cayley retraction docstring, are also fixed.
- `copyto!` and `assign!` on structured matrices now transfer their storage arrays through `copyto!`
  rather than through a broadcast (`.=`). A device array with no `BroadcastStyle` rule combining it
  with a host `Array` accepts a direct `copyto!` from the host but rejects that broadcast. Host-to-device
  transfers of this package's structured types therefore failed on real device hardware (confirmed on
  Metal), while the same transfer of a plain host array worked — a backwards outcome for a package
  whose whole point is those types. Fixed in `SkewSymMatrix`, `SymmetricMatrix`, `LowerTriangular`,
  `UpperTriangular`, and `Manifold` instances; the generic `AbstractArray` fallback in
  `StiefelLieAlgHorMatrix` and its forward to `copyto!` on the components transitively fixed the
  horizontal-lift transfer too. A second, independent bug in `Manifold.copyto!` was found and fixed
  in the same audit: its signature bound the *whole* concrete type including storage array type, so
  host-to-device calls never dispatched to it at all but fell through to the broken `setindex!` path
  regardless; the method now uses a runtime same-manifold-species check, so transfers between different
  storage types (e.g. host `Array` and device `MtlMatrix`) now reach the correct path while still
  rejecting transfers between incompatible manifold types. `assign!` was extended to the same fixes
  by explicit decision. The regressions are covered by a new `test/device_copyto.jl`, which uses a
  small CPU-only stand-in type that reproduces the device broadcast mechanism on the host.
- `assign!` and `copyto!` now reject a mismatched pair instead of writing part of the destination.
  A broadcast checks the shapes; `copyto!` writes any destination at least as long as its source, so
  the swap above needed that check restored at each site. Every structured type asserts its `n` (or
  its size, for `Manifold`), and so does the generic `AbstractArray` fallback, which the horizontal
  lifts reach once per block: `assign!` between two `StiefelLieAlgHorMatrix` of different `N` used to
  overwrite the leading entries of the `B` block and leave the rest stale, because `n` alone does not
  fix the block shapes.
- `assign!` on `LowerTriangular` and `UpperTriangular` carried the same whole-type-binding defect as
  `Manifold.copyto!`: it bound one type parameter to both arguments, so a host and a device copy of
  the same triangular type never reached it and fell through to the `AbstractArray` fallback. It now
  takes two independent `AbstractTriangular` arguments and forwards to `copyto!`. That method in turn
  rejects a source of the other species: it constrains both arguments only to `AbstractTriangular`,
  which is what lets a host and a device copy meet there, and so it previously accepted an
  `UpperTriangular` source for a `LowerTriangular` destination and copied its storage into the
  opposite triangle without complaint.
- `mul!(C, ::SymmetricMatrix, B)` and `mul!(c, ::SymmetricMatrix, b)` return their destination.
  Both ended on the kernel launch and so returned `nothing`, against `LinearAlgebra`'s contract.
  They are the only three-argument `mul!` methods the package defines. This is the same class as
  the scalar `mul!` bug of issue #17, whose regression file now covers the three-argument forms too:
  there, a wrong return value stayed hidden until a caller used it, and a `StiefelLieAlgHorMatrix`
  then degraded into a plain `Matrix`.
- `copyto!` on `SkewSymMatrix`, `SymmetricMatrix`, `LowerTriangular` and `UpperTriangular` returns
  its destination. All four returned `nothing`, against the same contract — the one the comment
  above `copyto!(::Manifold, ::Manifold)` states outright, and which the `Manifold` and
  horizontal-lift methods already kept.
- `A * b` returns a vector for `SkewSymMatrix`, `LowerTriangular` and `UpperTriangular`. All three
  passed the vector through the matrix–matrix path as a single column and returned that path's
  `n × 1` `Matrix`. Comparing against the dense product does not catch this, which is why the
  existing triangular test passed with the defect in place: `promote_shape` accepts a trailing
  singleton dimension, so the difference against an `n`-vector is well defined and zero.
  `SymmetricMatrix`, which has a vector kernel of its own, was already correct.
- `copyto!` on a `GlobalSection` no longer binds both of its arguments to one type parameter. As
  with `Manifold.copyto!` above, the parameter binds the whole type including the storage array, so
  a host-backed and a device-backed section are already different concrete types and there was no
  method for the pair at all — and because `GlobalSection` is not an `AbstractArray`, there was no
  fallback either, making it a `MethodError` rather than a silent wrong answer. All five methods are
  fixed: section to section, for a manifold anchor and for a Euclidean one; a bare point or
  parameter array into a section; and a section into a bare array. The lift type is now bound to an
  array in the manifold methods, which is what keeps them disjoint from the `λ === nothing` ones —
  closing a pre-existing ambiguity between two of them, and routing a manifold whose
  `global_section` falls through to the `AbstractVecOrMat` default to the method that copies only
  the anchor.
- `SkewSymMatrix` and `SymmetricMatrix` project an integer matrix into `float(T)` rather than into
  `Float64` for `Int64` and `Float32` for everything else. The old rule was
  `Float = T == Int64 ? Float64 : Float32`, so `Int128` and `BigInt` landed in a `Float32` along
  with the narrow types. `Float32` carries 24 mantissa bits, so it represents no integer type wider
  than that exactly. `float` is the function that answers "the float type this integer widens to":
  `Float64` for every fixed-width integer and `BigFloat` for a `BigInt`. **This changes the result
  for every integer type other than `Int64` — `Int8`, `Int16`, `Int32`, `Bool` and the five
  unsigned types go from `Float32` to `Float64`, `Int128` from `Float32` to `Float64`, and `BigInt`
  from `Float32` to `BigFloat`.** The tests cover each of these types. That is the behaviour `float`
  defines; the two docstrings promise only
  `SkewSymMatrix{<:AbstractFloat}`, so neither pinned the width, and nothing in this package or in
  `GeometricMachineLearning` constructs either type from an integer matrix that is not `Int64`.
- The docstrings of `SkewSymMatrix(::AbstractMatrix)` and `SymmetricMatrix(::AbstractMatrix)` spell
  "projection" correctly, and the code fence in the second one opens with three backticks, so the
  example inside it renders as code rather than as prose.
- `Newton` rejects a `Manifold` solution and a parameter set with a message that names the method
  and the restriction, instead of failing with whichever internal operation happened to give way
  first. Both shapes already failed at `Optimizer` construction, but a bare manifold died inside
  `similar` — "The function `similar` does not make sense in this context" — and a parameter set
  raised a `MethodError` on `NewtonOptimizerCache`; neither message mentioned `Newton`, and
  `Newton`'s docstring stated no restriction, so the omission read as generality. `Newton` builds
  the exact Hessian: a `Manifold` has no Riemannian Hessian to build, and for a parameter set the
  Hessian is not built over the flattening. The message says that and points at `BFGS` and `DFP`,
  which take an `AbstractVector`, a parameter set and a bare `Manifold` alike. The check is written
  on `OptimizerCache` rather than on `Hessian(::Newton, …)` because `_optimizer` calls the former
  first, and repeated on `OptimizerState`, which is exported and is the first thing the documented
  `solve!(x, OptimizerState(method, x), opt)` pattern evaluates. It dispatches on `Manifold` and not
  on the two concrete manifolds, since what rules `Newton` out is a property of every manifold here.
- The comment on the lift testset in `test/device_orthonormalization.jl` names where a retraction of
  a device-backed point is covered. It said `StiefelProjection` "defines `getindex` and no `*`", and
  that `geodesic(Y, Δ)` and `cayley(Y, Δ)` "do not complete on a device yet". Both stopped holding
  with the five `*` methods on `StiefelProjection`: `test/device_multiply.jl` runs `geodesic` end to
  end on a device-backed point, and pins where `cayley` stops on `JLArrays`, which supplies no `lu`.
  The comment points there instead. On `Metal`, which supplies one, both complete — measured at
  `check = 1.8e-7` for each.

### Changed

- **`cayley(::AbstractLieAlgHorMatrix)` no longer multiplies two dense ``N\times{}N`` matrices.**
  It evaluated ``(\mathbb{I} + \frac{1}{2}B'C(B'')^T)(\mathbb{I} + \frac{1}{2}\bar{B})``, with
  ``C = (\mathbb{I}_{2n} - \frac{1}{2}(B'')^TB')^{-1}`` and ``B'``, ``B''`` the ``N\times{}2n``
  factors of `lift_factors`: both factors of that product are of the ambient dimension, so the
  multiplication alone was ``O(N^3)``. It evaluates ``\mathbb{I} + B'C(B'')^T`` now, which is the
  same matrix.

  Two steps get there from the definition
  ``\mathrm{Cayley}(\bar{B}) = (\mathbb{I} - \frac{1}{2}\bar{B})^{-1}(\mathbb{I} + \frac{1}{2}\bar{B})``.
  Splitting ``\mathbb{I} + \frac{1}{2}\bar{B} = (\mathbb{I} - \frac{1}{2}\bar{B}) + \bar{B}``
  cancels the right factor, and the ``2n\times{}2n`` matrix the Woodbury form then leaves,
  ``\mathbb{I}_{2n} + \frac{1}{2}C(B'')^TB'``, is ``C`` itself — because ``C`` inverts
  ``\mathbb{I}_{2n} - \frac{1}{2}(B'')^TB'``. Nothing larger than ``N\times{}2n`` enters a product
  afterwards.

  Medians per call, `Float64`, ``n = 3``, from `scripts/cayley_regrouping_cost.jl` on a cold
  process, with `geodesic` beside them because it is the same retraction family at the same sizes:

  | ``N`` | before | after | ratio | ratio, five runs | `geodesic` | before [B] | after [B] |
  |--:|--:|--:|--:|--:|--:|--:|--:|
  | 50 | 2.23e-5 s | 7.48e-6 s | 3.0 | 2.2–3.0 | 9.15e-6 s | 129 760 | 84 464 |
  | 100 | 6.49e-5 s | 1.60e-5 s | 4.1 | 4.1–4.5 | 1.81e-5 s | 457 344 | 284 896 |
  | 200 | 3.69e-4 s | 5.34e-5 s | 6.9 | 4.7–7.3 | 5.40e-5 s | 1 726 000 | 1 054 352 |
  | 400 | 2.72e-3 s | 1.97e-4 s | 13.8 | 13.5–14.9 | 1.98e-4 s | 6 641 744 | 4 021 424 |

  **The script pins BLAS to one thread, and the ratio means nothing without that.** The ``O(N^3)``
  product the old grouping makes is a square `gemm`, which parallelizes almost perfectly; the
  ``O(N^2n)`` products that replace it are skinny and do not. Multithreaded BLAS therefore hides
  most of the improvement, by an amount set by what else the machine is doing. The same script on
  the same code at ``N = 200`` has returned **2.1, 3.3 and 756** on twelve threads. Pinned to one
  it reproduces to about 10% whether the host is idle or running twelve other Julia processes,
  which is what the fifth column above is measured over. One thread measures the arithmetic, and
  the arithmetic is what the grouping changed.

  The rows are `StiefelLieAlgHorMatrix`'s; the Grassmann rows agree within the same spread at
  ``N \ge 100`` and are noisier at ``N = 50``, where one call is a few microseconds. At
  ``N = 400`` the old grouping cost **13.7 times** `geodesic` and the new one costs the same to
  within 1%.

  **No exponent is fitted to that column, and none should be.** Read the ``O(N^3)`` off the
  expression instead. The costs are still below their asymptotic slope at ``N \le 400``, because
  allocation dominates the small sizes; and a slope fitted to four points on one host with one
  BLAS configuration would describe the host.

  **The result is still the ``N\times{}N`` retraction of the lift, so ``O(N^2n)`` is the floor and
  the regrouping reaches it.** The cost does not stop depending on ``N``; the ``O(N^3)`` term goes.

  `test/retractions/retractions.jl` gains *the Cayley retraction of a lift is the Cayley transform
  of the lift*, which asserts the returned matrix against
  ``(\mathbb{I} - \frac{1}{2}\bar{B})^{-1}(\mathbb{I} + \frac{1}{2}\bar{B})`` on the dense lift, for
  both lift types and on a complex element type as well. **It passes on the source before this
  change, because the regrouping is an identity** — it guards the change rather than reproducing a
  defect.

  It is not redundant either, and the slip that shows why is not the one an earlier draft of this
  entry named. **A sign slip in ``C`` does reach the retraction assertions**, on 190 of the 1260
  shape-and-seed combinations those assertions cover — barely, at a `check` residual of 2e-5
  against a `MANIFOLD_TOLERANCE` of 1e-5 where the correct grouping sits at 4e-7, but reliably
  enough that the suite goes red. **``(B'')^T`` spelt `transpose` instead of `adjoint` reaches them
  on none of the 1260**: the two are one expression on the real `Float32` points the suite runs,
  and only the new testset's complex rows separate them. That slip is the live one — `lift_factors`
  carries a comment about exactly this distinction, and PR #98 was the nine sites where it had gone
  the other way.

- **`lift_factors` builds its two factors block by block instead of out of nested `vcat`s and
  `hcat`s, and both retractions add into an identity instead of forming `𝕀 + X`.** Four changes,
  all to the same expression and all in the same direction — the numbers they are worth are in the
  `RetractionWorkspace` entry under *Added*, whose second column is this change alone.

  `lift_factors` assembled ``B'`` as `hcat(vcat(½A, B), E)` and ``(B'')^T`` as an `hcat` of two
  `vcat`s, so each factor cost a chain of intermediate matrices — two blocks into a `vcat`, two of
  those into an `hcat` — before the factor itself existed. It allocates the two factors once now,
  zeroed, and writes the blocks the formula names into them; the two zero blocks are never written
  at all, and `StiefelProjection` is no longer built, because the block it supplied is the
  ``n\times{}n`` identity that is already in hand. ``(B'')^T`` is the matrix that is built and
  ``B''`` is returned as its adjoint, exactly as before: every caller consumes it as ``(B'')^T`` and
  the two cancel.

  `cayley` and `geodesic` both ended in ``\mathbb{I} + X`` with ``X`` the product of the factors.
  The identity has to be built either way, so they write ``X`` into it with the five-argument
  `mul!` — which makes the product's own destination the answer instead of one more ``N\times{}N``
  temporary. `cayley` forms ``\mathbb{I}_{2n} - \frac{1}{2}(B'')^TB'`` the same way, in place of a
  product, a scaling and a subtraction; and the ``2n\times{}2n`` identity it needs for that was
  assembled as `hcat(vcat(𝕀, 𝕆), vcat(𝕆, 𝕀))` from an ``n\times{}n`` identity and an
  ``n\times{}n`` zero block, where `unit_matrix(backend, T, 2n)` is the same matrix in one call.

  The two `cayley` methods now share one body, `GeometricOptimizers._cayley_matrix`. They differ
  only in the manifold type the result is wrapped in, and `manifold_type` is deliberately not used
  for that: each method carries its own docstring and the manual links to both by signature.

  **There is a compile-time cost and it is worth naming.** The four `@views` broadcasts inline
  fully, so `lift_factors` grows from 102 optimised IR statements to 3 050. Nothing about inference
  regressed — the return type is still
  `Tuple{Matrix{Float64}, Adjoint{Float64, Matrix{Float64}}}`, `lift_factors!` measures 128 bytes,
  and `cayley` went the other way, from 33 `Any`-typed SSA values to one.

  **Nothing about the arithmetic changed, and the tests say so bitwise.** Every product is the same
  product in the same order, so `test/flat_buffer_allocations.jl` asserts `==` and not `≈` between
  the workspace path and the allocating one — `≈` would pass on a swapped block.

  **The one thing a block-by-block rewrite of `lift_factors` could get wrong was already pinned.**
  Its upper-right block is ``-B^T`` spelt `transpose` and not `adjoint`, which is one expression on
  a real element type and two on a complex one — and
  `test/retractions/retractions.jl`'s *the lift factorisation reproduces the lift on a complex
  element type* asserts ``B'(B'')^T = \bar{B}`` on `ComplexF64` lifts of both kinds. It passes. The
  Cayley retraction is pinned against its definition on complex lifts in the same file; the geodesic
  is pinned through `check` on the retracted point rather than against `exp`, at every
  ``3 \le N \le 5`` and ``1 \le n \le N``.

- **`unit_matrix` and `StiefelProjection` have host arms, so a `CPU` no longer pays for the device
  machinery.** Both went through `KernelAbstractions.zeros` and then started a kernel to write a
  diagonal, on every backend. `unit_matrix(::CPU, T, n)` is `Matrix{T}(I, n, n)` and
  `StiefelProjection(::CPU, T, N, n)` forwards to the existing host constructor, which returns the
  same `Matrix{T}` the backend arm returns there — so nothing about either result changes.

  `StiefelProjection`'s host constructor and the comment arguing for it have been in
  `src/special_matrices/stiefel_projection.jl` since the type was written, and **no caller in the
  package ever reached it**: every one names a backend, through `get_backend` on an array or on a
  horizontal lift. The measurement behind both arms is `scripts/host_allocation_cost.jl` —
  `KernelAbstractions.zeros` on a `CPU` writes the zeros itself rather than taking a page the
  operating system has already zeroed — and the launch then costs three
  `KernelAbstractions.CompilerMetadata` allocations per call whatever `n` is. Confirmed on Metal
  that neither arm is taken there: `unit_matrix(MetalBackend(), Float32, 4)` and
  `StiefelProjection(MetalBackend(), Float32, 6, 2)` both still return `MtlMatrix`.

- **`SkewSymMatrix` has a `mul!`**, the shape `mul!(C, ::SymmetricMatrix, ::AbstractMatrix)` already
  had, and `*` is written on it. The kernel was reachable only through `*`, which allocates its own
  destination, so a caller who already had a destination allocated a second one and copied into it.
  That caller is the retraction workspace, which needs the dense form of a lift's ``A`` block
  written into a buffer it owns. Confirmed on Metal: the device result matches the host's entry for
  entry.

  One new external ambiguity comes with it, against
  `ArrayLayouts.mul!(dest, A, B::LayoutMatrix)`. The `SymmetricMatrix` counterpart has that exact
  pair and nothing else, a witness needs an `ArrayLayouts.LayoutMatrix` right operand, and nothing
  in this ecosystem supplies one. The own-vs-own set `test/ambiguities.jl` asserts on is unchanged.

- **The symplectic Stiefel `metric` evaluates in the ``2n\times{}2n`` factors, and inverts
  ``U^TU`` once.** It wrote the expression as its definition reads it, around the dense
  ``2N\times{}2N`` middle factor ``\mathbb{J}^TUPU^T\mathbb{J}`` with ``P = (U^TU)^{-1}``. Forming
  that factor is ``O(N^3)`` — the last of its four products multiplies two matrices of the ambient
  dimension — to reach a single number, on every step the optimizer takes. Multiplying it out first
  gives

  ``g_U(\Delta_1,\Delta_2) = \mathrm{tr}(P(\Delta_1^T\Delta_2 - \frac{1}{2}(\Delta_1^T\mathbb{J}^TU)P(U^T\mathbb{J}\Delta_2)))``,

  three ``2n\times{}2n`` matrices under one trace. No product has two factors of the ambient
  dimension any more; the largest is ``\mathbb{J}^TU``, and it is formed once. ``P`` is inverted
  once rather than twice. And **the ``2N\times{}2N`` identity is not built at all** — so the
  `unit_matrix(J)` call that replaced `LinearAlgebra.I` here has no subtraction left to serve and
  is gone with it. The rule it stood for is unchanged and still documented on `unit_matrix`, which
  keeps its other call sites; nothing else in this file built an identity.

  **``\mathbb{J}`` itself is still assembled dense, and it is now almost all of what a call
  allocates.** `_poisson_tensor` builds a ``2N\times{}2N`` matrix on every call: 32% of the bytes
  at ``2N = 20`` and **93% at ``2N = 160``** — 213 072 B of 228 080 B. That was true before this
  change too and was invisible behind the middle factor. It is the obvious next step and is out of
  scope here; nothing else in the expression is now larger than ``2N\times{}2n``.

  Medians per call, `Float64`, ``2n = 6``, from `scripts/symplectic_metric_cost.jl` on a cold
  process:

  | ``2N`` | before | after | ratio | ratio, five runs | before [B] | after [B] |
  |--:|--:|--:|--:|--:|--:|--:|
  | 20 | 5.44e-6 s | 1.76e-6 s | 3.1 | 2.6–3.1 | 34 144 | 11 456 |
  | 40 | 9.71e-6 s | 2.66e-6 s | 3.7 | 3.6–3.7 | 101 792 | 23 232 |
  | 80 | 4.01e-5 s | 5.96e-6 s | 6.7 | 3.0–7.3 | 415 520 | 76 528 |
  | 160 | 2.54e-4 s | 1.82e-5 s | 13.9 | 11.5–14.2 | 1 313 408 | 228 080 |

  BLAS is pinned to one thread here for the reason the `cayley` entry above gives; on twelve
  threads the ``2N = 160`` ratio has come back as 2.0, as 2.6 and as 3.4 from the same code.

  **``U^T\mathbb{J}`` is not formed.** It is the adjoint of ``\mathbb{J}^TU`` entry for entry,
  conjugation included — asserted bitwise equal on `Float64` and on `ComplexF64` — so forming both
  would spend one of the two ``O(N^2n)`` products this expression has left on a matrix already in
  hand. That is worth 1.1x to 1.7x on top of the regrouping, and it is where four of the eight byte
  figures above come from.

  `test/manifolds/symplectic_stiefel_manifold.jl` gains *the metric is the ``2N \times 2N``
  expression it is a regrouping of*, which writes that expression out and asserts the two agree.
  **It also passes before this change, for the same reason as above.** Unlike the `cayley` one it
  is a tightening and not the only guard: three plausible slips in the regrouping — a dropped
  ``\frac{1}{2}``, ``\mathbb{J}`` for ``\mathbb{J}^T``, and a dropped ``P`` — are each caught by
  *the metric is the one `rgrad` is taken against* as well. That testset runs at a tolerance which
  grows to `1e-4` with the size; this one runs at `isapprox`'s default `rtol` of `1.49e-8`.

  **`1.49e-8` and not machine precision, and the comment above the testset now says so and says
  why.** The relative residual tracks the conditioning of ``U^TU``, which the SR decomposition
  leaves unbounded. Over 2000 draws at ``10\times{}6`` the median is 9.1e-15, the tail reaches
  6.1e-7, `cond(UᵀU)` reaches 3.1e18, and the two correlate at 0.74 in ``\log_{10}``. **Four of
  those 2000 draws exceed the tolerance.** The fixed seed at the head of that file is what keeps
  the testset green — which is the convention its own header states for every assertion in it — so
  a later change that re-rolls these draws can turn this red without the regrouping being wrong.

- **Every import in the module file is explicit, and each name comes from the module that owns
  it.** Three `using` statements brought a whole package in where every other import beside them
  named what it took: `KernelAbstractions` for `@index`, `@kernel`, `CPU` and `GPU`, `Printf` for
  `@printf`, and `Random` for `AbstractRNG`, `rand!` and `randn!`. That is eight names, and
  `ExplicitImports.print_explicit_imports` counts **eleven**: the three module names themselves are
  in the list too, because the module reads them as bindings and not only as namespaces. All three
  are kept for that reason, and two of them earn it twice over — `KernelAbstractions.allocate` and
  `Random.default_rng` are among 107 and 54 qualified uses elsewhere under `src/`, where `Printf`
  is never once used qualified.

  Two names were taken from a package that does not own them. `AbstractSolverState` is
  `GeometricBase`' and was imported from `SimpleSolvers`; it joins the `using GeometricBase` line
  two above, which already took three of its neighbours. `l2norm` is `GeometricBase.Utils`' and was
  `import`ed from `SimpleSolvers` in order to be extended here. It is `import`ed from
  `GeometricBase.Utils` now.

  **`SimpleSolvers` does not re-export either name — it imports both, and exports neither.**
  Measured: `:AbstractSolverState in names(SimpleSolvers)` and `:l2norm in names(SimpleSolvers)`
  are both `false`, `Base.ispublic(SimpleSolvers, :l2norm)` is `false`, and `SimpleSolvers.jl`
  writes `import GeometricBase.Utils: L2norm, l2norm`. So the old spelling reached a binding that
  package had not published at all, and Julia says so itself:
  `AbstractSolverState is defined in GeometricBase and is not public in SimpleSolvers`. That makes
  the case for this change stronger than a re-export would have.

  Both bindings are the same object either way —
  `GeometricBase.AbstractSolverState === SimpleSolvers.AbstractSolverState`, and likewise for
  `l2norm` — so no method this package defines or calls moves. `l2norm` has no binding in
  `GeometricBase` itself, only in the `Utils` submodule, so `import GeometricBase: l2norm` would
  fail; the submodule is not a stylistic choice but the only spelling that resolves.

  No explicit import in the module file is stale: every name taken is used. `fatou lint`'s
  `unused-import` findings there remain the known false positive.

- **A comment pass over `src/` and `test/`, with nothing behavioural in it.** Two lines in this
  change alter what the package resolves or runs, and both are recorded above: the `[compat] Test`
  bound, and the `Aqua.test_deps_compat` call that gates it. Nothing below changes a result.

  - Two `TODO`s asked for `rand` to default its rng when none is given. The method directly below
    each one does exactly that — `rand(Random.default_rng(), type, n)` — so both are done, and both
    are deleted along with the `prbabaly` in them (`skew_symmetric.jl`, `symmetric.jl`).
  - The comment above `include("utils.jl")` said `OptimizerSolution` is defined there and should
    probably move to a file of its own. It is in `optimizer_solution.jl`, in a file of its own.
    Deleted rather than corrected: what it asked for has happened.
  - Typos: `referes` in both `stiefel_projection.jl` docstrings, `sutype` in `abstract_manifold.jl`,
    and `The struct two fields` in both triangulars.
  - Three `T(0.0)` in the lifts' `getindex` are `zero(T)`. The value is unchanged — they were
    already converted through `T` — and `zero(T)` is the idiom the rest of the package uses.
  - `test/special_matrices/skew_symmetric.jl` narrated how a typo in an uncalled helper had
    survived. The lesson is kept in the present tense, where it applies to the next helper as well;
    the account of the one it came from belongs here.
  - `test/runtests.jl`'s `Manifold Optimizers` label was one space short of the 29 every other
    label uses, so its column did not line up. The `Aqua` label moved for a different reason: it
    read `Aqua: no type piracy`, which this change made false by adding a second check to the file
    it includes. It reads `Aqua: piracy and compat` now, in the same 29 columns.
  - `test/lie_algebras/stiefel_lie_algebra_horizontal.jl` never did `using Test`. It runs under
    `@safetestset`, which supplies it, so the suite passed; run on its own the file raised
    ``UndefVarError: `@test` not defined in `Main` ``.

- **`check` and `rgrad` of a `SymplecticStiefelManifold` run wherever the point is, and `metric`
  does too wherever the backend supplies an `lu`.** All three were host-only, each failing
  differently and none of them saying so — `Scalar indexing is disallowed` from two frames down,
  which names neither the manifold nor the call. Two causes, both of them accidents rather than
  anything about the geometry:

  - **The Poisson tensor was built on the host** by `_poisson_tensor(T, n2)`, then multiplied
    straight into a device-backed point. A host matrix against a device one reaches the generic
    product, which scalar-indexes. It now takes the point and builds the tensor for the point's own
    backend, with a kernel that writes the two off-diagonal blocks — the same shape `unit_matrix`
    and `write_ones_kernel!` already have, and for the same reason. The host spelling is unchanged
    and still a plain loop, because the common case must not pay for the device machinery.
  - **The adjoint of a point had no `*` of its own**, so `U'` carried its wrapper into
    `LinearAlgebra`'s generic product. This is where all three operations go: `rgrad` and `metric`
    form `U'U`, `metric` also forms `J'U·inv(U'U)·U'J`, and `check` *is* `U'JU`.
    `StiefelManifold` has had the counterpart since it was written; this type never did, and that
    is what made its whole surface host-only. Both sides are now covered, since `metric` puts the
    adjoint on the right of a product as well as on the left. Two further methods take a row vector
    on the left, exactly as `StiefelProjection` needed: `LinearAlgebra` carries its own
    `*(::Adjoint{<:Any, <:AbstractVector}, ::AbstractMatrix)` and the `Transpose` counterpart, each
    narrower in the left argument than the mirror and wider in the right, so neither wins and
    `v' * U'` would otherwise raise an ambiguity. `v' * U` against a bare point raises the same one
    and has since this type was written, as `v' * Y` does for `StiefelManifold`; that is one type
    over and is not settled here.
  - A third, smaller one, in the same function: `metric` built its identity with `LinearAlgebra.I`,
    and `X - I` reaches a kernel-backed method only on the array types `GPUArrays` covers. It now
    goes through `unit_matrix`, as every other identity in this package does. The difference is
    invisible on `Metal` and `CUDA` and is the whole answer on a `KernelAbstractions` backend that
    is neither.

  Measured on an M4 Max through `Metal` in `Float32` under `allowscalar(false)`, on a `6 × 4` point
  moved from the host: `check` gives 1.219e-6 against the host's 1.205e-6, `rgrad` returns an
  `MtlMatrix` agreeing with the host to 1.5e-6, and `metric` returns 9.57047 — the host value to
  every digit printed.

  **`global_section` stays host-only, and now says so instead of failing inside `sr!`.** Its
  completion is orthogonalized by the symplectic SR decomposition, which is a host factorization:
  `_rand_symplectic_stiefel` calls `Matrix` on its factor. A device spelling would be a host
  computation with two transfers around it, which is a different operation from the device-native
  section `global_section(::StiefelManifold)` gives. A device-backed point is refused with an
  `ArgumentError` naming the reason and the way out — the same answer
  `rand(::GPU, ::Type{<:SymplecticStiefelManifold}, …)` already gave, and for the same reason.
- Eighteen tie-breakers join `src/ambiguities.jl` and `manifolds/symplectic_stiefel_manifold.jl`,
  because an adjoint that multiplies against a bare `AbstractMatrix` on either side meets every
  other owned type twice over. Rule 1 throughout: the adjoint of a point is an ordinary array
  transposed, so it unwraps. Three of the eighteen pair the adjoint with `StiefelProjection` and the
  two triangulars, which is the entry above meeting this one: both types gained a `*` against a bare
  `AbstractMatrix` there, so each of them is the other operand of a standoff here.

  **Two of them carry two independent type-parameter sets, which is the case the file's own binding
  rule is about.** `*(::Adjoint{Symplectic}, ::AbstractMatrix)` binds its element type from the
  *left* operand and `*(::AbstractMatrix, ::Adjoint{Symplectic})` from the *right*, so nothing in
  their overlap makes the two element types equal. A tie-breaker with one shared `T` separates only
  the part where they happen to agree, and leaves a product of two symplectic adjoints of differing
  element type ambiguous.

  `test/ambiguities.jl` gains `U'` in both of its operand lists, so the sweep that checks every
  tie-breaker against the dense product covers these eighteen. `detect_ambiguities` shows a pair is
  separated; only the sweep shows the right answer comes back, and a tie-breaker that dropped a
  `.parent` would compile and resolve.
- **The two `AbstractTriangular`s and `StiefelProjection` multiply without scalar indexing, so a
  geodesic retraction of a device-backed point now runs end to end.** Both families reached the
  generic `AbstractMatrix` product, which asks its argument for one entry at a time — and a device
  array serves no such request. `geodesic(Y, Δ)` and `cayley(Y, Δ)` finish with `expB * E` and
  `cayleyB * E`: `E` is `StiefelProjection(B)` of the horizontal lift, and the exponential and the
  Cayley transform of a lift are themselves `Manifold`s. So both operands are already on the point's
  backend, and only the wrapper put the product on the host path.

  `StiefelProjection` holds an ordinary array, so its three new `*` methods unwrap it and nothing
  more — the same thing its `+` has always done. Two further methods take a row vector on the left.
  `LinearAlgebra` carries its own `*(::Adjoint{<:Any, <:AbstractVector}, ::AbstractMatrix)` and the
  `Transpose` counterpart, each narrower in the left argument than `*(::AbstractMatrix,
  ::StiefelProjection)` and wider in the right, so neither wins and `v' * E` would otherwise raise
  an ambiguity — a shape that worked before the projection had a `*` at all.

  The triangulars compute, so they get kernels: `lo_mat_mul_kernel!` and `up_mat_mul_kernel!` read
  the packed storage vector directly. Those two were **deleted as dead code in #91**, which was
  correct at the time — nothing called them — and is what made this a standing gap rather than a
  latent one. They are back with the caller they were always missing.

  **The host neither gains nor loses much, and the arithmetic that suggests it should is
  misleading.** The packed vector holds `n(n-1)/2` entries where the generic path reads `n²`, the
  other `n(n+1)/2` being zeros `getindex` manufactures — which predicts roughly a factor of two and
  is not what happens. Measured against the exact path the new method shadows, reached with
  `invoke(*, Tuple{AbstractMatrix, AbstractMatrix}, A, B)` so that the baseline is that method and
  not a reimplementation of it, in a cold process, median of 201 samples up to `n = 32` and 31
  above it. A sample is not one call: `time_ns` ticks at about 42 ns here and an `n = 6` product is
  three of those ticks, so the script folds enough calls into each sample to put the clock below
  the noise. Below are the medians of three cold runs, and the script is
  `scripts/triangular_multiply_cost.jl`:

  | | `n = 6` | `n = 32` | `n = 128` | `n = 512` |
  |:--|--:|--:|--:|--:|
  | `LowerTriangular`, kernel ÷ generic | **0.76x** | 1.72x | 1.55x | 1.25x |
  | `UpperTriangular`, kernel ÷ generic | **0.88x** | 1.18x | 1.30x | 1.02x |

  Non-monotone, and at `n = 6` — the size the retraction tests use — both products are *slower*
  than the path they shadow, because the kernel launch costs a fixed overhead that a six-by-six
  product cannot amortize. Read the two small-`n` columns as ranges: across those three runs
  `n = 6` spans 0.74–0.82 and 0.85–0.94, and `n = 32` spans 1.56–1.73 and 1.18–1.20. The large
  sizes are stable to the second digit. The device support is what this change buys; the host is
  a wash.

  The launch also costs 128 B at `n = 6`, 32 and 128, and 144 B at `n = 512` — the kernel column
  minus the generic one, reproducible across all three runs.

  `*(::AbstractMatrix, ::AbstractTriangular)` is `(A' * B')'`. For a **real** element type that
  goes through the same kernels, because `adjoint` on one of these is then a type swap onto the
  same storage; the swap is bound to `Real`, so a complex element type falls through to
  `LinearAlgebra`'s lazy `Adjoint` and that product stays on the generic path. The real result is
  an `Adjoint` around the device array rather than a bare one, which is what
  `*(::AbstractMatrix, ::SkewSymMatrix)` has always returned.

  **On real hardware both retractions complete.** Measured on an M4 Max through `Metal` in
  `Float32` under `allowscalar(false)`: `check(geodesic(Y, Δ/100))` = 1.6e-7 and
  `check(cayley(Y, Δ/100))` = 2.3e-7, on a point drawn with `rand(MetalBackend(), StiefelManifold,
  6, 3)`; both triangular products agree with their dense counterparts to 3.6e-7 or better.

  `cayley` does **not** complete on `JLArrays`, and that is the reference backend's gap rather than
  this package's: `cayley` inverts a `2n × 2n` matrix, `JLArrays` supplies no `lu`, and the generic
  fallback scalar-indexes. `geodesic` needs no inverse and completes on either. The distinction is
  pinned in `test/device_multiply.jl` instead of described, so that the day `JLArrays` gains an `lu`
  the assertion fails and says so. That assertion and the one below it match on the message
  `"Scalar indexing is disallowed"` rather than on `ErrorException`, which any `error()` on either
  path would also satisfy.

  **One gap on the same path stays open and is pinned too.** `B * E` with `B` a horizontal lift is
  the same class one type over — `AbstractLieAlgHorMatrix` has `getindex` and no kernel-backed `*`
  either — so unwrapping the projection moves the scalar index one frame in rather than removing it.
  Nothing under `src/` takes that product; the retractions form `expB * E` with a dense `expB`.
- Twenty-two tie-breakers join `src/ambiguities.jl`. Giving `StiefelProjection` and
  `AbstractTriangular` a `*` against a bare `AbstractMatrix` puts each of them in a standoff with
  every other owned type, exactly as the types already there are. No new kind of pair and no new
  rule: the projection unwraps under the file's rule 1, and a triangular materializes whatever is to
  its right under rule 2 unless that operand is itself a wrapper. `test/ambiguities.jl` asserts the
  own-vs-own set is empty, so the count is a consequence rather than something to remember.

  That file's product sweep gains `StiefelProjection` on both sides and the two triangulars on the
  left, which takes it from 56 products to 90 and is what asserts the 22 new methods return the
  dense product rather than merely resolving. A type listed on one side only leaves its own
  tie-breakers unexercised — the sweep is `LEFT × RIGHT`, so a pair is checked exactly when one of
  its operands is in each list.

  That sweep alone is not enough for the projection. `LEFT × RIGHT` forces every operand square,
  and a square `StiefelProjection` *is* the identity — so a tie-breaker that dropped an operand or
  took the product the other way round would agree with the dense product anyway. A second testset
  beside it takes eighteen products against a rectangular `E`, where only one order and one operand
  conform at all, and covers all fifteen of the projection's own tie-breakers plus the
  triangular-times-projection one that the triangular block carries.
- **`AbstractLieAlgHorMatrix` — the two horizontal lifts, `StiefelLieAlgHorMatrix` and
  `GrassmannLieAlgHorMatrix` — multiplies without scalar indexing, so a lift times matrix product
  on a device-backed point now runs end to end.** Both lifts hold no kernel of their own; a lift is
  the block matrix `[A -Bᵀ; B 𝕆]` with the `A` block absent for a Grassmann lift, and `A` is a
  `SkewSymMatrix` for a Stiefel lift. The per-type part is the first `n` rows, written in a
  `_hor_top_rows` method beside each concrete lift; everything else is one method on the shared
  supertype. So a product against an `N × m` matrix is three block products — two for a Grassmann
  lift — and nothing else.

  Six new methods in `src/lie_algebras/abstract_lie_algebra_horizontal.jl`: `*(lift,
  ::AbstractMatrix)`, `*(::AbstractMatrix, lift)`, two row-vector methods (`Adjoint` and
  `Transpose` of a vector on the left), `*(lift, ::AbstractVector)`, and `*(lift, lift)`. The
  row-vector pair resolves an ambiguity with `LinearAlgebra`'s narrower methods, exactly as the
  pair the projection needed in the entry above.

  **`transpose` and not `adjoint`, in both halves of the change:** `getindex` builds the
  off-diagonal block as `-B.B[j - n, i]`, entrywise and without conjugating, so a lift is
  skew-*symmetric* rather than skew-Hermitian. With `adjoint` the product disagrees with the
  dense product on a complex element type and agrees on a real one — the difference no real-path
  test can see. `test/lie_algebras/grassmann_lie_algebra_horizontal.jl` pins it on a complex
  draw, matching the existing testset for `+` in the Stiefel file.

  **Nineteen tie-breakers join `src/ambiguities.jl`.** A `*` against a bare `AbstractMatrix` on
  both sides puts each of the two lifts in a standoff with every other owned type twice over.
  Nineteen and not twenty-two because `Adjoint{<:StiefelManifold}` multiplies on the left of a
  bare `AbstractMatrix` and not on the right, so it meets a lift once; `GrassmannManifold`
  defines no such `*` at all and meets it not at all. No new kind of pair and no new rule: a lift
  computes, so under rule 2 it materializes whatever is to its right unless that operand is a
  wrapper, and under rule 1 a wrapper to either side unwraps. `test/ambiguities.jl` asserts the
  own-vs-own set is empty, so the count is a consequence rather than something to remember.

  Both lifts join the `LEFT` and `RIGHT` lists of that file's product sweep, which takes it from
  110 products to 156, and both join the rectangular sweep, which goes from 18 products to 22. A
  type listed on one side only leaves its own tie-breakers unexercised. That file's header
  sentence that said the two horizontal lifts "define no `*` against a matrix at all" is corrected;
  `AbstractLieAlgHorMatrix` joins the row-vector table there.

  Measured on `JLArrays` under `allowscalar(false)` in `Float32`, at `N, n = 6, 3`, with the
  lift built the way the retractions build one — `global_rep(GlobalSection(Y), rgrad(Y, ...))` for
  the Stiefel device lift; the Grassmann device lift is constructed directly from a `JLArray`.
  Lift times matrix, matrix times lift, lift times vector and lift times `StiefelProjection`
  all complete and agree with the host dense form. The other order comes
  back a `Transpose` around a `JLArray` and not a bare `JLArray`: `LinearAlgebra` pushes the
  unary minus through the wrapper rather than materializing, so the outer `transpose` stays lazy.
  That is the same shape `*(::AbstractMatrix, ::SkewSymMatrix)` has always returned, and `parent`
  is what the test asserts on. Each of those four products, on both lift types where both apply,
  raises `Scalar indexing is disallowed` on the exact path the new methods shadow, checked one at
  a time through `invoke(*, Tuple{AbstractMatrix, AbstractMatrix}, ...)` in one process. So each
  new assertion is a real check and not one that passes by construction.

  Host cost — measured on the expression `B * C`, with `B = rand(LT{Float64}, N, N ÷ 2)` for each
  of the two lift types and `C = rand(Float64, N, N ÷ 2)`, against the path that very method
  shadows. The baseline is reached with `invoke(*, Tuple{AbstractMatrix, AbstractMatrix}, B, C)`,
  so it is that method in the same process and not a reimplementation of it and not a second
  checkout. **Five runs, each a separate cold process**, BLAS pinned to **one thread** with
  `BLAS.set_num_threads(1)` — the thread count decides this ratio outright, because the new path
  reaches BLAS and the baseline cannot. Within a run, the median of 201 samples up to `N = 32` and
  31 above it, with enough calls folded into each sample that the 42 ns clock tick is below the
  noise. Script: `scripts/lift_multiply_cost.jl`. Median of the five run medians, and the full
  spread across them:

  | | `N = 6` | `N = 32` | `N = 128` | `N = 512` |
  |:--|--:|--:|--:|--:|
  | `StiefelLieAlgHorMatrix`, block ÷ generic | **0.36x** | 2.12x | 2.79x | 2.74x |
  | spread over five cold runs | 0.30–0.37 | 2.04–2.26 | 2.66–2.94 | 2.70–2.79 |
  | `GrassmannLieAlgHorMatrix`, block ÷ generic | **0.74x** | 6.37x | 14.04x | 17.86x |
  | spread over five cold runs | 0.72–0.80 | 5.87–6.80 | 13.11–14.53 | 17.21–18.36 |

  **The column is not monotone in `N`, and two of its entries cannot be ordered against each
  other.** The Stiefel row rises and then flattens: its `N = 128` and `N = 512` spreads overlap
  (2.66–2.94 against 2.70–2.79), so those two sizes are indistinguishable here and only the
  direction — both a little under 3x — is a result. The Grassmann row does rise across every step
  and its top two spreads do not overlap. Read every cell as its band; `0.36x` and `17.86x` are
  both real, and the arithmetic that would predict a single factor from the stored-entry count
  predicts neither. `scripts/triangular_multiply_cost.jl` records what happened the last time such
  a counting argument was published for these types.

  **The reason for the large-`N` gain is mechanical and not a better algorithm.** The block path
  hands its off-diagonal products to BLAS; the baseline cannot use BLAS at all, because a lift is
  not a `StridedArray` and `invoke` therefore reaches `generic_matmatmul!`. That is the whole of
  it, and it is why the Grassmann row — one BLAS product against a full `generic_matmatmul!` —
  runs so far ahead of the Stiefel one. **At `N = 6` both are slower, and the Stiefel lift is
  about 2.8x slower.** Its `A` block goes through the `SkewSymMatrix` product, which is a
  `KernelAbstractions` launch with a fixed cost a 3×3 block cannot amortize. The Grassmann lift
  has no `A` block and loses only a little. `N = 6` is the size the retraction tests use.

  **The block path also allocates more, at every size.** Bytes, block against generic: Stiefel
  1 024 / 224 at `N = 6`, 12 912 / 4 176 at 32, 197 232 / 65 616 at 128, 3 146 352 / 1 048 656
  at 512; Grassmann 656 / 224, 10 560 / 4 176, 164 160 / 65 616, 2 621 760 / 1 048 656. Between
  2.5x and 4.6x, from the intermediate each block product returns. Identical across all five
  runs.

  **This is API surface and not a defect repair, and nothing in the package pays the small-`N`
  cost.** After `geodesic` and `cayley` on both a `StiefelManifold` and a `GrassmannManifold`,
  all six new `*` methods have zero specializations — measured with `Base.specializations` in a cold
  process. The retractions form `expB * E` with a dense `expB`, so they never reach a lift
  product. The device is what this buys.
- **A manifold point and its global section are orthonormalized with CholeskyQR2 rather than
  `LinearAlgebra.qr!`, on every backend.** `rand(backend, StiefelManifold, N, n)` and
  `global_section` are the four call sites. This is what makes a device draw work at all:
  `Metal` implements no `qr` for an `MtlArray`, so every one of those calls failed there with
  `Cannot access the contents of a private buffer`, and with them `GlobalSection(Y)` and
  `Optimizer(Y, F)`. A `qr` on a `JLArray` gets one step further and then cannot rebuild its `Q` —
  `JLArray{Float32,2}(::QRCompactWYQ{…})` is a `MethodError`. So the documented GPU sampling path
  worked on neither device backend available, and nothing tested it.

  CholeskyQR2 takes `R` from `cholesky(AᵀA)`, sets `Q = AR⁻¹`, and does it again — matrix products,
  reductions and triangular solves only, which is what lets it run wherever the array already is.
  Measured on an M4 Max through `Metal` in `Float32`, at the shape `global_section` uses, with
  scalar indexing disallowed, against the host Householder QR as the baseline (`‖QᵀQ - I‖`,
  `eps(Float32)` = 1.19e-7):

  | `N` | `m = N-n` | host QR | one pass | CholeskyQR2 |
  |--:|--:|--:|--:|--:|
  | 20 | 18 | 1.47e-6 | 9.72e-6 | 7.15e-7 |
  | 100 | 97 | 4.61e-6 | 1.14e-4 | 2.16e-6 |
  | 200 | 197 | 8.91e-6 | 4.60e-4 | 4.10e-6 |
  | 400 | 395 | 1.65e-5 | 1.94e-3 | 7.71e-6 |

  **CholeskyQR2 beats the host QR at every size, and one pass does not come close.** The second
  pass is not a refinement; `1.9e-3` would lose the manifold outright.

  The two answers differ from `qr!`'s by the **sign of each column**, because CholeskyQR2's `R` has
  a positive diagonal where Householder's need not. Nothing downstream depends on the sign — a
  global section is any orthonormal complement — but the printed values in three doctests do, and
  they are updated.

  A `CUDA` backend does supply `qr`, through CUSOLVER, and now takes this route as well rather than
  a second one. Nobody here has a CUDA device to measure that on.
- **A draw CholeskyQR2 cannot orthonormalize is replaced, not repaired.** Forming `AᵀA` squares the
  condition number, and `global_section` factorizes `N × (N-n)` Gaussian columns with the span of
  `Y` projected out — square inside that complement, so its condition number has a square
  Gaussian's heavy tail. Measured in `Float32` over 9000 draws at `N = 50, 100, 200` and `n = 3`,
  across three seeds: **77 of them broke the factorization down**, a rate between one in 107 and
  one in 125. That is not a rare guard but a function the retractions call on every step.
  `GeometricOptimizers._orthonormal_columns` draws again — the draw is noise and carries no
  information — and **three of those 77 replacements broke as well**, a higher rate than the draws
  themselves. It is bounded at eight attempts, and exhausting them raises rather than returning the
  last attempt's result. The script is `scripts/orthonormalization_breakdown_rate.jl`.

  A consequence worth stating: the number of Gaussian draws `global_section` consumes in `Float32`
  now depends on the draws, so a seeded `Float32` computation downstream of one is not reproducible
  across a change to the orthonormalization or to the element type. Nothing in this package relies
  on that today.

  Shifted CholeskyQR3 was measured on the same draws and does **not** close this: one failure in
  300 even with the exact `‖A‖₂` in the shift, because forming `AᵀA` in `Float32` loses a singular
  value that small whatever the shift is. The `opnorm₁`-based bound a device could actually compute
  makes it worse, overestimating `‖A‖₂²` by 24× at `N = 100` and leaving the first pass's output
  barely better conditioned than its input.
- `GeometricOptimizers._cholesky_qr2` scales its argument by `maximum(abs, A)` before forming the
  Gram matrix. A Householder QR scales internally and this does not, so without it an argument
  whose entries are large enough gives an infinite `AᵀA` and no answer. This is reachable rather
  than hypothetical: `test/optimizer_status_tests.jl` builds a point `1e100` off the manifold to
  test a convergence guard, and the projection carries that magnitude into the factorization. The
  scaling leaves `Q` unchanged, since `(A/s)ᵀ(A/s) = AᵀA/s²` has Cholesky factor `R/s`.
- `assign_columns` and `assign_columns_kernel!` are deleted. They copied a `qr!` factor onto the
  backend, and CholeskyQR2's result is already there.
- **CholeskyQR2 allocates more than the Householder QR it replaces**, and that is the price of the
  device support above rather than an oversight. Two Gram matrices, two triangular solves and one
  scaled copy, against LAPACK's in-place factorization. Measured cold at
  `--check-bounds=auto`, warmed, minimum of 30, on an `N × (N-3)` argument — the shape
  `global_section` uses — by `scripts/orthonormalization_allocation_cost.jl`:

  | `N` | `_cholesky_qr2` | `typeof(A)(qr!(A).Q)` | ratio |
  |--:|--:|--:|--:|
  | 20 | 20 016 B | 10 976 B | 1.82 |
  | 50 | 143 920 B | 69 856 B | 2.06 |
  | 100 | 574 000 B | 221 408 B | 2.59 |
  | 200 | 2 228 784 B | 770 272 B | 2.89 |
  | 400 | 8 880 688 B | 2 769 120 B | 3.21 |

  The baseline is the expression this change replaced, on the freshly drawn `A` and in place. An
  earlier round of these figures measured `typeof(A)(qr!(copy(A)).Q)` instead, which charges the
  baseline for a copy the production path never made and understated the ratios as 1.42 to 2.19.
  The script refreshes its scratch matrix outside the measured expression for that reason, and
  prints the `copy(A)` column so the difference stays visible.

  No existing allocation assertion covers this path — `test/flat_buffer_allocations.jl` is the only
  allocation file and covers `_dot`, `l2norm`, `outer!` and `_flat_mul!` — so nothing regressed.
  The figure is recorded because `global_section` is on the retraction path, which is where this
  package's per-iteration allocations already sit.
- **Every allocator that names a backend and an element type the backend cannot hold now refuses
  it**, with an `ArgumentError` naming the width and the way out, instead of narrowing it or
  failing further in. All sixteen entry points: `zeros` and `rand` for `SkewSymMatrix`,
  `SymmetricMatrix`, both `AbstractTriangular`s and both horizontal lifts,
  `StiefelProjection(backend, T, N, n)`, `unit_matrix(backend, T, n)`, and `rand` for
  `StiefelManifold` and `GrassmannManifold`. The package has a third manifold, and it takes no
  backend at all — see the `SymplecticStiefelManifold` entry under *Fixed*.
  `rand(MetalBackend(), StiefelManifold{Float64}, N, n)` is the case:
  `KernelAbstractions.supports_float64` is `false` there, and the call used to reach the backend's
  own allocation and fail with `Metal does not support Float64 values, try using Float32 instead`,
  which names neither the manifold nor the call that asked for it. Narrowing silently to `Float32`
  would be worse still — a call that names its element type has ruled that out, and the caller
  would carry `Float32` results through code written for `Float64` with nothing to say so.

  The check can only fire where a backend author has declared the limitation: `KernelAbstractions`
  answers `true` for every backend that does not override the trait, so `CUDA` and the `JLArrays`
  backend are unaffected. It is on every allocator a caller reaches by naming a backend and an
  element type, and on no others — `zero`, `similar`, `_zero`, `_similar` and the arithmetic take
  an *instance*, so their element type comes from an array that is already on the backend and the
  case cannot arise.
- `StiefelProjection`'s backend-taking constructor and `unit_matrix(backend, T, n)` declare
  `backend::KernelAbstractions.Backend` rather than leaving the argument untyped. Every in-package
  caller already passes one, through `get_backend`; naming it is what lets the element type be
  checked against it, and anything else reached `KernelAbstractions.zeros` on the next line and
  failed there regardless.
- The element type a backend-taking `rand` picks when the caller names *none* is unchanged —
  `Float64` on a `CPU`, `Float32` on a `GPU` — but it is now one documented rule,
  `default_eltype(backend)`, rather than the same two values as bare literals in two `rand` methods
  with nothing stating why. `Float64` on the host is what `zeros(n)` already gives; `Float32` on a
  device is the width an accelerator is built for.

  **The rule deliberately does not ask `supports_float64`.** A backend being able to hold a
  `Float64` is not a reason to hand it one, so a device that carries `Float64` still defaults to
  `Float32`. That trait answers the other half of the question, above.
- `StiefelProjection`'s `N` and `n` are `Int` and not `Integer`. They were the package's only
  abstract fields, so `Base.return_types(size, …)` on one was `Tuple{Integer, Integer}` and every
  caller of `size` paid a dynamic dispatch for it. Nothing downstream had lost its concrete type —
  `lift_factors`, `geodesic`, `cayley` and `hcat` against a `StiefelProjection` were concrete
  already — so this is a tidy-up and not a measured speed-up.
- `StiefelProjection(N, n, T)`, `zeros(::Type{<:AbstractTriangular}, n)` and
  `rand(rng, ::Type{<:AbstractTriangular}, n)` allocate on the host directly instead of routing
  through an explicit `CPU()`. They return the same arrays with the same values, and the suite pins
  that. The route made the host path pay for the device machinery:
  `KernelAbstractions.zeros(CPU(), T, n)` fills rather than reaching `calloc`, so it loses the zero
  page and costs an overhead at every length that *grows* with the length — measured by
  `scripts/host_allocation_cost.jl` on Julia 1.13, one cold process per run, 128 bytes up to 500
  elements and 12 384 bytes at 2¹⁸. It also costs time at every length, but not monotonically in
  the length: between about 1.9x and 25x, worst at the smallest matrices, where its fixed floor of
  roughly 120 ns dominates. `StiefelProjection` also started a kernel to write `n` ones.
  Host placement is the common case here. The rest of the package's host allocators already spelled
  it this way; this is what makes it one spelling rather than a split by file.
- `rand(::CPU, rng, ::Type{MT}, N, n)` accepts a manifold type that names its storage array as well
  as its element type — `StiefelManifold{Float64, Matrix{Float64}}` — for every manifold, from one
  method. It was a second method in `stiefel_manifold.jl`, written against `StiefelManifold{T, AT}`
  and so reachable for that one manifold; the same call on `GrassmannManifold{T, AT}` found
  nothing. The `GPU` arm took the same fix: it still applied `MT{typeof(A)}` unconditionally, so
  `rand(backend, rng, GrassmannManifold{Float32, Matrix{Float32}}, N, n)` was a `TypeError` there
  after the `CPU` arm had stopped being one. The two arms now agree.
- `SkewSymMatrix`'s inner constructor takes `n::Integer`, which is what its docstring already
  claimed and what `SymmetricMatrix`'s takes. `GrassmannLieAlgHorMatrix`'s takes `N::Integer,
  n::Integer`, as `StiefelLieAlgHorMatrix`'s does. Each pair differed for no stated reason. Its
  outer constructor `GrassmannLieAlgHorMatrix(D::AbstractMatrix, n)` takes `n::Integer` for the
  same reason, which its own docstring already claimed as well.
- **Breaking for a caller that relied on the wrapped return:** `broadcast(f, Y)` on a `Manifold`
  returns a plain array. `Base.broadcast(operation, Y::Manifold)` rewrapped the result in the
  manifold type, which claims an invariant the result does not hold —
  `check(broadcast(x -> x + 1, Y))` is `11.07` for a point of `St(4,2)` drawn at `Random.seed!(123)`,
  whose own `check` is `~1e-16`. The figure is draw-dependent and of order 10; what the test asserts
  is `> 1`. Dot syntax never reached that method, because `Y .+ 1` lowers through
  `broadcasted`/`materialize`, so the two spellings of one operation returned different types and
  only the wrapped one lied about the point being on the manifold. With the method gone both fall
  through to the `AbstractArray` machinery and agree. The method was neither exported nor
  documented, and an exhaustive sweep of this package, of `GeometricMachineLearning` and of every
  other package in the same tree found no call site other than its own body. `_round(::Manifold)`
  is unaffected and still returns the manifold type: it is written in dot syntax, which never
  reached the deleted method, and it rewraps deliberately because rounding a point's entries for
  display leaves it on the manifold. A caller that knows the result is on the manifold and wants the
  wrapper back spells it `manifold_constructor(Y)(broadcast(f, Y.A))`, which also keeps a
  device-backed point on the device.

  One consequence worth stating, which no current caller reaches: on a device-backed point the
  explicit `broadcast(f, Y)` now **fails** with a scalar-indexing error, where the deleted method
  delegated to `Y.A` and stayed on the device. `Manifold` declares no `Broadcast.BroadcastStyle`, so
  the style is `DefaultArrayStyle{2}` and the fall-through reaches the manifold's scalar `getindex`,
  which a device array disallows. `Y .+ 1` already fails the same way today, so the property is
  pre-existing; only the explicit spelling changes. Measured with `JLArrays`.
- `Optimizer` carries one further type parameter, for the observer. Code that spells the type out
  with all of its parameters has to add it; the constructors and every accessor are unaffected.
- `solve!` no longer evaluates the objective a second time at an iterate it has just evaluated. With
  `store_trace` set the loop body evaluated once for the status and again for the trace entry; after
  the loop it evaluated once for the final status and again for the returned result. Nothing between
  either pair moves `x`, so the repeat returned the value already in hand, and both are gone. An
  expensive objective is correspondingly cheaper, and with an observer installed the `:objective`
  events count real evaluations rather than repeats.
- `docs/src/retractions.md` is Unicode NFC-normalised. It stored `Ā` as `A` plus a combining macron,
  seven times, inherited from macOS rather than chosen. All seven sit on three lines inside one
  `@example` block, and there are none elsewhere in the file — but they are identifiers, Julia's
  parser normalises identifiers to NFC, and Documenter compares expected output only for
  `jldoctest`, so the block runs exactly as before. What changes is that a `grep` pattern or an
  editor search typed in NFC now finds them. The file is byte-equal to the NFC normalisation of its
  predecessor.

  `B̄` in the same block, and `B̂` further down the page, are untouched, and correctly so: neither a
  macron nor a circumflex over `B` has a precomposed codepoint, so NFC leaves them decomposed.
- Deleted two dead kernels (`lo_mat_mul_kernel!` and `up_mat_mul_kernel!`) and an unreachable
  `Base.zeros` overload for `SkewSymMatrix`, none of which anything called. The two triangular
  kernels were unused because the package's own `*` for triangular matrices uses the generic
  `AbstractMatrix` path via `getindex`. **That generic path is host-only**: a device-backed
  triangular multiply raises a scalar-indexing error in either order, where `SkewSymMatrix` and
  `SymmetricMatrix` go through live kernels. The deleted kernels were never wired to `*`, so
  nothing changes; the gap they would have closed stays open. The `zeros` overload matched only the
  literal spelling
  `zeros(SkewSymMatrix{<:Real}, n)` and threw `MethodError` for any actual call. Also deleted a
  duplicate `*(::Adjoint{T, ST}, ::ST)` in `stiefel_manifold.jl` that was never selected, and the
  non-exported `check_gradient` and `print_gradient` methods on `Optimizer` — each forwarded into a
  name whose only method was the forward itself, so both always threw. They mirror a pair of lines
  in `SimpleSolvers`' own optimizer, but this package imports every `SimpleSolvers` name explicitly
  and never imported either of these, so each definition created a fresh local generic rather than
  extending anything. Nothing here shadowed anything: neither name is exported by this package.
  `SimpleSolvers` exports `check_gradient` and a caller who wants it can reach that directly; it has
  no `print_gradient` at all, which is the other half of why the forward could never resolve.
- The `zeros` and `rand` constructors for triangular matrices now infer concretely. They previously
  used `eval(nameof(AT))` to recover the bare constructor from its type parameter, which returned
  `Any` for both methods with every concrete input. Both now use `Base.typename(AT).wrapper`, which
  unwraps the type parameters without entering the evaluator. `AT.name.wrapper`, the obvious
  alternative, does not work: these types carry two parameters, so at
  `zeros(LowerTriangular{Float64}, n)` the parameter binds to a `UnionAll`, which has no `.name`
  field. `Base.typename` unwraps both cases and is already the idiom used in the same file's
  `copyto!`. Pinned with `@inferred` test.
- **A complex triangular multiply gave the wrong answer, and now gives the right one.** `adjoint`
  on a triangular returns the other triangular type built around the *same* storage vector, which
  transposes without conjugating — so on a complex element type it was `transpose` wearing the name
  `adjoint`. That is not a near miss: `*(B::AbstractMatrix, A::AbstractTriangular)` is written as
  `(A' * B')'`, so the product was silently wrong. Measured on a 3×3 `ComplexF64` case,
  `‖B*C - B*Matrix(C)‖` was 16.2, and `Matrix(C')` equalled `transpose(Matrix(C))` rather than
  `Matrix(C)'`. Both methods are now bound to `{<:Real}`. A complex argument is not rejected: it
  falls through to `LinearAlgebra`'s lazy `Adjoint`, which conjugates, so `Matrix(C') == Matrix(C)'`
  and `B * C ≈ B * Matrix(C)` both hold now and neither did before. The real path is unchanged and
  keeps the storage-sharing swap, which is the property the rest of this entry documents. Nothing
  in this package uses a complex element type, so no in-package caller changes.
- `adjoint` on a triangular matrix now documents that it shares its argument's storage. It is a
  type swap (`LowerTriangular` ↔ `UpperTriangular`), not a wrapper — built around the *same*
  storage vector, so `parent(L') === parent(L)` and writing into the adjoint writes the original.
  This is deliberate: the package's own right-multiply `*(::AbstractMatrix, ::AbstractTriangular)`
  is `(A' * B')'`, which is read-only and would incur an allocation if `adjoint` copied. Documented
  in the docstrings of `LowerTriangular` and `UpperTriangular`, in `docs/src/special_matrices.md`,
  and pinned by regression tests.
- **`Optimizer` carries a second further type parameter, `WT`, for the retraction workspace, and it
  sits *before* the observer's.** The observer's own entry earlier in this section says one further
  parameter; over this release as a whole there are two, and the observer's is no longer last. The
  order is
  `Optimizer{T, ALG, OBJ, GT, HT, OCT, LST, RT, WT, OT}` — ten parameters, against eight in 0.7.0.
  Code that spells the type out with all of its parameters has to add `WT` in that position and not
  at the end; the constructors and every accessor are unaffected, and `retraction_workspace(opt)`
  is the accessor for the field.
- **`docs/make.jl`'s `size_threshold` goes from 500 KiB to 600 KiB**, for the reason the 400-to-450
  bump recorded under 0.4.2 gives. `RetractionWorkspace` and the four names beside it took `api.md`
  — the one catch-all `@autodocs` over the whole package — to 509.07 KiB against the 500 then
  allowed, 1.8% over, and `size_threshold` is an error rather than a warning, so the build failed as
  it should. This is again the smaller half of the fix and not the fix: what bounds the page is
  continuing the migration that moves docstrings onto the chapters that explain them.
  `size_threshold_warn` stays at its default, so the warning names the page on every build.
- **The workspace does not reach `retraction_differential`, which under `Cayley` is the largest
  per-trial manifold allocation left.** Under `Geodesic` there is nothing to reach:
  `retraction_differential(::Geodesic, B, α)` returns `B` and allocates nothing at any ``\alpha``.
  `retraction_differential(::Cayley, ::AbstractLieAlgHorMatrix, α)` still calls
  `lift_factors(B)` and `StiefelProjection(B)` fresh on the line-search path, and allocates
  8 672, 12 576, 59 536 and 194 992 bytes at ``(N, n)`` = (6, 3), (20, 3), (100, 5) and (400, 5) —
  cold, with BLAS pinned to one thread, from `scripts/retraction_differential_allocations.jl`. It
  allocates **nothing at ``\alpha = 0``**, which is the only point the default `Backtracking`
  evaluates ``\varphi'`` at, so the default line search pays none of it. `Static` and
  `DecayingStatic` pay nothing either, evaluating neither ``\varphi`` nor ``\varphi'``. The four
  remaining line searches of the seven this package exports each pay it once per trial: `Bisection`
  bisects ``\varphi'``, `StrongWolfe`'s curvature condition is stated in terms of it, and
  `Quadratic` and `BierlaireQuadratic` each evaluate it at the trial point and at a bracket
  endpoint. Giving it a workspace is a separate change: it needs buffers of shapes the retraction's
  own workspace does not hold.

### Temporary

- `rgrad` accepts an ambient gradient that is not on its point's backend and moves it across, through
  the new `GeometricOptimizers._match_backend`. **This is a shim for a defect in another package. It
  should be reverted, together with `test/gradient_backend.jl`, once
  [GeometricMachineLearning.jl#258](https://github.com/JuliaGNI/GeometricMachineLearning.jl/issues/258)
  and [AbstractNeuralNetworks.jl#39](https://github.com/JuliaGNI/AbstractNeuralNetworks.jl/issues/39)
  are closed.** `GeometricMachineLearning`'s `_gml_rgrad(x::Manifold, dp) = rgrad(x, dp)` passes the
  pullback's leaf through unchanged, and on a device-resident network the leaf for a
  `StiefelManifold{Float32, CuArray{Float32, 2}}` weight arrives as a host `Matrix{Float32}`, so
  `∇L' * Y.A` was a CPU `gemm!` handed a device pointer: `ArgumentError: Illegal conversion of a
  CUDA.DeviceMemory to a Ptr{Float32}`. This sits one layer deeper than the `similar` defect above;
  with the cache blocks on the right backend, `Optimizer(Adam(), network)` succeeds and the first
  `optimization_step!` fails instead (`GMLDatasets#12`, run `20260903T191704Z_smoke`, RTX 4090). The
  ambient gradient is an *input* to this package, so matching it here hides a caller's bug and pays a
  host-to-device transfer per manifold leaf per step, inside the region `PhaseTimer` attributes to
  the step. A point that is not on a device returns the gradient untouched, without asking it for a
  backend, so no existing host path is affected — including gradient types `KernelAbstractions`
  cannot place, such as a `ForwardDiff.Dual` matrix.

## [0.7.0]

**A whole set of parameters is a `NetworkParameters` and never a bare `NamedTuple`.** This is a
breaking change to what the package *accepts*, and everything else here follows from it.

`ParameterContainer{T}` was `Union{ArrayNamedTuple{T}, NetworkParameters{T}}`, and its first member
was `ArrayNamedTuple{T,S} = NamedTuple{S,<:Tuple{Vararg{AbstractArray{T}}}}` — **an alias for
`Base.NamedTuple`**, not a type of its own. That is what made it a problem rather than merely a wide
type, and it caused three separate things:

- **A method on it was a method on `Base.NamedTuple`.** Five of the eight sites of issue
  [#16](https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/16) had to move upstream to the
  packages that own their generics for exactly this reason, rather than be narrowed in place. 0.6.1
  closed that as a property; this release removes the shape that caused it.
- **It collided with `GlobalSectionNamedTuple`**, which is an alias for `NamedTuple` too, and with the
  bare `NamedTuple` a *nested* section tree has to be written on. Every section-copy and
  parameter-copy pair in `optimizers/named_tuple_wrapper.jl` overlapped on a shape neither method
  could claim. 0.6.1 patched that with four disambiguations; they are **deleted** here, because the
  overlap no longer exists.
- **Its `T` meant two different things.** For the `NamedTuple` half it guaranteed the set was flat
  *and* that every leaf was an `AbstractArray{T}`; for the container it is a promotion over leaves at
  any depth. One signature said one thing about one argument shape and something else about the other.

### Measured

`Test.detect_ambiguities(GeometricOptimizers; recursive = true)`, on Julia 1.13 against
`GeometricBase` 0.14.9, `SimpleSolvers` 0.13.2 and `NeuralNetworkParameters` 0.3.0:

| | 0.6.1 | 0.7.0 |
|---|---|---|
| total reported | 138 | 129 |
| **both methods owned by this package** | **35** | **26** |
| the `copyto!`/`_copyto!` family | 10 | **1** |

The one that is left is documented in place and has no witness: a `GlobalSection` anchored on a
`Manifold` whose lift is `nothing`, which `GlobalSection(::Manifold)` never builds. The two that used
to be listed beside it — the empty `NamedTuple`, vacuously a `NamedTuple` of arrays *and* of
`GlobalSection`s at once, and the mixed-element-type parameter pair — are gone rather than documented,
because both needed a parameter set to be a `NamedTuple`.

The remaining 26 are between this package's structured matrices (`SymmetricMatrix`, `SkewSymMatrix`,
the triangulars, `StiefelProjection`) and `LinearAlgebra`/`ArrayLayouts` methods on `AbstractMatrix`
— `*`, `+`, `mul!`, `vcat`, `hcat`. None was introduced by this work or by the de-piracy wave.

### Migrating

Wrap. `NetworkParameters(ps)` **shares the leaf arrays** rather than copying them, so an in-place
solve still writes through to the arrays the caller holds and nothing has to be copied back:

```julia
ps = (Y = rand(StiefelManifold, 6, 3), W = randn(3, 4), b = zeros(6))
opt = Optimizer(NetworkParameters(ps), F; algorithm = Adam(Float64))
```

`NetworkParameters` is **re-exported** for this, so `using GeometricOptimizers` is enough. That is the
one exception to the rule that this package does not re-export `NeuralNetworkParameters`' names, and
it is there because the wrap is now this package's own entry condition rather than a foreign concern.
The name collides with nothing: `AbstractNeuralNetworks`, `SymbolicNeuralNetworks` and
`GeometricMachineLearning` all take it from `NeuralNetworkParameters` too.

The container forwards `keys`, `values`, `ps[k]`, `ps.field` and `length`, so an objective, a
hand-written `∇F!` and any regrouping written against the bare `NamedTuple` need no change. That is
how `GMLDatasets`' five MNIST scripts converted — the wrap and the type annotations, nothing else.

`GeometricMachineLearning` hands this package one **layer** at a time and cannot convert by wrapping
at the root. It wraps at the boundary instead (`GML/src/optimizers/optimizer.jl`, `_as_go_solution`),
and takes the flatness test that `ArrayNamedTuple` used to make by dispatch — a layer is a flat
`NamedTuple` of arrays, a subtree is not — as a rule written out in its own source.

### Changed

- **`GeometricBase = "0.14.9"`**, i.e. unchanged from 0.6.0 — an earlier revision of this release
  raised it to `"0.14.10"` and that bump is withdrawn, so no bound moves. It existed only so that
  `L2norm` over a parameter set would be available, and the method now lives in
  `NeuralNetworkParameters`' `src/norms.jl` — the package that owns the type and the walk,
  and the only one of the two that can test it, since `GeometricBase` supports Julia 1.10 and cannot
  resolve `NeuralNetworkParameters` at all. `test/aqua_tests.jl` asserts the new location.
  `GeometricBase` consequently drops out of the registration chain: 0.14.9 is registered and
  unchanged, so only `SimpleSolvers` 0.13.2 has to precede this release.
- `ArrayTuple`, `ArrayNamedTuple` and `ParameterContainer` are **removed**. Signatures written in
  `ParameterContainer{T}` now take `NetworkParameters{T}` directly, which is the same type with one
  fewer name in front of it.
- `OptimizerSolution{T}` is `Union{AbstractVector{T}, Manifold{T}, NetworkParameters{T}}`.
- `GradientArrayOrNamedTuple{T}` is renamed **`GradientStorage{T}`** and `LiftOrNamedTuple{T}` to
  **`LiftOrParameters{T}`**: neither has a `NamedTuple` in it any more, and a name that says
  otherwise is worse than no name.
- `DottableSet` narrows from `Union{AbstractLieAlgHorMatrix, ParameterSet}` to
  `Union{AbstractLieAlgHorMatrix, NetworkParameters}`.
- The four `_copyto!` disambiguations added in 0.6.1 are deleted, and the comment block above them now
  records why they are not needed rather than why they were.
- `test/named_tuple_parameters.jl` is renamed **`test/flat_parameters.jl`**. It used to pin the
  opposite commitment — that a bare `NamedTuple` is a parameter set — and now drives the *flat*
  container, which is the shape `GMLDatasets` keeps a transformer's parameters in.
  `test/network_parameters_optimizer.jl` is its nested counterpart, and the difference is not
  cosmetic: a nested container's leaves sit one level below what `Base.map` reaches.
- A new testset in `test/flat_parameters.jl` pins the new commitment directly: a bare `NamedTuple` is
  turned away at `OptimizerCache`, `OptimizerState` and `Optimizer`, and the wrap shares its leaves.

### Fixed

- **The documentation build was failing before this release, and the failure was invisible.**
  `docs/make.jl` listed `SimpleSolvers` and `GeometricMachineLearning` as `InterLinks` inventories but
  not `NeuralNetworkParameters`, while `RiemannianGradient`'s docstring
  (`src/utils.jl`) has `[`NeuralNetworkParameters.NetworkParameters`](@extref)` in it. Documenter
  stopped at `ExtCrossReferences` with `:external_cross_references` and never reached
  `RenderDocument`. `NeuralNetworkParameters` is now an inventory entry, so the reference resolves and
  the build renders.

  Worth recording how it hid: `make.jl` runs doctests *before* cross-references, so a log filtered for
  "error" and "doctest" shows `[ Info: Doctest: running doctests.` and nothing alarming, and a build
  piped into `grep` reports the exit status of `grep`. The check that the build succeeded is that
  `[ Info: RenderDocument: rendering document.` appears.

- **The signatures that took `NeuralNetworkParameters.ParameterSet` now take `NetworkParameters`.**
  That alias is removed upstream in 0.3.0, because a method on it was a method on `Base.NamedTuple` and
  because it named two questions at once — a whole set, and a *branch* of one. `geodesic`, `cayley`,
  `retraction_differential`, `solution_scale`, `_manifold_αmax`, `apply_section!` and `update_section!`
  take the container; `_is_decayable` has two methods, because it recurses through `values` itself and
  so meets a container's layers on the way down.

  `l2norm` of a whole set comes from `NeuralNetworkParameters`' `src/norms.jl` and is
  likewise container-only. Every fixture in `test/` that handed one of these a bare `NamedTuple` now
  wraps.

### Not changed, and deliberately

The signatures still written on `NeuralNetworkParameters.ParameterSet` — `geodesic`, `cayley`,
`retraction_differential`, `solution_scale`, `_manifold_αmax`, `_is_decayable`, `apply_section!`,
`update_section!` — stay wide. Each is this package's *own* function, so none is piracy, and each
either recurses through `values` itself or is applied to a **direction**, which `mapparameters`
rebuilds in the shape of whatever it walked — including the plain `NamedTuple` of a nested section
tree. Narrowing them is a separate question from this one and depends on
`NeuralNetworkParameters.ParameterSet`, which cannot narrow while `SymbolicNeuralNetworks` uses it for
*equation* sets that are bare `NamedTuple`s by construction.

The section aliases (`GlobalSectionTuple`, `GlobalSectionNamedTuple`,
`GlobalSectionSingleOrNamedTuple`) also stay. Collapsing them means making
`GlobalSection(::NetworkParameters)` return a *container* of sections rather than a plain
`NamedTuple`, which needs a `parameter_eltype` for a `GlobalSection` upstream and changes what
`GeometricMachineLearning`'s `_tree_optim_step!` descends into. It is the next simplification of this
kind and it is not this one.

## [0.6.1]

!!! note "Never registered; these changes ship in 0.7.0"
    0.6.1 was prepared and then superseded before it reached the registry, which holds 0.6.0 and then
    0.7.0. The entry is kept rather than folded because what it records — where each of the eight
    pirated methods went — is the part a reader comes here for, and it happened as its own step.

**The last type piracy in this package is gone, and a test keeps it that way.** Goal 2 of the
ecosystem plan — "no type piracy in the GML ecosystem" — had this package as its only remaining
holder. `Aqua.Piracy.hunt` found **eight** methods, where the 0.6.0 changelog's table counted one and
issue [#16](https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/16) counted four. That
discrepancy is the point of the change: a list of sites goes stale, and this one had gone stale in
both directions — it recorded two entries as open after they had been fixed, and missed five that
were not. `test/aqua_tests.jl` runs `Aqua.test_piracies` and does not go stale.

Type piracy here means a method whose function *and* all of whose dispatched argument types belong to
other packages. It matters because it is global: any package that loads this one, even indirectly,
silently gets the new behaviour for the rest of its session.

### Changed

- **Five methods moved to the packages that own their generics**, as extensions on
  `NeuralNetworkParameters`. There is no dependency cycle to worry about: that package's only
  dependency is `ChainRulesCore`, so neither owner depends on this one.

  | was here | is now |
  |---|---|
  | `l2norm(::ParameterSet)` (`optimizers/optimizer_status.jl`) | `NeuralNetworkParameters` 0.3.0, `src/norms.jl`, as `L2norm(::NetworkParameters)` |
  | `GradientAutodiff(F, ::ParameterSet)` (`optimizers/named_tuple_wrapper.jl`) | `SimpleSolvers` 0.13.2, `ext/SimpleSolversNeuralNetworkParametersExt.jl` |
  | `GradientFunction(F, ∇F!, ::ParameterSet)` (same file) | the same extension |
  | `alloc_h`, the `ParameterContainer` arm (`iterative_hessians/bfgs/bfgs_state.jl`) | the same extension |
  | `GradientAutodiff(F, ::Matrix)` (`utils.jl`) | `SimpleSolvers` 0.13.2 proper, widened to `AbstractMatrix` |

  `l2norm` was the dangerous one. `ParameterSet` admits **any** keyed `NamedTuple`, so the meaning of
  `l2norm` of any `NamedTuple` changed for the whole session of anything that loaded this package.
  Upstream it is written as `L2norm`, from which the generic `l2norm(x) = sqrt(L2norm(x))` follows,
  and it still calls `l2norm` on the leaves — so `l2norm(::AbstractLieAlgHorMatrix)` and
  `l2norm(::VectorStorageMatrix)`, which are this package's and stay here, keep deciding what a lift
  and a `VectorStorageMatrix` contribute. Recursing through `L2norm` instead would have read a skew
  block's dense `n × n` interface and counted its entries twice.

  The `alloc_h` arm for a `Manifold` stays, because `Manifold` is this package's type; only the
  parameter-set arm moved. `GradientAutodiff(F, ::Manifold)` stays for the same reason, and takes
  precedence over the new `AbstractMatrix` method upstream, which is what it has to do: it rebuilds
  the manifold with `manifold_constructor` where a `reshape` would only give back a matrix.

  **This raises the compat bound to `SimpleSolvers = "0.13.2"`**, because four of the five are only
  there from that release. The fifth went to `NeuralNetworkParameters` rather than to `GeometricBase`,
  so `GeometricBase = "0.14.9"` stands and that package leaves the registration chain entirely. See
  *Known issues* below for what the `SimpleSolvers` bound costs downstream.

- **`(::Gradient)(::Matrix)` and `(::Gradient)(::ParameterContainer)` are de-pirated in place, by a
  new `RiemannianGradient <: SimpleSolvers.Gradient`.** These two could not follow the five above:
  their bodies are `rgrad`, this package's Riemannian projection, which `SimpleSolvers` neither has
  nor should. Wrapping is the other way to de-pirate a method, and it is the shape
  `GeometricMachineLearning` already uses for its `_GMLGradient`.

  `RiemannianGradient` holds the Euclidean gradient, forwards the coordinate interface to it
  unchanged, and applies `rgrad` — leaf by leaf for a parameter set, whole for a matrix — when called
  on an iterate. `Optimizer` wraps for you at all three of its entry points, on a caller's own
  gradient as well as on `default_gradient`'s, and only where the wrapper changes something: a plain
  vector has no projection to apply, and a `Manifold` reaches `(::Gradient)(::Manifold)`, which is
  owned already because `Manifold` is this package's type. Wrapping is idempotent, so passing a
  gradient that is already wrapped is not a second wrapper.

  `gradient(opt)` therefore returns a `RiemannianGradient` for a parameter set where it returned a
  `GradientAutodiff` before. The name is exported for that reason. A bare `SimpleSolvers` gradient
  called on a parameter set is now a `MethodError` rather than a silently projected answer — which is
  what "this method belonged to nobody" meant in practice.

- **`(::Hessian)(::AbstractMatrix, ::OptimizerSolution)`**, the "this has to be called together with
  a cache" error, is now two methods on this package's own Hessian types (`IterativeHessian` and
  `NoHessian`) rather than one on `SimpleSolvers.Hessian`. `OptimizerSolution` is an alias for a union
  of types this package does not own, so the method owned neither side. The error is about the
  hessians *here* — they are built from a cache, and there is nothing to say about anyone else's — so
  naming them is the more accurate signature as well as the fix.

### Added

- **`test/aqua_tests.jl`**, on a new test dependency `Aqua = "0.8"`. `Aqua.test_piracies` is the whole
  of the ownership property; the rest of the file asserts, with `which`, that each of the five moved
  methods now resolves to the extension that owns it, and that the two which stayed resolve here.
  Without that second half a move upstream is indistinguishable from a deletion, which is how a
  capability gets lost in a de-piracy pass.

  The `GeometricBase` half is asserted here and not in `GeometricBase`, because that package's test
  environment would have to resolve `NeuralNetworkParameters`, whose floor is Julia 1.11, while
  `GeometricBase` still supports 1.10. Both are hard dependencies here.

  Only the piracy check. `Aqua.test_all` would also run `test_ambiguities`, which reports **139** —
  almost all between this package's structured matrices and `LinearAlgebra`/`ArrayLayouts` methods on
  `AbstractMatrix`, none of them touched by this work. That is its own piece of work; turning it on
  before then would only mean a test expected to fail.

- **`RiemannianGradient`** is exported, since it is what `gradient(opt)` returns for a parameter set
  and therefore what a caller dispatches on.

- **`test/optimizer_status_tests.jl` asserts the shape of the quadrature fold**, not only its value.
  The fold moved to `GeometricBase` with the rest of the group, and what could have been lost in the
  move is that it calls `l2norm` on each leaf and not `L2norm` — so a leaf that keeps its numbers
  behind another interface still decides what it contributes. A `StiefelLieAlgHorMatrix` leaf is the
  case where the two answers differ: it presents a dense `N × N` skew-symmetric matrix over its free
  parameters, so the generic `L2norm(::AbstractArray)` counts the off-diagonal blocks twice. The
  testset pins `l2norm(ps) ≈ √(l2norm(B)^2 + …)` and `l2norm(B) ≉ norm(B)`, so a future rewrite
  upstream that folds through `L2norm` fails here rather than quietly changing every stopping
  criterion on a manifold network.

### Fixed

- **Four reachable method ambiguities in the `_copyto!` family.** All four raised
  `MethodError: … is ambiguous` at run time, and one of them is reached by an ordinary `solver_step!`:
  a **flat** `NetworkParameters` with a manifold leaf died on its first step, inside
  `_copyto!(solution(cache(opt)), section(cache(opt)))`.

  | call | ambiguous between |
  |---|---|
  | `NetworkParameters ← GlobalSectionNamedTuple` | `(::ParameterContainer, ::GlobalSectionNamedTuple)` and `(::NetworkParameters, ::NamedTuple)` |
  | `GlobalSectionNamedTuple ← NetworkParameters` | `(::GlobalSectionNamedTuple, ::ParameterContainer)` and `(::NamedTuple, ::NetworkParameters)` |
  | `ArrayNamedTuple ← NetworkParameters` | `(::ParameterContainer{T}, ::ParameterContainer{T})` and `(::NamedTuple, ::NetworkParameters)` |
  | `NetworkParameters ← ArrayNamedTuple` | `(::ParameterContainer{T}, ::ParameterContainer{T})` and `(::NetworkParameters, ::NamedTuple)` |

  The cause is the one that made half of issue #16 piracy, showing up as ambiguity instead:
  `ArrayNamedTuple` and `GlobalSectionNamedTuple` are **aliases for `NamedTuple`**. Each pair of
  methods is written flat-then-nested — `GlobalSectionNamedTuple` for a flat section tree, a bare
  `NamedTuple` for a nested one, because "a `NamedTuple` of `GlobalSection`s to any depth" is a
  recursive type Julia cannot express — and a bare `NamedTuple` also matches a flat
  `GlobalSectionNamedTuple` while `NetworkParameters` is also a `ParameterContainer`. On the overlap
  neither method wins.

  Four disambiguating methods close them, each taking the body the semantics pick rather than an
  arbitrary tie-break; on the overlap the candidates agree anyway, so no shape that reached one of
  them by accident changes its answer.

  **The suite could not have caught this**, which is the part worth keeping:
  `test/network_parameters_optimizer.jl` drives a *nested* container, whose section tree is a
  `NamedTuple` of `NamedTuple`s and therefore not a `GlobalSectionNamedTuple`, and
  `test/named_tuple_parameters.jl` drives a *bare flat* `NamedTuple`, which is not a
  `NetworkParameters`. Flat-and-wrapped is the corner between the two, and it is what a caller gets by
  wrapping a flat parameter `NamedTuple`. `test/container_section_copy.jl` covers it, including an
  end-to-end `solver_step!` on a flat container with a `StiefelManifold` leaf.

  Three further pairs in this family stay reported by `Test.detect_ambiguities` and are documented in
  place rather than closed, because each intersects only at a shape this package's API cannot build:
  the empty `NamedTuple` (`Optimizer` on an empty set raises before any copy happens), the
  mixed-element-type section (a section is built from the iterate it is a frame for, so its element
  type is the iterate's by construction), and a `Manifold`-anchored `GlobalSection` with no lift
  (`GlobalSection(::Manifold)` always builds one). A method that exists only to satisfy a static
  checker is a method somebody later has to reason about.

- **The three measurement harnesses timed on the wall clock.** `first_call` in
  `scripts/walk_compile_cost.jl` and `scripts/nested_kwargs_cost.jl`, and `fc` in
  `scripts/adam_cache_attribution.jl`, used `time()`, which steps when the system adjusts it. The
  sweep behind `NeuralNetworkParameters`' 0.2.5 verification produced a reported **-1.4 s** for one
  row of its `leaf_layout_cost.jl` — the sibling of `walk_compile_cost.jl` — where two re-runs read
  0.53. All three now use `time_ns()`, which is monotonic.

  A negative first-call time is at least obvious. A step of the same size in the other direction is
  not, and would be indistinguishable from a genuine 1.4 s regression on a harness whose whole
  purpose is to make a compile-time cliff visible — these three are what found the last two defects
  upstream, so a figure they get wrong is a figure that gets committed.

### Known issues

- **This release cannot be resolved beside `GeometricIntegratorsBase` 0.6.3 or
  `GeometricIntegrators` 0.17.** Both pin `SimpleSolvers = "0.12.1 - 0.12"`, and this release requires
  0.13.2. That bound already held `NonlinearIntegrators` at `GeometricOptimizers` 0.5.0 and
  `GeometricMachineLearning`'s *test* environment at `SimpleSolvers` 0.12.2 before this change — it is
  not new — but 0.6.0 could still resolve against 0.12 and 0.6.1 cannot. `GeometricMachineLearning`'s
  own package dependencies are unaffected; it is its test extra `GeometricIntegrators = "0.16 - 0.17"`
  that blocks. The fix is upstream of all of this: `GeometricIntegratorsBase` has to widen to
  `SimpleSolvers = "0.13"`.

  Verified against this release with that one test file set aside: `GeometricMachineLearning`'s suite
  passes in full otherwise, including every optimizer and structured-parameter test.

## [0.6.0]

**A `NetworkParameters` runs through the optimizer.** 0.5.0 made it a member of `OptimizerSolution{T}`,
which bound `T` at the eleven sites that take the element type from the *type* of the solution and left
everything else dispatching on `ArrayNamedTuple` — so a container got several frames into a solve
before failing. This finishes it.

**Three of this entry's own claims were re-measured against `NeuralNetworkParameters` 0.2.3 and did not
survive**, and they failed the same way rather than three different ways: each was a sound measurement
attributed to the wrong cause. The layout cliff was one unused type parameter upstream, not nesting and
not `parameterlayout`; most of the allocation saving was upstream's D13 and D17, not the flat buffers;
and the nested cache figure is `AdamCache`'s constructor on the compat floor, not the layout. No code
from #68 or #69 is reverted — the designs hold and 0.2.3 improves both — and the harness now sweeps the
axis whose absence made the first of those possible. Two new *Known issues* came out of it.

### Added

- **A separate *Exponential Algorithms* chapter, and the `ScaledSquaring` and `NativePade` algorithms
  written out step by step.** Issue [#56] asked for the second of those; the first is what made room
  for it. `retractions.md` had become a chapter about two retractions with five hundred lines of
  numerical analysis inside it, and adding the derivation pushed the rendered page over Documenter's
  `size_threshold_warn`. It is now split: `retractions.md` is the retractions as maps, and
  `exponential_algorithms.md` is the numerical problem of evaluating the exponential.

  The chapter separates the two choices any such algorithm makes, which the old text ran together: the
  approximation kernel used at a small argument, and whether a large argument is scaled down and
  recovered afterwards. Taylor and Padé are kernels; scaling and modified squaring is the framework
  around one, not a competitor to it. Both algorithms are then given as numbered steps that match the
  implementation line for line, including the `1/2ˢ` factor and the recurrence `W ← 2W + WXW`, which is
  the modified squaring of Skaflestad and Wright (2009) and follows from
  `𝔄(2Y) = 𝔄(Y) + Y𝔄(Y)²/2`.

  `NativePade`'s coefficients are derived rather than quoted. The `[m/n]` matching condition splits
  into `n` equations that fix the denominator and `m+1` that merely read the numerator off, and one
  coefficient extraction from `Σⱼ(-1)ʲC(n,j)(1+x)^{m+n-j} = xⁿ(1+x)^m` settles both blocks at once. The
  `[6/6]` approximant of `𝔄` is then `p₆ = (P₇ᵉˣᵖ - Q₆ᵉˣᵖ)/z` over `q₆ = Q₆ᵉˣᵖ`. Verified in
  `Rational{BigInt}`: the closed form satisfies all six denominator equations, `aₖ₊₁ - bₖ₊₁`
  reproduces the seven implemented `p₆` coefficients and the six of `q₆` exactly, and `q₆𝔄 - p₆`
  vanishes through `z¹²` with first nonzero coefficient exactly `1/149597947699200` — about
  `8.2e-19` at `|z| ≤ 1/2`, the same order as the Newton–Schulz residual bound of `1.2e-19` derived
  beside it, so the two halves of the accuracy argument are finally on one scale.

  Newton–Schulz is derived as Newton's method on `Z⁻¹ - q₆(Y) = 0` rather than asserted, with the
  residual identity `E_{j+1} = E_j²` and an info box saying why an explicit inverse is used at all: a
  dense CPU implementation would pivot and solve, and the trade being made here is a
  factorization-free denominator against five matrix products, sound only because scaling supplies the
  initial-residual bound.

  The docstrings are **not** a second copy of the chapter. Each says what its algorithm is, when to
  reach for it and what constraint a caller can violate, then links to the section that derives it.
  That is deliberate: the chapter recomputes its tables on every build, a docstring freezes whatever
  was measured when it was written, and two copies of a round-off-level figure can only drift apart.
  Where a docstring does keep a table — `NativePade`'s `θ` sweep — it is because that table is the
  only explanation of a constructor's `@assert`.

- **The elementwise primitives, and the ~40 sites around them, take a container.** A new alias,
  `ParameterContainer{T} = Union{ArrayNamedTuple{T}, NetworkParameters{T}}`, is what they dispatch on;
  `GradientArrayOrNamedTuple` and `OptimizerSolution` are written in terms of it.

  It is used **only where `T` genuinely has to bind** — beside a `Matrix{T}`, an `f̄::T`, a `b::T` —
  because `T` means two different things across the union: for `ArrayNamedTuple{T}` it guarantees that
  every leaf is an `AbstractArray{T}` *and* that the set is flat, while for `NetworkParameters{T}` it is
  a promotion over leaves that may nest to any depth. So a method written on it accepts a nested
  container while rejecting the nested plain `NamedTuple` describing the same network.

  Everywhere else the signature is **`NeuralNetworkParameters.ParameterSet`**, the same union without
  either bound, added upstream in 0.2.2 at this package's request. Sixteen sites here had been spelling
  `Union{NamedTuple,NetworkParameters}` out inline, each with a comment explaining why the narrower alias
  would not do; `AbstractNeuralNetworks` had eight of the same, `GeometricMachineLearning` fifteen, and
  `SymbolicNeuralNetworks` had named it `EquationSet`. One name now, in the package that owns the type.
  This is what raises the compat bound to `NeuralNetworkParameters = "0.2.2"`.

  `test/network_parameters_optimizer.jl` drives a **nested** container — a real network's shape, which
  the flat `NamedTuple` of `test/named_tuple_parameters.jl` does not cover — through every algorithm,
  both retractions and both element types, plus `solve!`, `BFGS` and `DFP`. One of its testsets is the
  statement that the change is behaviour-preserving: a nested container and the flat `NamedTuple`
  describing the same problem reach the same iterates.

  `test/named_tuple_parameters.jl` passes **unchanged**, which is the additive claim: a bare
  `NamedTuple` is still a solution and still takes the same steps.

- **The walks those bodies are written in are `NeuralNetworkParameters`'.** `mapparameters` out of
  place, `mapparameters!` in place. Both recurse on the branches and reach leaves at any depth, so a
  container comes back a container and a flat `NamedTuple` a flat `NamedTuple`, and both check that the
  keys agree at every level — which is what `Base.foreach` would not do, going through `zip` and
  iterating values.

  This branch carried a local copy for most of its life, `_mapleaves`/`_mapleaves!` in
  `src/parameter_walks.jl`, written here because `mapparameters` could not be compiled on the shape
  this package has a named consumer for: its across-children walk was an `@inline`d `Base.tail` chain,
  one specialisation per child over argument types each as long as the branch, and inference on that
  grew as the cube of the width.

  **Retiring it took two upstream releases, not one, and the second only happened because the first
  was measured wrong.** `NeuralNetworkParameters` 0.2.2 wrote those walks out as `@generated` bodies,
  and the figure that said the job was done — `mapparameters(zero, ps)` at "0.00 s" on the 369-entry
  flat set — came from a harness that swept its shapes in one process, so the flat table was reading
  what the nested one had already compiled. Cold, the same call cost **1.51 s** against `Base.map`'s
  0.01 s, and deleting this file on the strength of that figure took a cold `OptimizerCache` on that
  set from **1.57 s to 71.16 s**. A 45× regression read as an improvement for exactly as long as
  nobody ran the tables in the other order.

  What fixed it upstream is a *split* rather than more of the same: `_map_zip`, which is all
  `mapparameters` and `mapstorage` are, is written out to 32 children and hands wider branches back to
  `Base.map`, while the walks that run in an inner loop — `flatten!`, `unflatten!`,
  `foreachparameters`, the out-of-place `unflatten` — stay written out at every width. The rule is
  "in an inner loop or not" and not "wide or narrow": `map` past 32 fields drops to `Base`'s `Any32`
  loop and gives up inference, which for a once-per-cache walk is one dynamic dispatch at the call
  site and for a per-iteration walk would be one per call.

  Measured cold, one shape per process, Julia 1.11.9, on the 369-entry flat set:

  | | 0.5.0 (`map`) | `_mapleaves` retired, before the split | after |
  |---|---|---|---|
  | `_zero` | 0.01 s | 1.42 s | **0.09 s** |
  | `_copy` | 0.01 s | 0.79 s | **0.09 s** |
  | `_similar` | 0.01 s | 1.18 s | **0.10 s** |
  | `GlobalSection` | 0.01 s | 0.90 s | **0.20 s** |
  | `OptimizerCache(Adam)` | 1.57 s | 71.16 s | **2.42 s** |

  The last row is the one to read: it is the entry point `GeometricMachineLearning` reaches without
  going through `flatten`, and `scripts/walk_compile_cost.jl --caches` is where it comes from. It
  **reproduces** — re-measured against `NeuralNetworkParameters` 0.2.3 it is 2.45 s bare and 2.38 s
  wrapped at flat 369 on 1.11.9, and 2.34 s on 1.13 — so the case for retiring the local walk stands
  where it was made. The 0.85 s this release is dearer than 0.5.0 is `mapparameters` against `map` and
  nothing else: an earlier draft of this line called it "the honest price of the container — a
  `ParameterLayout` is built and stored where `map` over a `NamedTuple` needed none", and `AdamCache`
  builds no layout. It reaches `_zero`, `_similar`, `_fill!` and `GlobalSection` and stops. The same
  mistake, attributing a walk's cost to the layout, is what the *Known issues* entry below is about.

  **The four rows above it are not reproducible from the committed harness as it stood**, which is worth
  saying rather than quietly fixing: `scripts/walk_compile_cost.jl` did not print `_zero`, `_copy`,
  `_similar` or `GlobalSection` at all, so where those figures came from cannot be recovered. It prints
  them now, and on 0.2.3 at flat 369 they read 0.04 / 0.01 / 0.01 / 0.01 s — below the column above,
  which is a row order the old script did not have rather than a change in the walk. Treat the first
  three columns as the record of a decision and the harness as the thing that can be re-run.

  The **nested** container is a different matter: `OptimizerCache` on a 16 × 24 network of 384 leaves
  costs 87.56 s, which 0.5.0 cannot be compared against because it raises a `MethodError` on `_copy`
  there — the whole of what this release is about. **It reproduces at 88.59 s against
  `NeuralNetworkParameters` 0.2.3**, whose `parameterlayout` on that shape is 0.87 s, so it was never
  what this file used to say it was. See *Known issues*.

  Deleting the file fixes a latent bug of its own, and that is the part worth keeping. `_as_walkable`,
  the normaliser it put its trailing arguments through, had a **catch-all** where
  `NeuralNetworkParameters`' `_as_namedtuple` has three exhaustive methods — so a tree zipped against a
  *leaf* raised upstream and did not raise here. What happened here instead was worse than raising:
  `map` over a `NamedTuple` and a bare `Vector` matches neither of `Base`'s specific methods, falls
  through to the generic iterator `map`, and `zip`s the branch's *entries* against the leaf's
  *elements*, handing back an `Array`. Measured: `map(f, (a = [1.0], b = [2.0]), [9.0, 9.0])` gives
  `[([1.0], 9.0), ([2.0], 9.0)]`, and a leaf shorter than the branch is silently truncated. Nothing
  here paired a leaf with a branch, so nothing depended on either behaviour.

  Its three uses that were not the walk — `_dot_leaves`, `_block_αmax` and `_linesearch_parameters`,
  each `values(_as_walkable(x))` — need no normaliser at all: `Base.values(::NetworkParameters)` is
  defined upstream, so one `values(x)` serves both members of the union. Two of those three no longer
  take a `values` either, and the first no longer exists: the fold entry below replaces `_dot_leaves`
  and `_block_αmax`'s branch descent with upstream's zipped walk, which normalises the shapes itself.

  `scripts/walk_compile_cost.jl` stays, and **runs each shape in a process of its own now**, which is
  the change that matters more than any row in it. There is no `--cold-mapparameters` flag any more,
  because a number you have to ask for in a special way is a number the default run is getting wrong.
  It is also this package's half of the answer to open issue C9, and what would catch the cliff
  returning.

### Changed

- **`ScaledSquaring` and `NativePade` share one scaling framework.** Each carried its own copy of the
  halving count, the `1/2ˢ` factor and the `W ← 2W + WXW` recurrence, and differed only in what it
  evaluated at the scaled argument. That kernel is now `_scaled_kernel` and the framework is one `𝔄`
  method on `ScaledAlgorithm = Union{ScaledSquaring, NativePade}`, so the code has the
  kernel-versus-framework split the chapter describes. The Taylor kernel is now fully in place as
  well: it had `mul!` and `rmul!` into a scratch matrix followed by `𝔄A += Aⁿ`, which allocated a
  fresh matrix every iteration regardless.

  Behaviour is unchanged — results are bitwise identical across `Float32` and `Float64`, over the
  documented `θ` range, and on the zero matrix — so nothing about accuracy moves. What moves is
  allocation: measured cold on one BLAS thread at `n = 60`, the kernel drops from 362 KiB to 99 KiB
  and the whole `ScaledSquaring` call from 1348 KiB to 1085 KiB. Run times are unchanged. This does
  not close [#67], which is about the denominator, or [#77], which is about the ordering.

- **Julia 1.11 is the minimum**, up from the 1.10 LTS, in step with the rest of this family of
  packages. Nothing here was accommodating 1.10 directly; what the floor buys is that
  `NeuralNetworkParameters` 0.2.2 can be depended on, since its `@generated` walks need 1.11 to be
  inlined and 1.10 will not inline one. The CI matrix is `1.11 / 1.12 / 1.13 / nightly`, so open issue
  **D1** — a 140× compile-time cliff on 1.12 that 1.13 does not have — stays observed rather than
  becoming the floor.

- **`GeometricBase = "0.14.9"`**, which is the release that takes `L2norm` over any array. See the
  `l2norm` entry under *Removed* below.

- **`NeuralNetworkParameters = "0.2.3"`**, up from `"0.2.2"`. 0.2.2 is what the code needs — it is the
  release whose `@generated` walk split let `src/parameter_walks.jl` be retired, and 0.2.3 changes
  `src/layout.jl` and nothing else, so nothing here would fail against 0.2.2. The bound moves because
  the figures this release quotes are 0.2.3's, and admitting 0.2.2 would admit the elevenfold
  `parameterlayout` cliff the *Known issues* entry below says is gone. Source-compatible either way:
  `LeafLayout` lost a field and a type parameter in 0.2.3, and nothing in this package constructs a
  layout by hand or names its parameters.

  Two things it buys that are this package's rather than upstream's, both on the quasi-Newton caches,
  and both measured by the new `scripts/cache_type_cost.jl` — which is a separate file because neither
  is a time, and `walk_compile_cost.jl` forks a process per row in order to measure times honestly.

  `_flat_scratch` gives `BFGSCache`/`DFPCache` four `FlatParameters` buffers, and
  `FlatParameters{T,DT,LT}` carries its `ParameterLayout` as `LT`, so the layout type is a type
  parameter of the cache through `flat::FT` and whatever the layout holds the cache holds:

  | `_flat_scratch` on | type nodes | bytes over the buffers' floor |
  |---|---|---|
  | 369 leaves, bare | 7415 → **2987** | 79 960 → **47 488** |
  | 369 leaves, in a `NetworkParameters` | 7419 → **2991** | 79 960 → **47 488** |
  | 128 leaves, alternating `Matrix`/`Vector` | 2595 → **1059** | 25 856 → **14 592** |
  | one 400 × 400 leaf and one 400 vector | 75 → **51** | 1 283 832 → **480** |

  - **The cache's own type shrinks by 2.5×.** Under 0.2.2's `LeafLayout{N,P}` every leaf's *concrete
    array type* was in the cache's signature.
  - **The cache stops retaining the parameter arrays**, which is the last row. 1 283 832 bytes over the
    floor is the 400 × 400 leaf (1 280 000) plus the 400 vector (3 200) plus 632 of layout: a 0.2.2
    layout held a live reference to each leaf, so the four buffers pinned a second copy of the whole
    parameter set for the lifetime of the cache. On 0.2.3 they retain **480 bytes**, whatever the leaves
    weigh.

  Neither is a run-time cost and `scripts/optimizer_allocations.jl` confirms it: a 20-iteration `solve!`
  allocates within 0.04 % of the same bytes on 0.2.2 and 0.2.3, on all four shapes and both methods.

  What *is* a cost, and the one figure in this release that a quasi-Newton user feels directly:
  `OptimizerCache(BFGS)` on the flat 369-entry set goes **27.88 s → 12.24 s** bare and 17.01 s → 11.70 s
  wrapped, on Julia 1.11.9. That is the cache's `flatten`, which the `Adam` cache does not do — and
  `OptimizerCache(Adam)` on the same set is 2.42 s on 0.2.2 and 2.45 s on 0.2.3, unmoved, as a walk
  should be.

- **`global_rep` and `apply_section` rebuild in the shape of the *parameters*, not of the section.**
  These walks are written with their arguments the other way round from the rest, and it is not
  cosmetic. `GlobalSection(::NetworkParameters)` deliberately returns a plain tree — a section is not a
  parameter — so a walk driven by the section hands back a plain *nested* `NamedTuple` for a container.
  That shape is neither an `ArrayNamedTuple` (its values are branches, not arrays) nor a container, so
  no alias here covers it and `_copyto!(gradient_array(cache), ·)` has no method for it. What these two
  produce is a point and a gradient, and a parameter set has the parameters' shape.

- **The section-side `copyto!` methods come in pairs.** `GlobalSectionNamedTuple` is flat by
  construction, and a container's section tree is nested; "a `NamedTuple` of `GlobalSection`s to any
  depth" is a recursive type Julia cannot express, so there is no widening of that alias that covers
  both. The *other* side carries the dispatch instead, which it can because a container is a type with
  a name rather than an alias for `NamedTuple`. That is the one place where taking the container bought
  this file something beyond a wider signature.

- **`l2norm` and `solution_scale` on a parameter set are recursive** rather than `map` + `sum` over one
  level. Over a container the quantities to combine in quadrature are at the *leaves*; combining its
  layers instead would have handed `l2norm` a whole layer, and every stopping criterion of `solve!` is
  computed from these.

  The recursion itself allocates nothing, and as of this release neither does `l2norm` of a parameter
  set. The 32 bytes per matrix leaf it used to cost were the `vec` in `l2norm(a::AbstractMatrix)`, one
  of the two pirated methods of **#16** group 1; the entry under *Removed* below is what took them
  upstream, and `test/flat_buffer_allocations.jl` asserts the exact zero rather than "one wrapper per
  matrix leaf". An earlier draft of this entry said the fix "belongs with the upstreaming those two
  methods are waiting for" — it did, and the upstreaming is in this wave.

- **`_manifold_αmax` descends a branch** instead of writing it off as "not a `Manifold`". Every
  top-level value of a container is a *layer*, so without this a container would have got `Inf` — no
  step ceiling at all — for exactly the parameter shape a network has, and issue A1b would be back for
  it. A flat `ArrayNamedTuple` never reaches the new method, its values being arrays by construction.

- **`NeuralNetworkParameters` moves to `"0.2.4"`**, from `"0.2.3"`, for the zipped `foldparameters` and
  `foldstorage` the *Fixed* entry on the four folds is about. A floor and not a widening: the four folds
  and `_dot`'s element type call into 0.2.4 unconditionally, so 0.2.3 is an `UndefVarError` rather than a
  slower path. Nothing else in the resolution moves with it.

  Also imported for the first time: `parameter_eltype`, which is how `_dot` gets an element type now that
  it no longer takes one off its signature. Neither the folds nor it are re-exported, for the reason the
  `using` block in `src/GeometricOptimizers.jl` gives about `flatten`.

### Fixed

- **`_dot` of two horizontal lifts whose element types differ returned the *ambient* product, at twice
  the right value.** Silently: it did not raise, and no test could see it, because every assertion on
  that path checked a type or compared two spellings of the same element type.

  `AbstractLieAlgHorMatrix{T} <: AbstractMatrix{T}`, so a `Float32` lift beside a `Float64` one missed
  the alias that binds a `T` — `LiftOrNamedTuple{T}` needs one `T` for both — and fell through to
  `_dot(::AbstractVecOrMat, ::AbstractVecOrMat)`, which is `LinearAlgebra.dot`. That is the ambient
  Frobenius product, and it counts each off-diagonal block of a lift twice. `St(6, 3)`:

  | | before | after | `dot(flatten(a), flatten(b))` |
  |---|---|---|---|
  | `_dot(lift{Float32}, lift{Float64})` | 5.504356027190567 | **2.7521780135952834** | 2.7521780135952834 |

  Exactly the factor of two `docs/src/linesearch_on_manifolds.md` gives a section to — "paired
  ambiently, the slope came out as ``2\varphi'(\alpha)`` where ``\varphi'(\alpha)`` was wanted" — and it
  reaches the three quantities that chapter names: `trial_slope`, the quasi-Newton denominator
  ``\delta^\mathsf{T}\gamma``, and the predicted decrease. A mixed-precision solve would have searched
  along a curve whose derivative was doubled.

  The `_dot` widening recorded under *Removed (breaking)* is what fixes it: `DottableSet` binds no
  element type, so the pair reaches `foldstorage` over the free parameters like every other one does.
  It works because `parameter_eltype` recurses — its `AbstractArray` method asks `freeparameters`
  before falling back to `eltype`, so a lift answers with the promotion over its blocks rather than
  with the `Union{}` catch-all.

  **Found by review of that widening rather than by the widening itself**, which is why it is recorded
  separately: that entry claimed the differing-eltype pair "used to be a `MethodError`", and that was
  true of two `NamedTuple`s and two containers and not of two lifts.
  `test/flat_buffer_allocations.jl` now asserts the *value* against the flattening for that pair, and
  asserts that the ambient product is the other number, so the assertion cannot be satisfied by both.
  A same-eltype pair is the control; it was never affected, which is the whole reason this survived.

- **The flat buffers are no longer allocated per call.** Every quantity a quasi-Newton method forms
  lives in the *flattened* coordinates — `Q` is sized by the length of the flattening, `outer!` forms
  its outer products there, `_dot` pairs there — while the parameters are a `NamedTuple`, a container,
  or a horizontal lift of the ambient shape. Each crossing built a fresh flat vector: two per `_dot`,
  two per `outer!`, one plus a `ParameterLayout` per `_mul!`, one more for the `γ` of each `update!`.

  Two different fixes, because two different things were wrong.

  - **`_dot` needed no buffer at all**, which is the better half: `dot` of two flattenings is the sum
    of the per-leaf `dot`s, so the sum can be taken without the vectors. It is also the half that
    matters most — `_dot` is the hottest of the sites, once per line-search trial slope and once per
    `OptimizerStatus` — and it reaches *every* cache, including the first-order ones, where a buffer on
    the quasi-Newton caches would not have.

    The summation order changes with it, per leaf and then across rather than once over the
    concatenation. Both are ``\sum_i a_ib_i`` and they differ at round-off;
    `test/flat_buffer_allocations.jl` pins the two against each other, and
    `test/optimizer_convergence/svd_optim.jl` — where `_dot` feeds `curvature_is_usable`'s relative
    test and the line search's ``\varphi'`` — is unmoved.

  - **`outer!` and `_mul!` genuinely need the flat form**, so `BFGSCache` and `DFPCache` carry buffers
    to write into: one field and one unbounded type parameter each, a `NamedTuple` of
    `NeuralNetworkParameters.FlatParameters` built from `_zero(x)` and not `x`, for the reason the
    `flatlength(_zero(x))` beside it gives. `FlatParameters` rather than a bare `Vector` because it
    carries its own layout and keeps it through `similar`, which is what retired the `parameterlayout(c)`
    call the deleted `_mul!` methods made. See `_flat_scratch`.

    `nothing` for an `AbstractVector` solution, where the parameters *are* the flat coordinates and
    buffering would add a copy per iteration and buy nothing.

  `γᵀQγ` goes with them: `dot(γ, Q, γ)`, the three-argument `dot`, where `Δg2' * Q * Δg2` materialised
  `Q * γ`.

  `test/flat_buffer_allocations.jl` pins each site at exactly zero, for all four shapes of solution and
  both methods. What that is worth end to end, from `scripts/optimizer_allocations.jl` — a 20-iteration
  `solve!`, bytes allocated, Julia 1.11.9, Apple M4 Max.

  **Three columns, and the middle one is why.** An earlier version of this table had two, and said "both
  columns re-measured […] so the two are comparable rather than merely recorded". They were not
  comparable: the 0.5.0 column resolved `NeuralNetworkParameters` **0.2.1** and this release's resolved
  0.2.2, and 0.2.2 is the release that fixed *upstream's* D13 and D17 — `flatten!`/`unflatten!` and
  `mapparameters!` allocating past about forty children. So the table charged this release for an
  improvement that was mostly upstream's. Holding the dependency fixed at 0.2.3 separates them:

  | | 0.5.0, NNP 0.2.1 | 0.5.0, NNP 0.2.3 | this release, NNP 0.2.3 |
  |---|---|---|---|
  | `BFGS`, `Vector` | 36 232 | 28 616 | **22 536** |
  | `BFGS`, bare `Manifold` | 1 474 408 | 1 103 000 | **1 056 760** |
  | `BFGS`, flat `NamedTuple` | 2 431 912 | 1 694 072 | **1 559 832** |
  | `BFGS`, container | `MethodError` | `MethodError` | **1 566 072** |
  | `DFP`, `Vector` | 35 432 | 27 640 | **21 240** |
  | `DFP`, bare `Manifold` | 1 474 888 | 1 102 024 | **1 055 464** |
  | `DFP`, flat `NamedTuple` | 2 425 608 | 1 684 936 | **1 550 216** |
  | `DFP`, container | `MethodError` | `MethodError` | **1 556 456** |

  The first column is the old one reproduced **byte for byte** by pinning 0.2.1 against the same 0.5.0
  worktree, which is what identifies the confound rather than merely suspecting it. Read across the flat
  `NamedTuple` row: 2 431 912 → 1 559 832 is 872 080 bytes, still about a third — but **737 840 of them
  are upstream's** and 134 240 are this release's, so roughly a sixth of the saving is ours. The `Vector`
  row is where the split is closest to even, 7 616 against 6 080, and it is also the row with no
  parameter tree at all: `flatten(T, ::Vector)` copies, and `Δg2' * Q * Δg2` allocated there too.

  **This does not change what the code does or whether it should stay.** The flat sites are at exactly
  zero and `test/flat_buffer_allocations.jl` asserts it site by site; what changes is the size of the
  claim, and 6 712 bytes an iteration on the shape `GMLDatasets` uses is what removing four flat vectors
  per `update!` is actually worth. The remaining 1.56 MB is the gradient evaluation and the parameter
  trees, which is what *Known issues* has always said.

  The figures moved twice while this branch was in review, and both moves are the walk rather than the
  weather. First, `_mapleaves!` became `foreachparameters`: the discarded result tree cost one
  `NamedTuple` per branch per call, worth about 17 000 bytes on the parameter-set rows and 194 000 on
  the container ones. Then `_mapleaves` itself went, and `l2norm` stopped taking a `vec` per matrix
  leaf, worth another 16 000 and 32 000. The `Vector` and `Manifold` rows have no branches at all and
  moved by neither — which is what says the difference is where it is claimed to be.

  The 0.5.0 column is within 0.06 % of the figures recorded before it was re-measured (36 312 against
  36 232, 2 430 488 against 2 431 912, and so on), the residue being the Julia version the first
  measurement was taken on. That is a *reproduction*, and it is recorded because six measurements in
  this file's own catalogue have failed to be.

  And it reproduced a third time, which is how the middle column above got its meaning: pinning
  `NeuralNetworkParameters` 0.2.1 against that same 0.5.0 worktree returns **36 232 / 1 474 408 /
  2 431 912 / 35 432 / 1 474 888 / 2 425 608**, byte for byte. A figure that reproduces exactly under a
  dependency you did not think you were varying is the strongest evidence available that the dependency
  is what the comparison was measuring. Neither reproduction was wrong; between them they say the
  measurement was sound and the *attribution* was not, which is the same distinction the layout entry
  under *Known issues* turns on.

- **`test/flat_buffer_allocations.jl` was measuring its own harness.** Every `@allocated` in it sat in
  the body of a `@testset`, with only the *call* inside a function. A `@testset` body is a closure and a
  `for` inside one captures its loop variables, so what those twelve assertions measured was the boxing
  of the arguments on the way in. On Julia 1.13 the boxes are elided and all twelve passed; on 1.11 they
  are not, and all twelve failed — 16 bytes for `_dot`, 32 for the secant pair. Nothing in `src/` was
  wrong.

  It matters because 1.11 is the floor now, so the file would have failed outright, and because the
  file's own header states the rule it was breaking. The `@allocated` is *inside* each `_measured_*`
  function now, each of which warms the call before measuring it, and the assertions read
  `@test _measured_dot(a, b) == 0`.

  This is the second time this exact mistake has been caught in this ecosystem by writing the rule down
  and then not following it — `NonlinearIntegrators`' `test/quality/inference_and_allocations.jl`
  records the same one, where it inflated a figure from 11 424 bytes to 31 411.

- **The four folds over a parameter set are upstream's zipped fold, and the 26–71 s compile cliff on
  Julia 1.12 and 1.13 is gone.** This was a *Known issue* of this release until
  `NeuralNetworkParameters` 0.2.4, and the entry that stood here is replaced by this one. Issue [#70],
  upstream [NeuralNetworkParameters#19][nnp19].

  `l2norm`, `solution_scale` and `_dot` were `Base.tail` recursions written here, for one reason: there
  was no *zipped* `foldparameters`, so a consumer wanting `Σ aᵢbᵢ` or `Σ f(aᵢ)²` over a parameter set had
  to write the recursion itself. A branch of `k` children yields `k` specialisations whose argument types
  are each `O(k)` long — twice over for a zipped fold, which is why `_dot` was about 2.2× the other two
  on every version — and at `k = 369` that is 26 to 71 s of inference. 369 entries in one flat
  `NamedTuple` is not a synthetic width: it is the MNIST transformer of `GMLDatasets`, the consumer this
  file has been quoting all release.

  **There were four such folds, not three.** `_manifold_αmax` is the fourth, and #70's own count missed
  it: a zipped `Base.tail` chain, positional over `values`, and the only one of the four on the
  *per-iteration* path, through `linesearch_parameters`. It was also not a row in
  `scripts/walk_compile_cost.jl`, so replacing only the three the issue named would have made the sweep
  report an all-clear that a manifold or `NamedTuple` solve on a 369-wide set did not have. It has a row
  now.

  `scripts/walk_compile_cost.jl`, cold, one process per cell, flat 369, seconds. The `0.2.3` columns are
  the *Known issue* being closed and are kept as the "before", since a future reader comparing against
  them is how the cliff coming back would be noticed:

  | | 1.11.9 | 1.12.7 | 1.13.0-rc3 |
  |---|---|---|---|
  | `l2norm`, was | 0.69 | **26.44** | **35.50** |
  | `l2norm`, now | **0.87** | **1.27** | **0.95** |
  | `solution_scale`, was | 0.63 | **26.07** | **35.14** |
  | `solution_scale`, now | **0.50** | **0.48** | **0.52** |
  | `_dot`, was | 1.47 | **57.34** | **70.98** |
  | `_dot`, now | **1.71** | **2.04** | **1.59** |
  | `αmax`, now | **0.03** | **0.03** | **0.03** |
  | **sum, was** (three folds) | **2.79** | **109.85** | **141.62** |
  | **sum, now** (four folds) | **3.11** | **3.82** | **3.09** |

  So 29× on 1.12 and 46× on 1.13, and **the three columns now agree**, which is the pass condition the
  sweep's header states. The nested 16 × 24 shape, which never had the cliff, is unmoved: 0.25–1.07 s
  across all three.

  **And on 1.11 it is slightly dearer**, which is the honest half of the table: 0.87 s against 0.69 for
  `l2norm` and 1.71 against 1.47 for `_dot`, about a third of a second over the four. A generated body at
  literal indices is not free, it is merely not quadratic. That is the trade, and 1.11 was the version
  that had nothing to gain.

  Two things fall out of the replacement rather than being aimed at, and both are guarantees the old code
  said it lacked:

  - **The pairing is by key, and the widths are checked** — in upstream's *generator*, so both cost
    nothing at run time and a mismatch raises before the fold is specialised. `_dot` and
    `_manifold_αmax` paired positionally over `values` and checked neither; `_dot`'s comment said this
    was where such a check would go if one were ever wanted. Key *order* is the case that matters, since
    that one produced a number rather than an error. Pinned in
    `test/neural_network_parameters_protocol.jl`.

    **`_manifold_αmax` bounds its first argument to a `ParameterSet` so that the guarantee cannot be
    spelled around**, and that bound was added on review rather than with the fold. Upstream pairs a
    keyed branch by key and a `Tuple` branch *positionally* — a `Tuple`'s blocks have no keys to agree
    on — so an unconstrained signature still accepted `_manifold_αmax(values(sol), values(δ), c)`, which
    is how every call site was spelled until this release, and folded it positionally. On a two-block
    set with the direction's keys crossed: `3.12` by key, `ArgumentError` by key with the sets given
    whole, and `6.40` through `values`. The four-method recursion this replaced made that call
    unspellable by running out of methods, so the bound is not new strictness — it is the strictness the
    deletion dropped. `_dot` needs no such bound; its narrowest signature is already `DottableSet`.
  - **The grouping of the leaves no longer shows in the sum.** Upstream threads its accumulator through
    the nested branches, so a left fold over a tree is the left fold over the flat leaf list whatever the
    tree's shape — where the recursion this replaced was a right fold that happened to align. The same
    numbers written flat, written nested and wrapped in a container pair to the same `Float64` exactly,
    and `test/flat_buffer_allocations.jl` asserts `==` for the three.

  Allocations are unchanged at zero, and that is now pinned at the width where it could fail: a
  de-specialised `op` costs 3 088 bytes at arity one and 6 144 at arity two on a 369-leaf set, where the
  three small shapes the file used to test would have shown 16 to 48 and could have passed while boxing.
  Seven shapes for `_dot`, and `solution_scale` and `αmax` are pinned for the first time.

[nnp19]: https://github.com/JuliaGNI/NeuralNetworkParameters.jl/issues/19
[#70]: https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/70

- **`AdamCache`'s four-argument constructor cost 81 s of a nested container's 88 on Julia 1.11.9, and
  now costs 3.** This was a *Known issue* of this release, which named splitting the constructor as "the
  obvious thing to try" and did not try it. It has been tried. Splitting alone did nothing; splitting
  **and** forbidding inference to cross the boundary is the fix.

  `OptimizerCache(Adam, ps)` on the 16 × 24 nested container in a `NetworkParameters`, cold, one process
  per cell, `scripts/walk_compile_cost.jl --caches`. Both columns measured on *this* branch, so the only
  variable is the constructor:

  | | before | after |
  |---|---|---|
  | 1.11.9 | 88.23 s | **6.87 s** |
  | 1.12.7 | 12.65 s | 17.35 s |
  | 1.13.0-rc3 | 15.14 s | 20.65 s |

  Attributed by `scripts/adam_cache_attribution.jl` on 1.11.9, the constructor's own body goes from
  **81.49 s to 2.91 s**, and everything around it is unmoved.

  **The fix is two things and neither works alone**, which is the part worth recording. The `new` — ten
  fields, four large type parameters — moves into `_adam_cache`, reached with every member already
  computed and passed in, so that frame infers from its own signature rather than through the tree that
  built them. That change *by itself* measured **84.37 s against 81.49**, i.e. nothing, or slightly
  worse. Marking `_adam_cache` `@noinline` on top of it takes it to 2.91 s. So it is not the split and it
  is not the annotation; it is the two together, the annotation being what stops inference simply
  re-crossing the boundary the split created.

  That is worth setting beside open issue **D1**, whose shape this is and whose `@noinline` control
  *failed* (925 s against 940 s). The difference is where the barrier goes: D1 put it around the
  construction, leaving the expensive composition intact on the far side, while this puts it between the
  composition and the `new`. D1's own successful control was flattening the nesting so each frame infers
  from its signature — which is what the split does — so both halves here have a precedent in D1, and
  neither precedent worked on its own.

  **And it costs 5 s on 1.12 and 1.13**, which is the honest half. `@noinline` is a real instruction and
  the versions that inferred the composition perfectly well now pay for a separate specialisation. The
  trade is −81.4 s on the compat floor against +4.7 and +5.5 above it: the worst cell across the three
  supported versions goes from 88.23 s to 20.65, and the spread collapses from 88/13/15 to 7/17/21. A
  version-dependent `@noinline` was not attempted — it would be a `@static if VERSION` in the hot
  constructor of the default optimizer, and this file has enough version cliffs recorded in it to be
  wary of encoding one in dispatch.

  `OptimizerState(Adam)`, `OptimizerCache(BFGS)` and `OptimizerState(BFGS)` are unmoved on every version.
  `MomentumCache` carries the same shape per `gradient_optimizer.jl:30` and is **not** changed here: it
  is not on the sweep and was not measured, so it is the next thing to look at rather than something to
  assume.

### Removed (breaking)

- **Two pirated `Base.copyto!` methods are gone, which is two of the three surviving sites of [#16]
  group 3.** `copyto!(::GlobalSectionNamedTuple, ::ParameterContainer)` and
  `copyto!(::NamedTuple, ::NetworkParameters)` are `_copyto!` methods now, at the same signatures, so
  dispatch resolves exactly as it did.

  These needed no coordination to remove, which is what distinguishes them from the third site. Every
  caller already went through `_copyto!`. The call sites that reach *these two signatures* — not the
  package's twenty-odd `_copyto!` calls in total — are three here
  (`src/manifold_optimizers/gradient_optimizer.jl:151`,
  `src/manifold_optimizers/momentum_optimizer.jl:141`,
  `src/manifold_optimizers/scalar_moment_adam_optimizer.jl:234`) and six in
  `GeometricMachineLearning` (`src/optimizers/optimizer.jl:233-245`) — checked against the working copy
  rather than assumed. The two `Base.copyto!` methods existed only to be forwarded to by the two
  `_copyto!` one-liners that are also gone. `copyto!` is still what is handed to `mapparameters!` as the
  *leaf* operation, and that is not piracy: at the bottom of the walk a pair is two arrays, which is
  `Base`'s own method, or a `GlobalSection` and its anchor, which dispatches on a type of this package's.

  Breaking in the sense that `copyto!(a_section_tree, some_parameters)` spelled with `Base.copyto!` no
  longer resolves. Nothing in this package, `GeometricMachineLearning` or `GMLDatasets` spelled it that
  way, and it was neither exported nor documented.

- **Four `outer!`/`_mul!` methods are gone, and one of them was a type-piracy site of [#16].** With both
  always reached through the flat buffers, nothing in `src/`, `test/`, `docs/` or `scripts/` called
  `outer!` on a [`ParameterContainer`](@ref) or on an `AbstractLieAlgHorMatrix`, or `_mul!` on either —
  and nothing in `GeometricMachineLearning` or `GMLDatasets` ever did. The elementwise
  `_mul!(c::ParameterContainer, a::ParameterContainer, b::ParameterContainer)` goes with them, having
  had no caller before this release either.

  Deleting the container `outer!` **retires one of the five sites #16 group 3 tracks** — `outer!` is
  `SimpleSolvers`' generic and this package owns neither arm of the union. That is possible for this one
  and not for the group, and the reason is worth stating: `outer!` is internal to the quasi-Newton
  caches, so no consumer calls it and no consumer has to change. The other four are on generics a
  consumer does reach.

  The ambient-versus-intrinsic reasoning the lift method documented has moved to `_flat_scratch`, where
  the flat form now lives; `docs/src/linesearch_on_manifolds.md` points there.

- **`update!(::BFGSState, ::Gradient, x, retraction)` is gone.** It had no caller in `src/`, `test/`,
  `docs/` or `scripts/`, and none in `GeometricMachineLearning` or `GMLDatasets` either: for a
  `BFGSState` the live path is `update!(state, opt, x)`, which reaches the six-argument method and
  hands it `problem(opt).F(x)` directly.

  It is worth naming for what it did rather than because it is missed. It set `f̄` with
  `gradient.F(flatten(T, x)[1])`, and `gradient.F` is the closure `_x -> F(unflatten(layout, _x))` — so
  that line flattened `x` and unflattened it again to compute `F(x)`, allocating twice for a value the
  caller already had. 0.5.0's *Known issues* counted it among the sites that wanted a scratch buffer on
  the state; taking `f` as an argument is the fix, and a buffer would only have made the round trip
  cheaper. **`BFGSState` gains no field and no type parameter**, which is a departure from what that
  entry said the work would be.

- **`l2norm` and `solution_scale` take any parameter shape, not just a solution's.** They dispatched on
  `ParameterContainer`, which leaves out the nested plain `NamedTuple`; `_sumsq_leaves` recurses, so
  covering it costs nothing, and leaving it out cost something. `GeometricBase.l2norm` is variadic, so an
  uncovered `NamedTuple` did not raise a `MethodError` naming `l2norm` — it was splatted into
  `L2norm(::NamedTuple, ::Matrix, ::Matrix, …)` and reported against a function the caller never named.

  **`_dot` is widened with them after all**, and the paragraph that stood here saying it was
  "deliberately not" is retracted. The reason given was sound and is simply no longer binding: `_dot`
  returned `T(...)`, so `T` had to bind, and `ParameterContainer{T}` was the alias that bound it.
  Accumulating in `zero(T)` rather than converting after the fact removes the need for the conversion,
  and `NeuralNetworkParameters.parameter_eltype` supplies the element type where no `T` binds — so the
  nested bare `NamedTuple` is covered, and the sweep's `MethodError` row is a figure now. See the fold
  entry below. The pair whose element types *differ* is covered with it, by promotion over both sets,
  where for two `NamedTuple`s or two containers it used to be a `MethodError` — and, for two *lifts*,
  something worse than a `MethodError`. That last case has its own *Fixed* entry above, and it is the
  reason this widening is not only a widening.

  Two methods and not one widened signature, which is measured rather than stylistic:
  `parameter_eltype` is upstream's `@generated` `promote_type` chain, and on a **bare** `NamedTuple` of
  369 entries it costs 6 144 bytes a call even though it infers to `Type{Float32}`. That is the flat
  MNIST shape, and `trial_slope` is the hottest caller in the package. So the method that binds `T` on
  its signature keeps it — free, and it covers every shape that worked before plus the wide flat one —
  and `parameter_eltype` is confined to the method for the shapes that have no such parameter, which are
  the nested ones, whose branches are narrow enough that it folds to nothing.
  `test/flat_buffer_allocations.jl` pins both paths at zero on seven shapes.

- **`scripts/walk_compile_cost.jl` ran, and then swept the axis it was comparing across.** As first
  committed it died on its first table, before printing anything: `map(zero, ·)` on a *nested* set hands
  `zero` a whole layer, which is the very claim the script exists to demonstrate, so every row that
  raises is caught and reported as a row now rather than raising. That is how the `l2norm` gap above
  surfaced, and it is why the exception rows are kept: the elementwise primitives turning a nested bare
  `NamedTuple` away is a statement about `ArrayNamedTuple` being flat by construction, not a hole in the
  harness.

  It now sweeps **shape × wrapping**, four cells and a process each, where it swept flat-bare against
  nested-wrapped and called the difference nesting. `--gradient` is a third mode for the one row that
  cannot share a process with anything, and `--caches` gained the `BFGS` rows, which are the ones that
  flatten. See *Known issues* for what the one-axis sweep cost, which is the reason for all of it.

  The nested set is also built with **distinct keys per block** now — sixteen branches of sixteen types,
  which is what a network has, against sixteen of one type compiled once. That is a change to what the
  figures are *of*, so: it moves the two rows that can be compared by less than a cold measurement's
  spread, `parameterlayout` at 16 × 24 wrapped on 0.2.2 reading 14.28 s against the 13.91 s recorded
  before and `OptimizerCache(Adam)` 85.70 s against 87.56 s.

- **`add!` on a parameter set is deleted rather than narrowed.** It was `::NamedTuple` ×3 and had become
  `::ParameterContainer` ×3, which drops a nested plain `NamedTuple` and any layer whose weights do not
  share one element type — the only signature in this release that got *narrower*. It had no caller in
  `src/`, `test/`, `docs/` or `scripts/`, and `GeometricMachineLearning` deleted its own `NamedTuple` arm
  of `AbstractNeuralNetworks.add!` in 0.7 for the same reason.

- **One quadrature fold, not two.** `l2norm` and `solution_scale` each carried a four-method copy of the
  same recursion, differing only in the leaf function; both call `_sumsq_leaves(f, x)` now, which is one
  method over `NeuralNetworkParameters.foldparameters`. See the *Fixed* entry on the four folds for the
  compile figures and for why the `Base.tail` recursion this began as did not survive the release.

  `foldparameters` and emphatically not `foldstorage`, which is the walk `_dot` wants. `foldstorage`
  descends past a leaf into the numbers it stores, and `solution_scale(Y::Manifold)` is `√size(Y, 2)` —
  a *nominal* value that has nothing to do with those numbers. It is the one leaf method whose answer
  would change; `l2norm` of a lift or of a `VectorStorageMatrix` is over the free parameters either way.

  Its `f` is still annotated `::F where {F}`, and **that annotation is no longer load-bearing** — the
  claim that stood here is corrected. It was load-bearing for the four-method version, where two methods
  only *passed `f` along* and Julia does not specialise on a function argument it never sees called, so
  `f` arrived boxed and each leaf cost a dynamic dispatch: 128 bytes against 64 on the mixed set, which
  #69's `test/flat_buffer_allocations.jl` caught. The single method closes over `f` instead, and a
  closure is a `new`, which counts as a use — measured, the annotation now changes nothing on any shape.
  It is kept because the obligation is real for whoever hands an `op` on: upstream's `foldparameters`
  docstring says so, its own `op` slot does de-specialise, and that costs nothing only because it is
  `@inline` and folds into the caller. Put a `@noinline` between the two and it is 3 088 bytes at arity
  one and 6 144 at arity two on a 369-leaf set.

  (An earlier draft of this entry reported 0.01 s and 0.00 s for the compile cost, which was the warm
  figure the old harness produced, and then 0.57 s against 0.00 s, which had the nested figure from a
  run that had already compiled the flat one. The figure that replaced those — "about 0.65 s, which is
  the fold's own `k³`, at a width where a *fold* still gets away with it" — was measured correctly and
  was still wrong about the thing that mattered, being true only on 1.11. That is what the *Fixed* entry
  below is about.)

- **`l2norm(::AbstractMatrix)` and `l2norm(::AbstractFloat)` are gone, upstream.** They were
  **issue [#16] group 1**, and the plainest piracy in the package: `l2norm` is `GeometricBase.Utils`'
  (`SimpleSolvers` only re-exports it) and both argument types are `Base`'s, so every package that
  loaded this one inherited them. Their own comment said where they belonged.

  `GeometricBase` 0.14.9 takes `L2norm(x::AbstractArray)` where it had `AbstractVector`, which is the
  matrix method with the `vec` removed. The `AbstractFloat` one turned out to be **redundant as well as
  pirated**: `L2norm(x::Real) = x^2` and `l2norm(x) = √L2norm(x)` were already `abs` for any `Real`, so
  nothing ever needed it.

  Removing the `vec` is not only ownership. `vec` of a `Matrix` allocates a 32-byte reshape wrapper, so
  `l2norm` of a parameter set cost 32 bytes per matrix leaf on every stopping criterion of every
  iteration of `solve!`; it is zero now, for a lift, a flat `NamedTuple`, a container and a plain set of
  vectors alike, and `test/flat_buffer_allocations.jl` says so as an exact equality.

  This is the whole of group 1. Groups 2 and 3 are unmoved — see *Known issues*.

- **One shape normaliser, not one and a half.** `_as_blocks` (`linesearch_problem.jl`) and
  `_as_walkable` (`parameter_walks.jl`) were the same function under two names in two files; the first
  went earlier in this release and the second went with the file. Neither is replaced, because
  `Base.values(::NetworkParameters)` is defined upstream and one `values(x)` serves both members of the
  union.

- `apply_section!(Y, λY::NamedTuple, Y₂)` widened two of three slots to `Any`, where it accepts a
  `ParameterSet` and fails inside the walk for anything else. Named now.

### Known issues

- **A solve is not allocation-free, and this release does not make it one.** The flat vectors are gone;
  what remains is the gradient evaluation and the parameter trees `global_rep` and
  `retraction_differential` build per line-search evaluation in `trial_slope`. A 20-iteration `solve!` on
  the flat `NamedTuple` problem still allocates 1.56 MB, which is essentially all of it: this release
  removed 6 712 bytes an iteration. See the three-column table under *Fixed*, and note that most of what
  its two-column predecessor claimed was upstream's rather than ours.

  The third item that stood here — "the `map` inside the elementwise walks returning a tree of results
  that is then discarded", 992 bytes per `update!` — is **fixed** in this release: `_mapleaves!` is
  `NeuralNetworkParameters.foreachparameters`. See the review findings above.

- **The walk is upstream's now, and the file that held the local copy is gone.** The entry that stood
  here in an earlier draft of this release — "`src/parameter_walks.jl` should be
  retired in favour of `NeuralNetworkParameters.mapparameters`" — is **done**, and the file is deleted.
  See the walks entry under *Added* above, and open issue **D9**, which is closed with it.

- **The cost this entry used to describe was one unused type parameter upstream, and the diagnosis
  here was wrong in every part.** What stood here said that building a layout for a *nested* container
  cost about 88 s, that the cause was `NeuralNetworkParameters.parameterlayout`, that it was "the price
  of the property that package exists to provide", and — in a list headed *recorded so they are not
  tried again* — that erasing `LeafLayout`'s prototype type parameter "would not help here". Erasing it
  is what fixed it, in `NeuralNetworkParameters` 0.2.3, and the compat bound moves to `"0.2.3"` for it.

  `LeafLayout` carried a `prototype` field that nothing read — a `LeafLayout` is by construction the
  case where `freeparameters(x) === x`, so `rebuild` on it is the identity — and its type parameter put
  each leaf's *concrete array type* into the layout type of every branch above it. Upstream counts 1849
  nodes in the type tree of a 369-leaf wrapped layout against 742 without it.
  `_layout(::NetworkParameters, ::Int)` is where a caller paid, inferring through the child walk's whole
  return type to wrap its result, and inference on such a type grows faster than the type does.

  **Only the wrapped shape has such a caller, which is why this entry's table could not see it.** That
  table compared a bare flat `NamedTuple` against a nested `NetworkParameters` and read the difference
  as a cost of *nesting*. Both axes moved at once. Swept properly — `scripts/walk_compile_cost.jl` runs
  shape × wrapping now, four cells, one process each — the wrapper is the whole of it and nesting is not
  a cost at all. Julia 1.11.9, seconds, `0.2.2 → 0.2.3`:

  | | `parameterlayout` bare | `parameterlayout` wrapped | `flatten` bare | `flatten` wrapped | **total, wrapped** |
  |---|---|---|---|---|---|
  | flat, 369 entries | 1.34 → 1.03 | **14.08 → 1.04** | 15.39 → 3.98 | 4.83 → 3.78 | 18.91 → **4.82** |
  | 16 × 24, 384 leaves | 1.24 → 0.88 | **14.28 → 0.87** | 14.05 → 1.86 | 1.94 → 1.59 | 16.22 → **2.46** |

  Read the bare `parameterlayout` column on 0.2.2: **1.24 s nested against 1.34 s flat**, at the same
  leaf count, where wrapping either of them costs a factor of eleven. Nesting was never the variable.
  On 0.2.3 all four cells agree, and the nested set comes out slightly *cheaper* than the flat one.

  The `flatten` columns are the other half, and they are why the old entry could be written at all: on
  0.2.2 the two wrappings split nearly the same total between different entry points — 1.34 + 15.39 =
  16.73 s bare against 18.91 s wrapped at flat 369 — so whichever one you measured, the other had
  absorbed the difference, and a one-axis sweep could produce a coherent wrong answer. Taking the type
  parameter out reduces the *total*, by 3.9× at flat 369 and 6.6× at 16 × 24.

  Of the three explanations that entry listed as tested-and-wrong, the first two stand and were
  answering the wrong question anyway, having compared a nested-wrapped type against a flat-bare one.
  The third was the answer. Its evidence is still sound — alternating `Matrix` and `Vector` leaves cost
  11.32 s against 13.9 s homogeneous, so leaf **diversity** is not the driver — but it never compared
  the layout type with and without the parameter, which is where the elevenfold difference was. A
  negative result about one thing was written down as a negative result about a neighbouring one, in the
  one kind of note whose whole purpose is to stop the work being redone.

  **The lesson is not about the clock, and that is what makes it new.** D16 and D19 upstream, and this
  file's own harness fix in 0.6.0, were all about measuring cold and measuring the right process. This
  one was measured cold and in the right process and was still wrong, because the confound was in *which
  two things the table's two columns were*. `scripts/walk_compile_cost.jl` sweeps both axes now, and its
  header records the inversion: agreeing columns are the pass condition, and a gap reappearing between
  bare and wrapped is what the sweep exists to catch.

  **The one piece of advice that entry gave survives with its reason replaced.** "Use `flatlength`
  wherever only the size is wanted" was justified there by the clock, 1.19 s against 13.22 s. Upstream's
  own `flatlength` docstring now measures 1.03 s against 1.05 s. The reason to prefer it is the `Int` it
  returns, so that nothing downstream of the call has to infer through a layout type — which is a claim
  about the caller's code, not about any release of upstream. `alloc_h` (`bfgs_state.jl:45`) does;
  `_flat_scratch` needs the layout itself and cannot, and now says so.

  Tracked upstream as [NeuralNetworkParameters#15][nnp15], fixed in [#18][nnp18].
  [NeuralNetworkParameters#16][nnp16], which this entry used to point at, is closed as **not a defect**:
  `parameterlayout` never was superlinear in the leaf count of a nested set.

[nnp15]: https://github.com/JuliaGNI/NeuralNetworkParameters.jl/issues/15
[nnp18]: https://github.com/JuliaGNI/NeuralNetworkParameters.jl/pull/18
[nnp16]: https://github.com/JuliaGNI/NeuralNetworkParameters.jl/issues/16

- **Taking the container did not close issue [#16], and the *Known issues* of 0.5.0 said it would.**
  That entry read "what remains is the swap itself, i.e. the `ArrayNamedTuple` half of **#16**". The
  swap is here and #16's group 3 is still open, because closing it needs the `NamedTuple` methods
  *removed* rather than joined by container ones — and they cannot be. `GeometricMachineLearning` hands
  this package one bare layer `NamedTuple` per layer (`src/optimizers/optimizer.jl:65-87`, through
  `_use_go_cache`'s `x isa OptimizerSolution` test) and dispatches `_GMLGradient`'s functor on
  `GeometricOptimizers.ArrayNamedTuple` (`:16`); GMLDatasets' three MNIST scripts pass a flat
  `NamedTuple` directly. Removing the methods is a coordinated breaking change across three
  repositories, and it is not this one.

  A method on `ParameterContainer` is therefore piracy for *both* members: `ArrayNamedTuple` is an
  alias for `Base.NamedTuple`, which is the original complaint, and `NetworkParameters` belongs to
  `NeuralNetworkParameters`, so a method pairing it with `l2norm`, `outer!` or `copyto!` owns neither
  side either. The alias' docstring says so.

  **The audit itself was stale, and re-running it leaves one site rather than four.** #16 lists group 3
  as four methods; measured against this release:

  | site as listed | now |
  |---|---|
  | `outer!(::AbstractMatrix, ::ArrayNamedTuple, ::ArrayNamedTuple)` | **gone** — deleted in this release; see *Removed (breaking)*, and only calls remain |
  | `(::Gradient)(::ArrayNamedTuple)` | **not piracy** — it dispatches on `Gradient`, which is this package's type. This is #16's own group 4 rule, "one owned argument type is enough", applied to an entry group 3 got wrong |
  | `Base.copyto!(::GlobalSectionNamedTuple, ::ArrayNamedTuple)` | **gone** — `_copyto!` now, with the second of the pair; see *Removed (breaking)* |
  | `l2norm(::ArrayNamedTuple)`, now `l2norm(::ParameterSet)` | **real, and the one that is blocked** |

  So what is left of group 3 is `l2norm`, and `solution_scale` is *not* beside it — that one is this
  package's own function, not `GeometricBase`'s, so widening it cost nothing in ownership. Nor is `_dot`,
  which this release widened to `ParameterSet`: it is local.

  `l2norm` is the blocked one for the reason above, and the block is specific rather than general:
  `GeometricMachineLearning` dispatches `_GMLGradient`'s functor on `GeometricOptimizers.ArrayNamedTuple`
  (`src/optimizers/optimizer.jl:16`), so the alias cannot be retired from under it, and removing the
  `NamedTuple` method needs the three repositories moved together.

  **Group 2 is closed, and by dissolution rather than by a fix.** It was six
  `ParameterHandling.flatten` methods dispatching purely on `Base` types — "the widest of the four", and
  it was. `ParameterHandling` is not a dependency of this package any more, is not in the resolved
  manifest, and `src/` defines no `flatten` method at all: `flatten` is `NeuralNetworkParameters`',
  imported and only called. The migration to that package took the group with it as a side effect, which
  is worth writing down precisely because nobody set out to do it.

[#16]: https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/16

## [0.5.0]

**`ParameterHandling` is gone, and the package that owns a network's parameters walks them instead.**
0.4.x already supplied the `freeparameters`/`rebuild` protocol for these types through an extension;
this release makes [NeuralNetworkParameters.jl][nnp] a hard dependency and lets it do the flattening,
which retires the whole `ParameterHandling` shim -- including five methods on Base types that were type
piracy and said so, and a one-argument method that silently promoted a `Float32` network to `Float64`.

**It also takes `changebackend` for these types**, which was living in
`GeometricMachineLearning`'s HDF5 extension, a package that owns neither the function nor the types.

The `NNP-D` labels below are `NeuralNetworkParameters`' `PLAN.md` numbering of the parameter-container
consolidation this release finishes, and are written with that prefix because the *Open Issues*
catalogue at the foot of this file numbers its own **D1**--**D8** independently: bare `D5` and `D8`
here would name a Documenter gap and a `SimpleSolvers` documentation link, which is not what is meant.
`A21` and `#16` are this file's own.

### Removed (breaking) — dependencies

- **`ParameterHandling` is no longer a dependency.** The shim it existed for is deleted in full:

  - the one-argument `flatten(::ArrayNamedTuple{T})` that forwarded to `T` because
    `ParameterHandling.flatten` otherwise defaults to `Float64`. `NeuralNetworkParameters.flatten`
    takes the element type from the parameters, so there is nothing to work around. **NNP-D6**.
  - the five methods on `NamedTuple`, `Tuple`, `Tuple{}`, `Vector` and
    `AbstractMatrix`/`AbstractArray{,3}`. These were piracy -- the generic is `ParameterHandling`'s and
    the types are Base's -- and the comment above them said so, citing issue **#16**. They also shadowed
    methods `ParameterHandling` already defines, because `T<:AbstractFloat` is narrower than its
    `T<:Real`. The `Vector` one was concrete in `Vector`, which is the hole a `CuVector` fell through
    (**A21**).
  - the four methods on this package's own types, which `src/parameter_protocol.jl` supersedes.

  `manifold_constructor` loses its flattening caller with them, and with it the bug class its
  docstring describes: reconstructing a manifold from a type name is how a `GrassmannManifold` used to
  come back a `StiefelManifold` on every round trip. `NeuralNetworkParameters.rebuild` takes a
  *prototype*, so that is now structurally impossible rather than guarded against. **NNP-D5** is
  closed for the flat path.

  Three test files reached `ParameterHandling` through this package and now use
  `NeuralNetworkParameters` directly. Their assertions are unchanged -- only
  `flatten(ps)` becomes `flatten`/`unflatten(layout, v)`, because a `ParameterLayout` is a value rather
  than a closure.

- **`ForwardDiff` is no longer a dependency either**, and it goes for the same reason rather than as a
  separate cleanup: its only use in `src/` was the `unflatten_to_Vector(v::Vector{<:ForwardDiff.Dual})`
  clause of the pirated `flatten(::Type{T}, ::Vector{R})` above, which existed so that a round trip
  through the flat form would not convert `Dual`s back to the leaf's element type.
  `NeuralNetworkParameters.unflatten` keeps `eltype(v)` by construction, so the clause has nothing to
  do. Nothing else in `src/` or `test/` named it; `docs/Project.toml` has its own entry, which is
  unaffected. `ForwardDiff` still arrives transitively through `SimpleSolvers`, which is what actually
  differentiates a `GradientAutodiff`, so no caller loses anything.

- **`NeuralNetworkParameters` is a hard dependency, and `NeuralNetworkParametersExt` is gone.** The
  extension's contents moved to `src/parameter_protocol.jl` unchanged and its `__init__` became the
  module's. Nothing about the arrangement changed; the protocol is simply always present, which is what
  the flattening needs. A caller who was checking for the extension with `Base.get_extension` has to
  stop.

### Added

- **`NetworkParameters{T}` is a member of `OptimizerSolution{T}`.** `NeuralNetworkParameters` 0.2
  carries the element type of the leaves as the container's first type parameter, so a parameter set
  binds `T` in the `where {T, VT<:OptimizerSolution{T}}` clauses the caches, states and `Optimizer`
  constructors are written with, exactly as an `AbstractVector` or a `Manifold` does. It is the
  cheapest member of the union to intersect: `T` comes from a direct type parameter rather than through
  a `Vararg` bound on value types.

  One caveat that the other members do not have. `NetworkParameters{T}`'s `T` is a *promotion* over the
  leaves and not a guarantee that every leaf is a `T`, where `ArrayNamedTuple{T}` guarantees exactly
  that. A mixed-precision set is a `NetworkParameters{Float64}` with `Float32` leaves still in it.

  Like every alias in `src/optimizer_solution.jl`, this one stays out of `struct` type-parameter
  bounds; the note at the head of that file says why.

- **`changebackend` for `Manifold`, `VectorStorageMatrix` and `AbstractLieAlgHorMatrix`**, in a new
  `AbstractNeuralNetworks` weak-dependency extension. **NNP-D3** and the second half of **NNP-D8**.

  The generic is `AbstractNeuralNetworks`' and the types are this package's, so a method on the pair has
  one owned argument on each side and belongs in one of those two packages. It was in a third:
  `GeometricMachineLearning`'s HDF5 extension, whose own comment says so and asks for this move. Two
  consequences beyond the ownership -- `changebackend(GPU(), nn)` on a network with a manifold weight
  was a `MethodError` unless HDF5 happened to be loaded, because the methods sat inside an HDF5
  extension and had nothing to do with HDF5; and the horizontal lifts never had a method at all.

  One method covers every family where `GeometricMachineLearning` had five and was missing three:
  `mapstorage` hands the function the storage of a leaf and rebuilds the leaf around it, so a type added
  to `src/parameter_protocol.jl` later is covered without a change here. `test/changebackend.jl` pins
  the type, the metadata that is not in the storage, the element type, that a lift's structured block
  stays structured rather than being densified, and that a transfer copies rather than aliases.

- **`GlobalSection(::NetworkParameters)`.** **NNP-D11**. `GlobalSection` is this package's function and the
  container is `NeuralNetworkParameters`', so this method is this package's to write --
  `GeometricMachineLearning` carried it until now, owning neither name. The result is the same plain
  tree the `NamedTuple` method returns rather than a `NetworkParameters` of sections: a section is not a
  parameter, and everything downstream walks it as an ordinary container.

### Changed

- **`apply_toNT` is deleted. It was `Base.map`.** All 30 call sites call `map` instead.

  ```julia
  apply_toNT(f, a, b)   →   map(f, a, b)
  ```

  `map` over `NamedTuple`s takes any number of arguments and already throws
  `ArgumentError: Named tuple names do not match.` on mismatched *or reordered* keys, which is what the
  hand-rolled `@assert keys(ps[1]) == keys(p)` was approximating -- except that Base's check is
  unconditional where an `@assert` can be compiled out. Heterogeneous values map fine, which is the case
  `ArrayTuple` exists to permit. Verified on 1.10, the compat floor, as well as 1.13. It was unexported,
  and `GeometricMachineLearning` reached it by qualified call; that call is gone in its 0.7.0.

- **The two `Gradient` constructors close over a `ParameterLayout`** instead of the chain of nested
  closures `ParameterHandling.flatten` returned, one per level of the tree, which was not type stable.

- **`_mul!` flattens once instead of twice, and writes back in place.** The destination supplies its
  layout, not its numbers, so only one argument needs flattening; and `unflatten!` writes through
  `copyto!` rather than building a fresh parameter set for `_copyto!` to copy out of. Both the
  `NamedTuple` and the horizontal-lift method.

- **The `Gradient` functor uses `mapparameters`, not `mapstorage`.** `rgrad` is the Riemannian
  projection and needs the point it projects at, not the point's storage. Same result, one walk instead
  of a `for` loop over `keys`.

### Fixed

- **Three sites allocated a zeroed copy of the parameters and a vector the size of it in order to call
  `length`.** `BFGSCache`, `DFPCache` and `alloc_h` sized `Q` with
  `ParameterHandling.flatten(_zero(x))` and used only `length(v)`. They use `flatlength` now, which
  counts without building the flat vector.

  The `_zero(x)` stays, and a comment says why, because dropping it is a real bug that
  `test/optimizer_convergence/svd_optim.jl` catches: `zero` of a manifold element is its *horizontal
  lift*, whose free-parameter count is the intrinsic dimension and not the size of the dense storage --
  12 against 18 for a `StiefelManifold(6, 3)` -- and `Q` multiplies gradients, which are lifts.

### Known issues

- **The container swap is not in this release, but it is no longer blocked.** The blocker was upstream
  and is gone: `NeuralNetworkParameters` 0.2 carries the element type as `NetworkParameters{T}`'s first
  type parameter, so `NetworkParameters{T}` is a member of `OptimizerSolution{T}` and the eleven sites
  that derive `T` from the *type* of the solution -- every cache and state inner constructor, both
  `Optimizer` constructors and the `BFGSState` `update!` methods -- bind it for a parameter set with no
  edit of their own. This release makes it a member.

  What remains is the swap itself, i.e. the `ArrayNamedTuple` half of **#16**. Every elementwise
  primitive in `src/optimizers/named_tuple_wrapper.jl` -- `_zero`, `_copy`, `_similar`, `_copyto!`,
  `_mul!`, `_rac!`, `_div!`, `_square!`, `rgrad` -- dispatches on `ArrayNamedTuple` and none accepts a
  container. So widening the union widens signatures without making an optimizer run on one: a
  container handed to `Optimizer` now gets further in before failing rather than being turned away at
  the door. Those methods, and `GlobalSection`'s deliberate unwrapping at
  `src/global_sections/global_sections.jl:42`, are the work.

- **The flat buffers are still allocated per call.** The three sites above were the ones that
  allocated a flat vector in order to *not* use it; the ones that use it still build a fresh one every
  time. `_dot` flattens both arguments per inner product -- once per line-search trial slope, the
  hottest of them -- `outer!` both per update, `_mul!` one plus a `ParameterLayout`, and the `Δg2` of
  each quasi-Newton `update!` one more. `NeuralNetworkParameters` has the allocation-free counterparts
  (`flatten!`, `unflatten!`) and a `FlatParameters` that carries its own layout and preserves it
  through `similar`, so what is missing is only the scratch to write into.

  Left out because of where that scratch has to live rather than because of the rewrite. It belongs on
  the cache and the state, not on the `Gradient`: one `Gradient` is shared between `solver_step!` and
  the line search's closure, which is why the cache already keeps `gradient` and `latest_gradient`
  apart -- `src/optimizers/linesearch_problem.jl:211-224` records the momentum corruption that sharing
  caused. So it is a new field and a new type parameter on `BFGSCache`, `DFPCache` and `BFGSState`,
  which `test/named_tuple_parameters.jl` requires to be unbounded, plus the `@allocated == 0` tests
  that are the only thing that would make "preallocated" more than a claim. That is its own release.

- **`l2norm(::AbstractMatrix)` and `l2norm(::AbstractFloat)` are still piracy on Base types**
  (`src/optimizers/optimizer_status.jl`), and no parameter container fixes them; the comment there
  already says they belong upstream in `GeometricBase`.

- **The elementwise primitives still hand-write their `parent` unwrapping.** `_add!`, `_rac!`,
  `_square!`, `_div!` and `_rmul!` each carry a `VectorStorageMatrix` method that is a pure `parent`
  call and, for some, a lift method that is a `foreach` over `parent` -- which is exactly
  `mapstorage!`. Collapsing them was left out of this release on purpose: several of these families
  have a *deliberate* manifold exception that reaching for the storage would silently bypass
  (`_fill!(::Manifold, ::T)` returns the point untouched; `_similar(::Manifold)` draws a fresh random
  point because `similar` is an error on purpose), and `_difference!` has no manifold method at all, so
  a manifold leaf currently errors where storage would succeed. Each conversion needs deciding on its
  own evidence rather than in a sweep.

[nnp]: https://github.com/JuliaGNI/NeuralNetworkParameters.jl

## [0.4.2]

**The geodesic gets a second portable exponential, and the portability the first one was chosen for
becomes true rather than merely stated.** `ScaledSquaring` is the default because it runs on a backend
that forbids scalar indexing; it did not, and the reason was one line. `NativePade` is the
independent implementation that had been missing there.

### Added

- **`NativePade`, a fifth `AbstractExponentialAlgorithm` and the second portable one.** It evaluates
  ``\mathfrak{A} = \varphi_1`` directly on the existing ``2n\times{}2n`` factor with the degree-6
  diagonal Padé approximant ``q_6^{-1}p_6``, whose coefficients are the ``[7/6]`` Padé approximant of
  ``\exp`` rearranged — ``\varphi_1 \approx (N-D)/(xD)``, and ``N-D`` divides by ``x`` because both
  have constant term one. The dense solve a rational approximant normally needs is replaced by five
  fixed Newton--Schulz steps, and the scale is undone by the same low-rank squaring recursion
  `ScaledSquaring` uses, so nothing larger than the input is ever formed and the whole path is
  reductions and matrix products.

  It exists as the *independent* implementation, which is what the entry below is about: until now
  the only cross-check on `ScaledSquaring` was `AugmentedPade`, and that one calls the dense-LAPACK
  `Base.exp` on a matrix twice the dimension. `test/retractions/exponential_accuracy.jl` now runs
  both portable algorithms on a `JLArray` — a backend that *errors* on scalar indexing — and against
  `AugmentedPade` over both manifolds, both element types and the whole norm sweep.

  `ScaledSquaring` stays the default, and the measurements say why rather than the other way round.
  On the isolated ``\mathfrak{A}`` call at ``N = 200``, ``n = 10``: `0.021 ms` and `201 KiB` against
  `0.037 ms` and `330 KiB`, with `AugmentedPade` at `0.053 ms` and `114 KiB`. `Float64` accuracy is
  indistinguishable — `check` `3.6e-14` against `3.9e-14` at ``\|\bar{B}\| = 361``, forward error
  `2.1e-14` for both — but `Float32` is not: at the top of the norm sweep `NativePade`'s `check` is
  `1.0e-4` where `ScaledSquaring`'s is `4.0e-5` and `AugmentedPade`'s `3.4e-5`, the worst of the
  three, while its *forward* error there is no outlier at all. So what `Float32` costs it is the
  orthogonality of the retracted point, not the agreement with `exp`. It also inherits the whole of
  open issue **A6**: `s` comes from ``\|X\|_1`` the same way, so it too takes about twice the
  squarings it needs.

  The allocation figures are new to this repository and do not rank the algorithms the way runtime
  does: `AugmentedPade`, which builds a ``4n\times{}4n`` matrix and throws three quarters of the
  result away, is the *lightest* allocator of the three, because `Base.exp` reuses buffers where both
  native algorithms produce a fresh ``2n\times{}2n`` temporary per operation. On a CPU that is a
  detail; on a backend where an allocation costs a synchronisation it may not be, which is worth
  knowing about the algorithm whose whole purpose is portability. `scripts/retraction_accuracy.jl`
  reports allocations for the isolated call and for one whole retraction, and
  `docs/src/retractions.md` carries both tables.

  The coefficients' provenance is written down rather than left to be re-derived: ``q_6`` is the
  denominator of the ``[7/6]`` Padé approximant of ``\exp``, and ``p_6`` is ``(N - D)/x`` for its
  numerator, which divides exactly and inherits the ``O(x^{13})`` order. Both that and the
  Newton--Schulz iteration are cited to Higham. What is *not* settled is a backward-error criterion —
  see **C16** below.

  Its threshold is bounded where `ScaledSquaring`'s is not, which is the one place the two are not
  interchangeable. `ScaledSquaring(θ)` sums its series until the terms vanish and is accurate over the
  32-fold range its own docstring sweeps; `NativePade` does a *fixed* five Newton--Schulz steps, whose
  residual ``(\mathbb{I}-q_6)^{32}`` stops being small once ``\theta`` grows. Worst relative error
  over 400 random ``6\times6`` arguments of one-norm exactly ``\theta`` is `6e-16` at
  ``\theta = 1``, `1.2e-10` at ``\theta = 3/2``, `1.1e-5` at ``\theta = 2`` and `169` at
  ``\theta = 3``, and nothing about the result says so. `NativePade(θ)` therefore rejects
  ``\theta > 1/2``, which is also the default.

- **`ScalarMomentAdam`, a Stiefel-only baseline to compare [`Adam`](@ref) against.** It is *Cayley
  ADAM*, Algorithm 2 of Li, Li and Todorovic, [*Efficient Riemannian Optimization on the Stiefel
  Manifold via the Cayley Transform*](https://arxiv.org/abs/2002.01113) (ICLR 2020), the
  `li2020efficient` entry added to the bibliography by this PR's first round. It is reproduced with
  this package's infrastructure, and departs from the source in three places, all deliberate and all
  recorded in the method's docstring: any of the package's retractions may be used in place of the
  source's two-step approximation of the Cayley transform (and with it the source's step cap goes),
  which ``\lVert\cdot\rVert^2`` the second moment squares is a keyword, and the momentum is
  transported by the global section rather than re-projected. Its second moment is a
  **scalar**,
  ``v \gets \beta_2v + (1-\beta_2)\lVert\mathcal{G}(X)\rVert^2`` — one adaptive learning rate for the
  whole matrix instead of one per coordinate. That is the source's entire departure from ordinary Adam
  and it is what the name says: reducing the second moments to a scalar drops their structure, where
  this package's `Adam` keeps it by accumulating ``\bar{G}\odot\bar{G}`` in
  ``\mathfrak{g}^\mathrm{hor}``. Everything else is shared with `Adam` — the gradient, its global
  tangent space representation, the bias-correction convention, the section/retraction path and the
  line search — which is what makes the two comparable on the same problem. One thing about that
  comparison is not shared and is worth knowing before running it: `Adam` normalizes componentwise, so
  its direction has norm ``\approx\sqrt{\dim}``, while this one normalizes the whole lift at once and
  has norm ``\approx1``. Both take the same `Static(DEFAULT_LEARNING_RATE)`, so the same ``\eta`` is a
  step ``\sqrt{\dim}`` shorter here.

  The port needs less machinery than it looks like it should, because the source's lines 8-10 — its
  auxiliary matrix ``\hat{W} = ZY^T - \frac{1}{2}Y(Y^TZY^T)``, the skew-symmetrization
  ``W = \hat{W} - \hat{W}^T`` and the projection ``\pi(Z) = WY`` — are this package's
  ``\Omega(Y, \cdot)``, and `global_rep` is that map conjugated into
  ``\mathfrak{g}^\mathrm{hor}``. The source's ``W_k`` *is* the horizontal lift the first-order caches
  already receive their gradient in. The *Optimizer Methods* manual page derives that block by
  block; the method's docstring maps every symbol of Algorithm 2 onto the code and
  records the three places where the reproduction deliberately departs from the source: the exact
  retraction and with it the source's step cap, which norm is squared, and how the momentum is
  transported.

  The second of those three is a keyword. `ambient_norm = false`, the default, squares the horizontal
  lift, which is free and keeps the gradient identical to `Adam`'s; `ambient_norm = true` squares the
  source's ambient Euclidean ``\lVert\nabla{}L\rVert_F`` and costs one extra gradient evaluation per
  step. The two are not interchangeable up to a constant — `rgrad` annihilates the normal component,
  so for ``\nabla{}L = YS`` with ``S`` symmetric the lift norm is zero where the ambient one is not.

  `ScalarMomentAdamState` is public; the cache is not. Ordinary arrays, `NamedTuple`s, Grassmann
  solutions, mixed parameter trees and a `StiefelManifold` whose element type does not match the
  method's are rejected with an `ArgumentError`, on the `Optimizer` path as well as the
  `OptimizerState` one. ([#51])

### Fixed

- **`ScaledSquaring` did not in fact run on a backend that forbids scalar indexing, which is the
  property it is the default *for*.** `𝔄(A)` — the series it sums, and the whole of `TaylorSeries` —
  opened with `Aⁿ = one(A)` and `𝔄A = one(A)`, and `Base.one(::AbstractMatrix)` is `Base._one`:
  `similar`, `fill!`, then a scalar-indexed loop over the diagonal. So the documented claim that the
  default algorithm uses "nothing but matrix products and norms" was false one level down, and
  `GeometricOptimizers.opnorm₁` — which exists solely to keep that claim — was being undone by the
  next line.

  This is the first half of open issue **A19**, and the fix is the one that entry asked for: the
  identity is built with `KernelAbstractions.zeros` plus the `write_ones_kernel!` that
  `src/utils.jl` already had, now shared as `unit_matrix` by all five places that need one — the
  `Base.one` methods of `SymmetricMatrix`, `SkewSymMatrix`, the two `AbstractTriangular`s and
  `AbstractLieAlgHorMatrix`, which each carried their own copy of it, and `𝔄`, which had none.

  A19 is **not** closed. Its second half is that no run in this repository exercises `geodesic` on a
  *GPU*, and a `JLArray` is not a GPU — it is an array type that errors on scalar indexing, which is
  the specific failure mode CUDA.jl and Metal.jl exhibit and the specific thing that was wrong here.
  The entry is narrowed to what is left, and the transcript of an actual CUDA or Metal run is still
  what would close it.

### Documentation

- **`docs/src/retractions.md` gains an allocation account and a `Float32` forward-error table**, and
  both cover all five algorithms rather than only the new one. The allocation figures had never been
  reported anywhere in this repository, and the `Float32` half of the accuracy picture had `check`
  without the forward error beside it — which turns out to matter, because the two rank the algorithms
  differently: `ProjectedSkew` is the best of the four on `Float32` `check` by an order of magnitude
  and the *worst* on `Float32` forward error at every norm — `1.3×` to `2.9×` over most of the sweep
  and `14×` at the smallest lift — which is the trade it makes stated in both directions for the first
  time. `scripts/retraction_accuracy.jl` prints both, so every figure in that section still comes from
  one run of it. [#54]

- **`docs/make.jl`'s `size_threshold` goes from 400 KiB to 450 KiB**, because `ScalarMomentAdam`'s
  docstrings take `api.md` — the one catch-all `@autodocs` over the whole package — to 411.84 KiB,
  and `size_threshold` is an error rather than a warning. This is the smaller half of the fix and
  not the fix: the page grows with every documented addition, and what bounds it is continuing the
  migration [#59] started, which moved the manifold, matrix, global-section and retraction
  docstrings onto the chapters that explain them. `size_threshold_warn` stays at its default so the
  build keeps saying so. [#51]

[#54] and [#51] are the whole release: the second portable exponential with the scalar-indexing fix
that made the first one's portability true, and the Stiefel-only Adam baseline. A patch and not a
minor bump — nothing existing changed name or behaviour. `NativePade`, `ScalarMomentAdam` and
`ScalarMomentAdamState` are new public names, `ScaledSquaring` stays the default algorithm and
`Adam` is untouched, so a package that calls neither of the new types sees exactly the library
[0.4.1](#041) shipped — with `𝔄` now doing on a backend that forbids scalar indexing what it had
always claimed to.

Two entries in the Open Issues catalogue move with it. **A19** loses its first half — `𝔄` no longer
builds its identity through `Base.one` — and is narrowed to what is left, which is that no run here
exercises `geodesic` on an actual GPU. **C16** is new, from #54's review: `NativePade`'s
``\theta \le 1/2`` is measured rather than derived from a backward-error criterion, which is the
fourth of the four things [#52] asked for and the reason that issue stays open.

## [0.4.1]

**The structured matrices get a `NeuralNetworkParameters` protocol.** Nothing existing changes
behaviour; what is new is that a package serialising or differentiating these types no longer has to
know them one by one.

### Added

- **A `NeuralNetworkParameters` extension**, giving the manifolds, the `VectorStorageMatrix`es and the
  horizontal lifts that package's leaf protocol. `NeuralNetworkParameters` walks a parameter set over
  two methods per leaf type — `freeparameters`, saying where the differentiable numbers live, and
  `rebuild`, putting a leaf back together around them — so everything written against it (flattening,
  the elementwise optimizer primitives, the HDF5 traversal) now works for these types without a
  hand-written case per type in whichever package happens to need one.

  `freeparameters` is a single delegating method, because the relation already exists here as
  `Base.parent`: `A.S` for a storage matrix, `A.A` for a manifold element, the tuple of blocks
  `(A, B)` / `(B,)` for a lift. What has to be spelled out is `rebuild` per family — which is what
  lets the storage come back with a different element type, as it does when a flattened set is
  differentiated — and the `parameter_metadata` a file needs when it has no prototype to rebuild
  against: the `n` of a storage matrix, the `N` and `n` of a lift. A manifold element needs none, its
  storage being the dense matrix. `__init__` registers each of the eight types, so
  `load(NetworkParameters, h5)` rebuilds them with no prototype supplied.

  The methods belong here and not in a package that *uses* both. `freeparameters(::SymmetricMatrix)`
  written anywhere else is piracy twice over — on `NeuralNetworkParameters`' generic and on this
  package's type — and two such packages can silently disagree.
  [`GeometricMachineLearning`](https://github.com/JuliaGNI/GeometricMachineLearning.jl) carried
  exactly that: five `h5save` methods tagging a `gml_type` attribute and a recursive reader to match,
  which [GeometricMachineLearning#246](https://github.com/JuliaGNI/GeometricMachineLearning.jl/pull/246)
  deletes. Files already written in that layout keep loading — the reconstructors registered here
  normalise it, which is something only this package can do, since this is where the types are.

  It matters beyond tidiness: `SymmetricMatrix <: AbstractMatrix`, so without these methods
  `NeuralNetworkParameters`' `freeparameters(x::AbstractArray) = x` fallback treats one as terminal,
  flattening it as ``n^2`` numbers rather than ``n(n+1)/2`` and writing the dense form to file. For
  the skew-symmetric and triangular types there is no `setindex!` to broadcast through at all.
  `GeometricMachineLearning`'s more specific `h5save` methods currently win on the write path, so
  nothing is silently broken today, but that specificity is the only thing standing in the way.

- **`test/neural_network_parameters_protocol.jl`** — one leaf of each family plus a plain array,
  checked for `freeparameters === parent` and non-terminality, `rebuild` inversion, `rebuild` across an
  element-type change for a storage matrix, a manifold element and a lift, a flat length equal to the
  sum of the *storage* lengths, `parameter_metadata`, HDF5 round trips both with and without a
  prototype, a `Float32` set that must not widen, and a file hand-written in
  `GeometricMachineLearning`'s old layout, so dropping its duplicated reader does not quietly make its
  existing files unreadable.

  The `(D, n)` constructors slice with `@views`, so a lift built that way holds `SubArray`s and can
  never compare type-equal to one rebuilt from a flat vector. The tests build the blocks outright, so
  the type assertions say something about the protocol rather than about slicing.

All of the above is [#60]. Its review added the erroring `rebuild` on the three abstract families:
`freeparameters` is defined on those, `rebuild` only on the concrete types, and since all of them are
`AbstractMatrix`es, `NeuralNetworkParameters`' `rebuild(::AbstractArray, data) = data` would otherwise
catch a subtype added later and hand back a densified parameter with no error anywhere.

### Documentation

- **The docstrings move to a page of their own.** `index.md` ended in a catch-all `@autodocs` over
  everything the topic pages did not document by hand, which made it by far the largest page in the
  build and left the introduction sitting on top of the whole library. `api.md` now holds that block
  and the `@index` beside it, and `index.md` is the landing page it reads as. The chapters link into
  `api.md` rather than repeat a docstring, since Documenter renders each one only once.

  `index.md`'s closing sentence said that `GeometricMachineLearning` "re-exports most of what
  follows". What followed was the `@autodocs` block, and it no longer does; the sentence names the
  page instead.

- **The theme stylesheet is wired back in.** [0.4.0](#040) brought
  `docs/src/assets/extra_styles.css` over with the chapters whose figures need it — each of those
  figures exists twice, once per Documenter theme, and both are included, the stylesheet hiding
  whichever does not belong to the active one — and the `assets` entry that loads it was dropped
  again by the commit that split `api.md` off. In that window all seven of those pages would have
  shown both variants of every figure, stacked. No release fell in the window, so nothing published
  was ever affected.

  The entry now says in a comment what depends on it. It has gone missing twice: once by never
  arriving with the chapters, and once by this. [#59]

[#60] and [#59] are the whole release: the protocol with its tests, and the two documentation
entries above. A patch and not a minor bump — nothing in `src/` changed and no exported name moved.
What is new lives in `ext/`, which Julia loads only when `NeuralNetworkParameters` is present, so a
package that does not depend on it sees exactly the library [0.4.0](#040) shipped.

## [0.4.0]

**The manifold geometry becomes public API, and its documentation moves here.** The types were always
this package's; what changes is that a downstream package can now reach them without qualifying, and
that the chapters explaining them live next to them. Driven by
[GeometricMachineLearning#239](https://github.com/JuliaGNI/GeometricMachineLearning.jl/pull/239),
which deletes GML's own copies of eleven of these types.

### Added

- **Optimizer primitives for `SymmetricMatrix` and the triangular types.** `similar`, `fill!`, the
  elementwise `_add!`, `_rac!`, `_square!`, `_div!`, `_rmul!`, `_difference!`, then `l2norm`,
  `ParameterHandling.flatten` and `update_section!` on a `GlobalSection` over one of them. Without
  these, a `SymmetricMatrix` or a `LowerTriangular` could not be an optimizer parameter at all: the
  generic methods either broadcast — and three of these four types have no `setindex!` to broadcast
  through — or reshape, and ``n(n\pm1)/2`` numbers do not reshape back to ``n \times n``.

  They are written once, over the new `VectorStorageMatrix` alias for the four types that keep their
  free parameters in one vector (`SkewSymMatrix`, `SymmetricMatrix` and the two `AbstractTriangular`s),
  which is also what the `SkewSymMatrix`-specific methods that existed before collapse into.
  `GeometricMachineLearning` carried the missing ones itself, in a `go_bridges.jl` that is deleted
  with this.

  This is what its SympNet, symplectic-attention and volume-preserving layers are parametrized by, so
  it is the difference between those networks being trainable here and not.

- **`test/special_matrices/triangular.jl`** — there were no tests for the triangular types at all.
  Storage layout, the two-triangles-plus-diagonal partition, multiplication against a dense matrix,
  linearity, and the `vec`/constructor round trip. Adapted from GML's `test/arrays/triangular.jl`,
  whose remaining half tests GML's own tensor kernels.

- **`test/special_matrices/optimizer_primitives.jl`** for the methods above, including that
  `_rmul!` scales the *matrix* and not merely its storage — which differ by a sign in the upper
  triangle of a skew-symmetric matrix — and that an optimizer *runs* over one of these types, for
  each of the four types and each of the three first-order methods. The end-to-end case is the one
  that covers `_difference!` and `flatten`: neither is called from `update!`, so testing the
  primitives one at a time leaves both of them out.

### Changed (breaking)

- **The manifold, section and retraction interface is exported.** Previously internal, so downstream
  code named them `GeometricOptimizers.`-qualified:

  | | |
  |---|---|
  | geometry | `metric`, `check`, `Ω` (`rgrad` was already exported) |
  | matrices | `AbstractTriangular`, `StiefelProjection`, `AbstractLieAlgHorMatrix` |
  | sections | `global_section`, `apply_section`, `apply_section!`, `update_section!` |
  | retractions | `AbstractRetraction`, `Geodesic`, `Cayley`, `geodesic`, `cayley`, `retraction` |
  | optimizer | `OptimizerMethod`, `OptimizerSolution` |

  Breaking because a name that is now exported can collide with a downstream one. `Optimizer`,
  `Manifold`, `SkewSymMatrix` and eight others *did* collide with `GeometricMachineLearning` until
  #239 aliased them; that is the whole point of exporting them.

  The **caches stay internal**, for every method alike — `GradientCache`, `MomentumCache`,
  `AdamCache`, `BFGSCache`, `DFPCache`, `NewtonOptimizerCache` and the `OptimizerCache` supertype.
  They are `solver_step!` scratch and nothing outside a step should read one. `test/exports.jl`
  pins both halves of this.

### Fixed

- **Three tests in `test/special_matrices/skew_symmetric.jl` were defined but never called**, so
  `scalar_multiplication` carried a `SkeySymMatrix` typo that would have failed immediately had it
  run. `check_map_to_Skew`, `scalar_multiplication` and `test_random_array_generation` are now
  invoked, the typo is fixed, and the linearity of `+` is covered too. Their properties were tested
  only by GML's copies of these tests, which is where the omission surfaced.

- **`test/global_sections/global_sections.jl` never tested the Stiefel global section.**
  `stiefel_global_section` built a `GrassmannManifold`, making it a second copy of
  `grassmann_global_section`. It now asserts the defining property, `λ(Y)E == Y`, and a new
  `global_tangent_space_rep` asserts that `global_rep` and `apply_section` are inverse — which
  nothing covered, the `Ω` tests reaching only the first of the two isomorphisms `global_rep`
  composes.

- **`stiefel_proj`'s element type defaulted to `Flaot32`.** Harmless, since every call passes `T`,
  but a default nothing reaches is a default nothing checks; it is gone rather than spelled
  correctly. The same file now also asserts that `E` *is* `[I; O]`, which orthonormality does not
  imply.

- **`scripts/retraction_accuracy.jl` loads again.** [0.3.0](#030)'s rename of `_BFGS`/`_DFP` to
  `BFGS`/`DFP` reached `src/`, `test/` and `docs/` and missed the one script the repository kept,
  which still opened with `using GeometricOptimizers: _BFGS, _DFP` and named the old spelling in ten
  `COMBINATIONS` entries and two comments. `UndefVarError` on the fourth line of the file, since
  0.3.0.

  Nothing in `src/` changes and no figure moves. The point of saying so is that this script is where
  every iteration and evaluation count the package quotes comes from — the tables in
  [`default_linesearch`](@ref)'s docstring and in `test/optimizer_convergence/svd_optim.jl` — so for
  two releases the only way to check any of them was to reconstruct the harness by hand. Confirmed
  against the docstring after the fix: `BFGS` with `Backtracking(expand = true)` under `Geodesic`
  gives 95 iterations and 2 441 objective evaluations, which is the cell that table prints.

  This is the kind of gap open issue **C9** is about — the entry counts how few of this package's
  quoted figures have a named harness behind them, and here the one that does had been broken since
  the release that renamed the methods it drives.

- **Downstream: `GeometricMachineLearning` is on 0.3.** Its bound was `"0.2.1"`. Nothing it calls was
  touched by 0.3.0 — it reaches this package through a qualified `import` plus a named `using` list
  that holds neither `BFGS` nor `DFP`, and the three exports 0.3.0 removed never existed — so the
  adoption is the bound and a re-resolve. Recorded here because 0.3.0's entry named GML as the place
  the dead-export bug had already been fixed, and this closes that thread.

### Documentation

- **The manifold, special-matrix and optimizer chapters move here from
  `GeometricMachineLearning`**, thirteen pages in all: the seven-page `Manifolds` chapter (general
  topology through homogeneous spaces), `special_matrices.md` and `global_tangent_spaces.md`, and the
  four-page `Optimizer` chapter, whose framework half merges into `manifold_optimizers.md` and whose
  retraction theory merges into `retractions.md`. They document types that live here.

  The `Optimizer Methods` examples are rewritten against this package's own API — `OptimizerState`
  and the moment accessors — where they used to construct GML's `Optimizer` and call its
  `optimization_step!`.

- **The TikZ figures come with them**, as sources: `docs/src/tikz` holds the six `.tex` files and a
  Makefile, and `Documenter.yml` compiles them before `make.jl` — as does `docs/Makefile`, for a local
  build. That needs `texlive-xetex`, `texlive-science` and `poppler-utils` in the docs job. Committing
  the PNGs instead would have let them drift from the sources.

- **`docs/src/assets/extra_styles.css`** comes with them too. Each figure on the moved pages exists
  twice, once per Documenter theme, and both are included; this is what hides the one that does not
  belong to the active theme, keyed on Documenter's own theme class. Without it every one of those
  pages shows both, stacked. The `_light`/`_dark` suffix is therefore load bearing: a figure with only
  one variant must not carry it, which is why the two on `linesearch.md` no longer do.

- **`DocumenterInterLinks` gains a `GeometricMachineLearning` entry.** Nine references on the moved
  pages point at chapters that stayed there — the pullback machinery, the SympNet and transformer
  architectures — and they stay references. This is a documentation-only edge: nothing under `src/`
  or `test/` depends on GML, and `InterLinks` reads a published `objects.inv` rather than a local
  build, so linking both ways creates no build-order cycle.

- Twelve bibliography entries arrive with the moved chapters, and `docs/make.jl` gains the
  `Main.definition`/`Main.theorem`/`Main.proof` helpers they are written against.

Almost all of the above is [#50]; the two `scripts/retraction_accuracy.jl` and
`GeometricMachineLearning`-bound bullets under *Fixed* are [#49], which merged first and is
unreleased, so it ships here. A minor bump and therefore breaking, for the reason the *Changed
(breaking)* section gives: the newly exported names can collide downstream.

[#50]'s review is where the two missing primitives came from. `ParameterHandling.flatten` and
`_difference!` had not moved onto `VectorStorageMatrix` with the rest of the family, and both are
reached from outside `update!` — `flatten` from the `Optimizer` constructor, `_difference!` from
`gradient_difference!` on every `OptimizerStatus` — so every direct test of `_add!` and friends
passed while none of the three newly supported types could actually be optimized. The end-to-end
testset in `test/special_matrices/optimizer_primitives.jl` is what closes that gap, and it is the
reason the *Added* entry above lists nine methods rather than seven. The review also found the
missing `docs/src/assets/extra_styles.css`, without which every figure on the moved pages rendered
twice.

## [0.3.1]

### Removed

- **The MNIST material has moved to [GMLDatasets.jl](https://github.com/JuliaGNI/GMLDatasets.jl).**
  Nothing in `src/` changes and nothing a user calls goes away; what leaves the repository is the
  experiment that was run *against* the package. That is the nine files of `scripts/` that carry it
  — `mnist.jl`, `mnist_cuda.jl`, `mnist_cuda_repetitions.jl`, `mnist_metal.jl`,
  `mnist_metal_short.jl`, `metal_memory_probe.jl`, `distill_mnist_results.jl` and the two `screen`
  wrappers — together with `scripts/Project.toml`, the three checked-in result series under
  `docs/src/data/`, and the "Reproducing the experiment" half of `docs/src/manifold_optimizers.md`,
  which plotted them.

  All of it arrived with [#14], and it earned its place: it found three limitations of the optimizer
  interface and two bugs in `Adam` and `MomentumMethod`, every one of them fixed in `src/` and
  recorded under [0.2.0](#020) below. But this is a library for scientific machine learning, and an
  image data set is not part of its subject — nor is a documentation build that ships 540 rows of
  somebody else's training run.

  `docs/src/manifold_optimizers.md` keeps its derivation, which documents this package's own
  construction rather than a run of it, and its experiment section becomes a paragraph pointing at
  GMLDatasets.jl. `scripts/retraction_accuracy.jl` **stays**: it regenerates this package's own
  retraction tables, from the root project rather than from `scripts/Project.toml`, and C9 below is
  about how few harnesses of that kind there are.

  `MNIST_PORT.md` is deleted with them. Its account of what was done duplicates the changelog; its
  two findings about `src/` that were *not* in the changelog now are, under 0.2.2's known issues and
  as A21 in [Open Issues](#open-issues) below; and its operational half went to the GMLDatasets.jl
  documentation, which those known issues link.

  All of the above is [#48]. A21 and C9's sixth bullet are what its review turned up — A21 is the
  only catalogue entry this release adds, and the finding in it dates from [#14] rather than from
  this work. Nothing in `src/` changed, which is why this is a patch and not a minor bump.

## [0.3.0]

### Changed (breaking)

- **`_BFGS` and `_DFP` are now `BFGS` and `DFP`, and they are exported.** They were the only optimizer
  methods carrying a leading underscore, they are what `Optimizer` takes as its default `algorithm`,
  and they are what the tests construct — an unexported, underscore-prefixed name for the primary
  entry point of a package. There is no compatibility alias: the underscore spelling is gone.

### Added

- **`BFGSState` and `DFPState` are exported**, which they had to be for the entry above to be true
  of the whole family. Every other state already was — `GradientState`, `MomentumState` and
  `AdamState` alongside their methods, `NewtonOptimizerState` above them — so `BFGSState` was the
  one state type a user had to reach into the module for, and `test/named_tuple_parameters.jl`
  printed the asymmetry in a single expression: three bare names followed by
  `GeometricOptimizers.BFGSState`. `DFPState` is an alias for `BFGSState`. The *caches* stay
  internal, for every method alike, and that is the line the export list now draws.
- **Docstrings for `BFGS` and `DFP`.** Both said only "Algorithm taken from `nocedal2006numerical`"
  — the same sentence twice, with no signature line, so the two were indistinguishable in the
  rendered reference. That was tolerable while they were unexported names; `docs/src/index.md` is a
  whole-module `@autodocs`, so exporting them promotes two near-empty entries into the public
  reference next to `Newton`'s. Each now states its update, and `BFGS` says that it is
  `Optimizer`'s default `algorithm` — the reason it is exported at all.
- **A test that every exported name is defined**, `test/exports.jl`. The check below is what
  surfaced the dead exports, and calling it "worth keeping in mind" is exactly the guarantee that
  had already failed once: a dangling export is silent *because* nothing resolves the name, so
  nothing but the check itself will ever notice. It runs on every `Pkg.test()` now, together with a
  spot check that the methods and their states are exported and the caches are not.

### Removed (breaking)

- **The exports `NewtonOptimizer`, `BFGSOptimizer` and `DFPOptimizer`, none of which existed.**
  `names(GeometricOptimizers)` listed all three and `isdefined` was `false` for all three, so
  `using GeometricOptimizers; BFGSOptimizer()` raised `UndefVarError`. The block was transcribed from
  SimpleSolvers' export list in `0eab6b1`, and SimpleSolvers 0.7.x had the identical bug — its 0.3.8
  shims (`BFGSOptimizer(args...) = NewtonOptimizerState(args...; hessian = HessianBFGS)`) had been
  dropped while the exports stayed. SimpleSolvers removed the names in 0.8; this package was the last
  place carrying them. `Newton` was already exported separately, so `NewtonOptimizer` was surplus
  even had it existed.

  GeometricMachineLearning hit the same bug and fixed it in its `d986e61a` by deleting the dead
  exports; the fix was never mirrored here. The consequence was not cosmetic: GML's changelog points
  users at `_BFGS()` as the replacement for its own removed `BFGSOptimizer`, and a user following
  that to this package found neither name.

  `filter(n -> !isdefined(GeometricOptimizers, n), names(GeometricOptimizers))` is now empty, and
  `test/exports.jl` asserts that it stays empty.

  All of the above is [#47]; the three `### Added` entries are what its review turned up, and none
  of them left an entry open in [Open Issues](#open-issues).

## [0.2.2]

### Fixed

- **A `GrassmannManifold` can be optimized over.** It could not, at all — as a bare point or inside a
  `NamedTuple` — which was catalogue entry A11 and is the concrete content of [#27]. Every
  `GrassmannManifold` test in the suite exercised the manifold, its lift, its retraction and its
  `check`; none exercised a solve, because none could. The three failures, reproduced on `main`
  before anything was changed:

  ```
  Optimizer(rand(GrassmannManifold, 5, 3), F)
  # MethodError: no method matching GradientAutodiff(::typeof(F), ::GrassmannManifold{Float64, Matrix{Float64}})

  solve!(ps, OptimizerState(_BFGS(), ps), Optimizer(ps, F; algorithm = _BFGS()))
  # CanonicalIndexError: setindex! not defined for GrassmannManifold{Float64, Matrix{Float64}}

  solve!(ps, OptimizerState(Adam(Float64), ps), Optimizer(ps, F; algorithm = Adam(Float64)))
  # The function `similar` does not make sense in this context. Consider using rand.
  ```

  The retraction layer was already generic — `lift_factors`, `geodesic`, `cayley`,
  `lift_from_columns` and `retraction_differential` all had Grassmann methods — so nothing about the
  geometry was missing. What was missing was **a set of helpers in the optimizer plumbing written
  against `StiefelManifold` / `StiefelLieAlgHorMatrix` instead of against the abstract types**, and
  A11's estimate that the fix was "small and in two places" was the count of the ones that raise on
  the first step rather than of the ones a solve needs:

  | | site | what it broke |
  |---|---|---|
  | `GradientAutodiff` | `utils.jl` | `Optimizer` construction, for a bare point |
  | `_similar` | `named_tuple_wrapper.jl` | the `Adam` / `Momentum` / `Gradient` state constructors |
  | `copyto!` | `stiefel_manifold.jl` | `update!(::BFGSCache, …)` |
  | `_copyto!` on a `GlobalSection` | `named_tuple_wrapper.jl` | the frame comparison in `store_gradient!` |
  | `_difference!` | `named_tuple_wrapper.jl` | the quasi-Newton secant pair |
  | `_add!`, `_rac!`, `_div!`, `_square!` | `named_tuple_wrapper.jl`, `stiefel_lie_algebra_horizontal.jl` | the momentum recursion and the `Adam` moments |
  | `assign!`, `vec` | `stiefel_lie_algebra_horizontal.jl` | — |
  | `l2norm` | `optimizer_status.jl` | **see below** |
  | `one` | `stiefel_lie_algebra_horizontal.jl` | **see below** |

  Every one of them is now a single method over an abstract type, and for those that act on a
  lift, over `Base.parent` — the tuple of blocks a lift stores its free parameters in, `(A, B)` for
  the Stiefel lift and `(B,)` for the Grassmann one. The Stiefel bodies *were* that `foreach`, so
  the generic form is bit-identical for them and the next lift type inherits it rather than
  rediscovering the gap. `apply_section!` on a `GrassmannManifold` also assigned `Y.A = …` where the
  Stiefel method writes `@views Y.A .= …`, i.e. it replaced the point's array on every solver step
  and returned that array rather than the point.

  **Two of the nine would not have raised.** `l2norm` on a horizontal lift is the norm of its
  *flattening* — the coordinates `Q` is sized by, `outer!` forms its outer product in and a line
  search's `α` parameterizes. Without its own method the Grassmann lift fell through to
  `l2norm(::AbstractMatrix)`, the *ambient* Frobenius norm, which counts each off-diagonal block
  twice and so is `√2` too large; it feeds `step_αmax` (the step ceiling of A1b),
  `curvature_is_usable`, `rxₐ` and `rg`. And `Base.one` — which `geodesic` calls on every retraction
  — existed as a `KernelAbstractions` kernel for the Stiefel lift and fell through to `Base._one`,
  whose diagonal write is the scalar indexing that kernel exists to avoid, for the Grassmann one.
  That second is a piece of issue A19 rather than a fix for it: A19 is about `𝔄`, whose argument is
  a bare matrix and which is still on the scalar-indexed path.

  **Two corrections to A11's own text**, both found by reproducing it. It says the `NamedTuple` case
  fails because `GrassmannManifold` does not define `setindex!` while `StiefelManifold` does; neither
  defines it, and what `StiefelManifold` had is the `copyto!` above, which is why the generic
  `AbstractArray` path was never reached for it. And A11 names `_copyto!` as the `NamedTuple`
  failure where `test/adam_with_euclidean_decay.jl` named `_similar` — both are right, they are the
  `_BFGS` path and the `Adam` path, which is why they are two rows of the table and not one.

  **No Stiefel figure moves**, which is the bar rather than "the tests pass": every change is either
  a widened signature that resolves to the same body for a `StiefelManifold` or a method only the
  Grassmann types reach. Verified with `svd_tables()` from `scripts/retraction_accuracy.jl` — all
  twenty (method, line search) combinations over eight starting points, iterations, evaluations, `rg`
  and `check` — which reproduces `main` **to the digit in every cell**.

  New coverage in `test/grassmann_optimizer_tests.jl`: `Gr(1, 3)` and `Gr(2, 5)`, all five methods,
  both retractions, `Float32` and `Float64`, plus a `NamedTuple` holding a `GrassmannManifold`
  beside an ordinary `Matrix` and one holding both kinds of manifold at once. That last is what
  would have caught the 0.2.0 defect in `ParameterHandling.flatten(T, ::Manifold)` — that it rebuilt
  a `StiefelManifold` for every kind of manifold, so a `GrassmannManifold` came back Stiefel with a
  different `rgrad` and a different retraction and no error anywhere — which until now had no
  end-to-end test, because a solve could not reach it.

  A11 asked for "a decision about what the Grassmann *tests* should then assert, since the quotient
  means two representatives of the same point are equally correct answers". The decision is that the
  objective is the Rayleigh quotient ``-\mathrm{tr}(Y^TMY)``, which is constant on the class
  ``Y \sim YO`` by construction, and that every assertion is made about the projector ``YY^T`` and
  never about ``Y``. `test/manifold_optimizers_with_new_interface.jl`'s problem — the distance to a
  target point — could not be reused for exactly that reason: ``Y`` and ``-Y`` are the same point of
  ``Gr(1, 3)`` and are at different distances from it.

  The Grassmann half of [#27] closes with this. **Two** things remain under that issue, not one —
  this paragraph said only the first until the review of [#46] checked the second against merged
  `main` rather than taking the issue's own wording for it:

  - `mode = :finitediff` has no `GradientFiniteDifferences` method for a bare `Manifold` of *either*
    kind, which is the same gap [#24] records for a `NamedTuple`.
  - `default_gradient` for a bare `Manifold` still falls through to its `AbstractArray` method, which
    is [#27]'s *second* bullet and is untouched by the change above. It is A20 below.

### Known issues

One entry is new in [Open Issues](#open-issues) below, from the review of [#46]. It is not fixed
here, and it says what closing it would take:

- **A20** — `default_gradient(problem, x)` has methods for `AbstractArray` and for
  `ArrayNamedTuple`, and `Manifold <: AbstractMatrix`, so a bare manifold takes the first: a gradient
  sized by `length(x)` that composes `problem.F` with a flat vector instead of rebuilding the point.
  It does not raise where it is built — it raises at the first gradient evaluation, and only on an
  objective that names its argument type, which is why nothing in the suite shows it. The fix is one
  method delegating to the `GradientAutodiff(F, ::Manifold)` this release added.

Two more come from the MNIST port of [#14], which found them but did not fix them. They were
recorded in a `MNIST_PORT.md` at the repository root; that file went with the scripts it described
(see [0.3.1](#031) above), and this is what it said that is still true of `src/`. The
first is an entry in the catalogue below as well; the second is a note about code that is no longer
here to fix:

- **A21** — **the optimizer interface cannot hold GPU arrays**, so a GPU run keeps its parameters on
  the host. This is a regression against `GeometricMachineLearning`, whose optimizers did run on
  `CUDABackend()`. Two things block it: `ParameterHandling.flatten` has no method that a GPU array
  reaches, and the optimizer flattens its parameter `NamedTuple` on every step; and
  `_similar(::Manifold)` always allocates on the host, so the state would mix host and device arrays
  even if the flattening did not. It cost the port little at the size of network it ran — ≈1.2 MB up
  and down per step against ≈3 GB of device-side activations — which is why it was left. It would
  matter for a parameter set large enough to be worth keeping resident. Both causes, the
  measurement, and what closing it would take are in the entry below.

- **Two `Zygote` pullback workarounds lived in the scripts rather than in `src/`**: `mat_tensor_mul`'s
  pullback indexes scalars, which a GPU array cannot serve, and it produces lazy `Transpose`s that
  have to be materialized. The scripts moved to
  [GMLDatasets.jl](https://github.com/JuliaGNI/GMLDatasets.jl) and carried the workarounds with them, so
  this is recorded rather than tracked: it is not an open issue in this package.

The operational half of `MNIST_PORT.md` — what the four training configurations are for, why the
unconstrained baseline is *expected* to plateau at ``\sqrt{2 \cdot 0.9} \approx 1.342``, and the
`Metal` unified-memory handling the GPU scripts needed — is now
[Running the Experiments](https://juliagni.github.io/GMLDatasets.jl/latest/running_the_experiments/)
in the GMLDatasets.jl documentation.

## [0.2.1]

### Added

- **`𝔄exp(B̂, B̄, algorithm = ScaledSquaring())`**, computing
  ``\exp(B'(B'')^T)`` as ``\mathbb{I} + B'\mathfrak{A}(B', B'')(B'')^T`` — the identity
  [`𝔄`](@ref) exists for, packaged as the exponential it computes. [`geodesic`](@ref) already
  computed this product inline; this is for callers that want the exponential of a low-rank product
  on its own, at a cost set by ``n`` rather than by ``N``.

  It comes from `GeometricMachineLearning`, which carried it as a one-line wrapper over this
  package's `𝔄` and is dropping it as replicated functionality
  (GeometricMachineLearning#230). Not exported, as `𝔄` is not.

  **The default is `ScaledSquaring`, as [`geodesic`](@ref)'s is**, and deliberately not the unscaled
  series that `𝔄(B̂, B̄)` is. The reason is the one under geodesic's "The default changed in 0.2.0":
  the series cancels catastrophically once ``\|\bar{B}\| \gtrsim 50``, which is not a regime a
  function presenting itself as *the exponential* may quietly get wrong. Relative error against
  `exp(Matrix(B))` for `B = scale * rand(StiefelLieAlgHorMatrix, 10, 2)`:

  | `scale` | 1 | 10 | 50 | 100 |
  | --- | --- | --- | --- | --- |
  | ``\|\bar{B}\|`` | 3.8 | 36.3 | 145.8 | 324.9 |
  | `TaylorSeries` | 5.3e-16 | 1.1e-7 | 1.8e24 | 1.7e79 |
  | `ScaledSquaring` | 4.0e-16 | 1.9e-15 | 7.8e-15 | 1.9e-14 |

  `algorithm` is defined exactly where `𝔄(X, algorithm)` is — `TaylorSeries`, `ScaledSquaring`,
  `AugmentedPade` — and so, like `𝔄(B̂, B̄, algorithm)`, its `AbstractExponentialAlgorithm` signature
  also admits `ProjectedSkew`, for which there is no `𝔄` method. That hole is `𝔄`'s and is left as
  it is rather than papered over here; the docstring says which three are supported.

  GML's test for it came over too, into `test/retractions/exponential_accuracy.jl`: the identity
  swept over `Float32`/`Float64` and every shape with `N = 1:10`, `n = 1:N`, plus the `algorithm`
  form. The docstring jldoctests assert it for one 10×2 `Float64` lift, which cannot pin the element
  type of the result or reach rectangular arguments, so this is new coverage of `𝔄` as much as of
  `𝔄exp`. That sweep scales its arguments by `0.1`, so it is silent about the default; a second
  testset asserts the identity at lift norms up to ~600 and against `geodesic`, and fails on three
  of its four scales if the default moves back to the unscaled series.

### Fixed

- **The optimizer caches and states no longer take an hour to compile through a function.** The
  cache and state structs bounded their type parameters by `OptimizerSolution`,
  `GradientArrayOrNamedTuple` and `GlobalSectionSingleOrNamedTuple`. Those bounds are now gone, from
  every optimizer: `GradientCache`/`GradientState`, `MomentumCache`/`MomentumState`,
  `AdamCache`/`AdamState`, `BFGSCache`/`BFGSState` (which is also `DFPState`), `DFPCache` and the
  `VT` of `OptimizerResult`, which is on the return path of every `solve!`.
  `NewtonOptimizerCache`/`NewtonOptimizerState` follow suit although their bounds
  (`AbstractArray{T}`, `GlobalSection{T}`) were never the expensive kind — Newton is
  `AbstractArray`-only, so nothing expands behind them — so that the family stays uniform and nobody
  has to work out per struct whether a given bound happens to be one that costs.

  The symptom was not an error but a hang, and only in callers that had to *infer* the type of an
  optimizer rather than take it from a concrete argument — so it did not show up at the REPL, where
  every intermediate is concrete, but did show up for anyone who wrapped training in a function.
  `GeometricMachineLearning`'s symplectic-autoencoder test is one: nine layers, mixing
  `StiefelManifold` weights with ordinary matrices and vectors. Compiled statement by statement it
  takes ~14 s; compiled as one method body it did not finish in over an hour, with the time going to
  `subtype_unionall` under `ml_matches`. It is ~14 s either way now.

  Worth being precise about the cause, because the obvious reading is wrong. The bounds did not cost
  concrete inference: `OptimizerCache(Adam(Float64), ps)` on a `NamedTuple` of parameters infers to a
  `UnionAll` with or without them, since the outer constructors are written in the same aliases.
  What the bounds added was *coupling* — one `T` tying all four parameters together underneath three
  nested `Vararg` unions, the last over a three-parameter `UnionAll` — so every method-table
  intersection involving an inferred cache had to re-solve that constraint system. Unbounded, the
  inferred type has the same shape but independent parameters and a bare `<:Tuple`, which costs
  nothing to intersect.

  No behaviour changes and nothing is unchecked that was checked before: the invariant lives in the
  constructors, whose signatures take `x::OptimizerSolution{T}` and
  `g::AT where AT<:GradientArrayOrNamedTuple{T}` and build the `GlobalSection` themselves. That holds
  for the *inner* constructors of `BFGSCache`, `BFGSState`, `DFPCache` and the two Newton structs as
  readily as for the outer ones elsewhere — what must not carry the aliases is the `struct` parameter
  list, not the methods. A note above the aliases in `optimizer_solution.jl` now says not to use them
  as struct bounds and why, and `test/named_tuple_parameters.jl` pins every cache and state as
  unbounded so reinstating any of them fails a test rather than silently costing an hour. See
  GeometricMachineLearning#230.

### Bookkeeping

- **The 0.2.0 release notes are closed out** (C4). That version is tagged and registered, so its
  section is `## [0.2.0]` rather than `## [Unreleased] — targeting 0.2.0`, it has the
  `[0.2.0]: …/releases/tag/v0.2.0` definition that `[0.1.0]` always had, and `[Unreleased]` compares
  against the latest tag instead of `v0.1.0`. The two links from the Open Issues catalogue into that
  section pointed at the old heading's anchor and are repaired with it.

- **`Random` and `LinearAlgebra` have `[compat]` entries** (C3), matching the `Printf = "1"` that was
  already there. All three are stdlibs in `[deps]` and used the same way; two of them had no bound.

### Known issues

Four entries are new in [Open Issues](#open-issues) below, all from the review of this release. None
is fixed here, and each says what closing it would take:

- **A18** — `𝔄(B̂, B̄, algorithm)` and `𝔄exp(B̂, B̄, algorithm)` accept an
  `AbstractExponentialAlgorithm`, which admits `ProjectedSkew`: a `geodesic`-level algorithm with no
  `𝔄` method. The call dispatches and then fails one frame in, naming `𝔄` rather than what was
  called. `𝔄exp` inherits the hole rather than adding one, and narrowing only `𝔄exp` would put the
  two out of step.
- **A19** — nothing in this repository exercises `geodesic` on a GPU backend, and `𝔄` reaches
  `Base.one`, whose diagonal write is scalar indexing. The documented claim that `ScaledSquaring` is
  "the only usable algorithm that runs unchanged on a `KernelAbstractions` GPU backend" is therefore
  unverified here, and there is a concrete reason to check it.
- **C14** — `geodesic` and the new `𝔄exp` assemble the same ``\mathbb{I} + B'\mathfrak{A}B''^T``
  independently, and now default the same way in two places rather than one.
- **C15** — the compile-time figures quoted above were measured against the six first-order structs.
  The quasi-Newton and Newton paths were widened on the strength of their *inferred types*, which is
  a sound argument and not a measurement.

## [0.2.0]

v0.1.0 carried **two parallel optimizer hierarchies**: `src/optimizers/`, ported from
GeometricMachineLearning, which knew about manifolds and was driven by `optimization_step!`, and
`src/euclidean_optimizers/`, which had the newer `OptimizerState` / `solver_step!` / `solve!`
interface but only worked on `AbstractVector`s. This release collapses them into one. `Optimizer` is
now the single entry point and runs over anything the new `OptimizerSolution` union covers — an
`AbstractVector`, a `Manifold`, or a `NamedTuple` of arrays — with the same driver, the same states
and the same caches.

Unifying them meant reading both implementations against each other, which turned up a number of
defects that had been invisible: two of the three first-order methods computed a step that did not
match their own documented formula, two optimizer states were reading uninitialized memory, and
`mul!` on the special matrix types returned the wrong object. Those are fixed here, so **the iterates
this package produces change**, in most cases substantially for the better.

### Removed (breaking)

- **`EuclideanOptimizer` is gone.** Replace `EuclideanOptimizer(x, F; …)` with `Optimizer(x, F; …)`.
- **The old manifold entry points are gone**: `optimization_step!`, `init_optimizer_cache`,
  `setup_gradient_cache` / `setup_momentum_cache` / `setup_adam_cache` / `setup_bfgs_cache`,
  `perform_optimization!`, and the manifold `BFGS` method with its `_BFGSCache`. The
  `Optimizer(method, ps; retraction = cayley)` + `optimization_step!(o, λY, ps, dx)` sequence is
  replaced by `Optimizer` / `OptimizerState` / `solve!`:

  ```julia
  # before
  o = Optimizer(Momentum(), ps; retraction = cayley)
  λY = GlobalSection(ps)
  optimization_step!(o, λY, ps, dx)

  # now
  opt   = Optimizer(ps, L; algorithm = MomentumMethod(), retraction = Cayley())
  state = OptimizerState(MomentumMethod(), ps)
  solve!(ps, state, opt)
  ```

- **`AdamWithDecay` is removed.** It differed from `Adam` only in an exponentially decaying learning
  rate, and the learning rate is now the line search's business (see below); a decaying schedule
  belongs in a `LinesearchMethod`, which is what `DecayingStatic` is (see *Added*). Note that the
  decay it named was of the *learning rate*, not of the weights — `AdamWithEuclideanDecay` (see
  *Added*) is a different method and not a rename of this one.
- **`Adam`'s `η` field is removed.** It was never applied to the direction, so `Adam(1e-3)` and
  `Adam(1e2)` produced identical results.
- Two stranded test files (`test/optimizer_status_tests.jl`, `test/special_matrices/poisson_tensor.jl`)
  were deleted. Neither was included by `runtests.jl` and both referenced symbols that no longer exist
  (`QuasiNewtonOptimizer`, `PoissonTensor`).

### Changed (breaking)

- **Method types renamed.** `EuclideanOptimizerMethod` → `OptimizerMethod` (there is one abstract type
  now); `Gradient` / `_Gradient` → `GradientMethod`; `Momentum` → `MomentumMethod`. `_BFGS` and `_DFP`
  are unchanged. `GradientMethod`, `MomentumMethod`, `Adam` and their states are now exported.
- **`Adam`'s constructor changed shape.** Because `η` used to be the *first positional* argument, `β₁`,
  `β₂` and `δ` are keyword arguments now, so an old `Adam(1e-3)` call fails loudly instead of silently
  setting `β₁ = 1e-3`. The element type is what `Adam` takes positionally: `Adam(Float32)`. Unlike
  `MomentumMethod`, `Adam` is not converted by `Optimizer`, so the type has to match the parameters.
- **The learning rate moved to the line search.** Every `OptimizerMethod` now produces only a
  *direction*; how far the optimizer goes along it is the line search's `α`. A fixed learning rate `η`
  is `linesearch = Static(η)`, and `Static` is exported for that reason. `default_linesearch` makes
  `Static(1e-3)` the default for `Adam`, whose direction is a moving average that is deliberately not
  required to descend, and `Backtracking` the default for everything else: the (quasi-)Newton methods
  because they come with a scale of their own, `GradientMethod` and `MomentumMethod` because a
  searching line search is what makes them converge rather than merely descend.

  On the SVD problem, letting the line search pick the step takes the relative error after 1000
  iterations from 1.4e-2 to 2.3e-3 (`GradientMethod`) and from 1.4e-2 to 2.2e-3 (`MomentumMethod`).
  `Bisection` reaches 6.2e-7 in the same number of *iterations*, but it costs ≈583 objective
  evaluations per iteration against `Backtracking`'s ≈25, so on any fixed budget of work
  `Backtracking` is ahead; see the table in `default_linesearch`. Pass a searching method explicitly
  when iterations rather than evaluations are what you are paying for.

  The `Backtracking` is `Backtracking(T; expand = true)`, which is *not* SimpleSolvers' own default —
  see the next entry.
- **The line search may now lengthen a step**, which is what SimpleSolvers 0.11 was needed for at the
  time this entry was written; the floor is `0.12` now, see below. A shrink-only
  backtracking search starts its trial step at `α = 1` and can never exceed it. That is right for a
  direction already scaled like a Newton step — `_BFGS` accepts `α = 1` on 74% of its iterations — but
  wrong for one that is systematically under-scaled. `_DFP`'s wants a median `α` of 8, so on the SVD
  problem it accepted the ceiling on *every* iteration and needed 47 115 of them; handing the same
  search a trial step of 3 instead of 1 was worth a factor of 217, which is what identified the ceiling
  rather than the method as the cause.

  That measurement became JuliaGNI/SimpleSolvers.jl#174 and, in SimpleSolvers 0.11, the `expand` key:
  an accepted *first* trial step is lengthened while each longer trial still satisfies sufficient
  decrease and strictly improves the merit. `default_linesearch` switches it on. Iterations, then total
  objective evaluations, Geodesic / Cayley:

  | | `expand = false` | `expand = true` |
  |---|---|---|
  | `_BFGS` | 114 / 136 iters, 2 915 / 3 446 evals | **93 / 118**, **2 389 / 3 021** |
  | `_DFP` | 47 115 / 26 479, 1 177 919 / 662 019 | **702 / 1 366**, **18 258 / 35 329** |

  It costs under 4% per iteration and, on a well-scaled problem, exactly nothing: the extrapolation
  reuses `φ(0)`, `φ'(0)` and `φ(α)`, all known once the trial step is accepted, so declining to expand
  costs no evaluation. On the sphere problem the evaluation counts are identical with and without it.

  The `_DFP` figures are for one starting point, but they are now roughly representative: across eight,
  `_DFP` under the default ranges over 387–845 iterations (`Geodesic`) and 466–1 366 (`Cayley`), and
  `_BFGS` over 93–154 / 114–156. Those `_DFP` ranges read 512–77 890 and 465–3 834 when this entry was
  first written, because `Q` became badly conditioned and how fast the expansion dug it out was close to
  arbitrary; that was the missing curvature condition, fixed below. For a DFP-heavy workload
  `StrongWolfe(T; c₂ = 0.1)` is still somewhat faster and steadier — see the next entry.

  0.11 also removes `Backtracking.α₀`, the field that appeared to configure the trial step and was never
  read — unused here, so nothing in this package changes for it. The compat bound went to `"0.11"` and
  not `"0.10, 0.11"` because `expand` does not exist in 0.10; it is `"0.12"` as released, for the step
  ceiling of issue A1b.
- **`StrongWolfe` is re-exported.** It was the only one of SimpleSolvers' six line searches this
  package did not pass through. It is not a default, but it is the better explicit choice for a
  DFP-heavy workload: `StrongWolfe(T; c₂ = 0.1)` takes `_DFP` to 207 / 279 iterations and
  16 873 / 23 818 evaluations, 1.4× to 2.0× faster in wall clock than the expanding `Backtracking`
  default, and stays inside 207–755 / 215–447 across eight starting points. The "part that matters
  more" this entry originally claimed — that the default ranged over two orders of magnitude where
  `StrongWolfe` did not — no longer holds: the curvature-condition fix below brings the default to
  387–845 / 466–1 366, so the remaining case for `StrongWolfe` here is cost rather than reliability.
  `c₂ = 0.1` and not its own default of `0.9`, at which the Wolfe conditions already hold at `α = 1` on
  99.4% of iterations, so its bracketing phase never fires and it crawls too — 26 978 iterations
  against 207.
- **Retractions are passed as instances, not functions**: `retraction = Cayley()` / `Geodesic()`, not
  `retraction = cayley`. The default is `Cayley()`.
- **`MomentumMethod`'s recursion is fixed.** It accumulated `p ← p + α∇L`, which is not momentum but an
  undamped sum: for a constant gradient it grew linearly instead of saturating at `∇L/(1 - α)`, and it
  kept pushing after `∇L → 0`. It is `p ← αp + ∇L` now, with direction `-p`. On the SVD test problem
  the relative error drops from 1.9e-2 to 9.7e-3 — from *worse* than plain gradient descent to
  slightly better, as momentum should be. ([#18])
- **`Adam`'s update formulas are fixed.** Three defects, each of which changes the iterates:
  - the bias correction was evaluated at `t + 1` rather than `t`, making the very first direction
    `0.7425⋅sign(∇L)` instead of the `sign(∇L)` the correction is supposed to give;
  - the recursion factors were `β/(1 - βᵗ)` rather than `(β - βᵗ)/(1 - βᵗ)`, which is what the
    bias-corrected form requires — the former amplifies the moments by up to `1/(1 - β)` in the first
    iterations;
  - the square root was applied to `m₂` instead of to `m̃₂ = m₂ + δ`, i.e. the direction was
    `-m₁/(m₂ + δ)` instead of `-m₁/(√m₂ + δ)`, and it corrupted the stored second moment afterwards.

  Relative error on the SVD problem improves from 1.1e-3 to 1.7e-5 (`Geodesic`) and from 1.7e-3 to
  6.0e-5 (`Cayley`).
- **`_DFP` accepts a `Manifold` and a `NamedTuple`, like `_BFGS`.** Its cache was `AbstractVector`-only,
  so anything else fell through to a `NewtonOptimizerCache` and a `MethodError`. It is lifted to
  `OptimizerSolution` the way `BFGSCache` already was: the solution and the gradient get separate type
  parameters (on a manifold they are a point and a horizontal lift, of different shapes), the section
  may be a `NamedTuple` of sections, `Q` is sized by the length of the flattening rather than by
  `length(x)`, and the quadratic form `γᵀQγ` is taken in the flattened coordinates. `HessianDFP` and
  the `Hessian(::_DFP, …)` methods are widened to match.
- **`_BFGS` and `_DFP` run on a *bare* `Manifold`.** `Q` is sized by the intrinsic dimension — the
  length of the flattening, 2 for `St(3, 1)` — while the gradient and the direction are horizontal
  lifts of the ambient shape, `3 × 3`. Four methods that the `NamedTuple` case had and the bare case
  did not sat on that boundary: `outer!` and `_mul!` for an `AbstractLieAlgHorMatrix`, `alloc_h` for a
  `Manifold`, and `_copyto!` of a point into a `GlobalSection`. Without them `_BFGS` on a bare
  manifold died in `outer!` with `AssertionError: axes(O, 1) == axes(x, 1)`. `ParameterHandling.flatten`
  gains the `GrassmannLieAlgHorMatrix` method that the Stiefel lift already had.
- **`_BFGS` and `_DFP` now actually update their inverse Hessian.** `state.ḡ` was refreshed at the end
  of the iteration, i.e. at the very iterate the next secant difference `γ = ∇f(x⁽ᵏ⁾) - ∇f(x⁽ᵏ⁻¹⁾)`
  was formed at, so `γ` was identically zero, `δᵀγ` was zero with it, and the guard around the `Q`
  update skipped it on **every** iteration. `Q` stayed the identity for the whole solve, i.e. both
  methods silently ran as steepest descent. Both caches now advance `ḡ` themselves, right after they
  have used it. On `sum(sin.(x).^2)` from `0.5·ones(3)` with `Backtracking`, `_BFGS` went from
  `1.1e-3` after exhausting all 1000 iterations to machine precision in six.
- **The `_DFP` update uses `γγᵀ` where it used to use `δδᵀ`.** DFP is
  `Q ← Q - Qγγᵀ Q/(γᵀQγ) + δδᵀ/(δᵀγ)` (nocedal2006numerical, eq. 6.15); the rank-one term that is
  subtracted was built from `cache.ΔxΔx`, which also left `cache.ΔgΔg` computed on the line above and
  never read.
- **The (quasi-)Newton directions are checked for descent.** `ensure_descent!` replaces a direction
  with `∇f⋅δ ≥ 0` by the steepest-descent direction. A Newton step only descends where the Hessian is
  positive definite, and up to SimpleSolvers 0.8 the `Bisection` and `Quadratic` line searches hid
  this by returning a *negative* step; they no longer do. Without the safeguard,
  `sum(sin.(x).^2)` from `ones(3)` — where `sin²` has second derivative `-0.83` — converges to `π/2`,
  which is a *maximum*. `Adam` and `MomentumMethod` are deliberately excluded: their direction is a
  moving average and is allowed not to descend on an individual step.
- **`AdamState` and `MomentumState` are zero-initialized.** They used `_similar`, i.e. uninitialized
  memory, which is read on the first `update!` — so the first step depended on whatever happened to be
  in memory, and `Adam` could throw a `DomainError` from `√` of a negative value.
- **`l2norm` of a `NamedTuple` combines the block norms in quadrature** instead of summing them, which
  overestimated the ℓ² norm of the flattened parameters by up to `√k` for `k` blocks — and with it
  every stopping criterion computed from it. Stopping behaviour on `NamedTuple` parameters changes.
- **`mul!(C, A, α)` and `rmul!` on the special matrix types return `C`.** They used to return the inner
  field (`C.S` / `C.A` / `C.B`), violating the LinearAlgebra contract. This made `MomentumMethod` and
  `Adam` unusable on a bare `Manifold`: for a `StiefelManifold` of size (3, 1), `_mul` degraded a
  (3, 3) `StiefelLieAlgHorMatrix` into a (2, 1) `Matrix`, and the two algorithms then died with
  `DimensionMismatch` and `CanonicalIndexError`. ([#17])
- **`ParameterHandling.flatten(T, ::Manifold)` round-trips the manifold type.** It reconstructed a
  `StiefelManifold` for every kind of manifold, so a `GrassmannManifold` came back Stiefel — with a
  different `rgrad` and a different retraction, and no error anywhere.
- **`Float32` parameter `NamedTuple`s are no longer silently promoted to `Float64`** by
  `ParameterHandling.flatten`, which defaults to `Float64`; the flattened vector was then incompatible
  with the parameters.
- **`GlobalSection` is more tightly parameterized** (`GlobalSection{T,AT<:AbstractArray{T},λT}`) and
  copies its `Y` on construction. `update_section!` gained a four-argument form
  `update_section!(Λᵗ, Λ⁽ᵗ⁻¹⁾, B, retraction)` that writes into a separate destination; the
  three-argument form forwards to it in place.
- **An unimplemented retraction now errors** and names the retraction and the argument type. The
  fallback had an empty body, so it returned `nothing` and failed further downstream with a message
  about `Nothing`.

### Changed (breaking) — dependencies

- **Zygote is dropped** in favour of **ForwardDiff** — the unified interface differentiates a scalar
  objective of a small parameter set, which is what ForwardDiff is good at — and **ParameterHandling**,
  whose `flatten` / `unflatten` pair turns a `NamedTuple` of arrays into the vector the Euclidean
  methods want.
- **SimpleSolvers is now `0.12`** (was `0.8`), and the **minimum Julia version is 1.10** (was 1.0),
  which is SimpleSolvers 0.10's floor and the oldest version CI has ever tested.

  SimpleSolvers 0.9 reworked `Options`, so several keywords that used to be accepted here are gone:
  `g_restol`, `x_abstol_break`, `x_reltol_break`, `f_reltol_break` and `g_restol_break`. This does not
  change stopping behaviour at default settings — every removed `*_break` field defaulted to `Inf`,
  and the gradient residual is now gated on `f_reltol`, whose default `√eps(T)` is the number
  `g_restol` used to default to. The successive change in `f` is gated on the new `f_suctol`, which
  inherited `f_reltol`'s former default.

  SimpleSolvers 0.12 then arrived with the three defects this package had reported against it —
  **D3** (`Bisection` reporting success when it cannot bracket), **D4** (`maxlog` on the line-search
  warnings being per session rather than per solve) and **D6** (the polynomial searches extrapolating
  `α` without bound), all now closed and gone from the catalogue below — and two breaking changes, of
  which one reaches this package:

  - **A `LinesearchMethod` implements `solve_with_status`, and `solve` is derived from it.** The
    generic `solve_with_status` used to derive itself from `solve` and now raises instead, so a
    third-party method that implements only `solve` is broken. [`DecayingStatic`](@ref) implemented
    both and its body has moved into `solve_with_status`; the custom `solve` is deleted and the
    derived one — the call plus `linesearch_warnings` — replaces it exactly. This is not
    housekeeping: the old direction meant a method reached through `solve` emitted its messages from
    inside *every iteration* of a solve, which is the one thing the `LinesearchMethod` contract
    promises does not happen, and 0.12 removed the `maxlog` caps that used to hold that back.
  - `DecayingStatic` also honours a caller's `params.αmax` now, as `Static` does. It has no ceiling
    of its own — the schedule is the caller's to fix — but a caller that says no step above a given
    length is admissible means a scheduled one too.

  Nothing else here changed for it. `solver_step!` already called `solve_with_status` and never
  `linesearch_warnings`, so this package was already on the quiet channel that 0.12 makes structural,
  and it reads the outcome rather than the log (see `linesearch_rejected`). The whole test suite
  passes under 0.12 with no other edit.

### Fixed

- **A manifold solve bounds the step a line search may take (issues A1b, A15 and B3).**
  `solver_step!` now hands the search `params.αmax = c⋅2π/‖δ‖` through the new
  `linesearch_parameters`, with `c` the new `DEFAULT_STEP_CEILING` (`1`, i.e. never more than one full
  turn), settable per solve as `Optimizer(x, F; step_ceiling = …)` and disabled with `Inf`. Euclidean
  parameters get no ceiling and need none — neither an `AbstractVector`, where the field is omitted,
  nor a `NamedTuple` of ordinary arrays, where it is `Inf`.

  On a `NamedTuple` the ceiling is derived **per block** and minimised over the blocks that live on a
  manifold (`_manifold_αmax`), because the one `α` scales every block and each manifold block needs
  `‖αδᵢ‖ ≤ 2πc`. A block that is an ordinary array contributes none: `2π` is the turn of a rotation,
  and a vector space has no such scale either to impose or to tighten its neighbours with.

  **A line search bounds its step by the merit, and on a compact manifold the merit is bounded**, so
  that test never fires: `φ(α)` at `α = 1e9` can be genuinely *lower* than at `α = 0`, and a search
  reporting a decrease there is telling the truth. On the SVD problem `Quadratic` returned
  `α = 4.3e7` on a direction of norm `5.54` — a step of `‖αδ‖ = 2.4e8` — and the solve then reported
  *convergence* from a point no longer on `St(20, 3)`.

  Nothing about the direction was wrong at that step (`‖δ‖` in the same range as the two before it,
  `λmax(Q) = 3.86`), and two iterations later, with `Q` restarted to the identity so the direction
  *was* `-∇f`, the same search returned `8.6e7`. Both of the fixes this entry's own catalogue entry
  proposed for itself — an exact `Cayley` differential, then damping the quasi-Newton update — were
  implemented or measured and ruled out. The bound had to be on the **step**, and it is not a property
  of `φ`: it is the `2π` of a rotation over `‖δ‖`, which changes at every solver step.

  Hence the split. SimpleSolvers 0.12 takes the per-call ceiling (issue D6, filed from here) and
  stops its bracketing *at* it rather than clamping afterwards, so the merit is measured at the step
  handed back; this package supplies the value, because choosing it is a statement about the geometry.
  Upstream is explicit that its own `65536` backstop cannot close this: at `‖δ‖ ≈ 5.5` it still permits
  `‖αδ‖ = 3.6e5`.

  Over the eight starting points of `scripts/retraction_accuracy.jl`, counting solves that end with
  both factors still on the manifold (`check ≤ 1e-12`), ceiling off → on:

  | combination | before | after | worst `check` |
  |---|---|---|---|
  | `_BFGS` `Quadratic` `Cayley` | 4 of 8 | **8 of 8** | `3.2e-1` → `6.1e-14` |
  | `_BFGS` `BierlaireQuadratic` `Cayley` | 4 of 8 | **8 of 8** | `5.5e-1` → `6.9e-14` |
  | `_BFGS` `Backtracking(expand)` `Geodesic` | 7 of 8 | **8 of 8** | `2.8e-12` → `6.0e-14` |
  | `_BFGS` `Backtracking` `Geodesic` | 7 of 8 | **8 of 8** | `2.8e-12` → `6.3e-14` |

  All twenty combinations of that sweep are now 8 of 8, and the runs that used to exhaust a 20 000
  cap finish in 176 and 281 iterations. **The last two rows were never part of A1b** and are the same
  defect: that `2.8e-12` is the `_BFGS` + `Backtracking` + `Geodesic` seed 2 that `svd_optim.jl`
  singled out as "the worst of the eight by two orders of magnitude" and attributed to accumulation
  over 147 iterations. That attribution was wrong — it is one over-long step — and bounding the step
  removes it. A *shrink-only* `Backtracking` getting there at all is the surprise, and the answer is
  that its expansion phase can exceed `α = 1` while `‖δ‖` is what makes `α = 1` too far: the mechanism
  is not confined to the searches that extrapolate polynomials.

  Consequences for the rest of the package, all measured: the worst `check` over the whole sweep is
  `2.5e-13`, so `MANIFOLD_TOLERANCE` at `1e-12` clears it and the `1e-11`-or-`ProjectedSkew` caveat
  in `svd_optim.jl` is retired; the worst `rg` is `3.8e-7`, giving `CONVERGED_GRADIENT_TOLERANCE` a
  factor of 27. **Cost on the pinned seed: none.** Every figure `svd_tables()` regenerates, on both
  retractions, is reproduced to the digit with the ceiling on and off — the ceiling does not bind on
  seed 1234 at all, and what it buys is on the other seven.

  That last sentence was not true of the ceiling as first written, and the reason is issue **A15**,
  which the review of [#44] closed along with **B3**, three paragraphs down. Both were opened by this
  same change and shut within it, which is why they are described here rather than in the catalogue.
  Deriving the bound from `2π` over the norm of the *whole* direction combines the blocks of a
  `NamedTuple` in quadrature, so each block paid for its neighbours: on this problem, where both
  blocks are manifolds, that tightened it by up to `√2` and bound three `Geodesic` cells (`_BFGS`
  `Quadratic` 111 → 120 iterations, `_BFGS` `BierlaireQuadratic` 130 → 113, `_DFP` `Quadratic`
  175 → 308). They looked like the price of bounding the step and were the price of a sloppy norm.
  Worse, `ArrayNamedTuple` is *any* `NamedTuple` of arrays, so a manifold-free one was bounded by a
  rotation its problem does not have — measured at 3 184 iterations against 1 for the same Euclidean
  problem written as a vector. Per-block fixes both, and the three cells above go back to their
  no-ceiling values.

  One interaction with upstream, and it is why `linesearch_rejected` takes the ceiling as an argument
  (issue **B3**). Where the ceiling binds hard a search can report `LINESEARCH_FLOOR` — a claim about
  the *direction*, which the one-argument form acts on by restarting `Q` — when what was established
  is only that no *permitted* step decreases the merit measurably. A `LINESEARCH_FLOOR` returned at
  the ceiling is therefore exempt and its step is taken; below the ceiling it is a rejection as
  before, and `LINESEARCH_EXHAUSTED` and `LINESEARCH_NO_DESCENT` are never exempt, being true of the
  direction whatever ceiling was in force. Upstream declined to flag the capped case on the
  `LinesearchStatus` on the grounds that a caller who set the ceiling can compare it against
  `steplength` itself (issue D7); this is that comparison.

- **`Adam` and `MomentumMethod` no longer take the step a line search has rejected.** `solver_step!`
  restarts and searches along steepest descent when the outcome is `LINESEARCH_FLOOR`,
  `LINESEARCH_EXHAUSTED` or `LINESEARCH_NO_DESCENT`, and the two methods whose direction carries state
  were exempt from it. The reasoning was that `ensure_descent!` exempts them — a moving average is
  *allowed* not to descend on an individual step — and it does not carry over: a rejected search
  returns `α = 1` untouched, so the exemption did not permit a non-descent step, it took the
  **longest** step available along one.

  On Rosenbrock from `(-1.2, 1)` with `MomentumMethod(0.1)`, the solve reaches `f = 7.8e-5` by
  iteration 400 and is then ratcheted to `Inf` by thirteen such steps:

  | iteration | outcome | `α` | `f` |
  |---|---|---|---|
  | 441 | `LINESEARCH_NO_DESCENT` | 1.0 | 4.97e-2 → 4.65e3 |
  | 443 | `LINESEARCH_NO_DESCENT` | 1.0 | 8.16e1 → 5.33e9 |
  | 453 | `LINESEARCH_NO_DESCENT` | 1.0 | 1.46e3 → 4.41e19 |

  Each multiplies `f` by between `1e3` and `1e42`; the steps in between descend and cannot make it
  back. Iterations and final `f` on that problem, at a cap of 10 000:

  | | `Backtracking` | `Backtracking(expand)` | `BierlaireQuadratic` | `StrongWolfe(c₂ = 0.1)` |
  |---|---|---|---|---|
  | `MomentumMethod(0.1)` before | 379, **`Inf`** | 457, **`Inf`** | 6, **`Inf`** | 3 136, 2.7e-16 |
  | after | 2 921, **1.9e-16** | 2 693, **1.6e-16** | 355, **1.3e-16** | 3 254, 2.6e-16 |
  | `Adam` before | 10 000 (cap), 3.0e-5 | 275, 1.4e-16 | 1 941, 4.0e-17 | 2 846, 2.3e-16 |
  | after | **453**, 8.6e-18 | 256, 2.0e-20 | **285**, 1.7e-16 | **294**, 5.0e-17 |

  `GradientMethod` is bit-identical throughout — it is not in `FirstOrderMethodWithState`, so it was
  never exempt, which makes it the control. So is every `Static` figure, since that search reports no
  outcome to act on: `Static(0.1)` still diverges on Rosenbrock for both first-order methods, which is
  an over-large fixed step on a badly scaled problem and a different matter.

  **This also retires most of issue A9.** `Adam` + `BierlaireQuadratic` on the two-sphere problem of
  `test/manifold_linesearch_tests.jl` used to run out all 1 000 iterations under both retractions
  while sitting `6.8e-6` from the minimiser — at the answer, with no criterion it could meet. It now
  terminates in 251–286, and all fourteen (line search, retraction) combinations terminate on a
  criterion, in 251–331 iterations. The worst distance over the fourteen is `5.0e-7` and that one is
  `Static`; every searching line search is at `1.8e-8` or better. What survives of A9 is the cost
  argument, which is unchanged: `Adam` needs 251–331 iterations there where `GradientMethod` and
  `MomentumMethod` need 9–64, so `default_linesearch` keeps `Static` for `AdamFamily`.

  The momentum recursion is untouched: `p ← αp + ∇f` is evaluated in `update!(::MomentumState, …)`
  from `gradient_array(cache)` *after* the step, so which direction the step was taken along does not
  enter it. `ensure_descent!`, which acts on the direction before the search, still exempts both
  methods.

  Two things the open-issue entry for this (A7) had recorded and that measuring it did not bear out,
  kept here because they are the reason the fix is what it is:

  - **its `194 of 200` count of `LINESEARCH_NO_DESCENT` does not reproduce.** On the same problem,
    method and line search it is 3 of the first 200 and 13 of all 457. The direction does not ascend
    on almost every step; the searches overwhelmingly report `LINESEARCH_DECREASED` and the solve
    genuinely descends for 400 iterations. What the thirteen do is multiply `f` by `1e3`..`1e42`
    *each*, and the descending steps in between cannot make that back.
  - **neither guard it proposed would have fired.** "A bound on `‖p‖` relative to `‖∇f‖`" never
    triggers: that ratio stays between `0.57` and `6.8`, because it is the gradient that explodes and
    the momentum follows it. "A count of *consecutive* `LINESEARCH_NO_DESCENT` outcomes" never
    triggers either — the thirteen events are isolated. The question was never how often the
    direction ascends, but whether the step is taken when it does.

- **The line-search slope is the derivative of the line-search merit under `Cayley` too.**
  ``\varphi'(\alpha) = \langle\nabla{}f(x(\alpha)), B\rangle`` holds only where
  ``\alpha \mapsto \mathrm{retract}(\alpha{}B)`` is a one-parameter subgroup. `Geodesic` is one and
  `Cayley` is not, so pairing against the direction `B` regardless gave a slope that was exact at
  ``\alpha = 0`` and drifted from there. Against a central difference of the merit the search itself
  evaluates, on a `St(6, 3)` problem:

  | ``\alpha`` | 0 | 0.25 | 0.5 | 1 | 2 |
  |---|---|---|---|---|---|
  | paired with ``B`` | exact | 2.2% | 8.9% | 36% | **143%** |
  | with ``D(\alpha)`` | exact | 4e-10 | 1e-9 | 4e-9 | 4e-10 |

  The second row is the central difference's own truncation error at `h = 1e-6`, i.e. the slope is
  now exact to what the check can resolve. The new `retraction_differential` supplies the generator
  that turns with the step: with ``M = (\mathbb{I} - \frac{\alpha}{2}B)^{-1}``,
  ``\frac{d}{d\alpha}\mathrm{Cayley}(\alpha{}B) = MBM``, so the velocity of the trial curve is
  ``W(\alpha)(M^TBM)E`` where ``W(\alpha)`` is the frame the trial point was built in. Both inverses
  go through `lift_factors` and the Woodbury identity exactly as `cayley` does, so no ``N \times N``
  matrix is formed and the cost is ``O(Nn^2 + n^3)``. For `Geodesic` — and for an ordinary array under
  either retraction, where the retraction is addition — ``D(\alpha) = B`` and nothing is computed.

  **What is bit-identical**, verified over the ten (method, line search) combinations of
  `scripts/retraction_accuracy.jl` on the pinned seed and eight starting points: every `Geodesic`
  figure in the package, in every column; both `Backtracking` rows under `Cayley`, because
  `Backtracking` evaluates ``\varphi'`` at ``\alpha = 0`` only, where ``D(0) = B`` is returned
  untouched — so the default path costs nothing for this, in accuracy or in work; and, on the SVD
  problem, every `BierlaireQuadratic` figure, which is what shows that search never asks for
  ``\varphi'`` away from ``\alpha = 0`` there.

  **What moves** is `Bisection`, `StrongWolfe` and `Quadratic` under `Cayley`. Iterations and
  objective evaluations on the SVD problem, seed 1234:

  | | before | after |
  |---|---|---|
  | `_BFGS` + `Bisection` | 92 / 54 970 | 114 / 67 020 |
  | `_BFGS` + `StrongWolfe(c₂ = 0.1)` | 139 / 8 354 | 135 / 7 870 |
  | `_DFP` + `Bisection` | 96 / 56 106 | 110 / 64 306 |
  | `_DFP` + `Quadratic` | 550 / 54 176 | 529 / 50 656 |

  `Bisection` taking more iterations for a *correct* slope than for a wrong one is not a regression —
  it bisects ``\varphi'``, so a different slope is a different sequence of brackets — and its spread
  over the eight starting points tightens, 88–129 to 102–124 for `_DFP`. The clearest gain is
  `_DFP` + `Quadratic`, whose spread goes from 168–1 211 to 164–735.

  **It did not close issue A1b**, which is what it was written for, and that was the more useful
  result. A1b proposed an exact `Cayley` differential as the likely fix for `_BFGS` +
  `Quadratic`/`BierlaireQuadratic` running to the iteration cap and ending off the manifold on two of
  eight starting points. One of those four cases was fixed — `Quadratic` on seed 2 went from the
  20 000-iteration cap at `check = 5.0e-2` to **90 iterations at `check = 6.4e-15`** — and three were
  not. Ruling the slope out is what moved the diagnosis onto the *step*, which is where the cause was;
  see the step-ceiling entry above. This differential is worth having on its own account and is not a
  fix for A1b.

  Two things from the review of [#40], both in the *Retractions* page rather than here. That
  `α ↦ Cayley(αB̄)` is not a one-parameter subgroup is now *shown* and not asserted: everything in
  sight is a rational function of `B̄`, so `Cay(αB̄)Cay(βB̄)` and `Cay((α+β)B̄)` differ by a `tsB̄²` in
  both factors, and on a `St(6, 3)` lift of norm 2.99 the gap is `1.28` at `α = β = 1` against `8e-16`
  for `exp`. And the mechanism is the *parameterisation*, not the approximation, which `N = 2`
  separates completely: there `Cayley(αJ) = exp(2·atan(α/2)·J)` to the last bit, so the curve is the
  geodesic exactly and the slope is still wrong — by `1 + α²/4`, which is `D(α)` at `J² = -I`.

  That case is also how to read the percentages: to leading order the error is `α²λ²/4` for an
  eigenvalue `±iλ` of `B̄`, so it depends on the lift as much as on the step, and the same measurement
  gives 4.5% / 18% / 72% / 288% on the `St(3, 1)` sphere against the 2.2% / 8.9% / 36% / 143% quoted
  above for `St(6, 3)`. Figures here now name their problem for that reason.

- **`GradientMethod` and `MomentumMethod` no longer throw on their own default line search.**
  `Optimizer(ones(3), x -> sum(x.^2); algorithm = GradientMethod())` followed by a `solve!` was a
  `MethodError`: `trial_slope`'s `AbstractVector` branch calls `gradient(cache)`, which only
  `NewtonOptimizerCache`, `BFGSCache` and `DFPCache` defined, so none of the three first-order
  methods could use *any* line search that evaluates ``\varphi'`` on Euclidean vector parameters.
  That became the *default* path in 0.2.0, when `default_linesearch` started returning
  `Backtracking(T; expand = true)` for everything outside `AdamFamily`. Manifold parameters were
  never affected — that branch of `trial_slope` allocates and never touches the cache.

  Defining the accessor is not on its own enough, and the second half is the interesting one.
  `trial_slope` evaluates the trial gradient *into* the cache — that is what makes it
  allocation-free — while `update!(::MomentumState, ...)` re-runs ``p \gets \alpha{}p + \nabla{}f(x_k)``
  from the same array afterwards. Sharing one array made the momentum accumulate the gradient at
  whatever trial step the search last probed. Worst relative error in the state's momentum over eight
  iterations of ``f(x) = \sum(x^2 + 0.1x^4 + 0.3\sin 3x)``:

  | | `Static` | `Backtracking` | `Bisection` | `Quadratic` | `BierlaireQuadratic` | `StrongWolfe` |
  |---|---|---|---|---|---|---|
  | shared array | 0 | 0 | **1.04** | **1.04** | **4.51** | **1.04** |
  | scratch array | 0 | 0 | 0 | 0 | 0 | 0 |

  `Backtracking` is exact by accident: it evaluates ``\varphi'`` once, at ``\alpha = 0``, where the
  trial gradient *is* ``\nabla{}f(x_k)``. So the three first-order caches carry a scratch array of
  their own, reached through `latest_gradient`, and `cache.g` stays what the direction and the state
  updates need it to be.

- **The gradient residual is measured at the iterate a solve returns.** `rg` was
  ``\|\nabla{}f(x_k)\|`` at the iterate the step *started* from, for every method. Under `Static`
  that is harmless — the direction is a scaled gradient, so a vanishing gradient means a vanishing
  step — and under a direction that carries momentum it is not. A line search accurate enough to
  drive ``\nabla{}f(x_1) \approx 0`` made `g_converged` fire while the momentum term was still moving
  the iterate: `MomentumMethod` + `Backtracking` on ``f(x) = 1 + x^2`` from ``x = 1`` stopped after
  two iterations at ``x = -0.2`` reporting `rg = 0`, where ``\|\nabla{}f(x)\| = 0.4`` and the momentum
  was ``2``. Final ``\|x\|`` from `ones(3)`, before and after:

  | objective | method | `Bisection` | `Quadratic` | `BierlaireQuadratic` |
  |---|---|---|---|---|
  | ``1 + \|x\|^2`` | `MomentumMethod` | 0.346 → **0** | 0.346 → **0** | 4.5e-4 → **1.1e-8** |
  | ``1 + \|x\|^2`` | `Adam` | 1.16 → **0** | 1.16 → **7.7e-16** | 1.2e-5 → **9.5e-13** |
  | ``\sum\sqrt{1+x^2}`` | `MomentumMethod` | 0.122 → **3.9e-16** | 0.122 → **7.9e-14** | 0.122 → **1.1e-9** |
  | ``\sum\sqrt{1+x^2}`` | `Adam` | 1.16 → **3.9e-16** | 1.16 → **7.7e-16** | 0.104 → **4.5e-9** |

  `Adam` was the worse of the two — at ``\|x\| = 1.16`` it had barely left `ones(3)` — and both
  reported convergence. `solver_step!` now refreshes `latest_gradient` at the accepted iterate. It
  never cost an *iteration*: across the 42 (objective, method, line search) combinations measured the
  count is equal or one lower.

  **And it costs no gradient evaluation either**, which is not obvious and was not free. The refresh
  computes ``\nabla{}f(x_{k+1})`` in the frame of `section(cache)`, and that is bit-for-bit what
  `update!(cache, state, …)` recomputes at the top of the next step — `update_section!`'s
  three-argument method has the body the two-argument one `update!(::MomentumState, …)` uses, so the
  cache's frame after a step *is* the state's frame after `update!`. `store_gradient!` therefore
  reuses it instead of evaluating again, guarded on `solution(cache) == x` and
  `section(cache) == section(state)` so that a caller which moves the iterate between steps falls
  back rather than silently reusing a stale value. On the SVD problem of
  `test/optimizer_convergence/svd_optim.jl`, `Adam` + `Static` over 2 000 iterations (`err = 1.7097`
  in every column, i.e. one trajectory):

  | | before this release | refresh, no reuse | as shipped |
  |---|---|---|---|
  | wall clock | 124 ms | 167 ms (1.35×) | **128 ms (1.03×)** |
  | ``\nabla{}f`` per iteration | 1 | 2 | **1** |

  `rgₐ` is formed from the same two arrays — ``\nabla{}f(x_{k+1}) - \nabla{}f(x_k)``, the successive
  difference `OptimizerStatus` prints it as — so the two `g` rows of a status are about one step
  rather than about two different ones. It used to come from `state.ḡ`, which is two iterates behind
  `cache.g` for these three methods and is uninitialised on the first: on
  ``f(x) = \sum(x^2 + 0.1x^4)`` that reported `rgₐ = 4.976` where the successive difference is
  `0.295`. The remaining half of that — `Δf̃` still reads `state.ḡ` — is open issue A10 below.

  `Newton`, `_BFGS` and `_DFP` are untouched — `latest_gradient` defaults to `gradient(cache)`,
  nothing refreshes it for them and `store_gradient!` is not on their path. Verified bit-for-bit: 266
  solves over Rosenbrock, the SVD problem and a two-sphere `NamedTuple`, across all seven line
  searches, both retractions and all six methods, reproduce `rg`, the iterate, the value and `check`
  to the last digit; `rgₐ` moves for the three first-order methods and for nothing else.

- **…and for the (quasi-)Newton methods too, where it was not the previous iterate but whichever
  point the line search last probed.** `latest_gradient` aliased `cache.g` on `NewtonOptimizerCache`,
  `BFGSCache` and `DFPCache`, and `trial_slope` evaluates the trial gradient into it, so `rg` reported
  ``\|\nabla{}f\|`` wherever ``\varphi'`` was last asked for. The entry above left these three alone
  so that its own tables stayed bit-identical; this is what that deferred, catalogued as A8. On
  Rosenbrock from ``(-1.2, 1)``, `rg` against ``\|\nabla{}f\|`` at the iterate the solve returns:

  | | `Backtracking(expand)` | `Bisection` | `Quadratic` | `StrongWolfe(c₂ = 0.1)` |
  |---|---|---|---|---|
  | `Newton` before | `4.97e-14` vs `0` | 1.0× | 1.0× | 1.0× |
  | `_BFGS` before | **5.78e4×** | 1.0× | 1.0× | 1.0× |
  | `_DFP` before | **299×** | 1.0× | 1.0× | 1.0× |
  | all three after | 1.00× | 1.00× | 1.00× | 1.00× |

  The three bracketing searches came out exact only because their last ``\varphi'`` evaluation happens
  to land at the accepted ``\alpha``; the default `Backtracking` evaluates it at ``\alpha = 0`` only,
  which is the iterate the step *started* from. So the same `rg` meant a different point depending on
  which line search ran, and was not comparable across the rows of any table in this package.

  **It costs `_BFGS` and `_DFP` no gradient evaluation.** Their `update!(cache, state, grad, x)`
  recomputed `global_rep(section(state), grad(x))`, which is bit-for-bit what the refresh at the end
  of the previous `solver_step!` produced, so it goes through the same `store_gradient!` the
  first-order caches use. `NewtonOptimizerCache` goes through it too — all six caches now do — which
  is what makes `g̃_is_current` mean something there; it changes no count, because the frames `Newton`
  compares never agree inside a solve (that is A13). Over the twenty combinations of the eight-seed
  sweep in `scripts/retraction_accuracy.jl` the objective-evaluation count rises by exactly 10 per
  solve — one gradient evaluation on that problem, `GradientAutodiff` costing ten objective calls for
  its 60 parameters — and 10 is per *solve*, not per iteration: it is the refresh at the last iterate,
  the one no `update!` follows and so the one nothing reuses. `Newton` does pay one gradient
  evaluation per iteration (Rosenbrock, 103 → 124 over 25 iterations), because
  `update!(::NewtonOptimizerState, …)` advances the state's section by the *gradient* rather than by
  the direction, so the frames do not match and the guard correctly declines to reuse. That is the
  path already marked "this will have to be removed later" and it is left alone.

  **What moves.** A correct `rg` gates `g_converged` correctly, so a solve stops when it has met the
  criterion instead of overshooting it. Iterations: 19 of the 20 sweep combinations are unchanged
  (`_BFGS` + `StrongWolfe(c₂ = 0.1)` under `Geodesic`, 136 → 135, is the exception), and on Rosenbrock
  every method loses either zero or one. The stale value overestimated the residual near a minimiser,
  so the worst `rg` over the eighteen converging combinations × eight starting points improves from
  `2.5e-7` to `2.0e-7` — `CONVERGED_GRADIENT_TOLERANCE` has a factor of 50 of headroom now rather than
  40. `test/descent_direction_tests.jl` asserted `F(x) < 1e-27` on `sum(sin²)`, which was measuring
  the overshoot; what the criterion guarantees is ``\|\nabla{}F\| \leq \sqrt{\varepsilon}``, i.e.
  ``F \approx \|\nabla{}F\|^2/4 \approx 5.6\times10^{-17}``, and the worst of its 48 combinations is
  `4.2e-17`. It asserts `1e-15`, still fifteen orders below the `F = 3` maximum it exists to exclude.

  `gradient_difference!` moves to the same successive difference for all three caches, which **retires
  the known issue that `|g(x) - g(x')|` is structurally zero for `Newton`**: `solver_step!` advanced
  `state.ḡ` at the very iterate the cache took its gradient at, so the default could not have produced
  anything else. For `_BFGS` and `_DFP` it was the `γ` of the secant pair, one step behind the `rg`
  printed next to it.

  Every objective-evaluation count for the SVD problem in `default_linesearch`'s docstring and in
  `svd_optim.jl` is re-measured and ten higher. The *historical* before/after tables further up in
  this file are left as they were measured: their "before" column belongs to a code state that no
  longer exists, and moving only the "after" column would make them incomparable.

- **`x_converged` no longer fires on a solve that has diverged.** `rxᵣ = rxₐ / l2norm(cache.x)`
  measures "the iterate stopped moving" only while ``\|x\|`` is bounded. On the divergence removed
  above, a step of ``\|\delta\| = 345`` at an iterate of magnitude ``10^{100}`` gave
  ``rx_r \approx 3.4\times10^{-98}``, far under `x_reltol`, which is `2eps`, and the solve reported
  success. This was catalogued as A4 and documented rather than fixed, on the grounds that closing it
  needs a threshold on ``\|x\|`` that no property of the problem supplies. Two guards that need none:

  - the denominator is the new `solution_scale` rather than `l2norm`. On a manifold ``Y^TY =
    \mathbb{I}`` makes ``\|Y\|_F = \sqrt{n}`` *exactly*, so the scale is a constant the geometry
    supplies and a measured norm that is not that constant is itself the divergence signal; that trace
    reads ``345/\sqrt{3} \approx 199`` instead. A `NamedTuple` combines in quadrature, using the
    nominal scale for its manifold blocks and the measured one for the rest, and for Euclidean
    parameters `solution_scale` *is* `l2norm`.
  - `x_converged` also requires `!f_increased`. A vanishing step is evidence of convergence only if
    the objective did not just go up, and in that trace it went `3.38 → 9.13 → 1.2e169`. This is the
    only guard the Euclidean case has.

  `f_increased` itself was `abs(f) > abs(f̄)`, which is not "f increased" for an objective that takes
  negative values — `-5 → -6` is a decrease and read as an increase. It is `f > f̄` now. Nothing acted
  on the flag before (`allow_f_increases` defaults to `true`), so this was invisible; `x_converged`
  acts on it now.

  Measured over 264 solves — Rosenbrock, `sum(sin²)`, two Euclidean objectives, the `St(3,1)` sphere
  and a manifold `NamedTuple`, over up to six methods and six line searches each — **every numeric
  column is bit-identical**, and the eight-seed SVD sweep reproduces to the digit in all twenty
  combinations.
  What changes is eight reported flags, all on `sum(sin²)` solves whose last step raised `f` by
  round-off around the minimum and all of which keep `g_converged`, so no solve loses a stop or an
  iteration; and fourteen spurious `f_increased` flags on the negative-valued objective.

  What is *not* closed, and is now documented on `convergence_measures` rather than in the catalogue:
  a Euclidean solve that runs away **downhill** has no scale to be measured against and would still be
  reported as converged. The failure is unreachable from a solve in any case (`linesearch_rejected`,
  `curvature_is_usable`), which is why the regression test in the new
  `test/optimizer_status_tests.jl` builds the state it produced out of the same cache and state a
  solve hands to `OptimizerStatus`.

- **The `Geodesic` retraction no longer silently leaves the manifold for a large step.** `geodesic`
  built the exponential by summing ``\mathfrak{A}(X) = \sum_{n\geq1}X^{n-1}/n!`` directly. That series
  converges everywhere but is only *accurate* for a small argument, and the argument here is not
  small: the factorisation ``\bar{B} = B'(B'')^T`` puts ``\frac{1}{4}A^2 - B^TB`` in a block of
  ``X = (B'')^TB'``, so ``\|X\| \approx \|\bar{B}\|^2/4`` while its spectral radius is only
  ``\approx\|\bar{B}\|``. The terms cancel, and nothing reported it. `check(geodesic(B))` on a random
  `StiefelLieAlgHorMatrix(20, 3)`:

  | `‖B̄‖` | 5.8 | 17.8 | 36.5 | 78.8 | 160 | 361 | 767 |
  |---|---|---|---|---|---|---|---|
  | before | `2.1e-15` | `2.6e-12` | `4.4e-7` | `8.3e10` | `4.2e55` | `1.4e168` | `NaN` |
  | after | `1.1e-15` | `3.5e-15` | `7.9e-15` | `2.5e-14` | `9.0e-15` | `3.6e-14` | `7.7e-14` |

  At `‖B̄‖ = 79` the "retracted" point was not on the Stiefel manifold in any sense. `Cayley` was never
  affected — it inverts a `2n × 2n` matrix rather than summing a series.

  The fix is scaling and squaring, and it stays at `2n × 2n` throughout: the low-rank form is closed
  under squaring, `(I + B'W(B'')ᵀ)² = I + B'(2W + WXW)(B'')ᵀ`, so squaring the *exponential* is one
  application of `W ↦ 2W + WXW` and no `N × N` matrix is ever squared. It is also **faster** than what
  it replaces, by 1.6× at `N = 200, n = 10` and 4.6× at `N = 500, n = 50`, because the scaled series
  converges in a handful of terms where the unscaled one ground through hundreds.

  Consequences elsewhere. In `test/optimizer_convergence/svd_optim.jl` the worst `check` over eight
  starting points was `2.45e-5` (`_BFGS` + `Backtracking` + `Geodesic`), five orders of magnitude past
  that file's `MANIFOLD_TOLERANCE` of `1e-12`; it is `2.8e-12` now. Every `Geodesic` iteration and
  evaluation count in this package moved by a few percent, since a more accurate exponential is a
  different trajectory — the tables in `svd_optim.jl` and in `default_linesearch`'s docstring are
  re-measured, and `scripts/retraction_accuracy.jl` regenerates them. The `Cayley` columns are
  unchanged to the digit.

  `Geodesic` is now also the *cheaper* of the two retractions for `N ≳ 50`, which reverses what its
  docstring used to say: `cayley` finishes with a product of two `N × N` matrices at `O(N³)` where
  `geodesic` only assembles `I + B'𝔄(X)(B'')ᵀ` at `O(N²n)`. At `N = 1000, n = 20` that is 2.5 ms against
  39 ms.

- **`check` works on a `GrassmannManifold`.** It was defined for `StiefelManifold` only, so the one
  function that measures distance from the manifold — the assertion every manifold test rests on —
  was a `MethodError` for the other of the two manifolds this package provides. It is now
  `check(::Manifold)`, since the representative of a `GrassmannManifold` point satisfies `YᵀY = I`
  just as the Stiefel one does. This is why the accuracy loss above went unnoticed for so long: half
  the retraction paths had nothing that could have caught it.

- **`Optimizer`'s constructors no longer nest three levels of `kwargs...`, which cost Julia 1.12
  fifteen minutes of compile time per specialization.** The test suite ran for 31–42 minutes on 1.12
  across all three CI operating systems, against 3–5 minutes on 1.10, 1.13 and nightly, and
  `test/optimizer_convergence/svd_optim.jl` accounted for the whole difference
  (`Optimizer Convergence | 70 70 16m01.9s`, every other testset normal). It was never the numerical
  work: the identical solves driven from a script take 6.94 s on 1.12 and 7.04 s on 1.13, with the same
  iteration and evaluation counts.

  The trigger is having the `Optimizer` constructor and the `solve!` call in the *same* inferred
  function body — which is what any ordinary `function solve_my_problem(...)` does. Neither half is
  slow alone on 1.12: 0.99 s for the constructor, 2.35 s for `solve!`, 908 s for the two together.
  Inference has to resolve the `Core.kwcall` chain before it knows the constructor's return type, and
  on 1.12 propagating that into `solve!` goes superlinear.

  `Options` is now built once in the outermost method and passed positionally from there, so the
  return type does not depend on which keywords were given, and `Optimizer(x, F; …)` reaches the inner
  constructor through one level of splatting rather than three:

  | construction + solve in one body | 1.13 | 1.12 |
  |---|---|---|
  | before | 4.35 s | **940.86 s** |
  | before, behind a `@noinline` boundary | 4.57 s | 925.27 s |
  | after | 4.15 s | **6.71 s** |

  A 140× improvement on 1.12 and no change elsewhere. The second row is worth noting: a barrier around
  the construction does not help, and neither does `@nospecialize` on the enclosing function — only
  flattening the chain does, which is why the fix is where it is rather than at the call site. The
  regression itself is upstream and already fixed in 1.13 and nightly.

  No API change: every keyword `Optimizer` accepted, it still accepts.
- **A line search that reports it could not decrease the merit no longer gets its step taken.**
  `solver_step!` called `SimpleSolvers.solve`, which returns the step length and nothing else, so
  `LINESEARCH_FLOOR`, `LINESEARCH_EXHAUSTED` and `LINESEARCH_NO_DESCENT` were indistinguishable from a
  successful search. It now calls `solve_with_status`, and on any of those three outcomes restarts the
  inverse Hessian (`restart!`), sets the direction to steepest descent and searches once more. See
  `linesearch_rejected` for why the trigger is the outcome and not `φ > φ₀`.

  This was the `check(Y) = 1e200` divergence recorded in `test/optimizer_convergence/svd_optim.jl` and
  in commit `8673007`. On one of eight starting points, `_BFGS` + `Bisection` + `Geodesic` stopped
  after 4 iterations off the manifold altogether and reported *convergence*: `Bisection` bisects `φ'`,
  so on a non-convex ray it settled on a stationary point that was a maximum, said so
  (`LINESEARCH_FLOOR`, `φ(1) = φ(0)` exactly), and the step was taken anyway. `f` went from 3.38 to
  9.13, the corrupted secant pair gave the next direction `‖δ‖ = 345`, and retracting a lift that
  large left the manifold; `x_converged` then fired because `‖δ‖/‖x‖ ≈ 1e-98` once `‖x‖` was at
  `1e100`. That starting point now converges in 121 iterations at `check(Y) = 6e-14`.

  It also closes a second hole, which had been diagnosed as a tolerance problem. `@test status(result).rg < 1e-5`
  failed on CI at `1.354e-5`, and the assertion was unguaranteed rather than unlucky: over the ten
  (method, line search, retraction) combinations that test runs and eight starting points each,
  `g_converged` is `false` in **all eighty** — every solve terminates on `f_converged`, and `‖∇f‖`
  there ranged over `1.5e-8 .. 1.8e-5`. With the restart in place the worst case over the same eighty
  runs is `2.9e-7`, so `1e-5` has a factor of 35 of headroom and is now a real bound. ([#33])
- **The quasi-Newton update enforces the curvature condition.** The guard was
  `!iszero(ΔxΔg) && !isnan(ΔxΔg)`, which admits a negative `δᵀγ` as readily as a positive one — and
  admits denominators that are zero to within round-off, which it then divides a rank-two correction
  by. On the SVD problem `δᵀγ` took the values `-12.8`, `-4.5e-16` and `+1.5e-15` on consecutive
  iterations; `λmax(Q)` went from 3 to 442 as a result, and `λmin(Q)` to `-398` from another starting
  point. Both BFGS and DFP preserve positive definiteness of `Q` only for `δᵀγ > 0`, so
  `curvature_is_usable` now requires `δᵀγ > 1e-8 ⋅ ‖δ‖‖γ‖`. The threshold is relative because an
  absolute one cannot tell `1.5e-15` on a problem scaled to `1e0` from a legitimate pairing on a
  problem scaled to `1e-15`; its value barely matters, since `1e-8` and `eps(T)` behave identically.

  This is where `_DFP`'s notorious sensitivity to its starting point came from: an ill-conditioned `Q`
  on this problem is a `Q` built from pairs that should have been rejected. With an expanding
  `Backtracking` over eight starting points its iteration count goes from `512..77_890` to `512..845`
  on `Geodesic`, a factor of 92 less spread. It costs `_DFP` a factor of seventeen on Rosenbrock
  (50 iterations to 851, both reaching `f ≈ 3e-24`) because it had been exploiting those invalid
  updates to compensate for its under-scaled direction; `_BFGS` is unaffected at 22 either way.
- **A non-finite iterate stops the solve.** `meets_stopping_criteria` reported `NaN` through an
  `@error` and then carried on, so one starting point spent all 100 000 iterations of a raised cap
  emitting that message once per iteration. The flags are now part of the stopping condition, and none
  of the three convergence flags is set by it, so `isconverged` still distinguishes the two cases.
  `contains_nan` becomes `contains_nonfinite` and tests `isfinite`: `NaN` is the *last* thing a
  diverging solve produces, and the one on the SVD problem passed through `f = 1.2e169` and
  `check(Y) = 1.07e200` — neither of them `NaN` — two iterations before it got there. The
  `OptimizerStatus` fields `x_isnan`, `f_isnan` and `g_isnan` are renamed to `x_nonfinite`,
  `f_nonfinite` and `g_nonfinite` to match.
- **Gradients and directions are paired in the intrinsic coordinates, not the ambient ones.** `dot` on
  an `AbstractLieAlgHorMatrix` is the ambient Frobenius product, which counts each of the lift's
  off-diagonal blocks twice and so comes out *exactly twice* the product of its free parameters — the
  coordinates `Q` is sized by, `outer!` flattens to, and a line search's `α` parameterizes. The new
  `_dot` takes the pairing there instead, at three sites: `trial_slope`, which was returning
  `2φ′(α)`; the `δᵀγ` of the quasi-Newton update, whose value has to be consistent with the flattened
  `T₁`, `T₂` and `γᵀQγ` it divides; and the predicted decrease `Δf̃`, which has to be comparable with
  `Δf`. `_BFGS` on the SVD problem improves from 176 to 113 iterations (`Geodesic`, `Backtracking`)
  and from 197 to 93 (`Cayley`, `Bisection`).

  `trial_slope` remains exact only for `Geodesic`: `Cayley` is not a one-parameter subgroup, so
  `⟨∇f(x(α)), B⟩` is its derivative at `α = 0` and drifts from it with the step (about 6% at
  `α = 0.5`). This is documented on `trial_slope` rather than fixed.
- **`_DFP` keeps its inverse Hessian symmetric.** `Q γγᵀ Q` is symmetric in exact arithmetic, but
  forming it as two separate `mul!`s is not, and the error accumulated: `‖Q - Qᵀ‖/‖Q‖` grew from 8e-16
  after five iterations to 1.6e-11 after twenty thousand, at which point `eigvals(Q)` returned complex
  numbers for a matrix that is by definition symmetric. `BFGSCache` never had this, because it adds
  `T₁ + T₂` with `T₂` built as the exact transpose of `T₁`. Symmetrizing is not what makes `_DFP`
  converge, though — see the analysis in `test/optimizer_convergence/svd_optim.jl`.
- `zeros(SkewSymMatrix, n)` threw a `MethodError` about `zero(::Type{SkewSymMatrix})` — the
  non-parametric method had been dropped — including for its only in-repo caller,
  `zeros(::Type{StiefelLieAlgHorMatrix}, N, n)`. Both are public API.
- `Optimizer(x, problem)` sized its default gradient with `length(x)`, which for a `NamedTuple` is the
  number of *entries* and not the length of its flattening, so the first step failed with a
  `DimensionMismatch`. The choice now lives in `default_gradient`.
- `OptimizerCache` for a method with no matching cache — in practice an `Adam{Float64}` handed
  `Float32` parameters — reported a bare `MethodError`; it now says that `Adam` has to be constructed
  with the element type of the parameters.
- `GrassmannLieAlgHorMatrix` gained explicit `copy`, `zero`, `copyto!`, `fill!` and `similar` methods.
  The generic `AbstractArray` fallbacks route through `setindex!`, which it does not define, and its
  `similar` handed a two-parameter concrete type to `zeros`, which has no such method.
- `NewtonOptimizerCache(x, problem)` passed eight values for seven fields and would have thrown on its
  first call. Nothing calls it — it carries a "we probably don't need this constructor" comment — which
  is how it stayed that way; its field list is now spelled out rather than positional.

### Added

- **`Optimizer` takes a `step_ceiling`**, and `DEFAULT_STEP_CEILING` documents what it is for; see the
  A1b entry under *Fixed*. `linesearch_parameters`, `step_αmax` and `_manifold_αmax` are the internal
  helpers behind it, all in `src/optimizers/linesearch_problem.jl` next to `trial_iterate!`, whose
  dispatch on the solution type they mirror.
- **`scripts/retraction_accuracy.jl` reports how many seeds end on the manifold**, through the new
  `on_the_manifold`. That is the statistic A1b was about and the one its `worst check` column only
  implied — one bad seed and four bad seeds can give the same worst `check`, and it is the count that
  moved from 4 to 8. `solve_once` and `svd_tables` also take a `step_ceiling` keyword, so the
  before/after comparison every table in this release quotes is regenerated by the named harness
  rather than recalled: `svd_tables(step_ceiling = Inf)` is the "before" column throughout.

  Writing the `_BFGS + StrongWolfe(c₂ = 0.1)` row into `svd_optim.jl`'s table while re-measuring
  closes half of open issue C8 — the row was already being computed by every run of the sweep and
  printed to nobody, so adding it cost a line rather than the sweep time the entry assumed.
- **`Geodesic` takes an algorithm for the matrix exponential.** `Geodesic(ScaledSquaring())` is the
  default and is the fix described under *Fixed*; `AugmentedPade()` gets ``\mathfrak{A}`` out of a
  block of `Base.exp`'s Padé approximant, and `ProjectedSkew()` exponentiates the lift in an
  orthonormal basis of its own range, where it is a small skew-symmetric matrix and the exponential
  can be built from an eigendecomposition. All three compute the same map, so the one-parameter
  subgroup property `Geodesic` relies on holds for each.

  They differ in what they trade. `ProjectedSkew` is the only one whose orthogonality is
  *structural* rather than the outcome of a series, so it is the only one whose `check` does not
  degrade with the step: over the eight SVD starting points its worst case is `1.9e-13` against
  `ScaledSquaring`'s `2.8e-12`, and in `Float32` it holds `1.3e-6` where the others reach `2.3e-5`.
  It costs 1.2× to 1.8× on the *typical* case, measured over eight `(N, n)` pairs from `10, 2` to
  `1000, 20`, and needs `qr` and `eigen`. (This read "about an order of magnitude", which no
  measurement supports and which understates how attractive the algorithm is; it was catalogued as
  C6 and the figures above are that entry's.)
  `ScaledSquaring` is the default because it is the fastest, the most accurate against
  `exp(Matrix(B))`, and — using nothing but matrix products and norms — the only one of the three
  that runs on a `KernelAbstractions` GPU backend.

  `TaylorSeries()` is the pre-0.2.0 behaviour. It is kept, and documented as unusable, so that the
  regression stays reproducible from the test suite rather than only from this file.

  The algorithm reaches every entry point, not just `retraction(::Geodesic, ::AbstractLieAlgHorMatrix)`:
  `geodesic(Y, Δ, algorithm)` takes it as an optional third argument, so the tangent-vector form is
  selectable too rather than being pinned to the default.

  Described, with the theory of both retractions and the advantages and disadvantages of each
  algorithm, in the new *Retractions* documentation page. Its accuracy tables are recomputed when the
  documentation is built rather than quoted, so they cannot go stale the way the *typical case* figure
  above did (C6). `scripts/retraction_accuracy.jl` sweeps the same eight lifts from the same seed, so
  the page and the script print the same rows — and both include `Cayley`, whose `check` drifts
  further with the size of the lift than any of the three usable algorithms.

- **`Options(store_trace = true)` does something.** `OptimizerResult` gains a `trace` of one
  `OptimizerTraceEntry` — `(iteration, f, rg)` — per iteration, reachable through `trace(result)` and
  empty unless the option asked for it. The option existed before and was accepted and ignored, by
  this package *and* by SimpleSolvers, where it is still a field of `Options` that nothing reads as of
  0.12 (open issue D2): code
  that set it got neither a trace nor an error.

  The entries come from the `OptimizerStatus` that `solve!` already computes on every iteration, so
  the cost when the option is unset is one `Bool` test per iteration.

  What it is for is a statistic that does not depend on the *phase* of an orbit. `Adam` at a fixed
  learning rate does not converge to the minimizer, it circles it at a distance of order `α`, so the
  error at any single iteration is a sample of an arbitrary phase and moves with the last bits of the
  floating-point arithmetic — across Julia 1.10, 1.12 and 1.13 the final-iterate error on the SVD
  problem spans a factor of 3.0. Averaging over the last five hundred iterations measures the orbit's
  *radius* instead, which is a property of `α` and the problem: the same three versions span 1.06.
  That is what `test/optimizer_convergence/svd_optim.jl` now asserts on, at a tolerance with 1.8× of
  margin above the worst correct value and more than 1000× below the value the known `Adam` bugs
  produce. The tolerance it replaced had a factor of 1.9 to work in altogether.
- **`AdamWithEuclideanDecay`**, `Adam` with the *decoupled* weight decay of Loshchilov and Hutter
  (2019) — the method usually called AdamW. The decay `λx` is applied to the *direction* after the
  moments have been formed, so it never enters `m₁` or `m₂` and is scaled by the line search's `α`,
  exactly as the paper's schedule scales it. It shares `Adam`'s cache and state:
  `OptimizerState(AdamWithEuclideanDecay(), ps)` returns an `AdamState`.

  The name says *Euclidean* because `λx` is the gradient of `λ‖x‖²/2`, which is *constant* on both
  manifolds of this package (`‖Y‖²_F = tr(YᵀY) = n`, both being compact), so its Riemannian gradient
  `rgrad(Y, λY)` vanishes identically. The method therefore decays the ordinary arrays of a
  `NamedTuple` and leaves the manifolds in it alone — the case it exists for, a network with Stiefel
  weights next to unconstrained ones ([#14]) — and on a *bare* manifold it *is* `Adam`, for every `λ`.
  That last case warns at construction rather than being silently ignored. Whether a *Riemannian*
  weight decay should exist alongside it is [#28]; the name `AdamW` is held in reserve for the answer
  and, for now, raises an explanatory error rather than aliasing `Adam`. Derived in the new
  *Weight Decay on Manifolds* documentation page.

  This is **not** the replacement for the `AdamWithDecay` of v0.1.0 (see *Removed*) — that decayed the
  learning rate, and its replacement is `DecayingStatic`. The two are unrelated and compose: passing
  `linesearch = DecayingStatic(…)` decays both the step and, with it, the decay.
- **`OptimizerSolution`**, the union of `AbstractVector`, `Manifold` and `ArrayNamedTuple`, so that a
  single method signature covers all three — together with `named_tuple_wrapper.jl`, which supplies
  the elementwise arithmetic (`_copy`, `_zero`, `_add!`, `_mul`, `norm`) that the Euclidean code
  performs on plain vectors.
- **Heterogeneous and non-`Float64` parameter `NamedTuple`s.** `ArrayTuple` and `GlobalSectionTuple`
  were written as `Tuple{Vararg{AT}} where {AT<:…}`, which Julia's diagonal rule makes homogeneous — a
  `NamedTuple` holding a `StiefelManifold` and an ordinary `Matrix` at the same time was therefore not
  an `ArrayNamedTuple`. They are covariant now.
- `GradientFunction(F, ∇F!, nt::NamedTuple)`, so that a hand-written gradient can be used for
  parameters stored in a `NamedTuple`.
- `GlobalSection` now travels with the optimizer state rather than living inside the cache, with the
  accessors and in-place methods that `solver_step!` needs.
- `default_gradient` and `default_linesearch`, which name the two choices `Optimizer` makes when the
  caller does not supply a gradient or a line search.
- **`DecayingStatic`**, a `LinesearchMethod` that takes no search but whose step decays geometrically
  from `η₁` to `η₂` over `n` iterations, reading the iteration number out of the line search
  parameters. This is the replacement for the `AdamWithDecay` of v0.1.0 (see *Removed*), and being a
  line search it composes with `GradientMethod` and `MomentumMethod` too. It is the weaker of the two
  ways to make `Adam` converge: a geometric schedule is summable and so stops short (`‖∇f‖ ≈ 1e-3`
  once `‖Δx‖ ≈ 1e-13`), where letting a searching line search pick the step gets `Adam` to `≈1e-7`.
- **`AdamOptimizerWithDecay(n_epochs, T; η₁, η₂, kwargs...)`**, a convenience pairing of `Adam` with a
  `DecayingStatic` line search, returned as a `NamedTuple` to splat into `Optimizer`:
  `Optimizer(x, F; AdamOptimizerWithDecay(1000)...)`. It defines no type and no schedule of its own —
  `kwargs...` goes to `Adam`, so `β₁`, `β₂` and `δ` keep `Adam`'s defaults rather than a copy of them.
  It exists so that GeometricMachineLearning's method of the same name — which bundles Adam's `ρ₁`,
  `ρ₂`, `δ` with `η₁`, `η₂`, `n_epochs` and computes the identical
  `γ = exp(log(η₂/η₁)/n_epochs)` — has one name to migrate to now that the direction and the step
  size live in different halves of the optimizer. The name carries over but the call does not always:
  GML takes `T` from `η₁`, whose default is a `Float32` literal, so a `Float32` network needs
  `AdamOptimizerWithDecay(n_epochs, Float32)`; and GML's positional step sizes and its `ρ₁`/`ρ₂`
  spelling are keywords `η₁`, `η₂`, `β₁`, `β₂` here. Note that this decays the *learning rate*, not
  the weights; `AdamWithEuclideanDecay` is the unrelated one, and the *Two unrelated decays* section
  of the weight-decay page sets them side by side.
- **A line search can take its trial step through the retraction.** `linesearch_problem` built its
  merit with `SimpleSolvers.compute_new_iterate!`, i.e. `xₖ + α·pₖ`, which on a manifold is undefined —
  and would be wrong even if it were not, since a step has to go through the retraction and the
  direction is a horizontal lift of a different shape than the point. `Static`, the one method that
  never evaluates the merit, was therefore the only line search that worked on manifold parameters.
  `trial_iterate!` now builds the trial point the way `solver_step!` does, and `trial_slope` pairs the
  gradient with the direction through `global_rep`; both dispatch on the solution type, so the
  `AbstractVector` path keeps its allocation-free `compute_new_iterate!`.

### Known issues

Tracked issues open against this release. For the defects and gaps found *while* building it —
verified, measured, and not fixed here — see [Open Issues](#open-issues) at the end of this file.

- Type piracy in `l2norm`, `ParameterHandling.flatten`, `Gradient` and `outer!`, catalogued in the
  source. `ArrayNamedTuple` and `GlobalSectionNamedTuple` are type *aliases* for `NamedTuple`, so
  dispatching on them is dispatching on Base; a wrapper `struct` would make most of it legal. ([#16])
- Bare `Manifold` parameters are only partially supported ([#27]). In particular a
  `GrassmannManifold` cannot be optimized over *at all*, as a bare point or inside a `NamedTuple`.
  **Closed in [0.2.2](#022)**; the catalogue entry it pointed at (A11) is described
  there, under the change that fixed it. What is left of [#27] is `mode = :finitediff`, which has no
  `GradientFiniteDifferences` method for a bare `Manifold` of either kind, and `default_gradient`,
  which has no `Manifold` method and silently takes its `AbstractArray` one (A20).
- `mode = :finitediff` throws a `MethodError` on `NamedTuple` parameters ([#24]) — and, as the
  entry above records, on a bare `Manifold` too.
- No documentation page describes the unified optimizer interface yet ([#25]).

## [0.1.0]

Initial release. Ports the manifold optimizer machinery from GeometricMachineLearning and the
Euclidean optimizer machinery from SimpleSolvers into one package.

[#14]: https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/14
[#16]: https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/16
[#17]: https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/17
[#18]: https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/18
[#24]: https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/24
[#25]: https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/25
[#27]: https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/27
[#28]: https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/28
[#33]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/33
[#36]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/36
[#38]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/38
[#39]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/39
[#40]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/40
[#44]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/44
[#45]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/45
[#46]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/46
[#47]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/47
[#48]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/48
[#49]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/49
[#50]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/50
[#51]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/51
[#52]: https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/52
[#54]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/54
[#56]: https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/56
[#59]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/59
[#60]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/60
[#67]: https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/67
[#77]: https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/77
[#111]: https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/111
[0.1.0]: https://github.com/JuliaGNI/GeometricOptimizers.jl/releases/tag/v0.1.0
[0.2.0]: https://github.com/JuliaGNI/GeometricOptimizers.jl/releases/tag/v0.2.0
[0.2.1]: https://github.com/JuliaGNI/GeometricOptimizers.jl/releases/tag/v0.2.1
[0.2.2]: https://github.com/JuliaGNI/GeometricOptimizers.jl/releases/tag/v0.2.2
[0.3.0]: https://github.com/JuliaGNI/GeometricOptimizers.jl/releases/tag/v0.3.0
[0.3.1]: https://github.com/JuliaGNI/GeometricOptimizers.jl/releases/tag/v0.3.1
[0.4.0]: https://github.com/JuliaGNI/GeometricOptimizers.jl/releases/tag/v0.4.0
[0.4.1]: https://github.com/JuliaGNI/GeometricOptimizers.jl/releases/tag/v0.4.1
[0.4.2]: https://github.com/JuliaGNI/GeometricOptimizers.jl/releases/tag/v0.4.2
[0.4.3]: https://github.com/JuliaGNI/GeometricOptimizers.jl/releases/tag/v0.4.3
[0.5.0]: https://github.com/JuliaGNI/GeometricOptimizers.jl/releases/tag/v0.5.0
[0.6.0]: https://github.com/JuliaGNI/GeometricOptimizers.jl/releases/tag/v0.6.0
[0.6.1]: https://github.com/JuliaGNI/GeometricOptimizers.jl/compare/v0.6.0...v0.7.0
[0.7.0]: https://github.com/JuliaGNI/GeometricOptimizers.jl/releases/tag/v0.7.0
[0.8.0]: https://github.com/JuliaGNI/GeometricOptimizers.jl/releases/tag/v0.8.0
[0.9.0]: https://github.com/JuliaGNI/GeometricOptimizers.jl/releases/tag/v0.9.0
[0.10.2]: https://github.com/JuliaGNI/GeometricOptimizers.jl/releases/tag/v0.10.2
[Unreleased]: https://github.com/JuliaGNI/GeometricOptimizers.jl/compare/v0.10.2...main
