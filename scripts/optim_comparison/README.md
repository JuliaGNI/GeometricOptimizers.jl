# Comparison with Optim

`compare.jl` solves the eleven problems of `test/helpers/standard_problems.jl` with the solve core of
GeometricOptimizers and with [Optim](https://github.com/JuliaNLSolvers/Optim.jl), from the same starts,
in `Float32` and `Float64`. It writes one row per cell, and keeps the cells that fail. The record states
what each method does under the conditions below. It ranks neither package and no method.

## Run it

From the root of the repository:

```bash
julia --startup-file=no --project=scripts/optim_comparison -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=scripts/optim_comparison \
    scripts/optim_comparison/compare.jl comparison.csv
```

The argument is the path of the output, which is not committed. The script also prints the rows with
`reached = false`, grouped by package and code, and exits with 1 where its counts differ from the
`f_calls` and `g_calls` that GeometricOptimizers reports.

`record.jl` holds the measure, the cells and the methods of GeometricOptimizers. It does not load Optim,
and `test/integration/optim_comparison.jl` tests it.

## Conditions

- **Methods.** `GradientMethod`, `MomentumMethod`, `BFGS` and `LBFGS` of GeometricOptimizers;
  `GradientDescent`, `ConjugateGradient`, `BFGS` and `LBFGS` of Optim. Each runs with the default
  options of its package, and the column `linesearch` names its line search.
- **Manifolds.** Optim has no Grassmann manifold, so `rayleigh_grassmann` runs there on
  `Optim.Stiefel()`, as the column `manifold` says. The problem `tree` runs there on the product of
  `Optim.Stiefel()` and `Optim.Flat()`.
- **Measure.** The 2-norm of the Euclidean gradient projected on the tangent space,
  `G − Y(YᵀG + GᵀY)/2` on a manifold block `Y`. The script computes it for both packages from the
  point that they return, and the counts do not include this evaluation.
- **Target.** `τ` times the measure at the start, with `τ` = 1e-1, 1e-2, 1e-3 in `Float32` and 1e-2,
  1e-4, 1e-6, 1e-8 in `Float64`. A solve has at most 1000 iterations.
- **Stop test of GeometricOptimizers.** `g_abstol` is the target and `g_reltol = 0`. The package
  measures the gradient in the canonical norm. Up to rounding, that norm is not below the measure on
  the problems with a Stiefel block, and equals it on the others.
- **Stop test of Optim.** Every tolerance is 0, and a callback stops the solve where the 2-norm of
  `state.g_x` is at most the target. Optim's own test reads the largest entry of the gradient. Optim can
  still stop where the objective or the iterate does not change, and the row keeps its code.

## Columns

| column | meaning |
|:--|:--|
| `problem`, `package`, `method`, `eltype`, `tau` | the cell |
| `linesearch`, `manifold` | the line search, and the manifold on which the method runs |
| `code` | the code of the package, or `ERROR` for a solve that throws |
| `reached` | whether `measure` is at most the target, whatever `code` is |
| `iterations` | the iterations that the package reports |
| `f_calls`, `g_calls` | the calls of the objective and of its gradient, which the script counts |
| `product_calls`, `preconditioner_calls` | 0, because no method here uses a Hessian-vector product or a preconditioner |
| `time` | the smallest time of five solves in seconds, with uncounted functions, after a discarded one |
| `measure`, `drift` | the measure, and `‖YᵀY − I‖` in the Frobenius norm, at the returned point |
| `comment` | the name of the exception of an `ERROR`, or a note on counts that differ |

The lines that start with `#` give the versions, the commit, the machine, the threads, the tolerances
and the stop tests. The times depend on the machine and its load. The objectives work on flat vectors,
so the time of GeometricOptimizers on `tree` includes the copies between the tree and its flat vector.
On every problem, the script copies a gradient once more for GeometricOptimizers than for Optim.
