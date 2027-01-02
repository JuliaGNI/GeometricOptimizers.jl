# The standard test set

`test/verification/standard.jl` runs eleven problems with known minimum values under twenty-one columns,
a method with its line search or least-squares solver, in `Float32` and `Float64`. The three columns
of `Newton` (`Newton default`, `Newton core`, and `Newton core spectral`) run on the seven problems on a
`Vector` only. The eleven `core` columns solve an `OptimizationProblem`: `GradientMethod core`,
`GradientMethod core Backtracking`, `MomentumMethod core Static`, `Adam core Static`, `BFGS core`,
`DFP core`, `LBFGS core`, `RiemannianTrustRegion core`, and `BarzilaiBorwein core` across all eleven
problems (in the default representation of the method on manifolds and parameter trees), and the two of
`Newton`. `RiemannianTrustRegion core` has no line search and no `hvp`, so its gradient count holds one
gradient per Hessian-vector product. `LevenbergMarquardt` runs on problems with a residual (`network`)
through `ParameterLeastSquaresProblem`, so there are 418 cells. The test compares
each cell with the reference table `test/verification/standard_reference.csv`. The problems are in
`test/helpers/standard_problems.jl`, and the columns, the runner and the comparison in
`test/helpers/standard_cells.jl`.

The table records what the code does, right or wrong. It ranks no method.

## Regenerate the table

From the root of the repository:

```bash
julia --project=test -e 'using Pkg; Pkg.instantiate()'
julia --project=test scripts/standard/update_reference.jl
```

The script runs each cell once, and 72 more times with a perturbation. It writes the table and prints
a summary, the cells that converge away from the minimum, and two lists of cells:

- **"Cells that differ from the old table"**: the cells that the test reports. It allows small
  differences and leaves out what a flag exempts, as the section on the flags says.
- **"Cells with any difference, whatever their flags"**, the exact list: every cell whose `code`,
  `solved`, `iterations` or one of the four counts differs at all from the old table.

After a change of the fields of the table, delete the old table first: the script reads it, and
refuses another header. The script then has no `platform` flag to keep and no cell to compare with:
set each flag and its comment again by hand, and compare the cells through `git diff`.

**A pull request that changes a cell regenerates the table in the same branch and lists each changed
cell with its cause.** The changed cells are those of the exact list. That list is a verdict on a
change of the code only where the script gives 0 there on the unchanged code. Where it does not, as on
another machine or another version of Julia, regenerate the table on the base commit on the same
machine first, and compare with that table.

## The fields

| field | meaning |
|:--|:--|
| `problem`, `column`, `eltype` | the key of the cell |
| `code` | the first that holds of `ERROR` (an exception, named in `comment`), `G`, `F`, `X` (the test on the gradient, on the change of the objective, on the change of the iterate), `MAXITERS` (the iteration cap) and `STOPPED` (a stop at a non-finite value); in the `core` columns and `LevenbergMarquardt`, `G` for `SUCCESS` and the name of the return code otherwise |
| `solved` | the objective is within `√eps(T) · max(1, abs(f(x₀)))` of the minimum value, whatever `code` is |
| `iterations` | the iterations of the solve |
| `f_evals`, `f_repeated`, `f_dual`, `g_evals` | the calls of the objective (or residual for `LevenbergMarquardt`), those of them at a point that the solve had evaluated before, the calls with dual numbers (the Hessian of `Newton` and the Jacobian of `LevenbergMarquardt`), and the calls of the gradient |
| `ferror`, `gnorm`, `heldout` | the error of the objective divided by its scale, the norm of the Riemannian gradient, and the error of `network` on held-out points; the comparison does not read them |
| `unstable`, `unstable_counts`, `perturbed_solved`, `platform` | the flags below |
| `comment` | the name of an exception, the second local minimum of `rosenbrock10` where a solve ends there, or the text set by hand for `platform` |

A cell with a code `G`, `F` or `X` and `solved = false` reports convergence away from the minimum.

## The flags

The script makes 72 perturbed runs of each cell. Eight begin from a point with each entry moved by one
unit in the last place, and an entry 0 by `eps(T)`. The other 64 begin from the start itself, and move
each value of the objective, each entry of the gradient and (for problems with a residual) each entry
of the residual by one unit in the last place down, not at all, or up, with equal probability. The
move depends on the seed of the run and on the point only, so a repeated evaluation returns the same
value. Evaluations with dual numbers stay exact.

- **`unstable`**: rounding decides the outcome. The script sets it where one of the 72 perturbed runs
  changes `code` or `solved`, or changes `iterations` by more than one.
- **`unstable_counts`**: rounding decides the evaluation counts. The script sets it where one of the
  same 72 runs changes `f_evals`, `f_repeated`, `f_dual` or `g_evals` by more than the mean
  evaluations of one iteration: the count of the unperturbed run divided by `iterations + 1`, rounded
  up. It does not depend on `unstable`.
- **`perturbed_solved`**: all 72 perturbed runs are `solved`. The script sets it.
- **`platform`**: the cell differs on another machine in a value that neither other flag exempts. Set
  it by hand, and write the values of the other machine into `comment`. The script keeps the flag and
  the comment.

Where the test reports a cell in a new environment, such as another processor or another version of
Julia, first rule out a change of the code: run the test on the base commit in that environment. Set
`platform` only where the base commit gives the same report.

A cell without `unstable` or `platform` must agree in `code` and `solved`, in `iterations` to within
one, and, unless it has `unstable_counts`, in each count to within the mean evaluations of one
iteration. A cell with `unstable` or `platform` fails only where the solve throws, or where the table
has `solved` and `perturbed_solved` and the run is not `solved`.
