# The standard test set

`test/verification/standard.jl` runs eleven problems with known minimum values under nine columns, a
method with its line search, in `Float32` and `Float64`. `Newton` runs on the seven problems on a
`Vector` only, so there are 190 cells. The test compares each cell with the reference table
`test/verification/standard_reference.csv`. The problems are in
`test/helpers/standard_problems.jl`, and the columns, the runner and the comparison in
`test/helpers/standard_cells.jl`.

The table records what the code does, right or wrong. It ranks no method.

## Regenerate the table

From the root of the repository:

```bash
julia --project=test -e 'using Pkg; Pkg.instantiate()'
julia --project=test scripts/standard/update_reference.jl
```

The script runs each cell once, and eight more times from a perturbed start. It writes the table and
prints a summary, the cells that converge away from the minimum, and each cell that differs from the
old table. After a change of the fields of the table, delete the old table first: the script reads it,
and refuses another header. The script then has no `platform` flag to keep and no cell to compare
with: set each flag and its comment again by hand, and compare the cells through `git diff`.

**A pull request that changes a cell regenerates the table in the same branch and lists each changed
cell with its cause.** The list is the last part of the script's output.

## The fields

| field | meaning |
|:--|:--|
| `problem`, `column`, `eltype` | the key of the cell |
| `code` | the first that holds of `ERROR` (an exception, named in `comment`), `G`, `F`, `X` (the test on the gradient, on the change of the objective, on the change of the iterate), `MAXITERS` (the iteration cap) and `STOPPED` (a stop at a non-finite value) |
| `solved` | the objective is within `√eps(T) · max(1, abs(f(x₀)))` of the minimum value, whatever `code` is |
| `iterations` | the iterations of the solve |
| `f_evals`, `f_repeated`, `f_dual`, `g_evals` | the calls of the objective, those of them at a point that the solve had evaluated before, the calls of the objective with dual numbers (the Hessian of `Newton`), and the calls of the gradient |
| `ferror`, `gnorm`, `heldout` | the error of the objective divided by its scale, the norm of the Riemannian gradient, and the error of `network` on held-out points; the comparison does not read them |
| `unstable`, `unstable_counts`, `perturbed_solved`, `platform` | the flags below |
| `comment` | the name of an exception, the second local minimum of `rosenbrock10` where a solve ends there, or the text set by hand for `platform` |

A cell with a code `G`, `F` or `X` and `solved = false` reports convergence away from the minimum.

## The flags

- **`unstable`**: rounding decides the outcome. The script sets it where one of the eight perturbed
  runs changes `code` or `solved`, or changes `iterations` by more than one. A perturbed run starts
  from a point with each entry moved by one unit in the last place, and an entry 0 by `eps(T)`.
- **`unstable_counts`**: rounding decides the evaluation counts. The script sets it where one of the
  same eight runs changes `f_evals`, `f_repeated`, `f_dual` or `g_evals` by more than the mean
  evaluations of one iteration: the count of the unperturbed run divided by `iterations + 1`, rounded
  up. It does not depend on `unstable`.
- **`perturbed_solved`**: all eight perturbed runs are `solved`. The script sets it.
- **`platform`**: the cell differs on another machine in a value that neither other flag exempts. Set
  it by hand, and write the values of the other machine into `comment`. The script keeps the flag and
  the comment.

A cell without `unstable` or `platform` must agree in `code` and `solved`, in `iterations` to within
one, and, unless it has `unstable_counts`, in each count to within the mean evaluations of one
iteration. A cell with `unstable` or `platform` fails only where the solve throws, or where the table
has `solved` and `perturbed_solved` and the run is not `solved`.
