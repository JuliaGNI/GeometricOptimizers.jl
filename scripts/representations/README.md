# Two representations of a tangent vector: a prototype

`MomentumMethod` and `LBFGS`, each with one body of a step, on `StiefelManifold` in two
representations of a tangent vector:

- `Lift()`: an element of the horizontal part of the Lie algebra, at a global section that is an
  `N × N` matrix. The transport leaves the coordinates of the vector.
- `Ambient(; metric, transport)`: an `N × n` matrix. The transport is `RotationTransport()`, which
  applies the orthogonal matrix of the Cayley step, or one of the package's two transports.

The code is no part of the package, exports nothing and changes nothing in `src/`. It shows whether
one body can serve both representations, and what a step costs against the present methods.

| file | content |
|:--|:--|
| `Representations.jl` | the module |
| `geometry.jl` | the interface and its two implementations; the table at the top lists the operations |
| `methods.jl` | the two methods, which name no representation |
| `references.jl` | the test problem, the steps of the present methods, the comparisons |
| `checks.jl` | the checks |
| `iterates.jl` | the difference of the iterates per transport and step size |
| `measure.jl` | time and allocated bytes of a step |

## Run

The checks and the iterates run in the test environment:

```bash
julia --startup-file=no --project=test -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=test scripts/representations/checks.jl
julia --startup-file=no --project=test scripts/representations/iterates.jl
```

A set of checks runs on its own with its name, such as `checks.jl slope`.

The measurement starts one process per cell and round and writes one row for each:

```bash
julia --startup-file=no --project=test scripts/representations/measure.jl run results.csv cpu 1:5
julia --startup-file=no --project=test scripts/representations/measure.jl run results.csv metal 1:5
```

## Conditions of the comparison

- A step gets the Euclidean gradient and the step size, and evaluates nothing.
- The present `LBFGS` has no such step. Its reference is made from the package's functions with one
  retraction per step, where a step of `solve!` makes three.
- `LBFGS` in the ambient representation has no counterpart in the package. Its rows stand beside
  those of `LBFGS` in the lift for information.
- The processes on the CPU use one BLAS thread.
