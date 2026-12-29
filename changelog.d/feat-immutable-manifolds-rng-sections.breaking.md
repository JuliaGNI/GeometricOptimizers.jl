- **All four manifold wrappers are now immutable structs.** `StiefelManifold`,
  `GrassmannManifold`, `SymplecticStiefelManifold`, and `BiorthogonalManifold` are declared as
  immutable `struct`s wrapping `A::AT` rather than `mutable struct`s. Code that rebinds the `.A`
  field (`Y.A = ...`) now raises an `ErrorException` and must construct a new wrapper instead;
  existing constructors (including explicit `{T, AT}` forms and `BiorthogonalManifold`'s real
  element-type guard), `copy`, `deepcopy`, and in-place mutation of `Y.A` through `copyto!` keep
  working on host and device arrays.
- **`global_section`, `GlobalSection`, `geodesic`, and `cayley` accept a leading
  `rng::AbstractRNG`.** Passing a generator threads it through the random orthogonal complement
  draw (`Random.randn!(rng, A)`) on `StiefelManifold`, `GrassmannManifold`, and
  `BiorthogonalManifold`, through `GlobalSection(rng, x)` on arrays, `NamedTuple`s, and
  `NetworkParameters`, and through `geodesic(rng, Y, Δ[, algorithm])` and `cayley(rng, Y, Δ)` on
  every manifold (including `BiorthogonalManifold`), keeping `Random.default_rng()` unchanged and
  making repeated calls reproducible on CPU, `JLArray`, and Metal. `global_section(rng, U)` on
  `SymplecticStiefelManifold` accepts and ignores `rng` to keep a uniform signature for its
  deterministic host-only completion, `global_section(rng, Y::AbstractVecOrMat)` forwards to
  `global_section(Y)` so plain arrays return `nothing` while custom 1-argument `global_section(Y)`
  extensions keep working (custom types that draw random numbers should extend
  `global_section(rng::AbstractRNG, Y)`), and every RNG-free form forwards to `Random.default_rng()`
  (relates to #223).
