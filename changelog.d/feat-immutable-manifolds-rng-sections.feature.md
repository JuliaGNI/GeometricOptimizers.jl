- **`global_section`, `GlobalSection`, `geodesic`, and `cayley` accept a leading
  `rng::AbstractRNG`.** Passing a generator threads it through the random orthogonal complement
  draw (`Random.randn!(rng, A)`) on `StiefelManifold`, `GrassmannManifold`, and
  `BiorthogonalManifold`, through `GlobalSection(rng, x)` on arrays, `NamedTuple`s, and
  `NetworkParameters`, and through `geodesic(rng, Y, Δ[, algorithm])` and `cayley(rng, Y, Δ)` on
  every manifold (including `BiorthogonalManifold`). This leaves `Random.default_rng()` unchanged
  and makes repeated calls reproducible on CPU, `JLArray`, and Metal.
  `global_section(rng, U)` on `SymplecticStiefelManifold` accepts and ignores `rng` to keep a
  uniform signature for its deterministic host-only completion, and
  `global_section(rng, Y::AbstractVecOrMat)` forwards to `global_section(Y)` so plain arrays
  return `nothing` while custom 1-argument `global_section(Y)` extensions keep working (custom
  types that draw random numbers should extend `global_section(rng::AbstractRNG, Y)` and forward
  `global_section(Y)` to `global_section(Random.default_rng(), Y)`) (relates to #223).
