- **All four manifold wrappers are now immutable structs.** `StiefelManifold`,
  `GrassmannManifold`, `SymplecticStiefelManifold`, and `BiorthogonalManifold` are declared as
  immutable `struct`s wrapping `A::AT` rather than `mutable struct`s. Code that rebinds the `.A`
  field (`Y.A = ...`) now raises an `ErrorException` and must construct a new wrapper instead;
  existing constructors (including explicit `{T, AT}` forms and `BiorthogonalManifold`'s real
  element-type guard), `copy`, `deepcopy`, and in-place mutation of `Y.A` through `copyto!` keep
  working on host and device arrays.
- **RNG-free `global_section(Y)`, `GlobalSection(Y)`, `geodesic(Y, Δ)`, and `cayley(Y, Δ)` on
  device arrays now draw from host `Random.default_rng()` instead of the device default RNG.**
  Each RNG-free form forwards to `Random.default_rng()` and calls `Random.randn!(rng, A)` on
  `StiefelManifold`, `GrassmannManifold`, and `BiorthogonalManifold`, rather than 1-argument
  `randn!(A)` which on GPU backends dispatches to the backend's own generator (such as
  `Metal.default_rng()`). Seeding only the device default RNG no longer controls or makes
  reproducible 1-argument `global_section(Y)` or the callers that build a `GlobalSection` from it
  on device arrays; callers wanting the device RNG or a specific generator must pass it explicitly
  via the new leading `rng::AbstractRNG` overloads, or seed `Random.default_rng()` (which aligns
  device and host runs). `SymplecticStiefelManifold` is unaffected because its completion is
  deterministic and host-only (relates to #223).
