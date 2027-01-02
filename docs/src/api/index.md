# API Reference

Every docstring in the package: the module docstring below, those of a solve of an
`OptimizationProblem` on the page [Optimization Problems](@ref), those of `RiemannianTrustRegion` on
the page [The Trust Region](@ref), those of `ParameterLeastSquaresProblem` and `HeldOutStopping` on
the page [Least-Squares Parameter Fits](@ref), those of `ProximalGradient` and its terms on the page
[The Proximal Gradient Method](@ref), those of the training loop of an `OptimizationProblem` on the
page [The Training Step](@ref), those of `check_gradient`, `check_retraction` and `check_hvp` on the
page [Checking Derivatives and Retractions](@ref), and the rest on seven pages grouped by topic, of
which [Optimization Core API](@ref) holds the parts that every solve shares. The
chapters explain what these are *for* and link into these pages; a docstring may only be rendered once,
which is why they link rather than repeat.

```@autodocs
Modules = [GeometricOptimizers]
Pages = ["/src/GeometricOptimizers.jl"]
```

```@index
```
