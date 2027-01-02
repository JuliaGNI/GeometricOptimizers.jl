# Checkers of what a caller supplies to the solve core: a gradient, a retraction and a
# Hessian-vector product. Each compares the supplied quantity with a difference quotient over a range
# of steps and reads the order of the error. `docs/src/checkers.md` derives the orders and the floor.

"""
    OrderCheck{T}

The reading of one order test, in the element type `T` of the iterate:

- `steps`: the steps `1, 1/2, 1/4, …, eps(T)`;
- `errors`: the error at each step, and `NaN` where a value there is not finite;
- `window`: the indices of the three smallest consecutive steps whose errors lie above the rounding
  error, or an empty range;
- `order`: the order of the error over the window, or `NaN` without a window;
- `expected`: the order of a right input;
- `passed`: the verdict.

Without a window, the check passes where every finite error is 0, or where no error lies above the
rounding error and the rounding error is small beside the change that the largest step makes. It fails
where no error is finite. The display in the REPL marks the steps of the window with a `*`.
"""
struct OrderCheck{T <: AbstractFloat}
    steps::Vector{T}
    errors::Vector{T}
    window::UnitRange{Int}
    order::T
    expected::T
    passed::Bool
end

"""
    RetractionCheck{T}

The result of [`GeometricOptimizers.check_retraction`](@ref): the
[`GeometricOptimizers.OrderCheck`](@ref)s `retraction` and `slope`, and `passed`, which is `true`
where both pass.
"""
struct RetractionCheck{T <: AbstractFloat}
    retraction::OrderCheck{T}
    slope::OrderCheck{T}
    passed::Bool
    function RetractionCheck(retraction::OrderCheck{T}, slope::OrderCheck{T}) where {T}
        new{T}(retraction, slope, retraction.passed && slope.passed)
    end
end

"""
    HVPCheck{T}

The result of [`GeometricOptimizers.check_hvp`](@ref): the
[`GeometricOptimizers.OrderCheck`](@ref) `product`, the relative asymmetry `symmetry`, and `passed`,
which is `true` where `product` passes and `symmetry` is at most `√eps(T)`.
"""
struct HVPCheck{T <: AbstractFloat}
    product::OrderCheck{T}
    symmetry::T
    passed::Bool
    function HVPCheck(product::OrderCheck{T}, symmetry::T) where {T}
        new{T}(product, symmetry, product.passed && symmetry ≤ sqrt(eps(T)))
    end
end

_verdict(check) = check.passed ? "passed" : "failed"

function Base.show(io::IO, ::MIME"text/plain", check::OrderCheck{T}) where {T}
    println(io, "OrderCheck{", T, "}: ", _verdict(check))
    @printf(io, "  order %.3f, expected %.3f\n", check.order, check.expected)
    @printf(io, "  %10s  %10s", "step", "error")
    for (k, (h, e)) in enumerate(zip(check.steps, check.errors))
        @printf(io, "\n %s%10.3e  %10.3e", k in check.window ? "*" : " ", h, e)
    end
end

function Base.show(io::IO, mime::MIME"text/plain", check::RetractionCheck{T}) where {T}
    print(io, "RetractionCheck{", T, "}: ", _verdict(check), "\nretraction: ")
    show(io, mime, check.retraction)
    print(io, "\nslope: ")
    show(io, mime, check.slope)
end

function Base.show(io::IO, mime::MIME"text/plain", check::HVPCheck{T}) where {T}
    println(io, "HVPCheck{", T, "}: ", _verdict(check))
    @printf(io, "symmetry %.3e, at most %.3e\nproduct: ", check.symmetry, sqrt(eps(T)))
    show(io, mime, check.product)
end

## The order test

_check_steps(::Type{T}) where {T} = [ldexp(one(T), -k) for k in 0:(-exponent(eps(T)))]

# The number of steps in `Float32`. An element type with fewer steps never passes.
const MIN_CHECK_STEPS = 24

# The order test. `measure(h)` returns the error at the step `h`, the size of the terms in it, whose
# rounding error is `rtol * size`, and the change that the step makes in the quantity under test.
function _order_check(measure::F, rtol::T, expected::Integer) where {F, T <: AbstractFloat}
    steps = _check_steps(T)
    n = length(steps)
    errors, floors, changes = (fill(T(NaN), n) for _ in 1:3)
    for (k, h) in enumerate(steps)
        e, size, change = measure(h)
        if isfinite(e) && isfinite(size)
            errors[k], floors[k], changes[k] = e, 16 * rtol * size, change
        end
    end
    # a comparison with `NaN` is false, so a step without a finite error does not count
    counts = steps .* errors .> floors
    first_step = findlast(k -> counts[k] && counts[k + 1] && counts[k + 2], 1:(n - 2))
    if first_step === nothing
        window, order = 1:0, T(NaN)
        j = findfirst(isfinite, errors)
        passed = j !== nothing && !any(counts) &&
                 (all(e -> iszero(e) || isnan(e), errors) ||
                  floors[j] ≤ T(0.01) * changes[j])
    else
        window = first_step:(first_step + 2)
        order = log2(errors[first(window)] / errors[last(window)]) / 2
        passed = order ≥ T(expected) / 2
    end
    OrderCheck{T}(steps, errors, window, order, T(expected), passed && n ≥ MIN_CHECK_STEPS)
end

function _check_rtol(::Type{T}, rtol::Real) where {T}
    r = T(rtol)
    !(rtol isa Bool) && isfinite(r) && r > zero(T) || throw(ArgumentError(
        "`rtol` is a finite positive number in $T, not $rtol"))
    r
end
_check_rtol(::Type{T}, ::Nothing) where {T} = eps(T)

## Leaf-by-leaf operations on ambient arrays: `f(geo, args...)` at each leaf of `geo`, with the
## results in nested named tuples.

_leafwise(f::F, geo, args...) where {F} = f(geo, args...)
function _leafwise(f::F, geo::TreeGeometry{<:Any, <:NamedTuple{K}}, args...) where {F, K}
    _tree_map((g, a...) -> _leafwise(f, g, a...), Val(K), geo.leaves,
        map(a -> _check_tree_container(Val(K), a), args)...)
end

_reduce_leaves(op, r) = r
_reduce_leaves(op, r::NamedTuple) = mapreduce(v -> _reduce_leaves(op, v), op, values(r))

# A broadcast over 0-dimensional leaves gives a number, which is its own storage.
_storage(x::Union{AbstractArray, Number}) = x
_storage(x::Manifold) = x.A

function _storage_dot(geo, x, y)
    _reduce_leaves(+, _leafwise((_, a, b) -> dot(_storage(a), _storage(b)), geo, x, y))
end

# The size of `x`: its norm, or 1 where that is 0 or not finite, for an array, and 1 for a manifold.
function _leaf_size(::EuclideanGeometry, x)
    n = norm(x)
    zero(n) < n && isfinite(n) ? n : one(n)
end
_leaf_size(geo::Union{LiftGeometry, AmbientGeometry}, x) = one(_geo_eltype(geo))

# The size of the terms in the product of `G` with a point near `x` that is moved by `h Ξ`. The sum over
# the leaves keeps a leaf of a large scale from multiplying the gradient of another one.
function _product_size(geo, G, x, Ξ, h)
    _reduce_leaves(+,
        _leafwise(geo, G, x, Ξ) do _, g, a, B
            norm(_storage(g)) * max(norm(_storage(a)), h * norm(B))
        end)
end

# The relative size below which a tangent part, a tangency defect or a drift is rounding error.
_geometric_tolerance(::Type{T}) where {T} = cbrt(eps(T))^2

# Raise an `ArgumentError` for a point of a `SectionManifold`, or a tree with one: the projections onto the
# tangent space and the geodesics below are those of the Stiefel and the Grassmann manifold.
function _check_checkable(check, x)
    name = _section_manifold_name(x)
    name === nothing || throw(ArgumentError(
        "`$check` does not run on `$name`; it takes arrays, `StiefelManifold` and " *
        "`GrassmannManifold` points, and `NetworkParameters` trees of them"))
    nothing
end

function _check_on_manifold(geo, pt, x)
    T = _geo_eltype(geo)
    d = drift(geo, pt)
    # a point that is not finite gives a check without a finite error
    finite = _reduce_leaves(&, _leafwise((_, a) -> all(isfinite, _storage(a)), geo, x))
    finite && d > _geometric_tolerance(T) &&
        throw(ArgumentError(
            "the point is off its manifold by a drift of $d"))
    nothing
end

## Directions

# The entries of the host array `Z` that the storage of `A` holds, in a form that `copyto!` takes. A
# structured matrix refuses an entry other than 0 outside its structure, and the parent of a triangular
# or a Hessenberg matrix can have a structure of its own.
_in_storage(A, Z) = Z
_in_storage(::LinearAlgebra.Diagonal, Z) = LinearAlgebra.Diagonal(Z)
_in_storage(A::LinearAlgebra.Bidiagonal, Z) = LinearAlgebra.Bidiagonal(Z, Symbol(A.uplo))
_in_storage(::LinearAlgebra.Tridiagonal, Z) = LinearAlgebra.Tridiagonal(Z)
function _in_storage(::LinearAlgebra.SymTridiagonal, Z)
    LinearAlgebra.SymTridiagonal(LinearAlgebra.Symmetric(Z))
end
function _in_storage(A::LinearAlgebra.UpperTriangular, Z)
    LinearAlgebra.UpperTriangular(_in_storage(parent(A), Z))
end
function _in_storage(A::LinearAlgebra.LowerTriangular, Z)
    LinearAlgebra.LowerTriangular(_in_storage(parent(A), Z))
end
function _in_storage(A::LinearAlgebra.UpperHessenberg, Z)
    LinearAlgebra.UpperHessenberg(_in_storage(parent(A), Z))
end

# Write the entries of the host array `Z` that `A` holds into `A`. A triangular matrix writes `Z` into
# its parent and reads its own half, because `copyto!` between two triangular matrices does not move
# the entries of a host array to a device.
_write!(A, Z) = copyto!(A, _in_storage(A, Z))
function _write!(A::Union{LinearAlgebra.UpperTriangular, LinearAlgebra.LowerTriangular}, Z)
    _write!(parent(A), Z)
    A
end

# Standard normal numbers in the shape of `x`, drawn on the host in `Float64`.
function _draw(x, rng::AbstractRNG)
    A = similar(_storage(x))
    _write!(A, convert(Array{eltype(A)}, randn(rng, size(A))))
end

# The orthogonal projection of `Z` onto the tangent space at `x`.
_project(x::AbstractArray, Z) = Z
function _project(Y::StiefelManifold, Z)
    YᵀZ = Y.A' * Z
    Z - Y.A * ((YᵀZ + YᵀZ') / 2)
end
_project(Y::GrassmannManifold, Z) = Z - Y.A * (Y.A' * Z)

# A random tangent array at `x`, and zeros where the projection leaves rounding error alone. The second
# draw is for a Grassmann point that was made from the first numbers of `rng`, whose first draw lies in
# the span of the point.
function _draw_tangent(x, rng::AbstractRNG)
    for _ in 1:2
        Z = _draw(x, rng)
        Ξ = _project(x, Z)
        norm(Ξ) > _geometric_tolerance(eltype(Z)) * norm(Z) && return Ξ
    end
    zero(_storage(x))
end

# An internal point at `x`, leaf by leaf. Where a point was made from the first numbers of `rng`, a draw of its
# section repeats columns of them, which lie in the span of the point. At a point with a drift the section
# then keeps a part in the span, and the curve along a lift is not tangent to the manifold. Such a section is
# drawn again. A draw takes at least one column of numbers, so at most `n` draws repeat those of the point.
function _draw_point(geo, x, rng::AbstractRNG)
    _leafwise(geo, x) do leaf_geo, a
        pt = point(leaf_geo, a, rng)
        for _ in 0:size(a, 2)
            defect = _section_defect(pt)
            defect > _geometric_tolerance(typeof(defect)) || break
            pt = point(leaf_geo, a, rng)
        end
        pt
    end
end

_section_defect(pt::AbstractArray{T}) where {T} = zero(T)
_section_defect(pt::GlobalSection) = norm(pt.Y.A' * pt.λ)

_tangency_defect(x::AbstractArray, Z) = zero(eltype(Z))
_tangency_defect(Y::StiefelManifold, Z) = (YᵀZ = Y.A' * Z; norm(YᵀZ + YᵀZ'))
_tangency_defect(Y::GrassmannManifold, Z) = norm(Y.A' * Z)

_metric(::LiftGeometry) = CanonicalMetric()
_metric(geo::AmbientGeometry) = geo.metric

# The matrix whose product with a tangent matrix is the metric with `Ξ`: `(I − YYᵀ/2) Ξ` for the
# canonical metric of a Stiefel point, and `Ξ` otherwise.
_lower(::CanonicalMetric, Y::StiefelManifold, Ξ) = Ξ - Y.A * (Y.A' * Ξ) / 2
_lower(::StiefelMetric, Y, Ξ) = Ξ

# The ambient tangent array `Ξ` at the point `pt` with the view `x`, in the representation of `geo`.
# The gradient that belongs to the lowered `Ξ` is `Ξ`.
function _represent(geo::EuclideanGeometry, pt, x, Ξ)
    gradient_rep!!(zero_vector(geo, pt), geo, pt, Ξ)
end
function _represent(geo::Union{LiftGeometry, AmbientGeometry}, pt, x, Ξ)
    gradient_rep!!(zero_vector(geo, pt), geo, pt, _lower(_metric(geo), x, Ξ))
end

# The norm of the tangent array `Ξ` at `pt`, in the metric for a manifold.
_tangent_norm(::EuclideanGeometry, pt, x, Ξ) = norm(Ξ)
function _tangent_norm(geo::Union{LiftGeometry, AmbientGeometry}, pt, x, Ξ)
    riemannian_norm(geo, pt, _represent(geo, pt, x, Ξ))
end

# Scale `B` in place to the norm `c`, without forming `n / c`.
function _scale_leaf!(B, n, c)
    iszero(n) && return B
    B ./= n
    c == one(c) || (B .*= c)
    B
end

function _check_direction_leaf(x, Z)
    Z isa AbstractArray && eltype(Z) <: Real || throw(ArgumentError(
        "a direction is a real array in the shape of the point, not a $(typeof(Z))"))
    size(Z) == size(x) || throw(ArgumentError(
        "a direction has the shape of the point, $(size(x)), not $(size(Z))"))
    all(isfinite, Z) || throw(ArgumentError(
        "a direction holds a value that is not finite"))
    # `abs(typemin(Int))` wraps, so the conversion comes first
    maximum(abs ∘ float, Z; init = float(zero(eltype(Z))))
end

# `Z / m` in the storage of `x`. The division by the leaf's largest entry `m` comes before the
# conversion, so a direction leaf can be too long or too short for the element type of `x` without
# underflowing another leaf.
function _convert_direction(x, Z, m)
    A = similar(_storage(x))
    # `/` and not `./`, which returns a number for a 0-dimensional array
    B = convert(Array{eltype(A)}, iszero(m) ? collect(Z) : collect(Z) / m)
    _in_storage(A, B) == B || throw(ArgumentError(
        "a direction has the structure of the point, $(nameof(typeof(A)))"))
    _write!(A, B)
end

# `c / (m * u)` as a normalised `(significand, exponent)` pair, so computing the common scale across
# leaves never overflows or underflows.
function _scale_ratio(c, m, u)
    P = promote_type(typeof(c), typeof(m), typeof(u))
    isnan(u) && return (P(NaN), 0)
    (iszero(m) || iszero(u)) && return (P(Inf), typemax(Int))
    isinf(u) && return (zero(P), typemin(Int))
    sc, ec = frexp(P(c))
    sm, em = frexp(P(m))
    su, eu = frexp(P(u))
    sq, dq = frexp(sc / (sm * su))
    (sq, ec - em - eu + dq)
end

function _min_scale((s1, e1)::Tuple{Any, Int}, (s2, e2)::Tuple{Any, Int})
    P = promote_type(typeof(s1), typeof(s2))
    a, b = P(s1), P(s2)
    (isnan(a) || isnan(b)) && return (P(NaN), 0)
    (isinf(a) && isinf(b)) && return (P(Inf), typemax(Int))
    isinf(a) && return (b, e2)
    isinf(b) && return (a, e1)
    (e1 < e2 || (e1 == e2 && a ≤ b)) ? (a, e1) : (b, e2)
end

function _leaf_scale(::Type{T}, (sα, eα), m) where {T}
    isnan(sα) && return T(NaN)
    iszero(m) && return zero(T)
    isinf(sα) && return T(Inf)
    P = promote_type(typeof(sα), typeof(m))
    sm, em = frexp(P(m))
    ldexp(T(P(sα) * sm), eα + em)
end

# True when a leaf with a genuine tangent part underflowed to zero after scaling.
function _leaf_erased(geo, Z::AbstractArray{T}, m, u, B) where {T}
    iszero(m) && return false
    has_tangent = geo isa EuclideanGeometry ? true : u > _geometric_tolerance(T) * norm(Z)
    has_tangent && iszero(norm(B))
end

# The direction of a check at the internal point `pt` with the view `x`, as an ambient array or a nested
# `NamedTuple` of them. A random direction is scaled leaf by leaf, and a given one by one factor.
_direction(geo, pt, x, ::Nothing, rng::AbstractRNG) = _random_direction(geo, pt, x, rng)
_direction(geo, pt, x, direction, ::AbstractRNG) = _given_direction(geo, pt, x, direction)

function _random_direction(geo, pt, x, rng::AbstractRNG)
    Ξ = _leafwise((_, a) -> _draw_tangent(a, rng), geo, x)
    norms = _leafwise(_tangent_norm, geo, pt, x, Ξ)
    iszero(_reduce_leaves(max, norms)) &&
        throw(ArgumentError("the point has no tangent direction"))
    sizes = _leafwise(_leaf_size, geo, x)
    # in place, which keeps the storage of a 0-dimensional or a structured array
    _leafwise((_, B, n, c) -> _scale_leaf!(B, n, c), geo, Ξ, norms, sizes)
    iszero(_reduce_leaves(max, _leafwise((_, B) -> norm(B), geo, Ξ))) &&
        throw(ArgumentError("the direction underflows to zero at the scale of the point"))
    Ξ
end

function _given_direction(geo, pt, x, direction)
    ms = _leafwise((_, a, Z) -> _check_direction_leaf(a, Z), geo, x, direction)
    iszero(_reduce_leaves(max, ms)) &&
        throw(ArgumentError("a direction of zeros cannot be checked"))
    Z = _leafwise((_, a, B, m) -> _convert_direction(a, B, m), geo, x, direction, ms)
    Ξ = _leafwise((_, a, B) -> _project(a, B), geo, x, Z)
    norms = _leafwise(_tangent_norm, geo, pt, x, Ξ)
    sizes = _leafwise(_leaf_size, geo, x)
    # Common multiplier `α = min_l (c_l / (m_l * u_l))` in `(significand, exponent)` form so leaves of
    # widely separated scales keep their exact relative sizes without intermediate underflow.
    α = _reduce_leaves(_min_scale, _leafwise((_, c, m, u) -> _scale_ratio(c, m, u),
        geo, sizes, ms, norms))
    scales = _leafwise((_, c, m) -> _leaf_scale(typeof(c), α, m), geo, sizes, ms)
    # where this passes, every nonzero leaf has a finite scale (unless `x` is not finite): a direction
    # without a tangent part is not tangent
    _leafwise((_, a, B, s) -> _check_tangent(a, B, s), geo, x, Z, scales)
    _leafwise((_, B, s) -> B .*= s, geo, Ξ, scales)
    (_reduce_leaves(|, _leafwise(_leaf_erased, geo, Z, ms, norms, Ξ)) ||
     iszero(_reduce_leaves(max, _leafwise((_, B) -> norm(B), geo, Ξ)))) &&
        throw(ArgumentError("the direction underflows to zero at the scale of the point"))
    Ξ
end

# The defect is relative to the larger of the scaled leaf `scale * Z` and `1` (the relative scale of
# the whole direction), so a leaf of rounding error beside another leaf passes.
function _check_tangent(x, Z::AbstractArray{T}, scale) where {T}
    defect = _tangency_defect(x, Z)
    if scale < one(T)
        defect *= scale
        size = max(scale * norm(Z), one(T))
    else
        size = max(norm(Z), inv(scale))
    end
    # at a point that is not finite, `size` is not finite either, so this does not raise
    defect > _geometric_tolerance(T) * size &&
        throw(ArgumentError(
            "the direction is not tangent at the point: its relative defect is $(defect / size)"))
    nothing
end

## The checks

# A buffer for a caller's function. An entry that the function does not write stays `NaN`.
function _nan_gradient(geo, x)
    G = _euclidean_gradient(geo, x)
    _leafwise(geo, G) do _, A
        _write!(A, fill(eltype(A)(NaN), size(A)))
        nothing
    end
    G
end

# The gradient alone, from `value_and_gradient` where the problem has no other.
function _checked_gradient!!(G, prob::OptimizationProblem, x, p, ad)
    if prob.gradient === nothing
        value_and_gradient!!(G, prob, x, p)
        return G
    end
    gradient!!(G, prob, x, p, ad)
end

"""
    check_gradient(prob::OptimizationProblem, x, p = nothing; direction = nothing,
        representation = Lift(), rng = Random.default_rng(), rtol = eps(T))

Compare the gradient of `prob` at `x` with central differences of its objective along a tangent
direction, and return an [`GeometricOptimizers.OrderCheck`](@ref). The error of a right gradient has the
order 2, and that of a wrong one the order 0.

`x` is a start of [`init`](@ref CommonSolve.init) in `Float32` or `Float64` without a
[`SymplecticStiefelManifold`](@ref) or a [`BiorthogonalManifold`](@ref), and `p` holds the parameters. A
wrong gradient gives `passed = false`, and an input that cannot be checked raises an `ArgumentError`.

- `direction`: an array of the shape of `x`, or a tree of arrays with its keys. On a manifold it is
  a tangent matrix, and for a structured matrix such as a `Diagonal` it has that structure. Its length
  does not matter. By default it is random.
- `representation`: [`GeometricOptimizers.Lift`](@ref) or [`GeometricOptimizers.Ambient`](@ref), which
  sets the curve through a manifold point.
- `rng`: the source of the random numbers.
- `rtol`: the relative accuracy of the objective, `eps(T)` in the element type `T` of `x` by default.
  An objective with an inner solve or a cancellation needs a larger value.

One direction sees only the error along it, so a second direction belongs to a check in `Float32`. With
both `gradient` and `value_and_gradient` in `prob`, the check reads `gradient`. To check the other, pass
`OptimizationProblem(f; value_and_gradient)`.

# Example

```jldoctest
julia> using GeometricOptimizers: check_gradient

julia> cube = OptimizationProblem((x, p) -> x[1]^3; gradient = (g, x, p) -> (g .= 3 .* x .^ 2));

julia> check_gradient(cube, [0.0f0]; direction = [1.0f0])
OrderCheck{Float32}: passed
  order 2.000, expected 2.000
        step       error
   1.000e+00   1.000e+00
   5.000e-01   2.500e-01
   2.500e-01   6.250e-02
   1.250e-01   1.562e-02
   6.250e-02   3.906e-03
   3.125e-02   9.766e-04
   1.562e-02   2.441e-04
   7.812e-03   6.104e-05
   3.906e-03   1.526e-05
   1.953e-03   3.815e-06
   9.766e-04   9.537e-07
   4.883e-04   2.384e-07
   2.441e-04   5.960e-08
   1.221e-04   1.490e-08
   6.104e-05   3.725e-09
   3.052e-05   9.313e-10
 * 1.526e-05   2.328e-10
 * 7.629e-06   5.821e-11
 * 3.815e-06   1.455e-11
   1.907e-06   3.638e-12
   9.537e-07   9.095e-13
   4.768e-07   2.274e-13
   2.384e-07   5.684e-14
   1.192e-07   1.421e-14
```
"""
function check_gradient(prob::OptimizationProblem, x, p = nothing; direction = nothing,
        representation::Representation = Lift(), rng::AbstractRNG = Random.default_rng(),
        rtol::Union{Nothing, Real} = nothing)
    check_start(prob, x)
    _check_checkable(:check_gradient, x)
    T = _leaf_eltype(x)
    accuracy = _check_rtol(T, rtol)
    geo = geometry(x, representation)
    pt = point(geo, x, rng)
    x₀ = _point_view(geo, pt)
    _check_on_manifold(geo, pt, x₀)
    Ξ = _direction(geo, pt, x₀, direction, rng)
    ξ = _leafwise(_represent, geo, pt, x₀, Ξ)

    G = _checked_gradient!!(
        _nan_gradient(geo, x₀), prob, x₀, p, prepare_gradient(prob, x₀, p))
    f₀ = objective(prob, x₀, p)
    s₀ = slope(geo, pt, ξ, zero(T), pt, G)
    trial = _alloc_point_like(geo, pt)
    φ(α) = objective(prob, _point_view(geo, first(retract!!(trial, geo, pt, ξ, α))), p)
    _order_check(accuracy, 2) do h
        φ₊, φ₋ = φ(h), φ(-h)
        # `change / h` stands for the gradient near the trial points, which is not 0 where `G` is
        change = max(abs(φ₊ - f₀), abs(φ₋ - f₀))
        size = max(
            abs(φ₊), abs(φ₋), abs(f₀), _product_size(geo, G, x₀, Ξ, h), change / h)
        abs((φ₊ - φ₋) / (2 * h) - s₀), size, change
    end
end

# The second derivative at 0 of the geodesic along `Ξ` in the metric of `geo`.
_geodesic_acceleration(::EuclideanGeometry, x, Ξ) = zero(Ξ)
function _geodesic_acceleration(geo::Union{LiftGeometry, AmbientGeometry}, Y, Ξ)
    PΞ = _lower(_metric(geo), Y, Ξ)
    _geodesic_acceleration(_metric(geo), Y, Ξ, PΞ)
end
function _geodesic_acceleration(::CanonicalMetric, Y::StiefelManifold, Ξ, PΞ)
    PΞ * (Y.A' * Ξ) - Y.A * (Ξ' * PΞ)
end
_geodesic_acceleration(::StiefelMetric, Y, Ξ, PΞ) = -Y.A * (Ξ' * Ξ)

"""
    check_retraction(x, ξ; representation = Lift(), rng = Random.default_rng())

Check the retraction of `representation` at the point `x` along the tangent direction `ξ`, and its
differential, and return a [`GeometricOptimizers.RetractionCheck`](@ref).

- `retraction` compares the retraction with the geodesic along `ξ` in the metric of `representation`, up
  to the term of second order. The reading is the order of the retraction, at most 2, and every
  retraction must reach the order 1.
- `slope` compares [`GeometricOptimizers.slope`](@ref) at the step length `1/2` with central differences
  of a random linear function, drawn from `rng`. Its order is 2.

`x` is an array, a [`StiefelManifold`](@ref) or [`GrassmannManifold`](@ref) point, or a
[`NeuralNetworkParameters.NetworkParameters`](@extref) tree of them, in `Float32` or `Float64`. `ξ` is an
array of the shape of `x`, or a tree of arrays with its keys, and its length does not matter. On a plain
array the retraction is exact, and the two readings have no order. An input that cannot be checked raises
an `ArgumentError`.
"""
function check_retraction(x, ξ; representation::Representation = Lift(),
        rng::AbstractRNG = Random.default_rng())
    _check_checkable(:check_retraction, x)
    geo = geometry(x, representation)
    T = _geo_eltype(geo)
    pt = point(geo, x, rng)
    x₀ = _point_view(geo, pt)
    _check_on_manifold(geo, pt, x₀)
    Ξ = _given_direction(geo, pt, x₀, ξ)
    η = _leafwise(_represent, geo, pt, x₀, Ξ)
    γ = _leafwise(_geodesic_acceleration, geo, x₀, Ξ)
    # each leaf is read in its own size, so a leaf of a large scale does not hide another one
    sizes = _leafwise(_leaf_size, geo, x₀)
    function relative_norm(z)
        _reduce_leaves(hypot, _leafwise((_, a, c) -> norm(_storage(a)) / c, geo, z, sizes))
    end
    normx, normΞ = relative_norm(x₀), relative_norm(Ξ)
    trial = _alloc_point_like(geo, pt)
    R(α) = _point_view(geo, first(retract!!(trial, geo, pt, η, α)))

    retraction = _order_check(eps(T), 1) do h
        residuals = _leafwise(geo, R(h), x₀, Ξ, γ) do _, y, a, B, C
            r = similar(B)
            r .= _storage(y) .- _storage(a) .- h .* B .- (h^2 / 2) .* C
        end
        relative_norm(residuals) / h, normx, h * normΞ
    end

    # A common power-of-two factor `γ ≤ 1` keeps `Z / c` from overflowing on small leaves while
    # preserving the relative leaf weights `1 / c`.
    cmin, cmax = _reduce_leaves(min, sizes), _reduce_leaves(max, sizes)
    emin = exponent(cmin)
    e = emin < 0 ?
        min(0, fld(emin, 2) + cld(exponent(cmax), 2), emin + exponent(floatmax(T)) ÷ 2) :
        0
    γ = ldexp(one(T), e)
    C = _leafwise(
        (_, a, c) -> (Z = _draw(a, rng); e == 0 ? (Z ./= c) : (Z .*= γ / c)), geo, x₀, sizes)
    α = one(T) / 2
    s = slope(geo, pt, η, α, first(retract!!(trial, geo, pt, η, α)), C)
    ψ(β) = _storage_dot(geo, C, R(β))
    slope_check = _order_check(eps(T), 2) do h
        ψ₊, ψ₋ = ψ(α + h), ψ(α - h)
        size = max(abs(ψ₊), abs(ψ₋), _product_size(geo, C, x₀, Ξ, α + h))
        abs((ψ₊ - ψ₋) / (2 * h) - s), size, h * abs(s)
    end
    RetractionCheck(retraction, slope_check)
end

"""
    check_hvp(prob::OptimizationProblem, x, p = nothing; hvp = prob.hvp, v = nothing,
        w = nothing, representation = Lift(), rng = Random.default_rng(), rtol = eps(T))

Compare the Hessian-vector product `hvp` at `x` with central differences of the gradient of `prob`, test
its symmetry, and return an [`GeometricOptimizers.HVPCheck`](@ref).

`hvp(Hv, x, v, p)` writes the derivative of the Euclidean gradient at `x` along `v` into `Hv`, and its
return value is not read. `x` is a start of [`init`](@ref CommonSolve.init) in `Float32` or `Float64` without
a [`SymplecticStiefelManifold`](@ref) or a [`BiorthogonalManifold`](@ref). At a manifold point `v` is a
tangent matrix and the differences run along the retraction; `hvp` adds no term for the curvature of the
manifold. In a tree, `v` and `Hv` are trees of plain arrays. The check calls `hvp` twice and does not call
the objective where the gradient is a function. Where neither the keyword nor `prob` has an `hvp`, it raises
an `ArgumentError`.

- `v`, `w`: arrays of the shape of `x`, or trees of arrays with its keys. On a manifold they are tangent
  matrices. Their lengths do not matter. By default they are random. `product` reads the product with `v`,
  and `symmetry` is ``|⟨Hv, w⟩ - ⟨v, Hw⟩| / (‖Hv‖ ‖w‖ + ‖v‖ ‖Hw‖)``, and 0 where the denominator is 0. On a
  manifold `Hv` and `Hw` stand there for the tangent parts of the products with the curvature term, the
  form that [`RiemannianTrustRegion`](@ref) reads. Where the product and that term cancel, a lower bound
  that stands for their rounding error replaces ``‖Hv‖`` or ``‖Hw‖``.
- `representation`: [`GeometricOptimizers.Lift`](@ref) or [`GeometricOptimizers.Ambient`](@ref), which
  sets the curve through a manifold point and the metric of the curvature term.
- `rng`: the source of the random numbers.
- `rtol`: the relative accuracy of the gradient, `eps(T)` in the element type `T` of `x` by default.

The check takes the gradient as right, so [`GeometricOptimizers.check_gradient`](@ref
GeometricOptimizers.check_gradient(::OptimizationProblem, ::Any)) comes first.
"""
function check_hvp(
        prob::OptimizationProblem, x, p = nothing; hvp::F = prob.hvp, v = nothing, w = nothing,
        representation::Representation = Lift(), rng::AbstractRNG = Random.default_rng(),
        rtol::Union{Nothing, Real} = nothing) where {F}
    hvp === nothing && throw(ArgumentError(
        "`check_hvp` needs an `hvp`, from its keyword or from the problem"))
    check_start(prob, x)
    _check_checkable(:check_hvp, x)
    accuracy = _check_rtol(_leaf_eltype(x), rtol)
    geo = geometry(x, representation)
    pt = _draw_point(geo, x, rng)
    x₀ = _point_view(geo, pt)
    _check_on_manifold(geo, pt, x₀)
    dv = _tangent_direction(geo, pt, x₀, v, rng)
    dw = _tangent_direction(geo, pt, x₀, w, rng)
    ξ = _leafwise(_represent, geo, pt, x₀, dv)

    Hv, Hw = _nan_gradient(geo, x₀), _nan_gradient(geo, x₀)
    tv, tw = _as_iterate(x₀, dv), _as_iterate(x₀, dw)
    applicable(hvp, Hv, x₀, tv, p) || throw(ArgumentError(
        "`hvp` is not callable as `hvp(Hv, x, v, p)` for an `x` of the type $(typeof(x₀))"))
    hvp(Hv, x₀, tv, p)
    hvp(Hw, x₀, tw, p)
    normHv = _frobenius_norm(geo, Hv)
    ad = prepare_gradient(prob, x₀, p)
    trial = _alloc_point_like(geo, pt)
    function ∇f(α)
        y = _point_view(geo, first(retract!!(trial, geo, pt, ξ, α)))
        _checked_gradient!!(_nan_gradient(geo, x₀), prob, y, p, ad)
    end
    product = _order_check(accuracy, 2) do h
        G₊, G₋ = ∇f(h), ∇f(-h)
        residual = _leafwise((_, a, b, c) -> (a .- b) ./ (2 * h) .- c, geo, G₊, G₋, Hv)
        size = max(_frobenius_norm(geo, G₊), _frobenius_norm(geo, G₋), normHv)
        _frobenius_norm(geo, residual), size, h * normHv
    end
    _has_manifold(geo) || return HVPCheck(product, _hvp_symmetry(geo, Hv, dv, Hw, dw))
    G = _checked_gradient!!(_nan_gradient(geo, x₀), prob, x₀, p, ad)
    floors = _rounding_floor(geo, Hv, G, dv), _rounding_floor(geo, Hw, G, dw)
    Zv, Zw = _tangent_product(geo, x₀, dv, G, Hv), _tangent_product(geo, x₀, dw, G, Hw)
    HVPCheck(product, _hvp_symmetry(geo, Zv, dv, Zw, dw, floors...))
end

# A direction for `hvp`. At a point with a drift `_direction` leaves a normal part of the size of the drift,
# which is not small beside a direction from a draw that was almost normal. The curve of the check does not
# hold that part, and a second projection takes it from the direction that `hvp` gets.
function _tangent_direction(geo, pt, x, direction, rng::AbstractRNG)
    Ξ = _direction(geo, pt, x, direction, rng)
    _leafwise((_, a, B) -> _project(a, B), geo, x, Ξ)
end

# The leaves `Ξ` of a direction in the container of the iterate `x`.
_as_iterate(::NetworkParameters, Ξ) = NetworkParameters(Ξ)
_as_iterate(x, Ξ) = Ξ

# The size of the terms that `_tangent_product` adds at a leaf. An array leaf has no curvature term.
_terms_size(geo::EuclideanGeometry, Hv, G, Ξ) = zero(_geo_eltype(geo))
_terms_size(geo, Hv, G, Ξ) = norm(Hv) + norm(G) * norm(Ξ)

# The terms of a tangent product can cancel. Below this norm the product has an asymmetry of rounding error
# that can exceed `√eps` relative to the product itself. As in `_order_check`, 16 is the margin.
function _rounding_floor(geo, Hv, G, Ξ)
    size = _reduce_leaves(hypot, _leafwise(_terms_size, geo, Hv, G, Ξ))
    16 * sqrt(eps(typeof(size))) * size
end

# The tangent part of the product `Hv` with the curvature term. Its Euclidean product with a tangent matrix
# is the Riemannian Hessian.
function _tangent_product(geo, x, Ξ, G, Hv)
    add_curvature!!(Hv, geo, x, Ξ, G, _curvature_scratch(geo))
    _leafwise((_, a, Z) -> _project(a, Z), geo, x, Hv)
end

# Relative asymmetry `|⟨Hv, dw⟩ - ⟨dv, Hw⟩| / (‖Hv‖ ‖dw‖ + ‖dv‖ ‖Hw‖)`, scaled so extreme vector norms
# do not overflow or underflow. The norms of the products count as at least `floorv` and `floorw`.
function _hvp_symmetry(
        geo, Hv, dv, Hw, dw, floorv = zero(_geo_eltype(geo)), floorw = floorv)
    normHv = max(_frobenius_norm(geo, Hv), floorv)
    nHw = max(_frobenius_norm(geo, Hw), floorw)
    ndv, ndw = _frobenius_norm(geo, dv), _frobenius_norm(geo, dw)
    sH, sd = max(normHv, nHw), max(ndv, ndw)
    T = typeof(sH)
    if !(isfinite(sH) && isfinite(sd))
        return T(NaN)
    elseif iszero(sH) || iszero(sd)
        return zero(T)
    end
    scale = (normHv / sH) * (ndw / sd) + (ndv / sd) * (nHw / sH)
    scaled_dot(H, d) = _reduce_leaves(
        +, _leafwise((_, a, b) -> dot(a ./ sH, b ./ sd), geo, H, d))
    asymmetry = abs(scaled_dot(Hv, dw) - scaled_dot(Hw, dv))
    iszero(scale) ? zero(scale) : asymmetry / scale
end
