# The geometry interface of the solve core: representations (`Lift` and `Ambient`),
# per-space buffer objects (`EuclideanGeometry`, `LiftGeometry`, `AmbientGeometry`,
# `TreeGeometry`), and the operations through which every method, line function and solver reaches
# an iterate. `SectionGeometry`, for the two manifolds of `SectionManifold`, is in
# `section_geometry.jl`.

# The manifolds whose metric is not invariant under the group that acts on them. The inner product of
# two lifts therefore depends on the point and on the section, and is not that of their coordinates.
const SectionManifold{T} = Union{SymplecticStiefelManifold{T}, BiorthogonalManifold{T}}

"""
    Representation

Abstract supertype of tangent-vector representations on manifolds in the solve core:
[`GeometricOptimizers.Lift`](@ref) and [`GeometricOptimizers.Ambient`](@ref).
"""
abstract type Representation end

"""
    Lift(; retraction = Cayley()) <: Representation

Represent tangent vectors on a [`StiefelManifold`](@ref), [`GrassmannManifold`](@ref),
[`SymplecticStiefelManifold`](@ref) or [`BiorthogonalManifold`](@ref) as horizontal lifts at a
[`GlobalSection`](@ref), retracted with `retraction` ([`Cayley`](@ref) or [`Geodesic`](@ref)). Vector
transport is the identity on the lift coordinates. It preserves the inner product on the first two
manifolds and not on the other two, whose metric is not invariant under the group.
"""
struct Lift{R <: AbstractRetraction} <: Representation
    retraction::R
    function Lift(; retraction = Cayley())
        retraction isa AbstractRetraction || throw(ArgumentError(
            "`Lift` takes an `AbstractRetraction` (`Cayley()` or `Geodesic()`), not a " *
            "$(typeof(retraction))"))
        new{typeof(retraction)}(retraction)
    end
end

"""
    Ambient(; metric = CanonicalMetric(), transport = RotationTransport(), retraction = Cayley()) <: Representation

Represent tangent vectors on a [`StiefelManifold`](@ref), [`GrassmannManifold`](@ref) or
[`SymplecticStiefelManifold`](@ref) as ambient tangent matrices of the size of the point, without a
[`GlobalSection`](@ref) and without an array of the size of the group.

`retraction` takes the step, with the generator ``W`` of [`cayley_direct!`](@ref), or on
[`SymplecticStiefelManifold`](@ref) that of
[The Symplectic Step without a Section](@ref):

- [`Cayley`](@ref)`()` is the step ``\\mathrm{Cay}(W)Y``, as in [`cayley_direct!`](@ref). Its solve is
  an `lu!`, which the backend has to supply.
- [`Geodesic`](@ref)`()` is the step ``\\exp(W)Y``, on [`StiefelManifold`](@ref) and
  [`SymplecticStiefelManifold`](@ref). It uses matrix products, broadcasts and reductions alone. Its
  algorithm is [`ScaledSquaring`](@ref) or [`NativePade`](@ref); any other raises an `ArgumentError`.

`transport` moves a tangent vector to the new point: [`RotationTransport`](@ref) with the group element
of the step, ``\\mathrm{Cay}(W)`` or ``\\exp(W)``, [`ProjectionTransport`](@ref) with either
retraction, and [`DifferentiatedCayleyTransport`](@ref) with `Cayley()` only. That last one with a
`Geodesic` raises an `ArgumentError`.

On [`StiefelManifold`](@ref), `metric` may be [`CanonicalMetric`](@ref) or
[`EuclideanMetric`](@ref). The curve of `Geodesic()` is the geodesic of the canonical metric, and for
the Euclidean metric it is a retraction only. On [`GrassmannManifold`](@ref), only
[`CanonicalMetric`](@ref) and `Cayley()` are supported. On [`SymplecticStiefelManifold`](@ref), `metric`
may be `CanonicalMetric()`, which stands for the [`metric`](@ref) of that manifold without a fourth
argument, or [`CanonicalLikeMetric`](@ref)`(; ρ)`, which no other manifold takes. The curve of
`Geodesic()` is a retraction for both, and no transport preserves either in general. A
[`BiorthogonalManifold`](@ref) has no `Ambient` representation.
"""
struct Ambient{
    M <: Union{StiefelMetric, CanonicalLikeMetric}, TR <: AbstractVectorTransport,
    R <: AbstractRetraction} <: Representation
    metric::M
    transport::TR
    retraction::R
    function Ambient(; metric = CanonicalMetric(), transport = RotationTransport(),
            retraction = Cayley())
        metric isa Union{StiefelMetric, CanonicalLikeMetric} || throw(ArgumentError(
            "`Ambient` takes a `StiefelMetric` (`CanonicalMetric()` or `EuclideanMetric()`) or " *
            "a `CanonicalLikeMetric`, not a $(typeof(metric))"))
        transport isa AbstractVectorTransport || throw(ArgumentError(
            "`Ambient` takes an `AbstractVectorTransport` (`RotationTransport()`, " *
            "`ProjectionTransport()` or `DifferentiatedCayleyTransport()`), not a " *
            "$(typeof(transport))"))
        retraction isa Union{Cayley, Geodesic{<:ScaledAlgorithm}} || throw(ArgumentError(
            "`Ambient` takes `retraction = Cayley()`, `Geodesic()` or " *
            "`Geodesic(GeometricOptimizers.NativePade())`, not $(retraction)"))
        retraction isa Geodesic && transport isa DifferentiatedCayleyTransport &&
            throw(ArgumentError(
                "`DifferentiatedCayleyTransport()` goes with `retraction = Cayley()` only; with " *
                "`$(retraction)` use `transport = RotationTransport()` or " *
                "`ProjectionTransport()`"))
        new{typeof(metric), typeof(transport), typeof(retraction)}(
            metric, transport, retraction)
    end
end

# What `ScalarMomentAdam` with `representation = nothing` runs on: a Stiefel and a Grassmann leaf take
# `Ambient`, and every other leaf takes `Lift`.
struct RepresentationPerLeaf <: Representation end

# The keyword constructors, which the printed form of a method holds. Printing the type itself
# qualifies its name where it is not visible.
function Base.show(io::IO, rep::Lift)
    print(io, Lift, "(; retraction = ", rep.retraction, ")")
end
function Base.show(io::IO, rep::Ambient)
    print(io, Ambient, "(; metric = ", rep.metric, ", transport = ", rep.transport,
        ", retraction = ", rep.retraction, ")")
end

_geo_backend(::Array) = CPU()
_geo_backend(x::AbstractArray) = KernelAbstractions.get_backend(x)
_geo_backend(x::Manifold) = _geo_backend(x.A)

function _check_same_backend_geo(ref::AbstractArray, other::AbstractArray)
    typeof(ref) === typeof(other) && return nothing
    b_ref = _geo_backend(ref)
    b_other = _geo_backend(other)
    b_ref == b_other || throw(ArgumentError(
        "mixed backends: expected $(b_ref), got $(typeof(other)) on $(b_other)"))
    nothing
end

function _skew_from_matrix!(
        A::SkewSymMatrix{T, <:Union{Vector{T}, SubArray{T, 1, Vector{T}}}},
        M::Matrix{T}) where {T}
    S = A.S
    for i in 2:(A.n), j in 1:(i - 1)

        S[(i - 2) * (i - 1) ÷ 2 + j] = T(0.5) * M[i, j] - T(0.5) * M[j, i]
    end
    A
end
_skew_from_matrix!(A::SkewSymMatrix, M::AbstractMatrix) = map_to_Skew!(A, M)

## Geometry buffer objects

"""
    EuclideanGeometry{T}

Geometry object for a plain vector-space `AbstractArray{T}` iterate, and for a packed leaf of a
training step: a [`GeometricOptimizers.VectorStorageMatrix`](@ref), whose internal point is the
vector of its storage. `view` maps the internal point to the user-facing iterate that shares its
storage: `identity` for an array, and the constructor of the matrix for a packed leaf.
"""
struct EuclideanGeometry{T <: AbstractFloat, W}
    view::W
end
EuclideanGeometry{T}() where {T} = EuclideanGeometry{T, typeof(identity)}(identity)

# The geometry of a packed leaf. `geometry` refuses one, because a solve does not take it.
function _packed_geometry(x::VectorStorageMatrix{T}) where {T}
    W = _packed_type(x)
    EuclideanGeometry{T, Base.Fix2{Type{W}, Int}}(Base.Fix2(W, x.n))
end
_packed_type(::SymmetricMatrix) = SymmetricMatrix
_packed_type(::SkewSymMatrix) = SkewSymMatrix
_packed_type(::StrictlyLowerTriangular) = StrictlyLowerTriangular
_packed_type(::StrictlyUpperTriangular) = StrictlyUpperTriangular

# The array of the coordinates of a user-facing vector-space iterate.
_storage_coordinates(x::AbstractArray) = x
_storage_coordinates(x::VectorStorageMatrix) = parent(x)

"""
    LiftVector{T, VT, LT}

A tangent vector in the [`GeometricOptimizers.Lift`](@ref) representation: a flat backend vector
`v` paired with a zero-copy horizontal lift view `D` over `v`.
"""
struct LiftVector{
    T <: AbstractFloat, VT <: AbstractVector{T}, LT <: AbstractLieAlgHorMatrix{T}}
    v::VT
    D::LT
end

function _lift_vector(
        backend, ::Type{<:StiefelManifold}, ::Type{T}, N::Int, n::Int) where {T}
    len = n * (n - 1) ÷ 2 + (N - n) * n
    v = _backend_zeros(backend, T, len)
    LiftVector(v, StiefelLieAlgHorMatrix(v, N, n))
end

function _lift_vector(
        backend, ::Type{<:GrassmannManifold}, ::Type{T}, N::Int, n::Int) where {T}
    len = (N - n) * n
    v = _backend_zeros(backend, T, len)
    LiftVector(v, GrassmannLieAlgHorMatrix(reshape(v, N - n, n), N, n))
end

# The geometries whose point is a `GlobalSection` and whose tangent vector is a `LiftVector`: with a
# metric that is the dot product of the coordinates, `LiftGeometry`, and with another one,
# `SectionGeometry`. Each has the fields `retraction`, `ws`, `S`, `scaled`, `diff` and `grad_tmp`.
abstract type AbstractLiftGeometry{MT, T <: AbstractFloat} end

"""
    LiftGeometry

Geometry and preallocated scratch buffers for a [`StiefelManifold`](@ref) or
[`GrassmannManifold`](@ref) iterate in the [`GeometricOptimizers.Lift`](@ref) representation.
"""
struct LiftGeometry{
    MT <: Union{StiefelManifold, GrassmannManifold},
    T <: AbstractFloat,
    R <: AbstractRetraction,
    AT <: AbstractMatrix{T},
    LV <: LiftVector{T}
} <: AbstractLiftGeometry{MT, T}
    retraction::R
    ws::RetractionWorkspace{T, AT}
    Δ::AT
    S::AT
    scaled::LV
    diff::LV
    grad_tmp::LV
end

"""
    AmbientStep

Step factors returned by [`GeometricOptimizers.retract!!`](@ref) on an
[`GeometricOptimizers.AmbientGeometry`](@ref) and consumed by
[`GeometricOptimizers.transport!!`](@ref). The factors reference `geo`'s retraction scratch buffers
and remain valid across [`GeometricOptimizers.slope`](@ref), [`GeometricOptimizers.inner`](@ref),
and [`GeometricOptimizers.gradient_rep!!`](@ref) calls; a subsequent
[`GeometricOptimizers.retract!!`](@ref) on the same `geo` overwrites them.

`F` is the small matrix of the group element of the step: the LU factorization of ``M_{2n}`` of
[`cayley_direct!`](@ref) for [`Cayley`](@ref), and the matrix ``\\mathfrak{A}(VU)`` for
[`Geodesic`](@ref).
"""
struct AmbientStep{AT <: AbstractMatrix, FT}
    Δ::AT
    F::FT
end

"""
    AmbientGeometry

Geometry and preallocated scratch buffers for a [`StiefelManifold`](@ref),
[`GrassmannManifold`](@ref) or [`SymplecticStiefelManifold`](@ref) iterate in the
[`GeometricOptimizers.Ambient`](@ref) representation. `ws` and `step_scratch` belong to the last step,
and `slope_ws` and `slope_scratch` to [`GeometricOptimizers.slope`](@ref). On a
[`SymplecticStiefelManifold`](@ref), `slope_ws` is also the scratch of
[`GeometricOptimizers.gradient_rep!!`](@ref), [`GeometricOptimizers.drift`](@ref) and
[`GeometricOptimizers.αmax`](@ref). The two scratch fields hold the buffers of
[`GeometricOptimizers.𝔄!`](@ref) for a [`Geodesic`](@ref), and are `nothing` for [`Cayley`](@ref).
"""
struct AmbientGeometry{
    MT <: AmbientManifold,
    T <: AbstractFloat,
    M <: Union{StiefelMetric, CanonicalLikeMetric},
    TR <: AbstractVectorTransport,
    AT <: AbstractMatrix{T},
    R <: AbstractRetraction,
    ST <: Union{Nothing, NamedTuple}
}
    metric::M
    transport::TR
    retraction::R
    ws::DirectCayleyWorkspace{T, AT}
    slope_ws::DirectCayleyWorkspace{T, AT}
    step_scratch::ST
    slope_scratch::ST
    scaled::AT
    slope_scaled::AT
    vel::AT
    grad_tmp::AT
    S::AT
end
# Its methods are in `symplectic_ambient_geometry.jl`.
const SymplecticAmbientGeometry{T <: AbstractFloat} = AmbientGeometry{
    <:SymplecticStiefelManifold, T}

"""
    TreeGeometry{T, L, G}

Geometry object for a [`NeuralNetworkParameters.NetworkParameters`](@extref) tree, holding one
child geometry per key in `leaves` and a matching scratch tangent tree `grad_tmp`.
"""
struct TreeGeometry{T <: AbstractFloat, L <: NamedTuple, G <: NamedTuple}
    leaves::L
    grad_tmp::G
end

## Tree key-pairing and compile-time traversal helpers

_tree_fields(x::NetworkParameters) = params(x)
_tree_fields(x::NamedTuple) = x

@inline _align_nt(::Val{K}, nt::NamedTuple{K}) where {K} = nt
@generated function _align_nt(::Val{K}, nt::NamedTuple{K2}) where {K, K2}
    if length(K) != length(K2) || !all(k -> k in K2, K)
        return :(throw(ArgumentError(
            "tree keys $(K2) do not match expected keys $(K)")))
    end
    vals = [:(getfield(nt, $(QuoteNode(k)))) for k in K]
    :(NamedTuple{K}(($(vals...),)))
end

@inline function _check_tree_container(::Val{K}, x) where {K}
    x isa Union{NetworkParameters, NamedTuple} || throw(ArgumentError(
        "expected a `NetworkParameters` or `NamedTuple` with keys $(K), got " *
        "$(typeof(x))"))
    _align_nt(Val(K), _tree_fields(x))
end

@generated function _tree_map(
        f::F, ::Val{K}, nts::Vararg{NamedTuple{K}, N}) where {F, K, N}
    vals = [:(f($((:(getfield(nts[$j], $(QuoteNode(k)))) for j in 1:N)...))) for k in K]
    :(NamedTuple{K}(($(vals...),)))
end

@generated function _tree_foreach(
        f::F, ::Val{K}, nts::Vararg{NamedTuple{K}, N}) where {F, K, N}
    stmts = Expr[]
    for k in K
        qk = QuoteNode(k)
        args = [:(getfield(nts[$j], $qk)) for j in 1:N]
        push!(stmts, :(f($(args...))))
    end
    push!(stmts, :(return nothing))
    Expr(:block, stmts...)
end

@generated function _tree_fold(
        op::OP, init, f::F, ::Val{K}, nts::Vararg{NamedTuple{K}, N}) where {OP, F, K, N}
    stmts = Expr[:(acc = init)]
    for k in K
        qk = QuoteNode(k)
        args = [:(getfield(nts[$j], $qk)) for j in 1:N]
        push!(stmts, :(acc = op(acc, f($(args...)))))
    end
    push!(stmts, :(return acc))
    Expr(:block, stmts...)
end

## Constructors: `geometry`

"""
    geometry(x, rep::Representation = Lift())

Build the geometry and scratch-buffer object for iterates of the type, shape and backend of `x`
under representation `rep`.
"""
function geometry(x, ::Representation = Lift())
    throw(ArgumentError(
        "`geometry` does not support $(typeof(x)); supported starts are plain `AbstractArray`s, " *
        "`StiefelManifold`, `GrassmannManifold`, `SymplecticStiefelManifold`, " *
        "`BiorthogonalManifold`, and `NetworkParameters` trees of them"))
end

function geometry(x::AbstractArray{T}, ::Representation = Lift()) where {T}
    T <: AbstractFloat && isconcretetype(T) || throw(ArgumentError(
        "`geometry` requires a concrete `AbstractFloat` element type, got $(typeof(x))"))
    EuclideanGeometry{T}()
end

function geometry(
        x::Union{Manifold, VectorStorageMatrix, AbstractLieAlgHorMatrix}, ::Representation = Lift())
    throw(ArgumentError(
        "`geometry` does not support $(nameof(typeof(x))); supported manifold types are " *
        "`StiefelManifold`, `GrassmannManifold`, `SymplecticStiefelManifold` and " *
        "`BiorthogonalManifold`"))
end

function geometry(Y::MT,
        rep::Lift = Lift()) where {
        T <: AbstractFloat, MT <: Union{StiefelManifold{T}, GrassmannManifold{T}}}
    isconcretetype(T) || throw(ArgumentError(
        "`geometry` requires a concrete `AbstractFloat` element type, got $(typeof(Y))"))
    N, n = size(Y)
    N ≥ n || throw(ArgumentError(
        "`$(nameof(MT))` requires rows ≥ columns, got size $((N, n))"))
    backend = _geo_backend(Y)
    ws = RetractionWorkspace(backend, T, N, n, rep.retraction)
    AT = typeof(ws.unit)
    Δ = _backend_zeros(backend, T, N, n)
    S = _backend_zeros(backend, T, n, n)
    scaled = _lift_vector(backend, MT, T, N, n)
    diff = _lift_vector(backend, MT, T, N, n)
    grad_tmp = _lift_vector(backend, MT, T, N, n)
    LiftGeometry{MT, T, typeof(rep.retraction), AT, typeof(scaled)}(
        rep.retraction, ws, Δ, S, scaled, diff, grad_tmp)
end

function geometry(Y::MT,
        rep::Ambient) where {
        T <: AbstractFloat, MT <: Union{StiefelManifold{T}, GrassmannManifold{T}}}
    isconcretetype(T) || throw(ArgumentError(
        "`geometry` requires a concrete `AbstractFloat` element type, got $(typeof(Y))"))
    if Y isa GrassmannManifold && !(rep.metric isa CanonicalMetric)
        throw(ArgumentError(
            "`Ambient` on `GrassmannManifold` supports `CanonicalMetric()` only, not " *
            "$(rep.metric)"))
    end
    if Y isa StiefelManifold && !(rep.metric isa StiefelMetric)
        throw(ArgumentError(
            "`Ambient` on `StiefelManifold` supports `CanonicalMetric()` and " *
            "`EuclideanMetric()`, not $(rep.metric)"))
    end
    if Y isa GrassmannManifold && !(rep.retraction isa Cayley)
        throw(ArgumentError(
            "`Ambient` on `GrassmannManifold` supports `retraction = Cayley()` only, not " *
            "$(rep.retraction); use `Ambient()` or `Lift(; retraction = Geodesic())`"))
    end
    N, n = size(Y)
    N ≥ n || throw(ArgumentError(
        "`$(nameof(MT))` requires rows ≥ columns, got size $((N, n))"))
    _ambient_geometry(Y, rep)
end

function _ambient_geometry(Y::MT, rep::Ambient) where {T, MT <: AmbientManifold{T}}
    N, n = size(Y)
    backend = _geo_backend(Y)
    ws = DirectCayleyWorkspace(Y)
    slope_ws = DirectCayleyWorkspace(Y)
    AT = typeof(ws.Y_out)
    scaled = _backend_zeros(backend, T, N, n)
    slope_scaled = _backend_zeros(backend, T, N, n)
    vel = _backend_zeros(backend, T, N, n)
    grad_tmp = _backend_zeros(backend, T, N, n)
    S = _backend_zeros(backend, T, n, n)
    step_scratch = _ambient_scratch(rep.retraction, ws)
    slope_scratch = _ambient_scratch(rep.retraction, slope_ws)
    AmbientGeometry{MT, T, typeof(rep.metric), typeof(rep.transport), AT,
        typeof(rep.retraction), typeof(step_scratch)}(
        rep.metric, rep.transport, rep.retraction, ws, slope_ws, step_scratch, slope_scratch,
        scaled, slope_scaled, vel, grad_tmp, S)
end

_ambient_scratch(::Cayley, ws::DirectCayleyWorkspace) = nothing
function _ambient_scratch(retraction::Geodesic, ws::DirectCayleyWorkspace)
    _𝔄_scratch(ws.M₂ₖ, retraction.algorithm)
end

function geometry(Y::Union{StiefelManifold{T}, GrassmannManifold{T}},
        ::RepresentationPerLeaf) where {T <: AbstractFloat}
    geometry(Y, Ambient(; transport = RotationTransport()))
end

_leaf_geometry(v::NamedTuple, rep::Representation) = _tree_geometry(v, rep)
function _leaf_geometry(
        v::Union{StiefelManifold, GrassmannManifold, SectionManifold}, rep::Representation)
    geometry(v, rep)
end
function _leaf_geometry(v::AbstractArray, rep::Representation)
    v isa StridedArray || throw(ArgumentError(
        "`geometry` requires strided `AbstractArray`, `StiefelManifold`, `GrassmannManifold`, " *
        "`SymplecticStiefelManifold`, or `BiorthogonalManifold` leaves in a " *
        "`NetworkParameters` tree, got $(typeof(v))"))
    geometry(v, rep)
end
_leaf_geometry(v, rep::Representation) = geometry(v, rep)

_geo_leaf_backend(::EuclideanGeometry, x::AbstractArray) = _geo_backend(x)
_geo_leaf_backend(geo::AbstractLiftGeometry, _) = _geo_backend(geo.S)
_geo_leaf_backend(geo::AmbientGeometry, _) = _geo_backend(geo.S)
function _geo_leaf_backend(geo::TreeGeometry, x)
    _geo_leaf_backend(first(geo.leaves), first(_tree_fields(x)))
end

function _tree_geometry(nt::NamedTuple{K}, rep::Representation) where {K}
    isempty(K) && throw(ArgumentError("a `NetworkParameters` tree cannot be empty"))
    leaves = _tree_map(v -> _leaf_geometry(v, rep), Val(K), nt)
    T = _geo_eltype(first(leaves))
    B = _geo_leaf_backend(first(leaves), first(nt))
    _tree_foreach(
        (g, x) -> begin
            b = _geo_leaf_backend(g, x)
            b == B || throw(ArgumentError(
                "mixed backends in `NetworkParameters` tree: $B and $b"))
        end,
        Val(K), leaves, nt)
    grad_tmp = _tree_grad_tmp_nt(Val(K), leaves, nt)
    TreeGeometry{T, typeof(leaves), typeof(grad_tmp)}(leaves, grad_tmp)
end

@generated function _tree_grad_tmp_nt(
        ::Val{K}, leaves::NamedTuple{K}, nt::NamedTuple{K}) where {K}
    vals = [:(_tree_grad_tmp(
                getfield(leaves, $(QuoteNode(k))), getfield(nt, $(QuoteNode(k)))))
            for k in K]
    :(NamedTuple{K}(($(vals...),)))
end

_tree_grad_tmp(geo::EuclideanGeometry, x) = zero_vector(geo, x)
_tree_grad_tmp(geo::AbstractLiftGeometry, x) = geo.grad_tmp
_tree_grad_tmp(geo::AmbientGeometry, x) = geo.grad_tmp
_tree_grad_tmp(geo::TreeGeometry, x) = geo.grad_tmp

_geo_eltype(::EuclideanGeometry{T}) where {T} = T
_geo_eltype(::AbstractLiftGeometry{MT, T}) where {MT, T} = T
_geo_eltype(::AmbientGeometry{MT, T}) where {MT, T} = T
_geo_eltype(::TreeGeometry{T}) where {T} = T

_has_manifold(::EuclideanGeometry) = false
_has_manifold(::AbstractLiftGeometry) = true
_has_manifold(::AmbientGeometry) = true
function _has_manifold(geo::TreeGeometry{<:Any, <:NamedTuple{K}}) where {K}
    _tree_fold(|, false, _has_manifold, Val(K), geo.leaves)
end

function geometry(ps::NetworkParameters, rep::Representation = Lift())
    _tree_geometry(params(ps), rep)
end

## Point creation, copying, views and solution export

# Construct an owned manifold wrapper of the family of `Y` around `A`, normalizing view-backed storage
# (such as `SubArray`) without re-wrapping in `typeof(Y)`.
_wrap_manifold(::StiefelManifold, A::AbstractMatrix) = StiefelManifold(A)
_wrap_manifold(::GrassmannManifold, A::AbstractMatrix) = GrassmannManifold(A)
function _wrap_manifold(::SymplecticStiefelManifold, A::AbstractMatrix)
    SymplecticStiefelManifold(A)
end
_wrap_manifold(::BiorthogonalManifold, A::AbstractMatrix) = BiorthogonalManifold(A)

"""
    point(geo, x, rng::AbstractRNG = Random.default_rng())

Create an internal point representation for `x` under `geo`, copying storage so `x` is never
mutated. For [`GeometricOptimizers.LiftGeometry`](@ref) and [`GeometricOptimizers.SectionGeometry`](@ref),
`rng` is threaded into [`GlobalSection`](@ref) without perturbing `Random.default_rng()`.
"""
function point(::EuclideanGeometry, x::AbstractArray, ::AbstractRNG = Random.default_rng())
    c = _storage_coordinates(x)
    copyto!(similar(c), c)
end

function _lift_point(geo::LiftGeometry{MT, T}, Y, rng::AbstractRNG) where {MT, T}
    size(Y) == (geo.ws.N, geo.ws.n) || throw(DimensionMismatch(
        "point of size $(size(Y)) does not match geometry size $((geo.ws.N, geo.ws.n))"))
    Y_owned = _wrap_manifold(Y, copy(Y.A))
    if all(isfinite, Y_owned.A) && isfinite(_orthonormality_drift(geo.S, Y_owned.A))
        return GlobalSection(rng, Y_owned)
    end
    λ = fill!(similar(Y_owned.A, geo.ws.N, geo.ws.N - geo.ws.n), T(NaN))
    _global_section_unchecked(Y_owned, λ)
end

function point(geo::LiftGeometry{<:StiefelManifold, T}, Y::StiefelManifold{T},
        rng::AbstractRNG = Random.default_rng()) where {T}
    _lift_point(geo, Y, rng)
end
function point(geo::LiftGeometry{<:GrassmannManifold, T}, Y::GrassmannManifold{T},
        rng::AbstractRNG = Random.default_rng()) where {T}
    _lift_point(geo, Y, rng)
end

function _ambient_point(geo::AmbientGeometry, Y)
    size(Y) == size(geo.ws.Y_out) || throw(DimensionMismatch(
        "point of size $(size(Y)) does not match geometry size $(size(geo.ws.Y_out))"))
    _wrap_manifold(Y, copy(Y.A))
end

function point(geo::AmbientGeometry{<:StiefelManifold, T}, Y::StiefelManifold{T},
        ::AbstractRNG = Random.default_rng()) where {T}
    _ambient_point(geo, Y)
end
function point(geo::AmbientGeometry{<:GrassmannManifold, T}, Y::GrassmannManifold{T},
        ::AbstractRNG = Random.default_rng()) where {T}
    _ambient_point(geo, Y)
end

function point(geo::TreeGeometry{T, <:NamedTuple{K}}, x,
        rng::AbstractRNG = Random.default_rng()) where {T, K}
    nt = _check_tree_container(Val(K), x)
    _tree_map((gᵢ, xᵢ) -> point(gᵢ, xᵢ, rng), Val(K), geo.leaves, nt)
end

# Allocate an independent scratch point buffer of the exact same concrete type as `pt`, without
# drawing from the caller's `rng` or `Random.default_rng()`.
_alloc_point_like(::EuclideanGeometry, pt::AbstractArray) = similar(pt)
function _alloc_point_like(::AbstractLiftGeometry, pt::GlobalSection)
    Y_buf = _wrap_manifold(pt.Y, similar(pt.Y.A))
    copyto!(Y_buf.A, pt.Y.A)
    λ_buf = similar(pt.λ)
    copyto!(λ_buf, pt.λ)
    _global_section_unchecked(Y_buf, λ_buf)
end
function _alloc_point_like(::AmbientGeometry, pt::AmbientManifold)
    _wrap_manifold(pt, similar(pt.A))
end
function _alloc_point_like(geo::TreeGeometry{T, <:NamedTuple{K}}, pt::NamedTuple) where {
        T, K}
    _tree_map(_alloc_point_like, Val(K), geo.leaves, _align_nt(Val(K), pt))
end

# User-facing iterate view sharing storage with an internal point `pt`.
_point_view(geo::EuclideanGeometry, pt) = geo.view(pt)
_point_view(::AbstractLiftGeometry, pt::GlobalSection) = pt.Y
_point_view(::AmbientGeometry, pt) = pt
_leaf_point_view(sub_geo::TreeGeometry, sub_pt) = _point_view_nt(sub_geo, sub_pt)
_leaf_point_view(sub_geo, sub_pt) = _point_view(sub_geo, sub_pt)
function _point_view_nt(geo::TreeGeometry{T, <:NamedTuple{K}}, pt::NamedTuple) where {T, K}
    _tree_map(_leaf_point_view, Val(K), geo.leaves, _align_nt(Val(K), pt))
end
function _point_view(geo::TreeGeometry, pt::NamedTuple)
    NetworkParameters(_point_view_nt(geo, pt))
end

# Allocate a mutable Euclidean gradient buffer matching the user-facing iterate `x`. That of a packed
# leaf is a plain vector, which takes the derivative with respect to the storage.
function _euclidean_gradient(::EuclideanGeometry, x::AbstractArray)
    similar(_storage_coordinates(x))
end
function _euclidean_gradient(::Union{AbstractLiftGeometry, AmbientGeometry}, x::Manifold)
    similar(x.A)
end
function _leaf_euclidean_gradient(sub_geo::TreeGeometry, sub_x)
    _euclidean_gradient_nt(sub_geo, sub_x)
end
_leaf_euclidean_gradient(sub_geo, sub_x) = _euclidean_gradient(sub_geo, sub_x)
function _euclidean_gradient_nt(geo::TreeGeometry{T, <:NamedTuple{K}}, x) where {T, K}
    _tree_map(_leaf_euclidean_gradient, Val(K), geo.leaves, _check_tree_container(Val(K), x))
end
function _euclidean_gradient(geo::TreeGeometry, x::NetworkParameters)
    NetworkParameters(_euclidean_gradient_nt(geo, x))
end

# Copy a user-facing Euclidean gradient buffer `src` into `dest` under `geo`.
function _copy_euclidean!!(dest::AbstractArray,
        ::Union{EuclideanGeometry, AbstractLiftGeometry, AmbientGeometry},
        src::AbstractArray)
    (copyto!(dest, src); dest)
end
function _copy_euclidean!!(dest, geo::TreeGeometry{<:Any, <:NamedTuple{K}}, src) where {K}
    dest_nt = _check_tree_container(Val(K), dest)
    src_nt = _check_tree_container(Val(K), src)
    _tree_foreach(_copy_euclidean!!, Val(K), dest_nt, geo.leaves, src_nt)
    dest
end

function _section_valid(pt::GlobalSection{T}, d::T) where {T}
    all(isfinite, pt.λ) || return false
    orth = T(norm(pt.Y.A' * pt.λ))
    tol = max(T(32) * eps(T), min(T(0.1), d)) * max(one(T), T(norm(pt.Y.A)))
    isfinite(orth) && orth ≤ tol
end

# Refresh any `Lift` complement `pt.λ` invalidated by an external write to `state.x` and report
# per leaf whether the frame changed relative to `ref`. A section whose `Y` and `λ` both equal those of
# `ref` is unchanged, and its `λ` is not tested: the round-off that many steps leave in `λ` is no edit.
# Passing `ref = nothing` refreshes without comparing against a previous point.
function _refresh_point_changed!!(
        pt::AbstractArray, ::EuclideanGeometry, ::AbstractRNG, ref)
    false
end
function _refresh_point_changed!!(pt::Union{StiefelManifold, GrassmannManifold},
        ::AmbientGeometry, ::AbstractRNG, ref)
    ref === nothing && return false
    !(pt.A == ref.A)
end
function _refresh_point_changed!!(pt::GlobalSection{T}, geo::LiftGeometry{MT, T},
        rng::AbstractRNG, ref) where {MT, T}
    ref !== nothing && pt.Y.A == ref.Y.A && pt.λ == ref.λ && return false
    λ_changed = false
    if !isempty(pt.λ)
        d = all(isfinite, pt.Y.A) ? _orthonormality_drift(geo.S, pt.Y.A) : T(NaN)
        if isfinite(d)
            if !_section_valid(pt, d)
                copyto!(pt.λ, global_section(rng, pt.Y))
                λ_changed = true
            end
        else
            fill!(pt.λ, T(NaN))
            λ_changed = true
        end
    end
    ref !== nothing || λ_changed
end
function _refresh_point_changed!!(pt::NamedTuple, geo::TreeGeometry{T, <:NamedTuple{K}},
        rng::AbstractRNG, ref) where {T, K}
    pt_nt = _align_nt(Val(K), pt)
    if ref === nothing
        return _tree_map(
            (pᵢ, gᵢ) -> _refresh_point_changed!!(pᵢ, gᵢ, rng, nothing),
            Val(K), pt_nt, geo.leaves)
    end
    ref_nt = _align_nt(Val(K), ref)
    _tree_map(
        (pᵢ, gᵢ, rᵢ) -> _refresh_point_changed!!(pᵢ, gᵢ, rng, rᵢ),
        Val(K), pt_nt, geo.leaves, ref_nt)
end

# Refresh any `Lift` complement `pt.λ` when an external write to `state.x` invalidated it
# (e.g. inside `_reset_point!!`). No-op when `pt.λ` is already a valid orthogonal complement of
# `pt.Y`, or on vector and `Ambient` leaves.
function _refresh_point!!(pt, geo, rng::AbstractRNG)
    _refresh_point_changed!!(pt, geo, rng, nothing)
    pt
end

# Raise an `ArgumentError` for a user-facing iterate that is not near its manifold, where the geometry
# needs one that is.
_check_point(_, x) = nothing
function _check_point(geo::TreeGeometry{<:Any, <:NamedTuple{K}}, x) where {K}
    _tree_foreach(_check_point, Val(K), geo.leaves, _check_tree_container(Val(K), x))
end

# Reset an internal point `pt` from a new user-facing iterate `x` (used by `solve!(solver, x, p)`). `ref`
# is the `prev_pt` of the state, whose section a leaf with a `SectionGeometry` keeps where `x` equals it.
function _reset_point!!(
        pt::AbstractArray, ::EuclideanGeometry, x::AbstractArray, ::AbstractRNG, ref)
    (copyto!(pt, x); pt)
end
function _reset_point!!(pt::GlobalSection{T, <:StiefelManifold},
        geo::LiftGeometry{<:StiefelManifold, T}, x::StiefelManifold{T},
        rng::AbstractRNG, ref) where {T}
    copyto!(pt.Y.A, x.A)
    _refresh_point!!(pt, geo, rng)
end
function _reset_point!!(pt::GlobalSection{T, <:GrassmannManifold},
        geo::LiftGeometry{<:GrassmannManifold, T}, x::GrassmannManifold{T},
        rng::AbstractRNG, ref) where {T}
    copyto!(pt.Y.A, x.A)
    _refresh_point!!(pt, geo, rng)
end
function _reset_point!!(pt::StiefelManifold{T}, ::AmbientGeometry{<:StiefelManifold, T},
        x::StiefelManifold{T}, ::AbstractRNG, ref) where {T}
    copyto!(pt.A, x.A)
    pt
end
function _reset_point!!(
        pt::GrassmannManifold{T}, ::AmbientGeometry{<:GrassmannManifold, T},
        x::GrassmannManifold{T}, ::AbstractRNG, ref) where {T}
    copyto!(pt.A, x.A)
    pt
end
function _reset_point!!(pt::NamedTuple, geo::TreeGeometry{T, <:NamedTuple{K}}, x,
        rng::AbstractRNG, ref) where {T, K}
    pt_nt = _align_nt(Val(K), pt)
    nt = _check_tree_container(Val(K), x)
    refs = ref === nothing ? _tree_map(_ -> nothing, Val(K), pt_nt) : _align_nt(Val(K), ref)
    _tree_foreach((pᵢ, gᵢ, xᵢ, rᵢ) -> _reset_point!!(pᵢ, gᵢ, xᵢ, rng, rᵢ), Val(K), pt_nt,
        geo.leaves, nt, refs)
    pt
end

"""
    solution!!(out, geo, pt)

Write the user-facing iterate of internal point `pt` into `out` and return `out`.
"""
function solution!!(out::AbstractArray, ::EuclideanGeometry, pt::AbstractArray)
    out === pt || copyto!(out, pt)
    out
end
function solution!!(out::Manifold, ::AbstractLiftGeometry, pt::GlobalSection)
    out.A === pt.Y.A || copyto!(out.A, pt.Y.A)
    out
end
function solution!!(out::MT, ::AmbientGeometry, pt::MT) where {MT <: AmbientManifold}
    out.A === pt.A || copyto!(out.A, pt.A)
    out
end
function solution!!(out, geo::TreeGeometry{<:Any, <:NamedTuple{K}}, pt) where {K}
    out_nt = _check_tree_container(Val(K), out)
    pt_nt = _check_tree_container(Val(K), pt)
    _tree_foreach(solution!!, Val(K), out_nt, geo.leaves, pt_nt)
    out
end

"""
    copy_point!!(dest, geo, src)

Copy internal point `src` into `dest` under `geo` and return `dest`.
"""
function copy_point!!(dest::AbstractArray, ::EuclideanGeometry, src::AbstractArray)
    copyto!(dest, src)
    dest
end
function copy_point!!(dest::GlobalSection, ::AbstractLiftGeometry, src::GlobalSection)
    copyto!(dest.Y.A, src.Y.A)
    copyto!(dest.λ, src.λ)
    dest
end
function copy_point!!(dest::MT, ::AmbientGeometry, src::MT) where {MT <: AmbientManifold}
    copyto!(dest.A, src.A)
    dest
end
function copy_point!!(dest, geo::TreeGeometry{<:Any, <:NamedTuple{K}}, src) where {K}
    dest_nt = _check_tree_container(Val(K), dest)
    src_nt = _check_tree_container(Val(K), src)
    _tree_foreach(copy_point!!, Val(K), dest_nt, geo.leaves, src_nt)
    dest
end

## Tangent vector allocation and gradient validation

"""
    zero_vector(geo, x)

Allocate a zero tangent vector in `geo`'s representation on the backend of `x`.
"""
function zero_vector(::EuclideanGeometry{T}, x::AbstractArray) where {T}
    fill!(similar(_storage_coordinates(x)), zero(T))
end
function zero_vector(geo::AbstractLiftGeometry{MT, T}, x) where {MT, T}
    _lift_vector(_geo_backend(geo.S), MT, T, geo.ws.N, geo.ws.n)
end
function zero_vector(geo::AmbientGeometry{MT, T}, x) where {MT, T}
    N, n = size(geo.ws.Y_out)
    _backend_zeros(_geo_backend(geo.S), T, N, n)
end
function zero_vector(geo::TreeGeometry{T, <:NamedTuple{K}}, x) where {T, K}
    nt = _check_tree_container(Val(K), x)
    _tree_map(zero_vector, Val(K), geo.leaves, nt)
end

"""
    check_gradient(geo, x, G)

Validate that the Euclidean gradient `G` matches the iterate `x` under `geo` in type, shape/keys,
and backend. Throws `ArgumentError` or `DimensionMismatch` on a mismatch.
"""
function check_gradient(::EuclideanGeometry, x::AbstractArray, G)
    G isa AbstractArray || throw(ArgumentError(
        "expected an `AbstractArray` gradient matching $(typeof(x)), got $(typeof(G))"))
    size(G) == size(x) || throw(DimensionMismatch(
        "gradient has size $(size(G)), expected $(size(x))"))
    _check_same_backend_geo(x, G)
    nothing
end
_manifold_size(geo::AbstractLiftGeometry) = (geo.ws.N, geo.ws.n)
_manifold_size(geo::AmbientGeometry) = size(geo.ws.Y_out)

function check_gradient(geo::Union{AbstractLiftGeometry, AmbientGeometry}, x, G)
    expected = _manifold_size(geo)
    G isa AbstractMatrix || throw(ArgumentError(
        "expected an `AbstractMatrix` Euclidean gradient of size $(expected), got $(typeof(G))"))
    size(G) == expected || throw(DimensionMismatch(
        "gradient has size $(size(G)), expected $(expected)"))
    _check_same_backend_geo(geo.S, G)
    nothing
end
function check_gradient(geo::TreeGeometry{<:Any, <:NamedTuple{K}}, x, G) where {K}
    x_nt = _check_tree_container(Val(K), x)
    G_nt = _check_tree_container(Val(K), G)
    _tree_foreach(check_gradient, Val(K), geo.leaves, x_nt, G_nt)
    nothing
end

## Gradient representation, inner product, and underflow-free Riemannian norm

"""
    gradient_rep!!(ξ, geo, x, G)

Write the Riemannian gradient representation of the Euclidean gradient `G` at `x` into `ξ` under
`geo`, without mutating `G`, and return `ξ`.
"""
function gradient_rep!!(ξ::AbstractArray, geo::EuclideanGeometry, x::AbstractArray, G)
    check_gradient(geo, x, G)
    copyto!(ξ, G)
    ξ
end

function gradient_rep!!(ξ::LiftVector, geo::LiftGeometry{MT, T},
        x::GlobalSection, G) where {MT <: StiefelManifold, T}
    check_gradient(geo, x, G)
    rgrad!(geo.Δ, geo.S, x.Y, G)
    mul!(geo.S, x.Y.A', geo.Δ)
    _skew_from_matrix!(ξ.D.A, geo.S)
    isempty(ξ.D.B) || mul!(fill!(ξ.D.B, zero(T)), x.λ', geo.Δ)
    ξ
end

function gradient_rep!!(ξ::LiftVector, geo::LiftGeometry{MT, T},
        x::GlobalSection, G) where {MT <: GrassmannManifold, T}
    check_gradient(geo, x, G)
    rgrad!(geo.Δ, geo.S, x.Y, G)
    isempty(ξ.D.B) || mul!(fill!(ξ.D.B, zero(T)), x.λ', geo.Δ)
    ξ
end

function gradient_rep!!(ξ::AbstractMatrix, geo::AmbientGeometry{MT, T},
        x::StiefelManifold, G) where {MT, T}
    check_gradient(geo, x, G)
    if geo.metric isa CanonicalMetric
        rgrad!(ξ, geo.S, x, G)
    else
        mul!(geo.S, x.A', G)
        geo.ws.A .= (geo.S .+ geo.S') ./ 2
        copyto!(ξ, G)
        mul!(ξ, x.A, geo.ws.A, -one(T), one(T))
    end
    ξ
end

function gradient_rep!!(ξ::AbstractMatrix, geo::AmbientGeometry{MT, T},
        x::GrassmannManifold, G) where {MT, T}
    check_gradient(geo, x, G)
    rgrad!(ξ, geo.S, x, G)
    ξ
end

function gradient_rep!!(ξ, geo::TreeGeometry{<:Any, <:NamedTuple{K}}, x, G) where {K}
    ξ_nt = _check_tree_container(Val(K), ξ)
    x_nt = _check_tree_container(Val(K), x)
    G_nt = _check_tree_container(Val(K), G)
    _tree_foreach(gradient_rep!!, Val(K), ξ_nt, geo.leaves, x_nt, G_nt)
    ξ
end

"""
    inner(geo, x, ξ, η)

The Riemannian inner product at `x` of the tangent vectors `ξ` and `η` under `geo`. Evaluates the
metric bilinear form directly; off the Stiefel manifold (for example, at a scaled iterate with
`Y'Y ≄ I`), the canonical form can be negative.
"""
inner(::EuclideanGeometry{T}, x::AbstractArray, ξ, η) where {T} = T(dot(ξ, η))
function inner(::LiftGeometry{MT, T}, x, ξ::LiftVector, η::LiftVector) where {MT, T}
    T(dot(ξ.v, η.v))
end
function inner(geo::AmbientGeometry{MT, T}, x::StiefelManifold, ξ::AbstractMatrix,
        η::AbstractMatrix) where {MT, T}
    if geo.metric isa CanonicalMetric
        mul!(geo.S, x.A', ξ)
        if ξ === η
            val = T(dot(ξ, ξ) - dot(geo.S, geo.S) / 2)
        else
            mul!(geo.ws.A, x.A', η)
            val = T(dot(ξ, η) - dot(geo.S, geo.ws.A) / 2)
        end
        isfinite(val) && return val
        (all(isfinite, x.A) && all(isfinite, ξ) && (ξ === η || all(isfinite, η))) ||
            return T(NaN)
        mξ = T(maximum(abs, ξ))
        mη = ξ === η ? mξ : T(maximum(abs, η))
        (iszero(mξ) || iszero(mη)) && return zero(T)
        u = geo.ws.Y_out
        u .= ξ ./ mξ
        mul!(geo.S, x.A', u)
        if ξ === η
            c = T(dot(u, u)) - T(dot(geo.S, geo.S)) / 2
        else
            v = @view geo.ws.U_Ξ[:, 1:size(ξ, 2)]
            v .= η ./ mη
            mul!(geo.ws.A, x.A', v)
            c = T(dot(u, v)) - T(dot(geo.S, geo.ws.A)) / 2
        end
        iszero(c) && return zero(T)
        p = mξ * mη
        return isfinite(p) && !iszero(p) ? T(p * c) : T((mξ * c) * mη)
    end
    T(dot(ξ, η))
end
function inner(::AmbientGeometry{MT, T}, x::GrassmannManifold, ξ::AbstractMatrix,
        η::AbstractMatrix) where {MT, T}
    T(dot(ξ, η))
end
function inner(geo::TreeGeometry{T, <:NamedTuple{K}}, x, ξ, η) where {T, K}
    x_nt = _check_tree_container(Val(K), x)
    ξ_nt = _check_tree_container(Val(K), ξ)
    η_nt = _check_tree_container(Val(K), η)
    _tree_fold(+, zero(T), inner, Val(K), geo.leaves, x_nt, ξ_nt, η_nt)
end

"""
    riemannian_norm(geo, x, ξ)

The Riemannian norm ``\\sqrt{\\langle\\xi, \\xi\\rangle_x}`` under `geo`, computed without
intermediate squaring underflow or overflow. Returns `zero(T)` on a zero vector, clamps negative
off-manifold canonical-metric radicands to `zero(T)`, and returns `NaN`/`Inf` on a non-finite
input.

On a [`SymplecticStiefelManifold`](@ref) with its default metric, the norm is also `NaN` where the
Cholesky factorisation of ``U^T U`` fails, and where ``\\langle\\xi, \\xi\\rangle_x`` of a nonzero `ξ`
is not positive after rounding. Both happen at points whose condition number is near `1/√eps(T)` or
larger. A solve ends with
[`GeometricOptimizers.NONFINITE`](@ref) at such a norm of the gradient or of the step. This holds in
[`GeometricOptimizers.Lift`](@ref) and in [`GeometricOptimizers.Ambient`](@ref). The norm in a
[`CanonicalLikeMetric`](@ref) needs no factorisation. The gradient in it does, and is `NaN` where that
fails.
"""
riemannian_norm(::EuclideanGeometry{T}, x::AbstractArray, ξ) where {T} = T(norm(ξ))
riemannian_norm(::LiftGeometry{MT, T}, x, ξ::LiftVector) where {MT, T} = T(norm(ξ.v))
function riemannian_norm(geo::AmbientGeometry{MT, T}, x::StiefelManifold,
        ξ::AbstractMatrix) where {MT, T}
    n = T(norm(ξ))
    geo.metric isa EuclideanMetric && return n
    (iszero(n) || !isfinite(n)) && return n
    geo.vel .= ξ ./ n
    mul!(geo.S, x.A', geo.vel)
    s = T(dot(geo.S, geo.S))
    T(n * sqrt(max(zero(T), one(T) - s / 2)))
end
function riemannian_norm(::AmbientGeometry{MT, T}, x::GrassmannManifold,
        ξ::AbstractMatrix) where {MT, T}
    T(norm(ξ))
end
function riemannian_norm(geo::TreeGeometry{T, <:NamedTuple{K}}, x, ξ) where {T, K}
    x_nt = _check_tree_container(Val(K), x)
    ξ_nt = _check_tree_container(Val(K), ξ)
    _tree_fold((acc, r) -> T(hypot(acc, r)), zero(T), riemannian_norm, Val(K),
        geo.leaves, x_nt, ξ_nt)
end

_finite_gradient(::EuclideanGeometry, G::AbstractArray) = true
function _finite_gradient(::Union{AbstractLiftGeometry, AmbientGeometry}, G::AbstractMatrix)
    all(isfinite, G)
end
function _finite_gradient(geo::TreeGeometry{<:Any, <:NamedTuple{K}}, G) where {K}
    G_nt = _check_tree_container(Val(K), G)
    _tree_fold(&, true, _finite_gradient, Val(K), geo.leaves, G_nt)
end

# Riemannian gradient norm from a Euclidean gradient `G` at internal point `pt`, without
# overwriting `state.ξ`.
_riemannian_gradient_norm(geo::EuclideanGeometry, pt, G) = riemannian_norm(geo, pt, G)
function _riemannian_gradient_norm(
        geo::Union{AbstractLiftGeometry, AmbientGeometry, TreeGeometry}, pt, G)
    ξ_g = gradient_rep!!(geo.grad_tmp, geo, pt, G)
    _finite_gradient(geo, G) || return _geo_eltype(geo)(NaN)
    riemannian_norm(geo, pt, ξ_g)
end

## Retraction, transport, keeps_inner, slope, αmax

"""
    retract!!(y, geo, x, ξ, α)

Write the point reached from `x` along `α * ξ` under `geo` into `y`, and return `(y, step)`,
where `step` holds the factors read by [`GeometricOptimizers.transport!!`](@ref). On an
[`GeometricOptimizers.AmbientGeometry`](@ref), `step` references `geo`'s retraction scratch buffers
and remains valid until the next `retract!!` call on the same `geo`.

On a manifold, every entry of `y` is `NaN` where `x`, `α * ξ` or the matrix of its retraction is not
finite, and where the [`Cayley`](@ref) transform has a pole. In [`GeometricOptimizers.Ambient`](@ref)
the same holds where the product for the new point overflows in any entry.
"""
function retract!!(y::AbstractArray, ::EuclideanGeometry, x::AbstractArray, ξ, α)
    y .= x .+ α .* ξ
    (y, nothing)
end

function _checked_cayley_system!(ws::DirectCayleyWorkspace{T}, Y::AmbientManifold{T},
        Δ::AbstractMatrix{T}) where {T}
    _cayley_factors!(ws.U, ws.Vᵗ, ws.YᵀX, ws.A, Y, Δ)
    mul!(ws.M₂ₖ, ws.Vᵗ', ws.U, -one(T) / 2, zero(T))
    view(ws.M₂ₖ, LinearAlgebra.diagind(ws.M₂ₖ)) .+= one(T)
    if !(all(isfinite, Δ) && all(isfinite, Y.A) && all(isfinite, ws.M₂ₖ))
        return nothing
    end
    F = LinearAlgebra.lu!(ws.M₂ₖ; check = false)
    issuccess(F) ? F : nothing
end

# The factors `U` and `V` of the generator of the step `Δ` at `Y` in `ws`, and the small matrix `F` of
# its group element, which `_rotation_transport!` applies: the LU factorization of `𝕀 - VU/2` for
# `Cayley`, and `𝔄(VU)` in `scratch.𝔄X` for `Geodesic`. `nothing` where the step has no finite result.
function _checked_step_factor!(::Cayley, ws::DirectCayleyWorkspace, ::Nothing, Y, Δ)
    _checked_cayley_system!(ws, Y, Δ)
end
function _checked_step_factor!(retraction::Geodesic, ws::DirectCayleyWorkspace{T}, scratch,
        Y::Union{StiefelManifold{T}, SymplecticStiefelManifold{T}},
        Δ::AbstractMatrix{T}) where {T}
    _cayley_factors!(ws.U, ws.Vᵗ, ws.YᵀX, ws.A, Y, Δ)
    mul!(ws.M₂ₖ, ws.Vᵗ', ws.U)
    # A non-finite entry of `Y` or `Δ` reaches `VU`. The sum bounds every norm that `𝔄!` takes, and
    # `𝔄!` scales by `2^s ≤ 2‖VU‖/θ`, which has to be finite: otherwise the number of halvings has no
    # `Int`, or the scaled matrix is zero.
    (; algorithm) = retraction
    isfinite(2 * sum(abs, ws.M₂ₖ) / T(algorithm.θ)) || return nothing
    F = 𝔄!(scratch, ws.M₂ₖ, algorithm)
    all(isfinite, F) ? F : nothing
end

# A step factor that belongs to no step, for a failed step and for the type of `AmbientStep`.
function _placeholder_factor!(geo::AmbientGeometry{<:Any, T}) where {T}
    geo.retraction isa Geodesic && return geo.step_scratch.𝔄X
    fill!(geo.ws.M₂ₖ, zero(T))
    view(geo.ws.M₂ₖ, LinearAlgebra.diagind(geo.ws.M₂ₖ)) .= one(T)
    LinearAlgebra.lu!(geo.ws.M₂ₖ; check = false)
end

function retract!!(y::GlobalSection, geo::AbstractLiftGeometry{MT, T}, x::GlobalSection,
        ξ::LiftVector, α) where {MT, T}
    geo.scaled.v .= T(α) .* ξ.v
    if !(isfinite(α) && all(isfinite, geo.scaled.v) && all(isfinite, x.Y.A) &&
         all(isfinite, x.λ) && _retract_section!(y, geo, x))
        fill!(y.Y.A, T(NaN))
        fill!(y.λ, T(NaN))
    end
    (y, nothing)
end

# Move the point and the section of `x` by the retraction of `geo.scaled` into `y`, or return `false`
# where the matrix of the retraction is not finite.
function _retract_section!(y::GlobalSection, geo::AbstractLiftGeometry, x::GlobalSection)
    _checked_retraction_matrix!(geo.ws, geo.retraction, geo.scaled.D) || return false
    N, n, g = geo.ws.N, geo.ws.n, geo.ws.retracted
    @views _move_frame!(y.Y.A, y.λ, geo.ws, x.Y.A, x.λ, g[1:n, :], g[(n + 1):N, :])
    true
end

# The product `[Y λ][g₁; g₂]` into the blocks `Y₁` and `λ₁`, which have the sizes of `Y` and `λ`.
function _move_frame!(Y₁, λ₁, ws::RetractionWorkspace{T}, Y, λ, g₁, g₂) where {T}
    N, n = ws.N, ws.n
    @views begin
        mul!(ws.product, Y, g₁)
        mul!(ws.product, λ, g₂, one(T), one(T))
        Y₁ .= ws.product[:, 1:n]
        λ₁ .= ws.product[:, (n + 1):N]
    end
    nothing
end

function _ambient_retract!!(y, geo::AmbientGeometry{<:Any, T}, x, ξ::AbstractMatrix,
        α) where {T}
    geo.scaled .= T(α) .* ξ
    F = isfinite(α) ?
        _checked_step_factor!(geo.retraction, geo.ws, geo.step_scratch, x, geo.scaled) :
        nothing
    if F === nothing
        fill!(y.A, T(NaN))
        fill!(geo.ws.U, T(NaN))
        return (y, AmbientStep(geo.scaled, _placeholder_factor!(geo)))
    end
    # The new point is the group element of the step applied to `x`.
    _rotation_transport!(y.A, geo.ws, F, x.A)
    if !all(isfinite, y.A)
        fill!(y.A, T(NaN))
        fill!(geo.ws.U, T(NaN))
    end
    (y, AmbientStep(geo.scaled, F))
end

function retract!!(y::StiefelManifold{T}, geo::AmbientGeometry{<:StiefelManifold, T},
        x::StiefelManifold{T}, ξ::AbstractMatrix, α) where {T}
    _ambient_retract!!(y, geo, x, ξ, α)
end
function retract!!(y::GrassmannManifold{T}, geo::AmbientGeometry{<:GrassmannManifold, T},
        x::GrassmannManifold{T}, ξ::AbstractMatrix, α) where {T}
    _ambient_retract!!(y, geo, x, ξ, α)
end

function retract!!(y, geo::TreeGeometry{T, <:NamedTuple{K}}, x, ξ, α) where {T, K}
    y_nt = _check_tree_container(Val(K), y)
    x_nt = _check_tree_container(Val(K), x)
    ξ_nt = _check_tree_container(Val(K), ξ)
    step = _tree_map((yᵢ, gᵢ, xᵢ, ξᵢ) -> last(retract!!(yᵢ, gᵢ, xᵢ, ξᵢ, α)), Val(K),
        y_nt, geo.leaves, x_nt, ξ_nt)
    (y, step)
end

"""
    transport!!(η, geo, x, step, y)

Transport tangent vector `η` from `x` to `y` in place under `geo`, using `step` returned by the
most recent [`GeometricOptimizers.retract!!`](@ref) on `geo`, and return `η`.
"""
transport!!(η::AbstractArray, ::EuclideanGeometry, x, step, y) = η
transport!!(η::LiftVector, ::AbstractLiftGeometry, x, step, y) = η
function transport!!(η::AbstractMatrix, geo::AmbientGeometry, x, step::AmbientStep, y)
    if geo.transport isa RotationTransport
        _rotation_transport!(η, geo.ws, step.F, η)
    elseif geo.transport isa DifferentiatedCayleyTransport
        _differentiated_cayley_transport!(η, x, η, geo.ws, step.F)
    else
        _transport!(η, y, x, step.Δ, η, geo.transport, geo.ws)
    end
    η
end
function transport!!(η, geo::TreeGeometry{T, <:NamedTuple{K}}, x, step, y) where {T, K}
    η_nt = _check_tree_container(Val(K), η)
    x_nt = _check_tree_container(Val(K), x)
    step_nt = _check_tree_container(Val(K), step)
    y_nt = _check_tree_container(Val(K), y)
    _tree_foreach(transport!!, Val(K), η_nt, geo.leaves, x_nt, step_nt, y_nt)
    η
end

"""
    keeps_inner(geo)

Return `true` when [`GeometricOptimizers.transport!!`](@ref) under `geo` preserves
[`GeometricOptimizers.inner`](@ref), and `false` otherwise.
"""
keeps_inner(::EuclideanGeometry) = true
keeps_inner(::LiftGeometry) = true
keeps_inner(geo::AmbientGeometry) = geo.transport isa RotationTransport
function keeps_inner(geo::TreeGeometry{<:Any, <:NamedTuple{K}}) where {K}
    _tree_fold(&, true, keeps_inner, Val(K), geo.leaves)
end

"""
    slope(geo, x, ξ, α, y, G)

The derivative at `α` of the objective along the retraction curve ``\\alpha \\mapsto \\mathrm{retract}(x, \\alpha\\xi)``,
given the retracted point `y` and the Euclidean gradient `G` at `y`.
"""
slope(::EuclideanGeometry{T}, x::AbstractArray, ξ, α, y, G) where {T} = T(dot(G, ξ))

function slope(geo::AbstractLiftGeometry{MT, T}, x::GlobalSection, ξ::LiftVector, α,
        y::GlobalSection, G) where {MT, T}
    d = _derivative_rep!!(geo, y, G)
    (all(isfinite, G) && all(isfinite, y.Y.A) && all(isfinite, y.λ) &&
     all(isfinite, ξ.v) && isfinite(α)) || return T(NaN)
    if geo.retraction isa Geodesic || iszero(α)
        return T(dot(d.v, ξ.v))
    end
    _checked_differential!(geo.diff.D, geo.ws, geo.retraction, ξ.D, T(α)) || return T(NaN)
    all(isfinite, geo.diff.v) || return T(NaN)
    T(dot(d.v, geo.diff.v))
end

# The horizontal part of the differential of a retraction, or `false` at a pole of the Cayley transform.
function _checked_differential!(D, ws, ::Cayley, B, α)
    _checked_cayley_differential!(D, ws, B, α)
end
function _checked_differential!(D, ws, R::AbstractRetraction, B, α)
    retraction_differential!(D, ws, R, B, α)
    true
end

function slope(geo::AmbientGeometry{MT, T}, x, ξ::AbstractMatrix, α, y, G) where {MT, T}
    gradient_rep!!(geo.grad_tmp, geo, y, G)
    (all(isfinite, G) && all(isfinite, y.A) && all(isfinite, x.A) &&
     all(isfinite, ξ) && isfinite(α)) || return T(NaN)
    if iszero(α)
        return inner(geo, y, geo.grad_tmp, ξ)
    end
    geo.slope_scaled .= T(α) .* ξ
    F = _checked_step_factor!(
        geo.retraction, geo.slope_ws, geo.slope_scratch, x, geo.slope_scaled)
    F === nothing && return T(NaN)
    if geo.retraction isa Geodesic
        # The velocity of `exp(αW)Y` is `exp(αW)WY`, and `WY = ξ` for a tangent `ξ`.
        _rotation_transport!(geo.vel, geo.slope_ws, F, ξ)
    else
        _differentiated_cayley_transport!(geo.vel, x, ξ, geo.slope_ws, F)
    end
    all(isfinite, geo.vel) || return T(NaN)
    inner(geo, y, geo.grad_tmp, geo.vel)
end

function slope(geo::TreeGeometry{T, <:NamedTuple{K}}, x, ξ, α, y, G) where {T, K}
    x_nt = _check_tree_container(Val(K), x)
    ξ_nt = _check_tree_container(Val(K), ξ)
    y_nt = _check_tree_container(Val(K), y)
    G_nt = _check_tree_container(Val(K), G)
    _tree_fold(+, zero(T), (gᵢ, xᵢ, ξᵢ, yᵢ, Gᵢ) -> slope(gᵢ, xᵢ, ξᵢ, α, yᵢ, Gᵢ),
        Val(K), geo.leaves, x_nt, ξ_nt, y_nt, G_nt)
end

"""
    αmax(geo, x, ξ)

The largest step along `ξ` that the geometry at `x` allows: `Inf` on a vector space,
``c / \\|\\xi\\|`` on [`StiefelManifold`](@ref) and [`GrassmannManifold`](@ref),
``1 / \\rho(\\xi)`` on [`SymplecticStiefelManifold`](@ref) and [`BiorthogonalManifold`](@ref) with
``\\rho`` the spectral radius of the lift (`Inf` when the norm or the radius is zero or non-finite), and
the minimum across leaves on a parameter tree.

The length ``c`` is ``2\\pi`` for [`Cayley`](@ref) and ``\\pi/2`` for [`Geodesic`](@ref): a
geodesic on [`StiefelManifold`](@ref) or [`GrassmannManifold`](@ref) can return to its start — or
to the antipode, where an even objective agrees in value and slope — at a multiple of ``\\pi``, and
a line search would take that point for its best trial point.

The spectral radius of a nilpotent lift is zero in exact arithmetic. Where the lift is not triangular,
rounding can give a small nonzero radius and a large finite bound.
"""
αmax(::EuclideanGeometry{T}, x::AbstractArray, ξ) where {T} = T(Inf)

function αmax(geo::Union{LiftGeometry{MT, T}, AmbientGeometry{MT, T}}, x, ξ) where {MT, T}
    n = riemannian_norm(geo, x, ξ)
    (isfinite(n) && n > zero(n)) ? T(_step_length_bound(geo)) / n : T(Inf)
end

function _step_length_bound(geo::Union{LiftGeometry, AmbientGeometry})
    _step_length_bound(geo.retraction)
end
_step_length_bound(::AbstractRetraction) = 2π
_step_length_bound(::Geodesic) = π / 2

function αmax(geo::TreeGeometry{T, <:NamedTuple{K}}, x, ξ) where {T, K}
    x_nt = _check_tree_container(Val(K), x)
    ξ_nt = _check_tree_container(Val(K), ξ)
    _tree_fold(min, T(Inf), αmax, Val(K), geo.leaves, x_nt, ξ_nt)
end

## Drift and periodic re-orthonormalisation

"""
    drift(geo, x)

Distance of internal point `x` from its manifold constraint: `zero(T)` on a vector space,
``\\|Y^T Y - I\\|_F`` on [`StiefelManifold`](@ref) and [`GrassmannManifold`](@ref),
``\\|U^T \\mathbb{J} U - \\mathbb{J}\\|_F`` on [`SymplecticStiefelManifold`](@ref),
``\\|\\Psi^T \\Phi - I\\|_F`` on [`BiorthogonalManifold`](@ref), and the maximum across leaves on a
parameter tree.
"""
drift(::EuclideanGeometry{T}, x::AbstractArray) where {T} = zero(T)

function _orthonormality_drift(S::AbstractMatrix{T}, A::AbstractMatrix{T}) where {T}
    isempty(A) && return zero(T)
    m = maximum(abs, A)
    isfinite(m) || return T(m)
    if m > sqrt(floatmax(T) / T(size(A, 1))) / T(2)
        B = A ./ m
        mul!(S, B', B)
        inv_m = inv(m)
        view(S, LinearAlgebra.diagind(S)) .-= inv_m * inv_m
        return T(m * (m * T(norm(S))))
    end
    mul!(S, A', A)
    view(S, LinearAlgebra.diagind(S)) .-= one(T)
    T(norm(S))
end

drift(geo::LiftGeometry, x::GlobalSection) = _orthonormality_drift(geo.S, x.Y.A)
function drift(geo::AmbientGeometry, x::Union{StiefelManifold, GrassmannManifold})
    _orthonormality_drift(geo.S, x.A)
end

function drift(geo::TreeGeometry{T, <:NamedTuple{K}}, x) where {T, K}
    x_nt = _check_tree_container(Val(K), x)
    _tree_fold(max, zero(T), drift, Val(K), geo.leaves, x_nt)
end

"""
    reorthonormalize!!(pt, geo)

Project manifold leaves of internal point `pt` back onto their manifolds: a Stiefel or Grassmann leaf
with [`GeometricOptimizers._cholesky_qr2`](@ref), and a [`SymplecticStiefelManifold`](@ref) leaf with
the iteration of [`GeometricOptimizers.resymplectize!`](@ref). In [`GeometricOptimizers.Lift`](@ref),
the complement `λ` of the [`GlobalSection`](@ref) is projected too, after its part along `Y` is
removed. Returns `pt` on success, or `nothing` without mutating `pt` where the projection of any leaf
fails. There is no method for a [`BiorthogonalManifold`](@ref), and a solve refuses
`reorthonormalize_every > 0` there.
"""
reorthonormalize!!(pt::AbstractArray, ::EuclideanGeometry) = pt

function _reorthonormalize_plan(::LiftGeometry, pt::GlobalSection)
    Q = _cholesky_qr2(pt.Y.A)
    Q === nothing && return nothing
    isempty(pt.λ) && return (Q, pt.λ)
    λ1 = _cholesky_qr2(pt.λ - Q * (Q' * pt.λ))
    λ1 === nothing && return nothing
    λ2 = _cholesky_qr2(λ1 - Q * (Q' * λ1))
    λ2 === nothing && return nothing
    (Q, λ2)
end

function _reorthonormalize_plan(::AmbientGeometry,
        pt::Union{StiefelManifold, GrassmannManifold})
    _cholesky_qr2(pt.A)
end

@generated function _reorthonormalize_plan_nt(
        ::Val{K}, leaves::NamedTuple{K, GT}, pt::NamedTuple{K}) where {K, GT <: Tuple}
    stmts = Expr[]
    vars = Symbol[]
    for (i, k) in enumerate(K)
        qk = QuoteNode(k)
        v = Symbol(:p_, i)
        push!(vars, v)
        if fieldtype(GT, i) <: EuclideanGeometry
            push!(stmts, :($v = nothing))
        else
            push!(stmts,
                :($v = _reorthonormalize_plan(
                    getfield(leaves, $qk), getfield(pt, $qk))))
            push!(stmts, :($v === nothing && return nothing))
        end
    end
    push!(stmts, :(return NamedTuple{K}(($(vars...),))))
    Expr(:block, stmts...)
end

function _reorthonormalize_plan(geo::TreeGeometry{<:Any, <:NamedTuple{K}}, pt) where {K}
    _reorthonormalize_plan_nt(Val(K), geo.leaves, _check_tree_container(Val(K), pt))
end

_apply_reorthonormalize!!(pt, ::EuclideanGeometry, ::Nothing) = pt
function _apply_reorthonormalize!!(pt::GlobalSection, ::AbstractLiftGeometry, plan::Tuple)
    Q, λ2 = plan
    copyto!(pt.Y.A, Q)
    isempty(pt.λ) || copyto!(pt.λ, λ2)
    pt
end
function _apply_reorthonormalize!!(pt::AmbientManifold, ::AmbientGeometry, plan::AbstractMatrix)
    copyto!(pt.A, plan)
    pt
end
function _apply_reorthonormalize!!(pt, geo::TreeGeometry{<:Any, <:NamedTuple{K}},
        plan::NamedTuple{K}) where {K}
    pt_nt = _align_nt(Val(K), _tree_fields(pt))
    _tree_foreach(_apply_reorthonormalize!!, Val(K), pt_nt, geo.leaves, plan)
    pt
end

function reorthonormalize!!(
        pt, geo::Union{AbstractLiftGeometry, AmbientGeometry, TreeGeometry})
    plan = _reorthonormalize_plan(geo, pt)
    plan === nothing && return nothing
    _apply_reorthonormalize!!(pt, geo, plan)
end

## Vector algebra: axpby!!, scale!!, copy!!

function _axpby_array!(y::AbstractArray, a, x::AbstractArray, b)
    if iszero(b)
        if iszero(a)
            fill!(y, zero(eltype(y)))
        else
            y .= a .* x
        end
    elseif iszero(a)
        y .*= b
    else
        y .= a .* x .+ b .* y
    end
    y
end

"""
    axpby!!(y, geo, a, x, b)

Overwrite tangent vector `y` with `a * x + b * y` under `geo` and return `y`.
"""
function axpby!!(y::AbstractArray, ::Union{EuclideanGeometry, AmbientGeometry}, a,
        x::AbstractArray, b)
    _axpby_array!(y, a, x, b)
end
function axpby!!(y::LiftVector, ::AbstractLiftGeometry, a, x::LiftVector, b)
    _axpby_array!(y.v, a, x.v, b)
    y
end
function axpby!!(y, geo::TreeGeometry{<:Any, <:NamedTuple{K}}, a, x, b) where {K}
    y_nt = _check_tree_container(Val(K), y)
    x_nt = _check_tree_container(Val(K), x)
    _tree_foreach((yᵢ, gᵢ, xᵢ) -> axpby!!(yᵢ, gᵢ, a, xᵢ, b), Val(K), y_nt, geo.leaves, x_nt)
    y
end

"""
    scale!!(y, geo, a)

Scale tangent vector `y` in place by `a` under `geo` and return `y`.
"""
scale!!(y::AbstractArray, ::Union{EuclideanGeometry, AmbientGeometry}, a) = (y .*= a; y)
scale!!(y::LiftVector, ::AbstractLiftGeometry, a) = (y.v .*= a; y)
function scale!!(y, geo::TreeGeometry{<:Any, <:NamedTuple{K}}, a) where {K}
    y_nt = _check_tree_container(Val(K), y)
    _tree_foreach((yᵢ, gᵢ) -> scale!!(yᵢ, gᵢ, a), Val(K), y_nt, geo.leaves)
    y
end

"""
    copy!!(dest, geo, src)

Copy tangent vector `src` into `dest` under `geo` and return `dest`.
"""
function copy!!(dest::AbstractArray, ::Union{EuclideanGeometry, AmbientGeometry},
        src::AbstractArray)
    _copy_tangent!!(dest, src)
end
function copy!!(dest::LiftVector, ::AbstractLiftGeometry, src::LiftVector)
    _copy_tangent!!(dest, src)
end
function copy!!(dest, geo::TreeGeometry{<:Any, <:NamedTuple{K}}, src) where {K}
    dest_nt = _check_tree_container(Val(K), dest)
    src_nt = _check_tree_container(Val(K), src)
    _tree_foreach(copy!!, Val(K), dest_nt, geo.leaves, src_nt)
    dest
end
