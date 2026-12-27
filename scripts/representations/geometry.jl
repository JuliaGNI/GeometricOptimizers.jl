# The interface that a method sees, and its two implementations on `StiefelManifold`.
#
# | operation                          | meaning                                                      |
# |:-----------------------------------|:-------------------------------------------------------------|
# | `geometry(rep, Y)`                 | the buffers of a representation at points of the shape of `Y` |
# | `point(geo, Y)`                    | the point `Y` in the form the representation steps            |
# | `solution!!(Y, x)`                 | the point `x` written into `Y`                                |
# | `zero_vector(geo)`                 | a zero tangent vector                                         |
# | `check_gradient(geo, G)`           | refuse a gradient that the representation cannot take         |
# | `gradient_rep!!(geo, ξ, x, G)`     | the Euclidean gradient `G` as a tangent vector at `x`         |
# | `inner(geo, x, ξ, η)`              | the metric at `x`                                             |
# | `retract!!(geo, y, x, ξ, α)`       | `y`, the point reached from `x` along `αξ`; returns the step  |
# | `transport!!(geo, ξ, x, step, y)`  | `ξ` at `x` carried to `y` along the step, in place            |
# | `keeps_inner(geo)`                 | whether `transport!!` keeps `inner`                           |
# | `slope(geo, x, ξ, α, y, G)`        | the derivative of `f` along the retraction at `α`             |
# | `αmax(geo, x, ξ)`                  | the geometric bound of the step                               |
# | `drift(geo, x)`                    | the distance from the constraint set                          |
# | `axpby!!(a, ξ, b, η)`              | `η ← aξ + bη`                                                 |
# | `scale!!(b, η)`                    | `η ← bη`                                                      |
# | `copy!!(η, ξ)`                     | `η ← ξ`                                                       |

abstract type Representation end

"""
    Lift()

A tangent vector is an element of the horizontal part of the Lie algebra, taken at a global section
that is an `N × N` matrix. The transport along a step moves the section and leaves the coordinates.
"""
struct Lift <: Representation end

@doc raw"""
    RotationTransport()

The transport ``\Xi \mapsto \mathrm{Cay}(W(\Delta))\,\Xi`` along the Cayley step ``\Delta``, with the
generator ``W`` of `cayley_direct!`.

It applies to a tangent vector the orthogonal matrix that the retraction applies to the point, so it
keeps the canonical and the Euclidean inner product. It is the transport of [`Lift`](@ref): for a
section ``\Lambda`` at ``Y`` and the lift ``B`` of ``\Delta``,
``\mathrm{Cay}(W) = \Lambda\,\mathrm{Cay}(B)\,\Lambda^{-1}``, and the vector ``\Lambda P E`` goes to
``(\Lambda\,\mathrm{Cay}(B)) P E``, which has the coordinates ``P`` at the transported section.
"""
struct RotationTransport <: AbstractVectorTransport end

"""
    Ambient(; metric = CanonicalMetric(), transport = RotationTransport())

A tangent vector is an `N × n` matrix, and no `N × N` matrix is stored.
"""
struct Ambient{MT <: StiefelMetric, TT <: AbstractVectorTransport} <: Representation
    metric::MT
    transport::TT
end

function Ambient(; metric = CanonicalMetric(), transport = RotationTransport())
    Ambient(metric, transport)
end

# The linear algebra of a tangent vector runs on one array, whatever the representation.
storage(ξ::AbstractMatrix) = ξ

axpby!!(a, ξ, b, η) = (storage(η) .= a .* storage(ξ) .+ b .* storage(η); η)
scale!!(b, η) = (storage(η) .*= b; η)
copy!!(η, ξ) = (copyto!(storage(η), storage(ξ)); η)

# 2π / ‖ξ‖ in the norm of `inner`. With the canonical metric it is `step_αmax(1, B)` for the lift `B`
# of `ξ`.
function αmax(geo, x, ξ)
    n = sqrt(inner(geo, x, ξ, ξ))
    isfinite(n) && n > 0 ? 2 * oftype(n, π) / n : oftype(n, Inf)
end

# --- the lift at a global section ------------------------------------------------------------------

"""
    LiftVector(backend, T, N, n)

A lift whose two blocks are views of one flat vector `v`. A method combines and pairs `v`, which is
one broadcast and one `dot`, and the retraction reads the blocks through `B`.
"""
struct LiftVector{T, VT <: AbstractVector{T}, BT <: StiefelLieAlgHorMatrix{T}}
    v::VT
    B::BT
end

function LiftVector(backend, ::Type{T}, N, n) where {T}
    v = KernelAbstractions.zeros(backend, T, n * (n - 1) ÷ 2 + (N - n) * n)
    LiftVector(v, StiefelLieAlgHorMatrix(v, N, n))
end

storage(ξ::LiftVector) = ξ.v

# The host method of `_dense_skew!` takes a packed `Vector`; the `A` block here is a view of one, and
# without this method it runs a kernel whose launch allocates.
function GO._dense_skew!(C::Matrix{T}, A::SkewSymMatrix{T, <:SubArray{T, 1, Vector{T}}},
        ::AbstractMatrix) where {T}
    C .= A
end

struct LiftGeometry{T, AT <: AbstractMatrix{T}, VT <: LiftVector{T}}
    workspace::RetractionWorkspace{T, AT}
    # the Riemannian gradient and the `n × n` product it is formed from
    Δ::AT
    GᵀY::AT
    # `αξ` in the retraction, and the velocity of the curve and the gradient in `slope`
    αξ::VT
    velocity::VT
    gradient::VT
end

function geometry(::Lift, Y::StiefelManifold{T}) where {T}
    N, n = size(Y)
    vector() = LiftVector(get_backend(Y.A), T, N, n)
    LiftGeometry(RetractionWorkspace(Y, Cayley()), similar(Y.A), similar(Y.A, n, n),
        vector(), vector(), vector())
end

point(::LiftGeometry, Y::StiefelManifold) = GlobalSection(Y)
solution!!(Y::StiefelManifold, x::GlobalSection) = (copyto!(Y.A, x.Y.A); Y)
function zero_vector(geo::LiftGeometry{T}) where {T}
    LiftVector(get_backend(geo.Δ), T, size(geo.Δ)...)
end

check_gradient(::LiftGeometry, G) = nothing

function gradient_rep!!(geo::LiftGeometry, ξ, x, G)
    GO.rgrad!(geo.Δ, geo.GᵀY, x.Y, G)
    GO.global_rep!(ξ.B, x, geo.Δ)
    ξ
end

# The inner product of the free entries is the canonical metric.
inner(::LiftGeometry, x, ξ, η) = dot(ξ.v, η.v)

function retract!!(geo::LiftGeometry, y, x, ξ, α)
    geo.αξ.v .= α .* ξ.v
    GO._update_section!(geo.workspace, y, x, geo.αξ.B, Cayley())
    nothing
end

transport!!(::LiftGeometry, ξ, x, step, y) = ξ
keeps_inner(::LiftGeometry) = true

function slope(geo::LiftGeometry, x, ξ, α, y, G)
    GO.retraction_differential!(geo.velocity.B, geo.workspace, Cayley(), ξ.B, α)
    inner(geo, y, gradient_rep!!(geo, geo.gradient, y, G), geo.velocity)
end

drift(::LiftGeometry, x) = norm(x.Y.A' * x.Y.A - I)

# --- the ambient tangent space ---------------------------------------------------------------------

struct AmbientGeometry{T, AT <: AbstractMatrix{T}, MT <: StiefelMetric,
    TT <: AbstractVectorTransport}
    metric::MT
    transport::TT
    workspace::DirectCayleyWorkspace{T, AT}
    # `αξ`, which a transport reads after the retraction, and the velocity of the curve in `slope`
    αξ::AT
    velocity::AT
    # the two `n × n` products of the canonical metric
    Yᵀξ::AT
    Yᵀη::AT
end

function geometry(rep::Ambient, Y::StiefelManifold)
    n = size(Y, 2)
    AmbientGeometry(rep.metric, rep.transport, DirectCayleyWorkspace(Y), similar(Y.A),
        similar(Y.A), similar(Y.A, n, n), similar(Y.A, n, n))
end

point(::AmbientGeometry, Y::StiefelManifold) = StiefelManifold(copy(Y.A))
solution!!(Y::StiefelManifold, x::StiefelManifold) = (copyto!(Y.A, x.A); Y)
zero_vector(geo::AmbientGeometry) = zero(geo.αξ)

# As the present `DirectMomentum`: a non-finite entry would enter the stored vectors.
function check_gradient(::AmbientGeometry, G)
    mapreduce(isfinite, &, G; init = true) ||
        throw(ArgumentError("the gradient has an entry that is not finite"))
    nothing
end

function gradient_rep!!(geo::AmbientGeometry, ξ, x, G)
    GO._direct_rgrad!(ξ, x, G, geo.metric, geo.workspace)
    ξ
end

inner(geo::AmbientGeometry, x, ξ, η) = _inner(geo.metric, geo, x, ξ, η)
_inner(::EuclideanMetric, geo, x, ξ, η) = dot(ξ, η)
function _inner(::CanonicalMetric, geo, x, ξ, η)
    mul!(geo.Yᵀξ, x.A', ξ)
    mul!(geo.Yᵀη, x.A', η)
    dot(ξ, η) - dot(geo.Yᵀξ, geo.Yᵀη) / 2
end

# The steps of `cayley_direct!`, which returns the point and not the factorisation that
# `RotationTransport` needs.
function retract!!(geo::AmbientGeometry{T}, y, x, ξ, α) where {T}
    ws = geo.workspace
    geo.αξ .= α .* ξ
    F = GO._cayley_system!(ws, x.A, geo.αξ)
    mul!(ws.VY, ws.Vᵗ', x.A)
    ldiv!(F, ws.VY)
    copyto!(y.A, x.A)
    mul!(y.A, ws.U, ws.VY, one(T), one(T))
    F
end

function transport!!(geo::AmbientGeometry, ξ, x, step, y)
    _transport!!(geo.transport, geo, ξ, x, step, y)
end

function _transport!!(::RotationTransport, geo::AmbientGeometry{T}, ξ, x, step, y) where {T}
    ws = geo.workspace
    mul!(ws.VY, ws.Vᵗ', ξ)
    ldiv!(step, ws.VY)
    mul!(ξ, ws.U, ws.VY, one(T), one(T))
end

function _transport!!(transport::AbstractVectorTransport, geo, ξ, x, step, y)
    GO._transport!(ξ, y, x, geo.αξ, ξ, transport, geo.workspace)
end

keeps_inner(geo::AmbientGeometry) = keeps_inner(geo.transport)
keeps_inner(::AbstractVectorTransport) = false
keeps_inner(::RotationTransport) = true

# The velocity of `α ↦ retract(x, αξ)` is the differentiated Cayley transport of `ξ`.
function slope(geo::AmbientGeometry, x, ξ, α, y, G)
    geo.αξ .= α .* ξ
    GO._transport!(geo.velocity, y, x, geo.αξ, ξ, DifferentiatedCayleyTransport(),
        geo.workspace)
    dot(G, geo.velocity)
end

drift(::AmbientGeometry, x) = norm(x.A' * x.A - I)
