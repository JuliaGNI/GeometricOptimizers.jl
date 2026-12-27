# `MomentumMethod` and `LBFGS`, each written once over the operations of `geometry.jl`. This file names
# no representation, no geometry type and no storage of a tangent vector; `checks.jl bodies` holds
# that.

# Both states own the point `x` of the step and a second point `y`, which the retraction writes, and
# a step swaps the two.

"""
    MomentumRun

The state of [`step!!`](@ref) for `MomentumMethod`: the momentum `p` is a tangent vector at `x`.
"""
mutable struct MomentumRun{M, G, P, V}
    const method::M
    const geo::G
    x::P
    y::P
    const g::V
    const p::V
end

function init(method::MomentumMethod, rep, Y::StiefelManifold{T}) where {T}
    geo = geometry(rep, Y)
    MomentumRun(GO.change_precision(T, method), geo, point(geo, Y), point(geo, Y),
        zero_vector(geo), zero_vector(geo))
end

"""
    step!!(Y, run, G, η)

One step of `run` from its point, for the Euclidean gradient `G` at that point and the step size
`η`. The new point is written into `Y`, which is returned.
"""
function step!!(Y, run::MomentumRun, G, η)
    GO._check_shape(Y, G)
    (; method, geo, x, y, g, p) = run
    check_gradient(geo, G)
    gradient_rep!!(geo, g, x, G)
    axpby!!(true, g, method.α, p)
    step = retract!!(geo, y, x, p, -η)
    transport!!(geo, p, x, step, y)
    run.x, run.y = y, x
    solution!!(Y, y)
end

"""
    LBFGSRun

The state of [`step!!`](@ref) for `LBFGS`: the pairs `S`, `D` in a ring whose newest entry is
`newest`, the last step `s` and the last gradient `ḡ`, all tangent vectors at `x`.
"""
mutable struct LBFGSRun{T, M, G, P, V}
    const method::M
    const geo::G
    x::P
    y::P
    const g::V
    const ḡ::V
    const s::V
    const q::V
    const S::Vector{V}
    const D::Vector{V}
    const ρ::Vector{T}
    const a::Vector{T}
    θ::T
    newest::Int
    npairs::Int
    moved::Bool
end

function init(method::LBFGS, rep, Y::StiefelManifold{T}) where {T}
    geo = geometry(rep, Y)
    keeps_inner(geo) ||
        throw(ArgumentError("LBFGS stores 1/⟨s, d⟩ of each pair and needs a transport that keeps " *
                            "the inner product"))
    m = method.memory
    vector() = zero_vector(geo)
    LBFGSRun(
        method, geo, point(geo, Y), point(geo, Y), vector(), vector(), vector(), vector(),
        [vector() for _ in 1:m], [vector() for _ in 1:m], zeros(T, m), zeros(T, m), one(T),
        0, 0, false)
end

function step!!(Y, run::LBFGSRun, G, η)
    GO._check_shape(Y, G)
    (; geo, x, y, g, ḡ, s, q) = run
    check_gradient(geo, G)
    gradient_rep!!(geo, g, x, G)
    run.moved && _store_pair!(run)
    copy!!(ḡ, g)
    _two_loop!(run)
    # `q = Hg` descends along `-q`; otherwise the step is the steepest descent
    inner(geo, x, g, q) > 0 || copy!!(q, g)
    step = retract!!(geo, y, x, q, -η)
    axpby!!(-η, q, false, s)
    transport!!(geo, s, x, step, y)
    transport!!(geo, ḡ, x, step, y)
    for j in 1:(run.npairs)
        transport!!(geo, run.S[j], x, step, y)
        transport!!(geo, run.D[j], x, step, y)
    end
    run.x, run.y = y, x
    run.moved = true
    solution!!(Y, y)
end

# The pair `(s, g - ḡ)` over the oldest one, where its curvature is usable; `ḡ` holds `g - ḡ`
# afterwards.
function _store_pair!(run::LBFGSRun{T}) where {T}
    (; geo, x, g, ḡ, s, S, D, ρ) = run
    d = axpby!!(true, g, -one(T), ḡ)
    sd, ss, dd = inner(geo, x, s, d), inner(geo, x, s, s), inner(geo, x, d, d)
    sd > T(CURVATURE_TOLERANCE) * sqrt(ss) * sqrt(dd) || return run
    j = mod1(run.newest + 1, length(S))
    copy!!(S[j], s)
    copy!!(D[j], d)
    ρ[j] = inv(sd)
    run.newest = j
    run.npairs = min(run.npairs + 1, length(S))
    run.method.initial === :scaled && (run.θ = sd / dd)
    run
end

# `q ← Hg` by the two-loop recursion, with `H₀ = θ` in the metric.
function _two_loop!(run::LBFGSRun{T}) where {T}
    (; geo, x, g, q, S, D, ρ, a) = run
    copy!!(q, g)
    for i in 0:(run.npairs - 1)
        j = mod1(run.newest - i, length(S))
        a[j] = ρ[j] * inner(geo, x, S[j], q)
        axpby!!(-a[j], D[j], true, q)
    end
    scale!!(run.θ, q)
    for i in (run.npairs - 1):-1:0
        j = mod1(run.newest - i, length(S))
        axpby!!(a[j] - ρ[j] * inner(geo, x, D[j], q), S[j], true, q)
    end
    q
end

"""
    restart!!(run, x)

Put `run` back to its start at the point `x`, which has the form of `point(run.geo, Y)`.
"""
function restart!!(run::MomentumRun, x)
    copy_point!!(run.x, x)
    scale!!(false, run.p)
    run
end

function restart!!(run::LBFGSRun{T}, x) where {T}
    copy_point!!(run.x, x)
    run.newest, run.npairs, run.moved, run.θ = 0, 0, false, one(T)
    run
end

copy_point!!(y, x) = (copyto!(y, x); y)
