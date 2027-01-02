# The `Ambient` representation on `SymplecticStiefelManifold` with a `JLArray`, against the host: a point
# and a leaf of a tree, with both retractions and every transport. The stand-in has an `lu!` and no
# Cholesky factorisation, so that one has to be taken on the host.

using GeometricOptimizers
using GeometricOptimizers: Ambient, geometry, inner, point, resymplectize!, riemannian_norm,
                           step!!
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using LinearAlgebra: norm
using NeuralNetworkParameters: NetworkParameters, params
using Random: Xoshiro
using Test

include("../helpers/eltypes.jl")
include("../helpers/jlarray_lu.jl")
include("../helpers/symplectic_points.jl")
include("../helpers/section_fixtures.jl")
include("../helpers/symplectic_ambient_fixtures.jl")

allowscalar(false)
on_device(x::Manifold) = typeof(x).name.wrapper(JLArray(x.A))
on_device(x::NetworkParameters) = NetworkParameters(map(on_device, params(x)))
on_device(x::NamedTuple) = map(on_device, x)
on_device(x::AbstractArray) = JLArray(x)

@testset "The norm of a `JLArray` at a small singular value, $T" for T in REAL_ELTYPES
    U, Δ, s = small_singular_value(T)
    V = on_device(U)
    geo = geometry(V, Ambient())
    r = riemannian_norm(geo, point(geo, V), on_device(Δ))
    @test r isa T && near(r / s, sqrt(2))
end

@testset "The inner product of a `JLArray` and the host, $T" for T in REAL_ELTYPES
    U = first(tree_start(T)).Sp
    ξ, η = (T.(randn(Xoshiro(seed), size(U)...)) for seed in 1:2)
    V = on_device(U)
    host = inner(geometry(U, Ambient()), U, ξ, η)
    device = inner(geometry(V, Ambient()), V, on_device(ξ), on_device(η))
    @test device isa T && near(device, host)
end

@testset "A `JLArray` and the host, $(nameof(typeof(R))), $T" for T in REAL_ELTYPES,
    R in RETRACTIONS

    x, p = tree_start(T)
    # the first method has the default search, which evaluates the slope at trials
    for transport in transports(R),
        method in (GradientMethod(; representation = Ambient(; retraction = R, transport)),
            methods_with(Ambient(; retraction = R, transport), T)...)

        # the tree calls the same kernels, so one transport covers it
        cases = ((DISTANCE, x.Sp, p.Sp), (TREE, x, p))
        for (prob, start, q) in (transport isa RotationTransport ? cases : cases[1:1])
            state_matrix(s) = s.state.x isa Manifold ? s.state.x.A : s.state.x.Sp.A
            host = init(prob, start, method, q)
            device = init(prob, on_device(start), method, on_device(q))
            for _ in 1:5
                a, b = step!!(host), step!!(device)
                @test a.code === b.code && near(b.gnorm, a.gnorm) &&
                      near(b.stepnorm, a.stepnorm)
            end
            @test state_matrix(device) isa JLArray{T, 2}
            @test near(Array(state_matrix(device)), state_matrix(host))
            @test norm(state_matrix(host) - x.Sp.A) > 1e-3
        end
    end
end

@testset "The canonical-like metric and the projection on a `JLArray`, $T" for T in REAL_ELTYPES
    _, p = tree_start(T)
    U = SymplecticStiefelManifold(drifted_matrix(Xoshiro(46), T, 8, 2, 0.3))
    V = on_device(U)
    G = p.Sp
    m = CanonicalLikeMetric(; ρ = 5)
    ξ = rgrad(U, G, m)
    η = rgrad(V, JLArray(G), m)
    @test η isa JLArray{T, 2} && near(Array(η), ξ)
    @test metric(V, η, η, m) isa T && near(metric(V, η, η, m), metric(U, ξ, ξ, m))
    @test near(metric(V, η, copy(η), m), metric(U, ξ, ξ, m))
    for R in RETRACTIONS, every in (0, 2),
        method in methods_with(Ambient(; retraction = R, metric = m), T)
        host = init(DISTANCE, U, method, G; reorthonormalize_every = every)
        device = init(DISTANCE, V, method, JLArray(G); reorthonormalize_every = every)
        for _ in 1:4
            a, b = step!!(host), step!!(device)
            @test a.code === b.code && near(b.gnorm, a.gnorm) &&
                  near(b.stepnorm, a.stepnorm)
        end
        @test device.state.x.A isa JLArray{T, 2}
        @test near(Array(device.state.x.A), host.state.x.A)
        @test dense_drift(Array(device.state.x.A)) < 1e-4 || every == 0
    end
    @test resymplectize!(V) === V && V.A isa JLArray{T, 2}
    @test near(Array(V.A), resymplectize!(U).A) && dense_drift(U.A) ≤ 64 * eps(T)
end
