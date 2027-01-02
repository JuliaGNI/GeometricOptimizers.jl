# Solves and training steps on `SymplecticStiefelManifold` and `BiorthogonalManifold` with the
# first-order methods of the solve core, as a start and as leaves of a parameter tree.

using CommonSolve: CommonSolve
using GeometricOptimizers
using GeometricOptimizers: Ambient, AmbientGeometry, EuclideanGeometry, Lift, MAXITERS,
                           NONFINITE, ProjectedSkew, SUCCESS, SectionGeometry,
                           epoch_number, evaluate!!, export_state, geometry,
                           import_state!!, point, reorthonormalize!!, riemannian_norm,
                           step!!, αmax
using GeometricOptimizers.GeometricSolvers: Static
using LinearAlgebra: Diagonal, I, norm, qr
using NeuralNetworkParameters: NetworkParameters, params
using Test

include("../helpers/eltypes.jl")
include("../helpers/symplectic_points.jl")
include("../helpers/section_fixtures.jl")

# The message of the `ArgumentError` of `f`, or "accepted".
function refusal(f)
    try
        f()
        "accepted"
    catch e
        e isa ArgumentError ? e.msg : rethrow()
    end
end
# A problem that counts the calls of its objective and of its gradient.
function counted(prob)
    calls = Ref(0)
    calls,
    OptimizationProblem((x, p) -> (calls[] += 1; prob.f(x, p));
        gradient = (g, x, p) -> (calls[] += 1; prob.gradient(g, x, p)))
end

@testset "One and two steps in closed form, $T" for T in REAL_ELTYPES
    S = Static(0.01)
    for (method, steps, symplectic, biorthogonal) in (
        (GradientMethod(; linesearch = S), 1, -0.2 / 0.9997, 1.96506099),
        (MomentumMethod(; α = 0.5, linesearch = S), 2, -0.50109044, 1.91291025),
        (Adam(; δ = 0, linesearch = S), 1, -0.04 / (1 - 2.5e-5), 1.95034702),
        (ScalarMomentAdam(; δ = 0, linesearch = S, representation = Lift()), 1,
        -0.04472203, 1.98130915))
        for ((Y, G), expected) in zip(fixtures(T), (symplectic, biorthogonal))
            x, status = solve(LINEAR, Y, method, G; max_iterations = steps)
            @test typeof(x) === typeof(Y)
            @test status.f isa T && near8(status.f, expected)
            @test status.code === MAXITERS && status.iterations == steps
            # one value and one gradient at the start, and one of each per step
            @test status.f_calls == status.g_calls == steps + 1
        end
    end
    (U, G), (Y, H) = fixtures(T)
    _, status = solve(LINEAR, U, GradientMethod(; linesearch = S), G; max_iterations = 1)
    @test near(status.stepnorm, 0.01 * sqrt(20))
    _, status = solve(LINEAR, Y, GradientMethod(; linesearch = S), H; max_iterations = 1)
    @test near(status.stepnorm, 0.01 * sqrt(3.5))
end

@testset "A long step stops at the bound, $T" for T in REAL_ELTYPES
    S = Static(10.0)
    for (method, bounds, values) in (
        (GradientMethod(; linesearch = S), (1 / sqrt(12), 6 / (1 + sqrt(2))),
        (-7.69800359, -4.21803066)),
        (Adam(; δ = 0, linesearch = S), (1, (sqrt(5) - 1) / 2), (-16 / 3, -0.23168277)))
        for ((Y, G), α, f) in zip(fixtures(T), bounds, values)
            (; geo, pt, ξ) = prepared(LINEAR, Y, method, G).state
            @test near(αmax(geo, pt, ξ), α)
            _, status = solve(LINEAR, Y, method, G; max_iterations = 1)
            @test near8(status.f, f)
        end
    end
end

@testset "One-element and empty points, $T" for T in REAL_ELTYPES
    Y = BiorthogonalManifold(T[2 1 / 2])
    G = T[3 5]
    s = prepared(LINEAR, Y, GradientMethod(), G)
    d = GeometricOptimizers._derivative_rep!!(s.state.geo, s.state.pt, G)
    @test near(d.v, [2 * 3 - 5 / 2])
    @test near(s.state.ξ.v, -[(2 * 3 - 5 / 2) / 4.25])
    for MT in (SymplecticStiefelManifold, BiorthogonalManifold),
        dims in ((0, 0), (MT === BiorthogonalManifold ? 3 : 4, 0))

        for method in (GradientMethod(), MomentumMethod(), Adam(), ScalarMomentAdam())
            E = zeros(T, dims...)
            x, status = solve(DISTANCE, MT(E), method, E)
            @test status.code === SUCCESS && status.iterations == 0
            @test x.A isa Matrix{T} && size(x.A) == dims
        end
    end
end

# The gradient method first and `Adam` last.
const PATH_METHODS = (
    GradientMethod(; linesearch = Static(1e-2)),
    MomentumMethod(; α = 0.5, linesearch = Static(1e-2)),
    ScalarMomentAdam(; linesearch = Static(1e-2)),
    Adam(; linesearch = Static(1e-2)))

# Put the completion `λ` into the point of a solver, as the state holds it after `init`.
function set_section!(pt, prev_pt, λ)
    copyto!(pt.λ, λ)
    copyto!(prev_pt.λ, λ)
end
# The section `λ` after the group element `h` of condition number 32 that fixes the point.
function other_section(::SymplecticStiefelManifold, λ)
    m = size(λ, 2) ÷ 2
    Q = orthosymplectic_point(Xoshiro(51), Float64, 2m, 2m).A
    D = Diagonal(vcat(fill(sqrt(32), m), fill(1 / sqrt(32), m)))
    λ * (Q * D)
end
function other_section(::BiorthogonalManifold, λ)
    m = size(λ, 2) ÷ 2
    Q = Matrix(qr(randn(Xoshiro(52), m, m)).Q)
    D = Diagonal(range(1, 32; length = m))
    hcat(λ[:, 1:m] * (Q * D), λ[:, (m + 1):end] * (Q * inv(D)))
end

@testset "The dependence of a path on the section, $T" for T in REAL_ELTYPES
    rng = Xoshiro(53)
    for Y in (symplectic_draw(rng, T, 8, 2), biorthogonal_draw(rng, T, 5, 4)),
        method in PATH_METHODS

        C = T.(randn(rng, size(Y)...))
        a = init(DISTANCE, Y, method, C; rng = Xoshiro(54))
        b = init(DISTANCE, Y, method, C; rng = Xoshiro(54))
        set_section!(b.state.pt, b.state.prev_pt, other_section(Y, Float64.(a.state.pt.λ)))
        distance = zero(T)
        for _ in 1:15
            sa, sb = step!!(a), step!!(b)
            distance = max(distance, norm(a.state.x.A - b.state.x.A))
            if !(method isa Adam)
                @test near(a.state.x.A, b.state.x.A)
                @test near(sa.gnorm, sb.gnorm) && near(sa.stepnorm, sb.stepnorm)
            end
        end
        method isa Adam && @test distance > 0.1
    end
end

@testset "`step!!(solver, p)` keeps the section and the moments, $T" for T in REAL_ELTYPES
    rng = Xoshiro(55)
    for Y in (symplectic_draw(rng, T, 6, 2), biorthogonal_draw(rng, T, 6, 4)),
        method in (first(PATH_METHODS), last(PATH_METHODS))

        C = T.(randn(rng, size(Y)...))
        draws = Xoshiro(56)
        a = init(DISTANCE, Y, method, C; rng = draws)
        b = init(DISTANCE, Y, method, C; rng = Xoshiro(56))
        after_init = copy(draws)
        for _ in 1:300
            step!!(a, C)
            step!!(b)
        end
        @test a.state.x.A == b.state.x.A
        @test a.state.pt.λ == b.state.pt.λ
        @test draws == after_init
        @test a.state.x.A != Y.A
        method isa Adam && @test a.state.method_state.t == 300
        # an edit takes a new section, and a repeated call keeps it
        a.state.x.A .= Y.A
        λ = copy(a.state.pt.λ)
        step!!(a, C)
        @test a.state.pt.λ != λ
        method isa Adam && @test a.state.method_state.t == 1
        # so does an edit of the section alone
        a.state.pt.λ .*= 2
        doubled = copy(a.state.pt.λ)
        evaluate!!(a)
        @test a.state.pt.λ != doubled
        method isa Adam && @test a.state.method_state.t == 0
    end
end

@testset "`solve!(solver, x, p)` and the section, $T" for T in REAL_ELTYPES
    rng = Xoshiro(57)
    for Y in (symplectic_draw(rng, T, 6, 2), biorthogonal_draw(rng, T, 6, 4))
        C = T.(randn(rng, size(Y)...))
        draws = Xoshiro(58)
        s = init(DISTANCE, Y, GradientMethod(; linesearch = Static(1e-2)), C;
            rng = draws, max_iterations = 3)
        solve!(s)
        after = copy(draws)
        # the iterate itself keeps its section
        x = typeof(Y)(copy(s.state.x.A))
        t = init(DISTANCE, Y, GradientMethod(; linesearch = Static(1e-2)), C;
            rng = Xoshiro(58), max_iterations = 3)
        solve!(t)
        @test solve!(s, x, C)[1] === x
        solve!(t)
        @test x.A == s.state.x.A == t.state.x.A && s.state.pt.λ == t.state.pt.λ
        @test draws == after
        # another point takes a new one, also where the caller wrote it into the iterate before
        for write_first in (false, true)
            write_first && copyto!(s.state.x.A, Y.A)
            solve!(s, typeof(Y)(copy(Y.A)), C)
            fresh = init(DISTANCE, Y, GradientMethod(; linesearch = Static(1e-2)), C;
                rng = Xoshiro(58), max_iterations = 3)
            solve!(fresh)
            @test near(s.state.x.A, fresh.state.x.A)
            @test GeometricOptimizers.drift(s.state.geo, s.state.pt) ≤ 1e3 * eps(T)
            Y isa BiorthogonalManifold && @test draws != after
        end
    end
end

@testset "Starts off the manifold, $T" for T in REAL_ELTYPES
    for (Y, G) in fixtures(T)
        name = nameof(typeof(Y))
        X = typeof(Y)(T(1.1) .* Y.A)
        _, status = solve(LINEAR, X, GradientMethod(), G; max_iterations = 0)
        @test near(status.drift, 0.21 * sqrt(2))
        bad = (T(1.4) .* Y.A, zero(Y.A), repeat(T[1; 0;;], 1, size(Y, 2)))
        for (A, d) in zip(bad, (0.96 * sqrt(2), sqrt(2), sqrt(2)))
            X = typeof(Y)(A)
            calls, prob = counted(LINEAR)
            message = refusal(() -> init(prob, X, GradientMethod(), G))
            @test occursin("`$name`", message) && occursin("drift", message)
            @test near(parse(T, match(r"drift (\S+)", message)[1]), d)
            @test refusal(() -> solve(prob, X, Adam(), G)) == message
            tree = NetworkParameters((; l = (; X)))
            @test refusal(() -> init(prob, tree, Adam(), G)) == message
            # `solve!` changes nothing
            s = init(prob, Y, Adam(), G; max_iterations = 0)
            before = (copy(s.state.x.A), copy(s.state.pt.λ))
            @test refusal(() -> solve!(s, X, G)) == message
            @test (s.state.x.A, s.state.pt.λ) == before && X.A == A
            @test calls[] == 0
            # an edit that is no point is refused where it is taken up, and a later one accepted
            s.state.x.A .= A
            @test refusal(() -> step!!(s, G)) == message
            s.state.x.A .= Y.A
            @test step!!(s, G).code === MAXITERS
        end
        # a start that is not finite ends the solve before the first step
        for bad in (NaN, Inf)
            A = copy(Y.A)
            A[1] = bad
            for method in (GradientMethod(), Adam())
                x, status = solve(LINEAR, typeof(Y)(A), method, G)
                @test status.code === NONFINITE && status.iterations == 0
                @test isequal(x.A, A)
            end
        end
    end
    # a leaf of a training loop is named
    U = SymplecticStiefelManifold(zeros(T, 2, 2))
    message = refusal(() -> TrainingOptimizer(
        LINEAR, NetworkParameters((; l = (; U))), Adam(), zeros(T, 2, 2)))
    @test startswith(message, "leaf `l.U`: ") && occursin("drift", message)
end

@testset "The symplectic eigenvalue problem, $T" for T in REAL_ELTYPES
    M = spd_matrix(Xoshiro(1), 10)
    U = T.(conditioned_point(Xoshiro(2), Float64, 10, 4).A)
    s = sqrt(4.3)
    far = SymplecticStiefelManifold(U * Diagonal(T[s, s, 1 / s, 1 / s]))
    # a fixed step that leaves the manifold is not taken
    x, status = solve(EIGENVALUES, far, GradientMethod(; linesearch = Static(1e-2)), T.(M))
    @test status.code === NONFINITE
    @test status.drift < 1 && GeometricOptimizers.check(x) < 1
    # without a section the path is the same, and the canonical-like metric gives a shorter gradient
    for (metric, code) in ((CanonicalMetric(), NONFINITE), (CanonicalLikeMetric(), SUCCESS))
        method = GradientMethod(;
            linesearch = Static(1e-2), representation = Ambient(; metric))
        x, status = solve(EIGENVALUES, far, method, T.(M))
        @test status.code === code
        # the gradient test of `Float32` allows a relative error of the value of about `gnorm²`
        tol = T === Float32 ? 1e-4 : 1e-10
        code === SUCCESS && @test near(status.f, williamson_minimum(M, 4); tol)
    end
    # the default search finds the minimum and never fails
    x, status = solve(EIGENVALUES, SymplecticStiefelManifold(U), GradientMethod(), T.(M);
        max_iterations = 2000)
    @test status.code === SUCCESS
    @test status.linesearch_failures == 0
    minimum = williamson_minimum(M, 4)
    @test abs(status.f - minimum) ≤ (T === Float32 ? 1e-5 : 1e-10) * minimum
end

# A tree of a Stiefel, a symplectic and a biorthogonal leaf and a matrix.
function section_tree(::Type{T}; seed = 61) where {T}
    rng = Xoshiro(seed)
    St = StiefelManifold(T.(rand(rng, StiefelManifold{Float64}, 6, 2).A))
    Sp = symplectic_draw(rng, T, 6, 2)
    Bi = biorthogonal_draw(rng, T, 6, 4)
    x = NetworkParameters((; St, l = (; Sp, Bi), W = T.(randn(rng, 2, 3))))
    draw(dims...) = T.(randn(rng, dims...))
    (x, (; St = draw(6, 2), Sp = draw(6, 2), Bi = draw(6, 4), W = draw(2, 3)))
end
array(x::Manifold) = x.A
array(x) = x
leaves(x) = (; x.St, x.l..., x.W)
coordinates(v) = hasproperty(v, :v) ? v.v : v
function geometries(solver)
    (; St, l, W) = solver.state.geo.leaves
    (; St, l.leaves..., W)
end
tree_loss(x, p) = sum(k -> sum(abs2, array(leaves(x)[k]) .- p[k]) / 2, keys(p))
function tree_gradient!(g, x, p)
    foreach(k -> leaves(g)[k] .= array(leaves(x)[k]) .- p[k], keys(p))
end
const TREE = OptimizationProblem(tree_loss; gradient = tree_gradient!)
leaf_loss(x, c) = sum(abs2, array(x) .- c) / 2
const LEAF = OptimizationProblem(leaf_loss; gradient = (g, x, c) -> g .= array(x) .- c)

@testset "A leaf steps in a tree as it does alone, $(nameof(typeof(method))), $T" for T in REAL_ELTYPES,
    # the second moment of `ScalarMomentAdam` is that of the whole tree
    method in filter(m -> !(m isa ScalarMomentAdam), collect(PATH_METHODS))

    x, p = section_tree(T)
    s = init(TREE, x, method, p; rng = Xoshiro(62))
    alone = map((xₖ, pₖ) -> init(LEAF, xₖ, method, pₖ), leaves(x), p)
    for k in (:St, :Sp, :Bi)
        (; pt, prev_pt) = alone[k].state
        copyto!(pt.λ, leaves(s.state.pt)[k].λ)
        prev_pt === nothing || copyto!(prev_pt.λ, pt.λ)
    end
    for _ in 1:10
        step!!(s)
        foreach(step!!, alone)
    end
    for k in keys(alone)
        @test array(leaves(s.state.x)[k]) == array(alone[k].state.x)
        @test array(leaves(s.state.x)[k]) != array(leaves(x)[k])
    end
end

@testset "The leaves of a tree keep their sections, $T" for T in REAL_ELTYPES
    x, p = section_tree(T)
    method = GradientMethod(; linesearch = Static(1e-2))
    s, t = (init(TREE, x, method, p; rng = Xoshiro(69), max_iterations = 0) for _ in 1:2)
    sections(solver) = (copy(solver.state.pt.l.Sp.λ), copy(solver.state.pt.l.Bi.λ))
    for _ in 1:3
        step!!(s, p)
        step!!(t)
    end
    @test sections(s) == sections(t)
    # an equal start of `solve!` keeps them too
    solve!(s, deepcopy(s.state.x), p)
    @test sections(s) == sections(t)
    # `solve!` checks each leaf before it changes the solver
    bad = deepcopy(x)
    bad.l.Sp.A .= 0
    @test occursin("drift", refusal(() -> solve!(s, bad, p)))
    @test s.state.x.l.Sp.A == t.state.x.l.Sp.A && s.state.x.St.A == t.state.x.St.A
end

@testset "The default representation of `ScalarMomentAdam` per leaf, $T" for T in REAL_ELTYPES
    x, p = section_tree(T)
    for s in (init(TREE, x, ScalarMomentAdam(), p),
        TrainingOptimizer(TREE, x, ScalarMomentAdam(), p).solver,
        TrainingOptimizer(TREE, x, CompositeMethod(ScalarMomentAdam(), ScalarMomentAdam()), p).solver)
        geo = geometries(s)
        @test geo.St isa AmbientGeometry && geo.W isa EuclideanGeometry
        @test geo.Sp isa SectionGeometry && geo.Bi isa SectionGeometry
    end
    geo = geometries(init(TREE, x, ScalarMomentAdam(; representation = Lift()), p))
    @test geo.St isa GeometricOptimizers.LiftGeometry && geo.Sp isa SectionGeometry
    # of the two leaves only the biorthogonal one has no `Ambient` representation
    message = refusal(() -> init(TREE, x, ScalarMomentAdam(; representation = Ambient()), p))
    @test occursin("`BiorthogonalManifold`", message)
    method = ScalarMomentAdam(; linesearch = Static(1e-2))
    _, status = solve(TREE, x, method, p; max_iterations = 20)
    @test status.f < tree_loss(x, p)
end

@testset "An edit clears the moments of its leaf, $T" for T in REAL_ELTYPES
    for edited in (:Sp, :Bi)
        x, p = section_tree(T)
        s = init(TREE, x, Adam(; linesearch = Static(1e-2)), p; rng = Xoshiro(63))
        foreach(_ -> step!!(s), 1:5)
        m = map(copy ∘ coordinates, leaves(s.state.method_state.m₁))
        array(leaves(s.state.x)[edited]) .= array(leaves(x)[edited])
        evaluate!!(s)
        ms = s.state.method_state
        for k in keys(m), moment in (ms.m₁, ms.rms₂)

            v = coordinates(leaves(moment)[k])
            @test k === edited ? all(iszero, v) : !any(iszero, v)
        end
        kept = map(coordinates, leaves(ms.m₁))
        @test all(k -> k === edited || m[k] == kept[k], keys(m))
        @test ms.t == 5
        @test step!!(s).iterations == 6
    end
end

# The defect of the frame `[U λ]` in the basis of a symplectic section.
function frame_defect(pt)
    S = hcat(pt.Y.A, pt.λ)
    N, n = size(pt.Y.A)
    norm(S' * poisson(eltype(S), N) * S - adapted_poisson(eltype(S), N, n))
end
frame_defect(pt::SymplecticStiefelManifold) = GeometricOptimizers.check(pt)

@testset "The projection of a symplectic iterate, $(nameof(typeof(rep))), $T" for T in REAL_ELTYPES,
    rep in (Ambient(), Ambient(; metric = CanonicalLikeMetric(), retraction = Geodesic()),
        Lift(), Lift(; retraction = Geodesic()))

    rng = Xoshiro(74)
    for (N, n) in ((8, 2), (10, 4), (4, 4)),
        make in (GradientMethod, MomentumMethod, ScalarMomentAdam, Adam)

        make === Adam && rep isa Ambient && continue
        # every method with the default retraction, and one with the geodesic
        make === MomentumMethod || rep.retraction isa Cayley || continue
        U = SymplecticStiefelManifold(drifted_matrix(rng, T, N, n, 0.3))
        C = T.(randn(rng, N, n))
        method = make(; linesearch = Static(T(1e-3)), representation = rep)
        for every in (0, 2)
            s = init(DISTANCE, U, method, C; reorthonormalize_every = every)
            drifts = [step!!(s).drift for _ in 1:4]
            if every == 0
                @test all(d -> abs(d - 0.3) ≤ 1e-2, drifts)
            else
                @test abs(drifts[1] - 0.3) ≤ 1e-2
                @test maximum(drifts[2:4]) ≤ 64 * eps(T)
                @test frame_defect(s.state.pt) ≤ 64 * eps(T)
                # the value and the gradient are those of the projected iterate
                @test s.state.f == distance_loss(s.state.x, C)
                @test s.state.g == s.state.x.A .- C
                @test s.state.f_calls == s.state.g_calls == 1 + 4 + 2
            end
            @test s.state.iterations == 4 && norm(s.state.x.A - U.A) > 1e-4
        end
    end
end

@testset "The projection of a tree, $(nameof(typeof(rep))), $T" for T in REAL_ELTYPES,
    rep in (Ambient(), Lift())

    rng = Xoshiro(75)
    St = StiefelManifold(T(1.1) .* T.(rand(rng, StiefelManifold{Float64}, 6, 2).A))
    Sp = SymplecticStiefelManifold(drifted_matrix(rng, T, 6, 2, 0.3))
    W = T.(randn(rng, 2, 3))
    prob = OptimizationProblem(
        (x, p) -> (sum(abs2, x.St.A .- p) + sum(abs2, x.l.Sp.A .- p) + sum(abs2, x.W)) / 2;
        gradient = (g, x, p) -> (g.St .= x.St.A .- p; g.l.Sp .= x.l.Sp.A .- p; g.W .= x.W))
    C = T.(randn(rng, 6, 2))
    method = GradientMethod(; linesearch = Static(T(1e-3)), representation = rep)
    x = NetworkParameters((; St, l = (; Sp), W))
    s = init(prob, x, method, C; reorthonormalize_every = 2)
    step!!(s)
    defect(Y::StiefelManifold) = norm(Y.A' * Y.A - I)
    defect(Y) = GeometricOptimizers.check(Y)
    @test defect(s.state.x.St) > 0.2 && defect(s.state.x.l.Sp) > 0.2
    step!!(s)
    @test defect(s.state.x.St) ≤ 64 * eps(T) && defect(s.state.x.l.Sp) ≤ 64 * eps(T)
    @test norm(s.state.x.W - W) > 1e-4
end

@testset "The part of a section along its point is removed, $T" for T in REAL_ELTYPES
    rng = Xoshiro(77)
    U = symplectic_draw(rng, T, 10, 4)
    geo = geometry(U, Lift())
    pt = point(geo, U)
    # a part of this size leaves a rounding error that one pass does not remove
    pt.λ .+= T(1e4) .* (U.A * T.(randn(rng, 4, 6)))
    @test reorthonormalize!!(pt, geo) === pt
    @test frame_defect(pt) ≤ 64 * eps(T) * norm(hcat(pt.Y.A, pt.λ))^2
end

@testset "A projection that fails restores the iterate, $T" for T in REAL_ELTYPES
    rng = Xoshiro(76)
    U, C = symplectic_draw(rng, T, 8, 2), T.(randn(rng, 8, 2))
    s = init(DISTANCE, U, MomentumMethod(; linesearch = Static(T(1e-3))), C;
        reorthonormalize_every = 1)
    step!!(s)
    kept, moment = copy(s.state.x.A), copy(s.state.method_state.p.v)
    # a section that is far from symplectic has no projection
    s.state.pt.λ .*= 2
    status = step!!(s)
    @test status.code === NONFINITE && status.iterations == 1
    @test s.state.x.A == kept && s.state.method_state.p.v == moment && !iszero(moment)
    # nor has an iterate with a drift of 1 or more
    for rep in (Ambient(), Lift())
        geo = geometry(U, rep)
        pt = point(geo, U)
        Y = pt isa GlobalSection ? pt.Y : pt
        Y.A .*= 2
        A = copy(Y.A)
        @test reorthonormalize!!(pt, geo) === nothing && Y.A == A
    end
end

const PROJECTED = Lift(; retraction = Geodesic(ProjectedSkew()))

@testset "Refusals, $T" for T in REAL_ELTYPES
    for (Y, G) in fixtures(T)
        name = nameof(typeof(Y))
        tree = NetworkParameters((; l = (; Y), W = ones(T, 2)))
        # the symplectic manifold has an `Ambient` representation, in its own metric only
        representation = Ambient(; metric = EuclideanMetric())
        hint = Y isa BiorthogonalManifold ? "`Lift()`" : "`CanonicalMetric()`"
        for (method, hint) in (
            (GradientMethod(; representation), hint),
            (MomentumMethod(; representation), hint),
            (ScalarMomentAdam(; representation), hint),
            (AdamWithEuclideanDecay(), "`Adam`"),
            (FactoredStiefelAdam(), "`ScalarMomentAdam`"),
            (BFGS(), "`GradientMethod`"),
            (DFP(), "`GradientMethod`"),
            (LBFGS(), "`GradientMethod`"),
            (BFGS(; representation = Ambient()), "`GradientMethod`"),
            (DFP(; representation = Ambient()), "`GradientMethod`"),
            (LBFGS(; representation = Ambient()), "`GradientMethod`"),
            (GradientMethod(; representation = PROJECTED), "`Cayley()`"))
            for x in (Y, tree)
                calls, prob = counted(LINEAR)
                for entry in (init, solve, CommonSolve.solve)
                    message = refusal(() -> entry(prob, x, method, G))
                    @test occursin("`$name`", message)
                    @test occursin(hint, message)
                end
                # the training loop refuses a quasi-Newton method for every start
                if !(method isa Union{BFGS, DFP, LBFGS})
                    message = refusal(() -> TrainingOptimizer(prob, x, method, G))
                    @test occursin("`$name`", message)
                    @test occursin(hint, message)
                end
                @test calls[] == 0
            end
        end
        # the second moments of `Adam` need the coordinates of a lift on every manifold
        for x in (Y, tree)
            calls, prob = counted(LINEAR)
            method = Adam(; representation = Ambient())
            for entry in (init, solve, CommonSolve.solve, TrainingOptimizer)
                message = refusal(() -> entry(prob, x, method, G))
                @test occursin("`Adam` requires `Lift()`", message)
            end
            @test calls[] == 0
        end
        # the biorthogonal manifold alone has no projection, also beside a symplectic leaf
        if Y isa BiorthogonalManifold
            both = NetworkParameters((; Sp = first(symplectic_fixture(T)), l = (; Y)))
            for x in (Y, tree, both), entry in (init, solve, CommonSolve.solve)

                calls, prob = counted(LINEAR)
                message = refusal(() -> entry(
                    prob, x, GradientMethod(), G; reorthonormalize_every = 2))
                @test occursin("`$name`", message)
                @test occursin("`reorthonormalize_every = 0`", message)
                @test calls[] == 0
            end
        end
        MT = getproperty(GeometricOptimizers, name)
        for x in (MT(big.(Y.A)), NetworkParameters((; l = (; Y = MT(big.(Y.A))))))
            calls, prob = counted(LINEAR)
            message = refusal(() -> init(prob, x, GradientMethod(), G))
            @test occursin("`$name`", message) && occursin("BigFloat", message)
            @test calls[] == 0
        end
        message = refusal(() -> init(LINEAR, MT(Matrix{Real}(Y.A)), GradientMethod(), G))
        @test occursin("concrete", message) && occursin("$name{Real", message)
    end
end

# At these points the norm of the gradient or of the direction can be `NaN` although both are finite.
@testset "A norm of `NaN` at an ill-conditioned point, $T" for T in REAL_ELTYPES
    G = T[0 1; 3 -2]
    of_gradient = of_step = taken = 0
    for U in ill_conditioned_points(T)
        (; geo, pt, ξ, gnorm) = prepared(LINEAR, U, Adam(), G).state
        refused = isnan(gnorm) || isnan(riemannian_norm(geo, pt, ξ))
        of_gradient += isnan(gnorm)
        of_step += !isnan(gnorm) && refused
        solver = init(LINEAR, U, Adam(), G)
        training = TrainingOptimizer(LINEAR, U, Adam(), G)
        for (status, state) in (
            (step!!(solver), solver.state), (step!!(training, G), training.solver.state))
            @test status.stepnorm isa T && isfinite(status.stepnorm)
            if refused
                @test status.code === NONFINITE && status.iterations == 0
                @test state.x.A == U.A && state.method_state.t == 0
            elseif status.code !== NONFINITE
                @test status.iterations == 1 && status.stepnorm > 0
                taken += 1
            end
        end
        for method in (Adam(), GradientMethod())
            status = last(solve(LINEAR, U, method, G; max_iterations = 3))
            @test isfinite(status.stepnorm)
            refused && method isa Adam && @test status.code === NONFINITE
        end
    end
    @test of_gradient > 0
    @test of_step > 0
    @test taken > 0
end

@testset "An overflowing `stepnorm` returns `NONFINITE`, $T" for T in REAL_ELTYPES
    # A two-step momentum run where step 1 has a finite gradient and step norm, while step 2 has a finite
    # trial point, value and gradient norm, and an overflowing `stepnorm = α * riemannian_norm(...)`.
    M = floatmax(T)
    η = T === Float32 ? T(1.0f-38) : T(1e-308)
    p = T[T(0.45) * M, T(0.45) * M]
    prob = OptimizationProblem(
        (x, q) -> zero(eltype(x)); gradient = (g, x, q) -> (g .= q; nothing))
    solver = init(
        prob, zeros(T, 2), MomentumMethod(; α = T(0.9), linesearch = Static(η)), p;
        max_iterations = 2)
    s1 = step!!(solver)
    x1 = copy(solver.state.x)
    s2 = step!!(solver)
    @test s1.code === MAXITERS && s1.iterations == 1 && isfinite(s1.stepnorm) &&
          s1.stepnorm > 0
    @test s2.code === NONFINITE && s2.iterations == 1 && s2.stepnorm == s1.stepnorm
    @test solver.state.x == x1

    opt = TrainingOptimizer(
        prob, zeros(T, 2), MomentumMethod(; α = T(0.9)), p; step_size = η)
    t1 = step!!(opt, p)
    xt1 = copy(opt.solver.state.x)
    t2 = step!!(opt, p)
    @test t1.code === MAXITERS && t1.iterations == 1 && isfinite(t1.stepnorm) &&
          t1.stepnorm > 0
    @test t2.code === NONFINITE && t2.iterations == 1 && t2.stepnorm == t1.stepnorm
    @test opt.solver.state.x == xt1

    # At a symplectic point with singular value near `1/√floatmax(T)`, the scaled norm stays finite so
    # both `solve` and `TrainingOptimizer` report a finite `stepnorm`.
    s = T === Float32 ? T(1.5f19) : T(1e154)
    U = SymplecticStiefelManifold(T[s 0; 0 0; 0 inv(s); 0 0])
    G = T[0 0; inv(s) T(1e-6); 0 0; 0 T(1e-6)]
    α_sol = T === Float32 ? T(1.0f-10) : T(1e-160)
    _, st_sol = solve(LINEAR, U, Adam(; linesearch = Static(α_sol)), G;
        max_iterations = 1, rng = Xoshiro(1))
    @test st_sol.code === MAXITERS && st_sol.iterations == 1 && isfinite(st_sol.stepnorm)
    tr_opt = TrainingOptimizer(LINEAR, U, Adam(), G; step_size = T(1e-10), rng = Xoshiro(1))
    st_tr = step!!(tr_opt, G)
    @test st_tr.code === MAXITERS && st_tr.iterations == 1 && isfinite(st_tr.stepnorm)
end

@testset "Automatic gradients differentiate the stored matrix, $T" for T in REAL_ELTYPES
    rng = Xoshiro(64)
    for Y in (symplectic_draw(rng, T, 6, 2), biorthogonal_draw(rng, T, 3, 4))
        C = T.(randn(rng, size(Y)...))
        for method in (first(PATH_METHODS), last(PATH_METHODS))
            a = init(OptimizationProblem(distance_loss), Y, method, C; rng = Xoshiro(65))
            b = init(DISTANCE, Y, method, C; rng = Xoshiro(65))
            foreach(_ -> (step!!(a); step!!(b)), 1:5)
            @test near(a.state.x.A, b.state.x.A)
            @test a.state.g isa Matrix{T} && size(a.state.g) == size(Y)
        end
    end
end

@testset "A training step of a mixed tree, $T" for T in REAL_ELTYPES
    x, p = section_tree(T)
    q = map(v -> 2 .* v, p)
    for method in (GradientMethod(), MomentumMethod(; α = 0.5), Adam(), ScalarMomentAdam(),
        CompositeMethod(Adam(), MomentumMethod(; α = 0.5)))
        make(seed) = TrainingOptimizer(
            TREE, x, method, p; step_size = LinearDecay(; η = 1e-2, n = 10), rng = Xoshiro(seed))
        run!(opt, epochs) = foreach(e -> step!!(opt, isodd(e) ? p : q, e), epochs)
        whole, half, other = make(66), make(66), make(67)
        run!(whole, 1:10)
        run!(half, 1:5)
        saved = export_state(half)
        @test keys(saved.x.l.Sp) == keys(saved.x.l.Bi) == (:Y, :λ)
        @test size(saved.x.l.Bi.λ) == (6, 8)
        @test import_state!!(other, saved) === other
        run!(other, 6:10)
        @test epoch_number(other) == 10
        for k in (:St, :Sp, :Bi, :W)
            a, b = (array(leaves(o.solver.state.x)[k]) for o in (whole, other))
            @test a == b
            @test a != array(leaves(x)[k])
        end
        @test whole.solver.state.f_calls == 10
    end
    # one training step is one step of a solve
    opt = TrainingOptimizer(TREE, x, Adam(), p; step_size = 1e-2, rng = Xoshiro(68))
    s = init(TREE, x, Adam(; linesearch = Static(1e-2)), p; rng = Xoshiro(68))
    status = step!!(opt, p)
    step!!(s)
    @test status.code === MAXITERS
    @test array(s.state.x.l.Sp) == array(opt.solver.state.x.l.Sp)
    @test array(s.state.x.l.Bi) == array(opt.solver.state.x.l.Bi)
    # a batch whose step leaves the manifold is not taken: the exponentials of both are large, and only
    # the second overflows
    U, G = symplectic_fixture(T)
    method = GradientMethod(; representation = Lift(; retraction = Geodesic()))
    opt = TrainingOptimizer(LINEAR, U, method, G; step_size = 1)
    for σ in T.((10, 1e8))
        status = step!!(opt, σ .* G)
        @test status.code === NONFINITE && status.drift == 0
        @test opt.solver.state.x.A == U.A
    end
end
