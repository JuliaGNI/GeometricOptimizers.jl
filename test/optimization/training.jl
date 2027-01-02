# The training loop on the solve core: the cost and the status of a step, the schedule index, the steps
# that are refused, the cap, the frame of a `Lift` leaf, composites, packed leaves, and the refused starts.

using GeometricOptimizers
using GeometricOptimizers: Ambient, AugmentedPade, GeometricSolvers, LeafMethods, Lift,
                           MAXITERS, NONFINITE, NativePade, ScaledSquaring,
                           default_step_size, epoch_number, evaluate!!, step!!
using LinearAlgebra: norm
using Random: Random, Xoshiro
using Test

include("../helpers/eltypes.jl")
include("../helpers/allocations.jl")
include("../helpers/training_fixtures.jl")

const LIN = OptimizationProblem(
    (x, p) -> p * sum(x); gradient = (g, x, p) -> (g .= p; nothing))
const QUAD = OptimizationProblem((x, p) -> sum(abs2, x .- p) / 2;
    gradient = (g, x, p) -> (g .= x .- p; nothing))

iterate(opt) = opt.solver.state.x
method_state(opt) = opt.solver.state.method_state

# What a refused step leaves as it was.
function snapshot(opt)
    (; x = copy(iterate(opt)), ms = deepcopy(method_state(opt)),
        opt.solver.state.iterations,
        epoch = epoch_number(opt))
end
function unchanged(opt, s)
    ms = method_state(opt)
    iterate(opt) == s.x && opt.solver.state.iterations == s.iterations &&
        epoch_number(opt) == s.epoch &&
        all(k -> getfield(ms, k) == getfield(s.ms, k), fieldnames(typeof(ms)))
end

@testset "k steps cost k values and k gradients, $T" for T in REAL_ELTYPES
    calls = [0, 0, 0]
    f(x, p) = (calls[1] += 1; sum(abs2, x .- p) / 2)
    g!(g, x, p) = (calls[2] += 1; g .= x .- p; nothing)
    fg!(g, x, p) = (calls[3] += 1; g .= x .- p; sum(abs2, x .- p) / 2)
    for (kw, expected) in (((; gradient = g!), [10, 10, 0]),
        ((; value_and_gradient = fg!), [0, 0, 10]),
        ((; gradient = g!, value_and_gradient = fg!), [0, 0, 10]))
        calls .= 0
        opt = TrainingOptimizer(
            OptimizationProblem(f; kw...), zeros(T, 3), GradientMethod(),
            zero(T); step_size = 0.1)
        @test calls == [0, 0, 0]
        for k in 1:10
            status = step!!(opt, T(k))
            @test status.iterations == status.f_calls == status.g_calls == k
            @test !opt.solver.state.held
        end
        @test calls == expected
    end
end

@testset "a step takes the batch it is given, $T" for T in REAL_ELTYPES
    x₀ = zeros(T, 1)
    opt = TrainingOptimizer(QUAD, x₀, GradientMethod(), zero(T); step_size = 1 // 2)
    status = step!!(opt, T(2))
    @test status isa GeometricOptimizers.OptimizationStatus{T}
    @test iterate(opt) == T[1]
    @test (status.f, status.gnorm, status.stepnorm) === (T(2), T(2), T(1))
    @test status.code === MAXITERS && status.drift === zero(T)
    @test status.linesearch_failures == status.preconditioner_failures == 0
    step!!(opt, T(4))
    @test iterate(opt) == T[2.5]
    @test iterate(opt) isa Vector{T}
    @test x₀ == T[0]

    # a zero gradient is a step that counts, and no stop
    opt = TrainingOptimizer(QUAD, zeros(T, 1), GradientMethod(), zero(T))
    status = step!!(opt, zero(T))
    @test status.code === MAXITERS && status.iterations == 1 && status.stepnorm == 0
end

@testset "the schedule index, $T" for T in REAL_ELTYPES
    schedule = LinearDecay(; η = 1, n = 5, warmup = 2)
    opt = TrainingOptimizer(
        LIN, zeros(T, 1), GradientMethod(), one(T); step_size = schedule)
    @test epoch_number(opt) == 0
    for (epoch, x) in ((1, -1 // 2), (1, -1), (2, -2))
        step!!(opt, one(T), epoch)
        @test iterate(opt) == T[x]
        @test epoch_number(opt) == epoch
    end
    step!!(opt, one(T))
    @test iterate(opt) == T[-2.5]
    @test epoch_number(opt) == 2

    # past the horizon, and an epoch that is none
    s = snapshot(opt)
    step_calls = opt.solver.state.f_calls
    @test_throws r"^ArgumentError: the schedule index 6 is outside 1:5" step!!(opt, one(T), 6)
    for epoch in (0, -1, true)
        @test_throws r"^ArgumentError: the schedule index has to be a positive integer" step!!(
            opt, one(T), epoch)
    end
    # a batch of another type
    @test_throws r"^ArgumentError: the parameters of this solver are of type" step!!(
        opt, "batch", 3)
    @test unchanged(opt, s)
    @test opt.solver.state.f_calls == step_calls
    # the run goes on, here to the end of the horizon
    step!!(opt, one(T), Int32(5))
    @test iterate(opt) == T[-2.75] && epoch_number(opt) === 5
end

@testset "a schedule that gives no step size, $T" for T in REAL_ELTYPES
    for value in (NaN, Inf, -1, true, nothing, 1e300)
        T === Float64 && value === 1e300 && continue
        opt = TrainingOptimizer(
            LIN, zeros(T, 2), Adam(), one(T); step_size = Returns(value))
        s = snapshot(opt)
        @test_throws r"^ArgumentError: the step size at the schedule index 1" step!!(opt, one(T))
        @test unchanged(opt, s)
        @test opt.solver.state.f_calls == opt.solver.state.g_calls == 0
    end
    # the schedule may reach zero
    opt = TrainingOptimizer(LIN, ones(T, 2), Adam(), one(T); step_size = Returns(0.0))
    status = step!!(opt, one(T))
    @test iterate(opt) == ones(T, 2)
    @test status.code === MAXITERS && status.iterations == 1 && status.stepnorm == 0
end

@testset "a batch that is not finite is skipped, $T" for T in REAL_ELTYPES
    for bad in (T(NaN), T(Inf))
        opt = TrainingOptimizer(QUAD, zeros(T, 2), Adam(), one(T); step_size = 0.1)
        twin = TrainingOptimizer(QUAD, zeros(T, 2), Adam(), one(T); step_size = 0.1)
        @test step!!(opt, one(T), 1).code === MAXITERS
        s = snapshot(opt)
        status = step!!(opt, bad, 2)
        @test status.code === NONFINITE && status.iterations == 1
        @test unchanged(opt, s)
        @test method_state(opt).t == 1
        @test step!!(opt, T(2), 2).code === MAXITERS
        @test epoch_number(opt) == 2
        step!!(twin, one(T))
        step!!(twin, T(2))
        @test iterate(opt) == iterate(twin)
    end
    # a finite value with a gradient that is not
    prob = OptimizationProblem((x, p) -> sum(x); gradient = (g, x, p) -> (g .= p; nothing))
    opt = TrainingOptimizer(prob, zeros(T, 2), MomentumMethod(), one(T))
    @test step!!(opt, T(NaN)).code === NONFINITE
    @test iterate(opt) == method_state(opt).p == zeros(T, 2)

    # a value that is not finite with a finite gradient, whose step would reach a finite point
    prob = OptimizationProblem((x, p) -> p; gradient = (g, x, p) -> (g .= 1; nothing))
    for bad in (T(NaN), T(Inf))
        opt = TrainingOptimizer(prob, zeros(T, 2), Adam(), one(T))
        step!!(opt, one(T))
        s = snapshot(opt)
        status = step!!(opt, bad)
        @test status.code === NONFINITE && isequal(status.f, bad)
        @test unchanged(opt, s)
    end
end

@testset "a new point that is not finite is not taken, $T" for T in REAL_ELTYPES
    big_number = T === Float32 ? T(1.0f30) : T(1e200)
    opt = TrainingOptimizer(
        LIN, zeros(T, 1), MomentumMethod(), big_number; step_size = big_number)
    status = step!!(opt, big_number, 3)
    @test status.code === NONFINITE && status.iterations == 0 && status.stepnorm == 0
    @test iterate(opt) == method_state(opt).p == T[0]
    @test epoch_number(opt) == 0
end

@testset "a lift that `Geodesic` cannot exponentiate is not taken, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem((Y, p) -> sum(Y.A .* p);
        gradient = (g, Y, p) -> (g .= p; nothing))
    C = T.(randn(Xoshiro(2), 7, 3))
    scales = T === Float32 ? T.((1e22, 1e25, 1e30, 1e37)) : T.((1e160, 1e200, 1e300))
    for MT in (StiefelManifold, GrassmannManifold),
        algorithm in (ScaledSquaring(), NativePade(), AugmentedPade()),
        scale in scales
        representation = Lift(; retraction = Geodesic(algorithm))
        opt = TrainingOptimizer(prob, rand(Xoshiro(1), MT{T}, 7, 3),
            MomentumMethod(; representation), C; step_size = 1e-2, rng = Xoshiro(3))
        taken = step!!(opt, C, 1)
        @test taken.code === MAXITERS && taken.stepnorm > 0
        Y, λ, p = deepcopy((opt.solver.state.pt.Y.A, opt.solver.state.pt.λ,
            method_state(opt).p.v))
        status = step!!(opt, scale .* C, 2)
        @test status.code === NONFINITE && isfinite(status.f) && isfinite(status.gnorm)
        @test status.iterations == 1 && epoch_number(opt) == 1
        @test status.stepnorm == taken.stepnorm
        @test opt.solver.state.pt.Y.A == Y && opt.solver.state.pt.λ == λ
        @test method_state(opt).p.v == p
        @test step!!(opt, C, 2).iterations == 2
    end
end

@testset "a step size of 3e8 with `Geodesic`, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem((Y, p) -> sum(abs2, Y.A .- p) / 2;
        gradient = (g, Y, p) -> (g .= Y.A .- p; nothing))
    C = T.(randn(Xoshiro(2), 7, 3))
    method = GradientMethod(; representation = Lift(; retraction = Geodesic()))
    for MT in (StiefelManifold, GrassmannManifold)
        opt = TrainingOptimizer(prob, rand(Xoshiro(1), MT{T}, 7, 3), method, C;
            step_size = 3e8, rng = Xoshiro(3))
        for _ in 1:3
            iterations = opt.solver.state.iterations
            status = step!!(opt, C)
            @test status.code in (MAXITERS, NONFINITE)
            @test status.iterations == iterations + (status.code === MAXITERS)
            @test all(isfinite, iterate(opt).A)
        end
    end
end

@testset "a failed batch after an edit of the iterate, $T" for T in REAL_ELTYPES
    f(Y, p) = any(>(100), p) ? error("no such batch") : sum(abs2, Y.A .- p) / 2
    prob = OptimizationProblem(f; gradient = (g, Y, p) -> (g .= Y.A .- p; nothing))
    C = T.(randn(Xoshiro(2), 5, 2))
    build() = TrainingOptimizer(
        prob, rand(Xoshiro(1), StiefelManifold{T}, 5, 2), Adam(), C;
        step_size = 0.1, rng = Xoshiro(3))
    for fail in (opt -> @test(step!!(opt, T(NaN) .* C, 7).code === NONFINITE),
        opt -> @test_throws(r"^no such batch", step!!(opt, fill(T(101), 5, 2), 7)))
        opt, twin = build(), build()
        for o in (opt, twin)
            foreach(_ -> step!!(o, C), 1:3)
            iterate(o).A .*= -1
        end
        edited = copy(iterate(opt).A)
        fail(opt)
        # the edit has restarted the moments, and the batch has changed nothing
        @test iterate(opt).A == edited
        @test method_state(opt).t == 0
        @test iszero(method_state(opt).m₁.v) && iszero(method_state(opt).rms₂.v)
        @test opt.solver.state.iterations == 3 && epoch_number(opt) == 0
        @test step!!(opt, C).iterations == step!!(twin, C).iterations == 4
        @test iterate(opt).A == iterate(twin).A && method_state(opt).t == 1
    end
end

@testset "an objective that throws changes nothing, $T" for T in REAL_ELTYPES
    f(x, p) = p < 0 ? error("no such batch") : sum(abs2, x .- p) / 2
    prob = OptimizationProblem(f; gradient = (g, x, p) -> (g .= x .- p; nothing))
    opt = TrainingOptimizer(prob, zeros(T, 2), Adam(), one(T); step_size = 0.1)
    step!!(opt, one(T), 1)
    s = snapshot(opt)
    @test_throws r"^no such batch" step!!(opt, -one(T), 2)
    @test unchanged(opt, s)
    @test step!!(opt, one(T), 2).iterations == 2
end

@testset "the cap of a method shortens its own leaf, $T" for T in REAL_ELTYPES
    x₀ = NetworkParameters((Y = StiefelManifold(T[1 0; 0 1; 0 0; 0 0]), b = zeros(T, 1)))
    G = (Y = T[0 0; 0 0; 3 0; 0 4], b = T[1])
    prob = OptimizationProblem((x, p) -> sum(x.Y.A .* p.Y) + sum(x.b .* p.b);
        gradient = (g, x, p) -> (g.Y .= p.Y; g.b .= p.b; nothing))
    opt = TrainingOptimizer(
        prob, x₀, CompositeMethod(FactoredStiefelAdam(), Adam(; δ = 0)), G;
        step_size = 3)
    status = step!!(opt, G)
    r = sqrt(T(2)) * 4 / 9
    tol = sqrt(eps(T))
    @test iterate(opt).Y.A ≈ T[7/9 0; 0 7/9; -r 0; 0 -r] atol = tol
    @test iterate(opt).b ≈ T[-3] atol = tol
    @test status.stepnorm ≈ sqrt(T(10)) atol = tol
    @test eltype(iterate(opt).Y) === eltype(iterate(opt).b) === T

    # a single method caps the step of the whole tree, and its direction has the length 1 here
    method = ScalarMomentAdam(; δ = 0, α_max = 1 // 2)
    v₀ = NetworkParameters((a = zeros(T, 1), b = zeros(T, 1)))
    sumloss = OptimizationProblem((x, p) -> p * (3 * sum(x.a) + 4 * sum(x.b));
        gradient = (g, x, p) -> (g.a .= 3 * p; g.b .= 4 * p; nothing))
    for (step_size, length) in ((3, 1 // 2), (1 // 4, 1 // 4))
        opt = TrainingOptimizer(sumloss, v₀, method, one(T); step_size)
        status = step!!(opt, one(T))
        @test iterate(opt).a ≈ [-length * T(3 // 5)] rtol = 8 * eps(T)
        @test iterate(opt).b ≈ [-length * T(4 // 5)] rtol = 8 * eps(T)
        @test status.stepnorm ≈ T(length) rtol = 8 * eps(T)
    end
end

# A composite with a three-way split, which has neither of the fields of `CompositeMethod`.
struct ThreeWaySplit <: GeometricOptimizers.AbstractCompositeMethod end
GeometricOptimizers.leafmethod(::ThreeWaySplit, ::Matrix) = GradientMethod()
GeometricOptimizers.leafmethod(::ThreeWaySplit, ::Vector) = MomentumMethod(; α = 1 // 2)
GeometricOptimizers.leafmethod(::ThreeWaySplit, ::AbstractArray) = Adam(; δ = 0)

# A composite without a method of `leafmethod`.
struct NoSplit <: GeometricOptimizers.AbstractCompositeMethod end

@testset "a composite is asked for the method of each leaf, $T" for T in REAL_ELTYPES
    x₀ = NetworkParameters((
        W = zeros(T, 1, 1), layer = (b = zeros(T, 1), S = SymmetricMatrix(zeros(T, 1), 1))))
    loss(x, p) = p * (sum(x.W) + sum(x.layer.b) + 3 * x.layer.S[1, 1])
    function gradient!(g, x, p)
        g.W .= p
        g.layer.b .= p
        g.layer.S .= 3 * p
        nothing
    end
    opt = TrainingOptimizer(OptimizationProblem(loss; gradient = gradient!), x₀,
        ThreeWaySplit(), one(T); step_size = 1 // 4)
    @test opt.solver.method isa LeafMethods && isbits(opt.solver.method)
    step!!(opt, one(T))
    step!!(opt, one(T))
    x = iterate(opt)
    @test x.W == fill(T(-1 // 2), 1, 1)
    @test x.layer.b == T[-5 // 8]
    @test x.layer.S[1, 1] ≈ T(-1 // 2) rtol = 8 * eps(T)
    @test x.layer.S isa SymmetricMatrix{T, Vector{T}}
    @test_throws r"^ArgumentError: .*ThreeWaySplit has no default step size" TrainingOptimizer(
        OptimizationProblem(loss; gradient = gradient!), x₀, ThreeWaySplit(), one(T))
    # an error of the rule itself stays what it is
    @test_throws r"^MethodError: no method matching leafmethod\(" TrainingOptimizer(
        OptimizationProblem(loss; gradient = gradient!),
        x₀, NoSplit(), one(T); step_size = 1)
end

@testset "a packed leaf takes the derivative with respect to its storage, $T" for T in REAL_ELTYPES
    # f reads the dense matrix, so the derivative of an off-diagonal number counts both its entries
    target = T[1 2 3; 2 4 5; 3 5 6]
    dense_loss(x, p) = sum(abs2, Matrix(x.S) .- p) / 2
    function gradient!(g, x, p)
        @test g.S isa Vector{T} && length(g.S) == 6
        D = Matrix(x.S) .- p
        k = 0
        for i in 1:3, j in 1:i

            g.S[k += 1] = i == j ? D[i, i] : D[i, j] + D[j, i]
        end
    end
    opt = TrainingOptimizer(OptimizationProblem(dense_loss; gradient = gradient!),
        NetworkParameters((S = SymmetricMatrix(zeros(T, 6), 3),)), GradientMethod(), target;
        step_size = 1 // 4)
    @test step!!(opt, target).f === T(129 // 2)
    # a diagonal entry closes a quarter of its distance, and an off-diagonal one a half
    @test Matrix(iterate(opt).S) == T[1/4 1 3/2; 1 1 5/2; 3/2 5/2 3/2]
end

const ORACLE_CASES = (
    ("Adam", Adam(), Adam(), 1e-2),
    ("MomentumMethod", MomentumMethod(; α = 0.5), MomentumMethod(; α = 0.5), 1e-2),
    ("AdamWithEuclideanDecay", AdamWithEuclideanDecay(; λ = 0.2),
        AdamWithEuclideanDecay(; λ = 0.2), 1e-2),
    (
        ("FactoredStiefelAdam and Adam, step $η",
            CompositeMethod(FactoredStiefelAdam(; transport = ProjectionTransport()), Adam()),
            CompositeMethod(FactoredStiefelAdam(; transport = ProjectionTransport()), Adam()),
            η) for η in (1e-2, 3))...,
    ("ScalarMomentAdam and MomentumMethod",
        CompositeMethod(ScalarMomentAdam(; representation = Lift()), MomentumMethod()),
        CompositeMethod(ScalarMomentAdam(), MomentumMethod()), 1e-2))

# The state of the Stiefel leaf of the other core, whose section gets the `λ` of this one.
stiefel_state(opt) = opt.method isa CompositeMethod ? opt.state.L1.Y : opt.state
function share_section!(old, new)
    pt = new.solver.state.pt.L1.Y
    pt isa GlobalSection || return nothing
    section = GeometricOptimizers.section(stiefel_state(old))
    copyto!((section isa GlobalSection ? section : section.L1.Y).λ, pt.λ)
    nothing
end

@testset "the steps of `optimization_step!`: $name, $T" for T in REAL_ELTYPES,
    (name, method, old_method, η) in ORACLE_CASES

    x = mixed_tree(T)
    opt = TrainingOptimizer(
        MIXED, x, method, mixed_batch(T, 1); step_size = η, rng = Xoshiro(3))
    old = TrainingOptimizer(x; algorithm = old_method, linesearch = η)
    share_section!(old, opt)
    dp = mixed_tree(T)
    buffers = NetworkParameters((L1 = (Y = dp.L1.Y.A,), L2 = map(coordinates, dp.L2)))
    dp = NetworkParameters((L1 = (Y = dp.L1.Y.A,), L2 = dp.L2))
    start = host_leaves(x)
    for k in 1:10
        batch = mixed_batch(T, k)
        mixed_gradient!(buffers, x, batch)
        optimization_step!(x, old, dp)
        step!!(opt, batch)
        new, reference = host_leaves(iterate(opt)), host_leaves(x)
        for key in keys(reference)
            @test eltype(new[key]) === T
            @test norm(new[key] - reference[key]) ≤ 64 * eps(T) * norm(reference[key])
        end
    end
    @test all(key -> start[key] != host_leaves(x)[key], keys(start))
end

@testset "a geodesic step in `Ambient` is the one in `Lift`, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem((Y, p) -> sum(abs2, Y.A .- p) / 2;
        gradient = (g, Y, p) -> (g .= Y.A .- p; nothing))
    for (N, n) in ((6, 3), (5, 5), (4, 1)),
        M in (GradientMethod, MomentumMethod, ScalarMomentAdam)

        Y = rand(Xoshiro(5), StiefelManifold{T}, N, n)
        C = T.(randn(Xoshiro(6), N, n))
        C .*= 3 / norm(C)
        rotated, lifted = map((Ambient, Lift)) do R
            method = M(; representation = R(; retraction = Geodesic()))
            opt = TrainingOptimizer(prob, Y, method, C; step_size = 0.1, rng = Xoshiro(7))
            status = step!!(opt, C)
            @test status.code === MAXITERS && status.iterations == 1
            iterate(opt)
        end
        @test rotated isa StiefelManifold{T} && norm(rotated.A - Y.A) > 0.01
        @test norm(rotated.A - lifted.A) ≤ 64 * eps(T) * norm(lifted.A)
    end
end

@testset "round-off does not restart a method in `Lift`: $(nameof(typeof(method))), $T" for T in REAL_ELTYPES,
    method in (GradientMethod(), MomentumMethod(), Adam(), AdamWithEuclideanDecay(),
        ScalarMomentAdam(; representation = Lift()))

    Y = rand(Xoshiro(5), StiefelManifold{T}, 6, 2)
    prob = OptimizationProblem((Y, p) -> sum(abs2, Y.A .- p) / 2;
        gradient = (g, Y, p) -> (g .= Y.A .- p; nothing))
    C = T.(randn(Xoshiro(6), 6, 2))
    opt = TrainingOptimizer(prob, Y, method, C; rng = Xoshiro(7))
    step!!(opt, C)
    (; pt, prev_pt) = opt.solver.state
    @test prev_pt.λ == pt.λ && prev_pt.λ !== pt.λ
    # the error that round-off reaches after many steps, of the size that the test of `λ` rejects
    pt.λ[1, 1] += T(1e-2)
    prev_pt.λ[1, 1] += T(1e-2)
    λ = copy(pt.λ)
    evaluate!!(opt.solver)
    @test pt.λ == λ
    hasproperty(method_state(opt), :t) && @test method_state(opt).t == 1

    # an edit of `λ` alone is seen, one that is no complement and one that is another complement
    for edit! in (λ -> (λ[1, 1] += T(1e-2)), λ -> (λ .*= -1))
        opt = TrainingOptimizer(prob, Y, method, C; rng = Xoshiro(7))
        step!!(opt, C)
        edit!(opt.solver.state.pt.λ)
        evaluate!!(opt.solver)
        ms, pt = method_state(opt), opt.solver.state.pt
        @test norm(pt.Y.A' * pt.λ) ≤ 64 * eps(T)
        @test opt.solver.state.prev_pt.λ == pt.λ
        hasproperty(ms, :t) && @test ms.t == 0 && iszero(ms.m₁.v)
        hasproperty(ms, :p) && @test iszero(ms.p.v)
    end
end

@testset "500 steps of Adam in `Lift` count 500, $T" for T in REAL_ELTYPES
    prob = OptimizationProblem((Y, p) -> sum(abs2, Y.A .- p) / 2;
        gradient = (g, Y, p) -> (g .= Y.A .- p; nothing))
    C = T.(randn(Xoshiro(6), 40, 5))
    opt = TrainingOptimizer(prob, rand(Xoshiro(5), StiefelManifold{T}, 40, 5), Adam(), C;
        step_size = 1e-2, rng = Xoshiro(7))
    foreach(_ -> step!!(opt, C), 1:500)
    @test method_state(opt).t == 500
end

@testset "an edited leaf of a composite restarts alone, $T" for T in REAL_ELTYPES
    rng = Xoshiro(21)
    x₀ = NetworkParameters((Y1 = rand(rng, StiefelManifold{T}, 5, 2),
        Y2 = rand(rng, StiefelManifold{T}, 5, 2)))
    C = (Y1 = T.(randn(rng, 5, 2)), Y2 = T.(randn(rng, 5, 2)))
    prob = OptimizationProblem(
        (x, p) -> sum(abs2, x.Y1.A .- p.Y1) / 2 + sum(abs2, x.Y2.A .- p.Y2) / 2;
        gradient = (g, x, p) -> (g.Y1 .= x.Y1.A .- p.Y1; g.Y2 .= x.Y2.A .- p.Y2; nothing))
    adam = Adam(; β₂ = 0.999, δ = 0)
    opt = TrainingOptimizer(prob, x₀, CompositeMethod(adam, adam), C; rng = Xoshiro(22))
    foreach(_ -> step!!(opt, C), 1:50)
    copyto!(iterate(opt).Y1.A, rand(rng, StiefelManifold{T}, 5, 2).A)
    step!!(opt, C)
    # the first step of `Adam` has the length 1 in every coordinate
    @test maximum(abs, opt.solver.state.ξ.Y1.v) ≈ 1 rtol = 16 * eps(T)
    @test method_state(opt).Y1.t == 1 && method_state(opt).Y2.t == 51
end

@testset "empty arrays take a step that changes nothing, $T" for T in REAL_ELTYPES
    opt = TrainingOptimizer(QUAD, T[], Adam(), one(T))
    status = step!!(opt, one(T))
    @test status.code === MAXITERS && status.iterations == 1 && isempty(iterate(opt))

    prob = OptimizationProblem((x, p) -> sum(parent(x.K)) + sum(abs2, x.b .- p) / 2;
        gradient = (g, x, p) -> (g.K .= 1; g.b .= x.b .- p; nothing))
    x₀ = NetworkParameters((K = SkewSymMatrix(T[], 1), b = zeros(T, 1)))
    opt = TrainingOptimizer(prob, x₀, GradientMethod(), one(T); step_size = 1)
    status = step!!(opt, one(T))
    @test status.code === MAXITERS && status.iterations == 1
    @test iterate(opt).b == T[1] && iterate(opt).K == zeros(T, 1, 1)
end

# A composite that gives `method` to the vectors alone.
struct VectorMethod{M} <: GeometricOptimizers.AbstractCompositeMethod
    method::M
end
GeometricOptimizers.leafmethod(::VectorMethod, ::AbstractMatrix) = GradientMethod()
GeometricOptimizers.leafmethod(m::VectorMethod, ::AbstractVector) = m.method

@testset "what the constructor refuses, $T" for T in REAL_ELTYPES
    v = zeros(T, 2)
    Y = rand(Xoshiro(1), StiefelManifold{T}, 4, 2)
    Z = rand(Xoshiro(1), GrassmannManifold{T}, 4, 2)
    refused(x, method = GradientMethod(); prob = LIN, kw...) =
        try
            TrainingOptimizer(prob, x, method, one(T); step_size = 0.1, kw...)
            "accepted"
        catch e
            e isa ArgumentError ? e.msg : rethrow()
        end
    tree(; leaves...) = NetworkParameters((; a = v, layer = (; leaves...)))
    searching = GeometricSolvers.Backtracking()

    for method in (GradientMethod(; linesearch = searching), Adam(; linesearch = searching),
        MomentumMethod(; linesearch = searching), FactoredStiefelAdam(;
        linesearch = searching))
        x = method isa FactoredStiefelAdam ? Y : v
        @test occursin("`step_size`", refused(x, method))
        message = refused(tree(; x), CompositeMethod(method, method))
        @test occursin(r"^leaf `\w.*`step_size`", message)
    end

    # the leaves, each with its key
    lift = rand(Xoshiro(1), StiefelLieAlgHorMatrix{T}, 4, 2)
    for (leaf, phrase) in (
        (rand(SymplecticStiefelManifold{T}, 4, 2), "SymplecticStiefelManifold"),
        (rand(BiorthogonalManifold{T}, 4, 2), "BiorthogonalManifold"),
        (lift, "StiefelLieAlgHorMatrix"), (one(T), "not a tree leaf $T"),
        ([1, 2], "not a tree leaf Vector{Int64}"), ([true], "not a tree leaf Vector{Bool}"),
        (SymmetricMatrix([1], 1), "not a tree leaf Vector{Int64}"),
        (AbstractFloat[1.0], "not a tree leaf Vector{AbstractFloat}"),
        ((;), "cannot be empty"))
        for method in (GradientMethod(), CompositeMethod(GradientMethod(), Adam()))
            message = refused(NetworkParameters((; layer = (; leaf))), method)
            @test startswith(message, "leaf `layer.leaf`: ")
            @test occursin(phrase, message)
        end
    end
    @test occursin("cannot be empty", refused(NetworkParameters((;))))
    # the container itself refuses two element types
    @test_throws r"^ArgumentError: .*one element type" tree(; leaf = [1, 2])

    # a method that refuses a leaf
    for (leaf, method, phrase) in (
        (v, FactoredStiefelAdam(), "runs on `StiefelManifold` only"),
        (Y, Adam(; representation = Ambient()), "requires `Lift()`"),
        (Z, GradientMethod(; representation = Ambient(; metric = EuclideanMetric())),
        "supports `CanonicalMetric()` only"),
        (Y, DirectMomentum(), "runs a first-order method"))
        for m in (method, CompositeMethod(method, method))
            m isa DirectMomentum && continue
            message = refused(NetworkParameters((; layer = (; leaf))), m)
            @test startswith(message, "leaf `layer.leaf`: ")
            @test occursin(phrase, message)
        end
    end
    @test occursin("runs on `StiefelManifold` only", refused(tree(; Y), FactoredStiefelAdam()))
    @test occursin("runs on `StiefelManifold` only",
        refused(NetworkParameters((; Y)), FactoredStiefelAdam()))
    @test occursin("requires `Lift()`", refused(Y, Adam(; representation = Ambient())))
    @test occursin("runs a first-order method", refused(v, DirectMomentum()))
    @test_throws r"^ArgumentError: .* has no default step size" TrainingOptimizer(
        LIN, v, BFGS(), one(T))

    # a method that the loop does not run: on an array, on a tree, and on one leaf of a composite
    for (name, method) in (("Newton", Newton()), ("BFGS", BFGS()), ("DFP", DFP()),
        ("LBFGS", LBFGS()))
        layered = NetworkParameters((; layer = (; v, A = zeros(T, 2, 2))))
        composite = refused(layered, VectorMethod(method))
        @test startswith(composite, "leaf `layer.v`: ")
        for message in (refused(v, method), refused(layered, method), composite)
            @test occursin("a training step runs", message)
            @test occursin("not a `$name`", message)
            @test occursin("`solve`", message)
        end
    end

    # starts that are no tree
    for x in (SymmetricMatrix(v[1:1], 1), lift, rand(SymplecticStiefelManifold{T}, 4, 2),
        one(T), [1, 2], [true])
        @test startswith(refused(x), "a start is an `AbstractArray`")
    end
    for x in (v, Y)
        @test startswith(
            refused(x, CompositeMethod(Adam(), Adam())), "a CompositeMethod steps the leaves")
    end

    # a tree has no automatic gradient, and a solve takes no packed leaf
    ad = OptimizationProblem((x, p) -> sum(x.a))
    @test occursin("no automatic gradient", refused(tree(; v); prob = ad))
    packed = tree(; S = SymmetricMatrix(zeros(T, 1), 1))
    @test_throws r"^ArgumentError: .*tree leaf SymmetricMatrix is not supported" init(
        LIN, packed, GradientMethod(), one(T))

    # options of a solve
    for kw in ((; g_abstol = 1), (; max_iterations = 3), (; reorthonormalize_every = 2),
        (; retraction = Cayley()), (; observer = nothing), (; options = nothing))
        @test_throws r"^MethodError: no method matching .*got unsupported keyword"s TrainingOptimizer(
            LIN, v, GradientMethod(), one(T); kw...)
    end
    @test_throws r"^ArgumentError: step_size must be finite and positive" TrainingOptimizer(
        LIN, v, GradientMethod(), one(T); step_size = 0)
end

@testset "the defaults of the constructor, $T" for T in REAL_ELTYPES
    opt = TrainingOptimizer(OptimizationProblem((x, p) -> sum(abs2, x)), T[1], Adam())
    @test opt.step_size === Returns(T(default_step_size(Adam())))
    @test step!!(opt, nothing).f === one(T)
    # `rng` completes the section, and the global generator is not touched
    Y = rand(Xoshiro(1), StiefelManifold{T}, 6, 2)
    λ(seed) = TrainingOptimizer(QUAD, Y, Adam(); rng = Xoshiro(seed)).solver.state.pt.λ
    before = copy(Random.default_rng())
    @test λ(1) == λ(1) != λ(2)
    @test Random.default_rng() == before
end

@testset "a step is inferred, $T" for T in REAL_ELTYPES
    for x in (zeros(T, 3), zeros(T, 3, 2)), method in (GradientMethod(), Adam())

        opt = TrainingOptimizer(QUAD, x, method, one(T))
        @test @inferred(step!!(opt, one(T))) isa GeometricOptimizers.OptimizationStatus{T}
        @test @inferred(step!!(opt, one(T), 1)) isa
              GeometricOptimizers.OptimizationStatus{T}
    end
    batch = mixed_batch(T, 1)
    for method in (CompositeMethod(FactoredStiefelAdam(), Adam()),
        CompositeMethod(ScalarMomentAdam(; representation = Lift()), MomentumMethod()))
        opt = TrainingOptimizer(MIXED, mixed_tree(T), method, batch;
            step_size = LinearDecay(; η = 0.1, n = 9))
        @test @inferred(step!!(opt, batch)) isa GeometricOptimizers.OptimizationStatus{T}
    end
end

@testset "a step on a vector allocates nothing, $T" for T in REAL_ELTYPES
    f(x, p) = (s = zero(eltype(x)); for xᵢ in x
            s += abs2(xᵢ - p) / 2
        end; s)
    prob = OptimizationProblem(f; gradient = (g, x, p) -> (g .= x .- p; nothing))
    for n in (100, 10000), method in (GradientMethod(), Adam())

        opt = TrainingOptimizer(prob, zeros(T, n), method, one(T);
            step_size = DecayingStatic())
        @test min_allocated(step!!, opt, one(T)) == 0
        @test min_allocated(step!!, opt, one(T), 1) == 0
    end
    @test min_allocated(collect, zeros(T, 100)) > 0
end
