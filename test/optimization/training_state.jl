# The saved state of a training loop: a run that is saved and restored equals the run that is not, and an
# import that does not fit changes nothing.

using GeometricOptimizers
using GeometricOptimizers: Ambient, Lift, MAXITERS, NONFINITE, epoch_number, export_state,
                           import_state!!,
                           step!!
using Random: Xoshiro
using Test

include("../helpers/eltypes.jl")
include("../helpers/training_fixtures.jl")

iterate(opt) = opt.solver.state.x

# The values of an exported state in the order of its keys, and a deep comparison of two of them.
function same(a::NamedTuple, b::NamedTuple)
    keys(a) == keys(b) && all(map(same, values(a), values(b)))
end
same(a, b) = typeof(a) === typeof(b) && a == b
hosts(s::NamedTuple) = all(hosts, values(s))
hosts(s) = s isa Union{Array, Number}

const METHODS = (
    "GradientMethod" => GradientMethod(),
    "MomentumMethod" => MomentumMethod(; α = 0.5),
    "Adam" => Adam(),
    "AdamWithEuclideanDecay" => AdamWithEuclideanDecay(; λ = 0.2),
    "ScalarMomentAdam, Ambient" => ScalarMomentAdam(; representation = Ambient()),
    "ScalarMomentAdam, Lift" => ScalarMomentAdam(; representation = Lift()),
    "FactoredStiefelAdam and Adam" => CompositeMethod(FactoredStiefelAdam(), Adam()),
    "Adam and MomentumMethod" => CompositeMethod(Adam(), MomentumMethod(; α = 0.5)),
    "GradientMethod and ScalarMomentAdam" => CompositeMethod(
        GradientMethod(), ScalarMomentAdam())
)

function mixed_optimizer(::Type{T}, method; seed = 11, rng = Xoshiro(3)) where {T}
    TrainingOptimizer(MIXED, mixed_tree(T; seed), method, mixed_batch(T, 1);
        step_size = DecayingStatic(; η₁ = 1e-1, η₂ = 1e-2, n = 10), rng)
end
run!(opt, T, steps) = foreach(k -> step!!(opt, mixed_batch(T, k), 1 + k ÷ 4), steps)

@testset "10 steps equal 5, a save and 5: $name, $T" for T in REAL_ELTYPES,
    (name, method) in METHODS

    whole = mixed_optimizer(T, method)
    run!(whole, T, 1:10)
    first_half = mixed_optimizer(T, method)
    run!(first_half, T, 1:5)
    s = export_state(first_half)
    @test keys(s) == (:x, :method, :iterations, :epoch, :f_calls, :g_calls)
    @test hosts(s)
    # into an optimizer with another start, another `rng` and steps of its own
    second_half = mixed_optimizer(T, method; seed = 12, rng = Xoshiro(4))
    run!(second_half, T, 1:2)
    @test import_state!!(second_half, s) === second_half
    @test epoch_number(second_half) == 2
    @test same(export_state(second_half), s)
    run!(second_half, T, 6:10)
    @test host_leaves(iterate(second_half)) == host_leaves(iterate(whole))
    @test same(export_state(second_half), export_state(whole))
    @test second_half.solver.state.iterations == 10
    @test epoch_number(second_half) == epoch_number(whole) == 3
end

@testset "an optimizer without an epoch takes up the count of steps, $T" for T in REAL_ELTYPES
    lin = OptimizationProblem(
        (x, p) -> p * sum(x); gradient = (g, x, p) -> (g .= p; nothing))
    build() = TrainingOptimizer(lin, zeros(T, 1), GradientMethod(), one(T);
        step_size = LinearDecay(; η = 1, n = 5, warmup = 2))
    opt = build()
    foreach(_ -> step!!(opt, one(T)), 1:3)
    other = import_state!!(build(), export_state(opt))
    step!!(other, one(T))
    @test iterate(other) == T[-11 // 4]
    @test export_state(other).method == (;)
end

@testset "the layout of the exported state, $T" for T in REAL_ELTYPES
    opt = mixed_optimizer(T, CompositeMethod(FactoredStiefelAdam(), Adam()))
    run!(opt, T, 1:2)
    s = export_state(opt)
    @test s.x.L1.Y isa Matrix{T} && s.x.L1.Y == iterate(opt).L1.Y.A
    @test s.x.L2.S isa Vector{T} && s.x.L2.S == parent(iterate(opt).L2.S)
    @test keys(s.method.L1.Y) == (:A₁, :K₁, :V_W, :v_K, :t)
    @test keys(s.method.L2.W) == (:m₁, :rms₂, :t)
    @test (s.iterations, s.epoch, s.f_calls, s.g_calls) === (2, 1, 2, 2)
    lift = mixed_optimizer(T, Adam())
    run!(lift, T, 1:2)
    s = export_state(lift)
    @test keys(s.x.L1.Y) == (:Y, :λ) && size(s.x.L1.Y.λ) == (6, 4)
    @test s.method.m₁.L1.Y isa Vector{T} && s.method.t === 2
    scalar = export_state(mixed_optimizer(T, ScalarMomentAdam()))
    @test scalar.method.rms₂ === zero(T)
    @test keys(export_state(mixed_optimizer(T, MomentumMethod())).method) == (:p,)
end

@testset "no array is shared: $name, $T" for T in REAL_ELTYPES, (name, method) in METHODS

    opt = mixed_optimizer(T, method)
    run!(opt, T, 1:3)
    s = export_state(opt)
    copy_of_s = deepcopy(s)
    run!(opt, T, 4:4)
    @test same(s, copy_of_s)
    import_state!!(opt, s)
    run!(opt, T, 4:4)
    @test same(s, copy_of_s)
end

@testset "an edit before the export: $name, $T" for T in REAL_ELTYPES,
    (name, method) in METHODS

    opt = mixed_optimizer(T, method)
    run!(opt, T, 1:3)
    copyto!(iterate(opt).L1.Y.A, rand(Xoshiro(31), StiefelManifold{T}, 6, 2).A)
    iterate(opt).L2.b .+= 1
    other = mixed_optimizer(T, method; seed = 12, rng = Xoshiro(4))
    import_state!!(other, export_state(opt))
    run!(opt, T, 4:4)
    run!(other, T, 4:4)
    @test host_leaves(iterate(opt)) == host_leaves(iterate(other))
    @test same(export_state(opt), export_state(other))
end

# `s` with the entry at `path` replaced by `f` of it.
replaced(s, path::Tuple{}, f) = f(s)
function replaced(s, path, f)
    k = first(path)
    merge(s, NamedTuple{(k,)}((replaced(s[k], Base.tail(path), f),)))
end
without(k) = nt -> Base.structdiff(nt, NamedTuple{(k,)}((nothing,)))

@testset "an import that does not fit is refused, $T" for T in REAL_ELTYPES
    other = T === Float32 ? Float64 : Float32
    for method in (Adam(), CompositeMethod(FactoredStiefelAdam(), Adam()))
        opt = mixed_optimizer(T, method)
        run!(opt, T, 1:2)
        before = export_state(opt)
        run!(opt, T, 3:3)
        s = export_state(opt)
        import_state!!(opt, before)
        refuse(t, phrase) = begin
            message = try
                import_state!!(opt, t)
                "accepted"
            catch e
                e isa ArgumentError ? e.msg : rethrow()
            end
            @test occursin(phrase, message)
            @test same(export_state(opt), before)
        end
        for k in keys(s)
            refuse(without(k)(s), "the exported state has the keys")
        end
        refuse(merge(s, (; rng = 1)), "the exported state has the keys")
        refuse((1, 2), "the exported state has the keys")
        refuse(replaced(s, (:x, :L2), without(:b)), "the entry `x.L2` of the exported state")
        refuse(replaced(s, (:x, :L2), nt -> merge(nt, (; c = nt.b))), "the entry `x.L2`")
        refuse(replaced(s, (:x, :L2, :W), permutedims), "the entry `x.L2.W`")
        refuse(replaced(s, (:x, :L2, :W), W -> other.(W)), "the entry `x.L2.W`")
        refuse(replaced(s, (:x, :L2, :W), W -> 1), "the entry `x.L2.W`")
        # the last entries of the walk, after everything that a partial write could reach
        refuse(replaced(s, (:g_calls,), float), "the entry `g_calls`")
        refuse(replaced(s, (:iterations,), _ -> true), "the entry `iterations`")
        path = method isa Adam ? (:method, :t) : (:method, :L2, :Up, :t)
        refuse(replaced(s, path, float), "the entry `$(join(path, '.'))`")
        for foreign in (GradientMethod(), MomentumMethod(), ScalarMomentAdam(;
            representation = Lift()))
            state = export_state(mixed_optimizer(T, foreign))
            refuse(merge(s, (; state.method)), "the entry `method")
        end
    end
end

@testset "an import does not tell apart two methods with one layout, $T" for T in REAL_ELTYPES
    methods = (Adam(), AdamWithEuclideanDecay(; λ = 0.2))
    for (from, to) in (methods, reverse(methods))
        opt = mixed_optimizer(T, from)
        run!(opt, T, 1:2)
        s = export_state(opt)
        other = import_state!!(mixed_optimizer(T, to; seed = 12), s)
        @test same(export_state(other), s)
    end
end

@testset "the entries are paired by key, $T" for T in REAL_ELTYPES
    turned(s::NamedTuple) = NamedTuple{reverse(keys(s))}(map(turned, reverse(values(s))))
    turned(s) = s
    for (_, method) in METHODS
        opt = mixed_optimizer(T, method)
        run!(opt, T, 1:3)
        s = export_state(opt)
        @test keys(turned(s).x.L2) == (:Up, :Lo, :K, :S, :b, :W)
        other = import_state!!(mixed_optimizer(T, method; seed = 12), turned(s))
        @test same(export_state(other), s)
    end
end

@testset "an import takes any array with the same entries, and tests no value, $T" for T in REAL_ELTYPES
    quad = OptimizationProblem((x, p) -> sum(abs2, x .- p) / 2;
        gradient = (g, x, p) -> (g .= x .- p; nothing))
    opt = TrainingOptimizer(quad, zeros(T, 2), GradientMethod(), one(T))
    step!!(opt, one(T))
    s = export_state(opt)
    import_state!!(opt, merge(s, (; x = view(T[5, 6, 7], 2:3))))
    @test iterate(opt) == T[6, 7]
    import_state!!(opt, merge(s, (; x = T[NaN, 1])))
    status = step!!(opt, one(T))
    @test status.code === NONFINITE && status.iterations == 1 && status.stepnorm == 0
end

@testset "an import of a NaN in a `Lift` leaf, $T" for T in REAL_ELTYPES
    Y = rand(Xoshiro(1), StiefelManifold{T}, 5, 2)
    C = T.(randn(Xoshiro(2), 5, 2))
    lin = OptimizationProblem(
        (x, p) -> sum(x.A .* p); gradient = (g, x, p) -> (g .= p; nothing))
    opt = TrainingOptimizer(lin, Y, Adam(), C; step_size = 0.1, rng = Xoshiro(3))
    step!!(opt, C)
    step!!(opt, C)
    s = export_state(opt)
    with_nan(A) = (B = copy(A); B[1, 1] = T(NaN); B)

    # only in the complement: a new one is drawn, and the moments start again
    import_state!!(opt, merge(s, (; x = (; s.x.Y, λ = with_nan(s.x.λ)))))
    status = step!!(opt, C)
    @test status.code === MAXITERS && status.iterations == 3
    after = export_state(opt)
    @test after.method.t == 1
    @test all(isfinite, after.x.Y) && all(isfinite, after.x.λ)

    # in the point: no step
    import_state!!(opt, merge(s, (; x = (; Y = with_nan(s.x.Y), s.x.λ))))
    @test step!!(opt, C).code === NONFINITE
end

@testset "held-out stopping with a save at each new best, $T" for T in REAL_ELTYPES
    opt = mixed_optimizer(T, Adam())
    stop = HeldOutStopping(2)
    best, iterates = export_state(opt), []
    stopped_at = 0
    for (check, loss) in enumerate((3, 2, 4, 5, 1))
        run!(opt, T, check:check)
        push!(iterates, host_leaves(iterate(opt)))
        stops = stop(loss)
        stop.checks_since_best == 0 && (best = export_state(opt))
        stops && (stopped_at = check; break)
    end
    @test stopped_at == 4
    import_state!!(opt, best)
    @test host_leaves(iterate(opt)) == iterates[2] != iterates[4]
end
