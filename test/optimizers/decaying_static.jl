using GeometricOptimizers
using GeometricOptimizers: Adam, AdamOptimizerWithDecay, AdamWithEuclideanDecay, Cayley,
                           CompositeMethod, DecayingStatic, DirectMomentum,
                           DirectScalarMomentAdam, FactoredStiefelAdam, GradientMethod,
                           NetworkParameters, StiefelManifold, TrainingOptimizer, check,
                           default_linesearch, direction, epoch_number, first_moment,
                           increase_iteration_number!, isconverged, iteration_number,
                           linesearch, optimization_step!, second_moment, status, step_size
using SimpleSolvers: Static, l2norm, method
using Test
import Random

include("../helpers/eltypes.jl")

# `AdamOptimizerWithDecay` is a convenience pairing, not a method: everything below therefore checks
# that it *is* `Adam` plus `DecayingStatic` and nothing else. The schedule itself is tested in
# `manifold_linesearch_tests.jl`; what is new here is the pairing, the argument forwarding, and the
# claim that it reproduces the method of the same name in `GeometricMachineLearning`.

# same sphere problem as `manifold_linesearch_tests.jl`; see there for why the RNG is seeded. The
# target is converted to the element type of the point, so that a `Float32` objective stays `Float32`.
# The start `e₁` is integer-valued, and the minimizer `e₃` is the exact answer; the iterates between
# them are not exact in either precision.
const TARGET = [0.0, 0.0, 1.2]
minimizer(::Type{T}) where {T} = StiefelManifold(T[0.0; 0.0; 1.0;;])
f(x::StiefelManifold{T}) where {T} = l2norm(vec(x), T.(TARGET))
function x₀(::Type{T} = Float64) where {T}
    Random.seed!(1234)
    StiefelManifold(T[1.0; 0.0; 0.0;;])
end

@testset "AdamOptimizerWithDecay pairs Adam with DecayingStatic" begin
    o = AdamOptimizerWithDecay(1000)

    @test keys(o) == (:algorithm, :linesearch)
    @test o.algorithm isa Adam
    @test o.linesearch isa DecayingStatic

    # it adds no schedule of its own -- this is the same object the two arguments would build, all
    # four fields of it, and `Adam` likewise gets nothing but its own defaults
    @test o.linesearch == DecayingStatic(; η₁ = 1.0e-2, η₂ = 1.0e-6, n = 1000)
    @test o.algorithm == Adam()
end

@testset "AdamOptimizerWithDecay forwards every argument" begin
    o = AdamOptimizerWithDecay(
        500; η₁ = 1.0e-1, η₂ = 1.0e-4, β₁ = 8.0e-1, β₂ = 9.0e-1, δ = 1.0e-6)

    @test o.algorithm.β₁ == 8.0e-1                  # β₁, β₂, δ go to Adam ...
    @test o.algorithm.β₂ == 9.0e-1
    @test o.algorithm.δ == 1.0e-6
    @test o.linesearch.η₁ == 1.0e-1                 # ... η₁, η₂, n_epochs to the line search
    @test o.linesearch.η₂ == 1.0e-4
    @test o.linesearch.n == 500

    # everything that is not the schedule goes to `Adam`, so `Adam`'s defaults are not copied here
    # and cannot drift from it -- and a name `Adam` does not know is an error rather than a silent
    # no-op, which is what a call migrated from GML's `ρ₁`/`ρ₂` runs into
    @test_throws MethodError AdamOptimizerWithDecay(10; ρ₁ = 8.0e-1)

    # the assertions belong to `DecayingStatic` and have to survive the forwarding
    @test_throws AssertionError AdamOptimizerWithDecay(10; η₁ = 1.0e-6, η₂ = 1.0e-2)
    @test_throws AssertionError AdamOptimizerWithDecay(0)
end

@testset "change_precision computes γ in the element type, $T" for T in REAL_ELTYPES
    # neither half carries the element type of the parameters; the optimizer converts both, and
    # `change_precision` computes `γ` in `T` rather than rounding the `Float64` one
    o₁₀ = AdamOptimizerWithDecay(10)
    ls = GeometricOptimizers.change_precision(T, o₁₀.linesearch)
    @test ls isa DecayingStatic{T}
    @test eltype(ls.γ) == T
    @test ls.γ === T(exp(log(T(1.0e-6) / T(1.0e-2)) / 10))
end

@testset "AdamOptimizerWithDecay reproduces GML's schedule, $T" for T in REAL_ELTYPES
    # `GeometricMachineLearning`'s method of this name stored γ = exp(log(η₂/η₁)/n_epochs) and took
    # the step η₁·γ^t in iteration t. This is the claim that let GML delete it, which it did in 0.5;
    # these assertions are what that deletion rests on, so they stay.
    n_epochs, η₁, η₂ = 100, 1.0e-2, 1.0e-6
    γ_gml = exp(log(η₂ / η₁) / n_epochs)
    o = AdamOptimizerWithDecay(n_epochs; η₁ = η₁, η₂ = η₂)

    # the pairing itself is built in `Float64` whatever `T` is; `T` enters through the optimizer below
    for t in (0, 1, 7, 50, 99, 100, 250)
        @test step_size(o.linesearch, t) ≈ η₁ * γ_gml^t
    end

    # The formula is only half of the claim: the two also have to agree on *which* `t` the first step
    # uses, and neither of them uses `t = 0`. GML increments `o.step` before `update!`, so its first
    # step is η₁γ¹; this one's is too, because `solve!` calls `increase_iteration_number!` before
    # `solver_step!`. The line below is how `solver_step!` asks for `α`.
    x = x₀(T)
    state = OptimizerState(o.algorithm, x)
    opt = Optimizer(x, f; retraction = Cayley(), o...)

    for t in 1:3
        increase_iteration_number!(state)
        @test iteration_number(state) == t
        α = solve(linesearch(opt), one(T), (x = x, state = state))
        @test eltype(α) == T
        # the default `≈`, whose `rtol` is `√eps(T)`: the schedule is converted once to `T`
        @test α ≈ η₁ * γ_gml^t
    end

    # GML's defaults are `Float32` literals ρ₁ = 9f-1, ρ₂ = 9.9f-1, δ = 1f-8, which are Adam's; the
    # optimizer converts the pairing to the element type of the parameters, to the literal in `T`
    @test opt.algorithm.β₁ === T(9.0e-1)
    @test opt.algorithm.β₂ === T(9.9e-1)
    @test opt.algorithm.δ === T(1.0e-8)
    @test method(linesearch(opt)).η₁ === T(1.0e-2)
    @test method(linesearch(opt)).η₂ === T(1.0e-6)
end

@testset "AdamOptimizerWithDecay splats into Optimizer and converges, $T" for T in REAL_ELTYPES
    # `manifold_linesearch_tests.jl` already runs this solve with the line search built by hand; what
    # it does not cover, and this does, is that the pairing reaches `Optimizer` through a splat and
    # that `OptimizerState` accepts the `algorithm` half of it.
    o = AdamOptimizerWithDecay(400; η₁ = 0.1, η₂ = 1.0e-8)
    x = x₀(T)
    state = OptimizerState(o.algorithm, x)
    opt = Optimizer(x, f; retraction = Cayley(), o...)

    result = solve!(x, state, opt)

    @test eltype(x) == T
    @test isconverged(status(result))
    @test iteration_number(state) < 1000            # the decaying step terminates on a criterion
    # It stops on `f_converged`, once a step changes `f` by under `f_suctol |f| = 2eps(T) |f|`: with
    # `|∇f| ≈ 6d` at a distance `d ≈ 1e-4` and `f ≈ 0.2`, that is a step of a few hundred `eps(T)`.
    # Measured `928eps(T)` in `Float64` and `432eps(T)` in `Float32`.
    @test status(result).rxₐ < 10_000eps(T)
    # In `Float64` the distance at the stop is set by the schedule and not by `T`: once `η` has
    # decayed, Adam's second moment (`β₂ = 0.999`, a memory of about 1000 iterations) still holds the
    # early gradients, so the step shrinks faster than the distance and the solve stops short of the
    # minimizer, at 1.2e-4 (`7900√eps(Float64)`); so that part of the tolerance is the literal `1e-3`. In
    # `Float32` it is 5.3e-4 (`1.5√eps(Float32)`), hence `10√eps(T)`. The assertion holds at the start
    # of this file and is not a bound over starts: over 20 perturbed starts the distance reaches
    # 1.4e-3 in `Float64` and 1.8e-3 in `Float32`.
    @test isapprox(x, minimizer(T); atol = max(T(1.0e-3), 10 * sqrt(eps(T))))
    # and stays on the manifold: the round-off of a few hundred Cayley steps, measured `9.5eps(T)`
    # in `Float64` and `1.0eps(T)` in `Float32`, and at most `20eps(T)` over 20 nearby starts
    @test check(x) < 100eps(T)
end

@testset "learning-rate decay is not weight decay" begin
    # The two decays share a word and nothing else: this one leaves the weights alone and the other
    # leaves the learning rate alone. See `docs/src/weight_decay.md`.
    @test AdamOptimizerWithDecay(100).algorithm isa Adam
    @test !(AdamOptimizerWithDecay(100).algorithm isa AdamWithEuclideanDecay)
    @test !hasproperty(AdamOptimizerWithDecay(100).algorithm, :λ)

    # `AdamWithEuclideanDecay` has a fixed learning rate, i.e. no schedule at all
    @test default_linesearch(Float64, AdamWithEuclideanDecay()) isa Static

    # and they compose: the decayed schedule can drive a weight-decaying method
    o = Optimizer(x₀(), f; algorithm = AdamWithEuclideanDecay(; λ = 0.0),
        linesearch = AdamOptimizerWithDecay(400).linesearch)
    @test method(linesearch(o)) isa DecayingStatic
end

@testset "per-epoch schedule stays constant within an epoch and hits η₂ at epoch n, $T" for T in REAL_ELTYPES
    η₁, η₂, n, b = T(1.0e-2), T(1.0e-4), 5, 4
    γ = T(exp(log(η₂ / η₁) / n))
    schedule = DecayingStatic(; η₁, η₂, n)

    # 1. FirstOrderMethod (`GradientMethod` on a vector): alternating unit gradients from `0` keep
    #    `x` near zero so `abs(x[1] - x_before[1])` recovers the step size without cancellation.
    x = zeros(T, 3)
    opt = TrainingOptimizer(x; algorithm = GradientMethod(), linesearch = schedule)
    @test epoch_number(opt) == 0
    step = 0
    for k in 1:n
        expected = γ^k * η₁
        steps_in_epoch = T[]
        for j in 1:b
            step += 1
            sgn = isodd(step) ? one(T) : -one(T)
            x_before = copy(x)
            optimization_step!(x, opt, T[sgn, 0, 0], k)
            push!(steps_in_epoch, sgn * (x_before[1] - x[1]))
            @test epoch_number(opt) == k
            @test iteration_number(opt.state) == (k - 1) * b + j
        end
        @test all(α -> isapprox(α, expected; rtol = 8 * eps(T)), steps_in_epoch)
        @test all(α -> isapprox(α, steps_in_epoch[1]; rtol = 8 * eps(T)), steps_in_epoch)
        if k == n
            @test isapprox(steps_in_epoch[end], η₂; rtol = 8 * eps(T))
        end
    end

    # 2. `AdamOptimizerWithDecay` on a vector: for a constant gradient `g = fill(1, 4)`, the
    #    bias-corrected moments stay `m₁ = g` and `m₂ = g.^2`, so the scaled direction is
    #    `-α / (1 + δ)`. Check both the scaled direction (no cancellation) and the updated `x`.
    x_adam = zeros(T, 4)
    opt_adam = TrainingOptimizer(x_adam; AdamOptimizerWithDecay(n; η₁, η₂)...)
    g_adam = fill(one(T), 4)
    for k in 1:n
        expected = γ^k * η₁
        steps_in_epoch = T[]
        for j in 1:b
            x_before = copy(x_adam)
            optimization_step!(x_adam, opt_adam, g_adam, k)
            α_eff = -direction(opt_adam.cache)[1] * (one(T) + opt_adam.method.δ)
            push!(steps_in_epoch, α_eff)
            @test isapprox(
                x_adam[1], x_before[1] - expected / (one(T) + opt_adam.method.δ);
                rtol = 8 * eps(T))
            @test epoch_number(opt_adam) == k
            @test iteration_number(opt_adam.state) == (k - 1) * b + j
        end
        @test all(α -> isapprox(α, expected; rtol = 8 * eps(T)), steps_in_epoch)
        if k == n
            @test isapprox(steps_in_epoch[end], η₂; rtol = 8 * eps(T))
        end
    end

    # 3. `DirectStiefelMethod` (`DirectMomentum(; α = 0)` on `St(2, 4)`): alternating tangent
    #    gradients in the `(e₁, e₃)` plane keep `θ` near `0` so `Δθ = -2 atan(sgn * α / 2)`
    #    recovers `α` without cancellation.
    Y = StiefelManifold(T[1 0; 0 1; 0 0; 0 0])
    opt_st = TrainingOptimizer(Y; algorithm = DirectMomentum(; α = 0.0), linesearch = schedule)
    @test epoch_number(opt_st) == 0
    step = 0
    for k in 1:n
        expected = γ^k * η₁
        steps_in_epoch = T[]
        for j in 1:b
            step += 1
            sgn = isodd(step) ? one(T) : -one(T)
            θ_before = atan(Y.A[3, 1], Y.A[1, 1])
            G_tan = sgn .* T[-sin(θ_before) 0; 0 0; cos(θ_before) 0; 0 0]
            optimization_step!(Y, opt_st, G_tan, k)
            θ_after = atan(Y.A[3, 1], Y.A[1, 1])
            α_eff = -2 * sgn * tan((θ_after - θ_before) / 2)
            push!(steps_in_epoch, α_eff)
            @test epoch_number(opt_st) == k
            @test iteration_number(opt_st.state) == (k - 1) * b + j
        end
        @test all(α -> isapprox(α, expected; rtol = 8 * eps(T)), steps_in_epoch)
        if k == n
            @test isapprox(steps_in_epoch[end], η₂; rtol = 8 * eps(T))
        end
    end

    # 4. `CompositeMethod` over a mixed parameter set (`DirectScalarMomentAdam` + `GradientMethod`).
    ps = NetworkParameters((
        L1 = (weight = StiefelManifold(T[3 // 5 0; 4 // 5 0; 0 3 // 5; 0 4 // 5; 0 0]),),
        L2 = (b = zeros(T, 3),)))
    opt_comp = TrainingOptimizer(ps;
        algorithm = CompositeMethod(DirectScalarMomentAdam(), GradientMethod()),
        linesearch = schedule)
    @test epoch_number(opt_comp) == 0
    step = 0
    for k in 1:n
        expected = γ^k * η₁
        steps_in_epoch = T[]
        for j in 1:b
            step += 1
            sgn = isodd(step) ? one(T) : -one(T)
            dp_comp = NetworkParameters((
                L1 = (weight = T[1 0; -1 2; 0 -1; 2 1; -1 1] ./ T(10),),
                L2 = (b = T[sgn, 0, 0],)))
            b_before = copy(ps.L2.b)
            optimization_step!(ps, opt_comp, dp_comp, k)
            push!(steps_in_epoch, sgn * (b_before[1] - ps.L2.b[1]))
            @test epoch_number(opt_comp) == k
            @test iteration_number(opt_comp.state.L1.weight) == (k - 1) * b + j
            @test iteration_number(opt_comp.state.L2.b) == (k - 1) * b + j
        end
        @test all(α -> isapprox(α, expected; rtol = 8 * eps(T)), steps_in_epoch)
        if k == n
            @test isapprox(steps_in_epoch[end], η₂; rtol = 8 * eps(T))
        end
    end
end

@testset "Adam's moments under an epoch index still count steps, $T" for T in REAL_ELTYPES
    β₁, β₂, δ = T(0.9), T(0.99), T(1.0e-8)
    η₁, η₂, n, b = T(1.0e-2), T(1.0e-4), 4, 3

    x_epoch = T[1, -2, 3, -1]
    x_plain = copy(x_epoch)
    opt_epoch = TrainingOptimizer(x_epoch;
        algorithm = Adam(; β₁, β₂, δ),
        linesearch = DecayingStatic(; η₁, η₂, n))
    opt_plain = TrainingOptimizer(x_plain;
        algorithm = Adam(; β₁, β₂, δ),
        linesearch = Static(η₁))

    # Track explicit moments with step count `t` and a control that wrongly uses `epoch`.
    m₁_step, m₂_step = zeros(T, 4), zeros(T, 4)
    m₁_wrong, m₂_wrong = zeros(T, 4), zeros(T, 4)
    t = 0
    for epoch in 1:n
        for j in 1:b
            t += 1
            g = T[t + 1, -(2t - 1), t - 3, 2 * j + epoch] ./ T(10)
            optimization_step!(x_epoch, opt_epoch, g, epoch)
            optimization_step!(x_plain, opt_plain, g)

            m₁_step = ((β₁ - β₁^t) / (one(T) - β₁^t)) .* m₁_step .+
                      ((one(T) - β₁) / (one(T) - β₁^t)) .* g
            m₂_step = ((β₂ - β₂^t) / (one(T) - β₂^t)) .* m₂_step .+
                      ((one(T) - β₂) / (one(T) - β₂^t)) .* (g .^ 2)

            m₁_wrong = ((β₁ - β₁^epoch) / (one(T) - β₁^epoch)) .* m₁_wrong .+
                       ((one(T) - β₁) / (one(T) - β₁^epoch)) .* g
            m₂_wrong = ((β₂ - β₂^epoch) / (one(T) - β₂^epoch)) .* m₂_wrong .+
                       ((one(T) - β₂) / (one(T) - β₂^epoch)) .* (g .^ 2)

            @test isapprox(first_moment(opt_epoch.state), first_moment(opt_plain.state);
                rtol = 8 * eps(T))
            @test isapprox(second_moment(opt_epoch.state), second_moment(opt_plain.state);
                rtol = 8 * eps(T))
            @test isapprox(first_moment(opt_epoch.state), m₁_step; rtol = 64 * eps(T))
            @test isapprox(second_moment(opt_epoch.state), m₂_step; rtol = 64 * eps(T))

            # Control: once `t > epoch`, plugging `epoch` into the bias correction disagrees.
            if t > epoch
                @test !isapprox(first_moment(opt_epoch.state), m₁_wrong; rtol = 1.0e-3)
                @test !isapprox(second_moment(opt_epoch.state), m₂_wrong; rtol = 1.0e-3)
            end
        end
    end

    # Direct Stiefel Adam methods also keep bias correction on the step counter.
    for Method in (DirectScalarMomentAdam, FactoredStiefelAdam)
        Y = StiefelManifold(T[3 // 5 0; 4 // 5 0; 0 3 // 5; 0 4 // 5; 0 0])
        opt_d = TrainingOptimizer(Y; algorithm = Method(; β₁, β₂, δ),
            linesearch = DecayingStatic(; η₁, η₂, n))
        m₂_step = zero(T)
        m₂_wrong = zero(T)
        for j in 1:3
            G = T[j - 2 1 - j; 2j - 5 j; -j 3 - j; 1 -2; j - 3 2j - 1] ./ T(10)
            r = rgrad(Y, G, opt_d.method.metric)
            nrm2 = sum(abs2, r)
            optimization_step!(Y, opt_d, G, 1)
            @test iteration_number(opt_d.state) == j
            @test epoch_number(opt_d) == 1
            if Method === DirectScalarMomentAdam
                m₂_step = ((β₂ - β₂^j) / (one(T) - β₂^j)) * m₂_step +
                          ((one(T) - β₂) / (one(T) - β₂^j)) * nrm2
                m₂_wrong = ((β₂ - β₂^1) / (one(T) - β₂^1)) * m₂_wrong +
                           ((one(T) - β₂) / (one(T) - β₂^1)) * nrm2
                @test isapprox(opt_d.state.v, m₂_step; rtol = 64 * eps(T))
                j ≥ 2 && @test !isapprox(opt_d.state.v, m₂_wrong; rtol = 1.0e-3)
            end
        end
    end
end

# Recorded on commit `7fc64c534a6c204f307b6833acca099ba6ab7654`, Julia 1.13.5,
# `Base.JLOptions().check_bounds == 0`.
const _RECORDED_DIRECT_ITERATES = Dict(
    Float64 => (
        vec = [0.49355179957445444, -0.993481990713693, 1.5032525698991102,
            -0.49799490231762933],
        st = [0.5989468518371177 0.0004209765363630542;
              0.8007804161032098 -0.001778482873648483;
              0.0025883328055153984 0.5969598752870416;
              -0.00045802735972029295 0.8022659551154251;
              0.0025464886022531622 -0.002214573872871303],
        comp_b = [0.49355179957445444, -0.993481990713693, 1.5032525698991102]
    ),
    Float32 => (
        vec = Float32[0.4935518, -0.99348205, 1.5032526, -0.4979949],
        st = Float32[0.59894687 0.00042097643;
                     0.8007805 -0.0017784827;
                     0.0025883326 0.59695995;
                     -0.00045802744 0.80226594;
                     0.0025464883 -0.002214574],
        comp_b = Float32[0.4935518, -0.99348205, 1.5032526]
    )
)

@testset "direct optimization_step! without epoch matches recorded direct-step iterates, $T" for T in REAL_ELTYPES
    ref = _RECORDED_DIRECT_ITERATES[T]
    schedule = DecayingStatic(; η₁ = 1.0e-2, η₂ = 1.0e-4, n = 5)

    # 1. Vector + Adam
    x_vec = T[1, -2, 3, -1] ./ T(2)
    opt_vec = TrainingOptimizer(x_vec; algorithm = Adam(), linesearch = schedule)
    for k in 1:5
        g = T[k, -(k + 1), 2k - 3, 1 - k] ./ T(10)
        optimization_step!(x_vec, opt_vec, g)
    end
    @test isapprox(x_vec, ref.vec; rtol = 8 * eps(T))
    @test epoch_number(opt_vec) == 0
    @test iteration_number(opt_vec.state) == 5

    # Explicit `nothing` matches omitting the argument.
    x_vec_nothing = T[1, -2, 3, -1] ./ T(2)
    opt_vec_nothing = TrainingOptimizer(
        x_vec_nothing; algorithm = Adam(), linesearch = schedule)
    for k in 1:5
        g = T[k, -(k + 1), 2k - 3, 1 - k] ./ T(10)
        optimization_step!(x_vec_nothing, opt_vec_nothing, g, nothing)
    end
    @test x_vec_nothing == x_vec
    @test epoch_number(opt_vec_nothing) == 0

    # 2. StiefelManifold + DirectScalarMomentAdam
    Y = StiefelManifold(T[3 // 5 0; 4 // 5 0; 0 3 // 5; 0 4 // 5; 0 0])
    opt_st = TrainingOptimizer(Y; algorithm = DirectScalarMomentAdam(), linesearch = schedule)
    for k in 1:5
        g = T[k - 2 1 - k; 2k - 5 k; -k 3 - k; 1 -2; k - 3 2k - 1] ./ T(10)
        optimization_step!(Y, opt_st, g)
    end
    @test isapprox(Y.A, ref.st; rtol = 8 * eps(T))
    @test epoch_number(opt_st) == 0
    @test iteration_number(opt_st.state) == 5

    # 3. NetworkParameters + CompositeMethod(DirectScalarMomentAdam(), Adam())
    ps = NetworkParameters((
        L1 = (weight = StiefelManifold(T[3 // 5 0; 4 // 5 0; 0 3 // 5; 0 4 // 5; 0 0]),),
        L2 = (b = T[1, -2, 3] ./ T(2),)))
    opt_comp = TrainingOptimizer(ps;
        algorithm = CompositeMethod(DirectScalarMomentAdam(), Adam()),
        linesearch = schedule)
    for k in 1:5
        dp = NetworkParameters((
            L1 = (weight = T[k - 2 1 - k; 2k - 5 k; -k 3 - k; 1 -2; k - 3 2k - 1] ./ T(10),),
            L2 = (b = T[k, -(k + 1), 2k - 3] ./ T(10),)))
        optimization_step!(ps, opt_comp, dp)
    end
    @test isapprox(ps.L1.weight.A, ref.st; rtol = 8 * eps(T))
    @test isapprox(ps.L2.b, ref.comp_b; rtol = 8 * eps(T))
    @test epoch_number(opt_comp) == 0
    @test iteration_number(opt_comp.state.L1.weight) == 5
    @test iteration_number(opt_comp.state.L2.b) == 5
end

@testset "stored epoch index survives two loops and resumes, $T" for T in REAL_ELTYPES
    η₁, η₂, n, b = T(1.0e-2), T(1.0e-4), 5, 3
    γ = T(exp(log(η₂ / η₁) / n))
    schedule = DecayingStatic(; η₁, η₂, n)

    # First-order vector path: two loops (3 epochs + 2 epochs) vs one continuous 5-epoch loop.
    # Alternating unit gradients from `0` keep `x` near zero so the step lengths extract cleanly.
    x_split = zeros(T, 3)
    opt_split = TrainingOptimizer(x_split; algorithm = GradientMethod(), linesearch = schedule)
    x_one = copy(x_split)
    opt_one = TrainingOptimizer(x_one; algorithm = GradientMethod(), linesearch = schedule)

    e₀ = epoch_number(opt_split)
    @test e₀ == 0
    step = 0
    for k in 1:3
        for _ in 1:b
            step += 1
            sgn = isodd(step) ? one(T) : -one(T)
            optimization_step!(x_split, opt_split, T[sgn, 0, 0], e₀ + k)
        end
    end
    @test epoch_number(opt_split) == 3
    @test iteration_number(opt_split.state) == 9

    # Second loop resumes from `epoch_number(opt_split) == 3`.
    e₁ = epoch_number(opt_split)
    @test e₁ == 3
    step_at_4 = zero(T)
    step_at_5 = zero(T)
    for k in 1:2
        for _ in 1:b
            step += 1
            sgn = isodd(step) ? one(T) : -one(T)
            x_before = copy(x_split)
            optimization_step!(x_split, opt_split, T[sgn, 0, 0], e₁ + k)
            if k == 1
                step_at_4 = sgn * (x_before[1] - x_split[1])
            else
                step_at_5 = sgn * (x_before[1] - x_split[1])
            end
        end
    end
    @test epoch_number(opt_split) == 5
    @test iteration_number(opt_split.state) == 15
    @test isapprox(step_at_4, γ^4 * η₁; rtol = 8 * eps(T))
    @test !isapprox(step_at_4, γ * η₁; rtol = 1.0e-2)
    @test isapprox(step_at_5, η₂; rtol = 8 * eps(T))

    step = 0
    for k in 1:5, _ in 1:b

        step += 1
        sgn = isodd(step) ? one(T) : -one(T)
        optimization_step!(x_one, opt_one, T[sgn, 0, 0], k)
    end
    @test isapprox(x_split, x_one; rtol = 8 * eps(T))

    # Direct Stiefel and Composite paths also survive two loops and match one continuous loop.
    Y_split = StiefelManifold(T[3 // 5 0; 4 // 5 0; 0 3 // 5; 0 4 // 5; 0 0])
    Y_one = StiefelManifold(copy(Y_split.A))
    opt_Y_split = TrainingOptimizer(
        Y_split; algorithm = DirectScalarMomentAdam(), linesearch = schedule)
    opt_Y_one = TrainingOptimizer(
        Y_one; algorithm = DirectScalarMomentAdam(), linesearch = schedule)
    G_st(step) = T[step - 2 1 - step; 2step - 5 step; -step 3 - step; 1 -2;
                   step - 3 2step - 1] ./ T(10)
    s = 0
    for k in 1:3, _ in 1:b

        s += 1
        optimization_step!(Y_split, opt_Y_split, G_st(s), k)
    end
    @test epoch_number(opt_Y_split) == 3
    e_Y = epoch_number(opt_Y_split)
    for k in 1:2, _ in 1:b

        s += 1
        optimization_step!(Y_split, opt_Y_split, G_st(s), e_Y + k)
    end
    @test epoch_number(opt_Y_split) == 5
    @test iteration_number(opt_Y_split.state) == 15
    s = 0
    for k in 1:5, _ in 1:b

        s += 1
        optimization_step!(Y_one, opt_Y_one, G_st(s), k)
    end
    @test isapprox(Y_split.A, Y_one.A; rtol = 8 * eps(T))

    ps_split = NetworkParameters((
        L1 = (weight = StiefelManifold(T[3 // 5 0; 4 // 5 0; 0 3 // 5; 0 4 // 5; 0 0]),),
        L2 = (b = T[1, -2, 3],)))
    ps_one = deepcopy(ps_split)
    alg_comp = CompositeMethod(DirectScalarMomentAdam(), Adam())
    opt_ps_split = TrainingOptimizer(ps_split; algorithm = alg_comp, linesearch = schedule)
    opt_ps_one = TrainingOptimizer(ps_one; algorithm = alg_comp, linesearch = schedule)
    dp_comp(step) = NetworkParameters((
        L1 = (weight = G_st(step),),
        L2 = (b = T[step, -(step + 1), 2step - 3] ./ T(10),)))
    s = 0
    for k in 1:3, _ in 1:b

        s += 1
        optimization_step!(ps_split, opt_ps_split, dp_comp(s), k)
    end
    @test epoch_number(opt_ps_split) == 3
    e_ps = epoch_number(opt_ps_split)
    for k in 1:2, _ in 1:b

        s += 1
        optimization_step!(ps_split, opt_ps_split, dp_comp(s), e_ps + k)
    end
    @test epoch_number(opt_ps_split) == 5
    s = 0
    for k in 1:5, _ in 1:b

        s += 1
        optimization_step!(ps_one, opt_ps_one, dp_comp(s), k)
    end
    @test isapprox(ps_split.L1.weight.A, ps_one.L1.weight.A; rtol = 8 * eps(T))
    @test isapprox(ps_split.L2.b, ps_one.L2.b; rtol = 8 * eps(T))
end

@testset "invalid epoch index and refused steps leave epoch_number unchanged, $T" for T in REAL_ELTYPES
    schedule = DecayingStatic(; η₁ = 1.0e-2, η₂ = 1.0e-4, n = 5)
    other = T === Float32 ? Float64 : Float32
    bad_epoch_msg = r"^ArgumentError: the schedule index has to be a positive integer"
    bad_shape_msg = r"^DimensionMismatch: the gradient does not have the shape of the parameters"
    bad_eltype_msg = r"^ArgumentError: the gradient is a .*: a training step takes parameters and a gradient of the element type"
    bad_finite_msg = r"^ArgumentError: the gradient has an entry that is not finite$"

    # FirstOrderMethod
    x = T[1, -2, 3]
    x₀_copy = copy(x)
    opt = TrainingOptimizer(x; algorithm = Adam(), linesearch = schedule)
    for bad in (0, -1, -5, true, false)
        @test_throws bad_epoch_msg optimization_step!(x, opt, T[1, 1, 1], bad)
        @test epoch_number(opt) == 0
        @test iteration_number(opt.state) == 0
        @test x == x₀_copy
    end
    # Advance to epoch 2, then test refused steps leave epoch_number == 2.
    optimization_step!(x, opt, T[1, 1, 1], 2)
    @test epoch_number(opt) == 2
    x_after = copy(x)
    @test_throws bad_shape_msg optimization_step!(x, opt, T[1, 1], 3)
    @test_throws bad_eltype_msg optimization_step!(x, opt, other[1, 1, 1], 3)
    @test_throws r"^InexactError: trunc\(Int" optimization_step!(
        x, opt, T[1, 1, 1], Int128(typemax(Int)) + 1)
    @test epoch_number(opt) == 2
    @test iteration_number(opt.state) == 1
    @test x == x_after

    # DirectStiefelMethod
    Y = StiefelManifold(T[3 // 5 0; 4 // 5 0; 0 3 // 5; 0 4 // 5; 0 0])
    Y₀_copy = copy(Y.A)
    opt_st = TrainingOptimizer(Y; algorithm = DirectScalarMomentAdam(), linesearch = schedule)
    for bad in (0, -1, true, false)
        @test_throws bad_epoch_msg optimization_step!(Y, opt_st, ones(T, 5, 2), bad)
        @test epoch_number(opt_st) == 0
        @test iteration_number(opt_st.state) == 0
        @test Y.A == Y₀_copy
    end
    optimization_step!(Y, opt_st, ones(T, 5, 2) ./ T(10), 2)
    @test epoch_number(opt_st) == 2
    Y_after = copy(Y.A)
    G_nan = ones(T, 5, 2)
    G_nan[1, 1] = T(NaN)
    @test_throws bad_finite_msg optimization_step!(Y, opt_st, G_nan, 3)
    @test_throws bad_shape_msg optimization_step!(Y, opt_st, ones(T, 4, 2), 3)
    @test_throws bad_eltype_msg optimization_step!(Y, opt_st, ones(other, 5, 2), 3)
    @test epoch_number(opt_st) == 2
    @test iteration_number(opt_st.state) == 1
    @test Y.A == Y_after

    # CompositeMethod
    ps = NetworkParameters((
        L1 = (weight = StiefelManifold(T[3 // 5 0; 4 // 5 0; 0 3 // 5; 0 4 // 5; 0 0]),),
        L2 = (b = T[1, -2, 3],)))
    ps₀_copy = deepcopy(ps)
    opt_comp = TrainingOptimizer(ps;
        algorithm = CompositeMethod(DirectScalarMomentAdam(), Adam()),
        linesearch = schedule)
    dp_ok = NetworkParameters((
        L1 = (weight = ones(T, 5, 2) ./ T(10),), L2 = (b = ones(T, 3),)))
    for bad in (0, -1, true, false)
        @test_throws bad_epoch_msg optimization_step!(ps, opt_comp, dp_ok, bad)
        @test epoch_number(opt_comp) == 0
        @test iteration_number(opt_comp.state.L1.weight) == 0
        @test ps.L1.weight.A == ps₀_copy.L1.weight.A && ps.L2.b == ps₀_copy.L2.b
    end
    optimization_step!(ps, opt_comp, dp_ok, 2)
    @test epoch_number(opt_comp) == 2
    ps_after = deepcopy(ps)
    dp_nan = NetworkParameters((L1 = (weight = G_nan,), L2 = (b = ones(T, 3),)))
    dp_other = NetworkParameters((
        L1 = (weight = ones(other, 5, 2),), L2 = (b = ones(other, 3),)))
    ps_other = NetworkParameters((
        L1 = (weight = StiefelManifold(other[3 // 5 0; 4 // 5 0; 0 3 // 5; 0 4 // 5; 0 0]),),
        L2 = (b = other[1, -2, 3],)))
    @test_throws bad_finite_msg optimization_step!(ps, opt_comp, dp_nan, 3)
    @test_throws bad_eltype_msg optimization_step!(ps, opt_comp, dp_other, 3)
    @test_throws bad_eltype_msg optimization_step!(ps_other, opt_comp, dp_other, 3)
    @test epoch_number(opt_comp) == 2
    @test iteration_number(opt_comp.state.L1.weight) == 1
    @test ps.L1.weight.A == ps_after.L1.weight.A && ps.L2.b == ps_after.L2.b
end
