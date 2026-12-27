using GeometricOptimizers
using GeometricOptimizers: gradient, increase_iteration_number!, initialize_state!,
                           iteration_number, solver_step!
using Test
import Random

include("../helpers/eltypes.jl")

const EXPECTED_STEP_EVENTS = [
    (:optimizer_state_direction, :enter),
    (:gradient, :enter), (:gradient, :exit),
    (:retraction_application, :enter), (:retraction_application, :exit),
    (:objective, :enter), (:objective, :exit),
    (:retraction_application, :enter), (:retraction_application, :exit),
    (:gradient, :enter), (:gradient, :exit),
    (:objective, :enter), (:objective, :exit),
    (:retraction_application, :enter), (:retraction_application, :exit),
    (:optimizer_state_direction, :exit)
]

function observed_step_events(x, objective, method; linesearch = Static(0.01))
    observer = EventLog()
    optimizer = Optimizer(x, objective; algorithm = method, linesearch = linesearch,
        observer = observer)
    state = OptimizerState(method, x)
    initialize_state!(state)

    observe_optimizer_phase(observer, :optimizer_state_direction) do
        increase_iteration_number!(state)
        solver_step!(x, state, optimizer)
        GeometricOptimizers.update!(state, optimizer, x)
    end

    observer.events
end

@testset "step phase events are complete and nested" begin
    objective(x) = sum(abs2, x)
    for method in (GradientMethod(), MomentumMethod(; α = 0.1), Adam(), BFGS(), DFP())
        @test observed_step_events([1.0, -2.0], objective, method) == EXPECTED_STEP_EVENTS
    end

    Y = StiefelManifold([1.0 0.0; 0.0 1.0; 0.0 0.0])
    stiefel_objective(Y) = sum(abs2, Y.A .- 1)
    @test observed_step_events(Y, stiefel_objective, ScalarMomentAdam()) ==
          EXPECTED_STEP_EVENTS
end

# The slope at `α = 0` is the pairing of the direction with the gradient that the cache holds, so the
# search evaluates no gradient. A search that reads a slope at a trial nests its gradient.
@testset "a step with Backtracking takes its slope from the held gradient" begin
    trial_events = [
        (:retraction_application, :enter), (:retraction_application, :exit),
        (:objective, :enter), (:objective, :exit)
    ]
    for method in (GradientMethod(), BFGS())
        events = observed_step_events(
            [1.0, -2.0], x -> sum(abs2, x), method; linesearch = Backtracking())
        gradients = findall(==((:gradient, :enter)), events)
        # the gradient of the direction and the one at the new iterate
        @test length(gradients) == 2
        between = events[(gradients[1] + 2):(gradients[2] - 1)]
        @test !any(e -> e[1] === :gradient, between)
        # The unit step of the non-finite check, `φ(0)`, the trial at `1/2`, and the accepted step. The
        # search does not evaluate the unit step again.
        @test between == [repeat(trial_events, 3); trial_events[1:2]]
    end

    events = observed_step_events(
        [1.0, -2.0], x -> sum(abs2, x), BFGS(); linesearch = StrongWolfe(Float64))
    slope_events = [
        (:retraction_application, :enter), (:gradient, :enter), (:gradient, :exit),
        (:retraction_application, :exit)
    ]
    @test any(==(slope_events), (events[i:(i + 3)] for i in 1:(length(events) - 3)))
end

@testset "second-order methods observe their state update" begin
    objective(x) = sum(abs2, x)
    for method in (Newton(), BFGS(), DFP())
        timer = PhaseTimer()
        x = [0.9, -1.8]
        optimizer = Optimizer(x, objective; algorithm = method,
            linesearch = Static(0.05), max_iterations = 2, observer = timer)

        solve!(x, OptimizerState(method, x), optimizer)

        @test isempty(timer.open)
        @test issubset(
            (:gradient, :objective, :retraction_application), keys(timer.calls))
    end
end

@testset "malformed phase events are rejected" begin
    timer = PhaseTimer()
    @test_throws ArgumentError timer(:gradient, :exit)
    timer(:gradient, :enter)
    @test_throws ArgumentError timer(:objective, :exit)
    @test_throws ArgumentError timer(:gradient, :resume)
end

@testset "solve! observes every objective evaluation" begin
    for store_trace in (false, true)
        observer = EventLog()
        objective_calls = Ref(0)
        objective = x -> (objective_calls[] += 1; sum(abs2, x))
        x = [1.0, -2.0]
        method = GradientMethod()
        optimizer = Optimizer(x, objective; ∇F! = (g, x) -> (g .= 2 .* x),
            algorithm = method, linesearch = Static(0.01), max_iterations = 1,
            store_trace = store_trace, observer = observer)
        objective_calls[] = 0

        solve!(x, OptimizerState(method, x), optimizer)

        @test count(==((:objective, :enter)), observer.events) == objective_calls[]
        @test count(==((:objective, :exit)), observer.events) == objective_calls[]
    end
end

@testset "solve! evaluates the objective once per iterate, $T" for T in REAL_ELTYPES
    # One evaluation at the start and two per step: the trial of the NaN guard at the unit step, and the
    # iterate the step returns, whose step length no trial had. The state update, the status and the
    # result read the value at the same iterate. The automatic differentiation calls the objective with
    # dual numbers; those are not counted. The value the state records is the objective at the iterate
    # it records.
    function counted_solve(x, objective, method)
        objective_calls = Ref(0)
        counted = x -> (eltype(x) === T && (objective_calls[] += 1); objective(x))
        optimizer = Optimizer(x, counted; algorithm = method, linesearch = Static(T(0.01)),
            max_iterations = 3)
        state = OptimizerState(method, x)
        objective_calls[] = 0
        solve!(x, state, optimizer)
        y, f = state isa BFGSState ?
               (state.x̄, GeometricOptimizers.previous_value(state)) :
               (GeometricOptimizers.solution(state), GeometricOptimizers.value(state))
        objective_calls[], iteration_number(state), f == objective(y), f
    end

    for method in (GradientMethod(), MomentumMethod(; α = 0.1), Adam(), BFGS(), DFP())
        calls, n, recorded, f = counted_solve(T[1.1, -2.3], x -> sum(abs2, x), method)
        @test eltype(f) == T
        @test n == 3
        @test calls == 2n + 1
        @test recorded
    end

    Y = rand(Random.Xoshiro(1), StiefelManifold{T}, 3, 2)
    calls, n, recorded, f = counted_solve(Y, Y -> sum(abs2, Y.A .- 1), ScalarMomentAdam())
    @test eltype(f) == T
    @test n == 3
    @test calls == 2n + 1
    @test recorded
end

@testset "parameter-set gradients retain the Riemannian wrapper, $T" for T in REAL_ELTYPES
    observer = EventLog()
    w₀ = T[1.1, -2.3]
    ps = NetworkParameters((w = copy(w₀),))
    objective(ps) = sum(abs2, ps.w)
    gradient!(g, x) = (g .= 2 .* x; g)
    method = GradientMethod()
    optimizer = Optimizer(ps, objective; ∇F! = gradient!, algorithm = method,
        linesearch = Static(T(0.1)), observer = observer)
    observed_gradient = gradient(optimizer)
    @test observed_gradient isa RiemannianGradient
    @test observed_gradient.gradient isa GeometricOptimizers.ObservedGradient
    state = OptimizerState(method, ps)
    initialize_state!(state)

    observe_optimizer_phase(observer, :optimizer_state_direction) do
        increase_iteration_number!(state)
        solver_step!(ps, state, optimizer)
        GeometricOptimizers.update!(state, optimizer, ps)
    end

    @test count(==((:gradient, :enter)), observer.events) == 2
    @test count(==((:gradient, :exit)), observer.events) == 2
    # one gradient step of length `0.1` on `‖w‖²`: `w - 0.1⋅2w`
    @test eltype(ps.w) == T
    @test ps.w ≈ T(0.8) * w₀
end

@testset "observer exit is exception-safe and the default is a no-op" begin
    observer = EventLog()
    @test_throws ErrorException observe_optimizer_phase(observer, :gradient) do
        error("expected failure")
    end
    @test observer.events == [(:gradient, :enter), (:gradient, :exit)]
    @test observe_optimizer_phase(() -> 42, NoStepObserver(), :gradient) == 42
end

@testset "built-in observer recorders" begin
    log = EventLog(phases = :gradient)
    observe_optimizer_phase(log, :optimizer_state_direction) do
        observe_optimizer_phase(log, :gradient) do
            nothing
        end
    end
    @test log.events == [(:gradient, :enter), (:gradient, :exit)]
    @test empty!(log) === log
    @test isempty(log.events)

    ticks = Ref(UInt64(0))
    synchronizations = Ref(0)
    clock = () -> (ticks[] += UInt64(10))
    synchronize = () -> (synchronizations[] += 1; nothing)
    timer = PhaseTimer(clock = clock, synchronize = synchronize)
    observe_optimizer_phase(timer, :optimizer_state_direction) do
        observe_optimizer_phase(timer, :gradient) do
            nothing
        end
    end
    @test timer.exclusive == Dict(:optimizer_state_direction => UInt64(20),
        :gradient => UInt64(10))
    @test timer.calls == Dict(:optimizer_state_direction => 1, :gradient => 1)
    @test synchronizations[] == 4
    @test isempty(timer.open)

    filtered_timer = PhaseTimer(phases = (:gradient,), clock = clock)
    observe_optimizer_phase(filtered_timer, :optimizer_state_direction) do
        observe_optimizer_phase(filtered_timer, :gradient) do
            nothing
        end
    end
    @test filtered_timer.exclusive == Dict(:gradient => UInt64(10))
    @test filtered_timer.calls == Dict(:gradient => 1)
    @test empty!(filtered_timer) === filtered_timer
    @test isempty(filtered_timer.exclusive)
    @test isempty(filtered_timer.calls)
end
