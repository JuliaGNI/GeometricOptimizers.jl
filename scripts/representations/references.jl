# What `checks.jl`, `iterates.jl` and `measure.jl` share: the test problem, and the present methods of
# the package behind the two functions `advance!` and `restart!!` that the prototype also has.

using GeometricOptimizers
using LinearAlgebra: Diagonal, dot, qr
using Random: Xoshiro

include(joinpath(@__DIR__, "Representations.jl"))
using .Representations: Ambient, Lift, RotationTransport, init, step!!
import .Representations: restart!!

const GO = GeometricOptimizers

"""
    Brockett(T, N, n; seed = 1, todevice = identity)

The Brockett function `f(Y) = -tr(YᵀAYD)/2` with `A` symmetric with eigenvalues in `(0, 1]` and
`D = Diagonal(1, …, n)/n`. `start` is a point drawn from the same generator. The draws are in
`Float64` and rounded to `T`, so the element types see the same problem.
"""
struct Brockett{T, AT <: AbstractMatrix{T}}
    A::AT
    D::AT
    start::StiefelManifold{T, AT}
end

function Brockett(::Type{T}, N, n; seed = 1, todevice = identity) where {T}
    rng = Xoshiro(seed)
    orthonormal(m) = Matrix(qr([randn(rng) for _ in 1:N, _ in 1:m]).Q)
    Q = orthonormal(N)
    A = Q * Diagonal((1:N) ./ N) * Q'
    D = Matrix(Diagonal((1:n) ./ n))
    Brockett(todevice(T.((A .+ A') ./ 2)), todevice(T.(D)),
        StiefelManifold(todevice(T.(orthonormal(n)))))
end

objective(p::Brockett, Y) = -dot(p.A * Y.A * p.D, Y.A) / 2
gradient(p::Brockett, Y) = -(p.A * Y.A * p.D)

# --- the present methods ---------------------------------------------------------------------------

"""
    PresentStep

The training step `optimization_step!` of a present first-order method, with a copy of the section or
the point of its state at the start. `present_step(method, Y, η)` makes one.
"""
struct PresentStep{OT, XT}
    opt::OT
    start::XT
end

function present_step(method, Y::StiefelManifold{T}, η) where {T}
    opt = TrainingOptimizer(Y; algorithm = method, linesearch = T(η))
    PresentStep(opt, _start(opt.state))
end

_start(state::MomentumState) = deepcopy(state.section)
_start(state::DirectMomentumState) = deepcopy(state.x)

advance!(Y, r::PresentStep, G) = optimization_step!(Y, r.opt, G)

function restart!!(r::PresentStep)
    state = r.opt.state
    state isa MomentumState ? copyto!(state.section, r.start) : copyto!(state.x, r.start)
    fill!(state.p, 0)
    state.iterations = 0
    r
end

"""
    PresentLBFGS(method, Y, η)

One step of the present `LBFGS` with a given gradient and a fixed step size, from the functions of
the package and with one retraction: what a training step of `LBFGS` would run if the package had
one. A step of `solve!` retracts three times, two of them in `solver_step!` and one in the update of
the state, so this is the shorter of the two.
"""
struct PresentLBFGS{M, CT, ST, WT, BT, OT, GT, T}
    method::M
    cache::CT
    state::ST
    workspace::WT
    buffer::BT
    options::OT
    start::GT
    η::T
end

function PresentLBFGS(method, Y::StiefelManifold{T}, η) where {T}
    cache, state = GO.OptimizerCache(method, Y), GO.OptimizerState(method, Y)
    PresentLBFGS(
        method, cache, state, GO.retraction_workspace(Y, Cayley()), GO.rgrad_buffer(Y),
        Options(T), deepcopy(state.section), T(η))
end

function advance!(Y, r::PresentLBFGS, G)
    (; method, cache, state) = r
    GO._check_shape(Y, G)
    GO.increase_iteration_number!(state)
    GO.update!(cache, state, GO.PrecomputedGradient(Y, G, r.buffer), method, Y)
    GO.ensure_descent!(cache, state, method, r.options)
    GO._rmul!(GO.direction(cache), r.η)
    update_section!(
        cache.section, state.section, GO.direction(cache), Cayley(), r.workspace)
    GO._copyto!(cache.x, cache.section)
    GO._copyto!(Y, cache.x)
    # what the state update of `solve!` leaves: the scaled direction and the section of the new point
    GO._copyto!(state.s, GO.direction(cache))
    copyto!(state.section, cache.section)
    Y
end

function restart!!(r::PresentLBFGS)
    copyto!(r.state.section, r.start)
    GO._poison!(r.state)
    r.state.iterations = 0
    r
end

# --- the prototype, behind the same two functions --------------------------------------------------

struct PrototypeStep{RT, XT, T}
    run::RT
    start::XT
    η::T
end

function PrototypeStep(method, rep, Y::StiefelManifold{T}, η) where {T}
    run = init(method, rep, Y)
    PrototypeStep(run, deepcopy(run.x), T(η))
end

advance!(Y, r::PrototypeStep, G) = step!!(Y, r.run, G, r.η)
restart!!(r::PrototypeStep) = (restart!!(r.run, r.start); r)

# --- the comparisons -------------------------------------------------------------------------------

const MOMENTUM_STEP = 0.1
# without a line search, a step of 0.5 leaves the range of a normal run at `N = 50`: the norm of the
# scaled direction is `3e12` at step 11 in `Float64`
lbfgs_step(Y) = size(Y, 1) < 200 ? 0.25 : 0.5

const COMPARISONS = (
    momentum_lift = (
        Y -> present_step(MomentumMethod(), Y, MOMENTUM_STEP),
        Y -> PrototypeStep(MomentumMethod(), Lift(), Y, MOMENTUM_STEP)),
    momentum_ambient = (
        Y -> present_step(DirectMomentum(), Y, MOMENTUM_STEP),
        Y -> PrototypeStep(
            MomentumMethod(), Ambient(; transport = ProjectionTransport()), Y,
            MOMENTUM_STEP)),
    lbfgs_lift = (
        Y -> PresentLBFGS(LBFGS(), Y, lbfgs_step(Y)),
        Y -> PrototypeStep(LBFGS(), Lift(), Y, lbfgs_step(Y))),
    lbfgs_ambient = (
        Y -> PresentLBFGS(LBFGS(), Y, lbfgs_step(Y)),
        Y -> PrototypeStep(LBFGS(), Ambient(), Y, lbfgs_step(Y))))

"""
    iterates(stepper, p, steps)

The iterates of `steps` steps of `stepper` on `p` from its start, as host matrices, each step with
the gradient at its own point.
"""
function iterates(stepper, p::Brockett, steps)
    Y = StiefelManifold(copy(p.start.A))
    restart!!(stepper)
    map(1:steps) do _
        advance!(Y, stepper, gradient(p, Y))
        Array(Y.A)
    end
end

# the largest relative difference of two sequences of iterates
function path_difference(a, b)
    maximum(sqrt(sum(abs2, x - y) / sum(abs2, x)) for (x, y) in zip(a, b))
end
