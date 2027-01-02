```@meta
CurrentModule = GeometricOptimizers
```

# The Training Step

A training loop minimizes a loss over a data set one minibatch at a time. Each step has the gradient
of the loss on one minibatch, and a step size that is fixed or follows a schedule.
[`TrainingOptimizer`](@ref) holds what such a step needs, and [`optimization_step!`](@ref) takes
one:

```@example training_step
using GeometricOptimizers

x = NetworkParameters((weight = rand(StiefelManifold{Float32}, 5, 2), bias = zeros(Float32, 5)))
opt = TrainingOptimizer(x; algorithm = Adam(), linesearch = 1e-3)

dp = NetworkParameters((weight = ones(Float32, 5, 2), bias = ones(Float32, 5)))
optimization_step!(x, opt, dp)

GeometricOptimizers.check(x.weight) < 1f-5
```

`dp` is the Euclidean gradient of the loss at `x`, in the shape of `x`. The step projects it onto the
tangent space of each manifold leaf, forms the direction of the method, scales it by the step size,
retracts it, and writes the new parameters into `x`. The state then advances, so the next call
continues with the same momentum or moments.

## The methods and the step size

`algorithm` is one of the first-order methods: [`GradientMethod`](@ref), [`MomentumMethod`](@ref),
[`Adam`](@ref), [`AdamWithEuclideanDecay`](@ref) or [`ScalarMomentAdam`](@ref).
[`ScalarMomentAdam`](@ref) steps a single `StiefelManifold` only, not a parameter set. A method carries no
element type. [`TrainingOptimizer`](@ref) converts it once, with `change_precision`, to the element
type of `x`, so `Adam()` trains `Float32` and `Float64` parameters alike:

```@example training_step
opt.method
```

`linesearch` is the step size. A number is a fixed step size, `Static(η)`. A
[`DecayingStatic`](@ref) is a step size that decays geometrically with the schedule index, and
[`AdamOptimizerWithDecay`](@ref) pairs it with [`Adam`](@ref):

```@example training_step
y = rand(StiefelManifold{Float32}, 5, 2)
opt = TrainingOptimizer(y; AdamOptimizerWithDecay(100; η₁ = 1e-2, η₂ = 1e-4)...)
GeometricOptimizers.step_size(opt.linesearch, 1)
```

[`optimization_step!`](@ref) accepts an optional fourth argument `epoch`, counted from `1`, as the
schedule index. A training loop passes `epoch` on every minibatch of epoch `epoch`: the step size
stays constant at ``\gamma^{\text{epoch}}\eta_1`` inside the epoch and reaches ``\eta_2`` at epoch
`n`, while `opt.state`'s iteration counter and Adam's bias correction keep counting minibatch steps.
[`GeometricOptimizers.epoch_number`](@ref)`(opt)` returns the stored epoch index — `0` initially,
advancing on the first successful epoch-indexed step of an epoch — so a second training loop on the
same `opt` resumes at `epoch_number(opt) + 1`. Calling `optimization_step!(x, opt, dp)` without
`epoch` reads the iteration counter and leaves the stored epoch index unchanged.

Without `linesearch`, the step size is [`default_step_size`](@ref)`(algorithm)`: `1e-2` for the
gradient and the momentum method, and `1e-3` for the Adam methods.

`retraction` is [`Cayley`](@ref), the default, or [`Geodesic`](@ref).

## Why the training step is not `solve!`

[`solve!`](@ref) minimizes an objective it can evaluate. Its line search evaluates the objective
along the direction and takes a step that decreases it. Its stopping criteria test the change of the
objective and the size of its gradient.

A training step has neither of these. It has the gradient of the loss on one minibatch, which is a
stochastic estimate of the gradient of the loss that the training minimizes. The loss on that
minibatch is not the objective, so a line search has nothing to search along, and a convergence
test has nothing to test. So [`TrainingOptimizer`](@ref) takes a fixed or a scheduled step size and
refuses a searching line search, and the training loop decides when to stop.

The two share what does not depend on an objective. [`optimization_step!`](@ref) builds the
direction with the same `update!` of the optimizer cache that [`solver_step!`](@ref) uses, and
[`advance_state!`](@ref) is the part of the state update that both run.

## The training loop of an `OptimizationProblem`

`TrainingOptimizer(prob, x₀, method, p)` prepares a training loop on an [`OptimizationProblem`](@ref).
The problem holds the loss and its gradient, and its parameters `p` are one batch. The loop then calls
[`GeometricOptimizers.step!!`](@ref) once per batch:

```@example training_loop
using GeometricOptimizers
using GeometricOptimizers: step!!
using Random: Xoshiro

residual(ps, batch) = ps.W.A' * batch.x .+ ps.b .- batch.y
loss(ps, batch) = sum(abs2, residual(ps, batch)) / 2
function loss_gradient!(g, ps, batch)
    r = residual(ps, batch)
    g.W .= batch.x * r'
    g.b .= vec(sum(r; dims = 2))
end
prob = OptimizationProblem(loss; gradient = loss_gradient!)

rng = Xoshiro(1)
W = rand(rng, StiefelManifold{Float64}, 5, 2)
batches = map(1:20) do _
    x = randn(rng, 5, 8)
    (; x, y = W.A' * x .+ [0.3, -0.2])
end

x₀ = NetworkParameters((W = rand(rng, StiefelManifold{Float64}, 5, 2), b = zeros(2)))
opt = TrainingOptimizer(prob, x₀, Adam(), first(batches); step_size = 1e-2)
for epoch in 1:10, batch in batches
    step!!(opt, batch)
end
opt.solver.state.x.b
```

`opt` holds a copy of `x₀`, and `opt.solver.state.x` is its iterate. The batch of the constructor fixes
the type of the batches. The constructor evaluates neither the loss nor its gradient; the preparation of
an automatic gradient by another backend than `AutoForwardDiff` can call the loss. Each step evaluates
the loss and its gradient once, at the iterate before the step:

```@example training_loop
status = step!!(opt, first(batches))
status.code, status.iterations, status.f_calls, status.g_calls
```

The loop has no stop test, so the code of every step taken is `MAXITERS`. `f` and `gnorm` of the status
belong to the iterate before the step, and `stepnorm` and `drift` to the step. When the loss, its
gradient or the new point is not finite, the code is `NONFINITE`, the iterate and the memory of the
method stay as they were after any pending iterate edit is taken up, and the next batch continues
from there. `stepnorm` is then that of the last step taken.

The method is one of the first-order methods of an [`OptimizationProblem`](@ref) other than
[`ProximalGradient`](@ref), without a line search. `ProximalGradient` and a method of another kind, such
as `BFGS` or `Newton`, raise an `ArgumentError`, because their step needs more than the one evaluation at
the iterate that a training step makes.
[`ScalarMomentAdam`](@ref) steps a whole parameter set here, and not only a single `StiefelManifold`. The
`representation` of a method holds the retraction, as [Optimization Problems](@ref) describes.

[`GradientMethod`](@ref), [`MomentumMethod`](@ref), [`Adam`](@ref) and [`ScalarMomentAdam`](@ref) also step
[`SymplecticStiefelManifold`](@ref) and [`BiorthogonalManifold`](@ref) leaves.
[The symplectic Stiefel and the biorthogonal manifold](@ref) has the limits that hold there. The loop has a
fixed or a scheduled step size, so a momentum that ascends is not retried. A step to a point with a drift of 1
or more is not taken, and its code is `NONFINITE`. The same holds where the norm of the gradient or of the step is not finite, such as in the
symplectic metric at an ill-conditioned point.

## Packed leaves

A parameter set can hold a [`SymmetricMatrix`](@ref), a [`SkewSymMatrix`](@ref), a
[`StrictlyLowerTriangular`](@ref) or a [`StrictlyUpperTriangular`](@ref). These matrices store only
their independent entries, in one vector. The training loop steps that vector, and the loss reads the
matrix. The gradient buffer of such a leaf is a plain vector, and it takes the derivative of the loss
with respect to the **stored entries**. This is not the cotangent of the dense matrix: an off-diagonal
entry of a symmetric matrix occurs twice in the matrix, and its derivative collects both.

Here the leaf is the matrix of a quadratic form ``V(z) = z^\top S z / 2`` in two variables. Its stored
entries are ``(S_{11}, S_{21}, S_{22})``, with the derivatives ``(z_1^2/2,\, z_1 z_2,\, z_2^2/2)`` of
``V``:

```@example training_loop
V(S, z) = z' * (S * z) / 2
packed = OptimizationProblem((ps, batch) -> (V(ps.S, batch.z) - batch.v)^2 / 2;
    gradient = (g, ps, batch) -> begin
        (; z, v) = batch
        g.S .= (V(ps.S, z) - v) .* [z[1]^2 / 2, z[1] * z[2], z[2]^2 / 2]
    end)

S = [2.0 0.5; 0.5 1.0]
samples = [(; z, v = V(S, z)) for z in ([1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0])]
ps = NetworkParameters((S = SymmetricMatrix(zeros(3), 2),))
opt_S = TrainingOptimizer(packed, ps, GradientMethod(), first(samples); step_size = 0.5)
for epoch in 1:100, sample in samples
    step!!(opt_S, sample)
end
round.(Matrix(opt_S.solver.state.x.S); digits = 3)
```

`solve` and `init` do not take these leaves.

## One method per leaf

A [`CompositeMethod`](@ref) gives the manifold leaves one method and all other leaves another one:

```@example training_loop
composite = CompositeMethod(ScalarMomentAdam(), Adam())
opt_c = TrainingOptimizer(prob, x₀, composite, first(batches); step_size = 1e-2)
for epoch in 1:10, batch in batches
    step!!(opt_c, batch)
end
opt_c.solver.state.x.b
```

The leaves share the step size of each step, so the composite needs the keyword `step_size` when the
default step sizes of its two methods differ. A cap `α_max` shortens only the step of the leaves whose
method has it, while the cap of a single method shortens the step of the whole set.

The methods with a bias correction count their steps, and the count depends on the form:

- A single [`Adam`](@ref) or [`ScalarMomentAdam`](@ref) on a parameter set has **one counter for all
  leaves**. When the caller edits a manifold leaf between two steps, the moments that belong to that leaf
  are cleared, and the counter goes on. The scalar second moment of [`ScalarMomentAdam`](@ref) belongs
  to the whole set, so it goes on too.
- In a [`CompositeMethod`](@ref) **each leaf has its own state and its own counter**. An edited manifold
  leaf starts again alone, with its counter at zero.

Set both methods of a composite to the same method to get a counter per leaf with one method.

## Step-size schedules

`step_size` is a number, or a schedule: a callable from the schedule index to the step size. The index
is the number of the step, or the third argument of `step!!`, which a loop sets to the epoch.
[`GeometricOptimizers.epoch_number`](@ref)`(opt)` returns the last one. A schedule is `isbits`, so it
holds no state: the saved state of a loop does not contain it. Two schedules are in the package.
[`DecayingStatic`](@ref) decays geometrically, and [`LinearDecay`](@ref) linearly to zero, with an
optional linear warm-up. A function of the caller is a schedule too:

```@example training_loop
geometric = DecayingStatic(; η₁ = 1e-2, η₂ = 1e-4, n = 10)
linear = LinearDecay(; η = 1e-2, n = 10, warmup = 2)
inverse_root(t) = 1e-2 / sqrt(t)

opt_s = TrainingOptimizer(prob, x₀, Adam(), first(batches); step_size = linear)
for epoch in 1:10, batch in batches
    step!!(opt_s, batch, epoch)
end
GeometricOptimizers.epoch_number(opt_s), linear.(1:10)
```

`geometric` and `inverse_root` go into the keyword `step_size` in the same way.

### The linear decay

[defazio2023optimal](@citet) study the last iterate of the stochastic subgradient method
```math
x_{t+1} = x_t - \eta_t g_t, \qquad t = 1, \ldots, T, \qquad
\eta_t = \frac{D}{G\sqrt{T}}\left(1 - \frac{t}{T}\right),
```
where the step sizes are Equation (1) of the paper. The step size at ``t = T`` is zero, so a run over
the horizon ``T`` moves ``T - 1`` times and ends at ``x_T``. [`LinearDecay`](@ref) leaves this empty
step out: its `n` counts the steps that move, ``n = T - 1``. With
``\eta = D/(G\sqrt{T}) = D/(G\sqrt{n+1})`` the formula becomes
```math
\alpha(t) = \eta\left(1 - \frac{t}{n + 1}\right) = \eta\,\frac{n + 1 - t}{n + 1},
\qquad t = 1, \ldots, n .
```
A warm-up of ``w`` steps replaces the values before ``t = w`` by ``\eta\,t/w``, and the decay starts from
``\eta`` at ``t = w`` and keeps its zero at ``t = n + 1``, which gives
``\alpha(t) = \eta\,(n + 1 - t)/(n + 1 - w)`` for ``t \geq w``.

Corollary 2 of the paper bounds the error of the last iterate,
```math
\mathbb{E}\,[f(x_T) - f(x_*)] \leq \frac{D G}{\sqrt{T}},
```
under these conditions:

- ``f`` is convex, with a minimizer ``x_*``, and ``D = \lVert x_1 - x_* \rVert``.
- ``g_t`` is a stochastic subgradient: its expectation, given ``x_1, \ldots, x_t``, is a subgradient of
  ``f`` at ``x_t``.
- ``G`` bounds the subgradients: ``\mathbb{E}\,[\max_t \lVert g_t \rVert^2] \leq G^2``.
- The iteration is the plain one above, which is [`GradientMethod`](@ref) on an array, with
  ``\eta = D/(G\sqrt{n+1})`` and without a warm-up.

The bound does not cover a warm-up, another method such as [`Adam`](@ref), a nonconvex loss or an
iterate on a manifold. It gives no value of ``\eta`` in these cases.

## Early stopping on held-out loss

The training loop is the caller's, and so is the decision to stop. [`HeldOutStopping`](@ref) counts the
checks of a held-out loss that bring no improvement, and returns `true` after `patience` of them:

```@example training_loop
held_out = let x = randn(rng, 5, 8)
    (; x, y = W.A' * x .+ [0.3, -0.2] .+ 0.1 .* randn(rng, 2, 8))
end
stopping = HeldOutStopping(3)
opt_h = TrainingOptimizer(prob, x₀, Adam(), first(batches); step_size = 1e-2)
best = GeometricOptimizers.export_state(opt_h)
for epoch in 1:200
    foreach(batch -> step!!(opt_h, batch), batches)
    stop = stopping(loss(opt_h.solver.state.x, held_out))
    stopping.checks_since_best == 0 && (global best = GeometricOptimizers.export_state(opt_h))
    stop && break
end
GeometricOptimizers.import_state!!(opt_h, best)
stopping.checks, loss(opt_h.solver.state.x, held_out) == stopping.best
```

## Saving and restoring a training loop

[`GeometricOptimizers.export_state`](@ref)`(opt)` returns the iterate, the memory of the method and the
counters as a `NamedTuple` of host `Array`s and numbers. The caller writes it to a file in a format of
its choice. [`GeometricOptimizers.import_state!!`](@ref)`(opt, s)` reads it into an optimizer that the
caller built from the same problem, method and schedule, and with a start of the same shape. On the same
machine and the same versions of the packages, every accepted step and all subsequent steps after it
equal those of the first optimizer bit for bit:

```@example training_loop
state = GeometricOptimizers.export_state(opt)
restored = TrainingOptimizer(prob, x₀, Adam(), first(batches); step_size = 1e-2)
GeometricOptimizers.import_state!!(restored, state)
for batch in batches
    step!!(opt, batch)
    step!!(restored, batch)
end
restored.solver.state.x == opt.solver.state.x
```

The state does not contain the method and its coefficients, the schedule, the random number generator or
a [`HeldOutStopping`](@ref). If the caller later edits a leaf in [`GeometricOptimizers.Lift`](@ref),
matching continuation also requires matching `rng` state. [`GeometricOptimizers.import_state!!`](@ref)
resets `stepnorm` to zero, so any `NONFINITE` batch before the next accepted step reports
`stepnorm = 0`, while every accepted step and all subsequent steps match bit for bit. An import refuses
a state with another layout, but not one of another method with the same layout, as [`Adam`](@ref) and
[`AdamWithEuclideanDecay`](@ref) have.

## Reference

```@autodocs
Modules = [GeometricOptimizers]
Pages = ["/optimization/schedules.jl", "/optimization/training.jl",
    "/optimization/training_state.jl"]
```

## References

```@bibliography
Pages = []
Canonical = false

defazio2023optimal
```
