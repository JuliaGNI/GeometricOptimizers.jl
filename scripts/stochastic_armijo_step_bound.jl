# The mean loss after 2000 steps of `StochasticArmijo` relative to the loss at the start, for `Adam` and
# `GradientMethod` and four values of `α_max`, over 100 random least-squares problems. The manual page
# "The Training Step" has the table.
#
#     julia --startup-file=no --project=. scripts/stochastic_armijo_step_bound.jl
#
# Each problem has 8 unknowns and 20 batches of 4 rows, and one solution fits every batch. The last
# lines move the start of the problem with seed 1 by 1e-15 in each entry, which shows how far the result
# of `Adam` depends on the rounding.
using GeometricOptimizers
using GeometricOptimizers: step!!
using Random: Xoshiro

function problem(seed)
    rng = Xoshiro(seed)
    s = randn(rng, 8)
    batches = map(1:20) do _
        A = randn(rng, 4, 8)
        (; A, y = A * s)
    end
    loss(x, p) = sum(abs2, p.A * x .- p.y) / 2
    gradient(g, x, p) = (g .= p.A' * (p.A * x .- p.y); nothing)
    OptimizationProblem(loss; gradient), batches, x -> sum(p -> loss(x, p), batches) / 20
end

function loss_ratio(method, α_max, seed; x₀ = zeros(8))
    prob, batches, mean_loss = problem(seed)
    opt = TrainingOptimizer(prob, copy(x₀), method, first(batches);
        step_size = StochasticArmijo(; α_max, c = 1 // 10))
    for _ in 1:100, p in batches

        step!!(opt, p)
    end
    mean_loss(opt.solver.state.x) / mean_loss(x₀)
end

println("Julia $VERSION, GeometricOptimizers $(pkgversion(GeometricOptimizers))")
for method in (Adam(), GradientMethod()), α_max in (0.1, 1, 10, 100)

    ratios = [loss_ratio(method, α_max, seed) for seed in 1:100]
    println(nameof(typeof(method)), ", α_max = ", α_max, ": ",
        round(minimum(ratios); sigdigits = 2), " to ", round(maximum(ratios); sigdigits = 2),
        ", above 1 for ", count(>(1), ratios), " of 100 seeds")
end
for δ in (0, 1e-15, -1e-15)
    println("Adam, α_max = 100, seed 1, start moved by ", δ, ": ",
        round(loss_ratio(Adam(), 100, 1; x₀ = fill(Float64(δ), 8)); sigdigits = 2))
end
