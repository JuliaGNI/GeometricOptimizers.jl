# Do the two representations give the same iterates, and if not, is the difference the transport?
#
#     julia --startup-file=no --project=test scripts/representations/iterates.jl
#
# Both methods run on the Brockett function in `Float64`, each run with the gradients at its own
# points. The table gives the largest relative difference of the iterates to the lift at a global
# section, per ambient transport and step size, over a fixed length `steps · η` of the path, and the
# order in the step size that two neighbouring rows give. `LBFGS` runs with the transport that keeps
# the inner product alone.
#
# A transport that corresponds to the lift gives a difference of round-off at every step size. `LBFGS`
# amplifies round-off: two runs in the lift from different sections of the start differ by a similar
# amount. A transport that differs from the lift's gives a difference that falls with the step size.
#
# The second table is one transport from the start: a vector `ξ` along the step `αδ`, where `δ` is the
# Riemannian gradient of the Brockett function and `ξ` that of another Euclidean gradient. It gives the
# relative difference of each transport to the lift's, and how much each changes the canonical norm.

using GeometricOptimizers
using LinearAlgebra: norm
using Printf: @printf

include(joinpath(@__DIR__, "references.jl"))
using .Representations: Representations as R

const TRANSPORTS = (
    RotationTransport(), ProjectionTransport(), DifferentiatedCayleyTransport())
const PATH = 4.0

path(method, rep, p, η, steps) = iterates(PrototypeStep(method, rep, p.start, η), p, steps)

function path_table(method, transports, N, n, ηs)
    p = Brockett(Float64, N, n)
    println("\n", nameof(typeof(method)), " on St($n, $N), path length $PATH")
    for transport in transports
        previous = NaN
        for η in ηs
            steps = round(Int, PATH / η)
            lift = path(method, Lift(), p, η, steps)
            ambient = path(method, Ambient(; transport), p, η, steps)
            difference = path_difference(lift, ambient)
            @printf("  %-30s η = %-8g steps = %-5d difference = %.2e  order = %.2f\n",
                nameof(typeof(transport)), η, steps, difference,
                log2(previous / difference))
            previous = difference
        end
    end
end

function transport_table(N, n, αs)
    p = Brockett(Float64, N, n)
    # a step and a second vector at the start, from the gradients of two functions
    lift = R.geometry(Lift(), p.start)
    x = R.point(lift, p.start)
    G = gradient(p, p.start)
    H = sin.((1:N) .* (1:n)')
    println("\none transport on St($n, $N): difference to the lift, and ‖Tξ‖/‖ξ‖ - 1")
    for transport in TRANSPORTS, α in αs

        geo = R.geometry(Ambient(; transport), p.start)
        z, w = R.point(geo, p.start), R.point(geo, p.start)
        δ = R.gradient_rep!!(geo, R.zero_vector(geo), z, G)
        ξ = R.gradient_rep!!(geo, R.zero_vector(geo), z, H)
        before = R.inner(geo, z, ξ, ξ)
        step = R.retract!!(geo, w, z, δ, α)
        R.transport!!(geo, ξ, z, step, w)
        # the lift: the same coordinates at the section of the new point, written as a matrix
        y = deepcopy(x)
        d = R.gradient_rep!!(lift, R.zero_vector(lift), x, G)
        e = R.gradient_rep!!(lift, R.zero_vector(lift), x, H)
        R.retract!!(lift, y, x, d, α)
        E = hcat(Matrix(y.Y.A), Matrix(y.λ)) * Matrix(e.B)[:, 1:n]
        @printf("  %-30s α = %-8g difference = %.2e  norm = %+.2e\n",
            nameof(typeof(transport)),
            α, norm(ξ - E) / norm(E), sqrt(R.inner(geo, w, ξ, ξ) / before) - 1)
    end
end

path_table(MomentumMethod(), TRANSPORTS, 50, 10, (0.2, 0.1, 0.05, 0.025))
path_table(LBFGS(), (RotationTransport(),), 50, 10, (0.5, 0.25, 0.125))
transport_table(50, 10, (0.4, 0.2, 0.1, 0.05))
