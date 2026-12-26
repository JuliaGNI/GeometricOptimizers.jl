# The problems of the standard test set: eleven objectives on vectors, manifolds and one parameter
# tree, each with a fixed start, a known minimum value and an analytic Euclidean gradient.
#
# Every objective and every gradient works on the flat storage of an iterate: the vector itself, the
# matrix of a manifold point column by column, and a parameter tree in the order of `flatten`. That is
# what the package hands to a user's gradient. Every number of an objective is of the element type `T`
# of the problem: a floating-point literal stands in a call `T(…)` or `T.(…)`. The only exception is
# the data of `network` and its held-out error, the definitions whose names start with `NETWORK_` or
# `network_heldout`.

using GeometricOptimizers: GrassmannManifold, Manifold, StiefelManifold
using LinearAlgebra: Diagonal, Symmetric, norm, qr, tr
using NeuralNetworkParameters: NetworkParameters, flatten
using Random: Xoshiro

include(joinpath(@__DIR__, "eltypes.jl"))

"""
    StandardProblem(name, raw, point, f, g, fmin; residual, heldout, remark)

One problem of the standard test set. Each of the functions `raw`, `x₀`, `f`, `g`, `fmin`, `fscale`
and `residual` takes the element type `T` first:

- `raw(T)`: the start as a flat vector, before a manifold block is orthonormalised;
- `point(v)`: the iterate that a flat vector `v` gives, with its manifold blocks orthonormalised;
- `x₀(T)`: the start, `point(raw(T))`;
- `f(T)`, `g(T)`: the objective and its Euclidean gradient, both functions of the flat storage;
- `fmin(T)`: the minimum value;
- `fscale(T)`: `max(1, |f(x₀)|)`, the scale of an error in the objective;
- `residual(T)`: the residual function of a least-squares problem, or `nothing`;
- `heldout(v)`: the relative error on held-out data in `Float64`, or `nothing`;
- `remark(v)`: what a comment says about a converged solve that ends at `v` away from the minimum.
"""
struct StandardProblem
    name::String
    raw::Function
    point::Function
    x₀::Function
    f::Function
    g::Function
    fmin::Function
    fscale::Function
    residual::Union{Function, Nothing}
    heldout::Union{Function, Nothing}
    remark::Function
end

function StandardProblem(name, raw, point, f, g, fmin;
        residual = nothing, heldout = nothing, remark = v -> "")
    x₀ = T -> point(raw(T))
    fscale = T -> max(one(T), abs(f(T)(flat_storage(x₀(T)))))
    StandardProblem(name, raw, point, x₀, f, g, fmin, fscale, residual, heldout, remark)
end

"""
    flat_storage(x)

The storage of an iterate as a flat vector, in the order in which the package hands it to a user's
gradient. It can share memory with `x`.
"""
flat_storage(x::AbstractVector) = x
flat_storage(x::Manifold) = vec(parent(x))
flat_storage(x::NetworkParameters) = first(flatten(x))

# The orthonormal factor of a flat `n × k` matrix.
orthonormal(v, n, k) = Matrix(qr(reshape(v, n, k)).Q)

const STANDARD_N, STANDARD_K = 20, 3

# The data of the problems on matrices, in `Float64`: orthogonal factors from generators of their own
# and the stated eigenvalues or singular values. `M` has the eigenvalues 1 … 20, `C` the singular
# values 3, 2, 1, and `B` the singular values 8 … 1.
const STANDARD_V = orthonormal(randn(Xoshiro(1), STANDARD_N^2), STANDARD_N, STANDARD_N)
const STANDARD_M = Matrix(Symmetric(STANDARD_V * Diagonal(1:STANDARD_N) * STANDARD_V'))
const STANDARD_C = STANDARD_V[:, 1:STANDARD_K] * Diagonal(3:-1:1) *
                   orthonormal(randn(Xoshiro(2), 9), 3, 3)'
const STANDARD_B = STANDARD_V[:, 1:8] * Diagonal(8:-1:1) *
                   orthonormal(randn(Xoshiro(3), 64), 8, 8)'
const STANDARD_D = exp10.(range(0, 3; length = 10))
const STANDARD_WEIGHTS = 3:-1:1

# A flat vector of standard normal numbers in `Float64`, rounded to `T`: the start of a matrix block.
normal_entries(T, seed, n) = T.(randn(Xoshiro(seed), n))

## Problems on a vector

function quadratic(T)
    d = T.(STANDARD_D)
    v -> sum(d .* v .* v) / 2 - sum(d .* v)
end
function quadratic_gradient(T)
    d = T.(STANDARD_D)
    v -> d .* v .- d
end

rosenbrock2(T) = v -> T(100) * (v[2] - v[1]^2)^2 + (1 - v[1])^2
function rosenbrock2_gradient(T)
    v -> T[-400 * v[1] * (v[2] - v[1] ^ 2) - 2 * (1 - v[1]), 200 * (v[2] - v[1] ^ 2)]
end

rosenbrock10(T) = v -> sum(T(100) * (v[i + 1] - v[i]^2)^2 + (1 - v[i])^2 for i in 1:9)
function rosenbrock10_gradient(T)
    function (v)
        g = zeros(T, 10)
        for i in 1:9
            r = v[i + 1] - v[i]^2
            g[i] -= 400 * v[i] * r + 2 * (1 - v[i])
            g[i + 1] += 200 * r
        end
        g
    end
end

# The chained Rosenbrock function has a second local minimum near `x₁ = −0.993`, of value 3.99.
function rosenbrock10_remark(v)
    T = eltype(v)
    abs(v[1] + T(0.993)) < T(0.01) ? "second local minimum near x₁ = −0.993" : ""
end

function beale_terms(T, x, y)
    (
        T(1.5) - x * (1 - y), T(2.25) - x * (1 - y^2), T(2.625) - x * (1 - y^3))
end
beale(T) = v -> sum(abs2, beale_terms(T, v[1], v[2]))
function beale_gradient(T)
    function (v)
        x, y = v
        a, b, c = beale_terms(T, x, y)
        T[-2 * (a * (1 - y) + b * (1 - y ^ 2) + c * (1 - y ^ 3)),
            2 * x * (a + 2 * b * y + 3 * c * y ^ 2)]
    end
end

function powell_singular(T)
    v -> (v[1] + 10 * v[2])^2 + 5 * (v[3] - v[4])^2 + (v[2] - 2 * v[3])^4 +
         10 * (v[1] - v[4])^4
end
function powell_singular_gradient(T)
    function (v)
        p, q = v[1] + 10 * v[2], v[3] - v[4]
        r, s = v[2] - 2 * v[3], v[1] - v[4]
        T[2 * p + 40 * s ^ 3, 20 * p + 4 * r ^ 3, 10 * q - 8 * r ^ 3, -10 * q - 40 * s ^ 3]
    end
end

offset(T) = (f = rosenbrock2(T); v -> f(v) - 10)

## The fit of a network of three `tanh` units, `θ = (w, b, c)`

# The parameters that made the data, the start, and the training and the held-out points, in `Float64`.
# The held-out points lie between and beyond the training points.
const NETWORK_TEACHER = [1.5, -1.0, 0.5, 0.25, 0.5, -0.75, 1.0, -0.5, 2.0]
const NETWORK_START = [2.0, -0.5, 0.25, -0.25, 0.75, -0.25, 0.5, -0.25, 1.5]
const NETWORK_TRAINING_POINTS = collect(range(-2.0, 2.0; length = 21))
const NETWORK_HELDOUT_POINTS = collect(range(-2.9, 2.9; length = 30))

network_output(θ, t) = sum(θ[6 + j] * tanh(θ[j] * t + θ[3 + j]) for j in 1:3)

const NETWORK_TRAINING_DATA = network_output.(Ref(NETWORK_TEACHER), NETWORK_TRAINING_POINTS)

# The relative error over the points `s` against the network that made the data, in `Float64`.
function network_heldout(θ, s = NETWORK_HELDOUT_POINTS)
    u = network_output.(Ref(NETWORK_TEACHER), s)
    norm(network_output.(Ref(Float64.(θ)), s) .- u) / norm(u)
end

function network_residual(T)
    t, y = T.(NETWORK_TRAINING_POINTS), T.(NETWORK_TRAINING_DATA)
    θ -> network_output.(Ref(θ), t) .- y
end
network(T) = (r = network_residual(T); θ -> sum(abs2, r(θ)) / 2)
function network_gradient(T)
    t, residual = T.(NETWORK_TRAINING_POINTS), network_residual(T)
    function (θ)
        r = residual(θ)
        g = zeros(T, 9)
        for j in 1:3
            u = tanh.(θ[j] .* t .+ θ[3 + j])
            s = r .* θ[6 + j] .* (1 .- u .^ 2)
            g[j] = sum(s .* t)
            g[3 + j] = sum(s)
            g[6 + j] = sum(r .* u)
        end
        g
    end
end

## Problems on a manifold

function rayleigh_stiefel(T)
    M, N = T.(STANDARD_M), Diagonal(T.(STANDARD_WEIGHTS))
    v -> (Y = reshape(v, STANDARD_N, STANDARD_K); -tr(Y' * M * Y * N))
end
function rayleigh_stiefel_gradient(T)
    M, N = T.(STANDARD_M), Diagonal(T.(STANDARD_WEIGHTS))
    v -> vec(-2 * M * reshape(v, STANDARD_N, STANDARD_K) * N)
end

procrustes_stiefel(T) = (c = vec(T.(STANDARD_C)); v -> sum(abs2, v .- c) / 2)
procrustes_stiefel_gradient(T) = (c = vec(T.(STANDARD_C)); v -> v .- c)

function rayleigh_grassmann(T)
    M = T.(STANDARD_M)
    v -> (Y = reshape(v, STANDARD_N, STANDARD_K); -tr(Y' * M * Y))
end
function rayleigh_grassmann_gradient(T)
    M = T.(STANDARD_M)
    v -> vec(-2 * M * reshape(v, STANDARD_N, STANDARD_K))
end

## A parameter tree: `Y` of size 20 × 3 on the Stiefel manifold, `W` of size 8 × 3, `v` of length 4

function tree_blocks(v)
    reshape(view(v, 1:60), 20, 3), reshape(view(v, 61:84), 8, 3), view(v, 85:88)
end
function tree_point(v)
    Y, W, u = tree_blocks(v)
    NetworkParameters((
        Y = StiefelManifold(orthonormal(Y, 20, 3)), W = Matrix(W), v = Vector(u)))
end
function tree(T)
    B = T.(STANDARD_B)
    function (v)
        Y, W, u = tree_blocks(v)
        (sum(abs2, B - Y * W') + sum(abs2, u)) / 2
    end
end
function tree_gradient(T)
    B = T.(STANDARD_B)
    function (v)
        Y, W, u = tree_blocks(v)
        R = B - Y * W'
        vcat(vec(-R * W), vec(-R' * Y), u)
    end
end

stiefel_point(v) = StiefelManifold(orthonormal(v, STANDARD_N, STANDARD_K))
grassmann_point(v) = GrassmannManifold(orthonormal(v, STANDARD_N, STANDARD_K))
frame_start(T) = normal_entries(T, 4, STANDARD_N * STANDARD_K)

"""
    STANDARD_PROBLEMS

The eleven problems of the standard test set, each a [`StandardProblem`](@ref).
"""
const STANDARD_PROBLEMS = (
    StandardProblem(
        "quadratic", T -> zeros(T, 10), identity, quadratic, quadratic_gradient,
        T -> T(-sum(STANDARD_D) / 2)),
    StandardProblem("rosenbrock2", T -> T.([-1.2, 1]), identity, rosenbrock2,
        rosenbrock2_gradient, T -> zero(T)),
    StandardProblem("rosenbrock10", T -> T.(repeat([-1.2, 1], 5)), identity, rosenbrock10,
        rosenbrock10_gradient, T -> zero(T); remark = rosenbrock10_remark),
    StandardProblem(
        "beale", T -> ones(T, 2), identity, beale, beale_gradient, T -> zero(T)),
    StandardProblem("powell_singular", T -> T[3, -1, 0, 1], identity, powell_singular,
        powell_singular_gradient, T -> zero(T)),
    StandardProblem("offset", T -> T.([-1.2, 1]), identity, offset, rosenbrock2_gradient,
        T -> T(-10)),
    StandardProblem("network", T -> T.(NETWORK_START), identity, network, network_gradient,
        T -> zero(T); residual = network_residual, heldout = network_heldout),
    StandardProblem("rayleigh_stiefel", frame_start, stiefel_point, rayleigh_stiefel,
        rayleigh_stiefel_gradient, T -> T(-(3 * 20 + 2 * 19 + 18))),
    StandardProblem("procrustes_stiefel", frame_start, stiefel_point, procrustes_stiefel,
        procrustes_stiefel_gradient, T -> T(5 // 2)),
    StandardProblem("rayleigh_grassmann", frame_start, grassmann_point, rayleigh_grassmann,
        rayleigh_grassmann_gradient, T -> T(-(20 + 19 + 18))),
    StandardProblem("tree",
        T -> vcat(frame_start(T), normal_entries(T, 5, 24), ones(T, 4)), tree_point, tree,
        tree_gradient, T -> T(55 // 2))
)

standard_problem(name) = only(filter(p -> p.name == name, STANDARD_PROBLEMS))
