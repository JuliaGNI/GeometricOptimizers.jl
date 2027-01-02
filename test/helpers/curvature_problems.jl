# Objectives on a manifold point and on a parameter tree with their Euclidean gradients and
# Hessian-vector products, for the tests of `RiemannianTrustRegion` and `check_hvp`. The parameters hold
# the data, so that one problem serves every element type and device.

using GeometricOptimizers: GrassmannManifold, OptimizationProblem, StiefelManifold
using LinearAlgebra: dot
using NeuralNetworkParameters: NetworkParameters
using Random: Xoshiro

# `−tr(YᵀAYN)/2 + ⟨C, Y⟩` of a plain matrix `Y`.
trace_value(Y, (; A, N, C)) = -sum((A * Y * N) .* Y) / 2 + dot(C, Y)
trace_gradient!(g, Y, (; A, N, C)) = (g .= C .- A * Y.A * N; nothing)
trace_product!(Hv, Y, v, (; A, N)) = (Hv .= .-(A * v * N); nothing)
const TRACE = OptimizationProblem((Y, p) -> trace_value(Y.A, p);
    gradient = trace_gradient!, hvp = trace_product!)
const TRACE_DIFFERENCES = OptimizationProblem(
    (Y, p) -> trace_value(Y.A, p); gradient = trace_gradient!)

# The data for a point of size 6 × 3. On the Grassmann manifold `N = I` and `C = 0`, so the objective
# depends on the span of `Y` alone.
trace_matrix(T) = T[i == j ? i : 1 // (i + j) for i in 1:6, j in 1:6]
function trace_data(::Type{<:StiefelManifold}, T)
    (A = trace_matrix(T), N = T[3 0 0; 0 2 0; 0 0 1],
        C = T[(-1)^(i * j) * i // (j + 1) for i in 1:6, j in 1:3])
end
function trace_data(::Type{<:GrassmannManifold}, T)
    (A = trace_matrix(T), N = T[1 0 0; 0 1 0; 0 0 1], C = zeros(T, 6, 3))
end
trace_point(::Type{M}, T) where {M} = rand(Xoshiro(2), M{T}, 6, 3)

# `‖B − YWᵀ‖²/2 + Σu⁴/4 + u₁W₁₁`, in which each leaf is coupled to another one.
function coupled_value(Y, W, u, B)
    sum(abs2, B - Y * W') / 2 + sum(x -> x^4, u) / 4 + u[1] * W[1, 1]
end
function coupled_gradient!(g, x, B)
    R = B - x.Y.A * x.W'
    g.Y .= .-(R * x.W)
    g.W .= .-(R' * x.Y.A)
    g.W[1, 1] += x.u[1]
    g.u .= x.u .^ 3
    g.u[1] += x.W[1, 1]
    nothing
end
function coupled_product!(Hv, x, v, B)
    R = B - x.Y.A * x.W'
    dR = -(v.Y * x.W' + x.Y.A * v.W')
    Hv.Y .= .-(dR * x.W) .- R * v.W
    Hv.W .= .-(dR' * x.Y.A) .- R' * v.Y
    Hv.W[1, 1] += v.u[1]
    Hv.u .= 3 .* x.u .^ 2 .* v.u
    Hv.u[1] += v.W[1, 1]
    nothing
end
const COUPLED = OptimizationProblem((x, B) -> coupled_value(x.Y.A, x.W, x.u, B);
    gradient = coupled_gradient!, hvp = coupled_product!)
const COUPLED_DIFFERENCES = OptimizationProblem(
    (x, B) -> coupled_value(x.Y.A, x.W, x.u, B); gradient = coupled_gradient!)

coupled_data(T) = T[1 // (i + j) for i in 1:5, j in 1:4]
function coupled_point(T)
    NetworkParameters((Y = rand(Xoshiro(2), StiefelManifold{T}, 5, 2),
        W = T.(randn(Xoshiro(3), 4, 2)), u = T.(randn(Xoshiro(4), 3))))
end
