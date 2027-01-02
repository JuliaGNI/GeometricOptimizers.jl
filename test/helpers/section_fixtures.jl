# Shared points, losses and comparisons for the tests of the solve core on `SymplecticStiefelManifold`
# and `BiorthogonalManifold`. `symplectic_points.jl` is included before it.

using GeometricOptimizers
using GeometricOptimizers: evaluate!!, direction!!, _gram_factor
using LinearAlgebra: Diagonal, I, dot, eigvals, issuccess, norm, qr, tr
using NeuralNetworkParameters: NetworkParameters
using Random: Xoshiro

# Two square points with a linear loss `⟨G, Y.A⟩`. Their section has no free part, and every expected
# value of the tests is a closed form in these integers.
function symplectic_fixture(::Type{T}) where {T}
    (SymplecticStiefelManifold(T[1 2; 0 1]), T[0 1; 3 -2])
end
function biorthogonal_fixture(::Type{T}) where {T}
    (BiorthogonalManifold(T[1 2 1 0; 0 1 -2 1]), T[0 2 0 0; 1 -2 0 0])
end
fixtures(::Type{T}) where {T} = (symplectic_fixture(T), biorthogonal_fixture(T))

# A symplectic point with fewer columns than rows, and `UᵀU = [1 2; 2 6]`, with a linear loss.
function tall_symplectic_fixture(::Type{T}) where {T}
    (SymplecticStiefelManifold(T[1 2; 0 1; 0 1; 0 0]), T[1 0; 0 1; 2 1; 1 -1])
end

# `M⁺ = 𝕁ᵀMᵀ𝕁`, and the generator of a step along `Δ` at `U` as a dense matrix, both in `Float64`.
function dense_adjoint(M)
    poisson(Float64, size(M, 2))' * Float64.(M)' * poisson(Float64, size(M, 1))
end
function dense_generator(U, Δ)
    u, δ = Float64.(U), Float64.(Δ)
    S = dense_adjoint(u) * δ
    A, H = (S - dense_adjoint(S)) / 2, δ - u * S
    hcat(u, H) * vcat(A * dense_adjoint(u) - dense_adjoint(H), dense_adjoint(u))
end

# The drift `‖A⁺A - I‖` of a matrix, in `Float64`.
dense_drift(A) = norm(dense_adjoint(A) * Float64.(A) - I)
# A seeded matrix with the drift `d < 1`, next to a point with a condition number of at most 4.
function drifted_matrix(rng, T, N, n, d)
    A, E = conditioned_point(rng, Float64, N, n).A, randn(rng, N, n)
    lower, upper = 0.0, 10.0
    for _ in 1:60
        middle = (lower + upper) / 2
        dense_drift(A + middle * E) < d ? (lower = middle) : (upper = middle)
    end
    T.(A + lower * E)
end

# The defect of the frame `[U λ]` in the basis of a symplectic section.
function frame_defect(pt)
    S = hcat(pt.Y.A, pt.λ)
    N, n = size(pt.Y.A)
    norm(S' * poisson(eltype(S), N) * S - adapted_poisson(eltype(S), N, n))
end
frame_defect(pt::SymplecticStiefelManifold) = GeometricOptimizers.check(pt)

# The canonical-like metric with the matrix of (4.2) and Proposition 4.1 (I) of Gao, Son, Absil and
# Stykel, doi:10.1137/20M1348522, in `Float64`.
function dense_canonical_like(U, Δ₁, Δ₂, ρ)
    u = Float64.(U)
    J₁, J₂ = poisson(Float64, size(u, 1)), poisson(Float64, size(u, 2))
    B = J₁ * u * u' * J₁' / ρ - (J₁ * u * J₂ * u' * J₁' - J₁)^2
    tr(Float64.(Δ₁)' * B * Float64.(Δ₂))
end

# Seeded points of a stored size, drawn in `Float64` and rounded.
function symplectic_draw(rng, T, N, n)
    SymplecticStiefelManifold(T.(conditioned_point(rng, Float64, N, n).A))
end
function biorthogonal_draw(rng, T, N, n2)
    BiorthogonalManifold(T.(rand(rng, BiorthogonalManifold{Float64}, N, n2).A))
end
# A pair `(Q₁DE, Q₁D⁻¹E)` with an orthogonal `Q₁`, orthonormal columns of `E` and the entries of the
# diagonal `D` in `[1/2, 2]`, as in `conditioned_point`, so that no singular value of `Φ` or `Ψ` exceeds 2.
# A draw of `rand` has no such bound, and the round-off of a check of the algebra then has none either.
function conditioned_pair(rng, T, N, n2)
    Q₁, Q₂ = (Matrix(qr(randn(rng, N, N)).Q) for _ in 1:2)
    d = exp2.(2 .* rand(rng, N) .- 1)
    E = Q₂[:, 1:(n2 ÷ 2)]
    BiorthogonalManifold(T.(hcat(Q₁ * (d .* E), Q₁ * (E ./ d))))
end

# Points of `Sp(2) = SL(2)` with the condition numbers `κ₀ ≈ 1/√eps(T)` and `1.5κ₀`, between two
# rotations. The squared norm of a tangent rounds to a negative number at some points of each. The
# factor of `UᵀU` fails at few points of the first and at more of the second. Which points do so depends
# on the rounding of the machine, so a test counts them over both.
function ill_conditioned_points(::Type{T}) where {T}
    κ₀ = T === Float32 ? 4e3 : 1e8
    rotation(a) = [cos(a) -sin(a); sin(a) cos(a)]
    stretch(κ) = [sqrt(κ) 0; 0 1 / sqrt(κ)]
    [SymplecticStiefelManifold(T.(rotation(θ) * stretch(κ) * rotation(φ)))
     for κ in (κ₀, 1.5κ₀) for θ in 0.05:0.1:1.55 for φ in 0.05:0.1:1.55]
end

# Those of them where the factor of `UᵀU` fails, and of these the ones where a solve with the failed
# factor is finite. It is finite where the last pivot is negative, and not where the pivot is zero.
function failed_factor_points(::Type{T}) where {T}
    failed = filter(U -> !issuccess(_gram_factor(U)), ill_conditioned_points(T))
    (failed, filter(U -> all(isfinite, _gram_factor(U) \ Matrix(U.A')), failed))
end

# Put the completion `λ` into the point of a solver, as the state holds it after `init`.
function set_section!(pt, prev_pt, λ)
    copyto!(pt.λ, λ)
    copyto!(prev_pt.λ, λ)
end
# The section `λ` after the group element `h` of condition number 32 that fixes the point.
function other_section(::SymplecticStiefelManifold, λ)
    m = size(λ, 2) ÷ 2
    Q = orthosymplectic_point(Xoshiro(51), Float64, 2m, 2m).A
    D = Diagonal(vcat(fill(sqrt(32), m), fill(1 / sqrt(32), m)))
    λ * (Q * D)
end
function other_section(::BiorthogonalManifold, λ)
    m = size(λ, 2) ÷ 2
    Q = Matrix(qr(randn(Xoshiro(52), m, m)).Q)
    D = Diagonal(range(1, 32; length = m))
    hcat(λ[:, 1:m] * (Q * D), λ[:, (m + 1):end] * (Q * inv(D)))
end

# A tree of a Stiefel, a symplectic and a biorthogonal leaf and a matrix, and the targets of its leaves.
function section_tree(::Type{T}; seed = 61) where {T}
    rng = Xoshiro(seed)
    St = StiefelManifold(T.(rand(rng, StiefelManifold{Float64}, 6, 2).A))
    Sp = symplectic_draw(rng, T, 6, 2)
    Bi = biorthogonal_draw(rng, T, 6, 4)
    x = NetworkParameters((; St, l = (; Sp, Bi), W = T.(randn(rng, 2, 3))))
    draw(dims...) = T.(randn(rng, dims...))
    (x, (; St = draw(6, 2), Sp = draw(6, 2), Bi = draw(6, 4), W = draw(2, 3)))
end
array(x::Manifold) = x.A
array(x) = x
leaves(x) = (; x.St, x.l..., x.W)
tree_loss(x, p) = sum(k -> sum(abs2, array(leaves(x)[k]) .- p[k]) / 2, keys(p))
function tree_gradient!(g, x, p)
    foreach(k -> leaves(g)[k] .= array(leaves(x)[k]) .- p[k], keys(p))
end
const TREE = OptimizationProblem(tree_loss; gradient = tree_gradient!)

# The message of the `ArgumentError` of `f`, or "accepted".
function refusal(f)
    try
        f()
        "accepted"
    catch e
        e isa ArgumentError ? e.msg : rethrow()
    end
end

linear_loss(Y, G) = dot(G, Y.A)
linear_gradient!(g, Y, G) = (g .= G; nothing)
const LINEAR = OptimizationProblem(linear_loss; gradient = linear_gradient!)

distance_loss(Y, C) = sum(abs2, Y.A .- C) / 2
distance_gradient!(g, Y, C) = (g .= Y.A .- C; nothing)
const DISTANCE = OptimizationProblem(distance_loss; gradient = distance_gradient!)

# The symplectic eigenvalue problem. By Williamson's theorem its minimum over `2N × 2n` points is twice
# the sum of the `n` smallest symplectic eigenvalues of `M`.
eigenvalue_loss(U, M) = tr(U.A' * M * U.A)
eigenvalue_gradient!(g, U, M) = (g .= 2 .* (M * U.A); nothing)
const EIGENVALUES = OptimizationProblem(eigenvalue_loss; gradient = eigenvalue_gradient!)
function spd_matrix(rng, N)
    A = randn(rng, N, N)
    A * A' + I
end
function williamson_minimum(M, n2)
    N = size(M, 1)
    J = [zeros(N ÷ 2, N ÷ 2) I; -I zeros(N ÷ 2, N ÷ 2)]
    d = sort(abs.(imag.(eigvals(J * M))))[1:2:end]
    2 * sum(d[1:(n2 ÷ 2)])
end

# `a` equals `b` to `tol` relative to `max(1, ‖b‖)`.
function near(a::T, b; tol = 64 * eps(T)) where {T <: AbstractFloat}
    abs(a - b) ≤ tol * max(1, abs(b))
end
function near(a::AbstractArray{T}, b; tol = 64 * eps(T)) where {T}
    norm(a - b) ≤ tol * max(1, norm(b))
end
# The same for an expected value that is given to eight decimals.
near8(a::T, b) where {T} = near(a, b; tol = 5e-9 + 64 * eps(T))

# A solver of `method` that holds the value, the gradient and the direction at its start.
function prepared(prob, Y, method, p; kwargs...)
    solver = init(prob, Y, method, p; kwargs...)
    evaluate!!(solver; refresh = false)
    direction!!(solver.state, solver.method)
    solver
end
