# The allocating bodies of the `𝔄` algorithms and of the `Cayley` differential, with no workspace,
# that the in-place forms of `src/` must reproduce. The in-place forms promise the same
# answer to the bit wherever they keep the product order, and a test that compared them with the
# allocating methods of `src/` would compare one implementation with itself once those delegate to
# the in-place forms. These change only where the algorithm changes, such as its balancing, and
# never to follow a rewrite of the in-place forms.
#
# What they are for, and what they are not. These are *transcriptions*: the same algorithm written
# out with whole-matrix operations instead of block views and preallocated buffers. They catch a
# buffer that is read before it is written, a block view with the wrong range, an argument rebuilt
# from the wrong matrix, a scratch array that leaks between calls. They cannot catch an error in the
# algorithm itself, because they would make the same one. Accuracy is therefore measured elsewhere,
# against oracles that share no code with `src/`: the 256-bit defining series `series_𝔄` and the
# `2 × 2` closed form `two_by_two_𝔄`, both in `test/retractions/modified_exponential.jl`, and
# `AugmentedPade`, which is `Base.exp` of an augmented matrix.

using GeometricOptimizers: ScaledSquaring, NativePade, AugmentedPade, unit_matrix, opnorm₁,
                           lift_factors, lift_from_columns, StiefelProjection
using LinearAlgebra: LinearAlgebra, norm

function reference_𝔄(A::AbstractMatrix)
    T = eltype(A)
    term = unit_matrix(A)
    next = zero(A)
    𝔄A = copy(term)
    n = 2
    while norm(term) > eps(real(T))
        LinearAlgebra.mul!(next, term, A, T(inv(n)), zero(T))
        term, next = next, term
        𝔄A .+= term
        n += 1
    end
    𝔄A
end

reference_scaled_kernel(X::AbstractMatrix, ::ScaledSquaring) = reference_𝔄(X)

# The balancing `D = diag(𝕀, t𝕀)` of `𝔄!`, with `t` the power of two nearest `√(b/a)` for the
# one-norms `a` and `b` of the upper-right and lower-left blocks, and one where either is zero or that
# power of two is not finite.
#
# It does not replicate `_balance!`, and that is the point of having it. `_balance!` never forms `D`:
# it writes `X′` by multiplying one block view in place and dividing the other, reusing `colsum` for
# both block norms, and `_unbalance!` undoes that on the result. Here `D` is built as an explicit
# `Diagonal` and the similarity is the plain `D \ X * D` of its definition, so the test asserts that
# the block arithmetic of `src/` is the similarity it claims to be, rather than asserting that one
# spelling of the block arithmetic equals another. The rule for `t` is the same in both, and a
# mistake in that rule would be invisible to this test; it is the two-sided bound on the resulting
# block norms in `test/retractions/modified_exponential.jl` that checks the rule itself.
function reference_balancing(X::AbstractMatrix)
    m = size(X, 1)
    n = m ÷ 2
    T = real(eltype(X))
    a, b = isodd(m) ? (zero(T), zero(T)) :
           (opnorm₁(X[1:n, (n + 1):m]), opnorm₁(X[(n + 1):m, 1:n]))
    t = iszero(a) || iszero(b) ? one(T) : exp2(round((log2(b) - log2(a)) / 2))
    t = isfinite(t) ? t : one(T)
    LinearAlgebra.Diagonal([i ≤ n || isodd(m) ? one(T) : t for i in 1:m])
end

# `𝔄!` keeps `X` where the balance would raise its one-norm, and so does this.
function reference_𝔄(X::AbstractMatrix, algorithm::Union{ScaledSquaring, NativePade})
    D = reference_balancing(X)
    X′ = D \ X * D
    if opnorm₁(X) < opnorm₁(X′)
        D = one(D)
        X′ = copy(X)
    end
    nrm = opnorm₁(X′)
    s = nrm > algorithm.θ ? ceil(Int, log2(nrm / algorithm.θ)) : 0
    scale = eltype(X)(2)^s

    W = reference_scaled_kernel(X′ / scale, algorithm) / scale
    for _ in 1:s
        W = 2 * W + W * X′ * W
    end

    D * W / D
end

function reference_native_pade_polynomials(X::AbstractMatrix, 𝕀::AbstractMatrix)
    T = eltype(X)
    X² = X * X
    X⁴ = X² * X²

    p = 𝕀 + T(1 // 26) * X +
        X² * (T(5 // 156) * 𝕀 + T(1 // 858) * X) +
        X⁴ * (T(1 // 5720) * 𝕀 + T(1 // 205920) * X + T(1 // 8648640) * X²)
    q = 𝕀 - T(6 // 13) * X +
        X² * (T(5 // 52) * 𝕀 - T(5 // 429) * X) +
        X⁴ * (T(1 // 1144) * 𝕀 - T(1 // 25740) * X + T(1 // 1235520) * X²)

    p, q
end

function reference_scaled_kernel(X::AbstractMatrix, ::NativePade)
    𝕀 = unit_matrix(X)
    p, q = reference_native_pade_polynomials(X, 𝕀)

    q⁻¹ = 2 * 𝕀 - q
    for _ in 1:4
        q⁻¹ = q⁻¹ * (2 * 𝕀 - q * q⁻¹)
    end

    q⁻¹ * p
end

function reference_𝔄(X::AbstractMatrix, ::AugmentedPade)
    m = size(X, 1)
    T = eltype(X)
    augmented = [X one(X); zeros(T, m, m) zeros(T, m, m)]

    exp(augmented)[1:m, (m + 1):(2m)]
end

function reference_cayley_differential(B, α)
    T = eltype(B)
    iszero(α) && return B

    a = T(α) / 2
    B̂, B̄ = lift_factors(B)
    E = StiefelProjection(B)
    G = B̄' * B̂
    𝕀 = one(G)

    w₁ = E + B̂ * ((𝕀 - a * G) \ (a * (B̄' * E)))      # M E
    w₂ = B̂ * (B̄' * w₁)                                # B̄ M E
    V = w₂ - B̂ * ((𝕀 + a * G) \ (a * (B̄' * w₂)))     # Mᵀ B̄ M E

    lift_from_columns(B, V)
end
