# Global Tangent Spaces

In `GeometricOptimizers` standard neural network optimizers are generalized to [homogeneous spaces](@ref "Homogeneous Spaces") by leveraging the special structure of the tangent spaces of this class of manifolds. When we introduced homogeneous spaces we already talked about that every tangent space to a homogeneous space ``T_Y\mathcal{M}`` is of the form: 

```math
    T_Y\mathcal{M} = \mathfrak{g} \cdot Y := \{AY: A\in{}\mathfrak{g}\}.
```

We then have a decomposition of ``\mathfrak{g}`` into a vertical part ``\mathfrak{g}^{\mathrm{ver}, Y}`` and a horizontal part ``\mathfrak{g}^{\mathrm{hor}, Y}`` and the horizontal part is isomorphic to ``T_Y\mathcal{M}`` via:

```math
    \mathfrak{g}^{\mathrm{hor}, Y} = \{\Omega(\Delta): \Delta\in{}T_Y\mathcal{M} \}.
```

We now identify a special element ``E \in \mathcal{M}`` and designate the horizontal component ``\mathfrak{g}^{\mathrm{hor}, E}`` as our *global tangent space*. We will refer to this global tangent space by ``\mathfrak{g}^\mathrm{hor}``. We can now find a transformation from any ``\mathfrak{g}^{\mathrm{hor}, Y}`` to ``\mathfrak{g}^\mathrm{hor}`` and vice-versa (these spaces are isomorphic). If the metric on ``G`` is bi-invariant, as the canonical metric on ``SO(N)`` is, this transformation is a conjugation:

```@eval
Main.theorem(raw"Let the metric on ``G`` be bi-invariant, and let ``A\in{}G`` an element such that ``AE = Y``. Then we have
" * Main.indentation * raw"```math
" * Main.indentation * raw"A^{-1}\cdot\mathfrak{g}^{\mathrm{hor},Y}\cdot{}A = \mathfrak{g}^\mathrm{hor},
" * Main.indentation * raw"```
" * Main.indentation * raw"i.e. for every element ``B\in\mathfrak{g}^\mathrm{hor}`` we can find a ``B^Y \in \mathfrak{g}^{\mathrm{hor},Y}`` s.t. ``B = A^{-1}B^YA`` (and vice-versa). The map ``B^Y\mapsto{}A^{-1}B^YA`` is an isometry.")
```

```@eval
Main.proof(raw"For ``V\in\mathfrak{g}`` we have ``AVA^{-1}Y = AVE``, so ``V\mapsto{}AVA^{-1}`` maps ``\mathfrak{g}^{\mathrm{ver},E}`` onto ``\mathfrak{g}^{\mathrm{ver},Y}``. Because the metric is bi-invariant, its inner product on ``\mathfrak{g}`` is invariant under ``V\mapsto{}AVA^{-1}``, so this map also sends the orthogonal complement ``\mathfrak{g}^\mathrm{hor}`` of ``\mathfrak{g}^{\mathrm{ver},E}`` onto the orthogonal complement ``\mathfrak{g}^{\mathrm{hor},Y}`` of ``\mathfrak{g}^{\mathrm{ver},Y}``. Its inverse is the map of the theorem.")
```

Without bi-invariance the conjugation of an element of ``\mathfrak{g}^{\mathrm{hor},Y}`` in general has a vertical part, so the statement above fails (an example is the [symplectic Stiefel manifold](@ref "The Global Tangent Space for the Symplectic Stiefel Manifold") with its Riemannian metric). The two spaces are still isomorphic for every complement of the vertical space, if the vertical part is removed:

```@eval
Main.theorem(raw"Let ``\mathfrak{g}^{\mathrm{hor},Y}`` be any complement of ``\mathfrak{g}^{\mathrm{ver},Y}``, ``\mathfrak{g}^\mathrm{hor}`` any complement of ``\mathfrak{g}^{\mathrm{ver},E}``, and ``A\in{}G`` an element such that ``AE = Y``. Then
" * Main.indentation * raw"```math
" * Main.indentation * raw"\mathfrak{g}^{\mathrm{hor},Y}\to\mathfrak{g}^\mathrm{hor}, \quad B^Y\mapsto\mathrm{pr}_{\mathfrak{g}^\mathrm{hor}}(A^{-1}B^YA),
" * Main.indentation * raw"```
" * Main.indentation * raw"where ``\mathrm{pr}_{\mathfrak{g}^\mathrm{hor}}`` is the projection along ``\mathfrak{g}^{\mathrm{ver},E}``, is an isomorphism. Its image ``B`` satisfies ``ABE = B^YY``, and when the metric is bi-invariant and ``\mathfrak{g}^{\mathrm{hor},Y}`` and ``\mathfrak{g}^\mathrm{hor}`` are the orthogonal complements of the vertical spaces, it is the conjugation of the theorem above.")
```

```@eval
Main.proof(raw"Write ``A^{-1}B^YA = V + B`` with ``V\in\mathfrak{g}^{\mathrm{ver},E}`` and ``B\in\mathfrak{g}^\mathrm{hor}``. Then ``ABE = A(V + B)E = B^YAE = B^YY``. If ``B = 0``, then ``B^YY = 0``, so ``B^Y`` is vertical and horizontal at ``Y``, and ``B^Y = 0``. The map is therefore injective, and the two spaces have the same dimension as ``T_Y\mathcal{M}``. Under the hypotheses of the first theorem ``A^{-1}B^YA\in\mathfrak{g}^\mathrm{hor}``, so ``V = 0``.")
```

The isomorphism of the second theorem is not an isometry in general: it carries the inner product of ``\mathfrak{g}^{\mathrm{hor},Y}`` to an inner product on ``\mathfrak{g}^\mathrm{hor}`` that can depend on ``A``.

We should note that we have written all Lie group and Lie algebra actions as simple matrix multiplications, like ``AE = Y``. For some Lie groups and Lie algebras, as the Lie group of isomorphisms on some domain ``\mathcal{D}``, this notation may not be appropriate [holm2009geometric](@cite). These Lie groups are however not relevant for what we use in `GeometricOptimizers` and we will stick to regular matrix notation.

## Global Sections

Note that the theorem above requires us to find an element ``A\in{}G`` such that ``AE = Y``. We will call such a mapping ``\lambda:\mathcal{M}\to{}G`` a *global section*[^1]. 

[^1]: Global sections are also crucial for [parallel transport](@ref "Parallel Transport") in `GeometricOptimizers`. A global section is first updated, i.e. ``\Lambda^{(t)} \gets \mathrm{update}(\Lambda^{(t-1)});`` and on the basis of this we then update the element of the manifold ``Y\in\mathcal{M}`` and the tangent vector ``\Delta\in{}T\mathcal{M}``.

```@eval
Main.definition(raw"We call a mapping ``\lambda`` from a homogeneous space ``\mathcal{M}`` to its associated Lie group ``G`` a **global section** if ``\forall{}Y\in\mathcal{M}`` it satisfies:
" * Main.indentation * raw"```math
" * Main.indentation * raw"\lambda(Y)E = Y,
" * Main.indentation * raw"```
" * Main.indentation * raw"where ``E`` is the distinct element of the homogeneous space.")
```

Note that in general global sections are not unique because the rank of ``G`` is in general greater than that of ``\mathcal{M}``.

## The Four Global Tangent Spaces

The sections below introduce ``\mathfrak{g}^\mathrm{hor}`` for each manifold in the same five steps:

1. **Group and distinct element**: the Lie group ``G`` that acts transitively, and the element ``E`` (always built from [`StiefelProjection`](@ref)).
2. **Vertical space**: the Lie algebra of the stabilizer of ``E``, on which the action at ``E`` vanishes.
3. **Horizontal space**: the complement of the vertical space that serves as ``\mathfrak{g}^\mathrm{hor}``, how it is chosen, and the lift type that stores it.
4. **Section**: what [`global_section`](@ref) completes ``Y`` with, and the inverse ``\lambda(Y)^{-1}``.
5. **`global_rep`**: the blocks of ``\lambda(Y)^{-1}\Omega(Y, \Delta)\lambda(Y)``, computed from ``\Delta`` without forming ``\Omega``.

| manifold | group ``G`` | ``\mathfrak{g}^\mathrm{hor}`` | chosen as the complement | section ``\lambda(Y)`` | ``\lambda(Y)^{-1}`` | lift type |
|---|---|---|---|---|---|---|
| [`StiefelManifold`](@ref) | ``O(N)`` | ``\begin{pmatrix} A & -B^T \\ B & \mathbb{O} \end{pmatrix}``, ``A`` skew | orthogonal in ``\frac{1}{2}\mathrm{tr}(X^TY)`` | ``[Y\ \ Y_\perp]`` | ``\lambda(Y)^T`` | [`StiefelLieAlgHorMatrix`](@ref) |
| [`GrassmannManifold`](@ref) | ``O(N)`` | ``\begin{pmatrix} \mathbb{O} & -B^T \\ B & \mathbb{O} \end{pmatrix}`` | orthogonal in ``\frac{1}{2}\mathrm{tr}(X^TY)`` | ``[Y\ \ Y_\perp]`` | ``\lambda(Y)^T`` | [`GrassmannLieAlgHorMatrix`](@ref) |
| [`SymplecticStiefelManifold`](@ref) | ``Sp(2N)`` | ``\begin{pmatrix} \mathcal{A} & -\mathcal{B}^+ \\ \mathcal{B} & \mathbb{O} \end{pmatrix}``, ``\mathcal{A}`` Hamiltonian | orthogonal in the pseudo-metric ``h`` | ``[U\ \ U^s]`` | ``\bar{\mathbb{J}}^T\lambda(U)^T\mathbb{J}_{2N}`` | [`SymplecticLieAlgHorMatrix`](@ref) |
| [`BiorthogonalManifold`](@ref) | ``GL(N)`` | ``\begin{pmatrix} A & C \\ B & \mathbb{O} \end{pmatrix}`` | the matrices that vanish where the vertical ones do not | ``[\Phi\ \ K]`` | ``[\Psi\ \ \tilde{K}]^T`` | [`BiorthogonalLieAlgHorMatrix`](@ref) |

In all four, ``\mathfrak{g}^\mathrm{hor}`` is the same subspace of the Lie algebra at every point, which is what makes it a *global* tangent space, and it is invariant under the stabilizer of ``E``.

## The Global Tangent Space for the Stiefel Manifold

1. **Group and distinct element.** ``O(N)`` acts on ``St(n, N)`` by ``Y\mapsto{}QY``, and ``E`` is the first ``n`` columns of ``\mathbb{I}_N``. For ``n < N`` the subgroup ``SO(N)`` acts transitively as well; for ``n = N`` it does not, because ``St(N, N) = O(N)`` has two components.
2. **Vertical space.** ``X\in\mathfrak{so}(N)`` with ``XE = \mathbb{O}`` has its first ``n`` columns, and by skew-symmetry its first ``n`` rows, equal to zero: ``\mathfrak{g}^\mathrm{ver} = \{\mathrm{diag}(\mathbb{O}, C) : C\in\mathfrak{so}(N-n)\}``, the Lie algebra of the stabilizer ``\mathrm{diag}(\mathbb{I}_n, SO(N-n))``.
3. **Horizontal space.** The orthogonal complement in the canonical inner product ``\frac{1}{2}\mathrm{tr}(X^TY)``, the matrices ``\begin{pmatrix} A & -B^T \\ B & \mathbb{O} \end{pmatrix}`` with ``A\in\mathfrak{so}(n)``; [`StiefelLieAlgHorMatrix`](@ref) stores ``(A, B)``.
4. **Section.** ``\lambda(Y) = [Y\ \ Y_\perp]`` with ``Y_\perp`` an orthonormal basis of the orthogonal complement of the columns of ``Y``; ``\lambda(Y)^{-1} = \lambda(Y)^T``.
5. **`global_rep`.** ``A = \mathrm{skew}(Y^T\Delta)`` and ``B = Y_\perp^T\Delta``.

The rest of this section works through these steps in code. We pick as distinct element ``E`` (which build by calling [`StiefelProjection`](@ref)):

```math
E = \begin{bmatrix}
\mathbb{I}_n \\ 
\mathbb{O}
\end{bmatrix}\in{}St(n, N).
```

Based on this, elements of the vector space ``\mathfrak{g}^{\mathrm{hor}, E} =: \mathfrak{g}^{\mathrm{hor}}`` are: 

```math
\bar{B} = \begin{pmatrix}
A & -B^T \\ B & \mathbb{O}
\end{pmatrix},
```

where ``A`` is a skew-symmetric matrix of size ``n\times{}n`` and ``B`` is an arbitrary matrix of size ``(N - n)\times{}n``. Arrays of type ``\mathfrak{g}^{\mathrm{hor}, E} \equiv \mathfrak{g}^\mathrm{hor}`` are implemented in `GeometricOptimizers` under the name [`StiefelLieAlgHorMatrix`](@ref).

We can call this with e.g. a skew-symmetric matrix ``A`` and an arbitrary matrix ``B``:

```@example call_stiefel_lie_alg_hor_matrix_1
using GeometricOptimizers # hide

N, n = 5, 2

A = rand(SkewSymMatrix, n)
```

```@example call_stiefel_lie_alg_hor_matrix_1
B = rand(N - n, n)
```

The constructor is then called as follows:

```@example call_stiefel_lie_alg_hor_matrix_1
B̄ = StiefelLieAlgHorMatrix(A, B, N, n)
```

We can also call it with a matrix of shape ``N\times{}N``:

```@example call_stiefel_lie_alg_hor_matrix_1
B̄₂ = Matrix(B̄) # note that this does not have any special structure

StiefelLieAlgHorMatrix(B̄₂, n)
```

Or we can call it on ``T_E\mathcal{M}\subset\mathbb{R}^{N\times{}n},`` i.e. a matrix of shape ``N\times{}n``:

```@example call_stiefel_lie_alg_hor_matrix_1
E = StiefelProjection(N, n)
```

```@example call_stiefel_lie_alg_hor_matrix_1
B̄₃ = B̄ * E

StiefelLieAlgHorMatrix(B̄₃, n)
```

We now demonstrate how to map from an element of ``\mathfrak{g}^{\mathrm{hor}, Y}`` to an element of ``\mathfrak{g}^\mathrm{hor}``:

```@example global_section
using GeometricOptimizers # hide
using GeometricOptimizers: Ω

N, n = 5, 2 # hide
Y = rand(StiefelManifold, N, n)
Δ = rgrad(Y, rand(N, n))
ΩΔ = Ω(Y, Δ)
λY = GlobalSection(Y) 

λY_mat = Matrix(λY)

round.(λY_mat' * ΩΔ * λY_mat; digits = 3)
```

Performing this computation directly is computationally very inefficient however and the user is strongly discouraged to call `Matrix` on an instance of `GlobalSection`. The better option is calling `global_rep`:

```@example global_section
using GeometricOptimizers: _round # hide

_round(global_rep(λY, Δ); digits = 3)
```

Internally `GlobalSection` calls the function [`GeometricOptimizers.global_section`](@ref) which does the following for the Stiefel manifold: 

```julia
A = randn(N, N - n) # or the gpu equivalent
A = A - Y * (Y' * A)
B = A / maximum(abs, A)                # so that the Gram matrix cannot overflow
Q = B / cholesky(Symmetric(B'B)).U     # first pass
λ = Q / cholesky(Symmetric(Q'Q)).U     # second pass; see below
Y⟂ = _cholesky_qr2(λ - Y * (Y' * λ))   # the same projection and orthonormalization once more
```

So we draw ``(N - n)`` new columns randomly, subtract the part that is spanned by the columns of ``Y`` and then orthonormalize the resulting matrix. The result is a matrix of ``(N - n)`` columns that is orthogonal to ``Y`` and is typically referred to as ``Y_\perp``  [absil2004riemannian, absil2008optimization, bendokat2020grassmann](@cite). We can easily check that this ``Y_\perp`` is indeed orthogonal to ``Y``.

The last line is there because of rounding. The first projection leaves a rounding error in the span of ``Y``, and the orthonormalization multiplies it by the condition number of the projected draw, which is large now and then; in `Float32` the worst of a few thousand draws has ``\|Y^T\lambda\|`` of order ``10^{-2}``. ``\lambda`` is orthonormal, so projecting and orthonormalizing it again amplifies nothing, and ``Y_\perp`` is orthogonal to ``Y`` to rounding. The proof below is in exact arithmetic, where one pass is enough.

The orthonormalization is **CholeskyQR2** (the Cholesky step shown twice above) and not `LinearAlgebra.qr`. `qr` is the textbook answer, but it is a host factorization for several of the backends supported here: `Metal` implements no `qr` for its array type at all, so a `qr` here would put [`GlobalSection`](@ref) and therefore [`Optimizer`](@ref) out of reach on such a device. CholeskyQR2 is expressible in matrix products, reductions and triangular solves alone, so it runs wherever the point already is, and its ``\|Q^TQ - \mathbb{I}\|`` is measured *smaller* than the host Householder QR's at every size tried. What the two give differs by the sign of each column, because CholeskyQR2's ``R`` has a positive diagonal and Householder's need not.

The price is that forming ``A^TA`` squares the condition number, and ``A`` above is square inside the complement of ``Y``. In `Float32` that breaks the factorization down on about one draw in a hundred and twenty. Such a draw is *replaced* rather than repaired, because it is Gaussian noise and carries no information; this is what [`GeometricOptimizers.orthonormal_columns`](@ref) does. A replacement fails at a somewhat higher rate again, so the redraw is bounded and raises rather than returning a result it did not produce cleanly.

On a device, CholeskyQR2 keeps the point there; it is not the faster route. `scripts/orthonormalization_device_cost.jl` measures it on an M4 Max with Julia 1.13.1, Metal 1.11.1 and the development version of GeometricOptimizers after 0.8.0, in `Float32`, at the ``N\times(N-3)`` shape that [`global_section`](@ref) uses: a cold session, one warm-up, the median of five runs, `Metal.synchronize()` in the timed region, and the host on one BLAS thread.

| ``N`` | CholeskyQR2 on Metal | host `qr!` | download, host `qr!`, upload |
|---|---|---|---|
| 20 | 7.3 ms | 46 μs | 0.60 ms |
| 400 | 29 ms | 12 ms | 19 ms |

At these sizes the device time is mostly launch and synchronisation latency. The second pass is necessary: on Metal in `Float32` at the same shape, ``\|Q^TQ - \mathbb{I}\|`` after one pass is ``9.7\times10^{-6}`` at ``N = 20`` and ``1.9\times10^{-3}`` at ``N = 400``, against ``7.1\times10^{-7}`` and ``7.7\times10^{-6}`` after the second.

```@eval
Main.theorem(raw"The matrix ``Y_\perp`` constructed with the algorithm above satisfies
" * Main.indentation * raw"```math
" * Main.indentation * raw"Y^TY_\perp = \mathbb{O}_{n\times{}n},
" * Main.indentation * raw"```
" * Main.indentation * raw"and
" * Main.indentation * raw"```math
" * Main.indentation * raw"(Y_\perp)^TY_\perp = \mathbb{I}_n,
" * Main.indentation * raw"```
" * Main.indentation * raw"i.e. all the columns in the big matrix ``[Y, Y_\perp]\in\mathbb{R}^{N\times{}N}`` are mutually orthonormal and it therefore is an element of ``SO(N)``.")
```

```@eval
Main.proof(raw"The orthonormalization writes the drawn matrix as ``QR``, with ``Q`` orthonormal and ``R`` upper triangular; for CholeskyQR2 ``R`` is the product of the two Cholesky factors, and a product of upper triangular matrices is upper triangular. The second property is then trivially satisfied because ``Q`` is orthonormal. For the first property note that ``Y^TQR = \mathbb{O}`` is zero because we have subtracted the ``Y`` component from the matrix ``QR``. The matrix ``R\in\mathbb{R}^{(N-n)\times{}(N-n)}`` further has the property ``[R]_{ij} = 0`` for ``i > j`` and we have that 
" * Main.indentation * raw"```math
" * Main.indentation * raw"(Y^TQ)R = [r_{11}(Y^TQ)_{1\bullet}, r_{12}(Y^TQ)_{1\bullet} + r_{22}(Y^TQ)_{2\bullet}, \ldots, \sum_{i=1}^{N-n}r_{i(N-n)}(Y^TQ)_{i\bullet}].
" * Main.indentation * raw"```
" * Main.indentation * raw"Now all the coefficients ``r_{ii}`` are non-zero because the matrix we factorized has full rank, and for CholeskyQR2 they are in addition positive, which is what makes ``Q`` unique where a Householder ``QR`` leaves the sign of each column free. We can see that if ``(Y^TQ)R`` is zero ``Y^TQ`` also has to be zero.")
```

The function `global_rep` furthermore makes use of the following:

```math
    \mathtt{global\_rep}(Y) = \lambda(Y)^T\Omega(Y,\Delta)\lambda(Y) = EY^T\Delta{}E^T + \begin{bmatrix} \mathbb{O} \\ \bar{\lambda}^T\Delta{}E^T \end{bmatrix} - \begin{bmatrix} \mathbb{O} & E\Delta^T\bar{\lambda} \end{bmatrix},
```
where ``\lambda(Y) = [Y, \bar{\lambda}].``

```@eval
Main.proof(raw"We derive the expression above: 
" * Main.indentation * raw"```math
" * Main.indentation * raw"\begin{aligned}
" * Main.indentation * raw"\lambda(Y)^T\Omega(Y,\Delta)\lambda(Y)  & = \lambda(Y)^T[(\mathbb{I} - \frac{1}{2}YY^T)\Delta{}Y^T - Y\Delta^T(\mathbb{I} - \frac{1}{2}YY^T)]\lambda(Y) \\
" * Main.indentation * raw"                                        & = \lambda(Y)^T[(\mathbb{I} - \frac{1}{2}YY^T)\Delta{}E^T - Y\Delta^T(\lambda(Y) - \frac{1}{2}YE^T)] \\
" * Main.indentation * raw"                                        & = \lambda(Y)^T\Delta{}E^T - \frac{1}{2}EY^T\Delta{}E^T - E\Delta^T\lambda(Y) + \frac{1}{2}E\Delta^TYE^T \\ 
" * Main.indentation * raw"                                        & = \begin{bmatrix} Y^T\Delta{}E^T \\ \bar{\lambda}\Delta{}E^T \end{bmatrix} - \frac{1}{2}EY^T\Delta{}E - \begin{bmatrix} E\Delta^TY & E\Delta^T\bar{\lambda} \end{bmatrix} + \frac{1}{2}E\Delta^TYE^T \\
" * Main.indentation * raw"                                        & = \begin{bmatrix} Y^T\Delta{}E^T \\ \bar{\lambda}\Delta{}E^T \end{bmatrix} + E\Delta^TYE^T - \begin{bmatrix}E\Delta^TY & E\Delta^T\bar{\lambda} \end{bmatrix} \\
" * Main.indentation * raw"                                                & = EY^T\Delta{}E^T + E\Delta^TYE^T - E\Delta^TYE^T + \begin{bmatrix} \mathbb{O} \\ \bar{\lambda}\Delta{}E^T \end{bmatrix} - \begin{bmatrix} \mathbb{O} & E\Delta^T\bar{\lambda} \end{bmatrix} \\
" * Main.indentation * raw"                                        & = EY^T\Delta{}E^T + \begin{bmatrix} \mathbb{O}_{n\times{}N} \\ \bar{\lambda}\Delta{}E^T \end{bmatrix} - \begin{bmatrix} \mathbb{O}_{N\times{}n} & E\Delta^T\bar{\lambda} \end{bmatrix},
" * Main.indentation * raw"\end{aligned}
" * Main.indentation * raw"```
" * Main.indentation * raw"which proofs our assertion.")
```

This expression of `global_rep` means we only need ``Y^T\Delta`` and ``\bar{\lambda}^T\Delta`` and this is what is used internally.

We now discuss the global tangent space for the Grassmann manifold. This is similar to the Stiefel case.

## The Global Tangent Space for the Grassmann Manifold

1. **Group and distinct element.** ``O(N)`` acts on ``Gr(n, N)`` by ``\mathrm{span}(Y)\mapsto\mathrm{span}(QY)``, and the distinct element is ``\mathcal{E} = \mathrm{span}(E)``.
2. **Vertical space.** The stabilizer of ``\mathcal{E}`` is ``S(O(n)\times{}O(N-n))``, so ``\mathfrak{g}^\mathrm{ver} = \{\mathrm{diag}(A, C) : A\in\mathfrak{so}(n), C\in\mathfrak{so}(N-n)\}``.
3. **Horizontal space.** The orthogonal complement in ``\frac{1}{2}\mathrm{tr}(X^TY)``, the matrices ``\begin{pmatrix} \mathbb{O} & -B^T \\ B & \mathbb{O} \end{pmatrix}``; [`GrassmannLieAlgHorMatrix`](@ref) stores ``B``.
4. **Section.** As for the Stiefel manifold, ``\lambda(Y) = [Y\ \ Y_\perp]`` for the orthonormal representative ``Y``, and ``\lambda(Y)^{-1} = \lambda(Y)^T``.
5. **`global_rep`.** ``B = Y_\perp^T\Delta``.

In the case of the Grassmann manifold we construct the global tangent space with respect to the distinct element ``\mathcal{E}=\mathrm{span}(E)\in{}Gr(n,N)``, where ``E`` is again the same matrix.

The tangent tangent space ``T_\mathcal{E}Gr(n,N)`` can be represented through matrices: 

```math
\begin{pmatrix}
    0 & \cdots & 0 \\
    \cdots & \cdots & \cdots \\ 
    0 & \cdots & 0 \\
    b_{11} & \cdots & b_{1n} \\
    \cdots & \cdots & \cdots \\ 
    b_{(N-n)1} & \cdots & b_{(N-n)n}
\end{pmatrix}.
```

This representation is based on the identification ``T_\mathcal{E}Gr(n,N)\to{}T_E\mathcal{S}_E`` that was discussed in the section on the [Grassmann manifold](@ref "The Grassmann Manifold")[^2]. We use the following notation:

[^2]: We derived the following expression for the Riemannian gradient of the Grassmann manifold: ``\mathrm{grad}_\mathcal{Y}^{Gr}L = \nabla_Y{}L - YY^T\nabla_YL``. The tangent space to the element ``\mathcal{E}`` can thus be written as ``\bar{B} - EE^T\bar{B}`` where ``B\in\mathbb{R}^{N\times{}n}`` and the matrices in this tangent space have the desired form. 

```math
\mathfrak{g}^\mathrm{hor} = \mathfrak{g}^{\mathrm{hor},\mathcal{E}} = \left\{\begin{pmatrix} 0 & -B^T \\ B & 0 \end{pmatrix}: \text{$B\in\mathbb{R}^{(N-n)\times{}n}$ is arbitrary}\right\}.
```

This is equivalent to the horizontal component of ``\mathfrak{g}`` for the Stiefel manifold for the case when ``A`` is zero. This is a reflection of the rotational invariance of the Grassmann manifold: the skew-symmetric matrices ``A`` are connected to the group of rotations ``O(n)`` which is factored out in the Grassmann manifold ``Gr(n,N)\simeq{}St(n,N)/O(n)``. In `GeometricOptimizers` we thus treat the Grassmann manifold as being embedded in the Stiefel manifold. In [bendokat2020grassmann](@cite) viewing the Grassmann manifold as a quotient space of the Stiefel manifold is important for "feasibility" in "practical computations". 

## The Global Tangent Space for the Symplectic Stiefel Manifold

1. **Group and distinct element.** ``Sp(2N)`` acts on ``Sp(2n, 2N)`` by ``U\mapsto{}MU``, and ``E`` is the first ``2n`` columns of the identity in the basis of the section below.
2. **Vertical space.** In that basis, ``\mathfrak{g}^\mathrm{ver} = \{\mathrm{diag}(\mathbb{O}, \mathcal{C}) : \mathcal{C}\in\mathfrak{sp}(2N-2n)\}``, the Lie algebra of the stabilizer ``\mathrm{diag}(\mathbb{I}_{2n}, Sp(2N-2n))``.
3. **Horizontal space.** The complement with respect to the bi-invariant pseudo-Riemannian metric ``h``, the matrices ``\begin{pmatrix} \mathcal{A} & -\mathcal{B}^+ \\ \mathcal{B} & \mathbb{O} \end{pmatrix}`` with ``\mathcal{A}\in\mathfrak{sp}(2n)``; [`SymplecticLieAlgHorMatrix`](@ref) stores ``\mathcal{A}`` and ``\mathcal{B}``.
4. **Section.** ``\lambda(U) = [U\ \ U^s]`` with ``U^s`` a symplectic completion; ``\lambda(U)^{-1} = \bar{\mathbb{J}}^T\lambda(U)^T\mathbb{J}_{2N}``, the symplectic inverse.
5. **`global_rep`.** ``\mathcal{A} = U^+\Delta`` and ``\mathcal{B} = (U^s)^+\Delta``.

The [`SymplecticStiefelManifold`](@ref) ``Sp(2n, 2N) = \{U\in\mathbb{R}^{2N\times2n} : U^T\mathbb{J}_{2N}U = \mathbb{J}_{2n}\}`` is a homogeneous space of the symplectic group ``Sp(2N)``, and [bendokat2021real](@cite) give it the same structure as the Stiefel manifold: a projection ``M\mapsto{}ME`` from the group, a vertical space, and, below their (3.4), a horizontal space that is the same subspace of the Lie algebra ``\mathfrak{sp}(2N)`` at every point. It is the complement of the vertical space with respect to the bi-invariant pseudo-Riemannian metric ``h`` of their (2.1). The horizontal space (3.13) of their Riemannian metric ``g``, the one [`metric`](@ref) implements, depends on the point, so only the first gives a global tangent space.

The section is stored as for the Stiefel manifold, ``\lambda(U) = [U\ \ U^s]`` with the point first, so ``E`` is the first ``2n`` columns. ``U^s`` is a symplectic completion: ``U^T\mathbb{J}_{2N}U^s = \mathbb{O}`` and ``(U^s)^T\mathbb{J}_{2N}U^s = \mathbb{J}_{2N-2n}``. In this basis the Poisson tensor is ``\bar{\mathbb{J}} = \mathrm{diag}(\mathbb{J}_{2n}, \mathbb{J}_{2N-2n})``, ``\lambda(U)^T\mathbb{J}_{2N}\lambda(U) = \bar{\mathbb{J}}``, and the horizontal space below (3.4) of [bendokat2021real](@cite) reads

```math
\mathfrak{g}^\mathrm{hor} = \left\{\begin{pmatrix} \mathcal{A} & -\mathcal{B}^+ \\ \mathcal{B} & \mathbb{O} \end{pmatrix}: \mathcal{A}\in\mathfrak{sp}(2n), \mathcal{B}\in\mathbb{R}^{(2N-2n)\times2n}\right\}, \qquad \mathcal{B}^+ = \mathbb{J}_{2n}^T\mathcal{B}^T\mathbb{J}_{2N-2n}.
```

This is the Stiefel case with the transpose replaced by the symplectic adjoint, and it is what [`SymplecticLieAlgHorMatrix`](@ref) stores. An element ``\Omega`` satisfies ``\Omega^T\bar{\mathbb{J}} + \bar{\mathbb{J}}\Omega = \mathbb{O}``, so its Cayley transform and its exponential preserve ``\bar{\mathbb{J}}``, ``\lambda(U)R`` is a section again for every retraction ``R`` of it, and ``\lambda(U)RE`` is a point of the manifold.

The tangent space at ``U`` is ``\{\Delta : U^+\Delta\in\mathfrak{sp}(2n)\}`` with the symplectic inverse ``U^+ = \mathbb{J}_{2n}^TU^T\mathbb{J}_{2N}``. A horizontal element is determined by its first ``2n`` columns, and those of ``\lambda(U)^{-1}\Omega(U,\Delta)\lambda(U)`` are ``\lambda(U)^{-1}\Delta``, with ``\Omega`` the horizontal lift [`GeometricOptimizers.Ω`](@ref) of (3.7) of [bendokat2021real](@cite). So `global_rep` needs only

```math
\mathcal{A} = U^+\Delta, \qquad \mathcal{B} = (U^s)^+\Delta.
```

This is the isomorphism of the second theorem at the top of this page, whatever horizontal space at ``U`` one starts from: the element ``B`` of ``\mathfrak{g}^\mathrm{hor}`` with ``\lambda(U)BE = \Delta`` is unique, so the vertical part of ``\lambda(U)^{-1}Z\lambda(U)`` is removed for the lift ``Z`` of (3.15) of [bendokat2021real](@cite), whose horizontal space is that of [`metric`](@ref), as it is for ``\Omega`` of (3.7), for which that part is zero. The first theorem, the conjugation, does not apply to the lift of (3.15): ``Sp(2N)`` has no bi-invariant Riemannian metric (see below), and at a generic point the conjugate of that lift has a vertical part.

Two things differ from the Stiefel case.

The first is the completion. The symplectic group is not compact, so a completion can be arbitrarily badly conditioned, and the coordinates of the lift, in which [`Adam`](@ref) and the quasi-Newton methods take their steps, are only as good as it. [`global_section`](@ref) therefore takes an orthonormal basis ``Q`` of the symplectic complement of ``U`` and brings the skew-symmetric ``Q^T\mathbb{J}_{2N}Q`` to its normal form with the eigenvectors of a Hermitian matrix, which rescales each column and keeps them orthogonal. Its condition number has not exceeded that of ``U`` on any point tried, and it is orthonormal where ``U`` is orthosymplectic.

!!! note "The symplectic group is not compact, and the sections can be ill-conditioned"
    On ``SO(N)`` every section is orthogonal, so its condition number is one. ``Sp(2N)`` is not compact, and for ``n < N`` neither is the stabilizer ``Sp(2N-2n)`` of a point (at ``n = N`` the stabilizer is trivial and ``\lambda(U) = U`` is unique). For ``n < N``, two sections at one point differ by ``h = \mathrm{diag}(\mathbb{I}, S)`` with ``S\in{}Sp(2N-2n)``. Already ``S = \mathrm{diag}(t\mathbb{I}, t^{-1}\mathbb{I})`` has condition number ``t^2``, so the sections over one point have no bound on their conditioning. This enters in three places:

    - **The coordinates of the lift.** ``h`` sends ``(\mathcal{A}, \mathcal{B})`` to ``(\mathcal{A}, S^{-1}\mathcal{B})``. Everything held in these coordinates changes with the section. Where an operation is not equivariant under this map, the step changes too: the entrywise moments of [`Adam`](@ref) are such an operation. The secant pairs and ``Q`` of [`BFGS`](@ref) and [`DFP`](@ref) change with the coordinates, but their step does not, because ``Q`` starts at the inverse of the metric and the update is the same in every linear coordinate system. [`GeometricOptimizers.step_αmax`](@ref) reads the spectral radius of the lift, which ``h^{-1}Bh`` keeps. The coordinate step length `rxₐ` of [`GeometricOptimizers.OptimizerStatus`](@ref) changes, and no step reads it.
    - **Rounding.** `apply_section`, `global_rep` and the section update multiply by ``\lambda(U)`` or its inverse ``\bar{\mathbb{J}}^T\lambda(U)^T\mathbb{J}_{2N}``, so their rounding error grows with the condition number of the section. This holds also for fixed-step [`GradientMethod`](@ref) and [`MomentumMethod`](@ref), whose iterates do not depend on the section in exact arithmetic.
    - **The transported section.** The optimizers carry the section along their path and never reset it to [`global_section`](@ref), so its conditioning drifts from that of a fresh one.

    The manifold itself is unbounded too: an iterate can leave every bounded set, which a Stiefel or Grassmann iterate cannot. For ``n < N`` no choice of metric removes any of this, since no positive-definite inner product on ``\mathfrak{g}^\mathrm{hor}`` is invariant under the stabilizer (below).

    On the ``10\times4`` eigenvalue problem of the tests, the transported section goes from condition number 1.35 to 3.4–3.6 in the first 5000 steps of every method and then stays there. A fresh section of the final point has 2.83. With a noisy gradient ``2(M + \sigma(G + G^T)/2)U``, ``G`` Gaussian, over ``10^5`` steps of size ``10^{-2}``:

    - [`Adam`](@ref) ends at 4.31 against a fresh 2.78 (``\sigma = 1``), and at 6.15 against 5.28 (``\sigma = 10``).
    - [`GradientMethod`](@ref) diverges. Before its last step at ``\sigma = 1`` (step 7106), ``\|U\| = 1.3\cdot10^{25}``, ``\mathrm{cond}(U) = 2.1\cdot10^{10}``, and the section's condition number is ``3.7\cdot10^{63}``. At a fixed step size it can also diverge without noise from a sufficiently ill-conditioned start, because the Riemannian gradient of [`metric`](@ref) scales as ``O(\|U\|^3)`` along hyperbolic directions.

    A reset of the section to [`global_section`](@ref), with the caches carried over by ``\mathcal{B}\mapsto{}S\mathcal{B}``, would bound the drift, but the optimizers do not do it. Issue [#189](https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/189) discusses this.

The second is the gradient. For the Stiefel manifold the inner product of two lifts, as [`GeometricOptimizers._dot`](@ref) takes it on their stored entries, is the canonical metric, so the lift of the Riemannian gradient pairs with the lift of a direction as the derivative of the loss along it. The metric of [`SymplecticStiefelManifold`](@ref) is only right-invariant, so no inner product on ``\mathfrak{g}^\mathrm{hor}`` reproduces it at every point, and this identity fails. Two lifts therefore take separate roles.

For ``n < N``, no other Riemannian metric can be reproduced that way either. Two sections at one point differ by ``h = \mathrm{diag}(\mathbb{I}, S)`` with ``S\in{}Sp(2N-2n)``, which sends ``(\mathcal{A}, \mathcal{B})`` to ``(\mathcal{A}, S^{-1}\mathcal{B})``. An inner product that gave the same value through every section would be invariant under this map. With ``S = \mathrm{diag}(t\mathbb{I}, t^{-1}\mathbb{I})`` and a ``\mathcal{B}`` that is zero below its first ``N - n`` rows, ``S^{-1}\mathcal{B} = \mathcal{B}/t``, so its quadratic form ``q`` satisfies ``q(\mathcal{B}) = q(\mathcal{B})/t^2`` for every ``t``, and ``q(\mathcal{B}) = 0``. The obstruction is the unbounded action of the stabilizer of the point on ``\mathfrak{g}^\mathrm{hor}``, not the metric chosen on ``Sp(2N)`` (at ``n = N`` the stabilizer is trivial, ``\lambda(U) = U`` is unique, and ``\frac{1}{2}\mathrm{tr}(\mathcal{A}^T\mathcal{A})`` defines a left-invariant Riemannian metric on ``Sp(2N)``). The same argument shows that ``Sp(2N)`` has no bi-invariant Riemannian metric, which would need an inner product on ``\mathfrak{sp}(2N)`` invariant under ``X\mapsto{}MXM^{-1}`` for every ``M\in{}Sp(2N)``. Take ``M = \exp(tD)`` with ``D = \mathrm{diag}(\mathbb{I}_N, -\mathbb{I}_N)\in\mathfrak{sp}(2N)``, so ``M = \mathrm{diag}(e^t\mathbb{I}_N, e^{-t}\mathbb{I}_N)``, and ``X = \begin{pmatrix}\mathbb{O} & K\\ \mathbb{O} & \mathbb{O}\end{pmatrix}`` with ``K = K^T\neq\mathbb{O}``, which is in ``\mathfrak{sp}(2N)``. Then ``MXM^{-1} = e^{2t}X``, so an invariant quadratic form ``q`` satisfies ``q(X) = e^{4t}q(X)`` for every ``t``, and ``q(X) = 0``. ``\mathfrak{sp}(2N)`` is simple, so the forms on it that are invariant under the whole group are the multiples of the trace form, and these are indefinite: the trace form gives the pseudo-Riemannian metric (3.8) of [bendokat2021real](@cite), whose horizontal space is the ``\mathfrak{g}^\mathrm{hor}`` above. `scripts/symplectic_metric_invariance.jl` checks these statements without the package.

The line search, [`BFGS`](@ref) and [`DFP`](@ref) pair a gradient with a direction, and they use the lift [`GeometricOptimizers.gradient_rep!`](@ref) gives: the derivative of the loss with respect to the stored entries of a lift at the section. With it the slope of a line search is the derivative of its merit, and the secant pairs of the quasi-Newton methods are in the coordinates their ``Q`` lives in. That lift is ``MB``, where ``B`` is [`global_rep`](@ref) of the Riemannian gradient and ``M`` the Gram matrix of [`metric`](@ref) in the stored entries at the section ([`GeometricOptimizers._metric_apply!`](@ref)). The quasi-Newton methods therefore start ``Q`` at ``M^{-1}`` ([`GeometricOptimizers._metric_inverse!`](@ref)) and put it back there on a restart, so that their first direction, the direction after a restart, and the substitute for a direction that does not descend are ``-B``: the same lift and the same tangent vector as for [`GradientMethod`](@ref), for every section. On the Stiefel and Grassmann manifolds ``M`` is the identity.

[`GradientMethod`](@ref) and [`MomentumMethod`](@ref) build their direction from the gradient itself, and it is [`global_rep`](@ref) of the Riemannian gradient of [`metric`](@ref). [`Adam`](@ref) builds it from [`GeometricOptimizers.gradient_rep!`](@ref), the derivative with respect to the stored blocks, because an entrywise rescaling of [`global_rep`](@ref) need not descend here. For ``B`` from [`global_rep`](@ref), the tangent vector ``\lambda(U)BE`` does not depend on the section, and neither does the retraction ``\lambda(U)\exp(tB)E`` of a horizontal lift: a change ``\lambda\mapsto\lambda h`` with ``h = \mathrm{diag}(\mathbb{I}, S)`` sends ``B`` to ``h^{-1}Bh``, and ``\lambda h\exp(th^{-1}Bh)E = \lambda\exp(tB)E``. The path of [`GradientMethod`](@ref) and [`MomentumMethod`](@ref), at a fixed step size and under a line search, is therefore a property of the point and the metric alone, because [`GeometricOptimizers.step_αmax`](@ref) reads the spectral radius of ``B`` (but [`Adam`](@ref) takes entrywise second moments on ``\mathcal{B}``). That retraction is ``\exp(t\Omega(U,\Delta))U``, the geodesic (3.9) of the pseudo-Riemannian metric (3.8) (Proposition 3.7 of [bendokat2021real](@cite); Proposition 3.8 evaluates it without a section, as (3.11)), and not the geodesic (3.18) of [`metric`](@ref): the two curves agree to first order in ``t`` and differ at second order. So it is a retraction for [`metric`](@ref), not its exponential map. Both Nomizu's canonical connection of the second kind ``\nabla^{(0)}`` (which needs no metric, only a horizontal space stabilized by the isotropy subgroup, Lemma 3.4 of [bendokat2021real](@cite), and carries torsion ``T(X, Y) = -[X, Y]_{\mathfrak{g}^\mathrm{hor}}`` on horizontal vectors) and the canonical connection of the first kind ``\nabla^{(1/2)}`` (the torsion-free Levi-Civita connection of the pseudo-Riemannian metric (3.8)) have ``\exp(t\Omega(U,\Delta))U`` as their geodesic [nomizu1954invariant, schlarb2024covariant](@cite), while it is ``\nabla^{(0)}`` whose parallel transport along ``\exp(t\Omega(U,\Delta))U`` is ``\Delta_2\mapsto\exp(t\Omega(U,\Delta))\Delta_2 = \lambda(U)\exp(tB)B_2E`` — exactly what the optimizers do when they keep a cache ``B_2\in\mathfrak{g}^\mathrm{hor}`` fixed while the section moves to ``\lambda(U)\exp(tB)``, as in [Parallel Transport](@ref "Parallel Transport") for the Stiefel manifold. So retraction and ``\nabla^{(0)}``-transport form one consistent pair, and the metric enters only through the gradient. The geodesic (3.18) of [`metric`](@ref) forms another pair, with the parallel transport of the Levi-Civita connection of [`metric`](@ref), and it costs more. With ``C = \lambda(U)^{-1}Z\lambda(U)``, where ``Z`` is the lift of (3.15), and ``P = \lambda(U)^T\lambda(U)``, (3.18) reads ``\lambda(U)\exp(t(C - P^{-1}C^TP))\exp(tP^{-1}C^TP)E``. Although (3.19) of [bendokat2021real](@cite), their Proposition 3.13, evaluates that same geodesic directly from ``(U, \Delta)`` without a section, through one ``8n\times8n`` and one ``4n\times4n`` matrix exponential, inside the global-tangent-space framework ``C`` is not in ``\mathfrak{g}^\mathrm{hor}`` and ``P`` depends on the section, so the retraction is no longer a map on ``\mathfrak{g}^\mathrm{hor}`` alone and transporting a cache cannot keep ``B_2`` fixed: keeping ``B_2`` fixed while the section follows the horizontal lift of (3.18) changes its norm in [`metric`](@ref) and does not carry the initial velocity to the velocity of (3.18), so the cache has to be recomputed in every step. [#188](https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/188) tracks this pair as an option. The steepest descent of ``\frac{1}{2}\mathrm{tr}(X^TY)`` on the dense lifts at the section is not offered: by the statement above, for ``n < N`` that form defines no metric on the manifold, so its step would be steepest descent at one section of the fibre over the point, not at the point, and it would change with a change of the section that leaves the point where it is. In the coordinates of [`global_section`](@ref) the metric pairs ``U^s\mathcal{B}`` with ``U\mathcal{A}`` as ``\mathrm{tr}(P\mathcal{B}^T(U^s)^TU\mathcal{A})``, ``P = (U^TU)^{-1}``, so it is block-diagonal in ``(\mathcal{A}, \mathcal{B})`` only where ``U^TU^s = \mathbb{O}``: [`global_section`](@ref) takes ``U^s`` in the symplectic complement, ``U^T\mathbb{J}_{2N}U^s = \mathbb{O}``, which leaves ``U^TU^s`` free. At an orthosymplectic point ``U^TU^s = \mathbb{O}``, and there it is exactly ``\frac{1}{2}\mathrm{tr}(\mathcal{A}^T\mathcal{A}) + \mathrm{tr}(\mathcal{B}^T\mathcal{B})``, the only place where the two descents agree. `scripts/symplectic_gradient_options.jl` and `scripts/symplectic_metric_coupling.jl` measure these statements.

## The Global Tangent Space for the Biorthogonal Manifold

1. **Group and distinct element.** ``GL(N)`` acts on the [`BiorthogonalManifold`](@ref) ``\mathcal{B}(n, N) = \{(\Phi, \Psi)\in\mathbb{R}^{N\times{}n}\times\mathbb{R}^{N\times{}n} : \Psi^T\Phi = \mathbb{I}_n\}`` by ``g\cdot(\Phi, \Psi) = (g\Phi, g^{-T}\Psi)``, and the distinct element is ``(E, E)``.
2. **Vertical space.** An ``X\in\mathfrak{gl}(N)`` acts by ``X\cdot(\Phi, \Psi) = (X\Phi, -X^T\Psi)``, at ``(E, E)`` through its first ``n`` columns and its first ``n`` rows. Both vanish exactly on ``\mathfrak{g}^\mathrm{ver} = \{\mathrm{diag}(\mathbb{O}, D) : D\in\mathfrak{gl}(N-n)\}``, the Lie algebra of the stabilizer ``\mathrm{diag}(\mathbb{I}_n, GL(N-n))``.
3. **Horizontal space.** The matrices that vanish in the lower right block, ``\begin{pmatrix} A & C \\ B & \mathbb{O} \end{pmatrix}`` with ``A``, ``B`` and ``C`` arbitrary; [`BiorthogonalLieAlgHorMatrix`](@ref) stores ``(A, B, C)``.
4. **Section.** ``\lambda(Y) = [\Phi\ \ K]`` with ``K`` an orthonormal basis of the kernel of ``\Psi^T``, and ``\lambda(Y)^{-T} = [\Psi\ \ \tilde{K}]`` with ``\tilde{K} = (\mathbb{I}_N - \Psi\Phi^T)K``.
5. **`global_rep`.** ``A = \Psi^T\Delta_\Phi``, ``B = \tilde{K}^T\Delta_\Phi`` and ``C = -\Delta_\Psi^TK``.

The manifold, its metric and its gradient are on the page [The Biorthogonal Manifold](@ref); the steps are worked through here.

**The horizontal space.** No metric is needed to choose it: ``\mathfrak{gl}(N) = \mathfrak{g}^\mathrm{hor}\oplus\mathfrak{g}^\mathrm{ver}`` is a direct sum, and ``X\mapsto(XE, -X^TE)`` is a linear isomorphism from ``\mathfrak{g}^\mathrm{hor}`` onto ``T_{(E, E)}\mathcal{B}(n, N)``: ``XE`` gives ``A`` and ``B``, and ``-X^TE`` gives ``-A^T`` and ``-C^T``. The dimension is ``n^2 + 2(N-n)n = 2Nn - n^2 = \dim\mathcal{B}(n, N)``. For ``h = \mathrm{diag}(\mathbb{I}_n, S)`` in the stabilizer,

```math
h\begin{pmatrix} A & C \\ B & \mathbb{O} \end{pmatrix}h^{-1} = \begin{pmatrix} A & CS^{-1} \\ SB & \mathbb{O} \end{pmatrix},
```

so the space is invariant under the stabilizer, as in the other three cases. This lift is the [`StiefelLieAlgHorMatrix`](@ref) without the two constraints of ``\mathfrak{so}(N)``: ``A`` need not be skew-symmetric, and ``C`` need not be ``-B^T``. Under ``X\mapsto\mathrm{diag}(X, -X^T)``, ``\mathfrak{gl}(N)\subset\mathfrak{sp}(2N)``, and in the column order ``[\Phi\ \ \Psi\ \ K\ \ \tilde{K}]`` the lift is the [`SymplecticLieAlgHorMatrix`](@ref) with ``A_1 = A``, ``B_1 = C_1 = \mathbb{O}`` and ``\mathcal{B} = \mathrm{diag}(B, -C^T)``.

**The section.** The group does not act by orthogonal matrices, so ``\lambda(Y)^{-1}`` is not ``\lambda(Y)^T``, and the second half of a pair moves by the inverse transpose of what moves the first. [`global_section`](@ref) therefore returns ``[K\ \ \tilde{K}]``, the completions of the frame and of the dual frame, and a [`GlobalSection`](@ref) stores both. ``[\Phi\ \ K]`` is invertible because ``\Phi a + Kb = 0`` gives ``a = \Psi^T(\Phi a + Kb) = 0`` and then ``b = 0``, and ``\tilde{K}^T\Phi = \mathbb{O}`` and ``\tilde{K}^TK = \mathbb{I}_{N-n}`` are ``\lambda(Y)^{-1}\lambda(Y) = \mathbb{I}_N``. At a Stiefel point ``\Phi = \Psi`` the dual completion is ``\tilde{K} = K`` and the section is the Stiefel one.

**`global_rep`.** A lift ``X`` represents the tangent vector ``\lambda(Y)X\cdot(E, E) = (\Phi A + KB,\ -(\Psi A^T + \tilde{K}C^T))``, and `global_rep` inverts this map, which gives the blocks of step 5. ``A`` is also ``-\Delta_\Psi^T\Phi`` on the tangent space ``\{(\Delta_\Phi, \Delta_\Psi) : \Psi^T\Delta_\Phi + \Delta_\Psi^T\Phi = \mathbb{O}\}``, and the code takes the mean of the two. The element ``\lambda(Y)X\lambda(Y)^{-1}`` of ``\mathfrak{gl}(N)`` at ``Y`` does not depend on the section; it is the horizontal lift [`GeometricOptimizers.Ω`](@ref)

```math
\Omega(Y, \Delta) = \Delta_\Phi\Psi^T - \Phi\Delta_\Psi^T(\mathbb{I}_N - \Phi\Psi^T),
```

which at a Stiefel point and a tangent vector ``(\Delta, \Delta)`` is the canonical lift of the Stiefel manifold. [`GeometricOptimizers.gradient_rep!`](@ref), the derivative of the loss with respect to the stored blocks, has the frame and the dual frame exchanged: ``A = \Phi^T\Delta_\Phi - \Delta_\Psi^T\Psi``, ``B = K^T\Delta_\Phi`` and ``C = -\Delta_\Psi^T\tilde{K}``.

## Derivative and Step Bound of a Lift

On the symplectic Stiefel and the biorthogonal manifold, a solve of an [`OptimizationProblem`](@ref) works with two lifts that represent the gradient. This section derives the second one, the inverse of the matrix that relates the two, the slope of a line search and the step bound. ``G`` is the Euclidean gradient of the loss, ``\langle\cdot,\cdot\rangle`` on matrices is the trace form ``\mathrm{tr}(X^TY)``, and on lifts it is the dot product of the stored entries.

**Gradient and derivative.** The lift ``g`` is [`global_rep`](@ref) of the Riemannian gradient. It represents a tangent vector, so that vector does not depend on the section. The lift ``d`` holds the derivative of the loss with respect to the stored entries:

```math
\langle{}d, B\rangle = \langle{}G, \lambda(Y)BE\rangle \quad \forall{}B\in\mathfrak{g}^\mathrm{hor}.
```

With the Gram matrix ``M`` of the metric in the stored entries, ``d = Mg``. Here ``M`` is not the identity, so ``\langle{}g, B\rangle`` is not the derivative of the loss along ``B``. The derivative is ``\langle{}d, B\rangle``, which equals the inner product of the tangent vectors of ``g`` and ``B`` in the metric.

**The derivative on the symplectic Stiefel manifold.** The tangent vector of a lift is ``\lambda(U)BE = U\mathcal{A} + U^s\mathcal{B}`` with ``\mathcal{A} = \begin{pmatrix} A_1 & B_1 \\ C_1 & -A_1^T \end{pmatrix}`` and symmetric ``B_1`` and ``C_1``. For ``X = U^TG`` in blocks of the same size,

```math
\langle{}G, \lambda(U)BE\rangle = \langle{}X, \mathcal{A}\rangle + \langle{}(U^s)^TG, \mathcal{B}\rangle
= \langle{}X_{11} - X_{22}^T, A_1\rangle + \langle{}X_{12}, B_1\rangle + \langle{}X_{21}, C_1\rangle + \langle{}(U^s)^TG, \mathcal{B}\rangle.
```

So the blocks of ``d`` are ``X_{11} - X_{22}^T`` for ``A_1`` and ``(U^s)^TG`` for ``\mathcal{B}``. The symmetric ``B_1`` stores an off-diagonal entry once and holds it twice, so its derivative has the entries ``(X_{12})_{ii}`` and ``(X_{12})_{ij} + (X_{12})_{ji}`` for ``i > j``, and that of ``C_1`` the same of ``X_{21}``.

**The derivative on the biorthogonal manifold.** With ``G = [G_\Phi\ \ G_\Psi]`` and the tangent vector ``(\Phi{}A + KB,\ -(\Psi{}A^T + \tilde{K}C^T))``,

```math
\langle{}G, \lambda(Y)BE\rangle = \langle\Phi^TG_\Phi - G_\Psi^T\Psi, A\rangle + \langle{}K^TG_\Phi, B\rangle - \langle{}G_\Psi^T\tilde{K}, C\rangle,
```

and the three factors are the blocks of ``d``. Neither form solves a system with the metric. The derivative therefore keeps its accuracy at a point where ``U^TU`` is ill-conditioned, and the Riemannian gradient does not.

**The inverse of the metric.** [`BFGS`](@ref), [`DFP`](@ref) and [`LBFGS`](@ref) need ``M^{-1}c`` for a derivative ``c`` that is not the derivative of the loss. ``M`` is defined by ``d = Mg`` for every Euclidean gradient ``G``. So ``M^{-1}c`` is the lift of the Riemannian gradient of any ``G_c`` whose derivative form is ``c``, and the two formulas above give such a ``G_c``.

On the symplectic Stiefel manifold, ``c`` has the blocks ``c_{A_1}``, ``c_{B_1}``, ``c_{C_1}`` and ``c_\mathcal{B}``. Take

```math
G_c = \mathbb{J}\left(U\mathbb{J}^TX + U^s\mathbb{J}^Tc_\mathcal{B}\right), \qquad X = \begin{pmatrix} c_{A_1} & X_{12} \\ X_{21} & \mathbb{O} \end{pmatrix},
```

where ``X_{12}`` and ``X_{21}`` are the symmetric matrices of ``c_{B_1}`` and ``c_{C_1}`` with the entries off the diagonal halved, because the derivative adds the two entries ``ij`` and ``ji``. With ``U^T\mathbb{J}U = \mathbb{J}``, ``U^T\mathbb{J}U^s = \mathbb{O}`` and ``(U^s)^T\mathbb{J}U^s = \mathbb{J}``, this ``G_c`` has ``U^TG_c = X`` and ``(U^s)^TG_c = c_\mathcal{B}``, which are the blocks of ``c``.

On the biorthogonal manifold, take

```math
G_\Phi = \Psi{}c_A + \tilde{K}c_B, \qquad G_\Psi = -Kc_C^T.
```

With ``\Psi^T\Phi = \mathbb{I}``, ``\tilde{K}^TK = \mathbb{I}``, ``\Psi^TK = \mathbb{O}`` and ``\tilde{K}^T\Phi = \mathbb{O}``, the three factors are ``\Phi^TG_\Phi - G_\Psi^T\Psi = c_A``, ``K^TG_\Phi = c_B`` and ``-G_\Psi^T\tilde{K} = c_C``. No linear system with ``M`` is solved on either manifold; the Riemannian gradient on the symplectic Stiefel manifold multiplies by ``U^TU`` without a solve, and that on the biorthogonal manifold solves an ``n\times{}n`` Sylvester equation in ``\Psi^T\Psi`` and ``\Phi^T\Phi``.

**The slope of a step.** Along a lift ``\xi``, the trial point of the step ``\alpha`` is ``y(\alpha) = \lambda(Y)R(\alpha\xi)E`` with the section ``\lambda(Y)R(\alpha\xi)``. Its velocity is the tangent vector of ``R(\alpha\xi)^{-1}\frac{\mathrm{d}}{\mathrm{d}\alpha}R(\alpha\xi)`` at that section, of which only the horizontal part ``W(\alpha)`` acts on ``E``. For ``R = \exp``, ``W(\alpha) = \xi``. For the Cayley transform ``R(X) = (\mathbb{I} - \frac{1}{2}X)^{-1}(\mathbb{I} + \frac{1}{2}X)``,

```math
W(\alpha) = \Big[\tfrac{1}{2}\xi\big((\mathbb{I} - \tfrac{\alpha}{2}\xi)^{-1} + (\mathbb{I} + \tfrac{\alpha}{2}\xi)^{-1}\big)\Big]^\mathrm{hor} = \big[\xi(\mathbb{I} - \tfrac{\alpha^2}{4}\xi^2)^{-1}\big]^\mathrm{hor}.
```

The slope of the line search is ``\langle{}d, W(\alpha)\rangle`` with the derivative ``d`` at ``y(\alpha)``.

**The step bound.** The Cayley transform of ``\alpha\xi`` and its inverse have poles where ``\mathbb{I}\mp\frac{\alpha}{2}\xi`` is singular: at ``\alpha = 2/|\mu|`` for a real eigenvalue ``\mu\neq0`` of ``\xi``. An element of ``\mathfrak{so}(N)`` has imaginary eigenvalues and so no such pole, but the lifts here can have real ones. With the spectral radius ``\rho(\xi)``, the step is bounded by

```math
\alpha \leq \frac{1}{\rho(\xi)}.
```

Every eigenvalue of ``\frac{\alpha}{2}\xi`` then has a modulus of at most ``\frac{1}{2}``, so the eigenvalues of ``\mathbb{I}\mp\frac{\alpha}{2}\xi`` stay at least ``\frac{1}{2}`` away from zero, and the bound is at most half the distance to the first pole. The exponential has no pole, and under the same bound no eigenvalue of ``\exp(\alpha\xi)`` exceeds ``e`` in modulus. A change of the section maps ``\xi`` to ``h^{-1}\xi{}h``, which has the same eigenvalues, so the bound does not depend on the section. With the factors ``\xi = \hat{B}\bar{B}^T`` of [`GeometricOptimizers.lift_factors`](@ref), the nonzero eigenvalues of ``\xi`` are those of the small matrix ``\bar{B}^T\hat{B}``, and no ``N\times{}N`` matrix is decomposed. A nilpotent ``\xi`` has ``\rho(\xi) = 0`` and no bound in exact arithmetic. Where it is not triangular, its computed eigenvalues can be rounding errors, and the computed bound is then large and finite.

On the Stiefel and the Grassmann manifold the bound is ``c/\|\xi\|``, with ``c = 2\pi`` for [`Cayley`](@ref) and ``c = \pi/2`` for [`Geodesic`](@ref). It does not carry over, because the norm of ``\xi`` in the metric says nothing about the poles: at ``U = \mathbb{I}_2\in{}Sp(2, 2)`` the lift ``\xi = \mathrm{diag}(1, -1)`` has its first pole at ``\alpha = 2``, and ``2\pi/\|\xi\| = 2\pi`` in the metric.

## The Symplectic Step without a Section

[`GeometricOptimizers.Ambient`](@ref) on the [`SymplecticStiefelManifold`](@ref) takes the same steps from the ``2N\times2n`` matrices ``U`` and ``\Delta`` alone. This section derives the generator of a step, its two curves, the transports, and the gradient and the slope in this form. ``M^+ = \mathbb{J}^TM^T\mathbb{J}`` is the symplectic adjoint of a matrix, so ``(M_1M_2)^+ = M_2^+M_1^+`` and ``(M^+)^+ = M``. A point satisfies ``U^+U = \mathbb{I}_{2n}``.

**The generator.** Let ``\Delta`` be a tangent vector at ``U``, and write

```math
A = U^+\Delta = -A^+, \qquad H = \Delta - UA, \qquad U^+H = \mathbb{O}, \qquad H^+U = (U^+H)^+ = \mathbb{O}.
```

The generator has a rank of at most ``4n``. It is the product of a ``2N\times4n`` and a ``4n\times2N`` factor:

```math
W = \begin{bmatrix} U & H \end{bmatrix}\begin{bmatrix} AU^+ - H^+ \\ U^+ \end{bmatrix} = UAU^+ - UH^+ + HU^+.
```

``W^+ = -W``, so ``W\in\mathfrak{sp}(2N)``, and ``WU = UA + H = \Delta``. This is the lift of the previous sections in other coordinates: with a section ``\lambda(U) = [U\ \ U^s]``, ``\mathcal{B} = (U^s)^+\Delta`` and ``H = U^s\mathcal{B}``,

```math
\lambda(U)\begin{pmatrix} A & -\mathcal{B}^+ \\ \mathcal{B} & \mathbb{O} \end{pmatrix}\lambda(U)^{-1} = UAU^+ - U\mathcal{B}^+(U^s)^+ + U^s\mathcal{B}U^+ = W.
```

It is the matrix ``\Omega(U, \Delta)`` of (3.7) of [bendokat2021real](@cite). Every function of the lift becomes the same function of ``W``, and no section enters. For a matrix ``\Delta`` that is not tangent, the code takes the Hamiltonian part ``A = \frac{1}{2}(S - S^+)`` of ``S = U^+\Delta`` and ``H = \Delta - US``. ``W`` is then in ``\mathfrak{sp}(2N)`` too.

**The two curves.** Let ``F_1`` and ``F_2`` be the two factors of ``W = F_1F_2``, and ``X = F_2F_1`` the ``4n\times4n`` matrix of the other order, which is

```math
X = \begin{bmatrix} A & -H^+H \\ \mathbb{I}_{2n} & \mathbb{O} \end{bmatrix}.
```

The Sherman–Morrison–Woodbury identity and the series ``\mathfrak{A}(X) = \sum_{k\geq1}X^{k-1}/k!`` give the two group elements

```math
\mathrm{Cay}(\alpha{}W) = \mathbb{I} + \alpha{}F_1\left(\mathbb{I}_{4n} - \tfrac{\alpha}{2}X\right)^{-1}F_2, \qquad
\exp(\alpha{}W) = \mathbb{I} + \alpha{}F_1\,\mathfrak{A}(\alpha{}X)\,F_2.
```

Both are symplectic, because ``W\in\mathfrak{sp}(2N)``, and so both curves below stay on the manifold:

- ``\mathrm{Cay}(\alpha{}W)U`` for [`Cayley`](@ref). Proposition 5.2 of [bendokat2021real](@cite) gives this curve with one ``2n\times2n`` inverse.
- ``\exp(\alpha{}W)U`` for [`Geodesic`](@ref). It is (3.11) of [bendokat2021real](@cite), from Proposition 3.8, and the curve of `Lift(; retraction = Geodesic())`. It is a geodesic of their pseudo-Riemannian metric (3.8), and not of the metric (3.16) that [`metric`](@ref) implements. For (3.16) it is a retraction. The quasi-geodesic of [gao2021riemannian](@cite) is another curve, which this package does not have.

The cost of either is ``O(Nn^2 + n^3)``, and the largest matrix has the size ``2N\times4n``.

**The three transports.** A vector ``\Xi`` is tangent at ``U`` where ``U^+\Xi`` is Hamiltonian. Let ``U_+ = gU`` be the new point with the group element ``g`` of the step.

- [`RotationTransport`](@ref) is ``g\Xi``. Since ``g^+g = \mathbb{I}``, ``U_+^+(g\Xi) = U^+\Xi``, and the result is tangent at ``U_+``. In the coordinates of a lift this is the identity, because the section moves by ``g`` too.
- [`ProjectionTransport`](@ref) is ``\Xi - \frac{1}{2}U_+(S + S^+)`` with ``S = U_+^+\Xi``. Then ``U_+^+`` times the result is ``\frac{1}{2}(S - S^+)``, which is Hamiltonian. A vector that is tangent at ``U_+`` has ``S + S^+ = \mathbb{O}`` and does not change.
- [`DifferentiatedCayleyTransport`](@ref) is the differential of ``\Delta\mapsto\mathrm{Cay}(W(\Delta))U`` at the step ``\alpha\Delta`` along ``\Xi``, ``(\mathbb{I} - \frac{\alpha}{2}W(\Delta))^{-1}W(\Xi)(\mathbb{I} - \frac{\alpha}{2}W(\Delta))^{-1}U``. It goes with the Cayley transform only.

In general none of them preserves the inner product. The metric is a function of ``U^TU``, ``\Delta_1^T\Delta_2`` and ``U^T\mathbb{J}\Delta``, and ``g`` is symplectic and in general not orthogonal, so the first two change under it. [The Canonical-Like Metric](@ref) has the same property: ``g`` keeps its first term, and not its second.

**The gradient.** The Riemannian gradient of the default metric, (3.17) of [bendokat2021real](@cite), is

```math
\mathrm{grad}_UL = G(U^TU) + \mathbb{J}_{2N}UG^T\mathbb{J}_{2N}U = G(U^TU) + X_U(G^TX_U), \qquad X_U = \mathbb{J}_{2N}^TU.
```

The second form needs the ``2n\times2n`` matrices ``U^TU`` and ``G^TX_U`` and no ``2N\times2N`` matrix. It solves no system, in contrast to the metric, which holds ``(U^TU)^{-1}``.

**The slope.** The derivative of the loss along a curve ``U(\alpha)`` is ``\langle{}G, \dot{U}(\alpha)\rangle`` with the Euclidean gradient ``G`` at ``U(\alpha)``, and no solve with the metric. ``W`` commutes with its functions, so the velocities of the two curves are

```math
\frac{\mathrm{d}}{\mathrm{d}\alpha}\mathrm{Cay}(\alpha{}W)U = \left(\mathbb{I} - \tfrac{\alpha}{2}W\right)^{-1}W\left(\mathbb{I} - \tfrac{\alpha}{2}W\right)^{-1}U, \qquad
\frac{\mathrm{d}}{\mathrm{d}\alpha}\exp(\alpha{}W)U = \exp(\alpha{}W)WU.
```

At a point of the manifold ``WU = \Delta``. An iterate has a drift, and ``W`` of the code is then a generator whose product ``WU`` differs from ``\Delta``. The code takes the product ``WU`` and not ``\Delta``, so the slope is the derivative of the curve that the step follows, also for ``\alpha = 0``.

**The step bound.** ``W`` is similar to the lift, so ``\rho(W) = \rho(\xi)``, and the bound of the previous section holds unchanged. The nonzero eigenvalues of ``W`` are those of ``X``.

## The Canonical-Like Metric

The [`SymplecticStiefelManifold`](@ref) has a second metric, [`CanonicalLikeMetric`](@ref), from [gao2021riemannian](@cite). It is an option of [`GeometricOptimizers.Ambient`](@ref), of [`metric`](@ref) and of [`rgrad`](@ref). The default there is the metric (3.16) of [bendokat2021real](@cite). This section gives the formula, derives its gradient, and compares the size of the two gradients. The metric enters the gradient, the inner product and the norm. The generator, the curves, the transports, the slope and the step bound of the previous section do not read it.

**The formula.** Split a tangent vector as above, ``\Delta_i = UA_i + H_i`` with ``A_i = U^+\Delta_i`` and ``U^+H_i = \mathbb{O}``. For a parameter ``\rho > 0``,

```math
g_U(\Delta_1, \Delta_2) = \frac{1}{\rho}\mathrm{tr}(A_1^TA_2) + \mathrm{tr}(H_1^TH_2).
```

This is (4.1) and (4.2) of [gao2021riemannian](@cite). Their metric has a free matrix ``X_\perp``, which spans the kernel of ``U^T``, and the formula here is the one for orthonormal columns of ``X_\perp``. ``g_U`` is positive definite, because ``A = \mathbb{O}`` and ``H = \mathbb{O}`` give ``\Delta = \mathbb{O}``.

**The convention for ``\rho``.** ``\rho`` is the parameter of the paper, and the metric holds ``1/\rho``. A larger ``\rho`` makes the first term smaller and the part ``UA`` of the gradient larger.

**Where the two metrics agree.** Let ``U^TU = \mathbb{I}``. Then ``\mathbb{J}_{2N}U = U\mathbb{J}_{2n}``, because both sides have the squared norm ``2n`` and their inner product is ``\mathrm{tr}(U^T\mathbb{J}_{2N}^TU\mathbb{J}_{2n}) = 2n``. So ``U^+ = U^T``, and with ``X_U = \mathbb{J}_{2N}^TU = U\mathbb{J}_{2n}^T`` the metric (3.16) is

```math
\mathrm{tr}(\Delta_1^T\Delta_2) - \tfrac{1}{2}\mathrm{tr}(\Delta_1^TX_UX_U^T\Delta_2) = \mathrm{tr}(\Delta_1^T\Delta_2) - \tfrac{1}{2}\mathrm{tr}(\Delta_1^TUU^T\Delta_2) = \tfrac{1}{2}\mathrm{tr}(A_1^TA_2) + \mathrm{tr}(H_1^TH_2).
```

This is the canonical-like metric for ``\rho = 2``, which is the default of `CanonicalLikeMetric`. At a point with ``U^TU \neq \mathbb{I}`` the two differ in general.

**The gradient.** The gradient is the tangent vector ``\Gamma`` with ``g_U(\Gamma, \Delta) = \mathrm{tr}(G^T\Delta)`` for every tangent ``\Delta = UA + H``, where ``G`` is the Euclidean gradient. The right-hand side is ``\mathrm{tr}(S^TA) + \mathrm{tr}(G^TH)`` with ``S = U^TG``, and each term gives one part of ``\Gamma``:

- ``\mathrm{tr}((S^+)^TA) = \mathrm{tr}(S^TA^+)``, and ``A^+ = -A``. So only the Hamiltonian part ``\frac{1}{2}(S - S^+)`` of ``S`` contributes to the first term. It is a Hamiltonian matrix itself, and ``U^+\Gamma = \rho\,\frac{1}{2}(S - S^+)``.
- ``U^+H = \mathbb{O}`` is the same condition as ``Y^TH = \mathbb{O}`` with ``Y = \mathbb{J}_{2N}U``. So only the orthogonal projection of ``G`` onto the kernel of ``Y^T`` contributes to the second term. The Gram matrix of ``Y`` is ``Y^TY = U^TU``, and the projection is ``G - Y(U^TU)^{-1}Y^TG``.

Together,

```math
\mathrm{grad}_UL = \rho\,U\,\frac{S - S^+}{2} + G - Y(U^TU)^{-1}Y^TG, \qquad S = U^TG, \quad Y = \mathbb{J}_{2N}U,
```

which is (4.10a) of [gao2021riemannian](@cite). The code solves with the Cholesky factor of ``U^TU`` and takes ``\mathbb{J}_{2N}^TU`` for ``Y``, whose sign cancels.

**Rounding.** The two metrics place the inverse of ``U^TU`` at different positions. For (3.16) it is in the metric, and the gradient solves no system. For the canonical-like metric it is in the gradient, and the metric solves no system: the squared norm is a sum of two squares and never negative. Where the factorisation fails, every entry of the gradient is `NaN`. For both metrics this happens near the condition number ``1/\sqrt{\varepsilon}`` of ``U``, and a solve ends there with `NONFINITE`.

**The growth of the gradients.** ``U^+`` has the spectral norm of ``U``, and an orthogonal projection does not increase a norm. So the formulas of the two gradients give these bounds:

| | (3.16) | canonical-like |
|:--|:--|:--|
| ``\|\mathrm{grad}_UL\|_F`` | ``2\|U\|_2^2\|G\|_F`` | ``(1 + \rho\|U\|_2^2)\|G\|_F`` |
| ``\|U^+\mathrm{grad}_UL\|_F`` | ``2\|U\|_2^3\|G\|_F`` | ``\rho\|U\|_2\|G\|_F`` |
| ``\|H\|_F`` of the gradient | ``2(1 + \|U\|_2^2)\|U\|_2^2\|G\|_F`` | ``\|G\|_F`` |

Along the points ``U\,\mathrm{diag}(s\mathbb{I}_n, s^{-1}\mathbb{I}_n)`` with ``U^TU = \mathbb{I}`` and a generic fixed ``G``, the first two rows grow with exactly these powers of ``s``: both gradients like ``s^2``, and ``U^+\mathrm{grad}_UL`` like ``s^3`` for (3.16) and like ``s`` for the canonical-like metric. For a quadratic loss, ``G`` is linear in ``U``, and each power is one higher. A fixed step that is small enough at one point can therefore be too large at another for both metrics. The powers do not tell how many iterations a solve needs. That depends on the loss, the start and the line search.

## The Projection onto the Symplectic Stiefel Manifold

[`GeometricOptimizers.resymplectize!`](@ref) moves a matrix ``U`` that has left the manifold by rounding back onto it, and `reorthonormalize_every` applies the same iteration during a solve:

```math
U_{k+1} = \frac{1}{2}U_k(3\mathbb{I} - U_k^+U_k).
```

**Convergence.** Let ``E_k = U_k^+U_k - \mathbb{I}``. Then ``E_k^+ = E_k`` and ``U_{k+1} = U_k(\mathbb{I} - \frac{1}{2}E_k)``, and all factors commute:

```math
U_{k+1}^+U_{k+1} = \left(\mathbb{I} - \tfrac{1}{2}E_k\right)(\mathbb{I} + E_k)\left(\mathbb{I} - \tfrac{1}{2}E_k\right) = \mathbb{I} - \tfrac{3}{4}E_k^2 + \tfrac{1}{4}E_k^3.
```

The norm ``d_k = \|E_k\|_F`` is the drift ``\|U_k^T\mathbb{J}U_k - \mathbb{J}\|_F``, because ``\mathbb{J}_{2n}`` is orthogonal. It satisfies

```math
d_{k+1} \leq \tfrac{3}{4}d_k^2 + \tfrac{1}{4}d_k^3 = d_k\cdot\tfrac{1}{4}d_k(3 + d_k).
```

For ``d_0 < 1`` the factor ``\frac{1}{4}d_k(3 + d_k)`` is below 1 and decreases with ``d_k``. So ``d_k`` decreases to 0, and the convergence is quadratic. A solve requires ``d < 1`` at every iterate for another reason, the full rank of ``U``, so the iteration converges from every iterate of a solve in exact arithmetic.

**The limit.** Every ``U_k`` is ``U_0`` times a polynomial in ``E_0``, and the limit is ``U_0(\mathbb{I} + E_0)^{-1/2}`` with the principal square root. To see this, replace ``E_0`` by ``tE_0`` for ``0\leq{}t\leq1``. The product ``\prod_k(\mathbb{I} - \frac{1}{2}E_k)`` converges uniformly in ``t``, and its square is ``(\mathbb{I} + tE_0)^{-1}``. It is ``\mathbb{I}`` for ``t = 0``, and no eigenvalue of ``\mathbb{I} + tE_0`` is a real number ``\leq0``, so it stays the principal root up to ``t = 1``. Two statements follow:

- The limit spans the columns of ``U_0``.
- For a symplectic ``R``, ``(U_0R)^+U_0R = R^{-1}(U_0^+U_0)R``, and the limit for ``U_0R`` is the limit for ``U_0`` times ``R``. The result does not depend on the symplectic basis of the span. A Gram–Schmidt process, which treats the columns one after the other, does not have this property.

The limit is in general not the nearest point of the manifold in the Frobenius norm.

**The end of the iteration.** Rounding leaves a drift of the order of ``\varepsilon\|U\|^2``, and the code stops when an iteration does not halve the drift any more. This test is valid only for ``d_k\leq\frac{1}{2}``, where the bound gives ``d_{k+1}\leq\frac{7}{16}d_k``. Near ``d_k = 1`` the decrease is slow: with ``d_k = 1 - \delta`` the bound is ``1 - \frac{9}{4}\delta`` to first order. The iteration therefore goes on without the test while ``d_k > \frac{1}{2}``. It fails where ``d_k\geq1`` or ``d_k`` is not finite.

**The section.** In `Lift`, the frame ``[U\ \ \lambda]`` is symplectic where ``U^+U = \mathbb{I}``, ``\lambda^+\lambda = \mathbb{I}`` and ``U^+\lambda = \mathbb{O}``. After the iteration for ``U``, the code replaces ``\lambda`` by ``\lambda - U(U^+\lambda)``, which gives the third condition, and repeats this once against rounding. It then applies the iteration to ``\lambda``. Each step multiplies ``\lambda`` by a matrix from the right, so ``U^+\lambda = \mathbb{O}`` stays. A projection that fails for ``U`` or for ``\lambda`` changes neither.

## Library functions

[`AbstractLieAlgHorMatrix`](@ref), [`StiefelLieAlgHorMatrix`](@ref),
[`GrassmannLieAlgHorMatrix`](@ref), [`SymplecticLieAlgHorMatrix`](@ref), [`BiorthogonalLieAlgHorMatrix`](@ref), [`StiefelProjection`](@ref), [`GlobalSection`](@ref),
[`global_section`](@ref), [`global_rep`](@ref) and [`apply_section`](@ref). Their docstrings are on the [reference page](@ref GeometricOptimizers), where every docstring in the package is rendered once; the names above link to them.

[`GeometricMachineLearning`](@extref GeometricMachineLearning :doc:`index`) re-exports all of these,
so a neural network built there is optimized with exactly the machinery described above.


```@raw latex
\section*{Chapter Summary}

In this chapter we discussed mathematical core concepts in this dissertation: aspects from general topology and analysis. We furthermore discussed Riemannian geometry and parallel transport which are crucial concepts for manifold optimization. Homogeneous spaces were introduced as an important subcategory of manifolds and we showed how to find a global tangent space representation for them. This was done by identifying a distinct element $E\in\mathcal{M}$ and then considering the action of the Lie algebra $\mathfrak{g}$ on this element. We have presented our basic application user interface (API) for the \texttt{Julia} package \texttt{GeometricOptimizers}. This API will be extended in Part II with a general optimizer framework. 
```

```@raw latex
\begin{comment}
```

## References

```@bibliography
Pages = []
Canonical = false

absil2004riemannian
absil2008optimization
bendokat2020grassmann
bendokat2021real
Brantner:2023
frankel2011geometry
nomizu1954invariant
schlarb2024covariant
```

```@raw latex
\end{comment}
```

```@raw html
<!--
```

# References

```@bibliography
Pages = []
Canonical = false 

lipschutz1965general
lang2012real
lang2012fundamentals
bishop1980tensor
do1992riemannian
absil2004riemannian
bendokat2020grassmann
frankel2011geometry
o1983semi
bendokat2021real
nomizu1954invariant
schlarb2024covariant
```

```@raw html
-->
```