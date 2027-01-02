# Homogeneous Spaces

*Homogeneous spaces* are very important in `GeometricOptimizers` as we can generalize existing neural network optimizers from vector spaces to such homogenous spaces. They are intricately linked to the notion of a *Lie Group* and its *Lie Algebra*[^1].

[^1]: Recall that a Lie group is a manifold that also has group structure. We say that a Lie group ``G`` *acts* on a manifold ``\mathcal{M}`` if there is a map ``G\times\mathcal{M} \to \mathcal{M}`` such that ``(ab)x = a(bx)`` for ``a,b\in{}G`` and ``x\in\mathcal{M}``. For us the Lie algebra belonging to a Lie group, denoted by ``\mathfrak{g}``, is the tangent space to the identity element ``T_\mathbb{I}G``. 

```@eval
Main.definition(raw"A **homogeneous space** is a manifold ``\mathcal{M}`` on which a Lie group ``G`` acts transitively, i.e.
" * Main.indentation * raw" ```math
" * Main.indentation * raw"\forall X,Y\in\mathcal{M} \quad \exists{}A\in{}G\text{ s.t. }AX = Y.
" * Main.indentation * raw"```
")
```

Now fix a distinct element ``E\in\mathcal{M}``; we will refer to this as the *canonical element* or [`StiefelProjection`](@ref). We can also establish an isomorphism between ``\mathcal{M}`` and the quotient space ``G/\sim`` with the equivalence relation: 
```math
A_1 \sim A_2 \iff A_1E = A_2E.
```
Note that this is independent of the chosen ``E``.

The tangent spaces of ``\mathcal{M}`` are of the form ``T_Y\mathcal{M} = \mathfrak{g}\cdot{}Y``, i.e. can be fully described through its Lie algebra. 
Based on this we can perform a splitting of ``\mathfrak{g}`` into two parts:

```@eval
Main.definition(raw"A **splitting of the Lie algebra** ``\mathfrak{g}`` at an element of a homogeneous space ``Y`` is a decomposition into a **vertical** and a **horizontal** component, denoted by ``\mathfrak{g} = \mathfrak{g}^{\mathrm{ver},Y} \oplus \mathfrak{g}^{\mathrm{hor},Y}`` such that
" * Main.indentation * raw"1. The **vertical component** ``\mathfrak{g}^{\mathrm{ver},Y}`` is the kernel of the map ``\mathfrak{g}\to{}T_Y\mathcal{M}, V \mapsto VY``, i.e. ``\mathfrak{g}^{\mathrm{ver},Y} = \{V\in\mathfrak{g}:VY = 0\}.``
" * Main.indentation * raw"2. The **horizontal component** ``\mathfrak{g}^{\mathrm{hor},Y}`` is the orthogonal complement of ``\mathfrak{g}^{\mathrm{ver},Y}`` in ``\mathfrak{g}``. It is isomorphic to ``T_Y\mathcal{M}``.
" * Main.indentation * raw"*Orthogonal complement* means that ``\forall{}V\in\mathfrak{g}^{\mathrm{ver}, Y}`` and ``\forall{}B\in\mathfrak{g}^{\mathrm{hor}, Y}`` we have ``\langle V, B \rangle = 0`` for some metric ``\langle\cdot,\cdot\rangle`` defined on ``\mathfrak{g}``.")
```

We will refer to the isomorphism from ``T_Y\mathcal{M}`` to ``\mathfrak{g}^{\mathrm{hor}, Y}`` by ``\Omega``. We will give explicit examples of ``\Omega`` below. The metric ``\langle\cdot,\cdot\rangle`` on ``\mathfrak{g}`` further induces a Riemannian metric on ``\mathcal{M}``:
```math
g_Y(\Delta_1, \Delta_2) = \langle\Omega(Y,\Delta_1),\Omega(Y,\Delta_2)\rangle\text{ for $\Delta_1,\Delta_2\in{}T_Y\mathcal{M}$.}
```

Two examples of homogeneous spaces implemented in `GeometricOptimizers` are the [Stiefel manifold](@ref "The Stiefel Manifold") and the [Grassmann manifold](@ref "The Grassmann Manifold"). The Lie group ``SO(N)`` acts transitively on both of these manifolds, i.e. turns them into homogeneous spaces. We give its Lie algebra as an example here: 

```@eval
Main.example(raw"The Lie algebra of ``SO(N)`` are the skew-symmetric matrices ``\mathfrak{so}(N):=\{V\in\mathbb{R}^{N\times{}N}:V^T + V = 0\}`` and the canonical metric associated with it is simply ``(V_1,V_2)\mapsto\frac{1}{2}\mathrm{Tr}(V_1^TV_2)``.")
```


# The Stiefel Manifold

The Stiefel manifold ``St(n, N)`` is the space of all orthonormal frames in ``\mathbb{R}^{N\times{}n}``, i.e. matrices ``Y\in\mathbb{R}^{N\times{}n}`` s.t. ``Y^TY = \mathbb{I}_n``. It can also be seen as ``SO(N)`` modulo an equivalence relation: ``A\sim{}B\iff{}AE = BE`` for 

```math
E = \begin{bmatrix}
\mathbb{I}_n \\ 
\mathbb{O}
\end{bmatrix}\in{}St(n, N),
```
which is the canonical element of the Stiefel manifold that we call [`StiefelProjection`](@ref). In words: the first ``n`` columns of ``A`` and ``B`` are the same. We also use this principle to draw random elements from the Stiefel manifold.

```@eval
Main.remark(raw"Drawing random elements from the Stiefel (and the Grassmann) manifold is done by first calling `rand(N, n)` (i.e. drawing from a normal distribution) and then performing a ``QR`` decomposition. We then take the first ``n`` columns of the ``Q`` matrix to be an element of the Stiefel manifold.")
```

The tangent space to the element ``Y\in{}St(n,N)`` can be determined by considering ``C^\infty`` curves on ``SO(N)`` through ``\mathbb{I}.`` We write those curves as ``t\mapsto{}A(t)``. Because ``SO(N)`` acts transitively on ``St(n, N)`` each ``C^\infty`` curve on ``St(n, N)`` through ``Y`` can be written as ``A(t)Y`` and we get: 

```math
T_YSt(n,N)=\{BY : B\in\mathfrak{g}\} = \{\Delta\in\mathbb{R}^{N\times{}n}: \Delta^TY + Y^T\Delta = \mathbb{O}\},
```

where the last equality[^2] can be established through the isomorphism:

[^2]: Note that we can easily check ``\{BY : B\in\mathfrak{g}\} \subset \{\Delta\in\mathbb{R}^{N\times{}n}: \Delta^TY + Y^T\Delta = \mathbb{O}\}.`` The isomorphism is used to proof ``\{\Delta\in\mathbb{R}^{N\times{}n}: \Delta^TY + Y^T\Delta = \mathbb{O}\} \subset \{BY : B\in\mathfrak{g}\}`` as ``\Omega(\Delta)\in\mathfrak{g}^{\mathrm{hor},Y}\subset\mathfrak{g}`` and ``\Delta = \Omega(\Delta)Y.``

```math
\Omega: T_YSt(n, N) \to \mathfrak{g}^{\mathrm{hor}, Y}, \Delta \mapsto (\mathbb{I} - \frac{1}{2}YY^T)\Delta{}Y^T - Y\Delta^T(\mathbb{I} - \frac{1}{2}YY^T).
```

That this is an isomorphism can be easily checked: 

```math
    \Omega(\Delta)Y = (\mathbb{I} - \frac{1}{2}YY^T)\Delta - \frac{1}{2}Y\Delta^TY = \Delta.
```

This isomorphism is implemented in `GeometricOptimizers`:

```@example omega_metric
using GeometricOptimizers # hide
using GeometricOptimizers: Ω
Y = rand(StiefelManifold, 5, 3)
Δ = rgrad(Y, rand(5, 3))
@assert Ω(Y, Δ) * Y.A ≈ Δ # hide
Ω(Y, Δ) * Y.A ≈ Δ
```

The function [`rgrad`](@ref), which maps ``\mathbb{R}^{N\times{}n}`` to ``T_YSt(n, N)`` is introduced below. We can now also introduce the Riemannian metric on ``St(n,N)``:

```math
g_Y(\Delta_1, \Delta_2)  = \mathrm{Tr}\left( \frac{1}{2} \Omega(\Delta_1)^T \Omega(\Delta_2) \right) = \mathrm{Tr}(\Delta_1^T(\mathbb{I} - \frac{1}{2}YY^T)\Delta_2).
```

We can check that this is true:

```@example omega_metric
using LinearAlgebra: tr
Δ₂ = rgrad(Y, rand(5, 3))
@assert .5 * tr(Ω(Y, Δ)' * Ω(Y, Δ₂)) ≈ metric(Y, Δ, Δ₂) # hide
.5 * tr(Ω(Y, Δ)' * Ω(Y, Δ₂)) ≈ metric(Y, Δ, Δ₂)
```

## The Riemannian Gradient for the Stiefel Manifold

We defined the [Riemannian gradient](@ref "The Riemannian Gradient") to be a vector field ``\mathrm{grad}^gL`` such that it is *compatible with the Riemannian metric* in some sense; the definition we gave relied on an explicit coordinate chart. We can also express the Riemannian gradient for matrix manifolds by not relying on an explicit coordinate representation (which would be computationally expensive) [absil2004riemannian](@cite).

```@eval
Main.definition(raw"Given a Riemannian matrix manifold ``\mathcal{M}`` we define the **Riemannian gradient** of ``L:\mathcal{M}\to\mathbb{R}`` at ``Y``, called ``\mathrm{grad}_YL\in{}T_Y\mathcal{M}``, as the unique element of ``T_Y\mathcal{M}`` such that for any other ``\Delta\in{}T_Y\mathcal{M}`` we have
" * Main.indentation * raw"```math
" * Main.indentation * raw"\mathrm{Tr}((\nabla{}L)^T\Delta) = g_Y(\mathrm{grad}_YL, \Delta),
" * Main.indentation * raw"```
" * Main.indentation * raw"where Tr indicates the usual matrix trace.")
```

For the Stiefel manifold the Riemannian gradient is given by: 

```math
    \mathrm{grad}_YL = \nabla_YL - Y(\nabla_YL)^TY =: \mathtt{rgrad}(Y, \nabla_YL),
```

where ``\nabla_YL`` refers to the Euclidean gradient, i.e. 

```math
    [\nabla_YL]_{ij} = \frac{\partial{}L}{\partial{}y_{ij}}.
```

The Euclidean gradient ``\nabla{}L`` can in practice be obtained with an [AD routine](@extref GeometricMachineLearning Pullbacks-and-Automatic-Differentiation). We then use the function [`rgrad`](@ref) to map ``\nabla_YL`` from ``\mathbb{R}^{N\times{}n}`` to ``T_YSt(n,N)``. We can check that this mapping indeed produces the Riemannian gradient[^3]:

[^3]: Here we are testing with a randomly drawn element ``\Delta\in{}T_Y\mathcal{M}.``

```@example
using GeometricOptimizers # hide
using LinearAlgebra: tr

Y = rand(StiefelManifold, 5, 3)
∇L = rand(5, 3)
gradL = rgrad(Y, ∇L)
Δ = rgrad(Y, rand(5, 3))

@assert metric(Y, gradL, Δ) ≈ tr(∇L' * Δ) # hide
metric(Y, gradL, Δ) ≈ tr(∇L' * Δ)
```

## Metrics, the Direct Cayley Retraction and Vector Transports

The metric is a trait: [`CanonicalMetric`](@ref) is the metric above, and [`EuclideanMetric`](@ref) is ``g_Y(\Delta_1, \Delta_2) = \mathrm{Tr}(\Delta_1^T\Delta_2)``, the metric inherited from ``\mathbb{R}^{N\times{}n}``. Both are a [`StiefelMetric`](@ref) and are passed as the last argument of [`rgrad`](@ref) and [`metric`](@ref). The Euclidean gradient is the orthogonal projection ``\nabla{}L - \frac{1}{2}Y(Y^T\nabla{}L + (\nabla{}L)^TY)``, and the Riesz identity holds for both metrics:

```@example omega_metric
G = rand(5, 3)
Δ = rgrad(Y, rand(5, 3), EuclideanMetric())
@assert metric(Y, rgrad(Y, G, EuclideanMetric()), Δ, EuclideanMetric()) ≈ tr(G' * Δ) # hide
metric(Y, rgrad(Y, G, EuclideanMetric()), Δ, EuclideanMetric()) ≈ tr(G' * Δ)
```

[`cayley_direct`](@ref) and [`cayley_direct!`](@ref) take the Cayley retraction of a tangent vector ``\Delta\in{}T_YSt(n,N)`` without the orthogonal complement of ``Y`` that a [global section](@ref "Global Sections") needs. The generator ``W = \Delta{}Y^T - Y\Delta^T + Y\Delta^TYY^T`` has rank at most ``2n`` and factors as ``W = UV`` with ``U\in\mathbb{R}^{N\times{}2n}`` and ``V\in\mathbb{R}^{2n\times{}N}``, so the Sherman–Morrison–Woodbury identity gives

```math
(\mathbb{I}_N - \tfrac{1}{2}W)^{-1}(\mathbb{I}_N + \tfrac{1}{2}W)Y = Y + U(\mathbb{I}_{2n} - \tfrac{1}{2}VU)^{-1}VY
```

in ``O(Nn^2)`` operations and with one ``2n\times{}2n`` solve. A [`DirectCayleyWorkspace`](@ref) holds the buffers; it has no ``N\times{}N`` array.

```@example omega_metric
using LinearAlgebra: I, norm # hide
Y_new = cayley_direct(Y, Δ / (2norm(Δ)))
@assert norm(Y_new' * Y_new - I) < 1e-14 # hide
norm(Y_new' * Y_new - I)
```

[`transport`](@ref) and [`transport!`](@ref) move a vector ``\Xi`` from ``Y`` to the retracted point. An [`AbstractVectorTransport`](@ref) selects how: [`ProjectionTransport`](@ref) projects ``\Xi`` onto the tangent space at the new point, and [`DifferentiatedCayleyTransport`](@ref) applies the differential of the Cayley retraction, through the same ``2n\times{}2n`` matrix. [`RotationTransport`](@ref) applies the orthogonal matrix ``(\mathbb{I}_N - \tfrac{1}{2}W)^{-1}(\mathbb{I}_N + \tfrac{1}{2}W)`` itself.

## The Geodesic Step without a Section

[`GeometricOptimizers.Ambient`](@ref)`(; retraction = Geodesic())` takes the step ``\alpha\mapsto\exp(\alpha{}W)Y`` of the [solve core](@ref "Optimization Problems") on the Stiefel manifold, with the generator ``W`` above and without a global section. The step, the transport and the slope of a line search all follow from the factors ``W = UV``. Let ``\xi\in{}T_YSt(n,N)`` be the direction, and write

```math
A = Y^T\xi = -A^T, \qquad K = \xi - YA, \qquad Y^TK = \mathbb{O}, \qquad \xi = YA + K.
```

**The generator.** The factors are

```math
U = \begin{bmatrix} Y & K \end{bmatrix}\in\mathbb{R}^{N\times{}2n}, \qquad
V = \begin{bmatrix} AY^T - K^T \\ Y^T \end{bmatrix}\in\mathbb{R}^{2n\times{}N}, \qquad
W = UV = YAY^T - YK^T + KY^T.
```

``W`` is skew-symmetric, and ``WY = YA + K = \xi``, because ``Y^TY = \mathbb{I}_n`` and ``K^TY = \mathbb{O}``. It is the horizontal lift ``\Omega(\xi)`` of the direction.

**The point.** For ``k\geq1`` we have ``(UV)^k = U(VU)^{k-1}V``. The exponential series therefore reduces to the ``2n\times{}2n`` matrix ``VU``:

```math
\exp(W) = \mathbb{I}_N + \sum_{k=1}^\infty\frac{1}{k!}U(VU)^{k-1}V = \mathbb{I}_N + U\,\mathfrak{A}(VU)\,V, \qquad
\mathfrak{A}(X) = \sum_{k=1}^\infty\frac{X^{k-1}}{k!}, \qquad
VU = \begin{bmatrix} A & -K^TK \\ \mathbb{I}_n & \mathbb{O} \end{bmatrix}.
```

With the factors of the step ``\alpha\xi`` in place of those of ``\xi``, the new point is

```math
Y(\alpha) = \exp(\alpha{}W)Y = Y + U\,\mathfrak{A}(VU)\,(VY).
```

The cost is ``O(Nn^2 + n^3)``. [Exponential Algorithms](@ref) describes the evaluation of ``\mathfrak{A}`` by [`GeometricOptimizers.ScaledSquaring`](@ref) and [`GeometricOptimizers.NativePade`](@ref), which use matrix products and no solve of a library. In general ``VU`` is not skew-symmetric, so [`GeometricOptimizers.ProjectedSkew`](@ref) does not apply to it.

**The transport.** ``Q = \exp(\alpha{}W)`` is orthogonal, and ``Y(\alpha) = QY``. For a tangent vector ``\Xi`` at ``Y``,

```math
(QY)^T(Q\Xi) + (Q\Xi)^T(QY) = Y^T\Xi + \Xi^TY = \mathbb{O},
```

so ``Q\Xi = \Xi + U\,\mathfrak{A}(VU)\,(V\Xi)`` is tangent at ``Y(\alpha)``. This is [`RotationTransport`](@ref) for the geodesic step, and it uses the ``\mathfrak{A}(VU)`` of the step again. The products ``\Xi_1^T\Xi_2`` and ``Y^T\Xi`` do not change under ``Q``, and both metrics are functions of these products alone. The transport therefore preserves [`CanonicalMetric`](@ref) and [`EuclideanMetric`](@ref).

**The slope.** ``W`` commutes with ``\exp(\alpha{}W)``, so the velocity of the curve is the transported direction:

```math
\frac{d}{d\alpha}Y(\alpha) = \exp(\alpha{}W)WY = \exp(\alpha{}W)\xi.
```

The derivative of ``\alpha\mapsto{}L(Y(\alpha))`` is ``g_{Y(\alpha)}(\mathrm{grad}_{Y(\alpha)}L, \exp(\alpha{}W)\xi)`` in either metric. No differential of a retraction enters.

**The metric of the geodesic.** ``St(n,N)`` with the canonical metric is the quotient of ``SO(N)``, or of ``O(N)`` for ``n = N``, with the bi-invariant metric ``\frac{1}{2}\mathrm{Tr}(V_1^TV_2)``. The geodesics of that group through ``\mathbb{I}`` are its one-parameter subgroups. One with a horizontal generator stays horizontal, and the quotient map carries it to a geodesic. So ``\exp(\alpha{}W)Y`` is the geodesic of the canonical metric with the initial velocity ``\xi``.

For the Euclidean metric, a curve on ``St(n,N)`` is a geodesic when its second derivative is normal to the manifold, that is, of the form ``Y(\alpha)S`` with a symmetric ``S``. Here

```math
\frac{d^2}{d\alpha^2}Y(\alpha) = \exp(\alpha{}W)W\xi, \qquad W\xi = Y(A^2 - K^TK) + KA.
```

``A^2 - K^TK`` is symmetric, and ``KA`` is orthogonal to the columns of ``Y``. The curve is therefore a geodesic of the Euclidean metric if and only if ``KA = \mathbb{O}``, which holds for ``n = 1`` and for ``n = N``. In general it is only a retraction for that metric: ``Y(0) = Y`` and ``Y'(0) = \xi``.

We compare the step with the dense exponential of the ``N\times{}N`` generator:

```@example omega_metric
using GeometricOptimizers: Ambient, geometry, retract!!

geo = geometry(Y, Ambient(; retraction = Geodesic()))
Y_geodesic = StiefelManifold(zero(Y.A))
retract!!(Y_geodesic, geo, Y, Δ, 0.5)
@assert norm(Y_geodesic.A - exp(0.5 * Ω(Y, Δ)) * Y.A) < 1e-13 # hide
norm(Y_geodesic.A - exp(0.5 * Ω(Y, Δ)) * Y.A) < 1e-13
```

# The Grassmann Manifold

The Grassmann manifold is closely related to the Stiefel manifold, and an element of the Grassmann manifold can be represented through an element of the Stiefel manifold (but not vice-versa). An element of the Grassmann manifold ``Gr(n,N)`` is a vector subspace ``\subset\mathbb{R}^N`` of dimension $n$. Each such subspace (i.e. element of the Grassmann manifold) can be represented by a full-rank matrix ``A\in\mathbb{R}^{N\times{}n}`` and we identify two elements with the following equivalence relation: 

```math
    A_1 \sim A_2 \iff \exists{}C\in\mathbb{R}^{n\times{}n}\text{ s.t. }A_1C = A_2.
```

The resulting manifold is of dimension ``n(N-n)``. One can find a parametrization of the manifold the following way: Because the matrix ``Y`` has full rank, there have to be ``n`` independent rows in it: ``i_1, \ldots, i_n``. For simplicity assume that ``i_1 = 1, i_2=2, \ldots, i_n=n`` and call the matrix made up of these columns ``C``. Then the mapping to the coordinate chart is: ``YC^{-1}`` and the last ``N-n`` columns are the coordinates.

We can also define the Grassmann manifold based on the Stiefel manifold since elements of the Stiefel manifold are already full-rank matrices. In this case we have the following equivalence relation (for ``Y_1, Y_2\in{}St(n,N)``): 

```math
    Y_1 \sim Y_2 \iff \exists{}C\in{}SO(n)\text{ s.t. }Y_1C = Y_2.
```

In `GeometricOptimizers` elements of the Grassmann manifold are drawn the same way as elements of the Stiefel manifold:

```@example
using GeometricOptimizers # hide
rand(GrassmannManifold{Float32}, 5, 3)
```

## The Riemannian Gradient of the Grassmann Manifold

Obtaining the Riemannian Gradient for the Grassmann manifold is slightly more difficult than it is in the case of the Stiefel manifold [absil2004riemannian](@cite). Since the Grassmann manifold can be obtained from the Stiefel manifold through an equivalence relation, we can however use this as a starting point. 

```@eval
Main.theorem(raw"The Riemannian gradient of a function ``L`` defined on the Grassmann manifold can be written as
" * Main.indentation * raw"```math
" * Main.indentation * raw"\mathrm{grad}_\mathcal{Y}^{Gr}L \simeq \nabla_Y{}L - YY^T\nabla_YL,
" * Main.indentation * raw"```
" * Main.indentation * raw"where ``\nabla_Y{}L`` is again the Euclidean gradient.")
```

```@eval
Main.proof(raw"In a first step we identify charts on the Grassmann manifold to make dealing with it easier. For this consider the following open cover of the Grassmann manifold. 
" * Main.indentation * raw"```math
" * Main.indentation * raw"\{\mathcal{U}_W\}_{W\in{}St(n, N)} \quad\text{where}\quad \mathcal{U}_W = \{\mathrm{span}(Y):\mathrm{det}(W^TY)\neq0\}.
" * Main.indentation * raw"```
" * Main.indentation * raw"We can find a canonical bijective mapping from the set ``\mathcal{U}_W`` to the set ``\mathcal{S}_W := \{Y\in\mathbb{R}^{N\times{}n}:W^TY=\mathbb{I}_n\}``:
" * Main.indentation * raw"```math
" * Main.indentation * raw"\sigma_W: \mathcal{U}_W \to \mathcal{S}_W,\, \mathcal{Y}=\mathrm{span}(Y)\mapsto{}Y(W^TY)^{-1} =: \hat{Y}.
" * Main.indentation * raw"```
" * Main.indentation * raw"That ``\sigma_W`` is well-defined is easy to see: Consider ``YC`` with ``C\in\mathbb{R}^{n\times{}n}`` non-singular. Then ``YC(W^TYC)^{-1}=Y(W^TY)^{-1} = \hat{Y}``. With this isomorphism we can also find a representation of elements of the tangent space:
" * Main.indentation * raw"```math
" * Main.indentation * raw"T_\mathcal{Y}\sigma_W: T_\mathcal{Y}Gr(n,N)\to{}T_{\hat{Y}}\mathcal{S}_W.
" * Main.indentation * raw"```
" * Main.indentation * raw"We give an explicit representation of this isomorphism; because the map ``\sigma_W`` does not care about the representation of ``\mathrm{span}(Y)`` we can perform the variations in ``St(n,N)``. We write the variations as ``Y(t)\in{}St(n,N)`` for ``t\in(-\varepsilon,\varepsilon)``. We also set ``Y(0) = Y`` and hence
" * Main.indentation * raw"```math
" * Main.indentation * raw"\frac{d}{dt}Y(t)(W^TY(t))^{-1} = (\dot{Y}(0) - Y(W^TY)^{-1}W^T\dot{Y}(0))(W^TY)^{-1},
" * Main.indentation * raw"```
" * Main.indentation * raw"where ``\dot{Y}(0)\in{}T_YSt(n,N)``. Also note  note that we have ``T_\mathcal{Y}\mathcal{U}_W = T_\mathcal{Y}Gr(n,N)`` because ``\mathcal{U}_W`` is an open subset of ``Gr(n,N)``. We thus can identify the tangent space ``T_\mathcal{Y}Gr(n,N)`` with the following set:
" * Main.indentation * raw"```math
" * Main.indentation * raw"T_{\hat{Y}}\mathcal{S}_W = \{(\Delta - YW^T\Delta)(W^TY)^{-1}: Y\in{}St(n,N)\text{ s.t. }\mathrm{span}(Y)=\mathcal{Y}\text{ and }\Delta\in{}T_YSt(n,N)\}.
" * Main.indentation * raw"```
" * Main.indentation * raw"Further note that we can pick any element ``W`` to construct the charts for a neighborhood around the point ``\mathcal{Y}\in{}Gr(n,N)`` as long as we have ``\mathrm{det}(W^TY)\neq0`` for ``\mathrm{span}(Y)=\mathcal{Y}``. We  hence take ``W=Y`` and get the identification: 
" * Main.indentation * raw"```math
" * Main.indentation * raw"T_\mathcal{Y}Gr(n,N) \equiv \{\Delta - YY^T\Delta: Y\in{}St(n,N)\text{ s.t. }\mathrm{span}(Y)=\mathcal{Y}\text{ and }\Delta\in{}T_YSt(n,N)\},
" * Main.indentation * raw"```
" * Main.indentation * raw"which is very easy to handle computationally (we simply store and change the matrix ``Y`` that represents an element of the Grassmann manifold). In this representation the Riemannian gradient is then 
" * Main.indentation * raw"```math
" * Main.indentation * raw"\mathrm{grad}_\mathcal{Y}^{Gr}L = \mathrm{grad}_Y^{St}L - YY^T\mathrm{grad}_Y^{St}L = \nabla_Y{}L - YY^T\nabla_YL,
" * Main.indentation * raw"```
" * Main.indentation * raw"where ``\mathrm{grad}^{St}_YL`` is the Riemannian gradient of the Stiefel manifold at ``Y``. We proved our assertion.")
```

 ## Library functions 

[`StiefelManifold`](@ref), [`GrassmannManifold`](@ref), [`StiefelProjection`](@ref),
[`metric`](@ref), [`rgrad`](@ref), [`Ω`](@ref),
[`StiefelMetric`](@ref), [`CanonicalMetric`](@ref), [`EuclideanMetric`](@ref), [`CanonicalLikeMetric`](@ref),
[`cayley_direct`](@ref), [`cayley_direct!`](@ref), [`DirectCayleyWorkspace`](@ref),
[`AbstractVectorTransport`](@ref), [`ProjectionTransport`](@ref),
[`RotationTransport`](@ref), [`DifferentiatedCayleyTransport`](@ref), [`transport`](@ref) and [`transport!`](@ref). Their docstrings are on the [reference page](@ref GeometricOptimizers), where every docstring in the package is rendered once; the names above link to them.

```@raw latex
\begin{comment}
```

## References

```@bibliography
Pages = []
Canonical = false

absil2004riemannian
frankel2011geometry
bendokat2021real
```

```@raw latex
\end{comment}
```