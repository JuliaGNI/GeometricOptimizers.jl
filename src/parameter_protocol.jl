# The `NeuralNetworkParameters` leaf protocol for this package's structured matrices.
#
# `NeuralNetworkParameters` walks a parameter set over two methods per leaf type — `freeparameters`,
# saying where the differentiable numbers live, and `rebuild`, putting a leaf back together around
# them. Everything written against that protocol (flattening, the elementwise optimizer primitives,
# the HDF5 traversal) then works for these types without knowing they exist.
#
# The methods belong here and not in a package that *uses* both. `freeparameters(::SymmetricMatrix)`
# written anywhere else is piracy twice over — on `NeuralNetworkParameters`' generic and on this
# package's type — and two such packages can silently disagree. This is the arrangement
# `NeuralNetworkParameters`' own `freeparameters` docstring points at.

# One method covers all three families: this package already exposes exactly this relation as
# `Base.parent` — `A.S` for a `VectorStorageMatrix`, `A.A` for a manifold element, and the tuple of
# blocks `(A, B)` / `(B,)` for a horizontal lift. `VectorStorageMatrix` is this package's alias for
# the four types that keep their ``n(n\pm1)/2`` free parameters in one vector; its docstring says why
# those numbers and not the entries of the dense interface, which do not even have the right length
# and, for three of the four, cannot be broadcast through at all.
freeparameters(x::Union{Manifold, VectorStorageMatrix, AbstractLieAlgHorMatrix}) = parent(x)

# `freeparameters` is defined on the abstract types, `rebuild` on the concrete ones below, and all of
# these are `AbstractMatrix`es — so `NeuralNetworkParameters`' `rebuild(::AbstractArray, data) = data`
# would catch a subtype added later and hand back the bare storage, flattening and unflattening it to
# a dense matrix with no error anywhere. Say so instead. The methods below are strictly more specific,
# so they win wherever they exist.
function rebuild(x::Union{Manifold, VectorStorageMatrix, AbstractLieAlgHorMatrix}, data)
    throw(ArgumentError(string("no `rebuild` for `", typeof(x), "`. This package's ",
        "`NeuralNetworkParameters` protocol covers it with `freeparameters` but not with `rebuild`; ",
        "add the missing method next to the others in `src/parameter_protocol.jl`.")))
end

rebuild(::StiefelManifold, data) = StiefelManifold(data)
rebuild(::GrassmannManifold, data) = GrassmannManifold(data)
rebuild(::SymplecticStiefelManifold, data) = SymplecticStiefelManifold(data)
rebuild(::BiorthogonalManifold, data) = BiorthogonalManifold(data)

rebuild(A::SymmetricMatrix, data) = SymmetricMatrix(data, A.n)
rebuild(A::SkewSymMatrix, data) = SkewSymMatrix(data, A.n)
rebuild(A::StrictlyLowerTriangular, data) = StrictlyLowerTriangular(data, A.n)
rebuild(A::StrictlyUpperTriangular, data) = StrictlyUpperTriangular(data, A.n)

# The blocks arrive in the order `parent` returned them. `A` is itself a `SkewSymMatrix`, so it has
# already been rebuilt by the time this sees it.
function rebuild(A::StiefelLieAlgHorMatrix, data)
    StiefelLieAlgHorMatrix(data[1], data[2], A.N, A.n)
end
rebuild(A::GrassmannLieAlgHorMatrix, data) = GrassmannLieAlgHorMatrix(data[1], A.N, A.n)
function rebuild(A::SymplecticLieAlgHorMatrix, data)
    SymplecticLieAlgHorMatrix(data[1], data[2], data[3], data[4], A.N, A.n)
end
function rebuild(A::BiorthogonalLieAlgHorMatrix, data)
    BiorthogonalLieAlgHorMatrix(data[1], data[2], data[3], A.N, A.n)
end

# The storage gradient `∂L/∂S` from a cotangent `G` of the dense interface; see
# `NeuralNetworkParameters.storage_gradient`. AD pairs `G` with the interface, and a stored number
# can appear at two places in it. A `SymmetricMatrix` holds `S_ij` at `(i, j)` and `(j, i)`, so
# `∂L/∂S_ij = G_ij + G_ji` off the diagonal and `G_ii` on it; a `SkewSymMatrix` holds `S_ij` at
# `(i, j)` and `-S_ij` at `(j, i)`, so `∂L/∂S_ij = G_ij - G_ji`. Without this a flat gradient read off
# the cotangent's own storage is half the gradient off the diagonal. Both are one
# addition per entry, so exact wherever that addition is.
#
# One kernel each, so a dense `G`, an `Adjoint` and a device array take one path, and the result is
# on `G`'s backend. A cotangent of the leaf's own type is the dense matrix it represents, so its
# storage gradient doubles the off-diagonal storage. A structural tangent, which a loss that reads the
# storage field directly produces, holds `∂L/∂S` already and takes `NeuralNetworkParameters`' own
# method, which rebuilds the leaf around it. The triangular types store each number once and need no
# method.
@kernel function symmetric_storage_gradient_kernel!(S, G)
    i, j = @index(Global, NTuple)
    if i ≥ j
        S[i * (i - 1) ÷ 2 + j] = i == j ? G[i, i] : G[i, j] + G[j, i]
    end
end

@kernel function skew_storage_gradient_kernel!(S, G)
    i, j = @index(Global, NTuple)
    if i > j
        S[(i - 2) * (i - 1) ÷ 2 + j] = G[i, j] - G[j, i]
    end
end

@kernel function symmetric_storage_doubling_kernel!(S, S_G)
    i, j = @index(Global, NTuple)
    if i ≥ j
        k = i * (i - 1) ÷ 2 + j
        S[k] = i == j ? S_G[k] : S_G[k] + S_G[k]
    end
end

# `kernel!` writes each of the `len` storage entries once over an `n × n` index range, from `G`: the
# dense cotangent, or the storage of a cotangent of the leaf's own type. The result has the element
# type of the leaf `A`, which `NeuralNetworkParameters.storage_gradient` asks for, whatever the
# precision of `G`.
function _launch_storage_gradient(kernel!, A, len::Integer, n::Integer, G)
    backend = KernelAbstractions.get_backend(G)
    S = KernelAbstractions.allocate(backend, eltype(A), len)
    kernel!(backend)(S, _kernel_operand(backend, G); ndrange = (n, n))
    S
end

# `shape` is `size`, or `_leaf_shape` for a lift whose cotangent is a lift, because the size of a
# lift omits its `n`
function _check_cotangent_size(A, G, shape = size)
    shape(A) == shape(G) ||
        throw(DimensionMismatch(string("a cotangent of shape ", shape(G),
            " for a `", nameof(typeof(A)), "` of shape ", shape(A))))
    nothing
end

function storage_gradient(A::SymmetricMatrix, G::AbstractMatrix)
    _check_cotangent_size(A, G)
    S = _launch_storage_gradient(
        symmetric_storage_gradient_kernel!, A, A.n * (A.n + 1) ÷ 2, A.n, G)
    SymmetricMatrix(S, A.n)
end

function storage_gradient(A::SymmetricMatrix, G::SymmetricMatrix)
    _check_cotangent_size(A, G)
    S = _launch_storage_gradient(
        symmetric_storage_doubling_kernel!, A, length(G.S), A.n, G.S)
    SymmetricMatrix(S, A.n)
end

function storage_gradient(A::SkewSymMatrix, G::AbstractMatrix)
    _check_cotangent_size(A, G)
    SkewSymMatrix(
        _launch_storage_gradient(
            skew_storage_gradient_kernel!, A, A.n * (A.n - 1) ÷ 2, A.n, G),
        A.n)
end

function storage_gradient(A::SkewSymMatrix, G::SkewSymMatrix)
    _check_cotangent_size(A, G)
    S = similar(G.S, eltype(A))
    S .= G.S .+ G.S
    SkewSymMatrix(S, A.n)
end

# A horizontal lift stores its blocks once each in the dense `[A -Bᵀ; B 0]` (`[0 -Bᵀ; B 0]` for the
# Grassmann lift), so `∂L/∂B` is the `B` block of `G` less the transpose of its `-Bᵀ` block, and the
# `A` block is a `SkewSymMatrix` cotangent. Zygote gives a lift a dense cotangent.
function storage_gradient(A::StiefelLieAlgHorMatrix, G::AbstractMatrix)
    N, n = A.N, A.n
    _check_cotangent_size(A, G)
    StiefelLieAlgHorMatrix(
        storage_gradient(A.A, G[1:n, 1:n]), _lift_block_gradient(A, G, N, n),
        N, n)
end

# A cotangent of the lift's own type is the dense `[G.A -G.Bᵀ; G.B 0]` it represents, so the `A`
# block is a `SkewSymMatrix` cotangent and `∂L/∂B` is `G.B + G.B`.
function storage_gradient(A::StiefelLieAlgHorMatrix, G::StiefelLieAlgHorMatrix)
    _check_cotangent_size(A, G, _leaf_shape)
    B = similar(G.B, eltype(A))
    B .= G.B .+ G.B
    StiefelLieAlgHorMatrix(storage_gradient(A.A, G.A), B, A.N, A.n)
end

function storage_gradient(A::GrassmannLieAlgHorMatrix, G::AbstractMatrix)
    _check_cotangent_size(A, G)
    GrassmannLieAlgHorMatrix(_lift_block_gradient(A, G, A.N, A.n), A.N, A.n)
end

function storage_gradient(A::GrassmannLieAlgHorMatrix, G::GrassmannLieAlgHorMatrix)
    _check_cotangent_size(A, G, _leaf_shape)
    B = similar(G.B, eltype(A))
    B .= G.B .+ G.B
    GrassmannLieAlgHorMatrix(B, A.N, A.n)
end

# The symplectic lift stores `A₁` at `(1:k, 1:k)` and, negated and transposed, at `(k+1:n, k+1:n)`;
# `B₁` and `C₁` once each in the two off-diagonal blocks of `𝒜`, as `SymmetricMatrix`es; and `ℬ`
# once in its own block and once, through the symplectic adjoint `-ℬ⁺`, in the block above it. The
# adjoint of `ℬ ↦ -ℬ⁺` is `G ↦ -G⁺` again, so `∂L/∂ℬ` is the `ℬ` block of `G` less the symplectic
# adjoint of its `-ℬ⁺` block.
function storage_gradient(A::SymplecticLieAlgHorMatrix, G::AbstractMatrix)
    N, n = A.N, A.n
    k = n ÷ 2
    _check_cotangent_size(A, G)
    @views begin
        A₁ = similar(G, eltype(A), k, k)
        A₁ .= G[1:k, 1:k] .- transpose(G[(k + 1):n, (k + 1):n])
        B = similar(G, eltype(A), N - n, n)
        B .= G[(n + 1):N, 1:n] .- _symplectic_adjoint(G[1:n, (n + 1):N])
        SymplecticLieAlgHorMatrix(A₁, storage_gradient(A.B₁, G[1:k, (k + 1):n]),
            storage_gradient(A.C₁, G[(k + 1):n, 1:k]), B, N, n)
    end
end

# The biorthogonal lift stores each of its three blocks once in the dense `[A C; B 0]`, so the storage
# gradient is the three blocks of `G` as they are, and a cotangent of the lift's own type is its own
# storage gradient.
function storage_gradient(A::BiorthogonalLieAlgHorMatrix, G::AbstractMatrix)
    N, n = A.N, A.n
    _check_cotangent_size(A, G)
    function block(rows, cols)
        X = similar(G, eltype(A), length(rows), length(cols))
        X .= @view G[rows, cols]
    end
    BiorthogonalLieAlgHorMatrix(
        block(1:n, 1:n), block((n + 1):N, 1:n), block(1:n, (n + 1):N), N, n)
end

function storage_gradient(A::BiorthogonalLieAlgHorMatrix, G::BiorthogonalLieAlgHorMatrix)
    _check_cotangent_size(A, G, _leaf_shape)
    BiorthogonalLieAlgHorMatrix(
        map(X -> copyto!(similar(X, eltype(A)), X), parent(G))..., A.N, A.n)
end

# in the element type of the lift `A`, as `_launch_storage_gradient`
function _lift_block_gradient(A, G, N, n)
    B = similar(G, eltype(A), N - n, n)
    B .= G[(n + 1):N, 1:n] .- transpose(G[1:n, (n + 1):N])
end

# What `rebuild` takes from its prototype and a file has no prototype to take it from. `n` does
# follow from `length(S)` for the storage matrices, but only by solving a quadratic that differs per
# family, so it is cheaper and less brittle to write it down. A manifold element needs nothing: its
# storage is the dense matrix.
parameter_metadata(A::VectorStorageMatrix) = (n = A.n,)
parameter_metadata(A::AbstractLieAlgHorMatrix) = (N = A.N, n = A.n)

# Reading back a file that has no prototype to rebuild against.
#
# `load` hands a registered reconstructor `(storage, metadata)`. For a file this protocol wrote,
# `storage` is what `freeparameters` produced and `metadata` is `parameter_metadata`. There is also
# a second shape: a group tagged `gml_type`, written by `GeometricMachineLearning`, holding the fields
# under their own names. `NeuralNetworkParameters` has no
# way to tell storage from metadata in such a file, so it passes the group's fields as *both* — a
# `NamedTuple` in each position. Normalising here is what keeps those files loading, and this is the
# only place that can do it, since this is where the types are.
_dense(storage) = storage isa NamedTuple ? storage.A : storage
function _vector(storage, metadata)
    storage isa NamedTuple ? (storage.S, storage.n) :
    (storage, metadata.n)
end

# The registrations live in the module's `__init__`; see the bottom of `GeometricOptimizers.jl`.
