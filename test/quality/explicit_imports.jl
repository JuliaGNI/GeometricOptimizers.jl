using AbstractNeuralNetworks
using ExplicitImports
using GeometricOptimizers
using Test

# Each name in an ignore tuple carries its owner in a comment.
const NON_PUBLIC_IMPORTS = (
    :Callable,              # Base
    :alloc_h,               # SimpleSolvers
    :cache,                 # SimpleSolvers
    :change_precision,      # SimpleSolvers
    :compute_new_iterate!,  # SimpleSolvers
    :direction,             # SimpleSolvers
    :f_abstol,              # SimpleSolvers
    :f_mindec,              # SimpleSolvers
    :f_reltol,              # SimpleSolvers
    :f_suctol,              # SimpleSolvers
    :linesearch_problem,    # SimpleSolvers
    :linesearch_αmax,       # SimpleSolvers
    :method,                # SimpleSolvers
    :outcome,               # SimpleSolvers
    :outer!,                # SimpleSolvers
    :steplength,            # SimpleSolvers
    :x_abstol,              # SimpleSolvers
    :x_reltol              # SimpleSolvers
)

const NON_PUBLIC_QUALIFIED = (
    :RefValue,              # Base
    :ReshapedArray,         # Base
    :mightalias,            # Base
    :typename,              # Core (accessed via Base)
    :zeros,                 # KernelInterface (accessed via KernelAbstractions)
    :BlasFloat,             # LinearAlgebra
    :BlasInt,               # LinearAlgebra
    :getrf!,                # LinearAlgebra.LAPACK
    :getrs!,                # LinearAlgebra.LAPACK
    :LineSearch            # GeometricSolvers
)

const ANN_EXT_NON_PUBLIC_IMPORTS = (
    :ZeroVector,            # AbstractNeuralNetworks
    :OwnedMatrix,           # GeometricOptimizers
    :VectorStorageMatrix   # GeometricOptimizers
)

# `test_explicit_imports(GeometricOptimizers; ...)` also checks every loaded extension, so it takes
# `ANN_EXT_NON_PUBLIC_IMPORTS` alongside `NON_PUBLIC_IMPORTS`; the extension is also checked on its
# own below against `ANN_EXT_NON_PUBLIC_IMPORTS` alone.
test_explicit_imports(GeometricOptimizers;
    all_explicit_imports_are_public = (;
        ignore = (NON_PUBLIC_IMPORTS..., ANN_EXT_NON_PUBLIC_IMPORTS...)),
    all_qualified_accesses_are_public = (; ignore = NON_PUBLIC_QUALIFIED),
    # `KernelAbstractions.zeros` is the documented spelling, and KernelInterface, which owns the
    # function, is no dependency of the package
    all_qualified_accesses_via_owners = (; ignore = (:zeros,)))

const ANN_EXT = Base.get_extension(GeometricOptimizers, :AbstractNeuralNetworksExt)
@test ANN_EXT isa Module

test_explicit_imports(ANN_EXT;
    all_explicit_imports_are_public = (; ignore = ANN_EXT_NON_PUBLIC_IMPORTS))
