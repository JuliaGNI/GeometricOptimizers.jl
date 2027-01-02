# An LU factorization for the `JLArray` stand-in device.
#
# The Cayley retraction solves with a `2n × 2n` matrix through `lu!` and `ldiv!`. A real device supplies
# both from its vendor library, and `JLArrays` does not. So the host factorizes a copy and solves with
# it, and the solution goes back to the device; every other operation still runs on the `JLArray`.
using JLArrays: JLArray
using LinearAlgebra: LinearAlgebra, LU, ldiv!, lu!

LinearAlgebra.lu!(A::JLArray{T, 2}; check::Bool = true) where {T} = lu!(Array(A); check)
function LinearAlgebra.ldiv!(F::LU{T, Matrix{T}}, B::JLArray{T, 2}) where {T}
    copyto!(B, ldiv!(F, Array(B)))
end
