# Regenerate the reference table of the standard test set,
# `test/verification/standard_reference.csv`. From the root of the repository:
#
#     julia --project=test -e 'using Pkg; Pkg.instantiate()'
#     julia --project=test scripts/standard/update_reference.jl
#
# It runs every cell with its 72 perturbed runs, writes the table, and prints the summary, each cell
# that the test would report against the old table, and each cell with any difference from it.
# `README.md` beside this file says what the flags and the two lists mean.

include(joinpath(@__DIR__, "..", "..", "test", "helpers", "standard_cells.jl"))

update_reference(stdout, STANDARD_REFERENCE)
