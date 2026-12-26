# The cells of the standard test set: the columns, the counted objective and gradient, the runner of
# one cell, the perturbed runs that mark a cell whose outcome the rounding decides, and the reading,
# writing and comparison of the reference table.
#
# A cell is one problem of `standard_problems.jl` × one column × one element type.
# `test/verification/standard.jl` runs every cell and compares it with the reference table, and
# `scripts/standard/update_reference.jl` runs every cell, marks it, and writes the table.

using GeometricOptimizers
using GeometricOptimizers: g_residual, iteration_number, status
using Random: Xoshiro, seed!
using SimpleSolvers: Backtracking, Bisection, Static, StrongWolfe

include(joinpath(@__DIR__, "standard_problems.jl"))

const STANDARD_REFERENCE = joinpath(@__DIR__, "..", "verification", "standard_reference.csv")

"""
    StandardColumn(name, algorithm, linesearch, max_iterations, vector_only)

One column of the standard test set. `linesearch(T)` builds the line search in the element type of
the iterate, and gives `nothing` for the default of the method.
"""
struct StandardColumn
    name::String
    algorithm::OptimizerMethod
    linesearch::Function
    max_iterations::Int
    vector_only::Bool
end

expanding_backtracking(T) = Backtracking(T; expand = true)
standard_fixed_step(T) = Static(T(1e-3))

"""
    STANDARD_COLUMNS

The nine columns of the standard test set, all with the default retraction. `Newton` runs on the
problems on a `Vector` only.
"""
const STANDARD_COLUMNS = (
    StandardColumn(
        "GradientMethod Backtracking", GradientMethod(), expanding_backtracking, 200, false),
    StandardColumn("BFGS Backtracking", BFGS(), expanding_backtracking, 200, false),
    StandardColumn("DFP Backtracking", DFP(), expanding_backtracking, 200, false),
    StandardColumn("LBFGS Backtracking", LBFGS(), expanding_backtracking, 200, false),
    StandardColumn("BFGS StrongWolfe", BFGS(), T -> StrongWolfe(T), 200, false),
    StandardColumn("BFGS Bisection", BFGS(), T -> Bisection(T), 200, false),
    StandardColumn(
        "MomentumMethod Static", MomentumMethod(), standard_fixed_step, 1000, false),
    StandardColumn("Adam Static", Adam(), standard_fixed_step, 1000, false),
    StandardColumn("Newton default", Newton(), T -> nothing, 200, true)
)

standard_column(name) = only(filter(c -> c.name == name, STANDARD_COLUMNS))

"""
    CountedObjective(f)

An objective on the flat storage of an iterate that counts its calls: `primal` for a call with
floating-point numbers, `repeated` for those of them at a point that an earlier call had, compared
entry by entry, and `dual` for a call with dual numbers, which counts nowhere else.

The field `f` is typed `Function`, so that all problems share one type and the solver is compiled
once per kind of iterate and not once per problem. A solve reuses its buffers, so a point is kept as a
copy of its entries.
"""
mutable struct CountedObjective <: Function
    f::Function
    primal::Int
    repeated::Int
    dual::Int
    seen::Set{Vector{Float64}}
end

CountedObjective(f) = CountedObjective(f, 0, 0, 0, Set{Vector{Float64}}())

function (c::CountedObjective)(x)
    v = flat_storage(x)
    if eltype(v) <: AbstractFloat
        c.primal += 1
        # the sum turns a negative zero into a positive one, which the set would tell apart
        point = Float64.(v) .+ 0.0
        point in c.seen ? (c.repeated += 1) : push!(c.seen, point)
    else
        c.dual += 1
    end
    c.f(v)
end

"""
    CountedGradient(g)

A gradient `∇F!(h, v)` on flat vectors that counts its calls.
"""
mutable struct CountedGradient <: Function
    g::Function
    calls::Int
end

CountedGradient(g) = CountedGradient(g, 0)

function (c::CountedGradient)(h, v)
    c.calls += 1
    copyto!(h, c.g(v))
end

"""
    StandardCell

One row of the reference table: the outcome and the cost of one solve.

- `code` is the first of `ERROR`, `G`, `F`, `X`, `MAXITERS` and `STOPPED` that holds: an exception,
  the gradient test, the test on the change of the objective, the test on the change of the iterate,
  the iteration cap, or none of them, which is a stop at a non-finite value.
- `solved` says whether the objective is within `√eps(T) · fscale` of the minimum, whatever `code` is.
- `f_evals`, `f_repeated`, `f_dual` and `g_evals` count the calls of the objective, those at a repeated
  point, those with dual numbers, and the calls of the gradient.
- `ferror` is `(f(x) − fmin) / fscale`, `gnorm` the norm of the Riemannian gradient, and `heldout` the
  held-out error of `network`, `missing` for every other problem. The comparison reads none of them.
- `unstable` marks a cell whose outcome a perturbed run changes, see [`moved`](@ref), and
  `perturbed_solved` says whether all its perturbed runs are `solved`.
- `platform` is set by hand for a cell that differs on another machine, with a `comment`.
"""
Base.@kwdef struct StandardCell
    problem::String
    column::String
    eltype::String
    code::String
    solved::Bool = false
    iterations::Int = 0
    f_evals::Int = 0
    f_repeated::Int = 0
    f_dual::Int = 0
    g_evals::Int = 0
    ferror::Float64 = NaN
    gnorm::Float64 = NaN
    heldout::Union{Float64, Missing} = missing
    unstable::Bool = false
    perturbed_solved::Bool = solved
    platform::Bool = false
    comment::String = ""
end

const STANDARD_HEADER = join(fieldnames(StandardCell), ",")

# The cell `c` with the named fields replaced.
function with_fields(c::StandardCell; kw...)
    StandardCell(; NamedTuple(n => getfield(c, n) for n in fieldnames(StandardCell))..., kw...)
end

cell_key(c::StandardCell) = (c.problem, c.column, c.eltype)

is_converged_code(code) = code in ("G", "F", "X")

"""
    run_cell(p, column, T; raw = p.raw(T))

Solve the problem `p` with `column` in the element type `T` from the start `p.point(raw)`, and return
the cell. A solve that throws gives the code `ERROR` with the name of the exception as its comment; an
`InterruptException` is rethrown, so that Ctrl-C stops a run.

The global generator is seeded before the solve, because a `GlobalSection` completes its frame from it.
"""
function run_cell(p::StandardProblem, column::StandardColumn, ::Type{T}; raw = p.raw(T)) where {T}
    F, G = CountedObjective(p.f(T)), CountedGradient(p.g(T))
    function cell(code; kw...)
        StandardCell(; problem = p.name, column = column.name, eltype = string(T), code,
            f_evals = F.primal, f_repeated = F.repeated, f_dual = F.dual, g_evals = G.calls, kw...)
    end
    try
        seed!(1234)
        x = p.point(copy(raw))
        opt = Optimizer(x, F; ∇F! = G, algorithm = column.algorithm,
            linesearch = column.linesearch(T), max_iterations = column.max_iterations,
            warn_iterations = 0, verbosity = 0)
        state = OptimizerState(column.algorithm, x)
        s = status(solve!(x, state, opt))
        iterations = iteration_number(state)
        code = s.g_converged ? "G" :
               s.f_converged ? "F" :
               s.x_converged ? "X" :
               iterations == column.max_iterations ? "MAXITERS" : "STOPPED"
        v = flat_storage(x)
        # `p.f(T)` and not `F`: this evaluation is the runner's, not the solve's
        fx = p.f(T)(v)
        fscale = p.fscale(T)
        solved = isfinite(fx) && fx - p.fmin(T) ≤ sqrt(eps(T)) * fscale
        return cell(code; solved, iterations, ferror = (fx - p.fmin(T)) / fscale,
            gnorm = g_residual(s), heldout = p.heldout === nothing ? missing : p.heldout(v),
            comment = is_converged_code(code) && !solved ? p.remark(v) : "")
    catch e
        e isa InterruptException && rethrow()
        return cell("ERROR"; comment = string(nameof(typeof(e))))
    end
end

"""
    perturb(v, seed)

The flat start `v` with each entry moved by one unit in the last place, up or down by a sign drawn
from `Xoshiro(seed)`. A zero entry has no last place that a solve could see, and moves by `eps(T)`, one
unit in the last place of 1.
"""
function perturb(v::AbstractVector{T}, seed) where {T}
    rng = Xoshiro(seed)
    map(v) do a
        up = rand(rng, Bool)
        iszero(a) ? (up ? eps(T) : -eps(T)) : up ? nextfloat(a) : prevfloat(a)
    end
end

"""
    perturbed_runs(p, column, T)

The eight perturbed runs of a cell: from the start moved by [`perturb`](@ref) with the seeds 1 to 8,
on a manifold before the orthonormalisation.
"""
function perturbed_runs(p::StandardProblem, column::StandardColumn, ::Type{T}) where {T}
    [run_cell(p, column, T; raw = perturb(p.raw(T), seed)) for seed in 1:8]
end

"""
    moved(c, c′)

Whether the run `c′` of a cell departs from the run `c`: another code, another `solved`, or an
iteration count that differs by more than one.
"""
function moved(c::StandardCell, c′::StandardCell)
    c.code != c′.code || c.solved != c′.solved || abs(c.iterations - c′.iterations) > 1
end

# The cell `c` with the two fields that its perturbed runs decide.
function mark(c::StandardCell, runs)
    with_fields(c; unstable = any(r -> moved(c, r), runs),
        perturbed_solved = all(r -> r.solved, runs))
end

"""
    run_standard_cells(; problems, columns, eltypes, marked = false)

Run every problem × column × element type, the columns with `vector_only` on the problems on a
`Vector` only, and return the cells. With `marked = true`, each cell also runs its
[`perturbed_runs`](@ref) and carries their two fields.
"""
function run_standard_cells(; problems = STANDARD_PROBLEMS, columns = STANDARD_COLUMNS,
        eltypes = REAL_ELTYPES, marked = false)
    cells = StandardCell[]
    for p in problems, T in eltypes, column in columns
        column.vector_only && !(p.x₀(T) isa Vector) && continue
        c = run_cell(p, column, T)
        push!(cells, marked ? mark(c, perturbed_runs(p, column, T)) : c)
    end
    cells
end

table_entry(a) = string(a)
table_entry(a::Float64) = string(round(a; sigdigits = 4))
table_entry(::Missing) = ""

"""
    write_table(io, cells)

Write the header and one line per cell. The measured errors are rounded to four significant digits. A
comment holds no line break.
"""
function write_table(io::IO, cells)
    println(io, STANDARD_HEADER)
    for c in cells
        println(io, join((table_entry(getfield(c, n)) for n in fieldnames(StandardCell)), ","))
    end
end

parse_entry(::Type{String}, s) = String(s)
parse_entry(::Type{T}, s) where {T} = parse(T, s)
parse_entry(::Type{Union{Float64, Missing}}, s) = isempty(s) ? missing : parse(Float64, s)

"""
    read_table(io)
    read_table(path)

Read a table that [`write_table`](@ref) wrote. The comment is the last field, so it may hold commas.
"""
function read_table(io::IO)
    lines = readlines(io)
    first(lines) == STANDARD_HEADER ||
        throw(ArgumentError("the header is not that of the reference table: $(first(lines))"))
    types = fieldtypes(StandardCell)
    map(lines[2:end]) do line
        StandardCell(map(parse_entry, types, split(line, ","; limit = length(types)))...)
    end
end
read_table(path::AbstractString) = open(read_table, path)

# The mean evaluations of one iteration of the cell `r`, rounded up. The start counts as an iteration,
# so that the allowance stays below the count of a solve of one iteration.
one_iteration(r::StandardCell, count) = cld(count, r.iterations + 1)

# What differs in the run `c` from the reference `r`, or an empty string.
function cell_difference(r::StandardCell, c::StandardCell)
    if r.unstable || r.platform
        c.code == "ERROR" && return "code ERROR, reference $(r.code) (flagged)"
        r.solved && r.perturbed_solved && !c.solved && return "no longer solved (flagged)"
        return ""
    end
    parts = String[]
    c.code == r.code || push!(parts, "code $(c.code), reference $(r.code)")
    c.solved == r.solved || push!(parts, "solved $(c.solved), reference $(r.solved)")
    abs(c.iterations - r.iterations) ≤ 1 ||
        push!(parts, "iterations $(c.iterations), reference $(r.iterations)")
    for n in (:f_evals, :f_repeated, :f_dual, :g_evals)
        a, b = getfield(c, n), getfield(r, n)
        abs(a - b) ≤ one_iteration(r, b) || push!(parts, "$n $a, reference $b")
    end
    join(parts, "; ")
end

"""
    compare_tables(reference, run)

The cells of `run` that differ from `reference`, one line each; empty where the two agree.

A cell without a flag differs where its code, `solved` or a count differs, with an allowance of one
iteration and of the mean evaluations of one iteration. A cell that the reference flags `unstable` or
`platform` differs only where the run has the code `ERROR`, or where the reference and all its
perturbed runs are `solved` and the run is not. A cell that only one of the tables holds differs too.
"""
function compare_tables(reference, run)
    differences = String[]
    ref = Dict(cell_key(c) => c for c in reference)
    got = Set(cell_key(c) for c in run)
    for c in run
        r = get(ref, cell_key(c), nothing)
        difference = r === nothing ? "not in the reference" : cell_difference(r, c)
        isempty(difference) || push!(differences, "$(join(cell_key(c), " ")): $difference")
    end
    for r in reference
        cell_key(r) in got ||
            push!(differences, "$(join(cell_key(r), " ")): not in the run")
    end
    differences
end

"""
    keep_platform(reference, cells)

The `cells`, where each one that `reference` flags `platform` keeps that flag and its comment, which
are set by hand.
"""
function keep_platform(reference, cells)
    ref = Dict(cell_key(c) => c for c in reference)
    map(cells) do c
        r = get(ref, cell_key(c), nothing)
        r === nothing || !r.platform ? c :
        with_fields(c; platform = true, comment = r.comment)
    end
end

"""
    print_summary(io, cells)

Print, for each column and element type, the number of cells that are solved, that converge away from
the minimum, and that use up their iterations; then each cell with a converged code and
`solved = false` under a heading of its own.
"""
function print_summary(io::IO, cells)
    println(io, "Standard test set, cells per column: solved / converged but not solved / MAXITERS")
    for column in unique(c.column for c in cells), T in unique(c.eltype for c in cells)

        group = filter(c -> c.column == column && c.eltype == T, cells)
        println(
            io, "  ", rpad(column, 28), rpad(T, 8), " ", count(c -> c.solved, group), " / ",
            count(c -> is_converged_code(c.code) && !c.solved, group), " / ",
            count(c -> c.code == "MAXITERS", group), " of ", length(group))
    end
    away = filter(c -> is_converged_code(c.code) && !c.solved, cells)
    println(io, "Converged but not solved: ", length(away))
    for c in away
        println(io, "  ", join(cell_key(c), " "), ": code ", c.code, ", ", c.iterations,
            " iterations, ferror ", table_entry(c.ferror),
            isempty(c.comment) ? "" : ", $(c.comment)")
    end
end

"""
    update_reference(io, path; kw...)

Run every cell with its perturbed runs, write the table to `path`, and print to `io` the summary and
each cell that differs from the table that `path` held. The flag `platform` and its comment are carried
over from that table. The keywords are those of [`run_standard_cells`](@ref).
"""
function update_reference(io::IO, path::AbstractString; kw...)
    old = isfile(path) ? read_table(path) : StandardCell[]
    cells = keep_platform(old, run_standard_cells(; marked = true, kw...))
    open(file -> write_table(file, cells), path, "w")
    print_summary(io, cells)
    println(io, "Cells flagged unstable: ",
        count(c -> c.unstable, cells), " of ", length(cells))
    println(io, "Cells flagged platform: ", count(c -> c.platform, cells))
    differences = compare_tables(old, cells)
    println(io, "Cells that differ from the old table: ", length(differences))
    foreach(d -> println(io, "  ", d), differences)
    cells
end
