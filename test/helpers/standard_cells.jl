# The cells of the standard test set: the columns, the counted objective and gradient, the runner of
# one cell, the perturbed runs that mark a cell whose outcome or counts the rounding decides, and the
# reading, writing and comparison of the reference table.
#
# A cell is one problem of `standard_problems.jl` × one column × one element type.
# `test/verification/standard.jl` runs every cell and compares it with the reference table, and
# `scripts/standard/update_reference.jl` runs every cell, marks it, and writes the table.

using GeometricOptimizers
using GeometricOptimizers: GeometricSolvers, g_residual, iteration_number, status
using NeuralNetworkParameters: NetworkParameters, parameterlayout, unflatten!
using Printf: @sprintf
using Random: Xoshiro, seed!
using SimpleSolvers: Backtracking, Bisection, Static, StrongWolfe

include(joinpath(@__DIR__, "standard_problems.jl"))

const STANDARD_REFERENCE = joinpath(@__DIR__, "..", "verification", "standard_reference.csv")

"""
    StandardColumn(name, algorithm, linesearch, max_iterations, vector_only; residual_only = false)

One column of the standard test set. `linesearch(T)` builds the line search in the element type of
the iterate, and gives `nothing` for the default of the method.

An `algorithm` that holds a line search of GeometricSolvers and a `RiemannianTrustRegion` run as an
`OptimizationProblem`, a `GeometricSolvers.NonlinearMethod` runs as a `ParameterLeastSquaresProblem` on
problems with a residual (`residual_only = true`), and every other one runs in an `Optimizer`; see
[`solve_cell`](@ref).
"""
struct StandardColumn{A, L}
    name::String
    algorithm::A
    linesearch::L
    max_iterations::Int
    vector_only::Bool
    residual_only::Bool
end

function StandardColumn(name::String, algorithm::A, linesearch::L,
        max_iterations::Int, vector_only::Bool;
        residual_only::Bool = false) where {A, L}
    StandardColumn{A, L}(name, algorithm, linesearch, max_iterations, vector_only,
        residual_only)
end

expanding_backtracking(T) = Backtracking(T; expand = true)
standard_fixed_step(T) = Static(T(1e-3))

"""
    STANDARD_COLUMNS

The twenty-one columns of the standard test set, all with the default retraction. The three columns of
`Newton` run on the problems on a `Vector` only. The eleven `core` columns solve an `OptimizationProblem`:
`GradientMethod core`, `GradientMethod core Backtracking`, `MomentumMethod core Static`,
`Adam core Static`, `BFGS core`, `DFP core`, `LBFGS core`, `RiemannianTrustRegion core`, with the
products of the Hessian by differences of gradients, and `BarzilaiBorwein core` across all eleven problems
(in the default representation of the method on manifolds and parameter trees), and `Newton core` and
`Newton core spectral`, with a `SpectralModification`, on those on a `Vector`.
`GradientMethod core`, `BFGS core`, `DFP core`, `LBFGS core`, `BarzilaiBorwein core`, and the two of
`Newton` have the default line search of their method.
`LevenbergMarquardt` runs on problems with a residual (`residual_only = true`) through
`ParameterLeastSquaresProblem`.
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
    StandardColumn("Newton default", Newton(), T -> nothing, 200, true),
    StandardColumn("GradientMethod core",
        GeometricOptimizers.core_method(Float64, GradientMethod()), T -> nothing, 200, false),
    StandardColumn("GradientMethod core Backtracking",
        GradientMethod(; linesearch = GeometricSolvers.Backtracking(; expand = true)),
        T -> nothing, 200, false),
    StandardColumn("MomentumMethod core Static",
        MomentumMethod(; linesearch = GeometricSolvers.Static(1e-3)),
        T -> nothing, 1000, false),
    StandardColumn("Adam core Static",
        Adam(; linesearch = GeometricSolvers.Static(1e-3)),
        T -> nothing, 1000, false),
    StandardColumn("BFGS core",
        GeometricOptimizers.core_method(Float64, BFGS()), T -> nothing, 200, false),
    StandardColumn("DFP core",
        GeometricOptimizers.core_method(Float64, DFP()), T -> nothing, 200, false),
    StandardColumn("LBFGS core",
        GeometricOptimizers.core_method(Float64, LBFGS()), T -> nothing, 200, false),
    StandardColumn("Newton core",
        GeometricOptimizers.core_method(Float64, Newton()), T -> nothing, 200, true),
    StandardColumn("Newton core spectral",
        GeometricOptimizers.core_method(
            Float64, Newton(; modification = GeometricOptimizers.SpectralModification())),
        T -> nothing, 200, true),
    StandardColumn(
        "RiemannianTrustRegion core", RiemannianTrustRegion(), T -> nothing, 200, false),
    StandardColumn("BarzilaiBorwein core",
        GeometricOptimizers.core_method(Float64, BarzilaiBorwein()), T -> nothing, 200, false),
    StandardColumn("LevenbergMarquardt",
        GeometricSolvers.GaussNewton(;
            globalization = GeometricSolvers.LevenbergMarquardt()),
        T -> nothing, 200, false; residual_only = true)
)

standard_column(name) = only(filter(c -> c.name == name, STANDARD_COLUMNS))

"""
    CountedObjective(f)

An objective on the flat storage of an iterate that counts its calls: `primal` for a call with
floating-point numbers, `repeated` for those of them at a point that an earlier call had, compared
entry by entry, and `dual` for a call with dual numbers, which counts nowhere else.

A solve reuses its buffers, so a point is kept as a copy of its entries.
"""
mutable struct CountedObjective{F} <: Function
    f::F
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
mutable struct CountedGradient{G} <: Function
    g::G
    calls::Int
end

CountedGradient(g) = CountedGradient(g, 0)

function (c::CountedGradient)(h, v)
    c.calls += 1
    copyto!(h, c.g(v))
end

"""
    CountedResidual(r)

An in-place residual `R!(res, ps, p)` wrapping a flat residual `r(v)` that counts primal, repeated,
and dual residual evaluations, matching [`CountedObjective`](@ref).
"""
mutable struct CountedResidual{R} <: Function
    r::R
    primal::Int
    repeated::Int
    dual::Int
    seen::Set{Vector{Float64}}
end

CountedResidual(r) = CountedResidual(r, 0, 0, 0, Set{Vector{Float64}}())

function (c::CountedResidual)(res, ps, p)
    v = flat_storage(ps)
    if eltype(v) <: AbstractFloat
        c.primal += 1
        point = Float64.(v) .+ 0.0
        point in c.seen ? (c.repeated += 1) : push!(c.seen, point)
    else
        c.dual += 1
    end
    copyto!(res, c.r(v))
    return res
end

"""
    StandardCell

One row of the reference table: the outcome and the cost of one solve.

- `code` is the first of `ERROR`, `G`, `F`, `X`, `MAXITERS` and `STOPPED` that holds: an exception,
  the gradient test, the test on the change of the objective, the test on the change of the iterate,
  the iteration cap, or none of them, which is a stop at a non-finite value. A solve of an
  `OptimizationProblem` or `ParameterLeastSquaresProblem` gives `G` for `SUCCESS` and the name of
  its return code otherwise.
- `solved` says whether the objective is within `√eps(T) · fscale` of the minimum, whatever `code` is.
- `f_evals`, `f_repeated`, `f_dual` and `g_evals` count the calls of the objective (or residual for
  a `ParameterLeastSquaresProblem`), those at a repeated point, those with dual numbers, and the
  calls of the gradient.
- `ferror` is `(f(x) − fmin) / fscale`, `gnorm` the norm of the Riemannian gradient, and `heldout` the
  held-out error of `network`, `missing` for every other problem. The comparison reads none of them.
- `unstable` marks a cell whose outcome a perturbed run changes, see [`moved`](@ref),
  `unstable_counts` one whose evaluation counts a perturbed run changes, see
  [`moved_counts`](@ref), and `perturbed_solved` says whether all its perturbed runs are `solved`.
- `platform` is set by hand, with a `comment`, for a cell that differs on another machine in a value
  that neither other flag exempts.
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
    unstable_counts::Bool = false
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

# `solve_cell` for an `algorithm` that holds a line search of GeometricSolvers, and for a
# `RiemannianTrustRegion`.
function _solve_cell_core(algorithm::OptimizerMethod, column, ::Type{T}, x, F, G) where {T}
    prob = OptimizationProblem((v, p) -> F(v);
        gradient = (h, v, p) -> begin
            G.calls += 1
            _write_flat_gradient!(h, G.g(flat_storage(v)))
        end)
    x, s = solve(prob, x, algorithm; max_iterations = column.max_iterations)
    code = s.code === GeometricOptimizers.SUCCESS ? "G" : string(s.code)
    (; x, code, s.iterations, s.gnorm)
end

"""
    solve_cell(algorithm, column, T, x, F, G)
    solve_cell(algorithm::GeometricSolvers.NonlinearMethod, column, T, x, R, m, g_exact)

Solve from `x`, with the element type `T`, for the counted objective `F` and gradient `G` (or the
counted residual `R` of length `m` and exact gradient `g_exact` for a least-squares method). Return
the solution, and the code, the iterations and the norm of the gradient of the cell.
"""
function solve_cell(algorithm::OptimizerMethod, column, ::Type{T}, x, F, G) where {T}
    if hasfield(typeof(algorithm), :linesearch) &&
       algorithm.linesearch isa GeometricSolvers.LineSearch
        return _solve_cell_core(algorithm, column, T, x, F, G)
    end
    opt = Optimizer(x, F; ∇F! = G, algorithm,
        linesearch = column.linesearch(T), max_iterations = column.max_iterations,
        warn_iterations = 0, verbosity = 0)
    state = OptimizerState(algorithm, x)
    s = status(solve!(x, state, opt))
    iterations = iteration_number(state)
    code = s.g_converged ? "G" :
           s.f_converged ? "F" :
           s.x_converged ? "X" :
           iterations == column.max_iterations ? "MAXITERS" : "STOPPED"
    (; x, code, iterations, gnorm = g_residual(s))
end
function solve_cell(
        algorithm::RiemannianTrustRegion, column, ::Type{T}, x, F, G) where {T}
    _solve_cell_core(algorithm, column, T, x, F, G)
end
_write_flat_gradient!(h::AbstractArray, g_flat) = (copyto!(h, g_flat); nothing)
function _write_flat_gradient!(h::NetworkParameters, g_flat)
    unflatten!(h, parameterlayout(h), g_flat)
    nothing
end
function solve_cell(algorithm::GeometricSolvers.NonlinearMethod, column,
        ::Type{T}, x, R::CountedResidual, m::Int, g_exact) where {T}
    ps₀ = x isa NetworkParameters ? x : NetworkParameters((θ = x,))
    prob = ParameterLeastSquaresProblem(R, m)
    ps, s = solve(prob, ps₀, algorithm; max_iterations = column.max_iterations)
    v = flat_storage(ps)
    code = s.code === GeometricOptimizers.SUCCESS ? "G" : string(s.code)
    (; x = ps, code, iterations = Int(s.iterations), gnorm = Float64(norm(g_exact(v))))
end

"""
    run_cell(p, column, T; raw = p.raw(T))

Solve the problem `p` with `column` in the element type `T` from the start `p.point(raw)`, and return
the cell. A solve that throws gives the code `ERROR` with the name of the exception as its comment; an
`InterruptException` is rethrown, so that Ctrl-C stops a run.

The global generator is seeded before the solve, because a `GlobalSection` completes its frame from it.
"""
function run_cell(p::StandardProblem, column::StandardColumn, ::Type{T}; raw = p.raw(T)) where {T}
    if column.algorithm isa GeometricSolvers.NonlinearMethod
        r_fn = p.residual === nothing ?
               throw(ArgumentError("$(column.name) requires a problem with a residual")) :
               p.residual(T)
        R = CountedResidual(r_fn)
        function lsq_cell(code; kw...)
            StandardCell(;
                problem = p.name, column = column.name, eltype = string(T), code,
                f_evals = R.primal, f_repeated = R.repeated, f_dual = R.dual, g_evals = 0,
                kw...)
        end
        try
            seed!(1234)
            x₀ = p.point(copy(raw))
            m = length(r_fn(flat_storage(x₀)))
            (; x, code, iterations, gnorm) = solve_cell(
                column.algorithm, column, T, x₀, R, m, p.g(T))
            v = flat_storage(x)
            fx = p.f(T)(v)
            fscale = p.fscale(T)
            solved = isfinite(fx) && abs(fx - p.fmin(T)) ≤ sqrt(eps(T)) * fscale
            return lsq_cell(code; solved, iterations, ferror = (fx - p.fmin(T)) / fscale,
                gnorm, heldout = p.heldout === nothing ? missing : p.heldout(v),
                comment = is_converged_code(code) && !solved ? p.remark(v) : "")
        catch e
            e isa InterruptException && rethrow()
            return lsq_cell("ERROR"; comment = string(nameof(typeof(e))))
        end
    end
    F, G = CountedObjective(p.f(T)), CountedGradient(p.g(T))
    function cell(code; kw...)
        StandardCell(; problem = p.name, column = column.name, eltype = string(T), code,
            f_evals = F.primal, f_repeated = F.repeated, f_dual = F.dual, g_evals = G.calls, kw...)
    end
    try
        seed!(1234)
        (; x, code, iterations, gnorm) = solve_cell(
            column.algorithm, column, T, p.point(copy(raw)), F, G)
        v = flat_storage(x)
        # `p.f(T)` and not `F`: this evaluation is the runner's, not the solve's
        fx = p.f(T)(v)
        fscale = p.fscale(T)
        solved = isfinite(fx) && abs(fx - p.fmin(T)) ≤ sqrt(eps(T)) * fscale
        return cell(code; solved, iterations, ferror = (fx - p.fmin(T)) / fscale,
            gnorm, heldout = p.heldout === nothing ? missing : p.heldout(v),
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
    nudge(a, r)

The value `a` moved by one unit in the last place, down for `r = 0` and up for `r = 2`, and `a` itself
for `r = 1`. A value that is zero or not finite, or whose moved value is not finite, stays as it is.
"""
function nudge(a::AbstractFloat, r)
    b = r == 0 ? prevfloat(a) : r == 2 ? nextfloat(a) : a
    # `prevfloat(Inf)` is finite, so `a` itself is tested too
    iszero(a) || !isfinite(a) || !isfinite(b) ? a : b
end

"""
    noisy(p, seed)

The problem `p` with rounding noise: [`nudge`](@ref) moves each value of the objective, each entry
of the gradient, and (where `p.residual !== nothing`) each entry of the residual down, not at all or
up, with equal probability. The move is a function of `seed` and of the point, so a repeated call at
a point returns the same value. A call with dual numbers is exact.
"""
function noisy(p::StandardProblem, seed)
    is_primal(v) = eltype(v) <: AbstractFloat
    # the sum gives a negative zero the hash of a positive one
    point_hash(v, stream) = hash(Float64.(v) .+ 0.0, hash(stream))
    function f(T)
        exact = p.f(T)
        v -> is_primal(v) ? nudge(exact(v), mod(point_hash(v, seed), 3)) : exact(v)
    end
    function g(T)
        exact = p.g(T)
        function (v)
            is_primal(v) || return exact(v)
            # a stream apart from those of the objective, whose seeds are below 1000
            rng = Xoshiro(point_hash(v, seed + 1000))
            map(a -> nudge(a, rand(rng, 0:2)), exact(v))
        end
    end
    residual = p.residual === nothing ? nothing :
               function (T)
        exact = p.residual(T)
        function (v)
            is_primal(v) || return exact(v)
            # a stream apart from those of the objective and the gradient
            rng = Xoshiro(point_hash(v, seed + 2000))
            map(a -> nudge(a, rand(rng, 0:2)), exact(v))
        end
    end
    StandardProblem(p.name, p.raw, p.point, p.x₀, f, g, p.fmin, p.fscale, residual,
        p.heldout, p.remark)
end

# The eight runs of a cell from the start moved by `perturb`, on a manifold before the
# orthonormalisation.
function start_runs(p::StandardProblem, column::StandardColumn, ::Type{T}) where {T}
    [run_cell(p, column, T; raw = perturb(p.raw(T), seed)) for seed in 1:8]
end

# The 64 runs of a cell from its own start with the rounding noise of `noisy`.
function noise_runs(p::StandardProblem, column::StandardColumn, ::Type{T}) where {T}
    [run_cell(noisy(p, seed), column, T) for seed in 1:64]
end

"""
    perturbed_runs(p, column, T)

The 72 perturbed runs of a cell: eight from a start moved by [`perturb`](@ref), and 64 from its own
start with the rounding noise of [`noisy`](@ref) in the objective, the gradient and (where present)
the residual.
"""
function perturbed_runs(p::StandardProblem, column::StandardColumn, ::Type{T}) where {T}
    vcat(start_runs(p, column, T), noise_runs(p, column, T))
end

"""
    moved(c, c′)

Whether the run `c′` of a cell departs from the run `c`: another code, another `solved`, or an
iteration count that differs by more than one.
"""
function moved(c::StandardCell, c′::StandardCell)
    c.code != c′.code || c.solved != c′.solved || abs(c.iterations - c′.iterations) > 1
end

# The mean evaluations of one iteration of the cell `c`, rounded up. The start counts as an iteration,
# so that the allowance stays below the count of a solve of one iteration.
one_iteration(c::StandardCell, count) = cld(count, c.iterations + 1)

"""
    moved_counts(c, c′)

The evaluation counts in which the run `c′` of a cell departs from the run `c`: those that differ by
more than the mean evaluations of one iteration of `c`. The marker and the comparison both use it.
"""
function moved_counts(c::StandardCell, c′::StandardCell)
    filter((:f_evals, :f_repeated, :f_dual, :g_evals)) do n
        count = getfield(c, n)
        abs(getfield(c′, n) - count) > one_iteration(c, count)
    end
end

# The cell `c` with the three fields that its perturbed runs decide.
function mark(c::StandardCell, runs)
    with_fields(c; unstable = any(r -> moved(c, r), runs),
        unstable_counts = any(r -> !isempty(moved_counts(c, r)), runs),
        perturbed_solved = all(r -> r.solved, runs))
end

"""
    run_standard_cells(; problems, columns, eltypes, marked = false)

Run every problem × column × element type, skipping columns with `vector_only` on non-`Vector`
problems and columns with `residual_only` on problems without a residual, and return the cells. With
`marked = true`, each cell also runs its [`perturbed_runs`](@ref) and carries the three fields that
they decide.
"""
function run_standard_cells(; problems = STANDARD_PROBLEMS, columns = STANDARD_COLUMNS,
        eltypes = REAL_ELTYPES, marked = false)
    cells = StandardCell[]
    for p in problems, T in eltypes, column in columns
        column.vector_only && !(p.x₀(T) isa Vector) && continue
        column.residual_only && p.residual === nothing && continue
        c = run_cell(p, column, T)
        push!(cells, marked ? mark(c, perturbed_runs(p, column, T)) : c)
    end
    cells
end

table_entry(a) = string(a)
table_entry(a::Float64) = @sprintf("%.4g", a)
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
    header = isempty(lines) ? "" : first(lines)
    header == STANDARD_HEADER ||
        throw(ArgumentError("the header is not that of the reference table: $header"))
    types = fieldtypes(StandardCell)
    map(lines[2:end]) do line
        StandardCell(map(parse_entry, types, split(line, ","; limit = length(types)))...)
    end
end
read_table(path::AbstractString) = open(read_table, path)

# The code of the cell `c` as a difference prints it, with the name of the exception.
code_text(c::StandardCell) = c.code == "ERROR" ? "ERROR ($(c.comment))" : c.code

# What differs in the run `c` from the reference `r`, or an empty string.
function cell_difference(r::StandardCell, c::StandardCell)
    if r.unstable || r.platform
        c.code == "ERROR" && return "code $(code_text(c)), reference $(r.code) (flagged)"
        r.solved && r.perturbed_solved && !c.solved && return "no longer solved (flagged)"
        return ""
    end
    parts = String[]
    c.code == r.code || push!(parts, "code $(code_text(c)), reference $(r.code)")
    c.solved == r.solved || push!(parts, "solved $(c.solved), reference $(r.solved)")
    abs(c.iterations - r.iterations) ≤ 1 ||
        push!(parts, "iterations $(c.iterations), reference $(r.iterations)")
    if !r.unstable_counts
        for n in moved_counts(r, c)
            push!(parts, "$n $(getfield(c, n)), reference $(getfield(r, n))")
        end
    end
    join(parts, "; ")
end

# Each compared value of the run `c` that differs at all from the reference `r`, whatever the flags of
# `r`, or an empty string.
function exact_difference(r::StandardCell, c::StandardCell)
    parts = String[]
    c.code == r.code || push!(parts, "code $(code_text(c)), reference $(r.code)")
    for n in (:solved, :iterations, :f_evals, :f_repeated, :f_dual, :g_evals)
        a, b = getfield(c, n), getfield(r, n)
        a == b || push!(parts, "$n $a, reference $b")
    end
    join(parts, "; ")
end

"""
    compare_tables(reference, run, difference = cell_difference)

The cells of `run` that differ from `reference`, one line each; empty where the two agree. A cell
that only one of the tables holds differs. `difference(r, c)` says what differs in the run `c` from the
reference `r`: the default follows the flags, as below, and `exact_difference` names every difference
in the code, `solved`, the iterations and the four evaluation counts, whatever the flags.

A cell that the reference flags neither `unstable` nor `platform` differs where its code or `solved`
differs, where its iterations differ by more than one, or, unless the reference flags it
`unstable_counts`, where [`moved_counts`](@ref) names a count. A cell flagged `unstable` or `platform`
differs only where the run has the code `ERROR`, or where the reference and all its perturbed runs are
`solved` and the run is not.
"""
function compare_tables(reference, run, difference = cell_difference)
    differences = String[]
    ref = Dict(cell_key(c) => c for c in reference)
    got = Set(cell_key(c) for c in run)
    for c in run
        r = get(ref, cell_key(c), nothing)
        text = r === nothing ? "not in the reference" : difference(r, c)
        isempty(text) || push!(differences, "$(join(cell_key(c), " ")): $text")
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
            io, "  ", rpad(column, 33), rpad(T, 8), " ", count(c -> c.solved, group), " / ",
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

Run every cell with its perturbed runs, write the table to `path`, and print to `io` the summary, each
cell that differs from the table that `path` held by the rule of [`compare_tables`](@ref), and each
cell with any difference in a compared value, whatever its flags. The flag `platform` and its comment
are carried over from that table. The keywords are those of [`run_standard_cells`](@ref).
"""
function update_reference(io::IO, path::AbstractString; kw...)
    old = isfile(path) ? read_table(path) : StandardCell[]
    # The comparisons read `run`, where the comment of a cell that throws names its exception.
    run = run_standard_cells(; marked = true, kw...)
    cells = keep_platform(old, run)
    open(file -> write_table(file, cells), path, "w")
    print_summary(io, cells)
    println(io, "Cells flagged unstable: ",
        count(c -> c.unstable, cells), " of ", length(cells))
    println(io, "Cells flagged unstable_counts: ", count(c -> c.unstable_counts, cells),
        ", of them not unstable: ", count(c -> c.unstable_counts && !c.unstable, cells))
    println(io, "Cells flagged platform: ", count(c -> c.platform, cells))
    differences = compare_tables(old, run)
    println(io, "Cells that differ from the old table: ", length(differences))
    foreach(d -> println(io, "  ", d), differences)
    exact = compare_tables(old, run, exact_difference)
    println(io, "Cells with any difference, whatever their flags: ", length(exact))
    foreach(d -> println(io, "  ", d), exact)
    cells
end
