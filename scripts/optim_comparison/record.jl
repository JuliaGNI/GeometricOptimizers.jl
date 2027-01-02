# The measure, the cells and the record of the comparison with Optim, and the methods of
# GeometricOptimizers in it. The file is definitions only and does not load Optim, so
# `test/integration/optim_comparison.jl` includes it; `compare.jl` adds the methods of Optim.
#
# A cell is one problem of `test/helpers/standard_problems.jl` × one method × one element type × one
# factor `τ` of the target.

using GeometricOptimizers
using GeometricOptimizers: core_method
using LinearAlgebra: I, norm
using NeuralNetworkParameters: NetworkParameters
using Random: seed!

include(joinpath(@__DIR__, "..", "..", "test", "helpers", "standard_cells.jl"))

const COMPARISON_MAX_ITERATIONS = 1000
const COMPARISON_TIMED_RUNS = 5

# The comment of a cell whose counts differ from those that the package reports.
const COUNTS_DIFFER = "counts differ from the status"

"""
    target_factors(T)

The factors `τ` of the targets in the element type `T`. A target is `τ` times the measure at the start.
"""
target_factors(::Type{Float32}) = (1e-1, 1e-2, 1e-3)
target_factors(::Type{Float64}) = (1e-2, 1e-4, 1e-6, 1e-8)

"""
    frame_size(x)

The size `(n, k)` of the manifold block of an iterate, whose entries are the first `n * k` of
[`flat_storage`](@ref), and `(0, 0)` for a vector.
"""
frame_size(::AbstractVector) = (0, 0)
frame_size(x::Manifold) = size(x)
frame_size(x::NetworkParameters) = size(x.Y)

# The manifold block of the flat vector `v`.
frame_block(v, (n, k)) = reshape(view(v, 1:(n * k)), n, k)

"""
    stationarity_measure(v, g, frame)

The 2-norm of the Euclidean gradient `g` at the flat point `v`, projected on the tangent space: the
manifold block `Y` of the size `frame` with the gradient `G` contributes `G − Y(YᵀG + GᵀY)/2`, and
every entry behind it contributes as it is.
"""
function stationarity_measure(v, g, frame)
    Y, G = frame_block(v, frame), frame_block(g, frame)
    hypot(norm(G - Y * (Y'G + G'Y) / 2), norm(view(g, (length(G) + 1):length(g))))
end

"""
    constraint_drift(v, frame)

The distance `‖YᵀY − I‖` of the manifold block `Y` of the flat point `v` from its constraint, in the
Frobenius norm, and 0 where there is no block.
"""
constraint_drift(v, frame) = (Y = frame_block(v, frame); norm(Y'Y - I))

"""
    ComparedMethod(package, name, linesearch, manifold, solve)

One method of one package. `linesearch` names its line search, and `manifold(x₀)` the manifold on which
it runs from the start `x₀`.

`solve(x₀, f, g!, target, max_iterations)` minimises `f(v)` with the gradient `g!(h, v)`, both functions
of the flat storage, until the norm of the gradient is at most `target`. It returns the flat solution
`v`, the `code` as a string, the `iterations`, and as `reported` the calls of the objective and of the
gradient that the package counted, or `nothing`.
"""
struct ComparedMethod{M, S}
    package::String
    name::String
    linesearch::String
    manifold::M
    solve::S
end

"""
    ComparisonRow

One row of the record, the outcome and the cost of one cell.

- `tau`: the factor `τ` of the target.
- `code`: the code of the package, or `ERROR` for a solve that throws, with the name of the exception as
  the `comment`.
- `reached`: whether `measure` is at most the target, whatever `code` is.
- `f_calls`, `g_calls`, `product_calls`, `preconditioner_calls`: the calls of the objective, its
  gradient, a Hessian-vector product and a preconditioner. No compared method uses the last two.
- `time`: the smallest time of a solve in seconds.
- `measure`, `drift`: [`stationarity_measure`](@ref) and [`constraint_drift`](@ref) at the solution.
"""
Base.@kwdef struct ComparisonRow
    problem::String
    package::String
    method::String
    eltype::String
    tau::Float64
    linesearch::String
    manifold::String
    code::String
    reached::Bool = false
    iterations::Int = 0
    f_calls::Int = 0
    g_calls::Int = 0
    product_calls::Int = 0
    preconditioner_calls::Int = 0
    time::Float64 = NaN
    measure::Float64 = NaN
    drift::Float64 = NaN
    comment::String = ""
end

"""
    comparison_row(p, m, T, τ; clock = time_ns)

Solve the problem `p` with the method `m` in the element type `T` to the target `τ` times the measure at
the start, and return the row. An `InterruptException` is rethrown.

One solve counts the calls. Six more with uncounted functions give the time: the first is discarded, and
the time is the smallest of the others. The global generator is seeded before each solve, because a
`GlobalSection` completes its frame from it. `clock` gives the time in nanoseconds.
"""
function comparison_row(p::StandardProblem, m::ComparedMethod, ::Type{T}, τ;
        clock = time_ns) where {T}
    f, g, x₀ = p.f(T), p.g(T), p.x₀(T)
    frame = frame_size(x₀)
    v₀ = flat_storage(x₀)
    target = T(τ) * stationarity_measure(v₀, g(v₀), frame)
    F, G = CountedObjective(f), CountedGradient(g)
    g!(h, v) = copyto!(h, g(v))
    seeded_start() = (seed!(1234); p.x₀(T))
    function seconds()
        x = seeded_start()
        start = clock()
        m.solve(x, f, g!, target, COMPARISON_MAX_ITERATIONS)
        (clock() - start) / 1e9
    end
    function row(code; kw...)
        ComparisonRow(; problem = p.name, m.package, method = m.name, eltype = string(T),
            tau = τ, m.linesearch, manifold = m.manifold(x₀), code,
            f_calls = F.primal, g_calls = G.calls, kw...)
    end
    try
        s = m.solve(seeded_start(), F, G, target, COMPARISON_MAX_ITERATIONS)
        seconds()    # the discarded run
        time = minimum(seconds() for _ in 1:COMPARISON_TIMED_RUNS)
        measure = stationarity_measure(s.v, g(s.v), frame)
        agree = s.reported === nothing || s.reported == (F.primal, G.calls)
        return row(s.code; reached = measure ≤ target, s.iterations,
            time, measure, drift = constraint_drift(s.v, frame),
            comment = agree ? "" : COUNTS_DIFFER)
    catch e
        e isa InterruptException && rethrow()
        return row("ERROR"; comment = string(nameof(typeof(e))))
    end
end

"""
    comparison_rows(methods; problems = STANDARD_PROBLEMS, eltypes = REAL_ELTYPES)

The rows of every problem × element type × target × method.
"""
function comparison_rows(methods; problems = STANDARD_PROBLEMS, eltypes = REAL_ELTYPES)
    [comparison_row(p, m, T, τ)
     for p in problems for T in eltypes for τ in target_factors(T) for m in methods]
end

"""
    write_record(io, head, rows)

Write each line of `head` as a comment, the names of the columns, and one line per row. No field of a
row holds a comma.
"""
function write_record(io::IO, head, rows)
    foreach(line -> println(io, "# ", line), head)
    println(io, join(fieldnames(ComparisonRow), ","))
    for r in rows
        println(io, join((getfield(r, n) for n in fieldnames(ComparisonRow)), ","))
    end
end

"""
    print_missed(io, rows)

Print the rows with `reached = false`, grouped by the package, the code and the comment.
"""
function print_missed(io::IO, rows)
    missed = filter(r -> !r.reached, rows)
    println(io, "Rows with reached = false: ", length(missed), " of ", length(rows))
    cause(r) = join(filter(!isempty, (r.package, r.code, r.comment)), ", ")
    for c in unique(cause.(missed))
        group = filter(r -> cause(r) == c, missed)
        println(io, c, ": ", length(group))
        for r in group
            println(io, "  ", r.problem, " ", r.method, " ", r.eltype, " tau = ", r.tau,
                ": ", r.iterations, " iterations, measure ", r.measure)
        end
    end
end

## The methods of GeometricOptimizers

manifold_name(::AbstractVector) = "Euclidean"
manifold_name(x::Manifold) = string(nameof(typeof(x)))
manifold_name(x::NetworkParameters) = manifold_name(x.Y) * " x Euclidean"

function _package_gradient!(g::AbstractArray, x, g!, ::Nothing)
    g!(vec(g), flat_storage(x))
    nothing
end
function _package_gradient!(g::NetworkParameters, x, g!, h)
    g!(h, flat_storage(x))
    _write_flat_gradient!(g, h)
end

function package_method(name, method)
    function run(x₀, f, g!, target, max_iterations)
        h = x₀ isa NetworkParameters ? similar(flat_storage(x₀)) : nothing
        prob = OptimizationProblem((x, p) -> f(flat_storage(x));
            gradient = (g, x, p) -> _package_gradient!(g, x, g!, h))
        x, s = solve(prob, x₀, method; g_abstol = target, g_reltol = 0, max_iterations)
        (; v = flat_storage(x), code = string(s.code), s.iterations,
            reported = (s.f_calls, s.g_calls))
    end
    linesearch = string(nameof(typeof(core_method(Float64, method).linesearch)))
    ComparedMethod("GeometricOptimizers", name, linesearch, manifold_name, run)
end

"""
    PACKAGE_METHODS

The methods of the solve core in the comparison, each with its default line search.
"""
const PACKAGE_METHODS = (package_method("GradientMethod", GradientMethod()),
    package_method("MomentumMethod", MomentumMethod()),
    package_method("BFGS", BFGS()),
    package_method("LBFGS", LBFGS()))
