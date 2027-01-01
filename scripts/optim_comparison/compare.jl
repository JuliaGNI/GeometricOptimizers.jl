# Solve the problems of the standard test set with GeometricOptimizers and with Optim, and write one
# row per cell to the file that the argument names. `README.md` says what a row holds.
#
#     julia --startup-file=no --project=scripts/optim_comparison -e 'using Pkg; Pkg.instantiate()'
#     julia --startup-file=no --project=scripts/optim_comparison \
#         scripts/optim_comparison/compare.jl comparison.csv

using LinearAlgebra: BLAS
# both packages export `BFGS` and `LBFGS`
using Optim: Optim

include(joinpath(@__DIR__, "record.jl"))

optim_manifold(::AbstractVector) = Optim.Flat()
optim_manifold(::Manifold) = Optim.Stiefel()
function optim_manifold(x::NetworkParameters)
    Optim.ProductManifold(
        Optim.Stiefel(), Optim.Flat(), size(x.Y), (length(x.W) + length(x.v),))
end

optim_manifold_name(::AbstractVector) = "Flat"
optim_manifold_name(::StiefelManifold) = "Stiefel"
optim_manifold_name(::GrassmannManifold) = "Stiefel (Optim has no Grassmann manifold)"
optim_manifold_name(::NetworkParameters) = "Stiefel x Flat"

# The iterate of Optim: the matrix of a manifold point, and the flat vector of any other iterate.
optim_start(x::Manifold) = Matrix(parent(x))
optim_start(x) = Vector(flat_storage(x))

function optim_method(name, method)
    function run(x₀, f, g!, target, max_iterations)
        # Every tolerance is 0, so the callback is the only test on the size of the gradient.
        options = Optim.Options(; x_abstol = 0, x_reltol = 0, f_abstol = 0, f_reltol = 0,
            g_abstol = 0, iterations = max_iterations, show_warnings = false,
            callback = state -> norm(state.g_x) ≤ target)
        r = Optim.optimize(x -> f(vec(x)), (h, x) -> g!(vec(h), vec(x)), optim_start(x₀),
            method(; manifold = optim_manifold(x₀)), options)
        (; v = vec(Optim.minimizer(r)), code = string(r.termination_code),
            iterations = Optim.iterations(r), reported = nothing)
    end
    linesearch = string(nameof(typeof(method().linesearch!)))
    ComparedMethod("Optim", name, linesearch, optim_manifold_name, run)
end

const OPTIM_METHODS = (optim_method("GradientDescent", Optim.GradientDescent),
    optim_method("ConjugateGradient", Optim.ConjugateGradient),
    optim_method("BFGS", Optim.BFGS),
    optim_method("LBFGS", Optim.LBFGS))

function record_head()
    root = joinpath(@__DIR__, "..", "..")
    commit = readchomp(`git -C $root rev-parse HEAD`)
    # an untracked file, such as the record of an earlier run, is no change of the code
    changed = !isempty(readchomp(`git -C $root status --porcelain --untracked-files=no`))
    factors(T) = "$(join(target_factors(T), ", ")) in $T"
    [
        "Julia $VERSION, GeometricOptimizers $(pkgversion(GeometricOptimizers)), " *
        "GeometricSolvers $(pkgversion(GeometricSolvers)), Optim $(pkgversion(Optim)), " *
        "LineSearches $(pkgversion(Optim.LineSearches))",
        "commit $commit$(changed ? " with uncommitted changes" : "")",
        "machine $(Sys.cpu_info()[1].model), $(Sys.MACHINE), $(Threads.nthreads()) Julia " *
        "threads, $(BLAS.get_num_threads()) BLAS threads",
        "target: tau times the measure at the start, tau = $(factors(Float32)) and " *
        "$(factors(Float64)); at most $COMPARISON_MAX_ITERATIONS iterations",
        "stop test of GeometricOptimizers: g_abstol = target, g_reltol = 0, in its canonical norm",
        "stop test of Optim: a callback on the 2-norm of state.g_x; x_abstol = x_reltol = " *
        "f_abstol = f_reltol = g_abstol = 0",
        "time: the smallest of $COMPARISON_TIMED_RUNS solves in seconds, after a discarded one"
    ]
end

function main(args)
    length(args) == 1 || error("usage: compare.jl <output.csv>")
    path = only(args)
    isdir(dirname(abspath(path))) || error("no directory $(dirname(abspath(path)))")
    head = record_head()
    rows = comparison_rows((PACKAGE_METHODS..., OPTIM_METHODS...))
    open(io -> write_record(io, head, rows), path, "w")
    println("Wrote ", length(rows), " rows to ", path)
    print_missed(stdout, rows)
    differ = count(r -> r.comment == COUNTS_DIFFER, rows)
    println("Rows of GeometricOptimizers whose counts differ from the status: ", differ)
    iszero(differ) || exit(1)
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
