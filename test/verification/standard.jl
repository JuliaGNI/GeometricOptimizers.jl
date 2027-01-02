# The standard test set: eleven problems with known minimum values × twenty-one columns of a method
# and its line search or least-squares solver × the element types of `REAL_ELTYPES`, compared with
# the reference table `test/verification/standard_reference.csv`.
#
# The table records what the code does, right or wrong. `scripts/standard/update_reference.jl`
# regenerates it, and `scripts/standard/README.md` says what its flags mean and what a pull request
# that changes a cell lists.

using ForwardDiff
using GeometricOptimizers
using LinearAlgebra: I, eigen, norm, svd
using NeuralNetworkParameters: NetworkParameters
using Random: Random, Xoshiro
using SimpleSolvers: Backtracking, Static
using Test

include("../helpers/standard_cells.jl")

@testset "The problems" begin
    @test [p.name for p in STANDARD_PROBLEMS] ==
          [
        "quadratic", "rosenbrock2", "rosenbrock10", "beale", "powell_singular", "offset",
        "network", "rayleigh_stiefel", "procrustes_stiefel", "rayleigh_grassmann", "tree"]
    @testset "$T" for T in REAL_ELTYPES
        for (name, n) in (("quadratic", 10), ("rosenbrock2", 2), ("rosenbrock10", 10),
            ("beale", 2), ("powell_singular", 4), ("offset", 2), ("network", 9))
            x = standard_problem(name).x₀(T)
            @test x isa Vector{T}
            @test length(x) == n
        end
        for (name, M) in (("rayleigh_stiefel", StiefelManifold),
            ("procrustes_stiefel", StiefelManifold), (
            "rayleigh_grassmann", GrassmannManifold))
            x = standard_problem(name).x₀(T)
            @test x isa M{T}
            @test size(x) == (20, 3)
        end
        x = standard_problem("tree").x₀(T)
        @test x isa NetworkParameters
        @test x.Y isa StiefelManifold{T} && size(x.Y) == (20, 3)
        @test x.W isa Matrix{T} && size(x.W) == (8, 3)
        @test x.v isa Vector{T} && length(x.v) == 4
        for p in STANDARD_PROBLEMS
            @test p.fscale(T) isa T
            @test p.fscale(T) == max(1, abs(p.f(T)(flat_storage(p.x₀(T)))))
        end
        @test standard_problem("quadratic").fscale(T) == 1
        @test standard_problem("rosenbrock2").fscale(T) ≈ T(24.2)
    end
end

@testset "The network problem" begin
    p = standard_problem("network")
    @test all(q -> q.residual === nothing && q.heldout === nothing,
        filter(q -> q.name != "network", STANDARD_PROBLEMS))
    @testset "$T" for T in REAL_ELTYPES
        x = p.x₀(T)
        r = p.residual(T)(x)
        @test r isa Vector{T} && length(r) == 21
        @test sum(abs2, r) / 2≈p.f(T)(x) rtol=100*eps(T)
        @test round(p.f(T)(x); digits = 3) == T(13.174)
        # the data are the values of the network at its own parameters, computed in `Float64`
        @test norm(p.residual(T)(T.(NETWORK_TEACHER))) ≤ 100 * eps(T)
        @test p.heldout(x) isa Float64
        @test round(p.heldout(x); digits = 4) == 0.5043
    end
    @test p.heldout(NETWORK_TEACHER) == 0
    @test round(network_heldout(NETWORK_START, NETWORK_TRAINING_POINTS); digits = 4) ==
          0.5164
    @test length(NETWORK_TRAINING_POINTS) == 21
    @test length(NETWORK_HELDOUT_POINTS) == 30
    @test isdisjoint(NETWORK_TRAINING_POINTS, NETWORK_HELDOUT_POINTS)
end

@testset "The minimum values" begin
    # The minimiser of a problem on a matrix is built from the eigenvectors or the singular vectors of
    # that matrix.
    V = eigen(STANDARD_M).vectors[:, 20:-1:18]
    C, B = svd(STANDARD_C), svd(STANDARD_B)
    minimisers = Dict("quadratic" => ones(10), "rosenbrock2" => ones(2),
        "rosenbrock10" => ones(10), "beale" => [3.0, 0.5], "powell_singular" => zeros(4),
        "offset" => ones(2), "network" => NETWORK_TEACHER, "rayleigh_stiefel" => vec(V),
        "procrustes_stiefel" => vec(C.U * C.Vt), "rayleigh_grassmann" => vec(V),
        "tree" => vcat(vec(B.U[:, 1:3]), vec(STANDARD_B' * B.U[:, 1:3]), zeros(4)))
    for p in STANDARD_PROBLEMS
        @testset "$(p.name)" begin
            @test p.f(Float64)(minimisers[p.name])≈p.fmin(Float64) atol=1000 *
                                                                        eps(Float64) *
                                                                        p.fscale(Float64)
            @test all(T -> p.fmin(T) isa T, REAL_ELTYPES)
        end
    end
    @test eigen(STANDARD_M).values ≈ 1:20
    @test C.S ≈ [3, 2, 1]
    @test B.S ≈ 8:-1:1
end

@testset "The gradients" begin
    gradient_error(g, h) = norm(g - h) / norm(h)
    for p in STANDARD_PROBLEMS
        @testset "$(p.name)" begin
            x = flat_storage(p.x₀(Float64))
            for v in (x, x .+ randn(Xoshiro(7), length(x)) ./ 10)
                h = ForwardDiff.gradient(p.f(Float64), v)
                @test gradient_error(p.g(Float64)(v), h) ≤ 1e-12
                # a wrong factor is found
                @test gradient_error(p.g(Float64)(v) ./ 2, h) > 1e-12
            end
        end
    end
end

# Each floating-point literal of the expression `ex` that stands outside a call `T(…)` or `T.(…)`,
# except in the definitions of the data of `network` and of its held-out error.
function float_literals_outside_T(ex, inside = false, found = AbstractFloat[])
    if ex isa AbstractFloat
        inside || push!(found, ex)
    elseif ex isa Expr && !is_network_data(ex)
        inside = inside || (ex.head in (:call, :.) && first(ex.args) === :T)
        foreach(a -> float_literals_outside_T(a, inside, found), ex.args)
    end
    found
end
function is_network_data(ex)
    ex.head in (:(=), :function) || return false
    name = ex.args[1]
    name isa Expr && name.head === :call && return name.args[1] === :network_heldout
    name isa Symbol && startswith(string(name), "NETWORK_")
end

@testset "The element types" begin
    # The checker finds a bare literal, and accepts one inside `T(…)` or in the exempt definitions.
    @test float_literals_outside_T(Meta.parse("f(x) = 1.5 - x")) == [1.5]
    @test isempty(float_literals_outside_T(Meta.parse("f(x) = T(1.5) - T.([0.5, 2])")))
    @test isempty(float_literals_outside_T(Meta.parse("const NETWORK_A = [1.5]")))
    @test float_literals_outside_T(Meta.parse("const A = [1.5]")) == [1.5]
    @test isempty(float_literals_outside_T(Meta.parse("network_heldout(v) = 1.5 * v")))
    @test float_literals_outside_T(Meta.parse("network(v) = 1.5 * v")) == [1.5]

    source = read(joinpath(@__DIR__, "..", "helpers", "standard_problems.jl"), String)
    @test isempty(float_literals_outside_T(Meta.parseall(source)))

    for p in STANDARD_PROBLEMS, T in REAL_ELTYPES

        v = flat_storage(p.x₀(T))
        @test p.f(T)(v) isa T
        @test eltype(p.g(T)(v)) === T
        @test length(p.g(T)(v)) == length(v)
    end
end

@testset "The starts" begin
    for p in STANDARD_PROBLEMS
        @testset "$(p.name)" begin
            for T in REAL_ELTYPES
                Random.seed!(1)
                a = flat_storage(p.x₀(T))
                Random.seed!(2)
                @test flat_storage(p.x₀(T)) == a
            end
            @test p.raw(Float32) == Float32.(p.raw(Float64))
            a, b = flat_storage(p.x₀(Float32)), flat_storage(p.x₀(Float64))
            # on a manifold, `qr` in `Float32` against `qr` in `Float64` of one well-conditioned matrix
            @test norm(a - b) ≤ 100 * eps(Float32) * norm(b)
        end
    end
    for T in REAL_ELTYPES, name in ("rayleigh_stiefel", "rayleigh_grassmann")

        Y = parent(standard_problem(name).x₀(T))
        @test norm(Y' * Y - I) ≤ 100 * eps(T)
    end
end

# A problem on a vector with the objective `f` and the gradient `g` for every element type.
function synthetic_problem(name, start, f, g; fmin = 0)
    StandardProblem(name, T -> T.(start), identity, T -> f, T -> g, T -> T(fmin))
end

const BFGS_COLUMN = StandardColumn("BFGS", BFGS(), T -> Backtracking(T), 200, false)

@testset "The cell runner" begin
    @testset "The counts of $(column.name)" for column in (
        BFGS_COLUMN, standard_column("Newton default"))
        # Counters inside the user's own functions. The solve runs on the first function that the
        # problem builds; the runner evaluates the objective for itself on later ones.
        p = standard_problem("rosenbrock2")
        points, duals, gradients = Vector{Vector{Float64}}[], Ref{Int}[], Ref{Int}[]
        function f(T)
            F, own, dual = p.f(T), Vector{Float64}[], Ref(0)
            push!(points, own)
            push!(duals, dual)
            v -> (eltype(v) <: AbstractFloat ? push!(own, copy(v)) : (dual[] += 1); F(v))
        end
        function g(T)
            G, calls = p.g(T), Ref(0)
            push!(gradients, calls)
            v -> (calls[] += 1; G(v))
        end
        q = StandardProblem("counted", p.raw, p.point, f, g, p.fmin)
        c = run_cell(q, column, Float64)
        own = first(points)
        # one evaluation by the runner at the last iterate and one at the start, and neither counts
        @test length.(points) == [c.f_evals, 1, 1]
        @test c.code == "G" && c.solved
        @test c.iterations > 1
        @test c.f_evals == length(own) > c.iterations
        @test c.f_repeated ==
              count(i -> any(j -> own[j] == own[i], 1:(i - 1)), eachindex(own))
        @test c.f_dual == first(duals)[]
        @test (c.f_dual > 0) == (column.name == "Newton default")
        @test c.g_evals == first(gradients)[] > c.iterations
        @test (c.problem, c.column, c.eltype) == ("counted", column.name, "Float64")
        @test ismissing(c.heldout)
        # the counting wrappers do not change the solve
        r = run_cell(p, column, Float64)
        @test (r.code, r.iterations, r.f_evals) == (c.code, c.iterations, c.f_evals)
    end

    @testset "Repeated points" begin
        F = CountedObjective(sum)
        v = [0.0, 1.0]
        F(v)
        v[2] = 2
        F(v)          # the same buffer with another entry is another point
        @test (F.primal, F.repeated, F.dual) == (2, 0, 0)
        F([-0.0, 2.0])  # a negative zero is equal to a positive one
        @test (F.primal, F.repeated, F.dual) == (3, 1, 0)
        F(ForwardDiff.Dual.([0.0, 1.0], 1.0))
        @test (F.primal, F.repeated, F.dual) == (3, 1, 1)

        R = CountedResidual(v -> 2 .* v)
        res = zeros(2)
        ps = NetworkParameters((θ = [0.0, 1.0],))
        R(res, ps, nothing)
        @test res == [0.0, 2.0]
        ps.θ[2] = 2.0
        R(res, ps, nothing)
        @test (R.primal, R.repeated, R.dual) == (2, 0, 0)
        R(res, NetworkParameters((θ = [-0.0, 2.0],)), nothing)
        @test (R.primal, R.repeated, R.dual) == (3, 1, 0)
        dres = similar(ForwardDiff.Dual.([0.0, 1.0], 1.0))
        R(dres, NetworkParameters((θ = ForwardDiff.Dual.([0.0, 1.0], 1.0),)), nothing)
        @test (R.primal, R.repeated, R.dual) == (3, 1, 1)
    end

    @testset "The LevenbergMarquardt residual_only column" begin
        lm_col = standard_column("LevenbergMarquardt")
        @test lm_col.residual_only
        @test !lm_col.vector_only
        @test lm_col.max_iterations == 200
        # Skips problems with `residual === nothing`
        only_lm = run_standard_cells(;
            problems = (standard_problem("quadratic"), standard_problem("network")),
            columns = (lm_col,), eltypes = REAL_ELTYPES)
        @test length(only_lm) == 2
        @test all(c -> c.problem == "network" && c.column == "LevenbergMarquardt", only_lm)
        for c in only_lm
            @test c.code == "G"
            @test c.solved
            @test c.iterations <= 200
            @test c.f_evals > 0
            @test c.f_repeated == 0
            @test c.f_dual > 0
            @test c.g_evals == 0
            @test !ismissing(c.heldout)
        end
    end

    @testset "A false report of convergence" begin
        # the minimum is 1, and the problem states 0
        p = synthetic_problem("false_minimum", [1.0, 2.0], v -> sum(abs2, v) / 2 + 1, copy)
        for T in REAL_ELTYPES
            c = run_cell(p, BFGS_COLUMN, T)
            @test is_converged_code(c.code)
            @test !c.solved
            @test c.ferror≈1 / 3.5 rtol=sqrt(eps(T))
            heading, line = split(sprint(print_summary, [c]), '\n')[(end - 2):(end - 1)]
            @test heading == "Converged but not solved: 1"
            @test startswith(line, "  false_minimum BFGS $T: code $(c.code)")
        end
    end

    @testset "The tolerance of solved" begin
        # The solve starts at the minimiser of value 0, and `fmin` moves around the tolerance on
        # both sides.
        for T in REAL_ELTYPES, (factor, solved) in ((1 // 2, true), (2, false)),
            sign in (-1, 1)
            p = synthetic_problem("tolerance", [0.0], v -> sum(abs2, v) / 2, copy;
                fmin = sign * factor * sqrt(eps(T)))
            @test run_cell(p, BFGS_COLUMN, T).solved == solved
        end
        # The objective at the start is 4, so the tolerance is 4 √eps.
        for (factor, solved) in ((3, true), (5, false)), sign in (-1, 1)

            p = synthetic_problem("scaled_tolerance", [2.0], v -> sum(abs2, v), v -> 2 * v;
                fmin = sign * factor * sqrt(eps()))
            @test run_cell(p, BFGS_COLUMN, Float64).solved == solved
        end
    end

    @testset "The codes" begin
        @test filter(is_converged_code, ["ERROR", "G", "F", "X", "MAXITERS", "STOPPED"]) ==
              ["G", "F", "X"]
        half = synthetic_problem("half", [1.0, 2.0], v -> sum(abs2, v) / 2, copy)
        @test run_cell(half, BFGS_COLUMN, Float64).code == "G"
        fixed(α, n) = StandardColumn("fixed", GradientMethod(), T -> Static(T(α)), n, false)
        c = run_cell(half, fixed(1e-3, 3), Float64)
        @test (c.code, c.iterations, c.solved) == ("MAXITERS", 3, false)
        # A solve that converges in its last iteration has the code of its convergence.
        c = run_cell(half, StandardColumn("one", BFGS(), T -> Backtracking(T), 1, false), Float64)
        @test (c.code, c.iterations) == ("G", 1)
        # An objective of value about 1e8 whose change per step is below its last place.
        flat = synthetic_problem("flat", [1.0], v -> v[1] + 1e8, v -> ones(1))
        @test run_cell(flat, fixed(1e-10, 50), Float64).code == "F"
        # A step of two units in the last place on a slope of 1e6 changes the objective by 4e-10.
        steep = synthetic_problem("steep", [1.0], v -> 1 + 1e6 * (v[1] - 1), v -> [1e6])
        @test run_cell(steep, fixed(2 * eps() / 1e6, 50), Float64).code == "X"
    end

    @testset "The measures at the last iterate" begin
        # The second function that the problem builds is the runner's own, and it sees the last iterate.
        p = standard_problem("network")
        points = Vector{Vector{Float64}}[]
        function f(T)
            F, own = p.f(T), Vector{Float64}[]
            push!(points, own)
            v -> (push!(own, copy(v)); F(v))
        end
        q = StandardProblem("network", p.raw, p.point, f, p.g, p.fmin; heldout = p.heldout)
        for T in REAL_ELTYPES
            empty!(points)
            c = run_cell(q, BFGS_COLUMN, T)
            last_iterate = only(points[2])
            @test c.heldout == network_heldout(last_iterate)
            @test c.heldout != network_heldout(NETWORK_START)
            @test c.gnorm≈norm(p.g(T)(T.(last_iterate))) rtol=sqrt(eps(T))
        end
        # Three steps of 1/1000 along the gradient `v` of a start of norm 5.
        half = synthetic_problem("half", [3.0, 4.0], v -> sum(abs2, v) / 2, copy)
        column = StandardColumn("fixed", GradientMethod(), T -> Static(T(1e-3)), 3, false)
        for T in REAL_ELTYPES
            @test run_cell(half, column, T).gnorm≈5 * 0.999^3 rtol=100 * eps(T)
        end
    end

    @testset "An exception and an interrupt" begin
        failing(e) = synthetic_problem("throws", [1.0], v -> throw(e), v -> 2 * v)
        c = run_cell(failing(DomainError(-1.0)), BFGS_COLUMN, Float64)
        @test (c.code, c.comment, c.solved, c.iterations) ==
              ("ERROR", "DomainError", false, 0)
        @test c.f_evals == 1
        # `@test_throws` with a pattern rethrows an interrupt, so only the type form can hold it
        # ast-grep-ignore: test-throws-bare-type
        @test_throws InterruptException run_cell(
            failing(InterruptException()), BFGS_COLUMN, Float64)
    end

    @testset "Non-finite values" begin
        # With the gradient `v`, one unit step ends at a zero gradient, and the code is `G`; with
        # `3v` it does not.
        always = synthetic_problem("nan", [1.0, 2.0], v -> oftype(v[1], NaN), v -> 3 * v)
        # The first trial of the solve, the unit step along −g from the start, is −2 x₀.
        reached = Ref(0)
        at_unit_step = synthetic_problem("inf", [1.0, 2.0],
            v -> v == [-2, -4] ? (reached[] += 1; oftype(v[1], Inf)) : 3 * sum(abs2, v) / 2,
            v -> 3 * v)
        for T in REAL_ELTYPES
            cells = @test_logs (:error,) match_mode=:any run_standard_cells(;
                problems = (always, at_unit_step, standard_problem("quadratic")),
                columns = (BFGS_COLUMN,), eltypes = (T,))
            @test [c.problem for c in cells] == ["nan", "inf", "quadratic"]
            @test (cells[1].code, cells[1].solved) == ("STOPPED", false)
            @test cells[2].code != "ERROR" && cells[2].solved
            @test cells[3].solved
        end
        @test reached[] ≥ 2
        # `−Inf` is below every minimum value and solves nothing
        below = synthetic_problem("below", [1.0, 2.0], v -> oftype(v[1], -Inf), v -> 3 * v)
        c = @test_logs (:error,) match_mode=:any run_cell(below, BFGS_COLUMN, Float64)
        @test (c.code, c.solved) == ("STOPPED", false)
    end

    @testset "The global generator" begin
        # The path of `Adam` on a manifold depends on the section, which the generator completes.
        p, column = standard_problem("rayleigh_stiefel"), standard_column("Adam Static")
        function error_after(seed)
            Random.seed!(seed)
            run_cell(p, column, Float64).ferror
        end
        @test error_after(1) == error_after(2)
    end

    @testset "The comment of a second local minimum" begin
        p = standard_problem("rosenbrock10")
        # A Newton iteration on the gradient from near the second minimum of the chained function.
        x = [-0.993; 0.997; 0.998; 0.999; 0.999; 0.999; 0.998; 0.997; 0.994; 0.988]
        for _ in 1:20
            x -= ForwardDiff.hessian(p.f(Float64), x) \ p.g(Float64)(x)
        end
        @test norm(p.g(Float64)(x)) < 1e-10
        @test p.f(Float64)(x)≈3.99 atol=0.01
        at_second = StandardProblem("rosenbrock10", T -> T.(x), identity, p.f, p.g, p.fmin;
            remark = p.remark)
        c = run_cell(at_second, BFGS_COLUMN, Float64)
        @test is_converged_code(c.code) && !c.solved
        @test c.comment == "second local minimum near x₁ = −0.993"
        @test isempty(p.remark(ones(10)))
    end
end

# The one run of the whole set that the testsets below read.
const CELLS = run_standard_cells()
const REFERENCE = read_table(STANDARD_REFERENCE)

@testset "The table" begin
    @test [(c.name, c.max_iterations, c.vector_only, c.residual_only)
           for c in STANDARD_COLUMNS] == [
        ("GradientMethod Backtracking", 200, false, false),
        ("BFGS Backtracking", 200, false, false),
        ("DFP Backtracking", 200, false, false),
        ("LBFGS Backtracking", 200, false, false),
        ("BFGS StrongWolfe", 200, false, false),
        ("BFGS Bisection", 200, false, false),
        ("MomentumMethod Static", 1000, false, false),
        ("Adam Static", 1000, false, false),
        ("Newton default", 200, true, false),
        ("GradientMethod core", 200, false, false),
        ("GradientMethod core Backtracking", 200, false, false),
        ("MomentumMethod core Static", 1000, false, false),
        ("Adam core Static", 1000, false, false),
        ("BFGS core", 200, false, false),
        ("DFP core", 200, false, false),
        ("LBFGS core", 200, false, false),
        ("Newton core", 200, true, false),
        ("Newton core spectral", 200, true, false),
        ("RiemannianTrustRegion core", 200, false, false),
        ("BarzilaiBorwein core", 200, false, false),
        ("LevenbergMarquardt", 200, false, true)]
    for T in REAL_ELTYPES
        for name in ("GradientMethod", "BFGS", "DFP", "LBFGS")
            ls = standard_column("$name Backtracking").linesearch(T)
            @test ls isa Backtracking{T} && ls.expand
        end
        for name in ("MomentumMethod", "Adam")
            @test standard_column("$name Static").linesearch(T) === Static(T(1e-3))
        end
    end
    for cells in (CELLS, REFERENCE)
        @test length(cells) == (11 * 17 + 7 * 3 + 1) * 2 == 418
        core = filter(c -> occursin(" core", c.column), cells)
        @test length(core) == (11 * 9 + 7 * 2) * 2 == 226
        @test count(c -> c.column == "BarzilaiBorwein core", cells) == 11 * 2
        trust = filter(c -> c.column == "RiemannianTrustRegion core", cells)
        @test length(trust) == 11 * 2
        # on the manifolds and the parameter trees
        @test count(c -> c.code == "G" && c.solved,
            filter(c -> !(standard_problem(c.problem).x₀(Float64) isa Vector), trust)) ==
              4 * 2
        @test all(c -> c.f_repeated == 0, core)
        # a success away from the minimum value says that the gradient test holds there
        @test all(core) do c
            c.code != "G" || c.solved || !isempty(c.comment) ||
                begin
                    T = c.eltype == "Float32" ? Float32 : Float64
                    p = standard_problem(c.problem)
                    c.gnorm ≤ sqrt(eps(T)) * norm(p.g(T)(flat_storage(p.x₀(T))))
                end
        end
        lm = filter(c -> c.column == "LevenbergMarquardt", cells)
        @test length(lm) == 2
        @test all(
            c -> c.problem == "network" && c.code == "G" && c.solved &&
                 c.iterations <= 200 && c.f_repeated == 0 && c.g_evals == 0,
            lm)
        @test allunique(cell_key.(cells))
        @test !any(c -> c.code == "ERROR", cells)
        @test count(c -> !ismissing(c.heldout), cells) == 42
        @test all(c -> ismissing(c.heldout) == (c.problem != "network"), cells)
        # `StrongWolfe` can try two step lengths near the round-off floor that round to one point
        @test [cell_key(c)
               for c in cells
               if c.f_repeated != 0 && c.column != "BFGS StrongWolfe"] == []
        @test [cell_key(c)
               for c in cells
               if endswith(c.column, r"Backtracking|Static") &&
            c.g_evals != c.iterations + 1] == []
    end
    @test compare_tables(REFERENCE, CELLS) == String[]
end

@testset "Reading and writing" begin
    cells = [
        StandardCell(; problem = "a", column = "b", eltype = "Float32", code = "G",
            solved = true, iterations = 3, f_evals = 4, f_repeated = 1, f_dual = 2, g_evals = 5,
            ferror = 0.125, gnorm = 1e-9, unstable = true, perturbed_solved = false,
            platform = true, comment = "commas, and = signs"),
        StandardCell(; problem = "network", column = "b", eltype = "Float64", code = "X",
            ferror = -0.5, gnorm = 2.0, heldout = 0.25, unstable_counts = true)]
    text = sprint(write_table, cells)
    @test isequal(
        [getfield(c, n) for c in read_table(IOBuffer(text)), n in fieldnames(StandardCell)],
        [getfield(c, n) for c in cells, n in fieldnames(StandardCell)])
    @test first(split(text, '\n')) == STANDARD_HEADER
    @test table_entry(2 / 3) == "0.6667"
    # `round(a; sigdigits = 4)` can leave a tail of digits at a small value
    @test table_entry(2.819e-23) == "2.819e-23"
    @test table_entry.([NaN, Inf, -Inf]) == ["NaN", "Inf", "-Inf"]
    @test_throws r"^ArgumentError: the header is not that" read_table(IOBuffer("a,b\n"))
    @test_throws r"^ArgumentError: the header is not that" read_table(IOBuffer(""))
end

@testset "The comparison" begin
    replaced(cells, i, c) = [j == i ? c : cells[j] for j in eachindex(cells)]
    reports(difference, c) = startswith(difference, join(cell_key(c), " ") * ":")
    @test compare_tables(REFERENCE, REFERENCE) == String[]
    unflagged = findall(c -> !c.unstable && !c.unstable_counts && !c.platform, REFERENCE)
    @test length(unflagged) > 95
    for i in unflagged
        c = REFERENCE[i]
        other = c.code == "G" ? "F" : "G"
        for changed in (with_fields(c; code = other), with_fields(c; f_evals = 2 *
                                                                               c.f_evals))
            @test reports(only(compare_tables(REFERENCE, replaced(REFERENCE, i, changed))), c)
        end
    end
    c = REFERENCE[1]
    @test reports(only(compare_tables(REFERENCE, REFERENCE[2:end])), c)
    @test reports(only(compare_tables(REFERENCE[2:end], REFERENCE)), c)

    cell(; kw...) = StandardCell(;
        problem = "p", column = "c", eltype = "Float64", code = "G",
        solved = true, iterations = 9, f_evals = 41, f_repeated = 20, f_dual = 10,
        g_evals = 19, ferror = 0.0, gnorm = 0.0, kw...)
    differs(r, c) = !isempty(compare_tables([r], [c]))
    # One iteration, and the evaluations of one: 41, 20, 10 and 19 over ten give 5, 2, 1 and 2.
    for (field, allowed) in (
        (:iterations, 1), (:f_evals, 5), (:f_repeated, 2), (:f_dual, 1), (:g_evals, 2))
        value = getfield(cell(), field)
        for sign in (-1, 1)
            @test !differs(cell(), cell(; (field => value + sign * allowed,)...))
            @test differs(cell(), cell(; (field => value + sign * (allowed + 1),)...))
        end
    end
    @test differs(cell(), cell(; solved = false))
    @test !differs(cell(), cell(; ferror = 1.0, gnorm = 1.0, heldout = 1.0))
    # A flagged cell differs where the run throws, or where it loses a solution that the reference
    # and all its perturbed runs have.
    for flag in (:unstable, :platform)
        flagged(; kw...) = cell(; flag => true, kw...)
        @test !differs(flagged(), cell(; code = "X", iterations = 50, f_evals = 500))
        @test differs(flagged(), cell(; code = "ERROR"))
        @test differs(flagged(), cell(; solved = false))
        @test !differs(flagged(; perturbed_solved = false), cell(; solved = false))
        @test !differs(flagged(; solved = false, perturbed_solved = true), cell(;
            solved = false))
        # the flag for the counts changes none of this
        both = flagged(; unstable_counts = true)
        @test !differs(both, cell(; code = "X", iterations = 50, f_evals = 500))
        @test differs(both, cell(; code = "ERROR"))
    end
    # A cell flagged for its counts alone differs in everything but the counts.
    counts = cell(; unstable_counts = true)
    @test !differs(
        counts, cell(; f_evals = 4100, f_repeated = 2000, f_dual = 1000, g_evals = 1900))
    @test !differs(counts, cell(; f_evals = 0, f_repeated = 0, f_dual = 0, g_evals = 0))
    @test differs(counts, cell(; code = "F"))
    @test differs(counts, cell(; solved = false))
    for sign in (-1, 1)
        @test !differs(counts, cell(; iterations = 9 + sign))
        @test differs(counts, cell(; iterations = 9 + 2 * sign))
    end
    # A difference names the exception of a run that throws.
    thrown = cell(; code = "ERROR", comment = "DomainError")
    @test only(compare_tables([cell()], [thrown])) ==
          "p c Float64: code ERROR (DomainError), reference G"
    @test only(compare_tables([cell(; unstable = true)], [thrown])) ==
          "p c Float64: code ERROR (DomainError), reference G (flagged)"

    # The exact list names each compared value that differs at all, whatever the flags.
    exact(r, c) = compare_tables([r], [c], exact_difference)
    for flags in ((;), (; unstable = true), (; unstable_counts = true), (; platform = true))
        r = cell(; flags...)
        @test exact(r, cell(; ferror = 1.0, gnorm = 1.0, heldout = 1.0)) == String[]
        @test only(exact(r, cell(; code = "F"))) == "p c Float64: code F, reference G"
        @test only(exact(r, cell(; solved = false))) ==
              "p c Float64: solved false, reference true"
        @test only(exact(r, thrown)) == "p c Float64: code ERROR (DomainError), reference G"
        for field in (:iterations, :f_evals, :f_repeated, :f_dual, :g_evals),
            sign in (-1, 1)

            value = getfield(r, field)
            @test only(exact(r, cell(; (field => value + sign,)...))) ==
                  "p c Float64: $field $(value + sign), reference $value"
        end
    end
end

@testset "The marker" begin
    @testset "The rounding noise, $T" for T in REAL_ELTYPES
        points = [T.(randn(Xoshiro(i), 10)) for i in 1:100]
        # the moves of the values `b` from the exact values `a`: −1, 0 and 1 unit in the last place
        function moves(a, b)
            @test all(zip(a, b)) do (x, y)
                y isa T && y in (prevfloat(x), x, nextfloat(x))
            end
            sign.(b .- a)
        end
        # each move has the share 1/3 to within 1/12, five standard deviations of 800 draws
        shares(m) = all(s -> abs(count(==(s), m) / length(m) - 1 / 3) < 1 / 12, (-1, 0, 1))
        p = standard_problem("rosenbrock10")
        objectives(q) = q.f(T).(points)
        entries(q) = reduce(vcat, q.g(T).(points))
        @test shares(reduce(
            vcat, moves(objectives(p), objectives(noisy(p, seed))) for seed in 1:8))
        @test shares(moves(entries(p), entries(noisy(p, 1))))
        @test objectives(noisy(p, 1)) != objectives(noisy(p, 2))
        @test entries(noisy(p, 1)) != entries(noisy(p, 2))
        # no two of the 64 seeds give the same noise, and none gives the exact values
        for values in (objectives, entries)
            @test allunique([[values(p)]; [values(noisy(p, seed)) for seed in 1:64]])
        end
        # the entries of one gradient move each on its own
        @test any(v -> !allequal(moves(p.g(T)(v), noisy(p, 1).g(T)(v))), points)
        # a second call at an equal point, also of a second function, returns an equal value
        f, g = noisy(p, 1).f(T), noisy(p, 1).g(T)
        for v in points
            @test f(v) === f(copy(v)) === noisy(p, 1).f(T)(v)
            @test g(v) == g(copy(v)) == noisy(p, 1).g(T)(v)
            v[1] = 0
            w = copy(v)
            w[1] = -zero(T)
            @test f(v) === f(w)
        end

        # The values that do not move, or in one direction only.
        listed = [(a, a, a) for a in T[0, -0.0, NaN, Inf, -Inf]]
        push!(listed, (prevfloat(floatmax(T)), floatmax(T), floatmax(T)),
            (-floatmax(T), -floatmax(T), nextfloat(-floatmax(T))),
            (zero(T), nextfloat(zero(T)), nextfloat(zero(T), 2)))
        append!(listed, [(prevfloat(a), a, nextfloat(a)) for a in T[1e-8, 1e8]])
        for (down, a, up) in listed
            @test nudge(a, 0) === down
            @test nudge(a, 1) === a
            @test nudge(a, 2) === up
            q = noisy(
                StandardProblem("constant", T -> zeros(T, 3), identity, T -> (v -> a),
                    T -> (v -> fill(a, 3)), T -> zero(T)),
                1)
            @test Set(q.f(T).(points)) == Set((down, a, up))
            @test Set(reduce(vcat, q.g(T).(points))) == Set((down, a, up))
        end

        # A call with dual numbers is exact.
        p = standard_problem("quadratic")
        q = noisy(p, 1)
        for v in points[1:10]
            @test ForwardDiff.gradient(q.f(T), v) == ForwardDiff.gradient(p.f(T), v)
            @test ForwardDiff.jacobian(q.g(T), v) == ForwardDiff.jacobian(p.g(T), v)
            dual = ForwardDiff.Dual.(v, one(T))
            @test ForwardDiff.value(q.f(T)(dual)) === ForwardDiff.value(p.f(T)(dual))
            @test ForwardDiff.value.(q.g(T)(dual)) == ForwardDiff.value.(p.g(T)(dual))
        end

        # Residual noise on `network`: 1-ULP primal nudges across 64 seeds, reproducible per
        # (point, seed), and exact on dual evaluations.
        pnet = standard_problem("network")
        net_points = [T.(NETWORK_START) .+ T(0.05) .* T.(randn(Xoshiro(300 + i), 9))
                      for i in 1:10]
        res_exact(q) = reduce(vcat, q.residual(T).(net_points))
        @test shares(moves(res_exact(pnet), res_exact(noisy(pnet, 1))))
        @test allunique([[res_exact(pnet)];
                         [res_exact(noisy(pnet, seed)) for seed in 1:64]])
        r1 = noisy(pnet, 1).residual(T)
        for v in net_points
            @test r1(v) == r1(copy(v)) == noisy(pnet, 1).residual(T)(v)
            @test ForwardDiff.jacobian(r1, v) == ForwardDiff.jacobian(pnet.residual(T), v)
            dual = ForwardDiff.Dual.(v, one(T))
            @test ForwardDiff.value.(r1(dual)) == ForwardDiff.value.(pnet.residual(T)(dual))
        end
        @test noisy(p, 1).residual === nothing
    end

    for T in REAL_ELTYPES
        v = T[-1.2, 1, 0, 300]
        w = perturb(v, 1)
        @test w isa Vector{T}
        @test all(abs.(w .- v) .≤ [eps(T(1.2)), eps(T), eps(T), eps(T(300))])
        @test all(w .!= v)
        @test perturb(v, 1) == w
        @test length(unique(perturb(v, seed) for seed in 1:8)) > 4
        @test abs(w[3]) == eps(T)
    end

    # The last bit of the start decides a factor of the gradient, and with it the speed of a
    # fixed-step solve. Each perturbed start has the other last bit.
    function last_bit_gradient(T)
        factor = Ref(0.0)
        function (v)
            iszero(factor[]) &&
                (factor[] = iseven(reinterpret(UInt64, v[1])) ? 1.0 : 0.25)
            factor[] .* v
        end
    end
    p = StandardProblem("last_bit", T -> T[1, 2], identity, T -> (v -> sum(abs2, v) / 2),
        last_bit_gradient, T -> zero(T))
    column = StandardColumn("fixed", GradientMethod(), T -> Static(T(0.5)), 500, false)
    c = run_cell(p, column, Float64)
    # The start runs alone, because a noise run could flag the cell too.
    runs = start_runs(p, column, Float64)
    @test length(runs) == 8
    @test c.solved && all(r -> r.solved, runs)
    @test mark(c, runs).unstable
    @test length(perturbed_runs(p, column, Float64)) == 72
    @test only(run_standard_cells(;
        problems = (p,), columns = (column,), eltypes = (Float64,),
        marked = true)).unstable

    # A cell that only the rounding inside the solve moves. The iterate ignores the raw start, and the
    # second point is exactly half the start unless the gradient there carries noise; the second point
    # decides a factor of every later gradient.
    function second_point_gradient(T)
        factor = Ref(zero(T))
        function (v)
            v == T[1, 2] && return copy(v)
            iszero(factor[]) && (factor[] = v == T[1, 2] ./ 2 ? one(T) : T(1 // 4))
            factor[] .* v
        end
    end
    p = StandardProblem("second_point", T -> T[1, 2], v -> eltype(v)[1, 2],
        T -> (v -> sum(abs2, v) / 2), second_point_gradient, T -> zero(T))
    for T in REAL_ELTYPES
        c = run_cell(p, column, T)
        @test !mark(c, start_runs(p, column, T)).unstable
        @test mark(c, perturbed_runs(p, column, T)).unstable
    end
    # The table is marked with the noise runs too, not with the start runs alone.
    @test only(run_standard_cells(;
        problems = (p,), columns = (column,), eltypes = (Float64,),
        marked = true)).unstable

    # Each start run has its own moved start and the exact functions. Each noise run has its own
    # noise and the unmoved start.
    let p = standard_problem("rosenbrock10"),
        column = standard_column("GradientMethod Backtracking")

        for T in REAL_ELTYPES
            starts = [run_cell(p, column, T; raw = perturb(p.raw(T), seed)) for seed in 1:8]
            noise = [run_cell(noisy(p, seed), column, T) for seed in 1:64]
            @test length(unique(c.gnorm for c in noise)) > 48
            @test start_runs(p, column, T) == starts
            @test noise_runs(p, column, T) == noise
            @test perturbed_runs(p, column, T) == vcat(starts, noise)
        end
    end

    for T in REAL_ELTYPES
        q = standard_problem("quadratic")
        newton = standard_column("Newton default")
        steady = mark(run_cell(q, newton, T), perturbed_runs(q, newton, T))
        @test !steady.unstable && !steady.unstable_counts
        # On a manifold the start moves before the orthonormalisation, so it stays on the manifold.
        r = standard_problem("rayleigh_stiefel")
        Y = parent(r.point(perturb(r.raw(T), 1)))
        @test Y != parent(r.x₀(T))
        @test norm(Y' * Y - I) ≤ 100 * eps(T)
    end

    # The rule: another code, another `solved`, or more than one iteration of difference.
    cell(; kw...) = StandardCell(;
        problem = "p", column = "c", eltype = "Float64", code = "G",
        solved = true, iterations = 9, f_evals = 41, f_repeated = 20, f_dual = 10,
        g_evals = 19, kw...)
    @test !mark(cell(), [cell(), cell(; iterations = 8), cell(; iterations = 10)]).unstable
    for r in (cell(; code = "F"), cell(; solved = false), cell(; iterations = 7),
        cell(; iterations = 11))
        c = mark(cell(), [cell(), r])
        @test c.unstable && !c.unstable_counts
        @test c.perturbed_solved == r.solved
    end
    # Counts: 41, 20, 10 and 19 over the start and nine iterations allow 5, 2, 1 and 2.
    for (field, allowed) in ((:f_evals, 5), (:f_repeated, 2), (:f_dual, 1), (:g_evals, 2)),
        sign in (-1, 1)

        value = getfield(cell(), field)
        at = mark(cell(), [cell(), cell(; (field => value + sign * allowed,)...)])
        beyond = mark(cell(), [cell(), cell(; (field => value + sign * (allowed + 1),)...)])
        @test !at.unstable_counts && beyond.unstable_counts
        @test !at.unstable && !beyond.unstable
    end
    # each flag is set by its own rule
    c = mark(cell(), [cell(; code = "F"), cell(; f_evals = 100)])
    @test c.unstable && c.unstable_counts
end

@testset "The update of the reference" begin
    problems = (standard_problem("quadratic"), standard_problem("beale"))
    columns = (standard_column("Newton default"), BFGS_COLUMN)
    mktempdir() do dir
        path = joinpath(dir, "reference.csv")
        update() = sprint() do io
            update_reference(io, path; problems, columns, eltypes = (Float64,))
        end
        @test occursin("Cells that differ from the old table: 4\n", update())
        first_table = read_table(path)
        @test length(first_table) == 4
        no_difference = "Cells that differ from the old table: 0\n"
        exact_heading = "Cells with any difference, whatever their flags: "
        @test endswith(update(), no_difference * exact_heading * "0\n")

        # One more evaluation is within the allowance, and a flag exempts a cell from the comparison.
        # The exact list holds both cells all the same.
        i = findfirst(c -> !c.unstable && !c.unstable_counts && c.f_evals > 1, first_table)
        j = mod1(i + 1, 4)
        edited = map(eachindex(first_table), first_table) do k, c
            k == i ? with_fields(c; f_evals = c.f_evals + 1) :
            k == j ? with_fields(c; f_evals = c.f_evals + 1, unstable = true) : c
        end
        open(io -> write_table(io, edited), path, "w")
        lines = map(sort([i, j])) do k
            c = first_table[k]
            "  $(join(cell_key(c), " ")): f_evals $(c.f_evals), reference $(c.f_evals + 1)\n"
        end
        @test endswith(update(), no_difference * exact_heading * "2\n" * join(lines))

        # A flag set by hand, on a cell with other values, survives the regeneration.
        i = findfirst(c -> !c.unstable && !c.unstable_counts, first_table)
        by_hand = with_fields(first_table[i]; platform = true, comment = "Ubuntu: F, 7",
            iterations = 100)
        first_table[i] = by_hand
        open(io -> write_table(io, first_table), path, "w")
        log = update()
        @test occursin("Cells flagged platform: 1\n", log)
        @test occursin("Cells that differ from the old table: 0\n", log)
        table = read_table(path)
        @test table[i].platform && table[i].comment == "Ubuntu: F, 7"
        @test table[i].iterations != 100
        @test count(c -> c.platform, table) == 1
        elsewhere = [j == i ? with_fields(c; code = "X", iterations = 50) : c
                     for (j, c) in enumerate(table)]
        @test compare_tables(table, elsewhere) == String[]

        # A cell that differs is printed.
        table[i] = with_fields(table[i]; platform = false, iterations = 100)
        open(io -> write_table(io, table), path, "w")
        log = update()
        @test occursin("Cells that differ from the old table: 1\n", log)
        @test occursin("  $(join(cell_key(table[i]), " ")): iterations", log)

        # Both lists name the exception of a `platform` cell that throws, and the table keeps the
        # comment set by hand.
        throwing = synthetic_problem("throws", [1.0], v -> throw(DomainError(-1.0)), copy)
        by_hand = StandardCell(; problem = "throws", column = "BFGS", eltype = "Float64",
            code = "G", platform = true, comment = "Ubuntu: F, 7")
        open(io -> write_table(io, [by_hand]), path, "w")
        log = sprint() do io
            update_reference(io, path; problems = (throwing,), columns = (BFGS_COLUMN,),
                eltypes = (Float64,))
        end
        thrown = "  throws BFGS Float64: code ERROR (DomainError), reference G"
        @test occursin(
            "Cells that differ from the old table: 1\n$thrown (flagged)\n", log)
        @test occursin(exact_heading * "1\n$thrown; f_evals", log)
        c = only(read_table(path))
        @test c.code == "ERROR" && c.platform && c.comment == "Ubuntu: F, 7"
    end
end
