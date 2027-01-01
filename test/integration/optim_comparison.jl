# The measure and the record of `scripts/optim_comparison/`, without Optim: `record.jl` is definitions
# only and does not load it. Solvers written here stand in for a package that throws, reports a false
# success, changes nothing or leaves the manifold, and the cells of GeometricOptimizers run as the
# script runs them.

using LinearAlgebra: norm
using Test

include(joinpath(@__DIR__, "..", "..", "scripts", "optim_comparison", "record.jl"))

# A compared method with the given solver, which gets the arguments that `comparison_row` passes.
stand_in(solver) = ComparedMethod("stand-in", "none", "none", x₀ -> "none", solver)

# The result of a solver that ends at the flat point `v`.
function outcome(v; code = "SUCCESS", iterations = 1, reported = nothing)
    (; v, code, iterations, reported)
end

@testset "the measure is the norm of the projected gradient, $T" for T in REAL_ELTYPES
    # the projection removes the normal component 3
    a = stationarity_measure(T[1, 0], T[3, 4], (2, 1))
    @test a isa T
    @test a ≈ 4
    # the canonical norm of the same gradient is 1
    b = stationarity_measure(T[1, 0, 0, 1], T[0, 0, 1, 0], (2, 2))
    @test b isa T
    @test b ≈ 1 / sqrt(T(2))
    # without a manifold block it is the norm of the gradient
    c = stationarity_measure(T[1, 0], T[3, 4], (0, 0))
    @test c isa T
    @test c ≈ 5
    # the entries behind the block enter unprojected
    d = stationarity_measure(T[1, 0, 7], T[3, 4, 3], (2, 1))
    @test d isa T
    @test d ≈ 5
end

@testset "the drift is the norm of YᵀY − I, $T" for T in REAL_ELTYPES
    @test constraint_drift(T[1, 0, 9], (2, 1)) === zero(T)
    a = constraint_drift(T[2, 0, 0, 1], (2, 2))
    @test a isa T
    @test a ≈ 3
    @test constraint_drift(T[2, 3], (0, 0)) === zero(T)
end

@testset "the manifold block of each problem" begin
    for p in STANDARD_PROBLEMS
        expected = p.name in ("rayleigh_stiefel", "procrustes_stiefel",
            "rayleigh_grassmann", "tree") ? (20, 3) : (0, 0)
        @test frame_size(p.x₀(Float64)) == expected
    end
end

const QUADRATIC = standard_problem("quadratic")

@testset "a solver that throws gives a row, $T" for T in REAL_ELTYPES
    m = stand_in() do x₀, f, g!, target, max_iterations
        f(x₀)
        f(x₀)
        g!(similar(x₀), x₀)
        throw(DomainError(1))
    end
    row = comparison_row(QUADRATIC, m, T, 1e-2)
    @test row.code == "ERROR"
    @test row.comment == "DomainError"
    @test !row.reached
    @test (row.f_calls, row.g_calls) == (2, 1)
    @test (row.problem, row.package, row.eltype) == ("quadratic", "stand-in", string(T))
    @test length(comparison_rows((m,); problems = (QUADRATIC,), eltypes = (T,))) ==
          length(target_factors(T))
end

@testset "an interrupt is not a row" begin
    m = stand_in((args...) -> throw(InterruptException()))
    # `@test_throws` rethrows an interrupt that a pattern expects, so the type stands here
    # ast-grep-ignore: test-throws-bare-type
    @test_throws InterruptException comparison_row(QUADRATIC, m, Float64, 1e-2)
end

@testset "`reached` comes from the measure, $T" for T in REAL_ELTYPES
    # the start, whose measure is above the target, as a success
    m = stand_in((x₀, args...) -> outcome(x₀))
    row = comparison_row(QUADRATIC, m, T, 1e-2)
    @test row.code == "SUCCESS"
    @test !row.reached
    @test row.measure ≈ norm(QUADRATIC.g(T)(QUADRATIC.x₀(T)))
    # the minimiser as a failure
    m = stand_in((x₀, args...) -> outcome(one.(x₀); code = "STALLED"))
    row = comparison_row(QUADRATIC, m, T, 1e-2)
    @test row.code == "STALLED"
    @test row.reached
    @test iszero(row.measure)
    m = stand_in((x₀, args...) -> outcome(fill(T(NaN), 10)))
    @test !comparison_row(QUADRATIC, m, T, 1e-2).reached
end

@testset "the drift of a row is that of the returned point, $T" for T in REAL_ELTYPES
    # the start has 3 orthonormal columns, so twice its frame gives YᵀY − I = 3I, of the norm 3√3
    m = stand_in((x₀, args...) -> outcome(2 * flat_storage(x₀)))
    row = comparison_row(standard_problem("rayleigh_stiefel"), m, T, 1e-2)
    @test row.drift ≈ 3 * sqrt(3) rtol = 100 * eps(T)
end

@testset "a start with measure 0 is reached, $T" for T in REAL_ELTYPES
    p = StandardProblem("stationary", T -> ones(T, 10), identity, QUADRATIC.f, QUADRATIC.g,
        QUADRATIC.fmin)
    targets = T[]
    m = stand_in() do x₀, f, g!, target, max_iterations
        push!(targets, target)
        outcome(x₀)
    end
    row = comparison_row(p, m, T, 1e-2)
    @test row.reached
    @test iszero(row.measure)
    @test all(iszero, targets)
end

@testset "the target, the cap and the start of a solver, $T" for T in REAL_ELTYPES
    seen = []
    m = stand_in() do x₀, f, g!, target, max_iterations
        push!(seen, (; x₀ = copy(x₀), target, max_iterations))
        fill!(x₀, 0)    # a solver can overwrite its start
        outcome(x₀)
    end
    p = standard_problem("beale")
    comparison_row(p, m, T, 1e-3)
    start = norm(p.g(T)(ones(T, 2)))
    @test all(s -> s.x₀ == ones(T, 2), seen)
    @test all(s -> s.target isa T && s.target ≈ T(1e-3) * start, seen)
    @test all(s -> s.max_iterations == 1000, seen)
end

@testset "the time is the smallest of five runs after a discarded one" begin
    # the clock in nanoseconds, two readings per timed run; the first run is the fastest
    durations = [1, 9, 7, 5, 6, 8] .* 1_000_000_000
    readings = Iterators.Stateful(Iterators.flatten((0, d) for d in durations))
    counted = Bool[]
    m = stand_in() do x₀, f, g!, target, max_iterations
        push!(counted, f isa CountedObjective && g! isa CountedGradient)
        outcome(x₀)
    end
    row = comparison_row(QUADRATIC, m, Float64, 1e-2; clock = () -> popfirst!(readings))
    @test row.time == 5
    @test isempty(readings)
    @test counted == [true; fill(false, 6)]
end

@testset "counts that differ from those of the package are named" begin
    solver(reported) = (x₀, f, g!, args...) -> (
        f(x₀); g!(similar(x₀), x₀); outcome(x₀; reported))
    @test comparison_row(QUADRATIC, stand_in(solver((1, 1))), Float64, 1e-2).comment == ""
    for reported in ((2, 1), (1, 2))
        row = comparison_row(QUADRATIC, stand_in(solver(reported)), Float64, 1e-2)
        @test row.comment == COUNTS_DIFFER
        @test (row.f_calls, row.g_calls) == (1, 1)
    end
end

@testset "one method has 77 cells, and the record one line for each" begin
    rows = comparison_rows((stand_in((x₀, args...) -> outcome(flat_storage(x₀))),))
    @test length(rows) == 11 * (3 + 4)
    @test allunique((r.problem, r.eltype, r.tau) for r in rows)
    @test Set(r.tau for r in rows if r.eltype == "Float32") == Set([1e-1, 1e-2, 1e-3])
    @test Set(r.tau for r in rows if r.eltype == "Float64") == Set([1e-2, 1e-4, 1e-6, 1e-8])
    @test !any(r -> r.reached, rows)
    lines = split(chomp(sprint(write_record, ["first", "second"], rows)), "\n")
    @test lines[1:2] == ["# first", "# second"]
    @test lines[3] ==
          "problem,package,method,eltype,tau,linesearch,manifold,code,reached,iterations," *
          "f_calls,g_calls,product_calls,preconditioner_calls,time,measure,drift,comment"
    @test length(lines) == 3 + length(rows)
    @test all(l -> count(==(','), l) == 17, lines[3:end])
    @test startswith(lines[4], "quadratic,stand-in,none,Float32,0.1,none,none,SUCCESS,false,1,0,0,0,0,")
end

@testset "the cells that miss the target are grouped by cause" begin
    rows = [comparison_row(QUADRATIC, stand_in(s), Float64, 1e-2)
            for s in ((x₀, args...) -> outcome(x₀), (x₀, args...) -> outcome(one.(x₀)),
        (args...) -> throw(DomainError(1)))]
    text = sprint(print_missed, rows)
    @test startswith(text, "Rows with reached = false: 2 of 3\n")
    @test occursin("stand-in, SUCCESS: 1\n", text)
    @test occursin("stand-in, ERROR, DomainError: 1\n", text)
end

@testset "GeometricOptimizers in the record, $name, $T" for name in (
        "rosenbrock2", "rayleigh_stiefel", "rayleigh_grassmann", "tree"),
    T in REAL_ELTYPES

    p = standard_problem(name)
    manifold = Dict("rosenbrock2" => "Euclidean", "rayleigh_stiefel" => "StiefelManifold",
        "rayleigh_grassmann" => "GrassmannManifold", "tree" => "StiefelManifold x Euclidean")
    for m in PACKAGE_METHODS
        # the loosest target, which every method reaches on these problems
        row = comparison_row(p, m, T, first(target_factors(T)))
        @test row.code == "SUCCESS"
        @test row.reached
        @test row.iterations > 0
        # the comment names counts that differ from those of the status
        @test row.comment == ""
        @test row.f_calls > 0
        @test row.g_calls > 0
        @test row.manifold == manifold[name]
        @test row.drift ≤ 100 * eps(T)
        @test isfinite(row.time)
    end
end

@testset "GeometricOptimizers stops at the target, not at its default relative tolerance" begin
    # the factor 1e-8 is below the default `g_reltol`, `sqrt(eps(Float64))` ≈ 1.5e-8
    lbfgs = only(filter(m -> m.name == "LBFGS", PACKAGE_METHODS))
    @test comparison_row(standard_problem("procrustes_stiefel"), lbfgs, Float64, 1e-8).reached
end

@testset "GeometricOptimizers gets the cap, $T" for T in REAL_ELTYPES
    p = standard_problem("rosenbrock2")
    g = p.g(T)
    for m in PACKAGE_METHODS
        s = m.solve(p.x₀(T), p.f(T), (h, v) -> copyto!(h, g(v)), zero(T), 2)
        @test (s.code, s.iterations) == ("MAXITERS", 2)
    end
end

@testset "the methods of GeometricOptimizers and their line searches" begin
    @test [(m.name, m.linesearch) for m in PACKAGE_METHODS] ==
          [("GradientMethod", "StrongWolfe"), ("MomentumMethod", "Backtracking"),
        ("BFGS", "StrongWolfe"), ("LBFGS", "StrongWolfe")]
end
