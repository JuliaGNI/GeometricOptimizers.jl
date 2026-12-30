using ADTypes: AutoForwardDiff
using CommonSolve: CommonSolve
using ForwardDiff: ForwardDiff
using GeometricOptimizers
using GeometricOptimizers: GeometricSolvers, HeldOutStopping, ParameterLeastSquaresSolver,
                           reset!
using JLArrays: JLArray
using LinearAlgebra: Diagonal, I, norm
using NeuralNetworkParameters: NeuralNetworkParameters, NetworkParameters, flatten,
                               flatlength, parameterlayout, unflatten
using Random: Xoshiro
using Test

struct _ZeroBasedVec{T} <: DenseArray{T, 1}
    data::Vector{T}
end
Base.size(v::_ZeroBasedVec) = size(v.data)
Base.axes(v::_ZeroBasedVec) = (0:(length(v.data) - 1),)
Base.getindex(v::_ZeroBasedVec, i::Int) = v.data[i + 1]
Base.setindex!(v::_ZeroBasedVec, x, i::Int) = (v.data[i + 1] = x)

struct _ImmutableVec{T} <: AbstractVector{T}
    x1::T
    x2::T
end
Base.size(::_ImmutableVec) = (2,)
Base.getindex(v::_ImmutableVec, i::Int) = i == 1 ? v.x1 : v.x2

# Non-AbstractArray leaf implementing `freeparameters` without `parameter_eltype`, so
# `NetworkParameters` accepts it beside a leaf of another float type and `_check_lsq_storage`
# enforces uniform element type.
struct _CustomFreeLeaf{T}
    data::Vector{T}
end
NeuralNetworkParameters.freeparameters(x::_CustomFreeLeaf) = x.data

include("../helpers/eltypes.jl")
include("../helpers/standard_problems.jl")

# Small 3-unit tanh network residual over `NetworkParameters((w = ..., b = ..., c = ...))`
function _tanh_net_residual!(res, ps, p)
    t, y = p
    w, b, c = ps.w, ps.b, ps.c
    res .= zero(eltype(res))
    for j in 1:3
        res .+= c[j] .* tanh.(w[j] .* t .+ b[j])
    end
    res .-= y
    return res
end

function _tanh_net_start(::Type{T}) where {T}
    s = T.(NETWORK_START)
    return NetworkParameters((w = copy(s[1:3]), b = copy(s[4:6]), c = copy(s[7:9])))
end

function _tanh_net_data(::Type{T}, m::Int = length(NETWORK_TRAINING_POINTS)) where {T}
    return (T.(NETWORK_TRAINING_POINTS[1:m]), T.(NETWORK_TRAINING_DATA[1:m]))
end

@testset "ParameterLeastSquaresProblem constructor validation" begin
    r!(res, ps, p) = (res .= ps.a; res)

    # m validation (including Bool refusal and Int overflow)
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" ParameterLeastSquaresProblem(
        r!, 0)
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" ParameterLeastSquaresProblem(
        r!, -2)
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" ParameterLeastSquaresProblem(
        r!, true)
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" ParameterLeastSquaresProblem(
        r!, false)
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" ParameterLeastSquaresProblem(
        r!, Int128(10)^30)

    # weight_decay validation (including Bool and ForwardDiff.Dual refusal)
    for bad_wd in (-1e-3, -1, NaN, NaN32, Inf, -Inf, true, false,
        ForwardDiff.Dual(1.0, 1.0))
        @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" ParameterLeastSquaresProblem(
            r!, 3; weight_decay = bad_wd)
    end

    # AD backend refused for jacobian
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" ParameterLeastSquaresProblem(
        r!, 3; jacobian = AutoForwardDiff())

    # Malformed linear_leaves refused (including Int overflow in tuple index)
    for bad_ll in ((), Symbol[], (:a, true), ((),), 123, ((1, :a),), ((:a, 0),),
        ((:a, -1),), ((:a, true),), ((:a, "b"),), ((:a, typemax(Int128)),),
        ((:a, BigInt(10)^30),))
        @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" ParameterLeastSquaresProblem(
            r!, 3; linear_leaves = bad_ll)
    end

    # Valid Rational and AbstractIrrational weight_decay accepted
    @test ParameterLeastSquaresProblem(r!, 3; weight_decay = 1 // 4).weight_decay ===
          (1 // 4)
    @test ParameterLeastSquaresProblem(r!, 3; weight_decay = π).weight_decay === π

    # Upper boundary typemax(Int) accepted in linear_leaves tuple path
    @test ParameterLeastSquaresProblem(
        r!, 3; linear_leaves = ((:a, typemax(Int)),)).linear_leaves ===
          ((:a, typemax(Int)),)

    # Valid Int32 m normalises to Int
    prob = ParameterLeastSquaresProblem(r!, Int32(5))
    @test prob.m === 5
    @test prob.jacobian === nothing
    @test prob.weight_decay == 0
    @test prob.linear_leaves === nothing

    # Mutating a Vector passed to linear_leaves does not affect prob
    ll_vec = [:a]
    prob_ll = ParameterLeastSquaresProblem(r!, 3; linear_leaves = ll_vec)
    push!(ll_vec, :b)
    @test length(prob_ll.linear_leaves) == 1
end

@testset "Manifold leaf and invalid start refusal" begin
    calls = Ref(0)
    r!(res, ps, p) = (calls[] += 1; res .= zero(eltype(res)); res)
    prob = ParameterLeastSquaresProblem(r!, 20)
    rng = Xoshiro(11)

    # Every Manifold subtype refused at top level, nested in NamedTuple, and nested in Tuple
    manifolds = (
        (:stiefel_leaf, rand(rng, StiefelManifold{Float64}, 4, 2)),
        (:grassmann_leaf, rand(rng, GrassmannManifold{Float64}, 4, 2)),
        (:symp_leaf, rand(rng, SymplecticStiefelManifold{Float64}, 4, 2)),
        (:biorth_leaf, rand(rng, BiorthogonalManifold{Float64}, 4, 4))
    )
    for (key, M) in manifolds
        ps_top = NetworkParameters(NamedTuple{(key, :v)}((M, [1.0, 2.0])))
        ps_nested = NetworkParameters((outer = NamedTuple{(key,)}((M,)), v = [1.0, 2.0]))
        ps_tuple = NetworkParameters((layers = ([1.0, 2.0], NamedTuple{(key,)}((M,))),))
        for ps_bad in (ps_top, ps_nested, ps_tuple)
            calls[] = 0
            err = try
                init(prob, ps_bad)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin(string(key), err.msg)
            @test calls[] == 0

            err_s = try
                solve(prob, ps_bad)
                nothing
            catch e
                e
            end
            @test err_s isa ArgumentError
            @test occursin(string(key), err_s.msg)
            @test calls[] == 0
        end
    end

    # Non-NetworkParameters starts
    for bad_start in ([1.0, 2.0], (a = [1.0, 2.0],))
        calls[] = 0
        @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" init(prob, bad_start)
        @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" solve(prob, bad_start)
        @test calls[] == 0
    end

    # Empty trees
    for empty_ps in (
        NetworkParameters((;)),
        NetworkParameters((a = Float64[],)),
        NetworkParameters((a = Float64[], b = zeros(Float64, 0, 2))))
        calls[] = 0
        @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" init(prob, empty_ps)
        @test calls[] == 0
    end

    # Scalar Number leaves
    calls[] = 0
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem: scalar leaf" init(
        prob, NetworkParameters((a = 1.0, b = [2.0])))
    @test calls[] == 0

    # Non-concrete or non-AbstractFloat leaf eltypes
    for bad_arr in (Int[1, 2], Bool[true, false], ComplexF64[1.0 + 0.0im, 2.0],
        AbstractFloat[1.0, 2.0], Real[1.0, 2.0], Any[1.0, 2.0])
        calls[] = 0
        @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" init(
            prob, NetworkParameters((a = bad_arr,)))
        @test calls[] == 0
    end

    # Mixed element types across leaves in one tree (via custom freeparameters leaf)
    calls[] = 0
    ps_mixed_T = NetworkParameters((
        a = zeros(Float32, 2), b = _CustomFreeLeaf(zeros(Float64, 2))))
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem: leaf `b` has element type `Float64`, expected uniform `Float32`" init(
        prob, ps_mixed_T)
    @test calls[] == 0

    # Mixed backends (host + device)
    calls[] = 0
    ps_mixed = NetworkParameters((a = zeros(Float32, 2), b = JLArray(zeros(Float32, 2))))
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" init(prob, ps_mixed)
    @test calls[] == 0

    # weight_decay underflow/overflow in iterate precision Float32
    ps32 = NetworkParameters((a = Float32[1.0, 2.0],))
    for bad_wd in (1e-100, 1e100)
        prob_wd = ParameterLeastSquaresProblem(r!, 4; weight_decay = bad_wd)
        calls[] = 0
        @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" init(prob_wd, ps32)
        @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" solve(prob_wd, ps32)
        @test calls[] == 0
    end

    # Augmented residual length m + n overflow with weight_decay > 0
    prob_m_ovf = ParameterLeastSquaresProblem(r!, typemax(Int); weight_decay = 1.0)
    calls[] = 0
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem: augmented residual length" init(
        prob_m_ovf, NetworkParameters((a = [1.0, 2.0],)))
    @test calls[] == 0

    # Unsupported AbstractArray leaf subtypes (ranges, Diagonal, immutable, non-1-based axes)
    for bad_leaf in (1.0:3.0, range(1.0, 3.0; length = 3), Diagonal([1.0, 2.0]),
        _ImmutableVec(1.0, 2.0), _ZeroBasedVec([1.0, 2.0]))
        calls[] = 0
        @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" init(
            prob, NetworkParameters((a = bad_leaf,)))
        @test calls[] == 0
    end
end

@testset "Solving Euclidean parameter trees across precisions, shapes and scales" begin
    @testset "$T" for T in REAL_ELTYPES
        # Flat, nested, tuple-branched nonlinear problem with non-unit factors
        function r_nested!(res, ps, p)
            a, b = p
            x = ps.L1.W
            y = ps.L1.b
            z = ps.branches[1]
            u = ps.branches[2].c
            res[1] = T(2.5) * (x[1, 1] - a)
            res[2] = T(1.7) * (x[1, 2] - T(0.5) * a) + T(0.3) * (x[1, 1]^2 - a^2)
            res[3] = T(3.1) * (y[1] - b)
            res[4] = T(1.3) * (z[1] + T(2) * b)
            res[5] = T(0.9) * (z[2] - a * b)
            res[6] = T(2.1) * (u[1] - (a + b))
            res[7] = T(0.7) * (x[1, 1] + y[1] - (a + b))
            return res
        end
        prob = ParameterLeastSquaresProblem(r_nested!, 7)
        ps₀ = NetworkParameters((
            L1 = (W = T[0.2 -0.3], b = T[-0.4]),
            branches = (T[0.5, -0.6], (c = T[0.7],))))
        ps₀_copy = deepcopy(ps₀)
        p₁ = (T(1.4), T(-0.8))
        p₂ = (T(-0.6), T(1.9))
        method = GeometricSolvers.GaussNewton(;
            globalization = GeometricSolvers.LevenbergMarquardt())

        # solve does not mutate ps₀ and returns matching structure and SolverStatus{T}
        ps_sol, st = solve(
            prob, ps₀, method, p₁; f_reltol = 10 * eps(T), g_tol = 10 * eps(T))
        @test ps₀ == ps₀_copy
        @test ps_sol isa NetworkParameters
        @test st isa GeometricSolvers.SolverStatus{T}
        @test st.code === GeometricOptimizers.SUCCESS
        @test eltype(ps_sol.L1.W) === T
        @test ps_sol.L1.W[1, 1] ≈ p₁[1] rtol=sqrt(eps(T))
        @test ps_sol.L1.W[1, 2] ≈ T(0.5) * p₁[1] rtol=sqrt(eps(T))
        @test ps_sol.L1.b[1] ≈ p₁[2] rtol=sqrt(eps(T))
        @test ps_sol.branches[1][1] ≈ -T(2) * p₁[2] rtol=sqrt(eps(T))
        @test ps_sol.branches[1][2] ≈ p₁[1] * p₁[2] rtol=sqrt(eps(T))
        @test ps_sol.branches[2].c[1] ≈ p₁[1] + p₁[2] rtol=sqrt(eps(T))

        # CommonSolve.solve agrees
        ps_cs, st_cs = CommonSolve.solve(
            prob, ps₀, method, p₁; f_reltol = 10 * eps(T), g_tol = 10 * eps(T))
        @test ps_cs == ps_sol
        @test st_cs.code === st.code

        # init + solve!(solver)
        solver = init(prob, ps₀, method, p₁; f_reltol = 10 * eps(T), g_tol = 10 * eps(T))
        @test solver isa ParameterLeastSquaresSolver
        ps_in, st_in = solve!(solver)
        @test ps_in === solver.ps
        @test st_in.code === GeometricOptimizers.SUCCESS
        @test ps_in == ps_sol
        @test ps₀ == ps₀_copy

        # solve!(solver, ps, p) updates ps in place for a new p
        ps_reuse = deepcopy(ps₀)
        ps_ret, st_reuse = solve!(solver, ps_reuse, p₂)
        @test ps_ret === ps_reuse
        @test st_reuse.code === GeometricOptimizers.SUCCESS
        @test ps_reuse.L1.W[1, 1] ≈ p₂[1] rtol=sqrt(eps(T))
        @test ps_reuse.branches[2].c[1] ≈ p₂[1] + p₂[2] rtol=sqrt(eps(T))

        # 2-arg solve!(solver, ps) reuses solver.p (set to p₂ above)
        ps_reuse2 = deepcopy(ps₀)
        ps_ret2, st_reuse2 = solve!(solver, ps_reuse2)
        @test ps_ret2 === ps_reuse2
        @test st_reuse2.code === GeometricOptimizers.SUCCESS
        @test ps_reuse2.L1.W[1, 1] ≈ p₂[1] rtol=sqrt(eps(T))
        @test ps_reuse2.branches[2].c[1] ≈ p₂[1] + p₂[2] rtol=sqrt(eps(T))

        # Valid options forwarding on init, solve, and solve!, plus refactorize = true
        opts_one = GeometricSolvers.Options(T; max_iterations = 1)
        opts_tight = GeometricSolvers.Options(
            T; f_reltol = 10 * eps(T), g_tol = 10 * eps(T), max_iterations = 50)
        _, st_opt_solve = solve(prob, ps₀, method, p₁; options = opts_one)
        @test st_opt_solve.iterations <= 1
        @test st_opt_solve.code !== GeometricOptimizers.SUCCESS

        solver_opt = init(prob, ps₀, method, p₁; options = opts_one)
        @test solver_opt.inner.options === opts_one
        _, st_opt_init = solve!(solver_opt)
        @test st_opt_init.iterations <= 1
        @test st_opt_init.code !== GeometricOptimizers.SUCCESS

        # options = nothing falls back to solver.inner.options across solve! entry points
        solver_def = init(
            prob, ps₀, method, p₁; f_reltol = 10 * eps(T), g_tol = 10 * eps(T))
        ps_def, _ = solve!(solver_def)
        solver_none = init(
            prob, ps₀, method, p₁; f_reltol = 10 * eps(T), g_tol = 10 * eps(T))
        ps_none, st_none = solve!(solver_none; options = nothing)
        @test ps_none === solver_none.ps
        @test st_none.code === GeometricOptimizers.SUCCESS
        @test ps_none == ps_def
        @test ps_none != ps₀

        ps_none_reuse = deepcopy(ps₀)
        ps_none_ret, st_none_reuse = solve!(
            solver_none, ps_none_reuse, p₂; options = nothing)
        @test ps_none_ret === ps_none_reuse
        @test st_none_reuse.code === GeometricOptimizers.SUCCESS
        @test ps_none_reuse != ps₀
        @test ps_none_reuse.L1.W[1, 1] ≈ p₂[1] rtol=sqrt(eps(T))
        @test ps_none_reuse.branches[2].c[1] ≈ p₂[1] + p₂[2] rtol=sqrt(eps(T))

        solver_cs_none = init(
            prob, ps₀, method, p₁; f_reltol = 10 * eps(T), g_tol = 10 * eps(T))
        ps_cs_none, st_cs_none = CommonSolve.solve!(solver_cs_none; options = nothing)
        @test ps_cs_none === solver_cs_none.ps
        @test st_cs_none.code === GeometricOptimizers.SUCCESS
        @test ps_cs_none == ps_def

        solver_opt_none = init(prob, ps₀, method, p₁; options = opts_one)
        _, st_opt_none = solve!(solver_opt_none; options = nothing)
        @test st_opt_none.iterations <= 1
        @test st_opt_none.code !== GeometricOptimizers.SUCCESS

        ps_opt_ov, st_opt_ov = solve!(
            solver_opt, deepcopy(ps₀), p₁; options = opts_tight, refactorize = true)
        @test st_opt_ov.code === GeometricOptimizers.SUCCESS
        @test ps_opt_ov.L1.W[1, 1] ≈ p₁[1] rtol=sqrt(eps(T))

        _, st_refac = solve!(solver_opt; options = opts_tight, refactorize = true)
        @test st_refac.code === GeometricOptimizers.SUCCESS

        # Wrong options type refused before mutating solver or target
        OtherT_opt = T === Float64 ? Float32 : Float64
        saved_opt_ps = deepcopy(solver_opt.ps)
        ps_opt_probe = deepcopy(ps₀)
        for bad_opts in (
            GeometricSolvers.Options(OtherT_opt; max_iterations = 5), "bad")
            @test_throws r"^ArgumentError: solve!: `options` must be a `GeometricSolvers\.Options\{" solve!(
                solver_opt; options = bad_opts)
            @test_throws r"^ArgumentError: solve!: `options` must be a `GeometricSolvers\.Options\{" solve!(
                solver_opt, ps_opt_probe, p₁; options = bad_opts)
            @test solver_opt.ps == saved_opt_ps
            @test ps_opt_probe == ps₀
        end

        # solve!(solver, bad_ps, p) validates before mutating solver or bad_ps
        saved_solver_ps = deepcopy(solver.ps)
        saved_solver_p = solver.p
        # Same flatlength (6), different leaf shape in L1.W (2×1 instead of 1×2)
        bad_shape = NetworkParameters((
            L1 = (W = T[0.2; -0.3;;], b = T[-0.4]),
            branches = (T[0.5, -0.6], (c = T[0.7],))))
        @test flatlength(bad_shape) == flatlength(ps₀)
        bad_shape_orig = deepcopy(bad_shape)
        @test_throws r"^ArgumentError: solve!:" solve!(solver, bad_shape, p₁)
        @test solver.ps == saved_solver_ps
        @test solver.p == saved_solver_p
        @test bad_shape == bad_shape_orig

        # Mismatched eltype
        OtherT = T === Float64 ? Float32 : Float64
        bad_eltype = NetworkParameters((
            L1 = (W = OtherT[0.2 -0.3], b = OtherT[-0.4]),
            branches = (OtherT[0.5, -0.6], (c = OtherT[0.7],))))
        @test_throws r"^ArgumentError: solve!:" solve!(solver, bad_eltype, p₁)
        @test solver.ps == saved_solver_ps

        # Manifold leaf in solve!
        bad_man = NetworkParameters((Y = rand(Xoshiro(3), StiefelManifold{T}, 3, 2),))
        @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" solve!(
            solver, bad_man, p₁)
        @test solver.ps == saved_solver_ps

        # Mismatched backend in solve!
        bad_dev = NetworkParameters((
            L1 = (W = JLArray(T[0.2 -0.3]), b = JLArray(T[-0.4])),
            branches = (JLArray(T[0.5, -0.6]), (c = JLArray(T[0.7]),))))
        @test_throws r"^ArgumentError: solve!:" solve!(solver, bad_dev, p₁)
        @test solver.ps == saved_solver_ps

        # Mismatched p type in solve!
        @test_throws r"^ArgumentError: solve!:" solve!(solver, deepcopy(ps₀), "wrong_p")
        @test solver.ps == saved_solver_ps

        # Layout mismatch where _same_leaf_types is true:
        # StiefelLieAlgHorMatrix(4, 2) vs (4, 1) share nameof and size == (4, 4), different flatlength (5 vs 3)
        r_hor!(res, ps, _) = (
            res .= zero(eltype(res)); res[1:length(ps.H.B)] .= vec(ps.H.B); res)
        ps_h42 = NetworkParameters((H = zeros(StiefelLieAlgHorMatrix{T}, 4, 2),))
        ps_h41 = NetworkParameters((H = zeros(StiefelLieAlgHorMatrix{T}, 4, 1),))
        ps_h41_orig = deepcopy(ps_h41)
        solver_hor = init(ParameterLeastSquaresProblem(r_hor!, 6), ps_h42)
        saved_hor_ps = deepcopy(solver_hor.ps)
        @test_throws r"^ArgumentError: solve!:" solve!(solver_hor, ps_h41, nothing)
        @test solver_hor.ps == saved_hor_ps
        @test ps_h41 == ps_h41_orig

        # Leaf-type mismatch where parameterlayout is equal:
        # (a) SymmetricMatrix(3) vs SkewSymMatrix(4): same flatlength 6, different type and size
        r_mat6!(res, ps, _) = (res .= zero(eltype(res)); res[1:6] .= parent(ps.M); res)
        ps_sym3 = NetworkParameters((M = SymmetricMatrix(T[1, 2, 3, 4, 5, 6], 3),))
        ps_skew4 = NetworkParameters((M = SkewSymMatrix(T[1, 2, 3, 4, 5, 6], 4),))
        ps_skew4_orig = deepcopy(ps_skew4)
        solver_sym3 = init(ParameterLeastSquaresProblem(r_mat6!, 6), ps_sym3)
        saved_sym3_ps = deepcopy(solver_sym3.ps)
        @test_throws r"^ArgumentError: solve!:" solve!(solver_sym3, ps_skew4, nothing)
        @test solver_sym3.ps == saved_sym3_ps
        @test ps_skew4 == ps_skew4_orig

        # (b) SkewSymMatrix(3) vs StrictlyLowerTriangular(3): same parameterlayout AND same size (3, 3)
        r_mat3!(res, ps, _) = (res .= parent(ps.M); res)
        ps_skew3 = NetworkParameters((M = SkewSymMatrix(T[1, 2, 3], 3),))
        ps_lo3 = NetworkParameters((M = StrictlyLowerTriangular(T[1, 2, 3], 3),))
        ps_lo3_orig = deepcopy(ps_lo3)
        solver_skew3 = init(ParameterLeastSquaresProblem(r_mat3!, 3), ps_skew3)
        saved_skew3_ps = deepcopy(solver_skew3.ps)
        @test_throws r"^ArgumentError: solve!:" solve!(solver_skew3, ps_lo3, nothing)
        @test solver_skew3.ps == saved_skew3_ps
        @test ps_lo3 == ps_lo3_orig

        # Overlapping target storage refused before mutating solver or target
        r_pair!(res, ps, _) = (res[1] = ps.a[1] - one(T); res[2] = ps.b[1] - T(2); res)
        solver_pair = init(
            ParameterLeastSquaresProblem(r_pair!, 2),
            NetworkParameters((a = T[0], b = T[0])))
        solve!(solver_pair)
        saved_pair_ps = deepcopy(solver_pair.ps)
        w_shared = T[0]
        ps_alias = NetworkParameters((a = w_shared, b = w_shared))
        @test_throws r"^ArgumentError: solve!: parameter tree has leaves sharing overlapping storage" solve!(
            solver_pair, ps_alias, nothing)
        @test solver_pair.ps == saved_pair_ps
        @test w_shared == T[0]

        # Overlapping SubArray views refused; disjoint SubArray views accepted
        v_ov = T[0, 0, 0]
        r_pair2!(res, ps, _) = (
            res[1:2] .= ps.a .- T[1, 2]; res[3:4] .= ps.b .- T[3, 4]; res)
        solver_pair2 = init(
            ParameterLeastSquaresProblem(r_pair2!, 4),
            NetworkParameters((a = T[0, 0], b = T[0, 0])))
        ps_ov = NetworkParameters((a = view(v_ov, 1:2), b = view(v_ov, 2:3)))
        @test_throws r"^ArgumentError: solve!: parameter tree has leaves sharing overlapping storage" solve!(
            solver_pair2, ps_ov, nothing)
        @test v_ov == T[0, 0, 0]

        v_disj = T[0, 0, 0, 0]
        ps_disj = NetworkParameters((a = view(v_disj, 1:2), b = view(v_disj, 3:4)))
        ps_disj_ret, st_disj = solve!(solver_pair2, ps_disj, nothing)
        @test ps_disj_ret === ps_disj
        @test st_disj.code === GeometricOptimizers.SUCCESS
        @test ps_disj.a ≈ T[1, 2] rtol=sqrt(eps(T))
        @test ps_disj.b ≈ T[3, 4] rtol=sqrt(eps(T))

        # Swapped cross-aliasing with solver.ps refused; passing solver.ps itself allowed
        ps_swapped = NetworkParameters((a = solver_pair.ps.b, b = solver_pair.ps.a))
        @test_throws r"^ArgumentError: solve!: parameter tree has leaves sharing overlapping storage" solve!(
            solver_pair, ps_swapped, nothing)
        @test solver_pair.ps == saved_pair_ps
        ps_self, st_self = solve!(solver_pair, solver_pair.ps, nothing)
        @test ps_self === solver_pair.ps
        @test st_self.code === GeometricOptimizers.SUCCESS

        # Distinct NetworkParameters sharing exact leaf object at i == j is allowed
        ps_partial = NetworkParameters((a = solver_pair.ps.a, b = T[0]))
        @test ps_partial !== solver_pair.ps
        @test ps_partial.a === solver_pair.ps.a
        ps_p_ret, st_p = solve!(solver_pair, ps_partial, nothing)
        @test ps_p_ret === ps_partial
        @test st_p.code === GeometricOptimizers.SUCCESS
        @test ps_partial.a ≈ T[1] rtol=sqrt(eps(T))
        @test ps_partial.b ≈ T[2] rtol=sqrt(eps(T))
        @test solver_pair.ps == ps_partial

        # Non-identical overlapping views at i == j refused before mutating solver or target
        r_same_idx!(res, ps, _) = (
            res[1] = ps.a[1] - one(T);
            res[2] = ps.a[2] - T(2);
            res[3] = ps.b[1] - T(3);
            res)
        solver_si = init(
            ParameterLeastSquaresProblem(r_same_idx!, 3),
            NetworkParameters((a = T[0, 0], b = T[0])))
        solve!(solver_si)
        saved_si_ps = deepcopy(solver_si.ps)
        for a_view in (view(solver_si.ps.a, 2:-1:1), view(solver_si.ps.a, 1:2))
            ps_rev = NetworkParameters((a = a_view, b = T[0]))
            @test_throws r"^ArgumentError: solve!: parameter tree has leaves sharing overlapping storage" solve!(
                solver_si, ps_rev, nothing)
            @test solver_si.ps == saved_si_ps
            @test ps_rev.b == T[0]
        end

        r_sym_si!(res, ps, _) = (res .= parent(ps.S) .- T[1, 2, 3]; res)
        ss = init(
            ParameterLeastSquaresProblem(r_sym_si!, 3),
            NetworkParameters((S = SymmetricMatrix(zeros(T, 3), 2),)))
        solve!(ss)
        saved_ss_ps = deepcopy(ss.ps)
        ps_sr = NetworkParameters((
            S = SymmetricMatrix(view(parent(ss.ps.S), 3:-1:1), 2),))
        @test_throws r"^ArgumentError: solve!: parameter tree has leaves sharing overlapping storage" solve!(
            ss, ps_sr, nothing)
        @test ss.ps == saved_ss_ps

        r_hor_si!(res, ps, _) = (
            res[1] = parent(ps.H.A)[1] - one(T);
            res[2:5] .= vec(ps.H.B) .- T[2, 3, 4, 5];
            res)
        sh = init(
            ParameterLeastSquaresProblem(r_hor_si!, 5),
            NetworkParameters((H = zeros(StiefelLieAlgHorMatrix{T}, 4, 2),)))
        solve!(sh)
        saved_sh_ps = deepcopy(sh.ps)
        ps_h_rev = NetworkParameters((
            H = StiefelLieAlgHorMatrix(
            sh.ps.H.A, view(sh.ps.H.B, 2:-1:1, 1:2), 4, 2),))
        @test_throws r"^ArgumentError: solve!: parameter tree has leaves sharing overlapping storage" solve!(
            sh, ps_h_rev, nothing)
        @test sh.ps == saved_sh_ps

        # Aliased structured leaves refused
        r_twosym!(res, ps, _) = (res[1:3] .= parent(ps.S1) .- one(T);
            res[4:6] .= parent(ps.S2) .- T(2); res)
        solver_twosym = init(
            ParameterLeastSquaresProblem(r_twosym!, 6),
            NetworkParameters((
                S1 = zeros(SymmetricMatrix{T}, 2), S2 = zeros(SymmetricMatrix{T}, 2))))
        v_sym_shared = zeros(T, 3)
        ps_sym_alias = NetworkParameters((
            S1 = SymmetricMatrix(v_sym_shared, 2), S2 = SymmetricMatrix(v_sym_shared, 2)))
        @test_throws r"^ArgumentError: solve!: parameter tree has leaves sharing overlapping storage" solve!(
            solver_twosym, ps_sym_alias, nothing)
        @test v_sym_shared == zeros(T, 3)

        # 1-parameter, 1-residual tree (also checks 2-arg default method)
        r1!(res, ps, _) = (res[1] = ps.x[1]^2 - T(9); res)
        ps1, st1 = solve(ParameterLeastSquaresProblem(r1!, 1), NetworkParameters((x = T[1.5],)))
        @test st1.code === GeometricOptimizers.SUCCESS
        @test st1 isa GeometricSolvers.SolverStatus{T}
        @test ps1.x[1] ≈ T(3) rtol=sqrt(eps(T))

        # Scale sweep: 3e-4 and 3e4
        for s in (T(3e-4), T(3e4))
            target = s .* T[1.2, -0.7]
            r_scale!(res, ps, _) = (res[1] = ps.a[1] - target[1];
                res[2] = ps.b[1] - target[2];
                res[3] = T(0.5) * (ps.a[1] + ps.b[1] - (target[1] + target[2]));
                res)
            ps_s₀ = NetworkParameters((a = T[s * T(0.3)], b = T[s * T(0.4)]))
            ps_s, st_s = solve(ParameterLeastSquaresProblem(r_scale!, 3), ps_s₀)
            @test st_s.code === GeometricOptimizers.SUCCESS
            @test ps_s.a[1] ≈ target[1] rtol=sqrt(eps(T))
            @test ps_s.b[1] ≈ target[2] rtol=sqrt(eps(T))
        end

        # Structured leaves: VectorStorageMatrix and all four AbstractLieAlgHorMatrix subtypes
        rng = Xoshiro(42)
        S_target = SymmetricMatrix(T.(randn(rng, 6)), 3)
        K_target = SkewSymMatrix(T.(randn(rng, 3)), 3)
        L_target = StrictlyLowerTriangular(T.(randn(rng, 3)), 3)
        U_target = StrictlyUpperTriangular(T.(randn(rng, 3)), 3)
        H_target = StiefelLieAlgHorMatrix(
            SkewSymMatrix(T.(randn(rng, 1)), 2), T.(randn(rng, 2, 2)), 4, 2)
        G_target = GrassmannLieAlgHorMatrix(T.(randn(rng, 2, 2)), 4, 2)
        Sp_target = SymplecticLieAlgHorMatrix(
            T.(randn(rng, 1, 1)),
            SymmetricMatrix(T.(randn(rng, 1)), 1),
            SymmetricMatrix(T.(randn(rng, 1)), 1),
            T.(randn(rng, 2, 2)), 4, 2)
        Bi_target = BiorthogonalLieAlgHorMatrix(
            T.(randn(rng, 2, 2)), T.(randn(rng, 2, 2)), T.(randn(rng, 2, 2)), 4, 2)
        ps_struct_target = NetworkParameters((
            S = S_target, K = K_target, L = L_target, U = U_target,
            H = H_target, G = G_target, Sp = Sp_target, Bi = Bi_target))
        v_target = first(flatten(ps_struct_target))
        ps_struct₀ = NetworkParameters((
            S = zeros(SymmetricMatrix{T}, 3),
            K = zeros(SkewSymMatrix{T}, 3),
            L = zeros(StrictlyLowerTriangular{T}, 3),
            U = zeros(StrictlyUpperTriangular{T}, 3),
            H = zeros(StiefelLieAlgHorMatrix{T}, 4, 2),
            G = zeros(GrassmannLieAlgHorMatrix{T}, 4, 2),
            Sp = zeros(SymplecticLieAlgHorMatrix{T}, 4, 2),
            Bi = zeros(BiorthogonalLieAlgHorMatrix{T}, 4, 2)))
        n_struct = flatlength(ps_struct₀)
        function r_struct!(res, ps, _)
            # Compare free parameters via matrix entries and fields so rebuild is exercised
            k = 1
            for j in 1:3, i in j:3

                res[k] = ps.S[i, j] - S_target[i, j]
                k += 1
            end
            for j in 1:3, i in (j + 1):3

                res[k] = ps.K[i, j] - K_target[i, j]
                k += 1
            end
            for j in 1:3, i in (j + 1):3

                res[k] = ps.L[i, j] - L_target[i, j]
                k += 1
            end
            for j in 2:3, i in 1:(j - 1)

                res[k] = ps.U[i, j] - U_target[i, j]
                k += 1
            end
            res[k] = ps.H.A.S[1] - H_target.A.S[1]
            k += 1
            for idx in eachindex(ps.H.B)
                res[k] = ps.H.B[idx] - H_target.B[idx]
                k += 1
            end
            for idx in eachindex(ps.G.B)
                res[k] = ps.G.B[idx] - G_target.B[idx]
                k += 1
            end
            res[k] = ps.Sp.A₁[1, 1] - Sp_target.A₁[1, 1]
            k += 1
            res[k] = ps.Sp.B₁.S[1] - Sp_target.B₁.S[1]
            k += 1
            res[k] = ps.Sp.C₁.S[1] - Sp_target.C₁.S[1]
            k += 1
            for idx in eachindex(ps.Sp.B)
                res[k] = ps.Sp.B[idx] - Sp_target.B[idx]
                k += 1
            end
            for (blk, tgt) in ((ps.Bi.A, Bi_target.A), (ps.Bi.B, Bi_target.B),
                (ps.Bi.C, Bi_target.C))
                for idx in eachindex(blk)
                    res[k] = blk[idx] - tgt[idx]
                    k += 1
                end
            end
            return res
        end
        ps_ss, st_ss = solve(
            ParameterLeastSquaresProblem(r_struct!, n_struct), ps_struct₀;
            f_reltol = 10 * eps(T), g_tol = 10 * eps(T))
        @test st_ss.code === GeometricOptimizers.SUCCESS
        @test ps_ss.S isa SymmetricMatrix{T}
        @test ps_ss.K isa SkewSymMatrix{T}
        @test ps_ss.L isa StrictlyLowerTriangular{T}
        @test ps_ss.U isa StrictlyUpperTriangular{T}
        @test ps_ss.H isa StiefelLieAlgHorMatrix{T}
        @test ps_ss.G isa GrassmannLieAlgHorMatrix{T}
        @test ps_ss.Sp isa SymplecticLieAlgHorMatrix{T}
        @test ps_ss.Bi isa BiorthogonalLieAlgHorMatrix{T}
        @test norm(first(flatten(ps_ss)) - v_target) ≤ 100 * eps(T) * norm(v_target)
    end
end

@testset "Non-finite residual and start handling" begin
    @testset "$T" for T in REAL_ELTYPES
        r_ok!(res, ps, _) = (res[1] = ps.a[1] - one(T); res[2] = ps.a[2] + one(T); res)
        prob_ok = ParameterLeastSquaresProblem(r_ok!, 2)
        for bad_val in (T(NaN), T(Inf), T(-Inf))
            ps_bad, st_bad = solve(prob_ok, NetworkParameters((a = T[bad_val, one(T)],)))
            @test st_bad.code === GeometricOptimizers.NONFINITE
            @test ps_bad isa NetworkParameters
            @test eltype(ps_bad.a) === T
        end

        for bad_val in (T(NaN), T(Inf), T(-Inf))
            r_bad!(res, ps, _) = (res[1] = bad_val; res[2] = ps.a[2]; res)
            ps_r, st_r = solve(
                ParameterLeastSquaresProblem(r_bad!, 2),
                NetworkParameters((a = T[1.0, 2.0],)))
            @test st_r.code === GeometricOptimizers.NONFINITE
            @test ps_r isa NetworkParameters
            @test eltype(ps_r.a) === T
        end
    end
end

@testset "Underdetermined m < n refusal without decay and ridge solution with decay" begin
    @testset "$T" for T in REAL_ELTYPES
        # Underdetermined network (m = 6 < n = 9) refuses without weight_decay
        ps_net₀ = _tanh_net_start(T)
        p_sub = _tanh_net_data(T, 6)
        prob_net_under = ParameterLeastSquaresProblem(_tanh_net_residual!, 6)
        method = GeometricSolvers.GaussNewton(;
            globalization = GeometricSolvers.LevenbergMarquardt())
        @test_throws r"^DimensionMismatch: LeastSquaresProblem: requires m >= n" init(
            prob_net_under, ps_net₀, method, p_sub)
        @test_throws r"^DimensionMismatch: LeastSquaresProblem: requires m >= n" solve(
            prob_net_under, ps_net₀, method, p_sub)

        # Nonlinear underdetermined network with weight_decay > 0 succeeds and reaches stationarity
        λ_nl = T(0.25)
        prob_net_wd = ParameterLeastSquaresProblem(
            _tanh_net_residual!, 6; weight_decay = λ_nl)
        ps_nl, st_nl = solve(prob_net_wd, ps_net₀, method, p_sub; max_iterations = 200)
        @test st_nl.code === GeometricOptimizers.SUCCESS
        layout_net = parameterlayout(ps_net₀)
        v_nl = first(flatten(ps_nl))
        obj_nl = function (v)
            r = similar(v, 6)
            _tanh_net_residual!(r, unflatten(layout_net, v), p_sub)
            return (sum(abs2, r) + λ_nl * sum(abs2, v)) / 2
        end
        g_nl = ForwardDiff.gradient(obj_nl, v_nl)
        @test norm(g_nl) ≤ sqrt(eps(T)) * max(one(T), norm(v_nl))

        # Linear underdetermined system m = 2, n = 5 against exact ridge (A'A + λI)⁻¹ A'b
        rng = Xoshiro(77)
        A = T.(randn(rng, 2, 5))
        b = T.(randn(rng, 2))
        λ = T(0.35)
        v_exact = (A' * A + λ * I) \ (A' * b)
        r_lin!(res, ps, _) = (res .= A * vcat(ps.x, ps.y) .- b; res)
        J_lin!(J, ps, _) = (J .= A; J)
        ps_lin₀ = NetworkParameters((x = zeros(T, 2), y = zeros(T, 3)))

        # Refused without weight_decay
        @test_throws r"^DimensionMismatch: LeastSquaresProblem: requires m >= n" solve(
            ParameterLeastSquaresProblem(r_lin!, 2), ps_lin₀, method)

        # AD Jacobian with weight_decay (appends √λ * v rows)
        ps_ad, st_ad = solve(
            ParameterLeastSquaresProblem(r_lin!, 2; weight_decay = λ), ps_lin₀, method)
        @test st_ad.code === GeometricOptimizers.SUCCESS
        err_ad = norm(first(flatten(ps_ad)) - v_exact)
        scale_exact = norm(v_exact)
        @test err_ad ≤ 1000 * eps(T) * scale_exact

        # Analytic Jacobian with weight_decay (fills bottom √λ * I block)
        ps_an, st_an = solve(
            ParameterLeastSquaresProblem(r_lin!, 2; jacobian = J_lin!, weight_decay = λ),
            ps_lin₀, method)
        @test st_an.code === GeometricOptimizers.SUCCESS
        err_an = norm(first(flatten(ps_an)) - v_exact)
        @test err_an ≤ 1000 * eps(T) * scale_exact

        # Rational and AbstractIrrational weight_decay convert to working precision T
        for wd_exact in (1 // 4, π)
            λ_exact = T(wd_exact)
            v_wd = (A' * A + λ_exact * I) \ (A' * b)
            ps_wd, st_wd = solve(
                ParameterLeastSquaresProblem(r_lin!, 2; weight_decay = wd_exact),
                ps_lin₀, method)
            @test st_wd.code === GeometricOptimizers.SUCCESS
            @test eltype(ps_wd.x) === T
            err_wd = norm(first(flatten(ps_wd)) - v_wd)
            scale_wd = norm(v_wd)
            @test err_wd ≤ 1000 * eps(T) * scale_wd
        end
    end
end

@testset "Analytic Jacobian and Jacobian residual-call counts" begin
    @testset "$T" for T in REAL_ELTYPES
        # Helper: count primal and dual calls to r! during a nonlinear least-squares solve
        for (n, expected_default_chunks) in ((9, 1), (15, 2))
            @test cld(n, clamp(ForwardDiff.pickchunksize(n), 1, n)) ==
                  expected_default_chunks
            rng = Xoshiro(100 + n)
            target = T.(randn(rng, n))
            m = n + 3

            function make_counted()
                primal = Ref(0)
                dual = Ref(0)
                function r!(res, ps, _)
                    v = ps.v
                    if eltype(v) <: AbstractFloat
                        primal[] += 1
                    else
                        dual[] += 1
                    end
                    for i in 1:n
                        res[i] = v[i] - target[i] + T(0.1) * (v[i]^2 - target[i]^2)
                    end
                    for i in (n + 1):m
                        k = i - n
                        res[i] = T(0.5) * (v[k] + v[k + 1] - target[k] - target[k + 1])
                    end
                    return res
                end
                return r!, primal, dual
            end

            ps₀ = NetworkParameters((v = zeros(T, n),))

            # (a) Default ForwardDiff chunk size
            r_def!, _, dual_def = make_counted()
            m_def = GeometricSolvers.GaussNewton(;
                globalization = GeometricSolvers.LevenbergMarquardt())
            ps_def, st_def = solve(ParameterLeastSquaresProblem(r_def!, m), ps₀, m_def)
            @test st_def.code === GeometricOptimizers.SUCCESS
            @test st_def isa GeometricSolvers.SolverStatus{T}
            @test eltype(ps_def.v) === T
            @test dual_def[] > 0
            @test dual_def[] % expected_default_chunks == 0
            n_jacs_def = dual_def[] ÷ expected_default_chunks

            # (b) Explicit chunksize = 3
            r_c3!, _, dual_c3 = make_counted()
            m_c3 = GeometricSolvers.GaussNewton(;
                globalization = GeometricSolvers.LevenbergMarquardt(),
                jacobian = AutoForwardDiff(; chunksize = 3))
            ps_c3, st_c3 = solve(ParameterLeastSquaresProblem(r_c3!, m), ps₀, m_c3)
            @test st_c3.code === GeometricOptimizers.SUCCESS
            @test st_c3 isa GeometricSolvers.SolverStatus{T}
            @test eltype(ps_c3.v) === T
            @test dual_c3[] == n_jacs_def * cld(n, 3)

            # (c) Analytic Jacobian: 0 dual calls, 1 J! call per Jacobian
            r_an!, _, dual_an = make_counted()
            j_calls = Ref(0)
            function J_an!(J, ps, _)
                j_calls[] += 1
                v = ps.v
                fill!(J, zero(T))
                for i in 1:n
                    J[i, i] = one(T) + T(0.2) * v[i]
                end
                for i in (n + 1):m
                    k = i - n
                    J[i, k] = T(0.5)
                    J[i, k + 1] = T(0.5)
                end
                return J
            end
            ps_an, st_an = solve(
                ParameterLeastSquaresProblem(r_an!, m; jacobian = J_an!), ps₀, m_def)
            @test st_an.code === GeometricOptimizers.SUCCESS
            @test st_an isa GeometricSolvers.SolverStatus{T}
            @test eltype(ps_an.v) === T
            @test dual_an[] == 0
            @test j_calls[] == n_jacs_def
            @test norm(ps_an.v - target) ≤ sqrt(eps(T))
        end
    end
end

@testset "Variable projection for linear_leaves" begin
    @testset "$T" for T in REAL_ELTYPES
        method = GeometricSolvers.GaussNewton(;
            globalization = GeometricSolvers.LevenbergMarquardt())

        # (1) network split into (w, b, c) with linear_leaves = :c
        # Note: tanh units are invariant under unit permutation and sign flip (w, b, c) -> (-w, -b, -c),
        # so compare the fitted network predictions on the held-out grid as well as residual norm.
        ps₀ = _tanh_net_start(T)
        p_net = _tanh_net_data(T)
        prob_joint = ParameterLeastSquaresProblem(_tanh_net_residual!, 21)
        prob_vp = ParameterLeastSquaresProblem(
            _tanh_net_residual!, 21; linear_leaves = :c)

        solver_vp = init(prob_vp, ps₀, method, p_net; max_iterations = 200)
        @test solver_vp.inner.prob isa GeometricSolvers.VariableProjection
        @test solver_vp.inner.prob.linear_inner === true

        ps_joint, st_joint = solve(prob_joint, ps₀, method, p_net; max_iterations = 200)
        ps_vp, st_vp = solve!(solver_vp)
        @test st_joint.code === GeometricOptimizers.SUCCESS
        @test st_vp.code === GeometricOptimizers.SUCCESS
        @test network_heldout(first(flatten(ps_joint))) ≤ sqrt(eps(T))
        @test st_vp.fnorm ≤ sqrt(eps(T)) * max(one(T), st_joint.fnorm) + sqrt(eps(T))
        @test network_heldout(first(flatten(ps_vp))) ≤ sqrt(eps(T))

        # (2) Identifiable separable model (distinct basis functions -> unique minimiser)
        # tested both without and with weight_decay > 0, and on nested / tuple-branched trees.
        t_grid = T.(range(-2.0, 2.0; length = 24))
        y_grid = T.(1.4 .* tanh.(1.1 .* t_grid .+ 0.25) .- 0.85 .* cos.(1.3 .* t_grid) .+
                    0.4)
        function r_two_layer!(res, ps, _)
            h1 = tanh.(ps.L1.W[1] .* t_grid .+ ps.L1.b[1])
            h2 = cos.(ps.L1.W[2] .* t_grid)
            res .= ps.L2.W[1] .* h1 .+ ps.L2.W[2] .* h2 .+ ps.L2.b[1] .- y_grid
            return res
        end
        ps_nl₀ = NetworkParameters((
            L1 = (W = T[0.9, 1.1], b = T[0.1]),
            L2 = (W = T[1.0, -0.5], b = T[0.2])))
        ps_nl_joint, st_nl_j = solve(
            ParameterLeastSquaresProblem(r_two_layer!, 24), ps_nl₀, method;
            max_iterations = 200)
        @test st_nl_j.code === GeometricOptimizers.SUCCESS

        for ll in (:L2, ((:L2, :W), (:L2, :b)))
            prob_l = ParameterLeastSquaresProblem(
                r_two_layer!, 24; linear_leaves = ll)
            sl = init(prob_l, ps_nl₀, method; max_iterations = 200)
            @test sl.inner.prob isa GeometricSolvers.VariableProjection
            @test sl.inner.prob.linear_inner === true
            ps_l, st_l = solve!(sl)
            @test st_l.code === GeometricOptimizers.SUCCESS
            @test norm(first(flatten(ps_l)) - first(flatten(ps_nl_joint))) ≤
                  sqrt(eps(T)) * max(one(T), norm(first(flatten(ps_nl_joint))))
        end

        # (3) linear_leaves AND weight_decay > 0
        λ = T(0.01)
        prob_joint_wd = ParameterLeastSquaresProblem(
            r_two_layer!, 24; weight_decay = λ)
        prob_vp_wd = ParameterLeastSquaresProblem(
            r_two_layer!, 24; weight_decay = λ, linear_leaves = :L2)
        ps_jwd, st_jwd = solve(prob_joint_wd, ps_nl₀, method; max_iterations = 200)
        ps_vwd, st_vwd = solve(prob_vp_wd, ps_nl₀, method; max_iterations = 200)
        @test st_jwd.code === GeometricOptimizers.SUCCESS
        @test st_vwd.code === GeometricOptimizers.SUCCESS
        @test norm(first(flatten(ps_vwd)) - first(flatten(ps_jwd))) ≤
              sqrt(eps(T)) * max(one(T), norm(first(flatten(ps_jwd))))

        # (3b) linear_leaves combined with analytic jacobian (with and without weight_decay)
        function J_two_layer!(J, ps, _)
            z1 = ps.L1.W[1] .* t_grid .+ ps.L1.b[1]
            h1 = tanh.(z1)
            sech2 = one(T) .- h1 .^ 2
            h2 = cos.(ps.L1.W[2] .* t_grid)
            s2 = sin.(ps.L1.W[2] .* t_grid)
            J[:, 1] .= ps.L2.W[1] .* sech2 .* t_grid
            J[:, 2] .= -ps.L2.W[2] .* s2 .* t_grid
            J[:, 3] .= ps.L2.W[1] .* sech2
            J[:, 4] .= h1
            J[:, 5] .= h2
            J[:, 6] .= one(T)
            return J
        end
        for (λ_an, ps_ref, J_type) in (
            (zero(T), ps_nl_joint, GeometricOptimizers._ParameterJacobian),
            (λ, ps_jwd, GeometricOptimizers._WeightedParameterJacobian))
            prob_vp_an = ParameterLeastSquaresProblem(
                r_two_layer!, 24; jacobian = J_two_layer!, weight_decay = λ_an,
                linear_leaves = :L2)
            solver_vp_an = init(prob_vp_an, ps_nl₀, method; max_iterations = 200)
            @test solver_vp_an.inner.prob isa GeometricSolvers.VariableProjection
            @test solver_vp_an.inner.prob.prob.J isa J_type
            ps_vp_an, st_vp_an = solve!(solver_vp_an)
            @test st_vp_an.code === GeometricOptimizers.SUCCESS
            @test norm(first(flatten(ps_vp_an)) - first(flatten(ps_ref))) ≤
                  sqrt(eps(T)) * max(one(T), norm(first(flatten(ps_ref))))
        end

        # (4) Tuple-branched path ((:layers, 2, :W), (:layers, 2, :b))
        function r_tuple_vp!(res, ps, _)
            h1 = tanh.(ps.layers[1].W[1] .* t_grid .+ ps.layers[1].b[1])
            h2 = cos.(ps.layers[1].W[2] .* t_grid)
            res .= ps.layers[2].W[1] .* h1 .+ ps.layers[2].W[2] .* h2 .+ ps.layers[2].b[1] .-
                   y_grid
            return res
        end
        ps_tup₀ = NetworkParameters((
            layers = ((W = T[0.9, 1.1], b = T[0.1]),
            (W = T[1.0, -0.5], b = T[0.2])),))
        ps_tup_vp, st_tup_vp = solve(
            ParameterLeastSquaresProblem(
                r_tuple_vp!, 24; linear_leaves = ((:layers, 2, :W), (:layers, 2, :b))),
            ps_tup₀, method; max_iterations = 200)
        @test st_tup_vp.code === GeometricOptimizers.SUCCESS
        @test norm(first(flatten(ps_tup_vp)) - first(flatten(ps_nl_joint))) ≤
              sqrt(eps(T)) * max(one(T), norm(first(flatten(ps_nl_joint))))
    end

    # Invalid linear_leaves selections at init/solve
    r_dummy!(res, ps, _) = (res .= zero(eltype(res)); res)
    ps_nested = NetworkParameters((
        L1 = (W = [1.0, 2.0], b = [3.0]),
        L2 = (W = [4.0], b = [5.0]),
        layers = ([6.0], (a = [7.0],))))

    # Unknown key
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" init(
        ParameterLeastSquaresProblem(r_dummy!, 10; linear_leaves = :unknown), ps_nested)
    # Out-of-bounds tuple index
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" init(
        ParameterLeastSquaresProblem(r_dummy!, 10; linear_leaves = ((:layers, 5),)),
        ps_nested)
    # Wrong step type for NamedTuple branch
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem: `linear_leaves` path .* expects a `Symbol` key at step 2" init(
        ParameterLeastSquaresProblem(r_dummy!, 10; linear_leaves = ((:L1, 1),)),
        ps_nested)
    # Wrong step type for tuple branch
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" init(
        ParameterLeastSquaresProblem(r_dummy!, 10; linear_leaves = ((:layers, :a),)),
        ps_nested)
    # Descending into a leaf
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" init(
        ParameterLeastSquaresProblem(r_dummy!, 10; linear_leaves = ((:L2, :W, :sub),)),
        ps_nested)
    # Duplicate selection
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" init(
        ParameterLeastSquaresProblem(r_dummy!, 10; linear_leaves = (:L2, :L2)), ps_nested)
    # Overlapping subtree and child
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" init(
        ParameterLeastSquaresProblem(r_dummy!, 10; linear_leaves = (:L2, (:L2, :W))),
        ps_nested)
    # Empty leaf selection
    ps_with_empty = NetworkParameters((a = Float64[], b = [1.0, 2.0]))
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" init(
        ParameterLeastSquaresProblem(r_dummy!, 5; linear_leaves = :a), ps_with_empty)
    # All-parameters selection
    @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" init(
        ParameterLeastSquaresProblem(
            r_dummy!, 10; linear_leaves = (:L1, :L2, :layers)),
        ps_nested)
end

@testset "HeldOutStopping integration with solve and solve!" begin
    @testset "$T" for T in REAL_ELTYPES
        # Slow-moving nonlinear problem taking ~15+ accepted steps so we can control heldout cleanly
        function r_slow!(res, ps, _)
            x = ps.x
            res[1] = x[1] - one(T)
            res[2] = T(10) * (x[2] - x[1]^2)
            res[3] = T(0.2) * (x[1] + x[2] - T(2))
            return res
        end
        prob = ParameterLeastSquaresProblem(r_slow!, 3)
        ps₀ = NetworkParameters((x = T[-1.2, 1.0],))

        # (a) Held-out loss drops at early step then rises; test both best = false and best = true
        for best_flag in (false, true)
            method = GeometricSolvers.GaussNewton(;
                globalization = GeometricSolvers.LevenbergMarquardt(),
                best = best_flag)
            seen_iterates = Vector{Vector{T}}()
            step_counter = Ref(0)
            # Held-out loss decreases on steps 1, 2 (best at step 2), then strictly rises on steps 3, 4, 5
            function ho_valley(ps)
                step_counter[] += 1
                push!(seen_iterates, copy(ps.x))
                k = step_counter[]
                return k <= 2 ? 10.0 - 3.0 * k : 4.0 + 2.0 * (k - 2)
            end
            stopping = HeldOutStopping(3)
            ps_sol, st = solve(
                prob, ps₀, method; heldout = ho_valley, stopping = stopping,
                max_iterations = 200)
            @test st isa GeometricSolvers.SolverStatus{T}
            @test eltype(ps_sol.x) === T
            @test st.code === GeometricOptimizers.STALLED
            @test stopping.checks == 5
            @test stopping.checks_since_best == 3
            @test stopping.best === 4.0
            @test length(seen_iterates) == 5
            # Returned iterate matches step 2 (the best held-out step) and differs from step 5
            @test ps_sol.x == seen_iterates[2]
            @test ps_sol.x != seen_iterates[5]
            # status.fnorm matches ‖r(ps_sol)‖ of the restored iterate, not the discarded final iterate
            r_best = zeros(T, 3)
            r_slow!(r_best, ps_sol, nothing)
            r_last = zeros(T, 3)
            r_slow!(r_last, NetworkParameters((x = seen_iterates[5],)), nothing)
            @test isapprox(st.fnorm, norm(r_best); rtol = 8 * eps(T))
            @test !isapprox(st.fnorm, norm(r_last); rtol = 1e-2)
        end

        # (a2) VariableProjection + HeldOutStopping restores both ps and status.fnorm
        method_vp = GeometricSolvers.GaussNewton(;
            globalization = GeometricSolvers.LevenbergMarquardt())
        ps_net₀ = _tanh_net_start(T)
        p_net = _tanh_net_data(T)
        prob_vp = ParameterLeastSquaresProblem(
            _tanh_net_residual!, 21; linear_leaves = :c)
        seen_vp = Vector{Vector{T}}()
        k_vp = Ref(0)
        function ho_vp(ps)
            k_vp[] += 1
            push!(seen_vp, first(flatten(ps)))
            return k_vp[] == 1 ? 1.0 : 2.0 + Float64(k_vp[])
        end
        ps_vph, st_vph = solve(prob_vp, ps_net₀, method_vp, p_net;
            heldout = ho_vp, stopping = HeldOutStopping(2), max_iterations = 200)
        @test st_vph isa GeometricSolvers.SolverStatus{T}
        @test st_vph.code === GeometricOptimizers.STALLED
        @test length(seen_vp) == 3
        @test first(flatten(ps_vph)) == seen_vp[1]
        @test first(flatten(ps_vph)) != seen_vp[end]
        r_vp_buf = zeros(T, 21)
        _tanh_net_residual!(r_vp_buf, ps_vph, p_net)
        @test isapprox(st_vph.fnorm, norm(r_vp_buf); rtol = 8 * eps(T))

        # (a3) weight_decay > 0 + HeldOutStopping restores both ps and augmented status.fnorm
        λ_ho = T(0.5)
        prob_wd_ho = ParameterLeastSquaresProblem(r_slow!, 3; weight_decay = λ_ho)
        seen_wd_ho = Vector{Vector{T}}()
        k_wd_ho = Ref(0)
        function ho_wd(ps)
            k_wd_ho[] += 1
            push!(seen_wd_ho, copy(ps.x))
            k = k_wd_ho[]
            return k <= 2 ? 10.0 - 3.0 * k : 4.0 + 2.0 * (k - 2)
        end
        ps_wd_ho, st_wd_ho = solve(prob_wd_ho, ps₀, method_vp;
            heldout = ho_wd, stopping = HeldOutStopping(3), max_iterations = 200)
        @test st_wd_ho isa GeometricSolvers.SolverStatus{T}
        @test st_wd_ho.code === GeometricOptimizers.STALLED
        @test length(seen_wd_ho) == 5
        @test ps_wd_ho.x == seen_wd_ho[2]
        @test ps_wd_ho.x != seen_wd_ho[5]
        r_wd_best = zeros(T, 3)
        r_slow!(r_wd_best, ps_wd_ho, nothing)
        fnorm_wd_best = sqrt(sum(abs2, r_wd_best) + λ_ho * sum(abs2, ps_wd_ho.x))
        r_wd_last = zeros(T, 3)
        r_slow!(r_wd_last, NetworkParameters((x = seen_wd_ho[5],)), nothing)
        fnorm_wd_last = sqrt(sum(abs2, r_wd_last) + λ_ho * sum(abs2, seen_wd_ho[5]))
        @test isapprox(st_wd_ho.fnorm, fnorm_wd_best; rtol = 8 * eps(T))
        @test !isapprox(st_wd_ho.fnorm, fnorm_wd_last; rtol = 1e-2)

        # (b) All held-out losses non-finite for patience steps with no prior finite loss
        method = GeometricSolvers.GaussNewton(;
            globalization = GeometricSolvers.LevenbergMarquardt())
        for bad in (NaN, Inf, -Inf)
            seen = Vector{Vector{T}}()
            ho_bad(ps) = (push!(seen, copy(ps.x)); bad)
            stopping = HeldOutStopping(3)
            ps_sol, st = solve(prob, ps₀, method; heldout = ho_bad, stopping = stopping,
                max_iterations = 200)
            @test st isa GeometricSolvers.SolverStatus{T}
            @test eltype(ps_sol.x) === T
            @test st.code === GeometricOptimizers.STALLED
            @test stopping.checks == 3
            @test stopping.best === Inf
            @test all(isfinite, ps_sol.x)
            @test ps_sol.x == seen[end]
        end

        # (c) Finite best at step 1 followed by patience non-finite checks restores step 1 and fnorm
        seen_c = Vector{Vector{T}}()
        k_c = Ref(0)
        function ho_then_bad(ps)
            k_c[] += 1
            push!(seen_c, copy(ps.x))
            return k_c[] == 1 ? 1.5 : (k_c[] == 2 ? NaN : Inf)
        end
        stopping_c = HeldOutStopping(2)
        ps_c, st_c = solve(
            prob, ps₀, method; heldout = ho_then_bad, stopping = stopping_c,
            max_iterations = 200)
        @test st_c isa GeometricSolvers.SolverStatus{T}
        @test st_c.code === GeometricOptimizers.STALLED
        @test stopping_c.checks == 3
        @test ps_c.x == seen_c[1]
        @test ps_c.x != seen_c[end]
        r_c = zeros(T, 3)
        r_slow!(r_c, ps_c, nothing)
        @test isapprox(st_c.fnorm, norm(r_c); rtol = 8 * eps(T))

        # (d) Natural SUCCESS returns the final iterate, not an earlier held-out step
        seen_d = Vector{Vector{T}}()
        k_d = Ref(0)
        function ho_monotone_up(ps)
            k_d[] += 1
            push!(seen_d, copy(ps.x))
            return Float64(k_d[])
        end
        stopping_d = HeldOutStopping(100)
        ps_d, st_d = solve(
            prob, ps₀, method; heldout = ho_monotone_up, stopping = stopping_d,
            f_abstol = 10 * eps(T), f_reltol = 10 * eps(T), g_tol = 10 * eps(T),
            max_iterations = 200)
        @test st_d isa GeometricSolvers.SolverStatus{T}
        @test st_d.code === GeometricOptimizers.SUCCESS
        @test length(seen_d) >= 2
        @test ps_d.x == seen_d[end]
        @test ps_d.x != seen_d[1]
        @test norm(ps_d.x - T[1, 1]) ≤ sqrt(eps(T))

        # (d2) Solver-initiated STALLED (step_converged) keeps final iterate even if stopping triggers on that closing step
        m_static = GeometricSolvers.GaussNewton(; globalization = GeometricSolvers.Static())
        seen_d2 = Vector{Vector{T}}()
        k_d2 = Ref(0)
        ho_d2(ps) = (k_d2[] += 1; push!(seen_d2, copy(ps.x)); Float64(k_d2[]))
        stopping_d2 = HeldOutStopping(2)
        ps_d2, st_d2 = solve(prob, ps₀, m_static; heldout = ho_d2, stopping = stopping_d2,
            x_abstol = T(2), f_abstol = zero(T), f_reltol = zero(T), g_tol = zero(T),
            max_iterations = 200)
        @test st_d2.code === GeometricOptimizers.STALLED
        @test length(seen_d2) == 3
        @test ps_d2.x == seen_d2[3]
        @test ps_d2.x != seen_d2[1]

        # (e) Reusing the same stopping instance resets it cleanly
        stopping_e = HeldOutStopping(2)
        # Prime stopping_e with a very low best so omitting reset! would stop after 2 steps
        stopping_e(-1e6)
        @test stopping_e.best === -1e6
        k_e = Ref(0)
        ho_dec(ps) = (k_e[] += 1; 100.0 - Float64(k_e[]))
        ps_e, st_e = solve(prob, ps₀, method; heldout = ho_dec, stopping = stopping_e,
            f_abstol = 10 * eps(T), f_reltol = 10 * eps(T), g_tol = 10 * eps(T),
            max_iterations = 200)
        @test st_e.code === GeometricOptimizers.SUCCESS
        @test norm(ps_e.x - T[1, 1]) ≤ sqrt(eps(T))
        @test stopping_e.checks == k_e[]
        @test stopping_e.best == 100.0 - Float64(k_e[])

        # Also test reuse through solve!(solver; ...) and solve!(solver, ps, p; ...)
        solver = init(prob, ps₀, method; max_iterations = 200)
        seen_s = Vector{Vector{T}}()
        k_s = Ref(0)
        ho_s(ps) = (k_s[] += 1; push!(seen_s, copy(ps.x)); k_s[] == 1 ? 2.0 : 5.0 + k_s[])
        ps_s1 = deepcopy(ps₀)
        _, st_s1 = solve!(solver, ps_s1, nothing; heldout = ho_s, stopping = stopping_e)
        @test st_s1.code === GeometricOptimizers.STALLED
        @test ps_s1.x == seen_s[1]
        @test solver.ps.x == seen_s[1]
        r_s1 = zeros(T, 3)
        r_slow!(r_s1, ps_s1, nothing)
        @test isapprox(st_s1.fnorm, norm(r_s1); rtol = 8 * eps(T))

        # (f) Half-specified heldout/stopping or wrong stopping type raises ArgumentError without mutation
        saved_ps = deepcopy(solver.ps)
        ps_probe = deepcopy(ps₀)
        stopping_f = HeldOutStopping(3)
        stopping_f(4.25)
        for kw in (
            (; heldout = ps -> 1.0),
            (; stopping = stopping_f),
            (; heldout = ps -> 1.0, stopping = 3),
            (; heldout = ps -> 1.0, stopping = x -> false))
            @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" solve(
                prob, ps₀, method; kw...)
            @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" solve!(
                solver; kw...)
            @test_throws r"^ArgumentError: ParameterLeastSquaresProblem:" solve!(
                solver, ps_probe, nothing; kw...)
            @test solver.ps == saved_ps
            @test ps_probe == ps₀
            @test stopping_f.best === 4.25
            @test stopping_f.checks === 1
            @test stopping_f.checks_since_best === 0
        end
    end
end
