# The state update of `BFGS` transports its section in the optimizer's `RetractionWorkspace`, as every
# other `update_section!` on the step path does. Without one the retraction is taken in fresh
# `N × N` arrays once per iteration of every quasi-Newton solve on a manifold, so the bytes of one
# `update!` grow with `N`; with one they do not. And the section is the one the transport without a
# workspace writes: to the bit at `N = 40`, and to the rounding of one addition at `N = 400`, where the
# two sum their products differently (see the second testset).

using GeometricOptimizers
using GeometricOptimizers: update!, solver_step!, increase_iteration_number!,
                           initialize_state!,
                           problem, value, section, update_section!, GlobalSection
using Test
import Random

include("../../../helpers/eltypes.jl")
include("../../../helpers/allocations.jl")

manifold(::Val{:Stiefel}) = StiefelManifold
manifold(::Val{:Grassmann}) = GrassmannManifold

# an optimizer and a state one iteration into a solve, at the point `x` that iteration produced
function stepped(lift, ::Type{T}, N, retraction) where {T}
    Random.seed!(1234)
    x = rand(Random.Xoshiro(N), manifold(Val(lift)){T}, N, 3)
    F(Z) = sum(abs2, Z .- T(0.3)) + sum(sin.(Z))
    opt = Optimizer(x, F; algorithm = BFGS(), retraction = retraction)
    state = OptimizerState(BFGS(), x)
    initialize_state!(state)
    increase_iteration_number!(state)
    solver_step!(x, state, opt)
    (opt = opt, state = state, x = x, f = value(problem(opt), x))
end

# `update!` transports `section(state)` in place, so each of the 5 warm readings starts from a
# fresh copy of `state`.
function _measured_update!(state, opt, x, f, n::Int = 5)
    minimum(1:n) do _
        min_allocated(1, update!, deepcopy(state), opt, x, f)
    end
end

@testset "one BFGS state update allocates the same at N = 40 and N = 400, $lift, $T" for lift in (:Stiefel,
        :Grassmann),
    T in REAL_ELTYPES

    # under the tolerance of `test/helpers/allocations.jl`; one `N × N` buffer at `N = 40` is
    # 6 400 bytes in `Float32`, well above it
    for retraction in (Cayley(), Geodesic())
        small, large = stepped(lift, T, 40, retraction), stepped(lift, T, 400, retraction)
        before_λ = copy(section(large.state).λ)
        @test n_independent(_measured_update!(small.state, small.opt, small.x, small.f),
            _measured_update!(large.state, large.opt, large.x, large.f))
        @test section(large.state).λ == before_λ
        @test min_allocated(collect, large.x.A) > 0
        @test eltype(section(large.state).Y) == T
    end
end

@testset "the BFGS state update writes the section the transport without a workspace writes, $lift, $T" for lift in (:Stiefel,
        :Grassmann),
    T in REAL_ELTYPES

    for retraction in (Cayley(), Geodesic()), N in (40, 400)

        s = stepped(lift, T, N, retraction)
        before = deepcopy(section(s.state))
        update!(s.state, s.opt, s.x, s.f)

        expected = deepcopy(before)
        update_section!(expected, s.state.s, retraction, nothing)
        @test eltype(section(s.state).λ) == T
        @test eltype(section(s.state).Y) == T
        if N == 40
            @test section(s.state).Y.A == expected.Y.A
            @test section(s.state).λ == expected.λ
        else
            @test isapprox(section(s.state).Y.A, expected.Y.A; rtol = 100eps(T))
            # The cause is the five-argument `mul!`: the workspace adds the second product into the
            # first, and without one the two products are summed after. Where the BLAS splits the
            # inner dimension `N - n = 397` into blocks, the two forms round differently, by one
            # addition per block and entry: `100eps(T)` relative, in both precisions. Where it fits
            # in one block, as `N - n = 37` above, they agree to the bit; the block size depends on
            # the BLAS and the CPU.
            @test isapprox(section(s.state).λ, expected.λ; rtol = 100eps(T))
        end
    end
end
