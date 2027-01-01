# The step-size schedules of the training loop: their values, their range and what is refused.

using GeometricOptimizers
using GeometricOptimizers: _schedule, step_size
using Test

include("../helpers/eltypes.jl")

@testset "LinearDecay values, $T" for T in REAL_ELTYPES
    values(; kw...) = (s = LinearDecay(; η = one(T), kw...); [s(t) for t in 1:(s.n)])
    @test values(; n = 5, warmup = 2) == T[1 // 2, 1, 3 // 4, 1 // 2, 1 // 4]
    @test values(; n = 4) ≈ T[0.8, 0.6, 0.4, 0.2] rtol = 4 * eps(T)
    @test values(; n = 2, warmup = 2) == T[1 // 2, 1]
    @test values(; n = 1) == T[1 // 2]
    @test values(; n = 3, warmup = 1) ≈ T[1, 2 // 3, 1 // 3] rtol = 4 * eps(T)
    @test eltype(values(; n = 5, warmup = 2)) === T
    # the factor η, and an index of another integer type
    @test LinearDecay(; η = T(3), n = 5, warmup = 2)(Int32(3)) === T(9 // 4)
    @test @inferred(LinearDecay(; η = T(3), n = Int32(5))(1)) isa T
end

@testset "LinearDecay against BigFloat, $T" for T in REAL_ELTYPES
    for η in (3e-8, 3e8),
        (n, w) in ((1, 0), (1, 1), (7, 3), (10^7, 0), (10^7, 10^5),
            (10^7, 10^7))

        s = _schedule(T, LinearDecay(; η, n, warmup = w))
        for t in unique(filter(t -> 1 ≤ t ≤ n, (1, w, w + 1, n)))
            α = s(t)
            reference = t < w ? big(T(η)) * t / w : big(T(η)) * (n + 1 - t) / (n + 1 - w)
            @test α isa T
            @test abs(α - reference) ≤ 4 * eps(T) * reference
        end
    end
end

@testset "LinearDecay has no step outside its horizon" begin
    s = LinearDecay(; η = 1, n = 5)
    for t in (0, 6, 100)
        @test_throws r"^ArgumentError: the schedule index .* is outside 1:5" s(t)
    end
    for t in (false, true)
        @test_throws r"^ArgumentError: t must be a real number, not a Bool" s(t)
    end
end

@testset "what LinearDecay refuses" begin
    for η in (0, -1, NaN, Inf, -Inf)
        @test_throws r"^ArgumentError: .*η must be finite and positive" LinearDecay(; η, n = 2)
    end
    @test_throws r"^ArgumentError: η must be a real number, not a Bool" LinearDecay(;
        η = true, n = 2)
    @test_throws r"^ArgumentError: n must be a real number, not a Bool" LinearDecay(;
        η = 1, n = true)
    @test_throws r"^ArgumentError: warmup must be a real number, not a Bool" LinearDecay(;
        η = 1, n = 2, warmup = true)
    for n in (0, -3, typemax(Int))
        @test_throws r"^ArgumentError: n must satisfy 1 ≤ n < typemax\(Int\)" LinearDecay(;
            η = 1, n)
    end
    for warmup in (-1, 3)
        @test_throws r"^ArgumentError: warmup must satisfy" LinearDecay(; η = 1, n = 2, warmup)
    end
    # a step size that leaves the range of the element type of the parameters
    for η in (1e-60, 1e60)
        @test _schedule(Float64, LinearDecay(; η, n = 2)) isa LinearDecay{Float64}
        @test_throws r"^ArgumentError: η = .* in Float32" _schedule(
            Float32, LinearDecay(; η, n = 2))
    end
end

@testset "DecayingStatic as a callable, $T" for T in REAL_ELTYPES
    s = DecayingStatic(; η₁ = T(1e-2), η₂ = T(1e-4), n = 2)
    for t in 1:4
        @test s(t) === step_size(s, t)
    end
    # from the definition γᵗη₁ with γ = 1/10, past the horizon as well
    @test [s(t) for t in 1:4] ≈ T[1e-3, 1e-4, 1e-5, 1e-6] rtol = 16 * eps(T)
end

mutable struct CountingSchedule
    calls::Int
end
(s::CountingSchedule)(t) = 1 / (s.calls += 1)

@testset "the schedule of a training loop, $T" for T in REAL_ELTYPES
    @test _schedule(T, 0.1) === Returns(T(0.1))
    @test _schedule(T, 1) === Returns(one(T))
    @test _schedule(T, DecayingStatic()) isa DecayingStatic{T}
    @test _schedule(T, LinearDecay(; η = 0.1, n = 7, warmup = 3)) ===
          LinearDecay(; η = T(0.1), n = 7, warmup = 3)
    halving = t -> exp2(-t)
    @test _schedule(T, halving) === halving
    for s in (0.1, DecayingStatic(), LinearDecay(; η = big"0.1", n = 3), halving)
        @test isbits(_schedule(T, s))
    end
    for η in (0, -1, NaN, Inf)
        @test_throws r"^ArgumentError: step_size must be finite and positive" _schedule(T, η)
    end
    @test_throws r"^ArgumentError: step_size must be a real number, not a Bool" _schedule(T, true)
    @test_throws r"^ArgumentError: a step-size schedule is an `isbits` callable" _schedule(
        T, CountingSchedule(0))
    @test_throws r"^ArgumentError: `step_size` is a number or a callable" _schedule(T, Static(0.1))
end
