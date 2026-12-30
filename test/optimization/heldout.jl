using GeometricOptimizers
using GeometricOptimizers: HeldOutStopping, reset!
using Test

include("../helpers/eltypes.jl")

@testset "HeldOutStopping constructor validation" begin
    @test_throws r"^ArgumentError: HeldOutStopping:" HeldOutStopping(0)
    @test_throws r"^ArgumentError: HeldOutStopping:" HeldOutStopping(-1)
    @test_throws r"^ArgumentError: HeldOutStopping:" HeldOutStopping(-100)
    @test_throws r"^ArgumentError: HeldOutStopping:" HeldOutStopping(true)
    @test_throws r"^ArgumentError: HeldOutStopping:" HeldOutStopping(false)
    @test_throws r"^ArgumentError: HeldOutStopping:" HeldOutStopping(Int128(10)^30)

    h = HeldOutStopping(Int32(3))
    @test h isa HeldOutStopping
    @test h.patience === 3
    @test h.best === Inf
    @test h.checks_since_best === 0
    @test h.checks === 0

    h1 = HeldOutStopping(1)
    @test h1.patience === 1
    @test h1.best === Inf
    @test h1.checks_since_best === 0
    @test h1.checks === 0

    hmax = HeldOutStopping(typemax(Int))
    @test hmax.patience === typemax(Int)
    @test hmax.best === Inf
end

@testset "HeldOutStopping lifecycle, ties, negative losses and reset!" begin
    h = HeldOutStopping(3)

    # First finite loss strictly improves from Inf
    @test !h(5.0)
    @test h.best === 5.0
    @test h.checks_since_best === 0
    @test h.checks === 1

    # Strict decrease resets checks_since_best
    @test !h(3.5)
    @test h.best === 3.5
    @test h.checks_since_best === 0
    @test h.checks === 2

    # Tie (loss == best) does not improve
    @test !h(3.5)
    @test h.best === 3.5
    @test h.checks_since_best === 1
    @test h.checks === 3

    # Increase increments checks_since_best
    @test !h(4.0)
    @test h.best === 3.5
    @test h.checks_since_best === 2
    @test h.checks === 4

    # Strict decrease resets checks_since_best back to 0 before hitting patience
    @test !h(2.0f0)
    @test h.best === 2.0
    @test h.checks_since_best === 0
    @test h.checks === 5

    # Three consecutive ties trigger stop on the 3rd check
    @test !h(2.0)
    @test h.checks_since_best === 1
    @test !h(2.0)
    @test h.checks_since_best === 2
    @test h(2.0)
    @test h.checks_since_best === 3
    @test h.checks === 8

    # Further non-improving calls continue returning true
    @test h(2.5)
    @test h.checks_since_best === 4
    @test h.checks === 9

    # reset! restores initial state and returns h
    @test reset!(h) === h
    @test h.patience === 3
    @test h.best === Inf
    @test h.checks_since_best === 0
    @test h.checks === 0

    # Negative finite losses and signed zero
    @test !h(-2.5)
    @test h.best === -2.5
    @test h.checks_since_best === 0
    @test !h(-7.25)
    @test h.best === -7.25
    @test h.checks_since_best === 0
    @test !h(-5.0)
    @test h.best === -7.25
    @test h.checks_since_best === 1

    # patience = 1 stops on the very first non-improving check
    h1 = HeldOutStopping(1)
    @test !h1(0.0)
    @test h1(-0.0)
    @test h1.checks_since_best === 1
    @test h1.checks === 2

    # Extreme finite magnitudes in Float32 and Float64
    for T in REAL_ELTYPES
        ht = HeldOutStopping(2)
        @test !ht(floatmax(T))
        @test ht.best === Float64(floatmax(T))
        @test !ht(floatmin(T))
        @test ht.best === Float64(floatmin(T))
        @test !ht(nextfloat(zero(T)))
        @test ht.best === Float64(nextfloat(zero(T)))
        @test !ht(zero(T))
        @test ht.best === 0.0
        @test !ht(-zero(T))
        @test ht(zero(T))
    end
end

@testset "HeldOutStopping non-finite losses and Bool refusal" begin
    # Every non-finite loss on the first check counts without improving
    for bad in (NaN, NaN32, Inf, Inf32, -Inf, -Inf32)
        h = HeldOutStopping(2)
        @test !h(bad)
        @test h.best === Inf
        @test h.checks_since_best === 1
        @test h.checks === 1

        @test h(bad)
        @test h.best === Inf
        @test h.checks_since_best === 2
        @test h.checks === 2
    end

    # Every non-finite loss after a finite best preserves best and counts toward patience
    for bad in (NaN, NaN32, Inf, Inf32, -Inf, -Inf32)
        h = HeldOutStopping(2)
        @test !h(1.25)
        @test h.best === 1.25
        @test !h(bad)
        @test h.best === 1.25
        @test h.checks_since_best === 1
        @test h(bad)
        @test h.best === 1.25
        @test h.checks_since_best === 2
        @test h.checks === 3
    end

    # Bool loss raises ArgumentError without mutating state
    h = HeldOutStopping(2)
    @test !h(3.0)
    for b in (true, false)
        @test_throws r"^ArgumentError: HeldOutStopping:" h(b)
        @test h.best === 3.0
        @test h.checks_since_best === 0
        @test h.checks === 1
    end
end
