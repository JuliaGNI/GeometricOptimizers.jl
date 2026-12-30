# Held-out early stopping criterion shared by least-squares solves and training loops.

"""
    HeldOutStopping(patience::Integer)

Early-stopping tracker for held-out validation losses. Call an instance `h(loss)` after each
accepted step or validation check; it returns `true` once `patience` consecutive checks fail to
strictly lower `h.best`.

# Fields

- `patience::Int`: number of consecutive non-improving checks required to trigger a stop (`>= 1`).
- `best::Float64`: smallest finite held-out loss seen since construction or the last
  [`GeometricOptimizers.reset!`](@ref), initialised to `Inf`.
- `checks_since_best::Int`: consecutive checks since `best` last strictly decreased.
- `checks::Int`: total number of checks recorded since construction or the last reset.

Non-finite losses (`NaN`, `Inf`, `-Inf`) count as checks without improvement and never overwrite
`best`. Passing a `Bool` raises an `ArgumentError` without mutating the tracker.

# Example

```jldoctest
julia> h = HeldOutStopping(2);

julia> h(1.5), h(1.2), h(1.2), h(1.3)
(false, false, false, true)

julia> h.best, h.checks_since_best, h.checks
(1.2, 2, 4)

julia> GeometricOptimizers.reset!(h); h.best, h.checks
(Inf, 0)
```
"""
mutable struct HeldOutStopping
    const patience::Int
    best::Float64
    checks_since_best::Int
    checks::Int
    function HeldOutStopping(patience::Integer)
        !(patience isa Bool) && 1 <= patience <= typemax(Int) || throw(ArgumentError(
            "HeldOutStopping: `patience` must be a positive integer in 1:$(typemax(Int)), got $(repr(patience))"))
        return new(Int(patience), Inf, 0, 0)
    end
end

function (h::HeldOutStopping)(loss::Real)
    loss isa Bool && throw(ArgumentError(
        "HeldOutStopping: held-out `loss` must be a non-Bool `Real`, got $(repr(loss))"))
    v = Float64(loss)
    h.checks += 1
    if isfinite(v) && v < h.best
        h.best = v
        h.checks_since_best = 0
    else
        h.checks_since_best += 1
    end
    return h.checks_since_best >= h.patience
end

"""
    reset!(h::HeldOutStopping) -> h

Reset `h` to its initial state (`best = Inf`, `checks_since_best = 0`, `checks = 0`) and return `h`.
"""
function reset!(h::HeldOutStopping)
    h.best = Inf
    h.checks_since_best = 0
    h.checks = 0
    return h
end
