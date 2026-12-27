# The cost of a step of the prototype against the present method of the same representation.
#
#     julia --startup-file=no --check-bounds=auto --project=<env> scripts/representations/measure.jl \
#         cell <file.csv> <round> <compare|control> <comparison> <cpu|metal> <Float32|Float64> <N>
#
# measures one cell in this process and appends one row to the file. The comparisons are those of
# `COMPARISONS` in `references.jl`; `control` compares the present method with itself. The columns are
# `COLUMNS` below. And
#
#     julia … measure.jl run <file.csv> <cpu|metal> <first round>:<last round> [text …]
#
# starts one new process per cell and round, one after the other, for the cells whose name holds each
# `text`. A round goes through all cells before the next begins, so a change of the load of the
# machine spreads over the cells.
#
# A step gets a recorded Euclidean gradient and a fixed step size and evaluates nothing. The 20
# gradients come from a run of the present method on the Brockett function, and both variants get the
# same ones. A sample is the time of the steps 11 to 20 of a replay, divided by 10. The samples come in
# pairs, one per variant, and the order swaps from pair to pair.

const DEVICE = ARGS[1] == "cell" ? ARGS[6] : ARGS[3]
const SIZES = (50, 200, 1000)
const COLUMNS = "round,kind,comparison,device,T,N,n,pairs,ratio_median,ratio_of_minima," *
                "present_median_us,prototype_median_us,present_min_us,prototype_min_us," *
                "present_host_bytes,prototype_host_bytes,present_device_bytes," *
                "prototype_device_bytes,load_start,load_end,julia,commit,KernelAbstractions," *
                "Metal,blas,blas_threads"

if ARGS[1] == "run"
    function cells(device)
        types = device == "cpu" ? ("Float64", "Float32") : ("Float32",)
        names = ("momentum_lift", "momentum_ambient", "lbfgs_lift", "lbfgs_ambient")
        compare = [("compare", c, device, T, string(N)) for c in names for T in types
                   for N in SIZES]
        # the present methods of the first three comparisons, in the first element type
        control = [("control", c, device, types[1], string(N)) for c in names[1:3]
                   for N in SIZES]
        vcat(compare, control)
    end

    file, device, rounds = ARGS[2], ARGS[3], parse.(Int, split(ARGS[4], ':'))
    chosen = filter(c -> all(text -> occursin(text, join(c, ' ')), ARGS[5:end]), cells(device))
    isfile(file) || write(file, COLUMNS, '\n')
    for round in rounds[1]:rounds[end], cell in chosen

        flags = `--startup-file=no --check-bounds=auto --project=$(Base.active_project())`
        command = `$(Base.julia_cmd()[1]) $flags $(@__FILE__) cell $file $round $(collect(cell))`
        ok = success(pipeline(command; stdout, stderr))
        println(ok ? "done   " : "FAILED ", round, ' ', join(cell, ' '))
        flush(stdout)
    end
    println("all cells ran")
    exit()
end

if DEVICE == "metal"
    using Metal
end
using KernelAbstractions: KernelAbstractions, get_backend
using LinearAlgebra: BLAS
using Random: Random
using Statistics: median

include(joinpath(@__DIR__, "references.jl"))

const STEPS, WARM = 20, 10
const MIN_PAIRS, MAX_PAIRS, MIN_SECONDS = 20, 400, 5.0

synchronize(Y) = KernelAbstractions.synchronize(get_backend(Y.A))

# the time of one step in seconds, over the steps after the first `WARM` ones
function sample!(Y, start, stepper, gradients)
    restart!!(stepper)
    copyto!(Y.A, start.A)
    for i in 1:WARM
        advance!(Y, stepper, gradients[i])
    end
    synchronize(Y)
    t = time_ns()
    for i in (WARM + 1):STEPS
        advance!(Y, stepper, gradients[i])
    end
    synchronize(Y)
    (time_ns() - t) / 1.0e9 / (STEPS - WARM)
end

host_bytes(Y, stepper, G) = @allocated advance!(Y, stepper, G)
@static if DEVICE == "metal"
    device_bytes(Y, stepper, G) = Metal.@allocated advance!(Y, stepper, G)
else
    device_bytes(Y, stepper, G) = 0
end

# the smallest count over the steps after the first `WARM` ones of five replays
function fewest_bytes(count, Y, start, stepper, gradients)
    fewest = typemax(Int)
    for _ in 1:5
        restart!!(stepper)
        copyto!(Y.A, start.A)
        for i in 1:STEPS
            bytes = count(Y, stepper, gradients[i])
            i > WARM && (fewest = min(fewest, bytes))
        end
    end
    fewest
end

function record(present, p)
    Y = StiefelManifold(copy(p.start.A))
    restart!!(present)
    map(1:STEPS) do _
        G = gradient(p, Y)
        advance!(Y, present, G)
        G
    end
end

function pairs_of_samples(Y, start, a, b, gradients)
    for stepper in (a, b), _ in 1:2

        sample!(Y, start, stepper, gradients)
    end
    ta, tb, spent = Float64[], Float64[], 0.0
    while length(ta) < MIN_PAIRS || (spent < MIN_SECONDS && length(ta) < MAX_PAIRS)
        if iseven(length(ta))
            push!(ta, sample!(Y, start, a, gradients))
            push!(tb, sample!(Y, start, b, gradients))
        else
            push!(tb, sample!(Y, start, b, gradients))
            push!(ta, sample!(Y, start, a, gradients))
        end
        spent += (ta[end] + tb[end]) * (STEPS - WARM)
    end
    ta, tb
end

version(M) = string(pkgversion(M))

function measure(file, round, kind, comparison, device, T, N; n = 10)
    BLAS.set_num_threads(1)
    load_start = Sys.loadavg()[1]
    p = Brockett(T, N, n; todevice = device == "metal" ? MtlArray : identity)
    make_present, make_prototype = COMPARISONS[comparison]
    # the generator gives the section of a lift, so both variants start from the same one
    seeded(make) = (Random.seed!(1); make(p.start))
    present = seeded(make_present)
    other = seeded(kind == "control" ? make_present : make_prototype)
    gradients = record(present, p)
    Y = StiefelManifold(copy(p.start.A))
    a, b = pairs_of_samples(Y, p.start, present, other, gradients)
    bytes = [fewest_bytes(count, Y, p.start, stepper, gradients)
             for count in (host_bytes, device_bytes) for stepper in (present, other)]
    commit = readchomp(Cmd(`git rev-parse --short HEAD`; dir = @__DIR__))
    us(t) = round_digits(1.0e6 * t)
    row = (
        round, kind, comparison, device, T, N, n, length(a), round_digits(median(b ./ a)),
        round_digits(minimum(b) / minimum(a)), us(median(a)), us(median(b)), us(minimum(a)),
        us(minimum(b)), bytes..., load_start, Sys.loadavg()[1], VERSION, commit,
        version(KernelAbstractions), device == "metal" ? version(Metal) : "",
        basename(BLAS.get_config().loaded_libs[1].libname), BLAS.get_num_threads())
    open(io -> println(io, join(row, ',')), file, "a")
    println(join(row, ','))
end

round_digits(x) = round(x; sigdigits = 5)

let (_, file, round, kind, comparison, device, T, N) = ARGS
    measure(
        file, round, kind, Symbol(comparison), device, T == "Float32" ? Float32 : Float64,
        parse(Int, N))
end
