#!/usr/bin/env julia
# Generate dark- and light-mode README animations for GeometricOptimizers.jl:
# Riemannian BFGS versus Riemannian GradientMethod on the Stiefel manifold St(3, 2)
# for the Brockett eigenvalue problem.
#
# Usage:
#   julia --project=docs scripts/readme_animations.jl --results-dir results
#   julia --project=docs scripts/readme_animations.jl --results-dir results --keyframes-only

using CairoMakie
using GeometricOptimizers
using LinearAlgebra
using Random

struct ThemeSpec
    name::String
    bg::String
    panel::String
    border::String
    grid::String
    text::String
    subtext::String
    geo::String
    std::String
    gold::String
end

const DARK_THEME = ThemeSpec(
    "dark",
    "#0D1117",
    "#131922",
    "#2A3546",
    "#1E293B",
    "#E6EDF3",
    "#94A2B6",
    "#38BDF8",
    "#FB923C",
    "#FEE047"
)

const LIGHT_THEME = ThemeSpec(
    "light",
    "#FFFFFF",
    "#F8FAFC",
    "#D8E0E9",
    "#E5EBF2",
    "#0F172A",
    "#54647B",
    "#0284C7",
    "#EA580C",
    "#CA8A04"
)

function find_img2webp()
    path = Sys.which("img2webp")
    path === nothing &&
        error("img2webp not found on PATH; install webp or pass --keyframes-only.")
    return path
end

function parse_args(args)
    results_dir = nothing
    keyframes_only = false
    i = 1
    while i <= length(args)
        if args[i] == "--results-dir"
            i < length(args) ||
                error("Missing value for --results-dir.")
            results_dir = String(args[i + 1])
            i += 2
        elseif startswith(args[i], "--results-dir=")
            results_dir = String(split(args[i], "="; limit = 2)[2])
            i += 1
        elseif args[i] == "--keyframes-only"
            keyframes_only = true
            i += 1
        else
            error("Unknown argument: $(args[i])")
        end
    end
    results_dir === nothing &&
        error("Pass --results-dir <dir> to specify the output directory.")
    isempty(results_dir) &&
        error("Pass a non-empty directory for --results-dir.")
    return (; results_dir, keyframes_only)
end

function style_axis!(ax, th::ThemeSpec)
    ax.backgroundcolor = th.panel
    ax.xgridcolor = th.grid
    ax.ygridcolor = th.grid
    ax.xgridwidth = 0.8
    ax.ygridwidth = 0.8
    ax.topspinecolor = th.border
    ax.bottomspinecolor = th.border
    ax.leftspinecolor = th.border
    ax.rightspinecolor = th.border
    ax.topspinevisible = true
    ax.rightspinevisible = true
    ax.xtickcolor = th.border
    ax.ytickcolor = th.border
    ax.xticklabelcolor = th.subtext
    ax.yticklabelcolor = th.subtext
    ax.xlabelcolor = th.text
    ax.ylabelcolor = th.text
    ax.titlecolor = th.text
    ax.titlesize = 13.5
    ax.xlabelsize = 12
    ax.ylabelsize = 12
    ax.xticklabelsize = 10.5
    ax.yticklabelsize = 10.5
    return ax
end

function build_header!(
        fig, th::ThemeSpec, title_str, subtitle_str, labels, colors, counter_obs)
    header = fig[1, 1:2] = GridLayout()

    left = header[1, 1] = GridLayout()
    Label(
        left[1, 1], title_str;
        color = th.text, fontsize = 18.5, font = :bold, halign = :left, tellwidth = false
    )
    Label(
        left[2, 1], subtitle_str;
        color = th.subtext, fontsize = 11.5, halign = :left, tellwidth = false
    )
    rowgap!(left, 2)

    right = header[1, 2] = GridLayout()
    leg_entries = [[LineElement(color = c, linewidth = 3.0),
                       MarkerElement(color = c, marker = :circle, markersize = 7)]
                   for c in colors]
    Legend(
        right[1, 1], leg_entries, labels;
        orientation = :horizontal, framevisible = false,
        labelcolor = th.text, labelsize = 12,
        patchsize = (22, 10), colgap = 14, halign = :right, tellwidth = false
    )
    Label(
        right[2, 1], counter_obs;
        color = th.subtext, fontsize = 11.5, halign = :right, tellwidth = false
    )
    rowgap!(right, 2)
    colsize!(header, 1, Relative(0.60))
    colsize!(header, 2, Relative(0.40))
    return header
end

function encode_webp(frames::Vector{String}, outpath::String, fps::Int)
    img2webp = find_img2webp()
    ms = round(Int, 1000 / fps)
    cmd_args = String["-loop", "0"]
    for (idx, f) in enumerate(frames)
        d = idx == length(frames) ? 1200 : ms
        push!(cmd_args, "-d", string(d), "-mixed", "-q", "82", "-m", "4", f)
    end
    push!(cmd_args, "-o", outpath)
    run(`$img2webp $cmd_args`)
    return outpath
end

# Orthographic projection of R^3 onto a clean 2D viewing plane
function project_3d(v::AbstractVector, az = 0.58, el = 0.38)
    ca, sa = cos(az), sin(az)
    ce, se = cos(el), sin(el)
    x = -sa * v[1] + ca * v[2]
    y = -se * ca * v[1] - se * sa * v[2] + ce * v[3]
    z = ce * ca * v[1] + ce * sa * v[2] + se * v[3]
    return (x, y, z)
end

function slerp_arc(u::AbstractVector, v::AbstractVector; n = 28)
    u_n = u / norm(u)
    v_n = v / norm(v)
    ω = acos(clamp(dot(u_n, v_n), -1.0, 1.0))
    if ω < 1e-8
        return [u_n for _ in 1:n]
    end
    s = sin(ω)
    return [(sin((1 - t) * ω) / s) .* u_n .+ (sin(t * ω) / s) .* v_n
            for t in range(0, 1; length = n)]
end

function run_stiefel_trace(Y₀_mat, F, algorithm; max_iters = 55)
    Y = StiefelManifold(copy(Y₀_mat))
    state = OptimizerState(algorithm, Y)
    opt = Optimizer(
        Y, F;
        algorithm = algorithm,
        linesearch = Backtracking(),
        max_iterations = max_iters,
        f_abstol = 1e-14,
        f_reltol = 1e-14,
        x_abstol = 1e-14
    )

    f0 = F(Y)
    GeometricOptimizers.initialize_state!(state, opt, Y, f0)

    Ys = [copy(Y.A)]
    fs = [f0]
    feas = [max(norm(Y.A' * Y.A - I), 1e-16)]

    f_cur = f0
    for _ in 1:max_iters
        GeometricOptimizers.increase_iteration_number!(state)
        known = GeometricOptimizers._solver_step!(Y, state, opt, f_cur)
        f_cur = known === nothing ? F(Y) : known
        GeometricOptimizers.update!(state, opt, Y, f_cur)
        push!(Ys, copy(Y.A))
        push!(fs, f_cur)
        push!(feas, max(norm(Y.A' * Y.A - I), 1e-16))
        st = GeometricOptimizers.OptimizerStatus(
            state, opt.cache, f_cur;
            config = GeometricOptimizers.config(opt)
        )
        GeometricOptimizers.meets_stopping_criteria(st, opt, state) && break
    end
    return (; Ys, fs, feas)
end

function compute_stiefel_data()
    # Symmetric matrix with rotated eigenbasis so the frame travels across S^2
    Q, _ = qr([1.0 0.7 -0.4; -0.5 1.1 0.6; 0.3 -0.6 1.2])
    Q = Matrix(Q)
    λ = [5.0, 2.2, 0.4]
    A = Symmetric(Q * Diagonal(λ) * Q')
    D = Diagonal([2.0, 1.0])
    f_star = -(2.0 * λ[1] + 1.0 * λ[2])

    F(Y) = -tr(Y' * A * Y * D)

    # Start far from the optimal orthonormal frame (e1, e2)
    rng = Xoshiro(42)
    Y₀_raw, _ = qr(randn(rng, 3, 2))
    Y₀ = Matrix(Y₀_raw)
    # Orient start cleanly in the front hemisphere of our projection
    if project_3d(Y₀[:, 1])[3] < 0
        Y₀[:, 1] .*= -1
    end
    if project_3d(Y₀[:, 2])[3] < 0
        Y₀[:, 2] .*= -1
    end

    tr_bfgs = run_stiefel_trace(Y₀, F, BFGS(); max_iters = 55)
    tr_gd = run_stiefel_trace(Y₀, F, GradientMethod(); max_iters = 55)

    # Exact target eigenvectors aligned in sign with converged BFGS frame
    e1 = Q[:, 1]
    e2 = Q[:, 2]
    if dot(e1, tr_bfgs.Ys[end][:, 1]) < 0
        e1 = -e1
    end
    if dot(e2, tr_bfgs.Ys[end][:, 2]) < 0
        e2 = -e2
    end

    gap_bfgs = [max(f - f_star, 1e-16) for f in tr_bfgs.fs]
    gap_gd = [max(f - f_star, 1e-16) for f in tr_gd.fs]

    return (; tr_bfgs, tr_gd, gap_bfgs, gap_gd, e1, e2, f_star)
end

function build_sphere_wireframe()
    curves = Vector{Vector{Point2f}}()
    # Equator + 2 latitude rings + 4 meridians
    for lat in (-0.45, 0.0, 0.45)
        pts = Point2f[]
        for φ in range(0, 2π; length = 120)
            v = [cos(lat) * cos(φ), cos(lat) * sin(φ), sin(lat)]
            x, y, z = project_3d(v)
            push!(pts, z >= -0.05 ? Point2f(x, y) : Point2f(NaN, NaN))
        end
        push!(curves, pts)
    end
    for lon in range(0, π; length = 5)[1:4]
        pts = Point2f[]
        for θ in range(0, 2π; length = 120)
            v = [sin(θ) * cos(lon), sin(θ) * sin(lon), cos(θ)]
            x, y, z = project_3d(v)
            push!(pts, z >= -0.05 ? Point2f(x, y) : Point2f(NaN, NaN))
        end
        push!(curves, pts)
    end
    return curves
end

function render_stiefel(data, th::ThemeSpec, outdir::String; keyframes_only::Bool)
    n_bfgs = length(data.gap_bfgs)
    n_gd = length(data.gap_gd)
    max_k = max(n_bfgs, n_gd) - 1

    # Smooth interpolation schedule across iterations (3 subframes per iter)
    substeps = 3
    t_vals = collect(range(0.0, Float64(max_k); length = max_k * substeps + 1))
    n_frames = length(t_vals)

    f_idx = Observable(1)
    counter_obs = @lift("iteration k = $(floor(Int, t_vals[$f_idx]))  (BFGS: $(n_bfgs - 1) iters)")

    fig = Figure(size = (960, 490), backgroundcolor = th.bg, figure_padding = (
        18, 22, 16, 16))
    build_header!(
        fig, th,
        "Riemannian Optimization on St(3, 2)",
        "Brockett objective −tr(Yᵀ A Y D) • StiefelManifold with Cayley retraction",
        ["Riemannian BFGS", "Riemannian Gradient"],
        [th.geo, th.std],
        counter_obs
    )

    body = fig[2, 1:2] = GridLayout()
    colgap!(body, 22)
    rowgap!(fig.layout, 10)

    # Left panel: Orthonormal frame (y₁, y₂) rotating on S²
    ax_sph = Axis(
        body[1, 1];
        title = "Orthonormal Frame (y₁, y₂) on S² ⊂ ℝ³",
        aspect = DataAspect()
    )
    style_axis!(ax_sph, th)
    hidedecorations!(ax_sph)
    xlims!(ax_sph, -1.24, 1.24)
    ylims!(ax_sph, -1.24, 1.24)

    # Sphere silhouette and subtle wireframe
    θs = range(0, 2π; length = 200)
    poly!(
        ax_sph, Point2f.(cos.(θs), sin.(θs));
        color = (th.border, th.name == "dark" ? 0.18 : 0.22),
        strokecolor = (th.subtext, 0.45), strokewidth = 1.4
    )
    for curve in build_sphere_wireframe()
        lines!(ax_sph, curve; color = (th.subtext, 0.20), linewidth = 0.9)
    end

    # Target eigenvectors (e₁*, e₂*) and their 90° geodesic arc
    arc_star = [Point2f(project_3d(v)[1:2]...) for v in slerp_arc(data.e1, data.e2)]
    lines!(ax_sph, arc_star; color = (th.gold, 0.65), linestyle = :dash, linewidth = 1.8)
    p_e1 = Point2f(project_3d(data.e1)[1:2]...)
    p_e2 = Point2f(project_3d(data.e2)[1:2]...)
    scatter!(ax_sph, [p_e1, p_e2]; color = (th.gold, 0.28), markersize = 20)
    scatter!(
        ax_sph, [p_e1, p_e2];
        color = th.gold, marker = :star5, markersize = 13,
        strokecolor = th.bg, strokewidth = 0.8
    )
    text!(ax_sph, p_e1[1] + 0.08, p_e1[2] + 0.07; text = "y₁*",
        color = th.gold, fontsize = 11.5, font = :bold)
    text!(ax_sph, p_e2[1] + 0.08, p_e2[2] - 0.12; text = "y₂*",
        color = th.gold, fontsize = 11.5, font = :bold)

    # Helper to interpolate column col_j along a trace at continuous iteration t
    function interp_col(Ys, t, col_j)
        k0 = min(floor(Int, t) + 1, length(Ys))
        k1 = min(k0 + 1, length(Ys))
        α = t - floor(t)
        v = (1 - α) .* Ys[k0][:, col_j] .+ α .* Ys[k1][:, col_j]
        return v / norm(v)
    end

    function trace_points(Ys, t, col_j)
        kmax = min(floor(Int, t) + 1, length(Ys))
        pts = [Point2f(project_3d(Ys[i][:, col_j])[1:2]...) for i in 1:kmax]
        push!(pts, Point2f(project_3d(interp_col(Ys, t, col_j))[1:2]...))
        return pts
    end

    # GradientMethod paths & frame
    lines!(ax_sph, @lift(trace_points(data.tr_gd.Ys, t_vals[$f_idx], 1));
        color = (th.std, 0.85), linewidth = 2.0)
    lines!(ax_sph, @lift(trace_points(data.tr_gd.Ys, t_vals[$f_idx], 2));
        color = (th.std, 0.65), linestyle = :dot, linewidth = 2.0)
    gd_arc = @lift begin
        u = interp_col(data.tr_gd.Ys, t_vals[$f_idx], 1)
        v = interp_col(data.tr_gd.Ys, t_vals[$f_idx], 2)
        [Point2f(project_3d(w)[1:2]...) for w in slerp_arc(u, v)]
    end
    lines!(ax_sph, gd_arc; color = (th.std, 0.55), linewidth = 1.6)
    scatter!(
        ax_sph,
        @lift([Point2f(project_3d(interp_col(data.tr_gd.Ys, t_vals[$f_idx], 1))[1:2]...),
            Point2f(project_3d(interp_col(data.tr_gd.Ys, t_vals[$f_idx], 2))[1:2]...)]);
        color = th.std, markersize = [10, 9], marker = [:circle, :diamond],
        strokecolor = th.bg, strokewidth = 1.2
    )

    # BFGS paths & frame
    lines!(ax_sph, @lift(trace_points(data.tr_bfgs.Ys, t_vals[$f_idx], 1)); color = th.geo, linewidth = 2.6)
    lines!(ax_sph, @lift(trace_points(data.tr_bfgs.Ys, t_vals[$f_idx], 2));
        color = (th.geo, 0.78), linestyle = :dot, linewidth = 2.2)
    bfgs_arc = @lift begin
        u = interp_col(data.tr_bfgs.Ys, t_vals[$f_idx], 1)
        v = interp_col(data.tr_bfgs.Ys, t_vals[$f_idx], 2)
        [Point2f(project_3d(w)[1:2]...) for w in slerp_arc(u, v)]
    end
    lines!(ax_sph, bfgs_arc; color = (th.geo, 0.85), linewidth = 2.2)
    scatter!(
        ax_sph,
        @lift([Point2f(project_3d(interp_col(data.tr_bfgs.Ys, t_vals[$f_idx], 1))[1:2]...),
            Point2f(project_3d(interp_col(data.tr_bfgs.Ys, t_vals[$f_idx], 2))[1:2]...)]);
        color = th.geo, markersize = [11, 10], marker = [:circle, :diamond],
        strokecolor = th.bg, strokewidth = 1.3
    )

    text!(
        ax_sph, -1.17, -1.16;
        text = "● y₁   ◆ y₂   arc: y₁ ⊥ y₂ (90°)",
        color = th.subtext, fontsize = 10.5, align = (:left, :bottom)
    )

    # Right panel: stacked optimality gap + manifold constraint
    right_col = body[1, 2] = GridLayout()
    rowgap!(right_col, 14)

    ax_gap = Axis(
        right_col[1, 1];
        title = "Objective Optimality Gap  f(Yₖ) − f*",
        ylabel = "f(Yₖ) − f*",
        yscale = log10
    )
    style_axis!(ax_gap, th)
    hidexdecorations!(ax_gap; grid = false)
    xlims!(ax_gap, 0, max_k + 1)
    ylims!(ax_gap, 3e-17, 40.0)

    k_bfgs = collect(0:(n_bfgs - 1))
    k_gd = collect(0:(n_gd - 1))

    lines!(
        ax_gap,
        @lift(k_gd[1:min(floor(Int, t_vals[$f_idx]) + 1, n_gd)]),
        @lift(data.gap_gd[1:min(floor(Int, t_vals[$f_idx]) + 1, n_gd)]);
        color = th.std, linewidth = 2.4
    )
    lines!(
        ax_gap,
        @lift(k_bfgs[1:min(floor(Int, t_vals[$f_idx]) + 1, n_bfgs)]),
        @lift(data.gap_bfgs[1:min(floor(Int, t_vals[$f_idx]) + 1, n_bfgs)]);
        color = th.geo, linewidth = 2.6
    )
    scatter!(
        ax_gap,
        @lift([k_gd[min(floor(Int, t_vals[$f_idx]) + 1, n_gd)]]),
        @lift([data.gap_gd[min(floor(Int, t_vals[$f_idx]) + 1, n_gd)]]);
        color = th.std, markersize = 7.5, strokecolor = th.bg, strokewidth = 1.1
    )
    scatter!(
        ax_gap,
        @lift([k_bfgs[min(floor(Int, t_vals[$f_idx]) + 1, n_bfgs)]]),
        @lift([data.gap_bfgs[min(floor(Int, t_vals[$f_idx]) + 1, n_bfgs)]]);
        color = th.geo, markersize = 8, strokecolor = th.bg, strokewidth = 1.1
    )

    ax_feas = Axis(
        right_col[2, 1];
        title = "Manifold Feasibility  ‖YₖᵀYₖ − I₂‖ (Frobenius)",
        xlabel = "Iteration k",
        ylabel = "‖YᵀY − I‖",
        yscale = log10,
        yticks = ([1e-16, 1e-14, 1e-12], ["10⁻¹⁶", "10⁻¹⁴", "10⁻¹²"])
    )
    style_axis!(ax_feas, th)
    xlims!(ax_feas, 0, max_k + 1)
    ylims!(ax_feas, 5e-17, 2e-12)

    lines!(
        ax_feas,
        @lift(k_gd[1:min(floor(Int, t_vals[$f_idx]) + 1, n_gd)]),
        @lift(data.tr_gd.feas[1:min(floor(Int, t_vals[$f_idx]) + 1, n_gd)]);
        color = th.std, linewidth = 2.0
    )
    lines!(
        ax_feas,
        @lift(k_bfgs[1:min(floor(Int, t_vals[$f_idx]) + 1, n_bfgs)]),
        @lift(data.tr_bfgs.feas[1:min(floor(Int, t_vals[$f_idx]) + 1, n_bfgs)]);
        color = th.geo, linewidth = 2.2
    )
    text!(
        ax_feas, max_k * 0.55, 2.2e-13;
        text = "exact retraction (~10⁻¹⁵)",
        color = th.subtext, fontsize = 10.5, align = (:center, :center)
    )

    colsize!(body, 1, Relative(0.47))
    colsize!(body, 2, Relative(0.53))
    rowsize!(right_col, 1, Relative(0.64))
    rowsize!(right_col, 2, Relative(0.36))

    mkpath(outdir)
    if keyframes_only
        f_idx[] = n_frames
        out = joinpath(outdir, "stiefel_optimization_$(th.name)_keyframe.png")
        save(out, fig; px_per_unit = 1.5)
        return out
    end

    frame_dir = mktempdir()
    frame_paths = String[]
    for k in 1:n_frames
        f_idx[] = k
        fp = joinpath(frame_dir, "frame_$(lpad(k, 4, '0')).png")
        save(fp, fig; px_per_unit = 1.25)
        push!(frame_paths, fp)
    end
    out = joinpath(outdir, "stiefel_optimization_$(th.name).webp")
    encode_webp(frame_paths, out, 22)
    rm(frame_dir; recursive = true, force = true)
    return out
end

function main(args = ARGS)
    opts = parse_args(args)
    opts.keyframes_only || find_img2webp()
    data = compute_stiefel_data()
    for th in (DARK_THEME, LIGHT_THEME)
        out = render_stiefel(data, th, opts.results_dir; keyframes_only = opts.keyframes_only)
        println("Wrote ", out, " (", round(filesize(out) / 1024; digits = 1), " KiB)")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
