using GeometricOptimizers
using Documenter
using DocumenterCitations
using DocumenterInterLinks
using Markdown
using SimpleSolvers
import Bibliography

links = InterLinks(
    # `NeuralNetworkParameters` owns the parameter container, and this package's docstrings name it:
    # [`OptimizerSolution`](@ref) is a union with `NetworkParameters{T}` in it, and
    # [`RiemannianGradient`](@ref) explains its own existence in terms of who owns which type. Both
    # `@extref` it, and without this entry both are a `:external_cross_references` build failure.
    "NeuralNetworkParameters" => (
        "https://juliagni.github.io/NeuralNetworkParameters.jl/stable",
        "https://juliagni.github.io/NeuralNetworkParameters.jl/stable/objects.inv",
        joinpath(@__DIR__, "inventories", "NeuralNetworkParameters.toml")
    ),
    "SimpleSolvers" => (
        "https://juliagni.github.io/SimpleSolvers.jl/stable",
        "https://juliagni.github.io/SimpleSolvers.jl/stable/objects.inv",
        joinpath(@__DIR__, "inventories", "SimpleSolvers.toml")
    ),
    # The manifold and optimizer chapters moved here from `GeometricMachineLearning` in
    # GeometricMachineLearning#239, and a handful of their cross-references point at chapters that
    # stayed there — the pullback machinery, the SympNet and transformer architectures. Those are
    # neural-network material and do not belong here, so the references are kept as references.
    # This is a documentation-only edge: nothing under `src/` or `test/` may depend on GML, and
    # nothing does. `DocumenterInterLinks` reads a published `objects.inv`, not a local build, so
    # linking both ways creates no build-order cycle.
    "GeometricMachineLearning" => (
        "https://juliagni.github.io/GeometricMachineLearning.jl/latest",
        "https://juliagni.github.io/GeometricMachineLearning.jl/latest/objects.inv",
        joinpath(@__DIR__, "inventories", "GeometricMachineLearning.toml")
    )
)

# The chapters that moved here from `GeometricMachineLearning` state their definitions, theorems and
# proofs through these, so that one source renders as an admonition in HTML and as a LaTeX
# environment in the PDF build. They are `Main.`-qualified from the pages, which is why they are
# defined at top level here rather than in a module.
const output_type = isempty(ARGS) ? :html : ARGS[1] == "html_output" ? :html : :latex

function theorem(statement::String, name::Nothing; label::Union{Nothing, String} = nothing)
    if Main.output_type == :html
        Markdown.parse("""!!! info "Theorem"
            \t $(statement)""")
    else
        theorem_label = isnothing(label) ? "" : raw"\label{th:" * label * raw"}"
        Markdown.parse(raw"\begin{thrm}" * statement * theorem_label * raw"\end{thrm}")
    end
end

function theorem(statement::String, name::String; label::Union{Nothing, String} = nothing)
    if Main.output_type == :html
        Markdown.parse("""!!! info "Theorem ($(name))"
            \t $(statement)""")
    else
        theorem_label = isnothing(label) ? "" : raw"\label{th:" * label * raw"}"
        Markdown.parse(raw"\begin{thrm}[" * name * "]" * statement * theorem_label *
                       raw"\end{thrm}")
    end
end

function theorem(statement::String; name::Union{Nothing, String} = nothing,
        label::Union{Nothing, String} = nothing)
    theorem(statement, name; label = label)
end

function definition(statement::String; label::Union{Nothing, String} = nothing)
    if Main.output_type == :html
        Markdown.parse("""!!! info "Definition"
            \t $(statement)""")
    else
        theorem_label = isnothing(label) ? "" : raw"\label{def:" * label * raw"}"
        Markdown.parse(raw"\begin{dfntn}" * statement * theorem_label * raw"\end{dfntn}")
    end
end

function example(statement::String; label::Union{Nothing, String} = nothing)
    if Main.output_type == :html
        Markdown.parse("""!!! info "Example"
            \t $(statement)""")
    else
        theorem_label = isnothing(label) ? "" : raw"\label{xmpl:" * label * raw"}"
        Markdown.parse(raw"\begin{xmpl}" * statement * theorem_label * raw"\end{xmpl}")
    end
end

function remark(statement::String; label::Union{Nothing, String} = nothing)
    if Main.output_type == :html
        Markdown.parse("""!!! tip "Remark"
            \t $(statement)""")
    else
        theorem_label = isnothing(label) ? "" : raw"\label{rmrk:" * label * raw"}"
        Markdown.parse(raw"\begin{rmrk}" * statement * theorem_label * raw"\end{rmrk}")
    end
end

function proof(statement::String)
    if Main.output_type == :html
        Markdown.parse("""!!! details "Proof"
            \t $(statement)""")
    else
        Markdown.parse(raw"\begin{proof}" * statement * raw"\end{proof}")
    end
end

function sphere(r, C)   # r: radius; C: center [cx,cy,cz]
    n = 100
    u = range(-π, π; length = n)
    v = range(0, π; length = n)
    x = C[1] .+ r * cos.(u) * sin.(v)'
    y = C[2] .+ r * sin.(u) * sin.(v)'
    z = C[3] .+ r * ones(n) * cos.(v)'
    x, y, z
end

# this is needed if we have multiline definitions or proofs

# the indentation the multi-line `Main.definition`/`Main.theorem` bodies are written with
const indentation = output_type == :html ? "\t" : ""

bib = CitationBibliography(joinpath(@__DIR__, "src", "GeometricOptimizers.bib"))
Bibliography.sort_bibliography!(bib.entries, :nyt)  # name-year-title

DocMeta.setdocmeta!(GeometricOptimizers, :DocTestSetup, :(using GeometricOptimizers); recursive = true)

makedocs(;
    plugins = [bib, links],
    modules = [GeometricOptimizers],
    authors = "Michael Kraus",
    repo = "https://github.com/JuliaGNI/GeometricOptimizers.jl/blob/{commit}{path}#{line}",
    sitename = "GeometricOptimizers.jl",
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://JuliaGNI.github.io/GeometricOptimizers.jl",
        repolink = "https://github.com/JuliaGNI/GeometricOptimizers.jl",
        edit_link = "main",
        # The moved chapters include each of their figures twice, once per theme; without
        # GeometricFigures' `figures.css` both variants render, stacked. It hides the `_light`/`_dark`
        # image that does not belong to the active theme, the TikZ figures linked from
        # GeometricFigures and the CairoMakie pairs drawn by `@example` blocks alike.
        assets = [
            "assets/extra_styles.css",
            asset("https://juliagni.github.io/GeometricFigures.jl/figures.css"; islocal = false)
        ]
    ),
    pages = [
        "Home" => "index.md",
        # The `Manifolds`, `Special Matrices` and `Optimizers` chapters came over from
        # `GeometricMachineLearning` with the types they describe; see GeometricMachineLearning#239.
        "Manifolds" => [
            "Concepts from General Topology" => "manifolds/basic_topology.md",
            "Metric and Vector Spaces" => "manifolds/metric_and_vector_spaces.md",
            "Foundations of Differential Manifolds" => "manifolds/inverse_function_theorem.md",
            "General Theory on Manifolds" => "manifolds/manifolds.md",
            "Differential Equations and the EAU theorem" => "manifolds/existence_and_uniqueness_theorem.md",
            "Riemannian Manifolds" => "manifolds/riemannian_manifolds.md",
            "Homogeneous Spaces" => "manifolds/homogeneous_spaces.md",
            "The Biorthogonal Manifold" => "manifolds/biorthogonal_manifold.md"
        ],
        "Special Matrices" => [
            "Symmetric, Skew-Symmetric and Triangular Matrices" => "special_matrices.md",
            "Global Tangent Spaces" => "global_tangent_spaces.md"
        ],
        "Optimizers" => [
            "Optimization Problems" => "optimization_problems.md",
            "The Trust Region" => "trust_region.md",
            "Least-Squares Parameter Fits" => "least_squares.md",
            "The Proximal Gradient Method" => "proximal_gradient.md",
            "Checking Derivatives and Retractions" => "checkers.md",
            "Optimization on Homogeneous Spaces" => "manifold_optimizers.md",
            "Retractions" => "retractions.md",
            "Exponential Algorithms" => "exponential_algorithms.md",
            "Parallel Transport" => "parallel_transport.md",
            "Optimizer Methods" => "optimizer_methods.md",
            "Limited-Memory BFGS" => "lbfgs.md",
            "The Training Step" => "training_step.md",
            "Observing Optimizer Phases" => "observers.md"
        ],
        "Linesearch" => [
            "Linesearch" => "linesearch.md",
            "Linesearches on Manifolds" => "linesearch_on_manifolds.md",
            "Weight Decay on Manifolds" => "weight_decay.md"
        ],
        "Examples" => [
            "Row-Sparse Subspaces on the Grassmann Manifold" => "examples/sparse_grassmann.md"
        ],
        "References" => "references.md",
        # The docstrings are split into seven pages by topic, so that no page reaches Documenter's
        # default 200 KiB `size_threshold`; those of `src/optimization/` are on the page
        # "Optimization Core" below and on the pages "Optimization Problems", "The Trust Region",
        # "Least-Squares Parameter Fits", "The Proximal Gradient Method", "The Training Step" and
        # "Checking Derivatives and Retractions". Each page's `@autodocs` block lists its source
        # files; `Pages` matches by `endswith`, so each entry starts with `/` to match at a
        # directory boundary. A docstring on no page fails the build in `checkdocs`, and one on two
        # pages fails it as a duplicate. An entry that matches no file, such as one left behind by a
        # renamed file, fails nothing.
        "API" => [
            "Overview" => "api/index.md",
            "Manifolds" => "api/manifolds.md",
            "Special Matrices" => "api/special_matrices.md",
            "Retractions" => "api/retractions.md",
            "Optimizers" => "api/optimizers.md",
            "Optimizer Methods" => "api/optimizer_methods.md",
            "Optimization Core" => "api/optimization_core.md",
            "Linesearch" => "api/linesearch.md"
        ]
    ]
)

deploydocs(;
    repo = "github.com/JuliaGNI/GeometricOptimizers.jl",
    devurl = "latest",
    devbranch = "main"
)
