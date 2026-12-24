using Documenter
using DocumenterVitepress
using GWBackground

const REPO = "github.com/binado/GWBackground.jl"

makedocs(;
    root = @__DIR__,
    sitename = "GWBackground.jl",
    modules = [GWBackground],
    checkdocs = :all,
    pages = [
        "Home" => "index.md",
        "Getting started" => "getting-started.md",
        "Examples" => [
            "Background spectrum" => "examples/spectrum.md",
            "Overlap reduction function" => "examples/orf.md",
        ],
        "User guide" => [
            "Noise models" => "noise-models.md",
            "Inference" => "inference.md",
        ],
        "API reference" => ["GWBackground" => "background.md"],
    ],
    format = MarkdownVitepress(;
        repo = REPO,
        devbranch = "main",
        devurl = "dev",
        inventory_version = string(pkgversion(GWBackground)),
    ),
)

if get(ENV, "GITHUB_ACTIONS", "") == "true" && !isempty(get(ENV, "GITHUB_TOKEN", ""))
    DocumenterVitepress.deploydocs(;
        root = @__DIR__,
        repo = REPO,
        branch = "gh-pages",
        devbranch = "main",
    )
end
