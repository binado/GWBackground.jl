using Documenter
using DocumenterVitepress
using GWBackground
using GWBackgroundInference
using GWPopulations

const REPO = "github.com/binado/GWBackground.jl"

makedocs(;
    root = @__DIR__,
    sitename = "GWBackground.jl",
    modules = [GWBackground, GWBackgroundInference, GWPopulations],
    checkdocs = :all,
    pages = [
        "Home" => "index.md",
        "Getting started" => "getting-started.md",
        "User guide" => [
            "Noise models" => "noise-models.md",
        ],
        "API reference" => [
            "GWBackground" => "background.md",
            "GWBackgroundInference" => "inference.md",
            "GWPopulations" => "populations.md",
        ],
    ],
    format = MarkdownVitepress(;
        repo = REPO,
        devbranch = "main",
        devurl = "dev",
        inventory_version = string(pkgversion(GWBackground)),
    ),
)

if get(ENV, "GITHUB_ACTIONS", "") == "true" && !isempty(get(ENV, "GITHUB_TOKEN", ""))
    DocumenterVitepress.deploydocs(; root = @__DIR__, repo = REPO, branch = "gh-pages", devbranch = "main")
end
