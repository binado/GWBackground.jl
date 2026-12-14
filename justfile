fmt:
    git ls-files -z -- '*.jl' | xargs -0 julia --project=@runic -m Runic --inplace

fmt-check:
    git ls-files -z -- '*.jl' | xargs -0 julia --project=@runic -m Runic --check

test:
    julia --project=GWPopulations -e 'using Pkg; Pkg.test()'
    julia --project=GWBackground -e 'using Pkg; Pkg.test()'

pluto threads='"auto"':
    julia -e 'using Pluto; Pluto.run(threads={{threads}})'

resolve package="GWBackground":
    julia --project={{package}} -e 'using Pkg; Pkg.resolve()'

repl project=".":
    julia --project={{project}}

sync-notebook:
    jupytext 'notebooks/*.ipynb' --to jl:percent
