# Format tracked Julia files in place with Fatou (CI enforces it).
fmt:
    git ls-files -z -- '*.jl' | xargs -0 fatou format

# Fail if any tracked file is not Fatou-formatted (what CI runs).
fmt-check:
    git ls-files -z -- '*.jl' | xargs -0 fatou format --check

# Lint every tracked Julia file with Fatou.
lint:
    git ls-files -z -- '*.jl' | xargs -0 fatou lint

# Apply safe Fatou lint fixes in place (run `just fmt` afterward).
lint-fix:
    git ls-files -z -- '*.jl' | xargs -0 fatou lint --fix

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
