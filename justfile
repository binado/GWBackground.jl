# Format everything in place with Fatou (CI enforces it).
fmt:
    fatou format .

# Fail if any file is not Fatou-formatted (what CI runs).
fmt-check:
    fatou format --check .

# Lint every Julia file with Fatou.
lint:
    fatou lint .

# Apply safe Fatou lint fixes in place (run `just fmt` afterward).
lint-fix:
    fatou lint --fix .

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
