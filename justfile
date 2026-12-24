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
    julia --project=. -e 'using Pkg; Pkg.test()'

resolve project=".":
    julia --project={{project}} -e 'using Pkg; Pkg.resolve()'

repl project=".":
    julia --project={{project}}
