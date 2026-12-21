# Repository Guidelines

Julia workspace for astrophysical stochastic gravitational-wave background (SGWB) modeling and inference. Prototyping phase: breaking changes are fine, backwards compatibility is not a concern.

## Layout

- `GWBackground/`: physics and array kernels, catalogs, Gaussian likelihoods, and Turing extension. See its `AGENTS.md`.
- `GWPopulations/`: source populations (`Population`, `coba`), QMC/i.i.d. sampling, and catalogue I/O. See its `AGENTS.md`.
- `notebooks/mcmc.jl`: the single, config-free production MCMC entry point; all settings live in its configuration cell.
- `scripts/`: developer utilities (chain tools, fixture generation, noise-curve sync).

## Commands

- `just fmt` / `just fmt-check` / `just lint`: format, check, or lint Julia sources with Fatou (`fatou.toml`); `prek install` runs the same checks on staged files.
- `just test`: run every package's suite through `Pkg.test()`.
- Narrow check: `julia --project=<Package>/test <Package>/test/test_<area>.jl`.
- `just pluto`: launch Pluto for the notebooks.

## Conventions

- Julia 1.13. Run `just fmt` before committing.
- Keep Unicode scientific identifiers (`Ωₘ`, `γ`, `Λ`, `R₀`, ...).
- Tests use `Test`, live beside each package as `test/test_<area>.jl`, and must be listed in that package's `test/runtests.jl`. Test-only dependencies go in `<Package>/test/Project.toml`, a workspace member.
- Run `just test` before opening a pull request.
- Commits and PR titles use Conventional Commits (`feat:`, `fix:`, `refactor!:` for breaking changes), imperative and scoped to one logical change.
- PRs: short summary, testing performed, links to issues; note behavior changes, fixture updates and performance-sensitive changes.

## Invariants

Enforce invariants in the code (types, constructors, dispatch), not in prose. Do not document an invariant in this file or in comments as a substitute for enforcing it; if a rule can only be stated as "callers must...", fix the type design instead, and report the offender.
