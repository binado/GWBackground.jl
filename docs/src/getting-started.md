# Getting started

Clone the repository and instantiate it with Julia 1.13:

```bash
git clone https://github.com/binado/GWBackground.jl
cd GWBackground.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Start Julia with `julia --project=.` from the repository root. Spectra and detector responses are evaluated on a vector or range of frequencies in Hz. For example, this range spans 20 to 100 Hz in 20 Hz steps:

```jldoctest
julia> using GWBackground

julia> frequencies = range(20, 100; length = 5);

julia> Tuple(frequencies)
(20.0, 40.0, 60.0, 80.0, 100.0)

julia> frequency_bin_width(frequencies)
20.0
```

For visual walkthroughs, see the [background spectrum and $\Omega_{\mathrm{GW}}$](examples/spectrum.md) and [overlap reduction function](examples/orf.md) examples. For an end-to-end inference example (including reloading JLD2 measurements, masking, and Turing conditioning), see [Gaussian likelihoods and inference](inference.md).
