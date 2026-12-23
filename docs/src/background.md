# GWBackground

```@meta
CurrentModule = GWBackground
```

```@autodocs
Modules = [GWBackground, GWBackground.ShotNoise]
```

Cosmology helpers such as `FlatLCDM` and `solve` are provided by
[Hubble.jl](https://github.com/binado/Hubble.jl) and are not
re-exported; import them from that package. Distance and volume tables are a
`CosmologySolution` from `solve(c; grid)`.
