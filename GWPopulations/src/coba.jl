"""
    coba(mass; maximum_aligned_spin = 0.05, maximum_tidal_deformability = 2000) -> Population

Source-frame BNS population: the source-mass pair law `mass` (entry `source_frame_mass`,
columns `source_frame_mass_1/2`), uniform aligned spins `spin_1z`, `spin_2z`, uniform tidal
deformabilities `lambda_1`, `lambda_2`, and an isotropic `inclination`. Redshift is not part
of this law; see [`extrinsic`](@ref).
"""
function coba(
    mass::GWDistributions.SourceMassPairDistribution;
    maximum_aligned_spin::Real = 0.05,
    maximum_tidal_deformability::Real = 2000.0,
)
    spin = UniformAlignedSpin(; a_max = Float64(maximum_aligned_spin))
    tide = UniformTidal(; lambda_max = Float64(maximum_tidal_deformability))
    return Population(;
        source_frame_mass = mass,
        spin_1z = spin,
        spin_2z = spin,
        lambda_1 = tide,
        lambda_2 = tide,
        inclination = UniformCosine(),
    )
end
