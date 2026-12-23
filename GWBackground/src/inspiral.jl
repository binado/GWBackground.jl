# Closed-form Newtonian inspiral background. This is a spectrum, not a waveform:
# the mass moment of a uniform ordered component-mass density is elementary, and
# the redshift integral is Gauss–Legendre in redshift.

# `S_h(f) H₀ f^(7/3)` per unit mass moment and redshift integral, for rates in Gpc⁻³ yr⁻¹,
# masses in M_sun and `H₀` in km/s/Mpc. The unit conversion checks its dimensions.
const _ASTROPHYSICAL_STRAIN_COEFFICIENT = ustrip(
    u"s^(-4//3)",
    2 *
        (Constants.G * SOLAR_MASS * u"kg")^(5 // 3) /
        (3 * π^(1 / 3) * Constants.c^2) *
        u"Constants.Gpc^-3 * yr^-1" /
        u"km/s/Constants.Mpc",
)

"""`ϕ(M, x) = M^(11/3)/44 − (3/10) x² M^(5/3) + (1/2) x³ M^(2/3)`."""
function _uniform_phi(total_mass::Real, component_mass::Real)
    return total_mass^(11 / 3) / 44 -
        (3 / 10) * component_mass^2 * total_mass^(5 / 3) +
        (1 / 2) * component_mass^3 * total_mass^(2 / 3)
end

function _uniform_cumulative_mass_moment_scalar(
    total_mass::Real,
    minimum_component_mass::Real,
    maximum_component_mass::Real,
)
    lower = 2 * minimum_component_mass
    total_mass <= lower && return zero(float(promote_type(
        typeof(total_mass),
        typeof(minimum_component_mass),
        typeof(maximum_component_mass),
    )))
    transition = minimum_component_mass + maximum_component_mass
    upper = 2 * maximum_component_mass
    clipped = clamp(total_mass, lower, upper)
    origin = _uniform_phi(lower, minimum_component_mass)
    density = 2 / (maximum_component_mass - minimum_component_mass)^2
    if clipped <= transition
        return density * (_uniform_phi(clipped, minimum_component_mass) - origin)
    else
        below_full = _uniform_phi(transition, minimum_component_mass) - origin
        above = _uniform_phi(transition, maximum_component_mass) -
            _uniform_phi(clipped, maximum_component_mass)
        return density * (below_full + above)
    end
end

"""
    uniform_cumulative_mass_moment(total_mass; minimum_component_mass, maximum_component_mass)

Cumulative chirp-mass moment `C(M)` of the ordered uniform density
`2 / (mmax − mmin)²` on `mmin ≤ m2 ≤ m1 ≤ mmax`. Zero at and below `2 mmin`,
and the full moment at and above `2 mmax`.
"""
function uniform_cumulative_mass_moment(
    total_mass::Real;
    minimum_component_mass::Real,
    maximum_component_mass::Real,
)
    minimum_component_mass >= 0 ||
        throw(ArgumentError("minimum_component_mass must be non-negative"))
    maximum_component_mass > minimum_component_mass ||
        throw(ArgumentError("maximum_component_mass must exceed minimum_component_mass"))
    return _uniform_cumulative_mass_moment_scalar(
        total_mass,
        minimum_component_mass,
        maximum_component_mass,
    )
end

function uniform_cumulative_mass_moment(
    total_mass::AbstractArray{<:Real};
    minimum_component_mass::Real,
    maximum_component_mass::Real,
)
    minimum_component_mass >= 0 ||
        throw(ArgumentError("minimum_component_mass must be non-negative"))
    maximum_component_mass > minimum_component_mass ||
        throw(ArgumentError("maximum_component_mass must exceed minimum_component_mass"))
    return _uniform_cumulative_mass_moment_scalar.(
        total_mass,
        minimum_component_mass,
        maximum_component_mass,
    )
end

function _redshift_quadrature(minimum_redshift, maximum_redshift, order)
    0 <= minimum_redshift < maximum_redshift ||
        throw(ArgumentError("redshift bounds must satisfy 0 <= minimum < maximum"))
    order > 0 || throw(ArgumentError("redshift_quadrature_order must be positive"))
    nodes, weights = gausslegendre(order)
    midpoint = (maximum_redshift + minimum_redshift) / 2
    half = (maximum_redshift - minimum_redshift) / 2
    return midpoint .+ half .* nodes, half .* weights
end

"""
    uniform_prior_mass_moments(frequencies; minimum_redshift, maximum_redshift,
        minimum_component_mass, maximum_component_mass, alpha=ISCO_ALPHA,
        redshift_quadrature_order=64)

`C(U)` at the cutoff total mass `U = alpha / (f (1 + z) t_⊙)` on the redshift
Gauss–Legendre nodes. Shape `(frequency, redshift_node)`.
"""
function uniform_prior_mass_moments(
    frequencies::AbstractVector{<:Real};
    minimum_redshift::Real,
    maximum_redshift::Real,
    minimum_component_mass::Real,
    maximum_component_mass::Real,
    alpha::Real = ISCO_ALPHA,
    redshift_quadrature_order::Integer = 64,
)
    !isempty(frequencies) && all(>(0), frequencies) ||
        throw(ArgumentError("frequencies must be non-empty and positive"))
    alpha > 0 || throw(ArgumentError("alpha must be positive"))
    redshift, _ = _redshift_quadrature(
        minimum_redshift,
        maximum_redshift,
        redshift_quadrature_order,
    )
    cutoff = [
        alpha / (frequency * (1 + z) * SOLAR_MASS_IN_SECONDS)
        for frequency in frequencies, z in redshift
    ]
    return uniform_cumulative_mass_moment(
        cutoff;
        minimum_component_mass,
        maximum_component_mass,
    )
end

"""
    InspiralBackground(merger_rate; minimum_redshift, maximum_redshift,
        minimum_component_mass, maximum_component_mass, alpha=ISCO_ALPHA,
        redshift_quadrature_order=64, cosmology=FlatLCDM)

Closed-form inspiral spectrum for a uniform ordered component-mass population,
independent of any observed frequency grid.
`merger_rate(z, Λ)` returns the source-frame rate density at one redshift,
in Gpc⁻³ yr⁻¹. `cosmology(Λ)` returns the cosmology, as for
[`CompactBinaryBackground`](@ref).
"""
struct InspiralBackground{K, F} <: AbstractBackground
    merger_rate::F
    cosmology::K
    redshift::Vector{Float64}
    redshift_weights::Vector{Float64}
    minimum_component_mass::Float64
    maximum_component_mass::Float64
    alpha::Float64
end

function InspiralBackground(
    merger_rate;
    minimum_redshift::Real,
    maximum_redshift::Real,
    minimum_component_mass::Real,
    maximum_component_mass::Real,
    alpha::Real = ISCO_ALPHA,
    redshift_quadrature_order::Integer = 64,
    cosmology = FlatLCDM,
)
    minimum_component_mass >= 0 ||
        throw(ArgumentError("minimum_component_mass must be non-negative"))
    maximum_component_mass > minimum_component_mass ||
        throw(ArgumentError("maximum_component_mass must exceed minimum_component_mass"))
    alpha > 0 || throw(ArgumentError("alpha must be positive"))
    redshift, weights = _redshift_quadrature(
        minimum_redshift,
        maximum_redshift,
        redshift_quadrature_order,
    )
    cosmology_map = _cosmology_map(cosmology)
    return InspiralBackground{typeof(cosmology_map), typeof(merger_rate)}(
        merger_rate,
        cosmology_map,
        redshift,
        weights,
        Float64(minimum_component_mass),
        Float64(maximum_component_mass),
        Float64(alpha),
    )
end

struct _PreparedInspiralBackground{B <: InspiralBackground}
    background::B
    frequencies::Vector{Float64}
    moments::Matrix{Float64}
    f_factor::Vector{Float64}
end

function _prepare_background(
    bg::InspiralBackground,
    frequencies::AbstractVector{<:Real};
    need_gram = Val(false),
)
    freq_vec = Float64.(collect(frequencies))
    !isempty(freq_vec) && all(>(0), freq_vec) ||
        throw(ArgumentError("frequencies must be non-empty and positive"))
    cutoff = [
        bg.alpha / (frequency * (1 + z) * SOLAR_MASS_IN_SECONDS)
        for frequency in freq_vec, z in bg.redshift
    ]
    moments = Float64.(uniform_cumulative_mass_moment(
        cutoff;
        minimum_component_mass = bg.minimum_component_mass,
        maximum_component_mass = bg.maximum_component_mass,
    ))
    f_factor = freq_vec.^(-7 / 3)
    return _PreparedInspiralBackground(bg, freq_vec, moments, f_factor)
end

function spectral_density(prepared::_PreparedInspiralBackground, Λ::NamedTuple)
    bg = prepared.background
    cosmo = _cosmology(bg, Λ)
    rate = _merger_rate(bg, Λ)
    integrand = [
        bg.redshift_weights[node] *
            rate[node] /
            (E(cosmo, bg.redshift[node]) * (1 + bg.redshift[node])^(4 / 3))
        for node in eachindex(bg.redshift)
    ]
    contracted = prepared.moments * integrand
    coefficient = _ASTROPHYSICAL_STRAIN_COEFFICIENT / H₀(cosmo)
    return coefficient .* prepared.f_factor .* contracted
end

function spectral_density(bg::InspiralBackground, frequencies::AbstractVector{<:Real})
    prepared = _prepare_background(bg, frequencies)
    return Λ -> spectral_density(prepared, Λ)
end

function spectral_density(
    bg::InspiralBackground,
    frequencies::AbstractVector{<:Real},
    Λ::NamedTuple,
)
    return spectral_density(_prepare_background(bg, frequencies), Λ)
end

function background_moments(bg::InspiralBackground, frequencies::AbstractVector{<:Real})
    spec = spectral_density(bg, frequencies)
    return Λ -> BackgroundMoments(spec(Λ), nothing, nothing)
end
