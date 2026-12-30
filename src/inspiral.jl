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
    _check_redshift_window(minimum_redshift, maximum_redshift, order)
    nodes, weights = gausslegendre(order)
    midpoint = (maximum_redshift + minimum_redshift) / 2
    half = (maximum_redshift - minimum_redshift) / 2
    return midpoint .+ half .* nodes, half .* weights
end

# Source-frame total mass whose ISCO frequency is redshifted to `f`.
_cutoff_mass(f, redshift, alpha) = [
    alpha / (fᵢ * (1 + z) * SOLAR_MASS_IN_SECONDS)
    for fᵢ in f, z in redshift
]

"""
    uniform_prior_mass_moments(f; minimum_redshift, maximum_redshift,
        minimum_component_mass, maximum_component_mass, alpha=ISCO_ALPHA,
        redshift_quadrature_order=64)

`C(U)` at the cutoff total mass `U = alpha / (f (1 + z) t_⊙)` on the redshift
Gauss–Legendre nodes. Shape `(frequency, redshift_node)`.
"""
function uniform_prior_mass_moments(
    f::AbstractVector{<:Real};
    minimum_redshift::Real,
    maximum_redshift::Real,
    minimum_component_mass::Real,
    maximum_component_mass::Real,
    alpha::Real = ISCO_ALPHA,
    redshift_quadrature_order::Integer = 64,
)
    !isempty(f) && all(>(0), f) ||
        throw(ArgumentError("frequencies must be non-empty and positive"))
    alpha > 0 || throw(ArgumentError("alpha must be positive"))
    redshift, _ = _redshift_quadrature(
        minimum_redshift,
        maximum_redshift,
        redshift_quadrature_order,
    )
    return uniform_cumulative_mass_moment(
        _cutoff_mass(f, redshift, alpha);
        minimum_component_mass,
        maximum_component_mass,
    )
end

"""
    InspiralApproximation(; minimum_redshift, maximum_redshift, num_redshift_nodes = 64,
        alpha = ISCO_ALPHA)

Closed-form Newtonian inspiral spectrum for a uniform ordered component-mass population, cut
off at `alpha / (M_det t_⊙)`. It supports [`BackgroundSpectrum`](@ref) only. The redshift
integral is Gauss–Legendre in redshift.

The `intrinsic` function must return a population whose masses follow an
`OrderedUniformSourceMassPair`. Its bounds are read at every `Λ`, so they can be inferred.
Other laws, such as spins, do not enter this approximation.
"""
Base.@kwdef struct InspiralApproximation
    minimum_redshift::Float64
    maximum_redshift::Float64
    num_redshift_nodes::Int = 64
    alpha::Float64 = ISCO_ALPHA
    function InspiralApproximation(
        minimum_redshift,
        maximum_redshift,
        num_redshift_nodes,
        alpha,
    )
        _check_redshift_window(minimum_redshift, maximum_redshift, num_redshift_nodes)
        0 < alpha < Inf || throw(ArgumentError("alpha must be finite and positive"))
        return new(minimum_redshift, maximum_redshift, num_redshift_nodes, alpha)
    end
end

struct _InspiralSolver{R <: AbstractRateDensity, K, P, I}
    merger_rate::R
    cosmology::K
    distance_ratio::P
    intrinsic::I
    redshift::Vector{Float64}
    redshift_weights::Vector{Float64}
    cutoff_mass::Matrix{Float64}
    frequency_factor::Vector{Float64}
end

function _check_intrinsic_factory(
    intrinsic,
    algorithm::Union{ImportanceSampling, InspiralApproximation},
)
    isnothing(intrinsic) &&
        throw(ArgumentError(
            "$(nameof(typeof(algorithm))) needs an `intrinsic` function returning the target Population at Λ",
        ))
    return nothing
end

function BackgroundSpectrum(bg::CBCBackground{<:InspiralApproximation}, f::AbstractVector)
    algorithm = bg.algorithm
    frequencies = Float64.(collect(f))
    !isempty(frequencies) && all(>(0), frequencies) ||
        throw(ArgumentError("frequencies must be non-empty and positive"))
    redshift, redshift_weights = _redshift_quadrature(
        algorithm.minimum_redshift,
        algorithm.maximum_redshift,
        algorithm.num_redshift_nodes,
    )
    return BackgroundSpectrum(_InspiralSolver(
        bg.merger_rate,
        bg.cosmology,
        bg.distance_ratio,
        bg.intrinsic,
        redshift,
        redshift_weights,
        _cutoff_mass(frequencies, redshift, algorithm.alpha),
        frequencies.^(-7 / 3),
    ))
end

function _uniform_mass_law(population)
    _check_intrinsic_population(population)
    :source_frame_mass_1 in keys(population) ||
        throw(ArgumentError(
            "the inspiral approximation needs a `source_frame_mass_1` column",
        ))
    law = population[:source_frame_mass_1]
    law isa OrderedUniformSourceMassPair ||
        throw(ArgumentError(
            "the inspiral approximation needs an OrderedUniformSourceMassPair for " *
                "the masses, got $(typeof(law))",
        ))
    return law
end

function (solver::_InspiralSolver)(Λ::NamedTuple)
    (; redshift, redshift_weights) = solver
    masses = _uniform_mass_law(solver.intrinsic(Λ))
    cosmo = _cosmology(solver.cosmology, Λ)
    rate = rate_density(solver.merger_rate, redshift, Λ)
    ratio = _gw_to_em_distance_ratios(solver.distance_ratio, redshift, Λ)
    integrand = @. redshift_weights *
        rate /
        (E(cosmo, redshift) * (1 + redshift)^(4 / 3) * ratio^2)
    moments = uniform_cumulative_mass_moment(
        solver.cutoff_mass;
        minimum_component_mass = masses.low,
        maximum_component_mass = masses.high,
    )
    coefficient = _ASTROPHYSICAL_STRAIN_COEFFICIENT / H₀(cosmo)
    return coefficient .* solver.frequency_factor .* (moments * integrand)
end
