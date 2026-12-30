using TestItems

@testsnippet InspiralSetup begin
    using Hubble: E, FlatLCDM, FlatWCDM
    using GWBackground:
        GRAVITATIONAL_CONSTANT,
        ISCO_ALPHA,
        MEGAPARSEC,
        SOLAR_MASS,
        SOLAR_MASS_IN_SECONDS,
        SPEED_OF_LIGHT,
        uniform_cumulative_mass_moment,
        uniform_prior_mass_moments
    using FastGaussQuadrature: gausslegendre
    using GWDistributions: JULIAN_YEAR_SEC

    const _MMIN = 10.0
    const _MMAX = 30.0

    function _phi(total_mass, component_mass)
        return total_mass^(11 / 3) / 44 -
            (3 / 10) * component_mass^2 * total_mass^(5 / 3) +
            (1 / 2) * component_mass^3 * total_mass^(2 / 3)
    end

    function _formula(total_mass)
        lower = 2 * _MMIN
        transition = _MMIN + _MMAX
        clipped = clamp(total_mass, lower, 2 * _MMAX)
        origin = _phi(lower, _MMIN)
        below = _phi(clipped, _MMIN) - origin
        above = _phi(transition, _MMIN) -
            origin +
            _phi(transition, _MMAX) -
            _phi(clipped, _MMAX)
        density = 2 / (_MMAX - _MMIN)^2
        moment = density * (clipped <= transition ? below : above)
        return total_mass <= lower ? 0.0 : moment
    end

    function _numerical_moment(total_mass)
        total_mass <= 2 * _MMIN && return 0.0
        upper = min(total_mass, 2 * _MMAX)
        transition = _MMIN + _MMAX
        density = 2 / (_MMAX - _MMIN)^2
        ratio_nodes, ratio_weights = gausslegendre(48)
        function fixed_total_mass(mass)
            q_lower = mass <= transition ? _MMIN / (mass - _MMIN) : mass / _MMAX - 1
            q_midpoint = (1 + q_lower) / 2
            q_half = (1 - q_lower) / 2
            acc = 0.0
            for (node, weight) in zip(ratio_nodes, ratio_weights)
                q = q_midpoint + q_half * node
                acc += weight * q_half * density * q * mass^(8 / 3) / (1 + q)^4
            end
            return acc
        end
        function integrate(lower_mass, upper_mass)
            midpoint = (upper_mass + lower_mass) / 2
            half = (upper_mass - lower_mass) / 2
            return sum(
                ratio_weights[i] * half * fixed_total_mass(midpoint + half * ratio_nodes[i])
                for i in eachindex(ratio_nodes)
            )
        end
        return upper <= transition ?
            integrate(2 * _MMIN, upper) :
            integrate(2 * _MMIN, transition) + integrate(transition, upper)
    end
end

@testitem "inspiral mass moments and spectrum" setup = [
    BackgroundModels,
    InspiralSetup,
] begin
    @testset "uniform cumulative mass moment matches the antiderivative" begin
        for mass in (2 * _MMIN, 2 * _MMIN - 1, 25.0, _MMIN + _MMAX, 50.0, 2 * _MMAX, 1.0e6)
            @test uniform_cumulative_mass_moment(
                mass;
                minimum_component_mass = _MMIN,
                maximum_component_mass = _MMAX,
            ) ≈
                _formula(mass) atol = 0 rtol = 0
        end
        @test uniform_cumulative_mass_moment(
            45.0;
            minimum_component_mass = _MMIN,
            maximum_component_mass = _MMAX,
        ) ≈
            _numerical_moment(45.0) rtol = 1.0e-6
        @test uniform_cumulative_mass_moment(
            1.0e6;
            minimum_component_mass = _MMIN,
            maximum_component_mass = _MMAX,
        ) ≈
            uniform_cumulative_mass_moment(
                2 * _MMAX;
                minimum_component_mass = _MMIN,
                maximum_component_mass = _MMAX,
            )
    end

    @testset "cutoff moments and the inspiral spectrum" begin
        frequencies = [20.0, 40.0, 80.0]
        moments = uniform_prior_mass_moments(
            frequencies;
            minimum_redshift = 0.0,
            maximum_redshift = 2.0,
            minimum_component_mass = _MMIN,
            maximum_component_mass = _MMAX,
            alpha = ISCO_ALPHA,
            redshift_quadrature_order = 8,
        )
        nodes, _ = gausslegendre(8)
        redshift = 1 .+ nodes
        @test size(moments) == (3, 8)
        for (row, frequency) in enumerate(frequencies), (column, z) in enumerate(redshift)
            cutoff = ISCO_ALPHA / (frequency * (1 + z) * SOLAR_MASS_IN_SECONDS)
            @test moments[row, column] ≈
                uniform_cumulative_mass_moment(
                    cutoff;
                    minimum_component_mass = _MMIN,
                    maximum_component_mass = _MMAX,
                )
        end
        background = _inspiral_background(
            (z, Λ) -> Λ.R₀;
            minimum_redshift = 0.0,
            maximum_redshift = 2.0,
            minimum_component_mass = _MMIN,
            maximum_component_mass = _MMAX,
            num_redshift_nodes = 8,
        )
        Λ = (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 30.0)
        spectrum = _strain_psd(background, frequencies, Λ)
        @test all(spectrum .> 0)
        @test _strain_psd(background, frequencies, merge(Λ, (; R₀ = 60.0))) ≈ 2 .* spectrum
        @test _strain_psd(background, frequencies, merge(Λ, (; H₀ = 2 * Λ.H₀))) ≈
            spectrum ./ 2
        coefficient = let
            gigaparsec = 1000 * MEGAPARSEC
            2 *
                (GRAVITATIONAL_CONSTANT * SOLAR_MASS)^(5 / 3) /
                (3 * π^(1 / 3) * SPEED_OF_LIGHT^2 * gigaparsec^3 * JULIAN_YEAR_SEC) /
                (Λ.H₀ * 1000 / MEGAPARSEC)
        end
        cosmology = FlatLCDM(Λ.H₀, Λ.Ωₘ)
        weights = let
            half = 1.0
            half .* gausslegendre(8)[2]
        end
        integrand = [
            weights[node] *
                Λ.R₀ /
                (E(cosmology, redshift[node]) * (1 + redshift[node])^(4 / 3))
            for node in eachindex(redshift)
        ]
        @test spectrum ≈ coefficient .* frequencies.^(-7 / 3) .* (moments * integrand)

        wcdm_bg = _inspiral_background(
            (z, Λ) -> Λ.R₀;
            minimum_redshift = 0.0,
            maximum_redshift = 2.0,
            minimum_component_mass = _MMIN,
            maximum_component_mass = _MMAX,
            num_redshift_nodes = 8,
            cosmology = FlatWCDM,
        )
        @test _strain_psd(wcdm_bg, frequencies, merge(Λ, (; w0 = -0.8))) ≉ spectrum

        # The Hubble constant comes from the cosmology, so a reparametrised one needs no `Λ.H₀`.
        reduced_bg = _inspiral_background(
            (z, Λ) -> Λ.R₀;
            minimum_redshift = 0.0,
            maximum_redshift = 2.0,
            minimum_component_mass = _MMIN,
            maximum_component_mass = _MMAX,
            num_redshift_nodes = 8,
            cosmology = Λ -> FlatLCDM(100 * Λ.h, Λ.Ωₘ),
        )
        @test _strain_psd(
            reduced_bg,
            frequencies,
            (; h = Λ.H₀ / 100, Ωₘ = Λ.Ωₘ, R₀ = Λ.R₀),
        ) ≈
            spectrum
        @inferred _spectrum_solver(background, frequencies)(Λ)

        @test_throws ArgumentError _strain_psd(background, Float64[], Λ)
        negative_mass = _inspiral_background(
            (z, Λ) -> Λ.R₀;
            minimum_redshift = 0.0,
            maximum_redshift = 1.0,
            minimum_component_mass = -1.0,
            maximum_component_mass = 30.0,
        )
        @test_throws ArgumentError _strain_psd(negative_mass, frequencies, Λ)
    end
end
