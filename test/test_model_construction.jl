using TestItems

@testsnippet CosmologiesSetup begin
    using Hubble:
        CosmologySolution,
        E,
        FlatLCDM,
        FlatW0WaCDM,
        FlatWCDM,
        comoving_radial_distance,
        comoving_volume_element,
        cosmology,
        luminosity_distance,
        solve,
        w
end

@testitem "model cosmology constructors" setup = [CosmologiesSetup] begin
    @testset "model cosmology constructors" begin
        base = (H₀ = 67.0, Ωₘ = 0.3, γ = 2.7, κ = 5.7, zₚ = 2.0)
        @test cosmology(FlatLCDM, base) isa FlatLCDM

        Λ_w0 = (; base..., w0 = -0.9)
        @test cosmology(FlatWCDM, Λ_w0) isa FlatWCDM

        Λ_cpl = (; base..., w0 = -0.9, wa = 0.2)
        @test cosmology(FlatW0WaCDM, Λ_cpl) isa FlatW0WaCDM

        # Argument order is `(c, z)`, matching Hubble.jl.
        c = cosmology(FlatLCDM, base)
        @test E(c, 0.0) ≈ 1.0
        @test w(c, 1.0) ≈ -1.0
        @test w(cosmology(FlatWCDM, Λ_w0), 1.0) ≈ -0.9
        z = [0.0, 0.5, 1.0, 2.0]
        d_L = luminosity_distance.(Ref(c), z)
        @test d_L[1] ≈ 0.0 atol = 1.0e-8
        @test issorted(d_L)
        # Repeated distance and volume queries go through one grid solution.
        sol = solve(c; grid = z)
        @test sol isa CosmologySolution
        @test comoving_radial_distance(sol)[1] ≈ 0.0 atol = 1.0e-8
        @test all(comoving_volume_element(sol)[2:end] .> 0)
        @test luminosity_distance(sol) ≈ d_L rtol = 1.0e-6
        @test 4π .* comoving_volume_element(sol) ≈
            4π .* comoving_volume_element.(Ref(c), z) rtol = 1.0e-6
    end
end
