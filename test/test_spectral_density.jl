using TestItems

@testsnippet SpectralDensitySetup begin
    using GWBackground: MEGAPARSEC, Ωgw
end

@testitem "spectral density" setup = [SpectralDensitySetup] begin
    @testset "Ωgw" begin
        H₀_kms = 70.0
        h0_si = H₀_kms * 1000 / MEGAPARSEC
        f = [10.0, 20.0]
        sh = [1.0e-45, 2.0e-45]
        pre = 4 * pi^2 / (3 * h0_si^2)
        expected = @. pre * f^3 * sh
        @test Ωgw(sh, f, H₀_kms) ≈ expected
        @test Ωgw(1.0e-45, 10.0, H₀_kms) ≈ pre * 10.0^3 * 1.0e-45
    end
end
