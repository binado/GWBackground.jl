using GWBackground: Ωgw
using BackgroundCosmology: hubble_constant_si
using Test

@testset "Ωgw" begin
    H₀_kms = 70.0
    h0_si = hubble_constant_si(H₀_kms)
    f = [10.0, 20.0]
    sh = [1.0e-45, 2.0e-45]
    pre = 4 * pi^2 / (3 * h0_si^2)
    expected = @. pre * f^3 * sh
    @test Ωgw(sh, f, H₀_kms) ≈ expected
    @test Ωgw(1.0e-45, 10.0, H₀_kms) ≈ pre * 10.0^3 * 1.0e-45
end
