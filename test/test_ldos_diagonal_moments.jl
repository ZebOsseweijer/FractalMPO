using LinearAlgebra, SparseArrays
using ITensors, ITensorMPS
using Printf

using FractalMPO

# ============================================================
# Checks of the KPM-LDOS pieces at small g against full diagonalization:
#   1. sparse_diagonal_moments (doubling identities, batching, threading) vs
#      μ[r, n] = Σ_k |ψ_k(r)|² T_{n-1}(x_k), for odd and even Nmom and a partial last batch;
#   2. kpm_block_moments_mps on single sites (independent MPS route) vs the same;
#   3. jackson_window_weight vs quadrature of reconstruct_dos for one delta, and
#      kpm_nmom_for_width returning the smallest Nmom reaching the target weight;
#   4. reconstruct_ldos(μ) at E0 vs Σ_k |ψ_k(r)|² δ_N(E0; E_k) (the form of the g=10 window check).
#
#   julia --project -t auto test/test_ldos_diagonal_moments.jl
# ============================================================

g = 6
N = 3^g
sites = siteinds("Qudit", g; dim=3)
H = sierpinski_gasket_flux_mpo(sites, pi / 6)
Hd = mpo_dense(sites, H)
Hs = sparse_hamiltonian_from_mpo(sites, H)
@printf("g=%d: |Hs - mpo_dense| = %.1e, |H - H'| = %.1e\n", g, maximum(abs, Hs - Hd), maximum(abs, Hd - Hd'))
@assert maximum(abs, Hs - Hd) < 1e-12

Emax = maximum(sum(abs, Hs; dims=2)); Emin = -Emax
E, U = eigen(Hermitian(Matrix(Hd)))
idx = collect(1:3^(g-1))                  # upper triangle, as the g=10 run

println("\n--- 1. sparse_diagonal_moments vs exact ---")
for Nmom in (301, 300)
    μ, scale, center = sparse_diagonal_moments(Hs, idx; Emin, Emax, Nmom, batch=7, showprogress=false)
    x = (E .- center) ./ scale
    Tx = [cos((n - 1) * acos(xk)) for xk in x, n in 1:Nmom]
    μex = abs2.(U[idx, :]) * Tx
    dev = maximum(abs, μ .- μex)
    @printf("  Nmom=%d: max|Δμ| = %.1e,  |μ_0 - 1| = %.1e\n", Nmom, dev, maximum(abs, μ[:, 1] .- 1))
    @assert dev < 1e-10
end

println("\n--- 2. kpm_block_moments_mps on single sites vs exact ---")
Nmom = 120
μ, scale, center = sparse_diagonal_moments(Hs, idx; Emin, Emax, Nmom, showprogress=false)
for r in (1, 137, 3^(g-1))
    μm, sc, ce, dims = kpm_block_moments_mps(sites, H, index_to_digits(r, g; d=3); Emin, Emax, Nmom,
                                             cutoff=1e-14, showprogress=false)
    dev = abs.(real.(μm[1, 1, :]) .- μ[r, :])   # truncated route (cutoff 1e-14 on weights): not machine precision
    @printf("  site %d: max|Δμ| n<=20 %.1e, n<=60 %.1e, all %.1e; max chi %d, scale diff %.1e\n", r,
            maximum(dev[1:20]), maximum(dev[1:60]), maximum(dev), maximum(dims), abs(sc - scale))
    @assert maximum(dev) < 1e-6
end

println("\n--- 3. jackson_window_weight vs quadrature, kpm_nmom_for_width ---")
for (E0, W) in ((1.5, 0.05), (-0.5, 0.2), (2.5, 0.1))   # inside the spectrum (±2.67 at g=6)
    x0 = (E0 - center) / scale
    for Nm in (50, 400)
        μδ = [cos((n - 1) * acos(x0)) for n in 1:Nm]
        Es = range(E0 - W / 2, E0 + W / 2; length=20001)
        ρ = reconstruct_dos(μδ, collect(Es), scale, center; T=Float64)
        quad = step(Es) * (sum(ρ) - (ρ[1] + ρ[end]) / 2)
        wcl = jackson_window_weight(Nm, x0, W / scale)
        @printf("  E0=%5.2f W=%.2f Nmom=%3d: closed form %.8f, quadrature %.8f\n", E0, W, Nm, wcl, quad)
        @assert abs(wcl - quad) < 1e-6
    end
    Nm, wt, Ng = kpm_nmom_for_width(E0, W; scale, center)
    w1 = jackson_window_weight(Nm - 1, x0, W / scale)
    @printf("  -> kpm_nmom_for_width: Nmom=%d (Gaussian estimate %d), weight %.4f, at Nmom-1 %.4f\n", Nm, Ng, wt, w1)
    @assert wt >= 0.65 > w1
end

println("\n--- 4. reconstruct_ldos vs Σ_k |ψ_k(r)|² δ_N(E0; E_k) ---")
E0, W = 1.5, 0.05
Nm, _, _ = kpm_nmom_for_width(E0, W; scale, center)
μ, scale, center = sparse_diagonal_moments(Hs, idx; Emin, Emax, Nmom=Nm, showprogress=false)
ρ = reconstruct_ldos(μ, [E0], scale, center; T=Float64)[:, 1]
δN = [reconstruct_dos([cos((n - 1) * acos((Ek - center) / scale)) for n in 1:Nm], [E0], scale, center; T=Float64)[1] for Ek in E]
ρex = abs2.(U[idx, :]) * δN
@printf("  Nmom=%d: max|Δρ| = %.1e (max ρ %.3f)\n", Nm, maximum(abs, ρ .- ρex), maximum(ρex))
@assert maximum(abs, ρ .- ρex) < 1e-9 * maximum(ρex)
println("\nall checks passed")
