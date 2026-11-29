using LinearAlgebra, SparseArrays, ITensors, ITensorMPS
using Printf, JLD2

using FractalMPO

# ============================================================
# Exact spectrum of the flux gasket (sierpinski_gasket_flux_mpo) at large g,
# by dense diagonalization of the three C3 sectors.
#
# C3 = the cyclic relabeling 1->2->3->1 of EVERY digit (σ). It fixes no basis
# word, so all orbits have size 3 and each sector has exactly 3^(g-1) states
# (g=10: 19683, dense complex block 6.2 GB instead of 56 GB).
# [H,σ] = 0 is not assumed: it is measured on the sparse H before use.
#
# Sector basis: representatives r = words with first digit 1, and
#   |r,k> = 3^{-1/2} Σ_j ω^{-kj} σ^j |r>,   σ|r,k> = ω^k |r,k>,  ω = e^{2πi/3}.
#
# Validation at g_check against the full dense spectrum from mpo_dense.
#
#   julia flux_exact_spectrum_C3.jl [g]      (default g = 10)
# ============================================================

g = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 10
g_check = 5
phi = pi / 6

outdir = resultsdir("exact_spectrum")
mkpath(outdir)
BLAS.set_num_threads(Sys.CPU_THREADS)

# c3_perm, c3_sector_isometry: see src/Sierpinski/ExactC3.jl

"Sparse H, the σ commutator, and the sorted eigenvalues of each C3 sector."
function c3_sector_spectra(sites, phi)
    g = length(sites)
    H = sierpinski_gasket_flux_mpo(sites, phi)
    @time "sparse H" Hs = sparse_hamiltonian_from_mpo(sites, H)
    p = c3_perm(g)
    P = sparse(p, 1:3^g, ones(3^g))
    comm = maximum(abs, Hs * P - P * Hs; init=0.0)
    @printf("g=%d: nnz = %d, |Hs − Hs'| = %.1e, |[Hs,σ]| = %.1e\n",
            g, nnz(Hs), maximum(abs, Hs - Hs'), comm)
    flush(stdout)
    @assert comm < 1e-12 "H does not commute with the digit-wise C3 relabeling"

    Es = Vector{Vector{Float64}}(undef, 3)
    for k in 0:2
        V = c3_sector_isometry(p, k)
        Hk = Matrix(V' * Hs * V)
        @printf("  sector k=%d: dim %d, |Hk − Hk'| = %.1e\n", k, size(Hk, 1), maximum(abs, Hk - Hk'))
        flush(stdout)
        @time "  eigvals k=$k" Es[k+1] = eigvals!(Hermitian(Hk))
        flush(stdout)
        Hk = nothing; GC.gc()
    end
    return Hs, Es
end

# ------------------------------------------
#   validation at g_check vs full dense
# ------------------------------------------
println("--- validation at g = $g_check ---")
flush(stdout)
sites_c = siteinds("Qudit", g_check; dim=3)
Hs_c, Es_c = c3_sector_spectra(sites_c, phi)
Hdense = mpo_dense(sierpinski_gasket_flux_mpo(sites_c, phi), sites_c)
@printf("sparse vs mpo_dense: %.1e\n", maximum(abs, Matrix(Hs_c) - Hdense))
E_full = eigvals(Hermitian(Hdense))
dev = maximum(abs, sort(vcat(Es_c...)) - E_full)
@printf("union of C3 sectors vs full dense spectrum: max |ΔE| = %.1e\n", dev)
flush(stdout)
@assert dev < 1e-10

# ------------------------------------------
#   production run
# ------------------------------------------
println("\n--- g = $g, N = $(3^g) ---")
flush(stdout)
sites = siteinds("Qudit", g; dim=3)
Hs, Es = c3_sector_spectra(sites, phi)
E = sort(vcat(Es...))

# independent check of the eigensolver: Σ E² = ‖H‖_F² (needs [H,σ]=0, checked above)
@printf("Σ E² = %.10f, ‖Hs‖_F² = %.10f, Σ E = %.1e, tr Hs = %.1e\n",
        sum(abs2, E), sum(abs2, nonzeros(Hs)), sum(E), real(tr(Hs)))
for k in 0:2
    @printf("sector k=%d: E ∈ [%.6f, %.6f], #|E|<1e-8 = %d\n",
            k, first(Es[k+1]), last(Es[k+1]), count(e -> abs(e) < 1e-8, Es[k+1]))
end
flush(stdout)

file = joinpath(outdir, "flux_spectrum_C3_g$(g)_phi=pi6.jld2")
jldsave(file; g, phi, E, E_sectors=Es)
println("saved ", file)
