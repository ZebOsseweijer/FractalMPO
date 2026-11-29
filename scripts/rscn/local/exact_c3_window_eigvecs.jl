# Exact eigenvectors of the g=10 flux Sierpinski-kagome H in an energy window,
# labelled with the exact-diagonalization marker nu from rscn_exact_c3.jl.
#   julia exact_c3_window_eigvecs.jl <rscn_exact_g10_prefix....jld2> Elo Ehi
# Same C3-sector machinery as rscn_exact_c3.jl, but each sector is solved
# SPARSE, for the window only: block shift-invert subspace iteration about the
# window centre (sparse LU of Hk - sigma), Rayleigh-Ritz every step. A block
# method, not single-vector Lanczos, because the spectrum has large degenerate
# multiplets that a single Krylov vector sees only once. Completeness is then
# checked against the dense per-sector spectra in flux_spectrum_C3_g<g>_phi=pi6.jld2:
# the count and energies in the window must match sector by sector.
#
# Labels. nu in the input file is a property of a FILLING (a gap), not of a
# state. State m (1-based, energy-sorted) sits between the gaps Nocc=m-1 and
# Nocc=m, so it gets the nu of the nearest tabulated fillings below and above
# it (nu_lo at Nocc_lo <= m-1, nu_hi at Nocc_hi >= m); nu_hi - nu_lo is the
# marker weight the state(s) between those gaps add, and is only meaningful
# per single state where Nocc_lo = m-1 and Nocc_hi = m.
using LinearAlgebra, SparseArrays, ITensors, ITensorMPS, JLD2, Printf
using FractalMPO
BLAS.set_num_threads(parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", string(Sys.CPU_THREADS))))
resdir = resultsdir("exact_spectrum")
say(x) = (println(x); flush(stdout))

length(ARGS) == 3 || error("Usage: julia exact_c3_window_eigvecs.jl <rscn_exact_*.jld2> Elo Ehi")
ref = JLD2.load(ARGS[1])
Elo, Ehi = parse(Float64, ARGS[2]), parse(Float64, ARGS[3])
g, phi = ref["g"], ref["phi"]
N = 3^g
evals_ref = ref["evals"]

# c3_perm, c3_sector_isometry, window_eigs: see src/Sierpinski/ExactC3.jl

sites = siteinds("Qudit", g; dim=3)
Hs = sparse_hamiltonian_from_mpo(sites, sierpinski_gasket_flux_mpo(sites, phi))
p = c3_perm(g)
Pσ = sparse(p, 1:N, ones(N))
@assert maximum(abs, Hs * Pσ - Pσ * Hs; init=0.0) < 1e-12

specfile = joinpath(resdir, "flux_spectrum_C3_g$(g)_phi=pi6.jld2")
E_sec_ref = JLD2.load(specfile, "E_sectors")

E = Float64[]; Vs = Matrix{ComplexF64}[]; ksec = Int[]
for k in 0:2
    V = c3_sector_isometry(p, k)
    Hk = sparse(V' * Hs * V)
    ref_k = sort(filter(x -> Elo <= x <= Ehi, E_sec_ref[k+1]))
    t = time()
    Ek, Xk, its = window_eigs(Hk, Elo, Ehi, length(ref_k))
    length(Ek) == length(ref_k) || error("sector k=$k: found $(length(Ek)) states, dense spectrum has $(length(ref_k))")
    append!(E, Ek); append!(ksec, fill(k, length(Ek)))
    push!(Vs, V * Xk)
    say(@sprintf("sector k=%d: %d states in [%g,%g], %d its, %.0fs, max|E - E_dense| = %.1e",
                 k, length(Ek), Elo, Ehi, its, time() - t, maximum(abs, Ek - ref_k)))
end
o = sortperm(E); E = E[o]; ksec = ksec[o]; Psi = reduce(hcat, Vs)[:, o]; Vs = nothing

# Checks: the window must be the same set of levels as the saved spectrum, and
# every vector must solve the full (non-sector) H.
first_idx = count(<(Elo), evals_ref) + 1          # global index of the lowest window state
ref_win = evals_ref[Elo .<= evals_ref .<= Ehi]
length(ref_win) == length(E) || @warn "window count $(length(E)) != reference $(length(ref_win))"
@printf("max|E - E_ref| = %.1e\n", length(ref_win) == length(E) ? maximum(abs, E - ref_win) : NaN)
res = [norm(Hs * view(Psi, :, j) - E[j] * view(Psi, :, j)) for j in eachindex(E)]
@printf("max residual |H psi - E psi| = %.1e,  max|Psi'Psi - I| = %.1e\n", maximum(res), maximum(abs, Psi' * Psi - I))

# nu labels from the filling table
Nocc, nu = ref["Nocc"], ref["nu"]                  # sorted by Nocc
m = first_idx .+ (0:length(E)-1)
ilo = [searchsortedlast(Nocc, mm - 1) for mm in m]  # largest tabulated Nocc <= m-1
ihi = [searchsortedfirst(Nocc, mm) for mm in m]     # smallest tabulated Nocc >= m
nu_lo   = [i >= 1 ? nu[i] : NaN for i in ilo];        Nocc_lo = [i >= 1 ? Nocc[i] : -1 for i in ilo]
nu_hi   = [i <= length(Nocc) ? nu[i] : NaN for i in ihi]; Nocc_hi = [i <= length(Nocc) ? Nocc[i] : -1 for i in ihi]

out = joinpath(resdir, @sprintf("eigvecs_g%d_E%g_%g_prefix%s.jld2", g, Elo, Ehi, join(ref["prefix"])))
jldsave(out; g, phi, prefix=ref["prefix"], Elo, Ehi, E, state_index=m, c3_sector=ksec,
        Psi, nu_lo, nu_hi, Nocc_lo, Nocc_hi, residual=res)
say("saved $out  ($(length(E)) states, Psi is $(N)x$(length(E)) ComplexF64)")
