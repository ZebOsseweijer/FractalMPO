# Exact eigenpairs of the flux Sierpinski-kagome H in an energy window at ANY g,
# without a dense reference spectrum. Input to rscn_hybrid_window.jl.
#   julia window_eigvecs_c3.jl g Elo Ehi 3,1,3,1,2 [more prefixes ...]
# Same C3-sector block shift-invert solver as exact_c3_window_eigvecs.jl, but
# the number of states in the window, and the global index of each, come from
# Sylvester inertia instead of a dense spectrum: the number of negative pivots
# of the LDL' factorization of Hk - E is the number of eigenvalues of Hk below
# E. Summed over sectors at Elo this is the filling just below the window, so
# the window states get their exact global index m = n_below + 1, ... .
# If the dense spectrum flux_spectrum_C3_g<g>_phi=pi6.jld2 exists (g <= 10)
# both counts and energies are checked against it.
#
# Saved: E, state_index, c3_sector, and the rows of the eigenvectors on the
# union of the prefix blocks (Vreg, rows = reg_idx, global site indices).
# env WINDOW_SAVE_PSI=1 also saves the full N x nwin Psi (16 GB at g=11, 0.2 window).
using LinearAlgebra, SparseArrays, ITensors, ITensorMPS, JLD2, Printf
using FractalMPO
BLAS.set_num_threads(parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", string(Sys.CPU_THREADS))))
resdir = resultsdir("exact_spectrum")
mkpath(resdir)
say(x) = (println(x); flush(stdout))

length(ARGS) >= 4 || error("Usage: julia window_eigvecs_c3.jl g Elo Ehi prefix [prefix ...]")
g = parse(Int, ARGS[1])
Elo, Ehi = parse(Float64, ARGS[2]), parse(Float64, ARGS[3])
prefixes = [parse.(Int, split(a, ",")) for a in ARGS[4:end]]
phi = pi / 6; N = 3^g
save_psi = get(ENV, "WINDOW_SAVE_PSI", "0") == "1"

# c3_perm, c3_sector_isometry, window_eigs, count_below: see src/Sierpinski/ExactC3.jl

# Prefix blocks: global indices off + 1 : off + 3^(g - length(pf)).
sites = siteinds("Qudit", g; dim=3)
blockrange(pf) = (off = sum((pf[i] - 1) * 3^(g - i) for i in eachindex(pf)); (off + 1):(off + 3^(g - length(pf))))
reg_idx = sort(unique(reduce(vcat, [collect(blockrange(pf)) for pf in prefixes])))

t = time()
Hs = sparse_hamiltonian_from_mpo(sites, sierpinski_gasket_flux_mpo(sites, phi))
p = c3_perm(g); Pσ = sparse(p, 1:N, ones(N))
@assert maximum(abs, Hs * Pσ - Pσ * Hs; init=0.0) < 1e-12
say(@sprintf("g=%d N=%d, sparse H %.0fs, window [%g, %g], %d region rows", g, N, time() - t, Elo, Ehi, length(reg_idx)))

specfile = joinpath(resdir, "flux_spectrum_C3_g$(g)_phi=pi6.jld2")
E_sec_ref = isfile(specfile) ? JLD2.load(specfile, "E_sectors") : nothing

E = Float64[]; Vs = Matrix{ComplexF64}[]; ksec = Int[]; n_below = 0
for k in 0:2
    V = c3_sector_isometry(p, k)
    Hk = sparse(V' * Hs * V); Hk = (Hk + Hk') / 2
    t = time()
    nlo, plo = count_below(Hk, Elo)
    nhi, phi_ = count_below(Hk, Ehi)
    global n_below += nlo
    say(@sprintf("sector k=%d: inertia %d below Elo, %d below Ehi -> %d in window (min|pivot| %.1e, %.1e), %.0fs",
                 k, nlo, nhi, nhi - nlo, plo, phi_, time() - t))
    # A ~zero pivot means an edge sits on (or next to) an eigenvalue -- e.g.
    # the exactly degenerate level at E=2 -- and its sign, hence the count, is noise.
    min(plo, phi_) < 1e-10 && error("sector k=$k: window edge on an eigenvalue (pivot $(min(plo, phi_))), move Elo/Ehi")
    if E_sec_ref !== nothing
        rlo, rhi = count(<(Elo), E_sec_ref[k+1]), count(<(Ehi), E_sec_ref[k+1])
        (rlo, rhi) == (nlo, nhi) || error("sector k=$k: inertia ($nlo, $nhi) != dense spectrum ($rlo, $rhi)")
    end
    t = time()
    Ek, Xk, its = window_eigs(Hk, Elo, Ehi, nhi - nlo)
    length(Ek) == nhi - nlo || error("sector k=$k: found $(length(Ek)) states, inertia says $(nhi - nlo)")
    Vk = V * Xk
    append!(E, Ek); append!(ksec, fill(k, length(Ek)))
    push!(Vs, save_psi ? Vk : Vk[reg_idx, :])
    msg = E_sec_ref === nothing ? "" :
          @sprintf(", max|E - E_dense| = %.1e", maximum(abs, Ek - sort(filter(x -> Elo <= x <= Ehi, E_sec_ref[k+1])); init=0.0))
    say(@sprintf("  %d states, %d its, %.0fs%s", length(Ek), its, time() - t, msg))
end
o = sortperm(E); E = E[o]; ksec = ksec[o]
W = reduce(hcat, Vs)[:, o]; Vs = nothing
state_index = n_below .+ (1:length(E))

if save_psi
    res = [norm(Hs * view(W, :, j) - E[j] * view(W, :, j)) for j in eachindex(E)]
    @printf("max residual |H psi - E psi| = %.1e,  max|Psi'Psi - I| = %.1e\n", maximum(res), maximum(abs, W' * W - I))
end

tag = @sprintf("g%d_E%g_%g_prefix%s", g, Elo, Ehi, join(join.(prefixes), "-"))
out = joinpath(resdir, "window_$(tag).jld2")
if save_psi
    jldsave(out; g, phi, prefixes, Elo, Ehi, E, state_index=collect(state_index), c3_sector=ksec,
            reg_idx, Vreg=W[reg_idx, :], Psi=W)
else
    jldsave(out; g, phi, prefixes, Elo, Ehi, E, state_index=collect(state_index), c3_sector=ksec,
            reg_idx, Vreg=W)
end
say("saved $out  ($(length(E)) states, global indices $(first(state_index))-$(last(state_index)))")
