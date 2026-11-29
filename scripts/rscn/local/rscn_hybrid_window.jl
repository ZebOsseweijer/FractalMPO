# Kitaev marker at EVERY gap of an energy window, beyond the reach of dense
# diagonalization: one SP2 projector P0 at a reference gap n0 inside the
# window, plus the exact window eigenstates from window_eigvecs_c3.jl,
#
#     P(n) = P0 + sum_{n0 < m <= n} |m><m|      (n > n0)
#     P(n) = P0 - sum_{n < m <= n0} |m><m|      (n < n0),
#
# all restricted to the marker region (a prefix block of 3^(g-len) sites), where
#     nu = 12 pi i [Tr(P_AB P_BC P_CA) - Tr(P_AC P_CB P_BA)]
# as in rscn_exact_c3.jl. The only approximation is P0 (SP2 truncation and
# idempotency error), and it enters every filling of the window identically.
#
#   julia rscn_hybrid_window.jl <window_*.jld2> [exact rscn_exact_*.jld2 ...]
# Exact files (keys Nocc, nu; g <= 10 only) are compared at the common fillings.
#
# Checks printed: nu(n0) from the dense P0 block vs the MPO-chain marker
# (real_space_chern_marker) on the same P0 -- tests the block extraction and
# its basis convention; SP2 Tr(P0) - n0 and idempotency.
#
# env: RSCN_HYBRID_NOCC  reference gap n0 (default: the widest gap in the window)
#      RSCN_MAXDIM (1200), RSCN_TOL (1e-8), RSCN_OCC_TOL (1e-6), RSCN_NITER (300),
#      RSCN_GPU (1)      as in rscn_scan_fillings.jl
#      RSCN_EMIN/EMAX    SP2 spectral window (default: Gershgorin bound of sparse H)
using LinearAlgebra, SparseArrays, ITensors, ITensorMPS, JLD2, Printf
using Adapt

using FractalMPO
BLAS.set_num_threads(parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", string(Sys.CPU_THREADS))))
say(x) = (println(x); flush(stdout))

length(ARGS) >= 1 || error("Usage: julia rscn_hybrid_window.jl <window_*.jld2> [rscn_exact_*.jld2 ...]")
w = JLD2.load(ARGS[1])
g, phi, prefixes = w["g"], w["phi"], w["prefixes"]
E, m, Vreg, reg_idx = w["E"], w["state_index"], w["Vreg"], w["reg_idx"]
N = 3^g; tol_deg = 1e-6      # same degeneracy tolerance as rscn_exact_c3.jl

# Gaps strictly inside the window (both neighbours known): filling n = m[i].
igap = [i for i in 1:length(E)-1 if E[i+1] - E[i] >= tol_deg]
Nocc = m[igap]; EF = [(E[i] + E[i+1]) / 2 for i in igap]; width = [E[i+1] - E[i] for i in igap]
n0 = haskey(ENV, "RSCN_HYBRID_NOCC") ? parse(Int, ENV["RSCN_HYBRID_NOCC"]) : Nocc[argmax(width)]
j0 = findfirst(==(n0), Nocc)
j0 === nothing && error("reference Nocc=$n0 is not a gap inside the window")
say(@sprintf("g=%d, window [%g, %g]: %d states, %d gaps; reference n0=%d (E_F=%.6f, gap %.2e)",
             g, w["Elo"], w["Ehi"], length(E), length(Nocc), n0, EF[j0], width[j0]))

maxdim  = parse(Int, get(ENV, "RSCN_MAXDIM", "1200"))
tol_rel = parse(Float64, get(ENV, "RSCN_TOL", "1e-8"))
occ_rel = parse(Float64, get(ENV, "RSCN_OCC_TOL", "1e-6"))
niter   = parse(Int, get(ENV, "RSCN_NITER", "300"))
use_gpu = get(ENV, "RSCN_GPU", "1") == "1"
sp2_cutoff = 1e-13; h_cutoff = 1e-13; c = 1e-13

sites = siteinds("Qudit", g; dim=3)
H_mpo = sierpinski_gasket_flux_mpo(sites, phi; cutoff=h_cutoff)
if haskey(ENV, "RSCN_EMIN")
    Emin, Emax = parse(Float64, ENV["RSCN_EMIN"]), parse(Float64, ENV["RSCN_EMAX"])
else
    Hs = sparse_hamiltonian_from_mpo(sites, H_mpo)
    Emax = maximum(sum(abs, Hs; dims=2)); Emin = -Emax; Hs = nothing
end
if use_gpu
    using CUDA
    CUDA.functional() || error("CUDA is not functional (RSCN_GPU=0 runs on the CPU)")
    H_mpo = adapt(CuArray, H_mpo)
end
say(@sprintf("SP2 at Nocc=%d, window (%.4f, %.4f), maxdim=%d, tol idem=%g occ=%g, %s",
             n0, Emin, Emax, maxdim, tol_rel, occ_rel, use_gpu ? "GPU" : "CPU"))

t = time()
P = fermi_projector_sp2(sites, H_mpo; Nocc=n0, Emin, Emax, niter, maxdim, cutoff=sp2_cutoff,
                        verbose=true, tol=tol_rel, occ_tol=occ_rel)
trP  = real(trace_mpo(P, ComplexF64))
idem = real(trace_mpo(apply(P, P; alg="zipup", cutoff=sp2_cutoff, maxdim=maxdim), ComplexF64)) - trP
chi  = maximum(linkdims(P))
say(@sprintf("SP2 %.0fs: Tr(P)-n0=%+.2e  Tr(P^2)-Tr(P)=%+.2e  chi=%d%s", time() - t, trP - n0, idem, chi,
             chi >= maxdim ? " (SAT)" : ""))

# Dense block of P on one prefix: fix the prefix digit on both legs of the
# first len sites, contract the rest. Row/column order as in mpo_dense (first
# suffix site most significant), i.e. local index l <-> global off + l.
function prefix_block(P::MPO, sites, pf)
    C = ITensor(1.0)
    for n in eachindex(pf)
        C *= P[n] * onehot(prime(sites[n]) => pf[n]) * onehot(dag(sites[n]) => pf[n])
    end
    for n in length(pf)+1:length(sites)
        C *= P[n]
    end
    suf = reverse(sites[length(pf)+1:end])
    d = 3^length(suf)
    return reshape(Array(C, prime.(suf)..., suf...), d, d)
end

function kitaev_nu(Pr, A, B, C)
    t1 = tr(Pr[A, B] * Pr[B, C] * Pr[C, A]); t2 = tr(Pr[A, C] * Pr[C, B] * Pr[B, A])
    return real(12π * im * (t1 - t2))
end

Pcpu = use_gpu ? cpu(P) : P
refs = [JLD2.load(f) for f in ARGS[2:end]]
blockrange(pf) = (off = sum((pf[i] - 1) * 3^(g - i) for i in eachindex(pf)); (off + 1):(off + 3^(g - length(pf))))

for pf in prefixes
    t = time()
    P0 = prefix_block(Pcpu, sites, pf)
    d = size(P0, 1); blk = d ÷ 3
    child(a) = ((a - 1) * blk + 1):(a * blk)
    A, B, C = child(1), child(3), child(2)            # digits as in _child_region_projector_mpo
    rows = [searchsortedfirst(reg_idx, i) for i in blockrange(pf)]
    V = Vreg[rows, :]

    nu = zeros(length(Nocc))
    nu[j0] = kitaev_nu(P0, A, B, C)
    Pr = copy(P0)                                        # upward: add states n0+1 .. n
    for j in j0+1:length(Nocc)
        r = (Nocc[j-1] + 1 - m[1] + 1):(Nocc[j] - m[1] + 1)
        mul!(Pr, view(V, :, r), view(V, :, r)', 1, 1)
        nu[j] = kitaev_nu(Pr, A, B, C)
    end
    Pr = copy(P0)                                        # downward: remove states n+1 .. n0
    for j in j0-1:-1:1
        r = (Nocc[j] + 1 - m[1] + 1):(Nocc[j+1] - m[1] + 1)
        mul!(Pr, view(V, :, r), view(V, :, r)', -1, 1)
        nu[j] = kitaev_nu(Pr, A, B, C)
    end

    mk = real_space_chern_marker(sites, P, pf; T=ComplexF64, maxdim=maxdim, cutoff=c)
    say(@sprintf("prefix %s (%d sites): %d fillings in %.0fs; nu(n0): dense block %+.8f, MPO chain %+.8f, |P0-P0'| = %.1e",
                 string(pf), d, length(Nocc), time() - t, nu[j0], real(mk.nu), maximum(abs, P0 - P0')))

    for r in refs
        r["prefix"] == pf || continue
        common = intersect(Nocc, r["Nocc"])
        isempty(common) && continue
        dev = [nu[searchsortedfirst(Nocc, n)] - r["nu"][searchsortedfirst(r["Nocc"], n)] for n in common]
        @printf("  vs exact: %d common fillings, max|Δν| = %.1e, mean Δν = %+.1e\n", length(common), maximum(abs, dev), sum(dev) / length(dev))
    end

    out = replace(ARGS[1], "window_" => "rscn_hybrid_", r"_prefix.*\.jld2$" => "_prefix$(join(pf)).jld2")
    jldsave(out; g, phi, prefix=pf, Elo=w["Elo"], Ehi=w["Ehi"], Nocc, EF, gap=width, nu,
            n0, nu_mpo_n0=real(mk.nu), trP, idem, chi, sp2_params=(; Emin, Emax, maxdim, niter, tol_rel, occ_rel, sp2_cutoff))
    say("  saved $out")
end
