# Kitaev marker at EVERY gap of an energy window, evaluated with the MPO chain
# (real_space_chern_marker) on an MPO projector
#
#     P(n) = P0 + sum_{n0 < m <= n} |m><m|,
#
# P0 the SP2 MPO at the filling n0 just below the window, |m> the exact window
# eigenstates of window_eigvecs_c3.jl (run with WINDOW_SAVE_PSI=1) converted to
# MPS by sequential SVD. Upward sweep only; each filling adds its (possibly
# degenerate) block of states, truncating P after every state.
#
#   julia rscn_hybrid_window_mpo.jl <window_*.jld2>
# Elo and Ehi of the window file must sit in the two true gaps bounding the
# sweep: n0 = m[1]-1 and m[end] are then fillings too (the inertia pivots of
# window_eigvecs_c3.jl certify that neither edge is on an eigenvalue).
#
# Three representations, each run independently (RSCN_MODES selects), with
# per-filling and total wall times saved and summarised at the end:
#   full    P(n) on the whole system. "Explodes" (aborts, keeping what it has)
#           when a pre-truncation bond exceeds RSCN_EXPLODE (outer(psi',psi)
#           has bond chi_psi^2) or on OOM.
#   region  P_R(n) = Pi_R P(n) Pi_R, Pi_R the prefix-block projector. Exact for
#           the marker: the Kitaev traces only see P inside the region.
#   dense   the dense 3^(g-len) block of P on the free suffix tensors, as in
#           rscn_hybrid_window.jl.
#
# env: RSCN_HYBRID_NOCC  n0 (default and only allowed value: m[1]-1)
#      RSCN_MAXDIM (1200), RSCN_TOL (1e-8), RSCN_OCC_TOL (1e-6), RSCN_NITER (300),
#      RSCN_GPU (1)      as in rscn_hybrid_window.jl
#      RSCN_EMIN/EMAX    SP2 spectral window (default: Gershgorin bound of sparse H)
#      RSCN_MODES (full,region,dense), RSCN_EXPLODE (3000), RSCN_PSI_CUTOFF (1e-12), RSCN_P_CUTOFF (1e-13),
#      RSCN_PRINT_EVERY (25)  marker-chain bond dimensions every this many fillings
#      RSCN_PREFIXES     marker regions, ';'-separated, each comma-separated (default: the window file's)
# P0 is cached in data/Results/exact_spectrum/P0_sp2_g<g>_Nocc<n0>_maxdim<maxdim>_tol<tol>_occ<occ>.jld2.
using LinearAlgebra, SparseArrays, ITensors, ITensorMPS, JLD2, Printf
using Adapt

using FractalMPO
BLAS.set_num_threads(parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", string(Sys.CPU_THREADS))))
say(x) = (println(x); flush(stdout))

length(ARGS) >= 1 || error("Usage: julia rscn_hybrid_window_mpo.jl <window_*.jld2>")
w = JLD2.load(ARGS[1])
haskey(w, "Psi") || error("$(ARGS[1]) has no Psi: rerun window_eigvecs_c3.jl with WINDOW_SAVE_PSI=1")
g, phi, prefixes, Elo, Ehi = w["g"], w["phi"], w["prefixes"], w["Elo"], w["Ehi"]
E, m, Psi = w["E"], w["state_index"], w["Psi"]
w = nothing
# Psi is stored on all N sites, so any marker region works, not only the window file's.
haskey(ENV, "RSCN_PREFIXES") && (prefixes = [parse.(Int, split(p, ",")) for p in split(ENV["RSCN_PREFIXES"], ";")])
N = 3^g; tol_deg = 1e-6      # same degeneracy tolerance as rscn_exact_c3.jl

# Fillings: the anchor below the window, every gap inside it, and the top edge.
igap = [i for i in eachindex(E) if i == length(E) || E[i+1] - E[i] >= tol_deg]
Nocc = [m[1] - 1; m[igap]]
EF   = [Elo; [i == length(E) ? Ehi : (E[i] + E[i+1]) / 2 for i in igap]]
gapw = [NaN; [i == length(E) ? NaN : E[i+1] - E[i] for i in igap]]
nfill = length(Nocc)
n0 = parse(Int, get(ENV, "RSCN_HYBRID_NOCC", string(Nocc[1])))
n0 == Nocc[1] || error("upward sweep only: RSCN_HYBRID_NOCC=$n0 must be the filling below the window, $(Nocc[1])")
say(@sprintf("g=%d, window [%g, %g]: %d states (%d-%d), %d fillings from n0=%d to %d; largest degenerate block %d",
             g, Elo, Ehi, length(E), m[1], m[end], nfill, n0, Nocc[end], maximum(diff(Nocc))))
say(@sprintf("  edge margins: E[1]-Elo = %.3e, Ehi-E[end] = %.3e", E[1] - Elo, Ehi - E[end]))

maxdim  = parse(Int, get(ENV, "RSCN_MAXDIM", "1200"))
tol_rel = parse(Float64, get(ENV, "RSCN_TOL", "1e-8"))
occ_rel = parse(Float64, get(ENV, "RSCN_OCC_TOL", "1e-6"))
niter   = parse(Int, get(ENV, "RSCN_NITER", "300"))
use_gpu = get(ENV, "RSCN_GPU", "1") == "1"
modes   = split(get(ENV, "RSCN_MODES", "full,region,dense"), ",")
explode = parse(Int, get(ENV, "RSCN_EXPLODE", "3000"))
psi_cutoff = parse(Float64, get(ENV, "RSCN_PSI_CUTOFF", "1e-12"))
p_cutoff   = parse(Float64, get(ENV, "RSCN_P_CUTOFF", "1e-13"))
print_every = parse(Int, get(ENV, "RSCN_PRINT_EVERY", "25"))
sp2_cutoff = 1e-13; h_cutoff = 1e-13; c = 1e-13
all(in(("full", "region", "dense")), modes) || error("RSCN_MODES entries must be full, region or dense")
if use_gpu
    using CUDA
    CUDA.functional() || error("CUDA is not functional (RSCN_GPU=0 runs on the CPU)")
end
todev(x) = use_gpu ? adapt(CuArray, x) : x

# ----------------------------------------------------------------------------
# P0: SP2 at n0, cached (with its site indices, which every later MPO must share)
# ----------------------------------------------------------------------------
resdir = resultsdir("exact_spectrum")
p0file = joinpath(resdir, @sprintf("P0_sp2_g%d_Nocc%d_maxdim%d_tol%g_occ%g.jld2", g, n0, maxdim, tol_rel, occ_rel))
if isfile(p0file)
    d = JLD2.load(p0file)
    P0, sites, trP0, idem0, t_sp2 = d["P"], d["sites"], d["trP"], d["idem"], get(d, "t_sp2", NaN)
    say(@sprintf("loaded P0 from %s: Tr(P)-n0=%+.2e  Tr(P^2)-Tr(P)=%+.2e  chi=%d", p0file, trP0 - n0, idem0, maxlinkdim(P0)))
    H_cpu = sierpinski_gasket_flux_mpo(sites, phi; cutoff=h_cutoff)
else
    sites = siteinds("Qudit", g; dim=3)
    H_cpu = sierpinski_gasket_flux_mpo(sites, phi; cutoff=h_cutoff)
    if haskey(ENV, "RSCN_EMIN")
        Emin, Emax = parse(Float64, ENV["RSCN_EMIN"]), parse(Float64, ENV["RSCN_EMAX"])
    else
        Hs = sparse_hamiltonian_from_mpo(sites, H_cpu)
        Emax = maximum(sum(abs, Hs; dims=2)); Emin = -Emax; Hs = nothing
    end
    say(@sprintf("SP2 at Nocc=%d, window (%.4f, %.4f), maxdim=%d, tol idem=%g occ=%g, %s",
                 n0, Emin, Emax, maxdim, tol_rel, occ_rel, use_gpu ? "GPU" : "CPU"))
    t = time()
    P = fermi_projector_sp2(sites, todev(H_cpu); Nocc=n0, Emin, Emax, niter, maxdim, cutoff=sp2_cutoff,
                            verbose=true, tol=tol_rel, occ_tol=occ_rel)
    trP0  = real(trace_mpo(P, ComplexF64))
    idem0 = real(trace_mpo(apply(P, P; alg="zipup", cutoff=sp2_cutoff, maxdim=maxdim), ComplexF64)) - trP0
    P0 = use_gpu ? adapt(Array, P) : P; P = nothing
    t_sp2 = time() - t
    jldsave(p0file; P=P0, sites, trP=trP0, idem=idem0, t_sp2,
            sp2_params=(; Emin, Emax, maxdim, niter, tol_rel, occ_rel, sp2_cutoff))
    say(@sprintf("SP2 %.0fs: Tr(P)-n0=%+.2e  Tr(P^2)-Tr(P)=%+.2e  chi=%d%s  (saved %s)", t_sp2, trP0 - n0, idem0,
                 maxlinkdim(P0), maxlinkdim(P0) >= maxdim ? " (SAT)" : "", p0file))
end
say("  P0 link dims: $(linkdims(P0))")

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
blockrange(pf) = (off = sum((pf[i] - 1) * 3^(g - i) for i in eachindex(pf)); (off + 1):(off + 3^(g - length(pf))))
states(j) = (Nocc[j-1] + 1 - m[1] + 1):(Nocc[j] - m[1] + 1)     # window columns added at filling j

# Global index n <-> digits with site 1 most significant (index_to_digits), i.e.
# the column-major array over reverse(sites), as in mpo_dense / mps_dense.
function vec_to_mps(v)
    T = ITensor(reshape(v, ntuple(_ -> 3, g)), reverse(sites)...)
    return MPS(T, sites; cutoff=psi_cutoff, maxdim=N)
end

# Window state k as an MPS, optionally zeroed outside the prefix block of pf.
function psi_mps(k, pf)
    v = Psi[:, k]
    if pf !== nothing
        vr = zero(v); br = blockrange(pf); vr[br] = v[br]; v = vr
    end
    ψ = vec_to_mps(v)
    err = 1 - abs(dot(v, mps_dense(sites, ψ))) / sum(abs2, v)    # SVD truncation loss
    return ψ, err
end

# Pi_R P Pi_R for the prefix block R: keep only the pf digits on both legs of the prefix sites.
function restrict_mpo(P::MPO, pf)
    R = copy(P)
    for n in eachindex(pf)
        s, a = sites[n], pf[n]
        R[n] = (R[n] * onehot(prime(s) => a) * onehot(dag(s) => a)) * onehot(prime(s) => a) * onehot(dag(s) => a)
    end
    truncate!(R; cutoff=p_cutoff, maxdim=maxdim)
    return R
end

isoom(e) = e isa OutOfMemoryError || occursin("OutOfGPUMemory", string(typeof(e)))

outfile(mode, pf) = joinpath(resdir, @sprintf("rscn_hybrid_mpo_g%d_E%g_%g_prefix%s_%s_tol%g_occ%g.jld2", g, Elo, Ehi, join(pf), mode, tol_rel, occ_rel))
function save_results(mode, pf, done, nu, chi_pre, chi_post, chi_psi, trP, t_fill, t_total)
    jldsave(outfile(mode, pf); g, phi, prefix=pf, mode, Elo, Ehi, Nocc, EF, gap=gapw, nu, chi_pre, chi_post, chi_psi,
            trP, done, t_fill, t_total, t_sp2, n0, trP0, idem0, chi0=maxlinkdim(P0),
            params=(; maxdim, explode, psi_cutoff, p_cutoff, marker_cutoff=c, tol_rel, occ_rel))
end

# ----------------------------------------------------------------------------
# MPO sweep (full or region). Returns (fillings done, total time, exploded?).
# ----------------------------------------------------------------------------
function mpo_sweep(mode, pfs)
    say("\n=== $mode MPO sweep, prefixes $(join(string.(pfs), " ")) ===")
    rpf = mode == "full" ? nothing : only(pfs)
    P = mode == "full" ? copy(P0) : restrict_mpo(P0, rpf)
    mode == "region" && say("  P0_R link dims: $(linkdims(P))")
    nu = fill(NaN, nfill, length(pfs)); chi_pre = zeros(Int, nfill); chi_post = zeros(Int, nfill)
    chi_psi = zeros(Int, nfill); trP = fill(NaN, nfill); t_fill = fill(NaN, nfill)
    t_start = time()
    for j in 1:nfill
        t = time(); maxerr = 0.0
        try
            if j > 1
                for (q, k) in enumerate(states(j))
                    ψ, err = psi_mps(k, rpf)
                    χψ = maxlinkdim(ψ); maxerr = max(maxerr, err); chi_psi[j] = max(chi_psi[j], χψ)
                    if j == 2 && q == 1
                        say("  first state m=$(m[k]): psi link dims $(linkdims(ψ)), SVD loss $(@sprintf("%.1e", err))")
                        if mode == "full"
                            say(@sprintf("    <psi|H|psi> - E = %.1e, |psi|^2 - 1 = %.1e", real(inner(ψ', H_cpu, ψ)) - E[k], norm(ψ)^2 - 1))
                            if g <= 7
                                v = Psi[:, k]; O = mpo_dense(outer(ψ', ψ), sites)
                                say(@sprintf("    |dense(outer(psi',psi)) - v v'| = %.1e", maximum(abs, O - v * v')))
                            end
                        end
                    end
                    bond = maxlinkdim(P) + χψ^2
                    if bond > explode
                        say(@sprintf("  EXPLODED at filling %d (m=%d): chi(P)=%d + chi_psi^2=%d^2 = %d > RSCN_EXPLODE=%d",
                                     Nocc[j], m[k], maxlinkdim(P), χψ, bond, explode))
                        return j - 1, time() - t_start, true
                    end
                    P = add(P, outer(ψ', ψ); alg="directsum")
                    chi_pre[j] = max(chi_pre[j], maxlinkdim(P))
                    truncate!(P; cutoff=p_cutoff, maxdim=maxdim)
                end
            else
                chi_pre[j] = maxlinkdim(P)
            end
            chi_post[j] = maxlinkdim(P)
            trP[j] = real(trace_mpo(P, ComplexF64))
            Pd = todev(P)
            verb = j <= 3 || j % print_every == 0 || j == nfill
            for (ip, pf) in enumerate(pfs)
                mk = real_space_chern_marker(sites, Pd, pf; T=ComplexF64, maxdim=maxdim, cutoff=c, verbose=verb)
                nu[j, ip] = real(mk.nu)
            end
            Pd = nothing
        catch e
            isoom(e) || rethrow()
            say("  EXPLODED at filling $(Nocc[j]): out of memory ($(typeof(e)))")
            return j - 1, time() - t_start, true
        end
        trdev = mode == "full" ? @sprintf("Tr(P)-n=%+.1e", trP[j] - Nocc[j]) : @sprintf("Tr(P_R)=%.4f", trP[j])
        t_fill[j] = time() - t
        eta = (time() - t_start) / j * (nfill - j)
        say(@sprintf("  [%d/%d] n=%d E_F=%.5f +%d states: nu=%s  chi_psi<=%d (loss %.0e)  chi(P) %d -> %d%s  %s  %.1fs  (ETA %.1fh)",
                     j, nfill, Nocc[j], EF[j], j > 1 ? length(states(j)) : 0,
                     join([@sprintf("%+.6f", x) for x in nu[j, :]], " "), chi_psi[j], maxerr,
                     chi_pre[j], chi_post[j], chi_post[j] >= maxdim ? " (SAT)" : "", trdev, time() - t, eta / 3600))
        for (ip, pf) in enumerate(pfs)
            save_results(mode, pf, j, nu[:, ip], chi_pre, chi_post, chi_psi, trP, t_fill, time() - t_start)
        end
    end
    say("  $mode sweep done in $(@sprintf("%.1f", time() - t_start))s; saved " * join([outfile(mode, pf) for pf in pfs], ", "))
    return nfill, time() - t_start, false
end

# ----------------------------------------------------------------------------
# Dense suffix block (as rscn_hybrid_window.jl)
# ----------------------------------------------------------------------------
# Dense block of P on one prefix: fix the prefix digit on both legs of the
# first len sites, contract the rest. Row/column order as in mpo_dense (first
# suffix site most significant), i.e. local index l <-> global off + l.
function prefix_block(P::MPO, pf)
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

function dense_sweep(pf)
    say("\n=== dense suffix-block sweep, prefix $(pf) ($(g - length(pf)) free tensors) ===")
    t_start = time()
    Pr = prefix_block(P0, pf)
    d = size(Pr, 1); blk = d ÷ 3
    child(a) = ((a - 1) * blk + 1):(a * blk)
    A, B, C = child(1), child(3), child(2)            # digits as in _child_region_projector_mpo
    V = Psi[blockrange(pf), :]
    nu = fill(NaN, nfill); t_fill = fill(NaN, nfill)
    for j in 1:nfill
        t = time()
        j > 1 && (r = states(j); mul!(Pr, view(V, :, r), view(V, :, r)', 1, 1))
        nu[j] = kitaev_nu(Pr, A, B, C)
        t_fill[j] = time() - t
    end
    t_total = time() - t_start
    say(@sprintf("  %d fillings in %.2fs (block extraction %.2fs), nu(n0)=%+.6f, nu(end)=%+.6f",
                 nfill, t_total, t_total - sum(t_fill), nu[1], nu[end]))
    z = zeros(Int, nfill)
    save_results("dense", pf, nfill, nu, z, z, z, fill(NaN, nfill), t_fill, t_total)
    say("  saved $(outfile("dense", pf))")
    return nfill, t_total, false
end

# ----------------------------------------------------------------------------
# All modes, independently; timing summary
# ----------------------------------------------------------------------------
summary = Tuple{String,String,Int,Float64,Bool}[]
if "full" in modes
    done, tt, ex = mpo_sweep("full", prefixes)
    for pf in prefixes; push!(summary, ("full", join(pf), done, tt, ex)); end
end
for pf in prefixes
    "region" in modes && push!(summary, ("region", join(pf), mpo_sweep("region", [pf])...))
    "dense"  in modes && push!(summary, ("dense",  join(pf), dense_sweep(pf)...))
end
say(@sprintf("\n=== timing summary (P0 SP2: %.1fs, shared by all modes; full mode: one sweep for all prefixes) ===", t_sp2))
for (mode, pf, done, tt, ex) in summary
    say(@sprintf("  %-6s prefix %-6s %4d/%d fillings  %10.1fs  (%.3fs/filling)%s", mode, pf, done, nfill, tt,
                 tt / max(done, 1), ex ? "  EXPLODED" : ""))
end
