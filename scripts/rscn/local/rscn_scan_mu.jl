using LinearAlgebra, ITensors, ITensorMPS
using Plots
using JLD2
using Printf
using Adapt

using FractalMPO
using FractalMPO: _gpu_gc!

# ============================================================
# Real-space (Kitaev) Chern marker nu(E) from ENERGY-driven SP2 with a fixed
# smearing width. Proof of concept for nu(E) in the sparse (edge-state)
# regions, where neither Nocc-driven SP2 (limit-cycles: no gap at the KPM
# Nocc) nor McWeeny (never idempotent, E_F is always ~a level spacing from a
# level) terminates.
#
#   julia rscn_scan_mu.jl <g> <nE> [dosfile]
#
# env: SIGMA        target 10-90% width of the Fermi step        (1e-3)
#      RSCN_EWIN    "lo,hi" energy window of the grid            (dosfile window inset 0.1, else -2.8,2.8)
#      RSCN_LS      marker region depth                          (min(6, g-2))
#      RSCN_MAXDIM                                               (min(3^(2(g÷2)), 3000))
#      RSCN_GPU=1   run the MPO chain on the GPU
#
# P = f(H) with f a KNOWN smoothed step (see fermi_projector_sp2_mu). It is a
# finite-temperature density matrix: nu is not guaranteed quantized, and in
# dense regions it is smeared over ~[E-sigma, E+sigma].
#
# CUTOFFS. ITensor's cutoff bounds the discarded sum of s^2 RELATIVE to the
# total Frobenius^2 weight, which for P is Tr(P^2) ~ Nocc. So one truncation
# discards up to ~cutoff*Nocc, in units of STATES. One edge state is one unit;
# at g=17 (Nocc ~ 4e7) resolving it needs cutoff*Nocc*g << 1, and errors near
# E_F are further amplified by the remaining steps' slope. Hence:
#   * F64 only: 1 state in 4e7 is 2.5e-8 relative, below eps(Float32).
#   * sp2_cutoff = 1e-15 -> ~4e-8 states per truncation at g=17. This is NOT
#     the double-precision floor (it keeps s/s_max >~ 3e-8; roundoff is at
#     s^2 ~ eps^2), so it can be tightened if chi allows.
#   * marker c = 1e-14: worst-case trace error ~|A|*sqrt(c) = 2.4e-5 for
#     |A|=243, against a signal nu/12pi ~ 0.027. (c=1e-10 would allow ~10% of
#     nu, c=1e-6 more than nu itself.)
#
# At N <= 3^8 the same f(H) and the sharp step are also evaluated densely:
# MPO vs dense-f is the truncation error, dense-f vs sharp is the smearing.
# ============================================================

length(ARGS) >= 2 || error("Usage: julia rscn_scan_mu.jl <g> <nE> [dosfile]")
g  = parse(Int, ARGS[1])
nE = parse(Int, ARGS[2])
dosfile = length(ARGS) >= 3 ? ARGS[3] : nothing

phi  = pi / 6
qdim = 3
N    = qdim^g

sigma_target = parse(Float64, get(ENV, "SIGMA", "1e-3"))
Ls = parse(Int, get(ENV, "RSCN_LS", string(min(6, g - 2))))
g - Ls >= 2 || error("g=$g too small for prefix [3,3,...] with region depth Ls=$Ls")
prefix = vcat([3, 3], fill(1, g - Ls - 2))
maxdim = parse(Int, get(ENV, "RSCN_MAXDIM", string(min(qdim^(2 * (g ÷ 2)), 3000))))
use_gpu = get(ENV, "RSCN_GPU", "0") == "1"

sp2_cutoff = 1e-15
h_cutoff   = 1e-15
c          = 1e-14

# Purification window: |H| <= max coordination (4) * |t| (1), rigorously. A
# window that does not bracket the spectrum makes SP2 diverge; the extra width
# over the true spectrum costs ~1 iteration.
Emin, Emax = -4.0, 4.0

# Energy grid. nE even keeps E=0 (phi=pi/6 flat band, nu ill-defined) off a
# symmetric grid.
if haskey(ENV, "RSCN_EWIN")
    lo, hi = parse.(Float64, split(ENV["RSCN_EWIN"], ","))
elseif !isnothing(dosfile)
    d = JLD2.load(dosfile)
    d["g"] == g || error("dosfile is for g=$(d["g"]), not g=$g")
    lo, hi = d["Emin"] + 0.1, d["Emax"] - 0.1
else
    lo, hi = -2.8, 2.8
end
Egrid = collect(range(lo, hi, length=nE))
isodd(nE) && abs(lo + hi) < 1e-12 && @warn "odd nE on a symmetric window puts E=0 (flat band) on the grid"

println("RSCN (energy-driven SP2) scan, g=$g (N=$N), phi=$phi")
println("  grid: $nE points in [$lo, $hi]; purification window ($Emin, $Emax)")
println("  sigma_target=$sigma_target, maxdim=$maxdim, cutoffs: H=$h_cutoff sp2=$sp2_cutoff marker=$c (F64)")
println("  marker region: prefix=$prefix, Ls=$Ls ($(qdim^Ls) sites), device=$(use_gpu ? "GPU" : "CPU")")
flush(stdout)

sites = siteinds("Qudit", g; dim=qdim)
H_mpo = sierpinski_gasket_flux_mpo(sites, phi; cutoff=h_cutoff)
if use_gpu
    using CUDA
    H_mpo = adapt(CuArray, H_mpo)
end
println("H built, bonddims=$(bonddims(H_mpo))")

# ------------------------------------------------------------
# Dense reference (small g only)
# ------------------------------------------------------------
do_dense = N <= 3^8
if do_dense
    println("Dense reference: diagonalizing N=$N...")
    _, (Alist, Blist, Clist) = prefix_region_projector_mpo(sites, prefix)
    # Suffix-local -> global is a constant shift (site 1 most significant),
    # as in test/test_rscn_vs_energy_g7.jl.
    off = sum((prefix[i] - 1) * qdim^(g - i) for i in 1:length(prefix))
    iA, iB, iC = off .+ Alist, off .+ Blist, off .+ Clist
    F = eigen(Hermitian(mpo_dense(sites, sierpinski_gasket_flux_mpo(sites, phi; cutoff=h_cutoff))))
    evals, V = F.values, F.vectors
    @assert Emin < evals[1] && evals[end] < Emax
    VA, VB, VC = V[iA, :], V[iB, :], V[iC, :]
    function dense_nu(w)   # w = occupation of each eigenstate
        PXY(VX, VY) = VX * Diagonal(w) * VY'
        PAB, PBC, PCA = PXY(VA, VB), PXY(VB, VC), PXY(VC, VA)
        PAC, PCB, PBA = PXY(VA, VC), PXY(VC, VB), PXY(VB, VA)
        return real(12π * im * (tr(PAB * PBC * PCA) - tr(PAC * PCB * PBA)))
    end
end

# ------------------------------------------------------------
# Scan
# ------------------------------------------------------------
nu      = fill(NaN, nE)
trP     = fill(NaN, nE)
idem    = fill(NaN, nE)
sig     = fill(NaN, nE)
niters  = zeros(Int, nE)
chis    = zeros(Int, nE)
secs    = fill(NaN, nE)
nu_f    = fill(NaN, nE)   # dense, same f(H)
nu_sh   = fill(NaN, nE)   # dense, sharp step
trP_f   = fill(NaN, nE)
nocc_sh = fill(-1, nE)
gap_EF  = fill(NaN, nE)   # distance from E_F to nearest level

for (i, E) in enumerate(Egrid)
    n = sp2_mu_niter(E, Emin, Emax; sigma_target=sigma_target)
    t0 = time()
    P, info = fermi_projector_sp2_mu(sites, H_mpo; fermi=E, Emin=Emin, Emax=Emax,
                                     niter=n, cutoff=sp2_cutoff, maxdim=maxdim, verbose=true)
    trP[i], idem[i], sig[i], niters[i], chis[i] = info.Nocc, info.idem_err, info.sigma, info.niter, info.chi

    if trP[i] < 0.5 || trP[i] > N - 0.5
        nu[i] = 0.0   # empty/full: nu=0 analytically, and P=0 crashes the marker
    else
        nu[i] = real(real_space_chern_marker(sites, P, prefix; T=ComplexF64, maxdim=maxdim, cutoff=c).nu)
    end
    secs[i] = time() - t0

    if do_dense
        w = [sp2_mu_filter(λ, Emin, Emax, info.branches) for λ in evals]
        nu_f[i], trP_f[i] = dense_nu(w), sum(w)
        nocc_sh[i] = count(<(E), evals)
        nu_sh[i] = dense_nu(Float64.(evals .< E))
        gap_EF[i] = minimum(abs.(evals .- E))
    end

    @printf("[%2d/%d] E=%+.4f niter=%d sigma=%.2e chi=%d%s Tr(P)=%.3f idem=%.2e nu=%+.5f  (%.1fs)",
            i, nE, E, n, sig[i], chis[i], info.saturated ? "(SAT)" : "", trP[i], idem[i], nu[i], secs[i])
    do_dense && @printf("  | dense f: nu=%+.5f Tr=%.3f  sharp: nu=%+.5f Nocc=%d  dist-to-level=%.1e",
                        nu_f[i], trP_f[i], nu_sh[i], nocc_sh[i], gap_EF[i])
    println(); flush(stdout)

    P = nothing
    use_gpu && _gpu_gc!()
end

if do_dense
    println("\nmax |nu_MPO - nu_dense(f)| = $(maximum(abs.(nu .- nu_f)))   (truncation)")
    println("max |nu_dense(f) - nu_sharp| = $(maximum(abs.(nu_f .- nu_sh)))   (smearing)")
end
println("max |nu(E) - nu(-E)| = $(maximum(abs.(nu .- reverse(nu))))   (PHS; meaningful on a symmetric window)")

# ------------------------------------------------------------
# Save + plot
# ------------------------------------------------------------
outdir = resultsdir("flux")
mkpath(outdir)
tag = "g$(g)_nE$(nE)_Ls$(Ls)_sigma$(sigma_target)"
jldsave(joinpath(outdir, "rscn_mu_$tag.jld2");
        Egrid, nu, trP, idem, sig, niters, chis, secs, nu_f, nu_sh, trP_f, nocc_sh, gap_EF,
        params=(; g, phi, nE, lo, hi, Emin, Emax, sigma_target, Ls, prefix, maxdim,
                  sp2_cutoff, h_cutoff, c, use_gpu))

p = scatter(nu, Egrid; label="MPO", ms=3, msw=0, xlabel="ν", ylabel="E", xlims=(-1.5, 1.5))
if do_dense
    scatter!(p, nu_f, Egrid; label="dense f(H)", ms=2, msw=0, marker=:x)
    scatter!(p, nu_sh, Egrid; label="dense sharp", ms=2, msw=0, marker=:diamond)
end
vline!(p, [-1, 0, 1]; ls=:dash, lw=0.5, color=:grey, label=false)
savefig(p, joinpath(outdir, "rscn_mu_$tag.pdf"))
println("Saved to $outdir/rscn_mu_$tag.{jld2,pdf}")
