using LinearAlgebra, ITensors, ITensorMPS
using Plots
using JLD2
using Printf

using FractalMPO

# ============================================================
# Validation of the nu(E) pipeline at g=7, where the exact spectrum is
# still available, ahead of running it at g=13 where it is not.
#
# Two independent computations of the same curve:
#
#  (1) EXACT: dense diagonalization -> P(Nocc) = sum_{n<=Nocc} |n><n|, and
#      the Kitaev marker evaluated directly on P. Because the marker only
#      needs the sub-blocks P[A,B], P[B,C], P[C,A] (and the A->C->B
#      partners) of the tripartitioned region, and each of those is only
#      ~|A|x|B| ~ 81x81 for the [1,3] prefix, the whole sweep over EVERY
#      filling is done by rank-1 updates
#          P[X,Y](Nocc) = P[X,Y](Nocc-1) + V[X,Nocc] * V[Y,Nocc]'
#      which costs ~6*81^2 flops per filling. The complete exact nu(E) at
#      full resolution (all N-1 fillings) therefore costs less than a
#      single MPO apply -- there is no reason to subsample it.
#
#  (2) MPO: fermi_projector_purification at a set of Fermi ENERGIES (no
#      occupation input, so nothing here needs the spectrum) followed by
#      real_space_chern_marker -- i.e. exactly the pipeline intended for
#      g=13, run at a size where (1) can check it.
#
# What this is meant to settle:
#   - does the MPO pipeline reproduce the exact marker, and at what maxdim;
#   - is nu flat across each gap, or does it step as E_F crosses in-gap
#     (edge/corner) modes -- the question that makes gap WIDTH the wrong
#     criterion for picking fillings in the first place;
#   - does the purification idempotency error actually discriminate
#     in-gap energies from in-band ones, since that is the flag the g=13
#     scan will rely on to mark untrustworthy points.
# ============================================================

g = 7
phi = pi / 6
prefix = [1, 3, 3]

# Largest bond dimension an exact MPO on these sites can ever need: at bond
# k it is d^(2*min(k, L-k)), so the maximum over bonds is d^(2*(L÷2)).
# Asking for more than that only allocates for ranks that cannot occur --
# at g=7 the bound is 3^6 = 729, against which the maxdim=2500 previously
# hardcoded here (and 2*maxdim = 5000 inside the applies) was reserving
# multi-GB intermediates for nothing. Capped at 2000 for the generations
# where the exact bound is out of reach.
maxdim = min(3^(2 * (g ÷ 2)), 2000)
cutoff = 1e-11
Emin, Emax = -2.9, 2.9   # bracket the spectrum (spans +-2.67313 at g=7); matches spectrum.jl
# Generous cap: log_3(R/delta) predicts only ~14 iterations even at
# delta=1e-6, so anything approaching this bound is the interesting
# (theory-breaking) case rather than a normal cost. Points that hit the cap
# are censored, not converged, and are reported as such.
niter = 150

# Pass --exact-only to (re)generate just the cheap exact curve.
do_mpo = !("--exact-only" in ARGS)
n_mpo_points = 24

outdir = resultsdir("tests")
mkpath(outdir)
sites = siteinds("Qudit", g; dim=3)
N = 3^g

println("Building flux Hamiltonian, g=$g (N=$N), phi=pi/6...")
H_mpo = sierpinski_gasket_flux_mpo(sites, phi)

# --------------------------------------------------------
# Region tripartition. Taken from the SAME routine the MPO marker uses,
# then made dense, so the A/B/C index sets are guaranteed to be in the
# identical basis ordering as mpo_dense(H) rather than re-derived from the
# digit convention by hand.
# --------------------------------------------------------
println("Building region projectors, prefix=$prefix...")
_, (Alist, Blist, Clist) = prefix_region_projector_mpo(sites, prefix)

# For d=3 the tripartition is the combinatorial child-triangle split, which
# returns the suffix-local index lists directly. Suffix-local -> global is a
# constant shift, since both are coarse-to-fine with site 1 most significant.
d = dim(first(sites))
prefix_offset = sum((prefix[i] - 1) * d^(g - i) for i in 1:length(prefix))
idxA, idxB, idxC = prefix_offset .+ Alist, prefix_offset .+ Blist, prefix_offset .+ Clist

println("  |A|=$(length(idxA))  |B|=$(length(idxB))  |C|=$(length(idxC))  (offset $prefix_offset)")
@assert isempty(intersect(idxA, idxB)) && isempty(intersect(idxB, idxC)) && isempty(intersect(idxA, idxC))
@assert length(idxA) + length(idxB) + length(idxC) == d^(g - length(prefix))

# --------------------------------------------------------
# (1) Exact nu at every filling
# --------------------------------------------------------
println("Diagonalizing dense Hamiltonian...")
H_dense = mpo_dense(sites, H_mpo)
F = eigen(Hermitian(H_dense))
evals, V = F.values, F.vectors
H_dense = nothing
println("  spectrum spans [$(round(minimum(evals), digits=5)), $(round(maximum(evals), digits=5))]")
@assert Emin < minimum(evals) && maximum(evals) < Emax "Emin/Emax do not bracket the spectrum"

VA, VB, VC = V[idxA, :], V[idxB, :], V[idxC, :]

PAB = zeros(ComplexF64, length(idxA), length(idxB))
PBC = zeros(ComplexF64, length(idxB), length(idxC))
PCA = zeros(ComplexF64, length(idxC), length(idxA))
PAC = zeros(ComplexF64, length(idxA), length(idxC))
PCB = zeros(ComplexF64, length(idxC), length(idxB))
PBA = zeros(ComplexF64, length(idxB), length(idxA))

nu_exact = zeros(Float64, N - 1)
E_exact = zeros(Float64, N - 1)

println("Sweeping all $(N-1) fillings (exact, rank-1 updates)...")
for n in 1:N-1
    a, b, c = view(VA, :, n), view(VB, :, n), view(VC, :, n)
    # P[X,Y] += V[X,n] * V[Y,n]^dagger
    PAB .+= a .* b'
    PBC .+= b .* c'
    PCA .+= c .* a'
    PAC .+= a .* c'
    PCB .+= c .* b'
    PBA .+= b .* a'

    zABC = tr(PAB * PBC * PCA)
    zACB = tr(PAC * PCB * PBA)
    nu_exact[n] = real(12π * im * (zABC - zACB))
    E_exact[n] = (evals[n] + evals[n+1]) / 2
end

jldsave(joinpath(outdir, "rscn_vs_energy_exact_g$g.jld2");
    g=g, phi=phi, prefix=prefix, evals=evals,
    nu_exact=nu_exact, E_exact=E_exact)

# Report the flat plateaus: contiguous runs where nu is within 0.05 of an
# integer, which is what "quantized over a range of E_F" actually means.
println("\n--- quantized plateaus (|nu - round(nu)| < 0.05, width > 0.01 in E) ---")
let n = 1
    while n <= N - 1
        r = round(nu_exact[n])
        if abs(nu_exact[n] - r) < 0.05 && abs(r) > 0.5
            m = n
            while m < N - 1 && abs(nu_exact[m+1] - r) < 0.05
                m += 1
            end
            width = E_exact[m] - E_exact[n]
            if width > 0.01
                @printf("  nu=%+.0f  E in [%+.5f, %+.5f]  width=%.5f  Nocc %d..%d (nu_filling %.5f..%.5f)\n",
                    r, E_exact[n], E_exact[m], width, n, m, n / N, m / N)
            end
            n = m + 1
        else
            n += 1
        end
    end
end

# nu at the six self-similar fillings (nu = k/9, k/3) that carry the widest
# spectral gaps. Reported explicitly because a wide gap does NOT imply a
# quantized marker -- an in-gap edge/corner branch can sit inside it -- and
# a trivial (nu ~ 0) plateau is deliberately not listed above.
println("\n--- nu at the self-similar (widest-gap) fillings ---")
for (lbl, n) in (("1/9", N ÷ 9), ("2/9", 2N ÷ 9), ("1/3", N ÷ 3),
                 ("2/3", 2N ÷ 3), ("7/9", 7N ÷ 9), ("8/9", 8N ÷ 9))
    @printf("  filling=%-4s Nocc=%5d  E=%+.5f  gap=%.5f  nu=%+.5f\n",
        lbl, n, E_exact[n], evals[n+1] - evals[n], nu_exact[n])
end

# --------------------------------------------------------
# (2) McWeeny purification: convergence cost vs the gap straddling E_F
# --------------------------------------------------------
# What this measures is COST, not accuracy. At g=7 maxdim is the exact
# bound (3^6 = 729), so nothing is truncated and a converged projector is
# necessarily the exact one -- accuracy here is guaranteed by construction
# and would tell us nothing.
#
# The real risk is that in-gap edge/corner modes sit arbitrarily close to
# E_F, shrinking the gap delta without there being any true band. McWeeny
# maps an eigenvalue a distance delta from E_F to 1/2 +- delta/2R and then
# pushes it away from 1/2 by roughly a factor 3 per iteration, so the
# iteration count should grow like log_3(R/delta) -- logarithmic, hence
# survivable. This checks whether that actually holds, or whether the
# prefactor is bad, or whether it breaks down entirely when two levels
# straddle E_F so closely that the iteration struggles to decide which side
# of 1/2 each belongs on.
#
# The controlled variable is therefore delta, NOT E. Energies are chosen by
# picking spectral gaps log-uniformly in SIZE across many decades and
# sitting E_F at each midpoint; sampling E uniformly instead would pile up
# at the typical level spacing and never probe the small-delta tail that
# decides affordability.
if do_mpo
    # Exact degeneracies (gap ~ 0) are excluded: there nu is basis-dependent
    # anyway, so a comparison against "the" exact value is meaningless.
    cand = [(evals[n+1] - evals[n], n) for n in 1:N-1 if evals[n+1] - evals[n] > 1e-10]
    targets = 10.0 .^ range(log10(1e-6), log10(0.25); length=n_mpo_points)

    picks = Int[]
    for t in targets
        _, k = findmin([abs(log(gp) - log(t)) for (gp, _) in cand])
        cand[k][2] in picks || push!(picks, cand[k][2])
    end
    sort!(picks)

    fermis = [(evals[n] + evals[n+1]) / 2 for n in picks]
    # Distance from E_F to the nearest level, i.e. half the straddling gap.
    deltas = [(evals[n+1] - evals[n]) / 2 for n in picks]

    println("\n--- McWeeny convergence vs delta, g=$g, maxdim=$maxdim (exact, no truncation), niter cap=$niter ---")
    @printf("%-3s %-10s %-10s %-9s %-6s %-5s %-10s %-9s %-9s\n",
        "#", "E_F", "delta", "log3(R/d)", "iters", "conv", "idem_err", "nu", "nu_exact")

    nu_mpo = fill(NaN, length(fermis))
    idem = fill(NaN, length(fermis))
    occ = fill(NaN, length(fermis))
    iters = fill(-1, length(fermis))
    preds = fill(NaN, length(fermis))
    conv = falses(length(fermis))

    for (i, EF) in enumerate(fermis)
        P, info = fermi_projector_purification(
            sites, H_mpo;
            fermi=EF, Emin=Emin, Emax=Emax,
            niter=niter, maxdim=maxdim, cutoff=cutoff,
            return_info=true,
        )

        nu = real(real_space_chern_marker(sites, P, prefix; maxdim=maxdim, cutoff=cutoff).nu)
        nu_mpo[i] = nu
        idem[i] = info.idem_err
        occ[i] = info.Nocc
        iters[i] = info.nupdates
        conv[i] = info.converged

        nocc_exact = count(<(EF), evals)
        nu_ref_i = (1 <= nocc_exact <= N - 1) ? nu_exact[nocc_exact] : NaN
        R = max(abs(Emin - EF), abs(Emax - EF))
        preds[i] = log(R / deltas[i]) / log(3)

        @printf("%-3d %-+10.5f %-10.2e %-9.1f %-6d %-5s %-10.2e %-+9.4f %-+9.4f\n",
            i, EF, deltas[i], preds[i], info.nupdates, info.converged,
            info.idem_err, nu, nu_ref_i)
        flush(stdout)
        P = nothing
    end

    nocc_ref = [count(<(EF), evals) for EF in fermis]
    nu_ref = [(1 <= n <= N - 1) ? nu_exact[n] : NaN for n in nocc_ref]

    jldsave(joinpath(outdir, "rscn_vs_energy_mpo_g$g.jld2");
        g=g, maxdim=maxdim, niter=niter, fermis=fermis, deltas=deltas,
        iters=iters, preds=preds, nu_mpo=nu_mpo, idem=idem, occ=occ,
        conv=collect(conv), nu_ref=nu_ref, nocc_ref=nocc_ref)

    ok = .!isnan.(nu_ref)
    println("\nconverged: $(count(conv))/$(length(fermis))  (iters capped at niter=$niter)")
    if any(conv)
        println("iterations over converged points: min=$(minimum(iters[conv])) max=$(maximum(iters[conv]))")
        println("max iters/log3(R/delta) ratio    = $(round(maximum(iters[conv] ./ preds[conv]), digits=3))")
    end
    if any(conv .& ok)
        sel = conv .& ok
        println("max |nu_mpo - nu_exact| (converged) = $(maximum(abs.(nu_mpo[sel] - nu_ref[sel])))")
    end

    # The deliverable: iteration count against the gap straddling E_F, with
    # the log_3(R/delta) expectation overlaid. If the measured points track
    # that line, in-gap modes cost only logarithmically and the g=13 scan is
    # affordable; if they run away from it, it is not.
    p_conv = scatter(deltas, iters;
        xscale=:log10, xlabel="δ (half-gap straddling E_F)", ylabel="McWeeny iterations",
        label="measured", markersize=5, markerstrokewidth=0,
        title="Purification cost vs gap -- g=$g", size=(700, 500),
        left_margin=6Plots.mm, bottom_margin=6Plots.mm)
    plot!(p_conv, deltas, preds; label="log₃(R/δ)", linewidth=2, linestyle=:dash)
    hline!(p_conv, [niter]; label="niter cap", linestyle=:dot, color=:red)
    savefig(p_conv, joinpath(outdir, "mcweeny_convergence_g$g.pdf"))
    println("Saved $(joinpath(outdir, "mcweeny_convergence_g$g.pdf"))")
end

# --------------------------------------------------------
# Plot
# --------------------------------------------------------
theme(:dracula)
p = plot(nu_exact, E_exact;
    label="exact (all fillings)", linewidth=1.2, color=:white,
    xlabel="ν", ylabel="Energy", xlims=(-2.2, 2.2),
    title="Real-space Chern marker vs energy -- g=$g (φ=π/6)",
    size=(600, 1200),
    left_margin=10Plots.mm, bottom_margin=6Plots.mm)
vline!(p, [-1, 0, 1]; linestyle=:dash, color=:grey, label=false)

if do_mpo
    sel = .!isnan.(nu_mpo)
    scatter!(p, nu_mpo[sel .& conv], fermis[sel .& conv];
        label="MPO purification (converged)", markersize=5, color=:cyan, markerstrokewidth=0)
    scatter!(p, nu_mpo[sel .& .!conv], fermis[sel .& .!conv];
        label="MPO purification (NOT converged)", markersize=5, color=:red,
        markershape=:x, markerstrokewidth=2)
end

outfile = joinpath(outdir, "rscn_vs_energy_g$g.pdf")
savefig(p, outfile)
println("\nSaved $outfile")
