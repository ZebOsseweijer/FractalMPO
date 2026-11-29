using LinearAlgebra, Statistics
using JLD2

using FractalMPO

# ============================================================
# Combine all g=17 typicality batches (up to 100 batches x 20 samples =
# 2000 samples total) for one flux_tag ("flux": phi=pi/6, or "noflux":
# phi=0), from data/Results/<flux_tag>/.
#
#   julia combine_dos_kpm_typicality_g17.jl <flux_tag> [nbatches]
#
# Tolerant by design: batch jobs run unattended over days, some may be
# missing (not yet run) or partially complete (killed by walltime before
# finishing all 20 samples -- see batch_dos_kpm_typicality_g17.jl's
# checkpointing). Missing/partial batches are reported and skipped
# rather than treated as a hard error, so this still produces a (lower
# sample count) result instead of nothing. Check the printed summary for
# how many samples actually went in before trusting the result.
#
# PHS moment symmetrization (see symmetrize_phs_moments in KPM.jl) is
# ONLY applied for flux_tag="flux". It assumes the rescaled spectrum is
# centred at 0 (odd Chebyshev moments vanishing exactly under particle-
# hole symmetry) -- true for the flux model's symmetric hardcoded bounds
# (-2.9, 2.9), but NOT for the no-flux model's asymmetric bounds
# (-2.2, 3.2), whose center is 0.5, not 0. Forcing PHS symmetrization on
# an off-centred spectrum would silently corrupt the no-flux DOS, so
# flux_tag="noflux" skips that step entirely and saves the raw combined
# moments/DOS only.
# ============================================================

length(ARGS) >= 1 || error("Usage: julia combine_dos_kpm_typicality_g17.jl <flux_tag> [nbatches]  (flux_tag: flux|noflux)")
flux_tag = ARGS[1]
@assert flux_tag in ("flux", "noflux") "flux_tag must be \"flux\" or \"noflux\", got \"$flux_tag\""
apply_phs = flux_tag == "flux"

g = 17
phi = flux_tag == "flux" ? pi / 6 : 0.0
Nmom = 1500
nE = 501  # odd: phi=pi/6 has a flat band exactly at E=0 -- kept odd for both tags for a directly comparable grid
nsamples_per_batch = 20
nbatches = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 100

function _kpm_bounds(phi)
    isapprox(phi, 0; atol=1e-8) && return (-2.2, 3.2)
    isapprox(phi, pi / 6; atol=1e-8) && return (-2.9, 2.9)
    error("No hardcoded spectral bounds for phi=$phi (only phi=0 and phi=pi/6 are supported)")
end

Emin_expected, Emax_expected = _kpm_bounds(phi)

outdir = resultsdir(flux_tag)

rows = Vector{Vector{Float64}}()
scale_ref = 0.0
center_ref = 0.0
have_ref = false
single_ref = false
missing_batches = Int[]
partial_batches = Tuple{Int,Int}[]  # (batch_idx, n_completed)

println("Scanning $nbatches batch files under $outdir ($flux_tag)...")
for b in 1:nbatches
    # top-level `for` opens a soft scope: without these, the assignments below
    # would create loop-local copies and the globals would never be updated.
    global scale_ref, center_ref, have_ref, single_ref
    resultfile = joinpath(outdir, "kpm_typicality_g$(g)_Nmom$(Nmom)_batch$(b)_of100.jld2")
    if !isfile(resultfile)
        push!(missing_batches, b)
        continue
    end

    d = JLD2.load(resultfile)
    if d["g"] != g || d["batch_idx"] != b || get(d, "flux_tag", flux_tag) != flux_tag ||
       !isapprox(d["Emin"], Emin_expected; atol=1e-12) || !isapprox(d["Emax"], Emax_expected; atol=1e-12)
        @warn "Batch file $resultfile has mismatched params -- skipping" d["g"] d["batch_idx"] d["Emin"] d["Emax"]
        push!(missing_batches, b)
        continue
    end

    # single_rescale marks moments computed after the double-rescale fix in
    # dos_kpm_mps_typical; legacy and fixed moments live on different axes
    # and must never be averaged together.
    if !have_ref
        scale_ref, center_ref = d["scale"], d["center"]
        single_ref = get(d, "single_rescale", false)
        have_ref = true
    elseif get(d, "single_rescale", false) != single_ref
        @warn "Batch file $resultfile mixes legacy/fixed rescaling with the reference -- skipping" single_ref
        push!(missing_batches, b)
        continue
    elseif !isapprox(d["scale"], scale_ref; atol=1e-12) || !isapprox(d["center"], center_ref; atol=1e-12)
        @warn "Batch file $resultfile has scale/center disagreeing with the reference -- skipping" d["scale"] d["center"] scale_ref center_ref
        push!(missing_batches, b)
        continue
    end

    n_completed = d["n_completed"]
    n_completed < nsamples_per_batch && push!(partial_batches, (b, n_completed))
    n_completed == 0 && continue

    for r in 1:n_completed
        push!(rows, d["mu_samples"][r, :])
    end
end

have_ref || error("No usable batch files found under $outdir -- has any batch job run yet?")

scale, center = scale_ref, center_ref
# Legacy (double-rescaled) moments need the effective parameters to land on
# the physical energy axis; see double_rescale_params in KPM.jl.
a_eff, b_eff = single_ref ? (real(scale), real(center)) : double_rescale_params(scale, center)
println("rescaling: $(single_ref ? "single (fixed)" : "LEGACY double -- using effective scale=$a_eff, center=$b_eff")")
nsamples_total = length(rows)
n_full_batches = nbatches - length(missing_batches) - length(partial_batches)

println("\n==================== Summary ($flux_tag) ====================")
println("batches with data:    $(nbatches - length(missing_batches))/$nbatches")
println("  fully complete:     $n_full_batches (20/20 samples)")
println("  partial:            $(length(partial_batches))  $(partial_batches)")
println("  missing/unusable:   $(length(missing_batches))  $(missing_batches)")
println("total samples used:   $nsamples_total (of a planned $(nbatches*nsamples_per_batch))")
println("PHS symmetrization:   $(apply_phs ? "applied (flux, center=$center expected ~0)" : "SKIPPED (noflux, center=$center -- spectrum not centred, PHS assumption invalid)")")
println("===================================================\n")

all_samples = reduce(vcat, (permutedims(r) for r in rows))
mu_combined = vec(mean(all_samples; dims=1))

mu_final = apply_phs ? symmetrize_phs_moments(mu_combined; check=true) : copy(mu_combined)

Egrid = range(Emin_expected, Emax_expected, length=nE)
dos_raw = reconstruct_dos(mu_combined, Egrid, a_eff, b_eff; T=Float64)
dos_final = reconstruct_dos(mu_final, Egrid, a_eff, b_eff; T=Float64)

diff = dos_final .- dos_raw
println("max|dos_final - dos_raw| = $(maximum(abs.(diff)))")
println("rms(dos_final - dos_raw) = $(sqrt(sum(diff.^2)/length(diff)))")

suffix = apply_phs ? "PHS" : "raw"
resultfile = joinpath(outdir, "kpm_typicality_g$(g)_Nmom$(Nmom)_combined$(nsamples_total)_$(suffix).jld2")
JLD2.jldsave(resultfile; g=g, phi=phi, flux_tag=flux_tag, Nmom=Nmom, nbatches=nbatches, nsamples_total=nsamples_total,
             missing_batches=missing_batches, partial_batches=partial_batches, phs_applied=apply_phs,
             Emin=Emin_expected, Emax=Emax_expected, scale=scale, center=center, single_rescale=single_ref,
             mu_combined=mu_combined, mu_final=mu_final, Egrid=collect(Egrid),
             dos_raw=dos_raw, dos_final=dos_final)
println("Saved $resultfile")

# Plotting lives in plot_DOS.jl -- run it locally on the downloaded .jld2:
#   julia plot_DOS.jl <resultfile.jld2>
