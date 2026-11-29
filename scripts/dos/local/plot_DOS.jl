using JLD2
using Plots

using FractalMPO

# ============================================================
# Plot a combined typicality-KPM DOS from a file written by
# combine_dos_kpm_typicality_g17.jl.
#
#   julia plot_DOS.jl <resultfile.jld2> [outfile.pdf]
#
# Split out of the combine script so the combine job (run on the
# cluster) needs no plotting stack, and the figure is produced locally
# after downloading the .jld2. Everything the plot needs is stored in
# the file itself -- no Hamiltonian or GPU needed here.
#
# The DOS is reconstructed from the stored moments rather than read from
# dos_raw/dos_final: files without single_rescale=true hold legacy moments
# from before the double-rescale fix in dos_kpm_mps_typical, whose stored
# curves sit on a squeezed energy axis. double_rescale_params maps those
# back onto the physical energies of H.
# ============================================================

length(ARGS) >= 1 || error("Usage: julia plot_DOS.jl <resultfile.jld2> [outfile.pdf]")
resultfile = ARGS[1]
isfile(resultfile) || error("No such file: $resultfile")

d = JLD2.load(resultfile)

g              = d["g"]
Nmom           = d["Nmom"]
flux_tag       = d["flux_tag"]
nsamples_total = d["nsamples_total"]
apply_phs      = d["phs_applied"]
# The DOS is evaluated pointwise from the moments, so the stored Egrid is
# not needed and any grid can be used. A symmetric window with odd nE keeps
# E=0 on the grid (flat band at E=0 for flux runs). Energies outside the
# KPM bounds [center-scale, center+scale] come out as zero.
Ebound         = 3.2
nE             = 5001
Egrid          = range(-Ebound, Ebound, length=nE)
single        = get(d, "single_rescale", false)
# Spectral window the moments were rescaled with -- the RSCN grid is built
# on it (below), NOT on the plotting window Ebound.
Elo_file, Ehi_file = d["Emin"], d["Emax"]

a_eff, b_eff = single ? (real(d["scale"]), real(d["center"])) : double_rescale_params(d["scale"], d["center"])
println("rescaling: $(single ? "single (fixed)" : "LEGACY double -- effective scale=$a_eff, center=$b_eff")")
dos_final = reconstruct_dos(d["mu_final"],    Egrid, a_eff, b_eff; T=Float64)

suffix = apply_phs ? "PHS" : "raw"
plotfile = length(ARGS) >= 2 ? ARGS[2] :
    joinpath(dirname(resultfile),
             "dos_typicality_g$(g)_Nmom$(Nmom)_combined$(nsamples_total)_$(suffix).pdf")

# Narrow, tall panel matching the RSCN panel in rscn_scan.jl: 2/7 of a
# REVTeX (PRB) column wide, drawn at final physical size (GR `size` maps
# 1:1 to PDF points) so the font sizes are the ones in the manuscript. Only
# the final curve (mu_final: PHS-symmetrized if phs_applied) is drawn.
# The flat-band peaks (flux: E=0; noflux: E=-2, 0) are much taller than
# anything else and would squash the rest of the spectrum, so the DOS axis
# is capped at DOS_CAP_FRAC of the maximum and those peaks run off the
# frame. The cap is set per model to clear the next-highest peak: flux
# 1/3 (0.86 vs 0.81, from the 2026-09-21 file); noflux 0.2, next-highest
# peak 0.173 of max at E=-1.30 (E=0 flat band is 0.39) -- recheck for
# new data.
# Tick mark length, in points. Plots exposes no attribute for it: the GR
# backend reads this global (default 1.2) in axes.jl, so shortening the ticks
# means setting it. INTERNAL -- may move or vanish on a Plots upgrade, in
# which case the ticks revert to default length and nothing else breaks.
Plots.grid_factor_2d[] = 0.5

DOS_CAP_FRAC = flux_tag == "noflux" ? 0.2 : 1 / 3
COLUMN_PT = 246.0
fig_w = 2 * COLUMN_PT / 7
fig_h = 2 * fig_w

p = plot(dos_final, Egrid;
         label=false,
         xlabel="DOS",
         ylims=(-2.9, 3.2), size=(fig_w, fig_h),
         # DOS tick labels run together at this width; the normalization
         # is arbitrary anyway, so the axis is left unlabelled
         xlims=(-0.2, DOS_CAP_FRAC * maximum(dos_final)), 
         # integer energy ticks, drawn but left unlabelled: the RSCN panel
         # beside this one carries the labelled energy axis, so repeating
         # the numbers here only costs width
         xticks=false, yticks=(-2:3, fill("", length(-2:3))), tick_direction=:out,
         guidefontsize=6,
         grid=false,
         left_margin=1Plots.mm, bottom_margin=1Plots.mm,
         top_margin=1Plots.mm, right_margin=1Plots.mm,
         linewidth=0.4)

# Energies at which rscn_scan.jl evaluates the marker: it rebuilds
# range(Emin, Emax, length=nE) from this same file's spectral window, so
# the grid is reproduced here rather than read from the RSCN output.
# Marked on the DOS so the sampling of the companion nu panel is visible
# against the spectrum. PHS folds Nocc <-> N-Nocc, so these RSCN_NE points
# cost only ceil(RSCN_NE/2) distinct fillings, and the two window edges are
# the trivial Nocc=0/N (nu=0, no projector solved).
# RSCN_NE = 20
# E_rscn = range(Elo_file+0.1, Ehi_file-0.1, length=RSCN_NE)
# hline!(p, collect(E_rscn); linestyle=:dash, linewidth=0.4,
#        color=:red, linealpha=0.6, label=false)

savefig(p, plotfile)
println("Saved $plotfile")
