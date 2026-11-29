# =============================================================================
#  Replot A(k,ω) figures from cached data — no KPM recursion, no MPO work.
#
#  kspace_spectral.jl writes two JLD2 caches per (model, generation) to
#  data/Results/MomentumResolved/:
#    Akw_cache_<tag>_g<G>.jld2    — path + DOS + validation data (Figs 1, 3)
#    AkBZ_cache_<tag>_g<G>.jld2   — 2D BZ-map data (Fig 2)
#
#  Edit the STYLE block below (marker size, color map, clip percentile, ...)
#  and rerun this script to regenerate the PDFs in seconds.
# =============================================================================

using JLD2, Plots, Plots.PlotMeasures, Statistics, LinearAlgebra, Printf
using FractalMPO: resultsdir

const TAG = "flux"   # matches kspace_spectral.jl's TAG: "gasket" or "flux"
const G   = 5

const OUTDIR = resultsdir("MomentumResolved")

# -----------------------------------------------------------------
#   STYLE — the knobs you actually came here to change
# -----------------------------------------------------------------
const BZ_MARKERSIZE   = 1.8     # was 3.4 in kspace_spectral.jl — too big for a
                                 # 9600-point hexagon scatter, points overlapped
const BZ_MARKERALPHA  = 1.0
const PATH_CLIP_PCTL  = 0.995   # heatmap color clip percentile (Fig 1)
const COLORMAP         = :plasma

gr()

# =============================================================================
#  Fig 1 + Fig 3: path / DOS / validation
# =============================================================================
akw_file = joinpath(OUTDIR, "Akw_cache_$(TAG)_g$(G).jld2")
if isfile(akw_file)
    d = load(akw_file)
    spath, energies, A, dos = d["spath"], d["energies"], d["A"], d["dos"]
    ticks, klabels = d["ticks"], d["klabels"]
    kpts, A_ex = d["kpts"], d["A_ex"]
    MLABEL = d["MLABEL"]

    cmax = quantile(vec(A), PATH_CLIP_PCTL)
    p1 = heatmap(spath, energies, A';
                 color=COLORMAP, xticks=(ticks, klabels), ylabel="E", clims=(0, cmax),
                 colorbar_title="A(k,E)  (clipped at $(round(Int, 100*PATH_CLIP_PCTL))%)",
                 background_color=:black, xlabel="", title="A(k,E) — $MLABEL, g=$G")
    for tk in ticks[2:end-1]
        vline!(p1, [tk]; color=:white, alpha=0.35, lw=0.8, label="")
    end
    p2 = plot(dos, energies; legend=false, xlabel="DOS", ylabel="",
              yticks=false, color=:white, background_color=:black, lw=1.2)
    fig1 = plot(p1, p2; layout=grid(1, 2, widths=[0.82, 0.18]), size=(1200, 700),
                margin=5Plots.mm)
    savefig(fig1, joinpath(OUTDIR, "Akw_path_$(TAG)_g$(G).pdf"))
    println("wrote ", joinpath(OUTDIR, "Akw_path_$(TAG)_g$(G).pdf"))

    vsel = [argmin(abs.(spath .- t)) for t in ticks[1:3]]
    vpanels = map(enumerate(vsel)) do (i, ik)
        k = kpts[ik]
        pl = plot(energies, A[ik, :]; lw=2.0, color=:deepskyblue, label="TN KPM",
                  xlabel="E", ylabel=i == 1 ? "A(k,E)" : "",
                  title=@sprintf("%s   k = (%.1f, %.1f)", klabels[i], k[1], k[2]))
        plot!(pl, energies, A_ex[ik, :]; lw=1.4, ls=:dash, color=:orange,
              label="exact diag. (same kernel)")
        pl
    end
    fig3 = plot(vpanels...; layout=(1, 3), size=(1700, 500),
                left_margin=10Plots.mm, bottom_margin=6Plots.mm)
    savefig(fig3, joinpath(OUTDIR, "Akw_validation_$(TAG)_g$(G).pdf"))
    println("wrote ", joinpath(OUTDIR, "Akw_validation_$(TAG)_g$(G).pdf"))
else
    println("no cache at ", akw_file, " — skipping Figs 1/3 (run kspace_spectral.jl first)")
end

# =============================================================================
#  Fig 2: 2D BZ maps
# =============================================================================
bz_file = joinpath(OUTDIR, "AkBZ_cache_$(TAG)_g$(G).jld2")
if isfile(bz_file)
    d2 = load(bz_file)
    kx, ky, Ag, Etargets, hexc = d2["kx"], d2["ky"], d2["Ag"], d2["Etargets"], d2["hexc"]

    panels = map(enumerate(Etargets)) do (i, E0)
        pl = scatter(kx, ky; marker_z=Ag[:, i], markersize=BZ_MARKERSIZE,
                     markeralpha=BZ_MARKERALPHA, markerstrokewidth=0,
                     color=COLORMAP, aspect_ratio=:equal, legend=false, colorbar=true,
                     background_color=:black, grid=false,
                     title=@sprintf("A(k, E = %.2f)", E0),
                     xlabel="kₓ", ylabel=i == 1 ? "k_y" : "")
        plot!(pl, [c[1] for c in hexc], [c[2] for c in hexc];
              color=:white, alpha=0.5, lw=1.0, label="")
        pl
    end
    fig2 = plot(panels...; layout=(1, 3), size=(1700, 560),
                left_margin=10Plots.mm, bottom_margin=5Plots.mm, top_margin=5Plots.mm)
    savefig(fig2, joinpath(OUTDIR, "Ak_BZ_$(TAG)_g$(G).pdf"))
    println("wrote ", joinpath(OUTDIR, "Ak_BZ_$(TAG)_g$(G).pdf"))
else
    println("no cache at ", bz_file, " — skipping Fig 2 (run kspace_spectral.jl first)")
end
