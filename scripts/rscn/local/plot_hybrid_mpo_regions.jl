# nu(E_F) from rscn_hybrid_window_mpo.jl, one subplot per result file (style of
# rscn_exact_c3.jl).
#   julia plot_hybrid_mpo_regions.jl out_stem <rscn_hybrid_mpo_*.jld2> [more ...]
# Writes out_stem.png and out_stem.pdf.
using JLD2, Printf, Plots

length(ARGS) >= 2 || error("Usage: julia plot_hybrid_mpo_regions.jl out_stem <rscn_hybrid_mpo_*.jld2> ...")
stem, files = ARGS[1], ARGS[2:end]
# Ascending marker-region size (= descending prefix length); stable, so equal sizes keep the given order.
files = files[sortperm([length(JLD2.load(f, "prefix")) for f in files]; rev=true)]

panels = map(enumerate(files)) do (i, f)
    r = JLD2.load(f)
    g, pf, p = r["g"], r["prefix"], r["params"]
    nsites = 3^(g - length(pf))
    pad = 0.02 * (r["Ehi"] - r["Elo"])
    fig = plot(xlims=(-1.5, 1.5), ylims=(r["Elo"] - pad, r["Ehi"] + pad), xlabel="ν", ylabel=i == 1 ? "E_F" : "",
               title=@sprintf("%s (%d sites)", join(pf, ","), nsites), titlefontsize=10, legend=false)
    vline!(fig, [-1, 0, 1]; ls=:dash, lw=0.5, color=:grey)
    scatter!(fig, r["nu"], r["EF"]; ms=1.5, msw=0, color=:black)
    fig
end

fig = plot(panels...; layout=(1, length(panels)), size=(450 * length(panels), 650), left_margin=14Plots.mm,
           bottom_margin=16Plots.mm, top_margin=3Plots.mm)
savefig(fig, stem * ".png"); savefig(fig, stem * ".pdf")
println("saved $(stem).png/.pdf")
