using Plots, JLD2, Printf
using FractalMPO

# Replot the block local Chern marker maps of hybrid_local_C_paper.jl from the saved
# blocks_*.jld2 with symmetric colour limits (-clim, clim); values beyond saturate.
# No recomputation. Writes blocks_<tag>_clim<clim>.<fmt> next to each source file
# (env REPLOT_FMT, default png; e.g. pdf).
#
#   julia replot_hybrid_local_C.jl [clim] [Nocc1 Nocc2 ...]   (defaults: 2, all fillings found)
clim = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 2.0
rootdir = get(ENV, "HLC_ROOT", resultsdir("hybrid_local_C_paper"))
fills = length(ARGS) >= 2 ? ["Nocc$n" for n in ARGS[2:end]] : sort(filter(d -> startswith(d, "Nocc"), readdir(rootdir)))
climtag = isinteger(clim) ? string(Int(clim)) : string(clim)
fmt = get(ENV, "REPLOT_FMT", "png")

tri_shape(word) = (tri = digits_to_triangle(word; d=3); Shape([p[1] for p in tri], [p[2] for p in tri]))

for fill in fills, scale in 0:9
    dir = joinpath(rootdir, fill, "scale$scale")
    isdir(dir) || continue
    for f in filter(f -> startswith(f, "blocks_") && endswith(f, ".jld2"), readdir(dir))
        d = JLD2.load(joinpath(dir, f))
        blocks, chern, prefixes = d["blocks"], d["chern"], d["prefixes"]
        g, Nocc, Λ = d["g"], d["Nocc"], d["Λ"]
        p = plot(tri_shape.(blocks);
            fill_z=permutedims(chern), color=:balance, clims=(-clim, clim),
            linewidth=scale <= 1 ? 0 : 0.3, linecolor=:black,
            aspect_ratio=:equal, axis=false, grid=false,
            legend=false, colorbar=true, colorbar_title="block local Chern marker",
            title="g=$g, Nocc=$Nocc, upper triangle, scale=$scale ($(3^scale) sites/block), Λ=$(isinteger(Λ) ? Int(Λ) : Λ), colour capped at ±$climtag",
            titlefontsize=11, size=(1000, 900))
        length(prefixes) <= 27 && plot!(p, tri_shape.(prefixes); fillalpha=0, linewidth=1.5, linecolor=:black, label=false)
        out = joinpath(dir, replace(f, ".jld2" => "_clim$climtag.$fmt"))
        savefig(p, out)
        println(@sprintf("%s scale %d: %.0f%% of blocks saturated  -> %s", fill, scale,
                         100 * count(>(clim) ∘ abs, chern) / length(chern), basename(out))); flush(stdout)
    end
end
