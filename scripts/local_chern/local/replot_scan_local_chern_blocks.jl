using LinearAlgebra, ITensors, ITensorMPS
using Plots
using CUDA
using Adapt
using JLD2

using FractalMPO

# ============================================================
# Re-plot the whole-gasket block marker map at several scales from the
# diagonal MPS D saved by scan_local_chern_blocks.jl -- no new C_op needed.
# For each scale, prefixes of length g - 3 - scale are scanned (27 blocks
# each) and stitched into one figure, colours clipped at ±clim so scales can
# be compared on one colour axis.
#
#   julia replot_scan_local_chern_blocks.jl <scan.jld2> <outdir> [scales] [clim]
#   e.g. ... data/Results/scan_..._s1_Lambda5.jld2 data/Results/scan_g6_Nocc318_Lambda5 0,1,2,3 3
# ============================================================

length(ARGS) >= 2 || error("Usage: julia replot_scan_local_chern_blocks.jl <scan.jld2> <outdir> [scales] [clim]")
infile, outdir = ARGS[1], ARGS[2]
d = load(infile)
D, g, Nocc, Λ = d["D"], d["g"], d["Nocc"], d["Λ"]
scales = length(ARGS) >= 3 ? parse.(Int, split(ARGS[3], ",")) : collect(0:g-3)
clim = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 3.0
Λtag = isinteger(Λ) ? string(Int(Λ)) : string(Λ)

sites = siteinds(D)
N = 3^g
A_site = sqrt(3) / 4 / N
nfree = 3
mkpath(outdir)

tri_shape(word) = (tri = digits_to_triangle(word; d=3); Shape([p[1] for p in tri], [p[2] for p in tri]))

for scale in scales
    m = g - nfree - scale
    m >= 0 || error("scale=$scale too large for g=$g")
    prefixes = m == 0 ? [Int[]] : [index_to_digits(k, m; d=3) for k in 1:3^m]

    blocks = Vector{Vector{Int}}()
    chern = Float64[]
    for prefix in prefixes
        vals, words = block_chern_marker(sites, D, prefix, scale)
        append!(blocks, [vcat(prefix, w) for w in words])
        append!(chern, real.(vals) ./ A_site)
    end

    nclip = count(abs.(chern) .> clim)
    println("scale=$scale: $(length(chern)) blocks, mean=$(round(sum(chern)/length(chern), sigdigits=3)), " *
            "min=$(round(minimum(chern), digits=2)), max=$(round(maximum(chern), digits=2)), clipped=$nclip")

    p = plot(tri_shape.(blocks);
        fill_z=permutedims(clamp.(chern, -clim, clim)), color=:balance, clims=(-clim, clim),
        linewidth=scale == 0 ? 0.15 : 0.3, linecolor=:black,
        aspect_ratio=:equal, axis=false, grid=false,
        legend=false, colorbar=true, colorbar_title="block local Chern marker (clipped at ±$(clim))",
        title="g=$g, Nocc=$Nocc, scale=$scale ($(3^scale) sites/block), Λ=$Λtag  " *
              "[range $(round(minimum(chern), digits=2)) … $(round(maximum(chern), digits=2))]",
        titlefontsize=11, size=(1000, 900))
    if m > 0
        plot!(p, tri_shape.(prefixes); fillalpha=0, linewidth=1.2, linecolor=:black, label=false)
    end

    tag = "g$(g)_Nocc$(Nocc)_s$(scale)_Lambda$(Λtag)"
    jldsave(joinpath(outdir, "blocks_$tag.jld2"); blocks=blocks, chern=chern, scale=scale, g=g, Nocc=Nocc, Λ=Λ)
    savefig(p, joinpath(outdir, "blocks_$tag.png"))
end
println("Saved to $outdir")
