using Plots, Plots.PlotMeasures
using Printf, Statistics
using JLD2

using FractalMPO

# ============================================================
# Region selection for the paper k-space figure (g=10, flux pi/6).
#
#   bulk      : 243-site block (prefix length 5) inside prefix 1, lowest |C| and LDOS at both fillings
#   outer edge: 729-site block on the horizontal bottom edge, prefix in {2,3}^4
#   inner edge: 729-site block on the horizontal top edge of the largest hole, prefix 1·{2,3}^3
#   small hole: block 13321 (243 sites, not on the outer edge)
#
# Data: per-site local-C and LDOS maps (prefix 1 only).
# Prefixes outside 1 are read through their exact C3 image: the digit cycle
# rotates the gasket about its centroid and leaves H (flux pairs (1,2),(2,3),(3,1)) invariant.
#
#   julia scripts/local_kspace/local/paper_kspace_regions_select.jl
# ============================================================

g = 10
fills = [25695, 42870]
W = 0.05
clim_C = 2.0

c3(w) = map(d -> mod1(d + 1, 3), w)  # 1→2→3→1
to_prefix1(w) = (u = w; while u[1] != 1; u = c3(u); end; u)
tri_shape(word) = (tri = digits_to_triangle(word; d=3); Shape([p[1] for p in tri], [p[2] for p in tri]))

# per-site maps on prefix 1 (index order; site C = D / A_site as in hybrid_local_C_paper.jl)
function load_sites(fill)
    C = jldopen(f -> real.(f["Dup"]), joinpath(resultsdir("hybrid_local_C_paper"), "Nocc$fill",
                                              "D_g10_Nocc$(fill)_Lambda5.jld2")) ./ (sqrt(3) / 4 / 3^g)
    ρ = jldopen(f -> f["ρ"], joinpath(resultsdir("ldos_blocks_paper"), "Nocc$fill",
                                     "ldos_sites_g10_Nocc$(fill)_W$(W).jld2"))
    return C, ρ
end
sitedata = Dict(f => load_sites(f) for f in fills)

# site statistics of block w, via its C3 image in prefix 1. Block means are uninformative
# here (block-mean LDOS equals the global mean at scale 5), so use rms C and the 90% quantile of ρ.
function block_stats(f, w)
    u = to_prefix1(w)
    i0 = digits_to_index(vcat(u, ones(Int, g - length(u))); d=3)
    r = i0:i0+3^(g-length(u))-1
    C, ρ = sitedata[f]
    return (mean(C[r]), sqrt(mean(abs2, C[r])), quantile(ρ[r], 0.9))
end

# ------------------------------------------
#   bulk candidates
# ------------------------------------------
two_letter(w) = length(unique(w)) <= 2
touches_outer(w) = two_letter(w)                                  # prefix-1 words on the outer left/right side
touches_big_hole(w) = all(in((2, 3)), w[2:end])                   # bottom row of child 1 = top edge of largest hole
cands = [vcat(1, reverse(digits(i; base=3, pad=4)) .+ 1) for i in 0:80]
cands = [w for w in cands if !touches_outer(w) && !touches_big_hole(w) && w != [1, 3, 3, 2, 1]]

rankof(v) = invperm(sortperm(v))
score = zeros(length(cands))
for f in fills
    st = [block_stats(f, w) for w in cands]
    score .+= rankof([x[2] for x in st]) .+ rankof([x[3] for x in st])
end
order = sortperm(score)

hdr = "  ⟨C⟩, rms C, ρ₉₀ for N=$(fills[1])  |  same for N=$(fills[2])"
println("bulk candidates (243 sites), best 8 of $(length(cands)):\n$hdr")
for i in order[1:8]
    w = cands[i]
    @printf("  %-8s %4.0f | %+7.3f %7.3f %7.4f | %+7.3f %7.3f %7.4f\n", join(w), score[i],
            block_stats(fills[1], w)..., block_stats(fills[2], w)...)
end
bulk = cands[order[1]]

# ------------------------------------------
#   edge candidates (729 sites), and 13321
# ------------------------------------------
words23(n) = [reverse(digits(i; base=2, pad=n)) .+ 2 for i in 0:2^n-1]   # all words over {2,3}
outer_c = words23(4)
inner_c = [vcat(1, u) for u in words23(3)]
function table(title, ws)
    println("\n$title\n$hdr")
    for w in ws
        @printf("  %-8s %-6s | %+7.3f %7.3f %7.4f | %+7.3f %7.3f %7.4f\n", join(w), join(to_prefix1(w)),
                block_stats(fills[1], w)..., block_stats(fills[2], w)...)
    end
end
table("outer edge candidates (bottom row, x increasing ↔ left to right):", sort(outer_c; by=w -> gasket_site_position(vcat(w, fill(3, g - 4)))[1]))
table("inner edge candidates (top edge of largest hole):", sort(inner_c; by=w -> gasket_site_position(vcat(w, fill(3, g - 4)))[1]))
table("small-hole block and selected bulk:", [[1, 3, 3, 2, 1], bulk])

regions = [("bulk", bulk, :lime), ("outer edge", [3, 2, 3, 2], :cyan),
           ("inner edge", [1, 3, 2, 3], :magenta), ("small hole", [1, 3, 3, 2, 1], :orange)]
env = get(ENV, "REGIONS", "")
if !isempty(env)   # REGIONS="bulk,outer,inner" prefixes, e.g. "13212,3232,1323"
    ws = [parse.(Int, collect(s)) for s in split(env, ",")]
    for i in eachindex(ws); regions[i] = (regions[i][1], ws[i], regions[i][3]); end
end
println("\nselected regions:")
for (l, w, _) in regions; @printf("  %-11s %s (%d sites)\n", l, join(w), 3^(g - length(w))); end

# ------------------------------------------
#   overlay figure: full gasket via C3
# ------------------------------------------
outdir = joinpath(resultsdir("local_kspace"), "paper_g10")
mkpath(outdir)
panels = []
ws1 = [index_to_digits(i, g; d=3) for i in 1:3^(g-1)]   # per-site, prefix 1, index order
for f in fills
    C, ρ = sitedata[f]
    full = vcat(ws1, c3.(ws1), c3.(c3.(ws1)))
    xy = permutedims(hcat(gasket_site_position.(full)...))
    vC = repeat(C, 3)
    vL = repeat(log10.(ρ), 3)
    for (v, cm, cl, ttl) in ((vC, :balance, (-clim_C, clim_C), "C(r), N=$f"),
                             (vL, :inferno, extrema(vL), "log₁₀ ρ(E_F), N=$f"))
        # one scatter series: 59049 polygons in GR takes > 30 min
        p = scatter(xy[:, 1], xy[:, 2]; marker_z=v, color=cm, clims=cl, markersize=1.2,
                    markerstrokewidth=0, aspect_ratio=:equal, axis=false, grid=false, legend=false,
                    colorbar=true, title=ttl, titlefontsize=10)
        for (l, w, c) in regions
            plot!(p, tri_shape(w); fillalpha=0, linewidth=2, linecolor=c, label=false)
        end
        push!(panels, p)
    end
end
fig = plot(panels...; layout=(2, 2), size=(1100, 1000), margin=2mm)
out = joinpath(outdir, "regions_overlay_g10.pdf")
savefig(fig, out); savefig(fig, replace(out, ".pdf" => ".png"))
jldsave(joinpath(outdir, "regions_g10.jld2"); labels=first.(regions), prefixes=[r[2] for r in regions])
println("saved $out")
