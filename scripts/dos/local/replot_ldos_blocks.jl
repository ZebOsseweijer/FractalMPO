using Plots, JLD2, Printf
using FractalMPO

# Replot the block LDOS maps of ldos_blocks_paper.jl from the saved ldos_*.jld2 with ONE log10
# colour range for all of them: (lowest, highest) block LDOS over every filling, width and scale
# found. No recomputation. Overwrites ldos_<tag>_log.pdf next to each source file.
#
#   julia replot_ldos_blocks.jl [Nocc1 Nocc2 ...]   (default: all fillings found)
# env: LDOS_ROOT (default resultsdir("ldos_blocks_paper")),
#      LDOS_SCALE = log (default, -> _log.pdf) | lin (linear colour, same (lo, hi), -> _lin.pdf)
rootdir = get(ENV, "LDOS_ROOT", resultsdir("ldos_blocks_paper"))
mode = get(ENV, "LDOS_SCALE", "log")
mode in ("log", "lin") || error("LDOS_SCALE must be log or lin, got $mode")
cmap = mode == "log" ? log10 : identity
fills = isempty(ARGS) ? sort(filter(d -> startswith(d, "Nocc"), readdir(rootdir))) : ["Nocc$n" for n in ARGS]

tri_shape(word) = (tri = digits_to_triangle(word; d=3); Shape([p[1] for p in tri], [p[2] for p in tri]))

files = String[]
for fill in fills, s in 0:9
    dir = joinpath(rootdir, fill, "scale$s")
    isdir(dir) || continue
    append!(files, joinpath.(dir, filter(f -> startswith(f, "ldos_g") && endswith(f, ".jld2"), readdir(dir))))
end
lo, hi = Inf, -Inf
for f in files
    l = JLD2.load(f, "ldos")
    global lo = min(lo, minimum(l)); global hi = max(hi, maximum(l))
end
lo > 0 || error("non-positive block LDOS $lo: log scale undefined")
clims = cmap.((lo, hi))
println(@sprintf("%d maps (%s), common range [%.3e, %.3e] (clims [%.3e, %.3e])", length(files), mode, lo, hi, clims...)); flush(stdout)

for f in files
    d = JLD2.load(f)
    blocks, ldos, prefixes = d["blocks"], d["ldos"], d["prefixes"]
    g, Nocc, E0, W, Nmom, s = d["g"], d["Nocc"], d["E0"], d["W"], d["Nmom"], d["scale"]
    p = plot(tri_shape.(blocks);
        fill_z=permutedims(cmap.(ldos)), color=:inferno, clims=clims,
        linewidth=s <= 1 ? 0 : 0.3, linecolor=:black,
        aspect_ratio=:equal, axis=false, grid=false,
        legend=false, colorbar=true,
        colorbar_title=(mode == "log" ? "log10 " : "") * "block LDOS (1/energy per site)",
        title=@sprintf("g=%d, Nocc=%d, E0=%.4f, W=%g (65%%, Nmom=%d), upper triangle, scale=%d (%d sites/block)",
                       g, Nocc, E0, W, Nmom, s, 3^s),
        titlefontsize=10, size=(1000, 900))
    length(prefixes) <= 27 && plot!(p, tri_shape.(prefixes); fillalpha=0, linewidth=1.5, linecolor=:white, label=false)
    out = replace(f, ".jld2" => "_$mode.pdf")
    savefig(p, out)
    println(@sprintf("Nocc %d W %g scale %d: range [%.3e, %.3e] -> %s", Nocc, W, s, extrema(ldos)..., basename(out))); flush(stdout)
end
