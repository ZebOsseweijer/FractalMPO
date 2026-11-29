# Real-space density of the exact window eigenstates from exact_c3_window_eigvecs.jl,
# one figure per degenerate block, labelled by the exact marker nu of the gaps
# that bound it.
#   julia plot_window_eigvecs.jl <eigvecs_*.jld2> [Elo Ehi]
# [Elo, Ehi] restricts which blocks are drawn (default: the whole file).
#
# Style follows Section 19 of entanglement_spectrum_marker.jl
# (data/Results/CornerStateMarkersV2_smoketest/degenerate_band_localization): the
# density summed over a degenerate block is the basis-independent quantity (a
# single member's density is not -- the C3-sector solve fixes an arbitrary
# basis inside the block), marker size scales with sqrt(density) so tails stay
# visible, and sites are drawn in ascending density so the peak is on top. The
# marker region (the file's prefix) is outlined in grey underneath.
#
# nu labels. A block of states m1..m2 sits between the gaps Nocc=m1-1 and
# Nocc=m2. nu_lo/nu_hi from the eigvecs file are the nearest TABULATED fillings
# below/above; the title marks them "~" when those are not exactly m1-1 and m2,
# i.e. when the label is borrowed from a gap further away.
using LinearAlgebra, JLD2, Printf, Plots
using FractalMPO

length(ARGS) in (1, 3) || error("Usage: julia plot_window_eigvecs.jl <eigvecs_*.jld2> [Elo Ehi]")
d = JLD2.load(ARGS[1])
g, prefix = d["g"], d["prefix"]
E, m, Psi = d["E"], d["state_index"], d["Psi"]
nu_lo, nu_hi, Nocc_lo, Nocc_hi = d["nu_lo"], d["nu_hi"], d["Nocc_lo"], d["Nocc_hi"]
Elo, Ehi = length(ARGS) == 3 ? parse.(Float64, ARGS[2:3]) : (-Inf, Inf)
tol_deg = 1e-6      # same degeneracy tolerance as rscn_exact_c3.jl

pos, words = positions(g, 3)
in_region = [w[1:length(prefix)] == prefix for w in words]

# Degenerate blocks: consecutive states closer than tol_deg.
breaks = [0; findall(diff(E) .>= tol_deg); length(E)]
blocks = [(breaks[i]+1):breaks[i+1] for i in 1:length(breaks)-1]
filter!(b -> Elo <= E[first(b)] <= Ehi, blocks)

outdir = joinpath(dirname(ARGS[1]), replace(basename(ARGS[1]), ".jld2" => ""))
mkpath(outdir)
println("$(length(blocks)) blocks to plot -> $outdir")

function amplitude_markersize(density; ms_min=0.3, ms_max=3.0)
    amp = sqrt.(density)
    amp_max = maximum(amp)
    return amp_max > 0 ? ms_min .+ (ms_max - ms_min) .* (amp ./ amp_max) : fill(ms_min, length(density))
end

nulabel(nu, exact) = isnan(nu) ? "?" : @sprintf("%s%+.3f", exact ? "" : "~", nu)

for b in blocks
    i1, i2 = first(b), last(b)
    m1, m2 = m[i1], m[i2]
    density = vec(sum(abs2, view(Psi, :, b); dims=2))
    wreg = sum(density[in_region]) / length(b)     # mean weight per state inside the marker region
    ms = amplitude_markersize(density)
    order = sortperm(density)

    p = scatter(pos[in_region, 1], pos[in_region, 2];
                markersize=1.2, markerstrokewidth=0, color=:grey35,
                background_color=:black, aspect_ratio=:equal, axis=false, legend=false,
                size=(900, 800), titlefontsize=10)
    scatter!(p, pos[order, 1], pos[order, 2];
             marker_z=density[order], markersize=ms[order], markerstrokewidth=0,
             color=:plasma, colorbar=true, colorbar_title="density")
    title!(p, @sprintf("states %d-%d (n=%d), E=%.6f, C3 k=%s\nν(Nocc=%d)=%s → ν(Nocc=%d)=%s,  region weight/state %.3f",
                       m1, m2, length(b), E[i1], join(unique(d["c3_sector"][b]), ","),
                       m1 - 1, nulabel(nu_lo[i1], Nocc_lo[i1] == m1 - 1),
                       m2, nulabel(nu_hi[i2], Nocc_hi[i2] == m2), wreg))
    f = joinpath(outdir, @sprintf("states=%05d-%05d_E=%.5f.png", m1, m2, E[i1]))
    savefig(p, f)
    println("  ", basename(f))
end
