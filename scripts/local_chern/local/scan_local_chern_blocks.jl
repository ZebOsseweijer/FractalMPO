using LinearAlgebra, ITensors, ITensorMPS
using Plots
using CUDA
using Adapt
using JLD2

using FractalMPO

# ============================================================
# Block local Chern marker for EVERY prefix at fixed scale, stitched into one
# picture of the whole gasket (CPU, small g). Each prefix of length
# m = g - 3 - scale gives 27 blocks via block_chern_marker; all 3^m prefixes
# together tile the gasket with 3^(m+3) blocks of 3^scale sites each.
#
#   julia scan_local_chern_blocks.jl <Nocc> [scale] [Λ]    (defaults scale=1, Λ=5)
# ============================================================

length(ARGS) >= 1 || error("Usage: julia scan_local_chern_blocks.jl <Nocc> [scale] [Λ]")
Nocc = parse(Int, ARGS[1])
scale = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1
Λ = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 5.0
Λtag = isinteger(Λ) ? string(Int(Λ)) : string(Λ)

g = 6
T, c = Float64, 1e-12
maxdim = 2000
nfree = 3
m = g - nfree - scale
m >= 0 || error("scale=$scale too large for g=$g with $nfree free digits")

sites = siteinds("Qudit", g; dim=3)
N = 3^g
0 < Nocc < N || error("Nocc=$Nocc must be in 1:$(N-1)")

println("Building H, P, C_op at g=$g (N=$N), Nocc=$Nocc, Λ=$Λ...")
H_mpo = sierpinski_gasket_flux_mpo(sites, pi / 6)
@time "SP2 projector" P = fermi_projector_sp2(sites, H_mpo; Nocc=Nocc, Emin=-4.0, Emax=4.0,
                                               niter=300, maxdim=maxdim, cutoff=c)
X_mpo = position_mpo(sites, :x; T=T)
Y_mpo = position_mpo(sites, :y; T=T)
@time "chern_marker_operator" C_op = chern_marker_operator(sites, P, X_mpo, Y_mpo; maxdim=maxdim, cutoff=c, Λ=Λ, T=T)
D = mpo_diagonal_mps(sites, C_op)

A_site = sqrt(3) / 4 / N
prefixes = [index_to_digits(k, m; d=3) for k in 1:3^m]
if m == 0
    prefixes = [Int[]]
end

blocks = Vector{Vector{Int}}()   # full word prefix ∘ w of each block
chern = Float64[]
for prefix in prefixes
    vals, words = block_chern_marker(sites, D, prefix, scale)
    append!(blocks, [vcat(prefix, w) for w in words])
    append!(chern, real.(vals) ./ A_site)
end

# Cross-check: the stitched prefixes must equal one call with an empty prefix
# and m + 3 free digits (same blocks, index_to_digits order on both sides).
vals_all, words_all = block_chern_marker(sites, D, Int[], scale)
@assert words_all == blocks
println("stitched vs single call: max|Δ| = ", maximum(abs.(chern .- real.(vals_all) ./ A_site)))
println("mean block marker (OBC, should be ~0): ", sum(chern) / length(chern))
println("max|block marker| = ", maximum(abs.(chern)))

# ------------------------------------------
#    plot: all blocks, prefix triangles outlined
# ------------------------------------------
tri_shape(word) = (tri = digits_to_triangle(word; d=3); Shape([p[1] for p in tri], [p[2] for p in tri]))

cmax = maximum(abs.(chern))
p = plot(tri_shape.(blocks);
    fill_z=permutedims(chern), color=:balance, clims=(-cmax, cmax),
    linewidth=0.3, linecolor=:black,
    aspect_ratio=:equal, axis=false, grid=false,
    legend=false, colorbar=true, colorbar_title="block local Chern marker",
    title="g=$g, Nocc=$Nocc, scale=$scale ($(3^scale) sites/block), Λ=$Λtag",
    size=(1000, 900))
if m > 0
    plot!(p, tri_shape.(prefixes); fillalpha=0, linewidth=1.5, linecolor=:black, label=false)
end

outdir = resultsdir()
mkpath(outdir)
tag = "g$(g)_Nocc$(Nocc)_s$(scale)_Lambda$(Λtag)"
jldsave(joinpath(outdir, "scan_local_chern_blocks_$tag.jld2");
        D=adapt(Array, D), blocks=blocks, chern=chern, Λ=Λ, g=g, Nocc=Nocc, scale=scale)
outfile = joinpath(outdir, "scan_local_chern_blocks_$tag.png")
savefig(p, outfile)
println("Saved $outfile")
