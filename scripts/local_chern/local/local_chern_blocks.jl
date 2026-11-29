using LinearAlgebra, ITensors, ITensorMPS
using Plots
using CUDA
using Adapt
using JLD2

using FractalMPO

# ============================================================
# Scale- and position-resolved local Chern marker, Sierpinski-kagome FLUX
# model. Same C_op as local_chern.jl, but instead of 3^g per-site inner
# products the diagonal of C_op is taken once as an MPS and contracted down
# to 27 block values (block_chern_marker in TopoInv.jl):
#
#   prefix  (length m) -- fixed leading digits: which sub-triangle we zoom into
#   3 free digits      -- the 27 plotted blocks
#   scale   (s)        -- finest cores averaged out: each block = mean over 3^s sites
#
# with m + 3 + s == g. Normalised by A_site as in local_chern.jl, so each
# value is the mean marker density of its sub-triangle.
#
#   julia local_chern_blocks.jl <Nocc> <prefix> <scale>
#   julia local_chern_blocks.jl 265 3,3,1,1 6      (g=13)
#   julia local_chern_blocks.jl 265 - 10           (empty prefix, g=13)
#
# The diagonal MPS D is saved, so other (prefix, scale) choices at the same
# Nocc only need block_chern_marker on the saved D, not a new C_op.
# ============================================================

length(ARGS) >= 3 || error("Usage: julia local_chern_blocks.jl <Nocc> <prefix|-> <scale>")
Nocc = parse(Int, ARGS[1])
prefix = ARGS[2] == "-" ? Int[] : parse.(Int, split(ARGS[2], ","))
scale = parse(Int, ARGS[3])

g = 13
phi = pi / 6
T, c = Float32, 1e-11
# Exact MPO bond dimension is bounded by d^(2*(L÷2)); see local_chern.jl.
maxdim = min(3^(2 * (g ÷ 2)), 2000)
Emin, Emax = -4.0, 4.0

nfree = 3
length(prefix) + nfree + scale == g ||
    error("length(prefix) + $nfree + scale must equal g=$g; got $(length(prefix)) + $nfree + $scale")
all(x -> x in 1:3, prefix) || error("prefix digits must be in 1:3, got $prefix")

sites = siteinds("Qudit", g; dim=3)
N = 3^g
0 < Nocc < N || error("Nocc=$Nocc must be in 1:$(N-1)")

println("Building flux Hamiltonian, g=$g (N=$N), Nocc=$Nocc...")
H_mpo = sierpinski_gasket_flux_mpo(sites, phi)
H_mpo = adapt(CuArray, H_mpo)

X_mpo = position_mpo(sites, :x; T=T)
Y_mpo = position_mpo(sites, :y; T=T)

println("Building SP2 projector...")
P = fermi_projector_sp2(
    sites, H_mpo;
    Nocc=Nocc, Emin=Emin, Emax=Emax,
    niter=300, maxdim=maxdim, cutoff=c, verbose=true,
)

println("Building Chern-marker operator...")
C_op = chern_marker_operator(sites, P, X_mpo, Y_mpo; maxdim=maxdim, cutoff=c, T=T)

println("Extracting diagonal of C_op...")
D = adapt(Array, mpo_diagonal_mps(sites, C_op))
println(bonddims(D))

vals, words = block_chern_marker(sites, D, prefix, scale)

A_total = sqrt(3) / 4
A_site = A_total / 3^g
chern_blocks = real.(vals) ./ A_site
println("max |Im| / max |Re| = $(maximum(abs.(imag.(vals))) / maximum(abs.(real.(vals))))")

outdir = resultsdir("local_chern")
mkpath(outdir)
prefix_tag = isempty(prefix) ? "root" : join(prefix)
tag = "Nocc=$(lpad(Nocc, ndigits(N), '0'))_g$(g)_prefix=$(prefix_tag)_s=$(scale)"

jldsave(joinpath(outdir, "local_chern_blocks_$tag.jld2");
        D=D, chern_blocks=chern_blocks, vals=vals, words=words,
        params=(g=g, phi=phi, Nocc=Nocc, prefix=prefix, scale=scale,
                maxdim=maxdim, cutoff=c, T=string(T), Emin=Emin, Emax=Emax))

# ------------------------------------------
#    plot: 27 filled sub-triangles
# ------------------------------------------
theme(:dracula)

shapes = map(words) do w
    tri = digits_to_triangle(vcat(prefix, w); d=3)
    Shape([p[1] for p in tri], [p[2] for p in tri])
end

p = plot(shapes;
    fill_z=permutedims(chern_blocks), color=:balance, clims=(-1.5, 1.5),
    linewidth=0.5, linecolor=:black,
    aspect_ratio=:equal, axis=false, grid=false,
    legend=false, colorbar=true, colorbar_title="local Chern marker",
    title="prefix=$(prefix_tag), scale=$scale, Nocc=$Nocc -- g=$g",
    size=(800, 700),
)

outfile = joinpath(outdir, "local_chern_blocks_$tag.pdf")
savefig(p, outfile)
println("Saved $outfile")
