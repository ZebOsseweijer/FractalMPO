using LinearAlgebra, ITensors, ITensorMPS
using Plots
using CUDA
using Adapt

using FractalMPO

# ============================================================
# Spatial local Chern marker map at a single filling, Sierpinski-kagome
# FLUX model, g=7. Bianco-Resta marker via chern_marker_operator +
# local_chern_marker (same pipeline as Sier_flux_kagome_C_scan.jl).
#
# Nocc is a command-line argument, so each filling is its own cluster job:
#   julia local_chern.jl 265
#   julia local_chern.jl 319
# ============================================================

length(ARGS) >= 1 || error("Usage: julia local_chern.jl <Nocc>")
Nocc = parse(Int, ARGS[1])

g = 13
phi = pi / 6
T, c = Float32, 1e-11
# Exact MPO bond dimension is bounded by d^(2*(L÷2)); anything beyond that
# allocates for ranks that cannot occur. Capped at 2000 where that bound is
# out of reach (3^12 = 531441 at g=13).
maxdim = min(3^(2 * (g ÷ 2)), 2000)
Emin, Emax = -4.0, 4.0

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

println("Evaluating local Chern marker at every site...")
chern_complex = local_chern_marker(sites, C_op)
chern_local = real.(chern_complex)

A_total = sqrt(3) / 4
A_site = A_total / 3^g
chern_normalized = chern_local ./ A_site

pos, _ = positions(g, 3)

theme(:dracula)
outdir = resultsdir("local_chern")
mkpath(outdir)

p = scatter(
    pos[:, 1], pos[:, 2];
    marker_z=chern_normalized, markersize=4, markerstrokewidth=0,
    color=:balance, clims=(-1.5, 1.5), aspect_ratio=:equal, axis=false,
    legend=false, colorbar=true, colorbar_title="local Chern marker",
    title="Local Chern marker, Nocc=$Nocc (filling=$(round(Nocc / N, digits=4))) -- g=$g",
    size=(800, 700),
)

outfile = joinpath(outdir, "local_chern_Nocc=$(lpad(Nocc, ndigits(N), '0'))_g$g.pdf")
savefig(p, outfile)
println("Saved $outfile")
