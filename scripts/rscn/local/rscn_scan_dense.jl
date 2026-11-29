using LinearAlgebra, ITensors, ITensorMPS
using Plots
using JLD2
using Printf

using FractalMPO

# ============================================================
# Real-space (Kitaev) Chern marker nu at EVERY filling, Sierpinski-kagome
# FLUX model, g=8 (N=6561). Companion panel to the DOS figure from
# spectrum.jl -- same energy axis and orientation so the two sit side by
# side.
#
# METHOD: exact, via dense diagonalization -- NOT the SP2 purification
# pipeline this script used previously. The reason is cost. The Kitaev
# marker only needs the sub-blocks P[A,B], P[B,C], P[C,A] (and the A->C->B
# partners) of the tripartitioned [1,3] sub-triangle, ~243x243 each here,
# and those update by rank one as the filling advances:
#     P[X,Y](Nocc) = P[X,Y](Nocc-1) + V[X,Nocc] * V[Y,Nocc]'
# so the whole sweep over all 6560 fillings costs two small matrix products
# per filling. The SP2 route rebuilds a projector from scratch per filling
# (niter=300 MPO applies, minutes each at g=8) and would need ~550 days to
# cover the same ground. Dense is not a compromise here: it is exact, and
# four orders of magnitude cheaper.
#
# g=8 is about the largest generation where this stays possible (a dense
# 6561x6561 complex Hermitian matrix is ~690MB). The MPO/purification
# pipeline is what carries the g=13 points, sampled at selected energies in
# a separate script -- this scan is the exact reference those samples get
# checked against.
#
# DEGENERATE BLOCKS: at a filling that splits a degenerate manifold the
# occupied projector is not basis-independent -- LAPACK returns an
# arbitrary orthonormal basis within the block, so nu there is not a
# well-defined number and shows up as an excursion off the plateau. Those
# fillings are computed and saved like any other (the scan is over ALL
# fillings, as intended), but flagged via the `safe` mask so the figure can
# distinguish them from genuine structure.
# ============================================================

g = 8
phi = pi / 6
prefix = [1, 3, 3]
tol_deg = 1e-6

outdir = resultsdir()
mkpath(outdir)
sites = siteinds("Qudit", g; dim=3)
N = 3^g

println("Building flux Hamiltonian, g=$g (N=$N), phi=pi/6...")
H_mpo = sierpinski_gasket_flux_mpo(sites, phi)

# --------------------------------------------------------
# Region tripartition, taken from the same routine the MPO marker uses so
# the A/B/C sets are exactly the ones real_space_chern_marker traces over.
#
# For d=3 prefix_region_projector_mpo dispatches to the combinatorial
# child-triangle split, which hands back the suffix-local index lists
# directly -- no need to materialise the region MPOs densely just to read
# their diagonals (which would be impossible at g=13 anyway, and even here
# meant three 6561x6561 matrices).
#
# Suffix-local -> global is a constant shift: both the suffix index and the
# global basis are coarse-to-fine with site 1 most significant, so fixing
# the prefix offsets the whole suffix block by a constant. Checked against
# findall(>(0.5), diag(mpo_dense(...))) at g=5..8 over several prefixes.
# --------------------------------------------------------
println("Building region projectors, prefix=$prefix...")
_, (Alist, Blist, Clist) = prefix_region_projector_mpo(sites, prefix)

d = dim(first(sites))
prefix_offset = sum((prefix[i] - 1) * d^(g - i) for i in 1:length(prefix))
idxA, idxB, idxC = prefix_offset .+ Alist, prefix_offset .+ Blist, prefix_offset .+ Clist

println("  |A|=$(length(idxA))  |B|=$(length(idxB))  |C|=$(length(idxC))  (offset $prefix_offset)")
@assert isempty(intersect(idxA, idxB)) && isempty(intersect(idxB, idxC)) && isempty(intersect(idxA, idxC))
@assert length(idxA) + length(idxB) + length(idxC) == d^(g - length(prefix))

# --------------------------------------------------------
# Spectrum
# --------------------------------------------------------
println("Diagonalizing dense Hamiltonian ($N x $N)...")
H_dense = mpo_dense(sites, H_mpo)
F = eigen(Hermitian(H_dense))
evals, V = F.values, F.vectors
H_dense, F = nothing, nothing
println("  spectrum spans [$(round(minimum(evals), digits=5)), $(round(maximum(evals), digits=5))]")

VA, VB, VC = V[idxA, :], V[idxB, :], V[idxC, :]
V = nothing

# --------------------------------------------------------
# Safe fillings: those that close a complete degenerate block, so the
# occupied projector P is basis-independent. At a filling that instead
# splits a degenerate manifold, LAPACK hands back an arbitrary orthonormal
# basis within that block, and nu there is not a well-defined single number
# -- it is whatever that arbitrary basis happens to give. Restricting to
# safe fillings is a correctness choice, not a speed one.
# --------------------------------------------------------
safe_fillings = [n for n in 1:N-1 if abs(evals[n+1] - evals[n]) >= tol_deg]
println("  $(length(safe_fillings)) safe fillings out of $(N - 1)")

# --------------------------------------------------------
# nu at every safe filling, by rank-1 update of the six sub-blocks.
#
# The rank-1 updates have to run over EVERY n to keep P current, but they
# are cheap (~6 outer products). The marker itself -- the two triple
# products, which dominate the cost -- is evaluated only where the filling
# is safe.
# --------------------------------------------------------
function sweep_nu(VA, VB, VC, safe_fillings, N)
    nA, nB, nC = size(VA, 1), size(VB, 1), size(VC, 1)
    PAB = zeros(ComplexF64, nA, nB)
    PBC = zeros(ComplexF64, nB, nC)
    PCA = zeros(ComplexF64, nC, nA)
    PAC = zeros(ComplexF64, nA, nC)
    PCB = zeros(ComplexF64, nC, nB)
    PBA = zeros(ComplexF64, nB, nA)

    nu = zeros(Float64, length(safe_fillings))
    k = 1
    t0 = time()

    for n in 1:N-1
        a, b, c = view(VA, :, n), view(VB, :, n), view(VC, :, n)
        PAB .+= a .* b'
        PBC .+= b .* c'
        PCA .+= c .* a'
        PAC .+= a .* c'
        PCB .+= c .* b'
        PBA .+= b .* a'

        if k <= length(safe_fillings) && safe_fillings[k] == n
            # tr(X*Y*Z) without forming the second product
            zABC = sum((PAB * PBC) .* transpose(PCA))
            zACB = sum((PAC * PCB) .* transpose(PBA))
            nu[k] = real(12π * im * (zABC - zACB))
            k += 1
        end

        if n % 500 == 0
            @printf("  %5d/%d  (%d safe evaluated, %.1f s)\n", n, N - 1, k - 1, time() - t0)
            flush(stdout)
        end
    end
    @printf("  done in %.1f s\n", time() - t0)
    return nu
end

println("Sweeping $(N-1) fillings, evaluating nu at the $(length(safe_fillings)) safe ones...")
nu_values = sweep_nu(VA, VB, VC, safe_fillings, N)
EF_values = [(evals[n] + evals[n+1]) / 2 for n in safe_fillings]

jldsave(joinpath(outdir, "rscn_scan_g$g.jld2");
    g=g, phi=phi, prefix=prefix, evals=evals,
    safe_fillings=safe_fillings, nu=nu_values, EF=EF_values)

# --------------------------------------------------------
# Quantized plateaus
# --------------------------------------------------------
# nu_values already holds safe fillings only, so consecutive entries are
# consecutive safe fillings and a plateau is just a maximal run of them.
# This matters: letting an unsafe filling terminate a run splits one
# plateau into two, which at g=8 reports the widest plateau as 0.061 wide
# when it is really 0.261, and makes it look like the plateau halves from
# g=7 to g=8 when it actually grows slightly.
println("\n--- quantized plateaus (|nu - round(nu)| < 0.05, |nu| > 0.5, width > 0.01) ---")
let i = 1
    while i <= length(nu_values)
        r = round(nu_values[i])
        if abs(nu_values[i] - r) < 0.05 && abs(r) > 0.5
            j = i
            while j < length(nu_values) && abs(nu_values[j+1] - r) < 0.05
                j += 1
            end
            width = EF_values[j] - EF_values[i]
            width > 0.01 && @printf(
                "  nu=%+.0f  E in [%+.5f, %+.5f]  width=%.5f  Nocc %d..%d (filling %.5f..%.5f)\n",
                r, EF_values[i], EF_values[j], width,
                safe_fillings[i], safe_fillings[j],
                safe_fillings[i] / N, safe_fillings[j] / N)
            i = j + 1
        else
            i += 1
        end
    end
end

# --------------------------------------------------------
# Plot -- energy on y, matching the DOS panel in spectrum.jl so the two
# figures can be placed side by side on a shared energy axis.
# --------------------------------------------------------
theme(:dracula)
Elo, Ehi = extrema(evals) .+ (-0.2, 0.2)

# Scatter, not a line: nu(E) is a step function that changes at every
# eigenvalue, so joining 6560 consecutive fillings draws a solid scribble
# that hides exactly the plateau structure the figure is meant to show.
function nu_panel(nu, EF; ylim=(Elo, Ehi), ms=1.2)
    p = scatter(nu, EF;
        label=false, markersize=ms, markerstrokewidth=0, color=:white,
        xlabel="ν", ylabel="Energy",
        xlims=(-1.2, 1.2), ylims=ylim, size=(550, 800),
        left_margin=8Plots.mm, bottom_margin=6Plots.mm,
        top_margin=4Plots.mm, right_margin=6Plots.mm)
    vline!(p, [-1, 0, 1]; linestyle=:dash, color=:grey, label=false)
    return p
end

outfile = joinpath(outdir, "rscn_vs_filling_g$g.pdf")
savefig(nu_panel(nu_values, EF_values,), outfile)
println("\nSaved $outfile")

# Zoom on the central nu=+1 plateau. It is only ~0.26 wide against a 5.35
# wide band, i.e. ~5% of the full axis, so it is not legible in the
# full-band panel above even though it is the widest quantized region and
# the one the g=13 samples will target.
outfile_zoom = joinpath(outdir, "rscn_vs_filling_g$(g)_zoom.pdf")
savefig(nu_panel(nu_values, EF_values; ylim=(-0.35, 0.35), ms=2.5), outfile_zoom)
println("Saved $outfile_zoom")
