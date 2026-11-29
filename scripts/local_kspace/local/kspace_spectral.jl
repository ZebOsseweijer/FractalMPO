# =============================================================================
#  k-resolved spectral function A(k, ω) for the Sierpinski gasket
# =============================================================================
#
#  Proof of concept, generation g=5, plain gasket (d=3, N=3^5=243).
#
#  WHAT THIS COMPUTES
#  ------------------
#  A fractal has no translational invariance, so there is no band structure.
#  What *is* well defined (and what ARPES actually measures) is the projection
#  of the spectrum onto plane-wave states:
#
#      |k>   = N^{-1/2} Σ_j e^{i k·r_j} |j>
#      A(k,ω) = Σ_n |<k|n>|² δ(ω − E_n)  =  −(1/π) Im <k|(ω+i0⁺−H)^{-1}|k>
#
#  This is positive and obeys  ∫ A(k,ω) dω = <k|k> = 1  for every k.
#
#  IMPORTANT CAVEAT: Σ_k A(k,ω) ≠ DOS(ω).  The gasket sites are a strict
#  subset of the enclosing triangular lattice, so plane waves restricted to
#  them are non-orthogonal and overcomplete.  Any apparent "band" below is a
#  coherence feature, NOT a Bloch band.  Do not read band topology off it.
#
#  METHOD
#  ------
#  Chebyshev KPM on the Hamiltonian MPO, with the moments
#      μ[p,n] = <probe_p| T_n(H̃) |probe_p>,   H̃ = (H − center)/scale
#  accumulated ONLINE (T_n is discarded immediately, memory is O(1) in Nmom)
#  and one recursion serving all k-points at once.  This follows
#  TensorBinding.jl's `get_bands`
#  (examples/spectral/momentum_spectral_functions.ipynb).
#
#  DIVERGENCE FROM THE REFERENCE: `get_bands` reaches k-space by conjugating
#  each T_n with a QFT MPO and extracting the diagonal.  That works there
#  because position is binary-encoded on qubits, so the QFT index IS the
#  spatial index.  Here the MPS index is a base-3 *address word*, not a
#  spatial coordinate — a QFT over it would give e^{2πi n k/3^g} in address
#  order, which is physically meaningless.  The plane-wave MPS projection used
#  below is the correct analogue, and for d=3 it is exact at bond dimension 1
#  (see the geometry note), so the QFT machinery buys nothing at this scale.
#  (A genuine QFT route does exist: the gasket embeds site-locally into the
#  enclosing 2^g × 2^g triangular lattice via n₁ = Σ_l 2^{g−l}[w_l=1],
#  n₂ = Σ_l 2^{g−l}[w_l=2], after which Quantics._qft applies directly. Worth
#  doing if the k-point count ever becomes the bottleneck. Not implemented.)
#
#  Also NOT copied from the reference: its final normalization
#  `Ak_w ./= π²·Ncheb·√(1−ω²)`.  We use our own `reconstruct_ldos` weight
#  1/(π·scale·√(1−x²)) and verify the sum rule numerically (check 3).
#
#  SCOPE — READ THIS BEFORE QUOTING ANY NUMBER
#  -------------------------------------------
#  At g=5 the Chebyshev MPO recursion is *exact*: the MPO bond dimension is
#  capped at min(9^n, 9^(5−n)) = 9,81,81,9 and never reaches the truncation
#  threshold.  So this script demonstrates CORRECTNESS, not scaling.  Set
#  RUN_LARGE=true for a g=8 (N=6561) run where truncation is actually active
#  and dense diagonalization is no longer comfortable.
#
#  Functions tagged `# PROMOTE -> ...` are general-purpose and should move
#  into the shared libraries once this has been used in anger.
# =============================================================================

using FractalMPO
using JLD2

using ITensors, ITensorMPS
using LinearAlgebra, Statistics, Printf, ProgressMeter
using Plots, Plots.PlotMeasures

# -----------------------------------------------------------------
#   Parameters
# -----------------------------------------------------------------
const MODEL    = :flux      # :gasket (real hoppings) or :flux (complex, breaks TRS)
const PHI      = π/6        # flux phase, used only when MODEL == :flux

const G        = 5          # generation
const D3       = 3          # gasket base

# Global resolution multiplier.  Energy resolution is set by the Chebyshev
# moment count (Jackson FWHM ≈ π·scale/Nmom), k resolution by the point counts,
# so scaling all of them together is what "N× the resolution" means.
# Cost scales as RES² for the path (RES× moments × RES× k-points) and RES⁴ for
# the BZ maps (RES× moments × RES² k-points).
const RES      = 4

const NMOM     = 512 * RES   # Chebyshev moments for the k-path
const NMOM_GR  = 256 * RES   # Chebyshev moments for the 2D BZ maps
const NE       = 600 * RES   # energy grid points
const NK_PATH  = 256 * RES   # k-points along Γ-M-K-Γ
const NK_SIDE  = 41 * RES    # 2D BZ grid is NK_SIDE × NK_SIDE before masking
const RUN_LARGE = false     # g=8 scaling demonstration
const RUN_BZ_MAP = false    # Fig 2 (2D BZ maps) — the most expensive stage
                             # (RES⁴ scaling); set false for a fast path-only run

const OUTDIR = resultsdir("MomentumResolved")

# =============================================================================
#  1. Geometry and plane-wave states
# =============================================================================
# PROMOTE -> SGhelper.jl
#
# The three d=3 subdivision maps are pure contractions about the vertices,
#     f_i(p) = (p + v_i)/2,
# read off `subdivide_triangle` (digits 1,2,3; there is no inverted digit-4
# map, which is why d=3 was chosen for this proof of concept).
#
# `digits_to_pos` walks the word applying `subdivide_triangle` to the CURRENT
# triangle.  Since subdivision is affine-equivariant, selecting child i of
# F(root) equals F(f_i(root)), so the accumulated map is
#     F = f_{w₁} ∘ f_{w₂} ∘ … ∘ f_{w_g}
# and, because affine maps preserve centroids,
#
#     r(w) = Σ_{l=1..g} 2^{-l} v_{w_l}  +  2^{-g} c₀,    c₀ = (v₁+v₂+v₃)/3
#
# Note the weighting: sites[1] (the coarsest / most significant digit) carries
# the LARGEST displacement 2^{-1}.  Verified numerically in check 0.
#
# Two consequences:
#   (a) r is a sum of independent per-digit contributions, so e^{i k·r(w)}
#       FACTORISES over the MPS sites  ⇒  |k> is an exact bond-dimension-1
#       product MPS.  (Base-4 models flip orientation on digit 4 and would
#       need bond dimension 2.)
#   (b) With a = 2^{-g}, every 2^{-l} = a·2^{g-l} is an integer multiple of a,
#       so r(w) = a(n₁v₁ + n₂v₂) + a·c₀ with n₁,n₂ integers: all sites lie on
#       a genuine triangular Bravais lattice of spacing a.  Hence A(k,ω) is
#       EXACTLY periodic under that lattice's reciprocal vectors and a
#       well-defined BZ (Γ, M, K) exists even though the fractal is not
#       periodic.  Verified in check 2.

# gasket_vertices, gasket_site_position, gasket_lattice_vectors,
# gasket_reciprocal_vectors, gasket_high_symmetry_points, kpath and
# planewave_mps (exact bond-dimension-1 plane wave): see
# src/Sierpinski/LocalSpectral.jl.

# =============================================================================
#  2. Probe moments from the Chebyshev MPO recursion
# =============================================================================
# PROMOTE -> KPM.jl
#
# This is `KPM_tn` with one change: instead of storing mpo_diagonal_mps(T_n)
# per order, we accumulate <p|T_n|p> for every probe and then discard T_n.
# Memory is O(1) in Nmom and a single recursion serves all probes.
#
# The probe list is deliberately left general rather than hardcoded to plane
# waves — mirroring `get_bands`'s projection hook.  Natural fractal uses:
# resolve A(k,ω) by sub-triangle (`sub_set_digits`) or by outer edge vs
# interior (`outer_edge_digits`).

# kpm_probe_moments: see src/Sierpinski/LocalSpectral.jl (same operations, on
# top of chebyshev_mpo_foreach). Pass Emin/Emax explicitly: the `:none` path
# runs two DMRG solves in `_estimate_spectral_bounds`, and we want scale/center
# bit-identical between the TN and exact-diagonalization routes so check 4 is
# meaningful.

"""
    kpm_probe_moments_mps(sites, H_mpo, probes; ...)

Independent cross-check of `kpm_probe_moments`: run the Chebyshev recursion on
the VECTOR |v_{n+1}> = 2H̃|v_n> − |v_{n−1}> separately for each probe, rather
than on the operator.  Different truncation structure entirely, so agreement
between the two is a genuine check.  Cost is per-probe, so use a few probes.
"""
function kpm_probe_moments_mps(sites, H_mpo, probes::AbstractVector{MPS};
                               Emin, Emax, Nmom=200, maxdim=10000, cutoff=1e-12,
                               T::Type=Float64)
    Htilde, scale_t, center_t = rescale_mpo(sites, H_mpo; Emin=Emin, Emax=Emax, T=T, cutoff=cutoff)
    scale, center = real(scale_t), real(center_t)

    P = length(probes)
    μ = zeros(Float64, P, Nmom)

    for p in 1:P
        ψ  = probes[p]
        v0 = ψ
        v1 = apply(Htilde, ψ; cutoff=cutoff, maxdim=maxdim)
        μ[p, 1] = real(inner(ψ, v0))
        μ[p, 2] = real(inner(ψ, v1))

        for n in 3:Nmom
            v2 = add(2 * apply(Htilde, v1; cutoff=cutoff, maxdim=maxdim), -1 * v0;
                     cutoff=cutoff, maxdim=maxdim)
            μ[p, n] = real(inner(ψ, v2))
            v0, v1 = v1, v2
        end
    end

    return μ, scale, center
end

"""
    exact_probe_moments(Hd, Φ, Nmom, scale, center)

Ground truth from dense diagonalization:
    μ[p,n] = Σ_m |<p|u_m>|² T_{n-1}((E_m − center)/scale)

Comparing MOMENTS rather than reconstructed curves removes the Jackson-kernel
smoothing from the comparison entirely, so any mismatch is unambiguously an
implementation error rather than a resolution difference.
"""
function exact_probe_moments(Hd::AbstractMatrix, Φ::AbstractMatrix,
                             Nmom::Integer, scale::Real, center::Real)
    F = eigen(Hermitian(Matrix(Hd)))
    E, U = F.values, F.vectors

    W = abs2.(Φ' * U)                       # (P, N) spectral weights |<p|u_m>|²
    x = (E .- center) ./ scale

    μ = zeros(Float64, size(Φ, 2), Nmom)
    c0 = ones(Float64, length(x))
    c1 = collect(x)
    μ[:, 1] = W * c0
    μ[:, 2] = W * c1

    for n in 3:Nmom
        c2 = 2 .* x .* c1 .- c0
        μ[:, n] = W * c2
        c0, c1 = c1, c2
    end

    return μ, E, U
end

# =============================================================================
#  3. Driver
# =============================================================================
mkpath(OUTDIR)

sites = siteinds("Qudit", G; dim=D3)

# ELT is the MPO element type: the flux model is complex, so the whole
# Chebyshev recursion must run in ComplexF64.
H, ELT, MLABEL, TAG = if MODEL == :gasket
    (sierpinski_gasket_mpo(sites, G; t=1, T=Float64),
     Float64, "Sierpinski gasket", "gasket")
elseif MODEL == :flux
    (sierpinski_gasket_flux_mpo(sites, PHI; t=1),
     ComplexF64, @sprintf("Sierpinski gasket, flux φ = %.4f", PHI), "flux")
else
    error("MODEL must be :gasket or :flux, got $MODEL")
end

println("="^70)
println("k-resolved spectral function — $MLABEL, g = $G, N = $(D3^G)")
println("="^70)

Hd    = mpo_dense(H, sites)
pos32, words = positions(G, D3)
N     = D3^G

# Real-space positions in full Float64.  SGhelper's `Point2D` is
# NTuple{2,Float32}, so `digits_to_pos` / `positions` carry ~1e-7 error.  That
# is harmless in real space but NOT here: the BZ vectors scale as 2^g
# (|b₁| ≈ 232 at g=5), so a 1e-7 position error is a ~1e-5 PHASE error.  Using
# the Float32 positions for the exact reference puts a 1.7e-7 floor on check 4
# that is independent of the MPO cutoff — i.e. it looks like a solver bug but
# is purely a geometry-precision artifact.  Everything k-space below therefore
# uses `pos`, not `pos32`.
pos = permutedims(hcat([gasket_site_position(words[n]) for n in 1:N]...))

@printf("H bond dimensions      : %s\n", string(bonddims(H)))
@printf("Hermiticity error      : %.3e\n", maximum(abs, Hd - Hd'))

Eexact = eigvals(Hermitian(Hd))
@printf("exact spectrum         : [%.6f, %.6f]\n", minimum(Eexact), maximum(Eexact))

# Pad the true bounds by 10% so the Chebyshev domain safely contains the spectrum.
width = maximum(Eexact) - minimum(Eexact)
Emin  = minimum(Eexact) - 0.1 * width
Emax  = maximum(Eexact) + 0.1 * width
@printf("KPM window             : [%.6f, %.6f]\n", Emin, Emax)

hs = gasket_high_symmetry_points(G)
@printf("|b₁| = %.4f  |M| = %.4f  |K| = %.4f  |K|/|M| = %.6f  (triangular: 2/√3 = %.6f)\n",
        norm(hs.b1), norm(hs.M), norm(hs.K), norm(hs.K)/norm(hs.M), 2/sqrt(3))
flush(stdout)

# -----------------------------------------------------------------
#   CHECK 0 — closed-form positions vs digits_to_pos
# -----------------------------------------------------------------
# Tolerance is 1e-5, not machine precision: SGhelper's Point2D is
# NTuple{2,Float32}, so `digits_to_pos` accumulates in single precision.  This
# check validates the closed form; it also quantifies that Float32 error, which
# is why `pos` above is rebuilt from the closed form rather than `positions()`.
println("\n--- check 0: r(w) closed form vs digits_to_pos ---")
dev0 = maximum(norm(pos[n, :] .- collect(digits_to_pos(words[n]; d=D3))) for n in 1:N)
@printf("max |Δr| over all %d sites = %.3e  (this is SGhelper's Float32 error)\n", N, dev0)
flush(stdout)
@assert dev0 < 1e-5 "closed-form site position disagrees with digits_to_pos"

# -----------------------------------------------------------------
#   CHECK 1 — plane-wave MPS vs explicit dense plane wave
# -----------------------------------------------------------------
# This is the site-ordering test: it catches any MSD/LSD or reverse(sites)
# mistake, which would otherwise produce a plausible-looking but wrong figure.
println("\n--- check 1: planewave_mps vs dense e^{ik·r}/√N ---")
ktest = [1.3, 0.7]
ψtest = planewave_mps(sites, ktest)
vd    = mps_dense(sites, ψtest)
ref   = [exp(im * dot(ktest, pos[n, :])) for n in 1:N] ./ sqrt(N)
dev1  = maximum(abs, vd .- ref)
@printf("max |Δψ|      = %.3e\n", dev1)
@printf("‖|k>‖ − 1     = %.3e\n", abs(norm(ψtest) - 1))
@printf("bond dims     = %s  (expected all 1)\n", string(bonddims(ψtest)))
flush(stdout)
@assert dev1 < 1e-12 "plane-wave MPS disagrees with the dense plane wave"
@assert abs(norm(ψtest) - 1) < 1e-10
@assert all(bonddims(ψtest) .== 1)

# -----------------------------------------------------------------
#   Build the k-path and run the main KPM calculation
# -----------------------------------------------------------------
corners  = [hs.Γ, hs.Kp, hs.M, hs.K, hs.Γ, hs.M]
kpts, spath, ticks = kpath(corners, NK_PATH)
println("\nk-path Γ-K'-M-K-Γ-M with $(length(kpts)) points")

probes = [planewave_mps(sites, k) for k in kpts]

println("\nRunning KPM probe-moment recursion (Nmom = $NMOM) ...")
flush(stdout)
tstart = time()
μ, scale, center, dims, μ_tr = kpm_probe_moments(sites, H, probes;
                                                 Emin=Emin, Emax=Emax, Nmom=NMOM, T=ELT)
@printf("done in %.1f s   max MPO bond dim over the recursion = %d\n", time()-tstart, maximum(dims))
@printf("scale = %.6f   center = %.6f\n", scale, center)
flush(stdout)

energies = collect(range(Emin, Emax; length=NE))
A        = reconstruct_ldos(μ, energies, scale, center; T=Float64)      # (Nk, NE)
dos      = reconstruct_dos(μ_tr, energies, scale, center; T=Float64)

# -----------------------------------------------------------------
#   CHECK 2 — exact periodicity under the reciprocal lattice
# -----------------------------------------------------------------
# Tests the geometry claim (all sites on a triangular Bravais lattice), not
# the solver.  If this fails, the "BZ" is not a BZ.
println("\n--- check 2: A(k+G,ω) = A(k,ω) for reciprocal G ---")
kper   = [0.83, -1.27]
Gvecs  = [hs.b1, hs.b2, hs.b1 .+ hs.b2]
pprobe = [planewave_mps(sites, kper), (planewave_mps(sites, kper .+ Gv) for Gv in Gvecs)...]
μper, _, _, _, _ = kpm_probe_moments(sites, H, collect(MPS, pprobe);
                                     Emin=Emin, Emax=Emax, Nmom=64, T=ELT, showprogress=false)
for (i, Gv) in enumerate(Gvecs)
    devG = maximum(abs, μper[i+1, :] .- μper[1, :])
    @printf("G = (%7.3f, %7.3f):  max |Δμ| = %.3e\n", Gv[1], Gv[2], devG)
    @assert devG < 1e-8 "A(k,ω) is not periodic under the reciprocal lattice"
end
flush(stdout)

# -----------------------------------------------------------------
#   CHECK 3 — sum rule  ∫ A(k,ω) dω = 1
# -----------------------------------------------------------------
println("\n--- check 3: sum rule ---")
dev3a = maximum(abs, μ[:, 1] .- 1)
integ = vec(A * fill(step(range(Emin, Emax; length=NE)), NE))
@printf("max |μ₀ − 1|          = %.3e   (exact, this is <k|k>)\n", dev3a)
@printf("∫A dω : min %.6f  max %.6f  (target 1; deficit = Jackson tails outside the window)\n",
        minimum(integ), maximum(integ))
flush(stdout)
@assert dev3a < 1e-10 "plane waves are not normalized"
@assert all(0.95 .< integ .< 1.05) "spectral weight is not conserved"

# -----------------------------------------------------------------
#   CHECK 4 — kernel-free comparison against exact diagonalization
# -----------------------------------------------------------------
# THIS IS THE DECISIVE CHECK.  If it fails, the momentum projection or the
# site ordering is wrong, no matter how plausible the figures look.
println("\n--- check 4: TN moments vs exact-diagonalization moments ---")
Φ = zeros(ComplexF64, N, length(kpts))
for (i, k) in enumerate(kpts)
    Φ[:, i] = [exp(im * dot(k, pos[n, :])) for n in 1:N] ./ sqrt(N)
end
μ_ex, Eex, Uex = exact_probe_moments(Hd, Φ, NMOM, scale, center)
dev4 = maximum(abs, μ .- μ_ex)
dev4n = vec(maximum(abs, μ .- μ_ex; dims=1))     # resolved by Chebyshev order
@printf("max |μ_TN − μ_exact| over %d k-points × %d moments = %.3e\n",
        length(kpts), NMOM, dev4)
@printf("  by order:  n=1: %.2e   n=16: %.2e   n=128: %.2e   n=%d: %.2e\n",
        dev4n[1], dev4n[16], dev4n[128], NMOM, dev4n[NMOM])
# The low-order deviation is at machine precision; the slow growth with n is
# accumulated roundoff in the Chebyshev recursion itself, NOT MPO truncation —
# verified by sweeping cutoff 1e-12 → 1e-16, which changes it by <30%.  The
# resulting error in A(k,ω) is ~1e-5 against A = O(1).
@assert dev4n[16] < 1e-10 "TN moments disagree with exact diagonalization at low order"
@assert dev4 < 1e-5 "TN moments disagree with exact diagonalization"

A_ex = reconstruct_ldos(μ_ex, energies, scale, center; T=Float64)
@printf("max |A_TN − A_exact| = %.3e\n", maximum(abs, A .- A_ex))
flush(stdout)

# -----------------------------------------------------------------
#   CHECK 5 — independent algorithm (MPS Chebyshev recursion)
# -----------------------------------------------------------------
println("\n--- check 5: operator-recursion vs vector-recursion moments ---")
sel  = round.(Int, range(1, length(kpts); length=5))
μ_v, _, _ = kpm_probe_moments_mps(sites, H, probes[sel]; Emin=Emin, Emax=Emax, Nmom=128, T=ELT)
dev5 = maximum(abs, μ_v .- μ[sel, 1:128])
@printf("max |μ_MPO − μ_MPS| over %d k-points × 128 moments = %.3e\n", length(sel), dev5)
flush(stdout)
@assert dev5 < 1e-6 "the two KPM algorithms disagree"

# -----------------------------------------------------------------
#   CHECK 6 — first moment
# -----------------------------------------------------------------
println("\n--- check 6: <k|H|k> from moments vs direct contraction ---")
# T₁(H̃) = H̃ = (H − center)/scale, so <k|H|k> = scale·μ₁ + center
Edir = [real(inner(probes[i]', H, probes[i])) for i in sel]
Emom = scale .* μ[sel, 2] .+ center
@printf("max |ΔE| = %.3e\n", maximum(abs, Edir .- Emom))
flush(stdout)
@assert maximum(abs, Edir .- Emom) < 1e-9

# -----------------------------------------------------------------
#   CHECK 7 — physical consistency at Γ
# -----------------------------------------------------------------
# |Γ> is the uniform state.  For a graph Hamiltonian H = t·(adjacency) the
# uniform vector is an exact eigenvector iff the graph is regular, with
# eigenvalue = the degree.  Here each smallest triangle touches 3 others,
# except at the three outer corners, so the graph is regular up to a boundary
# correction of O(1/N) and |Γ> should be *almost* the top eigenstate.
# This ties the Γ peak in Fig 3 to something checkable rather than to eyeball.
println("\n--- check 7: uniform state vs top of the spectrum ---")
iΓ   = argmin(abs.(spath))
EΓ   = scale * μ[iΓ, 2] + center
wtop = abs2(dot(Φ[:, iΓ], Uex[:, end]))
rowsum   = real(sum(Hd)) / N        # = <Γ|H|Γ> identically, for any H
mean_deg = sum(abs, Hd) / N         # = mean coordination number
@printf("<Γ|H|Γ>              = %.6f\n", EΓ)
@printf("Σ_ij H_ij / N        = %.6f   (identity: must equal <Γ|H|Γ>)\n", rowsum)
@printf("E_max                = %.6f\n", maximum(Eex))
@printf("mean degree (Σ|H|/N) = %.6f   (3 − 3/N for the gasket-of-triangles)\n", mean_deg)
@printf("|<Γ|u_max>|²         = %.6f\n", wtop)
@assert abs(EΓ - rowsum) < 1e-9 "<Γ|H|Γ> must equal Σ_ij H_ij / N"
@assert abs(mean_deg - (3 - 3/N)) < 1e-9 "gasket connectivity is not degree-3-minus-corners"
if MODEL == :gasket
    # Real hoppings: H is the adjacency matrix, so |Γ> is an eigenvector up to
    # the O(1/N) corner defect and must sit at the top of the spectrum.
    @printf("  (real hoppings: |Γ> should be nearly the top eigenstate)\n")
    @assert wtop > 0.9 "the uniform state should be nearly the top eigenstate"
else
flush(stdout)
    # With flux the hopping phases frustrate the uniform state, so <Γ|H|Γ> is
    # reduced below the mean degree and |Γ> is NOT close to the top eigenstate.
    @printf("  (flux: uniform state is frustrated, weight spreads — see Fig 3)\n")
end
flush(stdout)

# -----------------------------------------------------------------
#   CHECK 8 — time-reversal symmetry:  A(k,ω) vs A(−k,ω)
# -----------------------------------------------------------------
# μ_n(−k) = <k|Mᵀ|k> where M = T_n(H̃).  For real symmetric M (no flux) this
# equals μ_n(k) exactly, so A is inversion-symmetric in k.  With complex
# hoppings M ≠ Mᵀ and the symmetry is broken.  This is the sharpest available
# signature that the flux is actually doing something, and it is a genuine
# prediction rather than a consistency check.
println("\n--- check 8: A(k,ω) vs A(−k,ω) [time-reversal] ---")
ksym    = [kpts[i] for i in round.(Int, range(2, length(kpts)-1; length=6))]
symprb  = vcat([planewave_mps(sites, k) for k in ksym],
               [planewave_mps(sites, -k) for k in ksym])
μsym, _, _, _, _ = kpm_probe_moments(sites, H, symprb;
                                     Emin=Emin, Emax=Emax, Nmom=128, T=ELT,
                                     showprogress=false)
nks  = length(ksym)
dev8 = maximum(abs, μsym[1:nks, :] .- μsym[nks+1:end, :])
@printf("max |μ(k) − μ(−k)| over %d k-points = %.3e\n", nks, dev8)
if MODEL == :gasket
    @assert dev8 < 1e-12 "real hoppings must give A(k) = A(−k)"
    println("  → inversion-symmetric in k, as required for real hoppings.")
else
    if dev8 < 1e-10
        println("  → NO measurable TRS breaking at this φ. Suspicious: check that")
        println("     the flux phases survive in H (φ = π/6 should break it).")
    else
        println("  → A(k) ≠ A(−k): time-reversal is broken by the flux, as expected.")
    end
end
flush(stdout)

println("\n" * "="^70)
println("ALL CHECKS PASSED")
println("="^70)

klabels = ["Γ", "K'", "M", "K", "Γ", "M"]

# =============================================================================
#  3b. Cache everything the figures need, so plot styling can be tweaked
#      without rerunning the KPM recursion (see replot_kspace_spectral.jl).
# =============================================================================
cache_file = joinpath(OUTDIR, "Akw_cache_$(TAG)_g$(G).jld2")
jldsave(cache_file;
        MODEL, TAG, MLABEL, G, D3, PHI,
        spath, energies, A, dos, ticks, klabels,
        kpts, A_ex,
        hs=(Γ=hs.Γ, M=hs.M, K=hs.K, Kp=hs.Kp, b1=hs.b1, b2=hs.b2))
println("wrote ", cache_file, "  (path/DOS/validation data)")
flush(stdout)

# =============================================================================
#  4. Figures
# =============================================================================
gr()

# The spectrum contains near-delta features (the gasket's macroscopically
# degenerate localized states at E = 0, −1, 2.33 …), so a linear color scale
# normalized to the maximum washes out everything else.  Cap at the 99.5th
# percentile: saturating the few delta peaks is the honest trade for making the
# dispersive structure visible.  Stated in the colorbar label.
cmax = quantile(vec(A), 0.995)

# --- Fig 1: A(k,ω) along Γ-M-K-Γ, with the DOS on a shared energy axis -------
p1 = heatmap(spath, energies, A';
             color=:plasma, xticks=(ticks, klabels), ylabel="E", clims=(0, cmax),
             colorbar_title="A(k,E)  (clipped at 99.5%)", background_color=:black,
             xlabel="", title="A(k,E) — $MLABEL, g=$G")
for tk in ticks[2:end-1]
    vline!(p1, [tk]; color=:white, alpha=0.35, lw=0.8, label="")
end
p2 = plot(dos, energies; legend=false, xlabel="DOS", ylabel="",
          yticks=false, color=:white, background_color=:black, lw=1.2)
fig1 = plot(p1, p2; layout=grid(1, 2, widths=[0.82, 0.18]), size=(1200, 700),
            margin=5Plots.mm)
savefig(fig1, joinpath(OUTDIR, "Akw_path_$(TAG)_g$(G).pdf"))
println("wrote ", joinpath(OUTDIR, "Akw_path_$(TAG)_g$(G).pdf"))
flush(stdout)

if RUN_BZ_MAP
# --- Fig 2: A(k, E₀) over the 2D BZ ------------------------------------------
# Sampled on a Cartesian grid masked to the hexagonal first BZ, rather than on
# the rhombic primitive cell: both are valid (check 2 proves the periodicity),
# but the hexagon makes the 6-fold symmetry legible instead of sheared.
#
# k is in the first BZ iff |k·Ĝ| ≤ |G|/2 for the six shortest reciprocal
# vectors, which for this 120°-angled reciprocal basis are ±b₁, ±b₂, ±(b₁+b₂)
# (all three have equal length).
Gshort = [hs.b1, hs.b2, hs.b1 .+ hs.b2, -hs.b1, -hs.b2, -(hs.b1 .+ hs.b2)]
in_bz(k) = all(dot(k, Gv) <= dot(Gv, Gv) / 2 + 1e-9 for Gv in Gshort)

kmax  = norm(hs.K)
kaxis = range(-kmax, kmax; length=NK_SIDE)
kgrid = [[kx, ky] for kx in kaxis, ky in kaxis if in_bz([kx, ky])]
println("\nBuilding 2D BZ maps ($(length(kgrid)) k-points in the hexagon, Nmom = $NMOM_GR) ...")
flush(stdout)
gprobes = [planewave_mps(sites, k) for k in vec(kgrid)]

μg, scale_g, center_g, _, _ = kpm_probe_moments(sites, H, gprobes;
                                                Emin=Emin, Emax=Emax, Nmom=NMOM_GR, T=ELT)

# Choose the display energies from the DOS rather than hardcoding them, so the
# figure stays meaningful when the model changes (the flux spectrum is not the
# gasket spectrum).  Take the three tallest DOS peaks that are separated by at
# least 0.3 in energy — these are the near-degenerate localized manifolds.
function top_dos_peaks(dos, energies, n; minsep=0.3)
    order = sortperm(dos; rev=true)
    picked = Float64[]
    for i in order
        length(picked) == n && break
        all(abs(energies[i] - e) >= minsep for e in picked) && push!(picked, energies[i])
    end
    return sort(picked)
end
Etargets = top_dos_peaks(dos, energies, 3)
@printf("BZ-map energies (3 tallest DOS peaks): %s\n",
        join((@sprintf("%.3f", E) for E in Etargets), ", "))
flush(stdout)
Ag = reconstruct_ldos(μg, Etargets, scale_g, center_g; T=Float64)   # (Nk, 3)

kx = [k[1] for k in vec(kgrid)]
ky = [k[2] for k in vec(kgrid)]

# BZ boundary: the six corners are the K points, at ±K rotated by 60°.
hexc = [[cos(θ), sin(θ)] .* norm(hs.K) for θ in (atan(hs.K[2], hs.K[1]) .+ (0:6) .* (π/3))]

jldsave(joinpath(OUTDIR, "AkBZ_cache_$(TAG)_g$(G).jld2");
        MODEL, TAG, MLABEL, G, kx, ky, Ag, Etargets, hexc)
println("wrote ", joinpath(OUTDIR, "AkBZ_cache_$(TAG)_g$(G).jld2"), "  (BZ-map data)")
flush(stdout)

panels = map(enumerate(Etargets)) do (i, E0)
    pl = scatter(kx, ky; marker_z=Ag[:, i], markersize=1, markerstrokewidth=0,
                 color=:plasma, aspect_ratio=:equal, legend=false, colorbar=true,
                 background_color=:black, grid=false,
                 title=@sprintf("A(k, E = %.2f)", E0),
                 xlabel="kₓ", ylabel=i == 1 ? "k_y" : "")
    plot!(pl, [c[1] for c in hexc], [c[2] for c in hexc];
          color=:white, alpha=0.5, lw=1.0, label="")
    pl
end
fig2 = plot(panels...; layout=(1, 3), size=(1700, 560),
            left_margin=10Plots.mm, bottom_margin=5Plots.mm, top_margin=5Plots.mm)
savefig(fig2, joinpath(OUTDIR, "Ak_BZ_$(TAG)_g$(G).pdf"))
println("wrote ", joinpath(OUTDIR, "Ak_BZ_$(TAG)_g$(G).pdf"))
flush(stdout)
else
    println("\nRUN_BZ_MAP = false — skipping Fig 2 (2D BZ maps).")
    flush(stdout)
end

# --- Fig 3: validation, TN vs exact diagonalization --------------------------
# This is the figure that makes the script a proof of concept rather than a
# picture: it shows the TN result sitting on top of exact diagonalization.
# Compare at the three distinct high-symmetry points, not at evenly spaced path
# indices (which would pick Γ twice, since the path starts and ends there).
vsel = [argmin(abs.(spath .- t)) for t in ticks[1:3]]
vpanels = map(enumerate(vsel)) do (i, ik)
    k = kpts[ik]
    pl = plot(energies, A[ik, :]; lw=2.0, color=:deepskyblue, label="TN KPM",
              xlabel="E", ylabel=i == 1 ? "A(k,E)" : "",
              title=@sprintf("%s   k = (%.1f, %.1f)", klabels[i], k[1], k[2]))
    plot!(pl, energies, A_ex[ik, :]; lw=1.4, ls=:dash, color=:orange,
          label="exact diag. (same kernel)")
    pl
end
fig3 = plot(vpanels...; layout=(1, 3), size=(1700, 500),
            left_margin=10Plots.mm, bottom_margin=6Plots.mm)
savefig(fig3, joinpath(OUTDIR, "Akw_validation_$(TAG)_g$(G).pdf"))
println("wrote ", joinpath(OUTDIR, "Akw_validation_$(TAG)_g$(G).pdf"))
flush(stdout)

# =============================================================================
#  5. Optional scaling demonstration
# =============================================================================
# At g=5 nothing is truncated, so the run above proves correctness only.  This
# section goes to g=8 (N=6561), where the Chebyshev MPO recursion genuinely
# truncates and dense diagonalization is no longer comfortable.
if RUN_LARGE
    GL = 8
    println("\n" * "="^70)
    println("Scaling run: g = $GL, N = $(D3^GL)")
    println("="^70)

    sitesL = siteinds("Qudit", GL; dim=D3)
    HL     = MODEL == :flux ? sierpinski_gasket_flux_mpo(sitesL, PHI; t=1) :
                              sierpinski_gasket_mpo(sitesL, GL; t=1, T=Float64)

    # The gasket spectrum is bounded by the coordination number (4 neighbours,
    # |t|=1) independently of g, so the g=5 window is safe here.
    hsL = gasket_high_symmetry_points(GL)
    kptsL, spathL, ticksL = kpath([hsL.Γ, hsL.Kp, hsL.M, hsL.K, hsL.Γ, hsL.M], NK_PATH)
    probesL = [planewave_mps(sitesL, k) for k in kptsL]

    tL = time()
    μL, scaleL, centerL, dimsL, μtrL = kpm_probe_moments(sitesL, HL, probesL;
        Emin=-2.5, Emax=3.5, Nmom=NMOM_GR, xmax=200, cutoff=1e-10, T=ELT)
    @printf("done in %.1f s   max MPO bond dim = %d  (truncation active)\n",
            time()-tL, maximum(dimsL))

    energiesL = collect(range(-2.5, 3.5; length=NE))
    AL   = reconstruct_ldos(μL, energiesL, scaleL, centerL; T=Float64)
    dosL = reconstruct_dos(μtrL, energiesL, scaleL, centerL; T=Float64)

    @printf("sum rule ∫A dω : min %.4f  max %.4f\n",
            minimum(AL * fill(step(range(-2.5, 3.5; length=NE)), NE)),
            maximum(AL * fill(step(range(-2.5, 3.5; length=NE)), NE)))

    pL1 = heatmap(spathL, energiesL, AL'; color=:plasma, xticks=(ticksL, klabels),
                  ylabel="E", colorbar_title="A(k,E)", background_color=:black,
                  title="A(k,E) — $MLABEL, g=$GL, N=$(D3^GL)")
    pL2 = plot(dosL, energiesL; legend=false, xlabel="DOS", yticks=false,
               color=:white, background_color=:black, lw=1.2)
    figL = plot(pL1, pL2; layout=grid(1, 2, widths=[0.82, 0.18]), size=(1200, 700),
                margin=5Plots.mm)
    savefig(figL, joinpath(OUTDIR, "Akw_path_$(TAG)_g$(GL).pdf"))
    println("wrote ", joinpath(OUTDIR, "Akw_path_$(TAG)_g$(GL).pdf"))

    pdim = plot(1:length(dimsL), dimsL; lw=1.5, legend=false,
                xlabel="Chebyshev order n", ylabel="max bond dim of Tₙ(H̃)",
                title="MPO growth, g=$GL")
    savefig(pdim, joinpath(OUTDIR, "bonddim_growth_$(TAG)_g$(GL).pdf"))
    println("wrote ", joinpath(OUTDIR, "bonddim_growth_$(TAG)_g$(GL).pdf"))
end

println("\nAll figures written to ", OUTDIR)
