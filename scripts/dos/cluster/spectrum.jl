using LinearAlgebra, ITensors, ITensorMPS
using Plots
using CUDA
using Adapt
using JLD2

using FractalMPO

# ============================================================
# DOS, Sierpinski-kagome model, g=17, at a given flux phi.
#
# g=17 (N = 3^17 = 129140163) matches the system size used by rscn_scan.jl,
# so the DOS and the real-space Chern marker scan describe the same system.
#
# phi is a command-line argument -- phi=0 is the plain NN-hopping model
# (verified numerically identical to sierpinski_gasket_mpo, up to Float32
# rounding: max|H_flux(0) - H_plain| ~ 1e-7 at g=4), any nonzero phi is the
# Haldane-like flux model built the same way as elsewhere in this project
# (phi=pi/6 throughout Sier_flux_kagome*.jl):
#   julia spectrum.jl 0                    # no flux
#   julia spectrum.jl 0.5235987755982988   # pi/6
#
# DOS via KPM (Chebyshev moments on the MPO Hamiltonian). No spectrum panel:
# at g=17 the Hamiltonian cannot be densified, let alone diagonalized, so the
# DOS is the only spectral quantity available. GPU-accelerated
# (dos_kpm_tn_gpu, adapts H_mpo to CuArray internally) -- the CPU path
# (KPM_tn) was measured too slow already at g=7/Nmom=1000 (the repeated
# MPO-MPO apply/truncate per Chebyshev order dominates). Requires a
# CUDA-capable GPU; run on Triton via scripts/dos/cluster/run_spectrum_*.sh.
# ============================================================

length(ARGS) >= 1 || error("Usage: julia spectrum.jl <phi>   (phi=0 for no flux)")
phi = parse(Float64, ARGS[1])

g = 17
T, c = ComplexF64, 1e-12
Nmom, nE = 3000, 500
Elo, Ehi = phi == 0 ? (-2.2, 3.2) : (-2.9, 2.9)
# Exact MPO bond dimension is bounded by d^(2*(L÷2)); anything beyond that
# allocates for ranks that cannot occur. At g=17 that bound (3^16) is far out
# of reach, so the cap is the binding one.
maxdim = min(3^(2 * (g ÷ 2)), 3000)

sites = siteinds("Qudit", g; dim=3)
N = 3^g

flux_tag = phi == 0 ? "noflux" : "flux"
phi_str = phi == 0 ? "0 (no flux)" : string(round(phi, digits=4))

println("Building Hamiltonian, g=$g (N=$N), phi=$phi_str...")
H_mpo = sierpinski_gasket_flux_mpo(sites, phi)

theme(:dracula)
outdir = resultsdir()
mkpath(outdir)

# --------------------------------------------------------
# DOS (KPM)
# --------------------------------------------------------
# CACHED TO DISK: mu, scale and center do not depend on nE, so a rerun at a
# different nE (e.g. to replot at higher resolution) reuses this instead of
# repeating the expensive KPM step. Reused only when the stored parameters
# match, so an edited g/phi/Nmom/window recomputes rather than silently
# reconstructing from the moments of a different calculation.
mom_params = (g=g, phi=phi, Nmom=Nmom, Elo=Elo, Ehi=Ehi,
              maxdim=maxdim, cutoff=c, T=string(T))
mom_file = joinpath(outdir, "kpm_moments_$(flux_tag)_g$(g)_Nmom$(Nmom).jld2")

μ, a, b, bond_dims =
    if isfile(mom_file) && JLD2.load(mom_file, "params") == mom_params
        println("Loading cached Chebyshev moments from $mom_file")
        JLD2.load(mom_file, "mu", "scale", "center", "bond_dims")
    else
        println("Computing $Nmom Chebyshev moments (KPM, GPU)...")
        # dos_kpm_tn_gpu, not KPM_tn_gpu: the total DOS only needs
        # Tr[T_n(H~)]/N, so each moment collapses to a scalar inside the
        # recursion. KPM_tn_gpu instead keeps all Nmom diagonal MPS and
        # moments_to_dense then builds an N x Nmom dense matrix
        # (3^17 x 3500 x 16 B ~ 7 PB here) purely to sum it over sites --
        # the same trace, via a matrix that does not fit in memory.
        result = dos_kpm_tn_gpu(
            sites, H_mpo;
            Emin=Elo, Emax=Ehi, Nmom=Nmom, xmax=maxdim, cutoff=c, T=T,
            trunc1=true, trunc2=true, alg="zipup",
        )
        jldsave(mom_file;
                mu=result[1], scale=result[2], center=result[3],
                bond_dims=result[4], params=mom_params)
        println("Saved moments to $mom_file")
        result
    end

# Real grid: T is ComplexF64 for the MPO/moment arithmetic, but the energy
# axis feeds reconstruct_dos and the plot's y-axis and must stay real.
Egrid = range(Elo, Ehi, length=nE)
dos = reconstruct_dos(μ, Egrid, a, b; T=Float64)

# Truncation check: if the bond dimension pins at maxdim early, the tail
# moments are being truncated away and the DOS is smoothed by the cutoff
# rather than by the Jackson kernel. Compare the two before trusting the
# resolution of any sharp feature.
println("Bond dim: max over all orders = $(maximum(bond_dims)), cap = $maxdim")
println("First order reaching the cap: ",
        something(findfirst(>=(maxdim), bond_dims), "never"))

# ------------------------------------------------------------------------
#   Save the DOS for replotting
# ------------------------------------------------------------------------
# dos/Egrid are cheap to recompute from the cached moments above, but saved
# anyway so the figure can be redrawn (styling, axes) without re-running
# reconstruct_dos or touching the GPU.
p_dos = plot(dos, Egrid;
    xlabel="DOS", ylabel="Energy", label=false, linewidth=2,
    title="DOS -- Sierpiński-kagome model, g=$g (φ=$phi_str)",
    ylims=(Elo, Ehi), size=(550, 800),)

dosfile = joinpath(outdir, "dos_$(flux_tag)_g$g.pdf")
savefig(p_dos, dosfile)
println("Saved $dosfile")
