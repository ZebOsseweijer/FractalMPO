# SP2 projector P0 at a given filling, cached exactly as rscn_hybrid_window_mpo.jl does,
# so that script (and anything else reading the cache) loads it instead of recomputing.
# Lets the purification run before / alongside the window eigenvectors it will be combined with.
#
#   julia sp2_p0_cache.jl <g> <Nocc>
# env: RSCN_MAXDIM (1200), RSCN_TOL (1e-8), RSCN_OCC_TOL (1e-6), RSCN_NITER (300),
#      RSCN_GPU (1), RSCN_EMIN/RSCN_EMAX (default: Gershgorin bound of sparse H)
using LinearAlgebra, SparseArrays, ITensors, ITensorMPS, JLD2, Printf, Adapt
using FractalMPO
BLAS.set_num_threads(parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", string(Sys.CPU_THREADS))))
say(x) = (println(x); flush(stdout))

length(ARGS) == 2 || error("Usage: julia sp2_p0_cache.jl <g> <Nocc>")
g, n0 = parse(Int, ARGS[1]), parse(Int, ARGS[2])
phi = pi / 6
maxdim  = parse(Int, get(ENV, "RSCN_MAXDIM", "1200"))
tol_rel = parse(Float64, get(ENV, "RSCN_TOL", "1e-8"))
occ_rel = parse(Float64, get(ENV, "RSCN_OCC_TOL", "1e-6"))
niter   = parse(Int, get(ENV, "RSCN_NITER", "300"))
use_gpu = get(ENV, "RSCN_GPU", "1") == "1"
sp2_cutoff = 1e-13; h_cutoff = 1e-13
if use_gpu
    using CUDA
    CUDA.functional() || error("CUDA is not functional (RSCN_GPU=0 runs on the CPU)")
end
todev(x) = use_gpu ? adapt(CuArray, x) : x

resdir = resultsdir("exact_spectrum")
mkpath(resdir)
p0file = joinpath(resdir, @sprintf("P0_sp2_g%d_Nocc%d_maxdim%d_tol%g_occ%g.jld2", g, n0, maxdim, tol_rel, occ_rel))
isfile(p0file) && (say("already cached: $p0file"); exit(0))

sites = siteinds("Qudit", g; dim=3)
H_cpu = sierpinski_gasket_flux_mpo(sites, phi; cutoff=h_cutoff)
if haskey(ENV, "RSCN_EMIN")
    Emin, Emax = parse(Float64, ENV["RSCN_EMIN"]), parse(Float64, ENV["RSCN_EMAX"])
else
    Hs = sparse_hamiltonian_from_mpo(sites, H_cpu)
    Emax = maximum(sum(abs, Hs; dims=2)); Emin = -Emax; Hs = nothing
end
say(@sprintf("SP2 at Nocc=%d, window (%.4f, %.4f), maxdim=%d, tol idem=%g occ=%g, %s",
             n0, Emin, Emax, maxdim, tol_rel, occ_rel, use_gpu ? "GPU" : "CPU"))
t = time()
P = fermi_projector_sp2(sites, todev(H_cpu); Nocc=n0, Emin, Emax, niter, maxdim, cutoff=sp2_cutoff,
                        verbose=true, tol=tol_rel, occ_tol=occ_rel)
trP0  = real(trace_mpo(P, ComplexF64))
idem0 = real(trace_mpo(apply(P, P; alg="zipup", cutoff=sp2_cutoff, maxdim=maxdim), ComplexF64)) - trP0
P0 = use_gpu ? adapt(Array, P) : P; P = nothing
t_sp2 = time() - t
jldsave(p0file; P=P0, sites, trP=trP0, idem=idem0, t_sp2,
        sp2_params=(; Emin, Emax, maxdim, niter, tol_rel, occ_rel, sp2_cutoff))
say(@sprintf("SP2 %.0fs: Tr(P)-n0=%+.2e  Tr(P^2)-Tr(P)=%+.2e  chi=%d%s  (saved %s)", t_sp2, trP0 - n0, idem0,
             maxlinkdim(P0), maxlinkdim(P0) >= maxdim ? " (SAT)" : "", p0file))
say("  P0 link dims: $(linkdims(P0))")
