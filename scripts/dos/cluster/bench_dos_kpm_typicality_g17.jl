using LinearAlgebra, ITensors, ITensorMPS
using CUDA, Adapt, Random
using JLD2

using FractalMPO

# ============================================================
# CPU vs GPU timing check for the typicality-KPM DOS at g=17, the real
# paper target (not the g=13 proxy used in the earlier local laptop
# benchmark). Run on Triton, one device per job -- see
# scripts/dos/cluster/bench_dos_kpm_typicality_g17_{gpu,cpu}.sh. The g=13 result
# found CPU slightly faster (bond dims only reached ~163 there), but
# g=17's much larger bond dimensions are expected (not yet measured) to
# favor the GPU -- this script measures that directly instead of
# extrapolating.
#
#   julia bench_dos_kpm_typicality_g17.jl gpu
#   julia bench_dos_kpm_typicality_g17.jl cpu
# ============================================================

length(ARGS) >= 1 && ARGS[1] in ("cpu", "gpu") || error("Usage: julia bench_dos_kpm_typicality_g17.jl <cpu|gpu>")
device = ARGS[1]

g = 17
phi = pi / 6
T = ComplexF64
Nmom = 1500
xmax = 800  # observed converged bond dim ~150 on one H200 sample; cutoff (not xmax) binds there, so this is a cost/memory cap with a ~5x margin, not expected to change results
cutoff = 1e-10

function _kpm_bounds(phi)
    isapprox(phi, 0; atol=1e-8) && return (-2.2, 3.2)
    isapprox(phi, pi / 6; atol=1e-8) && return (-2.9, 2.9)
    error("No hardcoded spectral bounds for phi=$phi (only phi=0 and phi=pi/6 are supported)")
end

Emin, Emax = _kpm_bounds(phi)

outdir = resultsdir()
mkpath(outdir)

sites = siteinds("Qudit", g; dim=3)
N = 3^g
println("Building flux Hamiltonian, g=$g (N=$N), phi=pi/6...")
H_mpo = sierpinski_gasket_flux_mpo(sites, phi)

if device == "cpu"
    println("\nRunning 1 CPU sample (Nmom=$Nmom, xmax=$xmax, cutoff=$cutoff, T=$T)...")
    t0 = time()
    mu, scale, center = dos_kpm_mps_typical(sites, H_mpo; Emin=Emin, Emax=Emax, Nmom=Nmom,
                                             nsamples=1, xmax=xmax, cutoff=cutoff, T=T,
                                             rng=Random.Xoshiro(1), log_every=100)
    t_elapsed = time() - t0
    println("\nCPU: $(round(t_elapsed; digits=1)) s")
    resultfile = joinpath(outdir, "bench_dos_kpm_typicality_g17_cpu.jld2")
    JLD2.jldsave(resultfile; g=g, phi=phi, Nmom=Nmom, xmax=xmax, cutoff=cutoff,
                 Emin=Emin, Emax=Emax, device=device, t_elapsed=t_elapsed,
                 mu=mu, scale=scale, center=center)
else
    CUDA.functional() || error("CUDA is not functional on this node")
    CUDA.allowscalar(false)
    # Tag the saved result by the ACTUAL GPU SLURM handed us, not by what
    # was requested -- gres floors like min-cuda-cc/min-vram (or even
    # --gpus=<type>) don't guarantee which card you land on, so this is
    # the only reliable record of what was actually benchmarked.
    gpu_name = replace(CUDA.name(CUDA.device()), " " => "_")
    println("\nRunning 1 GPU sample on $(CUDA.name(CUDA.device())) (Nmom=$Nmom, xmax=$xmax, cutoff=$cutoff, T=$T)...")
    t0 = time()
    mu, scale, center = dos_kpm_mps_typical_gpu(sites, H_mpo; Emin=Emin, Emax=Emax, Nmom=Nmom,
                                                 nsamples=1, xmax=xmax, cutoff=cutoff, T=T,
                                                 rng=Random.Xoshiro(1), log_every=100)
    t_elapsed = time() - t0
    println("\nGPU ($gpu_name): $(round(t_elapsed; digits=1)) s")
    resultfile = joinpath(outdir, "bench_dos_kpm_typicality_g17_gpu_$(gpu_name).jld2")
    JLD2.jldsave(resultfile; g=g, phi=phi, Nmom=Nmom, xmax=xmax, cutoff=cutoff,
                 Emin=Emin, Emax=Emax, device=device, gpu_name=gpu_name, t_elapsed=t_elapsed,
                 mu=mu, scale=scale, center=center)
end
println("Saved $resultfile")
