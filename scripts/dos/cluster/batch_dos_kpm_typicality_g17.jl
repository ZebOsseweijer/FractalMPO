using LinearAlgebra, ITensors, ITensorMPS
using CUDA, Adapt, Random
using JLD2

using FractalMPO

# ============================================================
# Typicality-KPM (stochastic-trace, MPS-state propagation) DOS, g=17
# (N=3^17), flux (phi=pi/6) OR no-flux (phi=0) Sierpinski-Kagome model.
# One batch of `nsamples_per_batch` Haar-typical samples out of a
# planned 100-batch, 2000-sample total per flux_tag (see
# combine_dos_kpm_typicality_g17.jl for the final PHS-symmetrized
# combination). GPU chosen over CPU for this generation: a local
# benchmark at the smaller g=13 proxy scale found CPU slightly faster
# (bond dims only reach ~163 there), but g=17's much larger tensors
# favor the GPU (confirmed: H200 ~360.5s/sample, A100 ~450s/sample vs.
# CPU not finishing even 100 steps in a comparable window).
#
# Emin/Emax are hardcoded per flux_tag (not re-estimated per run) since
# they are generation-independent for this model and re-estimation uses
# the unseeded global RNG, which would not reproduce identically across
# the 100 independent batch jobs -- every batch (for a given flux_tag)
# must share the same rescaling for their moments to be combinable.
#
# Samples are drawn and saved ONE AT A TIME (not via a single
# nsamples=20 call) and checkpointed to disk after every sample, with a
# resume check at start-up. This is deliberate: this script is meant to
# run unattended for days -- without checkpointing, a job killed by
# walltime (or a transient node fault) partway through a batch would
# lose all 20 samples instead of just the one in flight, and a
# resubmission of the same batch_idx would redo work that had already
# finished. Each sample gets its own deterministic seed
# (global_sample_idx = (batch_idx-1)*20 + r, unique across the whole
# 2000-sample run for that flux_tag), independent of how many samples
# were already completed at start-up.
#
# Results for the two flux_tags are kept in separate subfolders
# (data/Results/flux/, data/Results/noflux/) since they are otherwise identical
# in every other parameter -- keeps file listings/globs unambiguous and
# matches this repo's flux_tag convention (see spectrum.jl).
#
#   julia batch_dos_kpm_typicality_g17.jl <batch_idx> <flux_tag>
#     batch_idx: 1-100
#     flux_tag:  "flux" (phi=pi/6) or "noflux" (phi=0)
# ============================================================

length(ARGS) >= 2 || error("Usage: julia batch_dos_kpm_typicality_g17.jl <batch_idx> <flux_tag>  (flux_tag: flux|noflux)")
batch_idx = parse(Int, ARGS[1])
@assert 1 <= batch_idx <= 100 "batch_idx must be in 1:100, got $batch_idx"
flux_tag = ARGS[2]
@assert flux_tag in ("flux", "noflux") "flux_tag must be \"flux\" or \"noflux\", got \"$flux_tag\""

g = 17
phi = flux_tag == "flux" ? pi / 6 : 0.0
T = ComplexF64
Nmom = 1500
xmax = 800  # observed converged bond dim ~160 (flux); cutoff (not xmax) binds there, so this is a cost/memory cap with margin, not expected to change results
cutoff = 1e-10
nsamples_per_batch = 20
nbatches = 100

function _kpm_bounds(phi)
    isapprox(phi, 0; atol=1e-8) && return (-2.2, 3.2)
    isapprox(phi, pi / 6; atol=1e-8) && return (-2.9, 2.9)
    error("No hardcoded spectral bounds for phi=$phi (only phi=0 and phi=pi/6 are supported)")
end

Emin, Emax = _kpm_bounds(phi)

outdir = resultsdir(flux_tag)
mkpath(outdir)

resultfile = joinpath(outdir, "kpm_typicality_g$(g)_Nmom$(Nmom)_batch$(batch_idx)_of$(nbatches).jld2")

# ---- resume check ----
mu_samples = zeros(Float64, nsamples_per_batch, Nmom)
n_done = 0
local scale, center
have_scale_center = false

if isfile(resultfile)
    d = JLD2.load(resultfile)
    # Files without single_rescale predate the double-rescale fix in
    # dos_kpm_mps_typical: their moments live on a different axis, so
    # resuming would mix incompatible samples. Refuse rather than overwrite
    # finished legacy data.
    get(d, "single_rescale", false) ||
        error("$resultfile holds legacy (double-rescaled) moments -- move it aside before rerunning this batch")
    if d["g"] == g && d["batch_idx"] == batch_idx && isapprox(d["Emin"], Emin; atol=1e-12) && isapprox(d["Emax"], Emax; atol=1e-12)
        n_done = d["n_completed"]
        mu_samples[1:n_done, :] .= d["mu_samples"]
        scale, center = d["scale"], d["center"]
        have_scale_center = true
        println("Resuming batch $batch_idx ($flux_tag): $n_done/$nsamples_per_batch samples already completed.")
    else
        @warn "Existing result file $resultfile has mismatched params -- overwriting from scratch." maxlog=1
    end
end

if n_done >= nsamples_per_batch
    println("Batch $batch_idx/$nbatches ($flux_tag) already complete ($n_done/$nsamples_per_batch samples). Nothing to do.")
    exit(0)
end

sites = siteinds("Qudit", g; dim=3)
N = 3^g
println("Building Hamiltonian, g=$g (N=$N), $flux_tag (phi=$phi), batch $batch_idx/$nbatches...")
H_mpo = sierpinski_gasket_flux_mpo(sites, phi)

_, scale_check, center_check = rescale_mpo(sites, H_mpo; Emin=Emin, Emax=Emax, T=T)
if have_scale_center
    @assert scale_check == scale && center_check == center "rescaling drifted between resumed runs"
else
    scale, center = scale_check, center_check
end
println("Emin=$Emin, Emax=$Emax, scale=$scale, center=$center")

CUDA.functional() || error("CUDA is not functional -- this batch script requires a GPU node")
CUDA.allowscalar(false)

t_start = time()
for r in (n_done+1):nsamples_per_batch
    global_sample_idx = (batch_idx - 1) * nsamples_per_batch + r
    rng = Random.Xoshiro(global_sample_idx)

    t0 = time()
    mu_r, scale_r, center_r = dos_kpm_mps_typical_gpu(sites, H_mpo; Emin=Emin, Emax=Emax, Nmom=Nmom,
                                                       nsamples=1, xmax=xmax, cutoff=cutoff, T=T,
                                                       rng=rng, log_every=100)
    @assert scale_r == scale && center_r == center "rescaling drifted from the hardcoded-bounds expectation"

    mu_samples[r, :] = mu_r
    elapsed_sample = time() - t0

    # Checkpoint after every sample.
    JLD2.jldsave(resultfile; g=g, phi=phi, flux_tag=flux_tag, Nmom=Nmom, xmax=xmax, cutoff=cutoff,
                 batch_idx=batch_idx, nbatches=nbatches, nsamples=nsamples_per_batch,
                 n_completed=r, Emin=Emin, Emax=Emax, scale=scale, center=center,
                 single_rescale=true,
                 mu=vec(sum(mu_samples[1:r, :]; dims=1) ./ r), mu_samples=mu_samples[1:r, :])

    println("Batch $batch_idx/$nbatches ($flux_tag), sample $r/$nsamples_per_batch done: " *
            "$(round(elapsed_sample; digits=1)) s (total elapsed $(round(time()-t_start; digits=1)) s), " *
            "mu_r[end]=$(mu_r[end])")
    flush(stdout)
end

println("Batch $batch_idx/$nbatches ($flux_tag) fully complete: $(round(time()-t_start; digits=1)) s")
println("Saved $resultfile")
