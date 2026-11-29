using LinearAlgebra, ITensors, ITensorMPS
using Printf, JLD2

using FractalMPO

# ============================================================
# TN KPM moments μ_n(k) = <ψ_k|T_n(H̃)|ψ_k> for the paper k-space figure (g=10, flux pi/6).
#
#   bz_n<n>      : global plane wave, Γ–K–M–Γ of the triangular BZ with lattice
#                  constant L_n = (2^(n+1) − 1) a (side of a gen-n sub-gasket), n = 0..4
#   blk_<prefix> : plane wave masked to a prefix block (block_planewave_mps), k = (kx, 0),
#                  kx ∈ [−2π/a, 2π/a] (one period along x)
#
# One file per k under data/Results/local_kspace/paper_g10/moments/<label>/; existing
# files are skipped, so any number of workers can share the task list (task i is done
# by worker mod(i-1, ntasks)).
#
#   julia scripts/local_kspace/cluster/paper_kspace_moments_g10.jl <worker> <ntasks> [label_filter]
#   USE_GPU=1 ...                    # KPM_mps_gpu, ComplexF64
#   PILOT=1 ...                      # only k index 33 of every label (pipeline test)
# ============================================================

g = 10
a = 2.0^(-g)
phi = pi / 6
Emin, Emax = -3.0, 3.0           # KPM scale 3.01508, same as the LDOS maps
cutoff = 1e-12
Nmom_bz, Nk_bz = 1024, 200       # FWHM ≈ 9e-3 over the full band
Nmom_blk = 2048                  # FWHM ≈ 4.6e-3 on E_F ± 0.25
regions = [("bulk", [1, 2, 2, 1, 3]), ("outer", [3, 2, 3, 2]),
           ("inner", [1, 3, 2, 3]), ("smallhole", [1, 3, 3, 2, 1])]
# k resolution of a block of side ~2^(s+1) a is 2π/(2^(s+1) a): 2× oversampled over the 4π/a period
nk_block(w) = 2^(g - length(w) + 2) + 1

worker = parse(Int, get(ARGS, 1, "0"))
ntasks = parse(Int, get(ARGS, 2, "1"))
filt = get(ARGS, 3, "")
use_gpu = get(ENV, "USE_GPU", "0") == "1"
pilot = get(ENV, "PILOT", "0") == "1"

# ------------------------------------------
#   task list (deterministic, identical on every worker)
# ------------------------------------------
hs = gasket_high_symmetry_points(g)          # lattice constant a
tasks = []
for n in 0:4
    f = 1 / (2^(n + 1) - 1)                  # a / L_n
    ks, s, ticks = kpath([hs.Γ, f .* hs.K, f .* hs.M, hs.Γ], Nk_bz)
    for (i, k) in enumerate(ks)
        push!(tasks, (label="bz_n$n", i=i, k=k, word=Int[], Nmom=Nmom_bz))
    end
end
for (name, w) in regions
    for (i, kx) in enumerate(range(-2π / a, 2π / a; length=nk_block(w)))
        push!(tasks, (label="blk_$(join(w))", i=i, k=[kx, 0.0], word=w, Nmom=Nmom_blk))
    end
end
if pilot
    tasks = [t for t in tasks if t.i == 33]
end
isempty(filt) || (tasks = [t for t in tasks if occursin(filt, t.label)])

root = joinpath(resultsdir("local_kspace"), "paper_g10", "moments")
mine = [t for (j, t) in enumerate(tasks) if mod(j - 1, ntasks) == worker]
@printf("worker %d/%d: %d of %d tasks, GPU %s\n", worker, ntasks, length(mine), length(tasks), use_gpu)
flush(stdout)

sites = siteinds("Qudit", g; dim=3)
H = sierpinski_gasket_flux_mpo(sites, phi)
kpm = use_gpu ? KPM_mps_gpu : KPM_mps

for t in mine
    dir = joinpath(root, t.label)
    mkpath(dir)

    file = joinpath(dir, @sprintf("k%04d.jld2", t.i))
    isfile(file) && continue

    ψ = isempty(t.word) ? planewave_mps(sites, t.k) : block_planewave_mps(sites, t.k, t.word)
    
    t0 = time()
    μ, sc, ce = kpm(sites, H, ψ; Nmom=t.Nmom, Emin=Emin, Emax=Emax, T=ComplexF64, cutoff=cutoff, log_every=0)
    dt = time() - t0
    
    μr = real.(Array(μ))
    
    @assert abs(μr[1] - 1) < 1e-10
    
    jldsave(file * ".tmp"; label=t.label, i=t.i, k=t.k, word=t.word, μ=μr, μ_imag=maximum(abs ∘ imag, Array(μ)),
            scale=real(sc), center=real(ce), Nmom=t.Nmom, cutoff, g, phi, time=dt, gpu=use_gpu)
    mv(file * ".tmp", file; force=true)
    
    @printf("%-12s k%04d  %.0f s\n", t.label, t.i, dt)
    flush(stdout)
end
println("done")
