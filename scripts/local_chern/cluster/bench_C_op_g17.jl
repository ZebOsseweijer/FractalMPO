using LinearAlgebra, ITensors, ITensorMPS
using CUDA, Adapt
using JLD2

using FractalMPO
using FractalMPO: _gpu_gc!

# ============================================================
# Bond-dimension / cost benchmark for the local Chern marker operator C_op
# at g=17 (flux model, phi=pi/6) on the GPU: is building C_op feasible at the
# paper's system size, and what bond dimensions do P and C actually reach?
#
#   julia bench_C_op_g17.jl [Nocc] [maxdim] [Λ]
#
# Default filling is 1/3, the trivial gap at g=6 (Nocc=243: gap 0.225 above
# the last occupied level), exact at g=17 (Nocc = 3^16 = 43046721). The
# earlier default 318/729 (gap with edge modes) failed in SP2 with a qr SVD
# non-convergence at χ=745 (job 20387435), suspected to be because that
# filling is not in a gap at g=17. Pass 56332746 to rerun it.
#
# Only possible since chern_marker_operator builds sin/cos(X/Λ) as exact
# bond-dim-2 MPOs (trig_ops / additive_trig_mpo): the old dense route
# materialised a 3^17 x 3^17 matrix.
#
# Results are saved after EACH stage (projector, then C_op), so a time-out
# or OOM in the C_op build still leaves the projector's bond dimensions.
# A bond at the maxdim cap means the recorded value is the cap, not the
# natural bond dimension -- flagged in the output.
# ============================================================

g = 17
phi = pi / 6
Nocc = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 3^(g - 1)
maxdim = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 3000     # as rscn_scan.jl
Λ = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 5.0
# chern_marker_operator reads the global T (identity / Q = I - P); positions
# in Float64, as in the g=6 validation runs.
T = Float64
sp2_cutoff, c = 1e-13, 1e-10                                  # as rscn_scan.jl
Emin, Emax = -4.0, 4.0                                        # as local_chern.jl

CUDA.functional() || error("CUDA is not functional on this node")
CUDA.allowscalar(false)
gpu_name = replace(CUDA.name(CUDA.device()), " " => "_")

sites = siteinds("Qudit", g; dim=3)
N = 3^g
0 < Nocc < N || error("Nocc=$Nocc must be in 1:$(N-1)")

outdir = resultsdir()
mkpath(outdir)
resultfile = joinpath(outdir, "bench_C_op_g$(g)_Nocc$(Nocc)_maxdim$(maxdim)_$(gpu_name).jld2")

GiB(x) = round(x / 2^30, digits=2)
mem = Dict{String,Float64}()
function record_mem!(stage)
    mem[stage] = CUDA.used_memory()
    println("  [$stage] GPU pool used = $(GiB(CUDA.used_memory())) GiB, cached = $(GiB(CUDA.cached_memory())) GiB, " *
            "device total = $(GiB(CUDA.total_memory())) GiB")
    flush(stdout)
end
saturated(bd) = maximum(bd) >= maxdim
report(name, bd) = println("$name bond dims: $bd\n  max=$(maximum(bd))" *
                           (saturated(bd) ? "  ** HITS maxdim=$maxdim cap: natural bond dim is larger **" : ""))

params = (g=g, phi=phi, Nocc=Nocc, filling=Nocc / N, maxdim=maxdim, Λ=Λ, T=string(T),
          sp2_cutoff=sp2_cutoff, cutoff=c, Emin=Emin, Emax=Emax, gpu_name=gpu_name)
println("bench_C_op: ", params)
flush(stdout)

println("\nBuilding flux Hamiltonian, g=$g (N=$N)...")
H_mpo = adapt(CuArray, sierpinski_gasket_flux_mpo(sites, phi))
record_mem!("H")

println("\nBuilding SP2 projector (Nocc=$Nocc, filling=$(Nocc / N))...")
t_P = @elapsed P = fermi_projector_sp2(
    sites, H_mpo;
    Nocc=Nocc, Emin=Emin, Emax=Emax,
    niter=300, maxdim=maxdim, cutoff=sp2_cutoff, verbose=true,
)
bd_P = bonddims(P)
println("SP2 projector: $(round(t_P, digits=1)) s")
report("P", bd_P)
record_mem!("P")

# Q exactly as inside chern_marker_operator, only to record its bond dims.
Id = identity_mpo_like(sites, P; T=T)
Q = add(Id, -one(T) * P; alg="densitymatrix")
truncate!(Q; maxdim=maxdim, cutoff=c)
bd_Q = bonddims(Q)
report("Q", bd_Q)
Q = nothing; Id = nothing
_gpu_gc!()

jldsave(resultfile; params=params, t_P=t_P, bd_P=bd_P, bd_Q=bd_Q, mem=mem, stage="P")
println("Saved projector stage to $resultfile")
flush(stdout)

X_mpo = position_mpo(sites, :x; T=T)
Y_mpo = position_mpo(sites, :y; T=T)

println("\nBuilding Chern-marker operator (Λ=$Λ)...")
t_C = @elapsed C_op = chern_marker_operator(sites, P, X_mpo, Y_mpo; maxdim=maxdim, cutoff=c, Λ=Λ, T=T)
bd_C = bonddims(C_op)
println("chern_marker_operator: $(round(t_C, digits=1)) s")
report("C", bd_C)
record_mem!("C")

jldsave(resultfile; params=params, t_P=t_P, t_C=t_C, bd_P=bd_P, bd_Q=bd_Q, bd_C=bd_C, mem=mem, stage="C")
println("\nSaved $resultfile")
