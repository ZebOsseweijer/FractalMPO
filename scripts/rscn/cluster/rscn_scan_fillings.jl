using LinearAlgebra, ITensors, ITensorMPS
using JLD2
using Printf
using Adapt

using FractalMPO
using FractalMPO: _gpu_gc!

# ============================================================
# Real-space (Kitaev) Chern marker at EXACT in-gap fillings, one slice of an
# array job:
#
#   julia rscn_scan_fillings.jl <fermi_levels.txt> <task> <ntasks>
#
# The analogue of rscn_scan.jl, but the fillings are not reconstructed from
# KPM moments: they are read from the exact-spectrum Fermi-level file written
# by plot_flux_spectrum_multiplicity.jl (e.g. data/Results/exact_spectrum/
# flux_spectrum_C3_g10_phi=pi6_fermi_levels.txt). Every "mid" row is a gap of
# the exact spectrum with a known width, so Nocc is a reachable SP2 target by
# construction (cf. the stall on KPM targets documented in safe_fillings.jl).
# The "grid" rows only map an energy grid onto those same gaps and the "end"
# rows are the empty/full band -- neither needs a solve; see
# rscn_scan_fillings_combine.jl.
#
# SPLITTING. The distinct fillings are reduced by PHS, nu(N-Nocc) = nu(Nocc)
# (same argument and caching as rscn_scan.jl), sorted by Nocc, and task k of
# ntasks takes every ntasks-th one starting at k. Striding rather than
# contiguous blocks spreads the cheap and expensive fillings over all tasks.
# task = 0 prints the assignment and exits without building H.
#
# CHECKPOINTING. One file per filling in data/Results/flux/rscn_fillings_g<g>/;
# a filling whose file exists is skipped, so a timed-out task is resubmitted
# as-is. RSCN_OVERWRITE=1 recomputes.
#
# The Hamiltonian is g and phi=pi/6 of sierpinski_gasket_flux_mpo, the same
# call flux_exact_spectrum_C3.jl diagonalized. g is inferred from the file
# (N = Nocc of the full-band row). The SP2 window is the file's two "end"
# energies, which bracket the exact spectrum by construction.
#
# env: RSCN_MAXDIM
#      RSCN_PREFIXES marker regions, ';'-separated prefixes, each comma-separated
#                    (default "3,1,3;3,3,1,1,3;3,1,3,1;3,1,3,1,2,1"). One SP2 solve
#                    per filling serves all of them; a region of g-length(prefix)
#                    free tensors has 3^(g-length) sites and is saved as nu_<sites>.
#      RSCN_TOL      SP2 idempotency tolerance, RELATIVE to Nocc
#      RSCN_OCC_TOL  SP2 occupation tolerance, RELATIVE to Nocc
#      RSCN_NITER    (300)
#      RSCN_PHS=0    solve both members of every PHS pair (a check on the mirror)
#      RSCN_GPU=0    run the MPO chain on the CPU instead of the GPU
#      RSCN_NOCC     comma-separated Nocc list, replaces the task's share
#      RSCN_BLAS     BLAS threads (SLURM_CPUS_PER_TASK, else Sys.CPU_THREADS)
# ============================================================

length(ARGS) >= 3 || error("Usage: julia rscn_scan_fillings.jl <fermi_levels.txt> <task> <ntasks>")
levelfile = ARGS[1]
isfile(levelfile) || error("No such file: $levelfile")
task   = parse(Int, ARGS[2])
ntasks = parse(Int, ARGS[3])
0 <= task <= ntasks || error("task=$task out of range 0:$ntasks")

# ------------------------------------------------------------
# Fermi-level file: kind  E_F  Nocc  filling  gap
# ------------------------------------------------------------
rows = [split(l) for l in eachline(levelfile) if !startswith(l, "#") && !isempty(strip(l))]
kind = String.(getindex.(rows, 1))
E_F  = parse.(Float64, getindex.(rows, 2))
Nocc = parse.(Int, getindex.(rows, 3))
gap  = parse.(Float64, getindex.(rows, 5))

iend = findall(==("end"), kind)
length(iend) == 2 || error("expected 2 'end' rows, found $(length(iend))")
N = maximum(Nocc[iend])
qdim = 3
g = round(Int, log(qdim, N))
qdim^g == N || error("N=$N from the full-band row is not a power of $qdim")
Emin, Emax = extrema(E_F[iend])

use_phs = get(ENV, "RSCN_PHS", "1") == "1"
imid = findall(==("mid"), kind)
# E_F and gap for each Nocc, and its PHS partner's, so a mirrored filling is
# still labelled by its own gap.
level_of = Dict(Nocc[i] => (E_F[i], gap[i]) for i in imid)
todo = sort(unique(use_phs ? min.(Nocc[imid], N .- Nocc[imid]) : Nocc[imid]))
filter!(n -> 0 < n < N, todo)
# RSCN_NOCC="n1,n2,..." solves exactly these fillings instead of this task's
# share of the file (used by the CPU rerun job for fillings the GPU failed).
if haskey(ENV, "RSCN_NOCC")
    mine = parse.(Int, split(ENV["RSCN_NOCC"], ","))
    for n in mine
        haskey(level_of, n) || error("Nocc=$n is not a gap ('mid' row) of $levelfile")
    end
else
    mine = task == 0 ? Int[] : todo[task:ntasks:end]
end

phi    = pi / 6
prefixes = [parse.(Int, split(p, ",")) for p in split(get(ENV, "RSCN_PREFIXES", "3,1,3;3,3,1,1,3;3,1,3,1;3,1,3,1,2,1"), ";")]
all(p -> 1 <= length(p) < g && all(in(1:qdim), p), prefixes) || error("bad prefix in RSCN_PREFIXES for g=$g")
nsites = [qdim^(g - length(p)) for p in prefixes]
allunique(nsites) || error("prefix region sizes $nsites are not distinct, nu_<sites> keys would collide")
maxdim = parse(Int, get(ENV, "RSCN_MAXDIM", "1200"))
tol_rel = parse(Float64, get(ENV, "RSCN_TOL", "1e-8"))
occ_rel = parse(Float64, get(ENV, "RSCN_OCC_TOL", "1e-6"))
niter  = parse(Int, get(ENV, "RSCN_NITER", "300"))
use_gpu = get(ENV, "RSCN_GPU", "1") == "1"
overwrite = get(ENV, "RSCN_OVERWRITE", "0") == "1"
BLAS.set_num_threads(parse(Int, get(ENV, "RSCN_BLAS", get(ENV, "SLURM_CPUS_PER_TASK", string(Sys.CPU_THREADS)))))

sp2_cutoff = 1e-13
h_cutoff   = 1e-13
c          = 1e-13

# Own directory: the old rscn_fillings_g<g> checkpoints hold one prefix, [3,3,1,1], under the key nu.
outdir = resultsdir("flux", "rscn_fillings_prefixes_g$(g)")
outfile(n) = joinpath(outdir, "nocc$(n).jld2")

println("RSCN at exact fillings, g=$g (N=$N), phi=$phi")
println("  levels: $levelfile")
println("  $(length(imid)) gaps -> $(length(todo)) fillings to solve ($(use_phs ? "PHS-reduced" : "no PHS reduction"))")
println("  task $task/$ntasks: $(length(mine)) fillings")
println("  SP2 window ($Emin, $Emax), niter=$niter, tol relative to Nocc: idem=$tol_rel occ=$occ_rel")
println("  maxdim=$maxdim, cutoffs: H=$h_cutoff sp2=$sp2_cutoff marker=$c (F64)")
println("  marker regions: ", join(("nu_$(n)=$(p)" for (n, p) in zip(nsites, prefixes)), "  "), ", device=$(use_gpu ? "GPU" : "CPU"), BLAS threads=$(BLAS.get_num_threads())")

if task == 0
    for k in 1:ntasks
        ns = todo[k:ntasks:end]
        println("  task $k: ", join(ns, " "))
    end
    exit(0)
end
flush(stdout)

mkpath(outdir)
sites = siteinds("Qudit", g; dim=qdim)
H_mpo = sierpinski_gasket_flux_mpo(sites, phi; cutoff=h_cutoff)
if use_gpu
    using CUDA
    CUDA.functional() || error("CUDA is not functional (RSCN_GPU=0 runs on the CPU)")
    # adapt, not cu: keeps ComplexF64 (see to_device_like in TNhelper.jl).
    H_mpo = adapt(CuArray, H_mpo)
end
println("H built, bonddims=$(bonddims(H_mpo))")

failed = Int[]
for (j, n) in enumerate(mine)
    if isfile(outfile(n)) && !overwrite
        println("[$j/$(length(mine))] Nocc=$n: exists, skipped")
        continue
    end
    E, w = level_of[n]
    @printf("\n[%d/%d] Nocc=%d / %d (filling %.6f), E_F=%+.6f, gap=%.3e\n",
            j, length(mine), n, N, n / N, E, w)
    flush(stdout)

    # A failure (e.g. the cuSOLVER limit at large chi) skips this filling
    # instead of the rest of the task; it stays missing for the CPU rerun.
    try
        t0 = time()
        P = fermi_projector_sp2(sites, H_mpo; Nocc=n, Emin=Emin, Emax=Emax,
                                niter=niter, maxdim=maxdim, cutoff=sp2_cutoff, verbose=true,
                                tol=tol_rel, occ_tol=occ_rel)
        sp2_secs = time() - t0

        # fermi_projector_sp2 returns only P; re-measure what it converged to so
        # a non-converged filling is visible in the saved data, not just the log.
        trP  = real(trace_mpo(P, ComplexF64))
        idem = real(trace_mpo(apply(P, P; alg="zipup", cutoff=sp2_cutoff, maxdim=maxdim), ComplexF64)) - trP
        chi  = maximum(linkdims(P))
        converged = abs(trP - n) < occ_rel * n && abs(idem) < tol_rel * n

        @printf("  Tr(P)-Nocc=%+.2e  Tr(P^2)-Tr(P)=%+.2e  chi=%d%s  (SP2 %.1fs)%s\n",
                trP - n, idem, chi, chi >= maxdim ? "(SAT)" : "", sp2_secs,
                converged ? "" : "  NOT CONVERGED")
        flush(stdout)

        # One marker per region, all on the same P. A marker failure gives NaN for
        # that region only, so the SP2 solve is not lost.
        markers = Dict{Symbol,Any}()
        for (ns, prefix) in zip(nsites, prefixes)
            nu = zABC = zACB = herm_dev = NaN
            t1 = time()
            try
                res = real_space_chern_marker(sites, P, prefix; T=ComplexF64, maxdim=maxdim, cutoff=c)
                nu = real(res.nu)
                zABC, zACB = res.ABC, res.ACB
                # Two orderings are complex conjugates for Hermitian P and real A,B,C.
                herm_dev = abs(zABC - conj(zACB))
            catch err
                err isa InterruptException && rethrow()
                println("  marker FAILED for $prefix: ", sprint(showerror, err))
            end
            marker_secs = time() - t1
            @printf("  nu_%d=%+.6f  prefix=%s  |zABC-conj(zACB)|=%.1e  (marker %.1fs)\n",
                    ns, nu, join(prefix, ","), herm_dev, marker_secs)
            flush(stdout)
            markers[Symbol("nu_$ns")] = nu
            markers[Symbol("zABC_$ns")] = zABC
            markers[Symbol("zACB_$ns")] = zACB
            markers[Symbol("herm_dev_$ns")] = herm_dev
            markers[Symbol("marker_secs_$ns")] = marker_secs
        end

        Emir, wmir = get(level_of, N - n, (NaN, NaN))
        jldsave(outfile(n);
                Nocc=n, N, E_F=E, gap=w, E_F_mirror=Emir, gap_mirror=wmir,
                markers...,
                trP, idem, chi, converged, sp2_secs,
                params=(; g, phi, Emin, Emax, prefixes, nsites, maxdim, niter, tol_rel, occ_rel,
                          sp2_cutoff, h_cutoff, c, use_phs, use_gpu,
                          levelfile=basename(levelfile)))
    catch err
        err isa InterruptException && rethrow()
        println("  FAILED Nocc=$n: ", sprint(showerror, err)); flush(stdout)
        push!(failed, n)
    end

    use_gpu && _gpu_gc!()
    GC.gc()
end

println("\ntask $task done, $(length(failed)) failed", isempty(failed) ? "" : ": " * join(failed, " "))
isempty(failed) || exit(1)
