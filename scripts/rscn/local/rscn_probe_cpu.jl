using LinearAlgebra, ITensors, ITensorMPS
using JLD2
using Printf
using Dates

using FractalMPO
using Adapt

# ============================================================
# ONE g=17 Fermi projector on the CPU, as a local probe.
#
#   julia --threads=auto scripts/rscn/local/rscn_probe_cpu.jl <combined_dos.jld2>
#
# This is NOT a scan and produces no figure. It answers the questions
# rscn_scan.jl's small-g validation cannot:
#
#   * does ComplexF32 survive a real g=17 SP2 at all?
#   * does the occupation tolerance (cutoff*N, ~13 states at g=17) get met,
#     or does SP2 stall against it?
#   * how fast does the bond dimension actually grow, i.e. is maxdim=3000
#     a binding constraint or slack?
#
# It deliberately reads g, phi, the window and the rescale parameters from
# the DOS file, exactly as rscn_scan.jl does, so the filling it solves for is
# the same one the scan would solve at that grid point. Nothing here may
# reintroduce a hardcoded copy of them.
#
# CPU ONLY -- the Hamiltonian is never moved to the GPU. On 16 cores one
# `apply` at maxdim=3000 is a chain of ~17 dense decompositions of order
# (maxdim*d)^2, so the default maxdim below is much smaller than the scan's.
# Raise it with RSCN_MAXDIM once you know the path works.
#
# Environment:
#   RSCN_PREC    F32 | F64        (default F32 -- the thing under test)
#   RSCN_MAXDIM  bond dimension   (default 512)
#   RSCN_NE      grid size        (default 9, matching the production scan)
#   RSCN_IDX     which grid point (default 3; 0 lists them and exits)
#   RSCN_MARKER  1 | 0            (default 0 -- projector only)
#   RSCN_NITER   SP2 iterations   (default 300)
#   RSCN_BLAS    BLAS threads     (default Sys.CPU_THREADS)
#
# THREADS: the work here is dense LAPACK inside `apply`, which is threaded by
# BLAS, not by Julia. Julia threads are wanted only so the heartbeat below has
# somewhere to run. Those are two separate pools and oversubscribing them
# fights for the same cores, so ask for a few Julia threads and give BLAS the
# rest:
#
#   julia --project=. --threads=4 ... rscn_probe_cpu.jl <dosfile>
#
# with RSCN_BLAS left unset so BLAS takes the full core count.
# ============================================================

length(ARGS) >= 1 || error("Usage: julia rscn_probe_cpu.jl <combined_dos.jld2>")
dosfile = ARGS[1]
isfile(dosfile) || error("No such file: $dosfile")

PREC = uppercase(get(ENV, "RSCN_PREC", "F32"))
PREC in ("F32", "F64") || error("RSCN_PREC must be F32 or F64, got $PREC")
CT, RT = PREC == "F32" ? (ComplexF32, Float32) : (ComplexF64, Float64)

maxdim    = parse(Int, get(ENV, "RSCN_MAXDIM", "512"))
nE        = parse(Int, get(ENV, "RSCN_NE", "9"))
idx       = parse(Int, get(ENV, "RSCN_IDX", "3"))
do_marker = get(ENV, "RSCN_MARKER", "0") == "1"
niter     = parse(Int, get(ENV, "RSCN_NITER", "300"))

# Set explicitly rather than trusting the default: Julia's BLAS thread count
# is not tied to --threads, and a low inherited value would leave most of the
# machine idle during the decompositions that dominate this run.
BLAS.set_num_threads(parse(Int, get(ENV, "RSCN_BLAS", string(Sys.CPU_THREADS))))

# ----------------------------------------------------------------
# Progress plumbing
# ----------------------------------------------------------------
# fermi_projector_sp2 prints one line per iteration, but a single `apply` at
# a large maxdim can run for many minutes with nothing on stdout in between.
# A heartbeat on its own thread keeps the run visibly alive and, more
# usefully, shows RSS climbing so an impending OOM is obvious before it
# happens rather than after. It needs a spare thread: with -t1 the spawned
# task cannot preempt a blocking BLAS call, so it is skipped.
const T0 = time()
el() = Dates.canonicalize(Dates.CompoundPeriod(Dates.Second(round(Int, time() - T0))))
rss_gb() = Sys.maxrss() / 2^30

say(msg) = (@printf("[%7.1fs | %5.1f GB] %s\n", time() - T0, rss_gb(), msg); flush(stdout))

const HEARTBEAT = Ref(true)
function start_heartbeat(period = 30)
    if Threads.nthreads() < 2
        say("only 1 thread available -- heartbeat disabled (rerun with --threads=auto for it)")
        return nothing
    end
    Threads.@spawn begin
        while HEARTBEAT[]
            sleep(period)
            HEARTBEAT[] && say("... still working (elapsed $(el()))")
        end
    end
end

# ----------------------------------------------------------------
# Moments / spectral window from the combined typicality run
# ----------------------------------------------------------------
d = JLD2.load(dosfile)
g              = d["g"]
phi            = d["phi"]
flux_tag       = d["flux_tag"]
Nmom           = d["Nmom"]
nsamples_total = d["nsamples_total"]
Elo, Ehi       = d["Emin"], d["Emax"]
μ              = d["mu_final"]
single         = get(d, "single_rescale", false)
a, b = single ? (real(d["scale"]), real(d["center"])) : double_rescale_params(d["scale"], d["center"])

# rscn_scan.jl is flux-only because it mirrors nu(Nocc) = nu(N-Nocc) across
# half filling, which needs the PHS symmetrization that combine applies only to
# the flux moments. This probe solves ONE point and mirrors nothing, so that
# restriction does not apply to it: a noflux file is a legitimate control run
# (phi=0, time-reversal symmetric, nu expected 0). Everything below takes phi,
# the window and the moments from the file, so the two tags never mix.
flux_tag in ("flux", "noflux") ||
    error("unknown flux_tag=\"$flux_tag\" (expected \"flux\" or \"noflux\")")

qdim = 3
N = qdim^g
Ls = 6
g - Ls >= 2 || error("g=$g too small for prefix [3,3,...] with region depth Ls=$Ls")
prefix = vcat([3, 3], fill(1, g - Ls - 2))

# Same precision-derived settings as rscn_scan.jl. Kept in sync by hand;
# if you change them there, change them here, or the probe stops being a
# probe of the production path.
# All three truncation thresholds, stated explicitly rather than inherited.
# The F64 defaults are 1e-15: within ~5x of eps(Float64)=2.2e-16, i.e. as close
# to "no truncation at all" as double precision allows. Nothing is discarded
# except what is numerically zero, so chi is left to grow to whatever the
# problem actually requires -- which is the point, but see the maxdim warning
# below, because that growth is unbounded and this removes the brake.
#
# The F32 values are NOT lowered to match: 1e-7 is already at
# eps(Float32)=1.2e-7, and asking for 1e-15 in single precision would discard
# nothing while keeping only roundoff.
c          = parse(Float64, get(ENV, "RSCN_MARKER_CUTOFF", PREC == "F32" ? "1e-6" : "1e-15"))
sp2_cutoff = parse(Float64, get(ENV, "RSCN_SP2_CUTOFF",    PREC == "F32" ? "1e-7" : "1e-15"))
# Truncation inside the Hamiltonian build itself. Verified lossless at the
# 1e-10 default (the discarded singular value of the T (+) T^dag directsum is
# exactly zero), but passed explicitly so the H is not the loosest link in a
# chain running at 1e-15.
h_cutoff   = parse(Float64, get(ENV, "RSCN_H_CUTOFF",      PREC == "F32" ? "1e-6" : "1e-15"))
# RELATIVE to Nocc (see rscn_scan.jl). Overridable because the production
# value stops SP2 as soon as it is good enough for the figure, which tells you
# nothing about how far the arithmetic can actually go; set it small to drive
# the solve down to its own floor.
sp2_tol    = parse(Float64, get(ENV, "RSCN_SP2TOL", "1e-4"))

# ABSOLUTE tolerances, in states. fermi_projector_sp2's tolerances are relative
# to Nocc, so these are divided by Nocc just before the call (Nocc is not known
# until the grid point is chosen). Set either to 0 to fall back to the relative
# sp2_tol above. These exist because "how many states of occupation error can I
# tolerate" is the natural way to state the requirement, and converting it by
# hand at each filling is an easy place to drop a decade.
idem_abs = parse(Float64, get(ENV, "RSCN_IDEM_ABS", "0"))
occ_abs  = parse(Float64, get(ENV, "RSCN_OCC_ABS", "0"))

println("="^72)
println("RSCN CPU probe -- ONE projector, no scan")
println("  dosfile     : $dosfile")
println("  g=$g ($flux_tag, phi=$phi), N=$N")
println("  window      : ($Elo, $Ehi), scale=$a, center=$b")
println("  precision   : $PREC  (CT=$CT, RT=$RT)")
println("  maxdim      : $maxdim   (production scan uses $(min(qdim^(2*(g÷2)), 3000)))")
println("  cutoffs     : H=$h_cutoff, sp2=$sp2_cutoff, marker=$c")
println("  sp2_cutoff  : $sp2_cutoff,  niter=$niter  (tolerances printed at the SP2 call)")
println("  marker      : $(do_marker ? "yes (prefix=$prefix, Ls=$Ls)" : "no -- projector only")")
println("  threads     : $(Threads.nthreads()),  BLAS: $(BLAS.get_num_threads())")
println("="^72)
flush(stdout)

# ----------------------------------------------------------------
# Pick the filling
# ----------------------------------------------------------------
# EDGE_INSET must match rscn_scan.jl: the production grid is inset by 0.1 at
# each end, so without it a given RSCN_IDX picks a DIFFERENT energy than the
# same index in the production scan -- which defeats the point of a probe.
EDGE_INSET = 0.1
Egrid = range(Elo + EDGE_INSET, Ehi - EDGE_INSET, length=nE)
nus, N_occs = reconstruct_nocc(μ, Egrid, a, b, N, T=Float64)

println("\ngrid points (nE=$nE):")
for (i, E) in enumerate(Egrid)
    trivial = (N_occs[i] == 0 || N_occs[i] == N) ? "   <- trivial, nu=0 by construction" : ""
    # The E=0 flat band is a phi=pi/6 feature; at phi=0 there is no such
    # degeneracy, so do not warn about it on a noflux file.
    flat    = (flux_tag == "flux" && abs(E) < 1e-12) ? "   <- E=0: flat band at phi=pi/6, degenerate, SP2 will not converge" : ""
    @printf("  [%d] E=%+8.4f  filling=%.6f  Nocc=%11d%s%s\n", i, E, nus[i], N_occs[i], trivial, flat)
end
flush(stdout)

if idx == 0
    println("\nRSCN_IDX=0 -- listing only, exiting.")
    exit(0)
end

1 <= idx <= nE || error("RSCN_IDX=$idx out of range 1:$nE")
Nocc = N_occs[idx]
E_sel = Egrid[idx]

if Nocc == 0 || Nocc == N
    error("grid point $idx has Nocc=$Nocc, which is the trivial filling rscn_scan.jl " *
          "short-circuits (nu=0, P=0 or 1 -- and P=0 cannot be pushed through the " *
          "marker at all). Pick another RSCN_IDX; RSCN_IDX=0 lists them.")
end

println()
say("solving grid point $idx: E=$(round(E_sel, digits=5)), Nocc=$Nocc / $N (filling=$(round(nus[idx], digits=6)))")

# ----------------------------------------------------------------
# Hamiltonian, on the CPU
# ----------------------------------------------------------------
say("building Hamiltonian MPO...")
sites = siteinds("Qudit", g; dim=qdim)
H_mpo = sierpinski_gasket_flux_mpo(sites, phi; cutoff=h_cutoff)
say("H built, eltype=$(eltype(H_mpo[1])), bonddims=$(bonddims(H_mpo))")

H_mpo = adapt(CT, H_mpo)
say("H cast to $(eltype(H_mpo[1]))")

# A rough peak-memory estimate before committing to it. SP2 holds X and X2 at
# once plus the `apply` intermediates, so the bound below is per-MPO times a
# small factor -- printed so an obviously doomed maxdim is visible up front
# rather than after an hour.
bytes_per_tensor = maxdim^2 * qdim^2 * sizeof(CT)
@printf("\nrough memory note: one tensor at chi=%d is %.2f GB; SP2 holds several MPOs at once.\n",
        maxdim, bytes_per_tensor / 2^30)
@printf("system has %.0f GB total. Ctrl-C now if that looks wrong.\n\n", Sys.total_memory() / 2^30)
flush(stdout)

# ----------------------------------------------------------------
# SP2
# ----------------------------------------------------------------
hb = start_heartbeat(30)
say("starting SP2 (verbose -- one line per iteration below)")
println("-"^72)

# Absolute -> relative, now that Nocc is known.
tol_rel = idem_abs > 0 ? idem_abs / Nocc : sp2_tol
occ_rel = occ_abs  > 0 ? occ_abs  / Nocc : sp2_tol
@printf("tolerances: idem %s, occ %s\n",
        idem_abs > 0 ? @sprintf("%.4g absolute -> %.4e relative", idem_abs, tol_rel) :
                       @sprintf("%.4g relative", tol_rel),
        occ_abs  > 0 ? @sprintf("%.4g absolute -> %.4e relative", occ_abs,  occ_rel) :
                       @sprintf("%.4g relative", occ_rel))

t_sp2 = time()
P = fermi_projector_sp2(
    sites, H_mpo;
    Nocc=Nocc, Emin=RT(Elo), Emax=RT(Ehi),
    niter=niter, maxdim=maxdim, cutoff=sp2_cutoff, verbose=true,
    tol=tol_rel, occ_tol=occ_rel,
)
sp2_secs = time() - t_sp2

println("-"^72)
say(@sprintf("SP2 finished in %.1f s", sp2_secs))

# Trace in double precision regardless of P's eltype -- Tr(P) is the
# occupation, of size N, so an F32 accumulation is not meaningful at g=17.
trP = real(trace_mpo(P, ComplexF64))
@printf("  eltype(P)   : %s\n", eltype(P[1]))
@printf("  bonddims    : %s\n", bonddims(P))
@printf("  max chi     : %d  (maxdim=%d -- %s)\n", maximum(linkdims(P)), maxdim,
        maximum(linkdims(P)) >= maxdim ? "SATURATED, result is maxdim-limited" : "slack")
@printf("  Tr(P)       : %.4f\n", trP)
@printf("  Tr(P)-Nocc  : %+.4e   (rel %.4e, tolerance was %.4e relative)\n",
        trP - Nocc, abs(trP - Nocc) / Nocc, occ_rel)
flush(stdout)

# ----------------------------------------------------------------
# Marker, optionally
# ----------------------------------------------------------------
nu = NaN
if do_marker
    say("starting real-space Chern marker (5 applies at chi up to $maxdim)...")
    t_m = time()
    res = real_space_chern_marker(sites, P, prefix; T=RT, maxdim=maxdim, cutoff=c)
    say(@sprintf("marker finished in %.1f s", time() - t_m))
    nu = real(res.nu)
    # For Hermitian P and real A/B/C the two orderings are complex conjugates,
    # so this deviation measures how far the truncated P has drifted from
    # Hermitian -- a free check, and the one most likely to bite in F32.
    herm_dev = abs(res.ABC - conj(res.ACB))
    @printf("  zABC        : %s\n", res.ABC)
    @printf("  zACB        : %s\n", res.ACB)
    @printf("  |zABC - conj(zACB)| : %.3e   (0 for an exactly Hermitian P)\n", herm_dev)
    @printf("  nu          : %+.6f\n", nu)
end

HEARTBEAT[] = false

# ----------------------------------------------------------------
# Save the diagnostics, not the projector
# ----------------------------------------------------------------
# P itself is many GB and is not worth writing; what is worth keeping is how
# it behaved, so a later maxdim/precision can be compared against this run.
outdir = resultsdir("probe")
mkpath(outdir)
outfile = joinpath(outdir, "rscn_probe_g$(g)_$(PREC)_maxdim$(maxdim)_idx$(idx).jld2")
jldsave(outfile;
        g=g, phi=phi, prec=PREC, maxdim=maxdim, idx=idx, nE=nE,
        E=E_sel, Nocc=Nocc, N=N, trP=trP, sp2_secs=sp2_secs,
        bonddims=bonddims(P), sp2_cutoff=sp2_cutoff, sp2_tol=sp2_tol, h_cutoff=h_cutoff,
        idem_abs=idem_abs, occ_abs=occ_abs, tol_rel=tol_rel, occ_rel=occ_rel,
        nu=nu, marker=do_marker, dosfile=basename(dosfile))

println()
say("saved diagnostics to $outfile")
say("done (total $(el()))")
