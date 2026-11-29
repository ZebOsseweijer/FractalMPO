using LinearAlgebra, ITensors, ITensorMPS
using Plots
using JLD2
using Printf

using FractalMPO
using FractalMPO: _gpu_gc!
using CUDA, Adapt

# ============================================================
# Real-space (Kitaev) Chern marker nu at nE energies (default 20), Sierpinski-
# kagome model, driven by a combined typicality-KPM result file:
#
#   julia rscn_scan.jl <combined_dos.jld2> [nE]
#
# Settings come from environment variables, so one script serves every job
# in jobs/rscn/ (run_RSCN.sh, run_RSCN_f32_c1e-5.sh, run_RSCN_mcweeny.sh):
#
#   RSCN_METHOD  sp2 (default) | mcweeny
#                sp2:     SP2 driven by OCCUPATION, N_occ(E) from the DOS file.
#                mcweeny: McWeeny driven by Fermi ENERGY (see METHODS below).
#   RSCN_PREC    F64 (default) | F32   working precision of projector + marker
#   RSCN_CUTOFF  one truncation cutoff for purification AND marker; replaces
#                the precision-dependent defaults and tags the output file
#                (RSCN_PREC=F32 RSCN_CUTOFF=1e-5 -> rscn_f32_c1e-5_*)
#   RSCN_TOL     SP2 tol = occ_tol, RELATIVE to Nocc (default 1e-4)
#   RSCN_NITER   purification iterations (default sp2 300, mcweeny 200)
#   RSCN_MAXDIM  default min(3^(2(g÷2)), 3000) for sp2, 1500 for mcweeny
#   MCW_TOL      McWeeny ABSOLUTE trace tolerance (default 1e-6)
#   MCW_ALG      `add` algorithm inside McWeeny (default densitymatrix)
#
# The moments come from combine_dos_kpm_typicality_g17.jl, so g, phi, Nmom,
# the spectral window and scale/center are all READ FROM THE FILE rather
# than hardcoded. Nothing below may reintroduce a hardcoded copy of them: a
# mismatch between the moments and the window they were rescaled with
# silently produces a wrong N_occ(E) mapping and hence nu plotted against
# the wrong energies.
#
# STILL A GPU CLUSTER JOB. Only the mu -> N_occ(E) step is available from
# the DOS file. Each nu additionally needs the Fermi projector at that
# filling and the marker itself (real_space_chern_marker), both of which act
# on the Hamiltonian MPO, so the Hamiltonian is still built and moved to the
# GPU below.
#
# DEGENERATE BLOCKS: at a filling that splits a degenerate manifold the
# occupied projector is not basis-independent, so nu there is not a
# well-defined number and shows up as an excursion off the plateau.
#
# METHODS
#
# sp2 solves each unique filling once and mirrors nu(N-Nocc) = nu(Nocc) by
# PHS. The marker is computed whether or not SP2 converged; Tr(P), the
# idempotency residual Tr(P)-Tr(P^2) and chi are saved per point so
# unconverged points can be judged afterwards. A point where SP2 throws
# (Inf/NaN) is recorded as NaN instead of aborting the scan.
#
# mcweeny is deliberately run PAST the point where the result can be called
# converged. Its tolerance is an ABSOLUTE difference of traces of size ~N; at
# g=17 (N=1.29e8) no truncated MPO arithmetic in any precision comes near
# 1e-6, so every point exhausts its iteration budget and warns. That is
# expected. Driving by energy removes the need to hit an integer rank: Tr(P)
# becomes an OUTPUT, recorded per point and compared against the KPM
# prediction -- the two disagreeing is the clearest signal that a point is
# untrustworthy. What it does NOT buy is a correct marker. Measured at g=8,
# |nu - nu_exact| is not monotonic in the idempotency residual, because
# idem_err = sum_k lambda_k (1-lambda_k) is blind to WHICH subspace P
# projects onto. A non-idempotent Hermitian P with spectrum in [0,1] is a
# finite-temperature density matrix, whose marker is not quantized but
# smoothly SUPPRESSED. Every McWeeny nu should be read as a LOWER BOUND on
# |nu| of unquantified tightness, until validated against an exact small-g
# calculation at the same settings. No PHS mirroring there: every point is
# solved, so nu(E) vs nu(-E) is a free end-to-end consistency check.
#
# The result file is rewritten after every solved point, so a job that hits
# its walltime still leaves the finished points on disk.
#
# The figure is a narrow, tall panel (2/7 column wide) meant to sit
# beside the DOS panel from plot_DOS.jl on a shared energy axis.
# ============================================================

length(ARGS) >= 1 || error("Usage: julia rscn_scan.jl <combined_dos.jld2> [nE]")
dosfile = ARGS[1]
isfile(dosfile) || error("No such file: $dosfile")
nE = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 20
# Sampling window inset, see Egrid below. Must match the inset in plot_DOS.jl.
EDGE_INSET = 0.1

const METHOD = lowercase(get(ENV, "RSCN_METHOD", "sp2"))
METHOD in ("sp2", "mcweeny") || error("RSCN_METHOD must be sp2 or mcweeny, got $METHOD")

# ----------------------------------------------------------------
# Moments / spectral window from the combined typicality run
# ----------------------------------------------------------------
# mu_final, not mu_combined: for flux_tag="flux" it is the PHS-symmetrized
# set (odd moments zeroed), which is the file's canonical result.
d = JLD2.load(dosfile)
g              = d["g"]
phi            = d["phi"]
flux_tag       = d["flux_tag"]
Nmom           = d["Nmom"]
nsamples_total = d["nsamples_total"]
Elo, Ehi       = d["Emin"], d["Emax"]
μ              = d["mu_final"]
single         = get(d, "single_rescale", false)

# Legacy files (no single_rescale key) hold moments from before the
# double-rescale fix in dos_kpm_mps_typical; using their stored scale/center
# directly would map each filling onto a squeezed energy axis. See
# double_rescale_params in KPM.jl.
a, b = single ? (real(d["scale"]), real(d["center"])) : double_rescale_params(d["scale"], d["center"])

# Flux only: the nu mirroring (sp2) and the PHS check (mcweeny) assume
# particle-hole symmetry, which combine only imposes for the flux model.
flux_tag == "flux" || error("rscn_scan.jl is flux-only (PHS); got flux_tag=\"$flux_tag\"")

qdim = 3
N = qdim^g
# Marker region = the depth-m prefix triangle of 3^Ls sites (Ls = g - m free
# tensors: one selects A/B/C, the other Ls-1 are unrestricted). Ls=6 gives
# 729 sites. Prefix is [3, 3, 1, 1, ...]: two steps into the left child,
# then top children down to depth g - Ls.
Ls = 6
g - Ls >= 2 || error("g=$g too small for prefix [3,3,...] with region depth Ls=$Ls")
prefix = vcat([3, 3], fill(1, g - Ls - 2))

# ----------------------------------------------------------------
# Working precision and truncation
# ----------------------------------------------------------------
# RSCN_PREC=F32 runs the projector and the marker in ComplexF32, halving
# every tensor in the chain: half the GPU memory at maxdim=3000, and half
# the bytes of the shared cuSOLVER workspace whose Int32 `Lwork` overflow is
# the InexactError documented in InexactErrorDiagnostic.md. The accuracy cost
# is real: F32 measured |nu - nu_exact| = 1.3e-3 at g=8 (McWeeny), against
# 4.1e-7 for F64.
#
# Everything downstream of the projector -- the DOS reconstruction, the
# mu -> N_occ mapping, the energy grid, the stored nu -- stays Float64.
const PREC = uppercase(get(ENV, "RSCN_PREC", "F64"))
PREC in ("F32", "F64") || error("RSCN_PREC must be F32 or F64, got $PREC")
CT, RT = PREC == "F32" ? (ComplexF32, Float32) : (ComplexF64, Float64)

# Truncation thresholds have to sit above the working precision's epsilon:
# eps(Float32) = 1.2e-7, so 1e-13 / 1e-10 would discard nothing in F32, the
# bond dimension would run straight into maxdim, and what got kept would be
# roundoff. RSCN_CUTOFF replaces both with one value.
cutoff_str = get(ENV, "RSCN_CUTOFF", "")
if isempty(cutoff_str)
    c          = PREC == "F32" ? 1e-6 : 1e-10   # marker cutoff
    pur_cutoff = PREC == "F32" ? 1e-7 : 1e-13   # SP2 / McWeeny cutoff
else
    c = pur_cutoff = parse(Float64, cutoff_str)
end

# SP2's tolerances are RELATIVE to Nocc: 1e-4 means "the occupation and the
# idempotency residual are each within 0.01% of the target filling", which
# asks the same thing at every g. Truncating at `cutoff` is a relative error
# on P, and Tr(P) is extensive, so this has to clear ~cutoff/filling. For
# reference, the g=17 F32 probe floored at 2e-6 (occ) and 5e-6 (idem).
sp2_tol = parse(Float64, get(ENV, "RSCN_TOL", "1e-4"))
niter = parse(Int, get(ENV, "RSCN_NITER", METHOD == "sp2" ? "300" : "200"))

# McWeeny's `tol` is an ABSOLUTE trace difference, left unreachable at g=17
# on purpose (run the full budget); it only lets a small-g validation run
# stop when it genuinely converges.
mcw_tol = parse(Float64, get(ENV, "MCW_TOL", "1e-6"))
mcw_alg = get(ENV, "MCW_ALG", "densitymatrix")

# McWeeny squares at 2*maxdim internally, so its default 1500 is the same
# 3000-wide intermediate that the SP2 path peaks at. Raising it raises the
# cuSOLVER workspace quadratically, which is the documented overflow.
maxdim = parse(Int, get(ENV, "RSCN_MAXDIM",
                        string(min(qdim^(2 * (g ÷ 2)), METHOD == "sp2" ? 3000 : 1500))))

# Output name: rscn[_mcweeny][_<prec>_c<cutoff>]_g..., i.e. exactly the
# names of the three scripts this one replaced for their settings.
tag = "rscn" * (METHOD == "mcweeny" ? "_mcweeny" : "") *
      (isempty(cutoff_str) ? "" : "_$(lowercase(PREC))_c$(cutoff_str)")

outdir = resultsdir(flux_tag)
mkpath(outdir)
sites = siteinds("Qudit", g; dim=qdim)

println("RSCN scan ($METHOD) from $dosfile")
println("  g=$g ($flux_tag, phi=$phi), N=$N")
println("  Nmom=$Nmom from $nsamples_total typicality samples")
println("  window=($Elo, $Ehi), scale=$a, center=$b ($(single ? "single rescale" : "LEGACY double rescale, effective params"))")
println("  marker region: prefix=$prefix, Ls=$Ls ($(qdim^Ls) sites)")
println("  nE=$nE, maxdim=$maxdim$(METHOD == "mcweeny" ? " (McWeeny squares at 2*maxdim internally)" : "")")
println("  precision=$PREC (CT=$CT), purification cutoff=$pur_cutoff, marker cutoff=$c, niter=$niter")
if METHOD == "sp2"
    println("  sp2_tol=occ_tol=$sp2_tol (relative)")
else
    println("  mcw_tol=$mcw_tol (ABSOLUTE; unreachable at large N -- expect all points to warn), add alg=$mcw_alg")
end
println("  nu sampling: $nE points in ($(Elo + EDGE_INSET), $(Ehi - EDGE_INSET)) (window inset by $EDGE_INSET)")

# Egrid spans the (Elo, Ehi) window the moments were rescaled with, inset by
# EDGE_INSET at each end: the untouched endpoints are the empty and full
# band, whose nu=0 is analytic and carries no information, and the fillings
# just inside them are so extreme that SP2 converges poorly there. The inset
# is applied to the SAMPLING ONLY -- Elo and Ehi stay the true spectral
# window, since the purification uses them as its rescaling bounds.
#
# nE should be EVEN: on the symmetric window an odd nE puts E=0 on the grid,
# inside the phi=pi/6 flat band, where the occupied subspace has no
# basis-independent meaning and nu is not well defined. (The opposite of the
# rule for DOS grids, which must hit E=0 to integrate the peak.)
#
# plot_DOS.jl marks these nE energies on its own dense DOS grid, so RSCN_NE
# and the inset there must be kept equal to nE and EDGE_INSET here.
Egrid = range(Elo + EDGE_INSET, Ehi - EDGE_INSET, length=nE)
isodd(nE) && @warn "nE=$nE is ODD: E=0 is a grid point and sits in the phi=pi/6 flat band, where nu is not well defined."
# sp2: drives the solve. mcweeny: only an independent reference for Tr(P).
nus, N_occs = reconstruct_nocc(μ, Egrid, a, b, N, T=Float64)

if METHOD == "sp2"
    # PHS pairs Nocc with N-Nocc, so the real cost is the number of distinct
    # fillings up to that pairing -- it, not nE, sets the walltime.
    n_unique = length(unique(min.(N_occs, N .- N_occs)))
    println("  unique fillings to solve: $n_unique (of $nE grid points)")
end
flush(stdout)

println("\nBuilding Hamiltonian, g=$g (N=$N), phi=$phi...")
# Same call as batch_dos_kpm_typicality_g17.jl, with phi taken from the
# file, so the projector is built from the Hamiltonian the moments came from.
H_mpo = sierpinski_gasket_flux_mpo(sites, phi)
# Cast on the CPU, then move: the transfer is half the bytes that way, and
# adapt(CT, .) is the explicit cast -- NOT CUDA.cu, which would silently do
# both at once and hide the precision change (see to_device_like in
# TNhelper.jl).
H_mpo = adapt(CT, H_mpo)
H_mpo = adapt(CuArray, H_mpo)
println("H eltype: $(eltype(H_mpo[1]))")
println(bonddims(H_mpo))
flush(stdout)

# ------------------------------------------------------------------------
#   Result arrays + save helper (called after every point)
# ------------------------------------------------------------------------
nu_values = fill(NaN, nE)
idem_vals = fill(NaN, nE)   # sp2: Tr(P) - Tr(P^2), signed; mcweeny: info.idem_err
chi_vals  = fill(-1, nE)
done      = falses(nE)
trP_vals  = fill(NaN, nE)   # sp2: Tr(P) of the returned projector
occ_vals  = fill(NaN, nE)   # mcweeny: Tr(P) (the occupation is an output there)
iter_vals = fill(-1, nE)    # mcweeny
conv_vals = falses(nE)      # mcweeny

common_params = (g=g, phi=phi, flux_tag=flux_tag, Nmom=Nmom,
                 nsamples_total=nsamples_total, Elo=Elo, Ehi=Ehi,
                 maxdim=maxdim, cutoff=c, prec=PREC, T=string(CT), nE=nE,
                 prefix=prefix, edge_inset=EDGE_INSET,
                 scale_eff=a, center_eff=b, single_rescale=single, Ls=Ls,
                 dosfile=basename(dosfile), method=METHOD)
nu_params = METHOD == "sp2" ?
    merge(common_params, (sp2_cutoff=pur_cutoff, sp2_tol=sp2_tol, sp2_niter=niter)) :
    merge(common_params, (mcw_cutoff=pur_cutoff, mcw_tol=mcw_tol, mcw_alg=mcw_alg, niter=niter))
nu_file = joinpath(outdir, "$(tag)_g$(g)_Nmom$(Nmom)_nE$(nE)_Ls$(Ls)_$(flux_tag).jld2")

function save_scan()
    if METHOD == "sp2"
        jldsave(nu_file;
            nu_values=nu_values, Egrid=collect(Egrid), nus=nus, N_occs=N_occs,
            trP_vals=trP_vals, idem_vals=idem_vals, chi_vals=chi_vals,
            done=collect(done), params=nu_params)
    else
        jldsave(nu_file;
            nu_values=nu_values, Egrid=collect(Egrid),
            idem_vals=idem_vals, occ_vals=occ_vals, chi_vals=chi_vals,
            iter_vals=iter_vals, conv_vals=collect(conv_vals), done=collect(done),
            fillings_kpm=nus, N_occs_kpm=N_occs, params=nu_params)
    end
end

# ------------------------------------------------------------------------
#   One point per method
# ------------------------------------------------------------------------
# Emin/Emax (and McWeeny's fermi) are cast to RT deliberately. Both
# purifications build their initial map as a scalar times I_mpo, and a
# Float64 scalar times a ComplexF32 MPO promotes back to ComplexF64 -- which
# would leave the whole chain running in double precision with no error and
# no speedup. Likewise T=RT keeps the (real, diagonal) region projectors of
# the marker at the working precision.

# Result per unique filling, mirrored to N - Nocc by PHS.
sp2_cache = Dict{Int, NTuple{4, Float64}}()   # Nocc => (nu, trP, idem, chi)

function store_sp2!(i, r)
    nu_values[i], trP_vals[i], idem_vals[i], chi_vals[i] = r[1], r[2], r[3], Int(r[4])
    done[i] = true
end

function solve_sp2!(i, Nocc)
    if haskey(sp2_cache, Nocc)
        store_sp2!(i, sp2_cache[Nocc])
        return
    end

    # Empty / full band: P = 0 resp. P = 1. Both give nu = 0 analytically --
    # for P = 0 every term of Tr(A P B P C P) vanishes, and for P = 1 the
    # three region projectors A, B, C are diagonal and commute, so the two
    # orderings cancel. P = 0 in fact cannot be pushed through the marker at
    # all: the zipup contraction normalises by the norm of a zero MPO and
    # hands eigen a NaN matrix.
    if Nocc == 0 || Nocc == N
        r = (0.0, Float64(Nocc), 0.0, 0.0)
        sp2_cache[Nocc] = r; sp2_cache[N - Nocc] = r
        store_sp2!(i, r)
        println("  nu = 0.0 (trivial filling, marker not computed)")
        return
    end

    P = try
        fermi_projector_sp2(
            sites, H_mpo;
            Nocc=Nocc, Emin=RT(Elo), Emax=RT(Ehi),
            niter=niter, maxdim=maxdim, cutoff=pur_cutoff, verbose=true,
            tol=sp2_tol, occ_tol=sp2_tol,
        )
    catch err
        @warn "SP2 failed at Nocc=$Nocc (E=$(Egrid[i])); recording NaN and continuing" exception=(err, catch_backtrace())
        nothing
    end

    if P === nothing
        r = (NaN, NaN, NaN, -1.0)
    else
        nu = real(real_space_chern_marker(sites, P, prefix; T=RT, maxdim=maxdim, cutoff=c).nu)
        # Diagnostics of the projector actually passed to the marker. Taken
        # after the marker so that a failure here cannot lose nu.
        trP, idem = try
            t  = real(trace_mpo(P, ComplexF64))
            P2 = apply(P, P; alg="zipup", cutoff=pur_cutoff, maxdim=maxdim)
            (t, t - real(trace_mpo(P2, ComplexF64)))
        catch err
            @warn "Tr(P^2) diagnostic failed at Nocc=$Nocc; nu kept" exception=(err, catch_backtrace())
            (NaN, NaN)
        end
        chi = maximum(linkdims(P))
        r = (nu, trP, idem, Float64(chi))
        @printf("  nu = %+.6f   [Tr(P)=%.4f vs Nocc %d (%+.3e rel), Tr(P)-Tr(P^2)=%.4e (%.3e rel), chi=%d]\n",
                nu, trP, Nocc, (trP - Nocc) / Nocc, idem, idem / Nocc, chi)
    end

    # PHS: nu(N-Nocc) = nu(Nocc) -- the sign flip from occupied <->
    # complement cancels against the sign flip of the Im-based marker under
    # the antiunitary particle-hole conjugation.
    sp2_cache[Nocc] = r
    sp2_cache[N - Nocc] = r
    store_sp2!(i, r)
end

function solve_mcweeny!(i, E)
    P, info = fermi_projector_purification(
        sites, H_mpo;
        fermi=RT(E), Emin=RT(Elo), Emax=RT(Ehi),
        niter=niter, maxdim=maxdim, cutoff=pur_cutoff, alg=mcw_alg,
        tol=mcw_tol, verbose=true, return_info=true,
    )
    idem_vals[i] = info.idem_err
    occ_vals[i]  = info.Nocc
    iter_vals[i] = info.nupdates
    conv_vals[i] = info.converged
    chi_vals[i]  = maximum(linkdims(P))
    done[i] = true

    # Empty / full band guard (see solve_sp2!), tested on the returned Tr(P)
    # rather than the KPM prediction, because it is the projector that would
    # crash the marker.
    if abs(info.Nocc) < 0.5 || abs(info.Nocc - N) < 0.5
        nu_values[i] = 0.0
        println("  Tr(P)=$(round(info.Nocc, digits=4)) -- trivial (empty/full band), nu = 0 by construction")
        return
    end

    nu_values[i] = real(real_space_chern_marker(sites, P, prefix; T=RT, maxdim=maxdim, cutoff=c).nu)
    @printf("  nu = %+.6f   [Tr(P)=%.4f vs KPM %d (%+.3e rel), idem_err=%.4e, iters=%d, conv=%s, chi=%d]\n",
            nu_values[i], info.Nocc, N_occs[i],
            (info.Nocc - N_occs[i]) / max(N_occs[i], 1),
            info.idem_err, info.nupdates, info.converged, chi_vals[i])
end

# ------------------------------------------------------------------------
#   Scan
# ------------------------------------------------------------------------
# Solve from the middle of the spectral window outwards, not in Egrid order.
# The mid-spectrum fillings are the ones the figure is about, while the
# outermost points approach the empty and full band, where nu is 0 for
# trivial reasons and SP2 converges worst. A job that dies or hits its
# walltime has then finished the informative energies. nu_values stays
# indexed by the ORIGINAL grid position. The window is symmetric about its
# centre, so the two members of a PHS pair come up back to back -- for sp2
# the second is served from the cache immediately after the first is solved.
Ecentre = (Egrid[1] + Egrid[end]) / 2
solve_order = sortperm(abs.(collect(Egrid) .- Ecentre))

for (step, i) in enumerate(solve_order)
    println()
    if METHOD == "sp2"
        haskey(sp2_cache, N_occs[i]) ||
            println("[$step/$nE, grid point $i] Nocc=$(N_occs[i]) / $N  (filling=$(round(nus[i], digits=6)), E=$(round(Egrid[i], digits=4)))")
        flush(stdout)
        solve_sp2!(i, N_occs[i])
    else
        println("[$step/$nE, grid point $i] E=$(round(Egrid[i], digits=4))  " *
                "(KPM predicts Nocc=$(N_occs[i]) / $N, filling=$(round(nus[i], digits=6)))")
        flush(stdout)
        solve_mcweeny!(i, Egrid[i])
    end
    save_scan()
    flush(stdout)
    _gpu_gc!()
end

println("\nSaved RSCN scan to $nu_file")

# ------------------------------------------------------------------------
#   PHS consistency check (mcweeny only; sp2 imposes PHS by mirroring)
# ------------------------------------------------------------------------
# nu(E) vs nu(-E) on the symmetric window. This is the only internal check
# available on a scan of unconverged projectors: a large asymmetry means the
# scan is dominated by truncation/convergence artifacts rather than by the
# physics, regardless of how smooth nu(E) looks.
if METHOD == "mcweeny"
    println("\n", "-"^70)
    println("PHS check: nu(E) vs nu(-E)  (flux model is particle-hole symmetric)")
    @printf("%-10s %-12s %-12s %-12s\n", "E", "nu(E)", "nu(-E)", "|diff|")
    phs_diffs = Float64[]
    for i in 1:(nE ÷ 2)
        j = nE + 1 - i
        dif = abs(nu_values[i] - nu_values[j])
        push!(phs_diffs, dif)
        @printf("%-+10.4f %-+12.6f %-+12.6f %-12.3e\n", Egrid[i], nu_values[i], nu_values[j], dif)
    end
    if !isempty(phs_diffs)
        @printf("max |nu(E) - nu(-E)| = %.4e   (max |nu| = %.4e)\n",
                maximum(phs_diffs), maximum(abs.(filter(isfinite, nu_values)); init=0.0))
    end
    println("-"^70)
    println("converged points: $(count(conv_vals))/$nE (0 is expected at large g -- see header)")
end

# ------------------------------------------
#    plot RSCN -- narrow, tall companion panel
# ------------------------------------------
# Sized for a two-column PRB: COLUMN_PT is one REVTeX column, and the panel
# is 2/7 of that wide so it can sit alongside the DOS panel (plot_DOS.jl
# uses the same size). With GR, `size` maps 1:1 to PDF points. The figure is
# drawn at its FINAL physical size, so the font sizes set here are the ones
# that end up in the manuscript -- rescaling on \includegraphics would
# shrink them again.
COLUMN_PT = 246.0
fig_w = 2 * COLUMN_PT / 7
fig_h = 5 * fig_w

# ylims is deliberately a fixed symmetric window (-3.2, 3.2), shared with
# plot_DOS.jl and covering both models' windows -- flux spans (-2.9, 2.9)
# and noflux (-2.2, 3.2) -- so all panels can be compared on one identical
# energy axis. That whitespace is intended, not missing data.
YLIMS = (-3.2, 3.2)
XLIMS = (-1.2, 1.2)

# Scatter, not a line: nu(E) is a step function that changes at every
# eigenvalue, so joining consecutive fillings draws a scribble that hides
# exactly the plateau structure the figure is meant to show.
function nu_panel(nu, EF; xlim=XLIMS, ylim=YLIMS, ms=1.4)
    p = scatter(nu, EF;
        label=false, markersize=ms, markerstrokewidth=0, color=:black,
        xlabel="ν", ylabel="Energy",
        xlims=xlim, ylims=ylim, size=(fig_w, fig_h),
        # only +-1 labelled: at this width "-1","0","1" run together; the
        # dashed guide at 0 still marks the trivial plateau
        xticks=[-1, 1], yticks=-3:1:3,
        guidefontsize=6, tickfontsize=5,
        grid=false, framestyle=:box,
        left_margin=1Plots.mm, bottom_margin=1Plots.mm,
        top_margin=1Plots.mm, right_margin=1Plots.mm)
    vline!(p, [-1, 0, 1]; linestyle=:dash, linewidth=0.5, color=:grey, label=false)
    return p
end

outfile = joinpath(outdir, "$(tag)_vs_energy_g$(g)_nE$(nE)_Ls$(Ls)_$(flux_tag).pdf")
savefig(nu_panel(nu_values, Egrid), outfile)
println("Saved $outfile")

# The DOS panel is not drawn here -- plot_DOS.jl makes it from the same
# combined file, on the same energy grid.
