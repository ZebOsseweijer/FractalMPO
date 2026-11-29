using LinearAlgebra, ITensors, ITensorMPS, Adapt
using JLD2
using Printf

using FractalMPO

# ============================================================
# How much does a NON-IDEMPOTENT projector move nu?
#
#   julia --threads=4 scripts/rscn/local/rscn_idem_sensitivity.jl
#
# The g=17 SP2 floors at idem_err ~ 1e2 and never reaches its tolerance. The
# question that decides whether that matters is not how much trace weight is
# misplaced -- it is that idempotency is an ASSUMPTION of the marker, not a
# convergence diagnostic. nu = 12*pi*i*Tr(APBPCP - APCPBP) is derived for P a
# projector, and its quantization relies on P^2 = P. A Hermitian P with
# spectrum in [0,1] that is not idempotent is a mixed density matrix, i.e.
# formally a finite-temperature occupation, and the marker of a smeared
# occupation is not quantized but smoothly SUPPRESSED. That failure is silent:
# the number just comes out too small while looking well behaved.
#
# So measure the sensitivity instead of arguing about it. At g=8 the exact
# projector is available by dense diagonalization, giving a reference nu with
# no truncation in it at all. Sweeping the SP2 cutoff produces projectors
# spanning several decades of idempotency error against that fixed reference,
# and the resulting (idem_err -> |nu - nu_exact|) curve is the answer:
#
#   * flat over the decades that bracket the g=17 floor
#       -> the floor is harmless, and the 1e-4 tolerance is simply
#          mis-specified (it is an ABSOLUTE bound on an EXTENSIVE quantity,
#          which asks for 3e-7 relative at g=17 -- nothing delivers that).
#   * sloping
#       -> read off the idem_err the figure actually requires and make THAT
#          the tolerance, rather than the arbitrary 1e-4.
#
# NOTE this sweep measures sensitivity to idempotency error at FIXED, EXACT
# geometry and filling. It does not address whether nu at a given filling is
# well defined in the first place: a filling that splits a degenerate manifold
# has no basis-independent projector, and no cutoff fixes that.
#
# Environment:
#   IDEM_G        lattice depth        (default 8 -- dense reference must be
#                                       diagonalizable, 3^8=6561)
#   IDEM_LS       marker region depth  (default 3 -> 27 sites)
#   IDEM_MAXDIM   bond dimension       (default 4000, non-binding at g=8)
#   IDEM_NITER    SP2 iterations       (default 200)
# ============================================================

g      = parse(Int, get(ENV, "IDEM_G", "8"))
Ls     = parse(Int, get(ENV, "IDEM_LS", "3"))
maxdim = parse(Int, get(ENV, "IDEM_MAXDIM", "4000"))
niter  = parse(Int, get(ENV, "IDEM_NITER", "200"))
# Cutoff used for the MARKER chain, kept separate from the cutoff used to build
# the projector. With the two tied together (IDEM_MCUT=0) a loose row is
# penalised twice -- a poor projector AND a heavily truncated A*P*B*P*C*P
# product -- and the resulting |nu-nu_ex| cannot be attributed to idempotency,
# which is the one thing this sweep exists to measure. Pin it to a tight value
# to isolate the projector.
mcut   = parse(Float64, get(ENV, "IDEM_MCUT", "0"))

BLAS.set_num_threads(Sys.CPU_THREADS)
ITensors.set_warn_order(30)

qd, phi = 3, pi/6
m = g - Ls
m >= 2 || error("g=$g with Ls=$Ls leaves no prefix")
# Same prefix construction as rscn_scan.jl, so the region measured here is the
# one the production scan measures.
prefix = vcat([3, 3], fill(1, m - 2))

println("="^78)
println("Idempotency sensitivity of the real-space Chern marker")
println("  g=$g (N=$(qd^g)), Ls=$Ls ($(qd^Ls) sites), prefix=$prefix")
println("  maxdim=$maxdim, niter=$niter, BLAS threads=$(BLAS.get_num_threads())")
println("  marker cutoff: ", mcut > 0 ? "$mcut (FIXED -- projector is the only variable)" :
                             "tied to the projector cutoff (CONFOUNDED)")
println("="^78)
flush(stdout)

sites = siteinds("Qudit", g; dim=qd)
H64 = sierpinski_gasket_flux_mpo(sites, phi)
N = qd^g

# ------------------------------------------------------------------
# Exact reference
# ------------------------------------------------------------------
println("\ndense diagonalization for the reference...")
flush(stdout)
F = eigen(Hermitian(mpo_dense(H64, sites)))
Elo, Ehi = minimum(F.values) - 0.05, maximum(F.values) + 0.05

# phi=pi/6 carries a flat band at E=0, so half filling splits a massively
# degenerate manifold and nu there is not a well-defined number. Choose the
# widest genuine gap in the lower half instead, so the reference nu is the
# marker of an unambiguous occupied subspace and every deviation below is
# attributable to the projector rather than to the filling.
cand = collect((N ÷ 5):(2N ÷ 5))
Nocc = cand[argmax([F.values[n+1] - F.values[n] for n in cand])]
gap = F.values[Nocc+1] - F.values[Nocc]
V = F.vectors[:, 1:Nocc]
Pex_dense = V * V'
Pex = dense_to_mpo(Pex_dense, sites; cutoff=1e-14)
nu_exact = real(real_space_chern_marker(sites, Pex, prefix; T=Float64, maxdim=maxdim, cutoff=1e-12).nu)

@printf("  Nocc=%d / %d (filling %.6f), gap=%.6f at E_F=%.6f\n",
        Nocc, N, Nocc/N, gap, (F.values[Nocc] + F.values[Nocc+1])/2)
@printf("  nu_exact = %+.10f\n", nu_exact)
flush(stdout)

# Idempotency of the reference itself, as a floor on what this sweep can
# resolve: it is built from exact eigenvectors, so anything above this is the
# SP2 projector's own error rather than the measurement's.
idem_ref = real(tr(Pex_dense * Pex_dense) - tr(Pex_dense))
@printf("  reference idempotency residual Tr(P^2)-Tr(P) = %+.3e (measurement floor)\n", idem_ref)

# ------------------------------------------------------------------
# Sweep
# ------------------------------------------------------------------
# F64 spans the wide range of idempotency errors; the F32 rows are the ones
# that actually correspond to the production path, and exist to check that a
# given idem_err costs the same nu error in either precision (i.e. that
# idem_err, not the float format, is the controlling variable).
runs = vcat(
    [(ComplexF64, Float64, cut) for cut in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-10, 1e-13)],
    [(ComplexF32, Float32, cut) for cut in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7)],
)

rows = NamedTuple[]
println("\n", "-"^78)
@printf("%-5s %-9s %5s %13s %13s %11s %13s\n",
        "prec", "cutoff", "chi", "idem(signed)", "occ_err", "nu", "|nu-nu_ex|")
println("-"^78)

for (CT, RT, cut) in runs
    H = adapt(CT, H64)
    P = fermi_projector_sp2(
        sites, H; Nocc=Nocc, Emin=RT(Elo), Emax=RT(Ehi),
        niter=niter, maxdim=maxdim, cutoff=cut, verbose=false,
        # Deliberately far tighter than production's 1e-4: the tolerances are
        # relative to Nocc, and at g=8 (Nocc~2.6e3) a 1e-4 relative bound is
        # reached almost immediately, which would stop every row at the same
        # place and leave `cutoff` -- the variable this sweep exists to vary --
        # controlling nothing. 1e-8 lets each row run down to the floor its own
        # cutoff imposes. Loose-cutoff rows will hit niter and warn; that is
        # the intended outcome, not a failure.
        tol=1e-8, occ_tol=1e-8,
    )

    # Measure the RETURNED projector rather than trusting SP2's last internal
    # value: squaring at a much tighter cutoff than the run used, and tracing
    # in Float64 regardless of eltype, so the diagnostic is not itself limited
    # by the thing being diagnosed.
    P2 = apply(P, P; alg="zipup", cutoff=1e-14, maxdim=4 * maxdim)
    trP = real(trace_mpo(P, ComplexF64))
    idem_signed = real(trace_mpo(P2, ComplexF64)) - trP
    occ_err = abs(trP - Nocc)

    nu = real(real_space_chern_marker(sites, P, prefix; T=RT, maxdim=maxdim,
                                      cutoff=(mcut > 0 ? mcut : cut)).nu)

    @printf("%-5s %-9.0e %5d %+13.4e %13.4e %+11.7f %13.4e%s\n",
            RT == Float32 ? "F32" : "F64", cut, maximum(linkdims(P)),
            idem_signed, occ_err, nu, abs(nu - nu_exact),
            idem_signed > 0 ? "  <- SIGN>0: truncation-dominated" : "")
    flush(stdout)

    push!(rows, (prec = RT == Float32 ? "F32" : "F64", cutoff = cut,
                 chi = maximum(linkdims(P)), idem_signed = idem_signed,
                 occ_err = occ_err, nu = nu, dnu = abs(nu - nu_exact)))
end
println("-"^78)

# ------------------------------------------------------------------
println("""

Reading this table:
  * |nu-nu_ex| flat across the idem(signed) decades that bracket the g=17
    floor (~1e2 absolute there, but compare RELATIVE to N: 1e2/1.29e8 = 8e-7)
    means the g=17 non-convergence does not threaten the figure.
  * A positive idem(signed) is impossible for the true sum_k L(1-L) and marks
    a row whose residual is truncation noise rather than spectral weight.
  * F32 and F64 rows at the same idem(signed) should cost the same |nu-nu_ex|.
    If they do not, something other than idempotency is precision-sensitive.
""")

outdir = resultsdir("probe")
mkpath(outdir)
outfile = joinpath(outdir, "idem_sensitivity_g$(g)_Ls$(Ls)$(mcut > 0 ? "_mcut$(mcut)" : "").jld2")
jldsave(outfile; g=g, Ls=Ls, prefix=prefix, Nocc=Nocc, N=N, gap=gap, mcut=mcut,
        nu_exact=nu_exact, idem_ref=idem_ref, maxdim=maxdim, niter=niter,
        rows=rows)
println("saved to $outfile")
