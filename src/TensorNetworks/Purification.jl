using TimerOutputs, ProgressMeter
using ITensors, ITensorMPS, LinearAlgebra, CUDA
using Adapt

function fermi_projector_purification(sites, H::MPO; fermi, Emin, Emax, niter=20, cutoff=1e-9, maxdim=1000, alg="densitymatrix", T=eltype(H[1]), tol=1e-6, verbose=false, return_info=false)
    R = max(abs(Emin - fermi), abs(Emax - fermi))

    I_mpo = identity_mpo_like(sites, H; T=eltype(H[1]))

    # X₀ = 1/2 I - (H - Ef I)/(2R)
    X = add((T(0.5) + fermi / (2R)) * I_mpo, T((-1 / (2R))) * H; alg=alg, cutoff=cutoff)
    truncate!(X; cutoff=cutoff, maxdim=maxdim)

    # Accumulation type for the traces below, same reasoning as in
    # fermi_projector_sp2: Tr(X) is EXTENSIVE -- here it IS the output, the
    # number of states below the Fermi energy -- while the tensor entries are
    # O(1). A ComplexF32 chain at g=17 (N=1.29e8) lands the result on a float
    # grid of spacing 4 and carries a ~3 offset on the identity alone, which
    # would corrupt both the reported occupancy and idem_err. Costs
    # length(H) small contractions; a no-op for a double-precision MPO.
    Ttr = eltype(X[1]) <: Complex ? ComplexF64 : Float64

    converged = false
    nupdates = 0
    idem_err = NaN
    trX = NaN

    @showprogress for n in 1:niter
        X2 = apply(X, X; alg="zipup", cutoff=cutoff / 10, maxdim=2 * maxdim, truncate_kwargs=(; cutoff, maxdim))

        # Idempotency error: for an exact projector, Tr(X²) = Tr(X). X2 is
        # already needed for this round's update, so the check costs only the
        # two traces. Checked BEFORE the update (same reasoning as
        # fermi_projector_sp2) so that an already-converged X is returned as
        # it stands rather than eroded by another squaring + truncation.
        #
        # Unlike SP2 there is no occupation target to check against: this
        # routine is driven by a Fermi ENERGY, so Tr(X) is an output (the
        # number of occupied states at that energy), not an input. A large
        # idem_err therefore means E_F sits inside a band rather than a gap
        # -- which is exactly the signal needed to mark an energy point as
        # untrustworthy when scanning nu(E).
        trX = real(trace_mpo(X, Ttr))
        trX2 = real(trace_mpo(X2, Ttr))
        idem_err = abs(trX2 - trX)

        if idem_err < tol
            converged = true
            (verbose) && println(
                "McWeeny converged after $nupdates iterations: ",
                "idem_err=$(round(idem_err, digits=10)), Tr(P)=$(round(trX, digits=6))",
            )
            break
        end

        A = add(3 * I_mpo, -2 * X; alg=alg, cutoff=cutoff)
        X = apply(X2, A; alg="zipup", cutoff=cutoff / 10, maxdim=2 * maxdim, truncate_kwargs=(; cutoff, maxdim))
        nupdates += 1

        if verbose
            println(
                "McWeeny $n: Tr(P)=$(round(real(trace_mpo(X, Ttr)), digits=5)), ",
                "idem_err=$(round(idem_err, digits=10)), ",
                "χ=$(maximum(linkdims(X)))",
            )
            flush(stdout)
        end
    end

    if !converged
        # Re-measure so the reported diagnostic describes the X actually
        # returned, not the one from before the final update.
        X2 = apply(X, X; alg="zipup", cutoff=cutoff / 10, maxdim=2 * maxdim, truncate_kwargs=(; cutoff, maxdim))
        trX = real(trace_mpo(X, Ttr))
        idem_err = abs(real(trace_mpo(X2, Ttr)) - trX)
        @warn "fermi_projector_purification did not converge within niter=$niter iterations (tol=$tol, idem_err=$idem_err) — E_F=$fermi may lie inside a band rather than in a gap, or maxdim/cutoff may be too loose."
    end

    return return_info ? (X, (; converged, nupdates, idem_err, Nocc=trX)) : X
end

# `tol` (idempotency) and `occ_tol` (occupation) are RELATIVE tolerances,
# measured against Nocc. Both residuals are extensive -- Tr(X) - Tr(X^2) =
# sum_k lambda_k (1 - lambda_k) runs over Nocc-ish non-converged eigenvalues,
# and occ_err is an error on the occupation itself -- so an absolute bound on
# them means a wildly different demand at different system sizes: 1e-4
# absolute is ~3e-2 relative at g=8 but 8e-13 relative at g=17 (N=1.29e8),
# which no truncated MPO arithmetic can deliver. Relative tolerances ask the
# same question of every size.
function fermi_projector_sp2(sites, H::MPO; Emin, Emax, cutoff=1e-10, maxdim=500, niter=30, alg="zipup", alg_add="directsum", verbose=false, filling=nothing, Nocc=nothing, tol=1e-4, occ_tol=1e-4)
    N    = prod(dim.(sites))

    (isnothing(Nocc)) && (Nocc = Int(round(filling * N)))

    # Scale that turns the extensive residuals below into relative ones. The
    # max() only guards against a division by zero; callers are expected to
    # short-circuit the trivial fillings (Nocc = 0, N) before reaching SP2.
    tol_scale = max(Nocc, 1)

    I_mpo = identity_mpo_like(sites, H; T=eltype(H[1]))

    # Reverse spectral mapping:
    # E = Emin -> 1
    # E = Emax -> 0
    X = add(
        (Emax / (Emax - Emin)) * I_mpo,
        (-1 / (Emax - Emin)) * H;
        alg="directsum",
    )

    # Accumulation type for the traces below. Tr(X) is EXTENSIVE -- it *is*
    # the occupation, of size N -- while the tensor entries are O(1), so it
    # must be accumulated in double precision even when the MPO itself is
    # single precision. trace_mpo defaults its contraction type to the MPO's
    # own eltype; at g=17 (N=1.29e8) that costs a ComplexF32 chain ~3 on the
    # identity and lands the result on a Float32 grid of spacing 4, which by
    # itself puts occ_err and idem_err in the tens and makes any absolute
    # tolerance below that unreachable. In Float64 the same contraction is
    # exact. The cost is length(H) small contractions, negligible next to
    # `apply`. For an MPO that is already double precision this is a no-op.
    Ttr = eltype(X[1]) <: Complex ? ComplexF64 : Float64

    # Element type of the tensor chain itself, used to type the scalars that
    # multiply MPOs below. Deliberately NOT Ttr: that one widens the trace
    # accumulation on purpose, whereas this must match X exactly. An untyped
    # literal times a ComplexF32 MPO can promote the product to ComplexF64 and
    # silently drag the rest of the solve into double precision -- no error, no
    # speedup, and the precision the run reports is then wrong. Int64 happens
    # to be benign under Julia's promotion rules and Float64 is not; typing the
    # scalar removes the need to rely on knowing which is which.
    Telt = eltype(X[1])

    converged = false

    for n in 1:niter
        X2 = apply(X, X; alg=alg, cutoff=cutoff, maxdim=maxdim)

        trX  = real(trace_mpo(X, Ttr))
        trX2 = real(trace_mpo(X2, Ttr))

        # Idempotency error: for an exact projector, Tr(X²) = Tr(X). Cheap
        # (trX/trX2 are already computed for the branch choice below) and
        # branch-independent. Check BEFORE doing this round's squaring/
        # branch update + truncation, so once X is already a good projector
        # we stop instead of letting further squaring-and-truncation rounds
        # erode it for no accuracy gain — niter=30-50 with no such check
        # was letting truncation error accumulate well past convergence.
        # The SIGNED residual is reported alongside, because its sign is a
        # decisive diagnostic that abs() throws away. For Hermitian X with
        # spectrum in [0,1],
        #
        #     Tr(X) - Tr(X^2) = sum_k lambda_k (1 - lambda_k) >= 0
        #
        # every term non-negative, so trX2 - trX must be <= 0 exactly: it is
        # a genuine count of spectral weight that has not yet reached 0 or 1,
        # and it cannot be small by cancellation. A POSITIVE value is
        # therefore impossible for the true quantity and proves the measured
        # residual is dominated by truncation error in the X^2 apply rather
        # than by residual spectral weight -- i.e. that a floor in idem_err
        # is numerical noise, not a near-degenerate manifold. Sign flips
        # between iterations mean the same thing.
        idem_signed = trX2 - trX
        idem_err = abs(idem_signed)
        occ_err  = abs(trX - Nocc)
        idem_rel = idem_err / tol_scale
        occ_rel  = occ_err / tol_scale

        if idem_rel < tol && occ_rel < occ_tol
            converged = true
            (verbose) && println(
                "SP2 converged after $(n-1) iterations: ",
                "idem_err=$(round(idem_err, digits=10)) (rel $(round(idem_rel, sigdigits=3))), ",
                "occ_err=$(round(occ_err, digits=6)) (rel $(round(occ_rel, sigdigits=3)))",
            )
            break
        end

        # Candidate 1: X²
        err_square = abs(trX2 - Nocc)

        # Candidate 2: 2X-X²
        tr_up = 2trX - trX2
        err_up = abs(tr_up - Nocc)

        if err_square <= err_up
            X = X2
            branch = "X²"
        else
            X = add(Telt(2) * X, -X2; alg=alg_add)
            branch = "2X-X²"
        end
        
        truncate!(X, cutoff=cutoff)

        trnew = real(trace_mpo(X, Ttr))

        if verbose
            println(
                # trX/idem_err/occ_err describe X BEFORE this round's update
                # (they are what the convergence test above examined); trnew
                # is the updated X. Labelled distinctly so the two are not
                # read as belonging to the same iterate -- occ_err is NOT
                # |trnew - Nocc|.
                "SP2 $n: branch=$branch, ",
                "Tr(P)=$(round(trX, digits=5)) -> $(round(trnew, digits=5)), ",
                "target=$(round(Nocc, digits=5)), ",
                "idem_err=$(round(idem_err, digits=8)) (rel $(round(idem_rel, sigdigits=3)))$(idem_signed > 0 ? " [SIGN>0: truncation-dominated]" : ""), ",
                "occ_err=$(round(occ_err, digits=8)) (rel $(round(occ_rel, sigdigits=3))), ",
                "χ=$(maximum(linkdims(X)))"
            )
            flush(stdout)
        end
        
        # SP2 is only stable while X stays within [0,1] spectrally. If Nocc
        # falls inside (or splits) a near-degenerate manifold, idem_err
        # stalls instead of shrinking and roundoff-level negative
        # eigenvalues get doubled every "2X-X²" round until they blow past
        # -1, at which point the map diverges and overflows to Inf/NaN --
        # surfacing many iterations later as an opaque eigendecomposition
        # error inside `apply`. Catch it here, at the source, with a
        # diagnosis instead of letting it crash downstream.
        if any(t -> !all(isfinite, array(t)), X)
            error(
                "fermi_projector_sp2 diverged at iteration $n (Nocc=$Nocc): " *
                "X developed Inf/NaN entries. This is the signature of a " *
                "target occupation that falls inside a (near-)degenerate " *
                "manifold, where no idempotent projector of rank Nocc " *
                "exists so idem_err never shrinks and the 2X-X² branch " *
                "amplifies roundoff without bound. Check whether Nocc " *
                "lands inside a degenerate/near-degenerate spectral " *
                "region rather than raising niter or maxdim.",
            )
        end
    end

    if !converged
        # Re-measure so the reported diagnostic describes the X actually
        # returned (loop-local trX/idem_err are out of scope here and would
        # be stale by one update anyway).
        X2 = apply(X, X; alg=alg, cutoff=cutoff, maxdim=maxdim)
        trX = real(trace_mpo(X, Ttr))
        idem_signed = real(trace_mpo(X2, Ttr)) - trX
        idem_err = abs(idem_signed)
        occ_err = abs(trX - Nocc)
        idem_rel = idem_err / tol_scale
        occ_rel  = occ_err / tol_scale
        @warn "fermi_projector_sp2 did not converge within niter=$niter iterations (occ_err=$occ_err [rel $occ_rel vs occ_tol=$occ_tol], idem_err=$idem_err [rel $idem_rel vs tol=$tol], signed=$idem_signed$(idem_signed > 0 ? " -- POSITIVE, so this floor is truncation noise, not residual spectral weight" : ""), Tr(P)=$trX, Nocc=$Nocc) — result may still have significant idempotency/occupation error. Consider raising niter, loosening tol/occ_tol, or checking whether there's a real spectral gap at this filling."
    end

    return X
end

# ---------------------------------------------------------------------------
# Occupied-subspace projector built directly from explicit low-lying
# eigenstates (e.g. from `low_lying_states` in TNhelper.jl), rather than an
# iterative spectral construction: P = sum_{n=1}^{Nocc} |psi_n><psi_n|.
#
# Unlike fermi_projector_purification/fermi_projector_sp2, this is not an
# approximation scheme converging toward a projector — it's an exact sum of
# whatever states are handed in, so its only accuracy limit is how well
# those states themselves approximate the true eigenstates (and, for a
# degenerate manifold, whether they span the correct subspace with the
# right multiplicity). Because a projector only depends on the *subspace*
# spanned by its degenerate eigenstates, not on which orthonormal basis
# spans it, P here is basis-independent within a degenerate manifold even
# though the individual input states are not (see CornerStateMarkersV2.tex
# for why per-state quantities like IPR can still disagree).
# ---------------------------------------------------------------------------
function fermi_projector_eigenstates(ψs::Vector{MPS}, Nocc::Int; cutoff=1e-10, maxdim=10000)
    P = outer(ψs[1]', ψs[1])
    for n in 2:Nocc
        P = add(P, outer(ψs[n]', ψs[n]); alg="directsum")
    end
    truncate!(P; cutoff=cutoff, maxdim=maxdim)
    return P
end
# ---------------------------------------------------------------------------
# Energy-driven SP2 with a FIXED iteration count (finite-temperature projector).
#
# fermi_projector_sp2 chooses each branch by comparing traces against a target
# Nocc. When Nocc does not sit in a gap -- which is the generic situation in
# the sparse edge-state regions, where levels are ~W/2^g apart and a KPM Nocc
# cannot be trusted to the state -- no idempotent projector of that rank
# exists and the branch choice limit-cycles.
#
# Here the branch is chosen from the scalar image y of E_F under the same
# reverse map, so the whole sequence is fixed by E_F before any MPO work:
#     y > 1/2  ->  X^2      (y -> y^2)
#     y <= 1/2 ->  2X - X^2 (y -> 2y - y^2)
# Both maps are monotone on [0,1], so the composition is a monotone smoothed
# step f(E) at E_F. Its local slope at y is >= 1 every step, so the step
# sharpens roughly by sqrt(2) per iteration. Nothing can cycle, and Tr(P) is
# an OUTPUT. The price is that P = f(H) is idempotent only for eigenvalues
# further than ~sigma from E_F: it is a finite-temperature density matrix, and
# a marker computed from it is not guaranteed to be quantized.
#
# Stopping as soon as sigma is reached is deliberate: truncation error injected
# near E_F at step k is multiplied by the slope of the remaining steps (up to
# ~2^((n-k)/2)), so iterations beyond what the target width needs only amplify
# noise. (Niklasson, PRB 66, 155115 (2002) for SP2 at known mu.)
# ---------------------------------------------------------------------------

# Scalar map of the MPO iteration, applied to a single energy.
function sp2_mu_filter(E, Emin, Emax, branches)
    x = (Emax - E) / (Emax - Emin)
    for sq in branches
        x = sq ? x^2 : 2x - x^2
    end
    return x
end

# Branch sequence for E_F, plus the 10-90% width of the resulting f(E), found
# by bisection (f is monotone decreasing in E).
function sp2_mu_branches(fermi, Emin, Emax; niter)
    y = (Emax - fermi) / (Emax - Emin)
    branches = Bool[]
    for _ in 1:niter
        sq = y > 0.5
        push!(branches, sq)
        y = sq ? y^2 : 2y - y^2
    end
    function crossing(level)
        lo, hi = Float64(Emin), Float64(Emax)   # f(lo)=1 > level > f(hi)=0
        for _ in 1:200
            mid = (lo + hi) / 2
            sp2_mu_filter(mid, Emin, Emax, branches) > level ? (lo = mid) : (hi = mid)
        end
        return (lo + hi) / 2
    end
    sigma = crossing(0.1) - crossing(0.9)
    return branches, sigma
end

# Smallest iteration count whose 10-90% width is <= sigma_target.
function sp2_mu_niter(fermi, Emin, Emax; sigma_target, nmax=200)
    for n in 1:nmax
        _, s = sp2_mu_branches(fermi, Emin, Emax; niter=n)
        s <= sigma_target && return n
    end
    error("sp2_mu_niter: sigma_target=$sigma_target not reached in $nmax iterations")
end

function fermi_projector_sp2_mu(sites, H::MPO; fermi, Emin, Emax, niter, cutoff=1e-15, maxdim=500, alg="zipup", alg_add="directsum", verbose=false)
    Emin < fermi < Emax || error("fermi=$fermi outside the window ($Emin, $Emax)")
    branches, sigma = sp2_mu_branches(fermi, Emin, Emax; niter=niter)

    # Same typing rules as fermi_projector_sp2: traces accumulated in double
    # precision, MPO scalars typed to the chain's own eltype.
    Telt = eltype(H[1])
    Ttr = Telt <: Complex ? ComplexF64 : Float64

    I_mpo = identity_mpo_like(sites, H; T=Telt)
    X = add(
        Telt(Emax / (Emax - Emin)) * I_mpo,
        Telt(-1 / (Emax - Emin)) * H;
        alg="directsum",
    )
    truncate!(X; cutoff=cutoff, maxdim=maxdim)

    for (n, sq) in enumerate(branches)
        X2 = apply(X, X; alg=alg, cutoff=cutoff, maxdim=maxdim)
        X = sq ? X2 : add(Telt(2) * X, -X2; alg=alg_add)
        truncate!(X; cutoff=cutoff, maxdim=maxdim)

        if any(t -> !all(isfinite, array(t)), X)
            error("fermi_projector_sp2_mu diverged at iteration $n (fermi=$fermi): X has Inf/NaN. " *
                  "Most likely (Emin, Emax) does not bracket the spectrum.")
        end

        if verbose
            println("SP2mu $n/$niter: branch=$(sq ? "X²" : "2X-X²"), ",
                    "Tr(P)=$(round(real(trace_mpo(X, Ttr)), digits=5)), χ=$(maximum(linkdims(X)))")
            flush(stdout)
        end
    end

    # Diagnostics only -- nothing is stopped on them. idem_err is expected to
    # be O(number of levels within ~sigma of E_F), not small.
    X2 = apply(X, X; alg=alg, cutoff=cutoff, maxdim=maxdim)
    trX = real(trace_mpo(X, Ttr))
    idem_err = trX - real(trace_mpo(X2, Ttr))
    chi = maximum(linkdims(X))

    return X, (; Nocc=trX, idem_err, niter, branches, sigma, chi, saturated=chi >= maxdim)
end
