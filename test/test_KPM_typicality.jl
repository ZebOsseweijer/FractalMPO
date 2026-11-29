using ITensors, ITensorMPS, LinearAlgebra
using Random, Statistics

using FractalMPO

# ---------------------------------------------------------------------------
# Feasibility check for stochastic-trace ("typicality") KPM via MPS
# propagation (dos_kpm_mps_typical, TDVP_DOS.jl) against the operator-MPO
# approach's cuSOLVER wall (InexactErrorDiagnostic.md). "Dumb" (uniformly
# random) sampling only -- no edge-targeted probe vectors. g=5 (N=243) so a
# dense reference is exact and cheap.
#
# What this checks:
#   1. does the moment error shrink as nsamples grows? (confirms the
#      Hutchinson estimator + recursion are implemented correctly)
#   2. does bond dimension stay small? (sanity check on the mechanism --
#      expected to be small at this tiny scale regardless, not evidence
#      about g=17 behavior)
# ---------------------------------------------------------------------------

function main(g)
    phi = pi / 6
    T = ComplexF64
    Nmom = 100

    sites = siteinds("Qudit", g; dim=3)
    H = sierpinski_gasket_flux_mpo(sites, phi)
    N = 3^g

    H_dense = mpo_dense(H, sites)
    Hh = Hermitian((H_dense + H_dense') / 2)
    evals = eigvals(Hh)
    Emin, Emax = extrema(real.(evals))
    println("g=$g, N=$N, phi=$phi: dense spectrum in [$Emin, $Emax]")

    # Exact moments: same rescaling dos_kpm_mps_typical/rescale_mpo will use
    # internally (eps=0.01 default), applied directly to the dense eigenvalues.
    eps_pad = 0.01
    scale_exact = (Emax - Emin) / (2 - eps_pad)
    center_exact = (Emax + Emin) / 2
    x = (real.(evals) .- center_exact) ./ scale_exact
    @assert maximum(abs.(x)) < 1 "rescaled spectrum leaves [-1,1], check eps_pad"

    mu_exact = zeros(Float64, Nmom)
    t0, t1 = ones(length(x)), copy(x)
    mu_exact[1] = mean(t0)
    if Nmom > 1
        mu_exact[2] = mean(t1)
        for n in 3:Nmom
            t2 = 2 .* x .* t1 .- t0
            mu_exact[n] = mean(t2)
            t0, t1 = t1, t2
        end
    end

    # Diagnostic: how much of the spectral weight sits in a (near-)degenerate
    # cluster at E=0 (the known phi=pi/6 flat band)? A macroscopic flat-band
    # fraction contributes coherently to every even T_n(0), which can inflate
    # the estimator's variance well beyond the naive "smooth DOS" 1/sqrt(N)
    # heuristic -- this is what we're checking for below, not assuming.
    flat_frac = count(e -> abs(e) < 1e-6, evals) / N
    println("flat-band fraction (|E|<1e-6): $flat_frac")

    println("\nR (nsamples) | max err | rms err | argmax n | mean bond dim | max bond dim")
    for R in (1, 4, 16, 64)
        rng = Random.Xoshiro(1234 + R)  # independent draw per R, not a continuing stream
        mu_R, scale, center, bond_dims = dos_kpm_mps_typical(sites, H; Emin=Emin, Emax=Emax, Nmom=Nmom,
                                                              nsamples=R, xmax=1000, cutoff=1e-10, T=T,
                                                              rng=rng, log_every=0)
        @assert isapprox(scale, scale_exact; rtol=1e-6) "scale mismatch: $scale vs $scale_exact"
        @assert isapprox(center, center_exact; rtol=1e-6) "center mismatch: $center vs $center_exact"

        diffs = abs.(mu_R .- mu_exact)
        err, n_max = findmax(diffs)
        rms = sqrt(mean(diffs .^ 2))
        println("$(lpad(R,12)) | $(lpad(round(err; sigdigits=4), 8)) | $(lpad(round(rms; sigdigits=4), 8)) | " *
                "$(lpad(n_max, 8)) | $(lpad(round(mean(bond_dims); digits=1), 14)) | $(lpad(maximum(bond_dims), 12))")
    end
end

for g in (5, 8)
    println("\n=== g=$g ===")
    main(g)
end
