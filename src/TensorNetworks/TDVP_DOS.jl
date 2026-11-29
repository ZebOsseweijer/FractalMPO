using ITensors, ITensorMPS, LinearAlgebra, CUDA
using Adapt, Random, Statistics


# ---------------------------------------------------------------------------
#   Time step from a Nyquist-type bound on the bandwidth. 
# ---------------------------------------------------------------------------
function choose_dt(Emin, Emax; safety::Real=0.25)
    bandwidth = Emax - Emin
    iszero(bandwidth) && error("Emin and Emax must be different")

    dt_nyquist = 2π / bandwidth
    return safety * dt_nyquist
end

# ---------------------------------------------------------------------------
#   Gaussian time-domain window: the TDVP-side analogue of KPM's Jackson
#   kernel. exp(-(t/τ)²) has Fourier transform τ√π·exp(-E²τ²/4), so windowing
#   a single delta-function contribution at E=Eᵢ turns it into an exactly
#   normalized Gaussian of width σ_E = √2/τ centered at Eᵢ (NOT σ_E = 1/τ --
#   check the exact Fourier pair before assuming a broadening scale).
# ---------------------------------------------------------------------------
gaussian_window(t, τ) = exp(-(t / τ)^2)

function apply_window(g::AbstractVector, ts::AbstractVector; τ::Real)
    return g .* gaussian_window.(ts, τ)
end

function _trapz(x::AbstractVector, y::AbstractVector)
    s = zero(eltype(y))
    for i in 1:(length(x) - 1)
        s += (y[i] + y[i + 1]) * (x[i + 1] - x[i]) / 2
    end
    return s
end

"""
    dos_tdvp_tn(sites, H_mpo; kwargs...) -> g_t, ts, dt, bond_dims

Real-time-evolution + quantum-typicality estimate of
`g(t) = Tr[e^{-iHt}]/N ≈ <φ|e^{-iHt}|φ>` for one or more random "typical"
states `|φ>`, via 2-site TDVP (`ITensorMPS.tdvp`, bond growth allowed and
capped by `maxdim`/`cutoff`, the direct analogue of KPM's `xmax`/`cutoff`).

Feed the returned `(g_t, ts)` to [`reconstruct_dos_tdvp`](@ref) to get DOS(E).

`bond_dims[k]` is the maximum bond dimension (over samples) reached by time
`ts[k]` -- the TDVP analogue of `dos_kpm_tn`'s per-moment `bond_dims`, and the
key diagnostic for whether real-time bond growth is gentler than Chebyshev-
order growth for a given Hamiltonian (this is untested in general and must be
checked, not assumed).

`nsamples > 1` averages `g(t)` over independent typical-state draws and is
meant for empirically checking the O(1/sqrt(N)) typicality-error argument at
small system sizes; `nsamples=1` is intended for production runs where N is
astronomically large (e.g. N=3^17).
"""
function dos_tdvp_tn(sites, H_mpo; Emin=:none, Emax=:none,
                      dt=:none, Nt::Integer=500,
                      maxdim::Integer=100000, cutoff::Real=1e-10, T::Type=ComplexF64,
                      nsite::Integer=2, updater_backend::AbstractString="exponentiate",
                      nsamples::Integer=1, rng::AbstractRNG=Random.default_rng(),
                      verbose::Bool=false, log_every::Integer=20, gc_every::Integer=log_every)
    @assert Nt ≥ 1
    @assert nsamples ≥ 1
    @assert length(sites) == length(H_mpo)

    ((Emin == :none) || (Emax == :none)) && ((Emin, Emax) = _estimate_spectral_bounds(sites, H_mpo))
    dt = dt == :none ? choose_dt(Emin, Emax) : dt

    ts = collect(0:Nt) .* dt

    g_samples = zeros(T, nsamples, Nt + 1)
    bond_dims_samples = zeros(Int, nsamples, Nt + 1)

    t_start = time()

    for s in 1:nsamples
        phi0 = to_device_like(typical_mps(sites; T=T, rng=rng), H_mpo)
        psi = phi0

        g_samples[s, 1] = one(T)
        bond_dims_samples[s, 1] = maximum(bonddims(psi))

        for k in 1:Nt
            psi = tdvp(H_mpo, -im * dt, psi;
                       nsteps=1, cutoff=cutoff, maxdim=maxdim,
                       nsite=nsite, updater_backend=updater_backend,
                       normalize=true)

            g_samples[s, k + 1] = inner(phi0, psi)
            bond_dims_samples[s, k + 1] = maximum(bonddims(psi))

            (verbose) && println("sample=$s t=$k/$Nt : bond dim max: $(bond_dims_samples[s, k+1]), " *
                                  "g(t)=$(g_samples[s, k+1])")

            if log_every > 0 && (k % log_every == 0 || k == Nt)
                elapsed = time() - t_start
                println("TDVP sample=$s/$nsamples  t=$k/$Nt : bond dim max: $(bond_dims_samples[s, k+1]), " *
                        "g(t)=$(g_samples[s, k+1]), elapsed: $(round(elapsed; digits=1)) s")
                flush(stdout)
            end

            if gc_every > 0 && k % gc_every == 0
                GC.gc(false)
                CUDA.functional() && CUDA.reclaim()
            end
        end
    end

    g_t = vec(mean(g_samples; dims=1))
    bond_dims = vec(maximum(bond_dims_samples; dims=1))

    return g_t, ts, dt, bond_dims
end

dos_tdvp_tn_gpu(sites, H_mpo; kwargs...) = run_gpu(dos_tdvp_tn, sites, H_mpo; kwargs...)


"""
    reconstruct_dos_tdvp(g, ts, energies, N; τ, renormalize=true, T=Float64) -> dos

`DOS(E) = Σᵢδ(E-Eᵢ) = (N/2π)∫dt e^{iEt}g(t)`, normalized so `∫DOS(E)dE = N`
(matching KPM's convention). `g(-t) = g(t)*` (Hermiticity of H) folds the
two-sided integral onto the TDVP-sampled one-sided branch:
`DOS(E) = (N/π)·Re[∫₀^∞ dt e^{iEt}g_window(t)]`, evaluated here by a direct
trapezoid sum over the sampled `g(t_k)` (no FFT library in this project;
revisit only if this direct sum is shown to dominate cost).

`τ` is the Gaussian window width applied to `g(t)` before the sum -- the
TDVP-side analogue of KPM's Jackson-kernel order. Windowing turns each
delta-function contribution into an exactly normalized Gaussian of width
`σ_E = √2/τ` (see [`gaussian_window`](@ref); NOT `σ_E = 1/τ`).

`renormalize=true` rescales the result by `N / ∫dos dE` and prints the
rescaling factor: a diagnostic of `t_max`/`τ` truncation bias, not a silent
correction, so a large factor is a sign to increase `Nt`/`t_max` or `τ`.
"""
function reconstruct_dos_tdvp(g::AbstractVector, ts::AbstractVector, energies::AbstractVector,
                               N::Integer; τ::Real, renormalize::Bool=true, T::Type=Float64)
    @assert length(g) == length(ts)

    dt = ts[2] - ts[1]
    gw = apply_window(g, ts; τ=τ)

    dos = zeros(T, length(energies))

    for (j, E) in enumerate(energies)
        acc = zero(Complex{T})
        for k in eachindex(ts)
            wk = (k == 1) ? T(0.5) : T(1.0)          # trapezoid endpoint weight (t=0 counted once)
            acc += wk * cis(T(E) * ts[k]) * gw[k]
        end
        dos[j] = T(N) / T(pi) * real(acc) * dt
    end

    if renormalize
        raw_integral = _trapz(energies, dos)
        factor = T(N) / raw_integral
        println("reconstruct_dos_tdvp: renormalization factor = $factor " *
                "(size away from 1 indicates t_max/τ truncation bias)")
        dos .*= factor
    end

    return dos
end

"""
    reconstruct_nocc_tdvp(dos, energies, N; T=Float64) -> ν, Nocc

Cumulative trapezoid integral of an already-reconstructed `dos` array,
returning `(ν, Nocc)` with the same contract as KPM's `reconstruct_nocc`
(`ν` the occupied filling fraction, `Nocc = round(Int, ν*N)`), so it can
serve the same role in the RSCN pipeline. Requires `energies` to be a grid
fine enough for the integral to be accurate -- which the RSCN filling scan
already needs regardless of DOS method.
"""
function reconstruct_nocc_tdvp(dos::AbstractVector, energies::AbstractVector, N::Integer; T::Type=Float64)
    Ne = length(energies)
    ν = zeros(T, Ne)

    cum = zero(T)
    for j in 2:Ne
        cum += (dos[j - 1] + dos[j]) * (energies[j] - energies[j - 1]) / 2
        ν[j] = cum / N
    end

    Nocc = round.(Int, ν .* N)
    return ν, Nocc
end
