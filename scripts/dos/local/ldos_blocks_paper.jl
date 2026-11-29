using LinearAlgebra, SparseArrays, ITensors, ITensorMPS
using Plots
using JLD2, Printf, Random

using FractalMPO

# ============================================================
# Block-resolved LDOS of the UPPER triangle (leading digit 1) on the same blocks as
# hybrid_local_C_paper.jl (nfree = 4 free digits per block_chern_marker call, scales 0:g-5,
# stitched prefixes of length g-4-s).
#
#   ρ(r; E0) = Σ_k |ψ_k(r)|² δ_N(E0; E_k),  δ_N the Jackson KPM delta,
#
# i.e. the |ψ|² of the states within the resolution around E0. The resolution is set by W:
# Nmom is the smallest number of moments for which the Jackson peak at E0 holds 65% of its
# weight in [E0 - W/2, E0 + W/2] (kpm_nmom_for_width). Moments μ[r, n] = <r|T_{n-1}(H̃)|r> are
# exact (sparse vector recursion, sparse_diagonal_moments) and cached, so other (E0, W) with
# Nmom <= stored only reconstruct.
#
#   julia -t 16 ldos_blocks_paper.jl [g] Nocc_1 E0_1 W_1 [Nocc_2 E0_2 W_2 ...]   (default g = 10)
#
# Nocc only labels the output (E0 is normally the mid-gap E_F of that filling, as the local-C runs):
# <root>/Nocc<n>/ldos_sites_*.jld2 and <root>/Nocc<n>/scale<s>/ldos_g<g>_Nocc<n>_W<W>_s<s>[_log].{jld2,pdf}
#
# env: LDOS_ROOT    output root (default resultsdir("ldos_blocks_paper"); set it when run from a worktree)
#      LDOS_WINDOW  window_*.jld2 with exact eigenvectors (Psi): compare ρ with Σ_k |ψ_k|² δ_N for
#                   every E0 inside the window, with a rigorous bound on the out-of-window part
#      LDOS_MPS     number of sites for the MPS-route cross-check (kpm_block_moments_mps), default 0
#      LDOS_LOG     1: colour by log10 of the block LDOS (default 0, linear from 0)
# ============================================================

args = ARGS
g = length(args) % 3 == 1 ? parse(Int, popfirst!(args)) : 10
(!isempty(args) && length(args) % 3 == 0) || error("Usage: julia ldos_blocks_paper.jl [g] Nocc_1 E0_1 W_1 [Nocc_2 E0_2 W_2 ...]")
noccs = [parse(Int, args[i]) for i in 1:3:length(args)]
pairs = [(parse(Float64, args[i+1]), parse(Float64, args[i+2])) for i in 1:3:length(args)]

frac = 0.65
logplot = get(ENV, "LDOS_LOG", "0") == "1"
nfree = 4
rootdir = get(ENV, "LDOS_ROOT", resultsdir("ldos_blocks_paper"))
mkpath(rootdir)

tri_shape(word) = (tri = digits_to_triangle(word; d=3); Shape([p[1] for p in tri], [p[2] for p in tri]))
say(x) = (println(x); flush(stdout))

sites = siteinds("Qudit", g; dim=3)
N = 3^g
idx = collect(1:3^(g-1))       # words starting with 1 come first in index_to_digits order
H = sierpinski_gasket_flux_mpo(sites, pi / 6)
t = time()
Hs = sparse_hamiltonian_from_mpo(sites, H)
Emax = maximum(sum(abs, Hs; dims=2)); Emin = -Emax       # Gershgorin, as sp2_p0_cache.jl
scale, center = (Emax - Emin) / 1.99, (Emax + Emin) / 2  # sparse_diagonal_moments convention (eps = 0.01)
say(@sprintf("g=%d, N=%d, Hs nnz %d (%.0fs), bound ±%.4f, scale %.4f, %d threads",
             g, N, nnz(Hs), time() - t, Emax, scale, Threads.nthreads()))

nmoms = [kpm_nmom_for_width(E0, W; scale, center, frac) for (E0, W) in pairs]
for ((E0, W), (Nm, wt, Ng)) in zip(pairs, nmoms)
    say(@sprintf("  E0=%+.6f W=%.4g: Nmom=%d (weight %.4f in W, Gaussian estimate %d)", E0, W, Nm, wt, Ng))
end
Nmax = maximum(first.(nmoms))

# ---- moments: reuse the largest cached set if it is long enough ----
cached = filter(f -> occursin(Regex("^moments_g$(g)_Nmom\\d+\\.jld2\$"), f), readdir(rootdir))
Nc = isempty(cached) ? 0 : maximum(parse(Int, match(r"Nmom(\d+)", f)[1]) for f in cached)
if Nc >= Nmax
    mf = joinpath(rootdir, "moments_g$(g)_Nmom$(Nc).jld2")
    μ, sc_c = jldopen(f -> (f["μ"], f["scale"]), mf)
    abs(sc_c - scale) < 1e-12 || error("cached moments have scale $sc_c, expected $scale")
    say("loaded $(size(μ, 2)) moments from $(basename(mf))")
else
    t = time()
    μ, _, _ = sparse_diagonal_moments(Hs, idx; Emin, Emax, Nmom=Nmax)
    say(@sprintf("sparse_diagonal_moments: %d sites x %d moments in %.0fs", length(idx), Nmax, time() - t))
    jldsave(joinpath(rootdir, "moments_g$(g)_Nmom$(Nmax).jld2"); μ, scale, center, Emin, Emax, g, idx)
end

# ---- checks on the moments ----
say(@sprintf("  sum rules: max|μ_0 - 1| = %.1e, max|μ_1 - H_rr/scale| = %.1e",
             maximum(abs, μ[:, 1] .- 1), maximum(abs, μ[:, 2] .- real.(diag(Hs)[idx] .- center) ./ scale)))
p3 = c3_perm(g)
js = sort(unique(rand(Random.Xoshiro(1), idx, 6)))
μrot, _, _ = sparse_diagonal_moments(Hs, vcat(p3[js], p3[p3[js]]); Emin, Emax, Nmom=size(μ, 2), showprogress=false)
say(@sprintf("  C3: max|μ(Rr) - μ(r)| over %d sites and both rotations = %.1e", length(js),
             maximum(abs, μrot .- vcat(μ[js, :], μ[js, :]))))
nmps = parse(Int, get(ENV, "LDOS_MPS", "0"))
for r in (nmps == 0 ? Int[] : idx[round.(Int, range(1, length(idx); length=nmps))])
    t0 = time()
    μm, _, _, dims = kpm_block_moments_mps(sites, H, index_to_digits(r, g; d=3); Emin, Emax, Nmom=size(μ, 2),
                                           cutoff=1e-14, showprogress=false)
    dev = abs.(real.(μm[1, 1, :]) .- μ[r, :])
    say(@sprintf("  MPS route site %d: max|Δμ| n<=50 %.1e, n<=150 %.1e, all %.1e; chi at n=50/150/end %d/%d/%d (%.0fs)",
                 r, maximum(dev[1:min(50, end)]), maximum(dev[1:min(150, end)]), maximum(dev),
                 dims[min(50, end)], dims[min(150, end)], dims[end], time() - t0))
end

δN(E0, Ek, Nm) = reconstruct_dos([cos((n - 1) * acos((Ek - center) / scale)) for n in 1:Nm], [E0], scale, center; T=Float64)[1]
win = haskey(ENV, "LDOS_WINDOW") ? JLD2.load(ENV["LDOS_WINDOW"]) : nothing

for (Nocc, (E0, W), (Nmom, wt, _)) in zip(noccs, pairs, nmoms)
    say(@sprintf("\n=== Nocc=%d, E0=%+.6f, W=%.4g: Nmom=%d, weight %.4f ===", Nocc, E0, W, Nmom, wt))
    ρ = reconstruct_ldos(view(μ, :, 1:Nmom), [E0], scale, center; T=Float64)[:, 1]
    say(@sprintf("  per-site LDOS: min %.3e, max %.3e, mean %.4e (1/energy per site)", minimum(ρ), maximum(ρ), sum(ρ) / length(ρ)))

    if win !== nothing && minimum(win["E"]) < E0 < maximum(win["E"])
        Ew, Psi = win["E"], win["Psi"]
        ρex = abs2.(view(Psi, idx, :)) * [δN(E0, Ek, Nmom) for Ek in Ew]
        Eout = vcat(range(Emin, minimum(Ew); length=2000), range(maximum(Ew), Emax; length=2000))
        bound = maximum(δN(E0, Ek, Nmom) for Ek in Eout)
        say(@sprintf("  window check (%d exact states in [%.4f, %.4f]): max|ρ - ρ_exact| = %.2e, min(ρ - ρ_exact) = %+.1e, bound from states outside = %.2e",
                     length(Ew), extrema(Ew)..., maximum(abs, ρ .- ρex), minimum(ρ .- ρex), bound))
    end

    Dfull = zeros(Float64, N)
    Dfull[idx] .= ρ
    D = MPS(ITensor(reshape(Dfull, ntuple(_ -> 3, g)), reverse(sites)...), sites; cutoff=0.0, maxdim=N)
    say(@sprintf("  D MPS chi=%d, round trip max|Δ| = %.1e", maxlinkdim(D), maximum(abs, mps_dense(sites, D) .- Dfull)))

    tag0 = "Nocc$(Nocc)_W$(W)"
    edir = joinpath(rootdir, "Nocc$(Nocc)")
    mkpath(edir)
    jldsave(joinpath(edir, "ldos_sites_g$(g)_$(tag0).jld2"); ρ, idx, Nocc, E0, W, Nmom, weight=wt, frac, scale, center, g)

    smax = g - nfree - 1
    ldos_by_scale = Dict{Int,Vector{Float64}}()
    for s in 0:smax
        m = g - nfree - s
        prefixes = m == 1 ? [[1]] : [vcat(1, index_to_digits(k, m - 1; d=3)) for k in 1:3^(m-1)]
        blocks = Vector{Vector{Int}}()
        ldos = Float64[]
        for prefix in prefixes
            vals, words = block_chern_marker(sites, D, prefix, s)   # block mean of the diagonal D
            append!(blocks, [vcat(prefix, w) for w in words])
            append!(ldos, real.(vals))
        end
        ldos_by_scale[s] = ldos
        vals_all, words_all = block_chern_marker(sites, D, [1], s)
        @assert [vcat(1, w) for w in words_all] == blocks
        say(@sprintf("  scale %d (%d sites/block, %d blocks): stitched vs single max|Δ|=%.1e  mean=%.4e  max=%.4e",
                     s, 3^s, length(blocks), maximum(abs.(ldos .- real.(vals_all))), sum(ldos) / length(ldos), maximum(ldos)))

        p = plot(tri_shape.(blocks);
            fill_z=permutedims(logplot ? log10.(max.(ldos, 1e-300)) : ldos), color=:inferno,
            clims=logplot ? log10.(extrema(max.(ldos, 1e-300))) : (0, maximum(ldos)),
            linewidth=s <= 1 ? 0 : 0.3, linecolor=:black,
            aspect_ratio=:equal, axis=false, grid=false,
            legend=false, colorbar=true, colorbar_title=logplot ? "log10 block LDOS (1/energy per site)" : "block LDOS (1/energy per site)",
            title=@sprintf("g=%d, Nocc=%d, E0=%.4f, W=%g (%d%%, Nmom=%d), upper triangle, scale=%d (%d sites/block)",
                           g, Nocc, E0, W, round(Int, 100frac), Nmom, s, 3^s),
            titlefontsize=10, size=(1000, 900))
        length(prefixes) <= 27 && plot!(p, tri_shape.(prefixes); fillalpha=0, linewidth=1.5, linecolor=:white, label=false)

        outdir = joinpath(edir, "scale$(s)")
        mkpath(outdir)
        tag = "g$(g)_$(tag0)_s$(s)"
        jldsave(joinpath(outdir, "ldos_$tag.jld2"); blocks, ldos, prefixes, Nocc, E0, W, Nmom, g, scale=s, nfree)
        savefig(p, joinpath(outdir, "ldos_$tag$(logplot ? "_log" : "").pdf"))
    end
    for s in 0:smax-1
        coarse = vec(sum(reshape(ldos_by_scale[s], 3, :); dims=1)) ./ 3
        say(@sprintf("  scale %d -> %d coarse-graining: max|Δ|=%.1e", s, s + 1, maximum(abs.(coarse .- ldos_by_scale[s+1]))))
    end
    say("Saved to $edir")
end
