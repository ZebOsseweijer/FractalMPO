using LinearAlgebra, ITensors, ITensorMPS
using Plots
using Adapt
using JLD2, Printf, Random

using FractalMPO

# ============================================================
# Block local Chern marker of the UPPER triangle (leading digit 1) at every
# averaging scale, from the hybrid projectors P(n) = P0 + sum |m><m| of
# window_projector_mpo.jl (Pwin_*.jld2). As scan_local_chern_blocks.jl, but
# with 4 free digits per block_chern_marker call: at scale s the prefixes are
# all words of length m = g - 4 - s starting with 1, stitched into the
# 3^(g-1-s) blocks of 3^s sites covering the upper triangle.
#
#   julia hybrid_local_C_paper.jl [Λ] <Pwin_1.jld2> [Pwin_2.jld2 ...]   (default Λ=5)
#
# Saved to resultsdir("hybrid_local_C_paper")/Nocc<n>/: D (diagonal of C_op,
# shared by all scales) and per scale<s>/ the stitched blocks + plot.
# ============================================================

length(ARGS) >= 1 || error("Usage: julia hybrid_local_C_paper.jl [Λ] <Pwin_1.jld2> [Pwin_2.jld2 ...]")
Λarg = tryparse(Float64, ARGS[1])
Λ = something(Λarg, 5.0)
pwinfiles = Λarg === nothing ? ARGS : ARGS[2:end]
isempty(pwinfiles) && error("no Pwin files given")
Λtag = isinteger(Λ) ? string(Int(Λ)) : string(Λ)

T, c = ComplexF64, 1e-12
maxdim = 2000
nfree = 4
rootdir = get(ENV, "HLC_ROOT", resultsdir("hybrid_local_C_paper"))   # HLC_ROOT: when run from a worktree

tri_shape(word) = (tri = digits_to_triangle(word; d=3); Shape([p[1] for p in tri], [p[2] for p in tri]))
say(x) = (println(x); flush(stdout))

# Independent single-site check of chern_marker_diagonal: P, Q and the trig ops
# are Hermitian, so <r|O1 O2 O3 O4 O5|r> = inner(ψL', O3, ψR) with ψL = O2 O1|r>,
# ψR = O4 O5|r>, applied without truncation (bond <= chi(Q)*2).
function marker_site(sites, P, X, Y, word; T, Λ)
    Q = add(identity_mpo(sites; T=T), -one(T) * P; alg="directsum")
    sX, cX = trig_ops(sites, X, Λ); sY, cY = trig_ops(sites, Y, Λ)
    r = basis_state_mps(sites, word; T=T)
    ap(O, ψ) = apply(O, ψ; alg="naive", truncate=false)
    ring(O1, O2, O3, O4, O5) = inner(ap(O2, ap(O1, r))', O3, ap(O4, ap(O5, r)))
    Ci(a, b) = ring(Q, a, P, b, Q) - ring(P, a, Q, b, P)
    el(O) = mpo_element(sites, O, word, word)
    sx, cx, sy, cy = el(sX), el(cX), el(sY), el(cY)
    return 2π * Λ^2 * im * (cx * cy * Ci(sX, sY) + sx * sy * Ci(cX, cY) - cx * sy * Ci(sX, cY) - sx * cy * Ci(cX, sY))
end

for pwinfile in pwinfiles
    d = JLD2.load(pwinfile)
    P, sites, Nocc, trP, idem = d["P"], d["sites"], d["Nocc"], d["trP"], d["idem"]
    g = length(sites); N = 3^g
    smax = g - nfree - 1          # prefix [1] alone
    say(@sprintf("\n=== %s: g=%d Nocc=%d  Tr(P)-n=%+.1e  Tr(P^2)-Tr(P)=%+.1e  chi=%d, Λ=%s ===",
                     basename(pwinfile), g, Nocc, trP - Nocc, idem, maxlinkdim(P), Λtag))

    X_mpo = position_mpo(sites, :x; T=T)
    Y_mpo = position_mpo(sites, :y; T=T)
    # <r|C|r> on the upper triangle by ring contractions (chern_marker_operator's
    # C_op OOMs at g=10), embedded in the full gasket with zeros elsewhere and
    # turned into the D MPS that block_chern_marker reads.
    t = time()
    Dup, wup = chern_marker_diagonal(sites, P, X_mpo, Y_mpo; T=T, Λ=Λ, prefix=[1])
    say(@sprintf("  chern_marker_diagonal: %.0fs, max|Im| %.1e, max|Re| %.3e", time() - t,
                 maximum(abs ∘ imag, Dup), maximum(abs ∘ real, Dup)))
    t = time()
    js = sort(unique(rand(Random.Xoshiro(Nocc), 1:length(wup), 8)))
    dspot = [abs(marker_site(sites, P, X_mpo, Y_mpo, vcat(1, wup[j]); T=T, Λ=Λ) - Dup[j]) for j in js]
    say(@sprintf("  single-site check on %d sites: max|Δ| = %.1e (%.0fs)", length(js), maximum(dspot), time() - t))

    Dfull = zeros(T, N)
    Dfull[1:3^(g-1)] .= Dup      # words starting with 1 come first in index_to_digits order
    D = MPS(ITensor(reshape(Dfull, ntuple(_ -> 3, g)), reverse(sites)...), sites; cutoff=0.0, maxdim=N)
    say(@sprintf("  D MPS chi=%d, round trip max|Δ| = %.1e", maxlinkdim(D), maximum(abs, mps_dense(sites, D) .- Dfull)))

    filldir = joinpath(rootdir, "Nocc$(Nocc)")
    mkpath(filldir)
    jldsave(joinpath(filldir, "D_g$(g)_Nocc$(Nocc)_Lambda$(Λtag).jld2");
            D, Dup, words=wup, sites, Λ, g, Nocc, trP, idem, pwinfile=basename(pwinfile))

    A_site = sqrt(3) / 4 / N
    chern_by_scale = Dict{Int,Vector{Float64}}()
    for scale in 0:smax
        m = g - nfree - scale
        prefixes = m == 1 ? [[1]] : [vcat(1, index_to_digits(k, m - 1; d=3)) for k in 1:3^(m-1)]

        blocks = Vector{Vector{Int}}()   # full word prefix ∘ w of each block
        chern = Float64[]
        for prefix in prefixes
            vals, words = block_chern_marker(sites, D, prefix, scale)
            append!(blocks, [vcat(prefix, w) for w in words])
            append!(chern, real.(vals) ./ A_site)
        end
        chern_by_scale[scale] = chern

        # Cross-check: the stitched prefixes must equal one call on prefix [1]
        # with g - 1 - scale free digits (same blocks, index_to_digits order).
        vals_all, words_all = block_chern_marker(sites, D, [1], scale)
        @assert [vcat(1, w) for w in words_all] == blocks
        say(@sprintf("  scale %d (%d sites/block, %d blocks, %d prefixes): stitched vs single max|Δ|=%.1e  mean=%+.4f  max|.|=%.4f",
                         scale, 3^scale, length(blocks), length(prefixes),
                         maximum(abs.(chern .- real.(vals_all) ./ A_site)), sum(chern) / length(chern), maximum(abs.(chern))))

        cmax = maximum(abs.(chern))
        p = plot(tri_shape.(blocks);
            fill_z=permutedims(chern), color=:balance, clims=(-cmax, cmax),
            linewidth=scale <= 1 ? 0 : 0.3, linecolor=:black,
            aspect_ratio=:equal, axis=false, grid=false,
            legend=false, colorbar=true, colorbar_title="block local Chern marker",
            title="g=$g, Nocc=$Nocc, upper triangle, scale=$scale ($(3^scale) sites/block), Λ=$Λtag",
            size=(1000, 900))
        length(prefixes) <= 27 && plot!(p, tri_shape.(prefixes); fillalpha=0, linewidth=1.5, linecolor=:black, label=false)

        outdir = joinpath(filldir, "scale$(scale)")
        mkpath(outdir)
        tag = "g$(g)_Nocc$(Nocc)_s$(scale)_Lambda$(Λtag)"
        jldsave(joinpath(outdir, "blocks_$tag.jld2");
                blocks, chern, prefixes, Λ, g, Nocc, scale, nfree, pwinfile=basename(pwinfile))
        savefig(p, joinpath(outdir, "blocks_$tag.png"))
    end

    # Bookkeeping check: each scale-(s+1) block is the mean of its 3 children at scale s.
    for scale in 0:smax-1
        coarse = vec(sum(reshape(chern_by_scale[scale], 3, :); dims=1)) ./ 3
        say(@sprintf("  scale %d -> %d coarse-graining: max|Δ|=%.1e", scale, scale + 1,
                         maximum(abs.(coarse .- chern_by_scale[scale+1]))))
    end
    say("Saved to $filldir")
end
