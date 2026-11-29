using Plots, Plots.PlotMeasures, LinearAlgebra
using Printf, Statistics
using JLD2

using FractalMPO

# ============================================================
# Paper k-space figures (g=10, flux pi/6) from the TN KPM moments of
# scripts/local_kspace/cluster/paper_kspace_moments_g10.jl:
#
#   kspace_bz_L<L>_g10.pdf     : A(k,E), Γ–K–M–Γ for L/a ∈ Ls, full band (one file per L)
#   kspace_regions_g10.pdf     : A_B(kx,E) around E_F, rows = fillings, columns = regions
#   kspace_paper_g10.pdf       : composite [[a,a,b,c,d,e],[a,a,f,g,h,i]]
#
# Gauge caveat: with flux, absolute k positions and the k ↔ −k asymmetry are gauge
# dependent; slopes and in-gap weight are not.
#
#   GKSwstype=100 julia scripts/local_kspace/local/plot_paper_kspace_g10.jl
#   MOMENTS=sparse65536 ...   # exact sparse moments of paper_kspace_sparse_moments_g10.jl
#                             # (moments_sparse_Nmom65536/, outputs *_sparse65536); BZ paths fall
#                             # back to the TN moments while the sparse ones are missing
# ============================================================

g = 10
a = 2.0^(-g)
fills = [(25695, -0.178039), (42870, 1.567158)]   # (Nocc, mid-gap E_F) as in the LDOS/local-C maps
# energy window per filling: (−1, 1) at 25695; at 42870 bounded by the two low-intensity
# bands of A_B (minima at 1.4276 and 1.6245, identical in all four blocks)
Ewin = [(-1.0, 1.0), (1.42, 1.635)]
Ebz = collect(range(-2.85, 2.85; length=1141))
# BZ figures (sparse only): nfine_bz sub-bins per Ebz bin, drawn tall at high dpi so rows ≈ pixels;
# the composite panel keeps the Ebz bins
nfine_bz_sp, dpi_bz_sp = 4, 450
# display grid per filling, ~1 row per pixel; where the kernel FWHM is below the display step
# (sparse moments: FWHM ≈ 1.45e-4) A is bin-averaged, so each row shows its integrated weight
# instead of an aliased sample of isolated levels
dE_grid_tn, dE_grid_sp = [1e-3, 1e-3], [5e-3, 5e-4]
# zoom figure (sparse only): E_F ± dE_zoom[r], step resolving the level spacing at E_F
dE_zoom, dE_grid_zoom = [0.02, 0.005], [1e-4, 2.5e-5]
Afloor = 1e-4
regions = [("bulk", [1, 2, 2, 1, 3]), ("outer edge", [3, 2, 3, 2]),
           ("inner edge", [1, 3, 2, 3]), ("small hole", [1, 3, 3, 2, 1])]
nk_block(w) = 2^(g - length(w) + 2) + 1
Nk_bz = 200
Ls = [1, 2, 3, 4, 7, 15, 31]                       # BZ path scales L / a (2a, 4a: sparse moments only)
# TN labels bz_n<n> for L = 2^(n+1) − 1, bz_L<L> otherwise (as in paper_kspace_sparse_moments_g10.jl)
bzlabel(L) = ispow2(L + 1) ? "bz_n$(round(Int, log2(L + 1)) - 1)" : "bz_L$L"

MOMENTS = get(ENV, "MOMENTS", "tn")
root = joinpath(resultsdir("local_kspace"), "paper_g10")
tnroot = joinpath(root, "moments")
mroot = MOMENTS == "tn" ? tnroot : joinpath(root, "moments_sparse_Nmom" * replace(MOMENTS, "sparse" => ""))
tag = MOMENTS == "tn" ? "" : "_$MOMENTS"
dE_grid = MOMENTS == "tn" ? dE_grid_tn : dE_grid_sp
nfine_bz = MOMENTS == "tn" ? 1 : nfine_bz_sp
dEbz = step(range(extrema(Ebz)...; length=length(Ebz)))
Ebz_fine = vec((((1:nfine_bz) .- (nfine_bz + 1) / 2) .* (dEbz / nfine_bz)) .+ Ebz')   # sub-bins fastest
@assert isdir(mroot) "no moments at $mroot"

# μ[k, n] for one label; nothing if incomplete
function load_label(label, nk; dir=mroot)
    files = [joinpath(dir, label, @sprintf("k%04d.jld2", i)) for i in 1:nk]
    have = isfile.(files)
    if !all(have)
        @printf("  %-12s %d / %d k present, skipped\n", label, count(have), nk)
        return nothing
    end
    rows = [jldopen(f -> (f["μ"], f["scale"], f["center"], f["μ_imag"]), p) for p in files]
    μ = permutedims(hcat(first.(rows)...))
    sc, ce = rows[1][2], rows[1][3]
    @assert all(r -> r[2] == sc && r[3] == ce, rows)
    @printf("  %-12s %d k, Nmom %d, max |Im μ| %.1e\n", label, nk, size(μ, 2), maximum(r[4] for r in rows))
    return μ, sc, ce
end

# A[k, E], same coefficients as reconstruct_ldos(μ, E, sc, ce; T=Float64), but one gemm per
# energy chunk (reconstruct_ldos rebuilds the Jackson kernel per energy: too slow at Nmom ~ 6.5e4)
function spectral(μ, sc, ce, E; chunk=1024)
    nk, Nm = size(μ)
    gk = jackson_kernel(Nm; T=Float64)
    A = zeros(nk, length(E))
    C = zeros(Nm, chunk)
    for r in Iterators.partition(eachindex(E), chunk)
        Threads.@threads for j in eachindex(r)
            x = (E[r[j]] - ce) / sc
            if abs(x) >= 1
                C[:, j] .= 0
                continue
            end
            θ = acos(x)
            w = 1 / (π * sc * sqrt(1 - x^2))
            C[1, j] = gk[1] * w
            for n in 1:Nm-1
                C[n+1, j] = 2 * gk[n+1] * cos(n * θ) * w
            end
        end
        mul!(view(A, :, r), μ, view(C, :, 1:length(r)))
    end
    return A
end

# A[k, E] averaged over bins of width ΔE centred on E, sampled at step ≤ FWHM/3 (odd sub-grid);
# plain sampling when the kernel is already wider than the bin
function spectral_binned(μ, sc, ce, E, ΔE)
    fwhm = π * sc / size(μ, 2)
    nsub = ΔE > fwhm ? ceil(Int, ΔE / (fwhm / 3)) : 1
    nsub += iseven(nsub)
    off = ΔE .* (((1:nsub) .- (nsub + 1) / 2) ./ nsub)
    Af = spectral(μ, sc, ce, vec(off .+ E'))              # (nsub · nE), sub-grid fastest
    return dropdims(sum(reshape(Af, size(μ, 1), nsub, :); dims=2); dims=2) ./ nsub
end

function check_sumrule(label, μ, sc, ce)
    nE = max(40001, 3 * size(μ, 2) + 1)                    # step ≤ FWHM/5 at any Nmom
    Ef = collect(range(-sc + 1e-6, sc - 1e-6; length=nE))
    A = spectral(μ[[1, end ÷ 2], :], sc, ce, Ef)
    I = vec(sum(A; dims=2)) .* step(range(-sc, sc; length=nE))
    @printf("  %-12s ∫A dE = %s\n", label, string(round.(I; digits=4)))
end

println("loading moments:")
hs = gasket_high_symmetry_points(g)
bz = Dict()                                       # keyed by L / a
for L in Ls
    label = bzlabel(L)
    r = load_label(label, Nk_bz)
    own = r !== nothing                           # from mroot (not the TN fallback)
    if r === nothing && mroot != tnroot
        r = load_label(label, Nk_bz; dir=tnroot)
        r === nothing || println("  $label: using TN moments")
    end
    r === nothing && continue
    _, s, ticks = kpath([hs.Γ, hs.K ./ L, hs.M ./ L, hs.Γ], Nk_bz)
    check_sumrule(label, r...)
    Af = spectral_binned(r..., Ebz_fine, dEbz / nfine_bz)
    A = dropdims(sum(reshape(Af, size(Af, 1), nfine_bz, :); dims=2); dims=2) ./ nfine_bz
    bz[L] = (A=A, Af=Af, s=s .* a, ticks=ticks .* a, own=own)        # path length in units of 1/a
end
blk = Dict()
for (name, w) in regions
    label = "blk_$(join(w))"
    r = load_label(label, nk_block(w))
    r === nothing && continue
    check_sumrule(label, r...)
    kx = collect(range(-2, 2; length=nk_block(w)))                    # units of π/a
    blk[name] = (μ=r, kx=kx)
end

logA(A) = log10.(max.(A, Afloor))
klabels = ["Γ", "K", "M", "Γ"]
Lstr(L) = L == 1 ? "a" : "$(L)a"

function bz_panel(L; title="", colorbar=true, efs=true, fine=false, kw...)
    d = bz[L]
    p = heatmap(d.s, fine ? Ebz_fine : Ebz, permutedims(logA(fine ? d.Af : d.A)); color=:inferno, colorbar=colorbar,
                xticks=(d.ticks, klabels), ylabel="E / t", title=title, titleloc=:left,
                xlims=extrema(d.s), ylims=extrema(Ebz), framestyle=:box, kw...)
    vline!(p, d.ticks[2:end-1]; color=:white, alpha=0.4, lw=0.5, label=false)
    if efs
        for (_, Ef) in fills
            hline!(p, [Ef]; color=:cyan, ls=:dash, lw=0.8, label=false)
        end
    end
    return p
end

# A_B on the display grid of filling r (or its zoom window), computed once per (region, filling, zoom)
const Acache = Dict()
function region_A(name, r; zoom=false)
    get!(Acache, (name, r, zoom)) do
        Ef = fills[r][2]
        win, dE = zoom ? ((Ef - dE_zoom[r], Ef + dE_zoom[r]), dE_grid_zoom[r]) : (Ewin[r], dE_grid[r])
        E = collect(range(win...; step=dE))
        E, spectral_binned(blk[name].μ..., E, dE)
    end
end

function region_panel(name, r; clims, title="", colorbar=false, ylabel="", xlabel="", zoom=false, kw...)
    d = blk[name]
    Ef = fills[r][2]
    E, A = region_A(name, r; zoom=zoom)
    p = heatmap(d.kx, E, permutedims(logA(A)); color=:inferno, clims=clims, colorbar=colorbar,
                title=title, titleloc=:left, xlabel=xlabel, ylabel=ylabel, framestyle=:box,
                xticks=([-2, -1, 0, 1, 2], ["-2", "-1", "0", "1", "2"]), xlims=(-2, 2), ylims=extrema(E), kw...)
    hline!(p, [Ef]; color=:cyan, ls=:dash, lw=0.8, label=false)
    return p, A
end

# shared log colour range per row: robust percentiles over that row's four panels
function row_clims(r; zoom=false)
    v = Float64[]
    for (name, _) in regions
        haskey(blk, name) || continue
        append!(v, vec(logA(region_A(name, r; zoom=zoom)[2])))
    end
    return isempty(v) ? (-4.0, 0.0) : (quantile(v, 0.02), quantile(v, 0.995))
end

# ------------------------------------------
#   deliverable 1: BZ scales
# ------------------------------------------
for L in sort(collect(keys(bz)))
    bz[L].own || continue                         # TN fallback: figure already exists untagged
    fig = MOMENTS == "tn" ? plot(bz_panel(L; title="L = $(Lstr(L))"); size=(800, 600), margin=4mm) :
          plot(bz_panel(L; title="L = $(Lstr(L))", fine=true); size=(800, 1100), margin=4mm, dpi=dpi_bz_sp)
    out = joinpath(root, "kspace_bz_L$(L)_g10$tag")
    savefig(fig, out * ".pdf"); savefig(fig, out * ".png")
    println("saved $(basename(out)).pdf")
end

# ------------------------------------------
#   deliverable 2: regions × fillings
# ------------------------------------------
for zoom in (MOMENTS == "tn" ? (false,) : (false, true))
    length(blk) == 4 || break
    ps = []
    for (r, (N, Ef)) in enumerate(fills)
        cl = row_clims(r; zoom=zoom)
        for (c, (name, w)) in enumerate(regions)
            p, _ = region_panel(name, r; clims=cl, colorbar=(c == 4), zoom=zoom,
                                title=(r == 1 ? "$name ($(join(w)))" : ""),
                                ylabel=(c == 1 ? "E / t  (N=$N)" : ""), xlabel=(r == 2 ? "kₓ (π/a)" : ""))
            push!(ps, p)
        end
    end
    fig = plot(ps...; layout=(2, 4), size=(1600, 800), margin=4mm)
    out = joinpath(root, "kspace_regions" * (zoom ? "_zoom" : "") * "_g10$tag")
    savefig(fig, out * ".pdf"); savefig(fig, out * ".png")
    println("saved $(basename(out)).pdf")
end

# ------------------------------------------
#   deliverable 3: composite [[a,a,b,c,d,e],[a,a,f,g,h,i]]
# ------------------------------------------
if haskey(bz, 1) && length(blk) == 4
    default(guidefontsize=8, tickfontsize=7, titlefontsize=9, colorbar_tickfontsize=7)
    letters = "bcdefghi"
    pa = bz_panel(1; title="(a)", colorbar=false, left_margin=10mm)
    ps = Any[pa]
    # shared axes: E ticks only on the first column, kₓ ticks only on the bottom row;
    # colour bars in their own thin column so all eight panels have the same size
    for (r, _) in enumerate(fills)
        cl = row_clims(r)
        for (c, (name, _)) in enumerate(regions)
            j = 4 * (r - 1) + c
            p, _ = region_panel(name, r; clims=cl, colorbar=false,
                                title="($(letters[j])) " * (r == 1 ? name : ""),
                                ylabel=(c == 1 ? "E / t" : ""), xlabel=(r == 2 ? "kₓ (π/a)" : ""),
                                yformatter=(c == 1 ? :auto : _ -> ""), xformatter=(r == 2 ? :auto : _ -> ""),
                                left_margin=(c == 1 ? 6mm : -2mm), right_margin=0mm, bottom_margin=(r == 1 ? -3mm : 2mm))
            push!(ps, p)
        end
    end
    for r in eachindex(fills)
        push!(ps, heatmap([0.0 0.0]; clims=row_clims(r), color=:inferno, colorbar=true, framestyle=:none,
                          ticks=false, showaxis=false, grid=false, xlims=(2, 3), ylims=(2, 3), left_margin=4mm,
                          background_color_subplot=:transparent, background_color_inside=:transparent,
                          bottom_margin=(r == 1 ? -3mm : 2mm)))
    end
    l = @layout [a{0.3w} grid(2, 4) grid(2, 1){0.075w}]
    fig = plot(ps...; layout=l, size=(1400, 620), bottom_margin=3mm)
    savefig(fig, joinpath(root, "kspace_paper_g10$tag.pdf")); savefig(fig, joinpath(root, "kspace_paper_g10$tag.png"))
    println("saved kspace_paper_g10$tag.pdf")
end
