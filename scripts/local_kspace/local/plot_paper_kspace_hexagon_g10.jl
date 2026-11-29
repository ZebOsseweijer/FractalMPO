using Plots, Plots.PlotMeasures, LinearAlgebra
using Printf, Statistics
using JLD2

using FractalMPO

# ============================================================
# Constant-energy maps A(kx, ky, E_F) of the global plane-wave spectral function over the
# hexagonal first BZ (lattice constant a), g=10, flux pi/6, from the exact sparse moments
# hexagon_n0.jld2 of scripts/local_kspace/local/paper_kspace_sparse_moments_g10.jl.
#
#   kspace_hexagon_g10_sparse<Nmom>.pdf : columns = fillings and E = 0.5; rows = A(E_F) and A averaged
#                                         over E_F ± 2 FWHM (Jackson kernel)
#
# E_F is mid-gap, so A(E_F) is in-gap weight plus kernel tails; the window average adds
# the levels within 2 FWHM. Gauge caveat: with flux, absolute k positions, the k ↔ −k
# asymmetry and C3 (non-)invariance of the map are gauge dependent. A(k + G) = A(k)
# exactly (site positions are lattice vectors plus one common offset).
#
#   GKSwstype=100 julia -t 16 scripts/local_kspace/local/plot_paper_kspace_hexagon_g10.jl
#   NMOM_HEX=16384 (default)
# ============================================================

g = 10
a = 2.0^(-g)
fills = [(25695, -0.178039), (42870, 1.567158)]   # (Nocc, mid-gap E_F), as in plot_paper_kspace_g10.jl
# map energies: the two mid-gap E_F, plus E = 0.5 (bright level in the region panels)
targets = [(@sprintf("N=%d, E_F=%.4f", N, Ef), Ef) for (N, Ef) in fills]
push!(targets, ("E=0.5", 0.5))
Afloor = 1e-4
Nmom_hex = parse(Int, get(ENV, "NMOM_HEX", "16384"))

root = joinpath(resultsdir("local_kspace"), "paper_g10")
d = load(joinpath(root, "moments_sparse_Nmom$Nmom_hex", "hexagon_n0.jld2"))
μ, sc, ce, kx, ky, hexc, NK_SIDE = d["μ"], d["scale"], d["center"], d["kx"], d["ky"], d["hexc"], d["NK_SIDE"]
fwhm = π * sc / size(μ, 2)
@printf("hexagon: %d k, Nmom %d, FWHM %.2e, max|μ0−1| %.1e, max|Im| %.1e\n",
        size(μ, 1), size(μ, 2), fwhm, maximum(abs.(μ[:, 1] .- 1)), d["μ_imag"])

# A[k, E], same coefficients as reconstruct_ldos(μ, E, sc, ce; T=Float64) (copy of the
# gemm version in plot_paper_kspace_g10.jl)
function spectral(μ, sc, ce, E)
    Nm = size(μ, 2)
    gk = jackson_kernel(Nm; T=Float64)
    C = zeros(Nm, length(E))
    Threads.@threads for j in eachindex(E)
        x = (E[j] - ce) / sc
        abs(x) >= 1 && continue
        θ = acos(x)
        w = 1 / (π * sc * sqrt(1 - x^2))
        C[1, j] = gk[1] * w
        for n in 1:Nm-1
            C[n+1, j] = 2 * gk[n+1] * cos(n * θ) * w
        end
    end
    return μ * C
end

# back onto the Cartesian grid (NaN outside the BZ) for a heatmap
kaxis = collect(range(-norm(hexc[1]), norm(hexc[1]); length=NK_SIDE))
ix = [argmin(abs.(kaxis .- x)) for x in kx]
iy = [argmin(abs.(kaxis .- y)) for y in ky]
@assert maximum(abs.(kaxis[ix] .- kx)) < 1e-9 * norm(hexc[1]) && maximum(abs.(kaxis[iy] .- ky)) < 1e-9 * norm(hexc[1])
function grid(v)
    G = fill(NaN, NK_SIDE, NK_SIDE)
    G[CartesianIndex.(ix, iy)] .= v
    return G
end

u = π / a                                          # plot k in units of π/a
hx, hy = [c[1] / u for c in hexc], [c[2] / u for c in hexc]
nsub = 13                                          # E_F ± 2 FWHM sampled at FWHM/3
ps = []
maps = Dict()
for (lab, Ef) in targets
    Ewin = collect(range(Ef - 2fwhm, Ef + 2fwhm; length=nsub))
    A = spectral(μ, sc, ce, vcat([Ef], Ewin))
    maps[lab] = (A[:, 1], vec(mean(A[:, 2:end]; dims=2)))
end
for (row, what) in enumerate(["A(E)", "⟨A⟩ over E ± 2 FWHM"])
    for (col, (lab, Ef)) in enumerate(targets)
        v = log10.(max.(maps[lab][row], Afloor))
        cl = (quantile(v, 0.02), quantile(v, 0.998))
        p = heatmap(kaxis ./ u, kaxis ./ u, permutedims(grid(v)); color=:inferno, clims=cl,
                    aspect_ratio=:equal, framestyle=:box, xlims=extrema(hx) .* 1.02, ylims=extrema(hy) .* 1.05,
                    title="$lab: $what", titlefontsize=9,
                    xlabel=(row == 2 ? "kₓ (π/a)" : ""), ylabel=(col == 1 ? "k_y (π/a)" : ""),
                    colorbar_title=(col == length(targets) ? "log₁₀ A" : ""))
        plot!(p, hx, hy; color=:gray50, lw=0.8, label=false)
        push!(ps, p)
        @printf("  %-20s %-22s log10 A ∈ [%.2f, %.2f], mean A %.3e\n", lab, what, extrema(v)..., mean(maps[lab][row]))
    end
end
fig = plot(ps...; layout=(2, length(targets)), size=(560 * length(targets), 1000), margin=3mm, left_margin=6mm, right_margin=4mm)
out = joinpath(root, "kspace_hexagon_g10_sparse$Nmom_hex")
savefig(fig, out * ".pdf"); savefig(fig, out * ".png")
println("saved $(basename(out)).pdf")
