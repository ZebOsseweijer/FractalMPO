# |psi|^2 on the gasket of the states newly occupied at stable nu ~ -1 fillings in [Emin, Emax]:
# |nu + 1| < TOL at the filling and at its W neighbouring fillings on each side.
# From an rscn_hybrid_mpo_*.jld2 result and the window file (needs Psi, WINDOW_SAVE_PSI=1).
#   julia plot_window_wavefunctions.jl <result.jld2> <window.jld2> outdir [Emin Emax TOL W]
# One PNG per filling: a panel per new state (Nocc_prev+1 .. Nocc) and, for blocks > 1, the
# block-summed density (individual states of a degenerate block are basis dependent; the sum is not),
# plus a panel with nu(E_F) over [Emin, Emax], the plotted filling highlighted.
# env: WF_ALL=1  every filling in [Emin, Emax] instead of only the stable nu ~ -1 ones.
using JLD2, Printf, Plots, LinearAlgebra
using FractalMPO

length(ARGS) >= 3 || error("Usage: julia plot_window_wavefunctions.jl <result.jld2> <window.jld2> outdir [Emin Emax TOL W]")
resf, winf, outdir = ARGS[1:3]
Emin, Emax, tol = length(ARGS) >= 6 ? parse.(Float64, ARGS[4:6]) : (1.55, 1.58, 0.01)
W = length(ARGS) >= 7 ? parse(Int, ARGS[7]) : 2
mkpath(outdir)

r = JLD2.load(resf)
g, pf, nu, EF, Nocc = r["g"], r["prefix"], real.(r["nu"]), r["EF"], r["Nocc"]
inwin = [j for j in 2:length(nu) if Emin <= EF[j] <= Emax]
sel = get(ENV, "WF_ALL", "0") == "1" ? inwin :
      [j for j in (W + 1):(length(nu) - W) if Emin <= EF[j] <= Emax && all(abs(nu[k] + 1) < tol for k in (j - W):(j + W))]
println("$(length(sel)) fillings, $(sum(Nocc[j] - Nocc[j-1] for j in sel)) states"); flush(stdout)

w = JLD2.load(winf)
E, sidx, Psi = w["E"], w["state_index"], w["Psi"]
col(n) = n - first(sidx) + 1

# Row n <-> base-3 digits of n-1, site 1 most significant (as blockrange / index_to_digits).
word(n) = [((n - 1) ÷ 3^(g - i)) % 3 + 1 for i in 1:g]
pos = permutedims(hcat([gasket_site_position(word(n)) for n in 1:3^g]...))
v, _ = gasket_vertices()
c = sum(2.0^(-l) .* v[pf[l]] for l in eachindex(pf))
tri = [c .+ 2.0^(-length(pf)) .* v[k] for k in (1, 2, 3, 1)]
blockrange(pf) = (off = sum((pf[i] - 1) * 3^(g - i) for i in eachindex(pf)); (off + 1):(off + 3^(g - length(pf))))
br = blockrange(pf)

function panel(rho, title)
    o = sortperm(rho)   # brightest on top
    fig = scatter(pos[o, 1], pos[o, 2]; zcolor=rho[o], clims=(0, maximum(rho)),
                  ms=0.8, msw=0, color=:inferno, aspect_ratio=:equal, axis=false, grid=false, legend=false,
                  colorbar=true, colorbar_title="|ψ|²", title=title, titlefontsize=9, background_color_inside=:black)
    plot!(fig, first.(tri), last.(tri); color=:cyan, lw=1)
    fig
end

function rscn_panel(j)
    fig = plot(EF[inwin], nu[inwin]; seriestype=:steppost, color=:gray, lw=1, label="",
               xlabel="E_F", ylabel="ν ($(join(pf, ",")))", title=@sprintf("RSCN  ν=%.4f", nu[j]), titlefontsize=9,
               legend=false, xlims=(Emin, Emax), left_margin=10Plots.mm, bottom_margin=8Plots.mm)
    scatter!(fig, EF[inwin], nu[inwin]; ms=2, msw=0, color=:black)
    hline!(fig, [-1]; color=:blue, ls=:dash, lw=0.8)
    scatter!(fig, [EF[j]], [nu[j]]; ms=6, msw=0, color=:red)
    fig
end

for j in sel
    ns = (Nocc[j-1] + 1):Nocc[j]
    rhos = [abs2.(Psi[:, col(n)]) for n in ns]
    panels = [panel(rhos[i], @sprintf("n=%d  E=%.6f  w(%s)=%.3f", n, E[col(n)], join(pf, ","), sum(rhos[i][br])))
              for (i, n) in enumerate(ns)]
    length(ns) > 1 && push!(panels, panel(sum(rhos), @sprintf("block sum (%d states)  w=%.3f", length(ns), sum(sum(rhos)[br]) / length(ns))))
    push!(panels, rscn_panel(j))
    np = length(panels); nc = min(np, 3)
    fig = plot(panels...; layout=(cld(np, nc), nc), size=(600 * nc, 520 * cld(np, nc)),
               plot_title=@sprintf("Nocc=%d  E_F=%.6f  ν=%.4f", Nocc[j], EF[j], nu[j]), plot_titlefontsize=11)
    f = joinpath(outdir, @sprintf("wf_Nocc%d.png", Nocc[j]))
    savefig(fig, f); println("saved $f"); flush(stdout)
end
