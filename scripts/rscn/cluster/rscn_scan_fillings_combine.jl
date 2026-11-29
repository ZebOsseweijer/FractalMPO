using JLD2
using Printf
using Plots
using FractalMPO: resultsdir

# ============================================================
# Collect the per-filling output of rscn_scan_fillings.jl into one scan.
#
#   julia rscn_scan_fillings_combine.jl <fermi_levels.txt>
#
# One nu per marker region (nu_<sites>, see RSCN_PREFIXES in rscn_scan_fillings.jl),
# assigned to every row of the Fermi-level file:
#   mid  -- its own file, or its PHS partner's (nu(N-Nocc) = nu(Nocc))
#   grid -- the gap it was mapped onto, i.e. the mid row with the same Nocc
#   end  -- 0 (P = 0 or 1)
# Missing fillings stay NaN and are listed, as are non-converged ones. Where
# both members of a PHS pair were solved (RSCN_PHS=0) the mirror is checked.
# ============================================================

length(ARGS) >= 1 || error("Usage: julia rscn_scan_fillings_combine.jl <fermi_levels.txt>")
levelfile = ARGS[1]

rows = [split(l) for l in eachline(levelfile) if !startswith(l, "#") && !isempty(strip(l))]
kind = String.(getindex.(rows, 1))
E_F  = parse.(Float64, getindex.(rows, 2))
Nocc = parse.(Int, getindex.(rows, 3))
gap  = parse.(Float64, getindex.(rows, 5))
N = maximum(Nocc)
g = round(Int, log(3, N))

dir = resultsdir("flux", "rscn_fillings_prefixes_g$(g)")
solved = Dict{Int,Any}()
for f in readdir(dir; join=true)
    m = match(r"nocc(\d+)\.jld2$", f)
    isnothing(m) || (solved[parse(Int, m[1])] = JLD2.load(f))
end
println("$(length(solved)) solved fillings in $dir")

sizes = sort(unique(vcat([d["params"].nsites for d in values(solved)]...)))
println("marker regions (sites): ", join(sizes, " "))

function lookup(n, key)
    (n == 0 || n == N) && return 0.0, true
    haskey(solved, n)     && return solved[n][key], solved[n]["converged"]
    haskey(solved, N - n) && return solved[N - n][key], solved[N - n]["converged"]
    return NaN, false
end
nus       = Dict(s => [lookup(n, "nu_$s")[1] for n in Nocc] for s in sizes)
converged = [lookup(n, "nu_$(sizes[1])")[2] for n in Nocc]
nu        = nus[sizes[end]]   # largest region, used for the quick-look plot

imid = findall(==("mid"), kind)
missing_n = sort(unique(min.(Nocc[imid], N .- Nocc[imid])[isnan.(nu[imid])]))
bad_n     = sort([n for (n, d) in solved if !d["converged"]])
println("missing: $(length(missing_n)) ", isempty(missing_n) ? "" : join(missing_n, " "))
println("not converged: $(length(bad_n)) ", isempty(bad_n) ? "" : join(bad_n, " "))

# One Nocc per line: the input of jobs/rscn/run_RSCN_fillings_cpu.sh.
missing_file = joinpath(dirname(dir), "rscn_fillings_g$(g)_missing.txt")
open(io -> foreach(n -> println(io, n), missing_n), missing_file, "w")
println("wrote $missing_file")

pairs = [n for n in keys(solved) if n < N - n && haskey(solved, N - n)]
if !isempty(pairs)
    for s in sizes
        dev = maximum(abs(solved[n]["nu_$s"] - solved[N - n]["nu_$s"]) for n in pairs)
        @printf("PHS check on %d solved pairs, nu_%d: max |nu(n) - nu(N-n)| = %.3e\n", length(pairs), s, dev)
    end
end
sat = count(d -> d["chi"] >= d["params"].maxdim, values(solved))
sat > 0 && println("WARNING: $sat fillings hit maxdim")

outfile = joinpath(dirname(dir), "rscn_fillings_g$(g).jld2")
jldsave(outfile; kind, E_F, Nocc, gap, nus, sizes, converged, N, g,
        levelfile=basename(levelfile))
println("Saved $outfile")

# One paper panel per marker region, styled to sit beside the DOS panel of
# plot_DOS.jl: same physical size (2/7 of a REVTeX column, GR `size` in PDF
# points), energy window, tick length and margins. The energy axis is left
# bare -- it is read off the DOS panel.
Plots.grid_factor_2d[] = 0.5   # tick length, see plot_DOS.jl
COLUMN_PT = 246.0
fig_w = 2 * COLUMN_PT / 7
fig_h = 2 * fig_w

sel(k) = findall(==(k), kind)
for s in sizes
    p = scatter(nus[s][sel("mid")], E_F[sel("mid")];
                label=false, markersize=.4, markerstrokewidth=0, color=:black,
                # GR renders $-delimited strings as LaTeX; LaTeXStrings is not a project dep
                xlabel="\$\\nu(\\hat{\\mathcal{P}})\$",
                xlims=(-1.2, 1.2), ylims=(-2.9, 3.2), size=(fig_w, fig_h),
                xticks=[-1, 1], yticks=false, tick_direction=:out,
                guidefontsize=6, tickfontsize=5,
                grid=false,
                left_margin=1Plots.mm, bottom_margin=1Plots.mm,
                top_margin=1Plots.mm, right_margin=1Plots.mm)
    vline!(p, [-1, 0, 1]; linestyle=:dash, linewidth=0.5, color=:grey, label=false)
    scatter!(p, nus[s][sel("grid")], E_F[sel("grid")];
             label=false, markersize=.4, markerstrokewidth=0, color=:black)
    figfile = replace(outfile, ".jld2" => "_nu$(s).pdf")
    savefig(p, figfile)
    println("Saved $figfile")
end
