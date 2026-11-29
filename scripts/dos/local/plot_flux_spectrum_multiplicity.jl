using JLD2, Plots, Printf, Statistics

# ============================================================
# Spectrum of the flux gasket scattered against filling, with a set of
# candidate Fermi energies drawn as horizontal lines and the occupied level at
# each one marked.
#
#   julia plot_flux_spectrum_multiplicity.jl <spectrum.jld2> [tol] [kden] [nh] [gapmin]
#
# Two kinds of candidate E_F are produced, and BOTH go in the output list:
#
#   grid : NH energies equally spaced across the spectrum. These are what the
#          horizontal lines show. Each carries the N_occ of the gap it falls
#          in, so several grid energies inside one wide gap share an N_occ --
#          that is correct, not a duplicate: inside a gap the occupation is
#          constant, and any E_F there defines the same projector.
#   mid  : the midpoint of each distinct gap that was used, i.e. the most
#          numerically comfortable E_F for that occupation.
#
# Gap assignment is by CONTAINMENT first: if a target energy lies inside a gap
# wider than GAPMIN, it belongs to that gap. Only a target that falls inside a
# band falls back to the nearest gap midpoint. Nearest-midpoint alone is wrong
# whenever a gap is wider than the target spacing -- a target sitting well
# inside the N/3 gap (width 0.214) can be closer to the midpoint of a 1e-5
# sliver at that gap's edge than to the midpoint of the gap it is actually in.
#
# "Multiplicity" (still printed, no longer drawn) is a threshold choice, not a
# fact: exact degeneracies hold only to eigenvalue roundoff (~1e-13), while a
# fractal spectrum puts distinct levels arbitrarily close together, so the
# counts are swept over several decades of `tol`.
# ============================================================

length(ARGS) >= 1 || error("Usage: julia plot_flux_spectrum_multiplicity.jl <spectrum.jld2> [tol] [kden] [nh] [gapmin]")
file = ARGS[1]
tol  = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 1e-10
# Vertical line at every filling n/3^KDEN (0 disables).
KDEN = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 0
# Number of equally spaced candidate E_F (0 disables), and the narrowest gap
# one may be assigned to.
NH     = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 500
GAPMIN = length(ARGS) >= 5 ? parse(Float64, ARGS[5]) : 1e-5

d0 = JLD2.load(file)
E = sort(collect(Float64.(d0["E"])))
g = d0["g"]
N = length(E)
@printf("g=%d  N=%d  spectrum [%.6f, %.6f]  tol=%.0e  gapmin=%.0e\n",
        g, N, first(E), last(E), tol, GAPMIN)

"Multiplicity of the multiplet each level belongs to (consecutive spacing <= tol)."
function multiplicities(E, tol)
    m = Vector{Int}(undef, length(E))
    i = 1
    while i <= length(E)
        j = i
        while j < length(E) && E[j+1] - E[j] <= tol
            j += 1
        end
        m[i:j] .= j - i + 1
        i = j + 1
    end
    return m
end

println("tolerance sensitivity (degeneracy is a threshold choice):")
for t in (1e-12, 1e-10, 1e-8, 1e-6)
    mm = multiplicities(E, t)
    @printf("   tol=%.0e : %6d non-degenerate (%.4f of N), largest m=%d\n",
            t, count(==(1), mm), count(==(1), mm)/N, maximum(mm))
end

mult = multiplicities(E, tol)
filling = (1:N) ./ N

h = Dict{Int,Int}()
for m in mult; h[m] = get(h, m, 0) + 1; end
println("\nmultiplicity -> #states (fraction of N):")
for m in sort(collect(keys(h)))
    @printf("   m=%-8d %8d states (%.5f)\n", m, h[m], h[m]/N)
end

# ------------------------------------------------------------------
# Candidate Fermi energies
# ------------------------------------------------------------------
d    = diff(E)
cand = findall(>(GAPMIN), d)          # gap i lies between E[i] and E[i+1]; N_occ = i
picks = Int[]
grid_E = Float64[]; grid_n = Int[]

if NH > 0 && !isempty(cand)
    mid  = [(E[i] + E[i+1]) / 2 for i in cand]
    candset = Set(cand)
    targets = range(first(E), last(E), length = NH)

    for t in targets
        # containment: the gap immediately below t, if it is a usable one
        i = searchsortedlast(E, t)
        gap = (1 <= i < N && i in candset && E[i] <= t <= E[i+1]) ? i :
              cand[argmin(abs.(mid .- t))]
        push!(grid_E, t); push!(grid_n, gap)
        push!(picks, gap)
    end
    picks = unique(picks)

    @printf("\n%d equally spaced targets -> %d distinct gaps (GAPMIN=%.0e)\n",
            NH, length(picks), GAPMIN)
    @printf("   gap widths used: min %.3e, median %.3e, max %.3e\n",
            minimum(d[picks]), median(d[picks]), maximum(d[picks]))

    # The empty and full band bracket the scan. They are not gaps of the
    # spectrum -- the region below E[1] and above E[end] is unbounded -- so
    # they have no width, and nu is 0 there analytically (P = 0 and P = 1).
    # Present so the list spans the whole filling range, not for information.
    pad = 0.02 * (last(E) - first(E))
    out = replace(file, ".jld2" => "_fermi_levels.txt")
    open(out, "w") do io
        println(io, "# kind   E_F               Nocc        filling        gap")
        println(io, "# gap=Inf marks the empty/full band, where nu=0 by construction")
        @printf(io, "%-6s %+.10f  %10d  %.8f  %.6e\n", "end", first(E)-pad, 0, 0.0, Inf)
        for i in picks
            @printf(io, "%-6s %+.10f  %10d  %.8f  %.6e\n",
                    "mid", (E[i]+E[i+1])/2, i, i/N, d[i])
        end
        for k in eachindex(grid_E)
            @printf(io, "%-6s %+.10f  %10d  %.8f  %.6e\n",
                    "grid", grid_E[k], grid_n[k], grid_n[k]/N, d[grid_n[k]])
        end
        @printf(io, "%-6s %+.10f  %10d  %.8f  %.6e\n", "end", last(E)+pad, N, 1.0, Inf)
    end
    @printf("   wrote %d rows to %s (2 endpoints + %d mid + %d grid)\n",
            2 + length(picks) + length(grid_E), basename(out), length(picks), length(grid_E))
end

# ------------------------------------------------------------------
# Figure
# ------------------------------------------------------------------
gr()
# Every level drawn identically: no multiplicity colouring, one small marker.
p = scatter(filling, E;
    label = "levels", markersize = 0.5, markerstrokewidth = 0,
    color = :grey55, alpha = 0.7,
    xlabel = "filling  n/N", ylabel = "E",
    title = "flux gasket g=$g: $(NH) equally spaced E_F, snapped to gaps (gapmin=$GAPMIN)",
    titlefontsize = 9, legend = :bottomright, size = (1000, 650),
    left_margin = 5Plots.mm, bottom_margin = 5Plots.mm)

# Equally spaced candidate Fermi energies.
if !isempty(grid_E)
    hline!(p, grid_E; color = :darkorange, linestyle = :solid,
           linewidth = 0.15, alpha = 0.35, label = false)
end

# The selected states: the highest occupied level at each distinct gap, i.e.
# the level immediately below each candidate E_F.
if !isempty(picks)
    scatter!(p, [i/N for i in picks], [E[i] for i in picks];
        markersize = 1.6, markerstrokewidth = 0, color = :crimson,
        label = "selected (N_occ)")
end

# N_occ at which SP2 did not converge (limit cycle), marked separately.
STUCK = [21141]
stuck = filter(i -> 1 <= i <= N, STUCK)
if !isempty(stuck)
    scatter!(p, [i/N for i in stuck], [E[i] for i in stuck];
        markersize = 5, markershape = :xcross, markerstrokewidth = 1.5,
        color = :blue, label = "SP2 stuck (N_occ=$(join(stuck, ",")))")
end

# Structural gap fillings, for reference.
for f in (1/9, 2/9, 7/27, 1/3, 2/3, 20/27, 7/9, 8/9)
    vline!(p, [f]; color = :steelblue, linestyle = :dot, linewidth = 0.6, label = false)
end

if KDEN > 0
    den = 3^KDEN
    vline!(p, [n/den for n in 1:(den-1)];
           color = :steelblue, linestyle = :solid, linewidth = 0.0015,
           alpha = 0.35, label = false)
end

outpdf = replace(file, ".jld2" => "_fermi_tol$(tol)_k$(KDEN)_nh$(NH).pdf")
savefig(p, outpdf)
println("\nsaved ", outpdf)
