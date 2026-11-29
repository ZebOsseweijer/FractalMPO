using LinearAlgebra, ITensors, ITensorMPS
using Plots
using CUDA
using Adapt
using JLD2

using FractalMPO

# ============================================================
# Check of block_chern_marker (TopoInv.jl) on CPU at small g: the block
# values from the shortened diagonal MPS must equal a by-hand block average
# of (a) the per-site local_chern_marker and (b) the dense diagonal of C_op,
# to machine precision. This checks the contraction only, not the physics:
# the default Nocc=N/3 is not checked to sit in a gap (at g=6, Nocc=318 does:
# single level, gap 0.028 above it, among in-gap edge-like levels).
#
#   julia --project test/test_local_chern_blocks.jl [Λ] [Nocc]   (defaults Λ=5, as chern_marker_operator; Nocc=N/3)
# ============================================================

Λ = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 5.0
Λtag = isinteger(Λ) ? string(Int(Λ)) : string(Λ)

g = 6   # g=7 on CPU spends >15 min in chern_marker_operator alone
T, c = Float64, 1e-12
maxdim = 2000
Nocc = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 3^g ÷ 3

sites = siteinds("Qudit", g; dim=3)
N = 3^g

println("Building H, P, C_op at g=$g (N=$N), Nocc=$Nocc, Λ=$Λ...")
H_mpo = sierpinski_gasket_flux_mpo(sites, pi / 6)
@time "SP2 projector" P = fermi_projector_sp2(sites, H_mpo; Nocc=Nocc, Emin=-4.0, Emax=4.0,
                                               niter=300, maxdim=maxdim, cutoff=c)
X_mpo = position_mpo(sites, :x; T=T)
Y_mpo = position_mpo(sites, :y; T=T)
@time "chern_marker_operator" C_op = chern_marker_operator(sites, P, X_mpo, Y_mpo; maxdim=maxdim, cutoff=c, Λ=Λ, T=T)
println("C_op bond dims: ", bonddims(C_op))

@time "local_chern_marker (per site)" site_marker = local_chern_marker(sites, C_op)
@time "dense diagonal" dense_diag = diag(mpo_dense(sites, C_op))
@time "mpo_diagonal_mps" D = mpo_diagonal_mps(sites, C_op)
println("site_marker vs dense diag: ", maximum(abs.(site_marker .- dense_diag)))

# Independent block average: loop over every site, keep those under the
# prefix, bin by the free digits, divide by the number of averaged sites.
function by_hand(marker, prefix, scale)
    m = length(prefix)
    nf = g - m - scale
    acc = zeros(ComplexF64, 3^nf)
    for n in 1:N
        w = index_to_digits(n, g; d=3)
        w[1:m] == prefix || continue
        acc[digits_to_index(w[m+1:m+nf]; d=3)] += marker[n]
    end
    return acc ./ 3^scale
end

# each case has length(prefix) + 3 + scale == g
cases = [([1], g - 4), ([2, 3, 1], g - 6), (Int[], g - 3), ([3, 2], g - 5)]
A_site = sqrt(3) / 4 / N
results = []

for (prefix, scale) in cases
    vals, words = block_chern_marker(sites, D, prefix, scale)
    @assert all(digits_to_index(w; d=3) == k for (k, w) in enumerate(words))
    e1 = maximum(abs.(vals .- by_hand(site_marker, prefix, scale)))
    e2 = maximum(abs.(vals .- by_hand(dense_diag, prefix, scale)))
    println("prefix=$prefix scale=$scale  err vs sites=$e1  err vs dense=$e2  max|val|=$(maximum(abs.(vals)))")
    push!(results, (prefix=prefix, scale=scale, words=words, chern=real.(vals) ./ A_site))
end

# ------------------------------------------
#    plot: one panel per case, shared symmetric colour scale
# ------------------------------------------
cmax = maximum(maximum(abs.(r.chern)) for r in results)

panels = map(results) do r
    shapes = map(r.words) do w
        tri = digits_to_triangle(vcat(r.prefix, w); d=3)
        Shape([p[1] for p in tri], [p[2] for p in tri])
    end
    prefix_tag = isempty(r.prefix) ? "root" : join(r.prefix)
    plot(shapes;
        fill_z=permutedims(r.chern), color=:balance, clims=(-cmax, cmax),
        linewidth=0.5, linecolor=:black,
        aspect_ratio=:equal, axis=false, grid=false,
        legend=false, colorbar=true,
        title="prefix=$prefix_tag, scale=$(r.scale)", titlefontsize=10)
end

p = plot(panels...; layout=(2, 2), size=(1000, 900),
         plot_title="Block local Chern marker, g=$g, Nocc=$Nocc, Λ=$Λtag")

outdir = resultsdir("tests")
mkpath(outdir)
# per-site marker saved so runs at different Λ can be compared site by site
jldsave(joinpath(outdir, "test_local_chern_blocks_g$(g)_Nocc$(Nocc)_Lambda$(Λtag).jld2");
        site_marker=site_marker, results=results, Λ=Λ, g=g, Nocc=Nocc)
outfile = joinpath(outdir, "test_local_chern_blocks_g$(g)_Nocc$(Nocc)_Lambda$(Λtag).png")
savefig(p, outfile)
println("Saved $outfile")
