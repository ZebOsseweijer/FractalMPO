# Visualize the Sierpinski-gasket shift-MPO as its underlying finite-state
# automaton: nodes = link-index values (bond dimension D=4: idle + one
# "bridge k active" state per k=1,2,3), edges = the nonzero d x d local
# operator block sitting at that (i,j) transition, one column of nodes per
# tensor-network site. Built by actually introspecting the constructed MPO
# tensors (not just reading the source), so it doubles as a correctness
# check on _sierpinski_gasket_shift_mpo.

using ITensors, ITensorMPS, LinearAlgebra
using Plots

using FractalMPO
using FractalMPO: _sierpinski_gasket_shift_mpo

g = 4
sites = siteinds("Qudit", g; dim=3)
T_mpo = _sierpinski_gasket_shift_mpo(sites; t_start=1, t_carry=1, T=Float64)

d, D = 3, 4
pairs = [(1, 2), (1, 3), (2, 3)]  # br1, br2, br3
Id = Matrix{Float64}(I, d, d)
starts_bridge = [shift_operator(b, a; d=d, T=Float64) for (a, b) in pairs]
carries = [shift_operator(a, b; d=d, T=Float64) for (a, b) in pairs]
starts_local_sum = sum(shift_operator(b, a; d=d, T=Float64) for (a, b) in pairs)

refs = [
    (Id, "Id"),
    (starts_bridge[1], "start(br1)"), (starts_bridge[2], "start(br2)"), (starts_bridge[3], "start(br3)"),
    (carries[1], "carry(br1)"), (carries[2], "carry(br2)"), (carries[3], "carry(br3)"),
    (starts_local_sum, "local NN sum"),
]

function classify(block)
    for (m, lbl) in refs
        isapprox(block, m; atol=1e-10) && return lbl
    end
    return norm(block) < 1e-12 ? nothing : "UNRECOGNIZED"
end

# edges: (site n, left-state i, right-state j, label)
edges = Tuple{Int,Int,Int,String}[]

for n in 1:g
    W = T_mpo[n]
    s, sP = sites[n], sites[n]'
    if n == 1
        r = linkind(T_mpo, 1)
        arr = Array(W, r, sP, s)
        for j in 1:D
            lbl = classify(arr[j, :, :])
            lbl === nothing && continue
            push!(edges, (n, 1, j, lbl))
        end
    elseif n == g
        l = linkind(T_mpo, g - 1)
        arr = Array(W, l, sP, s)
        for i in 1:D
            lbl = classify(arr[i, :, :])
            lbl === nothing && continue
            push!(edges, (n, i, 1, lbl))
        end
    else
        l, r = linkind(T_mpo, n - 1), linkind(T_mpo, n)
        arr = Array(W, l, r, sP, s)
        for i in 1:D, j in 1:D
            lbl = classify(arr[i, j, :, :])
            lbl === nothing && continue
            push!(edges, (n, i, j, lbl))
        end
    end
end

println("Found $(length(edges)) nonzero transitions across $g sites:")
for (n, i, j, lbl) in edges
    println("  site $n: state $i -> state $j   [$lbl]")
end
any(e -> e[4] == "UNRECOGNIZED", edges) && println("WARNING: some blocks did not match any reference operator!")

# --- plotting ---
node_y(gap, state) = (gap == 0 || gap == g) ? (D + 1) / 2 : state
node_x(gap) = gap

theme(:dracula)

state_color = Dict(1 => :gray40, 2 => :crimson, 3 => :seagreen, 4 => :blue)
edge_style = Dict(
    "Id" => (:gray70, :solid, 1.5),
    "start(br1)" => (:crimson, :solid, 2.5), "start(br2)" => (:seagreen, :solid, 2.5), "start(br3)" => (:blue, :solid, 2.5),
    "carry(br1)" => (:crimson, :solid, 2.5), "carry(br2)" => (:seagreen, :solid, 2.5), "carry(br3)" => (:blue, :solid, 2.5),
    "local NN sum" => (:white, :solid, 2.5),
)

plt = plot(; legend=false, grid=false, xlabel="depth", ylabel="link-index value",
    title="Shift-MPO visualization", size=(750, 500), xticks=0:g,
    yticks=(1:D, string.(1:D)),
    titlefontsize=16, guidefontsize=14, tickfontsize=12,
    background_color=:transparent, background_color_inside=:transparent,
    left_margin=6Plots.mm, bottom_margin=6Plots.mm, top_margin=4Plots.mm, right_margin=4Plots.mm)

for (n, i, j, lbl) in edges
    x1, y1 = node_x(n - 1), node_y(n - 1, i)
    x2, y2 = node_x(n), node_y(n, j)
    color, style, lw = edge_style[lbl]
    plot!(plt, [x1, x2], [y1, y2]; color=color, linestyle=style, linewidth=lw,
        arrow=Plots.arrow(:closed, :head, 100.6, 100.6), label=false)
end

# nodes on top of edges
for gap in 0:g
    states = (gap == 0 || gap == g) ? [1] : 1:D
    for st in states
        x, y = node_x(gap), node_y(gap, st)
        color = (gap == 0 || gap == g) ? :black : state_color[st]
        marker = (gap == 0 || gap == g) ? :rect : :circle
        scatter!(plt, [x], [y]; color=color, markersize=(gap == 0 || gap == g) ? 0 : 10,
            markershape=marker, markerstrokewidth=1, markerstrokecolor=:white, label=false)
    end
end

outpath = figuresdir("mpo_automaton_g$g.png")
savefig(plt, outpath)
println("Saved diagram to $outpath")
