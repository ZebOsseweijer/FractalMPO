# Exact Kitaev marker via the three C3 sectors: sparse H, dense sector
# eigenproblems WITH eigenvectors (sector machinery from
# flux_exact_spectrum_C3.jl), keeping only the marker-region rows. Exact
# reference for the MPO scan (rscn_scan_fillings.jl) at the same prefixes.
#   julia rscn_exact_c3.jl g 3,3,1,1 [3,3,2,1 ...] [levels.txt] [reference rscn_dense_g*.jld2]
# levels.txt: evaluate only at its 'mid' Nocc (else at every safe filling).
# env RSCN_EXACT_WINDOW=Elo,Ehi: keep only fillings with E_F in [Elo, Ehi]
# (every safe gap there if no levels.txt); output files get the suffix _E<Elo>_<Ehi>.
# All prefixes share one diagonalization; each gets its own output file.
using LinearAlgebra, SparseArrays, ITensors, ITensorMPS, JLD2, Printf, Plots
using FractalMPO
BLAS.set_num_threads(parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", string(Sys.CPU_THREADS))))
resdir = resultsdir("exact_spectrum")
mkpath(resdir)

g = parse(Int, ARGS[1])
levels   = [a for a in ARGS[2:end] if endswith(a, ".txt")]
ref      = [a for a in ARGS[2:end] if endswith(a, ".jld2")]
prefixes = [parse.(Int, split(a, ",")) for a in ARGS[2:end] if !endswith(a, ".txt") && !endswith(a, ".jld2")]
phi = pi / 6; N = 3^g; tol_deg = 1e-6
say(x) = (println(x); flush(stdout))

# c3_perm, c3_sector_isometry: see src/Sierpinski/ExactC3.jl

# Global site indices of A, B, C for each prefix; eigenvector rows are kept
# for the union of all regions (nested prefixes overlap).
sites = siteinds("Qudit", g; dim=3)
regions = map(prefixes) do pf
    _, (Al, Bl, Cl) = prefix_region_projector_mpo(sites, pf)
    off = sum((pf[i] - 1) * 3^(g - i) for i in eachindex(pf))
    (off .+ Al, off .+ Bl, off .+ Cl)
end
idx = unique(reduce(vcat, [vcat(r...) for r in regions]))
pos = Dict(i => j for (j, i) in enumerate(idx))
say("g=$g N=$N, $(length(prefixes)) prefixes, $(length(idx)) distinct region sites")

t = time()
Hs = sparse_hamiltonian_from_mpo(sites, sierpinski_gasket_flux_mpo(sites, phi))
p = c3_perm(g); Pσ = sparse(p, 1:N, ones(N))
comm = maximum(abs, Hs * Pσ - Pσ * Hs; init=0.0)
@assert comm < 1e-12
say(@sprintf("sparse H %.0fs, |[H,σ]| = %.1e", time() - t, comm))

evals = Float64[]; blocks = Matrix{ComplexF64}[]
for k in 0:2
    V = c3_sector_isometry(p, k)
    Hk = Matrix(V' * Hs * V)
    t = time()
    F = eigen!(Hermitian(Hk))
    append!(evals, F.values)
    push!(blocks, Matrix(V[idx, :] * F.vectors))
    F = nothing; Hk = nothing; GC.gc()
    say(@sprintf("  sector k=%d: dim %d, eigen %.0fs", k, size(V, 2), time() - t))
end
o = sortperm(evals); evals = evals[o]; Vreg = reduce(hcat, blocks)[:, o]; blocks = nothing

@printf("completeness on regions: max|Vreg Vreg' - I| = %.1e\n", maximum(abs, Vreg * Vreg' - I))
specfile = joinpath(resdir, "flux_spectrum_C3_g$(g)_phi=pi6.jld2")
isfile(specfile) && @printf("vs saved C3 spectrum: max|ΔE| = %.1e\n", maximum(abs, evals - JLD2.load(specfile, "E")))
flush(stdout)

safe = [n for n in 1:N-1 if evals[n+1] - evals[n] >= tol_deg]
if isempty(levels)
    targets = safe
else
    targets = sort(unique([parse(Int, split(l)[3]) for l in eachline(levels[1]) if startswith(l, "mid")]))
    bad = setdiff(targets, safe)
    isempty(bad) || @warn "$(length(bad)) targets split a degenerate block: $bad"
end
EF = [(evals[n] + evals[n+1]) / 2 for n in targets]
win_suffix = ""
if haskey(ENV, "RSCN_EXACT_WINDOW")
    Elo, Ehi = parse.(Float64, split(ENV["RSCN_EXACT_WINDOW"], ","))
    keep = Elo .<= EF .<= Ehi
    targets, EF = targets[keep], EF[keep]
    win_suffix = @sprintf("_E%g_%g", Elo, Ehi)
    say("window [$Elo, $Ehi]: $(length(targets)) fillings")
end

function marker_sweep(VA, VB, VC, targets)
    pairs = ((VA, VB), (VB, VC), (VC, VA), (VA, VC), (VC, VB), (VB, VA))
    Pb = [zeros(ComplexF64, size(X, 1), size(Y, 1)) for (X, Y) in pairs]
    nu = zeros(length(targets)); prev = 0
    for (k, n) in enumerate(targets)
        r = (prev + 1):n
        for (i, (X, Y)) in enumerate(pairs)
            mul!(Pb[i], view(X, :, r), view(Y, :, r)', 1, 1)
        end
        nu[k] = real(12π * im * (sum((Pb[1] * Pb[2]) .* transpose(Pb[3])) - sum((Pb[4] * Pb[5]) .* transpose(Pb[6]))))
        prev = n
    end
    return nu
end

results = Dict{Vector{Int},Vector{Float64}}()
for (pf, (iA, iB, iC)) in zip(prefixes, regions)
    t = time()
    rows(v) = [pos[i] for i in v]
    nu = marker_sweep(Vreg[rows(iA), :], Vreg[rows(iB), :], Vreg[rows(iC), :], targets)
    results[pf] = nu
    nsites = length(iA) + length(iB) + length(iC)
    say(@sprintf("prefix %s (%d sites): marker at %d fillings (%d safe of %d) in %.0fs",
                 string(pf), nsites, length(targets), length(safe), N - 1, time() - t))
    phs = [(n, N - n) for n in targets if n < N - n && insorted(N - n, targets)]
    isempty(phs) || @printf("  PHS check on %d pairs: max|ν(n) - ν(N-n)| = %.1e\n", length(phs),
        maximum(abs(nu[searchsortedfirst(targets, a)] - nu[searchsortedfirst(targets, b)]) for (a, b) in phs))

    if !isempty(ref)
        d = JLD2.load(ref[1])
        if haskey(d["res"], pf)
            rs, rnu = d["safe"], d["res"][pf]
            common = intersect(targets, rs)
            dev = maximum(abs(nu[searchsortedfirst(targets, n)] - rnu[searchsortedfirst(rs, n)]) for n in common)
            @printf("  vs reference %s: %d common fillings, max|Δν| = %.1e\n", basename(ref[1]), length(common), dev)
        end
    end

    out = joinpath(resdir, "rscn_exact_g$(g)_prefix$(join(pf))$(win_suffix).jld2")
    jldsave(out; g, phi, prefix=pf, evals, safe, Nocc=targets, EF, nu)
    fig = scatter(nu, EF; ms=1.0, msw=0, color=:black, label=false, xlims=(-1.5, 1.5),
                  xlabel="ν", ylabel="E_F", title="exact g=$g, prefix $pf ($nsites sites)", titlefontsize=9,
                  size=(450, 650))
    vline!(fig, [-1, 0, 1]; ls=:dash, lw=0.5, color=:grey, label=false)
    savefig(fig, replace(out, ".jld2" => ".png")); savefig(fig, replace(out, ".jld2" => ".pdf"))
    say("  saved $out (+ .png/.pdf)")
end

# C3 rotation check. The digit relabeling 1->2->3->1 (c3_perm) commutes with H
# (asserted above) and maps prefix pf onto rot(pf, 1), with its children A,B,C
# onto C,A,B -- a cyclic permutation, which leaves the Kitaev marker
# unchanged. Any pair of prefixes related by a rotation must therefore give
# the same nu at every filling, to roundoff.
rot(pf, k) = [mod(d - 1 + k, 3) + 1 for d in pf]
nrot = 0
for (i, a) in enumerate(prefixes), b in prefixes[i+1:end]
    any(rot(a, k) == b for k in 1:2) || continue
    global nrot += 1
    dev = maximum(abs.(results[a] - results[b]))
    @printf("C3 rotation check %s <-> %s: max|Δν| = %.1e over %d fillings%s\n",
            string(a), string(b), dev, length(targets), dev > 1e-8 ? "   <-- FAILED" : "")
end
nrot == 0 && println("C3 rotation check: no rotation-related prefix pair given")
