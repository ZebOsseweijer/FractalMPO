using LinearAlgebra, SparseArrays, ITensors, ITensorMPS
using Printf, JLD2, CUDA

using FractalMPO

# ============================================================
# Exact (sparse, no truncation) KPM moments μ_n(k) = <v_k|T_n(H̃)|v_k> for the paper
# k-space figure (g=10, flux pi/6), at high Nmom to separate edge ladder from bulk multiplets.
#
#   bz_n<n>      : global plane wave, Γ–K–M–Γ, lattice constant L_n = (2^(n+1) − 1) a, n = 0..4
#   bz_L<L>      : same for the extra scales L = 2a, 4a (repetition distances of gen-0/1 blocks)
#   blk_<prefix> : plane wave masked to a prefix block, k = (kx, 0), kx ∈ [−2π/a, 2π/a]
#   hexagon      : global plane wave on a Cartesian grid masked to the first BZ (lattice
#                  constant a), as in kspace_spectral.jl Fig 2 → hexagon_n0.jld2
#
# Task list and k-sets are identical to scripts/local_kspace/cluster/paper_kspace_moments_g10.jl
# (the TN version), and the probes equal the TN probes up to a global phase, so the moments
# can be compared k by k. One file per k, written atomically, existing files skipped.
#
# Method: batched Chebyshev recursion V_{n+1} = 2 H̃ V_n − V_{n−1} on the GPU (CUSPARSE),
# with the doubling identities μ_{2n} = 2<V_n|V_n> − μ_0, μ_{2n+1} = 2<V_{n+1}|V_n> − μ_1
# (Nmom/2 sparse products per column).
#
#   julia --project=. scripts/local_kspace/local/paper_kspace_sparse_moments_g10.jl [label_filter]
#   NMOM=65536 (default) for bz_* / blk_*;  hexagon: NMOM_HEX=16384, NK_SIDE=121
#   CHUNK=800 columns per GPU batch
# ============================================================

g = 10
N = 3^g
a = 2.0^(-g)
phi = pi / 6
Emin, Emax, eps = -3.0, 3.0, 0.01       # scale 3.01508, same as the TN moments
Nmom = parse(Int, get(ENV, "NMOM", "65536"))
Nmom_hex = parse(Int, get(ENV, "NMOM_HEX", "16384"))
NK_SIDE = parse(Int, get(ENV, "NK_SIDE", "121"))
chunk = parse(Int, get(ENV, "CHUNK", "800"))
filt = get(ARGS, 1, "")
Nk_bz = 200
Ls = [1, 2, 3, 4, 7, 15, 31]             # L / a
regions = [("bulk", [1, 2, 2, 1, 3]), ("outer", [3, 2, 3, 2]),
           ("inner", [1, 3, 2, 3]), ("smallhole", [1, 3, 3, 2, 1])]
nk_block(w) = 2^(g - length(w) + 2) + 1
# old TN labels bz_n<n> for L = 2^(n+1) − 1, new labels bz_L<L> otherwise
bzlabel(L) = ispow2(L + 1) ? "bz_n$(round(Int, log2(L + 1)) - 1)" : "bz_L$L"

# ------------------------------------------
#   task list
# ------------------------------------------
hs = gasket_high_symmetry_points(g)          # lattice constant a
tasks = []
for L in Ls
    f = 1 / L
    ks, _, _ = kpath([hs.Γ, f .* hs.K, f .* hs.M, hs.Γ], Nk_bz)
    for (i, k) in enumerate(ks)
        push!(tasks, (label=bzlabel(L), i=i, k=k, word=Int[]))
    end
end
for (name, w) in regions
    for (i, kx) in enumerate(range(-2π / a, 2π / a; length=nk_block(w)))
        push!(tasks, (label="blk_$(join(w))", i=i, k=[kx, 0.0], word=w))
    end
end
isempty(filt) || (tasks = [t for t in tasks if occursin(filt, t.label)])
do_hex = isempty(filt) || occursin(filt, "hexagon")

root = joinpath(resultsdir("local_kspace"), "paper_g10", "moments_sparse_Nmom$Nmom")
fname(t) = joinpath(root, t.label, @sprintf("k%04d.jld2", t.i))
todo = [t for t in tasks if !isfile(fname(t))]
@printf("%d of %d k tasks to do (Nmom %d), hexagon: %s\n", length(todo), length(tasks), Nmom, do_hex)
flush(stdout)

# ------------------------------------------
#   sparse H and probes
# ------------------------------------------
sites = siteinds("Qudit", g; dim=3)
H = sierpinski_gasket_flux_mpo(sites, phi)
t0 = time()
Hs = sparse_hamiltonian_from_mpo(sites, H)
scale = (Emax - Emin) / (2 - eps)
center = (Emax + Emin) / 2
Hg = CUDA.CUSPARSE.CuSparseMatrixCSR((Hs - center * I) ./ scale)
@printf("sparse H: nnz %d, %.0f s\n", nnz(Hs), time() - t0)

words = [index_to_digits(n, g; d=3) for n in 1:N]
pos = reduce(hcat, gasket_site_position.(words))           # 2 × N
function probe(k, word)
    v = cis.(vec(k' * pos))
    if !isempty(word)
        v .*= [w[1:length(word)] == word for w in words]
    end
    return v ./ norm(v)
end

# μ (Nm × nc, real) and max |Im| per column for the probe columns V0 (CPU matrix)
function chebyshev_moments(V0::Matrix{ComplexF64}, Nm::Integer)
    @assert iseven(Nm)
    nc = size(V0, 2)
    Vn = CuMatrix(V0)
    Vn1 = Hg * Vn
    tmp = similar(Vn)
    acc = CUDA.zeros(ComplexF64, 1, nc)
    μ = CUDA.zeros(Float64, Nm, nc)
    μim = CUDA.zeros(Float64, 1, nc)
    cdot!(A, B) = sum!(acc, conj.(A) .* B)
    cdot!(Vn, Vn);  μ0 = real.(acc);  μim .= max.(μim, abs.(imag.(acc)))
    cdot!(Vn, Vn1); μ1 = real.(acc);  μim .= max.(μim, abs.(imag.(acc)))
    μ[1:1, :] .= μ0
    μ[2:2, :] .= μ1
    for m in 1:(Nm ÷ 2 - 1)
        mul!(tmp, Hg, Vn1)
        @. tmp = 2 * tmp - Vn
        Vn, Vn1, tmp = Vn1, tmp, Vn                          # Vn = V_m, Vn1 = V_{m+1}
        cdot!(Vn, Vn);  μ[2m+1:2m+1, :] .= 2 .* real.(acc) .- μ0
        cdot!(Vn1, Vn); μ[2m+2:2m+2, :] .= 2 .* real.(acc) .- μ1
        μim .= max.(μim, abs.(imag.(acc)))
    end
    return Array(μ), vec(Array(μim))
end

# ------------------------------------------
#   bz / block tasks
# ------------------------------------------
for c in Iterators.partition(todo, chunk)
    t1 = time()
    V0 = reduce(hcat, [probe(t.k, t.word) for t in c])
    μ, μim = chebyshev_moments(V0, Nmom)
    dt = time() - t1
    for (j, t) in enumerate(c)
        @assert abs(μ[1, j] - 1) < 1e-10
        file = fname(t)
        mkpath(dirname(file))
        jldsave(file * ".tmp"; label=t.label, i=t.i, k=t.k, word=t.word, μ=μ[:, j], μ_imag=μim[j],
                scale, center, Nmom, g, phi, method="sparse_exact", time=dt / length(c))
        mv(file * ".tmp", file; force=true)
    end
    @printf("chunk of %d (%s … %s): %.0f s\n", length(c), c[1].label, c[end].label, dt)
    flush(stdout)
end

# ------------------------------------------
#   hexagon (first BZ, lattice constant a); chunk files, then merged
# ------------------------------------------
if do_hex
    Gshort = [hs.b1, hs.b2, hs.b1 .+ hs.b2, -hs.b1, -hs.b2, -(hs.b1 .+ hs.b2)]
    in_bz(k) = all(dot(k, Gv) <= dot(Gv, Gv) / 2 + 1e-9 for Gv in Gshort)
    kmax = norm(hs.K)
    kaxis = range(-kmax, kmax; length=NK_SIDE)
    kgrid = [[kx, ky] for kx in kaxis, ky in kaxis if in_bz([kx, ky])]
    hexc = [[cos(θ), sin(θ)] .* norm(hs.K) for θ in (atan(hs.K[2], hs.K[1]) .+ (0:6) .* (π / 3))]

    hroot = joinpath(resultsdir("local_kspace"), "paper_g10", "moments_sparse_Nmom$Nmom_hex")
    out = joinpath(hroot, "hexagon_n0.jld2")
    parts = joinpath(hroot, "hexagon_n0_parts")
    mkpath(parts)
    cks = collect(Iterators.partition(eachindex(kgrid), chunk))
    @printf("hexagon: %d k in the BZ (NK_SIDE %d), %d chunks, Nmom %d\n", length(kgrid), NK_SIDE, length(cks), Nmom_hex)
    if !isfile(out)
        for (ic, idx) in enumerate(cks)
            pf = joinpath(parts, @sprintf("c%03d.jld2", ic))
            isfile(pf) && continue
            t1 = time()
            μ, μim = chebyshev_moments(reduce(hcat, [probe(kgrid[i], Int[]) for i in idx]), Nmom_hex)
            jldsave(pf * ".tmp"; idx=collect(idx), μ=permutedims(μ), μ_imag=μim)
            mv(pf * ".tmp", pf; force=true)
            @printf("hexagon chunk %d / %d: %.0f s\n", ic, length(cks), time() - t1)
            flush(stdout)
        end
        μ = zeros(length(kgrid), Nmom_hex)
        μ_imag = zeros(length(cks))
        for ic in eachindex(cks)
            d = load(joinpath(parts, @sprintf("c%03d.jld2", ic)))
            μ[d["idx"], :] .= d["μ"]
            μ_imag[ic] = maximum(d["μ_imag"])
        end
        μ_imag = maximum(μ_imag)
        kx = [k[1] for k in kgrid]
        ky = [k[2] for k in kgrid]
        jldsave(out * ".tmp"; kx, ky, μ, μ_imag, scale, center, hexc, Nmom=Nmom_hex, NK_SIDE, g, phi,
                method="sparse_exact")
        mv(out * ".tmp", out; force=true)
        println("saved ", out)
    end
end
println("done")
