# =============================================================================
#  Block- (spatially) resolved momentum spectral function A_B(k, ω)
# =============================================================================
#
#  Everything needed for the block-resolved A(k,ω) lives in this one file for
#  now. Each function is tagged `# PROMOTE -> <file>` with where it belongs
#  once the method has been used in anger.
#
#  The geometry / plane-wave / kpm_probe_moments functions below started as
#  copies of the ones in scripts/local_kspace/local/kspace_spectral.jl; those copies
#  have been deleted and kspace_spectral.jl now uses these.
# =============================================================================


using ITensors, ITensorMPS
using LinearAlgebra, ProgressMeter

# =============================================================================
#  1. Geometry and plane waves (copied verbatim from kspace_spectral.jl, which
#     documents the derivation: r(w) = Σ_l 2^{-l} v_{w_l} + 2^{-g} c₀, all
#     sites on a triangular Bravais lattice of spacing 2^{-g})
# =============================================================================

# PROMOTE -> SGhelper.jl
"Vertices v₁,v₂,v₃ of the root triangle and its centroid c₀, in Float64."
function gasket_vertices(; T::Type=Float64)
    v = (T[0.5, sqrt(T(3))/2], T[1.0, 0.0], T[0.0, 0.0])
    c0 = (v[1] .+ v[2] .+ v[3]) ./ 3
    return v, c0
end

# PROMOTE -> SGhelper.jl
"Closed-form site position for an address word. Reference for `digits_to_pos`."
function gasket_site_position(word::AbstractVector{<:Integer}; T::Type=Float64)
    v, c0 = gasket_vertices(; T=T)
    g = length(word)
    r = (T(2.0)^(-g)) .* c0
    for (l, digit) in enumerate(word)
        r = r .+ (T(2.0)^(-l)) .* v[digit]
    end
    return r
end

# PROMOTE -> SGhelper.jl
"Primitive vectors of the enclosing triangular lattice at generation `g`."
function gasket_lattice_vectors(g::Integer; T::Type=Float64)
    v, _ = gasket_vertices(; T=T)
    a = T(2.0)^(-g)
    return a .* v[1], a .* v[2]
end

# PROMOTE -> SGhelper.jl
"Reciprocal vectors b₁,b₂ with aᵢ·bⱼ = 2π δᵢⱼ."
function gasket_reciprocal_vectors(g::Integer; T::Type=Float64)
    a1, a2 = gasket_lattice_vectors(g; T=T)
    A = hcat(a1, a2)                 # columns are the primitive vectors
    B = 2π .* inv(A)'                # columns are the reciprocal vectors
    return B[:, 1], B[:, 2]
end

# PROMOTE -> SGhelper.jl
"""
Γ, M, K, K′ of the enclosing triangular lattice's Brillouin zone.
M = (K + K′)/2 is the midpoint of this specific K–K′ edge (see
kspace_spectral.jl for why `b1/2` is wrong here).
"""
function gasket_high_symmetry_points(g::Integer; T::Type=Float64)
    b1, b2 = gasket_reciprocal_vectors(g; T=T)
    K  = (2 .* b1 .+ b2) ./ 3
    Kp = (b1 .+ 2 .* b2) ./ 3
    M  = (K .+ Kp) ./ 2
    return (Γ = zeros(T, 2), M = M, K = K, Kp = Kp, b1 = b1, b2 = b2)
end

# PROMOTE -> SGhelper.jl
"""
    kpath(corners, npts)

Piecewise-linear path through `corners`, sampled with `npts` points
distributed proportionally to segment length. Returns `(ks, s, ticks)`.
"""
function kpath(corners::AbstractVector, npts::Integer)
    nseg = length(corners) - 1
    lens = [norm(corners[i+1] .- corners[i]) for i in 1:nseg]
    total = sum(lens)

    ks = Vector{Vector{Float64}}()
    ticks = Float64[0.0]
    s = Float64[]
    acc = 0.0

    for i in 1:nseg
        # last segment carries the endpoint, earlier ones stop just short of it
        m = max(2, round(Int, npts * lens[i] / total))
        ts = i == nseg ? range(0, 1; length=m) : range(0, 1; length=m+1)[1:end-1]
        for t in ts
            push!(ks, corners[i] .+ t .* (corners[i+1] .- corners[i]))
            push!(s, acc + t * lens[i])
        end
        acc += lens[i]
        push!(ticks, acc)
    end

    return ks, s, ticks
end

# PROMOTE -> SGhelper.jl
"""
    planewave_mps(sites, k; T=ComplexF64)

The normalized plane-wave state |k> = N^{-1/2} Σ_w e^{i k·r(w)} |w> as an
EXACT bond-dimension-1 product MPS (d=3 only).
"""
function planewave_mps(sites, k; T::Type=ComplexF64)
    g = length(sites)
    d = dim(first(sites))
    @assert d == 3 "planewave_mps is derived for the d=3 gasket only"

    v, c0 = gasket_vertices(; T=real(T))
    N = Float64(d)^g

    links = [Index(1, "Link,PlaneWave,l$n") for n in 1:(g-1)]
    tensors = Vector{ITensor}(undef, g)

    for l in 1:g
        # per-digit amplitude: the site-l factor of e^{i k·r(w)}
        amp = T[exp(im * (2.0^(-l)) * dot(k, v[a])) for a in 1:d]

        if g == 1
            tensors[l] = ITensor(amp, sites[l])
        elseif l == 1
            tensors[l] = ITensor(reshape(amp, d, 1), sites[l], links[1])
        elseif l == g
            tensors[l] = ITensor(reshape(amp, 1, d), links[g-1], sites[l])
        else
            tensors[l] = ITensor(reshape(amp, 1, d, 1), links[l-1], sites[l], links[l])
        end
    end

    ψ = MPS(tensors)
    # global phase from the 2^{-g} c₀ offset, and the 1/√N normalization
    ψ[1] *= exp(im * (2.0^(-g)) * dot(k, c0)) / sqrt(N)
    return ψ
end

# =============================================================================
#  2. Chebyshev MPO recursion with a per-order callback
# =============================================================================

# PROMOTE -> KPM.jl
"""
    chebyshev_mpo_foreach(sites, H_mpo, absorb!; Emin, Emax, Nmom, ...)

Runs T₀ = I, T₁ = H̃, T_{n+1} = 2H̃T_n − T_{n−1} with H̃ = (H − center)/scale
and calls `absorb!(n, Tn)` for n = 1..Nmom (Tn = T_{n-1}(H̃)). T_n is discarded
after the call, so memory is O(1) in Nmom. This is the loop of
`kpm_probe_moments` (kspace_spectral.jl) factored out so that different
read-outs (probe expectation values, block matrices, ...) share it.

Returns `(scale, center, dims)`, `dims[n]` = max bond dim of T_{n-1}.
"""
function chebyshev_mpo_foreach(sites, H_mpo, absorb!;
                               Emin, Emax, Nmom=200, xmax=100000, cutoff=1e-14,
                               T::Type=Float64, trunc1=true, trunc2=true,
                               alg="naive", alg2="directsum", showprogress=true,
                               desc="KPM moments ")
    @assert Nmom ≥ 2
    @assert length(sites) == length(H_mpo)

    Htilde, scale_t, center_t = rescale_mpo(sites, H_mpo; Emin=Emin, Emax=Emax, T=T, cutoff=cutoff)
    # scale/center come back in the MPO element type (ComplexF64 for flux);
    # they are real by construction.
    scale, center = real(scale_t), real(center_t)

    dims = zeros(Int, Nmom)
    function record!(n, Tn)
        absorb!(n, Tn)
        bd = bonddims(Tn)
        dims[n] = isempty(bd) ? 1 : maximum(bd)
        return nothing
    end

    T0 = identity_mpo_like(sites, H_mpo; T=T)   # T₀ = I
    T1 = Htilde                                 # T₁ = H̃
    record!(1, T0)
    record!(2, T1)

    prog = showprogress ? Progress(max(0, Nmom - 2); desc=desc) : nothing
    for n in 3:Nmom
        HT = apply(T(2) * Htilde, T1; alg=alg, cutoff=cutoff/10, maxdim=xmax)
        trunc1 && truncate!(HT; cutoff=cutoff, maxdim=xmax)

        T2 = mpo_add(HT, -1 * T0; alg=alg2, cutoff=cutoff/10, maxdim=xmax)
        HT = nothing
        trunc2 && truncate!(T2; cutoff=cutoff, maxdim=xmax)

        record!(n, T2)

        T0, T1 = T1, T2
        T2 = nothing
        showprogress && next!(prog)
    end

    return scale, center, dims
end

# PROMOTE -> KPM.jl
"""
    kpm_probe_moments(sites, H_mpo, probes; Emin, Emax, Nmom, ...)

Same signature and returns as the version in kspace_spectral.jl, now on top of
`chebyshev_mpo_foreach`: `(μ, scale, center, dims, μ_trace)` with
`μ[p, n] = <probes[p]| T_{n-1}(H̃) |probes[p]>` and `μ_trace[n] = tr T_{n-1}/N`.
"""
function kpm_probe_moments(sites, H_mpo, probes::AbstractVector{MPS};
                           Emin, Emax, Nmom=200, xmax=100000, cutoff=1e-14,
                           T::Type=Float64, trunc1=true, trunc2=true,
                           alg="naive", alg2="directsum", showprogress=true)
    P = length(probes)
    N = prod(dim.(sites))
    μ       = zeros(Float64, P, Nmom)
    μ_trace = zeros(Float64, Nmom)

    function absorb!(n, Tn)
        for p in 1:P
            @inbounds μ[p, n] = real(inner(probes[p]', Tn, probes[p]))
        end
        μ_trace[n] = real(trace_mpo(Tn)) / N
        return nothing
    end

    scale, center, dims = chebyshev_mpo_foreach(sites, H_mpo, absorb!;
        Emin=Emin, Emax=Emax, Nmom=Nmom, xmax=xmax, cutoff=cutoff, T=T,
        trunc1=trunc1, trunc2=trunc2, alg=alg, alg2=alg2,
        showprogress=showprogress, desc="KPM probe moments ")

    return μ, scale, center, dims, μ_trace
end

# =============================================================================
#  3. Dense blocks of MPOs / MPSs
# =============================================================================
# A block is addressed by a word w of length m = g - s: the 3^s sites whose
# address starts with w. The leading m cores are contracted with one-hot
# vectors, the trailing s cores are left open and contracted densely. The
# output ordering matches mpo_dense / mps_dense / index_to_digits (first digit
# most significant), so the block is the contiguous range of the dense matrix
# starting at digits_to_index(vcat(w, ones(s))).

# PROMOTE -> TNhelper.jl
"All 3^s (d^s) digit words of length s in index_to_digits order; [Int[]] for s = 0."
_block_words(s::Integer; d::Integer=3) = s == 0 ? [Int[]] : [index_to_digits(k, s; d=d) for k in 1:d^s]

# PROMOTE -> TNhelper.jl
function _onehot_like(s::Index, a::Integer, ref, T)
    v = zeros(T, dim(s))
    v[a] = one(T)
    return to_device_like(ITensor(v, s), ref)
end

# PROMOTE -> TNhelper.jl
"""
    mpo_block_matrix(sites, W::MPO, word)

Dense d^s × d^s matrix  B[i, j] = <word∘u_i| W |word∘u_j>,  u = _block_words(s),
s = g - length(word). Same (row = output, column = input) convention as mpo_dense.
"""
function mpo_block_matrix(sites, W::MPO, word::AbstractVector{<:Integer})
    g = length(sites)
    m = length(word)
    @assert length(W) == g && m <= g
    d = dim(first(sites))
    T = eltype(W[1])

    t = ITensor(one(T))
    for n in 1:g
        if n <= m
            t *= W[n] * _onehot_like(prime(sites[n]), word[n], W, T) * _onehot_like(sites[n], word[n], W, T)
        else
            t *= W[n]
        end
    end
    t = adapt(Array, t)

    m == g && return fill(scalar(t), 1, 1)
    free = reverse(sites[m+1:g])        # reverse: last digit fastest, as mpo_dense
    return reshape(Array(t, prime.(free)..., free...), d^(g - m), d^(g - m))
end

# PROMOTE -> TNhelper.jl
"Dense length-d^s vector  v[i] = <word∘u_i|ψ>, ordering as mpo_block_matrix."
function mps_block_vector(sites, ψ::MPS, word::AbstractVector{<:Integer})
    g = length(sites)
    m = length(word)
    @assert length(ψ) == g && m <= g
    d = dim(first(sites))
    T = eltype(ψ[1])

    t = ITensor(one(T))
    for n in 1:g
        t *= n <= m ? ψ[n] * _onehot_like(sites[n], word[n], ψ, T) : ψ[n]
    end
    t = adapt(Array, t)

    m == g && return [scalar(t)]
    return reshape(Array(t, reverse(sites[m+1:g])...), d^(g - m))
end

# =============================================================================
#  4. Block moments  μ_B[:, :, n] = [T_{n-1}(H̃)]_{B,B}
# =============================================================================

# PROMOTE -> KPM.jl
"""
    kpm_block_moments(sites, H_mpo, blocks; Emin, Emax, Nmom, ...)

MPO (operator) route. One Chebyshev recursion serves all `blocks` (a vector of
words; different lengths, i.e. different scales, are allowed). Returns
`(μ, scale, center, dims)` with `μ[b]` of size (3^s_b, 3^s_b, Nmom).

Cost is dominated by the T_n recursion, O(Nmom · g · χ³) with exact χ up to
d^(2⌊g/2⌋); the block read-out adds only O(n_blocks · g · χ²) per order.
Practical for g ≲ 8-10; see kpm_block_moments_mps for large g.
"""
function kpm_block_moments(sites, H_mpo, blocks::AbstractVector{<:AbstractVector{<:Integer}};
                           Emin, Emax, Nmom=200, xmax=100000, cutoff=1e-14,
                           T::Type=ComplexF64, showprogress=true, kwargs...)
    g = length(sites)
    d = dim(first(sites))
    μ = [zeros(ComplexF64, d^(g - length(w)), d^(g - length(w)), Nmom) for w in blocks]

    function absorb!(n, Tn)
        for (b, w) in enumerate(blocks)
            μ[b][:, :, n] .= mpo_block_matrix(sites, Tn, w)
        end
        return nothing
    end

    scale, center, dims = chebyshev_mpo_foreach(sites, H_mpo, absorb!;
        Emin=Emin, Emax=Emax, Nmom=Nmom, xmax=xmax, cutoff=cutoff, T=T,
        showprogress=showprogress, desc="KPM block moments ", kwargs...)

    return μ, scale, center, dims
end

# PROMOTE -> KPM.jl
"""
    kpm_block_moments_mps(sites, H_mpo, word; Emin, Emax, Nmom, maxdim, cutoff, T)

MPS (vector) route for ONE block: runs |v_{n+1}> = 2H̃|v_n> − |v_{n−1}> from
each of the 3^s basis states |r> of the block and reads out <r'|v_n> for
r' in the block. Same output layout as one entry of kpm_block_moments, plus
`dims[n]` = max bond dim over the 3^s vectors at order n.

This is the large-g route: the start states are product states, and the cost
is 3^s · Nmom · O(g · D³) with D the (light-cone limited) bond dimension, so
keep s small and select few blocks. Independent of the MPO route (different
truncation structure), hence also a cross-check.
"""
function kpm_block_moments_mps(sites, H_mpo, word::AbstractVector{<:Integer};
                               Emin, Emax, Nmom=200, maxdim=10000, cutoff=1e-12,
                               T::Type=ComplexF64, showprogress=true)
    @assert Nmom ≥ 2
    g = length(sites)
    d = dim(first(sites))
    s = g - length(word)

    Htilde, scale_t, center_t = rescale_mpo(sites, H_mpo; Emin=Emin, Emax=Emax, T=T, cutoff=cutoff)
    scale, center = real(scale_t), real(center_t)

    us = _block_words(s; d=d)
    μ = zeros(ComplexF64, d^s, d^s, Nmom)
    dims = zeros(Int, Nmom)
    maxbd(v) = (bd = bonddims(v); isempty(bd) ? 1 : maximum(bd))

    prog = showprogress ? Progress(d^s * Nmom; desc="KPM block moments (MPS) ") : nothing
    for (j, u) in enumerate(us)
        ψ  = to_device_like(basis_state_mps(sites, vcat(word, u); T=T), H_mpo)
        v0 = ψ
        v1 = apply(Htilde, ψ; cutoff=cutoff, maxdim=maxdim)
        μ[:, j, 1] .= mps_block_vector(sites, v0, word)
        μ[:, j, 2] .= mps_block_vector(sites, v1, word)
        dims[1] = max(dims[1], maxbd(v0))
        dims[2] = max(dims[2], maxbd(v1))

        for n in 3:Nmom
            v2 = add(2 * apply(Htilde, v1; cutoff=cutoff, maxdim=maxdim), -1 * v0;
                     cutoff=cutoff, maxdim=maxdim)
            μ[:, j, n] .= mps_block_vector(sites, v2, word)
            dims[n] = max(dims[n], maxbd(v2))
            v0, v1 = v1, v2
            showprogress && next!(prog)
        end
    end

    return μ, scale, center, dims
end

# =============================================================================
#  5. Positions and the block spectral function
# =============================================================================

# PROMOTE -> SGhelper.jl
"(3^s × 2) Float64 site positions of block `word` at generation g, ordering as mpo_block_matrix."
function block_site_positions(word::AbstractVector{<:Integer}, g::Integer; d::Integer=3)
    us = _block_words(g - length(word); d=d)
    return permutedims(hcat([gasket_site_position(vcat(word, u)) for u in us]...))
end

# PROMOTE -> KPM.jl
"""
    block_spectral_function(μB, pos, kpts, scale, center; E_center, E_width, nE=201, energies=nothing)

From block moments μB (N_B × N_B × Nmom) and block positions `pos` (N_B × 2):

    M(E)      = Σ_n c_n(E) μB[:, :, n]          (Jackson KPM, as reconstruct_ldos)
    A[k, E]   = Re φ_k† M(E) φ_k / N_B,   φ_k(r) = e^{i k·r}
    ldos[E]   = Re tr M(E) / N_B                (= k-average of A, block-averaged LDOS)

on `energies = range(E_center − E_width/2, E_center + E_width/2; length=nE)`
(or the explicit `energies`). The window is post-processing only: resolution
is fixed by Nmom (δE ≈ π·scale/Nmom), not by E_width. Returns (A, ldos, energies).
"""
function block_spectral_function(μB::AbstractArray{<:Number,3}, pos::AbstractMatrix,
                                 kpts::AbstractVector, scale::Real, center::Real;
                                 E_center=nothing, E_width=nothing, nE::Integer=201,
                                 energies=nothing)
    if energies === nothing
        (E_center === nothing || E_width === nothing) && error("pass E_center and E_width, or energies")
        # the flux model has a macroscopically degenerate level at E=0; an
        # odd grid centred on it keeps it on a grid point (see flux DOS notes)
        isodd(nE) || @warn "nE=$nE is even; use odd nE so symmetric windows contain their centre"
        energies = collect(range(E_center - E_width / 2, E_center + E_width / 2; length=nE))
    end

    nB, nB2, Nmom = size(μB)
    @assert nB == nB2 == size(pos, 1)

    # Same kernel/weights as reconstruct_ldos (_coefficients_DOS, 1/(π·scale·√(1−x²)),
    # zero outside |x|<1), but as one (N_B² × Nmom) × (Nmom × nE) product instead
    # of a per-energy loop: needed at Nmom ~ 10⁴, nE ~ 10³.
    flat = reshape(μB, nB^2, Nmom)
    Cm = zeros(Float64, Nmom, length(energies))
    for (j, E) in enumerate(energies)
        x = (E - center) / scale
        abs(x) >= 1 && continue
        Cm[:, j] .= _coefficients_DOS(x, Nmom, Float64) ./ (π * scale * sqrt(1 - x^2))
    end
    M = reshape(flat * Cm, nB, nB, length(energies))

    A = zeros(Float64, length(kpts), length(energies))
    ldos = zeros(Float64, length(energies))
    Φ = exp.(im .* (pos * hcat(kpts...)))           # N_B × Nk, column k = φ_k
    for e in eachindex(energies)
        Me = @view M[:, :, e]
        ldos[e] = real(tr(Me)) / nB
        A[:, e] .= vec(real.(sum(conj.(Φ) .* (Me * Φ); dims=1))) ./ nB
    end

    return A, ldos, energies
end

# PROMOTE -> SGhelper.jl
"""
    block_planewave_mps(sites, k, word; T=ComplexF64)

Plane wave restricted to block `word` and normalized on it,
|k_B> = N_B^{-1/2} Σ_{r∈B} e^{i k·r} |r>, as an exact bond-dimension-1 product
MPS (the fixed cores are one-hot times their phase). Then
<k_B| δ(E−H) |k_B> = A_B(k,E), so KPM_mps on this state gives A_B at one k
without the 3^s basis-state recursions of kpm_block_moments_mps: the cost is
per k-point and independent of s. word = [] gives planewave_mps.
"""
function block_planewave_mps(sites, k, word::AbstractVector{<:Integer}; T::Type=ComplexF64)
    g = length(sites)
    m = length(word)
    ψ = planewave_mps(sites, k; T=T)
    for l in 1:m
        s = sites[l]
        mask = zeros(real(T), dim(s))
        mask[word[l]] = 1
        ψ[l] = ψ[l] * ITensor(Diagonal(mask), prime(s), s)
        ψ[l] = noprime(ψ[l])
    end
    # planewave_mps is normalized over N sites; the block has N_B = N / 3^m
    ψ[1] *= sqrt(Float64(dim(first(sites)))^m)
    return ψ
end

# PROMOTE -> TopoInv.jl
"""
    dense_chern_marker(P, x, y; Λ=5)

Dense exact version of `chern_marker_operator` (TopoInv.jl), term by term:
    C = 2πΛ² i [cXcY C1 + sXsY C2 − cXsY C3 − sXcY C4],
    C1 = Q sX P sY Q − P sX Q sY P   (sX = sin(X/Λ) etc., C2..C4 analogous)
Returns diag(C) (complex; the real part is the marker, not yet divided by A_site).
For validating / choosing blocks at small g only: O(N³) time, O(N²) memory.
"""
function dense_chern_marker(P::AbstractMatrix, x::AbstractVector, y::AbstractVector; Λ=5)
    Q = I - P
    sX, cX = Diagonal(sin.(x ./ Λ)), Diagonal(cos.(x ./ Λ))
    sY, cY = Diagonal(sin.(y ./ Λ)), Diagonal(cos.(y ./ Λ))
    # diag(A * B) without forming A * B
    diagprod(A, B) = vec(sum(A .* transpose(B); dims=2))
    Cterm(DX, DY) = diagprod(Q * DX * P, DY * Q) .- diagprod(P * DX * Q, DY * P)
    C = diag(cX * cY) .* Cterm(sX, sY) .+ diag(sX * sY) .* Cterm(cX, cY) .-
        diag(cX * sY) .* Cterm(sX, cY) .- diag(sX * cY) .* Cterm(cX, sY)
    return (2π * Λ^2 * im) .* C
end

# =============================================================================
#  6. Sparse exact route (g ≲ 11): reference where dense diagonalization is
#     impossible (g=10: dense H alone is 56 GB) but N-vectors are cheap
# =============================================================================
using SparseArrays

# PROMOTE -> Hamils.jl
"""
    sparse_hamiltonian_from_mpo(sites, H::MPO; d=3)

Sparse copy of a nearest-neighbour gasket MPO. Neighbours are found from the
geometry (all sites sit on the triangular lattice of spacing a = 2^-g, and
neighbours are at distance a); every nonzero, including the diagonal, is READ
FROM THE MPO with mpo_element, so hopping phases / gauge are exactly those of H.
Validate against mpo_dense at small g: bonds the geometry misses would be
silently dropped.
"""
function sparse_hamiltonian_from_mpo(sites, H::MPO; d::Integer=3)
    g = length(sites)
    N = d^g
    a = 2.0^(-g)
    v, _ = gasket_vertices()
    A = hcat(a .* v[1], a .* v[2])                      # lattice basis (columns)
    words = [index_to_digits(n, g; d=d) for n in 1:N]
    lat = [round.(Int, A \ gasket_site_position(w)) for w in words]   # integer coords (+ const)
    index = Dict(l => n for (n, l) in enumerate(lat))
    @assert length(index) == N "site positions are not distinct on the lattice"
    dirs = ([1, 0], [0, 1], [1, -1])                    # the three neighbour directions (+ reverses)
    I_, J_, V_ = Int[], Int[], ComplexF64[]
    for n in 1:N
        hnn = mpo_element(sites, H, words[n], words[n])
        abs(hnn) > 1e-12 && (push!(I_, n); push!(J_, n); push!(V_, hnn))   # MPO roundoff on the diagonal is ~1e-16
        for dv in dirs
            m = get(index, lat[n] .+ dv, 0)
            m == 0 && continue
            hmn = mpo_element(sites, H, words[m], words[n])          # <m|H|n>
            push!(I_, m); push!(J_, n); push!(V_, hmn)
            push!(I_, n); push!(J_, m); push!(V_, conj(hmn))         # Hermitian partner
        end
    end
    return sparse(I_, J_, V_, N, N)
end

# PROMOTE -> KPM.jl
"""
    sparse_block_moments(Hs, g, blocks; Emin, Emax, Nmom, eps=0.01, showprogress=true)

Exact (no truncation) block moments μ_B[:, :, n] = [T_{n-1}(H̃)]_{B,B} by the
vector Chebyshev recursion on the sparse H, started from all 3^s basis states
of each block at once (one N × 3^s dense block of vectors). Same output layout
and (scale, center) convention as kpm_block_moments / rescale_mpo.
Cost per block: Nmom sparse×dense products with 3^s columns.
"""
function sparse_block_moments(Hs::SparseMatrixCSC, g::Integer, blocks; Emin, Emax, Nmom::Integer=200,
                              eps::Real=0.01, showprogress::Bool=true)
    scale = (Emax - Emin) / (2 - eps)
    center = (Emax + Emin) / 2
    N = size(Hs, 1)
    Ht = (Hs - center * I) ./ scale
    μ = Vector{Array{ComplexF64,3}}(undef, length(blocks))
    for (b, w) in enumerate(blocks)
        s = g - length(w)
        nB = 3^s
        i0 = digits_to_index(vcat(w, ones(Int, s)); d=3)
        r = i0:i0+nB-1
        μb = zeros(ComplexF64, nB, nB, Nmom)
        V0 = zeros(ComplexF64, N, nB)
        for j in 1:nB
            V0[r[j], j] = 1
        end
        V1 = Ht * V0
        μb[:, :, 1] .= V0[r, :]
        μb[:, :, 2] .= V1[r, :]
        prog = showprogress ? Progress(Nmom - 2; desc="sparse block moments $(join(w)) ") : nothing
        for n in 3:Nmom
            V2 = 2 .* (Ht * V1) .- V0
            μb[:, :, n] .= V2[r, :]
            V0, V1 = V1, V2
            showprogress && next!(prog)
        end
        μ[b] = μb
    end
    return μ, scale, center
end

# PROMOTE -> KPM.jl
"""
    sparse_diagonal_moments(Hs, idx; Emin, Emax, Nmom, eps=0.01, batch=64, showprogress=true)

Exact diagonal moments μ[j, n] = <r_j|T_{n-1}(H̃)|r_j> for the basis states r_j = idx[j], by the
vector Chebyshev recursion on the sparse H with the doubling identities
μ_2k = 2<v_k|v_k> − μ_0, μ_2k+1 = 2<v_k+1|v_k> − μ_1 (Weiße et al., RMP 78, 275, Eq. 34), so only
⌈Nmom/2⌉ products per start state. Real (the products of commuting T_n are Hermitian).
Start states are processed in column batches of `batch`, threaded over batches.
Layout (sites × Nmom) and (scale, center) as reconstruct_ldos / sparse_block_moments.
"""
function sparse_diagonal_moments(Hs::SparseMatrixCSC, idx::AbstractVector{<:Integer}; Emin, Emax,
                                 Nmom::Integer=200, eps::Real=0.01, batch::Integer=64,
                                 showprogress::Bool=true)
    @assert Nmom ≥ 2
    scale = (Emax - Emin) / (2 - eps)
    center = (Emax + Emin) / 2
    N = size(Hs, 1)
    Ht = (Hs - center * I) ./ scale
    μ = zeros(Float64, length(idx), Nmom)
    chunks = collect(Iterators.partition(eachindex(idx), batch))
    # column-wise Re<A_c|B_c> without temporaries (allocations serialize the threads on GC)
    cdot(A, B) = [real(dot(view(A, :, c), view(B, :, c))) for c in axes(A, 2)]
    prog = showprogress ? Progress(length(chunks); desc="sparse diagonal moments ") : nothing
    Threads.@threads :dynamic for js in chunks
        nb = length(js)
        V0 = zeros(ComplexF64, N, nb)            # v_k
        for (c, j) in enumerate(js)
            V0[idx[j], c] = 1
        end
        V1 = Ht * V0                             # v_k+1
        μ0 = cdot(V0, V0)
        μ1 = cdot(V1, V0)
        μ[js, 1] .= μ0
        μ[js, 2] .= μ1
        k = 1
        while 2k < Nmom
            mul!(V0, Ht, V1, 2, -1)              # V0 <- v_k+1 = 2 H̃ v_k − v_k−1
            V0, V1 = V1, V0                      # (V0, V1) = (v_k, v_k+1)
            μ[js, 2k+1] .= 2 .* cdot(V0, V0) .- μ0
            2k + 2 <= Nmom && (μ[js, 2k+2] .= 2 .* cdot(V1, V0) .- μ1)
            k += 1
        end
        showprogress && next!(prog)
    end
    return μ, scale, center
end
