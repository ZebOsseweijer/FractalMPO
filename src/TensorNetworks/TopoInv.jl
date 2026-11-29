using ITensors, ITensorMPS, LinearAlgebra, CUDA
using Adapt



# Built directly from an exact diagonal position MPO (e.g. `position_mpo`)
# rather than TCI-interpolating a scalar function and promoting it via
# mps2mpo/_asdiagonal -- that route was confirmed to produce a wrong
# operator for the region-projector diagonal MPOs (see the comment at
# prefix_region_projector_mpo below) and was never fixed here. Going
# through the exact diagonal (mpo_diagonal_mps -> mps_dense) and rebuilding
# with dense_to_mpo -- the same route already validated for the region
# projectors -- sidesteps both the TCI approximation error and the
# _asdiagonal bug.
function get_sin_op(sites, X::MPO, Λ; cutoff::Real=1e-12, maxdim::Integer=10000)
    x = mps_dense(sites, mpo_diagonal_mps(sites, X))
    return dense_to_mpo(Diagonal(sin.(x ./ Λ)), sites; cutoff=cutoff, maxdim=maxdim)
end

function get_cos_op(sites, X::MPO, Λ; cutoff::Real=1e-12, maxdim::Integer=10000)
    x = mps_dense(sites, mpo_diagonal_mps(sites, X))
    return dense_to_mpo(Diagonal(cos.(x ./ Λ)), sites; cutoff=cutoff, maxdim=maxdim)
end

# ----------------------------------------------------------
#   Exact, scalable sin/cos of an ADDITIVE diagonal position MPO
#
# get_sin_op/get_cos_op go through dense_to_mpo, which materialises a dense
# d^L x d^L matrix (~20 TB at g=13) -- only usable at small L. On the ternary
# gasket every child map is T -> (T + v_d)/2, so the position is additive in
# the digits, x(r) = x0 + sum_n t_n(d_n). Then e^{ix/Λ} is a product of one
# phase per core, and (cos, sin)(x/Λ) is carried exactly by a bond-dim-2 MPO
# of 2x2 rotations: nothing dense, any L.
#
# x0 and t are read off the given X (not recomputed from geometry), and
# additivity is verified on random words; the d=4 filled flake is NOT
# additive (digit 4 is an inverted triangle) and fails the check.
# ----------------------------------------------------------
function _additive_digit_terms(sites, X::MPO; nchecks::Integer=200, rtol::Real=1e-8,
                               rng::AbstractRNG=Random.Xoshiro(0))
    L = length(sites)
    d = dim(first(sites))
    Xc = adapt(Array, X)
    x(word) = real(mpo_element(sites, Xc, word, word))

    base = ones(Int, L)
    x0 = x(base)
    t = zeros(Float64, L, d)
    for n in 1:L, a in 2:d
        w = copy(base)
        w[n] = a
        t[n, a] = x(w) - x0
    end

    xadd(w) = x0 + sum(t[n, w[n]] for n in 1:L)
    tol = rtol * max(abs(x0), maximum(abs, t), 1.0)
    additive = all(_ -> (w = rand(rng, 1:d, L); abs(x(w) - xadd(w)) <= tol), 1:nchecks)

    return additive, x0, t
end

function additive_trig_mpo(sites, x0::Real, t::AbstractMatrix, Λ, fn::Symbol; T::Type=Float64)
    @assert fn in (:sin, :cos)
    L = length(sites)
    d = dim(first(sites))

    f(φ) = fn == :sin ? sin(φ) : cos(φ)
    # row vector (cos φ, sin φ) * rot(θ) = (cos(φ+θ), sin(φ+θ))
    rot(θ) = T[cos(θ) sin(θ); -sin(θ) cos(θ)]

    if L == 1
        s = sites[1]
        W = ITensor(T, s', s)
        for a in 1:d
            W[s' => a, s => a] = f((x0 + t[1, a]) / Λ)
        end
        return MPO([W])
    end

    links = [Index(2, "Link,Trig,l=$n") for n in 1:L-1]
    Ws = Vector{ITensor}(undef, L)
    k = fn == :cos ? 1 : 2

    for n in 1:L
        s = sites[n]
        if n == 1
            r = links[1]
            W = ITensor(T, s', s, r)
            for a in 1:d
                φ = (x0 + t[1, a]) / Λ
                W[s' => a, s => a, r => 1] = cos(φ)
                W[s' => a, s => a, r => 2] = sin(φ)
            end
        elseif n < L
            l, r = links[n-1], links[n]
            W = ITensor(T, l, s', s, r)
            for a in 1:d
                M = rot(t[n, a] / Λ)
                for i in 1:2, j in 1:2
                    W[l => i, s' => a, s => a, r => j] = M[i, j]
                end
            end
        else
            l = links[L-1]
            W = ITensor(T, l, s', s)
            for a in 1:d
                M = rot(t[L, a] / Λ)
                for i in 1:2
                    W[l => i, s' => a, s => a] = M[i, k]
                end
            end
        end
        Ws[n] = W
    end

    return MPO(Ws)
end

# (sin, cos)(X/Λ): exact bond-dim-2 route when X is additive in the digits,
# otherwise the dense route (small L only).
function trig_ops(sites, X::MPO, Λ; cutoff::Real=1e-12, maxdim::Integer=10000)
    TX = real(eltype(X[1]))
    additive, x0, t = _additive_digit_terms(sites, X; rtol=sqrt(eps(TX)))
    if additive
        return additive_trig_mpo(sites, x0, t, Λ, :sin; T=TX), additive_trig_mpo(sites, x0, t, Λ, :cos; T=TX)
    end
    @warn "Position MPO is not additive in the digits; falling back to dense sin/cos " *
          "(builds a $(dim(first(sites)))^$(length(sites)) square dense matrix)."
    return get_sin_op(sites, X, Λ; cutoff=cutoff, maxdim=maxdim), get_cos_op(sites, X, Λ; cutoff=cutoff, maxdim=maxdim)
end

# ---------------------------------------------------
#   Topology
# ---------------------------------------------------

# `T` (element type of the identity in Q = I - P) is a required keyword: this
# used to read the calling script's global `T` implicitly, which only worked
# because every caller happened to define one before the call.
function chern_marker_operator(
    sites, P::MPO, X::MPO, Y::MPO;
    T::Type, maxdim::Integer = 1000, cutoff::Real = 1e-8, Λ=5)

    Id = identity_mpo_like(sites, P; T=T)
    Q = add(Id, -one(T) * P; alg="densitymatrix")
    truncate!(Q; maxdim=maxdim, cutoff=cutoff)

    # sin/cos of a position MPO are exactly bond dim 2. These used a hard-coded
    # cutoff=1e-4, which dropped the 2nd singular value (bond dim 1) and gave
    # position errors ~1 lattice spacing at g=6 -> ~24% error in the marker
    # (checked against dense exact P at g=6, Nocc=243). Keep them at `cutoff`.
    # trig_ops builds them exactly without any dense step when X, Y are
    # additive in the digits (ternary gasket); see additive_trig_mpo.
    sinX_op, cosX_op = trig_ops(sites, X, Λ; cutoff=cutoff, maxdim=maxdim)
    sinY_op, cosY_op = trig_ops(sites, Y, Λ; cutoff=cutoff, maxdim=maxdim)

    sinX_op = to_device_like(sinX_op, P)
    cosX_op = to_device_like(cosX_op, P)
    sinY_op = to_device_like(sinY_op, P)
    cosY_op = to_device_like(cosY_op, P)

    cosXcosY = apply(cosX_op, cosY_op; maxdim=maxdim, cutoff=cutoff,)
    sinXsinY = apply(sinX_op, sinY_op; maxdim=maxdim, cutoff=cutoff,)
    cosXsinY = apply(cosX_op, sinY_op; maxdim=maxdim, cutoff=cutoff,)
    sinXcosY = apply(sinX_op, cosY_op; maxdim=maxdim, cutoff=cutoff,)

    sinY_P = apply(sinY_op, P;  maxdim=maxdim, cutoff=cutoff)
    cosY_P = apply(cosY_op, P;  maxdim=maxdim, cutoff=cutoff)
    P_sinX = apply(P,  sinX_op; maxdim=maxdim, cutoff=cutoff)
    P_cosX = apply(P,  cosX_op; maxdim=maxdim, cutoff=cutoff)
    sinY_Q = apply(sinY_op, Q;  maxdim=maxdim, cutoff=cutoff)
    cosY_Q = apply(cosY_op, Q;  maxdim=maxdim, cutoff=cutoff)
    Q_sinX = apply(Q,  sinX_op; maxdim=maxdim, cutoff=cutoff)
    Q_cosX = apply(Q,  cosX_op; maxdim=maxdim, cutoff=cutoff)
    println("Quenched operator products done")

    # C1 = Q sinX P sinY Q − P sinX Q sinY P
    C1 = apply(Q_sinX, P;      maxdim=maxdim, cutoff=cutoff)
    C1 = apply(C1,     sinY_Q; maxdim=maxdim, cutoff=cutoff)
    c1 = apply(P_sinX, Q;      maxdim=maxdim, cutoff=cutoff)
    c1 = apply(c1,     sinY_P; maxdim=maxdim, cutoff=cutoff)
    C1 = +(C1, T(-1.0) * c1; maxdim=maxdim, cutoff=cutoff)
    println("C1 done")

    # C2 = Q cosX P cosY Q − P cosX Q cosY P
    C2 = apply(Q_cosX, P;      maxdim=maxdim, cutoff=cutoff)
    C2 = apply(C2,     cosY_Q; maxdim=maxdim, cutoff=cutoff)
    c2 = apply(P_cosX, Q;      maxdim=maxdim, cutoff=cutoff)
    c2 = apply(c2,     cosY_P; maxdim=maxdim, cutoff=cutoff)
    C2 = +(C2, T(-1.0) * c2; maxdim=maxdim, cutoff=cutoff)
    println("C2 done")

    # C3 = Q sinX P cosY Q − P sinX Q cosY P
    C3 = apply(Q_sinX, P;      maxdim=maxdim, cutoff=cutoff)
    C3 = apply(C3,     cosY_Q; maxdim=maxdim, cutoff=cutoff)
    c3 = apply(P_sinX, Q;      maxdim=maxdim, cutoff=cutoff)
    c3 = apply(c3,     cosY_P; maxdim=maxdim, cutoff=cutoff)
    C3 = +(C3, T(-1.0) * c3; maxdim=maxdim, cutoff=cutoff)
    println("C3 done")

    # C4 = Q cosX P sinY Q − P cosX Q sinY P
    C4 = apply(Q_cosX, P;      maxdim=maxdim, cutoff=cutoff)
    C4 = apply(C4,     sinY_Q; maxdim=maxdim, cutoff=cutoff)
    c4 = apply(P_cosX, Q;      maxdim=maxdim, cutoff=cutoff)
    c4 = apply(c4,     sinY_P; maxdim=maxdim, cutoff=cutoff)
    C4 = +(C4, T(-1.0) * c4; maxdim=maxdim, cutoff=cutoff)
    println("C4 done")

    # Multiply each Cᵢ by its site-dependent diagonal coefficient.
    term1 = apply(cosXcosY, C1; maxdim=maxdim, cutoff=cutoff,)
    term2 = apply(sinXsinY, C2; maxdim=maxdim, cutoff=cutoff,)
    term3 = apply(cosXsinY, C3; maxdim=maxdim, cutoff=cutoff,)
    term4 = apply(sinXcosY, C4; maxdim=maxdim, cutoff=cutoff,)

    C = add(term1, term2, -one(T) * term3, -one(T) * term4; alg="densitymatrix")
    C *= T(2π * Λ^2) * im
    truncate!(C; maxdim=maxdim, cutoff=cutoff)

    return C
end

# ----------------------------------------------------------
#   Diagonal of a product of MPOs, without forming the product
#
# ring_diagonal returns <r|O1 O2 ... Ok|r> for every site r whose word starts
# with `prefix`, in index_to_digits(j, L - length(prefix)) order (the order of
# block_chern_marker's words). Per site n and digit a the k site tensors form a
# ring: r_n fixed on O1's output and Ok's input, the site index between O_i and
# O_{i+1} summed. Contracting sites left to right gives an environment with one
# open link per MPO; words sharing a prefix share it, so a depth-first walk
# over the digit tree keeps one environment per depth. Exact: no truncation,
# memory ~ prod(link dims) at the widest bond (MPO x MPO products of
# chern_marker_operator OOM at g=10 at maxdim=2000).
# ----------------------------------------------------------
function ring_diagonal(sites, ops::AbstractVector{<:MPO}; prefix::AbstractVector{<:Integer}=Int[])
    L = length(sites)
    d = dim(first(sites))
    k = length(ops)
    m = length(prefix)
    @assert all(length(O) == L for O in ops)
    @assert m <= L && all(x -> x in 1:d, prefix)

    # Own link indices per factor, so an MPO used twice (Q in Q a P b Q) is two tensors.
    ops = [sim(linkinds, adapt(Array, O)) for O in ops]
    T = promote_type(map(O -> eltype(O[1]), ops)...)

    # ring[n][a]: the k site tensors of site n with digit a on both ends.
    ring = Vector{Vector{Vector{ITensor}}}(undef, L)
    for n in 1:L
        s = sites[n]
        c = [sim(s) for _ in 0:k]
        ts = [replaceinds(ops[i][n], (prime(s), s), (c[i], c[i+1])) for i in 1:k]
        ring[n] = [begin
                       e = zeros(T, d); e[a] = one(T)
                       t = copy(ts)
                       t[1] *= ITensor(e, c[1])
                       t[k] *= ITensor(e, c[k+1])
                       t
                   end for a in 1:d]
    end

    out = T[]
    sizehint!(out, d^(L - m))
    function walk(n, E)
        for a in (n <= m ? (prefix[n]:prefix[n]) : (1:d))
            En = E
            for t in ring[n][a]
                En = En * t
            end
            n == L ? push!(out, scalar(En)) : walk(n + 1, En)
        end
    end
    walk(1, ITensor(one(T)))
    return out
end

# Diagonal <r|C|r> of chern_marker_operator's C, from ring_diagonal: the
# diagonal coefficients cos/sin(x(r)/Λ) of chern_marker_operator sit on the
# left, so
#   <r|C|r> = 2πΛ²i [cXcY C1 + sXsY C2 - cXsY C3 - sXcY C4]_rr,
#   Ci = Q a P b Q - P a Q b P,  (a,b) = (sX,sY), (cX,cY), (sX,cY), (cX,sY),
# i.e. 8 five-factor rings. Q = 1 - P by direct sum (exact, chi+1), trig ops
# exact (trig_ops). Returns (values, words) as block_chern_marker at scale 0.
function chern_marker_diagonal(sites, P::MPO, X::MPO, Y::MPO; T::Type=ComplexF64, Λ=5,
                               prefix::AbstractVector{<:Integer}=Int[], verbose::Bool=true)
    P = adapt(Array, P)
    Q = add(identity_mpo(sites; T=T), -one(T) * P; alg="directsum")
    sX, cX = trig_ops(sites, adapt(Array, X), Λ)
    sY, cY = trig_ops(sites, adapt(Array, Y), Λ)

    diag1(O) = ring_diagonal(sites, [O]; prefix=prefix)
    sx, cx, sy, cy = diag1(sX), diag1(cX), diag1(sY), diag1(cY)

    t0 = time()
    function Cdiag(a, b, name)
        t = time()
        v = ring_diagonal(sites, [Q, a, P, b, Q]; prefix=prefix) .-
            ring_diagonal(sites, [P, a, Q, b, P]; prefix=prefix)
        verbose && (println(@sprintf("  %s ring pair: %.0fs (total %.0fs)", name, time() - t, time() - t0)); flush(stdout))
        return v
    end
    C = cx .* cy .* Cdiag(sX, sY, "C1") .+ sx .* sy .* Cdiag(cX, cY, "C2") .-
        cx .* sy .* Cdiag(sX, cY, "C3") .- sx .* cy .* Cdiag(cX, sY, "C4")
    C .*= T(2π * Λ^2) * im

    d = dim(first(sites))
    nfree = length(sites) - length(prefix)
    return C, [index_to_digits(j, nfree; d=d) for j in 1:d^nfree]
end

function local_chern_marker(sites, C_op::MPO; d::Integer=dim(first(sites)))

    g = length(sites)
    N = d^g

    @show dim(first(sites))
    @show d
    @show eltype(C_op[1])
    @show typeof(storage(C_op[1]))

    T = eltype(C_op[1])
    marker = zeros(T, N)

    @showprogress for α in 1:N
        word = index_to_digits(α, g; d=d)
        ψα = basis_state_mps_like(sites, word, C_op)
        ψα = to_device_like(ψα, C_op)

        marker[α] = inner(ψα', C_op, ψα)
    end

    return marker
end

# ----------------------------------------------------------
#   Scale/position-resolved (block-averaged) local Chern marker
#
# D is the diagonal of C_op as an MPS (mpo_diagonal_mps), i.e. <r|C|r> for
# every site. The first length(prefix) cores are fixed to the prefix digits
# (position), the last `scale` cores are averaged with (1,...,1)/d (so each
# block value is the MEAN site marker over its d^scale sites), and the
# remaining g - m - scale cores are left free and read out per word.
#
# Exact: the partial trace is taken over the diagonal of the full product C.
# Tracing the fine cores of P or the sin/cos operators separately would NOT
# be, since Tr_fine(AB) != Tr_fine(A) Tr_fine(B).
#
# Returns (values, words); values[k] belongs to words[k] = index_to_digits(k, nfree).
# ----------------------------------------------------------
function block_chern_marker(sites, D::MPS, prefix::AbstractVector{<:Integer}, scale::Integer)
    g = length(sites)
    d = dim(first(sites))
    m = length(prefix)
    nfree = g - m - scale

    @assert length(D) == g
    @assert scale >= 0 && nfree >= 1
    @assert all(x -> x in 1:d, prefix)

    D = adapt(Array, D)
    T = eltype(D[1])

    t = ITensor(one(T))
    for n in 1:g
        s = sites[n]
        if n <= m
            v = zeros(T, d)
            v[prefix[n]] = one(T)
            t *= D[n] * ITensor(v, s)
        elseif n > m + nfree
            t *= D[n] * ITensor(fill(T(1 / d), d), s)
        else
            t *= D[n]
        end
    end

    free = sites[m+1:m+nfree]
    words = [index_to_digits(k, nfree; d=d) for k in 1:d^nfree]
    values = [t[(free[i] => w[i] for i in 1:nfree)...] for w in words]

    return values, words
end


# ----------------------------------------------------------
#   Naive IPR (inverse participation ratio)
#
# Per-eigenstate localization marker: sum_r |psi(r)|^4 on a dense amplitude
# vector (e.g. from `mps_dense` or `eigen`). NOT itself topological evidence
# — a trivially localized state looks the same as a protected corner mode —
# but used as a cheap, direct localization diagnostic in the hunt for
# corner/edge states that other markers can then be checked against. See
# CornerStateMarkersV2.tex for the caveat that IPR is not basis-invariant
# within a degenerate eigenspace.
# ----------------------------------------------------------
ipr(amps::AbstractVector) = sum(abs2.(amps) .^ 2)

# -----------------------------------------------------------
# V1's corner-charge marker <r|P|r> (diagonal of P in the position basis),
# as an MPS -- just `mpo_diagonal_mps` under this name for parity with V1's
# density_marker. Convert with `mps_dense` (and take `real.()` of the
# resulting dense vector, not of the MPS itself -- real() doesn't commute
# with the tensor factorization) at the call site if a plain vector is
# needed.
# -----------------------------------------------------------
density_marker_mpo(sites, P::MPO) = mpo_diagonal_mps(sites, P)

function wedge_charge(sites, P::MPO, addr::Vector{Int}; maxdim=10000, cutoff=1e-10)
    Π = corner_prefix_projector_mpo(sites, addr)
    ΠP = apply(Π, P; alg="zipup", maxdim=maxdim, cutoff=cutoff)

    return real(trace_mpo(ΠP))
end


# ----------------------------------------------------------
#   Region Selectors
# ----------------------------------------------------------
function _prefix_region_projector_mpo(sites, prefix::AbstractVector{<:Integer}, region_digit::Integer; T=ComplexF64,)
    L = length(sites)
    m = length(prefix)

    @assert m < L
    @assert region_digit in 1:3
    @assert all(x -> x in 1:3, prefix)

    tensors = Vector{ITensor}(undef, L)

    for n in 1:L
        s  = sites[n]
        sp = prime(s)

        W = ITensor(T, sp, dag(s))

        if n <= m
            # Fix common prefix digit
            a = prefix[n]
            W[sp => a, dag(s) => a] = one(T)

        elseif n == m + 1
            # Select A/B/C
            a = region_digit
            W[sp => a, dag(s) => a] = one(T)

        else
            # Remaining digits are unrestricted
            for a in 1:dim(s)
                W[sp => a, dag(s) => a] = one(T)
            end
        end

        tensors[n] = W
    end

    return MPO(tensors)
end

corner_prefix_projector_mpo(sites, addr::Vector{Int}) =  _prefix_region_projector_mpo(sites, addr[1:end-1], addr[end])

function region_from_pos(x,y; x0,y0)
    (y > y0) && return 1
    (x < x0) && return 2
    return 3
end


# ----------------------------------------------------------
#   Ternary (d=3) gasket: A/B/C are EXACTLY the three child sub-triangles
#
# On the Sierpinski gasket the depth-m prefix triangle has exactly three
# children, and membership is nothing but the first suffix digit:
#
#     digit 1 = top,   digit 3 = left,   digit 2 = right
#
# which is (A, B, C) counterclockwise -- the same orientation the geometric
# thresholding in `prefix_region_projector_mpo` produced, so nu's sign is
# unchanged by using this instead.
#
# This replaces a geometric cut `y > centroid_y + 0.1` on the suffix
# positions. The true child boundary is y = sqrt(3)/4 = 0.433013, but the
# suffix centroid sits at sqrt(3)/6 = 0.288675 (inside the central void),
# so centroid+0.1 = 0.388675 lands 0.0443 BELOW the boundary and steals the
# apex tips of the left and right children into A: exact only for Ls <= 3,
# then 2/81 sites wrong at Ls=4, 10/729 at Ls=6, 98/6561 at Ls=8. The window
# of valid thresholds shrinks like 2^-Ls around sqrt(3)/4, so no fixed
# offset can be correct at every Ls. (The x = 0.5 cut separating B from C
# was exact at every Ls -- only the A/{B,C} cut was wrong.)
#
# Going through digits rather than positions also drops the region MPOs to
# bond dimension 1, removing the dense_to_mpo route below which had to
# materialise a 3^Ls x 3^Ls dense matrix (~28 GB at Ls=10).
# ----------------------------------------------------------
function _child_region_projector_mpo(sites, prefix; T=Float64)
    L = length(sites)
    d = dim(first(sites))
    m = length(prefix)
    Ls = L - m

    @assert d == 3
    @assert Ls >= 1

    digitA, digitB, digitC = 1, 3, 2   # top, left, right -> counterclockwise

    A = _prefix_region_projector_mpo(sites, prefix, digitA; T=T)
    B = _prefix_region_projector_mpo(sites, prefix, digitB; T=T)
    C = _prefix_region_projector_mpo(sites, prefix, digitC; T=T)

    # Suffix-local index sets (1:d^Ls), matching the convention of the
    # geometric branch: index_to_digits is coarse-to-fine, so the first
    # suffix digit is the most significant one and each child is a
    # contiguous block of d^(Ls-1) indices.
    block = d^(Ls - 1)
    child(a) = collect(((a - 1) * block + 1):(a * block))

    Alist, Blist, Clist = child(digitA), child(digitB), child(digitC)

    A_c, B_c, C_c = length(Alist), length(Blist), length(Clist)
    @show A_c, B_c, C_c

    return (A, B, C), (Alist, Blist, Clist)
end


function prefix_region_projector_mpo(sites, prefix; θ0=0.0, cutoff=1e-10, T=Float64)
    L = length(sites)
    d = dim(first(sites))
    m = length(prefix)
    Ls = L - m

    @assert m < L
    @assert all(x -> x in 1:d, prefix)

    # On the ternary gasket the tripartition is exact and combinatorial --
    # see _child_region_projector_mpo. The geometric route below is kept for
    # the d=4 quaternary FILLED flake (HaldaneFlakeChern.jl), where all four
    # sub-triangles are present, there is a genuine bulk, and no three-way
    # digit split exists. NB the `y0 += 0.1` offset below is left as-is for
    # that case but is unexplained there too: for a filled flake the natural
    # tripartition point is the centroid itself.
    d == 3 && return _child_region_projector_mpo(sites, prefix; T=T)

    # ------------------------------------------------------
    # Build the three region masks on the suffix only
    # ------------------------------------------------------

    Ns = d^Ls

    diagA = zeros(T, Ns)
    diagB = zeros(T, Ns)
    diagC = zeros(T, Ns)

    # Center of the local region: the geometric centroid of the suffix's own
    # positions, rather than a hardcoded "digit 4 = center" convention (that
    # only makes sense for the d=4 quaternary corner+center subdivision — it
    # doesn't generalize to e.g. a d=3 ternary/kagome addressing, which has
    # no such center digit at all).
    suffix_pos = [digits_to_pos(index_to_digits(n, Ls; d=d); d=d) for n in 1:Ns]
    x0 = sum(p[1] for p in suffix_pos) / Ns
    y0 = sum(p[2] for p in suffix_pos) / Ns
    y0 += 0.1

    A_c, B_c, C_c = 0,0,0
    Alist, Blist, Clist = [], [], []
    for n in 1:Ns
        x, y = suffix_pos[n]

        region = region_from_pos(x,y; x0, y0)

        if region == 1
            A_c += 1
            diagA[n] = one(T)
            push!(Alist, n)
        
        elseif region == 2
            B_c += 1
            diagB[n] = one(T)
            push!(Blist, n)
        else
            C_c += 1
            diagC[n] = one(T)
            push!(Clist, n)
        end
        
    end

    @show A_c, B_c, C_c
    # ------------------------------------------------------
    # Diagonal region-projector MPOs on the suffix
    #
    # Previously built via MPS(diagX, suffix_sites) -> mps2mpo (an MPS
    # encoding the diagonal values, promoted to a diagonal MPO through
    # Quantics._asdiagonal). That pipeline was confirmed to produce the
    # wrong operator: with a mathematically exact projector P and a
    # hand-verified apply/trace_mpo chain, swapping ONLY these region MPOs
    # for ones built via dense_to_mpo (from the same, independently-
    # validated Alist/Blist/Clist index sets) fixed the real-space Chern
    # marker's result. dense_to_mpo builds the diagonal MPO directly via
    # sequential SVD of the actual dense diagonal matrix, sidestepping
    # whatever convention mismatch mps2mpo/_asdiagonal had.
    # ------------------------------------------------------
    suffix_sites = sites[m+1:end]

    As = dense_to_mpo(Diagonal(diagA), suffix_sites; cutoff=cutoff)
    Bs = dense_to_mpo(Diagonal(diagB), suffix_sites; cutoff=cutoff)
    Cs = dense_to_mpo(Diagonal(diagC), suffix_sites; cutoff=cutoff)

    # ------------------------------------------------------
    # Exact |prefix><prefix| tensors
    # ------------------------------------------------------
    prefix_tensors = Vector{ITensor}(undef, m)

    for n in 1:m
        s  = sites[n]
        sp = prime(s)

        W = ITensor(T, sp, dag(s))

        a = prefix[n]
        W[sp => a, dag(s) => a] = one(T)

        prefix_tensors[n] = W
    end

    # ------------------------------------------------------
    # Attach prefix to each suffix MPO
    # ------------------------------------------------------

    A = MPO(vcat(prefix_tensors, collect(As)))
    B = MPO(vcat(prefix_tensors, collect(Bs)))
    C = MPO(vcat(prefix_tensors, collect(Cs)))

    return (A, B, C), (Alist, Blist, Clist)
end



# ----------------------------------------------------------
#   Real-space Chern marker (Kitaev)
# ----------------------------------------------------------
function real_space_chern_marker(sites, P::MPO, prefix; T=Float64, maxdim=10000, cutoff=1e-10, verbose=false)
    # Real-space projector
    #
    # T is forwarded: it was previously declared but never used, so the region
    # MPOs were always built at prefix_region_projector_mpo's own Float64
    # default. The default here is therefore Float64, not ComplexF64, so that
    # callers which do not pass T get exactly the operators they got before.
    # Forwarding matters once P is not ComplexF64: `apply` promotes, so a
    # Float64 region MPO against a ComplexF32 P would silently pull the whole
    # marker chain back up to ComplexF64.
    MPOs, Lists = prefix_region_projector_mpo(sites, prefix; T=T)
    A, B, C = to_device_like(MPOs[1], P), to_device_like(MPOs[2], P), to_device_like(MPOs[3], P)

    # Π_X P
    AP = apply(A, P; alg="zipup", maxdim=maxdim, cutoff=cutoff)
    BP = apply(B, P; alg="zipup", maxdim=maxdim, cutoff=cutoff)
    CP = apply(C, P; alg="zipup", maxdim=maxdim, cutoff=cutoff)

    # A -> B -> C
    BPCP = apply(BP, CP; alg="zipup", maxdim=maxdim, cutoff=cutoff)
    ABC = apply(AP, BPCP; alg="zipup", maxdim=maxdim, cutoff=cutoff)

    # A -> C -> B
    CPBP = apply(CP, BP; alg="zipup", maxdim=maxdim, cutoff=cutoff)
    ACB = apply(AP, CPBP; alg="zipup", maxdim=maxdim, cutoff=cutoff)

    zABC = trace_mpo(ABC)
    zACB = trace_mpo(ACB)

    if verbose
        println("    marker chain max link dims: P $(maxlinkdim(P))  AP $(maxlinkdim(AP))  BP $(maxlinkdim(BP))  CP $(maxlinkdim(CP))  ",
                "BPCP $(maxlinkdim(BPCP))  ABC $(maxlinkdim(ABC))  CPBP $(maxlinkdim(CPBP))  ACB $(maxlinkdim(ACB))  (maxdim $maxdim)")
        flush(stdout)
    end

    return  (
        nu   = 12π * im * (zABC - zACB),
        ABC  = zABC,
        ACB  = zACB,
        Lists
    )
end
