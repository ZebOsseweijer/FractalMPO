
using ITensors, ITensorMPS, LinearAlgebra
using CUDA


function shift_operator(i, j; d=4, T=Float64)
    A = zeros(T, d, d)
    A[i, j] = 1
    return A
end

function hophamil_mpo(sites, Sfunc; t=1, T=ComplexF64, cutoff=1e-10, Hkwargs...)
    T_mpo      = Sfunc(sites; T=T, Hkwargs...)
    T_dag_mpo = swapprime(dag(T_mpo), 0, 1)
    H_mpo     = T(t) * add(T_mpo, T_dag_mpo; alg="directsum")
    truncate!(H_mpo, cutoff=cutoff)

    return H_mpo
end


# -----------------------------------------------------------------
#   1. Sierpinski gasket lattice MPOs
# -----------------------------------------------------------------
function _sierpinski_gasket_shift_mpo(sites; t_start=1, t_carry=1, T=Float32)
    g = length(sites)
    @assert g >= 1
    d, D = 3, 4
    Id = Matrix{T}(I, d, d)

    # Pair labels (a,b), with a < b.
    pairs = [(1, 2), (1, 3), (2, 3)]

    # Start or continues a bridge:
    # starts:  |a> -> |b>
    # carries: |b> -> |a>
    #
    # t_start/t_carry are a breathing ratio: t_start weights the local,
    # finest-scale triangle edges (the `sum(starts_local)` term at n==g, used
    # only when no bridge has started yet). t_carry weights every
    # longer-range, inter-triangle bridge exactly ONCE — as a single factor
    # applied at the hierarchy level where the bridge begins — regardless of
    # how many finer levels it is then routed through to reach its endpoint;
    # the routing/continuation operator itself (`carries`) carries no extra
    # scalar, so it no longer compounds with bridge length. t_carry=0
    # disconnects the gasket into isolated triangles (every inter-triangle
    # bridge vanishes; only the t_start-weighted local edges survive) — the
    # natural trivial atomic-limit reference Hamiltonian for a real-space
    # corner-charge marker.
    starts_local  = [T(t_start) * shift_operator(b, a; d=d, T=T) for (a, b) in pairs]
    starts_bridge = [T(t_carry) * shift_operator(b, a; d=d, T=T) for (a, b) in pairs]
    carries       = [shift_operator(a, b; d=d, T=T) for (a, b) in pairs]

    links = [Index(D, "Link,l$n") for n in 1:g-1]
    Ws = Vector{ITensor}(undef, g)

    for n in 1:g
        s  = sites[n]
        sP = s'

        if n==1
            r = links[1]
            Warr = zeros(T, D, d, d)
            Warr[1,:,:] .= Id
            Warr[2,:,:] .= starts_bridge[1]
            Warr[3,:,:] .= starts_bridge[2]
            Warr[4,:,:] .= starts_bridge[3]
            Ws[n] = ITensor(Warr, r, sP, s)

        elseif n == g
            l = links[g-1]
            Warr = zeros(T, D, d, d)
            Warr[1,:,:] .= sum(starts_local)
            Warr[2,:,:] .= carries[1]
            Warr[3,:,:] .= carries[2]
            Warr[4,:,:] .= carries[3]
            Ws[n] = ITensor(Warr, l, sP, s)
        else
            l, r = links[n-1], links[n]
            Warr = zeros(T, D, D, d, d)

            # Keep waiting until the hierarchy level at which an edge begins.
            Warr[1,1,:,:] .= Id
            
            # Begin one of the three bridge channels.
            Warr[1,2,:,:] .= starts_bridge[1]
            Warr[1,3,:,:] .= starts_bridge[2]
            Warr[1,4,:,:] .= starts_bridge[3]

            # Once a channel has started, it continues to the right boundary.
            Warr[2,2,:,:] .= carries[1]
            Warr[3,3,:,:] .= carries[2]
            Warr[4,4,:,:] .= carries[3]
            Ws[n] = ITensor(Warr, l, r, sP, s)
        end
    end

    return MPO(Ws)
end

function sierpinski_gasket_mpo(sites, g::Int; t=1, t_start=1, t_carry=1, T=Float32, cutoff=1e-10)
    T_mpo     = _sierpinski_gasket_shift_mpo(sites; t_start=t_start, t_carry=t_carry, T=T)
    T_dag_mpo = swapprime(dag(T_mpo), 0, 1)
    H_mpo     = T(t) * add(T_mpo, T_dag_mpo; alg="directsum")
    truncate!(H_mpo, cutoff=cutoff)

    return H_mpo
end


function _sierpinski_gasket_flux_shift_mpo(sites; phi=pi/6, T=ComplexF64)
    g = length(sites)
    @assert g >= 1
    
    d, D = 3, 4
    Id = Matrix{T}(I, d, d)
    
    # Oriented pairs chosen clockwise around the local triangle.
    pairs = [(1, 2), (2, 3),  (3, 1)]

    # Start or continues a bridge:
    # starts:  |a> -> |b>
    # carries: |b> -> |a>
    starts  = [shift_operator(b, a; d=d, T=T) for (a, b) in pairs]
    carries = [shift_operator(a, b; d=d, T=T) for (a, b) in pairs]
    phases  = T[phi, phi, phi]

    links = [Index(D, "Link,l$n") for n in 1:g-1]
    Ws = Vector{ITensor}(undef, g)

    for n in 1:g
        s  = sites[n]
        sP = s'

        if n==1
            r = links[1]
            Warr = zeros(T, D, d, d)
            Warr[1,:,:] .= Id
            Warr[2,:,:] .= starts[1]
            Warr[3,:,:] .= starts[2]
            Warr[4,:,:] .= starts[3]
            Ws[n] = ITensor(Warr, r, sP, s)
        
        elseif n == g
            l = links[g-1]
            Warr = zeros(T, D, d, d)

            # account for flux:
            # if no hopping happend yet, inside triangle +phi
            Warr[1,:,:] .= (
                    exp(im*phases[1]) * starts[1] +
                    exp(im*phases[2]) * starts[2] +
                    exp(im*phases[3]) * starts[3]
                )   

            # if bridge this is part of hexagon -phi
            Warr[2,:,:] .= exp(-im*phases[1])*carries[1]
            Warr[3,:,:] .= exp(-im*phases[2])*carries[2]
            Warr[4,:,:] .= exp(-im*phases[3])*carries[3]
            Ws[n] = ITensor(Warr, l, sP, s)

        else
            l, r = links[n-1], links[n]
            Warr = zeros(T, D, D, d, d)

            # Keep waiting until the hierarchy level at which an edge begins.
            Warr[1,1,:,:] .= Id
            
            # Begin one of the three bridge channels.
            Warr[1,2,:,:] .= starts[1]
            Warr[1,3,:,:] .= starts[2]
            Warr[1,4,:,:] .= starts[3]
            
            # Once a channel has started, it continues to the right boundary.
            Warr[2,2,:,:] .= carries[1]
            Warr[3,3,:,:] .= carries[2]
            Warr[4,4,:,:] .= carries[3]
            Ws[n] = ITensor(Warr, l, r, sP, s)
        end
    end

    return MPO(Ws)
end

# `cutoff` is forwarded to hophamil_mpo's truncate! and defaults to that
# routine's own 1e-10, so existing callers are unaffected. It is exposed
# because the truncation happens on a directsum whose discarded singular value
# is exactly zero -- lossless at 1e-10, measured at 1e-16 relative for g=4,6,8
# -- and a caller running the rest of its chain tighter than 1e-10 may still
# want to state that explicitly rather than inherit a looser default.
sierpinski_gasket_flux_mpo(sites, phi; t=1, cutoff=1e-10) = hophamil_mpo(sites, _sierpinski_gasket_flux_shift_mpo; t=t, T=ComplexF64, phi=phi, cutoff=cutoff)



# -----------------------------------------------------------------
#   2. Triangle lattice MPOs
# -----------------------------------------------------------------
function _triangle_bridge_data(; base=2, T=Float64)
    @assert base == 2

    d = base^2

    starts = [
        shift_operator(4, 1; d=d, T=T),
        shift_operator(4, 2; d=d, T=T),
        shift_operator(4, 3; d=d, T=T),
    ]

    carries = [
        # Interface between child 1 and child 4:
        # 2 ↔ 3
        shift_operator(3, 2; d=d, T=T) +
        shift_operator(2, 3; d=d, T=T),

        # Interface between child 2 and child 4:
        # 1 ↔ 3
        shift_operator(3, 1; d=d, T=T) +
        shift_operator(1, 3; d=d, T=T),

        # Interface between child 3 and child 4:
        # 1 ↔ 2
        shift_operator(2, 1; d=d, T=T) +
        shift_operator(1, 2; d=d, T=T),
    ]

    return starts, carries
end

function _filled_triangle_shift_mpo(sites; base=2, T=Float64)
    g = length(sites)
    @assert base == 2 "Only pascal mod 2 supported so far"
    @assert g ≥ 1

    d  = base^2
    Id = Matrix{T}(I, d, d)

    # At generation 1, the four cells form the star
    #
    #       1
    #       |
    #   3 --4-- 2
    #
    # in the sense that every outer cell connects to cell 4.
    local_shift =
        shift_operator(4, 1; d=d) +
        shift_operator(4, 2; d=d) +
        shift_operator(4, 3; d=d)

    starts, carries = _triangle_bridge_data(T=T)

    nbridges = length(starts) 

    # Virtual states:
    #
    # 1                 idle
    # 2:(1+nbridges)    active bridge channels
    D = nbridges + 1

    links = [Index(D, "Link,l$n") for n in 1:g-1]
    Ws = Vector{ITensor}(undef, g)

    for n in 1:g
        s  = sites[n]
        sP = s'

        if n==1
            r = links[1]
            Warr = zeros(T, D, d, d)
            # No hopping started yet.
            Warr[1, :,:] .= Id
            for p in 1:nbridges
                Warr[1+p, :,:] .= starts[p]
            end
            Ws[n] = ITensor(Warr, r, sP, s)

        elseif n==g
            l = links[g-1]
            Warr = zeros(T, D, d, d)
            # No hopping started yet.
            Warr[1, :,:] .= local_shift
            for p in 1:nbridges
                Warr[1+p, :,:] .= carries[p]
            end
            Ws[n] = ITensor(Warr, l, sP, s)

        else
            l, r = links[n-1], links[n]
            Warr = zeros(T, D, D, d, d)

            # Keep waiting until the hierarchy level at which an edge begins.
            Warr[1,1,:,:] .= Id
            
            # Begin one of the three bridge channels.
            for p in 1:nbridges
                # Start a bridge at this hierarchical level, 
                # and ontinue toward the matching boundary corner.
                Warr[1,   1+p, :,:] .= starts[p]
                Warr[1+p, 1+p, :,:] .= carries[p]
            end
            Ws[n] = ITensor(Warr, l, r, sP, s)
        end
    end

    return MPO(Ws)
end


function _filled_triangle_directional_shift_mpo(sites, g::Int, direction::Int; base=2, T=Float64)
    @assert base == 2 "Only pascal mod 2 supported so far"
    @assert g > 1
    @assert direction in 1:3

    d  = base^2
    Id = Matrix{T}(I, d, d)

    starts, carries = _triangle_bridge_data(T=T)
    start, carry = starts[direction], carries[direction]
    local_shift = shift_operator(4, direction; d=d)
   
    # Virtual states:
    # 1                 idle
    # 2:(1+nbridges)    Propagating this specific direction
    D = 2

    links = [Index(D, "Link,dir=$(direction),l$n") for n in 1:g-1]
    Ws = Vector{ITensor}(undef, g)

    for n in 1:g
        s  = sites[n]
        sP = s'

        if n==1
            r = links[1]
            Warr = zeros(T, D, d, d)
            Warr[1, :,:] .= Id
            Warr[2, :,:] .= start
            Ws[n] = ITensor(Warr, r, sP, s)

        elseif n==g
            l = links[g-1]
            Warr = zeros(T, D, d, d)
            Warr[1, :,:] .= local_shift
            Warr[2, :,:] .= carry
            Ws[n] = ITensor(Warr, l, sP, s)

        else
            l, r = links[n-1], links[n]
            Warr = zeros(T, D, D, d, d)

            # Keep waiting until the hierarchy level at which an edge begins.
            Warr[1,1, :,:] .= Id
            
            # Start a bridge at this hierarchical level, 
            # and ontinue toward the matching boundary corner.
            Warr[1,2, :,:] .= start
            Warr[2,2, :,:] .= carry
            
            Ws[n] = ITensor(Warr, l, r, sP, s)
        end
    end

    return MPO(Ws)
end

function _triangle_directional_shifts(sites, g; T=ComplexF64)
    return ntuple(μ -> _filled_triangle_directional_shift_mpo(sites, g, μ, T=T,), 3)
end

function triangle_honeycomb_mpo(sites, g::Int; t=-1, T=Float64)
    T_mpo     = _filled_triangle_shift_mpo(sites; T=T)
    T_dag_mpo = swapprime(dag(T_mpo), 0, 1)
    H_mpo     = T(t) * add(T_mpo, T_dag_mpo; alg="directsum")

    return H_mpo
end

function sier_potential_mpo(sites; base=2, T=Float64, scale=0)
    g = length(sites)
    @assert base == 2 "Only Pascal mod 2 supported so far"
    d = base^2
    D = 6

    # Physical dimension matrices
    P1 = zeros(T, d, d)
    P2 = zeros(T, d, d)
    P3 = zeros(T, d, d)
    P4 = zeros(T, d, d)
    P1[1, 1] = one(T)
    P2[2, 2] = one(T)
    P3[3, 3] = one(T)
    P4[4, 4] = one(T)

    Z  = zeros(T, d, d)
    Id  = Matrix{T}(I, d, d)

    Ws = Vector{ITensor}(undef, g)

    if g == 1
        # It is impossible to contain at least two 4s.
        W = zeros(T, 1, 1, d, d)
        Ws[1] = W
        return MPO(Ws)
    end

    links = [Index(D, "Link,l$n") for n in 1:g-1]
    
    # First tensor
    s  = sites[1]
    sP = s'
    r  = links[1]
    Warr = zeros(T, D, d, d)
    
    # No hopping started yet.
    Warr[1, :,:] .= Id - P4
    Warr[2, :,:] .= P4
    Ws[1] = ITensor(Warr, r, sP, s)

    for n in 2:g-scale
        (n==g) && break

        s  = sites[n]
        sP = s'
        
        l, r = links[n-1], links[n]
        Warr = zeros(T, D, D, d, d)

        # No 4 yet
        Warr[1,1,:,:] .= Id - P4
        Warr[1,2,:,:] .= P4
        
        # First 4 has been encountered.
        Warr[2,3,:,:] .= P1
        Warr[2,4,:,:] .= P2
        Warr[2,5,:,:] .= P3
        Warr[2,6,:,:] .= P4

        # beatiful boundary
        Warr[3,3,:,:] .= P1  
        Warr[4,4,:,:] .= P2 
        Warr[5,5,:,:] .= P3

        # uggh you ruined the boundary
        Warr[3,6,:,:] .= Id - P1
        Warr[4,6,:,:] .= Id - P2
        Warr[5,6,:,:] .= Id - P3

        Warr[6,6,:,:] .= Id

        Ws[n] = ITensor(Warr, l, r, sP, s)
    end
    for n in (g - scale + 1):(g - 1)
        s = sites[n]
        sP = s'
        l, r = links[n-1], links[n]
        Warr = zeros(T, D, D, d, d)
            
        Warr[1,1,:,:] .= Id
        Warr[2,2,:,:] .= Id

        Warr[3,3,:,:] .= P1
        Warr[4,4,:,:] .= P2
        Warr[5,5,:,:] .= P3

        Warr[3,6,:,:] .= Id-P1
        Warr[4,6,:,:] .= Id-P2
        Warr[5,6,:,:] .= Id-P3

        Warr[6,6,:,:] .= Id

        Ws[n] = ITensor(Warr, l, r, sP, s)
    end

    s  = sites[g]
    sP = s'
    l = links[g-1]
    Wlast = zeros(T, D, d, d)

    if scale == 0
        # The final digit is still part of the connectivity test.

        # State 1: no 4 has appeared, so reject.
        Wlast[1,:,:] .= Z

        # State 2: a second 4 enters the interior.
        Wlast[2,:,:] .= P4

        # Boundary paths are accepted only if the final digit
        # leaves the corresponding boundary.
        Wlast[3,:,:] .= Id - P1
        Wlast[4,:,:] .= Id - P2
        Wlast[5,:,:] .= Id - P3

        # Already in the accepted interior.
        Wlast[6,:,:] .= Id
    else
        Wlast[3,:,:] .= Id-P1
        Wlast[4,:,:] .= Id-P2
        Wlast[5,:,:] .= Id-P3
        Wlast[6,:,:] .= Id
    end

    Ws[g] = ITensor(Wlast, l, sP, s)
    
    return MPO(Ws)
end

function H_sier_pot_mpo(sites, g; t=-1, l1=1, l2=0, base=2, T=Float64, cutoff=1e-10, scale=0)
    _T_mpo = _filled_triangle_shift_mpo(sites; T=T)
    H_mpo = triangle_honeycomb_mpo(sites, g; t=t, T=T)
    _V_mpo = sier_potential_mpo(sites; base=base, T=T, scale=scale)

    _MT = product(_V_mpo, _T_mpo)
    _TM = product(_T_mpo, _V_mpo)
    _MTM = -1*product(_V_mpo, _TM)

    _T2   = add(add(_MT, _TM, alg="directsum"), _MTM, alg="directsum")
    T_mpo = T(l1*t) * add(_T2, swapprime(dag(_T2), 0, 1))
    V_mpo = T(l2) * _V_mpo 

    H = add(add(H_mpo, T_mpo; alg="directsum"), V_mpo; alg="directsum")
    truncate!(H, cutoff=cutoff)

    return H
end

function _haldane_hop_base4_mpo(sites; t2=1, phi=pi/2, T=ComplexF64, cutoff=1e-12)
    g = length(sites)
    @assert g > 1

    CT = T <: Complex ? T : Complex{T}

    S1, S2, S3 = _triangle_directional_shifts(
        sites,
        g;
        T=CT,
    )

    Sd1, Sd2, Sd3 = mpo_dag.((S1, S2, S3))

    phase_plus  = CT(t2) * exp(CT(im * phi))
    phase_minus = conj(phase_plus)

    # ============================================================
    # Existing local NNN paths: forward followed by reverse,
    # or reverse followed by forward.
    # ============================================================

    mixed_terms = MPO[
        # Sublattice A
        phase_plus  * product(S1, Sd2),
        phase_minus * product(S2, Sd1),

        phase_plus  * product(S2, Sd3),
        phase_minus * product(S3, Sd2),

        phase_plus  * product(S3, Sd1),
        phase_minus * product(S1, Sd3),

        # Sublattice B
        phase_plus * product(Sd1, S2),
        phase_minus  * product(Sd2, S1),

        phase_plus * product(Sd2, S3),
        phase_minus  * product(Sd3, S2),

        phase_plus * product(Sd3, S1),
        phase_minus  * product(Sd1, S3),
    ]

    # ============================================================
    # Missing paths crossing recursive/base-4 boundaries.
    #
    # Cyclic:
    #     1 → 2, 2 → 3, 3 → 1
    #
    # Anticyclic:
    #     2 → 1, 3 → 2, 1 → 3
    # ============================================================

    forward_boundary = MPO[
        # Cyclic
        phase_plus * product(S1, S2),
        phase_plus * product(S2, S3),
        phase_plus * product(S3, S1),

        # Anticyclic
        phase_minus * product(S2, S1),
        phase_minus * product(S3, S2),
        phase_minus * product(S1, S3),
    ]

    # Generate the reverse hoppings by Hermitian conjugation.
    #
    # For example:
    # dag(product(S3, S1)) = product(Sd1, Sd3),
    #
    # exactly matching the reverse connections in your output.
    reverse_boundary = mpo_dag.(forward_boundary)

    terms = MPO[
        mixed_terms...,
        forward_boundary...,
        reverse_boundary...,
    ]

    H_nnn = add_mpos(terms)
    truncate!(H_nnn; cutoff=cutoff)

    return H_nnn
end


function _semenoff_mass_base4_mpo(sites; mass=1, T=Float64)
    d = 4
    g = length(sites)

    # A local digit 1,2,3 contributes +1.
    # A local digit 4 contributes -1.
    # Their product over all tensor cores is (-1)^N₄.
    Zsub = Matrix{T}(I, d, d)
    Zsub[4, 4] = -one(T)

    if g == 1
        s = sites[1]
        return MPO([
            ITensor(mass * Zsub, s', s)
        ])
    end

    links = [Index(1, "Link,Semenoff,l$n") for n in 1:g-1]
    Ws    = Vector{ITensor}(undef, g)

    # Put the global scalar on one tensor only.
    for n in 1:g
        if n == 1
            s = sites[1]
            r = links[1]

            W = zeros(T, 1, d, d)
            W[1, :, :] .= mass .* Zsub

            Ws[1] = ITensor(W, r, s', s)

        elseif n==g
            s = sites[g]
            l = links[g-1]

            W = zeros(T, 1, d, d)
            W[1, :, :] .= Zsub

            Ws[g] = ITensor(W, l, s', s)

        else
            s = sites[n]
            l = links[n-1]
            r = links[n]

            W = zeros(T, 1, 1, d, d)
            W[1, 1, :, :] .= Zsub

            Ws[n] = ITensor(W, l, r, s', s)
        end
    end
    return MPO(Ws)
end

function H_haldane_base4_mpo(sites; mass=1, t=-1, t2=-0.3, phi=pi/2, T=ComplexF64, cutoff=1e-10)
    NNhop  = triangle_honeycomb_mpo(sites, length(sites); t=t, T=T) 
    NNNhop = _haldane_hop_base4_mpo(sites; t2=t2, phi=phi, T=T)
    pot    = _semenoff_mass_base4_mpo(sites; mass=mass, T=T)

    H = add_mpos([NNhop, NNNhop, pot])
    truncate!(H, cutoff=cutoff)
    return H
end

function H_fractal_haldane_mpo(sites; mass=1, t=-1, l1=1, l2=0, scale=0,
                                t2=-0.3, phi=pi/2, 
                                T=ComplexF64, cutoff=1e-10)

    params = (
        mass   = mass,
        t      = t,
        l1     = l1,
        l2     = l2,
        t2     = t2,
        phi    = phi,
        T      = T,
        cutoff = cutoff,
        scale  = scale,
        L      = length(sites),
        d      = dim(first(sites)),
    )

    NNhop  = H_sier_pot_mpo(sites, length(sites); t=t, l1=l1, l2=l2, T=T, cutoff=cutoff, scale=scale)
    NNNhop = _haldane_hop_base4_mpo(sites; t2=t2, phi=phi, T=T)
    pot    = _semenoff_mass_base4_mpo(sites; mass=mass, T=T)

    H = add_mpos([NNhop, NNNhop, pot])
    truncate!(H, cutoff=cutoff)
    return H, params
end

function H_fractal_haldane_2_mpo(sites; mass=1, t=-1, l1=1, l2=0, scale=0,
                                t2=-0.3, phi=pi/2, 
                                T=ComplexF64, cutoff=1e-10)

    params = (
        mass   = mass,
        t      = t,
        l1     = l1,
        l2     = l2,
        t2     = t2,
        phi    = phi,
        T      = T,
        cutoff = cutoff,
        scale  = scale,
        L      = length(sites),
        d      = dim(first(sites)),
    )

    _NNNhop = _haldane_hop_base4_mpo(sites; t2=t2, phi=phi, T=T)
    _V_mpo = sier_potential_mpo(sites; T=T, scale=scale)
    _MT  = product(_V_mpo, _NNNhop)
    _TM  = product(_NNNhop, _V_mpo)
    _MTM = -1*product(_V_mpo, _TM)

    _NNNhop_2 = T(l1*t2) * add(add(_MT, _TM, alg="directsum"), _MTM, alg="directsum")
    _NNNhop_1 = _haldane_hop_base4_mpo(sites; t2=t2, phi=phi, T=T)
    
    NNNhop   = add(_NNNhop_2, _NNNhop_1)
    NNhop    = H_sier_pot_mpo(sites, length(sites); t=t, l1=l1, l2=l2, T=T, cutoff=cutoff, scale=scale)
    pot      = _semenoff_mass_base4_mpo(sites; mass=mass, T=T)
    
    H = add_mpos([NNhop, NNNhop, pot])

    truncate!(H, cutoff=cutoff)
    return H, params
end