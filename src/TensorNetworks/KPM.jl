using TimerOutputs, ProgressMeter
using ITensors, ITensorMPS, LinearAlgebra, CUDA
using JLD2
using Random, Statistics
using Adapt


# --------------------------------------------
#  Helper definitions
# --------------------------------------------
function jackson_kernel(Nmom; T=Float32)
    N = Nmom
    g = zeros(T, N)

    for n in 0:N-1
        g[n+1] =
            ((N + 1 - n) * cos(pi*n/(N + 1)) +
             sin(pi*n/(N + 1)) * cot(pi/(N + 1))) / (N + 1)
    end

    return g
end

"""
    jackson_window_weight(Nmom, x0, w)

Weight of the Jackson-kernel KPM delta δ_N(x; x0) = [g_0 + 2 Σ g_n T_n(x0) T_n(x)] / (π√(1−x²))
(the kernel of reconstruct_ldos / reconstruct_dos) inside [x0 − w/2, x0 + w/2], x in rescaled units.
Closed form: with x = cos θ, dx/(π√(1−x²)) = dθ/π and T_n = cos nθ.
"""
function jackson_window_weight(Nmom::Integer, x0::Real, w::Real)
    gJ = jackson_kernel(Nmom; T=Float64)
    θa = acos(clamp(x0 - w / 2, -1, 1))     # θa > θb
    θb = acos(clamp(x0 + w / 2, -1, 1))
    θ0 = acos(x0)
    s = gJ[1] * (θa - θb)
    for n in 1:Nmom-1
        s += 2 * gJ[n+1] * cos(n * θ0) * (sin(n * θa) - sin(n * θb)) / n
    end
    return s / π
end

"""
    kpm_nmom_for_width(E0, W; scale, center, frac=0.65)

Smallest Nmom for which the Jackson KPM peak at E0 holds at least `frac` of its weight in
[E0 − W/2, E0 + W/2]. Returns `(Nmom, weight, Nmom_gauss)`; `Nmom_gauss` is the Gaussian estimate
σ_E ≈ π scale √(1−x0²) / Nmom (Weiße et al., RMP 78, 275, Eq. 72) used as a starting point.
"""
function kpm_nmom_for_width(E0, W; scale, center, frac=0.65, Nmax=10^6)
    x0, w = (E0 - center) / scale, W / scale
    abs(x0) < 1 || error("E0 = $E0 outside the KPM interval")
    # z with Gaussian mass frac in [-z, z], by bisection on a midpoint-rule integral
    gmass(z) = (h = z / 1000; 2h * sum(exp(-((k - 0.5) * h)^2 / 2) for k in 1:1000) / sqrt(2π))
    lo, hi = 0.0, 10.0
    for _ in 1:60
        mid = (lo + hi) / 2
        gmass(mid) < frac ? (lo = mid) : (hi = mid)
    end
    Ngauss = ceil(Int, π * sqrt(1 - x0^2) * hi / (w / 2))

    # bracket, then bisect; the weight is checked monotone at the answer
    weight(N) = jackson_window_weight(N, x0, w)
    Nlo, Nhi = 2, max(Ngauss, 4)
    while weight(Nhi) < frac
        Nlo, Nhi = Nhi, 2Nhi
        Nhi > Nmax && error("W = $W needs more than Nmax = $Nmax moments")
    end
    while Nhi - Nlo > 1
        Nm = (Nlo + Nhi) ÷ 2
        weight(Nm) >= frac ? (Nhi = Nm) : (Nlo = Nm)
    end
    weight(Nhi - 1) < frac || @warn "window weight not monotone in Nmom near $Nhi"
    return Nhi, weight(Nhi), Ngauss
end

function load_Tn(n, Tn_dir; device=:cpu)
    @assert device in (:gpu, :cpu)
    filename = joinpath(
        Tn_dir,
        "T_$(lpad(n, 5, '0')).jld2",
    )

    isfile(filename) || error("Missing Chebyshev MPO file:\n$filename")

    data = JLD2.load(filename)
    Tn = data["Tn"]
    if device == :gpu
        Tn = adapt(CuArray, Tn)
    end
    return Tn
end

# ----------------------------------------------------------------
#   Post process of KPM
# ----------------------------------------------------------------
function moments_to_dense(sites, μ_mps; T=Float32)
    Nmom = length(μ_mps)

    first_moment = mps_dense(sites, μ_mps[1])
    N = length(first_moment)

    μ = zeros(T, N, Nmom)
    μ[:, 1] .= real.(first_moment)

    for n in 2:Nmom
        μ[:, n] .= real.(mps_dense(sites, μ_mps[n]))
    end

    return μ
end

# ----- DOS -----
function dos_from_kpm_mpos(Tns::AbstractVector{<:MPO}, energies::AbstractVector, scale::Real, center::Real; T::Type=Float64)
    Nmom = length(Tns)
    μ = zeros(T, Nmom)

    for n in eachindex(Tns)
        μ[n] = T(real(trace_mpo(Tns[n])))
    end

    dos = reconstruct_dos(μ, energies, scale, center; T=T,)

    return dos, μ
end

# ----- LDOS -----
function ldos_kpm_tn(sites, H_mpo; Nmom=200, nE=1000, Emin=:none, Emax=:none, xmax=100000, cutoff=1e-10, T=Float64, trunc1=true, trunc2=true, alg="naive")
    # resolved here rather than left to KPM_tn: the energy grid below needs numbers
    ((Emin == :none) || (Emax == :none)) && ((Emin, Emax) = _estimate_spectral_bounds(sites, H_mpo))
    μ_mps, a, b, bond_dims = KPM_tn(sites, H_mpo; Emin=Emin, Emax=Emax, Nmom=Nmom, xmax=xmax, cutoff=cutoff, T=T,
                                            trunc1=trunc1, trunc2=trunc2, alg=alg)

                                
    energies = range(T(Emin), T(Emax), length=nE)
    μ_dense = moments_to_dense(sites, μ_mps; T=T)
    ρ = reconstruct_ldos(μ_dense, energies, a, b)

    return energies, ρ, μ_dense, bond_dims
end


# ----- N -----
function reconstruct_nocc(μ, energies, scale, center, N; T=Float64)
    Nmom = length(μ)
    g = jackson_kernel(Nmom; T=T)

    ν = zeros(T, length(energies))
    Nocc = zeros(Int, length(energies))

    for (j, E) in enumerate(energies)
        x = T((E - center) / scale)

        if x <= -1
            ν[j] = zero(T)
        elseif x >= 1
            ν[j] = one(T)
        else
            θ = acos(x)

            val = g[1] * μ[1] * (T(pi) - θ) / T(pi)

            for m in 1:Nmom-1
                val -= T(2/pi) *
                       g[m+1] * μ[m+1] *
                       sin(T(m) * θ) / T(m)
            end

            ν[j] = real(val)
        end

        Nocc[j] = round(Int, ν[j] * N)
    end

    return ν, Nocc
end


# -----------------------------------------------------------------
#   MPO KPM calculation
# -----------------------------------------------------------------
function KPM_save_Tn(sites, H_mpo, Tn_dir; Emin=:none, Emax=:none, Nmom=200, 
                xmax=1000, cutoff=1e-10, T=Float64,
                trunc1=true, trunc2=true, alg="naive", alg2="directsum", 
                save_on_cpu=true, overwrite=true)
    @assert Nmom ≥ 1
    @assert length(sites) == length(H_mpo)
    
    function save_chebyshev_mpo(Tn::MPO, n::Integer, directory::AbstractString; save_on_cpu::Bool = true, overwrite::Bool = false)
        mkpath(directory)

        filename = joinpath(directory, "T_$(lpad(n, 5, '0')).jld2")

        if isfile(filename) && !overwrite
            error(
                "Chebyshev MPO file already exists:\n$filename\n" *
                "Set overwrite_Tn=true to replace it."
            )
        end

        # Avoid storing CUDA-backed tensors unless explicitly requested.
        Tn_save = save_on_cpu ? adapt(Array, Tn) : Tn

        JLD2.jldsave(
            filename;
            Tn = Tn_save,
            order = Int(n),
        )

        return filename
    end
    
    CUDA.functional() || error("CUDA is not functional")
    CUDA.allowscalar(false)

    H_mpo = adapt(CuArray, H_mpo)

    ((Emin == :none) || (Emax == :none)) && ((Emin, Emax) = _estimate_spectral_bounds(sites, H_mpo))
    Htilde, scale, center = rescale_mpo(sites, H_mpo; Emin=Emin, Emax=Emax, T=T)

    mkpath(Tn_dir)
    metadata_file = joinpath(Tn_dir, "001_KPM_metadata.jld2")

    if isfile(metadata_file) && !overwrite
        error(
            "KPM metadata already exists:\n$metadata_file\n" *
            "Set overwrite_Tn=true to replace it."
        )
    end

    JLD2.jldsave(metadata_file;
                scale = scale,
                center = center,
                Emin = Emin,
                Emax = Emax,
                Nmom = Int(Nmom),
                scalar_type = string(T))


    T0 = identity_mpo_like(sites, H_mpo; T=T)
    T1 = Htilde
    save_chebyshev_mpo(T0, 0, Tn_dir; save_on_cpu=save_on_cpu, overwrite=overwrite)
    save_chebyshev_mpo(T1, 1, Tn_dir; save_on_cpu=save_on_cpu, overwrite=overwrite)

    @showprogress for n in 3:Nmom
        HT = apply(Htilde, T1; alg=alg, cutoff=cutoff, maxdim=xmax)
        T2 = add(2*HT, -1*T0; alg=alg2, cutoff=cutoff, maxdim=xmax)
        HT, T0 = nothing, nothing
        
        save_chebyshev_mpo(T2, n-1, Tn_dir; save_on_cpu=save_on_cpu, overwrite=overwrite)
        
        T0, T1 = T1, T2
        T2 = nothing
    end
end

function KPM_tn(sites, H_mpo; Emin=:none, Emax=:none, Nmom=200, xmax=100000, 
                cutoff=1e-10, verbose=false, dims_mode=:max, T=Float64,
                trunc1=true, trunc2=true, alg="naive", alg2="directsum",
                log_every=20, gc_every=log_every)
    @assert Nmom ≥ 1
    @assert dims_mode in (:max, :all)
    @assert length(sites) == length(H_mpo)

    ((Emin == :none) || (Emax == :none)) && ((Emin, Emax) = _estimate_spectral_bounds(sites, H_mpo))
    Htilde, scale, center = rescale_mpo(sites, H_mpo; Emin=Emin, Emax=Emax, T=T)

    μ = Vector{MPS}(undef, Nmom)

    if dims_mode==:max  
        dims = zeros(Int, Nmom)
    else
        dims = Vector{Vector{Int}}(undef, Nmom)
    end
    # start with full identity matrix:
    # column i is basis state |i>
    T0 = identity_mpo_like(sites, H_mpo; T=T)
    
    μ[1] = adapt(Array, mpo_diagonal_mps(sites, T0))
    
    a0 = bonddims(T0)
    dims[1] = dims_mode == :max ? maximum(a0) : a0

    if Nmom == 1
        return μ, scale, center, dims
    end

    # T1[:, i] = H̃ |i>
    T1 = Htilde
    μ[2] = adapt(Array, mpo_diagonal_mps(sites, T1))

    a1 = bonddims(T1)
    dims[2] = dims_mode == :max ? maximum(a1) : a1

    Htilde2 = T(2) * Htilde
    t_start = time()

    for n in 3:Nmom
        HT = apply(Htilde2, T1; alg=alg, cutoff=cutoff/10, maxdim=xmax*2)
        (trunc1) && truncate!(HT; cutoff=cutoff, maxdim=xmax*2, )

        T2 = mpo_add(HT, -1*T0; alg=alg2, cutoff=cutoff/10, maxdim=xmax*2)
        HT, T0 = nothing, nothing
        
        (trunc2) && truncate!(T2; cutoff=cutoff, maxdim=xmax*2)

        current_dims = bonddims(T2)
        x            = maximum(current_dims)
        if dims_mode == :max
            dims[n] = isempty(current_dims) ? 1 : x
        else
            dims[n] = current_dims
        end

        (verbose)   && println("Bond dimension T_$n : max: $(maximum(current_dims)), sum: $(sum(current_dims)), all: $current_dims")

        if log_every > 0 && (n % log_every == 0 || n == Nmom)
            elapsed = time() - t_start
            println("KPM n=$n/$Nmom : bond dim max: $x, sum: $(sum(current_dims)), " *
                    "elapsed: $(round(elapsed; digits=1)) s, " *
                    "per step: $(round(elapsed/(n-2); digits=2)) s")
            flush(stdout)
        end

        m_gpu = mpo_diagonal_mps(sites, T2)
        μ[n] = adapt(Array, m_gpu)
        m_gpu=nothing

        T0 = T1
        T1 = T2
        T2 = nothing

        # Dropping the references above does not return device memory to the
        # pool; without this the loop grows until it OOMs or thrashes.
        if gc_every > 0 && n % gc_every == 0
            GC.gc(false)
            CUDA.functional() && CUDA.reclaim()
        end
    end

    return μ, scale, center, dims
end


function dos_kpm_tn(sites, H_mpo; Emin=:none, Emax=:none, Nmom=200, xmax=100000, zip_maxdim=2xmax,
                    cutoff=1e-10, verbose=false, dims_mode=:max, T=Float64,
                    trunc1=true, trunc2=true, alg="naive", alg2="directsum",
                    log_every=20, gc_every=log_every, check=true, PHS=false)
    @assert Nmom ≥ 1
    @assert dims_mode in (:max, :all)
    @assert length(sites) == length(H_mpo)

    ((Emin == :none) || (Emax == :none)) && ((Emin, Emax) = _estimate_spectral_bounds(sites, H_mpo))
    Htilde, scale, center = rescale_mpo(sites, H_mpo; Emin=Emin, Emax=Emax, T=T)

    if PHS && abs(center) > 1e-8 * max(one(scale), abs(scale))
        @warn "dos_kpm_tn: PHS=true but the rescaled Hamiltonian is not centred " *
              "(center = $center); the odd moments need not vanish."
    end

    N = prod(dim(s) for s in sites)

    μ = zeros(T, Nmom)

    if dims_mode==:max
        dims = zeros(Int, Nmom)
    else
        dims = Vector{Vector{Int}}(undef, Nmom)
    end

    T0 = identity_mpo_like(sites, H_mpo; T=T)
    μ[1] = _to_scalar(T, trace_mpo(T0)) / N

    a0 = bonddims(T0)
    dims[1] = dims_mode == :max ? maximum(a0) : a0

    if check
        # Tr[T0]/N = 1 exactly; a deviation means the identity MPO or the
        # trace contraction is wrong, not that the KPM is inaccurate.
        abs(μ[1] - 1) > 1e-10 && @warn "dos_kpm_tn: mu_0 = $(μ[1]), expected 1"
    end

    if Nmom == 1
        return μ, scale, center, dims
    end

    T1 = Htilde
    μ[2] = PHS ? zero(T) : _to_scalar(T, trace_mpo(T1)) / N

    a1 = bonddims(T1)
    dims[2] = dims_mode == :max ? maximum(a1) : a1

    if check
        expected = (_to_scalar(T, trace_mpo(H_mpo)) / N - center) / scale
        if PHS
            # mu_1 = Tr[H~]/N must vanish for a particle-hole symmetric
            # spectrum; a nonzero value means the symmetry (or the centring)
            # does not hold and the zeroed moments are wrong.
            abs(expected) > 1e-8 &&
                @warn "dos_kpm_tn: PHS=true but Tr[H~]/N = $expected, expected 0"
        else
            abs(μ[2] - expected) > 1e-8 * max(1, abs(expected)) &&
                @warn "dos_kpm_tn: mu_1 = $(μ[2]), expected $expected from Tr[H]"
        end
    end

    on_gpu = NDTensors.data(storage(Htilde[1])) isa CuArray
    if on_gpu && Nmom ≥ 3
        _check_cusolver_limits(sites, Htilde, T; xmax=xmax, zip_maxdim=zip_maxdim,
                               trunc1=trunc1, trunc2=trunc2, alg=alg, alg2=alg2)
    end

    Htilde2 = T(2) * Htilde
    t_start = time()

    apply_kwargs = alg == "zipup" ? (; which_decomp="svd") : (;)
    for n in 3:Nmom
        HT = apply(Htilde2, T1; alg=alg, cutoff=cutoff/10, maxdim=zip_maxdim, apply_kwargs...)
        (trunc1) && truncate!(HT; cutoff=cutoff, maxdim=xmax)

        T2 = mpo_add(HT, -1*T0; alg=alg2, cutoff=cutoff/10, maxdim=xmax)
        HT, T0 = nothing, nothing

        (trunc2) && truncate!(T2; cutoff=cutoff, maxdim=xmax)

        current_dims = bonddims(T2)
        x            = maximum(current_dims)
        if dims_mode == :max
            dims[n] = isempty(current_dims) ? 1 : x
        else
            dims[n] = current_dims
        end

        if PHS && iseven(n)
            # n even <-> odd Chebyshev order, whose trace vanishes by PHS.
            μ[n] = zero(T)
            if check
                dropped = _to_scalar(T, trace_mpo(T2)) / N
                abs(dropped) > 1e-6 &&
                    @warn "dos_kpm_tn: PHS=true but mu_$(n-1) = $dropped, expected 0" maxlog=5
            end
        else
            μ[n] = _to_scalar(T, trace_mpo(T2)) / N
        end

        (verbose) && println("Bond dimension T_$n : max: $x, sum: $(sum(current_dims)), all: $current_dims")

        if log_every > 0 && (n % log_every == 0 || n == Nmom)
            elapsed = time() - t_start
            ws = on_gpu ? ", cuSOLVER workspace: $(round(length(CUDA.CUSOLVER.dense_handle().workspace_gpu) / 2^30; digits=2)) GiB" : ""
            println("KPM n=$n/$Nmom : bond dim max: $x, sum: $(sum(current_dims))$ws, " *
                    "mu: $(μ[n]), " *
                    "elapsed: $(round(elapsed; digits=1)) s, " *
                    "per step: $(round(elapsed/(n-2); digits=2)) s")
            flush(stdout)
        end

        T0 = T1
        T1 = T2
        T2 = nothing

        # Dropping the references above does not return device memory to the
        # pool; without this the loop grows until it OOMs or thrashes.
        if gc_every > 0 && n % gc_every == 0
            GC.gc(false)
            CUDA.functional() && CUDA.reclaim()
        end
    end

    return μ, scale, center, dims
end


"""
    symmetrize_phs_moments(μ; check=true, tol=1e-2)

Given a vector of Chebyshev moments `μ` (1-based index `n` <-> Chebyshev
order `n-1`), zero every even-index entry (odd order), which must vanish
exactly for a particle-hole symmetric spectrum -- the same convention
`dos_kpm_tn`'s `PHS=true` uses on the deterministic full-trace path.

Unlike that path (which can check a zeroed value against the exact
`Tr[H]/N`), typicality moments have no such analytic reference, so `check`
only compares each dropped value's magnitude against its even-order
neighbours (a heuristic, not a proof PHS holds) and `@warn`s if it isn't
small by comparison. Returns a new vector; `μ` is not mutated.
"""
function symmetrize_phs_moments(μ::AbstractVector; check::Bool=true, tol::Real=1e-2)
    Nmom = length(μ)
    μ_sym = copy(μ)

    for n in 2:2:Nmom
        dropped = μ[n]
        μ_sym[n] = zero(eltype(μ))

        if check
            neighbours = filter(!isnothing, (n > 1 ? μ[n-1] : nothing, n < Nmom ? μ[n+1] : nothing))
            ref = isempty(neighbours) ? one(real(eltype(μ))) : maximum(abs, neighbours)
            abs(dropped) > tol * max(ref, eps(real(eltype(μ)))) &&
                @warn "symmetrize_phs_moments: |mu[$n]| = $(abs(dropped)) not small vs neighbouring even-order moments (ref=$ref) -- PHS assumption may not hold" maxlog=10
        end
    end

    return μ_sym
end


function KPM_tn_timed(sites, H_mpo, Emin, Emax; Nmom=200, xmax=100,
                        cutoff=1e-10, dims_mode=:max, verbose=false, T=Float64,
                        trunc1=true, trunc2=true, alg="naive")
    to = TimerOutput()
    @assert Nmom ≥ 1
    @assert dims_mode in (:max, :all)
    @assert length(sites) == length(H_mpo)
    

    local Htilde, scale, center
    @timeit to "rescale MPO" begin
        Htilde, scale, center = rescale_mpo(sites, H_mpo; Emin=Emin, Emax=Emax, T=T)
    end
    
    @timeit to "MPO compression" begin
        truncate!(
            Htilde;
            maxdim=xmax,
            cutoff=cutoff,
        )
    end

    μ = Vector{MPS}(undef, Nmom)
    if dims_mode==:max  
        dims = zeros(Int16, Nmom)
    else
        dims = Vector{Vector{Int}}(undef, Nmom)
    end

    local T0
    @timeit to "initialize identity" begin
        T0 = identity_mpo_like(sites, H_mpo; T=T)
    end

    @timeit to "diagonal moments" begin
        μ[1] = mpo_diagonal_mps(sites, T0)
    end

    a0 = bonddims(T0)
    dims[1] = dims_mode == :max ? maximum(a0) : a0

    if Nmom == 1
        show(to)
        return μ, scale, center, dims
    end

    T1 = Htilde

    @timeit to "diagonal moments" begin
        μ[2] = mpo_diagonal_mps(sites, T1)
    end

    a1 = bonddims(T1)
    dims[2] = dims_mode == :max ? maximum(a1) : a1

    @showprogress for n in 3:Nmom
        local HT, T2

        @timeit to "MPO multiply" begin
            if alg=="naive"
                HT = apply(Htilde, T1; alg="naive", cutoff=cutoff, truncate=trunc1)
            elseif (!trunc1)
                HT = apply(Htilde, T1; alg="zipup", cutoff=1e-21)
            else
                HT = apply(Htilde, T1; alg="zipup", cutoff=cutoff)
            end
        end

        @timeit to "MPO scaling" begin
            HT *= 2
        end
        
        if trunc1
            @timeit to "MPO compression" begin
                truncate!(HT, cutoff=cutoff, maxdim=xmax)
            end
        end
        
        @timeit to "MPO addition" begin
            T2 = add(HT, -1*T0; alg="directsum")
        end

        if trunc2
            @timeit to "MPO compression" begin
                truncate!(T2, cutoff=cutoff, maxdim=xmax)
            end
        end
        
        @timeit to "diagonal moments" begin
            μ[n] = mpo_diagonal_mps(sites, T2)
        end

        @timeit to "bookkeeping" begin
            current_dims = bonddims(T2)
            x            = maximum(current_dims)
            if dims_mode == :max
                dims[n] = isempty(current_dims) ? 1 : x
            else
                dims[n] = current_dims
            end

            (x == xmax) && println("T_$n reached xmax=$xmax: truncated by maxdim, moments are approximate")
            (verbose)   && println("Bond dimension T_$n : max: $(maximum(current_dims)), sum: $(sum(current_dims)), all: $current_dims")
            
            T0, T1 = T1, T2
        end
    end

    show(to)

    return μ, scale, center, dims
end

function KPM_mps(sites, H_mpo::MPO, psi::MPS; 
                Nmom=200, Emin=:none, Emax=:none, 
                xmax=1000000, cutoff=1e-10, T=Float64, 
                trunc1=true, trunc2=true, alg="naive", alg_addition="directsum",
                log_every=20, gc_every=log_every, verbose=false)
    @assert Nmom ≥ 1
    @assert length(sites) == length(H_mpo)

    ((Emin == :none) || (Emax == :none)) && (Emin, Emax = _estimate_spectral_bounds(sites, H_mpo))
    Htilde, scale, center = rescale_mpo(sites, H_mpo; Emin=Emin, Emax=Emax, T=T)
    
    μ = zeros(T, Nmom)
    
    # start with full identity matrix:
    # column i is basis state |i>
    T0 = psi
    μ[1] = one(real(T))
    
    (Nmom == 1) && return μ, scale, center

    # T1[:, i] = H̃ |i>
    T1 = apply(Htilde, psi; alg=alg, cutoff=cutoff, maxdim=xmax)
    μ[2] = T(real(inner(psi, T1)))

    t_start = time()
    for n in 3:Nmom
        T2 = _kpm_loop_call(Htilde, T0, T1; alg_apply=alg, alg_addition=alg_addition, 
                            T=T, cutoff=cutoff, maxdim=xmax, trunc1=trunc1, trunc2=trunc2)
        
        _kpm_loop_postprocess(n, Nmom, T2, t_start; log_every=log_every, gc_every=gc_every, verbose=verbose)
        
        μ[n] = real(inner(psi, T2))
        T0, T1 = T1, T2
        T2 = nothing
    end

    return μ, scale, center
end

function _kpm_loop_call(Hm, T0, T1; alg_apply="zipup", alg_addition="directsum", 
                        T=Float64, cutoff=1e-6, maxdim=100000, trunc1=true, trunc2=true)
    HT = apply(Hm, T1; alg=alg_apply, truncate=trunc1, cutoff=cutoff)
    T2 = add(T(2)*HT, -1*T0; alg=alg_addition)
    
    (trunc2) && truncate!(T2; cutoff=cutoff, maxdim=maxdim)

    return T2
end

function _kpm_loop_postprocess(n, Nmom, T2, t_start; log_every=20, gc_every=log_every, verbose=false)
    bond_dims = maximum(bonddims(T2))

    (verbose) && print("n=$n/$Nmom : bond dim max: $bond_dims")
    
    if log_every > 0 && (n % log_every == 0 || n == Nmom)
        elapsed = time() - t_start
        println("KPM n=$n/$Nmom : " *
                "bond dim max: $(bond_dims),"  *
                "elapsed: $(round(elapsed; digits=1)) s")
        flush(stdout)
    end

    ((gc_every > 0) && (n % gc_every == 0)) &&  _gpu_gc!()
end


# -----------------------------------------------------------------
#   GPU wrappers
# -----------------------------------------------------------------
KPM_mps_gpu(sites, H_mpo, psi; kwargs...)        = run_gpu(KPM_mps, sites, H_mpo, psi; kwargs...)
KPM_tn_gpu(sites, H_mpo; kwargs...)              = run_gpu(KPM_tn, sites, H_mpo; kwargs...)
dos_kpm_tn_gpu(sites, H_mpo; kwargs...)          = run_gpu(dos_kpm_tn, sites, H_mpo; kwargs...)
dos_kpm_mps_typical_gpu(sites, H_mpo; kwargs...) = run_gpu(dos_kpm_mps_typical, sites, H_mpo; kwargs...)

# -----------------------------------------------------------------
#   Dense KPM calculation
# -----------------------------------------------------------------
function ldos_kpm_dense(H_dense::AbstractMatrix; Nmom=200, nE=1000, Emin=-3, Emax=3)
    μ, a, b = KPM_dense(H_dense, Emin, Emax, Nmom=Nmom)

    energies = range(Emin, Emax, length=nE)
    ρ = reconstruct_ldos(μ, energies, a, b)

    return energies, ρ, μ
end


function ldos_kpm_dense(sites, H::MPO; kwargs...)
    H_dense = mpo_dense(sites, H)
    return ldos_kpm_dense(H_dense; kwargs...)
end


function KPM_dense(H_dense::AbstractMatrix, Emin, Emax; Nmom=200, T=Float64)
    L = size(H_dense, 1)
    scale = (Emax - Emin) / (2 - 0.01)
    center = (Emax + Emin) / 2

    Id = Matrix{T}(I, L, L)
    Htilde = T(1 / scale) .* (H_dense .- T(center)*Id)

    # Column n+1 contains diag(T_n(H̃)).
    μ = zeros(T, L, Nmom)

    # T₀(H̃) = I
    T0 = Matrix{T}(I, L, L)
    μ[:, 1] .= real.(diag(T0))

    if Nmom == 1
        return μ, scale, center
    end

    # T₁(H̃) = H̃
    T1 = copy(Htilde)
    μ[:, 2] .= real.(diag(T1))

    @showprogress for n in 3:Nmom
        T2 = 2 .* (Htilde * T1) .- T0

        μ[:, n] .= real.(diag(T2))

        T0, T1 = T1, T2
    end

    return μ, scale, center
end


function ldos_greensfunction(H_dense::AbstractMatrix; Nmom=200, nE=1000, Emin=-3, Emax=3)
    H = Matrix{ComplexF64}(H_dense)
    d = size(H_dense, 1)

    energies = range(Emin, Emax, length=nE)

    η = 1 / Nmom
    Id = Matrix{ComplexF64}(I, d, d)

    # Columns correspond to energies.
    ldos = Matrix{Float64}(undef, d, nE)

    @showprogress for (iE, e) in enumerate(energies)
        G = inv((e + im * η) * Id - H)
        ldos[:, iE] .= -1/pi .* imag.(diag(G)) 
    end

    return energies, ldos
end
function ldos_greensfunction(sites, H::MPO; kwargs...)
    H_dense = mpo_dense(sites, H)
    return ldos_greensfunction(H_dense; kwargs...)
end



# -----------------------------------------------------------------
#   Calculate KPM scaling behavior
# -----------------------------------------------------------------
function _calculate_single_kpm_scaling(H_func, d, grange; Emin=:none, Emax=:none, Nmom=150, xmax=10000, cutoff=1e-8, do_gc=true, T=Float32,  Hfunc_kwargs...)
    gs = collect(grange)

    max_bond_dims = zeros(Int, length(gs))
    computation_times = zeros(T, length(gs))

    for (k, g) in enumerate(gs)
        println(
            "Running Nmom = $Nmom, ",
            "g = $g, ",
            "number of sites = $(d^g)",
        )

        sites = siteinds("Qudit", g; dim=d)
        H_mpo = H_func(sites, g; T=T, cutoff=cutoff, Hfunc_kwargs...)

        do_gc && GC.gc()

        local maxdims

        elapsed = @elapsed begin
            _, _, _, maxdims = KPM_tn_gpu(
                sites,
                H_mpo,
                Emin=Emin,
                Emax=Emax,
                Nmom=Nmom,
                xmax=xmax,
                cutoff=cutoff,
                verbose=false,
            )
        end

        max_bond_dims[k] = maximum(maxdims)
        computation_times[k] = elapsed

        println(
            "maximum bond dimension = $(max_bond_dims[k]), ",
            "time = $(round(elapsed; digits=3)) s\n",
        )
        flush(stdout)
    end

    return (
        Nmom=Nmom,
        g=gs,
        sites=3 .^ gs,
        max_bond_dim=max_bond_dims,
        computation_time=computation_times,
        Emin=Emin,
        Emax=Emax,
        xmax=xmax,
        cutoff=cutoff,
    )
end


function calculate_kpm_scaling(H_func, d, filename; Nmoms=[150, 250, 500, 750], grange=2:16, Emin=:none, Emax=:none, xmax=100000, cutoff=1e-5, do_gc=true, T=Float32,  Hfunc_kwargs...)
    gs = collect(grange)

    for (i, Nmom) in enumerate(Nmoms)
        filename2 = filename*"=$Nmom.jld2"
        println("Calculating result for Nmom = $Nmom")

        GC.gc(true)
        CUDA.reclaim()

        result = _calculate_single_kpm_scaling(
            H_func, d, gs;
            Emin=Emin,
            Emax=Emax,
            Nmom=Nmom,
            xmax=xmax,
            cutoff=cutoff,
            do_gc=do_gc,
            T=T,
            Hfunc_kwargs...
        )

        jldsave(
            filename2;
            result=result,
        )

        println("Saved result to:")
        println("  $filename2\n")
    end

    return true
end

function calc_kpm_bonddim_vs_order(Hfunc, d, L; cutoff=1e-10, T=Float64, filename="",
                                    Nmom=500, xmax=1000000, Emin=-10, Emax=10, alg="naive",
                                    Hfunc_kwargs...)
    sites = siteinds("Qudit", L; dim=d)
    H_mpo = Hfunc(sites, L; cutoff=cutoff, T=T, Hfunc_kwargs...)

    _, _, _, dims = KPM_tn_gpu(
        sites,
        H_mpo,
        Emin=Emin, 
        Emax=Emax,
        Nmom=Nmom,
        xmax=xmax,
        cutoff=cutoff,
        verbose=false,
        dims_mode=:all,
        alg=alg,
        trunc1=true,
        trunc2=true,
    )
    
    jldsave(
        filename;
        dims=dims
    )
end



# -------------------------------------------
#   Typicality DOS
# -------------------------------------------

function dos_kpm_mps_typical(sites, H_mpo; nsamples::Integer=1,
                              Emin=:none, Emax=:none, Nmom::Integer=200,
                              xmax::Integer=100000, cutoff::Real=1e-10,
                              T::Type=ComplexF64, alg::AbstractString="naive",
                              rng::AbstractRNG=Random.default_rng(),
                              verbose::Bool=false, log_every::Integer=20, gc_every::Integer=log_every,
                              return_samples::Bool=false)
    @assert Nmom ≥ 1
    @assert nsamples ≥ 1
    @assert length(sites) == length(H_mpo)

    # Bounds fixed once so every sample shares the same rescaling. The rescale
    # itself happens inside KPM_mps -- passing it an already-rescaled H with
    # the same Emin/Emax would rescale twice (see double_rescale_params).
    ((Emin == :none) || (Emax == :none)) && ((Emin, Emax) = _estimate_spectral_bounds(sites, H_mpo))

    t_start = time()
    μ_samples = zeros(real(T), nsamples, Nmom)
    scale, center = nothing, nothing
    for r in 1:nsamples
        phi = to_device_like(typical_mps(sites; T=T, rng=rng), H_mpo)
        μ, scale, center = KPM_mps(sites, H_mpo, phi; Nmom=Nmom, Emin=Emin, Emax=Emax,
                           xmax=xmax, cutoff=cutoff, T=T, trunc1=true, trunc2=true,
                           alg=alg, alg_addition="densitymatrix", verbose=verbose,
                           log_every=log_every, gc_every=gc_every)
        μ_samples[r, :] = μ


        elapsed = time() - t_start
        println("KPM-typical sample=$r/$nsamples : mu[end]=$(μ[end]), " *
                    "elapsed: $(round(elapsed; digits=1)) s")
        flush(stdout)

        GC.gc(true)
        CUDA.functional() && CUDA.reclaim()
    end

    μ = vec(mean(μ_samples; dims=1))

    return_samples && return μ, scale, center, μ_samples
    return μ, scale, center
end


# -------------------------------------------
#   Spectral Constructors
# -------------------------------------------
function _coefficients_DOS(x, Nmom, T)
    g = jackson_kernel(Nmom; T=T)
    coeffs = zeros(T, Nmom)
    
    θ = acos(x)
    coeffs[1] = g[1]

    for n in 1:Nmom-1
        coeffs[n+1] = 2 * g[n+1] * cos(n * θ)
    end

    return coeffs
end

function reconstruct_ldos(μ, energies, scale, center; T=Float32)
    N, Nmom = size(μ)

    ρ       = zeros(T, N, length(energies))
    coeffs  = zeros(T, Nmom)

    for (j, E) in enumerate(energies)
        x = T((E - center) / scale)

        ( abs(x) >= 1 ) && continue

        coeffs = _coefficients_DOS(x, Nmom, T)

        ρ[:, j] .= μ * coeffs
        ρ[:, j] ./= π * scale * sqrt(1 - x^2)
    end

    return ρ
end
reconstruct_ldos(μ::AbstractVector, energies, scale, center; T=Float32) = vec(reconstruct_ldos(reshape(μ, 1, :), energies, scale, center; T=T))

# Moments from dos_kpm_mps_typical BEFORE the double-rescale fix belong to
# x = ((H - c)/s - c)/s, while the stored (scale, center) only undo one of
# the two steps. Inverting both, E = c + s*(c + s*x): an effective scale s^2
# and center c*(1 + s). Pass these to reconstruct_dos / reconstruct_nocc
# for such legacy moments only -- moments computed after the fix use the
# stored (scale, center) directly.
double_rescale_params(scale, center) = (real(scale)^2, real(center) * (1 + real(scale)))

function reconstruct_dos(μ, energies, scale, center; T=Float32)
    Nmom    = length(μ)
    
    dos     = zeros(T, length(energies))
    coeffs  = zeros(T, Nmom)

    for (j, E) in enumerate(energies)
        x = T((E - center) / scale)

        ( abs(x) >= 1 ) && continue

        coeffs = _coefficients_DOS(x, Nmom, T)

        dos[j] = real(dot(μ, coeffs))
        dos[j] /= T(pi) * T(scale) * sqrt(one(T) - x^2)
    end

    return dos
end


# -------------------------------------------
#   Fermi Projector Constructors
# -------------------------------------------
function fermi_projector_from_files(Tn_dir::AbstractString; fermi::Real,
    maxdim::Integer = 100000, cutoff::Real = 1e-8, T::Type = Float64)

    metadata_file = joinpath(Tn_dir, "001_KPM_metadata.jld2")

    isfile(metadata_file) || error("Could not find KPM metadata file:\n$metadata_file")

    metadata = JLD2.load(metadata_file)

    scale = metadata["scale"]
    center = metadata["center"]
    Nsaved = Int(metadata["Nmom"])
    Nuse = Nsaved

    @assert 1 <= Nuse <= Nsaved

    xF = T((fermi - center) / scale)

    if !(T(-1) <= xF <= T(1))
        error("The rescaled Fermi energy is xF=$xF, outside [-1,1].")
    end

    coeffs = fermi_projector_coefficients(Nuse, xF; T=T)

    T0 = load_Tn(0, Tn_dir)
    P = coeffs[1] * T0

    @showprogress for n in 1:Nuse-1
        cn = coeffs[n + 1]

        # Some high-order coefficients can be numerically negligible.
        iszero(cn) && continue

        Tn = load_Tn(n, Tn_dir)
        term = cn * Tn

        P = add(P, term; alg="densitymatrix" )
        ITensorMPS.truncate!(P;maxdim=maxdim,cutoff=cutoff)
    end

    return P, metadata
end

function fermi_projector_from_TNlist(Tns::AbstractVector{<:MPO}, scale, center; 
    fermi::Real, maxdim::Integer = 1000, cutoff::Real = 1e-8, T::Type = Float64)
    
    N = length(Tns)
    xF = T((fermi - center) / scale)

    if !(T(-1) <= xF <= T(1))
        error("The rescaled Fermi energy is xF=$xF, outside [-1,1].")
    end

    coeffs = fermi_projector_coefficients(N, xF; T=T)

    T0 = adapt(CuArray, Tns[1])
    P = coeffs[1] * T0

    @showprogress for n in 1:N-1
        cn = coeffs[n + 1]

        # Some high-order coefficients can be numerically negligible.
        iszero(cn) && continue

        Tn = adapt(CuArray, Tns[n+1])
        term = cn * Tn

        P = add(P, term; maxdim=maxdim, cutoff=cutoff)
    end

    return P
end

function fermi_projector_coefficients(Nmom::Integer, xF::Real; T::Type = Float64)
    @assert Nmom >= 1
    @assert -1 <= xF <= 1 "Rescaled Fermi energy must lie in [-1, 1]."

    θF = acos(T(xF))
    coeffs = zeros(T, Nmom)

    # Coefficient multiplying T₀ directly.
    coeffs[1] = one(T) - θF / T(π)

    for n in 1:Nmom-1
        coeffs[n + 1] = -T(2) * sin(T(n) * θF) / (T(π) * T(n))
    end

    g = jackson_kernel(Nmom; T=T)
    coeffs .*= g
    
    return coeffs
end

