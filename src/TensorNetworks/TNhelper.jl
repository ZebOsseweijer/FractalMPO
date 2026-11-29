using ITensors, ITensorMPS, LinearAlgebra
using Random
using NDTensors
using Adapt
using QuanticsTCI
import TensorCrossInterpolation as TCI
import Quantics as Quantics
using  ProgressMeter

# --------------------------------------------
#   General helpers
# --------------------------------------------
_scalar_type(xs...) = promote_type(map(eltype, xs)...)
# adapt(CuArray, x), not CUDA.cu(x): cu silently converts Float64/ComplexF64 to Float32/ComplexF32.
to_device_like(x, mpo) = NDTensors.data(storage(mpo[1])) isa CuArray ? adapt(CuArray, x) : x

_to_scalar(::Type{T}, z) where {T<:Real}    = T(real(z))
_to_scalar(::Type{T}, z) where {T<:Complex} = T(z)


"""
    run_gpu(f, args...; kwargs...)

Shared body for this project's `*_gpu` wrappers: error out if no functional
CUDA device is available, move every `MPO`/`MPS` in `args` to the GPU
(`adapt(CuArray, ·)`, not `cu` -- see `to_device_like`), and call
`f(args...; kwargs...)`. Non-tensor-network args (e.g. `sites`) pass through
unchanged. Assumes the caller has already done `using CUDA`.
"""
function run_gpu(f, args...; kwargs...)
    CUDA.functional() || error("CUDA is not functional")
    CUDA.allowscalar(false)

    gpu_args = map(a -> a isa Union{MPO,MPS} ? adapt(CuArray, a) : a, args)

    return f(gpu_args...; kwargs...)
end

function bonddims(A::Union{MPO,MPS})
    L = length(A)
    L == 1 && return Int[1]

    return [dim(linkind(A, n)) for n in 1:(L - 1)]
end


function _gpu_gc!()
    GC.gc(false)
    CUDA.functional() && CUDA.reclaim()
end

# Full collection + reclaim, between large GPU computations in the driver scripts.
function clean_GPU()
    GC.gc(true)
    CUDA.reclaim()
    return nothing
end


# ---------------------------------------------------------------------------
# Generic base-d integer <-> digit-word converters. No 2D/triangle
# assumptions — used for any recursive base-d addressing (Sierpinski gasket,
# 1D Cantor set, etc). Moved here from SGhelper.jl since they're dimension-
# agnostic and this file is loaded first everywhere already.
# ---------------------------------------------------------------------------
function index_to_digits(n::Integer, g::Integer; d=3)
    @assert g >= 1
    @assert 1 <= n <= d^g

    value = n - 1
    word = Vector{Int}(undef, g)

    for l in g:-1:1
        word[l] = mod(value, d) + 1
        value = div(value, d)
    end

    return word
end

function digits_to_index(digits::AbstractVector{<:Integer}; d::Integer=4,)
    n = 0

    for digit in digits
        @assert 1 <= digit <= d
        n = d * n + (digit - 1)
    end

    return n + 1
end



# --------------------------------------------
#   MPO/MPS basic operations
# --------------------------------------------
function mpo_dag(W::MPO)
    return swapprime(dag(W), 0, 1)
end

function mpo_add(A, B; alg="directsum", cutoff=1e-10, maxdim=1000)
    if alg == "directsum"
        return add(A, B; alg=alg)

    elseif alg == "densitymatrix"
        return add(
            A, B;
            alg=alg,
            cutoff=cutoff,
            maxdim=maxdim,
        )

    else
        return add(
            A, B;
            alg=alg,
            cutoff=cutoff,
            maxdim=maxdim,
        )
    end
end

function add_mpos(Ws::AbstractVector{<:MPO})
    @assert !isempty(Ws)

    result = Ws[1]

    for n in 2:length(Ws)
        result = mpo_add(result, Ws[n]; alg="directsum")
    end

    return result
end

function rescale_mpo(sites, H::MPO; Emin, Emax, eps=0.01, T=Float32, cutoff=1e-10)
    scale  = T((Emax - Emin) / (2 - eps))
    center = T((Emax + Emin) / 2)

    iszero(scale) && error("Emin and Emax must be different")

    if iszero(center)
        Htilde = inv(scale) * H
    else
        Id = identity_mpo_like(sites, H; T=T)

        Htilde = add(H, -center * Id; alg="directsum")
        Htilde *= inv(scale)

        truncate!(Htilde; cutoff=cutoff)
    end

    return Htilde, scale, center
end


# `T` is the accumulation type, which may deliberately be WIDER than the MPO's
# own eltype: Tr(W) is extensive (at g=17 it is the occupation, ~1e8) while the
# tensor entries are O(1), so a ComplexF32 chain lands the answer on a float
# grid coarser than the tolerances we test against. Passing T=ComplexF64 for a
# ComplexF32 MPO makes the contraction exact at a cost of length(W) small
# contractions.
#
# The MPO tensors are promoted to T explicitly rather than left to promote
# inside `*`. On CPU that promotion happens silently, but NDTensors' GPU
# contraction kernels are written for a single element type El, so a ComplexF32
# CuArray tensor meeting a ComplexF64 delta is a MethodError on _contract!
# rather than a promotion. `adapt(T, ::ITensor)` changes the element type while
# preserving the storage type, so the promoted tensor stays on the device.
function trace_mpo(W::MPO, T=eltype(W[1]))
    isempty(W) && error("Cannot trace an empty MPO.")

    promote_elt(A) = eltype(A) === T ? A : adapt(T, A)

    s = siteind(W, 1)
    C = promote_elt(W[1]) * delta(T, prime(s), s)

    for n in 2:length(W)
        s = siteind(W, n)
        C *= promote_elt(W[n]) * delta(T, prime(s), s)
    end

    return C isa Number ? C : scalar(C)
end


# ---------------------------------------------------------------------------
#   MPO/MPS -> dense
# ---------------------------------------------------------------------------
function mpo_dense(H::MPO, sites)
    @assert length(H) == length(sites)

    Hfull = H[1]
    for n in 2:length(H)
        Hfull *= H[n]
    end

    ordered_sites = reverse(sites)

    output_inds = prime.(ordered_sites)
    input_inds  = ordered_sites

    A = Array(Hfull, output_inds..., input_inds...)

    N = prod(dim.(sites))
    return reshape(A, N, N)
end
mpo_dense(sites, H::MPO) = mpo_dense(H, sites)


function mps_dense(sites, ψ::MPS)
    @assert length(ψ) == length(sites)

    ψfull = ψ[1]
    for n in 2:length(ψ)
        ψfull *= ψ[n]
    end

    # Match the basis ordering used by mpo_dense
    ordered_sites = reverse(sites)

    A = Array(ψfull, ordered_sites...)

    N = prod(dim.(sites))
    return reshape(A, N)
end
mps_dense(A::MPS, sites) = mps_dense(sites, A)


# ---------------------------------------------------------------------------
#   MPO/MPS constructors
# ---------------------------------------------------------------------------
function dense_to_mpo(P_dense::AbstractMatrix, sites; cutoff=1e-12, maxdim=10000)
    L = length(sites)
    d = dim(first(sites))
    @assert size(P_dense) == (d^L, d^L)

    ordered_sites = reverse(sites)
    output_inds = prime.(ordered_sites)
    input_inds = ordered_sites

    dims = ntuple(_ -> d, 2L)
    Aarr = reshape(Matrix(P_dense), dims...)
    T = ITensor(Aarr, output_inds..., input_inds...)

    Ws = Vector{ITensor}(undef, L)
    link = nothing

    for n in 1:(L-1)
        s = ordered_sites[n]
        left_inds = link === nothing ? (prime(s), s) : (link, prime(s), s)

        U, S, V = svd(T, left_inds...; cutoff=cutoff, maxdim=maxdim)
        Ws[n] = U
        T = S * V
        link = commonind(U, S)
    end
    Ws[L] = T

    return MPO(reverse(Ws))
end

function mpo_diagonal_mps(sites, W::MPO)
    L = length(W)
    @assert length(sites) == L

    tensors = Vector{ITensor}(undef, L)

    for n in 1:L
        s  = sites[n]
        sp = prime(s)
        q  = sim(s)

        Wdata = NDTensors.data(storage(W[n]))
        T = eltype(Wdata)
        d = dim(s)

        # Construct the small selector on the CPU.
        selector_data = zeros(T, d, d, d)

        for a in 1:d
            selector_data[a, a, a] = one(T)
        end

        selector = ITensor(selector_data, sp, s, q)

        # Match the storage device of the MPO tensor.
        if Wdata isa CuArray
            selector = adapt(CuArray, selector)
        end

        D = W[n] * selector
        tensors[n] = replaceind(D, q => s)
    end

    return MPS(tensors)
end


function mps2mpo(L, sites, density_mps)
    density_mpo = outer(density_mps', density_mps)
    for i in 1:L
        density_mpo.data[i] = Quantics._asdiagonal(density_mps.data[i], sites[i])
    end
    return density_mpo
end


function identity_mpo(sites; T=Float32)
    L = length(sites)
    @assert L ≥ 1

    links = [Index(1, "Link,Id,l=$n") for n in 1:(L - 1)]
    Ws = Vector{ITensor}(undef, L)

    for n in 1:L
        s = sites[n]
        Id = Matrix{T}(I, dim(s), dim(s))

        if L == 1
            Ws[n] = ITensor(Id, prime(s), s)

        elseif n == 1
            A = reshape(Id, 1, dim(s), dim(s))
            Ws[n] = ITensor(A, links[n], prime(s), s)

        elseif n == L
            A = reshape(Id, 1, dim(s), dim(s))
            Ws[n] = ITensor(A, links[n - 1], prime(s), s)

        else
            A = reshape(Id, 1, 1, dim(s), dim(s))
            Ws[n] = ITensor(
                A,
                links[n - 1],
                links[n],
                prime(s),
                s,
            )
        end        
    end

    return MPO(Ws)
end


function identity_mpo_like(sites, H_mpo; T=eltype(H_mpo[1]))
    Id = identity_mpo(sites, T=T)
    return to_device_like(Id, H_mpo)
end

function basis_state_mps(sites, digits::AbstractVector{<:Integer}; T::Type = Float64)
    @assert length(sites) == length(digits)

    ψ = MPS(sites, digits)

    if T != eltype(ψ[1])
        ψ[1] *= one(T)
    end

    return ψ
end

"""
    basis_states_mps(sites, digits; T=Float64, cutoff=1e-12)

Unnormalized sum Σ_w |w⟩ over the basis states whose digit words are listed in
`digits` (each word as for `basis_state_mps`), added one by one and truncated
at `cutoff`.
"""
function basis_states_mps(sites, digits; T::Type=Float64, cutoff::Real=1e-12)
    isempty(digits) && error("basis_states_mps: empty list of digit words")
    ψ = basis_state_mps(sites, first(digits); T=T)
    for w in Iterators.drop(digits, 1)
        ψ = add(ψ, basis_state_mps(sites, w; T=T); cutoff=cutoff)
    end
    return ψ
end

function basis_state_mps_like(
    sites,
    digits::AbstractVector{<:Integer},
    ref::MPO;
)
    L = length(sites)
    @assert length(digits) == L

    T = eltype(ref[1])
    on_gpu = data(storage(ref[1])) isa CuArray

    tensors = Vector{ITensor}(undef, L)

    for n in 1:L
        s = sites[n]
        a = digits[n]

        @assert 1 <= a <= dim(s)

        v = zeros(T, dim(s))
        v[a] = one(T)

        if on_gpu
            v = CuArray(v)
        end

        tensors[n] = ITensor(v, s)
    end

    return MPS(tensors)
end


function product_mpo(sites, A::AbstractMatrix{T}; tag="Link") where {T<:Number}
    L = length(sites)
    @assert L ≥ 1
    @assert all(dim(s) == size(A, 1) == size(A, 2) for s in sites)

    links = [Index(1, "$tag,l=$n") for n in 1:(L - 1)]
    Ws = Vector{ITensor}(undef, L)

    for n in 1:L
        s = sites[n]
        sp = prime(s)
        d = dim(s)

        if L == 1
            Ws[n] = ITensor(A, sp, s)

        elseif n == 1
            Warr = reshape(A, 1, d, d)
            Ws[n] = ITensor(Warr, links[n], sp, s)

        elseif n == L
            Warr = reshape(A, 1, d, d)
            Ws[n] = ITensor(Warr, links[n - 1], sp, s)

        else
            Warr = reshape(A, 1, 1, d, d)
            Ws[n] = ITensor(
                Warr,
                links[n - 1],
                links[n],
                sp,
                s,
            )
        end
    end

    return MPO(Ws)
end

function mpo_element(sites, H::MPO, word_i, word_j)
    ψi = basis_state_mps(sites, word_i)
    ψj = basis_state_mps(sites, word_j)

    return inner(ψi', H, ψj)
end
mpo_element(H::MPO, sites, word_i, word_j) = mpo_element(sites, H, word_i, word_j)


# Product state of independent Haar-random local vectors 
# each local factor being independently Haar-random is the property that
# makes E_r[<r|A|r>] = Tr[A]/N hold.
function typical_mps(sites; T::Type=ComplexF64, rng::AbstractRNG=Random.default_rng())
    L = length(sites)
    tensors = Vector{ITensor}(undef, L)

    # Trivial (dim-1) link indices, same convention as identity_mpo/product_mpo
    # in TNhelper.jl -- a bare ITensor(v, s) per site has NO link index at all,
    # so bonddims() (which reads linkind(psi, n)) would see `nothing` between
    # sites instead of a real (if trivial) bond.
    links = L >= 2 ? [Index(1, "Link,l=$n") for n in 1:(L - 1)] : Index[]

    for n in 1:L
        s = sites[n]
        v = randn(rng, T, dim(s))
        v ./= norm(v)

        if L == 1
            tensors[n] = ITensor(v, s)
        elseif n == 1
            tensors[n] = ITensor(reshape(v, 1, :), links[n], s)
        elseif n == L
            tensors[n] = ITensor(reshape(v, 1, :), links[n - 1], s)
        else
            tensors[n] = ITensor(reshape(v, 1, 1, :), links[n - 1], links[n], s)
        end
    end

    return MPS(tensors)
end

function typical_mps_ensemble(sites; nsamples::Integer=1, T::Type=ComplexF64,
                               rng::AbstractRNG=Random.default_rng())
    return [typical_mps(sites; T=T, rng=rng) for _ in 1:nsamples]
end

# ---------------------------------------------------------------------------
#   DMRG wrappers
# ---------------------------------------------------------------------------
# Sequential excited-state DMRG from a random initial MPS is not reliably
# convergent in one attempt — with degenerate/near-degenerate manifolds
# below the target state, a single fixed-sweep run can land short (verified:
# this failed nondeterministically run-to-run before the noise schedule and
# retries were added). A noise schedule guards against getting stuck away
# from the optimum; keeping the best of `ntries` random restarts guards
# against a single unlucky initial MPS. The caller must still check E_dmrg
# against the exact spectrum before trusting anything downstream (e.g. IPR)
# — this function does not silently guarantee convergence.
function low_lying_states(
    H_mpo, sites, nstates::Int;
    nsweeps=40, maxdim=200, cutoff=1e-12, weight=1000.0, ntries=5,
    noise=[1e-6, 1e-7, 1e-8, 1e-10, 0.0],
)
    ψs = MPS[]
    Es = Float64[]

    for k in 1:nstates
        Ebest, ψbest = Inf, nothing

        for _ in 1:ntries
            ψ0 = random_mps(sites; linkdims=4)

            E, ψ = if k == 1
                dmrg(H_mpo, ψ0; nsweeps=nsweeps, maxdim=maxdim, cutoff=cutoff, noise=noise, outputlevel=0)
            else
                dmrg(H_mpo, ψs, ψ0; nsweeps=nsweeps, maxdim=maxdim, cutoff=cutoff, weight=weight, noise=noise, outputlevel=0)
            end

            if E < Ebest
                Ebest, ψbest = E, ψ
            end
        end

        push!(ψs, ψbest)
        push!(Es, Ebest)
    end

    return Es, ψs
end


function _estimate_spectral_bounds(sites, H_mpo; η = 0.1)
    psi_cpu = random_mps(sites; linkdims=10)
    psi0 = to_device_like(psi_cpu, H_mpo)
    Emin, _ = dmrg(H_mpo, psi0; nsweeps=5, cutoff=1e-04, outputlevel=0)
    Eneg, _ = dmrg(-1*H_mpo, psi0; nsweeps=5, cutoff=1e-04, outputlevel=0)
    Emax = -Eneg

    println("Ebounds (min: ", Emin, ", max: ", Emax, ")")

    width = Emax - Emin
    Emin = Emin - η * width
    Emax = Emax + η * width

    return Emin, Emax
end