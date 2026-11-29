# =============================================================================
#  Exact (sparse / dense) diagonalization of the gasket by C3 sectors
# =============================================================================
#
#  C3 = the cyclic relabeling 1->2->3->1 of EVERY digit (σ). It fixes no basis
#  word, so all orbits have size 3 and each sector has exactly 3^(g-1) states.
#  Sector basis: representatives r = words with first digit 1, and
#    |r,k> = 3^{-1/2} Σ_j ω^{-kj} σ^j |r>,   σ|r,k> = ω^k |r,k>,  ω = e^{2πi/3}.
#
#  Collected from flux_exact_spectrum_C3.jl, rscn_exact_c3.jl,
#  exact_c3_window_eigvecs.jl and window_eigvecs_c3.jl, which each had a copy.
# =============================================================================

using LinearAlgebra, SparseArrays, Printf

_say(x) = (println(x); flush(stdout))

"Permutation p with σ|n> = |p[n]>, σ shifting every digit 1->2->3->1."
c3_perm(g) = [digits_to_index(mod.(index_to_digits(n, g; d=3), 3) .+ 1; d=3) for n in 1:3^g]

"Isometry N × N/3 onto the σ = ω^k sector (columns |r,k>)."
function c3_sector_isometry(p, k)
    N = length(p)
    M = N ÷ 3
    ω = cis(2π / 3)
    I_, J_, V_ = Int[], Int[], ComplexF64[]
    for r in 1:M                       # index_to_digits: word[1] most significant -> 1:M have first digit 1
        n = r
        for j in 0:2
            push!(I_, n); push!(J_, r); push!(V_, ω^(-k * j) / sqrt(3))
            n = p[n]
        end
    end
    return sparse(I_, J_, V_, N, M)
end

"""
    window_eigs(Hk, Elo, Ehi, nwant; tol=1e-10, maxiter=500) -> θ, X, iterations

The `nwant` eigenpairs of the sparse Hermitian `Hk` in [Elo, Ehi]: block
shift-invert subspace iteration about the window centre (sparse LU of
Hk - σ), Rayleigh-Ritz every step. A block method, not single-vector Lanczos,
because the spectrum has large degenerate multiplets that a single Krylov
vector sees only once.

The block (m >> nwant) spans the eigenvalues nearest σ; convergence of the
window's edge states goes like |Ehi - σ| / |E_(m+1) - σ| per iteration. The
block's unconverged outer part yields spurious Ritz values that can fall inside
the window, so only Ritz pairs with residual < tol are accepted; done when their
number equals nwant (the caller must know nwant, e.g. from a dense spectrum or
from `count_below`).
"""
function window_eigs(Hk, Elo, Ehi, nwant; tol=1e-10, maxiter=parse(Int, get(ENV, "WINDOW_MAXITER", "500")))
    nwant == 0 && return Float64[], zeros(ComplexF64, size(Hk, 1), 0), 0
    n = size(Hk, 1); σ = (Elo + Ehi) / 2
    F = lu(Hk - σ * I)
    m = min(n, 2 * nwant + 50)
    X = Matrix(qr(randn(ComplexF64, n, m)).Q)
    θ = Float64[]; sel = Int[]; res = Inf
    for it in 1:maxiter
        X = Matrix(qr(F \ X).Q)
        Hm = X' * (Hk * X)
        e = eigen!(Hermitian((Hm + Hm') / 2))
        θ = e.values; X = X * e.vectors
        win = findall(x -> Elo <= x <= Ehi, θ)
        r = [norm(Hk * view(X, :, j) - θ[j] * view(X, :, j)) for j in win]
        sel = win[r .< tol]
        res = isempty(r) ? Inf : maximum(r)
        it % 5 == 0 && _say(@sprintf("    it %d: %d Ritz values in window, %d converged (want %d)", it, length(win), length(sel), nwant))
        length(sel) == nwant && return θ[sel], X[:, sel], it
    end
    @warn "window_eigs not converged: $(length(sel)) of $nwant, residual $res"
    return θ[sel], X[:, sel], maxiter
end

# Number of eigenvalues of Hermitian sparse Hk below E (Sylvester inertia).
# D is read off the diagonal of the packed LD factor (F.D does not convert).
function count_below(Hk, E)
    F = ldlt(Hermitian(Hk - E * I))
    d = real(diag(sparse(F.LD)))
    return count(<(0), d), minimum(abs, d)
end
