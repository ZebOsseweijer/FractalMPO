# MPO projectors P(n) = P0 + sum_{n0 < m <= n} |m><m| at chosen fillings inside an
# energy window, for local Chern marker work. P0 is a cached SP2 projector at the
# filling n0 just below the window (from rscn_hybrid_window_mpo.jl), |m> the exact
# window eigenstates (window_eigvecs_c3.jl with WINDOW_SAVE_PSI=1), added one by one
# as MPS outer products and truncated after every state, as in rscn_hybrid_window_mpo.jl.
#
#   julia window_projector_mpo.jl <window.jld2> <P0.jld2> Nocc1 [Nocc2 ...]
# Each Nocc must be a filling of the window (not inside a degenerate block).
# Saves data/Results/exact_spectrum/Pwin_g<g>_Nocc<n>_<P0 tag>.jld2 with P, sites, trP, idem.
# env: PWIN_MAXDIM (1200), PWIN_PSI_CUTOFF (1e-12), PWIN_P_CUTOFF (1e-13)
#      PWIN_PROJECT (1)  replace P0 by Q_W P0 Q_W, Q_W = 1 - (all window states): the SP2 P0
#                        leaks ~1e-7 per state onto the window (checked at g=10, n0=41553), which
#                        adding the exact states double counts (Tr(P^2)-Tr(P) ~ +4e-4). Tag _QW.
#      PWIN_CORR_CUTOFF (1e-10)  truncation of the cross terms Pi_W P0, P0 Pi_W, Pi_W P0 Pi_W
#                        (relative to their own norm) before they are combined.
#      PWIN_EVERY (100)  progress line every this many states in the Pi_W and P(n) sweeps.
using LinearAlgebra, ITensors, ITensorMPS, JLD2, Printf, Dates
using FractalMPO
BLAS.set_num_threads(Sys.CPU_THREADS)
# Every line carries wall time and peak RSS, so a silent kill (OOM) can be placed afterwards.
say(x) = (println(Dates.format(now(), "HH:MM:SS"), @sprintf(" [rss %.1fG] ", Sys.maxrss() / 2^30), x); flush(stdout))
say(@sprintf("start: pid %d, %d BLAS threads, %d julia threads, free mem %.1fG",
             getpid(), BLAS.get_num_threads(), Threads.nthreads(), Sys.free_memory() / 2^30))

length(ARGS) >= 3 || error("Usage: julia window_projector_mpo.jl <window.jld2> <P0.jld2> Nocc1 [Nocc2 ...]")
winf, p0f = ARGS[1:2]
targets = sort(parse.(Int, ARGS[3:end]))
maxdim     = parse(Int, get(ENV, "PWIN_MAXDIM", "1200"))
psi_cutoff = parse(Float64, get(ENV, "PWIN_PSI_CUTOFF", "1e-12"))
p_cutoff   = parse(Float64, get(ENV, "PWIN_P_CUTOFF", "1e-13"))
project    = get(ENV, "PWIN_PROJECT", "1") == "1"
every      = parse(Int, get(ENV, "PWIN_EVERY", "100"))
corr_cutoff = parse(Float64, get(ENV, "PWIN_CORR_CUTOFF", "1e-10"))
say("targets $targets, maxdim $maxdim, psi_cutoff $psi_cutoff, p_cutoff $p_cutoff, project $project, corr_cutoff $corr_cutoff")

say("loading window file $(basename(winf))")
t = time()
w = JLD2.load(winf)
g, E, m, Psi = w["g"], w["E"], w["state_index"], w["Psi"]
w = nothing
say(@sprintf("  loaded in %.0fs: Psi %dx%d %s", time() - t, size(Psi)..., eltype(Psi)))
N = 3^g; tol_deg = 1e-6      # degeneracy tolerance of rscn_hybrid_window_mpo.jl
d = JLD2.load(p0f)
P, sites, trP0 = d["P"], d["sites"], d["trP"]
n0 = round(Int, trP0)
n0 == m[1] - 1 || error("P0 has Tr = $trP0, expected the filling below the window, $(m[1] - 1)")
say(@sprintf("g=%d, P0 n0=%d chi=%d (%s), window states %d-%d", g, n0, maxlinkdim(P), basename(p0f), m[1], m[end]))

# Fillings of the window: a target may not split a degenerate block.
col(n) = n - m[1] + 1
for n in targets
    m[1] <= n <= m[end] || error("Nocc=$n outside the window states $(m[1])-$(m[end])")
    (n == m[end] || E[col(n)+1] - E[col(n)] >= tol_deg) || error("Nocc=$n splits a degenerate block")
end

function vec_to_mps(v)
    T = ITensor(reshape(v, ntuple(_ -> 3, g)), reverse(sites)...)
    return MPS(T, sites; cutoff=psi_cutoff, maxdim=N)
end

leak(P, ks) = [real(inner(vec_to_mps(Psi[:, k])', P, vec_to_mps(Psi[:, k]))) for k in ks]
ks_probe = 1:20:length(m)
if project
    t = time()
    PW = nothing
    say("building Pi_W from $(length(m)) window states")
    for k in eachindex(m)
        o = outer(vec_to_mps(Psi[:, k])', vec_to_mps(Psi[:, k]))
        global PW = PW === nothing ? o : add(PW, o; alg="directsum")
        truncate!(PW; cutoff=p_cutoff, maxdim=maxdim)
        (k % every == 0 || k == length(m)) &&
            say(@sprintf("  Pi_W %d/%d: chi=%d, %.0fs", k, length(m), maxlinkdim(PW), time() - t))
    end
    l0 = leak(P, ks_probe)
    say(@sprintf("  leak probe before: %.0fs", time() - t))
    ts = time()
    # The cross terms are ~1e-2 in norm against ~1e2 for P0, so p_cutoff (relative to their own
    # norm) keeps chi ~1155 of irrelevant weight, and zipup of Pi_W P0 Pi_W then builds a
    # chi 1155*82 intermediate (OOM at 58G). Compress them with corr_cutoff first.
    PWP = apply(PW, P; alg="zipup", cutoff=p_cutoff, maxdim=maxdim)
    c0 = maxlinkdim(PWP); truncate!(PWP; cutoff=corr_cutoff, maxdim=maxdim)
    say(@sprintf("  Pi_W P0: chi=%d -> %d, |.|=%.2e, %.0fs", c0, maxlinkdim(PWP), norm(PWP), time() - ts)); ts = time()
    PPW = apply(P, PW; alg="zipup", cutoff=p_cutoff, maxdim=maxdim)
    c0 = maxlinkdim(PPW); truncate!(PPW; cutoff=corr_cutoff, maxdim=maxdim)
    say(@sprintf("  P0 Pi_W: chi=%d -> %d, |.|=%.2e, %.0fs", c0, maxlinkdim(PPW), norm(PPW), time() - ts)); ts = time()
    PWPPW = apply(PWP, PW; alg="zipup", cutoff=corr_cutoff, maxdim=maxdim)
    say(@sprintf("  Pi_W P0 Pi_W: chi=%d, |.|=%.2e, Tr=%.2e, %.0fs", maxlinkdim(PWPPW), norm(PWPPW),
                 real(trace_mpo(PWPPW, ComplexF64)), time() - ts)); ts = time()
    global P = add(P, -1.0 * PWP, -1.0 * PPW, PWPPW; alg="directsum")
    say(@sprintf("  sum: chi=%d before truncation, %.0fs", maxlinkdim(P), time() - ts)); ts = time()
    truncate!(P; cutoff=p_cutoff, maxdim=maxdim)
    say(@sprintf("  truncated: chi=%d, %.0fs", maxlinkdim(P), time() - ts))
    l1 = leak(P, ks_probe)
    trP0q = real(trace_mpo(P, ComplexF64))
    say(@sprintf("Q_W P0 Q_W (%.0fs): chi(Pi_W)=%d, Tr(Pi_W)-%d=%+.1e; chi(P0')=%d, Tr(P0')-n0=%+.1e, Tr(P0'^2)-Tr(P0')=%+.1e",
                 time() - t, maxlinkdim(PW), length(m), real(trace_mpo(PW, ComplexF64)) - length(m), maxlinkdim(P),
                 trP0q - n0, norm(P)^2 - trP0q))
    say(@sprintf("  sampled <psi|P0|psi> over %d window states: max %.1e mean %.1e  ->  after: max %.1e mean %.1e",
                 length(ks_probe), maximum(l0), sum(l0) / length(l0), maximum(abs, l1), sum(l1) / length(l1)))
    PW = PWP = PPW = PWPPW = nothing
end

tag = replace(basename(p0f), r"^P0_sp2_g\d+_Nocc\d+_" => "", ".jld2" => "") * (project ? "_QW" : "")
outdir = resultsdir("exact_spectrum")
t0 = time(); maxloss = 0.0
say("adding states $(n0 + 1)-$(last(targets)) to P0")
for n in (n0 + 1):last(targets)
    v = Psi[:, col(n)]
    ψ = vec_to_mps(v)
    global maxloss = max(maxloss, 1 - abs(dot(v, mps_dense(sites, ψ))) / sum(abs2, v))
    global P = add(P, outer(ψ', ψ); alg="directsum")
    truncate!(P; cutoff=p_cutoff, maxdim=maxdim)
    (n - n0) % every == 0 &&
        say(@sprintf("  P(n) n=%d (%d/%d): chi=%d, max psi SVD loss %.0e, %.0fs",
                     n, n - n0, last(targets) - n0, maxlinkdim(P), maxloss, time() - t0))
    if n in targets
        trP  = real(trace_mpo(P, ComplexF64))
        idem = norm(P)^2 - trP      # Tr(P^2) for Hermitian P, exact (no truncated product)
        f = joinpath(outdir, @sprintf("Pwin_g%d_Nocc%d_%s.jld2", g, n, tag))
        jldsave(f; P, sites, trP, idem, g, Nocc=n, E_last=E[col(n)], E_next=n < m[end] ? E[col(n)+1] : NaN,
                n0, p0file=basename(p0f), params=(; maxdim, psi_cutoff, p_cutoff))
        say(@sprintf("Nocc=%d E_F=%.6f: Tr(P)-n=%+.1e  Tr(P^2)-Tr(P)=%+.1e  chi=%d%s  max psi SVD loss %.0e  %.0fs  saved %s",
                     n, n < m[end] ? (E[col(n)] + E[col(n)+1]) / 2 : NaN, trP - n, idem, maxlinkdim(P),
                     maxlinkdim(P) >= maxdim ? " (SAT)" : "", maxloss, time() - t0, f))
    end
end
say("done")
