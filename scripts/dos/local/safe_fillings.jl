# ============================================================
# Fillings at which the Sierpinski-gasket flux spectrum (phi=pi/6) has a
# STRUCTURAL gap, i.e. one that sits at the same rational filling f = p/3^k at
# every generation and whose width converges with g.
#
# WHY THIS EXISTS. `reconstruct_nocc` cannot be trusted to land a target in a
# gap: Jackson broadening at Nmom=1500 smears the N_occ(E) step over more states
# than a gap contains, and a target inside a band asks SP2 for a rank no
# idempotent projector has. It then limit-cycles forever (measured: g=17 grid
# point 7 asked for 43,038,619 against N/3 = 43,046,721, 8102 states out, and
# never converged in 300 iterations; the same solve at the exact N/3 converged
# to machine precision in 26 iterations and 7 minutes).
#
# Every filling below is p/3^k, so Nocc = p*3^(g-k) is an EXACT integer at any
# g >= k. No reconstruction anywhere in the loop.
#
# HOW THEY WERE FOUND. Exact dense diagonalization at g=6,7,8; all rationals
# p/3^k with k<=6 in the lower half scanned; kept those with gap > 1e-3 at g=8
# whose g=7 and g=8 widths agree within 10%. That convergence test is doing real
# work: ~40 further rationals have a comparable gap at g=8 but halve it every
# generation (g8/g7 ~ 0.5), i.e. they are closing and would be ~0 at g=17.
#
# CAVEAT: extrapolation from g<=8. Each point self-validates -- if SP2 converges
# to machine precision there, the gap was real. `gap_g8` is the measured width;
# expect the converged value to be within a few percent of it.
#
# NOT SAFE, explicitly: half filling (the E=0 flat band is exactly N/9 states
# spanning fillings [4/9, 5/9]), and the flat-band edges at 4/9 and 5/9 -- their
# bounding gap HALVES every generation (3.17e-2, 1.61e-2, 8.12e-3 at g=6,7,8),
# so it is closed for practical purposes by g=17.
# ============================================================

# (p, k, gap at g=8, region below this filling is purely non-degenerate)
const SAFE_FILLINGS = [
    (  1,  4, 1.7920e-3, true ),
    (  2,  4, 2.9899e-3, true ),
    (  1,  3, 1.1194e-2, true ),
    (  2,  3, 1.7539e-2, true ),
    (  7,  4, 5.6358e-3, true ),
    (  8,  4, 4.1760e-3, true ),
    (  1,  2, 6.0165e-2, true ),
    ( 13,  4, 1.7215e-3, true ),
    ( 14,  4, 2.2952e-3, true ),   # region below holds the E=+-2 multiplet
    (  2,  2, 6.9633e-2, false),
    ( 19,  4, 7.1166e-3, true ),
    ( 20,  4, 1.0409e-2, true ),
    (  7,  3, 3.3454e-2, true ),
    (  8,  3, 3.1387e-2, true ),
    ( 25,  4, 1.3858e-2, true ),
    ( 26,  4, 1.2814e-2, true ),
    (  1,  1, 2.1435e-1, true ),
    ( 82,  5, 5.3943e-3, true ),
    ( 28,  4, 1.4156e-2, true ),
]

"""
    safe_nocc(g; mirror=true)

Occupations at which SP2 has a reachable target for generation `g`, sorted.
With `mirror=true` the particle-hole partners N-n are included, giving 38
points at g>=5. Every value is an exact integer by construction.
"""
function safe_nocc(g::Int; mirror::Bool=true)
    N = 3^g
    ns = Int[]
    for (p, k, _, _) in SAFE_FILLINGS
        g >= k || continue
        n = p * 3^(g - k)
        push!(ns, n)
        mirror && push!(ns, N - n)
    end
    return sort!(unique!(ns))
end

"Fermi energies are NOT known a priori; use these only as targets for SP2."
safe_fillings() = sort([p / 3.0^k for (p, k, _, _) in SAFE_FILLINGS])
