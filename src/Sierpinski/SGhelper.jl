# Some helper function for Sierpinski related functions

using ITensors, ITensorMPS
using Adapt

const Point2D = NTuple{2, Float32}
const Triangle2D = NTuple{3, Point2D}


# -----------------------------------------------------------------
#   Real-space functions Triangle
# -----------------------------------------------------------------
# Generic in the coordinate type T (not just Point2D/Float32), so that
# position_mpo(...; T) builds its affine matrices at precision T.
function midpoint(p::NTuple{2,T}, q::NTuple{2,T}) where {T}
    return (
        (p[1] + q[1]) / 2,
        (p[2] + q[2]) / 2,
    )
end

function triangle_center(triangle::NTuple{3,NTuple{2,T}}) where {T}
    A, B, C = triangle

    return (
        (A[1] + B[1] + C[1]) / 3,
        (A[2] + B[2] + C[2]) / 3,
    )
end

function subdivide_triangle(triangle::NTuple{3,NTuple{2,T}}) where {T}
    A, B, C = triangle

    AB = midpoint(A, B)
    BC = midpoint(B, C)
    CA = midpoint(C, A)

    return (
        (A,  AB, CA),  # digit 1
        (AB, B,  BC),  # digit 2
        (CA, BC, C ),  # digit 3
        (BC, CA, AB),  # digit 4, inverted
    )
end

# Vertices of the sub-triangle addressed by `word` (digits_to_pos is its centroid).
function digits_to_triangle(word::AbstractVector{<:Integer}; d=4)
    @assert all(digit -> digit ∈ 1:d, word) """All digits must be in 1:$d."""

    triangle::Triangle2D = 
    (
        (0.5, sqrt(3) / 2),  # 1: top
        (1.0, 0.0),          # 2: right
        (0.0, 0.0),          # 3: left
    )

    for digit in word
        children = subdivide_triangle(triangle)
        triangle = children[digit]
    end

    return triangle
end

digits_to_pos(word::AbstractVector{<:Integer}; d=4) = triangle_center(digits_to_triangle(word; d=d))

# index_to_digits / digits_to_index moved to TensorNetworks/TNhelper.jl —
# they're generic base-d integer<->digit-word converters, no 2D/triangle
# assumptions, so they belong in the shared helper file (loaded before this
# one everywhere already) rather than here. Still usable from this file
# unqualified, same as before.

function positions(L::Integer, d)
    @assert L ≥ 1
    N = d^L

    positions = zeros(Float64, N, 2)
    words = Vector{Vector{Int}}(undef, N)

    for n in 1:N
        word = index_to_digits(n, L; d=d)
        x, y = digits_to_pos(word; d=d)

        words[n] = word
        positions[n, 1] = x
        positions[n, 2] = y
    end

    return positions, words
end


"""
    sub_set_digits(L; local_generation=2, dir_digit=1, d=3)

Digit words of all sites in the sub-triangle reached by repeating `dir_digit`
for the first `L - local_generation` levels: that prefix, followed by every
suffix of length `local_generation` (d^local_generation words).
"""
function sub_set_digits(L::Integer; local_generation::Integer=2, dir_digit::Integer=1, d::Integer=3)
    0 <= local_generation <= L || error("sub_set_digits: local_generation=$local_generation not in 0:$L")
    prefix = fill(dir_digit, L - local_generation)
    return [vcat(prefix, collect(suffix)) for suffix in Iterators.product(ntuple(_ -> 1:d, local_generation)...)]
end

"""
    sub_set_states(sites; local_generation=2, dir_digit=1, T=Float64)

Unnormalized sum of the basis states of the sub-triangle from `sub_set_digits`,
as an MPS (a probe that resolves a spectral quantity onto that sub-triangle).
"""
function sub_set_states(sites; local_generation::Integer=2, dir_digit::Integer=1, T::Type=Float64)
    digits = sub_set_digits(length(sites); local_generation=local_generation,
                            dir_digit=dir_digit, d=dim(first(sites)))
    return basis_states_mps(sites, digits; T=T)
end


"""
    triangle_matrix(triangle; T=Float64)
    Represent the three triangle vertices as homogeneous-coordinate columns:

    [x₁ x₂ x₃
     y₁ y₂ y₃
      1  1  1]
"""
function triangle_matrix(triangle; T::Type=Float64)
    return T[
        triangle[1][1] triangle[2][1] triangle[3][1]
        triangle[1][2] triangle[2][2] triangle[3][2]
        1              1              1
    ]
end


"""
    subdivision_affine_matrices(; d=4, T=Float64)

    Return affine matrices A[digit] such that 
    child[digit] = A[digit] * parent 
    in homogeneous coordinates.
"""
function subdivision_affine_matrices(; d::Integer=4, T::Type=Float64)
    root_triangle = (
        (T(0.5), sqrt(T(3)) / T(2)),  # top
        (T(1.0), T(0.0)),             # right
        (T(0.0), T(0.0)),             # left
    )

    children = subdivide_triangle(root_triangle)

    @assert length(children) >= d

    R = triangle_matrix(root_triangle; T=T)
    Rinv = inv(R)

    A = Vector{Matrix{T}}(undef, d)

    for digit in 1:d
        C = triangle_matrix(children[digit]; T=T)
        A[digit] = C * Rinv
    end

    return A
end

"""
    position_mpo(sites, component; d=4, T=Float64)

Construct the diagonal X or Y position MPO corresponding to
`digits_to_pos`.

The resulting MPO has maximum bond dimension 3.
"""
function position_mpo(sites, component::Symbol; d::Integer=dim(first(sites)), T::Type=Float64,)
    @assert component in (:x, :y)
    @assert all(dim(s) == d for s in sites)

    L = length(sites)
    @assert L >= 1

    A = subdivision_affine_matrices(; d=d, T=T)

    root_triangle = (
        (T(0.5), sqrt(T(3)) / T(2)),
        (T(1.0), T(0.0)),
        (T(0.0), T(0.0)),
    )

    x0, y0 = triangle_center(root_triangle)
    root_center = T[x0, y0, 1]

    selector = if component == :x
        T[1, 0, 0]
    else
        T[0, 1, 0]
    end

    links = [Index(3, "Link,Position,$component,l$n") for n in 1:L-1]
    Ws = Vector{ITensor}(undef, L)

    let
        s = sites[1]
        r = links[1]

        W = ITensor(T, s', s, r)

        for digit in 1:d
            row = transpose(selector) * A[digit]

            for b in 1:3
                W[s' => digit, s  => digit, r  => b] = row[b]
            end
        end

        Ws[1] = W
    end

    # Middle tensors:
    # A[dₙ]
    for n in 2:L-1
        s = sites[n]
        l = links[n-1]
        r = links[n]

        W = ITensor(T, l, s', s, r)

        for digit in 1:d
            for a in 1:3, b in 1:3
                W[l  => a, s' => digit, s  => digit, r  => b] = A[digit][a, b]
            end
        end

        Ws[n] = W
    end

    # Last tensor:
    # A[dL] root_center
    let
        s = sites[L]
        l = links[L-1]

        W = ITensor(T, l, s', s)

        for digit in 1:d
            column = A[digit] * root_center

            for a in 1:3
                W[l  => a, s' => digit, s  => digit] = column[a]
            end
        end

        Ws[L] = W
    end

    return MPO(Ws)
end


function outer_edge_digits(g::Integer, a::Integer, b::Integer)
    @assert a in 1:3 && b in 1:3 && a != b

    if g == 1
        return [[a], [b]]
    end

    sub = outer_edge_digits(g - 1, a, b)

    return vcat(
        [[a; w] for w in sub],
        [[b; w] for w in sub],
    )
end


function hole_loop_digits(g::Integer)
    h = g 

    # Start immediately before the 1↔2 top-level bridge:
    #
    #   1 2...2  ->  2 1...1
    #
    loop = Vector{Vector{Int}}()

    # Top-level bridge 1 -> 2
    push!(loop, [1; fill(2, h)])

    # Inside subgasket 2:
    # 1...1 -> 3...3
    p2 = outer_edge_digits(h, 1, 3)
    append!(loop, [[2; w] for w in p2])

    # We are now at 2 3...3.
    # The next edge is the top-level bridge 2 -> 3,
    # whose endpoint is 3 2...2.
    #
    # Add that endpoint explicitly.
    push!(loop, [3; fill(2, h)])

    # Inside subgasket 3:
    # 2...2 -> 1...1
    p3 = outer_edge_digits(h, 2, 1)
    append!(loop, [[3; w] for w in p3[2:end]])

    # Top-level bridge 3 -> 1 lands at 1 3...3.
    push!(loop, [1; fill(3, h)])

    # Inside subgasket 1:
    # 3...3 -> 2...2, closing back onto the first vertex.
    p1 = outer_edge_digits(h, 3, 2)

    # Drop first because it was just added,
    # drop last because it equals loop[1].
    if length(p1) > 2
        append!(loop, [[1; w] for w in p1[2:end-1]])
    end

    return loop
end

function embedded_hole_loop_digits(g::Integer, L::Integer; prefix_digit::Integer=1)
    @assert 1 <= g <= L
    @assert prefix_digit in 1:3

    loop = hole_loop_digits(g)
    prefix = fill(prefix_digit, L - g)

    return [
        vcat(prefix, word)
        for word in loop
    ]
end
