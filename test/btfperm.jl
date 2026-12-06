# This file is a part of Julia. License is MIT: https://julialang.org/license

module BTFPermTests

using Test
using SparseArrays
using LinearAlgebra
using Random
include("testhelpers.jl")

# every property `btfperm` documents, checked on the permuted pattern; returns the number of
# properties that fail
function btfperm_failures(@nospecialize(A))
    d = btfperm(A)
    m, n = size(A)
    stored = falses(m, n)
    for j in 1:n, k in nzrange(A, j)
        stored[rowvals(A)[k], j] = true
    end
    P = stored[d.p, d.q]
    nb = length(d.rowblocks) - 1
    bad = 0
    bad += !(isperm(d.p) && length(d.p) == m && isperm(d.q) && length(d.q) == n)
    bad += !(length(d.colblocks) == nb + 1 && d.rowblocks[end] == m + 1 && d.colblocks[end] == n + 1)
    bad += !(d.coarse[1] == 1 && d.coarse[4] == nb + 1 && issorted(d.coarse))
    rows(k) = d.rowblocks[k]:(d.rowblocks[k + 1] - 1)
    cols(k) = d.colblocks[k]:(d.colblocks[k + 1] - 1)
    for k in 1:nb
        r, c = rows(k), cols(k)
        # zero below the block, and its columns are in increasing order
        bad += any(P[(last(r) + 1):m, 1:last(c)])
        bad += !issorted(d.q[c])
        if k < d.coarse[2]
            bad += !(length(c) > length(r))
        elseif k < d.coarse[3]
            bad += !(length(c) == length(r) && all(P[r[t], c[t]] for t in eachindex(r)))
        else
            bad += !(length(c) < length(r))
        end
    end
    # the horizontal and the vertical part are block diagonal
    for part in (d.coarse[1]:(d.coarse[2] - 1), d.coarse[3]:(d.coarse[4] - 1)), k in part, l in part
        k == l || (bad += any(P[rows(k), cols(l)]))
    end
    # the matching uses stored entries, a row at most once, and is maximum
    matched = filter(!iszero, d.match)
    bad += !(allunique(matched) && all(j -> d.match[j] == 0 || d.match[j] in rowvals(A)[nzrange(A, j)], 1:n))
    bad += !(length(matched) == sprank(A))
    return bad
end

# the number of strongly connected components of the graph of a square pattern
function strong_components(P::AbstractMatrix{Bool})
    n = size(P, 1)
    R = P .| Matrix(I, n, n)
    for k in 1:n, i in 1:n, j in 1:n
        R[i, j] |= R[i, k] & R[k, j]
    end
    return length(unique!([findall(R[i, :] .& R[:, i]) for i in 1:n]))
end

@testset "btfperm and sprank" begin
    # all three coarse parts: columns 1:3 share row 1, rows 4:6 share column 6, and the
    # square part is a 2-cycle on rows 2:3 and columns 4:5
    A = sparse([1, 1, 1, 2, 3, 2, 3, 4, 5, 6, 1, 2], [1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 6],
               1.0:12.0, 6, 6)
    d = btfperm(A)
    @test btfperm_failures(A) == 0
    @test d.coarse == [1, 2, 3, 4]
    @test (d.p, d.q) == ([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6])
    @test d.rowblocks == [1, 2, 4, 7] && d.colblocks == [1, 4, 6, 7]
    @test sprank(A) == 4 == count(!iszero, d.match)
    @test d isa SparseArrays.BTFPermutation{Int}
    # the fields in order, for `p, q, r, s = btfperm(A)`
    p, q, r, s = d
    @test (p, q, r, s) == (d.p, d.q, d.rowblocks, d.colblocks)
    @test collect(d) == [d.p, d.q, d.rowblocks, d.colblocks, d.coarse, d.match]
    @test d == btfperm(A) && hash(d) == hash(btfperm(A)) && d != btfperm(copy(A'))
    @test sprint(show, MIME"text/plain"(), d) ==
        "SparseArrays.BTFPermutation{$Int} of a 6×6 matrix with 3 blocks: 1 horizontal, 1 square, 1 vertical"
    # a cycle with a diagonal is one irreducible block, and without it a permutation, which
    # has n; so has a triangular matrix, in an order that makes it upper triangular
    C = sparse([2, 3, 4, 1], 1:4, 1.0)
    @test btfperm(C + I).colblocks == [1, 5] && btfperm_failures(C + I) == 0
    @test btfperm(C).colblocks == 1:5 && isdiag(C[btfperm(C).p, btfperm(C).q])
    L = sparse(LowerTriangular(ones(4, 4)))
    dL = btfperm(L)
    @test dL.colblocks == 1:5 && istriu(L[dL.p, dL.q])
end

@static if COMPREHENSIVE
@testset "btfperm: random patterns" begin
    rng = MersenneTwister(108)
    for _ in 1:400
        m, n = rand(rng, 0:9), rand(rng, 0:9)
        A = sprand(rng, m, n, 0.5 * rand(rng))
        @test btfperm_failures(A) == 0
        # the structural rank is the rank for generic values
        @test sprank(A) == rank(Matrix(A))
    end
    for _ in 1:40
        n = rand(rng, 20:60)
        A = sprand(rng, n, n, 2.5 / n) + (rand(rng, Bool) ? I : 0I)
        @test btfperm_failures(A) == 0
    end
    # the square blocks are the strongly connected components
    for _ in 1:100
        n = rand(rng, 1:12)
        A = sprand(rng, n, n, 0.2) + I
        @test length(btfperm(A).colblocks) - 1 == strong_components(Matrix(A) .!= 0)
    end
end

@testset "btfperm: corner cases" begin
    for (m, n) in ((0, 0), (0, 3), (3, 0), (3, 3))
        Z = spzeros(m, n)
        @test btfperm_failures(Z) == 0
        @test sprank(Z) == 0
    end
    # a stored zero is an entry
    Z = sparse([1, 2], [1, 2], [0.0, 1.0])
    @test sprank(Z) == 2 && sprank(dropzeros(Z)) == 1
    # the fixtures have an empty row and column and a stored zero
    for (m, n) in FIXTURE_SHAPES
        @test btfperm_failures(fixture(Float64, m, n)) == 0
    end
    # a view of a range of columns, and another index type
    A = sprand(MersenneTwister(1), 8, 12, 0.3)
    V = view(A, :, 3:9)
    @test btfperm_failures(V) == 0
    @test btfperm(V) == btfperm(A[:, 3:9]) && sprank(V) == sprank(A[:, 3:9])
    d = btfperm(SparseMatrixCSC{Float64,Int32}(A))
    @test d.p isa Vector{Int32} && d.match isa Vector{Int32} && d.coarse isa Vector{Int} && d == btfperm(A)
    # the block boundaries run to one past the size, which a narrow index type may not hold
    d8 = btfperm(spzeros(Float64, Int8, 127, 127))
    @test d8.p isa Vector{Int8} && d8.rowblocks[end] == d8.colblocks[end] == 128
    # patterns the cheap matching gets wrong: every column prefers row 1, and a staircase
    # whose last column needs an augmenting path through all the others
    n = 30
    W = sparse([ones(Int, n); 2:n], [1:n; 1:(n - 1)], 1.0, n, n)
    @test sprank(W) == n && btfperm_failures(W) == 0
    St = sparse([1:n; 1:(n - 1)], [1:n; 2:n], 1.0, n, n)[:, n:-1:1]
    @test sprank(St) == n && btfperm_failures(St) == 0
    # a stored diagonal is matched to itself, which keeps a symmetric permutation symmetric
    Sy = sparse(SymTridiagonal(ones(n), ones(n - 1)))
    @test btfperm(Sy).match == 1:n && btfperm(Sy).p == btfperm(Sy).q
    @inferred btfperm(A)
    @inferred sprank(A)
end
end

end # module BTFPermTests
