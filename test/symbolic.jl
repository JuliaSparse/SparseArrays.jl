# This file is a part of Julia. License is MIT: https://julialang.org/license

module SymbolicTests

using Test
using SparseArrays
using LinearAlgebra
include("testhelpers.jl")

# an unsymmetric 8×8 pattern whose symmetrized Cholesky factor fills in, and whose graph has
# two components, the vertices 2 and 5 and the others
unsymmetric_pattern() = sparse([1, 3, 6, 2, 3, 7, 8, 2, 5, 8, 4, 7, 8],
                               [1, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 7, 8], true, 8, 8)

# the pattern of the Cholesky factor of a matrix with the symmetric pattern `S`, by
# elimination on a dense matrix
function cholesky_pattern(@nospecialize(S))
    n = size(S, 1)
    L = tril(Matrix(S .| S') .| Matrix(I, n, n))
    for k in 1:n, i in (k + 1):n, j in (k + 1):i
        L[i, j] |= L[i, k] & L[j, k]
    end
    return L
end
# its elimination tree and the number of entries below the diagonal of each column
tree_of(L) = [something(findfirst(view(L, (j + 1):size(L, 1), j)), -j) + j for j in axes(L, 2)]
counts_of(L) = [count(view(L, (j + 1):size(L, 1), j)) for j in axes(L, 2)]
offdiagonal(S) = (D = Matrix(S); D[diagind(D)] .= false; sparse(D))
pattern_of(S) = (Vector{Int}(SparseArrays.getcolptr(S)), Vector{Int}(rowvals(S)))

@testset "symmetric patterns" begin
    A = unsymmetric_pattern()
    S = offdiagonal(A .| A')
    colptr, rowval = SparseArrays._symmetrized_pattern(A)
    @test (colptr, rowval) == pattern_of(S)
    perm = [3, 8, 1, 6, 2, 7, 5, 4]
    @test SparseArrays._permuted_symmetric_pattern(colptr, rowval, perm, 8) == pattern_of(S[perm, perm])
    @test_throws DimensionMismatch SparseArrays._symmetrized_pattern(A[:, 1:7])
end

@testset "elimination tree, postorder and column counts" begin
    A = unsymmetric_pattern()
    colptr, rowval = SparseArrays._symmetrized_pattern(A)
    L = cholesky_pattern(A)
    parent = SparseArrays._elimination_tree(colptr, rowval, 8)
    @test parent == tree_of(L)
    @test count(iszero, parent) == 2 && sum(counts_of(L)) > nnz(tril(A .| A', -1))    # a forest, with fill
    @test SparseArrays._cholesky_column_counts(colptr, rowval, parent, 8) == counts_of(L)
    # the upper triangle alone, with its diagonal, gives the same tree
    @test SparseArrays._elimination_tree(pattern_of(sparse(triu(Matrix(A .| A'))))..., 8) == parent
    # every node after its descendants, and each subtree numbered consecutively
    postorder = SparseArrays._tree_postorder(parent)
    position = invperm(postorder)
    @test all(v -> parent[v] == 0 || position[v] < position[parent[v]], 1:8)
    relabelled = [parent[v] == 0 ? 0 : position[parent[v]] for v in postorder]
    @test relabelled == tree_of(cholesky_pattern((A .| A')[postorder, postorder]))
    @test counts_of(cholesky_pattern((A .| A')[postorder, postorder])) == counts_of(L)[postorder]
end

@testset "column elimination tree" begin
    A = unsymmetric_pattern()[:, 1:6]    # 8×6
    order = [2, 5, 1, 6, 3, 4]
    B = Matrix(A[:, order])
    product = (Int.(B)' * Int.(B)) .> 0
    @test SparseArrays._column_elimination_tree(A, order) == tree_of(cholesky_pattern(product))
    @test_throws DimensionMismatch SparseArrays._column_elimination_tree(A, [1, 2])
end

@testset "fill-reducing order of a whole matrix" begin
    A = unsymmetric_pattern()
    colptr, rowval = SparseArrays._symmetrized_pattern(A)
    pattern = (copy(colptr), copy(rowval))
    symmetric(ordering) = SparseArrays._symmetric_fill_ordering(colptr, rowval, 8, ordering)
    @test symmetric(:natural) == 1:8
    # the default ordering is AMD where SuiteSparse.jl is loaded, and none otherwise
    @test isperm(symmetric(:auto)) && symmetric(:amd) == symmetric(:auto)
    @test symmetric(MockSymmetricOrdering(missing, true)) == 8:-1:1
    @test (colptr, rowval) == pattern    # an ordering is handed a copy
    # an ordering that fails leaves the natural order, and one that misbehaves throws
    @test symmetric(MockSymmetricOrdering(nothing, false)) == 1:8
    @test_throws "must write a permutation of 1:8 for a matrix" symmetric(MockSymmetricOrdering(missing, false))
    @test_throws "must be a `SparseArrays.SymmetricOrdering`" symmetric(MockColumnOrdering())
    @test_throws "must be one of :auto, :amd, :natural" symmetric(:colamd)

    T = A[:, 1:5]                        # tall
    @test SparseArrays._column_fill_ordering(T, :natural) == 1:5
    @test isperm(SparseArrays._column_fill_ordering(T, :colamd))
    @test SparseArrays._column_fill_ordering(T, MockColumnOrdering()) == 5:-1:1
    @test SparseArrays._column_fill_ordering(copy(T'), MockColumnOrdering()) == 8:-1:1
    @test_throws "must be one of :auto, :colamd, :natural" SparseArrays._column_fill_ordering(T, :amd)

    @test SparseArrays._given_permutation(Int32[2, 3, 1], 3, :perm)::Vector{Int} == [2, 3, 1]
    @test_throws "`q` must be a permutation of 1:3" SparseArrays._given_permutation([1, 1, 3], 3, :q)
    @test_throws "`perm` must be a permutation of 1:3" SparseArrays._given_permutation([1, 2], 3, :perm)
end

end # module
