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
    colptr, rowval = SparseArrays.plus_transpose_pattern(A)
    @test (colptr, rowval) == pattern_of(S)
    perm = [3, 8, 1, 6, 2, 7, 5, 4]
    @test SparseArrays.permuted_symmetric_pattern(colptr, rowval, perm, 8) == pattern_of(S[perm, perm])
    @test_throws DimensionMismatch SparseArrays.plus_transpose_pattern(A[:, 1:7])
    # a wrapper reads one triangle of its parent, whatever the other holds
    sorted((colptr, rowval)) = (colptr, [i for j in 1:8 for i in sort(rowval[colptr[j]:(colptr[j + 1] - 1)])])
    @test sorted(SparseArrays.symmetric_pattern(Symmetric(A, :U))) == pattern_of(offdiagonal(Symmetric(Matrix(A), :U)))
    @test sorted(SparseArrays.symmetric_pattern(Hermitian(A, :L))) == pattern_of(offdiagonal(Symmetric(Matrix(A), :L)))
end

@testset "elimination tree, postorder and column counts" begin
    A = unsymmetric_pattern()
    colptr, rowval = SparseArrays.plus_transpose_pattern(A)
    L = cholesky_pattern(A)
    parent = SparseArrays.elimination_tree(colptr, rowval, 8)
    @test parent == tree_of(L)
    @test count(iszero, parent) == 2 && sum(counts_of(L)) > nnz(tril(A .| A', -1))    # a forest, with fill
    @test SparseArrays.cholesky_column_counts(colptr, rowval, parent, 8) == counts_of(L)
    # the upper triangle alone, with its diagonal, gives the same tree
    @test SparseArrays.elimination_tree(pattern_of(sparse(triu(Matrix(A .| A'))))..., 8) == parent
    # every node after its descendants, and each subtree numbered consecutively
    postorder = SparseArrays.tree_postorder(parent)
    position = invperm(postorder)
    @test all(v -> parent[v] == 0 || position[v] < position[parent[v]], 1:8)
    relabelled = [parent[v] == 0 ? 0 : position[parent[v]] for v in postorder]
    @test relabelled == tree_of(cholesky_pattern((A .| A')[postorder, postorder]))
    @test counts_of(cholesky_pattern((A .| A')[postorder, postorder])) == counts_of(L)[postorder]
    # the paths from the entries of row k of the matrix up to k give row k of the factor,
    # every column before its ancestors
    pattern, mark = zeros(Int, 8), zeros(Int, 8)
    for k in 1:8
        mark[k] = k
        top = 9
        for position in colptr[k]:(colptr[k + 1] - 1)
            rowval[position] < k || continue
            top = SparseArrays.tree_path!(pattern, mark, parent, rowval[position], k, top)
        end
        row = pattern[top:8]
        @test sort(row) == findall(view(L, k, 1:(k - 1)))
        @test all(j -> parent[j] == k || findfirst(==(parent[j]), row) > findfirst(==(j), row), row)
    end
end

@testset "column elimination tree" begin
    A = unsymmetric_pattern()[:, 1:6]    # 8×6
    order = [2, 5, 1, 6, 3, 4]
    B = Matrix(A[:, order])
    product = (Int.(B)' * Int.(B)) .> 0
    @test SparseArrays.column_elimination_tree(A, order) == tree_of(cholesky_pattern(product))
    @test_throws DimensionMismatch SparseArrays.column_elimination_tree(A, [1, 2])
end

@testset "fill-reducing order of a whole matrix" begin
    A = unsymmetric_pattern()
    colptr, rowval = SparseArrays.plus_transpose_pattern(A)
    pattern = (copy(colptr), copy(rowval))
    symmetric(ordering) = SparseArrays.symmetric_fill_ordering(colptr, rowval, 8, ordering)
    @test symmetric(:natural) == 1:8
    # the default ordering is AMD where SuiteSparse.jl is loaded, and none otherwise: then
    # `:auto` keeps the natural order, and `:amd`, which names an ordering, throws
    if has_default_ordering(:amd)
        @test isperm(symmetric(:auto)) && symmetric(:amd) == symmetric(:auto)
    else
        @test symmetric(:auto) == 1:8
        @test_throws "`ordering = :amd` names the default `SparseArrays.SymmetricOrdering`" symmetric(:amd)
    end
    @test symmetric(MockSymmetricOrdering(missing, true)) == 8:-1:1
    @test (colptr, rowval) == pattern    # an ordering is handed a copy
    # an ordering that fails leaves the natural order, and one that misbehaves throws
    @test symmetric(MockSymmetricOrdering(false, false)) == symmetric(MockSymmetricOrdering(nothing, false)) == 1:8
    @test_throws "must return an integer" symmetric(MockSymmetricOrdering(true, true))
    @test_throws "must write a permutation of 1:8 for a matrix" symmetric(MockSymmetricOrdering(missing, false))
    @test_throws "or a `SparseArrays.SymmetricOrdering`, got a" symmetric(MockColumnOrdering())
    @test_throws "must be one of :auto, :amd, :natural" symmetric(:colamd)
    @static if COMPREHENSIVE
        # an ordering without a method of `ordering_permute!` throws, as it does for `sparselu`
        @test_throws MethodError symmetric(MockMethodlessOrdering())
    end

    T = A[:, 1:5]                        # tall
    @test SparseArrays.column_fill_ordering(T, :natural) == 1:5
    if has_default_ordering(:colamd)
        @test isperm(SparseArrays.column_fill_ordering(T, :colamd))
    else
        @test SparseArrays.column_fill_ordering(T, :auto) == 1:5
        @test_throws "SuiteSparse.jl" SparseArrays.column_fill_ordering(T, :colamd)
    end
    @test SparseArrays.column_fill_ordering(T, MockColumnOrdering()) == 5:-1:1
    @test SparseArrays.column_fill_ordering(copy(T'), MockColumnOrdering()) == 8:-1:1
    @test_throws "must be one of :auto, :colamd, :natural" SparseArrays.column_fill_ordering(T, :amd)

    @test SparseArrays.given_permutation(Int32[2, 3, 1], 3, :perm)::Vector{Int} == [2, 3, 1]
    @test_throws "`q` must be a permutation of 1:3" SparseArrays.given_permutation([1, 1, 3], 3, :q)
    @test_throws "`perm` must be a permutation of 1:3" SparseArrays.given_permutation([1, 2], 3, :perm)
    @test_throws "got a Nothing" symmetric(nothing)
    @test_throws "got a Int" SparseArrays.column_fill_ordering(T, 2)
end

@testset "the order that the keywords of a factorization give" begin
    symmetric_order(A, perm, ordering) = SparseArrays.symmetric_factor_order(A, perm, ordering)
    column_order(A, perm, ordering) = SparseArrays.column_factor_order(A, perm, ordering, :q)
    small = Symmetric(unsymmetric_pattern(), :L)
    # `:auto` leaves fewer than 16 columns in their natural order, and an ordering that
    # the caller names is taken whatever the size
    @test symmetric_order(small, nothing, :auto) == column_order(parent(small), nothing, :auto) == 1:8
    @test symmetric_order(small, nothing, MockSymmetricOrdering(missing, true)) == 8:-1:1
    @test column_order(parent(small), nothing, MockColumnOrdering()) == 8:-1:1
    @test_throws "must be one of :auto, :amd, :natural" symmetric_order(small, nothing, :colamd)
    @test_throws "got a Nothing" column_order(parent(small), nothing, nothing)
    path = spdiagm(20, 20, 0 => trues(20), 1 => trues(19))
    large = Hermitian(path, :U)
    @test symmetric_order(large, nothing, MockSymmetricOrdering(missing, true)) == 20:-1:1
    @test symmetric_order(large, nothing, :natural) == 1:20 && isperm(symmetric_order(large, nothing, :auto))
    @test column_order(path[:, 1:17], nothing, MockColumnOrdering()) == 17:-1:1
    @test column_order(path, nothing, :natural) == 1:20 && isperm(column_order(path, nothing, :auto))
    # an order that the caller gives is taken as it is, and not together with an ordering
    @test symmetric_order(small, Int32.(8:-1:1), :auto)::Vector{Int} == 8:-1:1
    @test column_order(path, 20:-1:1, :auto) == 20:-1:1
    @test_throws "`perm` is the order of the columns itself" symmetric_order(small, 1:8, :natural)
    @test_throws "`q` must be a permutation of 1:20" column_order(path, 1:8, :auto)
    @test_throws "as a vector of integers, not a Float64" column_order(path, 1.0, :auto)
    @test_throws DimensionMismatch symmetric_order(Symmetric(path[:, 1:17]), nothing, :auto)
    # a column that stores a row twice, which the constructor accepts, throws as it does for
    # `sparselu`, whatever the order is: found by an ordering, natural, or the caller's.
    # For a wrapper the triangle that is not read counts too.
    rows = copy(rowvals(path))
    rows[3] = 1
    twice = SparseMatrixCSC(20, 20, SparseArrays.getcolptr(path), rows, nonzeros(path))
    @test_throws "whose column 2 stores row 1 twice" column_order(twice, nothing, MockColumnOrdering())
    @test_throws "whose column 2 stores row 1 twice" column_order(twice, 20:-1:1, :auto)
    @test_throws "whose column 2 stores row 1 twice" symmetric_order(Symmetric(twice, :L), nothing, :natural)
    @static if COMPREHENSIVE
        @test_throws "whose column 2 stores row 1 twice" column_order(twice, nothing, :auto)
        @test_throws "whose column 2 stores row 1 twice" symmetric_order(Symmetric(twice, :U), Int32.(1:20), :auto)
        @test_throws "whose column 2 stores row 1 twice" symmetric_order(Symmetric(twice, :U), nothing, MockSymmetricOrdering(missing, true))
        # the keywords are checked first, and rows that are only out of order are fine
        @test_throws "must be one of :auto, :amd, :natural" symmetric_order(Symmetric(twice, :U), nothing, :colamd)
        rows[2:3] = [2, 1]
        unsorted = SparseMatrixCSC(20, 20, SparseArrays.getcolptr(path), rows, nonzeros(path))
        @test column_order(unsorted, nothing, MockColumnOrdering()) == 20:-1:1
        @test symmetric_order(Symmetric(unsorted, :U), nothing, MockSymmetricOrdering(missing, true)) == 20:-1:1
    end
end

end # module
