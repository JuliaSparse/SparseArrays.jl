# This file is a part of Julia. License is MIT: https://julialang.org/license

# Off-diagonal symmetric pattern of A + Aᵀ as 1-based CSC with sorted row indices. Three
# O(nnz) passes and no comparison sort: (1) bucket-transpose A's pattern, (2) merge column
# j of A with row j of A under a last-claimant marker (deduplicated, unsorted), (3) one
# more bucket pass, a transpose of a symmetric pattern, which sorts every column.
function sym_pattern(A::SparseMatrixCSC)
    n = size(A, 2)
    Ap = getcolptr(A)
    Ai = rowvals(A)
    nz = nnz(A)
    tp = zeros(Int, n + 1)
    @inbounds for p in 1:nz
        tp[Ai[p] + 1] += 1
    end
    tp[1] = 1
    @inbounds for i in 1:n
        tp[i + 1] += tp[i]
    end
    tcur = tp[1:n]
    ti = Vector{Int}(undef, nz)
    @inbounds for j in 1:n
        for p in Ap[j]:(Ap[j + 1] - 1)
            i = Ai[p]
            ti[tcur[i]] = j
            tcur[i] += 1
        end
    end
    mark = zeros(Int, n)
    cpU = Vector{Int}(undef, n + 1)
    riU = Vector{Int}(undef, 2 * nz)
    k = 0
    cpU[1] = 1
    @inbounds for j in 1:n
        mark[j] = j
        for p in Ap[j]:(Ap[j + 1] - 1)
            i = Ai[p]
            if mark[i] != j
                mark[i] = j
                k += 1
                riU[k] = i
            end
        end
        for p in tp[j]:(tp[j + 1] - 1)
            i = ti[p]
            if mark[i] != j
                mark[i] = j
                k += 1
                riU[k] = i
            end
        end
        cpU[j + 1] = k + 1
    end
    resize!(riU, k)
    return permute_pattern(cpU, riU, collect(1:n), n)
end

# The default symmetric ordering, AMD, on an off-diagonal symmetric pattern. `perm[k]` is
# the index eliminated at step `k`. Without one, or if it fails, the order is natural.
function amd_perm(cp::Vector{Int}, ri::Vector{Int}, n::Int)
    perm = collect(1:n)
    ord = default_ordering(SymmetricOrdering)
    (n == 0 || ord === nothing) && return perm
    # the ordering may overwrite the pattern, which the analysis reads again
    ordering_permute!(perm, ord, copy(cp), copy(ri)) === nothing && return collect(1:n)
    return perm
end

# The default column ordering, COLAMD, of the m×n `A`, for a factorization with row
# pivoting. The interface orders a square pattern, so a tall `A` gains empty columns,
# which are dropped from the order, and a wide one empty rows, which change nothing.
function colamd_perm(A::SparseMatrixCSC)
    m, n = size(A)
    ord = default_ordering(ColumnOrdering)
    (n == 0 || ord === nothing) && return collect(1:n)
    N = max(m, n)
    cp = Vector{Int}(undef, N + 1)
    copyto!(cp, getcolptr(A))
    fill!(view(cp, (n + 2):(N + 1)), cp[n + 1])
    ri = Vector{Int}(rowvals(A)[1:nnz(A)])
    perm = Vector{Int}(undef, N)
    ordering_permute!(perm, ord, cp, ri) === nothing && return collect(1:n)
    return N == n ? perm : filter!(<=(n), perm)
end
