# This file is a part of Julia. License is MIT: https://julialang.org/license

# Solves with a sparse right-hand side, in time proportional to the arithmetic they do:
# the triangular solve and the left-looking LU factorization of J. R. Gilbert and
# T. Peierls, "Sparse partial pivoting in time proportional to arithmetic operations",
# SIAM J. Sci. Stat. Comput. 9(5), 1988, pp. 862-874, with the symmetric pruning of
# S. C. Eisenstat and J. W. H. Liu, "Exploiting structural symmetry in a sparse partial
# pivoting code", SIAM J. Sci. Comput. 14(1), 1993, pp. 253-257, applied to the diagonal
# blocks of the block triangular form that `btfperm` finds.
#
# Names: `_sptrisolve` is the triangular solve with a sparse right-hand side; `_gplu!` factors
# the diagonal blocks a column at a time into a `GPState`, `_sparselu` orders and factors a
# matrix into a `SparseLU`, and `orderedsparselu` factors it with its columns in the order
# that the caller gives;
# `lu_refactorize!` factors another matrix in a `SparseLU`: `lu_values!` computes the values
# of its factors with the pivots it has, and `lu_repivot!` chooses pivots again from a block on;
# `_lusolve!` solves with a `SparseLU` in place for a dense right-hand side and `_lusolve`
# into a new sparse solution for a sparse one.
#
# Sections, in order:
# - Shared helpers: sorted rows and permutations
# - Triangular solve with a sparse right-hand side
# - The interface for orderings
# - The factorization
# - The solver, and `sparselu`
# - Rows peeled from the end, and repeated ones
# - The order of the diagonal blocks
# - Numeric factorization, a column at a time
# - Refactorization
# - Solves with the factorization
# - Determinant


# ---- Shared helpers: sorted rows and permutations ----

# Sort the row indices of every column of `A` in place. Insertion sort costs the square of
# the length of each column that is out of order; transposing twice costs O(nnz + m + n)
# and a copy of the matrix. Sort in place when the columns out of order are short, as are
# those of the many small blocks of a reducible matrix.
function _sortrows!(A::SparseMatrixCSC)
    rv = getrowval(A)
    nz = getnzval(A)
    work = 0
    @inbounds for j in axes(A, 2)
        r = nzrange(A, j)
        for k in first(r):(last(r) - 1)
            if rv[k] > rv[k + 1]
                work += length(r)^2
                break
            end
        end
        work > 4 * (nnz(A) + size(A, 1) + size(A, 2)) && return _transposesort!(A)
    end
    work == 0 && return A
    @inbounds for j in axes(A, 2)
        r = nzrange(A, j)
        for t in (first(r) + 1):last(r)
            i = rv[t]
            v = nz[t]
            u = t - 1
            while u >= first(r) && rv[u] > i
                rv[u + 1] = rv[u]
                nz[u + 1] = nz[u]
                u -= 1
            end
            rv[u + 1] = i
            nz[u + 1] = v
        end
    end
    return A
end

function _transposesort!(A::SparseMatrixCSC{Tv,Ti}) where {Tv,Ti}
    X = SparseMatrixCSC{Tv,Ti}(size(A, 2), size(A, 1), ones(Ti, size(A, 1) + 1), Ti[], Tv[])
    halfperm!(X, A, axes(A, 2))
    halfperm!(A, X, axes(X, 2))
    return A
end

# whether `perm` is a permutation of 1:n; `mark` is work space
function _isperm!(mark::Vector{Int}, perm::Vector{Int}, n::Int)
    length(perm) == n || return false
    fill!(resize!(mark, n), 0)
    @inbounds for k in 1:n
        i = perm[k]
        1 <= i <= n && mark[i] == 0 || return false
        mark[i] = 1
    end
    return true
end


# ---- Triangular solve with a sparse right-hand side ----

# X = T \ B for the lower or upper triangle T of the square `A`, with a unit diagonal
# when `unit`; entries of `A` outside that triangle are ignored. A column of X can be
# nonzero only at the vertices reachable from those of the column of B in the graph of T, found
# by depth-first search; reverse postorder is a topological order, so the columns of T
# are applied in that order, to a dense vector touched at those positions only (Gilbert
# and Peierls, Lemma 1). After a pass over the columns that locates the diagonal, each
# column of B costs its arithmetic plus the sort of its pattern.
function _sptrisolve(A::SparseMatrixCSCOrView, lower::Bool, unit::Bool,
                     B::SparseMatrixCSCOrView, ::Type{T}, ::Type{Ti}) where {T,Ti}
    require_one_based_indexing(A, B)
    n = checksquare(A)
    size(B, 1) == n ||
        throw(DimensionMismatch(lazy"the matrix has $n rows, but the right-hand side has $(size(B, 1))"))
    # When every diagonal entry is stored at the edge of its column, first in a lower
    # triangle and last in an upper one, the strict triangle of column j is found from the
    # column pointers alone, Ap[j]+1:Ap[j+1]-1 or Ap[j]:Ap[j+1]-2. This takes one pass in
    # order over the pointers instead of a search per column and two work vectors.
    if !unit && A isa AbstractSparseMatrixCSC && _diagonalatedge(A, lower)
        Ap = getcolptr(A)
        return lower ? _sptrisolve(A, Ap, 1, Ap, 1, -1, lower, unit, B, T, Ti) :
                       _sptrisolve(A, Ap, 0, Ap, 1, -2, lower, unit, B, T, Ti)
    end
    Ai = getrowval(A)
    Ax = getnzval(A)
    # the strict triangle of column j is Ai[from[j]:to[j]]; a stored diagonal is next to
    # it, before a lower triangle and after an upper one
    from = Vector{Int}(undef, n)
    to = Vector{Int}(undef, n)
    @inbounds for j in 1:n
        r = getnzrange(A, j)
        d = searchsortedfirst(Ai, j, first(r), last(r), Forward)
        stored = d <= last(r) && Ai[d] == j
        if !unit && (!stored || _iszero(Ax[d]))
            throw(LinearAlgebra.SingularException(j))
        end
        if lower
            from[j] = stored ? d + 1 : d
            to[j] = last(r)
        else
            from[j] = first(r)
            to[j] = d - 1
        end
    end
    return _sptrisolve(A, from, 0, to, 0, 0, lower, unit, B, T, Ti)
end

# The solve once the strict triangle of column j is known to be
# Ai[F[j] + fo : Tp[j + ts] + tof].
function _sptrisolve(A::SparseMatrixCSCOrView, F::AbstractVector, fo::Int, Tp::AbstractVector, ts::Int, tof::Int,
                     lower::Bool, unit::Bool, B::SparseMatrixCSCOrView, ::Type{T}, ::Type{Ti}) where {T,Ti}
    n = size(A, 2)
    Ai = getrowval(A)
    Ax = getnzval(A)
    Bi = getrowval(B)
    Bx = getnzval(B)
    k = size(B, 2)
    x = zeros(T, n)
    mark = zeros(Int, n)
    # the search stack grows up from the start of `order` and the reverse postorder down
    # from its end; a vertex is in at most one of them, so they never meet
    order = Vector{Int}(undef, n)
    pos = Vector{Int}(undef, n)
    Xp = Vector{Ti}(undef, k + 1)
    Xi = Ti[]
    Xx = T[]
    @inbounds for c in 1:k
        Xp[c] = _solutionptr(Ti, length(Xi))
        top = n + 1
        for idx in getnzrange(B, c)
            i = Int(Bi[idx])
            x[i] = Bx[idx]
            mark[i] == c && continue
            mark[i] = c
            head = 1
            order[1] = i
            pos[1] = Int(F[i]) + fo
            while head > 0
                j = order[head]
                p = pos[head]
                stop = Int(Tp[j + ts]) + tof
                descended = false
                while p <= stop
                    r = Int(Ai[p])
                    p += 1
                    if mark[r] != c
                        mark[r] = c
                        pos[head] = p
                        head += 1
                        order[head] = r
                        pos[head] = Int(F[r]) + fo
                        descended = true
                        break
                    end
                end
                if !descended
                    head -= 1
                    top -= 1
                    order[top] = j
                end
            end
        end
        for t in top:n
            j = order[t]
            jfrom = Int(F[j]) + fo
            jto = Int(Tp[j + ts]) + tof
            xj = unit ? x[j] : Ax[lower ? jfrom - 1 : jto + 1] \ x[j]
            x[j] = xj
            for p in jfrom:jto
                x[Ai[p]] -= Ax[p] * xj
            end
        end
        reach = view(order, top:n)
        sort!(reach)
        # exact zeros are dropped, as on every other route of `\`
        for j in reach
            xj = x[j]
            if !_iszero(xj)
                push!(Xi, j)
                push!(Xx, xj)
            end
            x[j] = zero(T)
        end
    end
    Xp[k + 1] = _solutionptr(Ti, length(Xi))
    return SparseMatrixCSC{T,Ti}(n, k, Xp, Xi, Xx)
end

# whether the diagonal of every column is stored first (`lower`) or last in it; throws
# for a zero diagonal entry at the edge, as the search would
function _diagonalatedge(A::AbstractSparseMatrixCSC, lower::Bool)
    Ap = getcolptr(A)
    Ai = getrowval(A)
    Ax = getnzval(A)
    @inbounds for j in 1:size(A, 2)
        lo = Int(Ap[j])
        hi = Int(Ap[j + 1]) - 1
        lo <= hi || return false
        d = lower ? lo : hi
        Ai[d] == j || return false
        _iszero(Ax[d]) && throw(LinearAlgebra.SingularException(j))
    end
    return true
end


# ---- The interface for orderings ----

# The interface for orderings, through which SuiteSparse.jl gives AMD and COLAMD, and
# `minimumdegree.jl` the orderings of SparseArrays itself

"""
    SparseArrays.SparseOrdering

Supertype of the fill-reducing orderings that sparse solvers written in Julia take, such as
[`SparseArrays.sparselu`](@ref), which orders each of its diagonal blocks. An ordering
subtypes [`SparseArrays.SymmetricOrdering`](@ref) or [`SparseArrays.ColumnOrdering`](@ref),
and defines [`SparseArrays.ordering_permute!`](@ref); its fields can hold options. A solver
that takes an ordering from its caller takes it as the keyword `ordering`, as `sparselu` and
`lu(A; alg = SparseArrays.GenericSparseLU())` do.

!!! warning "Experimental"
    The interface for orderings is new in Julia 1.15 and may still change.

See [Adding an ordering](@ref man-sparse-orderings).
"""
abstract type SparseOrdering end

"""
    SparseArrays.SymmetricOrdering <: SparseArrays.SparseOrdering

Supertype of the orderings of a square pattern `B` that order the symmetric pattern of
`B + Bᵀ`, such as AMD. The rows are permuted with the columns, so they suit a
factorization whose pivots stay on the diagonal. Such an ordering is given the pattern of
`B`, which need not be symmetric, and forms that of `B + Bᵀ` itself where it needs to.

!!! warning "Experimental"
    The interface for orderings is new in Julia 1.15 and may still change.
"""
abstract type SymmetricOrdering <: SparseOrdering end

"""
    SparseArrays.ColumnOrdering <: SparseArrays.SparseOrdering

Supertype of the orderings of the columns of a pattern, square or rectangular, for a
factorization that pivots on rows freely, such as an LU factorization with partial pivoting
or a QR factorization. COLAMD is one.

!!! warning "Experimental"
    The interface for orderings is new in Julia 1.15 and may still change.
"""
abstract type ColumnOrdering <: SparseOrdering end

"""
    SparseArrays.ordering_permute!(perm::Vector{Int}, ord::SparseArrays.SparseOrdering,
                                   colptr::Vector{Int}, rowval::Vector{Int})
    SparseArrays.ordering_permute!(perm::Vector{Int}, ord::SparseArrays.ColumnOrdering,
                                   colptr::Vector{Int}, rowval::Vector{Int}, m::Int)

Write to `perm` the order in which `ord` takes the `n = length(perm)` columns of a pattern,
that of a matrix or of a block of one: column `perm[k]` comes `k`-th. `colptr`, of length
`n + 1`, and `rowval` hold the pattern as a `SparseMatrixCSC` does, with the rows of each
column in any order and without duplicates. The diagonal may or may not be present, and the
pattern need not be symmetric. A method may overwrite and resize `colptr` and `rowval`, which
are not read again.

With four arguments the pattern is square, n×n. With five it is m×n, its rows in `1:m`, which
a [`SparseArrays.ColumnOrdering`](@ref) orders. A provider defines the four-argument method;
for a tall pattern the five-argument form falls back to it on the pattern padded with empty
columns to `m` columns, which it drops from `perm`, and for any other pattern it calls it as
it is. A provider that orders a rectangular pattern directly also defines the five-argument
method.

A [`SparseArrays.SymmetricOrdering`](@ref) orders the pattern of `B + Bᵀ`, where `B` is the
pattern given, and the rows are taken in the order of the columns.

Return `false` if the ordering failed, and the solver keeps the natural order, without an
error. Otherwise return, for a symmetric ordering, the number of entries that it predicts
below the diagonal of the Cholesky factor of the ordered `B + Bᵀ`, as an integer, or
`missing` if it predicts none. A column ordering returns `missing`. Any other value,
`true` too, is an `ArgumentError`, except that `nothing` is still read as `false` for now:
it will become an error, since a method that ends in a bare `return` returns it by mistake.

There is no method for an ordering that defines none: a solver that is given one throws a
`MethodError`.

!!! warning "Experimental"
    The interface for orderings is new in Julia 1.15 and may still change.
"""
function ordering_permute! end

# A column ordering of an m×n pattern through the square form. A wide pattern is already an
# n×n one whose last rows are empty. A tall one gains m - n empty columns, which the ordering
# places anywhere among the others, so dropping them leaves the order of the columns given.
function ordering_permute!(perm::Vector{Int}, ord::ColumnOrdering, colptr::Vector{Int},
                           rowval::Vector{Int}, m::Int)
    n = length(perm)
    m >= 0 || throw(ArgumentError(lazy"a pattern cannot have $m rows"))
    length(colptr) == n + 1 ||
        throw(DimensionMismatch(lazy"a pattern of $n columns needs `colptr` of length $(n + 1), got $(length(colptr))"))
    m <= n && return ordering_permute!(perm, ord, colptr, rowval)
    stop = colptr[n + 1]
    resize!(colptr, m + 1)
    @inbounds for j in (n + 2):(m + 1)
        colptr[j] = stop
    end
    result = ordering_permute!(resize!(perm, m), ord, colptr, rowval)
    if ordering_failed(result)
        resize!(perm, n)
    else
        filter!(<=(n), perm)
    end
    return result
end

"""
    SparseArrays.default_ordering(::Type{SparseArrays.SymmetricOrdering})
    SparseArrays.default_ordering(::Type{SparseArrays.ColumnOrdering})

The ordering of each kind that a solver written in Julia takes when its caller names none:
AMD and COLAMD once SuiteSparse.jl is loaded, and otherwise the minimum degree orderings
that SparseArrays has itself, so that there is always one of each kind. `:amd` and
`:colamd`, as the keyword `ordering`, name the default ordering of a kind, whichever
package gives it. Only SparseArrays and SuiteSparse.jl add methods to this function, so
that loading another package does not change what a solver computes by default.

!!! warning "Experimental"
    The interface for orderings is new in Julia 1.15 and may still change.
"""
default_ordering(::Type{Kind}) where {Kind<:SparseOrdering} = builtin_ordering(Kind)


# ---- The factorization ----

# What a `SparseLU` keeps, besides its factors, permutations and blocks, to factorize another
# matrix with `lu!`: the pattern `colptr`, `rowval` of the matrix `A` that was analyzed, as
# `A` stored it, which tells whether another matrix has it; the pivot tolerance `blocktol`
# of each diagonal block, none for a matrix whose blocks all have one column; the column
# `structural` of `A` that the matching left unmatched, or 0; the `tol` and the
# `ordering` that the caller named, `nothing` and `:auto` for none, by which a matrix of
# another pattern is ordered and factorized; and whether the caller gave the order of the
# columns itself, as `q`, which belongs to that pattern. Nothing writes it, and a new one
# replaces it.
struct LUSymbolic{Ti<:Integer}
    colptr::Vector{Ti}
    rowval::Vector{Ti}
    blocktol::Vector{Float64}
    structural::Int
    tol::Union{Float64,Nothing}
    ordering::Symbol
    given::Bool
end

function LUSymbolic{Ti}(A::AbstractSparseMatrixCSC, blocktol::Vector{Float64}, structural::Int,
                        tol::Union{Float64,Nothing}, ordering, given::Bool = false) where {Ti}
    colptr = getcolptr(A)
    stored = Int(colptr[size(A, 2) + 1]) - 1
    return LUSymbolic{Ti}(Vector{Ti}(colptr), Vector{Ti}(view(getrowval(A), 1:stored)), blocktol,
                          structural, tol, ordering isa Symbol ? ordering : :auto, given)
end

"""
    SparseArrays.SparseLU{Tv,Ti} <: LinearAlgebra.Factorization{Tv}

The LU factorization of a square sparse matrix that [`SparseArrays.sparselu`](@ref)
computes. For `F = SparseArrays.sparselu(A)`,

| Property | Description                                  |
|:-------- |:-------------------------------------------- |
| `F.L`    | unit lower triangular factor                 |
| `F.U`    | upper triangular factor                      |
| `F.p`    | row permutation                              |
| `F.q`    | column permutation                           |

satisfy `F.L * F.U ≈ A[F.p, F.q]`, where `A[F.p, F.q]` is block upper triangular and `F.L`
is block diagonal. `F.L`, `F.p` and `F.q` are the arrays of the factorization itself, not
copies, and a solve reads them without checking them again: do not change them, and `copy`
one to modify it. `F.U` is assembled anew each time it is read.

`lu!(F, A)` factorizes another matrix of the size of `F` in `F`, in the element and index
types of `F`, to which the entries of `A` are converted. Where `A` stores the pattern of the
matrix that `F` was computed from, `F` keeps its block triangular form, the order of its
columns and its pivots, and only the values of its factors are computed, in their arrays. A
pivot is kept while it passes the pivot test of [`SparseArrays.sparselu`](@ref) against
the other candidates of its column; where one fails, the pivots of its block and of the
later ones are chosen again, by that test, with the pivot that `F` had in the place of the
diagonal entry. A matrix of another pattern is ordered and factorized anew, as is any
matrix with `reuse_symbolic = false`, a named `ordering` or an order of the columns `q`,
and one whose new pivots fill the factors well beyond those that `F` has, unless the
caller named the order of the columns. The `tol` and the `ordering` that a call of `lu` or
`lu!` names are those of the later calls of `lu!` that name none; a `q` belongs to one
pattern. A matrix of another size throws a `DimensionMismatch`.

If `lu!` throws, `F` is as it was where the error is found before the arithmetic: for
another size, a keyword, an entry that does not convert, a structurally singular matrix,
and any failure of a matrix that is ordered anew. Otherwise the factors were being
overwritten, and `F` is a factorization for which `issuccess(F)` is `false` and with which
a solve throws: after a `SingularException`, the one that `check = false` returns.

`copy(F)` is a factorization that one task can solve with and pass to `lu!` while another
uses `F`. It copies the values of the factors, and shares with `F` the other arrays,
which neither a solve nor `lu!` writes.

`F \\ B`, `F' \\ B` and `transpose(F) \\ B` solve with `A`, its adjoint and its transpose,
and return a sparse solution when `B` is sparse. `ldiv!(F, B)` solves in place for a dense
`B`, and `ldiv!(x, F, b; workspace)` with the workspace that
[`SparseArrays.sparse_workspace`](@ref)`(F)` returns solves without allocating. `det(F)`,
`logdet(F)` and `logabsdet(F)` are those of `A`. A factorization of a singular matrix, which
`lu(A; alg = SparseArrays.GenericSparseLU(), check = false)` returns, has a zero on the
diagonal of `U`: `issuccess(F)` is `false`, its determinant is zero, and a solve with it
throws a `SingularException`.
"""
mutable struct SparseLU{Tv,Ti<:Integer} <: SparseFactorization{Tv,Ti}
    # unit lower triangular and block diagonal, with the diagonal stored
    lower::SparseMatrixCSC{Tv,Ti}
    # block upper triangular: the U factors of the diagonal blocks, and above them the
    # entries of A[p, q]
    upper::SparseMatrixCSC{Tv,Ti}
    p::Vector{Ti}
    q::Vector{Ti}
    pinv::Vector{Ti}
    # block b is the rows and columns blockptr[b]:blockptr[b+1]-1, and blockof inverts that
    blockptr::Vector{Ti}
    blockof::Vector{Ti}
    # the same boundaries with every run of 1×1 blocks merged into one triangular block,
    # which a solve with a dense right-hand side sweeps in one pass
    solveptr::Vector{Ti}
    # the blocks that the solution in block b feeds are graphadj[graphptr[b]:graphptr[b+1]-1]
    graphptr::Vector{Ti}
    graphadj::Vector{Ti}
    # the first column of U whose pivot is zero, 0 for a nonsingular matrix, or
    # `LU_INCOMPLETE` while `lu!` overwrites the factors
    info::Int
    # what `lu!` keeps of the matrix that was analyzed
    symbolic::LUSymbolic{Ti}
end

# `info` of a factorization whose factors `lu!` began to overwrite and did not finish: the
# arithmetic of the elements threw, or the task was interrupted
const LU_INCOMPLETE = -1

Base.size(F::SparseLU) = size(getfield(F, :lower))

LinearAlgebra.issuccess(F::SparseLU; allowsingular::Bool = false) =
    (info = getfield(F, :info)) == 0 || (allowsingular && info > 0)

# a solve divides by every pivot, so it needs a nonsingular factorization, as a dense one does;
# it names the column of `A` with the zero pivot, as `sparselu` does
_checknonsingular(F::SparseLU) = (info = checkcomplete(F)) == 0 ||
    throw(LinearAlgebra.SingularException(Int(getfield(F, :q)[info])))

# `info` of a factorization whose factors are all computed; one that `lu!` left unfinished throws
checkcomplete(F::SparseLU) = (info = getfield(F, :info)) == LU_INCOMPLETE ? throw_incomplete(F) : info

@noinline throw_incomplete(F::SparseLU) =
    throw(ArgumentError(lazy"this $(typeof(F)) holds no factorization: a call of `lu!` on it threw, or was interrupted, while it computed the factors. Call `lu!` on it again, or compute a new factorization with `lu`."))

# every array that `F` holds, the index arrays and those that `lu!` keeps too: a solve handed
# one of them as its output throws rather than overwrite, say, the permutation that it reads
function LinearAlgebra.aliasparts(F::SparseLU)
    symbolic = getfield(F, :symbolic)
    return (LinearAlgebra.aliasparts(getfield(F, :lower))..., LinearAlgebra.aliasparts(getfield(F, :upper))...,
            getfield(F, :p), getfield(F, :q), getfield(F, :pinv), getfield(F, :blockptr),
            getfield(F, :blockof), getfield(F, :solveptr), getfield(F, :graphptr), getfield(F, :graphadj),
            symbolic.colptr, symbolic.rowval, symbolic.blocktol)
end

# the factorization in a wider eltype, with which `F \ B` solves for a `B` of that eltype
LinearAlgebra.Factorization{T}(F::SparseLU{T}) where {T} = F

function LinearAlgebra.Factorization{T}(F::SparseLU{<:Any,Ti}) where {T,Ti}
    return SparseLU{T,Ti}(convert(SparseMatrixCSC{T,Ti}, getfield(F, :lower)),
        convert(SparseMatrixCSC{T,Ti}, getfield(F, :upper)), getfield(F, :p), getfield(F, :q),
        getfield(F, :pinv), getfield(F, :blockptr), getfield(F, :blockof), getfield(F, :solveptr),
        getfield(F, :graphptr), getfield(F, :graphadj), getfield(F, :info), getfield(F, :symbolic))
end

# A copy that `lu!` and a solve can use while another task uses `F`. `lu!` writes the values
# of the factors, which are copied. It writes no other array of `F`: where it chooses other
# pivots it gives `F` new arrays. So the copy shares the patterns of the factors, the
# permutations and the block structure with `F`.
function Base.copy(F::SparseLU{Tv,Ti}) where {Tv,Ti}
    lower = getfield(F, :lower)
    upper = getfield(F, :upper)
    n = size(lower, 1)
    return SparseLU{Tv,Ti}(
        SparseMatrixCSC{Tv,Ti}(n, n, getcolptr(lower), getrowval(lower), copy(getnzval(lower))),
        SparseMatrixCSC{Tv,Ti}(n, n, getcolptr(upper), getrowval(upper), copy(getnzval(upper))),
        getfield(F, :p), getfield(F, :q), getfield(F, :pinv), getfield(F, :blockptr),
        getfield(F, :blockof), getfield(F, :solveptr), getfield(F, :graphptr),
        getfield(F, :graphadj), getfield(F, :info), getfield(F, :symbolic))
end

function Base.getproperty(F::SparseLU{Tv,Ti}, s::Symbol) where {Tv,Ti}
    if s === :L
        return getfield(F, :lower)
    elseif s === :U
        return _upperfactor(F)
    end
    return getfield(F, s)
end

Base.propertynames(F::SparseLU, private::Bool = false) =
    private ? (:L, :U, fieldnames(SparseLU)...) : (:L, :U, :p, :q)

function Base.show(io::IO, mime::MIME"text/plain", F::SparseLU)
    summary(io, F)
    nb = length(getfield(F, :blockptr)) - 1
    print(io, " of a ", size(F, 1), "×", size(F, 2), " matrix with ", nb,
          nb == 1 ? " diagonal block" : " diagonal blocks")
    print(io, "\nL factor:\n")
    show(io, mime, F.L)
    print(io, "\nU factor:\n")
    show(io, mime, F.U)
end

# U with its off-diagonal blocks factored: the stored blocks, solved with L
function _upperfactor(F::SparseLU{Tv,Ti}) where {Tv,Ti}
    upper = getfield(F, :upper)
    blockptr = getfield(F, :blockptr)
    blockof = getfield(F, :blockof)
    n = size(upper, 2)
    Ui = getrowval(upper)
    Ux = getnzval(upper)
    # split each column at the first row of its block; both parts fit `Ti`, as `upper` does
    Dp = Vector{Ti}(undef, n + 1)
    Op = Vector{Ti}(undef, n + 1)
    Di = Ti[]; Dx = Tv[]; Oi = Ti[]; Ox = Tv[]
    @inbounds for j in 1:n
        Dp[j] = length(Di) + 1
        Op[j] = length(Oi) + 1
        lo = blockptr[blockof[j]]
        for k in nzrange(upper, j)
            if Ui[k] < lo
                push!(Oi, Ui[k]); push!(Ox, Ux[k])
            else
                push!(Di, Ui[k]); push!(Dx, Ux[k])
            end
        end
    end
    Dp[n + 1] = length(Di) + 1
    Op[n + 1] = length(Oi) + 1
    D = SparseMatrixCSC{Tv,Ti}(n, n, Dp, Di, Dx)
    isempty(Oi) && return D
    off = SparseMatrixCSC{Tv,Ti}(n, n, Op, Oi, Ox)
    return D + _sptrisolve(getfield(F, :lower), true, true, off, Tv, Ti)
end


# ---- The solver, and `sparselu` ----

"""
    SparseArrays.sparselu(A; tol, ordering = :auto, prune = true) -> F::SparseArrays.SparseLU

Compute the LU factorization of the square sparse matrix `A` in Julia, for any concrete
element type with division. `F.L * F.U ≈ A[F.p, F.q]`; see [`SparseArrays.SparseLU`](@ref).
`A` is a sparse matrix or a view of whole columns of one; copy an adjoint, a transpose or a
`Symmetric` or `Hermitian` wrapper with `sparse` first, or call `lu`, which takes them.

`A` is permuted to block upper triangular form by [`btfperm`](@ref), and only the diagonal
blocks are factored. Each block is ordered to reduce fill, then factored a column at a time
by the left-looking algorithm of Gilbert and Peierls [^GilbertPeierls1988], in time
proportional to the arithmetic, with the pruning of Eisenstat and Liu [^EisenstatLiu1993].

Keywords:

* `tol`: the diagonal entry is the pivot when it is at least `tol` times the largest
  candidate in its column; `tol = 1` is partial pivoting. By default it is 0.001 for a
  block that a `SparseArrays.SymmetricOrdering` such as AMD orders, which assumes pivots
  on the diagonal, when the pattern of the block is nearly symmetric (at least 60% of its
  entries off the diagonal have a transpose), and 0.1 otherwise.
* `ordering`: the column ordering of each block: `:amd`, `:colamd`, `:natural`, or `:auto`,
  the default, which chooses AMD or COLAMD for each block, and orders a block again with
  COLAMD when its factors hold well over the entries that AMD predicted. AMD and COLAMD are
  SuiteSparse's, the `SparseArrays.default_ordering` of each kind once SuiteSparse.jl
  is loaded; without it they are the minimum degree orderings of SparseArrays itself. It
  may also be a `SparseArrays.SymmetricOrdering` or a `SparseArrays.ColumnOrdering`, applied
  as AMD or COLAMD is to the pattern of a block. `:auto` leaves a block of fewer than 16
  columns in its natural order; an ordering that is named, by a symbol or an object, is
  taken for every block of more than one column. Either way the rows follow the columns,
  keeping the diagonal that `btfperm` matched.
* `prune`: `false` turns pruning off, which changes the work and the rounding, not the
  factorization.

A function is not an ordering, and throws an `ArgumentError`. One that returns the order of
the columns of a pattern is wrapped in a [`SparseArrays.ColumnOrdering`](@ref) by two
definitions, and is then called for each block, with the pattern of the block as a
`SparseMatrixCSC` stores it:

```julia
struct ByFunction{F} <: SparseArrays.ColumnOrdering; order::F; end
SparseArrays.ordering_permute!(perm::Vector{Int}, ord::ByFunction, colptr::Vector{Int},
                               rowval::Vector{Int}) = (perm .= ord.order(colptr, rowval); missing)

fewest_first(colptr, rowval) = sortperm(diff(colptr))
F = SparseArrays.sparselu(A; ordering = ByFunction(fewest_first))
```

Throws a `SingularException` when `A` is structurally or numerically singular, and an
`ArgumentError` when its factors would hold more entries than the index type of `A` counts.

[^GilbertPeierls1988]: J. R. Gilbert and T. Peierls, "Sparse partial pivoting in time proportional to arithmetic operations", SIAM Journal on Scientific and Statistical Computing 9(5), 1988, pp. 862-874. [doi:10.1137/0909058](https://doi.org/10.1137/0909058)

[^EisenstatLiu1993]: S. C. Eisenstat and J. W. H. Liu, "Exploiting structural symmetry in a sparse partial pivoting code", SIAM Journal on Scientific Computing 14(1), 1993, pp. 253-257. [doi:10.1137/0914015](https://doi.org/10.1137/0914015)

# Examples
```jldoctest
julia> A = sparse([2.0 0.0 1.0; 4.0 1.0 0.0; 0.0 0.0 5.0]);

julia> F = SparseArrays.sparselu(A);

julia> F.L * F.U == A[F.p, F.q]
true

julia> F \\ sparsevec([3], [10.0], 3)
3-element SparseVector{Float64, Int64} with 3 stored entries:
  [1]  =  -1.0
  [2]  =  4.0
  [3]  =  2.0
```
"""
sparselu(A::AbstractSparseMatrixCSC; tol::Union{Real,Nothing} = nothing,
         ordering = :auto, prune::Bool = true) =
    _checkedsparselu(A, tol, ordering, prune, true)

sparselu(A::SparseMatrixCSCView; tol::Union{Real,Nothing} = nothing,
         ordering = :auto, prune::Bool = true) =
    sparselu(SparseMatrixCSC(A); tol, ordering, prune)

# `sparselu(A)` with its keywords checked; with `check = false`, a singular `A` gives a
# factorization with a zero pivot instead of a `SingularException`
function _checkedsparselu(A::AbstractSparseMatrixCSC, tol::Union{Real,Nothing}, ordering, prune::Bool, check::Bool)
    require_one_based_indexing(A)
    checksquare(A)
    checksparselukeywords(tol, ordering)
    return _sparselu(A, tol === nothing ? nothing : Float64(tol), ordering, prune, check)
end

function checksparselukeywords(tol::Union{Real,Nothing}, ordering)
    tol === nothing || 0 <= tol <= 1 ||
        throw(ArgumentError(lazy"the pivot tolerance must be in [0, 1], got $tol"))
    check_ordering_keyword(ordering, SparseOrdering)
    return nothing
end

"""
    SparseArrays.GenericSparseLU()

SparseArrays' solver of `lu`, written in Julia for a square matrix of any concrete element
type with division, and the default solver of `lu` for a matrix that no other solver takes,
such as one of `BigFloat`, of dual numbers or with `Int16` indices, also wrapped in
`Symmetric` or `Hermitian`. `lu(A; alg = SparseArrays.GenericSparseLU())` returns the
[`SparseArrays.SparseLU`](@ref) that [`SparseArrays.sparselu`](@ref)`(A)` does, and takes its
keywords and `check`, `allowsingular` and `q`. With `check = false` or `allowsingular = true`,
a singular matrix gives a factorization with a zero on the diagonal of `U` rather than an
error; a structurally singular one is then factored as one block, ordered to reduce fill as a
block is, and fails even where rounding leaves its pivots nonzero. A rectangular matrix
throws a `DimensionMismatch`; `qr` factorizes one. `lu!(F, A)` factorizes another matrix in
`F`, with these keywords and `reuse_symbolic`, and for a matrix with the pattern of the one
that `F` was computed from computes the values of the factors alone.

`q` is the order of the columns, a permutation of `1:size(A, 2)`: column `q[k]` is the `k`-th
to be factorized, and `F.q == q`. The matrix is then factorized as one block, without the
block triangular form and without a fill-reducing ordering, which `q` stands for, so it is
given with the default `ordering` only. In each column the diagonal entry of `A` is the pivot
when it is at least `tol` times the largest candidate, 0.1 by default. UMFPACK, the solver
of `lu` for a `Float64` or `ComplexF64` matrix once SuiteSparse.jl is loaded, starts from
`q` and may return another order.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.

# Examples
```jldoctest
julia> A = sparse([2//1 0 1; 4 1 0; 0 0 5]);

julia> F = lu(A; alg = SparseArrays.GenericSparseLU());

julia> F.L * F.U == A[F.p, F.q]
true
```
"""
struct GenericSparseLU <: SparseSolver end

sparse_matrixtype(::typeof(lu), ::GenericSparseLU, ::Type{MT}) where {MT<:SparseMatrixCSC} =
    isconcretetype(eltype(MT)) ? anycsctype(MT) : nothing
refactorizetype(::SparseLU, ::Type{MT}) where {MT} = anycsctype(MT)

function sparse_factorize(f::typeof(lu), alg::GenericSparseLU, A::AbstractSparseMatrixCSC; check::Bool = true,
                          allowsingular::Bool = false, tol::Union{Real,Nothing} = nothing,
                          ordering = :auto, prune::Bool = true, q = nothing, kws...)
    isempty(kws) || throw_solver_keywords(f, alg, kws, (:check, :allowsingular, :tol, :ordering, :prune, :q))
    m, n = size(A)
    m == n || throw(DimensionMismatch(lazy"`GenericSparseLU` factorizes a square matrix, not a $m×$n one; `qr` factorizes a rectangular one"))
    # `allowsingular` makes a singular matrix a success, so `check` throws for none
    q === nothing || return orderedsparselu(A, q, tol, ordering, prune, check && !allowsingular)
    check && !allowsingular && return sparselu(A; tol, ordering, prune)
    return _checkedsparselu(A, tol, ordering, prune, false)
end

# The factorization of `A` with its columns in the order `q` that the caller gives `lu`: one
# block, with no block triangular form and no fill-reducing ordering, so that `F.q == q`.
# The rows start in the order of the columns, so that the entry that the pivot test prefers
# in a column is the diagonal entry of `A`, at the tolerance of a block that no symmetric
# ordering orders. Without a block triangular form nothing has matched the columns to rows,
# so a maximum matching tells a structurally singular matrix, which fails as in `_sparselu`.
function orderedsparselu(A::AbstractSparseMatrixCSC{TvA,Ti}, q, tol::Union{Real,Nothing}, ordering,
                         prune::Bool, check::Bool) where {TvA,Ti}
    require_one_based_indexing(A)
    n = checksquare(A)
    # `q` is given with the default `ordering` only, so no other value of the keyword passes
    order = given_factor_order(q, ordering, n, :q)
    checksparselukeywords(tol, ordering)
    refuse_repeated_rows(A)
    Tv = typeof(oneunit(TvA) / oneunit(TvA))
    structural = something(findfirst(iszero, _maxmatching(A)[2]), 0)
    check && structural != 0 && throw(LinearAlgebra.SingularException(structural))
    rowpos = invperm(order)
    bp = n == 0 ? [1] : [1, n + 1]
    S = GPState{Tv,Ti}(n, n, nnz(A))
    crow, cval = _columnbuffers(A)
    named = tol === nothing ? nothing : Float64(tol)
    btol = fill(named === nothing ? _TOL_OTHER : named, length(bp) - 1)
    _gplu!(S, A, rowpos, bp, 1, [0], btol, prune, order, crow, cval, check)
    lower, upper, pinv = _gpfinish!(S)
    p = Vector{Ti}(undef, n)
    @inbounds for i in 1:n
        p[pinv[i]] = order[i]
    end
    return _sparselu(lower, upper, p, convert(Vector{Ti}, order), bp,
                     LUSymbolic{Ti}(A, btol, structural, named, :auto, true))
end

# A structurally singular matrix, which has no block triangular form, throws before any
# arithmetic, naming a column that the matching leaves unmatched. With `check = false` it is
# factored as one block, ordered as a block is, and fails at that column whatever its pivots
# round to, so a solve names it too. Another singular matrix fails at its first zero pivot:
# with `check = false` it keeps the zero, and otherwise it throws, naming its column of `A`,
# as a solve does.
function _sparselu(A::AbstractSparseMatrixCSC{TvA,Ti}, tol::Union{Float64,Nothing}, ordering::O,
                   prune::Bool, check::Bool = true) where {TvA,Ti,O}
    n = size(A, 2)
    Tv = typeof(oneunit(TvA) / oneunit(TvA))
    p, q, k = _peelrows(A)
    # the column of A that the matching leaves unmatched, if any
    structural = 0
    if k == 0
        # a permuted triangular matrix is its own U factor, in n blocks of one
        upper = convert(SparseMatrixCSC{Tv,Ti}, permute(A, p, q))
        Ux = getnzval(upper)
        @inbounds for j in 1:n
            check && _iszero(Ux[last(nzrange(upper, j))]) && throw(LinearAlgebra.SingularException(q[j]))
        end
        lower = SparseMatrixCSC{Tv,Ti}(n, n, Vector{Ti}(1:(n + 1)), Vector{Ti}(1:n), ones(Tv, n))
        bp = collect(1:(n + 1))
        pfinal = convert(Vector{Ti}, p)
        btol = Float64[]
    else
        if 2 * (n - k) >= n
            # most of A peels into blocks of one: find the blocks of the core alone
            pc, qc, bpc, _, _, _, _, colmatch = _btfperm(A[p[1:k], q[1:k]])
            unmatched = findfirst(iszero, colmatch)
            if unmatched !== nothing
                structural = Int(q[unmatched])
                check && throw(LinearAlgebra.SingularException(structural))
                p, q, bp = collect(1:n), collect(1:n), [1, n + 1]
            else
                p[1:k] = p[pc]
                q[1:k] = q[qc]
                bp = append!(bpc, (k + 2):(n + 1))
            end
        else
            p, q, bp, _, _, _, _, colmatch = _btfperm(A)
            unmatched = findfirst(iszero, colmatch)
            if unmatched !== nothing
                structural = unmatched
                check && throw(LinearAlgebra.SingularException(structural))
                p, q, bp = collect(1:n), collect(1:n), [1, n + 1]
            end
        end
        limit = zeros(Int, length(bp) - 1)
        rowpos = Vector{Int}(undef, n)
        @inbounds for t in 1:n
            rowpos[p[t]] = t
        end
        tolamd, tolother = tol === nothing ? (_TOL_AMD, _TOL_OTHER) : (tol, tol)
        btol = fill(tolother, length(bp) - 1)
        # L and U start with room for the entries AMD predicts in its blocks, and U for the
        # entries of A above the diagonal blocks too
        predicted = ordering === :natural ? 0 :
            _orderblocks!(limit, p, q, rowpos, btol, A, bp, ordering, tolamd, tolother)
        above = _aboveblocks(A, q, rowpos, bp)
        S = GPState{Tv,Ti}(n, n, n + (predicted == 0 ? nnz(A) - above : predicted), n + above + predicted)
        crow, cval = _columnbuffers(A)
        first = 1
        while true
            blown = _gplu!(S, A, rowpos, bp, first, limit, btol, prune, q, crow, cval, check)
            blown == 0 && break
            # AMD's prediction failed for this block: its pivots left the diagonal
            _orderblocks!(limit, p, q, rowpos, btol, A, bp, :colamd, tolamd, tolother, blown:blown)
            first = blown
        end
        lower, upper, pinv = _gpfinish!(S)
        pfinal = Vector{Ti}(undef, n)
        @inbounds for i in 1:n
            pfinal[pinv[i]] = p[i]
        end
    end
    return _sparselu(lower, upper, pfinal, convert(Vector{Ti}, q), bp,
                     LUSymbolic{Ti}(A, btol, structural, tol, ordering))
end

# the factorization object, from the factors, the permutations and the block boundaries
#
# Every array of the object is in the index type `Ti` of the factors. Its largest entries,
# n + 1 in `blockptr` and `solveptr` and the number of block edges plus one in `graphptr`,
# are at most the column pointers of `lower` and `upper` end with, which fit.
#
# A structurally singular matrix fails at the position of its unmatched column
# `symbolic.structural` in `q`, which rounding can leave with a nonzero pivot; another fails
# at its first zero pivot.
function _sparselu(lower::SparseMatrixCSC{Tv,Ti}, upper::SparseMatrixCSC{Tv,Ti}, p::Vector{Ti},
                   q::Vector{Ti}, bp::Vector{Int}, symbolic::LUSymbolic{Ti}) where {Tv,Ti}
    n = size(upper, 2)
    Ui = getrowval(upper)
    rowpos = Vector{Ti}(undef, n)
    @inbounds for t in 1:n
        rowpos[p[t]] = t
    end
    nb = length(bp) - 1
    blockof = Vector{Ti}(undef, n)
    solveptr = Ti[1]
    @inbounds for b in 1:nb
        lo = bp[b]
        hi = bp[b + 1] - 1
        for j in lo:hi
            blockof[j] = b
        end
        # a block of one extends a run of them; anything else ends the run before it
        if hi > lo
            solveptr[end] == lo || push!(solveptr, lo)
            push!(solveptr, hi + 1)
        elseif b == nb
            push!(solveptr, hi + 1)
        end
    end
    # the block graph: an edge from a block to each block with a row in its columns
    graphptr = Vector{Ti}(undef, nb + 1)
    # room for an edge per block, as many as the other arrays of the object hold
    graphadj = sizehint!(Ti[], nb)
    seen = zeros(Int, nb)
    @inbounds for b in 1:nb
        graphptr[b] = length(graphadj) + 1
        lo = bp[b]
        for j in lo:(bp[b + 1] - 1)
            for k in nzrange(upper, j)
                i = Ui[k]
                i < lo || break
                a = blockof[i]
                if seen[a] != b
                    seen[a] = b
                    push!(graphadj, a)
                end
            end
        end
    end
    graphptr[nb + 1] = length(graphadj) + 1
    return SparseLU{Tv,Ti}(lower, upper, p, q, rowpos, convert(Vector{Ti}, bp), blockof,
                           solveptr, graphptr, graphadj, failedcolumn(upper, q, symbolic.structural),
                           symbolic)
end

# The column of U at which a factorization failed, or 0: the position in `q` of the column
# `structural` of the matrix that the matching left unmatched, or else the first column
# whose pivot, its last entry in U, is zero.
function failedcolumn(upper::SparseMatrixCSC, q::Vector, structural::Int)
    structural == 0 || return findfirst(==(structural), q)::Int
    Ux = getnzval(upper)
    @inbounds for j in axes(upper, 2)
        _iszero(Ux[last(nzrange(upper, j))]) && return j
    end
    return 0
end


# ---- Rows peeled from the end, and repeated ones ----

# Throw if a column of `A` stores a row twice, as a matrix from the `SparseMatrixCSC`
# constructor can. Such an entry has no one value: a product adds the two, and the column loop
# of the factorization would keep the last. An ordering, moreover, is promised a pattern
# without repeated rows. Rows in any other order are fine. O(nnz + m), through marks.
function checkdistinctrows(A::AbstractSparseMatrixCSC)
    rv = getrowval(A)
    mark = zeros(Int, size(A, 1))
    for j in axes(A, 2), k in nzrange(A, j)
        i = rv[k]
        mark[i] == j && throw_repeatedrow(A, i, j)
        mark[i] = j
    end
    return nothing
end

@noinline throw_repeatedrow(A, i, j) =
    throw(ArgumentError(lazy"cannot factorize a $(typeof(A)) whose column $j stores row $i twice; `sparse(I, J, V)` builds a matrix that adds repeated entries"))

# Peel the rows of the square `A` from the end. A row with a single entry left is the last
# row of what remains, with the column of that entry the last column; removing that column
# may leave other rows with a single entry. Returns `p`, `q` and `k`: A[p, q] is block upper
# triangular, with the core A[p[1:k], q[1:k]] first, its rows and columns in increasing
# order, and blocks of one after it. `k == 0` exactly when `A` is a permuted upper
# triangular matrix with a zero-free diagonal. The column of the entry left in row i is the
# xor of the columns left in it, so only the column pattern is read: O(nnz + n).
#
# This is the first pass over the pattern of a matrix to factorize, so it is also where a
# column that stores a row twice throws: see `checkdistinctrows`. The rows of a column are
# distinct when they increase, as those of a valid matrix do, which the pass tells for free.
function _peelrows(A::AbstractSparseMatrixCSC)
    n = size(A, 2)
    rv = getrowval(A)
    count = zeros(Int, n)
    acc = zeros(Int, n)
    increasing = true
    @inbounds for j in 1:n
        prev = zero(eltype(rv))
        for t in nzrange(A, j)
            i = rv[t]
            increasing &= prev < i
            prev = i
            count[i] += 1
            acc[i] ⊻= j
        end
    end
    increasing || checkdistinctrows(A)
    queue = Int[]
    @inbounds for i in 1:n
        count[i] == 1 && push!(queue, i)
    end
    isempty(queue) && return collect(1:n), collect(1:n), n
    p = Vector{Int}(undef, n)
    q = Vector{Int}(undef, n)
    peeled = falses(n)    # the columns peeled
    k = n
    head = 1
    @inbounds while head <= length(queue)
        i = queue[head]
        head += 1
        count[i] == 1 || continue
        j = acc[i]
        peeled[j] = true
        p[k] = i
        q[k] = j
        k -= 1
        for t in nzrange(A, j)
            r = rv[t]
            count[r] -= 1
            acc[r] ⊻= j
            count[r] == 1 && push!(queue, r)
        end
        count[i] = -1   # peeled, where a row left has a count of 0 or more
    end
    k == 0 && return p, q, 0
    # the core, in increasing order
    s = t = 0
    @inbounds for i in 1:n
        count[i] == -1 || (p[s += 1] = i)
        peeled[i] || (q[t += 1] = i)
    end
    return p, q, k
end

# Row and column permutations that make `A` upper triangular with a zero-free diagonal, or
# `nothing` when there are none.
function _triangularorder(A::AbstractSparseMatrixCSC)
    p, q, k = _peelrows(A)
    return k == 0 ? (p, q) : nothing
end

# the number of entries of A[p, q] above its diagonal blocks, which go to U as they are
function _aboveblocks(A::AbstractSparseMatrixCSC, q::Vector{Int}, rowpos::Vector{Int}, bp::Vector{Int})
    rv = getrowval(A)
    above = 0
    @inbounds for b in 1:(length(bp) - 1), c in bp[b]:(bp[b + 1] - 1), k in nzrange(A, q[c])
        above += rowpos[rv[k]] < bp[b]
    end
    return above
end


# ---- The order of the diagonal blocks ----

# `:auto` factors a block smaller than this in its natural order: it cannot fill in much.
# An ordering that the caller names is taken for a block of any size, as it is for a matrix
# of any size by the factorizations that order a whole matrix.
const _ORDERING_MIN_BLOCK = 16

# `:auto` orders a block with AMD when at least this fraction of its columns have a
# diagonal entry that the pivot test accepts, or at least this fraction of the entries off
# its diagonal have a transpose, and with COLAMD otherwise. A nearly symmetric pattern, as
# of a circuit, suits AMD even when its diagonal is weak, and is what the smaller pivot
# tolerance of a block that AMD orders asks for.
const _ORDERING_DIAGONAL = 0.85

const _ORDERING_SYMMETRY = 0.6

# `:auto` gives up on the AMD ordering of a block, and orders it with COLAMD instead, once
# its factors hold this many times the entries that AMD predicted
const _AMD_FILL_LIMIT = 1.5

# The default pivot tolerance of a block. AMD orders a block for pivots on its diagonal, so a
# block it orders whose pattern is nearly symmetric keeps a diagonal pivot down to a small
# fraction of the largest candidate, which keeps the fill near the prediction; any other
# block takes the diagonal only when it is close to the largest. A block that AMD orders
# because its diagonal is strong, but whose pattern is not symmetric, is one of those: there
# the small tolerance lets the entries grow by a factor of 1e6 and more, and loses that many
# digits of the solution, for little less fill.
const _TOL_AMD = 0.001

const _TOL_OTHER = 0.1

# the tolerance of the test, for `:auto`, of how many diagonal entries are strong
_diagtesttol(tolamd::Float64, tolother::Float64) = tolother

# Reorder the columns of every large diagonal block of A[p, q], whose blocks are
# bp[b]:bp[b+1]-1, to reduce the fill of its factorization: with COLAMD, which orders
# the columns for any row pivoting, or with AMD on the pattern of the block plus its
# transpose, which suits pivots that stay on the diagonal; `:auto` takes AMD for a block
# where most of the diagonal entries pass the pivot test with tolerance `tol` before any
# elimination, or whose pattern is nearly symmetric. The rows are moved with their columns,
# which keeps the matched diagonal. `btol` receives the pivot tolerance of each block:
# `tolamd` for a block that AMD, or another symmetric ordering, orders and whose pattern is
# nearly symmetric, and `tolother` for any other.
# A block whose ordering fails keeps its natural order. Only `blocks` are reordered.
# `:amd` and `:colamd` are the default symmetric and column orderings, and an ordering
# object is applied as they are.
#
# AMD predicts the fill of a factorization whose pivots stay on the diagonal. For a block
# that `:auto` gives to AMD, `limit` receives the number of entries of its factors past
# which that prediction has failed, and the block is to be ordered again, with COLAMD.
function _orderblocks!(limit::Vector{Int}, p::Vector{Int}, q::Vector{Int}, rowpos::Vector{Int},
                       btol::Vector{Float64}, A::AbstractSparseMatrixCSC, bp::Vector{Int},
                       ordering::O, tolamd::Float64, tolother::Float64,
                       blocks::AbstractUnitRange{Int} = 1:(length(bp) - 1)) where {O}
    testtol = _diagtesttol(tolamd, tolother)
    sym, col = _blockorderings(ordering)
    predicted = 0
    rv = getrowval(A)
    nz = getnzval(A)
    ptr = Int[]
    ind = Int[]
    perm = Int[]
    tptr = Int[]
    tind = Int[]
    @inbounds for b in blocks
        lo = bp[b]
        hi = bp[b + 1] - 1
        nblk = hi - lo + 1
        limit[b] = 0
        btol[b] = tolother
        nblk >= (ordering === :auto ? _ORDERING_MIN_BLOCK : 2) || continue
        # the pattern of the block, and its columns with a strong diagonal
        resize!(ptr, nblk + 1)
        empty!(ind)
        sizehint!(ind, sum(c -> length(nzrange(A, q[c])), lo:hi))
        strong = 0
        for c in lo:hi
            ptr[c - lo + 1] = length(ind) + 1
            r = nzrange(A, q[c])
            isempty(r) && continue
            amax = adiag = abs(zero(eltype(nz)))
            for k in r
                t = rowpos[rv[k]]
                t >= lo || continue
                push!(ind, t - lo + 1)
                a = abs(nz[k])
                a > amax && (amax = a)
                t == c && (adiag = a)
            end
            strong += _acceptable(adiag, amax, testtol)
        end
        ptr[nblk + 1] = length(ind) + 1
        usesym = ordering === :amd || ordering isa SymmetricOrdering ||
            (ordering === :auto && strong >= _ORDERING_DIAGONAL * nblk)
        # The symmetry of the pattern decides the ordering of `:auto` when the diagonal did
        # not, and the tolerance of a block that a symmetric ordering takes, unless the caller
        # gave one tolerance for every block. It is read before the ordering, which may
        # overwrite the pattern.
        needed = (ordering === :auto && !usesym) || (usesym && sym !== nothing && tolamd != tolother)
        symmetric = needed && _patternsymmetry(ptr, ind, nblk, tptr, tind, perm) >= _ORDERING_SYMMETRY
        usesym |= ordering === :auto && symmetric
        if !usesym
            col === nothing && continue
            _blockorder!(perm, col, ptr, ind, nblk, tptr) === false && continue
        else
            sym === nothing && continue
            below = _blockorder!(perm, sym, ptr, ind, nblk, tptr)
            below === false && continue
            symmetric && (btol[b] = tolamd)
            if below !== missing
                # L and U each hold the predicted entries below the diagonal, and a diagonal,
                # counted in floating point so that a large prediction cannot overflow
                lnz = Float64(below) + nblk
                predicted += Int(min(lnz, typemax(Int) / 4))
                if ordering === :auto
                    limit[b] = ceil(Int, min(_AMD_FILL_LIMIT * 2lnz, typemax(Int) / 2))
                end
            end
        end
        _permuteblock!(p, q, rowpos, perm, ptr, lo, hi)
    end
    # the entries AMD predicts in each of L and U of the blocks it ordered
    return predicted
end

# Throws unless `ordering`, the keyword of a factorization, names an ordering that it takes:
# one of the symbols of the kind `Kind` or an ordering of that kind. `Kind` is
# `SparseOrdering` for a factorization that takes both kinds, as `sparselu` does: an
# ordering is of one of the two, and a `SparseOrdering` of neither has no pattern that it
# could be handed. The error names the type of any other value and not the value, which
# may be as long as the permutation that a caller means for `perm` or `q`, and tells the
# caller who passes a function to wrap it in an ordering.
#
# `:amd` and `:colamd` name the `default_ordering` of a kind, whichever package gives it.
function check_ordering_keyword(ordering, ::Type{Kind}) where {Kind<:SparseOrdering}
    ordering isa Symbol && ordering in ordering_symbols(Kind) && return nothing
    ordering isa Kind && ordering isa Union{SymmetricOrdering,ColumnOrdering} && return nothing
    throw_ordering_keyword(ordering, Kind)
end

ordering_symbols(::Type{SparseOrdering}) = (:auto, :colamd, :amd, :natural)
ordering_symbols(::Type{SymmetricOrdering}) = (:auto, :amd, :natural)
ordering_symbols(::Type{ColumnOrdering}) = (:auto, :colamd, :natural)

@noinline function throw_ordering_keyword(ordering, ::Type{Kind}) where {Kind<:SparseOrdering}
    symbols = join(map(s -> string(':', s), collect(ordering_symbols(Kind))), ", ")
    kinds = Kind === SparseOrdering ? ", a `SparseArrays.SymmetricOrdering` or a `SparseArrays.ColumnOrdering`" :
        string(" or a `SparseArrays.", nameof(Kind), "`")
    # a function orders columns: it is wrapped in a `ColumnOrdering` where one is taken
    wrapper = Kind === SymmetricOrdering ? "SymmetricOrdering" : "ColumnOrdering"
    throw(ArgumentError(LazyString("the ordering must be one of ", symbols, kinds, ", got ",
        ordering_keyword_given(ordering, wrapper))))
end

ordering_keyword_given(ordering::Symbol, wrapper::String) = LazyString(":", ordering)

ordering_keyword_given(ordering::AbstractVector, wrapper::String) =
    LazyString("a ", typeof(ordering), ": a permutation is not an ordering, and a factorization that takes one takes it as `perm` or `q`")

ordering_keyword_given(ordering::Function, wrapper::String) =
    LazyString("a function: wrap it in a `SparseArrays.", wrapper, "`, a type with a method of `SparseArrays.ordering_permute!`, as the docstring of `SparseArrays.sparselu` shows")

ordering_keyword_given(ordering, wrapper::String) = LazyString("a ", typeof(ordering))

# the symmetric and column orderings that `ordering` takes, `nothing` for none
_blockorderings(::Symbol) = (default_ordering(SymmetricOrdering), default_ordering(ColumnOrdering))

_blockorderings(ord::SymmetricOrdering) = (ord, nothing)
_blockorderings(ord::ColumnOrdering) = (nothing, ord)
_blockorderings(::Any) = (nothing, nothing)

# Order a block of `nblk` columns with `ord`, from its pattern `ptr`, `ind`, into `perm`, and
# return what `ordering_permute!` does, `false` where it failed. `mark` is work space.
function _blockorder!(perm::Vector{Int}, ord::SparseOrdering, ptr::Vector{Int}, ind::Vector{Int},
                      nblk::Int, mark::Vector{Int})
    result = ordering_permute!(resize!(perm, nblk), ord, ptr, ind)
    return check_ordering_result(result, ord, perm, nblk, mark, "block") ? result : false
end

# Whether `ordering_permute!` reports with `result` that the ordering failed, as `false`
# does. `nothing` still does too, because the SuiteSparse.jl that Julia ships returns it,
# and is to become an error: a method that ends in a bare `return` returns it by mistake.
ordering_failed(result) = result === false || result === nothing

# Whether `ordering_permute!` with `ord`, which returned `result`, ordered the `n` columns of
# a "block" or a "matrix": `false` where it reports a failure, and the caller keeps the
# natural order. Throws for a `result` that it may not return, `true` among them, and where
# it did not write a permutation of the columns in `perm`. `mark` is work space.
function check_ordering_result(result, ord::SparseOrdering, perm::Vector{Int}, n::Int,
                               mark::Vector{Int}, ordered::String)
    ordering_failed(result) && return false
    (result isa Integer && !(result isa Bool)) || result === missing ||
        throw(ArgumentError(LazyString("`ordering_permute!` with a ", nameof(typeof(ord)),
            " must return an integer, `missing`, or `false` where the ordering failed, got ",
            result === true ? "`true`" : LazyString("a ", typeof(result)))))
    _isperm!(mark, perm, n) ||
        throw(ArgumentError(lazy"`ordering_permute!` with a $(nameof(typeof(ord))) must write a permutation of 1:$n for a $ordered of $n columns"))
    return true
end

# The fraction of the entries off the diagonal of a block whose transpose is also an entry,
# from its pattern `ptr`, `ind`, in O(nnz). `tptr`, `tind` and `mark` are work space.
function _patternsymmetry(ptr::Vector{Int}, ind::Vector{Int}, n::Int, tptr::Vector{Int},
                          tind::Vector{Int}, mark::Vector{Int})
    nz = ptr[n + 1] - 1
    # the pattern by rows: tptr[i] is the start of row i in `tind`, which holds its columns
    fill!(resize!(tptr, n + 1), 0)
    @inbounds for k in 1:nz
        tptr[ind[k] + 1] += 1
    end
    tptr[1] = 1
    @inbounds for i in 1:n
        tptr[i + 1] += tptr[i]
    end
    resize!(tind, nz)
    @inbounds for j in 1:n, k in ptr[j]:(ptr[j + 1] - 1)
        i = ind[k]
        tind[tptr[i]] = j
        tptr[i] += 1
    end
    # tptr[i] is now the end of row i plus one; row i starts where row i-1 ends
    fill!(resize!(mark, n), 0)
    off = 0
    matched = 0
    @inbounds for j in 1:n
        for k in ptr[j]:(ptr[j + 1] - 1)
            mark[ind[k]] = j
            off += ind[k] != j
        end
        # an entry (j, c) of row j, off the diagonal, has its transpose (c, j) in column j
        for k in (j == 1 ? 1 : tptr[j - 1]):(tptr[j] - 1)
            c = tind[k]
            matched += c != j && mark[c] == j
        end
    end
    return off == 0 ? 1.0 : matched / off
end

# Reorder the columns lo:hi of A[p, q] by `perm`, moving each row with its
# column. `ptr` is work space.
function _permuteblock!(p::Vector{Int}, q::Vector{Int}, rowpos::Vector{Int}, perm::Vector{Int},
                        ptr::Vector{Int}, lo::Int, hi::Int)
    nblk = hi - lo + 1
    resize!(ptr, max(length(ptr), nblk))
    @inbounds for t in 1:nblk
        ptr[t] = q[lo + perm[t] - 1]
        perm[t] = p[lo + perm[t] - 1]
    end
    copyto!(q, lo, ptr, 1, nblk)
    copyto!(p, lo, perm, 1, nblk)
    @inbounds for t in lo:hi
        rowpos[p[t]] = t
    end
    return nothing
end


# ---- Numeric factorization, a column at a time ----

# The arrays of a factorization in progress of a matrix with `m` rows and `n` columns: the
# columns of L and U built so far, the pivot position `pinv[i]` of each row (0 until it is
# a pivot), the pruned end `lend` of each column of L, and the work arrays of a column.
# The work arrays are `Int` whatever `Ti` is: in `Ti` they measured up to 2% slower for an
# `Int32` matrix, and they are freed with the state.
struct GPState{Tv,Ti}
    Lp::Vector{Ti}
    Li::Vector{Ti}
    Lx::Vector{Tv}
    Up::Vector{Ti}
    Ui::Vector{Ti}
    Ux::Vector{Tv}
    pinv::Vector{Int}
    lend::Vector{Int}
    pruned::BitVector
    mark::Vector{Int}
    x::Vector{Tv}
    order::Vector{Int}
    nodes::Vector{Int}
    pos::Vector{Int}
    cand::Vector{Int}
end

# `lnz` and `unz` are the entries that L and U are expected to hold: their arrays grow
# past them by doubling, each step a copy. Row indices and column pointers are of the index
# type `Ti` of the matrix, which holds m and n; `_checkfactorsize` keeps the pointers in it.
GPState{Tv,Ti}(m::Int, n::Int, nz::Int) where {Tv,Ti} = GPState{Tv,Ti}(m, n, nz + n, nz + n)

function GPState{Tv,Ti}(m::Int, n::Int, lnz::Int, unz::Int) where {Tv,Ti}
    Li = Ti[]; Lx = Tv[]; Ui = Ti[]; Ux = Tv[]
    sizehint!(Li, lnz); sizehint!(Lx, lnz)
    sizehint!(Ui, unz); sizehint!(Ux, unz)
    return GPState{Tv,Ti}(Vector{Ti}(undef, n + 1), Li, Lx, Vector{Ti}(undef, n + 1), Ui, Ux,
                       zeros(Int, m), zeros(Int, n), falses(n), zeros(Int, m), zeros(Tv, m),
                       Vector{Int}(undef, m), Vector{Int}(undef, m), Vector{Int}(undef, m),
                       Vector{Int}(undef, m))
end

# Factor the diagonal blocks `first` and later of the block upper triangular `B`, whose
# blocks are the rows and columns bp[b]:bp[b+1]-1, into `S`. Each block is factored a
# column at a time (Gilbert and Peierls): the pattern of column j of L and U is what a
# depth-first search of the graph of the earlier columns of L reaches from the entries
# of B[:, j], and solving in the reverse postorder of that search costs O(flops). Rows
# keep the numbering of B until `_gpfinish!`. Entries are never dropped on cancellation,
# which pruning relies on.
#
# Pruning (Eisenstat and Liu): once column k of L has a row t that became the pivot of a
# column j with u_kj stored, every later row of column k is also in column j of L, so
# the search reaches it through t. Column k is then reordered to have its pivotal rows
# first, and the search scans only those, up to lend[k]. A column is pruned once.
#
# Returns 0 when every block is factored. When the factors of a block b outgrow
# `limit[b]` (0 for no limit), the block is taken out of `S` again and b is returned: the
# caller reorders it and calls again with `first = b`.
#
# A column with no nonzero candidate for its pivot throws a `SingularException` when
# `check`. Otherwise it pivots on its largest candidate, or on the first row without a
# pivot when the column reaches none, stores that pivot even if it is zero in U, and
# leaves its column of L unscaled, as LAPACK does; a column past the last row of a wide
# matrix has no pivot. Rectangular matrices are factored as one block (`bp = [1, n + 1]`).
#
# Column j of B = A[p, q] is read from column q[j] of A, its rows renumbered by `rowpos`
# (the inverse of p) and sorted into `crow` and `cval`, so that B is never formed.
function _gplu!(S::GPState{Tv,Ti}, A::AbstractSparseMatrixCSC, rowpos::Vector{Int}, bp::Vector{Int},
                first::Int, limit::Vector{Int}, btol::Vector{Float64}, prune::Bool, q::Vector{Int},
                crow::Vector{Int}, cval::Vector, check::Bool) where {Tv,Ti}
    m = size(A, 1)
    Ai = getrowval(A)
    Ax = getnzval(A)
    Lp = S.Lp; Li = S.Li; Lx = S.Lx; Up = S.Up; Ui = S.Ui; Ux = S.Ux
    pinv = S.pinv; lend = S.lend; pruned = S.pruned; mark = S.mark; x = S.x
    order = S.order; nodes = S.nodes; pos = S.pos; cand = S.cand
    square = m == size(A, 2)
    @inbounds for b in first:(length(bp) - 1)
        lo = bp[b]
        hi = bp[b + 1] - 1
        tol = btol[b]
        if square && lo == hi
            # a block of one column: its entry in the block is the pivot, and the entries
            # above it go to U as they are, so the column needs no search and no sort
            j = lo
            _checkfactorsize(Ti, Li, Ui)
            Lp[j] = length(Li) + 1
            Up[j] = length(Ui) + 1
            pivot = zero(Tv)
            for idx in nzrange(A, Int(q[j]))
                i = rowpos[Ai[idx]]
                if i < lo
                    push!(Ui, pinv[i]); push!(Ux, Ax[idx])
                else
                    pivot = convert(Tv, Ax[idx])
                end
            end
            check && _iszero(pivot) && throw(LinearAlgebra.SingularException(q[j]))
            pinv[j] = j
            push!(Ui, j); push!(Ux, pivot)
            push!(Li, j); push!(Lx, one(Tv))
            lend[j] = length(Li)
            continue
        end
        nupper = 0      # entries of U in the block so far
        free = lo       # the rows of the block before it have pivots
        for j in lo:hi
            if limit[b] > 0 && j > lo && length(Li) - Lp[lo] + 1 + nupper > limit[b]
                resize!(Li, Lp[lo] - 1); resize!(Lx, Lp[lo] - 1)
                resize!(Ui, Up[lo] - 1); resize!(Ux, Up[lo] - 1)
                for i in lo:hi
                    pinv[i] = 0
                    mark[i] = 0
                    lend[i] = 0
                    pruned[i] = false
                end
                return b
            end
            _checkfactorsize(Ti, Li, Ui)
            Lp[j] = length(Li) + 1
            Up[j] = length(Ui) + 1
            top = m + 1
            ncand = 0
            cnt = _permutedcolumn!(crow, cval, A, Ai, Ax, rowpos, Int(q[j]))
            for t in 1:cnt
                i = crow[t]
                if i < lo
                    push!(Ui, pinv[i]); push!(Ux, cval[t])
                    continue
                end
                x[i] = cval[t]
                mark[i] == j && continue
                mark[i] = j
                if pinv[i] == 0
                    ncand += 1
                    cand[ncand] = i
                    continue
                end
                head = 1
                nodes[1] = i
                pos[1] = Lp[pinv[i]] + 1
                while head > 0
                    stop = lend[pinv[nodes[head]]]
                    p = pos[head]
                    descended = false
                    while p <= stop
                        r = Li[p]
                        p += 1
                        mark[r] == j && continue
                        mark[r] = j
                        if pinv[r] == 0
                            ncand += 1
                            cand[ncand] = r
                        else
                            pos[head] = p
                            head += 1
                            nodes[head] = r
                            pos[head] = Lp[pinv[r]] + 1
                            descended = true
                            break
                        end
                    end
                    if !descended
                        top -= 1
                        order[top] = nodes[head]
                        head -= 1
                    end
                end
            end
            ublock = length(Ui) + 1
            for t in top:m
                i = order[t]
                k = pinv[i]
                ukj = x[i]
                x[i] = zero(Tv)
                push!(Ui, k); push!(Ux, ukj)
                _iszero(ukj) && continue
                for p in (Lp[k] + 1):(Lp[k + 1] - 1)
                    x[Li[p]] -= Lx[p] * ukj
                end
            end
            if j > m
                nupper += length(Ui) - ublock + 1
                continue
            end
            # the pivot: the diagonal if it is within `tol` of the largest candidate
            if ncand == 0
                check && throw(LinearAlgebra.SingularException(q[j]))
                while pinv[free] != 0
                    free += 1
                end
                piv = free
                pivot = zero(Tv)
            else
                # the largest candidate, and of equal ones the first row, whatever order the
                # search found them in
                piv = cand[1]
                amax = abs(x[piv])
                for t in 2:ncand
                    i = cand[t]
                    a = abs(x[i])
                    if a > amax || (i < piv && a == amax)
                        amax = a
                        piv = i
                    end
                end
                if _iszero(amax)
                    check && throw(LinearAlgebra.SingularException(q[j]))
                elseif piv != j && pinv[j] == 0 && mark[j] == j
                    _acceptable(abs(x[j]), amax, tol) && (piv = j)
                end
                pivot = x[piv]
            end
            singular = _iszero(pivot)
            pinv[piv] = j
            push!(Ui, j); push!(Ux, pivot)
            push!(Li, piv); push!(Lx, one(Tv))
            for t in 1:ncand
                i = cand[t]
                if i != piv
                    push!(Li, i); push!(Lx, singular ? x[i] : x[i] / pivot)
                end
                x[i] = zero(Tv)
            end
            lend[j] = length(Li)
            nupper += length(Ui) - ublock + 1
            prune || continue
            for t in ublock:(length(Ui) - 1)
                k = Ui[t]
                pruned[k] && continue
                head = Lp[k] + 1
                tail = lend[k]
                symmetric = false
                for p in head:tail
                    if Li[p] == piv
                        symmetric = true
                        break
                    end
                end
                symmetric || continue
                while head <= tail
                    if pinv[Li[head]] != 0
                        head += 1
                    else
                        Li[head], Li[tail] = Li[tail], Li[head]
                        Lx[head], Lx[tail] = Lx[tail], Lx[head]
                        tail -= 1
                    end
                end
                lend[k] = tail
                pruned[k] = true
            end
        end
    end
    return 0
end

# whether an entry of magnitude `a` may be the pivot of a column whose largest is `amax`. A
# magnitude that is not a real number need not take a product with the tolerance, so it is
# only compared, which is partial pivoting, as LinearAlgebra's `lu` does.
@inline _acceptable(a, amax, tol::Float64) = !_iszero(a) && (tol == 1 ? a >= amax : a >= _threshold(tol, amax))

_threshold(tol::Float64, amax::Real) = tol * amax
_threshold(tol::Float64, amax) = amax

# column c of A with its rows renumbered by `rowpos`, sorted, in crow[1:cnt] and cval[1:cnt]
@inline function _permutedcolumn!(crow::Vector{Int}, cval::Vector, A::AbstractSparseMatrixCSC,
                                  Ai, Ax, rowpos::Vector{Int}, c::Int)
    cnt = 0
    @inbounds for idx in nzrange(A, c)
        cnt += 1
        crow[cnt] = rowpos[Ai[idx]]
        cval[cnt] = Ax[idx]
    end
    cnt <= SORT_RUN ? sortrun!(crow, cval, 1, cnt) : sortcolumn!(crow, cval, cnt)
    return cnt
end

# the length of the runs that `sortcolumn!` sorts by insertion before it merges them
const SORT_RUN = 16

# sort crow[lo:hi] and cval[lo:hi] by row, by insertion; the caller checks the bounds
@inline function sortrun!(crow::Vector{Int}, cval::Vector, lo::Int, hi::Int)
    @inbounds for t in (lo + 1):hi
        r = crow[t]
        v = cval[t]
        u = t - 1
        while u >= lo && crow[u] > r
            crow[u + 1] = crow[u]
            cval[u + 1] = cval[u]
            u -= 1
        end
        crow[u + 1] = r
        cval[u + 1] = v
    end
    return nothing
end

# Sort crow[1:cnt] and cval[1:cnt] by row, the rows being distinct: runs of `SORT_RUN` by
# insertion, then merged in pairs. `crow` and `cval` hold twice the longest column, and the
# left run of a pair is merged from their second halves. Two runs that are already in order
# are left as they are, so a column costs O(cnt log cnt) at most, and O(cnt) when it is
# sorted but for a few entries, as is a dense column whose rows an ordering moved little.
function sortcolumn!(crow::Vector{Int}, cval::Vector, cnt::Int)
    2cnt <= min(length(crow), length(cval)) || throw(BoundsError(crow, 2cnt))
    lo = 1
    while lo <= cnt
        hi = min(lo + SORT_RUN - 1, cnt)
        sortrun!(crow, cval, lo, hi)
        lo = hi + 1
    end
    width = SORT_RUN
    @inbounds while width < cnt
        lo = 1
        while lo + width <= cnt
            mid = lo + width - 1
            hi = min(mid + width, cnt)
            if crow[mid] > crow[mid + 1]
                copyto!(crow, cnt + 1, crow, lo, width)
                copyto!(cval, cnt + 1, cval, lo, width)
                a = cnt + 1
                stop = cnt + width
                b = mid + 1
                k = lo
                while a <= stop && b <= hi
                    if crow[b] < crow[a]
                        crow[k] = crow[b]
                        cval[k] = cval[b]
                        b += 1
                    else
                        crow[k] = crow[a]
                        cval[k] = cval[a]
                        a += 1
                    end
                    k += 1
                end
                # what is left of the right run is in place
                while a <= stop
                    crow[k] = crow[a]
                    cval[k] = cval[a]
                    a += 1
                    k += 1
                end
            end
            lo = hi + 1
        end
        width *= 2
    end
    return nothing
end

# whether the columns of L and U so far, and the next, can still start at an index of type Ti
@inline _checkfactorsize(::Type{Ti}, Li::Vector, Ui::Vector) where {Ti} =
    max(length(Li), length(Ui)) < typemax(Ti) || _throw_factor_overflow(Ti)

# The factors are indexed with the index type `Ti` of the matrix. A factorization whose
# factors, named `what` in the error, would hold more entries than `Ti` counts throws.
@noinline _throw_factor_overflow(Ti, what::String = "LU factors") =
    throw(ArgumentError(string("the ", what, " have more stored entries than the index type ",
        Ti, " of the matrix can count; convert the matrix to a wider index type, such as Int")))

# Close the columns of the finished factorization, number the rows of L by pivot position
# and sort the columns: the m×n matrices L (unit diagonal stored) and U with the entries of
# B above its diagonal blocks, and pinv. The rows of a tall matrix that have no pivot
# follow the others, in increasing order. L has a column for each column of B, empty past
# the last row of a wide B.
function _gpfinish!(S::GPState{Tv,Ti}) where {Tv,Ti}
    m = length(S.pinv)
    n = length(S.Up) - 1
    Lp = S.Lp; Li = S.Li; Up = S.Up; Ui = S.Ui; pinv = S.pinv
    _checkfactorsize(Ti, Li, Ui)
    Lp[n + 1] = length(Li) + 1
    Up[n + 1] = length(Ui) + 1
    k = min(m, n)
    @inbounds for i in 1:m
        if pinv[i] == 0
            k += 1
            pinv[i] = k
        end
    end
    @inbounds for p in eachindex(Li)
        Li[p] = pinv[Li[p]]
    end
    # the factors keep no more room than their entries need: the arrays grew by doubling or
    # from AMD's prediction, which can be well above the fill of an unsymmetric pattern, and
    # `sizehint!` copies an array only when much of its room is unused
    for v in (Li, S.Lx, Ui, S.Ux)
        sizehint!(v, length(v); shrink = true)
    end
    L = _sortrows!(SparseMatrixCSC{Tv,Ti}(m, n, Lp, Li, S.Lx))
    U = _sortrows!(SparseMatrixCSC{Tv,Ti}(m, n, Up, Ui, S.Ux))
    return L, U, pinv
end

# the work arrays of `_permutedcolumn!` for the columns of `A`: twice the longest column, the
# second half being the scratch space of its sort
function _columnbuffers(A::AbstractSparseMatrixCSC{Tv}) where {Tv}
    maxcol = 0
    @inbounds for j in axes(A, 2)
        maxcol = max(maxcol, length(nzrange(A, j)))
    end
    return Vector{Int}(undef, 2maxcol), Vector{Tv}(undef, 2maxcol)
end


# ---- Refactorization ----

# `lu!(F, A)`: the factorization of `A` in `F`, in the element and index types of `F`.
#
# Where `A` has the pattern of the matrix that `F` analyzed, and the call names no ordering,
# `F` keeps its block triangular form and the order of its columns, and `lu_values!` computes
# the values of the factors in place with the pivots that `F` has. A pivot is kept while it
# passes the test that chose it: it is at least the tolerance of its block times the largest
# candidate of its column. From the first block in which one fails, `lu_repivot!` factors the
# blocks as `sparselu` does, with the rows in the order that `F` had them, so the pivots that
# still pass are taken again, and gives `F` new arrays for its factors. Every pivot therefore
# passes the test of `sparselu`, with the pivot that `F` had in the place of the diagonal.
#
# A matrix of another pattern, or any matrix with `reuse_symbolic = false`, a named
# `ordering` or a `q`, is factorized as `sparselu` does, or as `lu` does with `q`, by
# `lu_analyze!`, with the `tol` and the `ordering` of the call, or else those that `F` was
# computed with, and `F` takes the arrays of that factorization. So is a matrix whose new
# pivots fill the factors well beyond those that `F` has.
#
# Everything that can be refused is checked before `F` is written: the size, the keywords,
# that the entries convert to the element type of `F`, and that the matrix is structurally
# nonsingular. While `lu_values!` overwrites the factors, `F` is marked as holding no
# factorization, so a solve with it throws if the arithmetic of the elements throws or the
# task is interrupted. A zero pivot does not stop the arithmetic: `F` becomes the failed
# factorization that `check = false` returns, and then, with `check`, the call throws.
function lu_refactorize!(F::SparseLU{Tv,Ti}, A::AbstractSparseMatrixCSC, tol::Union{Float64,Nothing},
                         ordering, prune::Bool, reuse_symbolic::Bool, check::Bool, q) where {Tv,Ti}
    n = size(F, 1)
    size(A) == (n, n) ||
        throw(DimensionMismatch(lazy"`lu!` factorizes a matrix of the size of the factorization, $n×$n, not a $(size(A, 1))×$(size(A, 2)) one; `lu` computes a new factorization"))
    # in the types of `F`: an entry that does not convert throws here
    B = A isa AbstractSparseMatrixCSC{Tv,Ti} ? A : convert(SparseMatrixCSC{Tv,Ti}, A)
    symbolic = getfield(F, :symbolic)
    reuse_symbolic && ordering === :auto && q === nothing && samepattern(B, symbolic) ||
        return lu_analyze!(F, B, tol, ordering, prune, check, q)
    structural = symbolic.structural
    check && structural != 0 && throw(LinearAlgebra.SingularException(structural))
    blocktol = symbolic.blocktol
    if tol !== nothing && tol !== symbolic.tol
        blocktol = fill(tol, length(blocktol))
        symbolic = LUSymbolic{Ti}(symbolic.colptr, symbolic.rowval, blocktol, structural, tol,
                                  symbolic.ordering, symbolic.given)
    end
    # the values of the matrix are read while those of the factors are written
    if Base.mightalias(getnzval(B), getnzval(getfield(F, :lower))) ||
       Base.mightalias(getnzval(B), getnzval(getfield(F, :upper)))
        B = SparseMatrixCSC{Tv,Ti}(n, n, Vector{Ti}(getcolptr(B)), Vector{Ti}(getrowval(B)), Vector{Tv}(getnzval(B)))
    end
    setfield!(F, :info, LU_INCOMPLETE)
    setfield!(F, :symbolic, symbolic)
    failed = lu_values!(F, B, blocktol, zeros(Tv, n))
    if failed == 0
        setfield!(F, :info, failedcolumn(getfield(F, :upper), getfield(F, :q), structural))
    elseif !lu_repivot!(F, B, failed, blocktol, prune)
        # the factors outgrew those that the order of the columns was chosen for
        lu_analyze!(F, B, tol, ordering, prune, false, nothing)
    end
    info = getfield(F, :info)
    check && info != 0 && throw(LinearAlgebra.SingularException(Int(getfield(F, :q)[info])))
    return F
end

# `F` with the factorization of `A` that `sparselu` computes, with the `tol` and the
# `ordering` of the call, or else those that `F` was computed with, or the one that `lu`
# computes with its columns in the order `q`. It throws before `F` changes.
function lu_analyze!(F::SparseLU{Tv,Ti}, A::AbstractSparseMatrixCSC{Tv,Ti}, tol::Union{Float64,Nothing},
                     ordering, prune::Bool, check::Bool, q) where {Tv,Ti}
    symbolic = getfield(F, :symbolic)
    named = tol === nothing ? symbolic.tol : tol
    G = q === nothing ?
        _sparselu(A, named, ordering === :auto ? symbolic.ordering : ordering, prune, check) :
        orderedsparselu(A, q, named, ordering, prune, check)
    return replacefields!(F, Factorization{Tv}(G)::SparseLU{Tv,Ti})
end

# whether `A` stores the pattern that was analyzed, entry for entry
function samepattern(A::AbstractSparseMatrixCSC, symbolic::LUSymbolic)
    colptr = getcolptr(A)
    colptr == symbolic.colptr || return false
    return view(getrowval(A), 1:(Int(colptr[end]) - 1)) == symbolic.rowval
end

# `F` with the contents of `G`, which is not used again
function replacefields!(F::SparseLU{Tv,Ti}, G::SparseLU{Tv,Ti}) where {Tv,Ti}
    setfield!(F, :info, LU_INCOMPLETE)
    setfield!(F, :lower, getfield(G, :lower))
    setfield!(F, :upper, getfield(G, :upper))
    setfield!(F, :p, getfield(G, :p))
    setfield!(F, :q, getfield(G, :q))
    setfield!(F, :pinv, getfield(G, :pinv))
    setfield!(F, :blockptr, getfield(G, :blockptr))
    setfield!(F, :blockof, getfield(G, :blockof))
    setfield!(F, :solveptr, getfield(G, :solveptr))
    setfield!(F, :graphptr, getfield(G, :graphptr))
    setfield!(F, :graphadj, getfield(G, :graphadj))
    setfield!(F, :symbolic, getfield(G, :symbolic))
    setfield!(F, :info, getfield(G, :info))
    return F
end

# Compute in place the values of the factors of `F` for the matrix `A`, which has the
# pattern that `F` analyzed, with the pivots of `F`. The patterns of L and U are those of
# any matrix with that pattern and those pivots, since no entry is dropped on cancellation,
# so column j is the left-looking column of `_gplu!` without its search: its entries are
# scattered into `x`, which is zero between columns, and the earlier columns of L of its
# block are applied in the order of the rows of its column of U, which increase and so are
# a topological order.
#
# Returns 0, or the first block with a pivot that fails the test of `_gplu!` against the
# largest candidate of its column, with tolerance `tol[b]`: that block and the later ones
# are then left half written, for `lu_repivot!`. A column whose candidates are all zero
# keeps its zero pivot and its column of L unscaled, as in `_gplu!` without `check`.
function lu_values!(F::SparseLU{Tv,Ti}, A::AbstractSparseMatrixCSC{Tv,Ti}, tol::Vector{Float64},
                    x::Vector{Tv}) where {Tv,Ti}
    lower = getfield(F, :lower)
    upper = getfield(F, :upper)
    Lp = getcolptr(lower); Li = getrowval(lower); Lx = getnzval(lower)
    Up = getcolptr(upper); Ui = getrowval(upper); Ux = getnzval(upper)
    q = getfield(F, :q)
    rowpos = getfield(F, :pinv)
    bp = getfield(F, :blockptr)
    Ai = getrowval(A)
    Ax = getnzval(A)
    n = size(lower, 1)
    nb = length(bp) - 1
    length(x) == n && size(A) == (n, n) && length(Ax) >= Int(getcolptr(A)[n + 1]) - 1 &&
        (length(tol) == nb || nb == n) ||
        throw(DimensionMismatch("the matrix, the work array and the tolerances do not have the size of the factorization"))
    @inbounds for b in 1:nb
        lo = Int(bp[b])
        hi = Int(bp[b + 1]) - 1
        # a block of one column has no candidate but its pivot
        tolb = lo == hi ? 1.0 : tol[b]
        for j in lo:hi
            for idx in nzrange(A, Int(q[j]))
                x[rowpos[Ai[idx]]] = Ax[idx]
            end
            diagonal = Int(Up[j + 1]) - 1
            for k in Int(Up[j]):(diagonal - 1)
                r = Int(Ui[k])
                ukj = x[r]
                x[r] = zero(Tv)
                Ux[k] = ukj
                # the entries above the block are those of the matrix
                (r < lo || _iszero(ukj)) && continue
                for t in (Int(Lp[r]) + 1):(Int(Lp[r + 1]) - 1)
                    x[Li[t]] -= Lx[t] * ukj
                end
            end
            pivot = x[j]
            x[j] = zero(Tv)
            below = (Int(Lp[j]) + 1):(Int(Lp[j + 1]) - 1)
            if !isempty(below)
                apivot = amax = abs(pivot)
                for t in below
                    a = abs(x[Li[t]])
                    a > amax && (amax = a)
                end
                if !_iszero(amax) && !_acceptable(apivot, amax, tolb)
                    for t in below
                        x[Li[t]] = zero(Tv)
                    end
                    return b
                end
            end
            Ux[diagonal] = pivot
            singular = _iszero(pivot)
            for t in below
                i = Li[t]
                Lx[t] = singular ? x[i] : x[i] / pivot
                x[i] = zero(Tv)
            end
        end
    end
    return 0
end

# Factor the diagonal blocks `first` and later of `A` again in `F`, choosing the pivots as
# `sparselu` does, after `lu_values!` computed the blocks before them. The rows keep the
# order that `F` has them in, so the pivot of `F` is the diagonal entry of its column, which
# the pivot test prefers. The factors are built in new arrays, which start as the columns of
# the earlier blocks, and `F` takes them, with its new row permutation, once they are
# complete.
#
# The columns keep an order that was chosen for the pivots that `F` had, and other pivots
# can fill the factors far beyond it. So where `:auto` chose that order, and not the caller
# with an `ordering` or a `q`, a block whose
# factors outgrow `_AMD_FILL_LIMIT` times those that `F` has stops the factorization, as a
# block that outgrows the prediction of AMD stops `sparselu`: `false` is returned, with the
# factors of `F` as `lu_values!` left them, for the caller to order the matrix anew.
function lu_repivot!(F::SparseLU{Tv,Ti}, A::AbstractSparseMatrixCSC{Tv,Ti}, first::Int,
                     tol::Vector{Float64}, prune::Bool) where {Tv,Ti}
    lower = getfield(F, :lower)
    upper = getfield(F, :upper)
    Lp = getcolptr(lower)
    Up = getcolptr(upper)
    Ui = getrowval(upper)
    n = size(lower, 1)
    bp = convert(Vector{Int}, getfield(F, :blockptr))
    q = convert(Vector{Int}, getfield(F, :q))
    rowpos = convert(Vector{Int}, getfield(F, :pinv))
    lo = bp[first]
    limit = zeros(Int, length(bp) - 1)
    symbolic = getfield(F, :symbolic)
    if symbolic.ordering === :auto && !symbolic.given
        @inbounds for b in first:(length(bp) - 1)
            blo = bp[b]
            bhi = bp[b + 1] - 1
            bhi > blo || continue
            # the entries of L and U in the block, without those of U above it
            entries = Int(Lp[bhi + 1]) - Int(Lp[blo])
            for j in blo:bhi, k in nzrange(upper, j)
                entries += Ui[k] >= blo
            end
            limit[b] = ceil(Int, min(_AMD_FILL_LIMIT * entries, typemax(Int) / 2))
        end
    end
    lkept = Int(Lp[lo]) - 1
    ukept = Int(Up[lo]) - 1
    S = GPState{Tv,Ti}(n, n, nnz(lower), nnz(upper))
    copyto!(S.Lp, 1, Lp, 1, lo - 1)
    copyto!(S.Up, 1, Up, 1, lo - 1)
    append!(S.Li, view(getrowval(lower), 1:lkept)); append!(S.Lx, view(getnzval(lower), 1:lkept))
    append!(S.Ui, view(getrowval(upper), 1:ukept)); append!(S.Ux, view(getnzval(upper), 1:ukept))
    # the rows of the earlier blocks have their pivots
    @inbounds for i in 1:(lo - 1)
        S.pinv[i] = i
    end
    crow, cval = _columnbuffers(A)
    _gplu!(S, A, rowpos, bp, first, limit, tol, prune, q, crow, cval, false) == 0 || return false
    newlower, newupper, pinv = _gpfinish!(S)
    p = getfield(F, :p)
    newp = Vector{Ti}(undef, n)
    @inbounds for i in 1:n
        newp[pinv[i]] = p[i]
    end
    replacefields!(F, _sparselu(newlower, newupper, newp, getfield(F, :q), bp, getfield(F, :symbolic)))
    return true
end

function sparse_refactorize!(f::typeof(lu), F::SparseLU, A::AbstractSparseMatrixCSC; check::Bool = true,
                             allowsingular::Bool = false, tol::Union{Real,Nothing} = nothing,
                             ordering = :auto, prune::Bool = true, q = nothing,
                             reuse_symbolic::Bool = true, kws...)
    isempty(kws) || throw_solver_keywords(lu!, GenericSparseLU(), kws,
                                          (:check, :allowsingular, :tol, :ordering, :prune, :q, :reuse_symbolic))
    checksparselukeywords(tol, ordering)
    return lu_refactorize!(F, A, tol === nothing ? nothing : Float64(tol), ordering, prune,
                           reuse_symbolic, check && !allowsingular, q)
end


# ---- Solves with the factorization ----

# Solve with the diagonal block lo:hi in place in `y`, and subtract its solution times
# the entries above the block: L forward, then the columns of the stored upper matrix
# backward, whose diagonal entry is the last of each column.
@inline function _blocksolve!(y::AbstractVector, lower::SparseMatrixCSC, upper::SparseMatrixCSC,
                              lo::Int, hi::Int)
    Li = getrowval(lower); Lx = getnzval(lower)
    Ui = getrowval(upper); Ux = getnzval(upper)
    @inbounds for j in lo:(hi - 1)
        yj = y[j]
        _iszero(yj) && continue
        r = nzrange(lower, j)
        for k in (first(r) + 1):last(r)
            y[Li[k]] -= Lx[k] * yj
        end
    end
    @inbounds for j in hi:-1:lo
        r = nzrange(upper, j)
        d = last(r)
        _iszero(y[j]) && continue
        yj = Ux[d] \ y[j]
        y[j] = yj
        for k in first(r):(d - 1)
            y[Ui[k]] -= Ux[k] * yj
        end
    end
    return y
end

function _lusolve!(b::AbstractVector, F::SparseLU, y::Vector)
    lower = getfield(F, :lower)
    upper = getfield(F, :upper)
    p = getfield(F, :p)
    q = getfield(F, :q)
    solveptr = getfield(F, :solveptr)
    @inbounds for t in eachindex(y)
        y[t] = b[p[t]]
    end
    @inbounds for blk in (length(solveptr) - 1):-1:1
        _blocksolve!(y, lower, upper, Int(solveptr[blk]), Int(solveptr[blk + 1]) - 1)
    end
    @inbounds for t in eachindex(y)
        b[q[t]] = y[t]
    end
    return b
end

# Solve op(A) x = b in place in `b`, for `op` `adjoint` or `transpose`, applied to each
# entry. With M = A[p, q], op(M) y = b[q] and x[p] = y. op(M) is block lower triangular, so
# the blocks are solved first to last: the stored upper matrix gives in column j the entries
# of row j of op(M) left of its diagonal, those of the earlier blocks, whose solution is
# final, and those of op(U) of the block, solved forward; op(L) is then solved backward.
function _lusolve!(b::AbstractVector, F::SparseLU, y::Vector, op::Op) where {Op}
    lower = getfield(F, :lower)
    upper = getfield(F, :upper)
    p = getfield(F, :p)
    q = getfield(F, :q)
    solveptr = getfield(F, :solveptr)
    Li = getrowval(lower); Lx = getnzval(lower)
    Ui = getrowval(upper); Ux = getnzval(upper)
    @inbounds for t in eachindex(y)
        y[t] = b[q[t]]
    end
    @inbounds for blk in 1:(length(solveptr) - 1)
        lo = Int(solveptr[blk])
        hi = Int(solveptr[blk + 1]) - 1
        for j in lo:hi
            r = nzrange(upper, j)
            d = last(r)
            yj = y[j]
            for k in first(r):(d - 1)
                yj -= op(Ux[k]) * y[Ui[k]]
            end
            y[j] = op(Ux[d]) \ yj
        end
        for j in (hi - 1):-1:lo
            yj = y[j]
            r = nzrange(lower, j)
            for k in (first(r) + 1):last(r)
                yj -= op(Lx[k]) * y[Li[k]]
            end
            y[j] = yj
        end
    end
    @inbounds for t in eachindex(y)
        b[p[t]] = y[t]
    end
    return b
end

# The workspace of a `SparseLU` holds the vector that a solve in the eltype of `F` permutes
# the right-hand side into; a solve in a wider eltype allocates its own.
sparse_workspace(F::SparseLU{Tv}) where {Tv} = ScratchWorkspace(Vector{Tv}(undef, size(F, 1)))

# Solve in place in `B`; `op` is `nothing` for F itself. The caller has checked that `F` is
# nonsingular and that `B` has its rows.
function _ldiv_lu!(F::SparseLU, B::StridedVecOrMat, op, workspace = nothing)
    y = _scratch(workspace, eltype(B), size(F, 1))
    for c in axes(B, 2)
        op === nothing ? _lusolve!(view(B, :, c), F, y) : _lusolve!(view(B, :, c), F, y, op)
    end
    return B
end

# A `SparseLU` is a `SparseFactorization`, which takes `\`, `/`, `ldiv!` and `rdiv!` from these.
# With a sparse right-hand side, `F` itself solves without making it dense; the adjoint and
# transpose take the solve of any factorization, a block of dense columns at a time.
# It solves in the eltype of `X` and `B`, which may be wider than that of `F`, as
# `sparse_ldiv_widens` declares.
function sparse_ldiv!(X::StridedVecOrMat{T}, F::SparseLU, B::StridedVecOrMat{T}, op::Op;
                      workspace::Union{Nothing,ScratchWorkspace} = nothing) where {T,Op}
    require_one_based_indexing(X, B)
    # `X` is solved in place once it holds `B`. A singular factorization, or an `X` or a `B`
    # of another size, throws before `X` is written.
    _checknonsingular(F)
    n = size(F, 1)
    size(B, 1) == n && size(X, 1) == n && size(X, 2) == size(B, 2) ||
        throw(DimensionMismatch(lazy"the factorization has $n rows, the right-hand side has size $(size(B)) and the output has size $(size(X))"))
    X === B || copyto!(X, B)
    return _ldiv_lu!(F, X, op === identity ? nothing : op, workspace)
end

sparse_ldiv(F::SparseLU, B::SparseMatrixCSC{S,Ti}, ::typeof(identity)) where {S,Ti} = _lusolve(F, B, S, Ti)
sparse_ldiv_widens(::SparseLU) = true

# X = F \ B for a sparse B. A block of the solution is nonzero when the column of B has
# an entry in it or a nonzero later block has entries in its rows, and it is then full,
# its diagonal block being irreducible. So the blocks to solve are those reachable in the
# block graph, and reverse postorder solves each after the blocks that feed it: the
# search of the triangular solve, a block at a time.
function _lusolve(F::SparseLU, B::SparseMatrixCSCOrView, ::Type{T}, ::Type{Ti}) where {T,Ti}
    require_one_based_indexing(B)
    _checknonsingular(F)
    n = size(F, 1)
    size(B, 1) == n ||
        throw(DimensionMismatch(lazy"the factorization has $n rows, but the right-hand side has $(size(B, 1))"))
    lower = getfield(F, :lower)
    upper = getfield(F, :upper)
    q = getfield(F, :q)
    pinv = getfield(F, :pinv)
    blockptr = getfield(F, :blockptr)
    blockof = getfield(F, :blockof)
    graphptr = getfield(F, :graphptr)
    graphadj = getfield(F, :graphadj)
    nb = length(blockptr) - 1
    Bi = getrowval(B)
    Bx = getnzval(B)
    k = size(B, 2)
    y = zeros(T, n)     # in the permuted numbering
    mark = zeros(Int, nb)
    # the search stack and the reverse postorder share `order`, as in `_sptrisolve`
    order = Vector{Int}(undef, nb)
    pos = Vector{Int}(undef, nb)
    # the rows and values of a column of the solution, and the order that sorts the rows
    rows = Int[]
    vals = T[]
    perm = Int[]
    z = T[]
    Xp = Vector{Ti}(undef, k + 1)
    Xi = Ti[]
    Xx = T[]
    @inbounds for c in 1:k
        Xp[c] = _solutionptr(Ti, length(Xi))
        top = nb + 1
        for idx in getnzrange(B, c)
            t = Int(pinv[Bi[idx]])
            y[t] = Bx[idx]
            blk = Int(blockof[t])
            mark[blk] == c && continue
            mark[blk] = c
            head = 1
            order[1] = blk
            pos[1] = Int(graphptr[blk])
            while head > 0
                blk = order[head]
                g = pos[head]
                stop = Int(graphptr[blk + 1]) - 1
                descended = false
                while g <= stop
                    a = Int(graphadj[g])
                    g += 1
                    if mark[a] != c
                        mark[a] = c
                        pos[head] = g
                        head += 1
                        order[head] = a
                        pos[head] = Int(graphptr[a])
                        descended = true
                        break
                    end
                end
                if !descended
                    head -= 1
                    top -= 1
                    order[top] = blk
                end
            end
        end
        empty!(rows)
        empty!(vals)
        for t in top:nb
            blk = order[t]
            lo = Int(blockptr[blk])
            hi = Int(blockptr[blk + 1]) - 1
            _blocksolve!(y, lower, upper, lo, hi)
            # exact zeros are dropped, as on every other route of `\`
            for j in lo:hi
                yj = y[j]
                if !_iszero(yj)
                    push!(rows, Int(q[j]))
                    push!(vals, yj)
                end
                y[j] = zero(T)
            end
        end
        if length(rows) <= n >> 6
            sortperm!(resize!(perm, length(rows)), rows)
            for t in perm
                push!(Xi, rows[t])
                push!(Xx, vals[t])
            end
        else
            # a large solution is sorted faster through a dense vector in its numbering
            isempty(z) && (z = zeros(T, n))
            for t in eachindex(rows)
                z[rows[t]] = vals[t]
            end
            sort!(rows)
            for r in rows
                push!(Xi, r)
                push!(Xx, z[r])
                z[r] = zero(T)
            end
        end
    end
    Xp[k + 1] = _solutionptr(Ti, length(Xi))
    return SparseMatrixCSC{T,Ti}(n, k, Xp, Xi, Xx)
end

_solve_eltype(::Type{TA}, ::Type{TB}) where {TA,TB} = typeof(oneunit(TA) \ oneunit(TB))

# the column pointer that follows `nz` stored entries of a solution with index type `Ti`
@inline _solutionptr(::Type{Ti}, nz::Int) where {Ti} =
    nz < typemax(Ti) ? Ti(nz + 1) : _throw_solution_overflow(Ti)

@noinline _throw_solution_overflow(Ti) =
    throw(ArgumentError(string("the sparse solution has more stored entries than its index type ", Ti,
        " can count; convert the matrix or the right-hand side to a wider index type, such as Int")))

_rhs_indtype(::SparseMatrixCSCOrView{<:Any,Ti}) where {Ti} = Ti

# a sparse right-hand side as a matrix the kernels can walk, and the solution back in
# the shape of the right-hand side
# a view of a unit range of columns is walked in place, and any other view of columns copied
_rhs_matrix(B::AbstractSparseMatrixCSC) = B

_rhs_matrix(B::SparseMatrixCSCColumnSubset) = B isa SparseMatrixCSCView ? B : SparseMatrixCSC(B)
_rhs_matrix(B::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}) = copy(B)
_rhs_matrix(B::AdjOrTrans{<:Any,<:SparseMatrixCSCColumnSubset}) = copy(wrapperop(B)(SparseMatrixCSC(parent(B))))
_rhs_matrix(B::SparseMatrixCSCLazyConj) = copy(wrapperop(B)(_rhs_matrix(parent(B))))

function _rhs_matrix(b::SparseVectorOrView{Tv,Ti}) where {Tv,Ti}
    inds = Vector{Ti}(nonzeroinds(b))
    return SparseMatrixCSC{Tv,Ti}(length(b), 1, Ti[1, _solutionptr(Ti, length(inds))], inds, Vector{Tv}(nonzeros(b)))
end

_rhs_matrix(b::SparseVectorPartialView) = _rhs_matrix(SparseVector(b))
_rhs_shape(X::SparseMatrixCSC, B::AbstractMatrix) = X
_rhs_shape(X::SparseMatrixCSC, b::AbstractVector) = SparseVector(size(X, 1), getrowval(X), nonzeros(X))


# ---- Determinant ----

# A[p, q] = L * U, with L unit lower triangular, so det(A) is the product of the diagonal of
# U, the last entry of each of its columns, times the signs of `p` and `q`. These follow
# LinearAlgebra's for `LU`: a singular matrix has a determinant of zero and a sign of zero,
# a positive zero, whose `log` is -Inf + 0im, whatever the signs of the other pivots.
function LinearAlgebra.det(F::SparseLU{Tv}) where {Tv}
    checkcomplete(F) == 0 || return zero(Tv)
    upper = getfield(F, :upper)
    Ux = getnzval(upper)
    d = one(Tv)
    @inbounds for j in axes(upper, 2)
        d *= Ux[last(nzrange(upper, j))]
    end
    return _isoddperm(F) ? -d : d
end

function LinearAlgebra.logabsdet(F::SparseLU{Tv}) where {Tv}
    checkcomplete(F) == 0 || return log(zero(real(Tv))), zero(Tv)
    upper = getfield(F, :upper)
    Ux = getnzval(upper)
    s = one(Tv)
    d = zero(real(Tv))
    @inbounds for j in axes(upper, 2)
        u = Ux[last(nzrange(upper, j))]
        s *= sign(u)
        d += log(abs(u))
    end
    return d, _isoddperm(F) ? -s : s
end

_isoddperm(F::SparseLU) = _isoddperm(getfield(F, :p)) ⊻ _isoddperm(getfield(F, :q))

# whether the permutation `p` is odd: a cycle of even length is an odd permutation
function _isoddperm(p::Vector{<:Integer})
    seen = falses(length(p))
    odd = false
    @inbounds for i in eachindex(p)
        seen[i] && continue
        len = 0
        j = i
        while !seen[j]
            seen[j] = true
            j = Int(p[j])
            len += 1
        end
        odd ⊻= iseven(len)
    end
    return odd
end

# `det` of the `Symmetric` or `Hermitian` matrix `A` from its LU factorization: the product of
# the pivots, rather than the exponential of `logabsdet(F)`, see `_symherm_det` in `solve.jl`
_symherm_det(A, F::SparseLU) = _symherm_real(A, det(F))
