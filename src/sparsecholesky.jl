# This file is a part of Julia. License is MIT: https://julialang.org/license

# The LDLᴴ and Cholesky factorizations of a sparse Hermitian matrix, and the LDLᵀ
# factorization of a complex symmetric one, written in Julia for any element type with
# division, and for Cholesky a square root: `GenericSparseLDLt`, the solver of `ldlt`,
# `GenericSparseCholesky`, the solver of `cholesky`, and `SparseCholesky`, the factorization
# that both return.
#
# With a fill-reducing order p, A[p, p] = L D Lᴴ, or L D Lᵀ for a complex symmetric matrix,
# where L is unit lower triangular and D diagonal. The pivots stay on the diagonal, so the
# pattern of L is known before any arithmetic: the elimination tree of A[p, p] and the
# column counts of L (`symbolic.jl`) give the room that each column of L needs. L is then
# computed a row at a time. Row k is the solution of a triangular system with the rows above
# it, and its pattern is the row subtree of k, the columns on the paths of the tree from the
# entries of column k of the upper triangle of A[p, p] up to k (J. W. H. Liu, "A compact row
# storage scheme for Cholesky factors using elimination trees", ACM Trans. Math. Softw.
# 12(2), 1986, pp. 127-148; "The role of elimination trees in sparse factorization", SIAM J.
# Matrix Anal. Appl. 11(1), 1990, pp. 134-172). Each row is appended to the columns of L,
# which are so filled in increasing order of the rows.
#
# The kernel takes the kind of the factorization as a parameter: with a square root of each
# pivot on the diagonal of L instead of D, the same loop computes the Cholesky factorization
# L Lᴴ. A `SparseCholesky` holds either, so that `ldlt!` and `cholesky!` refactorize one in
# place whatever it held.
#
# Names: `permuted_upper_triangle` is the upper triangle of A[p, p] in the order p that
# `symmetric_factor_order` of `symbolic.jl` gives;
# `cholesky_symbolic` adds the tree and the column counts, which a factorization keeps;
# `cholesky_factorize` factorizes a matrix into a new `SparseCholesky` and
# `cholesky_refactorize!` into an existing one; `cholesky_rows!` is the kernel, and
# `row_subtree!` finds the pattern of one of its rows; `sparse_ldiv!` solves in place
# with a dense right-hand side, through `ldl_ldiv!` and `ldl_solve!`, the solve of any
# factorization L D Lᴴ, which `ldl_check` checks before anything is written and whose
# sweeps are `lower_forward_solve!` and `lower_backward_solve!`; `pivot_product` and
# `pivot_logabs` give the determinant.
#
# Sections, in order:
# - The factorization
# - The solvers of `ldlt` and `cholesky`
# - Symbolic analysis
# - Numeric factorization, a row at a time
# - Refactorization
# - Solves with the factorization
# - Determinant


# ---- The factorization ----

# What the pattern of A[p, p] gives before any arithmetic: the pattern `colptr`, `rowval` of
# its upper triangle, with the diagonal, as `permuted_upper_triangle` builds it, its
# elimination tree, and the number of entries below the diagonal of each column of L. A
# factorization keeps it for the next one of a matrix with that pattern, and neither
# changes it nor hands it out.
struct CholeskySymbolic
    colptr::Vector{Int}
    rowval::Vector{Int}
    tree::Vector{Int}
    counts::Vector{Int}
end

"""
    SparseArrays.SparseCholesky{Tv,Ti} <: SparseArrays.SparseFactorization{Tv,Ti}

The factorization of a sparse Hermitian or complex symmetric matrix `A` without pivoting
that [`SparseArrays.GenericSparseLDLt`](@ref) and
[`SparseArrays.GenericSparseCholesky`](@ref) compute in Julia. It is either an LDLᴴ
factorization, from `ldlt`, or a Cholesky factorization, from `cholesky`, for which

| Property | LDLᴴ                                                    | Cholesky               |
|:-------- |:------------------------------------------------------- |:---------------------- |
| `F.L`    | unit lower triangular factor                            | lower triangular factor |
| `F.D`    | diagonal factor, a `Diagonal`                           | none: it throws        |
| `F.U`    | a copy of `F.L'`, or of `transpose(F.L)` for a complex symmetric `A` | a copy of `F.L'` |
| `F.p`    | fill-reducing permutation                               | the same               |

satisfy `F.L * F.D * F.U ≈ A[F.p, F.p]` and `F.L * F.U ≈ A[F.p, F.p]`. The entries of `F.D`
are real for a Hermitian `A`, and of either sign for one that is not positive definite.
`isposdef(F)` is `true` for a Cholesky factorization that succeeded, and for an LDLᴴ
factorization of a Hermitian matrix whose `F.D` is positive. `F.L`, the diagonal of `F.D`
and `F.p` are the arrays of the factorization itself, not copies, as `F.L` and `F.p` of a
[`SparseArrays.SparseLU`](@ref) are: do not change them. A solve trusts the row indices of
`F.L`, and does not check them.

`F \\ B`, `F' \\ B` and `transpose(F) \\ B` solve with `A`, its adjoint and its transpose, for
a dense or a sparse `B`, and `ldiv!(x, F, b; workspace)` with the workspace that
[`SparseArrays.sparse_workspace`](@ref)`(F)` returns solves without allocating. `det(F)`,
`logdet(F)` and `logabsdet(F)` are those of `A`; `det(F)` is the product of the pivots,
which is exact for a matrix of rationals.

`nnz(F)`, `diag(F)` and `sparse(F)` are what CHOLMOD's factorization gives for them.
`nnz(F)` is the number of entries of `F.L`, with its diagonal. `diag(F)` is a copy of the
pivots in the order of the factorization: the diagonal of `F.D`, or of `F.L` for a Cholesky
factorization. `sparse(F)` is the matrix `A` again, in its own order and with both
triangles, as the product of the factors: it has their rounding, stores the entries that
filled in, and costs the arithmetic of that product, which is more than a solve.

A factorization that met a zero pivot, or for Cholesky a pivot that is not positive, which
`ldlt(A; check = false)` and `cholesky(A; check = false)` return rather than throwing, has
`issuccess(F) == false`: its factors are those of the leading rows and columns before the
pivot only, and a solve or a determinant throws a `ZeroPivotException` or a
`PosDefException`. The field `info` of the exception, which its message does not show, is
the row and column of `A` with that pivot, `F.p[F.info]`: `F.info` is its position in the
order of the factorization, or zero. Each kind fails where the dense factorization of its
kind does. For LDLᴴ only a pivot that is exactly zero fails: one that is a NaN or infinite
does not, and the factors then hold values that are not finite. For Cholesky a pivot that is
not positive fails, which a NaN is not, so that `isposdef` is `false` for a matrix with one;
an infinite pivot does not.

`ldlt!(F, A)` and `cholesky!(F, A)` factorize another matrix of the size of `F` in `F`,
whichever kind it held, and throw a `DimensionMismatch` for one of another size, as
CHOLMOD's do. Where `A` has the pattern of the matrix that `F` factorized, they keep the
order, the analysis of the pattern and the arrays of the factors, and compute only their
values.
Otherwise they order and analyze `A` anew, as with `reuse_symbolic = false` or a given
`perm` or `ordering`, by the `ordering` that the call names or else, with `:auto`, by the
last one named, at the factorization or since. An order given as `perm`, or found by an
ordering that is not a `Symbol`, belongs to one pattern: for another, they may replace it by
that of `ordering = :auto`. `F` keeps its element type, as CHOLMOD's factorization does: the
values of an `A` of a wider element type are converted to it, and so rounded.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
mutable struct SparseCholesky{Tv,Ti<:Integer} <: SparseFactorization{Tv,Ti}
    # L, lower triangular, with the diagonal stored first in each column and the rows of
    # each column in increasing order: ones for LDLᴴ
    lower::SparseMatrixCSC{Tv,Ti}
    # the pivots: D of LDLᴴ, or the diagonal of L of LLᴴ
    diagonal::Vector{Tv}
    # A[p, p] is the matrix factorized
    p::Vector{Ti}
    # the pattern of A[p, p], its elimination tree and the column counts of L
    symbolic::CholeskySymbolic
    # whether this is L D Lᴴ, with a unit L, rather than L Lᴴ
    is_ldlt::Bool
    # whether A is Hermitian, and the right factor Lᴴ, rather than complex symmetric, with Lᵀ
    is_hermitian::Bool
    # the first column of L whose pivot failed, a position in `p`, or 0
    info::Int
    # the ordering that the caller named last, with which a refactorization orders a matrix
    # of another pattern: `:auto` after a `perm` or an ordering that is not a `Symbol`
    ordering::Symbol
end

Base.size(F::SparseCholesky) = size(getfield(F, :lower))
LinearAlgebra.issuccess(F::SparseCholesky) = getfield(F, :info) == 0

# every array that `F` holds, those of indices and of its analysis too, so that a solve
# handed one of them as its output throws rather than overwrite what it reads
function LinearAlgebra.aliasparts(F::SparseCholesky)
    symbolic = getfield(F, :symbolic)
    return (LinearAlgebra.aliasparts(getfield(F, :lower))..., getfield(F, :diagonal), getfield(F, :p),
            symbolic.colptr, symbolic.rowval, symbolic.tree, symbolic.counts)
end

Base.copy(F::SparseCholesky{Tv,Ti}) where {Tv,Ti} =
    SparseCholesky{Tv,Ti}(copy(getfield(F, :lower)), copy(getfield(F, :diagonal)), copy(getfield(F, :p)),
        getfield(F, :symbolic), getfield(F, :is_ldlt), getfield(F, :is_hermitian), getfield(F, :info),
        getfield(F, :ordering))

# a solve and a determinant need every pivot, so a factorization that failed throws what
# its factorization throws with `check = true`, which names the row and column of A whose
# pivot failed, as `sparselu` does
check_success(F::SparseCholesky) = issuccess(F) || throw(failure_exception(F))

function failure_exception(F::SparseCholesky)
    index = Int(getfield(F, :p)[getfield(F, :info)])
    return getfield(F, :is_ldlt) ? LinearAlgebra.ZeroPivotException(index) :
                                   LinearAlgebra.PosDefException(index)
end

function Base.getproperty(F::SparseCholesky, name::Symbol)
    if name === :L
        return getfield(F, :lower)
    elseif name === :U
        lower = getfield(F, :lower)
        return getfield(F, :is_hermitian) ? copy(adjoint(lower)) : copy(transpose(lower))
    elseif name === :D
        getfield(F, :is_ldlt) || throw_no_diagonal_factor()
        return Diagonal(getfield(F, :diagonal))
    elseif !hasfield(SparseCholesky, name)
        throw(ArgumentError(lazy"a `SparseCholesky` has no property `$name`: its properties are `L`, `U`, `D`, `p` and `info`"))
    end
    return getfield(F, name)
end

@noinline throw_no_diagonal_factor() =
    throw(ArgumentError("a Cholesky factorization has no `D`: `F.L * F.U` is `A[F.p, F.p]`. `ldlt` computes the factorization with a unit `L` and a diagonal `D`."))

function Base.propertynames(F::SparseCholesky, private::Bool = false)
    factors = getfield(F, :is_ldlt) ? (:L, :U, :D) : (:L, :U)
    return private ? (factors..., fieldnames(SparseCholesky)...) : (factors..., :p, :info)
end

# A Cholesky factorization that succeeded is of a positive definite matrix, and so is the
# L D Lᴴ factorization of a Hermitian matrix whose D is positive
function LinearAlgebra.isposdef(F::SparseCholesky)
    issuccess(F) || return false
    getfield(F, :is_ldlt) || return true
    return getfield(F, :is_hermitian) && all(pivot -> real(pivot) > 0, getfield(F, :diagonal))
end

# What CHOLMOD's factorization gives under these names, so that code written for one runs
# with the other: the number of entries of L, with its diagonal; a copy of the pivots, in
# the order of the factorization; and the matrix factorized, in its own order, as the
# product of its factors, which a factorization that failed does not have.
nnz(F::SparseCholesky) = nnz(getfield(F, :lower))

LinearAlgebra.diag(F::SparseCholesky) = copy(getfield(F, :diagonal))

function sparse(F::SparseCholesky)
    check_success(F)
    lower = getfield(F, :lower)
    left = getfield(F, :is_ldlt) ? lower * Diagonal(getfield(F, :diagonal)) : lower
    product = getfield(F, :is_hermitian) ? left * adjoint(lower) : left * transpose(lower)
    position = invperm(getfield(F, :p))
    return permute(product, position, position)
end

function Base.show(io::IO, mime::MIME"text/plain", F::SparseCholesky)
    if !issuccess(F)
        # as LinearAlgebra shows a `Cholesky` that failed
        print(io, "Failed factorization of type ", typeof(F))
        return
    end
    summary(io, F)
    right = getfield(F, :is_hermitian) ? "L'" : "transpose(L)"
    print(io, " of a ", size(F, 1), "×", size(F, 2), " matrix, A[p, p] = ",
          getfield(F, :is_ldlt) ? "L * D * " : "L * ", right)
    print(io, "\nL factor:\n")
    show(io, mime, F.L)
    if getfield(F, :is_ldlt)
        print(io, "\nD factor:\n")
        show(io, mime, F.D)
    end
end


# ---- The solvers of `ldlt` and `cholesky` ----

"""
    SparseArrays.GenericSparseLDLt()

SparseArrays' solver of `ldlt`, written in Julia for a Hermitian or a complex symmetric
matrix of any concrete element type with division, and the default solver of `ldlt` for a
matrix that no other solver takes, such as one of `BigFloat`, of rationals where
SuiteSparse.jl is not loaded, or a complex `Symmetric` one.
`ldlt(A; alg = SparseArrays.GenericSparseLDLt())` returns a
[`SparseArrays.SparseCholesky`](@ref), the factorization `A[p, p] = L * D * L'` without
pivoting, in the element type of `oneunit(eltype(A)) / oneunit(eltype(A))`: that of a matrix
of rationals is exact. A complex matrix wrapped in `Symmetric` is factorized as
`L * D * transpose(L)`, which requires a multiplication that commutes: a `Symmetric` matrix
of an element type that is neither real nor complex throws an `ArgumentError`, and
`Hermitian` is the wrapper for it, as for dense `bunchkaufman`. Only the triangle that a
`Symmetric` or `Hermitian` wrapper reads is used.

The keywords are `check`, `shift`, a real number for which `A + shift*I` is factorized
instead of `A`, as CHOLMOD's `ldlt` takes it, `perm`, a permutation vector to use as the
order of the columns, and `ordering`, the fill-reducing ordering that finds one otherwise:
`:auto` or `:amd`, which take the default symmetric ordering, SuiteSparse.jl's AMD where it
is loaded and a minimum degree ordering of SparseArrays where it is not, `:natural`, or a
[`SparseArrays.SymmetricOrdering`](https://sparsearrays.juliasparse.org/dev/devdocs/).
With `ordering = :auto`, a matrix of fewer than 16 columns keeps its natural order. `ldlt!`
takes these keywords too, with `reuse_symbolic`.

The factorization does not pivot, so it meets a zero pivot for some nonsingular matrices
that are not positive definite, such as one with a zero on its diagonal, and loses accuracy
where a pivot is small; `lu` and `bunchkaufman` pivot. A zero pivot throws a
`ZeroPivotException` whose field `info` is its row and column of `A`, or with
`check = false` gives a factorization for which `issuccess` is `false`.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.

# Examples
```jldoctest
julia> A = sparse([4//1 1 0; 1 -3 1; 0 1 2]);

julia> F = ldlt(A; alg = SparseArrays.GenericSparseLDLt());

julia> F.L * F.D * F.L' == A[F.p, F.p]
true

julia> F \\ [5, -1, 3] == [1, 1, 1]
true
```
"""
struct GenericSparseLDLt <: SparseSolver end

"""
    SparseArrays.GenericSparseCholesky()

SparseArrays' solver of `cholesky`, written in Julia for a Hermitian positive definite
matrix of any concrete element type with division and a square root, and the default
solver of `cholesky` for a matrix that no other solver takes, such as one of `BigFloat` or
of dual numbers, and for every matrix of a concrete element type where SuiteSparse.jl is not
loaded.
`cholesky(A; alg = SparseArrays.GenericSparseCholesky())` returns a
[`SparseArrays.SparseCholesky`](@ref), the factorization `A[p, p] = L * L'`, in the element
type of `sqrt(oneunit(eltype(A)))`: a matrix of integers or rationals is factorized in
floating point. Only the triangle that a `Symmetric` or `Hermitian` wrapper reads is used.

The keywords are `check`, `shift`, `perm` and `ordering`, as for
[`SparseArrays.GenericSparseLDLt`](@ref). A matrix that is not positive definite throws a
`PosDefException`, or with `check = false` gives a factorization for which `issuccess` and
`isposdef` are `false`; `ldlt!(F, A)` then computes its LDLᴴ factorization in the same
object.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.

# Examples
```jldoctest
julia> A = sparse([4.0 1 0; 1 3 1; 0 1 2]);

julia> F = cholesky(A; alg = SparseArrays.GenericSparseCholesky());

julia> F.L * F.L' ≈ A[F.p, F.p]
true

julia> F \\ [5, 5, 3] ≈ [1, 1, 1]
true
```
"""
struct GenericSparseCholesky <: SparseSolver end

# The eltype of the Cholesky factorization of a matrix of the eltype `T`, which holds the
# square roots of its numbers. A number type without a method of `sqrt`, which inference
# tells, has no Cholesky factorization here.
function cholesky_eltype(::Type{T}) where {T}
    Base.promote_op(sqrt, T) === Union{} && throw_no_sqrt(T)
    return typeof(sqrt(oneunit(T)))
end

@noinline throw_no_sqrt(T) =
    throw(ArgumentError(lazy"`cholesky` takes the square roots of the pivots, and `sqrt` has no method for the element type $T. `ldlt` computes the factorization L*D*L' without them."))

@noinline throw_no_square_root(Tv) =
    throw(ArgumentError(lazy"`cholesky!` cannot compute a Cholesky factorization in a `SparseCholesky` of the element type $Tv, which does not hold the square roots of its numbers. Compute a new factorization with `cholesky`, which works in $(typeof(sqrt(oneunit(Tv))))."))

# a method for each wrapper: the eltype of their union is not one that inference folds
sparse_matrixtype(::typeof(ldlt), ::GenericSparseLDLt,
                  ::Type{MT}) where {Tv,MT<:Hermitian{Tv,<:SparseMatrixCSC{Tv}}} =
    isconcretetype(Tv) ? anycsctype(MT) : nothing

sparse_matrixtype(::typeof(ldlt), ::GenericSparseLDLt,
                  ::Type{MT}) where {Tv,MT<:Symmetric{Tv,<:SparseMatrixCSC{Tv}}} =
    isconcretetype(Tv) ? anycsctype(MT) : nothing

sparse_matrixtype(::typeof(cholesky), ::GenericSparseCholesky,
                  ::Type{MT}) where {Tv,MT<:Hermitian{Tv,<:SparseMatrixCSC{Tv}}} =
    isconcretetype(Tv) ? anycsctype(MT) : nothing

function sparse_factorize(f::typeof(ldlt), alg::GenericSparseLDLt, A::HermOrSym{TA,<:AbstractSparseMatrixCSC};
                          check::Bool = true, shift::Real = 0, perm = nothing, ordering = :auto,
                          kws...) where {TA}
    isempty(kws) || throw_solver_keywords(f, alg, kws, (:check, :shift, :perm, :ordering))
    Tv = typeof(oneunit(TA) / oneunit(TA))
    F = cholesky_factorize(A, Tv, true, perm, ordering, shift)
    check && check_success(F)
    return F
end

function sparse_factorize(f::typeof(cholesky), alg::GenericSparseCholesky, A::Hermitian{TA,<:AbstractSparseMatrixCSC};
                          check::Bool = true, shift::Real = 0, perm = nothing, ordering = :auto,
                          kws...) where {TA}
    isempty(kws) || throw_solver_keywords(f, alg, kws, (:check, :shift, :perm, :ordering))
    Tv = cholesky_eltype(TA)
    F = cholesky_factorize(A, Tv, false, perm, ordering, shift)
    check && check_success(F)
    return F
end

refactorizetype(::SparseCholesky, ::Type{MT}) where {MT} = anycsctype(MT)

function sparse_refactorize!(::typeof(ldlt), F::SparseCholesky, A::HermOrSym{<:Any,<:AbstractSparseMatrixCSC};
                             check::Bool = true, shift::Real = 0, perm = nothing, ordering = :auto,
                             reuse_symbolic::Bool = true, kws...)
    isempty(kws) || throw_solver_keywords(ldlt!, GenericSparseLDLt(), kws,
                                          (:check, :shift, :perm, :ordering, :reuse_symbolic))
    cholesky_refactorize!(F, A, true, perm, ordering, reuse_symbolic, shift)
    check && check_success(F)
    return F
end

function sparse_refactorize!(::typeof(cholesky), F::SparseCholesky{Tv}, A::Hermitian{<:Any,<:AbstractSparseMatrixCSC};
                             check::Bool = true, shift::Real = 0, perm = nothing, ordering = :auto,
                             reuse_symbolic::Bool = true, kws...) where {Tv}
    isempty(kws) || throw_solver_keywords(cholesky!, GenericSparseCholesky(), kws,
                                          (:check, :shift, :perm, :ordering, :reuse_symbolic))
    # `F` keeps its eltype, in which the square roots of the pivots must be exact to its
    # precision: rounded into rationals, as from an `ldlt` of rationals, they grow without end
    cholesky_eltype(Tv) === Tv || throw_no_square_root(Tv)
    cholesky_refactorize!(F, A, false, perm, ordering, reuse_symbolic, shift)
    check && check_success(F)
    return F
end


# ---- Symbolic analysis ----

# The upper triangle of `A[order, order]`, with its diagonal, as the pattern `colptr`,
# `rowval` and the values in the eltype `Tv`, in O(nnz), from the triangle of its parent
# that the `Symmetric` or `Hermitian` `A` reads. An entry that the permutation moves across
# the diagonal is the transpose of the one stored, conjugated for a `Hermitian` matrix, whose
# diagonal is real. A stored zero is an entry. The rows of a column are in no order.
function permuted_upper_triangle(A::HermOrSym{<:Any,<:AbstractSparseMatrixCSC}, order::Vector{Int},
                                 ::Type{Tv}) where {Tv}
    stored = parent(A)
    n = size(stored, 2)
    rows = getrowval(stored)
    values = getnzval(stored)
    upper = A.uplo == 'U'
    hermitian = A isa Hermitian
    new_index = invperm(order)
    colptr = zeros(Int, n + 1)
    for j in 1:n, position in nzrange(stored, j)
        i = Int(rows[position])
        (upper ? i <= j : i >= j) || continue
        colptr[max(new_index[i], new_index[j]) + 1] += 1
    end
    colptr[1] = 1
    for j in 1:n
        colptr[j + 1] += colptr[j]
    end
    next_in_column = colptr[1:n]
    rowval = Vector{Int}(undef, colptr[n + 1] - 1)
    nzval = Vector{Tv}(undef, colptr[n + 1] - 1)
    for j in 1:n, position in nzrange(stored, j)
        i = Int(rows[position])
        (upper ? i <= j : i >= j) || continue
        new_row, new_column = new_index[i], new_index[j]
        value = values[position]
        if i == j
            value = hermitian ? real(value) : value
        elseif new_row > new_column
            new_row, new_column = new_column, new_row
            value = hermitian ? conj(value) : value
        end
        destination = next_in_column[new_column]
        rowval[destination] = new_row
        nzval[destination] = value
        next_in_column[new_column] = destination + 1
    end
    return colptr, rowval, nzval
end

# The elimination tree and the column counts of L for the upper triangle `colptr`, `rowval`
# of a matrix of order `n`.
function cholesky_symbolic(colptr::Vector{Int}, rowval::Vector{Int}, n::Int)
    tree = elimination_tree(colptr, rowval, n)
    return CholeskySymbolic(colptr, rowval, tree, cholesky_column_counts(colptr, rowval, tree, n))
end

# The number of entries of L, with its diagonal, from the counts below the diagonal. It
# throws, before a factorization is written, for an L with more entries than `Ti` counts.
function cholesky_entries(::Type{Ti}, counts::Vector{Int}) where {Ti}
    entries = length(counts)
    for count in counts
        entries += count
    end
    # the last column pointer of L is one more than its entries
    entries < typemax(Ti) || _throw_factor_overflow(Ti, "columns of the factor L")
    return entries
end

# the column pointers of L, with its diagonal, from the counts below the diagonal
function cholesky_colptr(::Type{Ti}, counts::Vector{Int}) where {Ti}
    n = length(counts)
    colptr = Vector{Ti}(undef, n + 1)
    next = 1
    for j in 1:n
        colptr[j] = next
        next += counts[j] + 1
    end
    colptr[n + 1] = next
    return colptr
end

# Whether the arrays of the factors of `F` have the room that the column counts `counts`
# ask for, so that the kernel can write them in place. `F` hands these arrays out, as `F.L`
# and `F.D`, so their lengths are those of its analysis only until a caller changes them.
function factor_has_room(F::SparseCholesky, counts::Vector{Int})
    lower = getfield(F, :lower)
    lower_colptr = getcolptr(lower)
    n = length(counts)
    length(lower_colptr) == n + 1 && length(getfield(F, :diagonal)) == n && lower_colptr[1] == 1 ||
        return false
    for j in 1:n
        lower_colptr[j + 1] - lower_colptr[j] == counts[j] + 1 || return false
    end
    entries = Int(lower_colptr[n + 1]) - 1
    return length(getrowval(lower)) == entries && length(getnzval(lower)) == entries
end


# ---- Numeric factorization, a row at a time ----

# The pattern of row `k` of L, without its diagonal: its row subtree, the columns on the
# paths of the elimination tree `tree` from each entry of column `k` of the upper triangle
# `colptr`, `rowval` up to `k`, which `tree_path!` walks. `pattern[top:n]`, for the `top`
# returned, has every column before its ancestors: the order in which a triangular solve
# takes them. `in_row[j] == k` marks a column of row k; it holds only earlier rows on entry.
@inline function row_subtree!(pattern::Vector{Int}, in_row::Vector{Int}, colptr::Vector{Int},
                              rowval::Vector{Int}, tree::Vector{Int}, k::Int)
    top = length(pattern) + 1
    # the tree is that of this pattern, in which k is an ancestor of every row above the
    # diagonal of its column, so each walk ends at a marked column
    @inbounds begin
        in_row[k] = k
        for position in colptr[k]:(colptr[k + 1] - 1)
            i = rowval[position]
            i < k && (top = tree_path!(pattern, in_row, tree, i, k, top))
        end
    end
    return top
end

# The factorization of the matrix whose upper triangle is `colptr`, `rowval`, `nzval`, with
# the elimination tree `tree`, into the columns `lower_colptr` of L, which have room for the
# column counts of that tree: the rows `lower_rowval`, the values `lower_nzval` and the
# pivots `diagonal`. It returns 0, or the row whose pivot failed.
#
# Row k of L, left of the diagonal, solves a triangular system with the rows above it,
# whose right-hand side is column k of the upper triangle. With C = A[p, p] and c = C[1:k-1, k]:
#
#   L D f(L)ᵀ = C, unit L:  L[1:k-1, 1:k-1] y = c,  L[k, j] = f(D[j] \ y[j]),
#                           D[k] = C[k, k] - Σ L[k, j] y[j]
#   L Lᴴ = C:               L[1:k-1, 1:k-1] y = c,  L[k, j] = conj(y[j]),
#                           L[k, k]² = C[k, k] - Σ L[k, j] y[j]
#
# where f is `symmetric_conj`, `conj` for a Hermitian matrix and `identity` for a complex
# symmetric one. In the second system y[j] is divided by L[j, j] as it is solved, so both
# are one loop over the row subtree: the quotient `diagonal[j] \ y[j]` gives the entry, and
# `is_ldlt` tells which of y[j] and the quotient the rows below take.
#
# `shift` is added to each diagonal entry of C, stored or not, or is `nothing`.
#
# A zero pivot of L D Lᴴ, or a pivot of L Lᴴ that is not positive, as LinearAlgebra's
# `_chol!` decides for a number, stops the factorization: each kind fails where the dense
# algorithm of its kind does, so a NaN, which is not zero and is not positive, is a pivot of
# the first and fails the second, and an infinite pivot is one of both. The rows from there
# on are then stored as zeros, so that L keeps a valid pattern.
function cholesky_rows!(lower_colptr::Vector{Ti}, lower_rowval::Vector{Ti}, lower_nzval::Vector{Tv},
                        diagonal::Vector{Tv}, colptr::Vector{Int}, rowval::Vector{Int},
                        nzval::Vector{Tv}, tree::Vector{Int}, is_ldlt::Bool,
                        symmetric_conj::F, shift::Union{Nothing,Tv}) where {Tv,Ti,F}
    n = length(diagonal)
    # one zero and one unit are stored wherever an entry is one of them: no element is
    # changed in place
    zero_entry = zero(Tv)
    unit_entry = one(Tv)
    # the right-hand side and solution of the triangular system of a row, zero between rows
    solution = fill(zero_entry, n)
    in_row = zeros(Int, n)
    pattern = Vector{Int}(undef, n)
    # where the next row of each column of L goes: after its diagonal, at first
    next_in_column = Vector{Int}(undef, n)
    for j in 1:n
        next_in_column[j] = Int(lower_colptr[j]) + 1
    end
    # Every index is one of the patterns built from the same analysis: the rows of the
    # upper triangle and the columns of a row subtree are in 1:n, and column j of L has
    # room for one entry in every row whose subtree holds j, which is its column count.
    @inbounds for k in 1:n
        pivot = zero_entry
        for position in colptr[k]:(colptr[k + 1] - 1)
            i = rowval[position]
            if i == k
                pivot = nzval[position]
            else
                solution[i] = nzval[position]
            end
        end
        shift === nothing || (pivot += shift)
        top = row_subtree!(pattern, in_row, colptr, rowval, tree, k)
        for t in top:n
            j = pattern[t]
            solved = solution[j]
            solution[j] = zero_entry
            quotient = diagonal[j] \ solved
            is_ldlt || (solved = quotient)
            if !_iszero(solved)
                for position in (Int(lower_colptr[j]) + 1):(next_in_column[j] - 1)
                    solution[lower_rowval[position]] -= lower_nzval[position] * solved
                end
            end
            entry = symmetric_conj(quotient)
            pivot -= entry * solved
            position = next_in_column[j]
            lower_rowval[position] = k
            lower_nzval[position] = entry
            next_in_column[j] = position + 1
        end
        first_in_column = Int(lower_colptr[k])
        lower_rowval[first_in_column] = k
        pivot = hermitian_pivot(symmetric_conj, pivot)
        if is_ldlt
            lower_nzval[first_in_column] = unit_entry
            diagonal[k] = pivot
            failed = _iszero(pivot)
        else
            real_pivot = real(pivot)
            # zero, negative or NaN
            failed = iszero(real_pivot) || real_pivot != abs(real_pivot)
            root = failed ? zero_entry : convert(Tv, sqrt(real_pivot))
            lower_nzval[first_in_column] = root
            diagonal[k] = root
        end
        if failed
            for row in (k + 1):n
                top = row_subtree!(pattern, in_row, colptr, rowval, tree, row)
                for t in top:n
                    j = pattern[t]
                    position = next_in_column[j]
                    lower_rowval[position] = row
                    lower_nzval[position] = zero_entry
                    next_in_column[j] = position + 1
                end
                first_in_column = Int(lower_colptr[row])
                lower_rowval[first_in_column] = row
                lower_nzval[first_in_column] = is_ldlt ? unit_entry : zero_entry
                diagonal[row] = zero_entry
            end
            return k
        end
    end
    return 0
end

# the pivots of a Hermitian matrix are real, whatever rounding leaves of an imaginary part
hermitian_pivot(::typeof(conj), pivot) = oftype(pivot, real(pivot))

hermitian_pivot(::typeof(identity), pivot) = pivot

# the function that takes an entry of the left factor to that of the right one, transposed
wrapper_conj(::Hermitian) = conj

wrapper_conj(::Symmetric) = identity

# A symmetric matrix that is not Hermitian has a factorization L D Lᵀ only where the product
# of its elements commutes, which is known of real and complex numbers alone: for another
# eltype the kernel computes factors whose product is not the matrix, without an error. Its
# Hermitian form L D Lᴴ needs no such product, so `Hermitian` is the wrapper to point to.
check_symmetric_eltype(::Hermitian) = nothing

check_symmetric_eltype(::Symmetric{<:Union{Real,Complex}}) = nothing
check_symmetric_eltype(A::Symmetric) = throw_symmetric_eltype(eltype(A))

@noinline throw_symmetric_eltype(::Type{T}) where {T} =
    throw(ArgumentError(LazyString("the `ldlt` factorization of a symmetric, non-Hermitian matrix, ",
        "L*D*transpose(L), requires real or complex numbers, whose multiplication commutes, but the ",
        "element type is ", T, ". Wrap a Hermitian matrix in `Hermitian` for its factorization L*D*L'.")))

# The keyword `shift` of a factorization of A + shift*I, as the kernel takes it: in the
# eltype `Tv` of the factorization, or `nothing` for none, which adds nothing to a pivot.
cholesky_shift(::Type{Tv}, shift::Real) where {Tv} = iszero(shift) ? nothing : convert(Tv, shift)

# The ordering that a factorization keeps for the next one of a matrix of another pattern:
# the one that the caller named, or `:auto` where the order was given, or found by an
# ordering whose type the factorization would have to hold.
named_ordering(perm, ordering) = perm === nothing && ordering isa Symbol ? ordering : :auto

# The factorization of `A + shift*I` in the eltype `Tv`, L D Lᴴ if `is_ldlt` and L Lᴴ
# otherwise, with the columns in the order that the keywords `perm` and `ordering` give.
function cholesky_factorize(A::HermOrSym{<:Any,<:AbstractSparseMatrixCSC{<:Any,Ti}}, ::Type{Tv},
                            is_ldlt::Bool, perm, ordering, shift::Real) where {Tv,Ti}
    check_symmetric_eltype(A)
    n = size(A, 1)
    shift_entry = cholesky_shift(Tv, shift)
    order = symmetric_factor_order(A, perm, ordering)
    colptr, rowval, nzval = permuted_upper_triangle(A, order, Tv)
    symbolic = cholesky_symbolic(colptr, rowval, n)
    entries = cholesky_entries(Ti, symbolic.counts)
    lower_colptr = cholesky_colptr(Ti, symbolic.counts)
    lower_rowval = Vector{Ti}(undef, entries)
    lower_nzval = Vector{Tv}(undef, entries)
    diagonal = Vector{Tv}(undef, n)
    info = cholesky_rows!(lower_colptr, lower_rowval, lower_nzval, diagonal, colptr, rowval, nzval,
                          symbolic.tree, is_ldlt, wrapper_conj(A), shift_entry)
    lower = SparseMatrixCSC{Tv,Ti}(n, n, lower_colptr, lower_rowval, lower_nzval)
    return SparseCholesky{Tv,Ti}(lower, diagonal, convert(Vector{Ti}, order), symbolic, is_ldlt,
                                 acts_hermitian(A), info, named_ordering(perm, ordering))
end

# a real `Symmetric` matrix is Hermitian
acts_hermitian(A::HermOrSym) = A isa Hermitian || eltype(A) <: Real


# ---- Refactorization ----

# The factorization of `A + shift*I` in `F`, in the eltype and index type of `F`, for an `A`
# of the size of `F`. With `reuse_symbolic` and neither `perm` nor `ordering`, `F` keeps its
# order. A matrix with the pattern that `F` analyzed then takes that analysis as it is; one
# whose L has the same tree and column counts takes the arrays of `F` too; one of another
# pattern is ordered anew, by the ordering that the caller named last. Everything that can
# throw for `A` is computed before `F` changes.
function cholesky_refactorize!(F::SparseCholesky{Tv,Ti}, A::HermOrSym{<:Any,<:AbstractSparseMatrixCSC},
                               is_ldlt::Bool, perm, ordering, reuse_symbolic::Bool,
                               shift::Real) where {Tv,Ti}
    n = checksquare(A)
    n == size(F, 1) || throw_refactorize_size(is_ldlt, size(A), size(F))
    check_symmetric_eltype(A)
    shift_entry = cholesky_shift(Tv, shift)
    # a call that names no order, with `ordering = :auto`, leaves the ordering that `F` keeps
    # as it is
    unnamed = perm === nothing && ordering === :auto
    named = unnamed ? getfield(F, :ordering) : named_ordering(perm, ordering)
    keep_order = reuse_symbolic && unnamed
    order = keep_order ? convert(Vector{Int}, getfield(F, :p)) :
            unnamed ? symmetric_factor_order(A, nothing, named) : symmetric_factor_order(A, perm, ordering)
    colptr, rowval, nzval = permuted_upper_triangle(A, order, Tv)
    symbolic = getfield(F, :symbolic)
    if !(keep_order && colptr == symbolic.colptr && rowval == symbolic.rowval)
        kept = symbolic
        symbolic = cholesky_symbolic(colptr, rowval, n)
        if keep_order && !(symbolic.tree == kept.tree && symbolic.counts == kept.counts)
            keep_order = false
            order = symmetric_factor_order(A, nothing, named)
            colptr, rowval, nzval = permuted_upper_triangle(A, order, Tv)
            symbolic = cholesky_symbolic(colptr, rowval, n)
        end
    end
    entries = cholesky_entries(Ti, symbolic.counts)
    in_place = keep_order && factor_has_room(F, symbolic.counts)
    if in_place
        lower = getfield(F, :lower)
        diagonal = getfield(F, :diagonal)
    else
        lower = SparseMatrixCSC{Tv,Ti}(n, n, cholesky_colptr(Ti, symbolic.counts),
                                       Vector{Ti}(undef, entries), Vector{Tv}(undef, entries))
        diagonal = Vector{Tv}(undef, n)
    end
    # factors that are overwritten are those of a failed factorization until the new ones
    # are complete, should the arithmetic of the elements throw
    in_place && setfield!(F, :info, 1)
    info = cholesky_rows!(getcolptr(lower), getrowval(lower), getnzval(lower), diagonal, colptr, rowval,
                          nzval, symbolic.tree, is_ldlt, wrapper_conj(A), shift_entry)
    if !in_place
        setfield!(F, :lower, lower)
        setfield!(F, :diagonal, diagonal)
    end
    keep_order || setfield!(F, :p, convert(Vector{Ti}, order))
    setfield!(F, :symbolic, symbolic)
    setfield!(F, :is_ldlt, is_ldlt)
    setfield!(F, :is_hermitian, acts_hermitian(A))
    setfield!(F, :info, info)
    setfield!(F, :ordering, named)
    return F
end

# a factorization that became one of a matrix of another size is more likely a mistake than
# a wish, and CHOLMOD's refuses it too
@noinline function throw_refactorize_size(is_ldlt::Bool, matrix_size, factor_size)
    f = is_ldlt ? "ldlt" : "cholesky"
    throw(DimensionMismatch(lazy"`$(f)!` factorizes a matrix of the size of the factorization, $factor_size, but the matrix has size $matrix_size. Compute a new factorization with `$f`."))
end


# ---- Solves with the factorization ----

# The solve with a matrix A factorized as A[p, p] = L D R, where L is lower triangular, D
# is solved with by the caller, and R is the adjoint of L, or its transpose for a complex
# symmetric A: the factorizations of this file, with a diagonal D or none, and one with
# diagonal blocks in D, share it.
#
# `lower_forward_solve!` and `lower_backward_solve!` are the two sweeps, in place in a
# dense vector, for a lower triangle that stores its diagonal first in each column, as the
# factors here do. `unit` takes the diagonal as ones, whatever is stored there. The sweeps
# index without a check: the caller passes a `y` with an entry for each column of `lower`,
# whose row indices are those that the factorization wrote.

# y = L \ y, a column of L at a time
@inline function lower_forward_solve!(y::AbstractVector, lower::SparseMatrixCSC, unit::Bool)
    colptr = getcolptr(lower)
    rowval = getrowval(lower)
    nzval = getnzval(lower)
    @inbounds for j in axes(lower, 2)
        diagonal_position = Int(colptr[j])
        yj = y[j]
        if !unit
            yj = nzval[diagonal_position] \ yj
            y[j] = yj
        end
        for position in (diagonal_position + 1):(Int(colptr[j + 1]) - 1)
            y[rowval[position]] -= nzval[position] * yj
        end
    end
    return y
end

# y = right(L) \ y, where `right` is `adjoint` or `transpose`. Row j of right(L) is column
# j of L, so the columns are taken from the last, and each from its last entry to its
# first: toward the entries of `y` written last, which are those still in the cache.
@inline function lower_backward_solve!(y::AbstractVector, lower::SparseMatrixCSC, unit::Bool,
                                       right::Op) where {Op}
    colptr = getcolptr(lower)
    rowval = getrowval(lower)
    nzval = getnzval(lower)
    @inbounds for j in reverse(axes(lower, 2))
        diagonal_position = Int(colptr[j])
        yj = y[j]
        for position in (Int(colptr[j + 1]) - 1):-1:(diagonal_position + 1)
            yj -= right(nzval[position]) * y[rowval[position]]
        end
        y[j] = unit ? yj : right(nzval[diagonal_position]) \ yj
    end
    return y
end

# Solve A x = b in place in `b`, or conj(A) x = b if `conjugate`: `b[p]` is gathered in
# `scratch`, solved forward with L, solved with D by `middle!(scratch)`, solved backward
# with the adjoint of L if `hermitian` and its transpose otherwise, and scattered to
# `x[p]`. The solution with conj(A) is the conjugate of that of A with the conjugate of `b`,
# so both are conjugated on the way. `p` may be any vector: it is indexed with a check.
function ldl_solve!(b::AbstractVector, lower::SparseMatrixCSC, p::AbstractVector{<:Integer},
                    scratch::Vector, unit::Bool, hermitian::Bool, conjugate::Bool,
                    middle!::M) where {M}
    for t in eachindex(scratch)
        entry = b[p[t]]
        scratch[t] = conjugate ? conj(entry) : entry
    end
    lower_forward_solve!(scratch, lower, unit)
    middle!(scratch)
    if hermitian
        lower_backward_solve!(scratch, lower, unit, adjoint)
    else
        lower_backward_solve!(scratch, lower, unit, transpose)
    end
    for t in eachindex(scratch)
        entry = scratch[t]
        b[p[t]] = conjugate ? conj(entry) : entry
    end
    return b
end

# B = op(A) \ B in place, a column at a time, where `op` is `identity`, `adjoint` or
# `transpose`, and `scratch` a vector of the eltype of `B` with an entry for each row.
function ldl_ldiv!(B::StridedVecOrMat, lower::SparseMatrixCSC, p::AbstractVector{<:Integer},
                   scratch::Vector, unit::Bool, hermitian::Bool, middle!::M, op::Op) where {M,Op}
    conjugate = ldl_check(B, lower, scratch, hermitian, op)
    for column_index in axes(B, 2)
        ldl_solve!(view(B, :, column_index), lower, p, scratch, unit, hermitian, conjugate, middle!)
    end
    return B
end

# What `ldl_ldiv!` checks before it writes, and a caller that copies a right-hand side
# into `B` before that copy: the lengths that the sweeps rely on, as `lower` may have been
# handed out by the factorization that holds it, and that the factors solve with op(A). It
# returns whether they do so through the conjugate of A: op(A) is A itself for a Hermitian A
# and `adjoint`, and for a symmetric A and `transpose`, and the conjugate of A otherwise.
# The factors of A give the solution with its conjugate only where the product of the
# elements commutes, which is known of real and complex numbers alone.
@inline function ldl_check(B::StridedVecOrMat, lower::SparseMatrixCSC, scratch::Vector, hermitian::Bool,
                           op::Op) where {Op}
    require_one_based_indexing(B)
    n = size(lower, 2)
    size(B, 1) == n ||
        throw(DimensionMismatch(lazy"the factorization has $n rows, but the right-hand side has $(size(B, 1))"))
    length(scratch) == n && length(getcolptr(lower)) == n + 1 &&
        nnz(lower) <= min(length(getrowval(lower)), length(getnzval(lower))) || throw_resized_factor()
    conjugate = !(op === identity || eltype(lower) <: Real || (op === adjoint) == hermitian)
    conjugate && !(eltype(lower) <: Complex) && throw_conjugate_solve(eltype(lower), hermitian)
    return conjugate
end

@noinline throw_resized_factor() =
    throw(ArgumentError("the arrays of the factor L do not have the lengths of the factorization: they were resized since it was computed"))

@noinline throw_conjugate_solve(::Type{Tv}, hermitian::Bool) where {Tv} =
    throw(ArgumentError(LazyString("the factorization of a ", hermitian ? "Hermitian" : "symmetric",
        " matrix solves with its ", hermitian ? "transpose" : "adjoint", ", the conjugate of the matrix, ",
        "only for real and complex numbers, whose product commutes, and the element type is ", Tv,
        ". Factorize the ", hermitian ? "transpose" : "adjoint", " of the matrix instead.")))

# y = D \ y for the diagonal of an L D Lᴴ factorization
function diagonal_solve!(y::AbstractVector, diagonal::Vector)
    for j in eachindex(y, diagonal)
        y[j] = diagonal[j] \ y[j]
    end
    return y
end

sparse_workspace(F::SparseCholesky{Tv}) where {Tv} = ScratchWorkspace(Vector{Tv}(undef, size(F, 1)))

# A `SparseCholesky` is a `SparseFactorization`, which takes `\`, `/`, `ldiv!` and `rdiv!`
# from this, and solves a sparse right-hand side a block of dense columns at a time. It
# solves in the eltype of `X` and `B`, which may be wider than that of `F`, as
# `sparse_ldiv_widens` declares. Whatever makes the solve throw does so before `X` is
# written. An L Lᴴ factorization has no D to solve with.
function sparse_ldiv!(X::StridedVecOrMat{T}, F::SparseCholesky, B::StridedVecOrMat{T}, op::Op;
                      workspace::Union{Nothing,ScratchWorkspace} = nothing) where {T,Op}
    check_success(F)
    lower = getfield(F, :lower)
    diagonal = getfield(F, :diagonal)
    is_ldlt = getfield(F, :is_ldlt)
    is_hermitian = getfield(F, :is_hermitian)
    scratch = _scratch(workspace, T, size(F, 1))
    if X !== B
        ldl_check(X, lower, scratch, is_hermitian, op)
        copyto!(X, B)
    end
    return ldl_ldiv!(X, lower, getfield(F, :p), scratch, is_ldlt, is_hermitian,
                     y -> is_ldlt ? diagonal_solve!(y, diagonal) : y, op)
end

sparse_ldiv_widens(::SparseCholesky) = true


# ---- Determinant ----

# det(A) is the product of the pivots, D of L D Lᴴ or the squares of the diagonal of L of
# L Lᴴ, as the permutation is symmetric. A factorization that failed lacks the pivots
# from `info` on, and throws. The pivots of a Hermitian matrix are real, and are multiplied
# as real numbers: the complex product of a real infinity is a NaN, so that a determinant
# that overflows would be one. The result has the eltype of the factorization all the same.
function LinearAlgebra.det(F::SparseCholesky{Tv}) where {Tv}
    check_success(F)
    diagonal = getfield(F, :diagonal)
    is_ldlt = getfield(F, :is_ldlt)
    getfield(F, :is_hermitian) && return convert(Tv, pivot_product(real, diagonal, is_ldlt))
    return pivot_product(identity, diagonal, is_ldlt)
end

function LinearAlgebra.logabsdet(F::SparseCholesky{Tv}) where {Tv}
    check_success(F)
    diagonal = getfield(F, :diagonal)
    if getfield(F, :is_hermitian)
        logabs, real_sign = pivot_logabs(real, diagonal)
        determinant_sign = convert(Tv, real_sign)
    else
        logabs, determinant_sign = pivot_logabs(identity, diagonal)
    end
    getfield(F, :is_ldlt) && return logabs, determinant_sign
    return logabs + logabs, one(Tv)
end

# `det` of the `Symmetric` or `Hermitian` matrix `A` from this factorization: the product of
# the pivots, rather than the exponential of `logabsdet(F)`, see `_symherm_det` in `solve.jl`
_symherm_det(A, F::SparseCholesky) = _symherm_real(A, det(F))

# the product of `part` of the pivots, or of their squares for L Lᴴ
function pivot_product(part::P, diagonal::Vector{Tv}, is_ldlt::Bool) where {P,Tv}
    determinant = part(one(Tv))
    for pivot in diagonal
        factor = part(pivot)
        determinant *= is_ldlt ? factor : factor * factor
    end
    return determinant
end

# the sum of the logarithms of the absolute values of `part` of the pivots, and the product
# of their signs
function pivot_logabs(part::P, diagonal::Vector{Tv}) where {P,Tv}
    logabs = log(abs(part(one(Tv))))
    determinant_sign = part(one(Tv))
    for pivot in diagonal
        factor = part(pivot)
        logabs += log(abs(factor))
        determinant_sign *= sign(factor)
    end
    return logabs, determinant_sign
end
