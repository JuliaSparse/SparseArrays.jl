# This file is a part of Julia. License is MIT: https://julialang.org/license

# The QR factorization of a sparse matrix written in Julia, for any element type: a
# left-looking Householder factorization, a column at a time, whose reflectors are kept as
# sparse vectors.
#
# With `B = A[:, q]` for a fill-reducing order `q` of the columns, the pattern of `R` lies
# within that of the Cholesky factor of `BᵀB` (A. George and M. T. Heath, "Solution of
# sparse linear least squares problems using Givens rotations", Linear Algebra Appl. 34,
# 1980), and so do the rows that each Householder reflector spans (A. George, J. W. H. Liu
# and E. Ng, "A data structure for sparse QR and LU factorizations", SIAM J. Sci. Stat.
# Comput. 9(1), 1988; J. R. Gilbert, E. G. Ng and B. W. Peyton, "Separators and structure
# prediction in sparse orthogonal factorization", Linear Algebra Appl. 262, 1997). The
# column elimination tree of `symbolic.jl` therefore tells which of the earlier reflectors a
# column needs, before any arithmetic: see `reflector_reach!`.
#
# Names: `checkedsparseqr` orders the columns and factorizes a matrix into a `SparseQR`;
# `qr_symbolic` is what the pattern of the matrix in a given order tells before any
# arithmetic, `householder_qr` the factorization with it, and `reflector_reach!` the
# reflectors that one of its columns needs; `qr_refactorize!` factorizes another matrix in a
# `SparseQR`; `reflect_entries!` applies one reflector to a
# column of a dense array, which the factorization does to its work column and
# `reflect_column!` for `Q` or its adjoint; `reflect_rows!` applies `Q` or its adjoint to
# the rows of a dense array, with the arithmetic of `reflect_column!`;
# `least_squares_solve!` and `minimum_norm_solve!` solve with the factorization and with
# its adjoint.
#
# Sections, in order:
# - The factorization
# - The solver
# - Symbolic analysis
# - Numeric factorization, a column at a time
# - Refactorization
# - Products with `Q`
# - Solves with the factorization


# ---- The factorization ----

# What a `SparseQR` keeps of the analysis of the matrix `A` that it factorized, with which
# `qr!` factorizes another matrix of that pattern: the pattern `colptr`, `rowval` of `A`, as
# `A` stored it, which tells whether another matrix has it; the order `q` of the columns;
# the column elimination tree `parent` of `A[:, q]`; the first column `leftmost_column` of
# `A[:, q]` with an entry in each row, or 0; the entries `predicted` of the reflectors; and
# the `ordering` that the caller named, `:auto` for none, by which a matrix of another
# pattern is ordered. Nothing writes it, and a new one replaces it.
struct QRSymbolic{Ti<:Integer}
    colptr::Vector{Ti}
    rowval::Vector{Ti}
    q::Vector{Int}
    parent::Vector{Int}
    leftmost_column::Vector{Int}
    predicted::Int
    ordering::Symbol
end

# A factorization that the first solve to need it computes, and that every later one reads:
# the data that the contract of `SparseFactorization` lets a factorization complete itself
# with on first use. Tasks that solve with one factorization at once may each compute it;
# they compute the same, and whichever stores it last is kept. It is the one thing that a
# solve writes in a `SparseQR`, and no property, `copy` or `show` returns it, so a solve
# changes nothing of the factorization that a caller can read. `aliasparts` names its
# arrays from the moment it is stored.
mutable struct LazyFactorization{F}
    @atomic factorization::Union{Nothing,F}
    LazyFactorization{F}() where {F} = new{F}(nothing)
end

"""
    SparseArrays.SparseQR{Tv,Ti} <: SparseArrays.SparseFactorization{Tv,Ti}

The QR factorization of an `m×n` sparse matrix that
[`SparseArrays.GenericSparseQR`](@ref) computes. For
`F = qr(A; alg = SparseArrays.GenericSparseQR())`,

| Property | Description                                                    |
|:-------- |:-------------------------------------------------------------- |
| `F.Q`    | orthogonal or unitary factor, `m×m`, kept as sparse reflectors |
| `F.R`    | upper trapezoidal factor, a `min(m, n)×n` `SparseMatrixCSC`    |
| `F.prow` | row permutation                                                |
| `F.pcol` | column permutation                                             |

satisfy `F.Q * F.R ≈ A[F.prow, F.pcol]`, where only the leading columns of `F.Q` enter the
product. `rank(F)` is the number of columns that were not treated as zero, see the keyword
`tol` of the solver: their columns of `F.R` come first, and form an upper triangle with a
nonzero diagonal, and the other rows of `F.R` are empty.

`F \\ B` is the least-squares solution of `A * X = B`. For a matrix of full column rank that
is the solution dense `\\` returns; otherwise, also for a wide `A`, it is a basic solution,
which is zero in the columns treated as zero, where dense `\\` returns the solution of
minimum norm. A basic solution solves with the first `rank(F)` columns that the
factorization reached, which no pivoting chose: each is above `tol`, but together they can
be far worse conditioned than `A`, and the solution then far less accurate than `A` allows,
as with SPQR. For a wide or rank-deficient `A`, prefer `A \\ B`, or `qr(copy(A'))' \\ B`,
which compute the solution of minimum norm and do not have that weakness.
`F' \\ B` is the least-squares solution of minimum norm of `A' * X = B`,
whatever the rank. When `rank(F) < n` the first such solve computes a second `SparseQR`, of
the rows of `F.R`, and `F` keeps it for the later ones: it is the one thing that a solve
writes in `F`, stored atomically, and no property of `F` returns it, so several tasks can
solve with one `F` at the same time, as with any factorization. `copy(F)`, and
`Factorization{S}(F)` in another element type, drop it, and the first such solve with what
they return computes it again. `F'` is
the LQ factorization of `A'` that `lq` returns, with the properties `L`, `Q`, `prow` and
`pcol`, such that `F'.L * F'.Q ≈ A'[F'.prow, F'.pcol]`. A sparse `B` gives a sparse
solution. `ldiv!(X, F, B; workspace)` with the workspace that
[`SparseArrays.sparse_workspace`](@ref)`(F)` returns solves without allocating, for a
vector and for a matrix, once the workspace has grown to a right-hand side of four columns
or more, which is solved a block of columns at a time; a solve with `F'` where
`rank(F) < n` allocates.

`qr!(F, A)` factorizes another matrix of the size of `F` in `F`, in the element and index
types of `F`, to which the entries of `A` are converted, with the keywords of the solver
and `reuse_symbolic`. Where `A` stores the pattern of the matrix that `F` was computed
from, it takes the order of the columns and the analysis of that pattern that `F` keeps. A
matrix of another pattern is ordered and analyzed anew, as is any matrix with
`reuse_symbolic = false` or a named `ordering`, which is then that of the later calls that
name none; the default `tol` is that of `qr` for `A`. The factors are computed anew either
way, since their patterns follow the values, and `F` takes them when they are complete: if
`qr!` throws, as for a matrix of another size, which is a `DimensionMismatch`, `F` is as it
was. `copy(F)` shares no array with `F` but that analysis, which nothing writes.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.

# Examples
```jldoctest
julia> A = sparse([1.0 2; 2 4; 0 0; 1 2]);

julia> F = qr(A; alg = SparseArrays.GenericSparseQR());

julia> rank(F), size(F.R)
(1, (2, 2))

julia> x = F' \\ [1.0, 2.0];

julia> A' * x ≈ [1.0, 2.0]
true
```
"""
mutable struct SparseQR{Tv,Ti<:Integer} <: SparseFactorization{Tv,Ti}
    # The Householder vectors, one a column, in the row order `prow`, in which they are unit
    # lower trapezoidal: the reflector r is `I - V[:, r] * τ[r] * V[:, r]'`, and
    # `Q = H_1 ⋯ H_rank`, as for a dense `QR`. A reflector with a zero `τ` is the identity.
    V::SparseMatrixCSC{Tv,Ti}
    τ::Vector{Tv}
    # min(m, n)×n: the columns `pcol[1:rank]` of the matrix, which have a reflector, first,
    # in the rows 1:rank
    R::SparseMatrixCSC{Tv,Ti}
    prow::Vector{Ti}
    pcol::Vector{Ti}
    rank::Int
    # the factorization of the rows of `R`, which a solve with the adjoint of a matrix with
    # `rank < n` needs: see `row_factorization`
    rows::LazyFactorization{SparseQR{Tv,Ti}}
    # what `qr!` keeps of the matrix that was analyzed
    symbolic::QRSymbolic{Ti}
    SparseQR{Tv,Ti}(V, τ, R, prow, pcol, rank, symbolic) where {Tv,Ti<:Integer} =
        new{Tv,Ti}(V, τ, R, prow, pcol, rank, LazyFactorization{SparseQR{Tv,Ti}}(), symbolic)
end

Base.size(F::SparseQR) = (size(getfield(F, :V), 1), size(getfield(F, :R), 2))
LinearAlgebra.rank(F::SparseQR) = getfield(F, :rank)

# Every array that `F` holds, the index arrays too, and those of the factorization of the
# rows of `R` once a solve has stored it: a solve handed one of them as its output throws
# rather than overwrite what it reads. Before it is stored its arrays do not exist, so no
# output can be one of them, and a task that stores it after another has checked its output
# stores arrays that it has just allocated, which that output cannot share memory with.
# Until then `F` names its own arrays in their place, a second time, so that the tuple has
# one type and a check of an output allocates nothing.
function LinearAlgebra.aliasparts(F::SparseQR)
    G = @atomic :acquire getfield(F, :rows).factorization
    return (factor_arrays(F)..., factor_arrays(G === nothing ? F : G)...)
end

# The arrays of the factors of `F` alone, and of the analysis that `qr!` keeps. The
# factorization of the rows of `R` is only solved with as it is, never with its adjoint, so
# it keeps none of its own to name.
function factor_arrays(F::SparseQR)
    symbolic = getfield(F, :symbolic)
    return (LinearAlgebra.aliasparts(getfield(F, :V))..., getfield(F, :τ),
            LinearAlgebra.aliasparts(getfield(F, :R))..., getfield(F, :prow), getfield(F, :pcol),
            symbolic.colptr, symbolic.rowval, symbolic.q, symbolic.parent, symbolic.leftmost_column)
end

# A copy, and a factorization in another eltype, start without the factorization of the
# rows of `R`, which their first solve that needs it computes again. They share the
# analysis, which nothing writes: `qr!` replaces it, and every other array of the
# factorization that it is given.
Base.copy(F::SparseQR{Tv,Ti}) where {Tv,Ti} =
    SparseQR{Tv,Ti}(copy(getfield(F, :V)), copy(getfield(F, :τ)), copy(getfield(F, :R)),
                    copy(getfield(F, :prow)), copy(getfield(F, :pcol)), getfield(F, :rank),
                    getfield(F, :symbolic))

# the factorization in another eltype, with which a product with `Q` is computed for an
# operand of a wider one; the permutations are shared
LinearAlgebra.Factorization{T}(F::SparseQR{T}) where {T} = F

LinearAlgebra.Factorization{T}(F::SparseQR{<:Any,Ti}) where {T,Ti} =
    SparseQR{T,Ti}(convert(SparseMatrixCSC{T,Ti}, getfield(F, :V)),
                   convert(Vector{T}, getfield(F, :τ)),
                   convert(SparseMatrixCSC{T,Ti}, getfield(F, :R)), getfield(F, :prow),
                   getfield(F, :pcol), getfield(F, :rank), getfield(F, :symbolic))

Base.getproperty(F::SparseQR, name::Symbol) = name === :Q ? SparseQ(F) : getfield(F, name)

# the LQ factorization `F'` of the adjoint of the matrix, which `lq` returns
function Base.getproperty(F::AdjointFactorization{Tv,<:SparseQR{Tv}},
                          name::Symbol) where {Tv}
    G = getfield(F, :parent)
    name === :L && return copy(adjoint(getfield(G, :R)))
    name === :Q && return SparseQ(F)
    name === :prow && return getfield(G, :pcol)
    name === :pcol && return getfield(G, :prow)
    return getfield(F, name)
end

Base.propertynames(F::SparseQR, private::Bool = false) =
    private ? (:R, :Q, :prow, :pcol, :V, :τ, :rank) : (:R, :Q, :prow, :pcol)

Base.propertynames(F::AdjointFactorization{<:Any,<:SparseQR}, private::Bool = false) =
    private ? (:L, :Q, :prow, :pcol, :parent) : (:L, :Q, :prow, :pcol)

function Base.show(io::IO, mime::MIME"text/plain", F::SparseQR)
    summary(io, F)
    print(io, " of a ", size(F, 1), "×", size(F, 2), " matrix of rank ", getfield(F, :rank))
    print(io, "\nHouseholder vectors of Q:\n")
    show(io, mime, getfield(F, :V))
    print(io, "\nR factor:\n")
    show(io, mime, getfield(F, :R))
end

function Base.show(io::IO, mime::MIME"text/plain",
                   F::AdjointFactorization{<:Any,<:SparseQR})
    G = parent(F)
    summary(io, F)
    print(io, " of a ", size(F, 1), "×", size(F, 2), " matrix of rank ", getfield(G, :rank))
    print(io, "\nL factor:\n")
    show(io, mime, F.L)
    print(io, "\nHouseholder vectors of Q:\n")
    show(io, mime, getfield(G, :V))
end


# ---- The solver ----

"""
    SparseArrays.GenericSparseQR()

SparseArrays' solver of `qr`, written in Julia for a matrix of any shape and any concrete
element type whose numbers divide and have a square root. It is the default solver of `qr`
for every such matrix that no other solver takes: where SuiteSparse.jl is loaded, one of
`BigFloat` or of dual numbers, or with `Int16` indices, and where it is not, every one.
`qr(A; alg = SparseArrays.GenericSparseQR())` returns a [`SparseArrays.SparseQR`](@ref), in
the element type of dense `qr`: floating point for a matrix of integers or rationals. `lq`,
`\\` and `factorize` of a rectangular matrix, and `rank`, take the default solver of `qr`.

It is a Householder factorization, a column at a time, that keeps `Q` as sparse reflectors,
without supernodes or BLAS. A row that is not the pivot row of a column stays in every
reflector up to the root of the column elimination tree, so the reflectors of an `m×n`
matrix hold about `m - n` times the depth of that tree more entries than `R`: many times
the entries of `R` for a tall matrix, and of the order of `n^2` for a banded one. The solver
of SuiteSparse.jl, which eliminates such rows early, is faster and smaller for the matrices
that it takes.

Where the factors fill in, as for a matrix whose entries lie at random, the factorization
of a dense copy by LAPACK is faster and smaller, and `alg = SparseArrays.DenseSolver()`
computes it: `qr` of an 8000×4000 `Float64` matrix with five entries a row at random takes
44 s and 0.9 GiB with this solver, in any order of its columns, and 4.4 s and 0.25 GiB with
that keyword. Where they stay sparse it is the other way round: 0.13 s against 4.6 s for a
banded matrix of that size. The keywords are:

- `tol`: a column whose norm falls to `tol` or below during the factorization is treated as
  zero, which is how a rank-deficient matrix is detected, and what `rank(A; tol)` counts.
  The default is that of SPQR, `20 * (m + n) * eps(T) * maximum(norm, eachcol(A))`, with the
  `eps` of the floating-point type `T` that it factorizes in, and with `sqrt(eps(T))` in
  place of `20 * (m + n) * eps(T)` where that is smaller: for every `Float16` matrix, for a
  `Float32` one with `m + n > 144` and for a `Float64` one with `m + n > 3.3e6`. So no
  column of a matrix with a condition number below `1 / sqrt(eps(T))` is treated as zero.
  An element type that is not a floating-point type, such as a dual number, takes the
  `eps` of `Float64`. With `tol = 0` only a column that falls to exactly zero is treated
  as zero, and the factorization is that of dense `qr` up to the order of the rows and
  columns.
- `ordering`: the way to order the columns, which reduces the fill of the factors: `:auto`,
  the default column ordering for a matrix of 16 columns or more and the natural order for
  a smaller one, `:colamd`, that ordering at any size, `:natural`, the order of the matrix,
  or a `SparseArrays.ColumnOrdering`, which is taken at any size too. The default column
  ordering is COLAMD once SuiteSparse.jl is loaded, and a minimum degree ordering of
  SparseArrays without it.

`qr!(F, A)` factorizes another matrix in the `SparseQR` `F`, with these keywords and
`reuse_symbolic`, see [`SparseArrays.SparseQR`](@ref).

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.

# Examples
```jldoctest
julia> A = sparse([1.0 0 2; 0 1 0; 1 1 0; 0 0 1]);

julia> F = qr(A; alg = SparseArrays.GenericSparseQR());

julia> F.Q * F.R ≈ A[F.prow, F.pcol]
true

julia> F \\ [1.0, 2.0, 3.0, 4.0] ≈ Matrix(A) \\ [1.0, 2.0, 3.0, 4.0]
true
```
"""
struct GenericSparseQR <: SparseSolver end

is_builtin_solver(::GenericSparseQR) = true

# A `Symmetric` or `Hermitian` wrapper, which `qr` offers first, is not taken, so that the
# solver is handed the full matrix.
sparse_matrixtype(::typeof(qr), ::GenericSparseQR, ::Type{MT}) where {MT<:SparseMatrixCSC} =
    isconcretetype(eltype(MT)) ? anycsctype(MT) : nothing
refactorizetype(::SparseQR, ::Type{MT}) where {MT} = anycsctype(MT)

function sparse_factorize(f::typeof(qr), alg::GenericSparseQR, A::AbstractSparseMatrixCSC;
                          tol = nothing, ordering = :auto, kws...)
    isempty(kws) || throw_solver_keywords(f, alg, kws, (:tol, :ordering))
    return checkedsparseqr(A, tol, ordering)
end

# `qr(A)` with its keywords checked, in the element type of dense `qr`
function checkedsparseqr(A::AbstractSparseMatrixCSC{TvA}, tol, ordering) where {TvA}
    require_one_based_indexing(A)
    check_qr_tolerance(tol)
    Tv = LinearAlgebra._qreltype(TvA)
    q = column_factor_order(A, nothing, ordering)
    return householder_qr(A, Tv, qr_symbolic(A, q, ordering), qr_tolerance(A, Tv, tol))
end

check_qr_tolerance(tol) = tol === nothing || (tol isa Real && tol >= 0) ||
    throw(ArgumentError(lazy"`GenericSparseQR` takes as the `tol` of `qr` a nonnegative real number, the norm at or below which a column is treated as zero, not $(repr(tol))"))

# The tolerance in the type of the norms that it is compared with, where that is a
# floating-point type, so that the factorization is compiled once for an eltype. The default
# is `qr_relative_tolerance` times the largest norm of a column; a matrix that stores an
# Inf or a NaN takes the exact test.
qr_tolerance(A, ::Type{Tv}, tol::Real) where {Tv} =
    real(Tv) <: AbstractFloat ? convert(real(Tv), tol) : tol

function qr_tolerance(A::AbstractSparseMatrixCSC, ::Type{Tv}, ::Nothing) where {Tv}
    T = real(Tv)
    largest = zero(T)
    for j in axes(A, 2)
        largest = max(largest, convert(T, norm(view(A, :, j))))
    end
    isfinite(largest) || return zero(T)
    return convert(T, qr_relative_tolerance(A, T) * largest)
end

# The default tolerance of the factorization of `A` in the real type `T`, and the default
# `rtol` of `rank` where this solver factorizes, relative to the largest norm of a column:
# the rule of SPQR, `20 * (m + n) * eps`, with the `eps` of the arithmetic of the
# factorization, and at most `sqrt(eps)`. The rule of SPQR is made for double precision. It
# passes 1 for a `Float16` matrix with `m + n >= 52`, every column of which would then be
# treated as zero, and 0.07 for a `Float32` one with `m + n = 30000`. What the earlier
# columns leave of a column of a matrix with the condition number κ has a norm of at least
# the largest norm of a column over κ, so with the bound no column of a matrix with
# `κ < 1 / sqrt(eps)` is treated as zero, in any arithmetic; those are the matrices whose
# least-squares solution keeps half of its digits. A type that is not a floating-point
# type, such as a dual number, takes the `eps` of double precision, in which its values
# are usually computed.
function qr_relative_tolerance(A::AbstractMatrix, ::Type{T}) where {T}
    roundoff = roundoff_unit(T)
    return min(20 * sum(size(A)) * roundoff, sqrt(roundoff))
end

roundoff_unit(::Type{T}) where {T<:AbstractFloat} = eps(T)
roundoff_unit(::Type) = eps()

# `rank` factorizes in the eltype of dense `qr`
rank_rtol(::GenericSparseQR, A::AbstractMatrix) =
    qr_relative_tolerance(A, real(LinearAlgebra._qreltype(eltype(A))))


# ---- Symbolic analysis ----

# What the pattern of `A[:, q]` gives before any arithmetic, for `householder_qr`, with the
# `ordering` that found `q`. The tree is built with every column of `q` and every row of `A`
# checked to be in bounds.
function qr_symbolic(A::AbstractSparseMatrixCSC{<:Any,Ti}, q::Vector{Int}, ordering) where {Ti}
    m, n = size(A)
    rows = getrowval(A)
    parent = column_elimination_tree(A, q)
    leftmost_column = zeros(Int, m)
    @inbounds for k in 1:n, position in nzrange(A, q[k])
        i = rows[position]
        leftmost_column[i] == 0 && (leftmost_column[i] = k)
    end
    colptr = getcolptr(A)
    stored = Int(colptr[n + 1]) - 1
    return QRSymbolic{Ti}(Vector{Ti}(colptr), Vector{Ti}(view(rows, 1:stored)), q, parent,
                          leftmost_column, reflector_entries(parent, leftmost_column),
                          ordering isa Symbol ? ordering : :auto)
end

# The entries that the reflectors hold where every column gets one, from the tree alone: a
# reflector spans the rows whose first column is its own and those that the reflectors of
# its children hand up, which is all of theirs but the pivot row. Entries that cancel make
# it less, and a column without a reflector, which keeps its rows, can make it more.
function reflector_entries(parent::Vector{Int}, leftmost_column::Vector{Int})
    spanned = zeros(Int, length(parent))
    for k in leftmost_column
        k == 0 || (spanned[k] += 1)
    end
    total = 0
    # a column comes before its parent
    for k in eachindex(parent)
        total += spanned[k]
        parent[k] == 0 || spanned[k] <= 1 || (spanned[parent[k]] += spanned[k] - 1)
    end
    return total
end


# ---- Numeric factorization, a column at a time ----

# The reflectors that column k of `B = A[:, q]` needs, on `reach[top:end]`, in an order in
# which to apply them, where `top` is returned. `rows` are the rows with an entry in the
# column, and `leftmost_column[i]` is the first column of `B` with an entry in row i.
#
# Applying reflector j gives each row that it spans, in the columns after j, the union of
# their patterns, and its pivot row becomes row j of `R`. By induction that union lies
# within column j of the Cholesky factor `L` of `BᵀB`: a row of `B` with an entry in column
# j has its later entries in column j of `BᵀB`, and a row to which an earlier reflector c
# gave a pattern within column c of `L`, which holds j, has what it holds after j in column
# j of `L` as well. So reflector j changes column k only where `L[k, j]` is an entry: j is
# then in the row subtree of k, the columns on the paths of the column elimination tree
# `parent` from the first column of each row of the column up to k. The columns of a row are
# a clique of `BᵀB`, hence on one path, so each walk of `tree_path!` ends at k. The bound
# holds whichever of its rows a reflector takes as its pivot row, and for columns without a
# reflector, which merge no rows; it is not tight, so a reflector in the reach may leave the
# column as it is.
#
# A reflector spans rows whose later entries are all in ancestors of its column, so two
# reflectors of which neither column is an ancestor of the other span no common row, and
# commute: the order of the row subtree, every column before its ancestors, serves.
# `column_mark[j] == k` marks a column that is on the stack.
function reflector_reach!(reach::Vector{Int}, column_mark::Vector{Int},
                          parent::Vector{Int}, leftmost_column::Vector{Int}, rows,
                          positions, k::Int)
    column_mark[k] = k
    top = length(reach) + 1
    # a row of the column has its first column at or before k, on the path to k
    for position in positions
        first_column = leftmost_column[rows[position]]
        top = tree_path!(reach, column_mark, parent, first_column, k, top)
    end
    return top
end

# The QR factorization of `A[:, q]` in the eltype `Tv`. For column k, the entries of the
# column are scattered into the dense `work`, whose rows with an entry are `pattern`; the
# reflectors of its reach are applied, each a sparse dot product and a sparse update that
# may add rows to the pattern; the entries left in the pivot rows of earlier columns are
# column k of `R`, and those in the rows that are no pivot row yet make the reflector of
# column k, by `LinearAlgebra.reflector!`, so that the signs of `R` and `τ` are those of
# dense `qr`. The first of these rows becomes its pivot row.
#
# A column whose remaining entries have a norm of `tol` or less gets no reflector and no
# pivot row, and its remaining entries are dropped: it is not counted in the rank. A real
# column with a single remaining entry needs no reflection: the entry is its diagonal entry
# of `R`, and its `τ` is zero, as dense `qr` leaves the last row. Entries that are exactly
# zero are stored in neither factor.
#
# Rows keep the numbering of `A` until the end, when the pivot rows are numbered first, in
# the order of their columns, and the others after them: `V` is then unit lower trapezoidal.
# The columns without a reflector are moved after the others, which makes the leading
# `rank` columns of `R` upper triangular.
function householder_qr(A::AbstractSparseMatrixCSC{<:Any,Ti}, ::Type{Tv}, symbolic::QRSymbolic{Ti},
                        tol::Real) where {Tv,Ti}
    m, n = size(A)
    rows = getrowval(A)
    values = getnzval(A)
    # the analysis is that of the pattern of `A`, which the caller has checked, and was built
    # with every column of `q` and every row of `A` checked to be in bounds, which the loops
    # below rely on
    q = symbolic.q
    parent = symbolic.parent
    leftmost_column = symbolic.leftmost_column
    # V has room for the entries that the tree predicts, and R grows as `push!` grows a
    # vector
    predicted = symbolic.predicted
    predicted < typemax(Ti) || _throw_factor_overflow(Ti, "QR factors")
    V_colptr = Ti[1]
    V_rowval = Ti[]
    V_nzval = Tv[]
    τ = Tv[]
    R_colptr = Vector{Ti}(undef, n + 1)
    R_rowval = Ti[]
    R_nzval = Tv[]
    sizehint!(V_rowval, predicted); sizehint!(V_nzval, predicted)
    sizehint!(R_rowval, nnz(A)); sizehint!(R_nzval, nnz(A))
    # the pivot row of each reflector, and the reflector that each row and each column has,
    # or 0
    pivot_rows = Int[]
    reflector_of_row = zeros(Int, m)
    reflector_of_column = zeros(Int, n)
    zero_value = zero(Tv)
    unit_value = one(Tv)
    work = fill!(Vector{Tv}(undef, m), zero_value)
    row_mark = zeros(Int, m)
    pattern = Vector{Int}(undef, m)
    column_mark = zeros(Int, n)
    reach = Vector{Int}(undef, n)
    remainder_rows = Vector{Int}(undef, m)
    remainder = Vector{Tv}(undef, m)
    for k in 1:n
        positions = nzrange(A, q[k])
        top = reflector_reach!(reach, column_mark, parent, leftmost_column, rows,
                               positions, k)
        # A row enters the pattern once, so the pattern never holds more than the m rows,
        # whatever the column stores: `column_factor_order` has refused a column that
        # stores a row twice, and this loop does not rely on it. It checks its bounds.
        pattern_length = 0
        for position in positions
            i = rows[position]
            if row_mark[i] != k
                row_mark[i] = k
                pattern_length += 1
                pattern[pattern_length] = i
            end
            work[i] = values[position]
        end
        # `reach` holds columns of the tree, each reflector the rows of earlier patterns,
        # and a row enters the pattern once
        @inbounds for t in top:n
            r = reflector_of_column[reach[t]]
            (r == 0 || iszero(τ[r])) && continue
            stored = Int(V_colptr[r]):(Int(V_colptr[r + 1]) - 1)
            # the adjoint of the reflector is applied, as `Qᴴ` is to the matrix, and its
            # rows enter the pattern
            pattern_length = reflect_entries!(work, 1, V_nzval, V_rowval, stored,
                                              conj(τ[r]), Tv, (row_mark, pattern, k),
                                              pattern_length)
        end
        # column k of R, and what is left for its reflector, the first of its rows first
        R_colptr[k] = length(R_rowval) + 1
        remainder_length = 0
        @inbounds for t in 1:pattern_length
            i = pattern[t]
            value = work[i]
            work[i] = zero_value
            iszero(value) && continue
            r = reflector_of_row[i]
            if r != 0
                push!(R_rowval, r)
                push!(R_nzval, value)
            else
                remainder_length += 1
                first_position = remainder_length
                if remainder_length > 1 && i < remainder_rows[1]
                    remainder_rows[remainder_length] = remainder_rows[1]
                    remainder[remainder_length] = remainder[1]
                    first_position = 1
                end
                remainder_rows[first_position] = i
                remainder[first_position] = value
            end
        end
        # every remaining entry is nonzero, so only a positive tolerance needs their norm
        remaining = view(remainder, 1:remainder_length)
        if remainder_length > 0 && (iszero(tol) || !(norm(remaining) <= tol))
            push!(pivot_rows, remainder_rows[1])
            r = length(pivot_rows)
            reflector_of_row[remainder_rows[1]] = r
            reflector_of_column[k] = r
            τk = remainder_length == 1 && Tv <: Real ? zero_value :
                                                       LinearAlgebra.reflector!(remaining)
            push!(τ, τk)
            push!(R_rowval, r)
            push!(R_nzval, remainder[1])
            push!(V_rowval, remainder_rows[1])
            push!(V_nzval, unit_value)
            @inbounds for t in 2:remainder_length
                iszero(remainder[t]) && continue
                push!(V_rowval, remainder_rows[t])
                push!(V_nzval, remainder[t])
            end
            # the next column of V, and below of R, can still start at an index of type Ti
            length(V_rowval) < typemax(Ti) || _throw_factor_overflow(Ti, "QR factors")
            push!(V_colptr, length(V_rowval) + 1)
        end
        length(R_rowval) < typemax(Ti) || _throw_factor_overflow(Ti, "QR factors")
    end
    R_colptr[n + 1] = length(R_rowval) + 1
    rank = length(pivot_rows)

    # the position of each row in `prow`, which a pivot row has already
    prow = Vector{Ti}(undef, m)
    row_position = reflector_of_row
    next_position = rank
    @inbounds for i in 1:m
        if row_position[i] == 0
            next_position += 1
            row_position[i] = next_position
        end
        prow[row_position[i]] = i
    end
    @inbounds for position in eachindex(V_rowval)
        V_rowval[position] = row_position[V_rowval[position]]
    end
    # the columns with a reflector first, each kind in the order of the factorization
    column_order = Vector{Int}(undef, n)
    dead_position = rank
    moved = false
    @inbounds for k in 1:n
        r = reflector_of_column[k]
        if r == 0
            dead_position += 1
            column_order[dead_position] = k
        else
            column_order[r] = k
            moved |= r != k
        end
    end
    pcol = Vector{Ti}(undef, n)
    @inbounds for t in 1:n
        pcol[t] = q[column_order[t]]
    end
    # the factors keep no more room than their entries need
    for v in (V_rowval, V_nzval, R_rowval, R_nzval)
        sizehint!(v, length(v); shrink = true)
    end
    V = _sortrows!(SparseMatrixCSC{Tv,Ti}(m, rank, V_colptr, V_rowval, V_nzval))
    R = SparseMatrixCSC{Tv,Ti}(min(m, n), n, R_colptr, R_rowval, R_nzval)
    moved && (R = getindex_cols(R, column_order))
    return SparseQR{Tv,Ti}(V, τ, _sortrows!(R), prow, pcol, rank, symbolic)
end


# ---- Refactorization ----

# `qr!(F, A)`: the factorization of `A` in `F`, in the element and index types of `F`.
#
# Where `A` has the pattern of the matrix that `F` analyzed, and the call names no ordering,
# the factorization takes the order of the columns and the analysis that `F` keeps. A matrix
# of another pattern, or any matrix with `reuse_symbolic = false` or a named `ordering`, is
# ordered and analyzed anew, by the ordering of the call or else the one that `F` was
# computed with. The default `tol` is that of `qr` for `A`, whatever `F` was computed with:
# it is a norm, which belongs to the matrix.
#
# The factors of a QR factorization store no entry that is exactly zero and no reflector
# for a column that is treated as zero, so their patterns follow the values, and they are
# built anew. `F` takes them once they are complete, and until then is as it was, whatever
# throws. It then starts without the factorization of the rows of `R`, which belonged to
# the matrix that it factorized.
function qr_refactorize!(F::SparseQR{Tv,Ti}, A::AbstractSparseMatrixCSC, tol, ordering,
                         reuse_symbolic::Bool) where {Tv,Ti}
    size(A) == size(F) ||
        throw(DimensionMismatch(lazy"`qr!` factorizes a matrix of the size of the factorization, $(size(F, 1))×$(size(F, 2)), not a $(size(A, 1))×$(size(A, 2)) one; `qr` computes a new factorization"))
    check_qr_tolerance(tol)
    B = A isa AbstractSparseMatrixCSC{<:Any,Ti} ? A : convert(SparseMatrixCSC{eltype(A),Ti}, A)
    symbolic = getfield(F, :symbolic)
    if !(reuse_symbolic && ordering === :auto && samepattern(B, symbolic))
        named = ordering === :auto ? symbolic.ordering : ordering
        symbolic = qr_symbolic(B, column_factor_order(B, nothing, named), named)
    end
    G = householder_qr(B, Tv, symbolic, qr_tolerance(B, Tv, tol))
    setfield!(F, :V, getfield(G, :V))
    setfield!(F, :τ, getfield(G, :τ))
    setfield!(F, :R, getfield(G, :R))
    setfield!(F, :prow, getfield(G, :prow))
    setfield!(F, :pcol, getfield(G, :pcol))
    setfield!(F, :rank, getfield(G, :rank))
    setfield!(F, :rows, getfield(G, :rows))
    setfield!(F, :symbolic, symbolic)
    return F
end

# whether `A` stores the pattern that was analyzed, entry for entry
function samepattern(A::AbstractSparseMatrixCSC, symbolic::QRSymbolic)
    colptr = getcolptr(A)
    colptr == symbolic.colptr || return false
    return view(getrowval(A), 1:(Int(colptr[end]) - 1)) == symbolic.rowval
end

function sparse_refactorize!(::typeof(qr), F::SparseQR, A::AbstractSparseMatrixCSC; tol = nothing,
                             ordering = :auto, reuse_symbolic::Bool = true, kws...)
    isempty(kws) || throw_solver_keywords(qr!, GenericSparseQR(), kws, (:tol, :ordering, :reuse_symbolic))
    return qr_refactorize!(F, A, tol, ordering, reuse_symbolic)
end


# ---- Products with `Q` ----

# The determinant of `Q`, the product of those of its reflectors. A reflector `I - v*τ*v'`
# that is unitary has `v'v == 2real(τ)/abs2(τ)`, so its determinant `1 - τ*v'v` is
# `-τ/conj(τ)`, that is -1 for a real `τ` and `-sign(τ)^2` for a complex one.
sparse_qdet(F::SparseQR{Tv}) where {Tv} =
    prod(τ -> iszero(τ) ? one(τ) : -sign(τ)^2, getfield(F, :τ); init = one(Tv))

# From this many columns on, `Q` is applied to a dense matrix through the rows of the
# transpose of a block of its columns, which `reflect_rows!` runs down contiguously where
# `reflect_column!` gathers the entries of a column: several times faster (measured), for a
# copy of the block of at most `REFLECT_BLOCK` columns.
const REFLECT_ROWS_MIN = 4

const REFLECT_BLOCK = 64

# throws unless the reflectors `V`, `τ` can be applied to an array with `rows` rows
@inline check_reflectors(V::SparseMatrixCSC, τ::Vector, rows::Int) =
    length(τ) == size(V, 2) && size(V, 1) == rows ||
        throw(DimensionMismatch(lazy"the reflectors of Q have $(size(V, 1)) rows and $(size(V, 2)) columns, but the operand has $rows and there are $(length(τ)) coefficients"))

# `a * b + c`. A fused product and sum saves the temporary of the product for a `BigFloat`,
# and is slower for a hardware float (both measured), so only the first takes it.
@inline mul_add(a, b, c) = a * b + c

@inline mul_add(a::T, b::T, c::T) where {T<:Union{BigFloat,Complex{BigFloat}}} =
    muladd(a, b, c)

# The product `v' * y` of a reflector, whose stored entries are `stored`, with the column
# `column` of `Y`, in the eltype `S`. For a hardware float the sum is kept in four parts,
# which takes its additions off one chain of dependent ones, about a quarter faster
# (measured), and rounds it in another order than one sum would. The bounds are the
# caller's: `stored` are entries of a reflector, whose rows are rows of `Y`.
@inline function reflector_dot(V_nzval::Vector, V_rowval::Vector, stored::UnitRange{Int},
                               Y::AbstractVecOrMat, column::Int, ::Type{S}) where {S}
    sum = zero(S)
    @inbounds for position in stored
        sum = mul_add(conj(V_nzval[position]), Y[V_rowval[position], column], sum)
    end
    return sum
end

@inline function reflector_dot(V_nzval::Vector, V_rowval::Vector, stored::UnitRange{Int},
                               Y::AbstractVecOrMat, column::Int,
                               ::Type{S}) where {S<:BlasFloat}
    sum1 = sum2 = sum3 = sum4 = zero(S)
    position = first(stored)
    @inbounds while position + 3 <= last(stored)
        sum1 += conj(V_nzval[position]) * Y[V_rowval[position], column]
        sum2 += conj(V_nzval[position + 1]) * Y[V_rowval[position + 1], column]
        sum3 += conj(V_nzval[position + 2]) * Y[V_rowval[position + 2], column]
        sum4 += conj(V_nzval[position + 3]) * Y[V_rowval[position + 3], column]
        position += 4
    end
    @inbounds while position <= last(stored)
        sum1 += conj(V_nzval[position]) * Y[V_rowval[position], column]
        position += 1
    end
    return (sum1 + sum2) + (sum3 + sum4)
end

# Apply the reflector `I - v * coefficient * v'` to the column `column` of `Y`, in the
# eltype `S`, where `stored` are the stored entries of `v`. A column whose product with `v`
# is zero, or underflows to zero with the coefficient, is left as it is, also in the signs
# of its zeros. The factors are in this order for a product that does not commute.
#
# The factorization passes as `marks` the marks of the rows of its work column, the pattern
# of that column and the number of the column, and as `pattern_length` the length of the
# pattern: the rows of a reflector that changes the column enter the pattern, and the new
# length is returned. A product with `Q` passes `nothing`. The bounds are the caller's, as
# for `reflector_dot`, and those of a pattern that every row enters once.
@inline function reflect_entries!(Y::AbstractVecOrMat, column::Int, V_nzval::Vector,
                                  V_rowval::Vector, stored::UnitRange{Int}, coefficient,
                                  ::Type{S}, marks::M = nothing,
                                  pattern_length::Int = 0) where {S,M}
    projection = reflector_dot(V_nzval, V_rowval, stored, Y, column, S)
    iszero(projection) && return pattern_length
    projection = -(coefficient * projection)
    iszero(projection) && return pattern_length
    @inbounds for position in stored
        i = Int(V_rowval[position])
        pattern_length = enter_pattern!(marks, i, pattern_length)
        Y[i, column] = mul_add(V_nzval[position], projection, Y[i, column])
    end
    return pattern_length
end

@inline enter_pattern!(::Nothing, i::Int, pattern_length::Int) = pattern_length

@inline function enter_pattern!((row_mark, pattern, k)::Tuple{Vector{Int},Vector{Int},Int},
                                i::Int, pattern_length::Int)
    @inbounds if row_mark[i] != k
        row_mark[i] = k
        pattern_length += 1
        pattern[pattern_length] = i
    end
    return pattern_length
end

# Overwrite the column `column` of `Y` with `Q * Y[:, column]`, or with `Qᴴ * Y[:, column]`
# for `adj`, where `Q = H_1 ⋯ H_rank` is given by its reflectors `V` and `τ`: `Q` applies
# them in decreasing order, and `Qᴴ` in increasing order with `conj(τ)`. `Y` has at least
# the rows of `V`, in the row order of the factorization, and any eltype that its eltype
# promotes to.
function reflect_column!(Y::AbstractVecOrMat, column::Int, V::SparseMatrixCSC, τ::Vector,
                         adj::Bool)
    V_colptr = getcolptr(V)
    V_rowval = getrowval(V)
    V_nzval = getnzval(V)
    count = length(τ)
    S = promote_type(eltype(V), eltype(Y))
    # the rows of `V` are rows of `Y`, and `V` has a column for each coefficient
    check_reflectors(V, τ, size(V, 1))
    checkbounds(Y, 1:size(V, 1), column)
    @inbounds for r in (adj ? (1:1:count) : (count:-1:1))
        τr = τ[r]
        iszero(τr) && continue
        stored = Int(V_colptr[r]):(Int(V_colptr[r + 1]) - 1)
        reflect_entries!(Y, column, V_nzval, V_rowval, stored, adj ? conj(τr) : τr, S)
    end
    return Y
end

# The products of a reflector, whose stored entries are `stored`, with each row of `C`, on
# `projection[1:size(C, 1)]`: with `transposed`, where a row holds a column `y`, `v' * y`,
# which is summed as `reflector_dot` sums it, to the bit; otherwise the product of the row
# with `v`. For a hardware float `projection` also holds the three other partial sums of
# each row, after the first ones.
@inline function reflector_dots!(projection::Vector{S}, C::AbstractMatrix, V_nzval::Vector,
                                 V_rowval::Vector, stored::UnitRange{Int},
                                 transposed::Bool) where {S}
    rows = size(C, 1)
    @inbounds for i in 1:rows
        projection[i] = zero(S)
    end
    @inbounds for position in stored
        j = V_rowval[position]
        v = V_nzval[position]
        if transposed
            w = conj(v)
            for i in 1:rows
                projection[i] = mul_add(w, C[i, j], projection[i])
            end
        else
            for i in 1:rows
                projection[i] = mul_add(C[i, j], v, projection[i])
            end
        end
    end
    return projection
end

@inline function reflector_dots!(projection::Vector{S}, C::AbstractMatrix, V_nzval::Vector,
                                 V_rowval::Vector, stored::UnitRange{Int},
                                 transposed::Bool) where {S<:BlasFloat}
    rows = size(C, 1)
    @inbounds for i in 1:4rows
        projection[i] = zero(S)
    end
    # the entries in whole groups of four go to the four partial sums in turn, and the
    # others to the first; a loop for each entry is faster than one for four (measured)
    position = first(stored)
    @inbounds while position + 3 <= last(stored)
        for part in 0:3
            j = V_rowval[position + part]
            v = transposed ? conj(V_nzval[position + part]) : V_nzval[position + part]
            offset = part * rows
            for i in 1:rows
                projection[offset + i] += v * C[i, j]
            end
        end
        position += 4
    end
    @inbounds while position <= last(stored)
        j = V_rowval[position]
        v = transposed ? conj(V_nzval[position]) : V_nzval[position]
        for i in 1:rows
            projection[i] += v * C[i, j]
        end
        position += 1
    end
    @inbounds for i in 1:rows
        projection[i] = (projection[i] + projection[rows + i]) +
                        (projection[2rows + i] + projection[3rows + i])
    end
    return projection
end

# the numbers of scratch space that `reflector_dots!` needs in the eltype `S` for `rows`
# rows
projection_length(::Type{S}, rows::Int) where {S} = S <: BlasFloat ? 4rows : rows

# Overwrite `C` with `C * Q`, or with `C * Qᴴ` for `adj`. With `transposed`, `C` holds the
# transpose of a matrix `B`, and is overwritten with that of `Q * B`, or of `Qᴴ * B` for
# `adj`: `C * transpose(Q)` and `C * conj(Q)`, in which the reflectors are conjugated.
# `C * Q` and `C * conj(Q)` apply the reflectors in increasing order from the right, the
# other two in decreasing order, each to the columns of `C` that it spans, which are
# contiguous; `adj` takes `conj(τ)`. A transposed column gets the arithmetic of
# `reflect_column!`, to the bit: the same products, with their factors in the same order,
# summed in the same order.
function reflect_rows!(C::AbstractMatrix, V::SparseMatrixCSC, τ::Vector, adj::Bool,
                       transposed::Bool = false)
    S = promote_type(eltype(V), eltype(C))
    projection = Vector{S}(undef, projection_length(S, size(C, 1)))
    return reflect_rows!(C, V, τ, adj, transposed, projection)
end

# `projection` is scratch space: `projection_length` numbers of the eltype of the product
function reflect_rows!(C::AbstractMatrix, V::SparseMatrixCSC, τ::Vector, adj::Bool,
                       transposed::Bool, projection::Vector{S}) where {S}
    V_colptr = getcolptr(V)
    V_rowval = getrowval(V)
    V_nzval = getnzval(V)
    count = length(τ)
    row_count = size(C, 1)
    # the rows of `V` are columns of `C`
    check_reflectors(V, τ, size(C, 2))
    length(projection) >= projection_length(S, row_count) ||
        throw(DimensionMismatch(lazy"the scratch space holds $(length(projection)) numbers, but the operand has $row_count rows"))
    @inbounds for r in (adj == transposed ? (1:1:count) : (count:-1:1))
        τr = τ[r]
        iszero(τr) && continue
        stored = Int(V_colptr[r]):(Int(V_colptr[r + 1]) - 1)
        reflector_dots!(projection, C, V_nzval, V_rowval, stored, transposed)
        coefficient = adj ? conj(τr) : τr
        # a row whose projection is zero, before or after it is scaled, stays as it is,
        # also in the sign of a zero, as `reflect_entries!` leaves a column
        if transposed
            # the reflector `I - v * coefficient * v'` from the left of each column
            for i in 1:row_count
                p = projection[i]
                projection[i] = ifelse(iszero(p), p, -(coefficient * p))
            end
            for position in stored
                j = V_rowval[position]
                v = V_nzval[position]
                for i in 1:row_count
                    c = C[i, j]
                    C[i, j] = ifelse(iszero(projection[i]), c, mul_add(v, projection[i], c))
                end
            end
        else
            # and from the right of each row
            for i in 1:row_count
                p = projection[i]
                projection[i] = ifelse(iszero(p), p, -(p * coefficient))
            end
            for position in stored
                j = V_rowval[position]
                v = conj(V_nzval[position])
                for i in 1:row_count
                    c = C[i, j]
                    C[i, j] = ifelse(iszero(projection[i]), c, mul_add(projection[i], v, c))
                end
            end
        end
    end
    return C
end

# a block for the transpose of up to `REFLECT_BLOCK` of `columns` columns with `rows` rows
reflect_block(::Type{T}, columns::Int, rows::Int) where {T} =
    Matrix{T}(undef, min(columns, REFLECT_BLOCK), rows)

# `op` is only compared, and is left unspecialized: the shared layer passes one that it does
# not know at compile time, and a call that had to pick a specialization for it would not
# trim.
function sparse_qmul!(B::StridedVecOrMat{T}, F::SparseQR{T}, op) where {T}
    require_one_based_indexing(B)
    V = getfield(F, :V)
    τ = getfield(F, :τ)
    m = size(V, 1)
    size(B, 1) == m ||
        throw(DimensionMismatch(lazy"Q is $m×$m, but the operand has $(size(B, 1)) rows"))
    columns = size(B, 2)
    if columns < REFLECT_ROWS_MIN
        for column in 1:columns
            reflect_column!(B, column, V, τ, op === adjoint)
        end
        return B
    end
    # a block of columns at a time, transposed
    block = reflect_block(T, columns, m)
    for first_column in 1:REFLECT_BLOCK:columns
        count = min(REFLECT_BLOCK, columns - first_column + 1)
        rows_of_block = view(block, 1:count, :)
        for t in 1:count, i in 1:m
            rows_of_block[t, i] = B[i, first_column + t - 1]
        end
        reflect_rows!(rows_of_block, V, τ, op === adjoint, true)
        for t in 1:count, i in 1:m
            B[i, first_column + t - 1] = rows_of_block[t, i]
        end
    end
    return B
end

function sparse_rmulq!(C::StridedMatrix{T}, F::SparseQR{T}, op) where {T}
    require_one_based_indexing(C)
    V = getfield(F, :V)
    size(C, 2) == size(V, 1) ||
        throw(DimensionMismatch(lazy"Q is $(size(V, 1))×$(size(V, 1)), but the operand has $(size(C, 2)) columns"))
    return reflect_rows!(C, V, getfield(F, :τ), op === adjoint)
end


# ---- Solves with the factorization ----

# The workspace of a `SparseQR`: the vector `y` in which a solve permutes a column of the
# right-hand side, and for a right-hand side of `REFLECT_ROWS_MIN` columns or more the
# `block` that holds the transpose of up to `REFLECT_BLOCK` of them, with the scratch space
# `projection` of `reflect_rows!`, of `projection_length` numbers. The block is made by
# the first solve that needs it, and replaced by a larger one where a later solve needs
# more.
mutable struct SparseQRWorkspace{T}
    const y::Vector{T}
    block::Matrix{T}
    const projection::Vector{T}
end

LinearAlgebra.aliasparts(ws::SparseQRWorkspace) = (ws.y, ws.block, ws.projection)

sparse_workspace(F::SparseQR{Tv}) where {Tv} =
    SparseQRWorkspace(Vector{Tv}(undef, max(size(F)...)), Matrix{Tv}(undef, 0, 0), Tv[])

# The vector, the block and the scratch space with which `columns` columns are solved in the
# eltype `T`, the vector of length `len` and the block of `rows` columns: those of a
# workspace of that eltype, grown where they are too small, and otherwise new ones. A few
# columns are solved without a block, which is then left as it is, or empty.
function solve_buffers(ws::SparseQRWorkspace{T}, ::Type{T}, len::Int, rows::Int,
                       columns::Int) where {T}
    length(ws.y) >= len || resize!(ws.y, len)
    columns < REFLECT_ROWS_MIN && return ws.y, ws.block, ws.projection
    count = min(columns, REFLECT_BLOCK)
    if size(ws.block, 1) < count || size(ws.block, 2) < rows
        ws.block = Matrix{T}(undef, max(count, size(ws.block, 1)),
                             max(rows, size(ws.block, 2)))
    end
    scratch = projection_length(T, count)
    length(ws.projection) >= scratch || resize!(ws.projection, scratch)
    return ws.y, ws.block, ws.projection
end

function solve_buffers(ws, ::Type{T}, len::Int, rows::Int, columns::Int) where {T}
    blocked = columns >= REFLECT_ROWS_MIN
    count = blocked ? min(columns, REFLECT_BLOCK) : 0
    block = Matrix{T}(undef, count, blocked ? rows : 0)
    return Vector{T}(undef, len), block, Vector{T}(undef, projection_length(T, count))
end

# A `SparseQR` is a `SparseFactorization`, which takes `\`, `/` and `ldiv!` from this, with
# the sparse right-hand sides solved a block of dense columns at a time. It solves in the
# eltype of `X` and `B`, which may be wider than that of `F`, as `sparse_ldiv_widens`
# declares. `A^T == conj(A')`, so a transposed solve is the adjoint solve of the conjugate
# of the right-hand side, conjugated.
function sparse_ldiv!(X::StridedVecOrMat{T}, F::SparseQR, B::StridedVecOrMat{T}, op::Op;
                      workspace::Union{Nothing,SparseQRWorkspace} = nothing) where {T,Op}
    require_one_based_indexing(X, B)
    m, n = op === identity ? size(F) : reverse(size(F))
    size(B, 1) == m ||
        throw(DimensionMismatch(lazy"the factorization solves for $m rows, but the right-hand side has $(size(B, 1))"))
    size(X, 1) == n && size(X, 2) == size(B, 2) ||
        throw(DimensionMismatch(lazy"the output has size $(size(X)), but the solution has $n rows and $(size(B, 2)) columns"))
    isconcretetype(T) || return abstract_eltype_solve!(X, F, B, op, workspace)
    # the right-hand side is read while the workspace is written
    _checkworkspace(workspace, B)
    buffers = solve_buffers(workspace, T, max(m, n), size(F, 1), size(B, 2))
    op === identity && return least_squares_solve!(X, F, B, buffers...)
    conjugated = op !== adjoint && !(eltype(F) <: Real)
    return minimum_norm_solve!(X, F, B, conjugated, buffers...)
end

sparse_ldiv_widens(::SparseQR) = true

# Arrays of an abstract eltype, such as a `Vector{Any}`, hold no zero to start a sum with:
# the right-hand side is solved in the eltype that its elements and that of `F` promote to,
# as a right-hand side of that eltype is, and `X` is written last.
function abstract_eltype_solve!(X::StridedVecOrMat, F::SparseQR{Tv}, B::StridedVecOrMat,
                                op::Op, workspace) where {Tv,Op}
    S = mapreduce(typeof, promote_type, B; init = Tv)
    isconcretetype(S) ||
        throw(ArgumentError(lazy"a `SparseQR{$Tv}` solves a right-hand side of the eltype $(eltype(B)) in the eltype that its elements promote to with $Tv, and these promote to $S, which is not a concrete type; convert the right-hand side to one"))
    Y = copyto!(Array{S}(undef, size(B)), B)
    Z = sparse_ldiv!(Array{S}(undef, size(X)), F, Y, op; workspace)
    return copyto!(X, Z)
end

# the leading `rank` columns of `R`, which are upper triangular with a nonzero diagonal
leading_triangle(F::SparseQR) = view(getfield(F, :R), :, 1:getfield(F, :rank))

# Throws unless `X`, `B`, the scratch vector `y` and the `block` have the rows and columns
# that a solve with `F`, or for `adj` with its adjoint, reads and writes: `X` and `B` as
# many columns as each other, and the block, for a `blocked` solve, a row for each of up to
# `REFLECT_BLOCK` of them and a column for each row of `F`. The solves below index them
# without checks; `prow` and `pcol` are permutations of the rows and the columns, and `V`
# and `R` have the rows and columns of `F`.
@inline function check_solve_sizes(X, F::SparseQR, B, y::Vector, block::Matrix,
                                   blocked::Bool, adj::Bool)
    m, n = adj ? reverse(size(F)) : size(F)
    size(B, 1) == m && size(X, 1) == n && size(X, 2) == size(B, 2) &&
        length(y) >= max(m, n) ||
        throw(DimensionMismatch(lazy"a solve with a $(size(F, 1))×$(size(F, 2)) factorization got a right-hand side of size $(size(B)), an output of size $(size(X)) and $(length(y)) elements of scratch space"))
    !blocked || (size(block, 1) >= min(size(B, 2), REFLECT_BLOCK) &&
                 size(block, 2) >= size(F, 1)) ||
        throw(DimensionMismatch(lazy"a solve of $(size(B, 2)) columns with a factorization of $(size(F, 1)) rows got a block of size $(size(block))"))
    return nothing
end

# The least-squares solution of `A * X = B`, a basic one where `A` is rank deficient or
# wide: with `A[prow, pcol] = Q * R`, the leading triangle of `R` is solved with the first
# `rank` entries of `Qᴴ * B[prow, :]`, and the solution is zero in the columns of `A`
# without a reflector. A few columns are solved one at a time in `y`; more go a block at a
# time through the rows of the transpose of the block. Either reads the columns of `B`
# before it writes those of `X`, so `X` may be `B`.
function least_squares_solve!(X::AbstractVecOrMat, F::SparseQR, B::AbstractVecOrMat,
                              y::Vector, block::Matrix, projection::Vector)
    blocked = size(B, 2) >= REFLECT_ROWS_MIN
    check_solve_sizes(X, F, B, y, block, blocked, false)
    m, n = size(F)
    V = getfield(F, :V)
    τ = getfield(F, :τ)
    prow = getfield(F, :prow)
    pcol = getfield(F, :pcol)
    rank = getfield(F, :rank)
    triangle = leading_triangle(F)
    solved = view(y, 1:rank)
    columns = size(B, 2)
    step = blocked ? REFLECT_BLOCK : 1
    @inbounds for first_column in 1:step:columns
        count = min(step, columns - first_column + 1)
        if blocked
            rows_of_block = view(block, 1:count, 1:m)
            for t in 1:count, i in 1:m
                rows_of_block[t, i] = B[prow[i], first_column + t - 1]
            end
            reflect_rows!(rows_of_block, V, τ, true, true, projection)
        end
        for t in 1:count
            column = first_column + t - 1
            if !blocked
                for i in 1:m
                    y[i] = B[prow[i], column]
                end
                reflect_column!(y, 1, V, τ, true)
            else
                for j in 1:rank
                    y[j] = block[t, j]
                end
            end
            rank == 0 || _trimatdiv!(solved, true, false, identity, triangle, solved)
            for j in 1:rank
                X[pcol[j], column] = y[j]
            end
            for j in (rank + 1):n
                X[pcol[j], column] = zero(eltype(X))
            end
        end
    end
    return X
end

# The least-squares solution of minimum norm of `A' * X = B`: with `A' = P * R' * Q' * P'`
# for the permutations of `pcol` and `prow`, `X[prow, :] = Q * [W; 0]`, where `W` is the
# least-squares solution of `R[1:rank, :]' * W = B[pcol, :]`. Those rows of `R` have full
# rank. With a reflector in every column they are a triangle, which is solved by
# substitution; otherwise their own factorization solves them. The columns go one at a time
# or a block at a time, as in `least_squares_solve!`, and `X` may be `B`. With `conjugated`
# it is the solution of `transpose(A) * X = B`, which is the conjugate of that of
# `A' * X = conj(B)`: `B` is conjugated as it is read, and `X` as it is written.
function minimum_norm_solve!(X::AbstractVecOrMat, F::SparseQR, B::AbstractVecOrMat,
                             conjugated::Bool, y::Vector, block::Matrix,
                             projection::Vector)
    blocked = size(B, 2) >= REFLECT_ROWS_MIN
    check_solve_sizes(X, F, B, y, block, blocked, true)
    m, n = size(F)
    V = getfield(F, :V)
    τ = getfield(F, :τ)
    prow = getfield(F, :prow)
    pcol = getfield(F, :pcol)
    rank = getfield(F, :rank)
    W = rank < n ? rows_least_squares(F, B, conjugated) : nothing
    triangle = leading_triangle(F)
    solved = view(y, 1:rank)
    columns = size(B, 2)
    step = blocked ? REFLECT_BLOCK : 1
    @inbounds for first_column in 1:step:columns
        count = min(step, columns - first_column + 1)
        for t in 1:count
            column = first_column + t - 1
            if W === nothing
                for j in 1:n
                    b = B[pcol[j], column]
                    y[j] = conjugated ? conj(b) : b
                end
                rank == 0 || _trimatdiv!(solved, true, false, adjoint, triangle, solved)
            else
                for j in 1:rank
                    y[j] = W[j, column]
                end
            end
            if !blocked
                for i in (rank + 1):m
                    y[i] = zero(eltype(y))
                end
                reflect_column!(y, 1, V, τ, false)
                for i in 1:m
                    X[prow[i], column] = conjugated ? conj(y[i]) : y[i]
                end
            else
                for j in 1:rank
                    block[t, j] = y[j]
                end
                for i in (rank + 1):m
                    block[t, i] = zero(eltype(y))
                end
            end
        end
        if blocked
            rows_of_block = view(block, 1:count, 1:m)
            reflect_rows!(rows_of_block, V, τ, false, true, projection)
            for t in 1:count, i in 1:m
                x = rows_of_block[t, i]
                X[prow[i], first_column + t - 1] = conjugated ? conj(x) : x
            end
        end
    end
    return X
end

# The QR factorization of `R[1:rank, :]'`, which has full column rank and is not a triangle
# where `rank < n`: computed by the first solve that needs it, and kept. It does not treat
# any of its columns as zero.
function row_factorization(F::SparseQR{Tv,Ti}) where {Tv,Ti}
    lazy = getfield(F, :rows)
    G = @atomic :acquire lazy.factorization
    G === nothing || return G
    n = size(F, 2)
    rank = getfield(F, :rank)
    # the rows of `R` past `rank` are empty, so the leading columns of its adjoint hold all
    # of its entries
    Rᴴ = copy(adjoint(getfield(F, :R)))
    rows = SparseMatrixCSC{Tv,Ti}(n, rank, resize!(getcolptr(Rᴴ), rank + 1), getrowval(Rᴴ),
                                  getnzval(Rᴴ))
    G = checkedsparseqr(rows, 0, :auto)
    @atomic :release lazy.factorization = G
    return G
end

# the least-squares solution `W` of `R[1:rank, :]' * W = B[pcol, :]`, or for `conjugated`
# with the conjugate of `B`
function rows_least_squares(F::SparseQR, B::AbstractVecOrMat, conjugated::Bool)
    n = size(F, 2)
    pcol = getfield(F, :pcol)
    rank = getfield(F, :rank)
    C = Matrix{eltype(B)}(undef, n, size(B, 2))
    # `B` has the n columns of `F` as rows, which the caller has checked
    @inbounds for column in axes(B, 2), j in 1:n
        b = B[pcol[j], column]
        C[j, column] = conjugated ? conj(b) : b
    end
    W = Matrix{eltype(B)}(undef, rank, size(B, 2))
    buffers = solve_buffers(nothing, eltype(B), n, n, size(B, 2))
    return least_squares_solve!(W, row_factorization(F), C, buffers...)
end
