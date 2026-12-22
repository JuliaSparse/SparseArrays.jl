# This file is a part of Julia. License is MIT: https://julialang.org/license

# The Bunch-Kaufman factorization of a sparse symmetric or Hermitian matrix, which may be
# indefinite, written in Julia: A[p, p] = L * D * Lᴴ, or L * D * Lᵀ for a complex symmetric
# matrix, with L unit lower triangular and D block diagonal with blocks of order 1 and 2.
# The pivots are chosen by partial pivoting (J. R. Bunch and L. Kaufman, "Some stable
# methods for calculating inertia and solving symmetric linear systems", Math. Comp.
# 31(137), 1977, pp. 163-179) or by rook pivoting (C. Ashcraft, R. G. Grimes and
# J. G. Lewis, "Accurate symmetric indefinite linear equation solvers", SIAM J. Matrix
# Anal. Appl. 20(2), 1998, pp. 513-561), with the decisions of LinearAlgebra's
# `generic_bunchkaufman!` for a dense matrix, and a threshold in the place of its constant.
#
# The factorization is left-looking, a pivot at a time, on the full matrix M. Column c of
# the Schur complement of the rows that have a pivot is M[:, c] - L * D * Lᴴ[:, c] in the
# rows without one, where row c of L selects the columns of L and D that take part. So L
# is stored by columns, as it is built, and each of its entries is also linked into the
# list of its row, which gives row c of L without a search. A pivot is chosen from one such
# column, of the next candidate in the fill-reducing order, and where the test asks for it
# from a second, of the row of its largest entry. The pattern of L is found as it is
# computed, so a pivot may leave the order; what leaves it costs fill, so the threshold is
# small, and the rows with nothing on their diagonal are candidates late.
#
# The column is computed from the stored L and D rather than by a triangular solve with L,
# which would give the same in exact arithmetic: the entries of L are not bounded under
# partial pivoting, and the factorization is backward stable all the same because those of
# |L| |D| |Lᴴ| are (N. J. Higham, "Stability of the diagonal pivoting method with partial
# pivoting", SIAM J. Matrix Anal. Appl. 18(1), 1997, pp. 52-65), which are the terms summed
# here. A solve with L would instead lose the digits that the size of L takes.
#
# Names: `_sparse_bunchkaufman` orders and factorizes a wrapped matrix into a
# `SparseBunchKaufman`, with `_delay_zero_diagonals` for the order; `_bunchkaufman_factor`
# is the loop over the pivots, on a `_BunchKaufmanState`, with a `_SchurColumn` for each of
# the two columns of the Schur complement in flight, which `_schur_column!` computes,
# `_update_schur_column!` brings up to date and `_subtract_columns!` sums for both;
# `_commit_single_pivot!` and `_commit_double_pivot!` store the columns of L of a pivot of
# order 1 and 2; `_block_diagonal_solve!` solves with D between the two sweeps of the solve
# that `sparsecholesky.jl` shares.
#
# Sections, in order:
# - The factorization object
# - The solver
# - The factorization, a pivot at a time
# - Solves with the factorization
# - Determinant and inertia


# ---- The factorization object ----

"""
    SparseArrays.SparseBunchKaufman{Tv,Ti} <: SparseArrays.SparseFactorization{Tv,Ti}

The Bunch-Kaufman factorization of a sparse symmetric or Hermitian matrix, which need not be
positive definite, that [`SparseArrays.GenericSparseBunchKaufman`](@ref) computes, and that
`bunchkaufman` of a sparse matrix returns. It is in the form of the triangle that the
wrapper of the matrix names, as a dense `BunchKaufman` is. For
`F = bunchkaufman(Hermitian(A, :L))`,

| Property | Description                                                         |
|:-------- |:------------------------------------------------------------------- |
| `F.L`    | unit lower triangular factor, a `SparseMatrixCSC`                   |
| `F.D`    | block diagonal factor with blocks of order 1 and 2, a `Tridiagonal` |
| `F.p`    | permutation vector                                                  |
| `F.P`    | permutation matrix, a `SparseMatrixCSC`                             |
| `F.uplo` | `'L'`                                                               |

satisfy `F.L * F.D * F.L' ≈ A[F.p, F.p]`, and `F.P' * F.L * F.D * F.L' * F.P ≈ A`. For
`F = bunchkaufman(Hermitian(A, :U))`, and so for `Hermitian(A)` and `Symmetric(A)`,
`F.uplo` is `'U'`, and the unit upper triangular `F.U` takes the place of `F.L`:
`F.U * F.D * F.U' ≈ A[F.p, F.p]`. For a complex `Symmetric` matrix the transpose replaces
the adjoint, as in `F.L * F.D * transpose(F.L)`. `F.U` of the lower form and `F.L` of the
upper one throw an `ArgumentError`, and iterating `F` gives `F.D`, `F.L` or `F.U`, and
`F.p`, all as for a dense factorization. A matrix that is not wrapped gives the lower form.

The factors are stored in the lower form. Those of the upper form are the same ones with
their rows and columns in the reverse order, which `F.U`, `F.D`, `F.p` and `F.P` build at
each access, in time proportional to the entries of the factor.

`F \\ B`, `F' \\ B` and `transpose(F) \\ B` solve with `A`, its adjoint and its transpose,
and return a sparse solution when `B` is sparse. `ldiv!(F, B)` solves in place for a dense
`B`, and `ldiv!(x, F, b; workspace)` with the workspace that
[`SparseArrays.sparse_workspace`](@ref)`(F)` returns solves without allocating. `det(F)`,
`logdet(F)` and `logabsdet(F)` are those of `A`, and `inertia(F)` counts its positive,
negative and zero eigenvalues from `F.D`, as for a dense factorization.

A factorization of a singular matrix whose elimination met a column of zeros, which
`bunchkaufman(A; check = false)` returns, has a zero on the diagonal of `D`: `issuccess(F)`
is `false`, its determinant is zero, and a solve with it throws a `SingularException`.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
struct SparseBunchKaufman{Tv,Ti<:Integer} <: SparseFactorization{Tv,Ti}
    # unit lower triangular, with the diagonal stored, first in each column
    lower::SparseMatrixCSC{Tv,Ti}
    # the diagonal of D, and below it D[k + 1, k], nonzero in the first column of a block of
    # order 2 only; the entry above the diagonal is its conjugate, or itself when `symmetric`
    diagonal::Vector{Tv}
    subdiagonal::Vector{Tv}
    p::Vector{Ti}
    # whether A[p, p] = L * D * Lᵀ, as for a real or a complex symmetric matrix, rather than
    # L * D * Lᴴ, as for a complex Hermitian one
    symmetric::Bool
    rook::Bool
    # 'U' or 'L': the form in which the properties give the factors, that of the triangle
    # the wrapper of the matrix named
    uplo::Char
    # the first position of D whose pivot is zero, or 0
    info::Int
end

Base.size(F::SparseBunchKaufman) = size(getfield(F, :lower))
LinearAlgebra.issuccess(F::SparseBunchKaufman) = getfield(F, :info) == 0
LinearAlgebra.issymmetric(F::SparseBunchKaufman) = getfield(F, :symmetric)
LinearAlgebra.ishermitian(F::SparseBunchKaufman{Tv}) where {Tv} = Tv <: Real || !getfield(F, :symmetric)
function LinearAlgebra.aliasparts(F::SparseBunchKaufman)
    lower = getfield(F, :lower)
    return (getcolptr(lower), rowvals(lower), nonzeros(lower), getfield(F, :diagonal),
            getfield(F, :subdiagonal), getfield(F, :p))
end
Base.copy(F::SparseBunchKaufman{Tv,Ti}) where {Tv,Ti} =
    SparseBunchKaufman{Tv,Ti}(copy(getfield(F, :lower)), copy(getfield(F, :diagonal)),
        copy(getfield(F, :subdiagonal)), copy(getfield(F, :p)), getfield(F, :symmetric),
        getfield(F, :rook), getfield(F, :uplo), getfield(F, :info))

# D of the lower form, in which the factors are stored
function _lower_block_diagonal(F::SparseBunchKaufman)
    below = getfield(F, :subdiagonal)
    return Tridiagonal(copy(below), copy(getfield(F, :diagonal)),
                       getfield(F, :symmetric) ? copy(below) : conj(below))
end
# J * L * J for the reversal J of the rows and of the columns: the unit upper triangular
# factor of the upper form, from the unit lower triangular one of the lower form, in O(nnz)
function _reversed_factor(lower::SparseMatrixCSC{Tv,Ti}) where {Tv,Ti}
    n = size(lower, 2)
    colptr = getcolptr(lower)
    rowval = rowvals(lower)
    nzval = nonzeros(lower)
    entries = Int(colptr[n + 1]) - 1
    reversed_colptr = Vector{Ti}(undef, n + 1)
    reversed_rowval = Vector{Ti}(undef, entries)
    reversed_nzval = Vector{Tv}(undef, entries)
    position = 1
    @inbounds for column in 1:n
        reversed_colptr[column] = position
        source = n + 1 - column
        for entry in (Int(colptr[source + 1]) - 1):-1:Int(colptr[source])
            reversed_rowval[position] = n + 1 - rowval[entry]
            reversed_nzval[position] = nzval[entry]
            position += 1
        end
    end
    reversed_colptr[n + 1] = position
    return SparseMatrixCSC{Tv,Ti}(n, n, reversed_colptr, reversed_rowval, reversed_nzval)
end

function Base.getproperty(F::SparseBunchKaufman{Tv,Ti}, name::Symbol) where {Tv,Ti}
    upper = getfield(F, :uplo) == 'U'
    if name === :L
        upper && throw(ArgumentError("the factorization is U*D*U', as the wrapper of the matrix named its upper triangle, but you requested L; use `F.U`"))
        return getfield(F, :lower)
    elseif name === :U
        upper || throw(ArgumentError("the factorization is L*D*L', as the wrapper of the matrix named its lower triangle, but you requested U; use `F.L`"))
        return _reversed_factor(getfield(F, :lower))
    elseif name === :D
        D = _lower_block_diagonal(F)
        return upper ? Tridiagonal(reverse!(D.du), reverse!(D.d), reverse!(D.dl)) : D
    elseif name === :p
        return upper ? reverse(getfield(F, :p)) : getfield(F, :p)
    elseif name === :P
        n = size(F, 1)
        # P[k, p[k]] = 1, so that P * A * P' is A[p, p]
        position = invperm(getfield(F, :p))
        upper && (position .= (n + 1) .- position)
        return SparseMatrixCSC{Tv,Ti}(n, n, Vector{Ti}(1:(n + 1)), position, ones(Tv, n))
    end
    return getfield(F, name)
end
Base.propertynames(F::SparseBunchKaufman, private::Bool = false) =
    (:p, :P, :L, :U, :D, :uplo, (private ? fieldnames(SparseBunchKaufman) : ())...)

# destructuring into the factors, as a dense `BunchKaufman`: `D, L, p = F`, or `D, U, p = F`
# in the upper form
Base.iterate(F::SparseBunchKaufman) = (F.D, Val(:UL))
Base.iterate(F::SparseBunchKaufman, ::Val{:UL}) = (getfield(F, :uplo) == 'L' ? F.L : F.U, Val(:p))
Base.iterate(F::SparseBunchKaufman, ::Val{:p}) = (F.p, Val(:done))
Base.iterate(F::SparseBunchKaufman, ::Val{:done}) = nothing

function Base.show(io::IO, mime::MIME"text/plain", F::SparseBunchKaufman)
    if issuccess(F)
        uplo = getfield(F, :uplo)
        summary(io, F)
        print(io, "\nD factor:\n")
        show(io, mime, F.D)
        print(io, "\n", uplo, " factor:\n")
        show(io, mime, uplo == 'L' ? F.L : F.U)
        print(io, "\npermutation:\n")
        show(io, mime, F.p)
    else
        print(io, "Failed factorization of type ", typeof(F))
    end
end

# ---- The solver ----

"""
    SparseArrays.GenericSparseBunchKaufman()

SparseArrays' solver of `bunchkaufman`, written in Julia for a symmetric or Hermitian
matrix of any concrete element type, and the default solver of `bunchkaufman` for such a
matrix: `bunchkaufman(Symmetric(A))`, `bunchkaufman(Hermitian(A))` and
`bunchkaufman(A; alg = SparseArrays.GenericSparseBunchKaufman())` return a
[`SparseArrays.SparseBunchKaufman`](@ref), in the element type of the matrix or the one that
its division gives; a matrix of integers is factorized in rationals of `BigInt`, as a dense
one is. An element type without the arithmetic and the comparisons that the pivoting needs
throws a `MethodError`. A complex `Symmetric` matrix is factorized as a symmetric one, with
transposes, and any other as a Hermitian one. The wrapper names the triangle that is read;
a matrix that is not wrapped is checked to be Hermitian.

The pivots, of order 1 or 2, are chosen as those of a dense matrix are, by partial
pivoting [^BunchKaufman1977], or by rook pivoting [^AshcraftGrimesLewis1998] for
`bunchkaufman(A, true)`, but with a threshold `tol` that is smaller than the dense one, so
that more pivots stay on the diagonal and in the order that reduces the fill of `L`. A
candidate that the test rejects is replaced by another row, out of that order, which adds
fill. The factorization is left-looking and stores only `L` and `D`.

The keywords are:

* `check::Bool = true`: whether to throw a `SingularException` when a pivot is zero, naming
  the row of `A`. With `check = false`, `issuccess(F)` tells.
* `tol = 0.1`: the pivot threshold, in `(0, 1)`. A diagonal entry is a pivot of order 1 when
  it is at least `tol` times the largest entry of its column of what is left of the matrix,
  or as large as that against the row of that entry; otherwise that entry's row gives the
  pivot, or the two rows one of order 2. A pivot of order 1 multiplies the largest entry of
  what is left by at most `1 + 1/tol`, 11 by default, and one of order 2 by at most
  `1 + 2/(1 - tol)`; rook pivoting also bounds the entries of `L`, by `1/tol` and
  `1/(1 - tol)`. `tol = (1 + sqrt(17))/8`, about 0.64, is the threshold of the dense
  factorization, which makes the two bounds equal for the two rows, at 2.57 a row, and
  costs fill. For a matrix of rationals the threshold is a fraction with a small
  denominator within a thousandth of `tol`.
* `ordering = :auto`: the fill-reducing order, one of `:auto`, `:amd` and `:natural`, or a
  [`SparseArrays.SymmetricOrdering`](@ref). `:auto` and `:amd` take the default symmetric
  ordering, which is AMD once SuiteSparse.jl is loaded, and the natural order without one.
  A matrix of fewer than 16 columns keeps its natural order unless `perm` is given. Unless
  the order is `:natural`, a row whose diagonal entry is zero or not stored then moves
  behind a neighbour that has one, each behind another where there are enough, so that it
  has a diagonal entry to pivot on when its turn comes, as the constraints of a
  saddle-point matrix need.
* `perm`: a permutation vector, the order of the candidates, taken as it is, instead of one
  that `ordering` finds. Passing both is an error.

[^BunchKaufman1977]: J. R. Bunch and L. Kaufman, "Some stable methods for calculating inertia and solving symmetric linear systems", Mathematics of Computation 31(137), 1977, pp. 163-179. [doi:10.1090/S0025-5718-1977-0428694-0](https://doi.org/10.1090/S0025-5718-1977-0428694-0)

[^AshcraftGrimesLewis1998]: C. Ashcraft, R. G. Grimes and J. G. Lewis, "Accurate symmetric indefinite linear equation solvers", SIAM Journal on Matrix Analysis and Applications 20(2), 1998, pp. 513-561. [doi:10.1137/S0895479896296921](https://doi.org/10.1137/S0895479896296921)

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.

# Examples
```jldoctest
julia> A = sparse([0.0 1 0; 1 0 2; 0 2 3]);

julia> F = bunchkaufman(Symmetric(A));

julia> F.U * F.D * F.U' ≈ A[F.p, F.p]
true

julia> F \\ [1.0, 2.0, 3.0] ≈ Matrix(A) \\ [1.0, 2.0, 3.0]
true

julia> inertia(F)
(2, 1, 0)
```
"""
struct GenericSparseBunchKaufman <: SparseSolver end
_is_builtin_solver(::GenericSparseBunchKaufman) = true

# The eltype in which a matrix of the concrete eltype `Tv` is factorized, that of
# LinearAlgebra's method for a dense matrix, which is closed under division, or `nothing`
# for an abstract one. The complex symmetric form needs a product that commutes, so it is
# for real and complex numbers only.
_bunchkaufman_eltype(::Type) = nothing
_bunchkaufman_eltype(::Type{Tv}) where {Tv<:Number} =
    isconcretetype(Tv) ? LinearAlgebra._bktype(Tv) : nothing
function sparse_matrixtype(::typeof(bunchkaufman), ::GenericSparseBunchKaufman,
                           ::Type{<:Hermitian{Tv,SparseMatrixCSC{Tv,Ti}}}) where {Tv,Ti}
    T = _bunchkaufman_eltype(Tv)
    return T === nothing ? nothing : Hermitian{T,SparseMatrixCSC{T,Ti}}
end
function sparse_matrixtype(::typeof(bunchkaufman), ::GenericSparseBunchKaufman,
                           ::Type{<:Symmetric{Tv,SparseMatrixCSC{Tv,Ti}}}) where {Tv<:Union{Real,Complex},Ti}
    T = _bunchkaufman_eltype(Tv)
    return T === nothing ? nothing : Symmetric{T,SparseMatrixCSC{T,Ti}}
end

function sparse_factorize(f::typeof(bunchkaufman), alg::GenericSparseBunchKaufman,
                          A::HermOrSym{Tv,SparseMatrixCSC{Tv,Ti}}; check::Bool = true, rook::Bool = false,
                          tol = 0.1, perm = nothing, ordering = :auto, kws...) where {Tv,Ti}
    isempty(kws) || throw_solver_keywords(f, alg, kws, (:check, :tol, :perm, :ordering))
    _bunchkaufman_eltype(Tv) === Tv ||
        throw(ArgumentError(lazy"`GenericSparseBunchKaufman` factorizes a matrix of $Tv in $(_bunchkaufman_eltype(Tv)); convert the matrix to it"))
    tol isa Real && 0 < tol < 1 ||
        throw(ArgumentError(lazy"the pivot threshold `tol` must be a real number in (0, 1), got $tol; (1 + sqrt(17))/8, about 0.64, is the threshold of the dense factorization"))
    return _sparse_bunchkaufman(A, rook, tol, perm, ordering, check)
end

# `bunchkaufman(A)` with its keywords as arguments
function _sparse_bunchkaufman(A::HermOrSym{Tv,SparseMatrixCSC{Tv,Ti}}, rook::Bool, tol::Real, perm, ordering,
                              check::Bool) where {Tv,Ti}
    # both triangles, from the one that the wrapper names, with a real diagonal for a
    # Hermitian matrix
    full = SparseMatrixCSC(A)
    order = _symmetric_factor_order(A, perm, ordering)
    # the solver's own order is not the caller's to keep
    perm === nothing && ordering !== :natural && (order = _delay_zero_diagonals(full, order))
    # a real matrix is factorized as a symmetric one, whichever its wrapper, as a dense one is
    symmetric = A isa Symmetric || Tv <: Real
    threshold = _pivot_threshold(real(Tv), tol)
    expected_entries = _expected_factor_entries(A, order)
    return symmetric ? _bunchkaufman_factor(full, order, expected_entries, identity, threshold, rook, check, A.uplo) :
                       _bunchkaufman_factor(full, order, expected_entries, conj, threshold, rook, check, A.uplo)
end

# The threshold of the pivot tests in the real type of the arithmetic. For rationals it is
# a fraction close to `tol` with a small denominator, so that the tests do not overflow a
# narrow integer type; LinearAlgebra takes 16//25 for its own threshold likewise.
_pivot_threshold(::Type{Tr}, tol::Real) where {Tr} = convert(Tr, tol)
_pivot_threshold(::Type{Tr}, tol::Real) where {Tr<:Rational} =
    convert(Tr, rationalize(Int, Float64(tol); tol = 1e-3))
_pivot_threshold(::Type{Tr}, tol::Union{Integer,Rational}) where {Tr<:Rational} = convert(Tr, tol)

# `order` with the rows of `full` whose diagonal entry is zero or not stored delayed until
# they have something to pivot on. Such a row gets a diagonal entry in the Schur complement
# from a neighbour with a pivot, but only from one that has not already given its own to
# another such row: two constraints of a saddle-point matrix that share one unknown are
# dependent once it and the first of them are eliminated. So each row with a diagonal
# entry, in order, is paired with the first of its neighbours without one that has no pair
# yet, and that neighbour moves behind it unless it comes later already. A row without a
# pair moves behind the first of its neighbours with a diagonal entry. A row that comes
# before the test can pivot on it makes the test take a neighbour out of the order in its
# place, which costs fill, and an ordering that looks at the pattern alone puts such rows
# early.
function _delay_zero_diagonals(full::SparseMatrixCSC, order::Vector{Int})
    n = size(full, 1)
    rowval = rowvals(full)
    nzval = nonzeros(full)
    has_diagonal = falses(n)
    @inbounds for column in 1:n, entry in nzrange(full, column)
        rowval[entry] == column && !_iszero(nzval[entry]) && (has_diagonal[column] = true)
    end
    all(has_diagonal) && return order
    position = Vector{Int}(undef, n)
    @inbounds for k in 1:n
        position[order[k]] = k
    end
    # the row with a diagonal entry that each row without one is paired with, or 0
    pair = zeros(Int, n)
    @inbounds for k in 1:n
        row = order[k]
        has_diagonal[row] || continue
        first_neighbour = 0
        for entry in nzrange(full, row)
            neighbour = Int(rowval[entry])
            (has_diagonal[neighbour] || pair[neighbour] != 0) && continue
            (first_neighbour == 0 || position[neighbour] < position[first_neighbour]) && (first_neighbour = neighbour)
        end
        first_neighbour != 0 && (pair[first_neighbour] = row)
    end
    # the row that each delayed row follows, and the rows that follow each row, as lists
    followed = zeros(Int, n)
    @inbounds for row in 1:n
        has_diagonal[row] && continue
        leader = pair[row]
        if leader == 0
            for entry in nzrange(full, row)
                neighbour = Int(rowval[entry])
                has_diagonal[neighbour] || continue
                (leader == 0 || position[neighbour] < position[leader]) && (leader = neighbour)
            end
        end
        leader != 0 && position[leader] > position[row] && (followed[row] = leader)
    end
    first_follower = zeros(Int, n)
    last_follower = zeros(Int, n)
    next_follower = zeros(Int, n)
    @inbounds for k in 1:n
        row = order[k]
        leader = followed[row]
        leader == 0 && continue
        if first_follower[leader] == 0
            first_follower[leader] = row
        else
            next_follower[last_follower[leader]] = row
        end
        last_follower[leader] = row
    end
    delayed = Vector{Int}(undef, n)
    count = 0
    @inbounds for k in 1:n
        row = order[k]
        followed[row] == 0 || continue
        count += 1
        delayed[count] = row
        follower = first_follower[row]
        while follower != 0
            count += 1
            delayed[count] = follower
            follower = next_follower[follower]
        end
    end
    return delayed
end


# ---- The factorization, a pivot at a time ----

# The arrays of a factorization in progress of a matrix of order n: the columns of L built
# so far, in the numbering of the rows of the matrix until the end, each with its pivot row
# first; D; and the pivot position `pinv[i]` of each row, 0 until it has one. The arrays of
# L have room for more than its `entry_count` entries, and grow together.
#
# The entries of row i of L are a list, in the order of their columns: `row_head[i]` is the
# position in the arrays of L of the first and `row_tail[i]` of the last, `next_in_row`
# leads from each to the next, and 0 ends the list; `column_of_entry` is the column of
# each. An entry on the diagonal is in no list.
#
# The rows of a column that have no pivot yet come first, up to `live_end[k]`: only they
# take part in a later column of the Schur complement. A row that is found with a pivot
# changes places with the last of them, which then leaves its old position with a
# `column_of_entry` of zero and a `next_in_row` that says where it went, for the lists and
# positions that still name the old one. The two columns of a pivot of order 2 hold the
# same rows in the same order, and change them together, so an entry of one gives the
# position of that of the other.
#
# `mark` is the work array of the columns of the Schur complement, `_HAS_PIVOT` for a row
# with a pivot, and `block_rows` that of a pivot of order 2; both are `Int` whatever `Ti`
# is, as the work arrays of `GPState` are.
mutable struct _BunchKaufmanState{Tv,Ti}
    const L_colptr::Vector{Ti}
    const L_rowval::Vector{Ti}
    const L_nzval::Vector{Tv}
    const next_in_row::Vector{Ti}
    const column_of_entry::Vector{Ti}
    entry_count::Int
    const live_end::Vector{Int}
    const row_head::Vector{Int}
    const row_tail::Vector{Int}
    const diagonal::Vector{Tv}
    const subdiagonal::Vector{Tv}
    const pinv::Vector{Int}
    const mark::Vector{Int}
    const block_rows::Vector{Int}
end
const _HAS_PIVOT = typemax(Int)
# L starts with room for `expected_entries`
function _BunchKaufmanState{Tv,Ti}(n::Int, expected_entries::Int) where {Tv,Ti}
    room = max(expected_entries, n)
    L_colptr = Vector{Ti}(undef, n + 1)
    L_colptr[1] = 1
    return _BunchKaufmanState{Tv,Ti}(L_colptr, Vector{Ti}(undef, room), Vector{Tv}(undef, room),
        Vector{Ti}(undef, room), Vector{Ti}(undef, room), 0, zeros(Int, n), zeros(Int, n), zeros(Int, n),
        zeros(Tv, n), zeros(Tv, max(n - 1, 0)), zeros(Int, n), zeros(Int, n), Vector{Int}(undef, n))
end

# The room that L starts with: its entries where every pivot is of order 1 and is taken in
# `order`, those of the Cholesky factor of a matrix with the pattern of `A`, its diagonal
# included. A pivot that leaves the order changes the count either way, so the arrays of L
# grow past it, and it is bounded by a multiple of the entries of the matrix: an arrow
# whose hub comes first counts as a full matrix, and the test takes the hub last.
function _expected_factor_entries(A::HermOrSym, order::Vector{Int})
    n = size(A, 1)
    colptr, rowval = _symmetric_pattern(A)
    colptr, rowval = _permuted_symmetric_pattern(colptr, rowval, order, n)
    counts = _cholesky_column_counts(colptr, rowval, _elimination_tree(colptr, rowval, n), n)
    return n + min(sum(counts), 16 * length(rowval))
end

# Make room for `extra` more entries of L, whose positions `Ti` must hold, as it must that
# of the column after them. The arrays double, so that growing them costs O(nnz(L)) in all.
@inline function _reserve_entries!(state::_BunchKaufmanState{Tv,Ti}, extra::Int) where {Tv,Ti}
    needed = state.entry_count + extra
    needed < typemax(Ti) || _throw_factor_overflow(Ti, "columns of the factor L")
    needed > length(state.L_rowval) && _grow_entries!(state, needed)
    return nothing
end
@noinline function _grow_entries!(state::_BunchKaufmanState, needed::Int)
    room = max(needed, 2 * length(state.L_rowval))
    resize!(state.L_rowval, room)
    resize!(state.L_nzval, room)
    resize!(state.next_in_row, room)
    resize!(state.column_of_entry, room)
    return nothing
end

# the position that the entry first stored at `position` has moved to
@inline function _current_position(column_of_entry::Vector, next_in_row::Vector, position::Int)
    @inbounds while iszero(column_of_entry[position])
        position = Int(next_in_row[position])
    end
    return position
end
# The entry at `entry` is of a row with a pivot: it changes places with the one at `last`,
# the last of its column whose row has none, which leaves word of where it went.
@inline function _retire_entry!(L_rowval::Vector, L_nzval::Vector, next_in_row::Vector, column_of_entry::Vector,
                                entry::Int, last::Int)
    @inbounds begin
        row = L_rowval[entry]
        value = L_nzval[entry]
        L_rowval[entry] = L_rowval[last]
        L_nzval[entry] = L_nzval[last]
        next_in_row[entry] = next_in_row[last]
        L_rowval[last] = row
        L_nzval[last] = value
        next_in_row[last] = entry
        column_of_entry[last] = 0
    end
    return nothing
end

# A column of the Schur complement: that of the row and column `row` of the matrix, in
# `values` at the `candidate_count` rows without a pivot listed in `candidates`, which are
# marked with `tag`. `values` is zero everywhere else, and everywhere once the column is
# cleared. `last_entry` is the position of the last entry of row `row` of L that the column
# takes account of, or 0 for none: the columns of L after it are still to be subtracted.
mutable struct _SchurColumn{Tv}
    const values::Vector{Tv}
    const candidates::Vector{Int}
    row::Int
    candidate_count::Int
    tag::Int
    last_entry::Int
end
_SchurColumn{Tv}(n::Int) where {Tv} = _SchurColumn{Tv}(zeros(Tv, n), Vector{Int}(undef, n), 0, 0, 0, 0)

# the row `row`, which has no pivot, takes part in the column from now on
@inline function _touch!(column::_SchurColumn, mark::Vector{Int}, row::Int)
    @inbounds if mark[row] != column.tag
        mark[row] = column.tag
        column.candidate_count += 1
        column.candidates[column.candidate_count] = row
    end
    return nothing
end

# Compute into `column` the column `row` of the Schur complement of the matrix `full`: its
# column of the matrix, less L * D * Lᶜ[:, row], in the rows without a pivot, where ᶜ is the
# adjoint, or the transpose when `cj` is `identity`. `tag` is a mark that no row has.
function _schur_column!(column::_SchurColumn{Tv}, state::_BunchKaufmanState{Tv}, full::SparseMatrixCSC{Tv},
                        cj::C, row::Int, tag::Int) where {Tv,C}
    mark = state.mark
    values = column.values
    candidates = column.candidates
    column.row = row
    column.tag = tag
    count = 0
    full_rowval = rowvals(full)
    full_nzval = nonzeros(full)
    @inbounds for position in nzrange(full, row)
        i = Int(full_rowval[position])
        status = mark[i]
        status == _HAS_PIVOT && continue
        if status != tag
            mark[i] = tag
            count += 1
            candidates[count] = i
        end
        values[i] = full_nzval[position]
    end
    column.candidate_count = count
    return _subtract_columns!(column, state, cj, 0)
end

# Bring `column` up to date after pivots of order 1 on other rows: the rows that now have a
# pivot leave it, and the columns of L added since it was computed are subtracted, which
# are the operations that computing it anew would end with. `tag` is a mark that no row has.
function _update_schur_column!(column::_SchurColumn{Tv}, state::_BunchKaufmanState{Tv}, cj::C,
                               tag::Int) where {Tv,C}
    mark = state.mark
    values = column.values
    candidates = column.candidates
    count = 0
    unset = zero(Tv)
    @inbounds for position in 1:column.candidate_count
        row = candidates[position]
        if mark[row] == _HAS_PIVOT
            values[row] = unset
        else
            mark[row] = tag
            count += 1
            candidates[count] = row
        end
    end
    column.candidate_count = count
    column.tag = tag
    return _subtract_columns!(column, state, cj, column.last_entry)
end

# Subtract from `column` the columns of L that its row has an entry in, those after the
# entry at `after` in the list of the row, or all of them for 0: L[:, k] * D * Lᶜ[k, row] in
# the rows without a pivot, a pivot of order 2 both of its columns at once. A row that is
# met with a pivot leaves the rows that are scanned.
function _subtract_columns!(column::_SchurColumn{Tv}, state::_BunchKaufmanState{Tv}, cj::C,
                            after::Int) where {Tv,C}
    L_colptr = state.L_colptr
    L_rowval = state.L_rowval
    L_nzval = state.L_nzval
    next_in_row = state.next_in_row
    column_of_entry = state.column_of_entry
    live_end = state.live_end
    diagonal = state.diagonal
    subdiagonal = state.subdiagonal
    mark = state.mark
    values = column.values
    candidates = column.candidates
    row = column.row
    tag = column.tag
    count = column.candidate_count
    previous = after == 0 ? 0 : _current_position(column_of_entry, next_in_row, after)
    position = previous == 0 ? state.row_head[row] : Int(@inbounds next_in_row[previous])
    @inbounds while position != 0
        if iszero(column_of_entry[position])
            # the entry has moved: the list names its place from now on
            position = _current_position(column_of_entry, next_in_row, position)
            if previous == 0
                state.row_head[row] = position
            else
                next_in_row[previous] = position
            end
        end
        following = Int(next_in_row[position])
        k = Int(column_of_entry[position])
        start = Int(L_colptr[k])
        if k < length(diagonal) && !iszero(subdiagonal[k])
            # the first column of a pivot of order 2, whose block of D is
            # [diagonal[k] cj(below); below diagonal[k + 1]]
            below = subdiagonal[k]
            shift = Int(L_colptr[k + 1]) - start
            first_entry = cj(L_nzval[position])
            second_entry = cj(L_nzval[position + shift])
            first_multiplier = diagonal[k] * first_entry + cj(below) * second_entry
            second_multiplier = below * first_entry + diagonal[k + 1] * second_entry
            entry = start + 1
            last = live_end[k]
            while entry <= last
                i = Int(L_rowval[entry])
                status = mark[i]
                if status != tag
                    if status == _HAS_PIVOT
                        if entry != last
                            _retire_entry!(L_rowval, L_nzval, next_in_row, column_of_entry, entry, last)
                            _retire_entry!(L_rowval, L_nzval, next_in_row, column_of_entry, entry + shift, last + shift)
                        end
                        last -= 1
                        continue
                    end
                    mark[i] = tag
                    count += 1
                    candidates[count] = i
                end
                values[i] -= L_nzval[entry] * first_multiplier + L_nzval[entry + shift] * second_multiplier
                entry += 1
            end
            live_end[k] = last
            live_end[k + 1] = last + shift
        elseif k == 1 || iszero(subdiagonal[k - 1])
            multiplier = diagonal[k] * cj(L_nzval[position])
            entry = start + 1
            last = live_end[k]
            while entry <= last
                i = Int(L_rowval[entry])
                status = mark[i]
                if status != tag
                    if status == _HAS_PIVOT
                        entry != last && _retire_entry!(L_rowval, L_nzval, next_in_row, column_of_entry, entry, last)
                        last -= 1
                        continue
                    end
                    mark[i] = tag
                    count += 1
                    candidates[count] = i
                end
                values[i] -= L_nzval[entry] * multiplier
                entry += 1
            end
            live_end[k] = last
        end
        # the entry of this row may have moved as its column was scanned
        previous = _current_position(column_of_entry, next_in_row, position)
        position = following
    end
    column.candidate_count = count
    column.last_entry = previous
    return column
end

function _clear_column!(column::_SchurColumn{Tv}) where {Tv}
    values = column.values
    candidates = column.candidates
    unset = zero(Tv)
    @inbounds for position in 1:column.candidate_count
        values[candidates[position]] = unset
    end
    column.candidate_count = 0
    return column
end

# The magnitude that the pivot tests compare: the 1-norm of a complex number, as LAPACK
# takes it. A diagonal entry of a Hermitian matrix is its real part.
@inline _pivot_magnitude(z::Complex) = abs(real(z)) + abs(imag(z))
@inline _pivot_magnitude(z) = abs(z)
@inline _diagonal_magnitude(::typeof(identity), z) = _pivot_magnitude(z)
@inline _diagonal_magnitude(::typeof(conj), z) = abs(real(z))
@inline _diagonal_value(::typeof(identity), z) = z
@inline _diagonal_value(::typeof(conj), z) = real(z)

# The largest magnitude off the diagonal of a column of the Schur complement, and its row,
# or zero and row 0 for a column with no other entry. Of equal ones it is the row that
# comes first in the order of the candidates, whatever order they were found in. A NaN is
# the largest, as for `findmax`.
function _offdiagonal_maximum(column::_SchurColumn{Tv}, order_position::Vector{Int}) where {Tv}
    values = column.values
    candidates = column.candidates
    largest = zero(real(Tv))
    largest_row = 0
    @inbounds for position in 1:column.candidate_count
        row = candidates[position]
        row == column.row && continue
        magnitude = _pivot_magnitude(values[row])
        if largest_row == 0 || isless(largest, magnitude) ||
           (isequal(magnitude, largest) && order_position[row] < order_position[largest_row])
            largest = magnitude
            largest_row = row
        end
    end
    return largest, largest_row
end

# Start column k of L, which will hold `entry_count` entries below its diagonal, with its
# pivot row, which is in no list of a row.
@inline function _start_column!(state::_BunchKaufmanState{Tv}, k::Int, pivot_row::Int,
                                entry_count::Int) where {Tv}
    _reserve_entries!(state, entry_count + 1)
    position = state.entry_count + 1
    @inbounds begin
        state.L_rowval[position] = pivot_row
        state.L_nzval[position] = one(Tv)
        state.next_in_row[position] = 0
        state.column_of_entry[position] = k
    end
    state.entry_count = position
    state.pinv[pivot_row] = k
    state.mark[pivot_row] = _HAS_PIVOT
    return nothing
end
# Add the entry `value` in row `row` to column k of L, the last one, which has room for it,
# and to the end of the list of its row.
@inline function _push_entry!(state::_BunchKaufmanState, k::Int, row::Int, value)
    position = state.entry_count + 1
    next_in_row = state.next_in_row
    column_of_entry = state.column_of_entry
    @inbounds begin
        state.L_rowval[position] = row
        state.L_nzval[position] = value
        next_in_row[position] = 0
        column_of_entry[position] = k
        tail = state.row_tail[row]
        if tail == 0
            state.row_head[row] = position
        else
            next_in_row[_current_position(column_of_entry, next_in_row, tail)] = position
        end
        state.row_tail[row] = position
    end
    state.entry_count = position
    return nothing
end
# End column k of L: the next starts after it, and none of its rows has a pivot.
@inline function _end_column!(state::_BunchKaufmanState, k::Int)
    state.L_colptr[k + 1] = state.entry_count + 1
    state.live_end[k] = state.entry_count
    return nothing
end

# Store column k of L and D[k, k] for the pivot of order 1 on the row of `column`: the
# column of the Schur complement over the pivot. As LinearAlgebra does, it is multiplied by
# the reciprocal of the pivot unless `divide`, for a pivot too small for its reciprocal. A
# column that `failed` has no pivot to divide by: its column of L is that of the identity.
function _commit_single_pivot!(state::_BunchKaufmanState{Tv}, column::_SchurColumn{Tv}, k::Int, cj::C,
                               divide::Bool, failed::Bool) where {Tv,C}
    values = column.values
    candidates = column.candidates
    pivot_row = column.row
    pivot = _diagonal_value(cj, values[pivot_row])
    state.diagonal[k] = pivot
    # the candidates are the pivot row, which the test found nonzero, and the entries
    _start_column!(state, k, pivot_row, failed ? 0 : column.candidate_count - 1)
    if !failed
        reciprocal = divide ? pivot : inv(pivot)
        @inbounds for position in 1:column.candidate_count
            row = candidates[position]
            row == pivot_row && continue
            _push_entry!(state, k, row, divide ? values[row] / pivot : values[row] * reciprocal)
        end
    end
    _end_column!(state, k)
    return nothing
end

# Store columns k and k + 1 of L and the block D[k:k+1, k:k+1] for the pivot of order 2 on
# the rows of `first_column` and `second_column`, whose columns of the Schur complement are
# W = [w₁ w₂]: the block is W at those two rows, and the columns are W times its inverse,
# computed as LinearAlgebra does, scaled by the entry below the diagonal of the block, which
# is the largest. Both columns have the rows of either column of the Schur complement, in
# the same order. `second_column` is the one that was computed last.
function _commit_double_pivot!(state::_BunchKaufmanState{Tv}, first_column::_SchurColumn{Tv},
                               second_column::_SchurColumn{Tv}, k::Int, cj::C) where {Tv,C}
    mark = state.mark
    block_rows = state.block_rows
    first_values = first_column.values
    second_values = second_column.values
    first_row = first_column.row
    second_row = second_column.row
    below = first_values[second_row]
    first_diagonal = _diagonal_value(cj, first_values[first_row])
    second_diagonal = _diagonal_value(cj, second_values[second_row])
    state.diagonal[k] = first_diagonal
    state.diagonal[k + 1] = second_diagonal
    state.subdiagonal[k] = below
    scaled_second = second_diagonal / below
    scaled_first = first_diagonal / cj(below)
    scale = inv(_diagonal_value(cj, scaled_first * scaled_second) - 1)
    first_factor = scale / cj(below)
    second_factor = scale / below
    # the rows of the two columns: those of the second, then those of the first alone,
    # which the second, the later one, did not mark
    block_count = 0
    @inbounds for position in 1:second_column.candidate_count
        row = second_column.candidates[position]
        (row == first_row || row == second_row) && continue
        block_count += 1
        block_rows[block_count] = row
    end
    @inbounds for position in 1:first_column.candidate_count
        row = first_column.candidates[position]
        (row == first_row || row == second_row || mark[row] == second_column.tag) && continue
        block_count += 1
        block_rows[block_count] = row
    end
    _start_column!(state, k, first_row, 2 * block_count + 1)
    @inbounds for position in 1:block_count
        row = block_rows[position]
        _push_entry!(state, k, row, (first_values[row] * scaled_second - second_values[row]) * first_factor)
    end
    _end_column!(state, k)
    _start_column!(state, k + 1, second_row, block_count)
    @inbounds for position in 1:block_count
        row = block_rows[position]
        _push_entry!(state, k + 1, row, (second_values[row] * scaled_first - first_values[row]) * second_factor)
    end
    _end_column!(state, k + 1)
    return nothing
end

# Factorize the matrix `full`, which holds both triangles, with the candidates for a pivot
# taken in `order`. `cj` is `conj` for a complex Hermitian matrix and `identity` for a
# symmetric one. The pivot of the next candidate c is decided as in LinearAlgebra's
# `generic_bunchkaufman!`, with the threshold `alpha` in the place of its own, from its
# column of the Schur complement and, where its diagonal is small beside its largest
# entry, in row r, from the column of r: a pivot of order 1 on
# c or on r, after which c is still the next candidate, or one of order 2 on both. Rook
# pivoting repeats the search from r until a row is largest in both its row and its column.
#
# A column of the Schur complement that is zero, or whose diagonal is a NaN, has no pivot:
# with `check` it throws a `SingularException` that names its row of the matrix, and
# otherwise it is stored with a zero in D and the factorization goes on, as a dense one does.
function _bunchkaufman_factor(full::SparseMatrixCSC{Tv,Ti}, order::Vector{Int}, expected_entries::Int, cj::C,
                              alpha::Real, rook::Bool, check::Bool, uplo::Char) where {Tv,Ti,C}
    n = size(full, 2)
    Tr = real(Tv)
    # the smallest pivot whose reciprocal does not overflow, which rook pivoting divides by
    smallest_reciprocal = rook && Tr <: AbstractFloat ? max(floatmin(Tr), (1 + eps(Tr)) / floatmax(Tr)) : zero(Tr)
    state = _BunchKaufmanState{Tv,Ti}(n, expected_entries)
    pinv = state.pinv
    order_position = Vector{Int}(undef, n)
    for position in 1:n
        order_position[order[position]] = position
    end
    first_column = _SchurColumn{Tv}(n)
    second_column = _SchurColumn{Tv}(n)
    info = 0
    tag = 0
    next_in_order = 1
    # whether `first_column` is still the column of a row without a pivot, less the columns
    # of L of the pivots since
    kept = false
    k = 1
    while k <= n
        while pinv[order[next_in_order]] != 0
            next_in_order += 1
        end
        candidate = order[next_in_order]
        tag += 1
        if kept && first_column.row == candidate
            _update_schur_column!(first_column, state, cj, tag)
        else
            kept && _clear_column!(first_column)
            _schur_column!(first_column, state, full, cj, candidate, tag)
        end
        diagonal_magnitude = _diagonal_magnitude(cj, first_column.values[candidate])
        column_maximum, largest_row = _offdiagonal_maximum(first_column, order_position)
        pivot_column = first_column
        order_of_pivot = 1
        failed = iszero(max(diagonal_magnitude, column_maximum)) || isnan(diagonal_magnitude)
        if failed
            check && throw(LinearAlgebra.SingularException(candidate))
            info == 0 && (info = k)
        elseif !(diagonal_magnitude >= alpha * column_maximum)
            tag += 1
            _paired_schur_column!(second_column, first_column, state, full, cj, largest_row, tag)
            row_maximum, row_of_row_maximum = _offdiagonal_maximum(second_column, order_position)
            if rook
                while true
                    if !(_diagonal_magnitude(cj, second_column.values[second_column.row]) < alpha * row_maximum)
                        pivot_column = second_column
                        break
                    elseif first_column.row == row_of_row_maximum || row_maximum <= column_maximum
                        order_of_pivot = 2
                        break
                    end
                    # the row is not the largest of its own row: search from it
                    _clear_column!(first_column)
                    first_column, second_column = second_column, first_column
                    column_maximum = row_maximum
                    tag += 1
                    _paired_schur_column!(second_column, first_column, state, full, cj, row_of_row_maximum, tag)
                    row_maximum, row_of_row_maximum = _offdiagonal_maximum(second_column, order_position)
                end
            elseif diagonal_magnitude >= alpha * column_maximum * (column_maximum / row_maximum)
                # the candidate is small beside its column, but large enough beside the row
            elseif _diagonal_magnitude(cj, second_column.values[second_column.row]) >= alpha * row_maximum
                pivot_column = second_column
            else
                order_of_pivot = 2
            end
        end
        if order_of_pivot == 1
            pivot_magnitude = _diagonal_magnitude(cj, pivot_column.values[pivot_column.row])
            _commit_single_pivot!(state, pivot_column, k, cj, rook && pivot_magnitude < smallest_reciprocal, failed)
        else
            _commit_double_pivot!(state, first_column, second_column, k, cj)
        end
        # after a pivot on the row of the second column, the first is kept for its row,
        # which is the next candidate again unless rook pivoting has moved on from it
        kept = order_of_pivot == 1 && pivot_column === second_column
        kept || _clear_column!(first_column)
        _clear_column!(second_column)
        k += order_of_pivot
    end
    return _bunchkaufman_finish(state, cj === identity, rook, uplo, info)
end

# The column `row` of the Schur complement for the row of the largest entry of
# `first_column`. Its entry in the row of `first_column` is that largest entry, mirrored,
# which the sum computed again only to rounding: taking it from the first keeps the two
# columns the two halves of one symmetric or Hermitian matrix, as the tests on them assume.
function _paired_schur_column!(column::_SchurColumn{Tv}, first_column::_SchurColumn{Tv},
                               state::_BunchKaufmanState{Tv}, full::SparseMatrixCSC{Tv}, cj::C, row::Int,
                               tag::Int) where {Tv,C}
    _schur_column!(column, state, full, cj, row, tag)
    _touch!(column, state.mark, first_column.row)
    column.values[first_column.row] = cj(first_column.values[row])
    return column
end

# Number the rows of L by pivot position and sort its columns: the factorization object.
function _bunchkaufman_finish(state::_BunchKaufmanState{Tv,Ti}, symmetric::Bool, rook::Bool, uplo::Char,
                              info::Int) where {Tv,Ti}
    pinv = state.pinv
    # the factor keeps no more room than its entries need
    L_rowval = resize!(state.L_rowval, state.entry_count)
    L_nzval = resize!(state.L_nzval, state.entry_count)
    sizehint!(L_rowval, length(L_rowval); shrink = true)
    sizehint!(L_nzval, length(L_nzval); shrink = true)
    n = length(pinv)
    p = Vector{Ti}(undef, n)
    @inbounds for row in 1:n
        p[pinv[row]] = row
    end
    @inbounds for position in eachindex(L_rowval)
        L_rowval[position] = pinv[L_rowval[position]]
    end
    lower = _sortrows!(SparseMatrixCSC{Tv,Ti}(n, n, state.L_colptr, L_rowval, L_nzval))
    return SparseBunchKaufman{Tv,Ti}(lower, state.diagonal, state.subdiagonal, p, symmetric, rook, uplo, info)
end


# ---- Solves with the factorization ----

# a solve divides by every pivot, so it needs a factorization that did not fail; it names
# the row of `A` with the zero pivot, as `bunchkaufman` does
_check_success(F::SparseBunchKaufman) = (info = getfield(F, :info)) == 0 ||
    throw(LinearAlgebra.SingularException(Int(getfield(F, :p)[info])))

# Solve D y = y in place, a block at a time, as LinearAlgebra's `generic_bksolve!` does: a
# block of order 2 is scaled by its entry below the diagonal, the largest of the block.
function _block_diagonal_solve!(y::AbstractVector, diagonal::Vector, subdiagonal::Vector, cj::C) where {C}
    n = length(diagonal)
    k = 1
    @inbounds while k <= n
        if k < n && !iszero(subdiagonal[k])
            below = subdiagonal[k]
            above = cj(below)
            scaled_second = diagonal[k + 1] / below
            scaled_first = diagonal[k] / above
            denominator = scaled_second * scaled_first - 1
            second_entry = below \ y[k + 1]
            first_entry = above \ y[k]
            y[k + 1] = (scaled_first * second_entry - first_entry) / denominator
            y[k] = (scaled_second * first_entry - second_entry) / denominator
            k += 2
        else
            y[k] = inv(_diagonal_value(cj, diagonal[k])) * y[k]
            k += 1
        end
    end
    return y
end

sparse_workspace(F::SparseBunchKaufman{Tv}) where {Tv} = _ScratchWorkspace(Vector{Tv}(undef, size(F, 1)))

# A `SparseBunchKaufman` is a `SparseFactorization`, which takes `\`, `/`, `ldiv!` and
# `rdiv!` from this. The solve is that of any factorization A[p, p] = L D Lᶜ, `_ldl_ldiv!` of
# `sparsecholesky.jl`, with the blocks of D solved between its two sweeps. It solves in the
# eltype of `X` and `B`, which may be wider than that of `F`, as `sparse_ldiv_widens`
# declares.
function sparse_ldiv!(X::StridedVecOrMat{T}, F::SparseBunchKaufman{Tv}, B::StridedVecOrMat{T}, op::Op;
                      workspace::Union{Nothing,_ScratchWorkspace} = nothing) where {T,Tv,Op}
    _check_success(F)
    n = size(F, 1)
    # `X` is solved in place once it holds `B`, so its size is the one to check
    size(B, 1) == n && size(X, 1) == n && size(X, 2) == size(B, 2) ||
        throw(DimensionMismatch(lazy"the factorization has $n rows, the right-hand side has size $(size(B)) and the output has size $(size(X))"))
    X === B || copyto!(X, B)
    lower = getfield(F, :lower)
    p = getfield(F, :p)
    diagonal = getfield(F, :diagonal)
    subdiagonal = getfield(F, :subdiagonal)
    scratch = _scratch(workspace, T, n)
    # a real matrix counts as Hermitian for the sweeps, and its blocks take no conjugate
    return getfield(F, :symmetric) ?
        _ldl_ldiv!(X, lower, p, scratch, true, Tv <: Real, y -> _block_diagonal_solve!(y, diagonal, subdiagonal, identity), op) :
        _ldl_ldiv!(X, lower, p, scratch, true, true, y -> _block_diagonal_solve!(y, diagonal, subdiagonal, conj), op)
end
sparse_ldiv_widens(::SparseBunchKaufman) = true


# ---- Determinant and inertia ----

# The determinant of the block of D that starts at k, which is real for a Hermitian matrix,
# and the position of the next block. That of a block of order 2 is scaled by its entry
# below the diagonal before the subtraction, as LinearAlgebra's `logabsdet` of a
# `BunchKaufman` is.
@inline function _block_determinant(diagonal::Vector, subdiagonal::Vector, k::Int, cj::C) where {C}
    if k < length(diagonal) && !iszero(subdiagonal[k])
        below = subdiagonal[k]
        return _diagonal_value(cj, below * (diagonal[k] / below * diagonal[k + 1] - cj(below))), k + 2
    end
    return _diagonal_value(cj, diagonal[k]), k + 1
end

# A[p, p] = L * D * Lᶜ with L unit triangular, so det(A) is that of D, the product of those
# of its blocks, which is exact for rationals. A factorization that failed has a zero on
# the diagonal of D, so its determinant is zero and its logarithm -Inf, as for a dense one.
sparse_det(F::SparseBunchKaufman) =
    getfield(F, :symmetric) ? _bunchkaufman_det(F, identity) : _bunchkaufman_det(F, conj)
function _bunchkaufman_det(F::SparseBunchKaufman{Tv}, cj::C) where {Tv,C}
    diagonal = getfield(F, :diagonal)
    subdiagonal = getfield(F, :subdiagonal)
    determinant = one(Tv)
    k = 1
    while k <= length(diagonal)
        block, k = _block_determinant(diagonal, subdiagonal, k, cj)
        determinant *= block
    end
    return determinant
end
sparse_logabsdet(F::SparseBunchKaufman) =
    getfield(F, :symmetric) ? _bunchkaufman_logabsdet(F, identity) : _bunchkaufman_logabsdet(F, conj)
function _bunchkaufman_logabsdet(F::SparseBunchKaufman{Tv}, cj::C) where {Tv,C}
    diagonal = getfield(F, :diagonal)
    subdiagonal = getfield(F, :subdiagonal)
    # the sign has the type of the sign of an element, and the logarithm is floating point
    # also for rationals, as LinearAlgebra's are
    sign_of_determinant = one(typeof(sign(one(Tv))))
    log_of_magnitude = log(one(real(Tv)))
    k = 1
    while k <= length(diagonal)
        block, k = _block_determinant(diagonal, subdiagonal, k, cj)
        sign_of_determinant *= sign(block)
        log_of_magnitude += log(abs(block))
    end
    return log_of_magnitude, sign_of_determinant
end

# The inertia of A is that of D, which LinearAlgebra's `inertia` of a `BunchKaufman` reads
# from the blocks of its `D` alone: it is handed D as the factors of the identity, with the
# pivots that mark the blocks of order 2.
function LinearAlgebra.inertia(F::SparseBunchKaufman; kws...)
    subdiagonal = getfield(F, :subdiagonal)
    n = size(F, 1)
    pivots = Vector{LinearAlgebra.BlasInt}(undef, n)
    k = 1
    while k <= n
        if k < n && !iszero(subdiagonal[k])
            pivots[k] = pivots[k + 1] = -(k + 1)
            k += 2
        else
            pivots[k] = k
            k += 1
        end
    end
    block_diagonal = BunchKaufman(_lower_block_diagonal(F), pivots, 'L', getfield(F, :symmetric), false,
                                  LinearAlgebra.BlasInt(getfield(F, :info)))
    return LinearAlgebra.inertia(block_diagonal; kws...)
end
