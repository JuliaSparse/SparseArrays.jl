# This file is a part of Julia. License is MIT: https://julialang.org/license

"""
Sparse vectors and matrices: [`SparseVector`](@ref) and [`SparseMatrixCSC`](@ref), which
store only some of their entries and treat the others as zero. Build them with
[`sparse`](@ref), [`sparsevec`](@ref) and [`spzeros`](@ref); the functions of Base and
LinearAlgebra, including `\\` and the factorizations, have methods for them.
"""
module SparseArrays

using Base: ReshapedArray, promote_op, setindex_shape_check, to_shape, tail,
    require_one_based_indexing, promote_eltype, @propagate_inbounds, &, |
using Base.Order: Forward
using LinearAlgebra
using LinearAlgebra: AdjOrTrans, AdjointFactorization, TransposeFactorization, matprod, matmul_size_check,
    AbstractQ, AdjointQ, HessenbergQ, QRCompactWYQ, QRPackedQ, LQPackedQ,
    UpperOrLowerTriangular, UnitUpperOrUnitLowerTriangular, UpperOrUnitUpperTriangular,
    LowerOrUnitLowerTriangular, HermOrSym, BiTriSym, BandedMatrix, isbanded,
    StridedMaybeAdjOrTransMat, BlasFloat, BlasReal


import Base: +, -, *, \, /, ==, zero
import Base: Matrix, Vector
import LinearAlgebra: mul!, ldiv!, rdiv!, cholesky, adjoint!, diag, eigen, dot,
    issymmetric, istril, istriu, ldlt, lu, qr, lq, rank, lu!, cholesky!, ldlt!, tr, transpose!, tril!, triu!, isdiag,
    cond, factorize, ishermitian, norm, opnorm, lmul!, rmul!, tril, triu,
    matop_dest, copytrito!, nonzeroinds, bunchkaufman

import Base: adjoint, argmin, argmax, Array, broadcast, circshift, circshift!, complex, Complex,
    conj, conj!, convert, copy, copy!, copyto!, count, diff, findall, findmax, findmin, findnext, findprev,
    float, getindex, imag, inv, kron, kron!, length, map, maximum, minimum, permute!, promote_rule, real,
    rot180, rotl90, rotr90, setindex!, show, similar, size, sum, transpose,
    vcat, hcat, hvcat, cat, vec, reverse, reverse!

using Random: default_rng, AbstractRNG, randsubseq, randsubseq!

export AbstractSparseArray, AbstractSparseMatrix, AbstractSparseVector, AbstractSparseMatrixCSC,
    SparseMatrixCSC, SparseVector, blockdiag, droptol!, dropzeros!, dropzeros,
    issparse, nonzeros, nzrange, rowvals, sparse, sparsevec, spdiagm,
    sprand, sprandn, spzeros, nnz, indtype, permute, findnz,  fkeep!, ftranspose!,
    sparse_hcat, sparse_vcat, sparse_hvcat, getcolptr, getrowval, getnzval, btfperm, sprank

public sparse!, spzeros!, sparselu, SparseLU, BTFPermutation,
    SparseSolver, GenericSparseLU, GenericSparseLDLt, SparseCholesky, DenseSolver,
    GenericSparseBunchKaufman, SparseBunchKaufman,
    sparse_matrixtype, sparse_factorize,
    throw_solver_keywords, sparse_solver_default, SparseFactorization, sparse_ldiv!,
    sparse_ldiv, sparse_ldiv_widens, sparse_refactorize!, sparse_solver_interface,
    rcond, sparse_workspace,
    sparse_lowrankupdate!, sparse_lowrankdowndate!, SparseQ, sparse_qmul!, sparse_rmulq!,
    sparse_qdet,
    SparseOrdering, SymmetricOrdering, ColumnOrdering, ordering_permute!, default_ordering

# helper function needed in sparsematrix, sparsevector and higherorderfns
# `iszero` and `!iszero` don't guarantee to return a boolean but we need one that does
# to remove the handle the structure of the array.
@inline _iszero(x) = iszero(x) === true
@inline _iszero(x::Number) = iszero(x)
@inline _iszero(x::AbstractArray) = iszero(x)
@inline _isnotzero(x) = iszero(x) !== true # like `!iszero(x)`, but handles `x::Missing`
@inline _isnotzero(x::Number) = !iszero(x)
@inline _isnotzero(x::AbstractArray) = !iszero(x)

# Whether scalar `setindex!` can leave `v` unstored. `===` keeps `-0.0`, `missing` and duals
# with nonzero partials stored (#296), but a fresh `big(0)` is never `===` `zero(BigInt)` (#389).
# `zero(Tv)` is taken only for a concrete or a numeric eltype: one such as `Any` or a `Union`
# with `Nothing` has none, and is decided by `iszero` like a non-bits value.
@inline function _isimplicitzero(v, ::Type{Tv}) where Tv
    v isa AbstractArray && return false
    isbits(v) && _haszero(Tv) && return v === zero(Tv)
    return iszero(v) === true && !(v isa AbstractFloat && signbit(v))
end
_haszero(::Type{Tv}) where Tv = isconcretetype(Tv) || nonmissingtype(Tv) <: Number

"""
    AbstractSparseArray{Tv,Ti,N}

Supertype for `N`-dimensional sparse arrays (or array-like types) with elements
of type `Tv` and index type `Ti`. [`SparseMatrixCSC`](@ref), [`SparseVector`](@ref)
and `SuiteSparse.CHOLMOD.Sparse` are subtypes of this.
"""
abstract type AbstractSparseArray{Tv,Ti,N} <: AbstractArray{Tv,N} end

"""
    AbstractSparseVector{Tv,Ti}

Supertype for one-dimensional sparse arrays (or array-like types) with elements
of type `Tv` and index type `Ti`. Alias for `AbstractSparseArray{Tv,Ti,1}`.
"""
const AbstractSparseVector{Tv,Ti} = AbstractSparseArray{Tv,Ti,1}

"""
    AbstractCompressedVector{Tv,Ti}

Supertype of the sparse vectors that store a sorted vector of indices and a vector of the
values at those indices, as [`SparseVector`](@ref) does. Their methods reach the two
through [`rowvals`](@ref) and [`nonzeros`](@ref).
"""
abstract type AbstractCompressedVector{Tv,Ti} <: AbstractSparseVector{Tv,Ti} end

"""
    AbstractSparseMatrix{Tv,Ti}

Supertype for two-dimensional sparse arrays (or array-like types) with elements
of type `Tv` and index type `Ti`. Alias for `AbstractSparseArray{Tv,Ti,2}`.
"""
const AbstractSparseMatrix{Tv,Ti} = AbstractSparseArray{Tv,Ti,2}

"""
    AbstractSparseMatrixCSC{Tv,Ti<:Integer} <: AbstractSparseMatrix{Tv,Ti}

Supertype for matrices stored in compressed sparse column (CSC) format with element type
`Tv` and index type `Ti`. [`SparseMatrixCSC`](@ref) is the concrete type; packages define
their own subtypes to reuse the CSC kernels on other storage.

A subtype must define `size` and the three storage accessors [`getcolptr`](@ref),
[`getrowval`](@ref) and [`getnzval`](@ref), which are the only accessors the methods of
this package call on it. They return vectors that alias the matrix and satisfy the
invariants documented for the [`SparseMatrixCSC`](@ref) constructor: `getcolptr(S)` has
length `size(S, 2) + 1`, starts at `1` and is nondecreasing; `getrowval(S)` and
`getnzval(S)` have length `getcolptr(S)[end] - 1`; and within each column the row indices
are sorted, unique and in `1:size(S, 1)`. Everything else, such as [`nnz`](@ref),
[`nzrange`](@ref), indexing, `copy`, `similar` and the sparse linear algebra, is derived
from these. [`rowvals`](@ref) and [`nonzeros`](@ref) are not defined for such a subtype.

!!! note "Legacy interface"
    A subtype that implements `rowvals` and `nonzeros` in place of `getrowval` and
    `getnzval` uses the legacy interface, which is deprecated. It keeps working, because
    `getrowval` and `getnzval` fall back to `rowvals` and `nonzeros`, with a deprecation
    warning when Julia runs with `--depwarn=yes` and an error with `--depwarn=error`. The
    fallback will be removed in SparseArrays 2.0. To migrate, rename the two methods to
    `SparseArrays.getrowval` and `SparseArrays.getnzval`.
"""
abstract type AbstractSparseMatrixCSC{Tv,Ti<:Integer} <: AbstractSparseMatrix{Tv,Ti} end

# ---- Type aliases used for dispatch across files ----
# Alias names use the Sparse family name and accept the abstract tier of the type they
# are built on; an alias restricted to the concrete types says so in its name.
# (Aliases for solver scalar types live with the solvers, in SuiteSparse.jl.)

const AbstractSparseVecOrMat = Union{AbstractSparseVector,AbstractSparseMatrix}
# types exposing compressed storage via nonzeros, rowvals/nonzeroinds and nzrange
const SparseVecOrMat = Union{AbstractCompressedVector,AbstractSparseMatrixCSC}

# Views of an AbstractSparseMatrixCSC taking all rows and a unit range of columns. getcolptr
# is an offset view into the parent's colptr, so kernels written against
# getcolptr/getrowval/getnzval work unchanged.
const SparseMatrixCSCView{Tv,Ti} =
    SubArray{Tv,2,<:AbstractSparseMatrixCSC{Tv,Ti},
        Tuple{Base.Slice{Base.OneTo{Int}},I}} where {I<:AbstractUnitRange{<:Integer}}
const SparseMatrixCSCOrView{Tv,Ti} = Union{AbstractSparseMatrixCSC{Tv,Ti}, SparseMatrixCSCView{Tv,Ti}}
# Views taking all rows and an arbitrary column subset (a superset of SparseMatrixCSCView):
# nzrange/getrowval/getnzval work, getcolptr does not.
const SparseMatrixCSCColumnSubset{Tv,Ti} =
    SubArray{Tv,2,<:AbstractSparseMatrixCSC{Tv,Ti},
        Tuple{Base.Slice{Base.OneTo{Int}},I}} where {I<:AbstractVector{<:Integer}}
const SparseMatrixCSCOrColumnSubset{Tv,Ti} = Union{AbstractSparseMatrixCSC{Tv,Ti}, SparseMatrixCSCColumnSubset{Tv,Ti}}
# Any 2-d view (a superset of SparseMatrixCSCColumnSubset). One that is not a column subset
# has no compressed storage of its own; `_compressed` gives the kernels its O(nnz) copy.
const SparseMatrixCSCSubArray{Tv,Ti} = SubArray{Tv,2,<:AbstractSparseMatrixCSC{Tv,Ti}}
const SparseMatrixCSCOrSubArray{Tv,Ti} = Union{AbstractSparseMatrixCSC{Tv,Ti}, SparseMatrixCSCSubArray{Tv,Ti}}

# Whole-column views of sparse matrices and whole views of sparse vectors share the
# sparse vector interface. The length of a `SparseVector` has its index type, so a whole
# view of one slices a `OneTo{Ti}`.
const SparseColumnView{Tv,Ti}  = SubArray{Tv,1,<:AbstractSparseMatrixCSC{Tv,Ti},Tuple{Base.Slice{Base.OneTo{Int}},Int},false}
const SparseVectorView{Tv,Ti}  = SubArray{Tv,1,<:AbstractSparseVector{Tv,Ti},<:Tuple{Base.Slice{<:Base.OneTo}},false}
const SparseVectorOrView{Tv,Ti} = Union{AbstractCompressedVector{Tv,Ti}, SparseColumnView{Tv,Ti}, SparseVectorView{Tv,Ti}}
const AdjOrTransSparseVectorOrView{Tv,Ti} = AdjOrTrans{Tv, <:SparseVectorOrView{Tv,Ti}}
# view of a unit range of a sparse vector's indices
const SparseVectorPartialView{Tv,Ti} = SubArray{Tv,1,<:AbstractSparseVector{Tv,Ti},<:Tuple{AbstractUnitRange},false}

# `X` or an `Adjoint`/`Transpose` of `X`, named after LinearAlgebra's StridedMaybeAdjOrTransMat
const SparseMatrixCSCMaybeAdjOrTrans = Union{AbstractSparseMatrixCSC, AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}}
const SparseVecOrMatMaybeAdjOrTrans = Union{SparseVecOrMat, AdjOrTrans{<:Any,<:SparseVecOrMat}}

# LinearAlgebra wrappers around CSC storage
const SparseTriangular{Tv,Ti} = UpperOrLowerTriangular{Tv,<:SparseMatrixCSCOrView{Tv,Ti}}
const SparseOrTri{Tv,Ti} = Union{SparseMatrixCSCOrView{Tv,Ti}, SparseTriangular{Tv,Ti}}
const SparseMatrixCSCSymmHerm{Tv,Ti} = HermOrSym{Tv,<:SparseMatrixCSCOrView{Tv,Ti}}

# Any form of sparse matrix that `lu`, `cholesky`, `ldlt`, `qr` and `bunchkaufman` hand to
# a solver: a view, an adjoint or transpose, or a `Symmetric` or `Hermitian` wrapper, one of
# the forms below that nest these, and those with the matrix itself. A triangle is solved
# with directly, and has methods of its own.
const SparseAdjOrTransOrView{Tv} = AdjOrTrans{Tv,<:SparseMatrixCSCOrSubArray}
const SparseSymmHerm{Tv} = HermOrSym{Tv,<:Union{SparseMatrixCSCOrSubArray,SparseAdjOrTransOrView}}
# A view or a transpose of a wrapper, such as the `Transpose` that the transpose of a complex
# Hermitian matrix is, and the adjoint of that, which `B / transpose(A)` solves with
const SparseNestedView{Tv} = SubArray{Tv,2,<:Union{SparseAdjOrTransOrView,SparseSymmHerm}}
const SparseNestedAdjOrTrans{Tv} = AdjOrTrans{Tv,<:Union{SparseAdjOrTransOrView,SparseSymmHerm,SparseNestedView}}
const SparseNestedWrapper{Tv} = Union{SparseNestedView{Tv}, SparseNestedAdjOrTrans{Tv}, AdjOrTrans{Tv,<:SparseNestedAdjOrTrans}}
const SparseUpperHessenberg{Tv} = UpperHessenberg{Tv,<:SparseMatrixCSCOrSubArray}
const SparseHessenberg{Tv} = Union{SparseUpperHessenberg{Tv}, AdjOrTrans{Tv,<:SparseUpperHessenberg}}
const SparseWrappedOrView{Tv} = Union{SparseMatrixCSCSubArray{Tv}, SparseAdjOrTransOrView{Tv}, SparseSymmHerm{Tv},
                                      SparseNestedWrapper{Tv}, SparseHessenberg{Tv}}
const SparseMaybeWrappedOrView{Tv} = Union{AbstractSparseMatrixCSC{Tv}, SparseWrappedOrView{Tv}}

# the lazy conjugate that the adjoint of a transpose, or the transpose of an adjoint, leaves
const SparseMatrixCSCLazyConj = AdjOrTrans{<:Any,<:AdjOrTrans{<:Any,<:SparseMatrixCSCOrColumnSubset}}
# right-hand sides for which a solve with a sparse matrix returns a sparse solution.
# LinearAlgebra's `B / A` solves with `adjoint(B)`, a lazy conjugate for a complex `transpose(B)`.
const SparseSolveRHS = Union{SparseMatrixCSCOrColumnSubset, AdjOrTrans{<:Any,<:SparseMatrixCSCOrColumnSubset},
                             SparseMatrixCSCLazyConj, SparseVectorOrView, SparseVectorPartialView}
# the sparse left-hand side of `B / F` for a factorization `F`
const SparseRowVector = AdjOrTrans{<:Any,<:Union{SparseVectorOrView,SparseVectorPartialView}}
const SparseRDivLHS = Union{SparseMatrixCSCOrView,AdjOrTrans{<:Any,<:SparseMatrixCSCOrView},SparseRowVector}

# dense operands of the sparse-dense kernels
const DenseMatrixUnion = Union{StridedMatrix, BitMatrix}
# LinearAlgebra wrappers of a matrix of type MT, and those plus 2-d views (for dot)
const MatrixWrappers{T,MT} = Union{AdjOrTrans{T,MT}, HermOrSym{T,MT}, UpperOrLowerTriangular{T,MT}, UpperHessenberg{T,MT}}
const MatrixWrappersOrView{T,MT} = Union{SubArray{T,2,MT}, MatrixWrappers{T,MT}}
# the adjoint/transpose of a sparse triangular matrix, which LinearAlgebra makes eagerly,
# and the lazy conjugate that taking both leaves
const SparseAdjOrTransTriangular = UpperOrLowerTriangular{<:Any,<:AdjOrTrans{<:Any,
    <:Union{SparseMatrixCSCOrView, AdjOrTrans{<:Any,<:SparseMatrixCSCOrView}}}}
# The adjoint/transpose of a triangular, symmetric or Hermitian wrapper of a matrix of type
# MT, which `MatrixWrappers` leaves out: LinearAlgebra makes the adjoint of a triangle
# eagerly, and keeps the transpose of a complex Hermitian matrix and the adjoint of a
# complex symmetric one lazy.
const AdjOrTransMatrixWrappers{MT} = Union{UpperOrLowerTriangular{<:Any,<:AdjOrTrans{<:Any,<:MT}},
                                           AdjOrTrans{<:Any,<:HermOrSym{<:Any,<:MT}}}
# The sparse and the dense operands of a product or a solve, whose result container is
# chosen by `matop_dest`: a matrix, a view of one, or a LinearAlgebra wrapper of either.
const QuasiSparseMatrix = Union{SparseMatrixCSCOrSubArray, MatrixWrappers{<:Any,<:SparseMatrixCSCOrColumnSubset},
    AdjOrTransMatrixWrappers{Union{SparseMatrixCSCOrColumnSubset, AdjOrTrans{<:Any,<:SparseMatrixCSCOrView}}}}
const QuasiStridedMatrix = Union{StridedMatrix, MatrixWrappers{<:Any,<:StridedMatrix},
    AdjOrTransMatrixWrappers{<:StridedMatrix}}

# LinearAlgebra's BiTriSym (Bidiagonal/Tridiagonal/SymTridiagonal) and BandedMatrix (those
# plus Diagonal) are imported for the banded special matrices.
# LinearAlgebra's Q types that multiply sparse arrays via densification
const LinAlgLeftQs = Union{HessenbergQ,QRCompactWYQ,QRPackedQ}
# Sparse operands that a Q multiplies through a dense copy: Q is dense in general, so
# applying it to a dense copy of the operand is cheaper than materializing Q or a sparse
# transpose of the operand. Sparse matrices and their views, with or without an adjoint or
# transpose, and a transposed sparse vector as a one-row matrix; and sparse vectors and their
# views. An adjoint sparse vector is left to LinearAlgebra's generic (Q' * u')', which keeps
# the result an Adjoint as for a dense vector. `spdiagm` reads the vector operands by their
# stored entries.
const SparseQMatOperand = Union{SparseMatrixCSCOrView, AdjOrTrans{<:Any,<:SparseMatrixCSCOrView},
                                Transpose{<:Any,<:SparseVectorOrView}}
const SparseQVecOperand = Union{AbstractSparseVector, SparseVectorOrView, SparseVectorPartialView}

# Former names of the above, not used here but relied on by downstream packages together
# with SparseMatrixCSCView, SparseColumnView and SparseVectorView. May be deprecated in a
# future release.
const SparseMatrixCSCUnion{Tv,Ti} = SparseMatrixCSCOrView{Tv,Ti}
const SparseVectorUnion{Tv,Ti} = SparseVectorOrView{Tv,Ti}

"""
    issparse(S)

Returns `true` if `S` is sparse or wraps a sparse array, and `false` otherwise.

`issparse` is a classification predicate. A `true` result does not guarantee
support for a particular `SparseArrays` operation (such as `nnz`, `nonzeros`,
or `findnz`), a particular sparse storage format, or that `sparse(S)` is an
identity or efficient operation. Likewise, `false` means that `S` is not recognized
as sparse by `SparseArrays`, not that it is dense: an array type that does not
subtype `AbstractSparseArray` or wrap one yields `false` regardless of its storage.
Code requiring a particular sparse interface should dispatch on the relevant
abstract type or operation instead of branching on `issparse`.

# Examples
```jldoctest
julia> sv = sparsevec([1, 4], [2.3, 2.2], 10)
10-element SparseVector{Float64, Int64} with 2 stored entries:
  [1]  =  2.3
  [4]  =  2.2

julia> issparse(sv)
true

julia> issparse(Array(sv))
false
```
"""
function issparse(A::AbstractArray)
    # Handle wrapper arrays: sparse if it is wrapping a sparse array.
    # This gets compiled away during specialization.
    p = parent(A)
    if p === A || !(p isa AbstractArray)
        # have reached top of wrapping without finding a sparse array, assume it is not.
        # The parent of an array need not be an array.
        return false
    else
        return issparse(p)
    end
end
issparse(A::DenseArray) = false
issparse(S::AbstractSparseArray) = true

"""
    indtype(S)

Return the integer type in which sparse array `S` stores its indices: the `Ti` in
`SparseMatrixCSC{Tv,Ti}` and `SparseVector{Tv,Ti}`. It is the index-type counterpart
of `eltype`.

# Examples
```jldoctest
julia> indtype(sparse(Int32[1, 2], Int32[1, 2], [1.0, 2.0]))
Int32

julia> indtype(sparsevec(Int8[2, 5], [3.0, 4.0]))
Int8

julia> indtype(sparse([1, 2], [1, 2], [1.0, 2.0])')
Int64
```
"""
indtype(S::AbstractSparseArray{<:Any,Ti}) where {Ti} = Ti
indtype(T::UpperOrLowerTriangular{<:Any,<:Union{AbstractSparseArray,SparseMatrixCSCColumnSubset}}) = indtype(parent(T))
indtype(T::Union{AdjOrTrans,HermOrSym}) = indtype(parent(T))

# The following two methods should be overloaded by concrete types to avoid
# allocating the I = findall(...)
_sparse_findnextnz(v::AbstractSparseArray, i) = (I = findall(_isnotzero, v); n = searchsortedfirst(I, i); n<=length(I) ? I[n] : nothing)
_sparse_findprevnz(v::AbstractSparseArray, i) = (I = findall(_isnotzero, v); n = searchsortedlast(I, i);  _isnotzero(n) ? I[n] : nothing)

# Base's generic `findnext` and `findprev` return `nothing` for a start beyond the end the
# search moves toward and throw `BoundsError` for any other start outside the array.
_findkeys(v, ::Integer) = LinearIndices(v)
_findkeys(v, ::CartesianIndex) = CartesianIndices(v)

function findnext(f::Function, v::Union{AbstractSparseArray,SparseMatrixCSCView,SparseVectorOrView}, i)
    # short-circuit the case f == !iszero because that avoids
    # allocating e.g. zero(BigInt) for the f(zero(...)) test.
    if nnz(v) == length(v) || (f != (!iszero) && f != _isnotzero && f(zero(eltype(v))))
        return invoke(findnext, Tuple{Function,Any,Any}, f, v, i)
    end
    if !checkbounds(Bool, v, i)
        i > last(_findkeys(v, i)) && return nothing
        throw(BoundsError(v, i))
    end
    j = _sparse_findnextnz(v, i)
    while j !== nothing && !f(v[j])
        j = _sparse_findnextnz(v, nextind(v, j))
    end
    return j
end

function findprev(f::Function, v::Union{AbstractSparseArray,SparseMatrixCSCView,SparseVectorOrView}, i)
    # short-circuit the case f == !iszero because that avoids
    # allocating e.g. zero(BigInt) for the f(zero(...)) test.
    if nnz(v) == length(v) || (f != (!iszero) && f != _isnotzero && f(zero(eltype(v))))
        return invoke(findprev, Tuple{Function,Any,Any}, f, v, i)
    end
    if !checkbounds(Bool, v, i)
        i < first(_findkeys(v, i)) && return nothing
        throw(BoundsError(v, i))
    end
    j = _sparse_findprevnz(v, i)
    while j !== nothing && !f(v[j])
        j = _sparse_findprevnz(v, prevind(v, j))
    end
    return j
end

"""
    findnz(A::SparseMatrixCSC)

Return a tuple `(I, J, V)` where `I` and `J` are the row and column indices of the stored
("structurally non-zero") values in sparse matrix `A`, and `V` is a vector of the values.
`A` may also be the adjoint or transpose of a sparse matrix or vector, in which case the
values in `V` are correspondingly adjointed or transposed.

# Examples
```jldoctest
julia> A = sparse([1 2 0; 0 0 3; 0 4 0])
3×3 SparseMatrixCSC{Int64, Int64} with 4 stored entries:
 1  2  ⋅
 ⋅  ⋅  3
 ⋅  4  ⋅

julia> findnz(A)
([1, 1, 3, 2], [1, 2, 2, 3], [1, 2, 4, 3])
```
"""
function findnz end

"""
    iternz(A::AbstractSparseMatrixCSC)
    iternz(x::AbstractSparseVector)

Return an iterator over the stored entries of a sparse matrix or vector. `A` may also be
a view of all rows and some columns of a sparse matrix, and `x` a view of a column of a
sparse matrix or of a unit range of a sparse vector; the indices are then those of the
view.

For a matrix, each element is a tuple `(i, j, v)` holding the row index, the column index
and the value of one stored entry. For a vector, each element is a tuple `(i, v)` holding
the index and the value. The entries are visited in storage order, the same order as
[`findnz`](@ref) returns them, and stored zeros are included.

`iternz(A)` yields the same elements as `zip(findnz(A)...)`, but does not allocate the
index and value arrays. Do not change the stored entries of the array while iterating
over it.

# Examples
```jldoctest
julia> A = sparse([1 2 0; 0 0 3; 0 4 0])
3×3 SparseMatrixCSC{Int64, Int64} with 4 stored entries:
 1  2  ⋅
 ⋅  ⋅  3
 ⋅  4  ⋅

julia> collect(SparseArrays.iternz(A))
4-element Vector{Tuple{Int64, Int64, Int64}}:
 (1, 1, 1)
 (1, 2, 2)
 (3, 2, 4)
 (2, 3, 3)

julia> x = sparsevec([2, 5], [1.5, 2.5], 6);

julia> collect(SparseArrays.iternz(x))
2-element Vector{Tuple{Int64, Float64}}:
 (2, 1.5)
 (5, 2.5)
```
"""
function iternz end

widelength(x::Union{AbstractSparseArray,SparseMatrixCSCColumnSubset}) = *(map(widen, size(x))...)
# Linear indexing compares an index with `length(A)`, which wraps for 2^63 entries or more
_checklinearindexing(A::AbstractSparseMatrixCSC) = widelength(A) <= typemax(Int) ||
    throw(OverflowError(string("a ", size(A, 1), "×", size(A, 2), " sparse matrix has more ",
        "entries than an `Int` can index linearly; index it by row and column")))


const _restore_scalar_indexing = Expr[]
const _destroy_scalar_indexing = Expr[]
"""
    @RCI f

records the function `f` to be overwritten (and restored) with `allowscalar(::Bool)`. This is an
experimental feature.

Note that it will evaluate the function in the top level of the package. The original code for `f`
is stored in `_restore_scalar_indexing` and a function that has the same definition as `f` but
returns an error is stored in `_destroy_scalar_indexing`.
"""
macro RCI(exp)
    # Evaluate to not push any broken code in the arrays when developing this package.
    # Ensures that restore has the exact same effect.
    # Expand macro so we can chain macros. Save the expanded version for speed
    exp = macroexpand(__module__, exp)
    @eval __module__ $exp
    if length(exp.args) == 2 && exp.head ∈ (:function, :(=))
        push!(_restore_scalar_indexing, exp)
        push!(_destroy_scalar_indexing,
            Expr(exp.head,
            exp.args[1],
            :(error("scalar indexing was turned off"))))
    else
        error("can't parse expression")
    end
    return
end

"""
    allowscalar(::Bool)

An experimental function that allows one to disable and re-enable scalar indexing for sparse matrices and vectors.

`allowscalar(false)` will disable scalar indexing for sparse matrices and vectors.
`allowscalar(true)` will restore the original scalar indexing functionality.

Since this function overwrites existing definitions, it will lead to recompilation. It is useful mainly when testing
code for devices such as [GPUs](https://cuda.juliagpu.org/stable/usage/workflow/), where the presence of scalar indexing can lead to substantial slowdowns.
Disabling scalar indexing during such tests can help identify performance bottlenecks quickly.
"""
allowscalar(p::Bool) = if p
    for i in _restore_scalar_indexing
        @eval $i
    end
else
    for i in _destroy_scalar_indexing
        @eval $i
    end
end

macro allowscalar(p)
    quote
        $(allowscalar)($(esc(p)))
        @Core.latestworld
    end
end

# seed for a sparse `dot`: zero of the result type, which is a scalar even for matrix-valued
# entries that have no `zero` themselves
_dot_zero(Ts::Type...) = zero(promote_op(dot, Ts...))

include("fixed.jl")
include("sparsematrix.jl")
include("constructors.jl")
include("indexing.jl")
include("reductions.jl")
include("sparseconvert.jl")
include("sparsevector.jl")
include("concatenation.jl")
include("higherorderfns.jl")
include("linalg.jl")
include("matmul.jl")
include("solvers.jl")
include("solve.jl")

# the solves written in Julia. The SuiteSparse solvers and their bindings are in
# JuliaSparse/SuiteSparse.jl.
include("btfperm.jl")
include("sparselu.jl")
include("minimumdegree.jl")
include("symbolic.jl")
include("sparsecholesky.jl")
include("sparsebunchkaufman.jl")

# the default solvers that the project's preferences choose, see `solvers.jl`
const _PROJECT_SOLVERS = _projectsolvers()

zero(a::AbstractSparseArray{Tv,Ti}) where {Tv,Ti} = spzeros(Tv, Ti, size(a)...)

LinearAlgebra.diagzero(D::Diagonal{<:AbstractSparseMatrix{T}},i,j) where {T} =
    spzeros(T, size(D.diag[i], 1), size(D.diag[j], 2))

include("suitesparse.jl")
include("precompile.jl")

end
