# This file is a part of Julia. License is MIT: https://julialang.org/license

# Compressed sparse columns data structure
# No assumptions about stored zeros in the data structure
# Assumes that row values in rowval for each column are sorted
#      issorted(rowval[colptr[i]:(colptr[i+1]-1)]) == true
# Assumes that 1 <= colptr[i] <= colptr[i+1] for i in 1..n
# Assumes that nnz <= length(rowval) < typemax(Ti)
# Assumes that 0   <= length(nzval) < typemax(Ti)

"""
    SparseMatrixCSC{Tv,Ti<:Integer} <: AbstractSparseMatrixCSC{Tv,Ti}

Matrix type for storing sparse matrices in the
[Compressed Sparse Column](@ref man-csc) format. The standard way
of constructing SparseMatrixCSC is through the [`sparse`](@ref) function.
See also [`spzeros`](@ref), [`spdiagm`](@ref) and [`sprand`](@ref).

    SparseMatrixCSC(m::Integer, n::Integer, colptr::Vector, rowval::Vector, nzval::Vector)

Wrap existing CSC arrays as an `m × n` matrix without copying them. Column `j` holds the
entries `nzval[k]` in rows `rowval[k]` for `k in colptr[j]:(colptr[j+1] - 1)`.

Only `colptr` and the lengths of `rowval` and `nzval` are checked. The row indices are
not inspected, and must be strictly increasing within each column and lie in `1:m`.
The kernels in this package rely on that. A matrix with unsorted, repeated or
out-of-range row indices is constructed silently and then gives inconsistent results.
To construct a matrix from repeated indices, use [`sparse`](@ref), which adds up their
values.
See [the manual](@ref man-csc) for how to repair such arrays.

# Examples
```jldoctest
julia> SparseMatrixCSC(3, 2, [1, 3, 4], [1, 3, 2], [1.0, 2.0, 3.0])
3×2 SparseMatrixCSC{Float64, Int64} with 3 stored entries:
 1.0   ⋅
  ⋅   3.0
 2.0   ⋅
```
"""
struct SparseMatrixCSC{Tv,Ti<:Integer} <: AbstractSparseMatrixCSC{Tv,Ti}
    m::Int                  # Number of rows
    n::Int                  # Number of columns
    colptr::Vector{Ti}      # Column i is in colptr[i]:(colptr[i+1]-1)
    rowval::Vector{Ti}      # Row indices of stored values
    nzval::Vector{Tv}       # Stored values, typically nonzeros

    function SparseMatrixCSC{Tv,Ti}(m::Integer, n::Integer, colptr::Vector{Ti},
                            rowval::Vector{Ti}, nzval::Vector{Tv}) where {Tv,Ti<:Integer}
        sparse_check_Ti(m, n, Ti)
        _goodbuffers(Int(m), Int(n), colptr, rowval, nzval) ||
            throw(ArgumentError("Invalid buffers for SparseMatrixCSC construction n=$n, colptr=$(summary(colptr)), rowval=$(summary(rowval)), nzval=$(summary(nzval))"))
        new(Int(m), Int(n), colptr, rowval, nzval)
    end
end
function SparseMatrixCSC(m::Integer, n::Integer, colptr::Vector, rowval::Vector, nzval::Vector)
    Tv = eltype(nzval)
    Ti = promote_type(eltype(colptr), eltype(rowval))
    eltype(colptr) === eltype(rowval) ||
        throw(ArgumentError("colptr and rowval must have the same element type, got $(eltype(colptr)) and $(eltype(rowval))"))
    sparse_check_Ti(m, n, Ti)
    sparse_check(n, colptr, rowval, nzval)
    # silently shorten rowval and nzval to usable index positions.
    maxlen = abs(widemul(m, n))
    isbitstype(Ti) && (maxlen = min(maxlen, typemax(Ti) - 1))
    if length(rowval) > maxlen || length(nzval) > maxlen
        length(colptr) == n + 1 && colptr[end] - 1 == min(length(rowval), maxlen) == min(length(nzval), maxlen) ||
            throw(ArgumentError("Invalid buffers for SparseMatrixCSC construction n=$n, colptr=$(summary(colptr)), rowval=$(summary(rowval)), nzval=$(summary(nzval))"))
        length(rowval) > maxlen && resize!(rowval, maxlen)
        length(nzval) > maxlen && resize!(nzval, maxlen)
    end
    SparseMatrixCSC{Tv,Ti}(m, n, colptr, rowval, nzval)
end

SparseMatrixCSC(m, n, colptr::ReadOnly, rowval::ReadOnly, nzval::Vector) =
    SparseMatrixCSC(m, n, copy(parent(colptr)), copy(parent(rowval)), nzval)

"""
    SparseMatrixCSC{Tv,Ti}(::UndefInitializer, m::Integer, n::Integer)
    SparseMatrixCSC{Tv,Ti}(::UndefInitializer, (m,n)::NTuple{2,Integer})

Creates an empty sparse matrix with element type `Tv` and integer type `Ti` of size `m × n`.
"""
SparseMatrixCSC{Tv,Ti}(::UndefInitializer, m::Integer, n::Integer) where {Tv, Ti} = spzeros(Tv, Ti, m, n)
SparseMatrixCSC{Tv,Ti}(::UndefInitializer, mn::NTuple{2,Integer}) where {Tv, Ti} = spzeros(Tv, Ti, mn...)

"""
    SparseMatrixCSC(x::FixedSparseCSC)

Get a writable copy of x. See `_unsafe_unfix(x)`
"""
SparseMatrixCSC(x::FixedSparseCSC) = SparseMatrixCSC(size(x, 1), size(x, 2),
    copy(parent(getcolptr(x))),
    copy(parent(getrowval(x))),
    copy(getnzval(x)))

function sparse_check_Ti(m::Integer, n::Integer, Ti::Type)
        @noinline throwTi(str, lbl, k) =
            throw(ArgumentError("$str ($lbl = $k) does not fit in Ti = $(Ti)"))
        0 ≤ m && (!isbitstype(Ti) || m ≤ typemax(Ti)) || throwTi("number of rows", "m", m)
        0 ≤ n && (!isbitstype(Ti) || n ≤ typemax(Ti)) || throwTi("number of columns", "n", n)
end

function sparse_check(n::Integer, colptr::Vector{Ti}, rowval, nzval) where Ti
    # String interpolation is a performance bottleneck when it's part of the same function,
    # ensure we only do it once committed to the error.
    throwstart(ckp) = throw(ArgumentError("$ckp == colptr[1] != 1"))
    throwmonotonic(ckp, ck, k) = throw(ArgumentError("$ckp == colptr[$(k-1)] > colptr[$k] == $ck"))

    sparse_check_length("colptr", colptr, n+1, String) # don't check upper bound
    ckp = colptr[1]
    ckp == Ti(1) || throwstart(ckp)
    @inbounds for k = 2:n+1
        ck = colptr[k]
        ckp <= ck || throwmonotonic(ckp, ck, k)
        ckp = ck
    end
    sparse_check_length("rowval", rowval, ckp-1, Ti)
    sparse_check_length("nzval", nzval, 0, Ti) # we allow empty nzval !!!
end
function sparse_check_length(rowstr, rowval, minlen, Ti)
    throwmin(len, minlen, rowstr) = throw(ArgumentError("$len == length($rowstr) < $minlen"))
    throwmax(len, max, rowstr) = throw(ArgumentError("$len == length($rowstr) >= $max"))

    len = length(rowval)
    len >= minlen || throwmin(len, minlen, rowstr)
    !isbitstype(Ti) || len < typemax(Ti) || throwmax(len, typemax(Ti), rowstr)
end

size(S::SparseMatrixCSC) = (getfield(S, :m), getfield(S, :n))
size(S::FixedSparseCSC) = (getfield(S, :m), getfield(S, :n))

_goodbuffers(S::AbstractSparseMatrixCSC) = _goodbuffers(size(S)..., getcolptr(S), getrowval(S), getnzval(S))
_checkbuffers(S::AbstractSparseMatrixCSC) = (@assert _goodbuffers(S); S)
_checkbuffers(S::Union{Adjoint, Transpose}) = (_checkbuffers(parent(S)); S)

function _goodbuffers(m, n, colptr, rowval, nzval)
    (length(colptr) == n + 1 && colptr[end] - 1 == length(rowval) == length(nzval))
    # stronger check for debugging purposes
    # && all(issorted(@view rowval[colptr[i]:colptr[i+1]-1]) for i=1:n)
end

"""
    getcolptr(S)

Return the vector of column start indices of an [`AbstractSparseMatrixCSC`](@ref)
pointing into [`rowvals`](@ref) and [`nonzeros`](@ref): column `j` is stored at
positions `getcolptr(S)[j]:(getcolptr(S)[j+1] - 1)`. The returned vector aliases `S`,
but implementations with fixed sparsity may make it read-only. When it is writable,
modifications to it mutate `S`. See also [`getrowval`](@ref), [`getnzval`](@ref)
and [`nzrange`](@ref).

`getcolptr` is not defined for a [`SparseVector`](@ref), which has no column pointers;
use `nzrange(x, 1)` instead.

# Examples
```jldoctest
julia> A = sparse(2I, 3, 3)
3×3 SparseMatrixCSC{Int64, Int64} with 3 stored entries:
 2  ⋅  ⋅
 ⋅  2  ⋅
 ⋅  ⋅  2

julia> getcolptr(A)
4-element Vector{Int64}:
 1
 2
 3
 4
```
"""
getcolptr(S::SparseMatrixCSC) = getfield(S, :colptr)
getcolptr(S::FixedSparseCSC) = getfield(S, :colptr)
getcolptr(S::SparseMatrixCSCView) = view(getcolptr(parent(S)), first(parentindices(S)[2]):(last(parentindices(S)[2]) + 1))
getcolptr(S::SparseMatrixCSCColumnSubset) = error("getcolptr not well-defined for $(typeof(S))")

# The kernels address the storage behind `S` through `getrowval`, `getnzval` and
# `getnzrange`: for a view these are the parent's vectors and the positions of column `j`
# of `S` within them, so `getnzval(S)[getnzrange(S, j)]` holds column `j`. A triangular or
# symmetric/Hermitian wrapper has no `getrowval` or `getnzval`, and `getnzrange` of one
# gives positions in the vectors of `_storageparent(S)`. The public `nonzeros`, `rowvals`
# and `nzrange` instead describe the entries of `S` itself, which for a view are a subset
# of the parent's; for a `SparseMatrixCSC` the two agree. A wrapper has none of the three.
Base.@propagate_inbounds getnzrange(S::AbstractSparseMatrixCSC, col::Integer) = nzrange(S, col)
Base.@propagate_inbounds getnzrange(S::SparseMatrixCSCColumnSubset, col::Integer) = getnzrange(parent(S), parentindices(S)[2][col])
getnzrange(S::UpperTriangular{<:Any,<:SparseMatrixCSCOrView}, i::Integer) = nzrangeup(S.data, i)
getnzrange(S::LowerTriangular{<:Any,<:SparseMatrixCSCOrView}, i::Integer) = nzrangelo(S.data, i)
getnzrange(S::SparseMatrixCSCSymmHerm, i::Integer) = (S.uplo == 'U' ? nzrangeup : nzrangelo)(S.data, i)
# The triangular and symmetric/Hermitian wrappers keep the entries of one triangle of the
# parent, which sit at scattered positions of its storage.
const _SparseTriOrSymHerm{Tv,Ti} = Union{UpperTriangular{Tv,<:SparseMatrixCSCOrView{Tv,Ti}},
                                        LowerTriangular{Tv,<:SparseMatrixCSCOrView{Tv,Ti}},
                                        SparseMatrixCSCSymmHerm{Tv,Ti}}
_storageparent(S) = S
_storageparent(S::_SparseTriOrSymHerm) = parent(S)

# The legacy interface of `AbstractSparseMatrixCSC`: a subtype that implements `rowvals` and
# `nonzeros` in place of `getrowval` and `getnzval`. Kernels reach these fallbacks once per
# entry and `Base.depwarn` walks the backtrace on every call, so it is skipped when warnings
# are off and made once per type and accessor when they are on.
const _legacy_accessor_warned = Set{Tuple{Core.TypeName,Symbol}}()
const _legacy_accessor_lock = ReentrantLock()
@inline _depwarn_legacy_accessor(S, get::Symbol, legacy::Symbol) =
    Base.JLOptions().depwarn == 0 ? nothing : _depwarn_legacy_accessor_on(S, get, legacy)
@noinline function _depwarn_legacy_accessor_on(S, get::Symbol, legacy::Symbol)
    if Base.JLOptions().depwarn == 1
        key = (Base.typename(typeof(S)), get)
        seen = @lock _legacy_accessor_lock (key in _legacy_accessor_warned ||
            (push!(_legacy_accessor_warned, key); false))
        seen && return nothing
    end
    T = nameof(typeof(S))
    Base.depwarn("implementing `$legacy(::$T)` as a storage accessor of a subtype of " *
        "`AbstractSparseMatrixCSC` is deprecated, implement `SparseArrays.$get(::$T)` instead.",
        get)
    return nothing
end

"""
    getrowval(A)

Return the vector of row indices of the structural nonzeros of sparse array `A`.
For a [`SparseMatrixCSC`](@ref) this is the `rowval` field; for a
[`SparseVector`](@ref) it is the `nzind` field. Any modifications to the returned
vector will mutate `A` as well. Providing access to how the row indices are
stored internally can be useful in conjunction with iterating over structural
nonzero values. See also [`getnzval`](@ref) and [`nzrange`](@ref).

For a `SparseMatrixCSC` or a `SparseVector`, `getrowval` is equivalent to
[`rowvals`](@ref). For a view of all rows and some columns of a sparse matrix it returns
the parent's vector, of which `rowvals(A)` is the part belonging to `A`. It is not
defined for a triangular, `Symmetric` or `Hermitian` wrapper of a sparse matrix; use
`getrowval(parent(A))`, which also holds the entries outside the wrapper's triangle.

A subtype of [`AbstractSparseMatrixCSC`](@ref) implements `getrowval`. Calling it on a subtype
that implements only `rowvals` is deprecated.

# Examples
```jldoctest
julia> A = sparse(2I, 3, 3)
3×3 SparseMatrixCSC{Int64, Int64} with 3 stored entries:
 2  ⋅  ⋅
 ⋅  2  ⋅
 ⋅  ⋅  2

julia> getrowval(A)
3-element Vector{Int64}:
 1
 2
 3

julia> getrowval(sparsevec([2, 5], [3.0, 4.0]))
2-element Vector{Int64}:
 2
 5
```
"""
getrowval(S::SparseMatrixCSC) = getfield(S, :rowval)
getrowval(S::FixedSparseCSC) = getfield(S, :rowval)
getrowval(S::AbstractSparseMatrixCSC) = (_depwarn_legacy_accessor(S, :getrowval, :rowvals); rowvals(S))
getrowval(S::SparseMatrixCSCColumnSubset) = getrowval(parent(S))

"""
    getnzval(A)

Return the vector of structural nonzero values of sparse array `A`, i.e. the `nzval`
field of a [`SparseMatrixCSC`](@ref) or [`SparseVector`](@ref). This includes zeros
that are explicitly stored in the sparse array. The returned vector points directly
to the internal nonzero storage of `A`, and any modifications to the returned vector
will mutate `A` as well. See also [`getrowval`](@ref) and [`nzrange`](@ref).

For a `SparseMatrixCSC` or a `SparseVector`, `getnzval` is equivalent to
[`nonzeros`](@ref). For a view of all rows and some columns of a sparse matrix it returns
the parent's vector, of which `nonzeros(A)` is the part belonging to `A`. It is not
defined for a triangular, `Symmetric` or `Hermitian` wrapper of a sparse matrix; use
`getnzval(parent(A))`, which also holds the entries outside the wrapper's triangle.

A subtype of [`AbstractSparseMatrixCSC`](@ref) implements `getnzval`. Calling it on a subtype
that implements only `nonzeros` is deprecated.

# Examples
```jldoctest
julia> A = sparse(2I, 3, 3)
3×3 SparseMatrixCSC{Int64, Int64} with 3 stored entries:
 2  ⋅  ⋅
 ⋅  2  ⋅
 ⋅  ⋅  2

julia> getnzval(A)
3-element Vector{Int64}:
 2
 2
 2

julia> getnzval(sparsevec([2, 5], [3.0, 4.0]))
2-element Vector{Float64}:
 3.0
 4.0
```
"""
getnzval(S::SparseMatrixCSC) = getfield(S, :nzval)
getnzval(S::FixedSparseCSC) = getfield(S, :nzval)
getnzval(S::AbstractSparseMatrixCSC) = (_depwarn_legacy_accessor(S, :getnzval, :nonzeros); nonzeros(S))
getnzval(S::SparseMatrixCSCColumnSubset) = getnzval(parent(S))
nzvalview(S::AbstractSparseMatrixCSC) = view(getnzval(S), 1:nnz(S))
nzvalview(S::SparseMatrixCSCColumnSubset) = nonzeros(S)
# where the stored entries of `S` sit in `getnzval(S)`: a contiguous range for a column range
_storedinds(S::AbstractSparseMatrixCSC) = 1:nnz(S)
function _storedinds(S::SparseMatrixCSCView)
    cols = parentindices(S)[2]
    isempty(cols) && return 1:0   # an empty range need not lie within the parent's columns
    colptr = getcolptr(parent(S))
    return Int(colptr[first(cols)]):Int(colptr[last(cols)+1]) - 1
end
function _storedinds(S::SparseMatrixCSCColumnSubset)
    inds = Int[]
    for col in axes(S, 2)
        append!(inds, getnzrange(S, col))
    end
    return inds
end
widelength(x::Union{SparseColumnView,SparseVectorView}) = length(x)
# `A` itself where it exposes compressed storage through `nzrange`, `rowvals` and `nonzeros`,
# otherwise its sparse copy
_compressed(A) = A
_compressed(A::SparseMatrixCSCSubArray) = A isa SparseMatrixCSCColumnSubset ? A : copy(A)

"""
    nnz(A)

Returns the number of stored (filled) elements in a sparse array. For a column view
or a triangular, `Symmetric` or `Hermitian` wrapper of a sparse matrix, it is the number
of the parent's stored entries that belong to the view or wrapper (for a symmetric or
Hermitian wrapper, those of the stored triangle).

# Examples
```jldoctest
julia> A = sparse(2I, 3, 3)
3×3 SparseMatrixCSC{Int64, Int64} with 3 stored entries:
 2  ⋅  ⋅
 ⋅  2  ⋅
 ⋅  ⋅  2

julia> nnz(A)
3
```
"""
nnz(S::AbstractSparseMatrixCSC) = @inbounds Int(getcolptr(S)[size(S, 2) + 1]) - 1
nnz(S::ReshapedArray{<:Any,1,<:AbstractSparseMatrixCSC}) = nnz(parent(S))
nnz(S::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}) = nnz(parent(S))
nnz(S::Union{SparseMatrixCSCColumnSubset,_SparseTriOrSymHerm}) = nnz1(S)
nnz(S::SparseMatrixCSCView) = length(_storedinds(S))
nnz1(S) = @inbounds sum(length.(getnzrange.(Ref(S), axes(S, 2))))

function Base._simple_count(pred, S::SparseMatrixCSCOrColumnSubset, init)
    n = count(pred, nzvalview(S)) + pred(zero(eltype(S)))*(widelength(S) - nnz(S))
    return _count_total(init, n, widelength(S))
end
# the entries of a lazy adjoint or transpose are those of its parent, each under the wrapper
Base._simple_count(pred, S::AdjOrTrans{<:Any,<:SparseMatrixCSCOrColumnSubset}, init) =
    Base._simple_count(pred ∘ wrapperop(S), parent(S), init)

"""
    nonzeros(A)

Return a vector of the structural nonzero values in sparse array `A`. This
includes zeros that are explicitly stored in the sparse array. The returned
vector points directly to the internal nonzero storage of `A`, and any
modifications to the returned vector will mutate `A` as well. See
[`rowvals`](@ref) and [`nzrange`](@ref).

For a view of all rows and some columns of a sparse matrix, `nonzeros` returns a view
of the parent's storage holding the entries of `A` only, so `length(nonzeros(A))` is
`nnz(A)` and writes to it mutate the parent. For a view of a range of columns the view is
contiguous; for another column subset it gathers the positions of the stored entries,
which takes time proportional to `nnz(A)`.

`nonzeros`, [`rowvals`](@ref) and [`nzrange`](@ref) are not defined for a triangular,
`Symmetric` or `Hermitian` wrapper of a sparse matrix, whose entries are not a compressed
column structure of their own. Convert the wrapper with `sparse`, or work on `parent(A)`.

# Examples
```jldoctest
julia> A = sparse(2I, 3, 3)
3×3 SparseMatrixCSC{Int64, Int64} with 3 stored entries:
 2  ⋅  ⋅
 ⋅  2  ⋅
 ⋅  ⋅  2

julia> nonzeros(A)
3-element Vector{Int64}:
 2
 2
 2

julia> nonzeros(view(A, :, 2:3))
2-element view(::Vector{Int64}, 2:3) with eltype Int64:
 2
 2
```
"""
nonzeros(S::SparseMatrixCSC) = getnzval(S)
nonzeros(S::FixedSparseCSC) = getnzval(S)
nonzeros(S::SparseMatrixCSCColumnSubset) = view(getnzval(S), _storedinds(S))

"""
    rowvals(A)

Return a vector of the row indices of sparse array `A`. Any modifications to the returned
vector will mutate `A` as well. Providing access to how the row indices are
stored internally can be useful in conjunction with iterating over structural
nonzero values. See also [`nonzeros`](@ref) and [`nzrange`](@ref).

# Examples
```jldoctest
julia> A = sparse(2I, 3, 3)
3×3 SparseMatrixCSC{Int64, Int64} with 3 stored entries:
 2  ⋅  ⋅
 ⋅  2  ⋅
 ⋅  ⋅  2

julia> rowvals(A)
3-element Vector{Int64}:
 1
 2
 3
```

For a view of all rows and some columns of a sparse matrix, `rowvals` returns a view of
the parent's vector holding the row indices of the entries of `A` only, matching
[`nonzeros`](@ref). For a sparse vector or a column view of a sparse matrix, `rowvals`
returns the indices of the stored entries:

```jldoctest
julia> rowvals(sparsevec([2, 5], [1.5, 2.5], 6))
2-element Vector{Int64}:
 2
 5
```
"""
rowvals(S::SparseMatrixCSC) = getrowval(S)
rowvals(S::FixedSparseCSC) = getrowval(S)
rowvals(S::SparseMatrixCSCColumnSubset) = view(getrowval(S), _storedinds(S))

"""
    nzrange(A, col::Integer)

Return the range of positions of the stored entries of column `col` of the sparse matrix
`A` in [`rowvals(A)`](@ref rowvals) and [`nonzeros(A)`](@ref nonzeros). Looping over the
columns and over this range visits every stored entry once, in storage order.

# Examples
```jldoctest
julia> A = sparse([1, 3, 2], [1, 1, 3], [10, 30, 20]);

julia> rows, vals = rowvals(A), nonzeros(A);

julia> [(rows[k], j, vals[k]) for j in axes(A, 2) for k in nzrange(A, j)]
3-element Vector{Tuple{Int64, Int64, Int64}}:
 (1, 1, 10)
 (3, 1, 30)
 (2, 3, 20)
```

The same loop works on a view of all rows and some columns of `A`, whose `nzrange`
indexes the `rowvals` and `nonzeros` of the view. For a view of a range of columns each
call is O(1); for another column subset `nzrange(A, col)` sums the lengths of the
preceding columns, so it is O(`col`).

!!! warning
    Adding or removing a stored entry invalidates the range, so do not change the
    pattern of the matrix while iterating.
"""
Base.@propagate_inbounds nzrange(S::AbstractSparseMatrixCSC, col::Integer) = getcolptr(S)[col]:(getcolptr(S)[col+1]-1)
Base.@propagate_inbounds function nzrange(S::SparseMatrixCSCView, col::Integer)
    r = getnzrange(S, col)
    off = first(_storedinds(S)) - 1
    return (first(r) - off):(last(r) - off)
end
function nzrange(S::SparseMatrixCSCColumnSubset, col::Integer)
    @boundscheck checkbounds(axes(S, 2), col)
    off = 0
    @inbounds for k in 1:col-1
        off += length(getnzrange(S, k))
    end
    return (off + 1):(off + length(@inbounds getnzrange(S, col)))
end
# positions in `getnzval(A)` of the stored entries of column `i` up to (and including
# if excl=false) the diagonal
function nzrangeup(A, i, excl=false)
    r = getnzrange(A, i); r1 = r.start; r2 = r.stop
    rv = getrowval(A)
    @inbounds r2 < r1 || rv[r2] <= i - excl ? r : r1:(searchsortedlast(view(rv, r1:r2), i - excl) + r1-1)
end
# the same from the diagonal (included if excl=false) to the end
function nzrangelo(A, i, excl=false)
    r = getnzrange(A, i); r1 = r.start; r2 = r.stop
    rv = getrowval(A)
    @inbounds r2 < r1 || rv[r1] >= i + excl ? r : (searchsortedfirst(view(rv, r1:r2), i + excl) + r1-1):r2
end
# how the stored triangle of a symmetric/Hermitian wrapper is walked: its range within a
# column, and the maps applied to diagonal and to mirrored off-diagonal entries
_symherm_ops(t::AbstractChar) = (_isuppercase(t) ? nzrangeup : nzrangelo,
    _uppercase(t) == 'S' ? identity : real, _uppercase(t) == 'S' ? transpose : adjoint)
_symherm_ops(A::HermOrSym) = _symherm_ops(LinearAlgebra.wrapper_char(A))

indtype(S::SparseMatrixCSCColumnSubset{<:Any,Ti}) where {Ti} = Ti

function Base.isstored(A::AbstractSparseMatrixCSC, i::Integer, j::Integer)
    @boundscheck checkbounds(A, i, j)
    rows = getrowval(A)
    @inbounds for istored in nzrange(A, j) # could do binary search if the row indices are sorted?
        i == rows[istored] && return true
    end
    return false
end

function Base.isstored(A::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}, i::Integer, j::Integer)
    @boundscheck checkbounds(A, i, j)
    cols = getrowval(parent(A))
    @inbounds for istored in nzrange(parent(A), i)
        j == cols[istored] && return true
    end
    return false
end

function Base.summary(io::IO, S::SparseMatrixCSCMaybeAdjOrTrans)
    _checkbuffers(S)

    xnnz = nnz(S)
    m, n = size(S)
    print(io, m, "×", n, " ", typeof(S), " with ", xnnz, " stored ",
              xnnz == 1 ? "entry" : "entries")
    nothing
end

using Base: show_circular
const SparseShowable = Union{SparseMatrixCSCMaybeAdjOrTrans, SparseMatrixCSCView,
    AdjOrTrans{<:Any,<:AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}},
    HermOrSym{<:Any,<:SparseMatrixCSCOrView}, SparseTriangular, Diagonal{<:Any,<:SparseVectorOrView}}

function Base.show(io::IO, ::MIME"text/plain", S::SparseShowable)
    isempty(S) && get(io, :compact, false) && return show(io, S)
    summary(io, S)
    isempty(S) && return

    if get(io, :limit, false)
        screen = displaysize(io)::Tuple{Int, Int}
        screen[1] <= 4 && return print(io, ": …")
    else
        screen = typemax(Int), typemax(Int)
    end

    show_circular(io, S) && return
    io = IOContext(io, :compact=>true, :typeinfo=>eltype(S), :SHOWN_SET=>S)

    if !get(io, :limit, false) || screen[1] < size(S, 1) + 4 || screen[2] < 3size(S, 2)
        _show_with_braille_patterns(io, S)
    else
        _show_with_dotted_zeros(io, S)
    end
end

# (row, column, k) for each entry of S as displayed, where k indexes `_shown_values(S)`, or
# is 0 for an implicit unit diagonal
_shown_entries(S::SparseMatrixCSCOrView) =
    ((getrowval(S)[k], j, k) for j in axes(S, 2) for k in getnzrange(S, j))
_shown_entries(S::AdjOrTrans) = ((j, i, k) for (i, j, k) in _shown_entries(parent(S)))
function _shown_entries(T::SparseTriangular)
    A = parent(T)
    unit = T isa UnitUpperOrUnitLowerTriangular
    rng = T isa UpperOrUnitUpperTriangular ? nzrangeup : nzrangelo
    stored = ((getrowval(A)[k], j, k) for j in axes(A, 2) for k in rng(A, j, unit))
    return unit ? Iterators.flatten((stored, ((j, j, 0) for j in axes(A, 2)))) : stored
end
function _shown_entries(H::HermOrSym{<:Any,<:SparseMatrixCSCOrView})
    A = parent(H)
    rng = H.uplo == 'U' ? nzrangeup : nzrangelo
    stored = ((getrowval(A)[k], j, k) for j in axes(A, 2) for k in rng(A, j))
    return Iterators.flatten((stored, ((j, i, k) for (i, j, k) in stored if i != j)))
end
_shown_entries(D::Diagonal{<:Any,<:SparseVectorOrView}) =
    ((i, i, k) for (k, i) in enumerate(nonzeroinds(D.diag)))

_shown_values(S::SparseMatrixCSCOrView) = getnzval(S)
_shown_values(S::Union{AdjOrTrans,SparseTriangular,HermOrSym}) = _shown_values(parent(S))
_shown_values(D::Diagonal{<:Any,<:SparseVectorOrView}) = nonzeros(D.diag)

"""
    ColumnIndices(S::AbstractSparseMatrixCSC)

Return the column indices of the stored values in `S`.
This is an internal type that is used in displaying sparse matrices,
and is not a part of the public interface.
"""
struct ColumnIndices{Ti,S<:AbstractSparseMatrixCSC{<:Any,Ti}} <: AbstractVector{Ti}
    arr :: S
end

Base.size(C::ColumnIndices) = (nnz(C.arr),)
# returns the column index of the n-th non-zero value from the column pointer
@inline function getindex(C::ColumnIndices, i::Int)
    @boundscheck checkbounds(C, i)
    colptr = getcolptr(C.arr)
    ind = searchsortedlast(colptr, i)
    eltype(C)(ind)
end

# always show matrices as `sparse(I, J, K)`
function Base.show(io::IO, _S::SparseMatrixCSCMaybeAdjOrTrans)
    _checkbuffers(_S)
    # can't use `findnz`, because that expects all values not to be #undef
    S = _S isa Adjoint || _S isa Transpose ? parent(_S) : _S
    I = getrowval(S)
    K = getnzval(S)
    m, n = size(S)
    if _S isa Adjoint
        print(io, "adjoint(")
    elseif _S isa Transpose
        print(io, "transpose(")
    end
    print(io, "sparse(", I, ", ")
    show(io, ColumnIndices(S))
    print(io, ", ", K, ", ", m, ", ", n, ")")
    if _S isa Adjoint || _S isa Transpose
        print(io, ")")
    end
end

const brailleBlocks = UInt16['⠁', '⠂', '⠄', '⡀', '⠈', '⠐', '⠠', '⢀']
function _show_with_braille_patterns(io::IO, S::SparseShowable, entries=_shown_entries(S))
    # The maximum number of characters we allow to display the matrix
    h, w = if get(io, :limit, false)::Bool
        displaysize(io) .- (4, 2)
    else
        typemax(Int)÷4, typemax(Int)÷2
    end::Tuple{Int, Int}

    warn = false
    try
        zero(eltype(S))
    catch
        warn = true
        h -= 1
    end

    # In order to prevent aliasing, we only scale down by full integers.
    # Note each character has 4 dots of height and 2 dots of width.
    scale = maximum(cld.(size(S), (4h, 2w)))
    char_h, char_w = cld.(size(S), (4scale, 2scale))

    scale != 1 && print(io, ", displaying at 1/$scale scale")
    println(io, ":")

    # Rows of output are cols of `brailleGrid` since julia is column-major
    brailleGrid = fill(UInt16(10240), char_w + 3, char_h)
    brailleGrid[[1,end-1,end],:] .= ['⎢', '⎥', '\n']
    brailleGrid[[1,end-1],[1,end]] .= ['⎡';'⎤';;'⎣';'⎦']
    char_h == 1 && (brailleGrid[[1,end-1],1] .= ['[', ']'])

    for (i, j) in entries
        row, col = fldmod1.(cld.((i, j), scale), (4, 2))
        brailleGrid[col[1]+1, row[1]] |= brailleBlocks[row[2] + 4(col[2]-1)]
    end
    foreach(c -> print(io, Char(c)), @view brailleGrid[1:end-1])

    warn && printstyled(stderr, "\nWARNING: could not find generic zero for given elements. expect errors and inconsistent results", color=:red)
end

using Base: alignment
function _show_with_dotted_zeros(io::IO, S::SparseShowable)
    # only reached when S fits on the screen, so collecting its entries is cheap
    entries = collect(_shown_entries(S))
    vals = _shown_values(S)
    rows, cols = getindex.(entries, 1), getindex.(entries, 2)
    shown(k) = k == 0 || isassigned(vals, k)
    # a repeated entry is marked instead of read, as indexing may find an unassigned copy
    seen, repeated = Set{NTuple{2,Int}}(), Set{NTuple{2,Int}}()
    for ij in zip(rows, cols)
        push!(ij in seen ? repeated : seen, ij)
    end

    align = [shown(k) && !((i, j) in repeated) ? alignment(io, S[i, j]) : (3, 3) for (i, j, k) in entries]

    colwidths = [maximum.((first,last), Ref(align[findall(==(col), cols)]);init=0) for col in axes(S,2)]
    displaysize(io)[2] < sum(sum.(colwidths) .+ 2) && return _show_with_braille_patterns(io, S, entries)

    println(io, ":")

    warn = false
    for row in axes(S,1)
        for col in axes(S,2)
            index =       findall(==(col), cols)
            index = index[findall(==(row), rows[index])]
            l, r = colwidths[col]
            if isempty(index) # no value here, print an aligned dot
                l, r = cld(l+r-1, 2) + 1, div(l+r-1, 2) + 1
                print(io, " "^l * "⋅" * (col==axes(S,2)[end] ? "" : " "^r))
            elseif length(index) == 1 # print the element with 1 space of buffer on each side
                l, r = (l+1, r+1) .- align[index[]]
                print(io, " "^l)
                shown(entries[index[]][3]) ? show(io, S[row, col]) : print(io, "#undef")
                col == axes(S,2)[end] || print(io, " "^r)
            else
                l, r = cld(l+r-1, 2) + 1, div(l+r-1, 2) + 1
                printstyled(io, " "^l * "‼" * (col==axes(S,2)[end] ? "" : " "^r); color=:red)
                warn = true
            end
        end
        row == axes(S,1)[end] || println(io)
    end
    if warn
        printstyled(stderr, "\nWARNING: array contains duplicate entries (shown as ‼). expect errors and inconsistent results", color=:red)
    end
    try
        zero(eltype(S))
    catch
        printstyled(stderr, "\nWARNING: could not find generic zero for given elements. expect errors and inconsistent results", color=:red)
    end

end

# The dense-operand methods in LinearAlgebra accept the thin shapes, so the sparse operands
# get them too. See SparseQMatOperand.
for QT in (:LinAlgLeftQs, :LQPackedQ), Q in (QT, :(AdjointQ{<:Any,<:$QT}))
    @eval begin
        (*)(Q::$Q, B::SparseQMatOperand) = Q * Matrix(B)
        (*)(Q::$Q, b::SparseQVecOperand) = Q * Vector(b)
        (*)(A::SparseQMatOperand, Q::$Q) = Matrix(A) * Q
        (*)(a::SparseQVecOperand, Q::$Q) = Vector(a) * Q
    end
end

## Reshape

function sparse_compute_reshaped_colptr_and_rowval!(colptrS::Vector{Ti}, rowvalS::Vector{Ti},
                                                   mS::Int, nS::Int, colptrA::AbstractVector{Ta},
                                                   rowvalA::AbstractVector{Ta}, mA::Int, nA::Int) where {Ti,Ta}
    lrowvalA = length(rowvalA)
    maxrowvalA = (lrowvalA > 0) ? maximum(rowvalA) : zero(Ta)
    ((length(colptrA) == (nA+1)) && (maximum(colptrA) <= (lrowvalA+1)) && (maxrowvalA <= mA)) || throw(BoundsError())

    # The linear index of the stored entries increases along the walk, so the destination
    # column is advanced by comparing against the index where the next column starts,
    # rather than recomputed with a division per entry. The boundaries are kept in `UInt`,
    # where a column start plus the row count cannot overflow, since a source with as
    # many as `typemax(Int) + 1` entries reaches a linear index of `typemax(Int)`.
    colptrS[1] = 1
    colS = 1
    colSstart = UInt(0)     # linear index of the entry before column `colS` of the destination
    colSend = UInt(mS)      # first linear index past column `colS`
    ptr = 1
    @inbounds for colA in 1:nA
        offsetA = (colA - 1) * mA
        ptrend = Int(colptrA[colA+1]) - 1
        for p in ptr:ptrend
            i = (offsetA + Int(rowvalA[p]) - 1) % UInt
            while i >= colSend
                colS += 1
                colSstart = colSend
                colSend += UInt(mS)
                colptrS[colS] = p
            end
            rowvalS[p] = (i - colSstart) % Int + 1
        end
        ptr = ptrend + 1
    end
    @inbounds while colS <= nS
        colptrS[colS+1] = ptr
        colS += 1
    end
end

function copy(ra::ReshapedArray{<:Any,2,<:AbstractSparseMatrixCSC})
    mS,nS = size(ra)
    a = parent(ra)
    mA,nA = size(a)
    numnz = nnz(a)
    colptr = similar(getcolptr(a), nS+1)
    rowval = similar(getrowval(a))
    nzval = copy(getnzval(a))

    sparse_compute_reshaped_colptr_and_rowval!(colptr, rowval, mS, nS, getcolptr(a), getrowval(a), mA, nA)

    return SparseMatrixCSC(mS, nS, colptr, rowval, nzval)
end

## Alias detection and prevention
using Base: dataids, unaliascopy
Base.dataids(S::AbstractSparseMatrixCSC) = _is_fixed(S) ? dataids(getnzval(S)) : (dataids(getcolptr(S))..., dataids(getrowval(S))..., dataids(getnzval(S))...)
# LinearAlgebra's aliasing checks compare these one by one, so that empty buffers, which
# share one `Memory` and report as aliased through `dataids`, are not taken for overlap
LinearAlgebra.aliasparts(S::AbstractSparseMatrixCSC) = _storagebuffers(S)
Base.unaliascopy(S::AbstractSparseMatrixCSC) = typeof(S)(size(S, 1), size(S, 2),
    _is_fixed(S) ? getcolptr(S) : unaliascopy(getcolptr(S)),
    _is_fixed(S) ? getrowval(S) : unaliascopy(getrowval(S)),
    unaliascopy(getnzval(S)))

## Constructors

copy(S::AbstractSparseMatrixCSC) =
    SparseMatrixCSC(size(S, 1), size(S, 2), copy(getcolptr(S)), copy(getrowval(S)), copy(getnzval(S)))
copy(S::FixedSparseCSC) =
    FixedSparseCSC(size(S, 1), size(S, 2), getcolptr(S), getrowval(S), copy(getnzval(S)))
# Throw the conversion error of `copyto!(dest, vals)` before a caller rewrites the pattern
# that goes with `dest`. A loop that cannot throw compiles away.
_checkconvertible(::Type{T}, vals::AbstractArray{<:T}) where {T} = nothing
function _checkconvertible(::Type{T}, vals::AbstractArray) where {T}
    for v in vals
        convert(T, v)
    end
    return nothing
end
# Whether an index type counts `nz` stored entries, whose count plus one is the last column pointer.
_nnzfits(::Type{Ti}, nz::Integer) where {Ti} = !(Base.hastypemax(Ti) && nz >= typemax(Ti))
_checknnzfits(::Type{Ti}, nz::Integer) where {Ti} =
    _nnzfits(Ti, nz) ||
        throw(ArgumentError(lazy"the index type $Ti cannot hold $nz stored entries; use a larger index type"))

function copyto!(A::AbstractSparseMatrixCSC, B::AbstractSparseMatrixCSC)
    _is_fixed(A) && return _copyto_fixed!(A, B)
    _checkconvertible(eltype(A), getnzval(B))
    # If the two matrices have the same length then all the
    # elements in A will be overwritten.
    if widelength(A) == widelength(B)
        _checknnzfits(indtype(A), length(getnzval(B)))
        resize!(getnzval(A), length(getnzval(B)))
        resize!(getrowval(A), length(getrowval(B)))
        if size(A) == size(B)
            # Simple case: we can simply copy the internal fields of B to A.
            copyto!(getcolptr(A), getcolptr(B))
            copyto!(getrowval(A), getrowval(B))
        else
            # This is like a "reshape B into A".
            sparse_compute_reshaped_colptr_and_rowval!(getcolptr(A), getrowval(A), size(A, 1), size(A, 2), getcolptr(B), getrowval(B), size(B, 1), size(B, 2))
        end
    else
        widelength(A) >= widelength(B) || throw(BoundsError())
        lB = widelength(B)
        lB == 0 && return A   # nothing to overwrite, as for dense
        nnzA = nnz(A)
        nnzB = nnz(B)
        # Up to which col, row, and ptr in rowval/nzval will A be overwritten?
        lastmodcolA = Int(div(lB - 1, size(A, 1))) + 1
        lastmodrowA = Int(mod(lB - 1, size(A, 1))) + 1
        lastmodptrA = Int(getcolptr(A)[lastmodcolA])
        while lastmodptrA < getcolptr(A)[lastmodcolA+1] && getrowval(A)[lastmodptrA] <= lastmodrowA
            lastmodptrA += 1
        end
        lastmodptrA -= 1
        _checknnzfits(indtype(A), nnzB + nnzA - lastmodptrA)
        if lastmodptrA >= nnzB
            # A will have fewer non-zero elements; unmodified elements are kept at the end.
            deleteat!(getrowval(A), nnzB+1:lastmodptrA)
            deleteat!(getnzval(A), nnzB+1:lastmodptrA)
        else
            # A will have more non-zero elements; unmodified elements are kept at the end.
            resize!(getrowval(A), nnzB + nnzA - lastmodptrA)
            resize!(getnzval(A), nnzB + nnzA - lastmodptrA)
            copyto!(getrowval(A), nnzB+1, getrowval(A), lastmodptrA+1, nnzA-lastmodptrA)
            copyto!(getnzval(A), nnzB+1, getnzval(A), lastmodptrA+1, nnzA-lastmodptrA)
        end
        # Adjust colptr accordingly.
        @inbounds for i in 2:length(getcolptr(A))
            getcolptr(A)[i] += nnzB - lastmodptrA
        end
        sparse_compute_reshaped_colptr_and_rowval!(getcolptr(A), getrowval(A), size(A, 1), lastmodcolA-1, getcolptr(B), getrowval(B), size(B, 1), size(B, 2))
    end
    copyto!(getnzval(A), getnzval(B))
    return _checkbuffers(A)
end

function copyto!(dest::AbstractMatrix, Rdest::CartesianIndices{2},
                 src::AbstractSparseMatrixCSC{T}, Rsrc::CartesianIndices{2}) where {T}
    isempty(Rdest) && return dest
    if size(Rdest) != size(Rsrc)
        throw(ArgumentError("source and destination must have same size (got $(size(Rsrc)) and $(size(Rdest)))"))
    end
    checkbounds(dest, Rdest)
    checkbounds(src, Rsrc)
    src′ = Base.unalias(dest, src)
    _is_fixed(dest) ? _checkfixedcopyto(dest, Rdest, src′, Rsrc) : _checkblockconvert(eltype(dest), src′, Rsrc)
    for I in Rdest
        @inbounds dest[I] = zero(T) # implicitly convert to eltype(dest), throw if not possible
    end
    rows, cols = Rsrc.indices
    lin = LinearIndices(Base.IdentityUnitRange.(Rsrc.indices))
    @inbounds for col in cols, ptr in nzrange(src′, col)
        row = getrowval(src′)[ptr]
        if row in rows
            val = getnzval(src′)[ptr]
            I = Rdest[lin[row, col]]
            dest[I] = val
        end
    end
    return dest
end

# Find the stored entry of the block that does not convert before the block is zeroed. A
# check that cannot fail compiles away.
_checkblockconvert(::Type{Tv}, ::AbstractSparseMatrixCSC{<:Tv}, ::CartesianIndices{2}) where {Tv} = nothing
function _checkblockconvert(::Type{Tv}, src::AbstractSparseMatrixCSC, Rsrc::CartesianIndices{2}) where {Tv}
    rows, cols = Rsrc.indices
    for col in cols, ptr in nzrange(src, col)
        getrowval(src)[ptr] in rows && convert(Tv, getnzval(src)[ptr])
    end
    return nothing
end

# A fixed destination takes a stored entry of `src` only where it has one itself. Find the
# entry that does not fit, or does not convert, before the block is zeroed.
function _checkfixedcopyto(dest::AbstractSparseMatrixCSC{Tv}, Rdest::CartesianIndices{2},
                           src::AbstractSparseMatrixCSC{T}, Rsrc::CartesianIndices{2}) where {Tv,T}
    convert(Tv, zero(T))
    rows, cols = Rsrc.indices
    lin = LinearIndices(Base.IdentityUnitRange.(Rsrc.indices))
    destrows = getrowval(dest)
    for col in cols, ptr in nzrange(src, col)
        row = getrowval(src)[ptr]
        row in rows || continue
        v = convert(Tv, getnzval(src)[ptr])
        i, j = Tuple(Rdest[lin[row, col]])
        r = nzrange(dest, j)
        k = searchsortedfirst(view(destrows, r), i) + first(r) - 1
        (k <= last(r) && destrows[k] == i) || _isimplicitzero(v, Tv) || _throwfixedinsert(dest, i, j)
    end
    return nothing
end

## similar
#
# parent method for similar that preserves stored-entry structure (for when new and old dims match)
function _sparsesimilar(S::AbstractSparseMatrixCSC, ::Type{TvNew}, ::Type{TiNew}) where {TvNew,TiNew}
    newcolptr = copyto!(similar(getcolptr(S), TiNew), getcolptr(S))
    newrowval = copyto!(similar(getrowval(S), TiNew), getrowval(S))
    return SparseMatrixCSC(size(S, 1), size(S, 2), newcolptr, newrowval, similar(getnzval(S), TvNew))
end
# parent methods for similar that preserves only storage space (for when new dims are 2-d)
_sparsesimilar(S::AbstractSparseMatrixCSC, ::Type{TvNew}, ::Type{TiNew}, dims::Dims{2}) where {TvNew,TiNew} =
    sizehint!(spzeros(TvNew, TiNew, dims...), length(getnzval(S)))
# parent method for similar that allocates an empty sparse vector (for when new dims are 1-d)
_sparsesimilar(S::AbstractSparseMatrixCSC, ::Type{TvNew}, ::Type{TiNew}, dims::Dims{1}) where {TvNew,TiNew} =
    SparseVector(dims..., similar(getrowval(S), TiNew, 0), similar(getnzval(S), TvNew, 0))

# The following methods hook into the AbstractArray similar hierarchy. The first method
# covers similar(A[, Tv]) calls, which preserve stored-entry structure, and the latter
# methods cover similar(A[, Tv], shape...) calls, which partially preserve
# storage space when the shape calls for a two-dimensional result.

"""
    similar(A::AbstractSparseMatrixCSC{Tv,Ti}, [::Type{TvNew}, ::Type{TiNew}, m::Integer, n::Integer]) where {Tv,Ti}

Create a `SparseMatrixCSC` with the given element type, index type and size, based on `A`.
Each of them defaults to that of `A`.

When no size is given, the result stores the same entries as `A`, with uninitialized
values. When a size is given, the result stores no entries, and has room for as many as
`A` stores.

The result is a writable `SparseMatrixCSC` also when `A` is a `FixedSparseCSC`; `copy`
keeps a fixed pattern.

# Examples
```jldoctest
julia> A = sparse([1, 2], [1, 2], [1.5, 2.5]);

julia> B = similar(A, Int);

julia> rowvals(B) == rowvals(A), eltype(B)
(true, Int64)

julia> similar(A, 3, 4)
3×4 SparseMatrixCSC{Float64, Int64} with 0 stored entries:
 ⋅  ⋅  ⋅  ⋅
 ⋅  ⋅  ⋅  ⋅
 ⋅  ⋅  ⋅  ⋅
```
"""
similar(S::AbstractSparseMatrixCSC{<:Any,Ti}, ::Type{TvNew}) where {Ti,TvNew} =
    _sparsesimilar(S, TvNew, Ti)

similar(S::AbstractSparseMatrixCSC{<:Any,Ti}, ::Type{TvNew}, dims::Union{Dims{1},Dims{2}}) where {Ti,TvNew} =
    _sparsesimilar(S, TvNew, Ti, dims)

# The following methods cover similar(A, Tv, Ti[, shape...]) calls, which specify the
# result's index type in addition to its entry type, and aren't covered by the hooks above.
# The calls without shape again preserve stored-entry structure, whereas those with shape
# preserve storage space when the shape calls for a two-dimensional result.
similar(S::AbstractSparseMatrixCSC, ::Type{TvNew}, ::Type{TiNew}) where{TvNew,TiNew} =
    _sparsesimilar(S, TvNew, TiNew)
similar(S::AbstractSparseMatrixCSC, ::Type{TvNew}, ::Type{TiNew}, dims::Union{Dims{1},Dims{2}}) where {TvNew,TiNew} =
    _sparsesimilar(S, TvNew, TiNew, dims)
similar(S::AbstractSparseMatrixCSC, ::Type{TvNew}, ::Type{TiNew}, m::Integer) where {TvNew,TiNew} =
    _sparsesimilar(S, TvNew, TiNew, (m,))
similar(S::AbstractSparseMatrixCSC, ::Type{TvNew}, ::Type{TiNew}, m::Integer, n::Integer) where {TvNew,TiNew} =
    _sparsesimilar(S, TvNew, TiNew, (m, n))

function Base.sizehint!(S::SparseMatrixCSC, n::Integer)
    nhint = Int(min(n, widelength(S)))
    sizehint!(getrowval(S), nhint)
    sizehint!(getnzval(S),  nhint)
    return S
end

## Transposition and permutation methods

"""
    halfperm!(X::AbstractSparseMatrixCSC{Tv,Ti}, A::AbstractSparseMatrixCSC{TvA,Ti},
              q::AbstractVector{<:Integer}, f::Function = identity) where {Tv,TvA,Ti}

Column-permute and transpose `A`, simultaneously applying `f` to each entry of `A`, storing
the result `(f(A)Q)^T` (`map(f, transpose(A[:,q]))`) in `X`.

Element type `Tv` of `X` must match `f(::TvA)`, where `TvA` is the element type of `A`.
`X`'s dimensions must match those of `transpose(A)` (`size(X, 1) == size(A, 2)` and
`size(X, 2) == size(A, 1)`), and `X` must have enough storage to accommodate all allocated
entries in `A` (`length(rowvals(X)) >= nnz(A)` and `length(nonzeros(X)) >= nnz(A)`).
Column-permutation `q`'s length must match `A`'s column count (`length(q) == size(A, 2)`).

This method is the parent of several methods performing transposition and permutation
operations on [`SparseMatrixCSC`](@ref)s. As this method performs no argument checking,
prefer the safer child methods (`[c]transpose[!]`, `permute[!]`) to direct use.

This method implements the `HALFPERM` algorithm described in F. Gustavson, "Two fast
algorithms for sparse matrices: multiplication and permuted transposition," ACM TOMS 4(3),
250-269 (1978). The algorithm runs in `O(size(A, 1), size(A, 2), nnz(A))` time and requires no space
beyond that passed in.
"""
function halfperm!(X::AbstractSparseMatrixCSC{Tv,Ti}, A::AbstractSparseMatrixCSC{TvA,Ti},
        q::AbstractVector{<:Integer}, f::F = identity) where {Tv,TvA,Ti,F<:Function}
    _is_fixed(X) && return _copyto_fixed!(X, halfperm!(spzeros(Tv, Ti, size(A, 2), size(A, 1)), A, q, f))
    _computecolptrs_halfperm!(X, A)
    _distributevals_halfperm!(X, A, q, f)
    return X
end
"""
Helper method for `halfperm!`. Computes `transpose(A[:,q])`'s column pointers, storing them
shifted one position forward in `getcolptr(X)`; `_distributevals_halfperm!` fixes this shift.
"""
function _computecolptrs_halfperm!(X::AbstractSparseMatrixCSC{Tv,Ti}, A::AbstractSparseMatrixCSC{TvA,Ti}) where {Tv,TvA,Ti}
    # Compute `transpose(A[:,q])`'s column counts. Store shifted forward one position in getcolptr(X).
    fill!(getcolptr(X), 0)
    @inbounds for k in 1:nnz(A)
        getcolptr(X)[getrowval(A)[k] + 1] += 1
    end
    # Compute `transpose(A[:,q])`'s column pointers. Store shifted forward one position in getcolptr(X).
    getcolptr(X)[1] = 1
    countsum = 1
    @inbounds for k in 2:(size(A, 1) + 1)
        overwritten = getcolptr(X)[k]
        getcolptr(X)[k] = countsum
        countsum += overwritten
    end
end
"""
Helper method for `halfperm!`. With `transpose(A[:,q])`'s column pointers shifted one
position forward in `getcolptr(X)`, computes `map(f, transpose(A[:,q]))` by appropriately
distributing `rowvals(A)` and `f`-transformed `nonzeros(A)` into `rowvals(X)` and `nonzeros(X)`
respectively. Simultaneously fixes the one-position-forward shift in `getcolptr(X)`.
"""
@noinline function _distributevals_halfperm!(X::AbstractSparseMatrixCSC{Tv,Ti},
        A::AbstractSparseMatrixCSC{TvA,Ti}, q::AbstractVector{<:Integer}, f::F) where {Tv,TvA,Ti,F<:Function}
    resize!(getnzval(X), nnz(A))
    resize!(getrowval(X), nnz(A))
    @inbounds for Xi in axes(A,2)
        Aj = q[Xi]
        for Ak in nzrange(A, Aj)
            Ai = getrowval(A)[Ak]
            Xk = getcolptr(X)[Ai + 1]
            getrowval(X)[Xk] = Xi
            getnzval(X)[Xk] = f(getnzval(A)[Ak])
            getcolptr(X)[Ai + 1] += 1
        end
    end
    return # kill potential type instability
end
"""
    ftranspose!(X::AbstractSparseMatrixCSC{Tv,Ti}, A::AbstractSparseMatrixCSC{Tv,Ti}, f::Function) where {Tv,Ti}

Store the transpose of `A` in `X`, applying the function `f` to each stored value, and
return `X`. A zero that `f` returns stays stored. `size(X)` must equal
`size(transpose(A))`, and `X` must not share memory with `A`. Nothing is allocated beyond
growing the row indices and values of `X` when they are too short.

See also [`transpose!`](@ref) and [`adjoint!`](@ref), which are `ftranspose!` with
`identity` and `conj`.

# Examples
```jldoctest
julia> A = sparse([1, 1, 2], [1, 2, 2], [1.0, 2.0, 3.0]);

julia> ftranspose!(similar(A), A, x -> 10x)
2×2 SparseMatrixCSC{Float64, Int64} with 3 stored entries:
 10.0    ⋅
 20.0  30.0
```
"""
function ftranspose!(X::AbstractSparseMatrixCSC{Tv,Ti}, A::AbstractSparseMatrixCSC{Tv,Ti}, f::F) where {Tv,Ti,F<:Function}
    # Check compatibility of source argument A and destination argument X
    if size(X, 2) != size(A, 1)
        throw(DimensionMismatch(string("destination argument `X`'s column count, ",
            "`size(X, 2) (= $(size(X, 2)))`, must match source argument `A`'s row count, `size(A, 1) (= $(size(A, 1)))`")))
    elseif size(X, 1) != size(A, 2)
        throw(DimensionMismatch(string("destination argument `X`'s row count, ",
            "`size(X, 1) (= $(size(X, 1)))`, must match source argument `A`'s column count, `size(A, 2) (= $(size(A, 2)))`")))
    # halfperm! overwrites X's buffers while reading A's. With nnz(A) == 0 only the colptr is
    # written, and the empty rowval/nzval buffers would falsely alias (they share one `Memory`)
    elseif nnz(A) > 0 ? Base.mightalias(X, A) : Base.mightalias(getcolptr(X), getcolptr(A))
        throw(ArgumentError("destination argument `X` must not share memory with source argument `A`"))
    end
    halfperm!(X, A, axes(A,2), f)
end

"""
    transpose!(X::AbstractSparseMatrixCSC{Tv,Ti}, A::AbstractSparseMatrixCSC{Tv,Ti}) where {Tv,Ti}

Store the transpose of `A` in `X` and return `X`. `size(X)` must equal
`size(transpose(A))`, and `X` must not share memory with `A`. Nothing is allocated beyond
growing the row indices and values of `X` when they are too short.

See also [`ftranspose!`](@ref).
"""
transpose!(X::AbstractSparseMatrixCSC{Tv,Ti}, A::AbstractSparseMatrixCSC{Tv,Ti}) where {Tv,Ti} = ftranspose!(X, A, identity)

"""
    adjoint!(X::AbstractSparseMatrixCSC{Tv,Ti}, A::AbstractSparseMatrixCSC{Tv,Ti}) where {Tv,Ti}

Store the adjoint of `A` in `X` and return `X`. `size(X)` must equal
`size(transpose(A))`, and `X` must not share memory with `A`. Nothing is allocated beyond
growing the row indices and values of `X` when they are too short.

See also [`ftranspose!`](@ref).
"""
adjoint!(X::AbstractSparseMatrixCSC{Tv,Ti}, A::AbstractSparseMatrixCSC{Tv,Ti}) where {Tv,Ti} = ftranspose!(X, A, conj)

# manually specifying eltype allows to avoid calling return_type of f on TvA
function ftranspose(A::AbstractSparseMatrixCSC{TvA,Ti}, f::F, eltype::Type{Tv} = TvA) where {Tv,TvA,Ti,F<:Function}
    X = SparseMatrixCSC(size(A, 2), size(A, 1),
                        ones(Ti, size(A, 1)+1),
                        Vector{Ti}(undef, 0),
                        Vector{Tv}(undef, 0))
    sizehint!(X, nnz(A))
    return halfperm!(X, A, axes(A,2), f)
end

adjoint(A::AbstractSparseMatrixCSC) = Adjoint(A)
transpose(A::AbstractSparseMatrixCSC) = Transpose(A)
_adjtrans_fun(::Adjoint) = x -> adjoint(copy(x))
_adjtrans_fun(::Transpose) = x -> transpose(copy(x))
Base.copy(A::Adjoint{<:Any,<:AbstractSparseMatrixCSC}) =
    ftranspose(parent(A), _adjtrans_fun(A), eltype(A))
Base.copy(A::Transpose{<:Any,<:AbstractSparseMatrixCSC}) =
    ftranspose(parent(A), _adjtrans_fun(A), eltype(A))
function Base.permutedims(A::AbstractSparseMatrixCSC, (a,b))
    (a, b) == (2, 1) && return ftranspose(A, identity)
    (a, b) == (1, 2) && return _writablecopy(A)
    throw(ArgumentError("no valid permutation of dimensions"))
end

"""
    unchecked_noalias_permute!(X::AbstractSparseMatrixCSC{Tv,Ti},
        A::AbstractSparseMatrixCSC{Tv,Ti}, p::AbstractVector{<:Integer},
        q::AbstractVector{<:Integer}, C::AbstractSparseMatrixCSC{Tv,Ti}) where {Tv,Ti}

See [`permute!`](@ref) for basic usage. Parent of `permute[!]`
methods operating on `SparseMatrixCSC`s that assume none of `X`, `A`, and `C` alias each
other. As this method performs no argument checking, prefer the safer child methods
(`permute[!]`) to direct use.

This method consists of two major steps: (1) Column-permute (`Q`,`I[:,q]`) and transpose `A`
to generate intermediate result `(AQ)^T` (`transpose(A[:,q])`) in `C`. (2) Column-permute
(`P^T`, I[:,p]) and transpose intermediate result `(AQ)^T` to generate result
`((AQ)^T P^T)^T = PAQ` (`A[p,q]`) in `X`.

The first step is a call to `halfperm!`, and the second is a variant on `halfperm!` that
avoids an unnecessary length-`nnz(A)` array-sweep and associated recomputation of column
pointers. See `halfperm!` for additional algorithmic
information.

See also `unchecked_aliasing_permute!`.
"""
function unchecked_noalias_permute!(X::AbstractSparseMatrixCSC{Tv,Ti},
        A::AbstractSparseMatrixCSC{Tv,Ti}, p::AbstractVector{<:Integer},
        q::AbstractVector{<:Integer}, C::AbstractSparseMatrixCSC{Tv,Ti}) where {Tv,Ti}
    halfperm!(C, A, q)
    _computecolptrs_permute!(X, A, q, getcolptr(X))
    _distributevals_halfperm!(X, C, p, identity)
    return X
end
"""
    unchecked_aliasing_permute!(A::AbstractSparseMatrixCSC{Tv,Ti},
        p::AbstractVector{<:Integer}, q::AbstractVector{<:Integer},
        C::AbstractSparseMatrixCSC{Tv,Ti}, workcolptr::Vector{Ti}) where {Tv,Ti}

See [`permute!`](@ref) for basic usage. Parent of `permute!`
methods operating on [`SparseMatrixCSC`](@ref)s where the source and destination matrices
are the same. See `unchecked_noalias_permute!`
for additional information; these methods are identical but for this method's requirement of
the additional `workcolptr`, `length(workcolptr) >= size(A, 2) + 1`, which enables efficient
handling of the source-destination aliasing.
"""
function unchecked_aliasing_permute!(A::AbstractSparseMatrixCSC{Tv,Ti},
        p::AbstractVector{<:Integer}, q::AbstractVector{<:Integer},
        C::AbstractSparseMatrixCSC{Tv,Ti}, workcolptr::Vector{Ti}) where {Tv,Ti}
    halfperm!(C, A, q)
    _computecolptrs_permute!(A, A, q, workcolptr)
    _distributevals_halfperm!(A, C, p, identity)
    return A
end
"""
Helper method for `unchecked_noalias_permute!` and `unchecked_aliasing_permute!`.
Computes `PAQ`'s column pointers, storing them shifted one position forward in `getcolptr(X)`;
`_distributevals_halfperm!` fixes this shift. Saves some work relative to
`_computecolptrs_halfperm!` as described in `uncheckednoalias_permute!`'s documentation.
"""
function _computecolptrs_permute!(X::AbstractSparseMatrixCSC{Tv,Ti},
        A::AbstractSparseMatrixCSC{Tv,Ti}, q::AbstractVector{<:Integer}, workcolptr::Vector{Ti}) where {Tv,Ti}
    # Compute `A[p,q]`'s column counts. Store shifted forward one position in workcolptr.
    @inbounds for k in axes(A,2)
        workcolptr[k+1] = getcolptr(A)[q[k] + 1] - getcolptr(A)[q[k]]
    end
    # Compute `A[p,q]`'s column pointers. Store shifted forward one position in getcolptr(X).
    getcolptr(X)[1] = 1
    countsum = 1
    @inbounds for k in 2:(size(X, 2) + 1)
        overwritten = workcolptr[k]
        getcolptr(X)[k] = countsum
        countsum += overwritten
    end
end

"""
Helper method for `permute` and `permute!` methods operating on `SparseMatrixCSC`s.
Checks compatibility of source argument `A`, row-permutation argument `p`, and
column-permutation argument `q`.
"""
function _checkargs_sourcecompatperms_permute!(A::AbstractSparseMatrixCSC,
        p::AbstractVector{<:Integer}, q::AbstractVector{<:Integer})
    require_one_based_indexing(p, q)
    if length(q) != size(A, 2)
         throw(DimensionMismatch(string("the length of column-permutation argument `q`, ",
             "`length(q) (= $(length(q)))`, must match source argument `A`'s column ",
             "count, `size(A, 2) (= $(size(A, 2)))`")))
     elseif length(p) != size(A, 1)
         throw(DimensionMismatch(string("the length of row-permutation argument `p`, ",
             "`length(p) (= $(length(p)))`, must match source argument `A`'s row count, ",
             "`size(A, 1) (= $(size(A, 1)))`")))
     end
end
"""
Helper method for `permute` and `permute!` methods operating on `SparseMatrixCSC`s.
Checks whether row- and column- permutation arguments `p` and `q` are valid permutations.
"""
function _checkargs_permutationsvalid_permute!(
        p::AbstractVector{<:Integer}, pcheckspace::Vector{Ti},
        q::AbstractVector{<:Integer}, qcheckspace::Vector{Ti}) where Ti<:Integer
    if !_ispermutationvalid_permute!(p, pcheckspace)
        throw(ArgumentError("row-permutation argument `p` must be a valid permutation"))
    elseif !_ispermutationvalid_permute!(q, qcheckspace)
        throw(ArgumentError("column-permutation argument `q` must be a valid permutation"))
    end
end
function _ispermutationvalid_permute!(perm::AbstractVector{<:Integer},
        checkspace::Vector{<:Integer})
    require_one_based_indexing(perm)
    n = length(perm)
    checkspace[1:n] .= 0
    for k in perm
        (0 < k ≤ n) && ((checkspace[k] ⊻= 1) == 1) || return false
    end
    return true
end
"""
Helper method for `permute` and `permute!` methods operating on `SparseMatrixCSC`s.
Checks compatibility of source argument `A` and destination argument `X`.
"""
function _checkargs_sourcecompatdest_permute!(A::AbstractSparseMatrixCSC{Tv,Ti},
        X::AbstractSparseMatrixCSC{Tv,Ti}) where {Tv,Ti}
    if size(X, 1) != size(A, 1)
        throw(DimensionMismatch(string("destination argument `X`'s row count, ",
            "`size(X, 1) (= $(size(X, 1)))`, must match source argument `A`'s row count, `size(A, 1) (= $(size(A, 1)))`")))
    elseif size(X, 2) != size(A, 2)
        throw(DimensionMismatch(string("destination argument `X`'s column count, ",
            "`size(X, 2) (= $(size(X, 2)))`, must match source argument `A`'s column count, `size(A, 2) (= $(size(A, 2)))`")))
    elseif length(getrowval(X)) < nnz(A)
        throw(ArgumentError(string("the length of destination argument `X`'s `rowval` ",
            "array, `length(rowvals(X)) (= $(length(getrowval(X))))`, must be greater than or ",
            "equal to source argument `A`'s allocated entry count, `nnz(A) (= $(nnz(A)))`")))
    elseif length(getnzval(X)) < nnz(A)
        throw(ArgumentError(string("the length of destination argument `X`'s `nzval` ",
            "array, `length(nonzeros(X)) (= $(length(getnzval(X))))`, must be greater than or ",
            "equal to source argument `A`'s allocated entry count, `nnz(A) (= $(nnz(A)))`")))
    end
end
"""
Helper method for `permute` and `permute!` methods operating on `SparseMatrixCSC`s.
Checks compatibility of source argument `A` and intermediate result argument `C`.
"""
function _checkargs_sourcecompatworkmat_permute!(A::AbstractSparseMatrixCSC{Tv,Ti},
        C::AbstractSparseMatrixCSC{Tv,Ti}) where {Tv,Ti}
    if size(C, 2) != size(A, 1)
        throw(DimensionMismatch(string("intermediate result argument `C`'s column count, ",
            "`size(C, 2) (= $(size(C, 2)))`, must match source argument `A`'s row count, `size(A, 1) (= $(size(A, 1)))`")))
    elseif size(C, 1) != size(A, 2)
        throw(DimensionMismatch(string("intermediate result argument `C`'s row count, ",
            "`size(C, 1) (= $(size(C, 1)))`, must match source argument `A`'s column count, `size(A, 2) (= $(size(A, 2)))`")))
    elseif length(getrowval(C)) < nnz(A)
        throw(ArgumentError(string("the length of intermediate result argument `C`'s ",
            "`rowval` array, `length(rowvals(C)) (= $(length(getrowval(C))))`, must be greater than ",
            "or equal to source argument `A`'s allocated entry count, `nnz(A) (= $(nnz(A)))`")))
    elseif length(getnzval(C)) < nnz(A)
        throw(ArgumentError(string("the length of intermediate result argument `C`'s ",
            "`rowval` array, `length(nonzeros(C)) (= $(length(getnzval(C))))`, must be greater than ",
            "or equal to source argument `A`'s allocated entry count, `nnz(A)` (= $(nnz(A)))")))
    end
end
# Helper method for `permute!` methods operating on `SparseMatrixCSC`s.
# Checks that no two of the arguments share memory: the kernels write each one while reading
# another.
function _checkargs_noalias_permute!(names::NTuple{N,Symbol}, args::Vararg{AbstractSparseMatrixCSC,N}) where {N}
    for i in 1:N, j in i+1:N
        _sharebuffers_permute!(args[i], args[j]) &&
            throw(ArgumentError(string("arguments `", names[i], "` and `", names[j], "` must not share memory")))
    end
end
# Empty buffers share one `Memory` and would report as aliased. The column pointers are
# never empty, and a `ReadOnly` reports no data ids, so compare the buffers it wraps.
function _sharebuffers_permute!(X::AbstractSparseMatrixCSC, A::AbstractSparseMatrixCSC)
    Xbuffers = map(_unwrapreadonly, _storagebuffers(X))
    return any(_storagebuffers(A)) do b
        a = _unwrapreadonly(b)
        !isempty(a) && any(x -> !isempty(x) && Base.mightalias(x, a), Xbuffers)
    end
end
# Scratch for checking `q` in the methods taking a destination `X`. `C`'s column pointers
# are free again once `p` is checked, and long enough unless `A` is wide.
_qcheckspace_permute!(A::AbstractSparseMatrixCSC{Tv,Ti}, C::AbstractSparseMatrixCSC{Tv,Ti}) where {Tv,Ti} =
    size(A, 2) <= length(getcolptr(C)) ? getcolptr(C) : Vector{Ti}(undef, size(A, 2))
"""
Helper method for `permute` and `permute!` methods operating on `SparseMatrixCSC`s.
Checks compatibility of source argument `A` and workspace argument `workcolptr`.
"""
function _checkargs_sourcecompatworkcolptr_permute!(A::AbstractSparseMatrixCSC{Tv,Ti},
        workcolptr::Vector{Ti}) where {Tv,Ti}
    if length(workcolptr) <= size(A, 2)
        throw(DimensionMismatch(string("argument `workcolptr`'s length, ",
            "`length(workcolptr) (= $(length(workcolptr)))`, must exceed source argument ",
            "`A`'s column count, `size(A, 2) (= $(size(A, 2)))`")))
    end
end
"""
    permute!(X::AbstractSparseMatrixCSC{Tv,Ti}, A::AbstractSparseMatrixCSC{Tv,Ti},
             p::AbstractVector{<:Integer}, q::AbstractVector{<:Integer},
             [C::AbstractSparseMatrixCSC{Tv,Ti}]) where {Tv,Ti}

Bilaterally permute `A`, storing result `PAQ` (`A[p,q]`) in `X`. Stores intermediate result
`(AQ)^T` (`transpose(A[:,q])`) in optional argument `C` if present. Requires that none of
`X`, `A`, and, if present, `C` alias each other; to store result `PAQ` back into `A`, use
the following method lacking `X`:

    permute!(A::AbstractSparseMatrixCSC{Tv,Ti}, p::AbstractVector{<:Integer},
             q::AbstractVector{<:Integer}[, C::AbstractSparseMatrixCSC{Tv,Ti},
             [workcolptr::Vector{Ti}]]) where {Tv,Ti}

`X`'s dimensions must match those of `A` (`size(X, 1) == size(A, 1)` and `size(X, 2) == size(A, 2)`), and `X` must
have enough storage to accommodate all allocated entries in `A` (`length(rowvals(X)) >= nnz(A)`
and `length(nonzeros(X)) >= nnz(A)`). Column-permutation `q`'s length must match `A`'s column
count (`length(q) == size(A, 2)`). Row-permutation `p`'s length must match `A`'s row count
(`length(p) == size(A, 1)`).

`C`'s dimensions must match those of `transpose(A)` (`size(C, 1) == size(A, 2)` and `size(C, 2) == size(A, 1)`), and `C`
must have enough storage to accommodate all allocated entries in `A` (`length(rowvals(C)) >= nnz(A)`
and `length(nonzeros(C)) >= nnz(A)`).

See also [`permute`](@ref).

# Examples
```jldoctest
julia> A = sparse([1, 2, 3], [1, 2, 3], [1.0, 2.0, 3.0]); X = similar(A);

julia> permute!(X, A, [3, 1, 2], [2, 3, 1])
3×3 SparseMatrixCSC{Float64, Int64} with 3 stored entries:
  ⋅   3.0   ⋅
  ⋅    ⋅   1.0
 2.0   ⋅    ⋅
```
"""
function permute!(X::AbstractSparseMatrixCSC{Tv,Ti}, A::AbstractSparseMatrixCSC{Tv,Ti},
        p::AbstractVector{<:Integer}, q::AbstractVector{<:Integer}) where {Tv,Ti}
    _checkargs_sourcecompatdest_permute!(A, X)
    _is_fixed(X) && return _copyto_fixed!(X, permute(A, p, q))
    _checkargs_sourcecompatperms_permute!(A, p, q)
    # bypass strict buffer checking
    C = spzeros(Tv, Ti, size(A,2), size(A,1))
    resize!(getrowval(C), nnz(A))
    resize!(getnzval(C), nnz(A))

    _checkargs_noalias_permute!((:X, :A), X, A)
    _checkargs_permutationsvalid_permute!(p, getcolptr(C), q, _qcheckspace_permute!(A, C))
    unchecked_noalias_permute!(X, A, p, q, C)
end
function permute!(X::AbstractSparseMatrixCSC{Tv,Ti}, A::AbstractSparseMatrixCSC{Tv,Ti},
        p::AbstractVector{<:Integer}, q::AbstractVector{<:Integer},
        C::AbstractSparseMatrixCSC{Tv,Ti}) where {Tv,Ti}
    _checkargs_sourcecompatdest_permute!(A, X)
    _is_fixed(X) && return _copyto_fixed!(X, permute(A, p, q))
    _checkargs_sourcecompatperms_permute!(A, p, q)
    _checkargs_sourcecompatworkmat_permute!(A, C)
    _checkargs_noalias_permute!((:X, :A, :C), X, A, C)
    _checkargs_permutationsvalid_permute!(p, getcolptr(C), q, _qcheckspace_permute!(A, C))
    unchecked_noalias_permute!(X, A, p, q, C)
end
function permute!(A::AbstractSparseMatrixCSC{Tv,Ti}, p::AbstractVector{<:Integer},
        q::AbstractVector{<:Integer}) where {Tv,Ti}
    _checkpatternwritable(A, :permute!)
    _checkargs_sourcecompatperms_permute!(A, p, q)
    C = spzeros(Tv, Ti, size(A,2), size(A,1))
    resize!(getrowval(C), nnz(A))
    resize!(getnzval(C), nnz(A))
    workcolptr = Vector{Ti}(undef, size(A, 2) + 1)
    _checkargs_permutationsvalid_permute!(p, getcolptr(C), q, workcolptr)
    unchecked_aliasing_permute!(A, p, q, C, workcolptr)
end
function permute!(A::AbstractSparseMatrixCSC{Tv,Ti}, p::AbstractVector{<:Integer},
        q::AbstractVector{<:Integer}, C::AbstractSparseMatrixCSC{Tv,Ti}) where {Tv,Ti}
    _checkpatternwritable(A, :permute!)
    _checkargs_sourcecompatperms_permute!(A, p, q)
    _checkargs_sourcecompatworkmat_permute!(A, C)
    _checkargs_noalias_permute!((:A, :C), A, C)
    workcolptr = Vector{Ti}(undef, size(A, 2) + 1)
    _checkargs_permutationsvalid_permute!(p, getcolptr(C), q, workcolptr)
    unchecked_aliasing_permute!(A, p, q, C, workcolptr)
end
function permute!(A::AbstractSparseMatrixCSC{Tv,Ti}, p::AbstractVector{<:Integer},
        q::AbstractVector{<:Integer}, C::AbstractSparseMatrixCSC{Tv,Ti},
        workcolptr::Vector{Ti}) where {Tv,Ti}
    _checkpatternwritable(A, :permute!)
    _checkargs_sourcecompatperms_permute!(A, p, q)
    _checkargs_sourcecompatworkmat_permute!(A, C)
    _checkargs_sourcecompatworkcolptr_permute!(A, workcolptr)
    _checkargs_noalias_permute!((:A, :C), A, C)
    (Base.mightalias(workcolptr, getcolptr(A)) || Base.mightalias(workcolptr, getcolptr(C))) &&
        throw(ArgumentError("argument `workcolptr` must not share memory with `A` or `C`"))
    _checkargs_permutationsvalid_permute!(p, getcolptr(C), q, workcolptr)
    unchecked_aliasing_permute!(A, p, q, C, workcolptr)
end
"""
    permute(A::AbstractSparseMatrixCSC{Tv,Ti}, p::AbstractVector{<:Integer},
            q::AbstractVector{<:Integer}) where {Tv,Ti}

Bilaterally permute `A`, returning `PAQ` (`A[p,q]`). Column-permutation `q`'s length must
match `A`'s column count (`length(q) == size(A, 2)`). Row-permutation `p`'s length must match `A`'s
row count (`length(p) == size(A, 1)`).

For expert drivers and additional information, see [`permute!`](@ref).

# Examples
```jldoctest
julia> A = spdiagm(0 => [1, 2, 3, 4], 1 => [5, 6, 7])
4×4 SparseMatrixCSC{Int64, Int64} with 7 stored entries:
 1  5  ⋅  ⋅
 ⋅  2  6  ⋅
 ⋅  ⋅  3  7
 ⋅  ⋅  ⋅  4

julia> permute(A, [4, 3, 2, 1], [1, 2, 3, 4])
4×4 SparseMatrixCSC{Int64, Int64} with 7 stored entries:
 ⋅  ⋅  ⋅  4
 ⋅  ⋅  3  7
 ⋅  2  6  ⋅
 1  5  ⋅  ⋅

julia> permute(A, [1, 2, 3, 4], [4, 3, 2, 1])
4×4 SparseMatrixCSC{Int64, Int64} with 7 stored entries:
 ⋅  ⋅  5  1
 ⋅  6  2  ⋅
 7  3  ⋅  ⋅
 4  ⋅  ⋅  ⋅
```
"""
function permute(A::AbstractSparseMatrixCSC{Tv,Ti}, p::AbstractVector{<:Integer},
        q::AbstractVector{<:Integer}) where {Tv,Ti}
    _checkargs_sourcecompatperms_permute!(A, p, q)
    # bypass strict buffer checking
    X = spzeros(Tv, Ti, size(A,1), size(A,2))
    resize!(getrowval(X), nnz(A))
    resize!(getnzval(X), nnz(A))
    # bypass strict buffer checking
    C = spzeros(Tv, Ti, size(A,2), size(A,1))
    resize!(getrowval(C), nnz(A))
    resize!(getnzval(C), nnz(A))
    _checkargs_permutationsvalid_permute!(p, getcolptr(C), q, getcolptr(X))
    unchecked_noalias_permute!(X, A, p, q, C)
end

## Sorting

"""
    sort!(A::AbstractSparseMatrixCSC; dims::Integer, kws...)

Sort `A` in place along dimension `dims`, moving its stored entries to their sorted
positions without adding new stored entries, so that `nnz(A)` is unchanged. The result
equals the stable dense `sort!`: within each column (or row), stored values that compare
equal to zero under the ordering keep their original order relative to the structural
zeros.

`A` may not be a `FixedSparseCSC`, since its row indices are read-only; use
[`sort`](@ref) instead.

The remaining keyword arguments are those of `sort!` for a `Vector`.
"""
function Base.sort!(A::AbstractSparseMatrixCSC; dims::Integer, kws...)
    _checkpatternwritable(A, :sort!)
    if dims == 1
        _sortcolumns!(A; kws...)
    elseif dims == 2
        # the rows of `A` are the columns of `transpose(A)`, which is cheap to form and
        # cheap to transpose back once its columns are sorted
        At = ftranspose(A, identity)
        _sortcolumns!(At; kws...)
        transpose!(A, At)
    else
        throw(ArgumentError(lazy"dimension out of range, got dims = $dims, expected 1 or 2"))
    end
    return A
end

# each column view is sorted through the kernel of the sparse vector `sort!`; one scratch
# buffer is shared between the columns so that Base does not allocate a fresh one per
# column, and so is the kernel's buffer
function _sortcolumns!(A::AbstractSparseMatrixCSC; scratch=nothing, kws...)
    require_one_based_indexing(A)
    scratch = something(scratch, Vector{eltype(A)}(undef, 0))
    zpos = Int[]
    for j in axes(A, 2)
        _sortstored!(view(A, :, j), zpos; scratch, kws...)
    end
    # with no columns there is nothing to sort, but the keywords are still validated
    size(A, 2) == 0 && sort!(view(getnzval(A), 1:0); scratch, kws...)
    return A
end

"""
    sort(A::AbstractSparseMatrixCSC; dims::Integer, kws...)

Return a sorted copy of `A` along dimension `dims` as a `SparseMatrixCSC`, keeping only the
stored entries of `A`. See [`sort!`](@ref) for the treatment of stored values that compare
equal to zero.
"""
Base.sort(A::AbstractSparseMatrixCSC; kws...) =
    # the generic `Base.sort` for matrices goes through `permutedims`/`reshape` and does
    # not return a `SparseMatrixCSC` for `dims = 1`
    sort!(_writablecopy(A); kws...)

"""
    sortslices(A::AbstractSparseMatrixCSC; dims, kws...)

Sort the slices of `A` along `dims` into the order of the dense `sortslices`, and return a
`SparseMatrixCSC` that stores the entries of `A`, each moved with its slice. The slices are
the rows for `dims = 1`, the columns for `dims = 2`, and the entries when `dims` holds both.
The keyword arguments are those of the dense `sortslices`. Under the default ordering,
forward or reversed, two slices are compared by walking their stored entries, and a
structural zero compares as the value it has in the dense matrix.
"""
function Base.sortslices(A::AbstractSparseMatrixCSC; dims::Union{Integer,Tuple{Vararg{Integer}}}, kws...)
    i1, i2 = _slicedimpositions(A, dims)
    if i1 > 0 && i2 > 0
        return _sortmatrixentries(A, i2 < i1; kws...)
    elseif i2 > 0
        return getindex_cols(A, _sortcolumnsperm(A; kws...))
    elseif i1 > 0
        # the rows of `A` are the columns of its transpose, which is cheap to form and
        # cheap to transpose back once its columns are permuted
        At = ftranspose(A, identity)
        return ftranspose(getindex_cols(At, _sortcolumnsperm(At; kws...)), identity)
    else
        return _sortwhole(A, dims; kws...)
    end
end

# The positions of the dimensions 1 and 2 in `dims`, 0 for one that `dims` lacks, once
# `eachslice` has checked `dims` for `A`. The slices that `sortslices` takes, and the order
# it places them in, depend on these alone, since the other dimensions have length 1.
function _slicedimpositions(A::AbstractArray, dims)
    eachslice(A; dims)
    t = dims isa Integer ? (dims,) : dims
    return something(findfirst(==(1), t), 0), something(findfirst(==(2), t), 0)
end

# `sortslices` with a single slice, all of `A`, which comes back unchanged. The keywords
# are checked all the same, as the dense method checks them.
function _sortwhole(A::AbstractArray, dims; kws...)
    sortperm(vec(eachslice(A; dims)); kws...)
    return _writablecopy(A)
end

# `sortslices` of `A` whose slices are its entries, in column-major order, or in row-major
# order if `rowmajor`. The entries are sorted as the vector of `A`, whose indices are `Int`s
# so that they reach `length(A)`.
function _sortmatrixentries(A::AbstractSparseMatrixCSC{Tv,Ti}, rowmajor::Bool; kws...) where {Tv,Ti}
    S = rowmajor ? ftranspose(A, identity) : A
    m, n = size(S)
    k = nnz(S)
    I = Vector{Int}(undef, k)
    sparse_compute_reshaped_colptr_and_rowval!(Vector{Int}(undef, 2), I, length(S), 1,
                                               getcolptr(S), view(getrowval(S), 1:k), m, n)
    x = _sortentries!(SparseVector(length(S), I, getnzval(S)[1:k]); kws...)
    colptr = Vector{Ti}(undef, n + 1)
    rowval = Vector{Ti}(undef, nnz(x))
    sparse_compute_reshaped_colptr_and_rowval!(colptr, rowval, m, n, [1, nnz(x) + 1],
                                               nonzeroinds(x), length(S), 1)
    B = SparseMatrixCSC(m, n, colptr, rowval, nonzeros(x))
    return rowmajor ? ftranspose(B, identity) : B
end

# the order `sortperm` gives the column views of `S` under the keywords `kws...`
function _sortcolumnsperm(S::AbstractSparseMatrixCSC; lt=isless, by=identity,
                          rev::Union{Bool,Nothing}=nothing,
                          order::Base.Order.Ordering=Forward, kws...)
    o = Base.Order.ord(lt, by, rev, order)
    # a fully stored `S` takes the generic route, so that its eltype needs no `zero`
    if _islessordering(o) && nnz(S) < length(S)
        z = _densezero(S)
        return sortperm(collect(axes(S, 2)); kws..., lt=(i, j) -> _columnisless(S, z, i, j),
                        rev=o isa Base.Order.ReverseOrdering)
    end
    return sortperm(eachslice(S; dims=2); kws..., lt, by, rev, order)
end

# `isless` of the columns `i` and `j` of `S`, which compares them lexicographically, element
# by element, walking only their stored entries. A structural zero compares as `z`.
function _columnisless(S::AbstractSparseMatrixCSC, z, i::Int, j::Int)
    colptr, rowval, nzval = getcolptr(S), getrowval(S), getnzval(S)
    p, pstop = Int(colptr[i]), Int(colptr[i+1])
    q, qstop = Int(colptr[j]), Int(colptr[j+1])
    while p < pstop || q < qstop
        if q == qstop || (p < pstop && rowval[p] < rowval[q])
            a, b = nzval[p], z
            p += 1
        elseif p == pstop || rowval[q] < rowval[p]
            a, b = z, nzval[q]
            q += 1
        else
            a, b = nzval[p], nzval[q]
            p += 1
            q += 1
        end
        isequal(a, b) || return isless(a, b)
    end
    return false
end

## fkeep! and children tril!, triu!, droptol!, dropzeros[!]

# The predicates of `tril!` and `triu!` do not throw, and call this with no `progress`. Those
# of `fkeep!`, `droptol!` and `dropzeros!` can, for some eltypes: see `_fkeep_guarded!`.
function _fkeep!(f::F, A::AbstractSparseMatrixCSC, progress::P=nothing) where {F<:Function,P}
    An = size(A, 2)
    Acolptr = getcolptr(A)
    Arowval = getrowval(A)
    Anzval = getnzval(A)

    # Sweep through columns, rewriting kept elements in their new positions
    # and updating the column pointers accordingly as we go.
    Awritepos = 1
    oldAcolptrAj = 1
    @inbounds for Aj in 1:An
        for Ak in oldAcolptrAj:(Acolptr[Aj+1]-1)
            Ai = Arowval[Ak]
            Ax = Anzval[Ak]
            progress === nothing || (progress[] = (Aj, Int(Ak), Awritepos))
            # If this element should be kept, rewrite in new position
            if f(Ai, Aj, Ax)
                if Awritepos != Ak
                    Arowval[Awritepos] = Ai
                    Anzval[Awritepos] = Ax
                end
                Awritepos += 1
            end
        end
        oldAcolptrAj = Acolptr[Aj+1]
        Acolptr[Aj+1] = Awritepos
    end

    # Trim A's storage if necessary
    Annz = Acolptr[end] - 1
    resize!(Arowval, Annz)
    resize!(Anzval, Annz)

    return A
end

# When `f` throws at entry `Ak` of column `Aj`, the entries kept so far are packed up to
# `Awritepos` and the column pointers after `Aj` are stale. Keep that entry and every later
# one, which leaves `A` valid, and rethrow. Tracking the position costs a store per entry.
function _fkeep_guarded!(f::F, A::AbstractSparseMatrixCSC) where F<:Function
    progress = Ref((1, 1, 1))
    try
        _fkeep!(f, A, progress)
    catch
        Aj, Ak, Awritepos = progress[]
        Acolptr, Arowval, Anzval = getcolptr(A), getrowval(A), getnzval(A)
        shift = Ak - Awritepos
        if shift != 0
            Annz = Int(Acolptr[end]) - 1
            copyto!(Arowval, Awritepos, Arowval, Ak, Annz - Ak + 1)
            copyto!(Anzval, Awritepos, Anzval, Ak, Annz - Ak + 1)
            for j in Aj+1:size(A, 2)+1
                Acolptr[j] -= shift
            end
            resize!(Arowval, Annz - shift)
            resize!(Anzval, Annz - shift)
        end
        rethrow()
    end
    return A
end

"""
    fkeep!(f, A::AbstractSparseArray)

Keep elements of `A` for which test `f` returns `true`. `f`'s signature should be

    f(i::Integer, [j::Integer,] x) -> Bool

where `i` and `j` are an element's row and column indices and `x` is the element's
value. This method makes a single sweep
through `A`, requiring `O(size(A, 2), nnz(A))`-time for matrices and `O(nnz(A))`-time for vectors
and no space beyond that passed in.

# Examples
```jldoctest
julia> A = sparse(Diagonal([1, 2, 3, 4]))
4×4 SparseMatrixCSC{Int64, Int64} with 4 stored entries:
 1  ⋅  ⋅  ⋅
 ⋅  2  ⋅  ⋅
 ⋅  ⋅  3  ⋅
 ⋅  ⋅  ⋅  4

julia> SparseArrays.fkeep!((i, j, v) -> isodd(v), A)
4×4 SparseMatrixCSC{Int64, Int64} with 2 stored entries:
 1  ⋅  ⋅  ⋅
 ⋅  ⋅  ⋅  ⋅
 ⋅  ⋅  3  ⋅
 ⋅  ⋅  ⋅  ⋅
```
"""
fkeep!(f::F, A::AbstractSparseMatrixCSC) where F<:Function = (_checkpatternwritable(A, :fkeep!); _fkeep_guarded!(f, A))

# deprecated syntax
function fkeep!(x::SparseVecOrMat, f::F) where F<:Function
    Base.depwarn("`fkeep!(x, f::Function)` is deprecated, use `fkeep!(f::Function, x)` instead.", :fkeep!)
    return fkeep!(f, x)
end


"""
    tril!(A::AbstractSparseMatrixCSC, k::Integer=0)

Remove from `A`, in place, the stored entries above its `k`th diagonal, and return `A`.
Stored zeros on and below that diagonal are kept.

A dense matrix has those entries set to zero; a sparse one drops them, which changes its
sparsity pattern, so a fixed-pattern matrix throws an `ArgumentError`. `tril(A, k)` returns a
new `SparseMatrixCSC` instead.
"""
tril!(A::AbstractSparseMatrixCSC, k::Integer = 0) =
    (_checkpatternwritable(A, :tril!); _fkeep!((i, j, x) -> j - i <= k, A))
"""
    triu!(A::AbstractSparseMatrixCSC, k::Integer=0)

Remove from `A`, in place, the stored entries below its `k`th diagonal, and return `A`.
Stored zeros on and above that diagonal are kept.

A dense matrix has those entries set to zero; a sparse one drops them, which changes its
sparsity pattern, so a fixed-pattern matrix throws an `ArgumentError`. `triu(A, k)` returns a
new `SparseMatrixCSC` instead.
"""
triu!(A::AbstractSparseMatrixCSC, k::Integer = 0) =
    (_checkpatternwritable(A, :triu!); _fkeep!((i, j, x) -> j - i >= k, A))

"""
    droptol!(A::AbstractSparseMatrixCSC, tol)

Remove from `A`, in place, the stored values whose absolute value is less than or equal
to `tol`, and return `A`.

# Examples
```jldoctest
julia> A = sparse([1, 2, 3], [1, 2, 3], [1.0, 1e-9, -2.0]);

julia> droptol!(A, 1e-6)
3×3 SparseMatrixCSC{Float64, Int64} with 2 stored entries:
 1.0  ⋅    ⋅
  ⋅   ⋅    ⋅
  ⋅   ⋅  -2.0
```
"""
droptol!(A::AbstractSparseMatrixCSC, tol) =
    (_checkpatternwritable(A, :droptol!); _fkeep_guarded!((i, j, x) -> abs(x) > tol, A))

"""
    dropzeros!(A::AbstractSparseMatrixCSC)

Remove the stored zeros from `A`, in place, and return `A`.

See also [`dropzeros`](@ref), which returns a copy, and [`droptol!`](@ref).
"""
dropzeros!(A::AbstractSparseMatrixCSC) = (_checkpatternwritable(A, :dropzeros!); _fkeep_guarded!((i, j, x) -> _isnotzero(x), A))

"""
    dropzeros(A::AbstractSparseMatrixCSC;)

Generates a copy of `A` and removes stored numerical zeros from that copy.

For an in-place version and algorithmic information, see [`dropzeros!`](@ref).

# Examples
```jldoctest
julia> A = sparse([1, 2, 3], [1, 2, 3], [1.0, 0.0, 1.0])
3×3 SparseMatrixCSC{Float64, Int64} with 3 stored entries:
 1.0   ⋅    ⋅
  ⋅   0.0   ⋅
  ⋅    ⋅   1.0

julia> dropzeros(A)
3×3 SparseMatrixCSC{Float64, Int64} with 2 stored entries:
 1.0  ⋅   ⋅
  ⋅   ⋅   ⋅
  ⋅   ⋅  1.0
```
"""
dropzeros(A::AbstractSparseMatrixCSC) = dropzeros!(_writablecopy(A))

## Find methods

function findall(S::AbstractSparseMatrixCSC)
    return findall(identity, S)
end

function findall(p::Function, S::AbstractSparseMatrixCSC)
    if p(zero(eltype(S)))
        return invoke(findall, Tuple{Function, Any}, p, S)
    end

    numnz = nnz(S)
    inds = Vector{CartesianIndex{2}}(undef, numnz)

    # Store every index and advance only past a match: a branch on `p` is mispredicted
    # whenever the matches are irregular. `inds` holds `numnz` entries, so the store is
    # in bounds.
    count = 1
    @inbounds for col = 1 : size(S, 2), k = nzrange(S, col)
        inds[count] = CartesianIndex(getrowval(S)[k], col)
        count += p(getnzval(S)[k])::Bool
    end

    resize!(inds, count - 1)

    return inds
end
findall(p::Base.Fix2{typeof(in)}, x::AbstractSparseMatrixCSC) =
    invoke(findall, Tuple{Base.Fix2{typeof(in)}, AbstractArray}, p, x)

function findnz(S::AbstractSparseMatrixCSC{Tv,Ti}) where {Tv,Ti}
    numnz = nnz(S)
    I = Vector{Ti}(undef, numnz)
    J = Vector{Ti}(undef, numnz)
    V = Vector{Tv}(undef, numnz)

    count = 1
    @inbounds for col = 1 : size(S, 2), k = nzrange(S, col)
        I[count] = getrowval(S)[k]
        J[count] = col
        V[count] = getnzval(S)[k]
        count += 1
    end

    return (I, J, V)
end

# Materializing the (conjugate) transpose is linear in `nnz` and yields the
# indices in column-major order of the wrapped matrix, consistent with the
# `AbstractSparseMatrixCSC` method above.
findnz(S::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}) = findnz(copy(S))

function _sparse_findnextnz(m::SparseMatrixCSCOrView, ij::CartesianIndex{2})
    row, col = Tuple(ij)
    col > size(m, 2) && return nothing

    lo, hi = getcolptr(m)[col], getcolptr(m)[col+1]
    n = searchsortedfirst(view(getrowval(m), lo:hi-1), row) + lo - 1
    if lo <= n <= hi-1
        return CartesianIndex(getrowval(m)[n], col)
    end
    nextcol = searchsortedfirst(view(getcolptr(m), col+1:length(getcolptr(m))), hi + 1) + col
    nextcol > length(getcolptr(m)) && return nothing
    nextlo = getcolptr(m)[nextcol-1]
    return CartesianIndex(getrowval(m)[nextlo], nextcol - 1)
end

function _sparse_findprevnz(m::SparseMatrixCSCOrView, ij::CartesianIndex{2})
    row, col = Tuple(ij)
    iszero(col) && return nothing

    lo, hi = getcolptr(m)[col], getcolptr(m)[col+1]
    n = searchsortedlast(view(getrowval(m), lo:hi-1), row) + lo - 1
    if lo <= n <= hi-1
        return CartesianIndex(getrowval(m)[n], col)
    end
    prevcol = searchsortedlast(view(getcolptr(m), 1:col-1), lo - 1)
    prevcol < 1 && return nothing
    prevhi = getcolptr(m)[prevcol+1]
    return CartesianIndex(getrowval(m)[prevhi-1], prevcol)
end


abstract type SparseIndexIterate end

struct IterateNZCSC{T<:SparseMatrixCSCOrColumnSubset} <: SparseIndexIterate
    m::T
end

Base.length(x::IterateNZCSC) = nnz(x.m)
Base.eltype(::Type{<:IterateNZCSC{<:SparseMatrixCSCOrColumnSubset{Tv,Ti}}}) where {Tv,Ti} = Tuple{Ti,Ti,Tv}

# The state is the column, the last index returned and the index that ends the column,
# so the column pointers are read only when a column is exhausted.
@inline function Base.iterate(x::IterateNZCSC{<:AbstractSparseMatrixCSC{Tv,Ti}}, (j, k, stop)=(0, 0, 1)) where {Tv,Ti}
    A = x.m
    k += 1
    @inbounds begin
        if k >= stop
            colptr = getcolptr(A)
            k >= colptr[size(A, 2) + 1] && return nothing
            while true
                j += 1
                stop = Int(colptr[j + 1])
                k < stop && break
            end
        end
        return (getrowval(A)[k], convert(Ti, j), getnzval(A)[k]), (j, k, stop)
    end
end
# The columns of a view need not be adjacent in the parent's storage, so each one is
# looked up with `getnzrange`.
@inline function Base.iterate(x::IterateNZCSC{<:SparseMatrixCSCColumnSubset{Tv,Ti}}, (j, k, stop)=(0, 0, 1)) where {Tv,Ti}
    A = x.m
    k += 1
    @inbounds begin
        if k >= stop
            n = size(A, 2)
            while true
                j += 1
                j > n && return nothing
                r = getnzrange(A, j)
                k, stop = Int(first(r)), Int(last(r)) + 1
                k < stop && break
            end
        end
        return (getrowval(A)[k], convert(Ti, j), getnzval(A)[k]), (j, k, stop)
    end
end

iternz(S::SparseMatrixCSCOrColumnSubset) = IterateNZCSC(S)

Base.iszero(A::AbstractSparseMatrixCSC) = iszero(nzvalview(A))

function Base.isone(A::AbstractSparseMatrixCSC)
    m, n = size(A)
    m == n && getcolptr(A)[n+1] >= n+1 || return false
    for j in axes(A,2)
        founddiag = false
        for k in nzrange(A, j)
            i, x = getrowval(A)[k], getnzval(A)[k]
            if i == j
                isone(x) || return false
                founddiag = true
            else
                iszero(x) || return false
            end
        end
        # every column must have a stored diagonal entry equal to one
        founddiag || return false
    end
    return true
end

# TODO: More appropriate location?
function conj!(A::AbstractSparseMatrixCSC)
    map!(conj, nzvalview(A), nzvalview(A))
    return A
end
function (-)(A::AbstractSparseMatrixCSC)
    nzval = similar(getnzval(A), typeof(-zero(eltype(A))))
    map!(-, view(nzval, 1:nnz(A)), nzvalview(A))
    return SparseMatrixCSC(size(A, 1), size(A, 2), Vector(getcolptr(A)), Vector(getrowval(A)), nzval)
end

# the rest of real, conj, imag are handled correctly via AbstractArray methods
function conj(A::AbstractSparseMatrixCSC{<:Complex})
    nzval = similar(getnzval(A))
    map!(conj, view(nzval, 1:nnz(A)), nzvalview(A))
    return SparseMatrixCSC(size(A, 1), size(A, 2), copy(getcolptr(A)), copy(getrowval(A)), nzval)
end
imag(A::SparseMatrixCSCOrView{Tv,Ti}) where {Tv<:Real,Ti} = spzeros(Tv, Ti, size(A, 1), size(A, 2))

## Binary arithmetic and boolean operators
(+)(A::SparseMatrixCSCOrView, B::SparseMatrixCSCOrView) = map(+, A, B)
(-)(A::SparseMatrixCSCOrView, B::SparseMatrixCSCOrView) = map(-, A, B)

# A sum with a strided dense matrix, or an adjoint or transpose of one, is dense, as for a
# sparse and a dense vector. Symmetric, triangular and banded wrappers of a dense matrix keep
# their own methods.
for op in (:+, :-)
    @eval $(op)(A::SparseMatrixCSCOrView, B::StridedMaybeAdjOrTransMat) = _sparsedensesum($(op), A, B)
    @eval $(op)(A::StridedMaybeAdjOrTransMat, B::SparseMatrixCSCOrView) = _sparsedensesum((b, a) -> $(op)(a, b), B, A)
end

# `f(a, b)` for the entries `a` of the sparse `A` and `b` of the dense `B`, in one pass over `B`
# and one over the stored entries of `A`. The result starts from `f` of a zero and `B`, whose
# element type may not hold `f` of a stored entry (an abstract eltype, or a zero of another
# type than the eltype), so it widens as broadcast does.
function _sparsedensesum(f::F, A::SparseMatrixCSCOrView, B::AbstractMatrix) where {F}
    Base.promote_shape(axes(A), axes(B))
    # a structurally dense matrix needs no zero, so its eltype need not have one
    length(A) > nnz(A) || return f.(Array(A), B)
    C = f.(Ref(zero(eltype(A))), B)
    rowinds, nzvals = getrowval(A), getnzval(A)
    for j in axes(A, 2)
        @inbounds for k in getnzrange(A, j)
            i = rowinds[k]
            C = _setindexwiden!(C, f(nzvals[k], B[i, j]), i, j)
        end
    end
    return C
end
@inline function _setindexwiden!(C, v, I...)
    if !(v isa eltype(C))
        C = copyto!(similar(C, Base.promote_typejoin(eltype(C), typeof(v))), C)
    end
    @inbounds C[I...] = v
    return C
end

## full equality
# Compare two CSC matrices, or column-subset views of them, by walking their stored
# entries only, one column at a time through the merge shared with sparse vectors.
function _iseq(eq::F, A::SparseMatrixCSCOrColumnSubset, B::SparseMatrixCSCOrColumnSubset) where {F}
    size(A) == size(B) || return false
    return _iseq(eq, A, B, _implicit_zeros(eq, A, B)...)
end
function _iseq(eq::F, A::SparseMatrixCSCOrColumnSubset, B::SparseMatrixCSCOrColumnSubset,
               za, zb, zeq) where {F}
    ia, va, ib, vb = getrowval(A), getnzval(A), getrowval(B), getnzval(B)
    m = size(A, 1)
    anymissing = false
    @inbounds for j in axes(A, 2)
        nstored, colmissing = _merge_eq(eq, ia, va, ib, vb, getnzrange(A, j), getnzrange(B, j), za, zb)
        nstored < 0 && return false
        anymissing |= colmissing
        if nstored < m
            zeq === false && return false
            anymissing |= ismissing(zeq)
        end
    end
    return anymissing ? missing : true
end

==(A::SparseMatrixCSCOrColumnSubset, B::SparseMatrixCSCOrColumnSubset) = _iseq(==, A, B)
Base.isequal(A::SparseMatrixCSCOrColumnSubset, B::SparseMatrixCSCOrColumnSubset) = _iseq(isequal, A, B)

## Explicit efficient comparisons with transposed arrays

# Check whether all nonzero elements of A are equal to the respective elements in B
# under the elementwise predicate `eq` (`==` or `isequal`); `missing` if a comparison is
# and none is `false`
function nzeq(eq::F, A::AbstractSparseMatrixCSC, B::AbstractMatrix) where {F}
    anymissing = false
    @inbounds for j in axes(A,2)
        for k in nzrange(A, j)
            i = getrowval(A)[k]
            val = getnzval(A)[k]
            c = eq(val, B[i,j])
            c === false && return false
            anymissing |= ismissing(c)
        end
    end
    return anymissing ? missing : true
end
# Peel off `Adjoint` and `Transpose` from first argument: the wrapper applies to the entries
# of `A`, and `B` is indexed with its indices swapped. Taking the adjoint of `B` instead
# would conjugate both sides, which changes `isequal` of a real and a complex number.
# `B` may be a nested wrapper such as `Adjoint{<:Any,<:Transpose}`, hence the loose
# `AbstractMatrix` bound: `B` is only ever indexed
nzeq(eq::F, A::AdjOrTrans{<:Any,<:SparseMatrixCSCMaybeAdjOrTrans}, B::AbstractMatrix) where {F} =
    nzeq(_opeq(eq, wrapperop(A)), parent(A), PermutedDimsArray(B, (2, 1)))
_opeq(eq::F, op::O) where {F,O} = (a, b) -> eq(op(a), b)

# The sparse matrix that `A` wraps in `Adjoint`s and `Transpose`s, one sparse
# transposition per wrapper. Its entries are only read, so they are not copied.
_unwrap_adjtrans(A::AbstractSparseMatrixCSC) = A
_unwrap_adjtrans(A::AdjOrTrans) = ftranspose(_unwrap_adjtrans(parent(A)), wrapperop(A), eltype(A))

# The implicit zeros of `A` and `B`, either of which may be a lazy adjoint or transpose,
# and `eq` of them. A wrapper applies to the zero of its root as to the stored entries:
# the adjoint of a complex zero is `0.0 - 0.0im`, which `isequal` tells from `0.0 + 0.0im`.
function _implicit_zeros_wrapped(eq::F, A, B) where {F}
    PA, opa, _ = _peel(A)
    PB, opb, _ = _peel(B)
    za, zb, zeq = _implicit_zeros(eq, PA, PB)
    (za isa Union{UnknownZero,UnequalZero} || zb isa Union{UnknownZero,UnequalZero}) &&
        return za, zb, zeq
    wa, wb = opa(za), opb(zb)
    # zeros that no wrapper changes compare as `_implicit_zeros` found
    wa === za && wb === zb && return za, zb, zeq
    c = eq(wa, wb)
    return wa, wb, (c === false ? false : ismissing(c) ? missing : true)
end

# Compare by walking both matrices
# (We could further optimize the case `AbstractSparseMatrixCSC ==
# Adjoint(Transpose(AbstractSparseMatrixCSC))` more efficiently, i.e.
# the case where the RHS is both adjoint and transposed, i.e. where it
# is in CSC format again.)
function _iseq(eq::F, A::Union{AbstractSparseMatrixCSC,AdjOrTrans{<:Any,<:SparseMatrixCSCMaybeAdjOrTrans}},
               B::AdjOrTrans{<:Any,<:SparseMatrixCSCMaybeAdjOrTrans}) where {F}
    # Different sizes are always different
    size(A) ≠ size(B) && return false
    za, zb, zeq = _implicit_zeros_wrapped(eq, A, B)
    # `nzeq` skips the positions stored in neither matrix, which decide unless the zeros are equal
    zeq === true || return _iseq(eq, _unwrap_adjtrans(A), _unwrap_adjtrans(B), za, zb, zeq)
    # Compare nonzero elements
    c = nzeq(eq, A, B)
    c === false && return false
    d = nzeq(_swapargs(eq), B, A)
    d === false && return false
    return ismissing(c) || ismissing(d) ? missing : true
end
_iseq(eq::F, A::AdjOrTrans{<:Any,<:SparseMatrixCSCMaybeAdjOrTrans}, B::AbstractSparseMatrixCSC) where {F} =
    _iseq(_swapargs(eq), B, A)
==(A::AbstractSparseMatrixCSC, B::AdjOrTrans{<:Any,<:SparseMatrixCSCMaybeAdjOrTrans}) =
    _iseq(==, A, B)
Base.isequal(A::AbstractSparseMatrixCSC, B::AdjOrTrans{<:Any,<:SparseMatrixCSCMaybeAdjOrTrans}) =
    _iseq(isequal, A, B)
# A view against a lazy adjoint or transpose, or an adjoint or transpose of a view against
# a matrix, would be compared entry by entry: compare the sparse copies of the views.
for eq in (:(==), :(Base.isequal))
    @eval begin
        $eq(A::SparseMatrixCSCSubArray, B::AdjOrTrans{<:Any,<:SparseMatrixCSCOrSubArray}) = $eq(_unview(A), _unview(B))
        $eq(A::AdjOrTrans{<:Any,<:SparseMatrixCSCOrSubArray}, B::SparseMatrixCSCSubArray) = $eq(_unview(A), _unview(B))
        $eq(A::AbstractSparseMatrixCSC, B::AdjOrTrans{<:Any,<:SparseMatrixCSCSubArray}) = $eq(A, _unview(B))
        $eq(A::AdjOrTrans{<:Any,<:SparseMatrixCSCSubArray}, B::AbstractSparseMatrixCSC) = $eq(_unview(A), B)
    end
end
_unview(A::SparseMatrixCSCSubArray) = copy(A)
_unview(A::AdjOrTrans{<:Any,<:SparseMatrixCSCSubArray}) = wrapperop(A)(copy(parent(A)))
_unview(A::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}) = A
# Peel off `Adjoint` and `Transpose` from first argument
==(A::Adjoint{<:Any,<:SparseMatrixCSCMaybeAdjOrTrans}, B::SparseMatrixCSCMaybeAdjOrTrans) =
    A' == B'
==(A::Transpose{<:Any,<:SparseMatrixCSCMaybeAdjOrTrans}, B::SparseMatrixCSCMaybeAdjOrTrans) =
    transpose(A) == transpose(B)
Base.isequal(A::Adjoint{<:Any,<:SparseMatrixCSCMaybeAdjOrTrans}, B::SparseMatrixCSCMaybeAdjOrTrans) =
    _iseq(_adjointeq(isequal), A', B')
Base.isequal(A::Transpose{<:Any,<:SparseMatrixCSCMaybeAdjOrTrans}, B::SparseMatrixCSCMaybeAdjOrTrans) =
    isequal(transpose(A), transpose(B))

## Structure query functions
issymmetric(A::AbstractSparseMatrixCSC) = is_hermsym(A, transpose)
issymmetric(A::SparseMatrixCSCSubArray) = is_hermsym(_colptrstorage(A), transpose)

ishermitian(A::AbstractSparseMatrixCSC) = is_hermsym(A, adjoint)
ishermitian(A::SparseMatrixCSCSubArray) = is_hermsym(_colptrstorage(A), adjoint)

# a lazy adjoint or transpose is symmetric, or Hermitian, exactly when its parent is
issymmetric(A::AdjOrTrans{<:Any,<:SparseMatrixCSCOrSubArray}) = issymmetric(parent(A))
ishermitian(A::AdjOrTrans{<:Any,<:SparseMatrixCSCOrSubArray}) = ishermitian(parent(A))

# `A` itself where `getcolptr` works on it, otherwise its sparse copy
_colptrstorage(A::SparseMatrixCSCSubArray) = A isa SparseMatrixCSCView ? A : copy(A)

function is_hermsym(A::SparseMatrixCSCOrView, check::Function)
    m, n = size(A)
    if m != n; return false; end
    # an empty view may name columns outside the parent, so has no column pointers to read
    n == 0 && return true

    # getcolptr holds positions in the parent storage, which getrowval and getnzval index
    colptr = getcolptr(A)
    rowval = getrowval(A)
    nzval = getnzval(A)
    # `Vector`, not `copy`: a fixed matrix's column pointers are `ReadOnly` and `copy`
    # keeps that wrapper, but the tracker is advanced below
    tracker = Vector(getcolptr(A))
    @inbounds for col in axes(A,2)
        # `tracker` is updated such that, for symmetric matrices,
        # the loop below starts from an element at or below the
        # diagonal element of column `col`"
        for p = tracker[col]:colptr[col+1]-1
            val = nzval[p]
            row = rowval[p]

            # Ignore stored zeros
            if iszero(val)
                continue
            end

            # If the matrix was symmetric we should have updated
            # the tracker to start at the diagonal or below. Here
            # we are above the diagonal so the matrix can't be symmetric.
            if row < col
                return false
            end

            # Diagonal element
            if row == col
                if val != check(val)
                    return false
                end
            else
                # if nzrange(A, row) is empty, then A[:, row] is all zeros.
                # Specifically, A[col, row] is zero.
                # However, we know at this point that A[row, col] is not zero
                # This means that the matrix is not symmetric
                isempty(nzrange(A, row)) && return false

                offset = Int(tracker[row])

                # If the matrix is unsymmetric, there might not exist
                # a rowval[offset]
                if offset > colptr[row+1] - 1
                    return false
                end

                row2 = rowval[offset]

                # row2 can be less than col if the tracker didn't
                # get updated due to stored zeros in previous elements.
                # We therefore "catch up" here while making sure that
                # the elements are actually zero.
                while row2 < col
                    if _isnotzero(nzval[offset])
                        return false
                    end
                    offset += 1
                    tracker[row] += 1
                    # Column `row` ran out of stored entries before
                    # reaching row `col`, so A[col, row] does not exist
                    if offset > colptr[row+1] - 1
                        return false
                    end
                    row2 = rowval[offset]
                end

                # Non zero A[i,j] exists but A[j,i] does not exist
                if row2 > col
                    return false
                end

                # A[i,j] and A[j,i] exists
                if row2 == col
                    if val != check(nzval[offset])
                        return false
                    end
                    tracker[row] += 1
                end
            end
        end
    end
    return true
end

function istriu(A::SparseMatrixCSCOrView, k::Integer=0)
    m, n = size(A)
    k <= 1-m && return true
    k >= n && return iszero(A)
    rowval = getrowval(A)
    nzval  = getnzval(A)

    # Compare before adding k to avoid overflowing the last column of the band.
    lastcol = k >= n-m+1 ? n : m-1+k
    for col = 1:lastcol
        for i in reverse(getnzrange(A, col))
            if rowval[i] <= col - k
                # rows preceeding the index would also lie above the band
                break
            end
            if _isnotzero(nzval[i])
                return false
            end
        end
    end
    return true
end

function istril(A::SparseMatrixCSCOrView, k::Integer=0)
    m, n = size(A)
    k >= n-1 && return true
    k <= -m && return iszero(A)
    rowval = getrowval(A)
    nzval  = getnzval(A)

    # column j has entries above the band only when j - k > 1
    for col = max(1, k+2):n
        for i = getnzrange(A, col)
            if rowval[i] >= col - k
                # subsequent rows would also lie below the band
                break
            end
            if _isnotzero(nzval[i])
                return false
            end
        end
    end
    return true
end

function isdiag(A::SparseMatrixCSCOrView)
    m, n = size(A)
    rowval = getrowval(A)
    nzval = getnzval(A)
    @inbounds for col in 1:n
        for k in getnzrange(A, col)
            if rowval[k] != col && _isnotzero(nzval[k])
                return false
            end
        end
    end
    return true
end

"""
    diag(A::AbstractSparseMatrixCSC, k::Integer=0)

The `k`th diagonal of the sparse matrix `A`, as a `SparseVector` with the index type of
`A` that holds the entries stored on that diagonal, stored zeros included. A dense matrix
gives a `Vector` instead.

# Examples
```jldoctest
julia> diag(sparse([1, 3], [1, 3], [5.0, 0.0]))
3-element SparseVector{Float64, Int64} with 2 stored entries:
  [1]  =  5.0
  [3]  =  0.0
```
"""
function diag(A::SparseMatrixCSCOrView{Tv,Ti}, d::Integer=0) where {Tv,Ti}
    m, n = size(A)
    k = Int(d)
    l = max(0, k < 0 ? min(m+k,n) : min(n-k,m))
    r, c = k <= 0 ? (-k, 0) : (0, k) # start row/col -1
    ind = Vector{Ti}()
    val = Vector{Tv}()
    for i in 1:l
        r += 1; c += 1
        r1 = Int(first(getnzrange(A, c)))
        r2 = Int(last(getnzrange(A, c)))
        r1 > r2 && continue
        r1 += searchsortedfirst(view(getrowval(A), r1:r2), r) - 1
        ((r1 > r2) || (getrowval(A)[r1] != r)) && continue
        push!(ind, i)
        push!(val, getnzval(A)[r1])
    end
    return SparseVector{Tv,Ti}(l, ind, val)
end

function tr(A::AbstractSparseMatrixCSC{Tv}) where Tv
    n = checksquare(A)
    s = zero(Tv)
    for i in 1:n
        s += A[i,i]
    end
    return s
end

## rotations

# each rotation is a reversal of a fresh copy or transpose, so the index type and stored
# zeros are kept. rot180 copies the buffers itself, since `copy` of a fixed input shares
# the pattern and the buffers may hold unused capacity beyond nnz
rot180(A::AbstractSparseMatrixCSC) = _reverse!(SparseMatrixCSC(size(A)..., Vector(getcolptr(A)),
    Vector(view(getrowval(A), 1:nnz(A))), Vector(view(getnzval(A), 1:nnz(A)))), Colon())
rotr90(A::AbstractSparseMatrixCSC) = _reverse!(ftranspose(A, identity), 2)
rotl90(A::AbstractSparseMatrixCSC) = _reverse!(ftranspose(A, identity), 1)
# Base returns `copy(A)` for a whole number of turns, which is fixed for a fixed `A`
rot180(A::FixedSparseCSC, k::Integer) = isodd(k) ? rot180(A) : SparseMatrixCSC(A)
function rotl90(A::FixedSparseCSC, k::Integer)
    k = mod(k, 4)
    return k == 1 ? rotl90(A) : k == 2 ? rot180(A) : k == 3 ? rotr90(A) : SparseMatrixCSC(A)
end
rotr90(A::FixedSparseCSC, k::Integer) = rotl90(A, -k)

## Uniform matrix arithmetic

_uniformscaling(A::AbstractSparseMatrixCSC{Tv,Ti}, J::UniformScaling{T}) where {T,Tv,Ti} =
    sparse(T, Ti, J, checksquare(A), size(A, 2))

(+)(A::AbstractSparseMatrixCSC, J::UniformScaling{<:Number}) = A + _uniformscaling(A, J)
(+)(J::UniformScaling{<:Number}, A::AbstractSparseMatrixCSC) = _uniformscaling(A, J) + A
(-)(A::AbstractSparseMatrixCSC, J::UniformScaling{<:Number}) = A - _uniformscaling(A, J)
(-)(J::UniformScaling{<:Number}, A::AbstractSparseMatrixCSC) = _uniformscaling(A, J) - A



## circular shift

function circshift!(O::AbstractSparseMatrixCSC, X::AbstractSparseMatrixCSC, (r,c)::Base.DimsInteger{2})
    size(O) == size(X) || throw(DimensionMismatch(LazyString("cannot shift a matrix of size ",
        size(X), " into a ", nameof(typeof(O)), " of size ", size(O))))
    _is_fixed(O) && return _copyto_fixed!(O, circshift(X, (r, c)))
    nz = nnz(X)

    iszero(nz) && return copy!(O, X)

    ##### column shift
    c = mod(c, size(X, 2))
    if iszero(c)
        copy!(O, X)
    else
        # The columns are moved by reading X while writing O. The views of X's buffers below
        # would hide a shared buffer from the check that `circshift!` of a vector makes.
        (Base.mightalias(getcolptr(O), getcolptr(X)) || Base.mightalias(getrowval(O), getrowval(X)) ||
            Base.mightalias(getnzval(O), getnzval(X))) &&
            throw(ArgumentError(LazyString("cannot shift the columns of a ", nameof(typeof(X)),
                " into a destination that shares its buffers; use `circshift` or a separate destination")))
        _checkconvertible(eltype(O), view(getnzval(X), 1:nz))
        _checknnzfits(indtype(O), nz)
        ##### readjust output
        resize!(getcolptr(O), size(X, 2) + 1)
        resize!(getrowval(O), nz)
        resize!(getnzval(O), nz)
        getcolptr(O)[size(X, 2) + 1] = nz + 1

        # exchange left and right blocks
        nleft = getcolptr(X)[size(X, 2) - c + 1] - 1
        nright = nz - nleft
        @inbounds for i=c+1:size(X, 2)
            getcolptr(O)[i] = getcolptr(X)[i-c] + nright
        end
        @inbounds for i=1:c
            getcolptr(O)[i] = getcolptr(X)[size(X, 2) - c + i] - nleft
        end
        # rotate rowval and nzval by the right number of elements; only the stored
        # entries, as the buffers of X may be longer
        circshift!(getrowval(O), view(getrowval(X), 1:nz), (nright,))
        circshift!(getnzval(O), view(getnzval(X), 1:nz), (nright,))
    end
    ##### row shift
    r = mod(r, size(X, 1))
    iszero(r) && return O
    @inbounds for i in axes(O, 2)
        subvector_shifter!(getrowval(O), getnzval(O), first(nzrange(O, i)), last(nzrange(O, i)), size(O, 1), r)
    end
    return _checkbuffers(O)
end

circshift!(O::AbstractSparseMatrixCSC, X::AbstractSparseMatrixCSC, (r,)::Base.DimsInteger{1}) = circshift!(O, X, (r,0))
circshift!(O::AbstractSparseMatrixCSC, X::AbstractSparseMatrixCSC, r::Real) = circshift!(O, X, (Integer(r),0))
circshift(X::AbstractSparseMatrixCSC, s::Base.DimsInteger) = circshift!(similar(X), X, s)
circshift(X::AbstractSparseMatrixCSC, s::Real) = circshift!(similar(X), X, (Integer(s),))

## swaprows! / swapcols!
macro swap(a, b)
    esc(:(($a, $b) = ($b, $a)))
end

function Base.swapcols!(A::AbstractSparseMatrixCSC, i, j)
    _checkpatternwritable(A, :swapcols!)
    i == j && return

    # For simplicity, let i denote the smaller of the two columns
    j < i && @swap(i, j)

    colptr = getcolptr(A)
    irow = nzrange(A, i)
    jrow = nzrange(A, j)

    function rangeexchange!(arr, irow, jrow)
        if length(irow) == length(jrow)
            for (a, b) in zip(irow, jrow)
                @inbounds @swap(arr[a], arr[b])
            end
            return
        end
        # This is similar to the triple-reverse tricks for
        # circshift!, except that we have three ranges here,
        # so it ends up being 4 reverse calls (but still
        # 2 overall reversals for the memory range). Like
        # circshift!, there's also a cycle chasing algorithm
        # with optimal memory complexity, but the performance
        # tradeoffs against this implementation are non-trivial,
        # so let's just do this simple thing for now.
        # See https://github.com/JuliaLang/julia/pull/42676 for
        # discussion of circshift!-like algorithms.
        reverse!(@view arr[irow])
        reverse!(@view arr[jrow])
        reverse!(@view arr[(last(irow)+1):(first(jrow)-1)])
        reverse!(@view arr[first(irow):last(jrow)])
    end
    rangeexchange!(getrowval(A), irow, jrow)
    rangeexchange!(getnzval(A), irow, jrow)

    if length(irow) != length(jrow)
        @inbounds colptr[i+1:j] .+= length(jrow) - length(irow)
    end
    return nothing
end

function Base.swaprows!(A::AbstractSparseMatrixCSC, i, j)
    _checkpatternwritable(A, :swaprows!)
    for k in (i, j)
        k in axes(A, 1) || throw(BoundsError(A, (k, :)))
    end
    # For simplicity, let i denote the smaller of the two rows
    j < i && @swap(i, j)

    rows = getrowval(A)
    vals = getnzval(A)
    for col in axes(A,2)
        rr = nzrange(A, col)
        iidx = searchsortedfirst(@view(rows[rr]), i)
        has_i = iidx <= length(rr) && rows[rr[iidx]] == i

        jrange = has_i ? (rr[iidx]:last(rr)) : rr
        jidx = searchsortedlast(@view(rows[jrange]), j)
        has_j = jidx != 0 && rows[jrange[jidx]] == j

        if !has_j && !has_i
            # Has neither row - nothing to do
            continue
        elseif has_i && has_j
            # This column had both i and j rows - swap them
            @swap(vals[rr[iidx]], vals[jrange[jidx]])
        elseif has_i
            # Update the rowval and then rotate both nonzeros
            # and the remaining rowvals into the correct place
            rows[rr[iidx]] = j
            rotate_range = rr[iidx]:jrange[jidx]
            circshift!(@view(vals[rotate_range]), -1)
            circshift!(@view(rows[rotate_range]), -1)
        else
            # Same as i, but in the opposite direction
            @assert has_j
            rows[jrange[jidx]] = i
            rotate_range = rr[iidx]:jrange[jidx]
            circshift!(@view(vals[rotate_range]), 1)
            circshift!(@view(rows[rotate_range]), 1)
        end
    end
    return nothing
end

reverse(A::AbstractSparseMatrixCSC; dims=:) = _reverse!(_writablecopy(A), _reversedims(dims))
function reverse!(S::AbstractSparseMatrixCSC; dims=:)
    d = _reversedims(dims)
    _checkpatternwritable(S, :reverse!)
    return _reverse!(S, d)
end

_reversedims(::Colon) = Colon()
_reversedims(dims::Integer) =
    dims == 1 || dims == 2 ? Int(dims) : throw(ArgumentError(lazy"invalid dimension $dims in reverse"))
_reversedims(dims::Tuple{Integer}) = _reversedims(dims[1])
_reversedims(dims::Tuple{Integer,Integer}) =
    dims == (1, 2) || dims == (2, 1) ? Colon() : throw(ArgumentError(lazy"invalid dimension $dims in reverse"))

function _reverse!(S::AbstractSparseMatrixCSC, ::Colon)
    rowinds, nzval, colptr = getrowval(S), getnzval(S), getcolptr(S)
    rowinds .= (size(S, 1) + 1) .- rowinds
    reverse!(rowinds)
    colptr .= (nnz(S) + 2) .- colptr
    reverse!(colptr)
    reverse!(nzval)
    return S
end
function _reverse!(S::AbstractSparseMatrixCSC, dims::Int)
    rowinds, nzval, colptr = getrowval(S), getnzval(S), getcolptr(S)
    m = size(S, 1)
    for j in axes(S, 2)
        lo, hi = Int(colptr[j]), Int(colptr[j + 1]) - 1
        if dims == 1
            for k in lo:hi
                rowinds[k] = m + 1 - rowinds[k]
            end
        end
        reverse!(rowinds, lo, hi)
        reverse!(nzval, lo, hi)
    end
    if dims == 2
        # every column block is reversed above, so reversing the whole buffers swaps the
        # blocks into reverse column order and restores the row order within each
        reverse!(rowinds)
        reverse!(nzval)
        colptr .= (nnz(S) + 2) .- colptr
        reverse!(colptr)
    end
    return S
end

function copytrito!(M::AbstractMatrix, S::AbstractSparseMatrixCSC, uplo::Char)
    Base.require_one_based_indexing(M, S)
    if !(uplo == 'U' || uplo == 'L')
        throw(ArgumentError(lazy"uplo argument must be 'U' (upper) or 'L' (lower), got '$uplo'"))
    end
    m,n = size(S)
    m1,n1 = size(M)
    (m1 < m || n1 < n) && throw(DimensionMismatch("dest of size ($m1,$n1) should have at least the same number of rows and columns than src of size ($m,$n)"))

    rv = getrowval(S)
    nz = getnzval(S)
    @inbounds for col in axes(S,2)
        trirange = uplo == 'U' ? (1:min(col, size(S,1))) : (col:size(S,1))
        fill!(view(M, trirange, col), zero(eltype(S)))
        for i in nzrange(S, col)
            row = rv[i]
            (uplo == 'U' && row <= col) || (uplo == 'L' && row >= col) || continue
            M[row, col] = nz[i]
        end
    end
    return M
end

## Views and lazy adjoints and transposes of a sparse matrix
#
# The generic methods for these visit every entry. The sparse copy of the argument costs
# O(nnz), and the kernels above do the rest.

_writablecopy(A::SparseMatrixCSCSubArray) = copy(A)
_writablecopy(A::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}) =
    ftranspose(parent(A), _adjtrans_fun(A), eltype(A))

for T in (:SparseMatrixCSCSubArray, :(AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}))
    @eval begin
        reverse(A::$T; dims=:) = _reverse!(_writablecopy(A), _reversedims(dims))
        rot180(A::$T) = _reverse!(_writablecopy(A), Colon())
        rotr90(A::$T) = rotr90(_writablecopy(A))
        rotl90(A::$T) = rotl90(_writablecopy(A))
        circshift(X::$T, s::Base.DimsInteger) = circshift(_writablecopy(X), s)
        circshift(X::$T, s::Real) = circshift(_writablecopy(X), s)
        Base.permutedims(A::$T, perm) = permutedims(_writablecopy(A), perm)
        Base.sort(A::$T; kws...) = sort!(_writablecopy(A); kws...)
        Base.sortslices(A::$T; kws...) = sortslices(_writablecopy(A); kws...)
        copy(R::ReshapedArray{<:Any,2,<:$T}) = copy(reshape(_writablecopy(parent(R)), size(R)))
    end
end

for op in (:+, :-)
    @eval begin
        ($op)(A::SparseMatrixCSCSubArray, J::UniformScaling{<:Number}) = (checksquare(A); ($op)(_writablecopy(A), J))
        ($op)(J::UniformScaling{<:Number}, A::SparseMatrixCSCSubArray) = (checksquare(A); ($op)(J, _writablecopy(A)))
    end
end
