# This file is a part of Julia. License is MIT: https://julialang.org/license

module HigherOrderFns

# This module provides higher order functions specialized for sparse arrays,
# particularly map[!]/broadcast[!] for SparseVectors and SparseMatrixCSCs at present.
import Base: map, map!, broadcast, copy, copyto!

using Base: front, tail, to_shape

using ..SparseArrays: SparseVector, SparseMatrixCSC, FixedSparseCSC, SparseMatrixCSCView,
                      AbstractCompressedVector, AbstractSparseVector, AbstractSparseMatrixCSC,
                      AbstractSparseMatrix, AbstractSparseArray,
                      SparseVectorOrView, AdjOrTransSparseVectorOrView, SparseVecOrMat, SparseMatrixCSCOrView,
                      SparseMatrixCSCColumnSubset, SparseColumnView, SparseVectorView, SparseVectorPartialView,
                      indtype, fixed, move_fixed, nnz, nzrange, spzeros, ftranspose,
                      nonzeroinds, nonzeros, rowvals, getcolptr, getrowval, getnzval, widelength,
                      _iszero, _isnotzero, _densezero, _is_fixed, _checkdensestructure, _copyto_fixed!,
                      ReadOnly, _storagebuffers, _unaliasedcopy
import ..SparseArrays: _checkbuffers, _densestructure!
using Base.Broadcast: BroadcastStyle, Broadcasted, flatten
using LinearAlgebra
using LinearAlgebra: AdjOrTrans, BandedMatrix, wrapperop

# This module is organized as follows:
# (0) Define BroadcastStyle rules and convenience types for dispatch
# (1) Define a common interface to SparseVectors and SparseMatrixCSCs sufficient for
#       map[!]/broadcast[!]'s purposes. The methods below are written against this interface.
# (2) Define entry points for map[!] (short children of _map_[not]zeropres!).
# (3) Define entry points for broadcast[!] (short children of _broadcast_[not]zeropres!).
# (4) Define _map_[not]zeropres! specialized for a single (input) sparse vector/matrix.
# (5) Define _map_[not]zeropres! specialized for a pair of (input) sparse vectors/matrices.
# (6) Define general _map_[not]zeropres! capable of handling >2 (input) sparse vectors/matrices.
# (7) Define _broadcast_[not]zeropres! specialized for a single (input) sparse vector/matrix.
# (8) Define _broadcast_[not]zeropres! specialized for a pair of (input) sparse vectors/matrices.
# (9) Define general _broadcast_[not]zeropres! capable of handling >2 (input) sparse vectors/matrices.
# (10) Define broadcast methods handling combinations of broadcast scalars and sparse vectors/matrices.
# (11) Define broadcast[!] methods handling combinations of scalars, sparse vectors/matrices,
#       structured matrices, and one- and two-dimensional Arrays.
# (12) Define map[!] methods handling combinations of sparse and structured matrices.


# (0) BroadcastStyle rules and convenience types for dispatch

# broadcast container type promotion for combinations of sparse arrays and other types
struct SparseVecStyle <: Broadcast.AbstractArrayStyle{1} end
struct SparseMatStyle <: Broadcast.AbstractArrayStyle{2} end
Broadcast.BroadcastStyle(::Type{<:AbstractCompressedVector}) = SparseVecStyle()
Broadcast.BroadcastStyle(::Type{<:AbstractSparseMatrixCSC}) = SparseMatStyle()
const SparseVecOrMatStyle = Union{SparseVecStyle,SparseMatStyle}

# SparseVecStyle handles 0-1 dimensions, SparseMatStyle 0-2 dimensions.
# SparseVecStyle promotes to SparseMatStyle for 2 dimensions.
# Fall back to DefaultArrayStyle for higher dimensionality.
SparseVecStyle(::Val{0}) = SparseVecStyle()
SparseVecStyle(::Val{1}) = SparseVecStyle()
SparseVecStyle(::Val{2}) = SparseMatStyle()
SparseVecStyle(::Val{N}) where N = Broadcast.DefaultArrayStyle{N}()
SparseMatStyle(::Val{0}) = SparseMatStyle()
SparseMatStyle(::Val{1}) = SparseMatStyle()
SparseMatStyle(::Val{2}) = SparseMatStyle()
SparseMatStyle(::Val{N}) where N = Broadcast.DefaultArrayStyle{N}()

Broadcast.BroadcastStyle(::SparseMatStyle, ::SparseVecStyle) = SparseMatStyle()

# Tuples promote to dense
Broadcast.BroadcastStyle(::SparseVecStyle, ::Broadcast.Style{Tuple}) = Broadcast.DefaultArrayStyle{1}()
Broadcast.BroadcastStyle(::SparseMatStyle, ::Broadcast.Style{Tuple}) = Broadcast.DefaultArrayStyle{2}()

struct PromoteToSparse <: Broadcast.AbstractArrayStyle{2} end
PromoteToSparse(::Val{0}) = PromoteToSparse()
PromoteToSparse(::Val{1}) = PromoteToSparse()
PromoteToSparse(::Val{2}) = PromoteToSparse()
PromoteToSparse(::Val{N}) where N = Broadcast.DefaultArrayStyle{N}()

Broadcast.BroadcastStyle(::Type{<:AdjOrTrans{<:Any,<:SparseVecOrMat}}) = PromoteToSparse()
# views whose `copy` is a sparse array built in O(nnz), used by `_sparsifystructured`
const SparseViewOfColumns = Union{SparseMatrixCSCColumnSubset,SparseColumnView,SparseVectorPartialView}
Broadcast.BroadcastStyle(::Type{<:SparseViewOfColumns}) = PromoteToSparse()

Broadcast.BroadcastStyle(s::SparseVecOrMatStyle, ::Broadcast.AbstractArrayStyle{0}) = s
Broadcast.BroadcastStyle(s::SparseVecOrMatStyle, ::Broadcast.DefaultArrayStyle{0}) = s
Broadcast.BroadcastStyle(::SparseVecOrMatStyle, ::Broadcast.DefaultArrayStyle{1}) = PromoteToSparse()
Broadcast.BroadcastStyle(::SparseVecOrMatStyle, ::Broadcast.DefaultArrayStyle{2}) = PromoteToSparse()

Broadcast.BroadcastStyle(::SparseVecOrMatStyle, ::LinearAlgebra.StructuredMatrixStyle{<:BandedMatrix}) = PromoteToSparse()
Broadcast.BroadcastStyle(::PromoteToSparse, ::LinearAlgebra.StructuredMatrixStyle{<:BandedMatrix}) = PromoteToSparse()

Broadcast.BroadcastStyle(::PromoteToSparse, ::SparseVecOrMatStyle) = PromoteToSparse()
Broadcast.BroadcastStyle(::PromoteToSparse, ::Broadcast.Style{Tuple}) = Broadcast.DefaultArrayStyle{2}()

# FIXME: currently sparse broadcasts are only well-tested on known array types, while any AbstractArray
# could report itself as a DefaultArrayStyle().
# See https://github.com/JuliaLang/julia/pull/23939#pullrequestreview-72075382 for more details
is_supported_sparse_broadcast() = true
is_supported_sparse_broadcast(::AbstractArray, rest...) = false
is_supported_sparse_broadcast(::AbstractSparseArray, rest...) = is_supported_sparse_broadcast(rest...)
is_supported_sparse_broadcast(::BandedMatrix, rest...) = is_supported_sparse_broadcast(rest...)
is_supported_sparse_broadcast(::Array, rest...) = is_supported_sparse_broadcast(rest...)
is_supported_sparse_broadcast(t::Union{Transpose, Adjoint}, rest...) = is_supported_sparse_broadcast(parent(t), rest...)
is_supported_sparse_broadcast(v::SubArray, rest...) = is_supported_sparse_broadcast(parent(v), rest...)
is_supported_sparse_broadcast(x, rest...) = axes(x) === () && is_supported_sparse_broadcast(rest...)
is_supported_sparse_broadcast(x::Ref, rest...) = is_supported_sparse_broadcast(rest...)

can_skip_sparsification(f, rest...) = false
can_skip_sparsification(::typeof(*), ::SparseVectorOrView, ::AdjOrTransSparseVectorOrView) = true

# Dispatch on broadcast operations by number of arguments
const Broadcasted0{Style<:Union{Nothing,BroadcastStyle},Axes,F} =
    Broadcasted{Style,Axes,F,Tuple{}}
const SpBroadcasted1{Style<:SparseVecOrMatStyle,Axes,F,Args<:Tuple{SparseVecOrMat}} =
    Broadcasted{Style,Axes,F,Args}

# (1) The definitions below provide a common interface to sparse vectors and matrices
# sufficient for the purposes of map[!]/broadcast[!]. This interface treats sparse vectors
# as n-by-one sparse matrices which, though technically incorrect, is how broadcast[!] views
# sparse vectors in practice.
@inline numrows(A::AbstractCompressedVector) = length(A)
@inline numrows(A::AbstractSparseMatrixCSC) = size(A, 1)
@inline numcols(A::AbstractCompressedVector) = 1
@inline numcols(A::AbstractSparseMatrixCSC) = size(A, 2)
# numrows and numcols respectively yield size(A, 1) and size(A, 2), but avoid a branch
@inline columns(A::AbstractCompressedVector) = 1
@inline columns(A::AbstractSparseMatrixCSC) = axes(A,2)
@inline colrange(A::AbstractCompressedVector, j) = 1:length(nonzeroinds(A))
Base.@propagate_inbounds colrange(A::AbstractSparseMatrixCSC, j) = nzrange(A, j)
@inline colstartind(A::AbstractCompressedVector, j) = 1
@inline colboundind(A::AbstractCompressedVector, j) = length(nonzeroinds(A)) + 1
@inline colstartind(A::AbstractSparseMatrixCSC, j) = getcolptr(A)[j]
@inline colboundind(A::AbstractSparseMatrixCSC, j) = getcolptr(A)[j + 1]
@inline storedinds(A::AbstractCompressedVector) = nonzeroinds(A)
@inline storedinds(A::AbstractSparseMatrixCSC) = getrowval(A)
@inline storedvals(A::SparseVecOrMat) = getnzval(A)
# A dense vector or matrix is a destination of the kernels that fill every entry
# (`_map_notzeropres!`, `_broadcast_notzeropres!`), through which a dense result is written
# directly. Its values are its dense structure.
@inline numrows(A::Vector) = length(A)
@inline numrows(A::Matrix) = size(A, 1)
@inline numcols(A::Vector) = 1
@inline numcols(A::Matrix) = size(A, 2)
@inline columns(A::Vector) = 1
@inline columns(A::Matrix) = axes(A, 2)
@inline storedvals(A::VecOrMat) = A
_densestructure!(A::VecOrMat) = A
_checkbuffers(A::VecOrMat) = A
@inline setcolptr!(A::AbstractCompressedVector, j, val) = val
@inline setcolptr!(A::AbstractSparseMatrixCSC, j, val) = getcolptr(A)[j] = val
function trimstorage!(A::SparseVecOrMat, maxstored)
    resize!(storedinds(A), maxstored)
    resize!(storedvals(A), maxstored)
    return maxstored
end

function expandstorage!(A::SparseVecOrMat, maxstored)
    if length(storedinds(A)) < maxstored
        resize!(storedinds(A), maxstored)
        resize!(storedvals(A), maxstored)
    end
    return maxstored
end

# Grow C's storage while filling column `j`, `needed` being the index of the entry about
# to be stored: double, or extrapolate the density of the completed columns, whichever is
# larger, capped at `maxstored`. Growing on demand keeps the loose `maxstored` (the dense
# size, for a sparse matrix against a dense-ish vector) from being allocated up front.
function _growstorage!(C::SparseVecOrMat, spaceC::Int, needed::Int, j, maxstored)
    # over `j - 1`, not `j`: column `j` is partial, and overestimating costs fewer regrowths
    extrapolated = cld(widemul(needed, numcols(C)), max(Int(j) - 1, 1))
    return expandstorage!(C, Int(min(maxstored, max(needed, 2 * spaceC, extrapolated))))
end

# (2) map[!] entry points
map(f::Tf, A::AbstractCompressedVector) where {Tf} = _noshapecheck_map(f, A)
map(f::Tf, A::AbstractSparseMatrixCSC) where {Tf} = _noshapecheck_map(f, A)
# `copy(A)` also copies each stored element; `map` must see the original wrapped elements.
map(f::Tf, A::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}) where {Tf} =
    _noshapecheck_map(f, ftranspose(parent(A), wrapperop(A), eltype(A)))
# `copy` keeps the view's stored entries, so the result keeps its pattern.
map(f::Tf, x::Union{SparseColumnView,SparseVectorView,SparseVectorPartialView}) where {Tf} =
    _noshapecheck_map(f, copy(x))
# more specific than both the SparseVecOrMat and the SparseOrStructuredMatrix methods
map(f::Tf, A::AbstractSparseMatrixCSC, Bs::Vararg{AbstractSparseMatrixCSC,N}) where {Tf,N} =
    (_checksameshape(A, Bs...); _noshapecheck_map(f, A, Bs...))
map(f::Tf, A::SparseVecOrMat, Bs::Vararg{SparseVecOrMat,N}) where {Tf,N} =
    (_checksameshape(A, Bs...); _noshapecheck_map(f, A, Bs...))
map!(f::Tf, C::AbstractSparseMatrixCSC, A::AbstractSparseMatrixCSC, Bs::Vararg{AbstractSparseMatrixCSC,N}) where {Tf,N} =
    (_checksameshape(C, A, Bs...); _noshapecheck_map!(f, C, _unaliasargs(C, A, Bs...)...))
map!(f::Tf, C::SparseVecOrMat, A::SparseVecOrMat, Bs::Vararg{SparseVecOrMat,N}) where {Tf,N} =
    (_checksameshape(C, A, Bs...); _noshapecheck_map!(f, C, _unaliasargs(C, A, Bs...)...))

# the kernels below write C while reading the inputs, so copy any input aliasing C (#26)
_unaliasargs(C, As::Vararg{Any,N}) where {N} = map(A -> _unaliasarg(C, A), As)
_unaliasarg(C, A) = Base.unalias(C, A)
# Empty buffers share one `Memory` and report as aliased, so an empty buffer of A aliases C
# only when it is a buffer of C itself.
function _unaliasarg(C::SparseVecOrMat, A::SparseVecOrMat)
    Cbuffers = _storagebuffers(C)
    # A read-only pattern is safe from a fixed C, which keeps its own. A writable C can
    # share it all the same (`move_fixed`), and `unaliascopy` would keep sharing it.
    # `@inline`: called out of line, `any` takes its closure as a `Function` and allocates it.
    _is_fixed(A) && !_is_fixed(C) && (@inline any(b -> b isa ReadOnly && _aliasesbuffers(Cbuffers, parent(b)), _storagebuffers(A))) &&
        return move_fixed(_unaliasedcopy(A))
    aliased = @inline any(_storagebuffers(A)) do b
        b isa ReadOnly ? false : isempty(b) ? any(c -> c === b, Cbuffers) : Base.mightalias(C, b)
    end
    return aliased ? Base.unaliascopy(A) : A
end
_aliasesbuffers(Cbuffers, b) = isempty(b) ? any(c -> c === b, Cbuffers) : any(c -> Base.mightalias(c, b), Cbuffers)

 _noshapecheck_map!(f::Tf, C::SparseVecOrMat, A::SparseVecOrMat, Bs::Vararg{SparseVecOrMat,N}) where {Tf,N} =
    # Avoid calculating f(zero) unless necessary as it may fail.
    let r = if _haszeros(A) && all(_haszeros, Bs)
            fofzeros = f(_zeros_eltypes(A, Bs...)...)
            _iszeroresult(fofzeros) ? _guardpattern(_map_zeropres!, f, C, A, Bs...) :
                _guardfill(_map_notzeropres!, f, fofzeros, C, A, Bs...)
        else
            _guardpattern(_map_zeropres!, f, C, A, Bs...)
        end
    return r
end
# A zero-preserving kernel rebuilds the pattern of C as it goes. When the results of `f` may
# not convert to the element type of C, the kernel writes a scratch array that C takes only
# once it is complete, so that a throw leaves C as it was. When `f` itself throws part-way,
# a C is left partly written, as a dense destination is, if it had the column pointers of
# the result of one argument and now has that argument's pattern: its unwritten entries are
# then still where they were. Any other C is left structurally empty rather than with a
# pattern that is half its own. A fixed C keeps its pattern throughout.
function _guardpattern(kernel!::K, f::Tf, C::SparseVecOrMat, As::Vararg{SparseVecOrMat,N}) where {K,Tf,N}
    _resultfits(f, C, As...) || return _takescratch!(C, kernel!(f, _scratch(C, As...), As...))
    samecolptr = !_is_fixed(C) && _samecolptr(C, As...)
    try
        return kernel!(f, C, As...)
    catch
        _is_fixed(C) || samecolptr && _keepspattern(C, As...) || _emptypattern!(C)
        rethrow()
    end
end
# Checked before the kernel, which rewrites the column pointers from the first column on.
_samecolptr(C::AbstractSparseMatrixCSC, A::AbstractSparseMatrixCSC) = size(C) == size(A) && getcolptr(C) == getcolptr(A)
_samecolptr(C::AbstractCompressedVector, A::AbstractCompressedVector) = length(C) == length(A) && nnz(C) == nnz(A)
_samecolptr(C, As...) = false
_keepspattern(C, A) = _samepattern(C, A)
_keepspattern(C, As...) = false
_emptypattern!(C) = (trimstorage!(C, 0); _finishempty!(C))
# A kernel that fills C stores every entry of it first. What can be checked is checked before
# that, the conversion of the fill value included, and leaves C as it was; so do the results
# that may not convert, through a scratch array as above. A later failure of `f` leaves a C
# that is not fixed structurally empty, as its values are no longer its own.
function _guardfill(kernel!::K, f::Tf, fillvalue, C::SparseVecOrMat, As::Vararg{SparseVecOrMat,N}) where {K,Tf,N}
    _checkdensestructure(C)
    isempty(C) || convert(eltype(C), fillvalue)
    _resultfits(f, C, As...) || return _takescratch!(C, kernel!(f, fillvalue, _scratch(C, As...), As...))
    try
        return kernel!(f, fillvalue, C, As...)
    catch
        _is_fixed(C) || _emptypattern!(C)
        rethrow()
    end
end
# Whether every result of `f` converts to the element type of C without throwing: it is of
# that type, or a real or complex number of Base's going to a floating-point type.
_resultfits(f::Tf, C, As::Vararg{Any,N}) where {Tf,N} =
    _convertsnothrow(Base.promote_typejoin_union(Base.promote_op(f, map(eltype, As)...)), eltype(C))
const _BaseReal = Union{Bool,Base.BitInteger,Base.IEEEFloat}
_convertsnothrow(::Type{T}, ::Type{S}) where {T,S} = T <: S
_convertsnothrow(::Type{<:_BaseReal}, ::Type{<:Base.IEEEFloat}) = true
_convertsnothrow(::Type{<:Union{_BaseReal,Complex{<:_BaseReal}}}, ::Type{<:Complex{<:Base.IEEEFloat}}) = true
# A scratch array that the kernels write as they would C: a fixed C shares its pattern with it.
_scratch(C::SparseVecOrMat, As::Vararg{SparseVecOrMat,N}) where {N} = _is_fixed(C) ? copy(C) :
    _allocres(size(C), indtype(C), eltype(C), Int(min(widelength(C), _sumnnzs(As...))))
_takescratch!(C::SparseVecOrMat, S::SparseVecOrMat) =
    _is_fixed(C) ? (copyto!(storedvals(C), storedvals(S)); C) : copyto!(C, S)

# Whether `f` at the zeros is a zero. A value of a type that has none, such as a `String`,
# a `Tuple` or `nothing`, is not one, and fills the result like any other nonzero.
_iszeroresult(x::Union{Number,AbstractArray,Missing}) = _iszero(x)
function _iszeroresult(x)
    try
        return _iszero(x)
    catch e
        e isa MethodError || rethrow()
        return false
    end
end

function _noshapecheck_map(f::Tf, A::SparseVecOrMat, Bs::Vararg{SparseVecOrMat,N}) where {Tf,N}
    # Avoid calculating f(zero) unless necessary as it may fail.
    entrytypeC = Base.promote_typejoin_union(Base.promote_op(f, map(eltype, (A, Bs...))...))
    indextypeC = _promote_indtype(A, Bs...)
    r = if _haszeros(A) && all(_haszeros, Bs)
            fofzeros = f(_zeros_eltypes(A, Bs...)...)
            fpreszeros = _iszeroresult(fofzeros)
            maxnnzC = Int(fpreszeros ? min(widelength(A), _sumnnzs(A, Bs...)) : widelength(A))
            C = _allocres(size(A), indextypeC, entrytypeC, maxnnzC)
            fpreszeros ? _map_zeropres!(f, C, A, Bs...) :
                            _map_notzeropres!(f, fofzeros, C, A, Bs...)
        else
            maxnnzC = Int(widelength(A))
            C = _allocres(size(A), indextypeC, entrytypeC, maxnnzC)
            _map_zeropres!(f, C, A, Bs...)
        end
    return r
end

# (3) broadcast[!] entry points
copy(bc::SpBroadcasted1) = _asksthezeros(bc) && _fillszeros(bc.f, bc.args[1]) ?
    _densenonzero(bc, bc.f, bc.args[1]) : _noshapecheck_map(bc.f, bc.args[1])

@inline function copyto!(C::SparseVecOrMat, bc::Broadcasted0{Nothing})
    isempty(C) && return _finishempty!(C)
    f = bc.f
    fofnoargs = f()
    if _iszeroresult(fofnoargs) # f() is zero, so empty C
        trimstorage!(C, 0)
        _finishempty!(C)
    else # f() is nonzero, so densify C and fill with independent calls to f()
        _checkdensestructure(C)
        firstvalue = convert(eltype(C), fofnoargs)
        try
            _densestructure!(C)
            storedvals(C)[1] = firstvalue
            broadcast!(f, view(storedvals(C), 2:length(storedvals(C))))
        catch
            _is_fixed(C) || _emptypattern!(C)
            rethrow()
        end
    end
    return _checkbuffers(C)
end


function _diffshape_broadcast(f::Tf, A::SparseVecOrMat, Bs::Vararg{SparseVecOrMat,N}) where {Tf,N}
    indextypeC = _promote_indtype(A, Bs...)
    entrytypeC = Base.promote_typejoin_union(Base.promote_op(f, map(eltype, (A, Bs...))...))
    shapeC = to_shape(Base.Broadcast.combine_axes(A, Bs...))
    # `_checked_maxnnzbcres` can be as large as the dense size, so start from the inputs'
    # stored entries and let the kernels grow the storage on demand (see `_growstorage!`).
    maxnnzC = min(_checked_maxnnzbcres(shapeC, A, Bs...), _sumnnzs(A, Bs...))
    # Avoid calculating f(zero) unless necessary as it may fail.
    r = if _haszeros(A) && all(_haszeros, Bs)
            fofzeros = f(_zeros_eltypes(A, Bs...)...)
            _iszeroresult(fofzeros) ?
                _broadcast_zeropres!(f, _allocres(shapeC, indextypeC, entrytypeC, maxnnzC), A, Bs...) :
                _broadcast_notzeropres!(f, fofzeros, _allocres(shapeC, indextypeC, entrytypeC, _densennz(shapeC)), A, Bs...)
        else
            _broadcast_zeropres!(f, _allocres(shapeC, indextypeC, entrytypeC, maxnnzC), A, Bs...)
        end
    return r
end
# helper functions for map[!]/broadcast[!] entry points (and related methods below)
@inline _haszeros(A) = nnz(A) ≠ length(A)
@inline _sumnnzs(A) = nnz(A)
@inline _sumnnzs(A, Bs...) = nnz(A) + _sumnnzs(Bs...)
@inline _zeros_eltypes(A) = (zero(eltype(A)),)
@inline _zeros_eltypes(A, Bs...) = (zero(eltype(A)), _zeros_eltypes(Bs...)...)
@inline _promote_indtype(A) = indtype(A)
@inline _promote_indtype(A, Bs...) = promote_type(indtype(A), _promote_indtype(Bs...))
@inline _aresameshape(A) = true
@inline _aresameshape(A, B) = size(A) == size(B)
@inline _aresameshape(A, B, Cs...) = _aresameshape(A, B) ? _aresameshape(B, Cs...) : false
@inline _checksameshape(As...) = _aresameshape(As...) || throw(DimensionMismatch("argument shapes must match"))
@inline _densennz(shape::NTuple{1}) = shape[1]
@inline _densennz(shape::NTuple{2}) = shape[1] * shape[2]
_maxnnzfrom(shape::NTuple{1}, A::AbstractCompressedVector) = nnz(A) * div(shape[1], length(A))
_maxnnzfrom(shape::NTuple{2}, A::AbstractCompressedVector) = nnz(A) * div(shape[1], length(A)) * shape[2]
_maxnnzfrom(shape::NTuple{1}, A::AbstractSparseMatrixCSC) = nnz(A) * div(shape[1], size(A, 1))
_maxnnzfrom(shape::NTuple{2}, A::AbstractSparseMatrixCSC) = nnz(A) * div(shape[1], size(A, 1)) * div(shape[2], size(A, 2))
@inline _maxnnzfrom_each(shape, ::Tuple{}) = ()
@inline _maxnnzfrom_each(shape, As) = (_maxnnzfrom(shape, first(As)), _maxnnzfrom_each(shape, tail(As))...)
@inline _unchecked_maxnnzbcres(shape, As::Tuple) = min(_densennz(shape), sum(_maxnnzfrom_each(shape, As)))
@inline _unchecked_maxnnzbcres(shape, As...) = _unchecked_maxnnzbcres(shape, As)
@inline _checked_maxnnzbcres(shape::NTuple{1}, As...) = shape[1] != 0 ? _unchecked_maxnnzbcres(shape, As) : 0
@inline _checked_maxnnzbcres(shape::NTuple{2}, As...) = shape[1] != 0 && shape[2] != 0 ? _unchecked_maxnnzbcres(shape, As) : 0
@inline function _allocres(shape::Union{NTuple{1},NTuple{2}}, indextype, entrytype, maxnnz)
    X = spzeros(entrytype, indextype, shape)
    resize!(storedinds(X), maxnnz)
    resize!(storedvals(X), maxnnz)
    return X
end

# (4) _map_zeropres!/_map_notzeropres! specialized for a single sparse vector/matrix
"""
Gives `C` the pattern of `A` and stores `f(A[i])`/`f(A[i,j])` at each stored entry, whether or
not that value is zero, so that `f.(A)` keeps its stored zeros like `2A` and `float(A)` do.
"""
function _map_zeropres!(f::Tf, C::SparseVecOrMat, A::SparseVecOrMat) where Tf
    _is_fixed(C) && !_fitsfixedpattern(C, A) && return _copyto_fixed_broadcast!(f, C, A)
    spaceC::Int = length(getnzval(C))
    Ck = 1
    @inbounds for j in columns(C)
        setcolptr!(C, j, Ck)
        for Ak in colrange(A, j)
            Cx = f(storedvals(A)[Ak])
            Ck > spaceC && (spaceC = expandstorage!(C, Ck + nnz(A) - (Ak - 1)))
            storedinds(C)[Ck] = storedinds(A)[Ak]
            storedvals(C)[Ck] = Cx
            Ck += 1
        end
    end
    @inbounds setcolptr!(C, numcols(C) + 1, Ck)
    trimstorage!(C, Ck - 1)
    return _checkbuffers(C)
end

"""
Densifies `C`, storing `fillvalue` in place of each unstored entry in `A` and
`f(A[i])`/`f(A[i,j])` in place of each stored entry `A[i]`/`A[i,j]` in `A`.
"""
function _map_notzeropres!(f::Tf, fillvalue, C::Union{SparseVecOrMat,VecOrMat}, A::SparseVecOrMat) where Tf
    # Build dense matrix structure in C, expanding storage if necessary
    _densestructure!(C)
    # Below, and in the other `notzeropres` kernels, a value is left as filled only when it is
    # identical to `fillvalue`: one that compares equal may be of another type or sign, and
    # the comparison itself may be `missing`.
    # Populate values
    fill!(storedvals(C), fillvalue)
    @inbounds for (j, jo) in zip(columns(C), _densecoloffsets(C))
        for Ak in colrange(A, j)
            Cx = f(storedvals(A)[Ak])
            Cx !== fillvalue && (storedvals(C)[jo + storedinds(A)[Ak]] = Cx)
        end
    end
    # NOTE: Combining the fill! above into the loop above to avoid multiple sweeps over /
    # nonsequential access of storedvals(C) does not appear to improve performance.
    return _checkbuffers(C)
end
# helper functions for these methods and some of those below
@inline _densecoloffsets(A::Union{AbstractCompressedVector,Vector}) = 0
@inline _densecoloffsets(A::Union{AbstractSparseMatrixCSC,Matrix}) = 0:size(A, 1):(size(A, 1)*(size(A, 2) - 1))


# (5) _map_zeropres!/_map_notzeropres! specialized for a pair of sparse vectors/matrices
function _map_zeropres!(f::Tf, C::SparseVecOrMat, A::SparseVecOrMat, B::SparseVecOrMat) where Tf
    _is_fixed(C) && !_fitsfixedpattern(C, A, B) && return _copyto_fixed_broadcast!(f, C, A, B)
    isfixed = _is_fixed(C)
    spaceC::Int = length(getnzval(C))
    W = promote_type(Int, _promote_indtype(A, B))
    rowsentinelA = W(numrows(C)) + one(W)
    rowsentinelB = W(numrows(C)) + one(W)
    Ck = 1
    @inbounds for j in columns(C)
        setcolptr!(C, j, Ck)
        Ak, stopAk = colstartind(A, j), colboundind(A, j)
        Bk, stopBk = colstartind(B, j), colboundind(B, j)
        Ai = Ak < stopAk ? W(storedinds(A)[Ak]) : rowsentinelA
        Bi = Bk < stopBk ? W(storedinds(B)[Bk]) : rowsentinelB
        while true
            if Ai == Bi
                Ai == rowsentinelA && break # column complete
                Cx, Ci = f(storedvals(A)[Ak], storedvals(B)[Bk]), Ai
                Ak += oneunit(Ak); Ai = Ak < stopAk ? W(storedinds(A)[Ak]) : rowsentinelA
                Bk += oneunit(Bk); Bi = Bk < stopBk ? W(storedinds(B)[Bk]) : rowsentinelB
            elseif Ai < Bi
                Cx, Ci = f(storedvals(A)[Ak], zero(eltype(B))), Ai
                Ak += oneunit(Ak); Ai = Ak < stopAk ? W(storedinds(A)[Ak]) : rowsentinelA
            else # Bi < Ai
                Cx, Ci = f(zero(eltype(A)), storedvals(B)[Bk]), Bi
                Bk += oneunit(Bk); Bi = Bk < stopBk ? W(storedinds(B)[Bk]) : rowsentinelB
            end
            # NOTE: The ordering of the conditional chain above impacts which matrices this
            # method performs best for. In the map situation (arguments have same shape, and
            # likely same or similar stored entry pattern), the Ai == Bi and termination
            # cases are equally or more likely than the Ai < Bi and Bi < Ai cases. Hence
            # the ordering of the conditional chain above differs from that in the
            # corresponding broadcast code (below).
            if isfixed || _isnotzero(Cx)
                Ck > spaceC && (spaceC = expandstorage!(C, Ck + (nnz(A) - (Ak - 1)) + (nnz(B) - (Bk - 1))))
                storedinds(C)[Ck] = Ci
                storedvals(C)[Ck] = Cx
                Ck += 1
            end
        end
    end
    @inbounds setcolptr!(C, numcols(C) + 1, Ck)
    trimstorage!(C, Ck - 1)
    return _checkbuffers(C)
end
function _map_notzeropres!(f::Tf, fillvalue, C::Union{SparseVecOrMat,VecOrMat}, A::SparseVecOrMat, B::SparseVecOrMat) where Tf
    # Build dense matrix structure in C, expanding storage if necessary
    _densestructure!(C)
    # Populate values
    fill!(storedvals(C), fillvalue)
    # NOTE: Combining this fill! into the loop below to avoid multiple sweeps over /
    # nonsequential access of storedvals(C) does not appear to improve performance.
    W = promote_type(Int, _promote_indtype(A, B))
    rowsentinelA = W(numrows(A)) + one(W)
    rowsentinelB = W(numrows(B)) + one(W)
    @inbounds for (j, jo) in zip(columns(C), _densecoloffsets(C))
        Ak, stopAk = colstartind(A, j), colboundind(A, j)
        Bk, stopBk = colstartind(B, j), colboundind(B, j)
        Ai = Ak < stopAk ? W(storedinds(A)[Ak]) : rowsentinelA
        Bi = Bk < stopBk ? W(storedinds(B)[Bk]) : rowsentinelB
        while true
            if Ai == Bi
                Ai == rowsentinelA && break # column complete
                Cx, Ci = f(storedvals(A)[Ak], storedvals(B)[Bk]), Ai
                Ak += oneunit(Ak); Ai = Ak < stopAk ? W(storedinds(A)[Ak]) : rowsentinelA
                Bk += oneunit(Bk); Bi = Bk < stopBk ? W(storedinds(B)[Bk]) : rowsentinelB
            elseif Ai < Bi
                Cx, Ci = f(storedvals(A)[Ak], zero(eltype(B))), Ai
                Ak += oneunit(Ak); Ai = Ak < stopAk ? W(storedinds(A)[Ak]) : rowsentinelA
            else # Bi < Ai
                Cx, Ci = f(zero(eltype(A)), storedvals(B)[Bk]), Bi
                Bk += oneunit(Bk); Bi = Bk < stopBk ? W(storedinds(B)[Bk]) : rowsentinelB
            end
            Cx !== fillvalue && (storedvals(C)[jo + Ci] = Cx)
        end
    end
    return _checkbuffers(C)
end


# (6) _map_zeropres!/_map_notzeropres! for more than two sparse matrices / vectors
function _map_zeropres!(f::Tf, C::SparseVecOrMat, As::Vararg{SparseVecOrMat,N}) where {Tf,N}
    _is_fixed(C) && !_fitsfixedpattern(C, As...) && return _copyto_fixed_broadcast!(f, C, As...)
    spaceC::Int = length(getnzval(C))
    isfixed = _is_fixed(C)
    W = promote_type(Int, _promote_indtype(As...))
    rowsentinel = W(numrows(C)) + one(W)
    Ck = 1
    stopks = _colstartind_all(1, As)
    @inbounds for j in columns(C)
        setcolptr!(C, j, Ck)
        ks = stopks
        stopks = _colboundind_all(j, As)
        rows = _rowforind_all(rowsentinel, ks, stopks, As)
        activerow = min(rows...)
        while activerow < rowsentinel
            vals, ks, rows = _fusedupdate_all(rowsentinel, activerow, rows, ks, stopks, As)
            Cx = f(vals...)
            if isfixed || _isnotzero(Cx)
                Ck > spaceC && (spaceC = expandstorage!(C, Int(min(widelength(C), Ck + _sumnnzs(As...) - (sum(ks) - N)))))
                storedinds(C)[Ck] = activerow
                storedvals(C)[Ck] = Cx
                Ck += 1
            end
            activerow = min(rows...)
        end
    end
    @inbounds setcolptr!(C, numcols(C) + 1, Ck)
    trimstorage!(C, Ck - 1)
    return _checkbuffers(C)
end
function _map_notzeropres!(f::Tf, fillvalue, C::Union{SparseVecOrMat,VecOrMat}, As::Vararg{SparseVecOrMat,N}) where {Tf,N}
    # Build dense matrix structure in C, expanding storage if necessary
    _densestructure!(C)
    # Populate values
    fill!(storedvals(C), fillvalue)
    # NOTE: Combining this fill! into the loop below to avoid multiple sweeps over /
    # nonsequential access of nonzeros(C) does not appear to improve performance.
    W = promote_type(Int, _promote_indtype(As...))
    rowsentinel = W(numrows(C)) + one(W)
    stopks = _colstartind_all(1, As)
    @inbounds for (j, jo) in zip(columns(C), _densecoloffsets(C))
        ks = stopks
        stopks = _colboundind_all(j, As)
        rows = _rowforind_all(rowsentinel, ks, stopks, As)
        activerow = min(rows...)
        while activerow < rowsentinel
            vals, ks, rows = _fusedupdate_all(rowsentinel, activerow, rows, ks, stopks, As)
            Cx = f(vals...)
            Cx !== fillvalue && (storedvals(C)[jo + activerow] = Cx)
            activerow = min(rows...)
        end
    end
    return _checkbuffers(C)
end

# The kernels above write the pattern of C as they go, which for a fixed C is only sound
# when the inputs' union pattern is C's own. Inputs sharing C's pattern are the common case
# and cheap to verify; otherwise a dry run of the merge decides. When it is not, the result
# goes through `_copyto_fixed_broadcast!`, which accepts any result within the pattern.
function _fitsfixedpattern(C::SparseVecOrMat, As::Vararg{SparseVecOrMat,N}) where N
    all(A -> _samepattern(C, A), As) && return true
    W = promote_type(Int, _promote_indtype(As...))
    rowsentinel = W(numrows(C)) + one(W)
    Ck = 1
    stopks = _colstartind_all(1, As)
    @inbounds for j in columns(C)
        Ck == colstartind(C, j) || return false
        stopCk = colboundind(C, j)
        ks = stopks
        stopks = _colboundind_all(j, As)
        rows = _rowforind_all(rowsentinel, ks, stopks, As)
        activerow = min(rows...)
        while activerow < rowsentinel
            (Ck < stopCk && storedinds(C)[Ck] == activerow) || return false
            Ck += 1
            _, ks, rows = _fusedupdate_all(rowsentinel, activerow, rows, ks, stopks, As)
            activerow = min(rows...)
        end
        Ck == stopCk || return false
    end
    return true
end
function _samepattern(C::SparseVecOrMat, A::SparseVecOrMat)
    @inbounds for j in columns(C)
        (colstartind(C, j) == colstartind(A, j) && colboundind(C, j) == colboundind(A, j)) || return false
    end
    @inbounds for k in 1:(colboundind(C, numcols(C)) - 1)
        storedinds(C)[k] == storedinds(A)[k] || return false
    end
    return true
end

# helper methods for map/map! methods just above
@inline _colstartind(j, A) = colstartind(A, j)
@inline _colstartind_all(j, ::Tuple{}) = ()
@inline _colstartind_all(j, As) = (
    _colstartind(j, first(As)),
    _colstartind_all(j, tail(As))...)
@inline _colboundind(j, A) = colboundind(A, j)
@inline _colboundind_all(j, ::Tuple{}) = ()
@inline _colboundind_all(j, As) = (
    _colboundind(j, first(As)),
    _colboundind_all(j, tail(As))...)
@inline _rowforind(rowsentinel, k, stopk, A) =
    k < stopk ? oftype(rowsentinel, storedinds(A)[k]) : rowsentinel
@inline _rowforind_all(rowsentinel, ::Tuple{}, ::Tuple{}, ::Tuple{}) = ()
@inline _rowforind_all(rowsentinel, ks, stopks, As) = (
    _rowforind(rowsentinel, first(ks), first(stopks), first(As)),
    _rowforind_all(rowsentinel, tail(ks), tail(stopks), tail(As))...)

@inline function _fusedupdate(rowsentinel, activerow, row, k, stopk, A)
    # returns (val, nextk, nextrow)
    if row == activerow
        nextk = k + oneunit(k)
        (storedvals(A)[k], nextk, (nextk < stopk ? oftype(rowsentinel, storedinds(A)[nextk]) : rowsentinel))
    else
        (zero(eltype(A)), k, row)
    end
end
@inline _fusedupdate_all(rowsentinel, activerow, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}) = ((#=vals=#), (#=nextks=#), (#=nextrows=#))
@inline function _fusedupdate_all(rowsentinel, activerow, rows, ks, stopks, As)
    val, nextk, nextrow = _fusedupdate(rowsentinel, activerow, first(rows), first(ks), first(stopks), first(As))
    vals, nextks, nextrows = _fusedupdate_all(rowsentinel, activerow, tail(rows), tail(ks), tail(stopks), tail(As))
    return ((val, vals...), (nextk, nextks...), (nextrow, nextrows...))
end


# (7) _broadcast_zeropres!/_broadcast_notzeropres! specialized for a single (input) sparse vector/matrix
function _broadcast_zeropres!(f::Tf, C::SparseVecOrMat, A::SparseVecOrMat) where Tf
    isempty(C) && return _finishempty!(C)
    spaceC::Int = length(getnzval(C))
    # C and A cannot have the same shape, as we directed that case to map in broadcast's
    # entry point; here we need efficiently handle only heterogeneous C-A combinations where
    # one or both of C and A has at least one singleton dimension. As in the single-input
    # `_map_zeropres!`, C gets the pattern of A expanded to its shape, stored zeros included.
    #
    # We first divide the cases into two groups: those in which the input argument does not
    # expand vertically, and those in which the input argument expands vertically.
    #
    # Cases without vertical expansion
    Ck = 1
    if numrows(A) == numrows(C)
        @inbounds for j in columns(C)
            setcolptr!(C, j, Ck)
            bccolrangejA = numcols(A) == 1 ? colrange(A, 1) : colrange(A, j)
            for Ak in bccolrangejA
                Cx = f(storedvals(A)[Ak])
                Ck > spaceC && (spaceC = _growstorage!(C, spaceC, Ck, j, _unchecked_maxnnzbcres(size(C), A)))
                storedinds(C)[Ck] = storedinds(A)[Ak]
                storedvals(C)[Ck] = Cx
                Ck += 1
            end
        end
    # Cases with vertical expansion
    else # numrows(A) != numrows(C) (=> numrows(A) == 1)
        @inbounds for j in columns(C)
            setcolptr!(C, j, Ck)
            Ak, stopAk = numcols(A) == 1 ? (colstartind(A, 1), colboundind(A, 1)) : (colstartind(A, j), colboundind(A, j))
            # an empty column of A gives an empty column of C, since f(0) is zero; a stored
            # entry expands into a densely populated column
            if Ak < stopAk
                fofAx = f(storedvals(A)[Ak])
                for Ci in 1:numrows(C)
                    Ck > spaceC && (spaceC = _growstorage!(C, spaceC, Ck, j, _unchecked_maxnnzbcres(size(C), A)))
                    storedinds(C)[Ck] = Ci
                    storedvals(C)[Ck] = fofAx
                    Ck += 1
                end
            end
        end
    end
    @inbounds setcolptr!(C, numcols(C) + 1, Ck)
    trimstorage!(C, Ck - 1)
    return _checkbuffers(C)
end
function _broadcast_notzeropres!(f::Tf, fillvalue, C::Union{SparseVecOrMat,VecOrMat}, A::SparseVecOrMat) where Tf
    isempty(C) && return _finishempty!(C)
    # For information on this code, see comments in similar code in _broadcast_zeropres! above
    # Build dense matrix structure in C, expanding storage if necessary
    _densestructure!(C)
    # Populate values
    fill!(storedvals(C), fillvalue)
    # Cases without vertical expansion
    if numrows(A) == numrows(C)
        @inbounds for (j, jo) in zip(columns(C), _densecoloffsets(C))
            bccolrangejA = numcols(A) == 1 ? colrange(A, 1) : colrange(A, j)
            for Ak in bccolrangejA
                Cx, Ci = f(storedvals(A)[Ak]), storedinds(A)[Ak]
                Cx !== fillvalue && (storedvals(C)[jo + Ci] = Cx)
            end
        end
    # Cases with vertical expansion
    else # numrows(A) != numrows(C) (=> numrows(A) == 1)
        svA, svC = storedvals(A), storedvals(C)
        @inbounds for (j, jo) in zip(columns(C), _densecoloffsets(C))
            Ak, stopAk = numcols(A) == 1 ? (colstartind(A, 1), colboundind(A, 1)) : (colstartind(A, j), colboundind(A, j))
            Ax = Ak < stopAk ? svA[Ak] : zero(eltype(A))
            fofAx = f(Ax)
            if fofAx !== fillvalue
                for i in (jo + 1):(jo + numrows(C))
                    svC[i] = fofAx
                end
            end
        end
    end
    return _checkbuffers(C)
end


# (8) _broadcast_zeropres!/_broadcast_notzeropres! specialized for a pair of (input) sparse vectors/matrices
function _broadcast_zeropres!(f::Tf, C::SparseVecOrMat, A::SparseVecOrMat, B::SparseVecOrMat) where Tf
    isempty(C) && return _finishempty!(C)
    spaceC::Int = length(getnzval(C))
    W = promote_type(Int, _promote_indtype(A, B))
    rowsentinelA = W(numrows(C)) + one(W)
    rowsentinelB = W(numrows(C)) + one(W)
    # C, A, and B cannot all have the same shape, as we directed that case to map in broadcast's
    # entry point; here we need efficiently handle only heterogeneous combinations of mats/vecs
    # with no singleton dimensions, one singleton dimension, and two singleton dimensions.
    # Cases involving objects with two singleton dimensions should be rare and optimizing
    # that case complicates the code appreciably, so we largely ignore that case's
    # performance below.
    #
    # We first divide the cases into two groups: those in which neither input argument
    # expands vertically, and those in which at least one argument expands vertically.
    #
    # NOTE: Placing the loops over columns outside the conditional chain segregating
    # argument shape combinations eliminates some code replication but unfortunately
    # hurts performance appreciably in some cases.
    #
    # Cases without vertical expansion
    Ck = 1
    fswapped = (y, x) -> f(x, y)
    if numrows(A) == numrows(B) == numrows(C) && _scalesrows(f, C, A, B)
        Ck = _broadcast_scalerows!(f, C, A, B, spaceC)
    elseif numrows(A) == numrows(B) == numrows(C) && _scalesrows(fswapped, C, B, A)
        Ck = _broadcast_scalerows!(fswapped, C, B, A, spaceC)
    elseif numrows(A) == numrows(B) == numrows(C)
        @inbounds for j in columns(C)
            setcolptr!(C, j, Ck)
            Ak, stopAk = numcols(A) == 1 ? (colstartind(A, 1), colboundind(A, 1)) : (colstartind(A, j), colboundind(A, j))
            Bk, stopBk = numcols(B) == 1 ? (colstartind(B, 1), colboundind(B, 1)) : (colstartind(B, j), colboundind(B, j))
            # Restructuring this k/stopk code to avoid unnecessary colptr retrievals does
            # not improve performance signicantly. Leave in this less complex form.
            Ai = Ak < stopAk ? W(storedinds(A)[Ak]) : rowsentinelA
            Bi = Bk < stopBk ? W(storedinds(B)[Bk]) : rowsentinelB
            while true
                if Ai != Bi
                    if Ai < Bi
                        Cx, Ci = f(storedvals(A)[Ak], zero(eltype(B))), Ai
                        Ak += oneunit(Ak); Ai = Ak < stopAk ? W(storedinds(A)[Ak]) : rowsentinelA
                    else # Ai > Bi
                        Cx, Ci = f(zero(eltype(A)), storedvals(B)[Bk]), Bi
                        Bk += oneunit(Bk); Bi = Bk < stopBk ? W(storedinds(B)[Bk]) : rowsentinelB
                    end
                elseif #= Ai == Bi && =# Ai == rowsentinelA
                    break # column complete
                else #= Ai == Bi != rowsentinel =#
                    Cx, Ci = f(storedvals(A)[Ak], storedvals(B)[Bk]), Ai
                    Ak += oneunit(Ak); Ai = Ak < stopAk ? W(storedinds(A)[Ak]) : rowsentinelA
                    Bk += oneunit(Bk); Bi = Bk < stopBk ? W(storedinds(B)[Bk]) : rowsentinelB
                end
                # NOTE: The ordering of the conditional chain above impacts which matrices
                # this method perform best for. In contrast to the map situation (arguments
                # have same shape, and likely same or similar stored entry pattern), where
                # the Ai == Bi and termination cases are equally or more likely than the
                # Ai < Bi and Bi < Ai cases, in the broadcast situation (arguments have
                # different shape, and likely largely disjoint expanded stored entry
                # pattern) the Ai < Bi and Bi < Ai cases are equally or more likely than the
                # Ai == Bi and termination cases. Hence the ordering of the conditional
                # chain above differs from that in the corresponding map code.
                if _isnotzero(Cx)
                    Ck > spaceC && (spaceC = _growstorage!(C, spaceC, Ck, j, _unchecked_maxnnzbcres(size(C), A, B)))
                    storedinds(C)[Ck] = Ci
                    storedvals(C)[Ck] = Cx
                    Ck += 1
                end
            end
        end
    # Cases with vertical expansion
    elseif numrows(A) == numrows(B) == 1 # && numrows(C) != 1, vertically expand both A and B
        @inbounds for j in columns(C)
            setcolptr!(C, j, Ck)
            Ak, stopAk = numcols(A) == 1 ? (colstartind(A, 1), colboundind(A, 1)) : (colstartind(A, j), colboundind(A, j))
            Bk, stopBk = numcols(B) == 1 ? (colstartind(B, 1), colboundind(B, 1)) : (colstartind(B, j), colboundind(B, j))
            Ax = Ak < stopAk ? storedvals(A)[Ak] : zero(eltype(A))
            Bx = Bk < stopBk ? storedvals(B)[Bk] : zero(eltype(B))
            Cx = f(Ax, Bx)
            if _isnotzero(Cx)
                for Ci in 1:numrows(C)
                    Ck > spaceC && (spaceC = _growstorage!(C, spaceC, Ck, j, _unchecked_maxnnzbcres(size(C), A, B)))
                    storedinds(C)[Ck] = Ci
                    storedvals(C)[Ck] = Cx
                    Ck += 1
                end
            end
        end
    elseif numrows(A) == 1 # && numrows(B) == numrows(C) != 1 , vertically expand only A
        @inbounds for j in columns(C)
            setcolptr!(C, j, Ck)
            Ak, stopAk = numcols(A) == 1 ? (colstartind(A, 1), colboundind(A, 1)) : (colstartind(A, j), colboundind(A, j))
            Bk, stopBk = numcols(B) == 1 ? (colstartind(B, 1), colboundind(B, 1)) : (colstartind(B, j), colboundind(B, j))
            Ax = Ak < stopAk ? storedvals(A)[Ak] : zero(eltype(A))
            fvAzB = f(Ax, zero(eltype(B)))
            if _iszero(fvAzB)
                # either A's jth column is empty, or A's jth column contains a nonzero value
                # Ax but f(Ax, zero(eltype(B))) is nonetheless zero, so we can scan through
                # B's jth column without storing every entry in C's jth column
                while Bk < stopBk
                    Cx = f(Ax, storedvals(B)[Bk])
                    if _isnotzero(Cx)
                        Ck > spaceC && (spaceC = _growstorage!(C, spaceC, Ck, j, _unchecked_maxnnzbcres(size(C), A, B)))
                        storedinds(C)[Ck] = storedinds(B)[Bk]
                        storedvals(C)[Ck] = Cx
                        Ck += 1
                    end
                    Bk += oneunit(Bk)
                end
            else
                # A's jth column is nonempty and f(Ax, zero(eltype(B))) is not zero, so
                # we must store (likely) every entry in C's jth column
                Bi = Bk < stopBk ? W(storedinds(B)[Bk]) : rowsentinelB
                for Ci in 1:numrows(C)
                    if Bi == Ci
                        Cx = f(Ax, storedvals(B)[Bk])
                        Bk += oneunit(Bk); Bi = Bk < stopBk ? W(storedinds(B)[Bk]) : rowsentinelB
                    else
                        Cx = fvAzB
                    end
                    if _isnotzero(Cx)
                        Ck > spaceC && (spaceC = _growstorage!(C, spaceC, Ck, j, _unchecked_maxnnzbcres(size(C), A, B)))
                        storedinds(C)[Ck] = Ci
                        storedvals(C)[Ck] = Cx
                        Ck += 1
                    end
                end
            end
        end
    else # numrows(B) == 1 && numrows(A) == numrows(C) != 1, vertically expand only B
        @inbounds for j in columns(C)
            setcolptr!(C, j, Ck)
            Ak, stopAk = numcols(A) == 1 ? (colstartind(A, 1), colboundind(A, 1)) : (colstartind(A, j), colboundind(A, j))
            Bk, stopBk = numcols(B) == 1 ? (colstartind(B, 1), colboundind(B, 1)) : (colstartind(B, j), colboundind(B, j))
            Bx = Bk < stopBk ? storedvals(B)[Bk] : zero(eltype(B))
            fzAvB = f(zero(eltype(A)), Bx)
            if _iszero(fzAvB)
                # either B's jth column is empty, or B's jth column contains a nonzero value
                # Bx but f(zero(eltype(A)), Bx) is nonetheless zero, so we can scan through
                # A's jth column without storing every entry in C's jth column
                while Ak < stopAk
                    Cx = f(storedvals(A)[Ak], Bx)
                    if _isnotzero(Cx)
                        Ck > spaceC && (spaceC = _growstorage!(C, spaceC, Ck, j, _unchecked_maxnnzbcres(size(C), A, B)))
                        storedinds(C)[Ck] = storedinds(A)[Ak]
                        storedvals(C)[Ck] = Cx
                        Ck += 1
                    end
                    Ak += oneunit(Ak)
                end
            else
                # B's jth column is nonempty and f(zero(eltype(A)), Bx) is not zero, so
                # we must store (likely) every entry in C's jth column
                Ai = Ak < stopAk ? W(storedinds(A)[Ak]) : rowsentinelA
                for Ci in 1:numrows(C)
                    if Ai == Ci
                        Cx = f(storedvals(A)[Ak], Bx)
                        Ak += oneunit(Ak); Ai = Ak < stopAk ? W(storedinds(A)[Ak]) : rowsentinelA
                    else
                        Cx = fzAvB
                    end
                    if _isnotzero(Cx)
                        Ck > spaceC && (spaceC = _growstorage!(C, spaceC, Ck, j, _unchecked_maxnnzbcres(size(C), A, B)))
                        storedinds(C)[Ck] = Ci
                        storedvals(C)[Ck] = Cx
                        Ck += 1
                    end
                end
            end
        end
    end
    @inbounds setcolptr!(C, numcols(C) + 1, Ck)
    trimstorage!(C, Ck - 1)
    return _checkbuffers(C)
end
function _broadcast_notzeropres!(f::Tf, fillvalue, C::Union{SparseVecOrMat,VecOrMat}, A::SparseVecOrMat, B::SparseVecOrMat) where Tf
    isempty(C) && return _finishempty!(C)
    # For information on this code, see comments in similar code in _broadcast_zeropres! above
    # Build dense matrix structure in C, expanding storage if necessary
    _densestructure!(C)
    if numrows(A) == numrows(B) == numrows(C) && _isrowscaling(C, A, B)
        return _checkbuffers(_fillscaledrows!(f, fillvalue, C, A, B))
    elseif numrows(A) == numrows(B) == numrows(C) && _isrowscaling(C, B, A)
        return _checkbuffers(_fillscaledrows!((y, x) -> f(x, y), fillvalue, C, B, A))
    end
    # Populate values
    fill!(storedvals(C), fillvalue)
    W = promote_type(Int, _promote_indtype(A, B))
    rowsentinelA = W(numrows(C)) + one(W)
    rowsentinelB = W(numrows(C)) + one(W)
    # Cases without vertical expansion
    if numrows(A) == numrows(B) == numrows(C)
        @inbounds for (j, jo) in zip(columns(C), _densecoloffsets(C))
            Ak, stopAk = numcols(A) == 1 ? (colstartind(A, 1), colboundind(A, 1)) : (colstartind(A, j), colboundind(A, j))
            Bk, stopBk = numcols(B) == 1 ? (colstartind(B, 1), colboundind(B, 1)) : (colstartind(B, j), colboundind(B, j))
            Ai = Ak < stopAk ? W(storedinds(A)[Ak]) : rowsentinelA
            Bi = Bk < stopBk ? W(storedinds(B)[Bk]) : rowsentinelB
            while true
                if Ai < Bi
                    Cx, Ci = f(storedvals(A)[Ak], zero(eltype(B))), Ai
                    Ak += oneunit(Ak); Ai = Ak < stopAk ? W(storedinds(A)[Ak]) : rowsentinelA
                elseif Ai > Bi
                    Cx, Ci = f(zero(eltype(A)), storedvals(B)[Bk]), Bi
                    Bk += oneunit(Bk); Bi = Bk < stopBk ? W(storedinds(B)[Bk]) : rowsentinelB
                elseif #= Ai == Bi && =# Ai == rowsentinelA
                    break # column complete
                else #= Ai == Bi != rowsentinel =#
                    Cx, Ci = f(storedvals(A)[Ak], storedvals(B)[Bk]), Ai
                    Ak += oneunit(Ak); Ai = Ak < stopAk ? W(storedinds(A)[Ak]) : rowsentinelA
                    Bk += oneunit(Bk); Bi = Bk < stopBk ? W(storedinds(B)[Bk]) : rowsentinelB
                end
                Cx !== fillvalue && (storedvals(C)[jo + Ci] = Cx)
            end
        end
    # Cases with vertical expansion
    elseif numrows(A) == numrows(B) == 1 # && numrows(C) != 1, vertically expand both A and B
        @inbounds for (j, jo) in zip(columns(C), _densecoloffsets(C))
            Ak, stopAk = numcols(A) == 1 ? (colstartind(A, 1), colboundind(A, 1)) : (colstartind(A, j), colboundind(A, j))
            Bk, stopBk = numcols(B) == 1 ? (colstartind(B, 1), colboundind(B, 1)) : (colstartind(B, j), colboundind(B, j))
            Ax = Ak < stopAk ? storedvals(A)[Ak] : zero(eltype(A))
            Bx = Bk < stopBk ? storedvals(B)[Bk] : zero(eltype(B))
            Cx = f(Ax, Bx)
            if Cx !== fillvalue
                for Ck::Int in (jo + 1):(jo + numrows(C))
                    storedvals(C)[Ck] = Cx
                end
            end
        end
    elseif numrows(A) == 1 # && numrows(B) == numrows(C) != 1, vertically expand only A
        @inbounds for (j, jo) in zip(columns(C), _densecoloffsets(C))
            Ak, stopAk = numcols(A) == 1 ? (colstartind(A, 1), colboundind(A, 1)) : (colstartind(A, j), colboundind(A, j))
            Bk, stopBk = numcols(B) == 1 ? (colstartind(B, 1), colboundind(B, 1)) : (colstartind(B, j), colboundind(B, j))
            Ax = Ak < stopAk ? storedvals(A)[Ak] : zero(eltype(A))
            fvAzB = f(Ax, zero(eltype(B)))
            if fvAzB === fillvalue
                while Bk < stopBk
                    Cx = f(Ax, storedvals(B)[Bk])
                    Cx !== fillvalue && (storedvals(C)[jo + storedinds(B)[Bk]] = Cx)
                    Bk += oneunit(Bk)
                end
            else
                Bi = Bk < stopBk ? W(storedinds(B)[Bk]) : rowsentinelB
                for Ci in 1:numrows(C)
                    if Bi == Ci
                        Cx = f(Ax, storedvals(B)[Bk])
                        Bk += oneunit(Bk); Bi = Bk < stopBk ? W(storedinds(B)[Bk]) : rowsentinelB
                    else
                        Cx = fvAzB
                    end
                    Cx !== fillvalue && (storedvals(C)[jo + Ci] = Cx)
                end
            end
        end
    else # numrows(B) == 1 && numrows(A) == numrows(C) != 1, vertically expand only B
        @inbounds for (j, jo) in zip(columns(C), _densecoloffsets(C))
            Ak, stopAk = numcols(A) == 1 ? (colstartind(A, 1), colboundind(A, 1)) : (colstartind(A, j), colboundind(A, j))
            Bk, stopBk = numcols(B) == 1 ? (colstartind(B, 1), colboundind(B, 1)) : (colstartind(B, j), colboundind(B, j))
            Bx = Bk < stopBk ? storedvals(B)[Bk] : zero(eltype(B))
            fzAvB = f(zero(eltype(A)), Bx)
            if fzAvB === fillvalue
                while Ak < stopAk
                    Cx = f(storedvals(A)[Ak], Bx)
                    Cx !== fillvalue && (storedvals(C)[jo + storedinds(A)[Ak]] = Cx)
                    Ak += oneunit(Ak)
                end
            else
                Ai = Ak < stopAk ? W(storedinds(A)[Ak]) : rowsentinelA
                for Ci in 1:numrows(C)
                    if Ai == Ci
                        Cx = f(storedvals(A)[Ak], Bx)
                        Ak += oneunit(Ak); Ai = Ak < stopAk ? W(storedinds(A)[Ak]) : rowsentinelA
                    else
                        Cx = fzAvB
                    end
                    Cx !== fillvalue && (storedvals(C)[jo + Ci] = Cx)
                end
            end
        end
    end
    return _checkbuffers(C)
end
# Row scaling, e.g. `v .* A` or `A ./ v`: `v` is one fully stored column, so its row `i` is its
# `i`th stored entry, and `f` maps a structural zero of `A` to zero against the entry of `v`
# in every row where `A` has one. C then has (at most) A's pattern, and scanning A's stored
# entries replaces merging `v` against every column of `A`, which is O(m * n).
_isrowscaling(C, A, v) = numcols(v) == 1 != numcols(C) && numcols(A) == numcols(C) && nnz(v) == numrows(C)
function _scalesrows(f::Tf, C, A, v) where Tf
    _isrowscaling(C, A, v) || return false
    # Probe only the rows where `A` has a structural zero: for a row stored in full the
    # merge never evaluates `f(0, v[i])`, which may throw, e.g. `sqrt.(A .- v)`, nor
    # `zero(eltype(A))`, which does not exist for `Any`.
    nstoredinrow = zeros(Int, numrows(C))
    @inbounds for j in columns(C), Ak in colstartind(A, j):(colboundind(A, j) - 1)
        nstoredinrow[storedinds(A)[Ak]] += 1
    end
    voffset = colstartind(v, 1) - 1
    @inbounds for i in 1:numrows(C)
        nstoredinrow[i] == numcols(C) && continue
        _iszero(f(zero(eltype(A)), storedvals(v)[voffset + i])) || return false
    end
    return true
end
function _broadcast_scalerows!(f::Tf, C, A, v, spaceC::Int) where Tf
    voffset = colstartind(v, 1) - 1
    Ck = 1
    @inbounds for j in columns(C)
        setcolptr!(C, j, Ck)
        for Ak in colstartind(A, j):(colboundind(A, j) - 1)
            Ai = storedinds(A)[Ak]
            Cx = f(storedvals(A)[Ak], storedvals(v)[voffset + Ai])
            if _isnotzero(Cx)
                Ck > spaceC && (spaceC = _growstorage!(C, spaceC, Ck, j, _unchecked_maxnnzbcres(size(C), A, v)))
                storedinds(C)[Ck] = Ai
                storedvals(C)[Ck] = Cx
                Ck += 1
            end
        end
    end
    return Ck
end
# Row scaling into a filled C: an entry where `A` has a structural zero is `f(0, v[i])` in
# every column, so that value is computed once per row and copied, and only the stored
# entries of `A` are merged with `v`. A row that `A` stores in full never takes it, so it is
# not computed there, as the merge does not compute it.
function _fillscaledrows!(f::Tf, fillvalue, C, A, v) where Tf
    m = numrows(C)
    voffset = colstartind(v, 1) - 1
    nstoredinrow = zeros(Int, m)
    @inbounds for j in columns(C), Ak in colstartind(A, j):(colboundind(A, j) - 1)
        nstoredinrow[storedinds(A)[Ak]] += 1
    end
    atzero = fill!(similar(storedvals(C), m), fillvalue)
    @inbounds for i in 1:m
        nstoredinrow[i] == numcols(C) || (atzero[i] = f(zero(eltype(A)), storedvals(v)[voffset + i]))
    end
    @inbounds for (j, jo) in zip(columns(C), _densecoloffsets(C))
        copyto!(storedvals(C), jo + 1, atzero, 1, m)
        for Ak in colstartind(A, j):(colboundind(A, j) - 1)
            Ai = storedinds(A)[Ak]
            storedvals(C)[jo + Ai] = f(storedvals(A)[Ak], storedvals(v)[voffset + Ai])
        end
    end
    return C
end
_finishempty!(C::AbstractCompressedVector) = C
_finishempty!(C::VecOrMat) = C
_finishempty!(C::AbstractSparseMatrixCSC) = (fill!(getcolptr(C), 1); C)

# special case - vector outer product
_copy(f::typeof(*), x::SparseVectorOrView, y::AdjOrTransSparseVectorOrView) =
    _outerkeepszeros(x, y) ? _outer(x, y) : _copy(f, _sparsifystructured(x), _sparsifystructured(y))
# `_outer` multiplies stored entries with stored entries alone, which gives the product when
# every stored entry times a zero is a zero. An `Inf` or a `NaN` times a zero is not.
function _outerkeepszeros(x, y)
    zx, zy, op = _densezero(x), _densezero(y), wrapperop(y)
    return all(v -> _iszero(v * zy), nonzeros(x)) && all(v -> _iszero(zx * op(v)), nonzeros(parent(y)))
end
@inline _outer(x::SparseVectorOrView, y::Adjoint) = return _outer(conj, x, parent(y))
@inline _outer(x::SparseVectorOrView, y::Transpose) = return _outer(identity, x, parent(y))
function _outer(trans::Tf, x, y) where Tf
    nx = length(x)
    ny = length(y)
    rowvalx = nonzeroinds(x)
    rowvaly = nonzeroinds(y)
    nzvalsx = nonzeros(x)
    nzvalsy = nonzeros(y)
    nnzx = length(nzvalsx)
    nnzy = length(nzvalsy)

    nnzC = nnzx * nnzy
    Tv = typeof(oneunit(eltype(x)) * oneunit(eltype(y)))
    Ti = promote_type(indtype(x), indtype(y))
    colptrC = zeros(Ti, ny + 1)
    rowvalC = Vector{Ti}(undef, nnzC)
    nzvalsC = Vector{Tv}(undef, nnzC)

    idx = 0
    @inbounds colptrC[1] = 1
    @inbounds for jj = 1:nnzy
        yval = nzvalsy[jj]
        if iszero(yval)
            nnzC -= nnzx
            continue
        end
        col = rowvaly[jj]
        yval = trans(yval)

        for ii = 1:nnzx
            xval = nzvalsx[ii]
            if iszero(xval)
                nnzC -= 1
                continue
            end
            idx += 1
            colptrC[col+1] += 1
            rowvalC[idx] = rowvalx[ii]
            nzvalsC[idx] = xval * yval
        end
    end
    cumsum!(colptrC, colptrC)
    resize!(rowvalC, nnzC)
    resize!(nzvalsC, nnzC)

    return SparseMatrixCSC(nx, ny, colptrC, rowvalC, nzvalsC)
end

# (9) _broadcast_zeropres!/_broadcast_notzeropres! for more than two (input) sparse vectors/matrices
function _broadcast_zeropres!(f::Tf, C::SparseVecOrMat, As::Vararg{SparseVecOrMat,N}) where {Tf,N}
    isempty(C) && return _finishempty!(C)
    spaceC::Int = length(getnzval(C))
    expandsverts = _expandsvert_all(C, As)
    expandshorzs = _expandshorz_all(C, As)
    W = promote_type(Int, _promote_indtype(As...))
    rowsentinel = W(numrows(C)) + one(W)
    Ck = 1
    @inbounds for j in columns(C)
        setcolptr!(C, j, Ck)
        ks = _startindforbccol_all(j, expandshorzs, As)
        stopks = _stopindforbccol_all(j, expandshorzs, As)
        # Neither fusing ks and stopks construction, nor restructuring them to avoid repeated
        # colptr lookups, improves performance significantly. So keep the less complex approach here.
        isemptys = _isemptycol_all(ks, stopks)
        defargs = _defargforcol_all(j, isemptys, expandsverts, ks, As)
        rows = _initrowforcol_all(j, rowsentinel, isemptys, expandsverts, ks, As)
        defaultCx = f(defargs...)
        activerow = min(rows...)
        if _iszero(defaultCx) # zero-preserving column scan
            while activerow < rowsentinel
                args, ks, rows = _fusedupdatebc_all(rowsentinel, activerow, rows, defargs, ks, stopks, As)
                Cx = f(args...)
                if _isnotzero(Cx)
                    Ck > spaceC && (spaceC = _growstorage!(C, spaceC, Ck, j, _unchecked_maxnnzbcres(size(C), As)))
                    storedinds(C)[Ck] = activerow
                    storedvals(C)[Ck] = Cx
                    Ck += 1
                end
                activerow = min(rows...)
            end
        else # zero-non-preserving column scan
            for Ci in 1:numrows(C)
                if Ci == activerow
                    args, ks, rows = _fusedupdatebc_all(rowsentinel, activerow, rows, defargs, ks, stopks, As)
                    Cx = f(args...)
                    activerow = min(rows...)
                else
                    Cx = defaultCx
                end
                if _isnotzero(Cx)
                    Ck > spaceC && (spaceC = _growstorage!(C, spaceC, Ck, j, _unchecked_maxnnzbcres(size(C), As)))
                    storedinds(C)[Ck] = Ci
                    storedvals(C)[Ck] = Cx
                    Ck += 1
                end
            end
        end
    end
    @inbounds setcolptr!(C, numcols(C) + 1, Ck)
    trimstorage!(C, Ck - 1)
    return _checkbuffers(C)
end
function _broadcast_notzeropres!(f::Tf, fillvalue, C::Union{SparseVecOrMat,VecOrMat}, As::Vararg{SparseVecOrMat,N}) where {Tf,N}
    isempty(C) && return _finishempty!(C)
    # Build dense matrix structure in C, expanding storage if necessary
    _densestructure!(C)
    # Populate values
    fill!(storedvals(C), fillvalue)
    expandsverts = _expandsvert_all(C, As)
    expandshorzs = _expandshorz_all(C, As)
    W = promote_type(Int, _promote_indtype(As...))
    rowsentinel = W(numrows(C)) + one(W)
    @inbounds for (j, jo) in zip(columns(C), _densecoloffsets(C))
        ks = _startindforbccol_all(j, expandshorzs, As)
        stopks = _stopindforbccol_all(j, expandshorzs, As)
        # Neither fusing ks and stopks construction, nor restructuring them to avoid repeated
        # colptr lookups, improves performance significantly. So keep the less complex approach here.
        isemptys = _isemptycol_all(ks, stopks)
        defargs = _defargforcol_all(j, isemptys, expandsverts, ks, As)
        rows = _initrowforcol_all(j, rowsentinel, isemptys, expandsverts, ks, As)
        defaultCx = f(defargs...)
        activerow = min(rows...)
        if defaultCx === fillvalue # fillvalue-preserving column scan
            while activerow < rowsentinel
                args, ks, rows = _fusedupdatebc_all(rowsentinel, activerow, rows, defargs, ks, stopks, As)
                Cx = f(args...)
                Cx !== fillvalue && (storedvals(C)[jo + activerow] = Cx)
                activerow = min(rows...)
            end
        else # fillvalue-non-preserving column scan
            for Ci in 1:numrows(C)
                if Ci == activerow
                    args, ks, rows = _fusedupdatebc_all(rowsentinel, activerow, rows, defargs, ks, stopks, As)
                    Cx = f(args...)
                    activerow = min(rows...)
                else
                    Cx = defaultCx
                end
                Cx !== fillvalue && (storedvals(C)[jo + Ci] = Cx)
            end
        end
    end
    return _checkbuffers(C)
end

# helper method for broadcast/broadcast! methods just above
@inline _expandsvert(C, A) = numrows(A) != numrows(C)
@inline _expandsvert_all(C, ::Tuple{}) = ()
@inline _expandsvert_all(C, As) = (_expandsvert(C, first(As)), _expandsvert_all(C, tail(As))...)
@inline _expandshorz(C, A) = numcols(A) != numcols(C)
@inline _expandshorz_all(C, ::Tuple{}) = ()
@inline _expandshorz_all(C, As) = (_expandshorz(C, first(As)), _expandshorz_all(C, tail(As))...)
@inline _startindforbccol(j, expandshorz, A) = expandshorz ? colstartind(A, 1) : colstartind(A, j)
@inline _startindforbccol_all(j, ::Tuple{}, ::Tuple{}) = ()
@inline _startindforbccol_all(j, expandshorzs, As) = (
    _startindforbccol(j, first(expandshorzs), first(As)),
    _startindforbccol_all(j, tail(expandshorzs), tail(As))...)
@inline _stopindforbccol(j, expandshorz, A) = expandshorz ? colboundind(A, 1) : colboundind(A, j)
@inline _stopindforbccol_all(j, ::Tuple{}, ::Tuple{}) = ()
@inline _stopindforbccol_all(j, expandshorzs, As) = (
    _stopindforbccol(j, first(expandshorzs), first(As)),
    _stopindforbccol_all(j, tail(expandshorzs), tail(As))...)
@inline _isemptycol(k, stopk) = k == stopk
@inline _isemptycol_all(::Tuple{}, ::Tuple{}) = ()
@inline _isemptycol_all(ks, stopks) = (
    _isemptycol(first(ks), first(stopks)),
    _isemptycol_all(tail(ks), tail(stopks))...)
@inline _initrowforcol(j, rowsentinel, isempty, expandsvert, k, A) =
    expandsvert || isempty ? rowsentinel : oftype(rowsentinel, storedinds(A)[k])
@inline _initrowforcol_all(j, rowsentinel, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}) = ()
@inline _initrowforcol_all(j, rowsentinel, isemptys, expandsverts, ks, As) = (
    _initrowforcol(j, rowsentinel, first(isemptys), first(expandsverts), first(ks), first(As)),
    _initrowforcol_all(j, rowsentinel, tail(isemptys), tail(expandsverts), tail(ks), tail(As))...)
@inline _defargforcol(j, isempty, expandsvert, k, A) =
    expandsvert && !isempty ? storedvals(A)[k] : zero(eltype(A))
@inline _defargforcol_all(j, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}) = ()
@inline _defargforcol_all(j, isemptys, expandsverts, ks, As) = (
    _defargforcol(j, first(isemptys), first(expandsverts), first(ks), first(As)),
    _defargforcol_all(j, tail(isemptys), tail(expandsverts), tail(ks), tail(As))...)
@inline function _fusedupdatebc(rowsentinel, activerow, row, defarg, k, stopk, A)
    # returns (val, nextk, nextrow)
    if row == activerow
        nextk = k + oneunit(k)
        (storedvals(A)[k], nextk, (nextk < stopk ? oftype(rowsentinel, storedinds(A)[nextk]) : rowsentinel))
    else
        (defarg, k, row)
    end
end
@inline _fusedupdatebc_all(rowsent, activerow, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}) = ((#=vals=#), (#=nextks=#), (#=nextrows=#))
@inline function _fusedupdatebc_all(rowsentinel, activerow, rows, defargs, ks, stopks, As)
    val, nextk, nextrow = _fusedupdatebc(rowsentinel, activerow, first(rows), first(defargs), first(ks), first(stopks), first(As))
    vals, nextks, nextrows = _fusedupdatebc_all(rowsentinel, activerow, tail(rows), tail(defargs), tail(ks), tail(stopks), tail(As))
    return ((val, vals...), (nextk, nextks...), (nextrow, nextrows...))
end


# (10) broadcast over combinations of broadcast scalars and sparse vectors/matrices

# broadcast entry points for combinations of sparse arrays and other (scalar) types
@inline function copy(bc::Broadcasted{<:SparseVecOrMatStyle})
    _isdensesum(bc) && return _densesum(bc)
    bcf = flatten(bc)
    _asksthezeros(bc) && _fillszeros(bcf.f, bcf.args...) && return _densenonzero(bc, bcf.f, bcf.args...)
    return _copy(bcf.f, bcf.args...)
end

_copy(f, args::AbstractCompressedVector...) = _shapecheckbc(f, args...)
_copy(f, args::AbstractSparseMatrixCSC...) = _shapecheckbc(f, args...)
_copy(f, args::SparseVecOrMat...) = _diffshape_broadcast(f, args...)
# Otherwise, we incorporate scalars into the function and re-dispatch
function _copy(f, args...)
    parevalf, passedargstup = capturescalars(f, args)
    return _copy(parevalf, passedargstup...)
end
_copy(f) = throw(MethodError(_copy, (f,)))  # avoid method ambiguity

function _shapecheckbc(f, args...)
    _aresameshape(args...) ? _noshapecheck_map(f, args...) : _diffshape_broadcast(f, args...)
end


@inline function copyto!(dest::SparseVecOrMat, bc::Broadcasted{<:SparseVecOrMatStyle})
    if bc.f === identity && bc isa SpBroadcasted1 && Base.axes(dest) == (A = bc.args[1]; Base.axes(A))
        return copyto!(dest, A)
    end
    bcf = flatten(bc)
    As = map(arg->_unaliasarg(dest, arg), bcf.args)
    return _copyto!(bcf.f, dest, As...)
end

@inline function _copyto!(f, dest, As::SparseVecOrMat...)
    _aresameshape(dest, As...) && return _noshapecheck_map!(f, dest, As...)
    Base.Broadcast.check_broadcast_axes(axes(dest), As...)
    _is_fixed(dest) && return _copyto_fixed_broadcast!(f, dest, As...)
    # Avoid calculating f(zero) unless necessary as it may fail.
    all(_haszeros, As) || return _guardpattern(_broadcast_zeropres!, f, dest, As...)
    fofzeros = f(_zeros_eltypes(As...)...)
    if _iszeroresult(fofzeros)
        return _guardpattern(_broadcast_zeropres!, f, dest, As...)
    else
        return _guardfill(_broadcast_notzeropres!, f, fofzeros, dest, As...)
    end
end

# A fixed `dest` whose pattern the kernels cannot write as they go gets the result from a
# writable array of its shape through `_copyto_fixed!`, which checks the pattern and the
# values before it writes. Every nonzero of the result must lie in the pattern of `dest`,
# whose other entries become zero.
function _copyto_fixed_broadcast!(f::Tf, dest::SparseVecOrMat, As::Vararg{SparseVecOrMat,N}) where {Tf,N}
    T = Base.promote_typejoin_union(Base.promote_op(f, map(eltype, As)...))
    tmp = _allocres(size(dest), indtype(dest), T, Int(min(widelength(dest), _sumnnzs(As...))))
    return _copyto_fixed!(dest, _copyto!(f, tmp, As...))
end

@inline function _copyto!(f, dest, args...)
    # args contains nothing but SparseVecOrMat and scalars
    # See below for capturescalars
    parevalf, passedsrcargstup = capturescalars(f, args)
    _copyto!(parevalf, dest, passedsrcargstup...)
end

# capturescalars takes a function (f) and a tuple of mixed sparse vectors/matrices and
# broadcast scalar arguments (mixedargs), and returns a function (parevalf, i.e. partially
# evaluated f) and a reduced argument tuple (passedargstup) containing only the sparse
# vectors/matrices in mixedargs in their original order, and such that the result of
# broadcast(parevalf, passedargstup...) is broadcast(f, mixedargs...)
@inline function capturescalars(f, mixedargs)
    let (passedsrcargstup, makeargs) = _capturescalars(mixedargs...)
        parevalf = (passed...) -> f(makeargs(passed...)...)
        return (parevalf, passedsrcargstup)
    end
end
nonscalararg(::SparseVecOrMat) = true
nonscalararg(::Any) = false
scalarwrappedarg(::Union{AbstractArray{<:Any,0},Ref}) = true
scalarwrappedarg(::Any) = false

@inline function _capturescalars()
    return (), () -> ()
end
@inline function _capturescalars(arg, mixedargs...)
    let (rest, f) = _capturescalars(mixedargs...)
        if nonscalararg(arg)
            return (arg, rest...), @inline function(head, tail...)
                (head, f(tail...)...)
            end # pass-through to broadcast
        elseif scalarwrappedarg(arg)
            return rest, @inline function(tail...)
                (arg[], f(tail...)...)
            end # unwrap and add back scalararg after (in makeargs)
        else
            return rest, @inline function(tail...)
                (arg, f(tail...)...)
            end # add back scalararg after (in makeargs)
        end
    end
end
# A `Type{T}` read back out of its `Ref` is only a `DataType` to inference, so take it from
# the static parameter, which keeps `f(T, x)` inferable however many types are passed.
@inline function _capturescalars(::Ref{Type{T}}, mixedargs...) where {T}
    let (rest, f) = _capturescalars(mixedargs...)
        return rest, @inline function(tail...)
            (T, f(tail...)...)
        end
    end
end
@inline _capturescalars(::Ref{Type{T}}) where {T} = (), () -> (T,)
@inline function _capturescalars(arg) # this definition is just an optimization (to bottom out the recursion slightly sooner)
    if nonscalararg(arg)
        return (arg,), (head,) -> (head,) # pass-through
    elseif scalarwrappedarg(arg)
        return (), () -> (arg[],) # unwrap
    else
        return (), () -> (arg,) # add scalararg
    end
end

# NOTE: The following two method definitions work around #19096.
broadcast(f::Tf, ::Type{T}, A::AbstractSparseMatrixCSC) where {Tf,T} = broadcast(y -> f(T, y), A)
broadcast(f::Tf, A::AbstractSparseMatrixCSC, ::Type{T}) where {Tf,T} = broadcast(x -> f(x, T), A)


# (11) broadcast[!] over combinations of scalars, sparse vectors/matrices, structured matrices,
# and one- and two-dimensional Arrays (via promotion of structured matrices and Arrays)
#
# for combinations involving only scalars, sparse arrays, structured matrices, and dense
# vectors/matrices, promote all structured matrices and dense vectors/matrices to sparse
# and rebroadcast. otherwise, divert to generic AbstractArray broadcast code.
#
# A sum is the exception: a broadcast made only of `+` and `-` calls that has a scalar or a
# dense vector or matrix among its arguments is dense, as `+` and `-` of a sparse and a dense
# array are. The choice is made from the types alone, so the result type stays inferable.
#
# A broadcast over sparse arrays and banded structured matrices alone is dense when the
# function is nonzero where every argument is zero, as in `cos.(A)`: no entry of that result is
# a structural zero. That is a property of a value, so the result type is inferable only when
# the compiler can evaluate the function at the zeros, which it does for the machine number
# types. It cannot when the function depends on a value known only when it runs, so those
# broadcasts are not asked and keep to the sparse result, whose type is inferable: one with a
# scalar argument, and one of a function that carries a value, a closure over a variable or
# a callable object with fields. Nor is a broadcast made only of `+`, `-` and `*` calls,
# which is sparse, and inferable, for every element type.

function copy(bc::Broadcasted{PromoteToSparse})
    _isdensesum(bc) && return _densesum(bc)
    bcf = flatten(bc)
    _asksthezeros(bc) && _fillszeros(bcf.f, bcf.args...) && return _densenonzero(bc, bcf.f, bcf.args...)
    if can_skip_sparsification(bcf.f, bcf.args...)
        return _copy(bcf.f, bcf.args...)
    elseif is_supported_sparse_broadcast(bcf.args...)
        return _copy(bcf.f, map(_sparsifystructured, bcf.args)...)
    else
        return copy(convert(Broadcasted{Broadcast.DefaultArrayStyle{length(axes(bc))}}, bc))
    end
end

@inline function copyto!(dest::SparseVecOrMat, bc::Broadcasted{PromoteToSparse})
    bcf = flatten(bc)
    if is_supported_sparse_broadcast(bcf.args...)
        broadcast!(bcf.f, dest, map(_sparsifystructured, bcf.args)...)
    else # e.g. a Tuple argument: re-promoting would recurse; `copy` handles the fallback
        copyto!(dest, copy(bc))
    end
end

_isdensesum(bc::Broadcasted) = _issumtree(bc) && _anydensifying(bc.args...)

# A sum of sparse arrays and scalars with a dense result, such as `A .+ 1`, skips the dense
# copy of each sparse argument. It broadcasts once with every sparse argument replaced by its
# implicit zero, which is already right wherever no stored entry reaches, then recomputes the
# entries that a stored entry reaches. The function is made of `+` and `-`, so computing an
# entry twice is harmless. The rest goes to `_densebroadcast`: sums with a dense array, where
# the copy costs little, non-`Number` elements, whose zero may be of another type, and results
# whose element type depends on the values.
function _densesum(bc::Broadcasted)
    ax = axes(bc)
    (any(isempty, ax) || !_sparseandscalars(bc)) && return _densebroadcast(bc)
    # recomputing an entry looks up every sparse argument, which costs about as much as copying
    # 32 entries, so beyond that many reached entries the dense copy is cheaper
    len = prod(map(length, ax))
    nsparse, reached = _sparsereach(len, bc.args...)
    32 * nsparse * reached <= len || return _densebroadcast(bc)
    zbc = Broadcasted{Broadcast.DefaultArrayStyle{length(ax)}}(bc.f, map(_zerosparse, bc.args), ax)
    # the zeros alone must give the element type that dense broadcast infers from all the values
    T = Broadcast.combine_eltypes(zbc.f, zbc.args)
    isconcretetype(T) && T === Broadcast.combine_eltypes(bc.f, bc.args) || return _densebroadcast(bc)
    C = copy(Broadcast.instantiate(zbc))
    return _storedentries!(C, bc, bc.args...)
end
_zerosparse(bc::Broadcasted) = Broadcasted(bc.f, map(_zerosparse, bc.args))
_zerosparse(S::SparseVecOrMat) = _densezero(S)
_zerosparse(x) = x
# the number of sparse arguments, and of the result entries their stored entries reach
_sparsereach(len) = (0, 0)
function _sparsereach(len, x, rest::Vararg{Any,N}) where {N}
    n, r = _sparsereach(len, x)
    n2, r2 = _sparsereach(len, rest...)
    return (n + n2, r + r2)
end
_sparsereach(len, x::Broadcasted) = _sparsereach(len, x.args...)
_sparsereach(len, S::SparseVecOrMat) = (1, nnz(S) * (len ÷ length(S)))
_sparsereach(len, x) = (0, 0)
_sparseandscalars(bc::Broadcasted) = all(_sparseandscalars, bc.args)
_sparseandscalars(S::SparseVecOrMat) = eltype(S) <: Number
_sparseandscalars(x::Union{AbstractArray,Tuple}) = false
_sparseandscalars(x) = true

# recompute the entries of `C` that the stored entries of the sparse arguments reach
_storedentries!(C, bc) = C
function _storedentries!(C, bc, x, rest::Vararg{Any,N}) where {N}
    _storedentries!(C, bc, x)
    return _storedentries!(C, bc, rest...)
end
_storedentries!(C, bc, x::Broadcasted) = _storedentries!(C, bc, x.args...)
_storedentries!(C, bc, x) = C
function _storedentries!(C, bc, S::AbstractCompressedVector)
    for i in nonzeroinds(S)
        _reevaluate!(C, bc, S, (Int(i),))
    end
    return C
end
function _storedentries!(C, bc, S::AbstractSparseMatrixCSC)
    rv = getrowval(S)
    for j in axes(S, 2), k in nzrange(S, j)
        _reevaluate!(C, bc, S, (Int(rv[k]), j))
    end
    return C
end
# the stored entry at `I` of `S` reaches all of `C` along the dimensions where `S` has size 1,
# and index `I[d]` along each other dimension `d`
function _reevaluate!(C, bc, S, I::Tuple{Vararg{Int}})
    ranges = ntuple(d -> size(S, d) == 1 ? UnitRange(axes(C, d)) : (I[d]:I[d]), Val(ndims(C)))
    for J in CartesianIndices(ranges)
        C[J] = bc[J]
    end
    return C
end

# The dense copy of a sparse argument of the shape and element type of the result is the
# result's own array: broadcast writes each entry after reading it, so no other is allocated.
function _densebroadcast(bc::Broadcasted)
    # an empty result reads no entry, so the sparse arguments are left as they are
    dbc = any(isempty, axes(bc)) ? bc : Broadcast.instantiate(_densifysparse(bc))
    dense = convert(Broadcasted{Broadcast.DefaultArrayStyle{length(axes(dbc))}}, dbc)
    T = Broadcast.combine_eltypes(dense.f, dense.args)
    # as `copy` would allocate it: dense broadcast gives a `BitArray` for `Bool` entries
    (isconcretetype(T) && T !== Bool && dbc !== bc) || return copy(dense)
    dest = _densecopyof(T, axes(dbc), bc.args, dbc.args)
    return dest === nothing ? copy(dense) : copyto!(dest, dense)
end
# the dense copy made of a sparse argument that can hold the result, or `nothing`
_densecopyof(::Type, ax, ::Tuple{}, ::Tuple{}) = nothing
function _densecopyof(::Type{T}, ax, args::Tuple, dargs::Tuple) where {T}
    d = _densecopyof(T, ax, first(args), first(dargs))
    return d === nothing ? _densecopyof(T, ax, tail(args), tail(dargs)) : d
end
_densecopyof(::Type{T}, ax, bc::Broadcasted, dbc::Broadcasted) where {T} = _densecopyof(T, ax, bc.args, dbc.args)
_densecopyof(::Type{T}, ax, x, d) where {T} = d !== x && d isa Array{T} && axes(d) == ax ? d : nothing

const SparseLike = Union{SparseVecOrMat,AdjOrTrans{<:Any,<:SparseVecOrMat},SparseViewOfColumns,BandedMatrix}
_fillszeros(f::F, args::Vararg{SparseLike,N}) where {F,N} = !_preserveszeros(f, args...)
_fillszeros(f, args...) = false
# A function that throws at the zeros, or an element type without a zero, is left to the
# sparse kernels, which evaluate the function there only if some entry is not stored.
function _preserveszeros(f::F, args::Vararg{Any,N}) where {F,N}
    local fofzeros
    try
        fofzeros = f(_zeros_eltypes(args...)...)
    catch
        return true
    end
    return _iszeroresult(fofzeros)
end

# The kernels that fill every entry evaluate the function once at the zeros and then where a
# stored entry reaches, and write the result into a dense array directly, so its values are
# the dense result, signed zeros included. Dense broadcast gives another array type when the
# entries are `Bool`, and may narrow the element type when it is not concrete: those results
# are left to it.
function _densenonzero(bc::Broadcasted, f::F, args::Vararg{Any,N}) where {F,N}
    T = Base.promote_typejoin_union(Base.promote_op(f, map(eltype, args)...))
    (isconcretetype(T) && T !== Bool) || return _densebroadcast(bc)
    As = map(_sparsifystructured, args)
    C = Array{T}(undef, to_shape(Base.Broadcast.combine_axes(As...)))
    isempty(C) && return C
    fofzeros = f(_zeros_eltypes(As...)...)
    return _aresameshape(As...) ? _map_notzeropres!(f, fofzeros, C, As...) :
                                  _broadcast_notzeropres!(f, fofzeros, C, As...)
end

_issumtree(bc) = _istreeof(Union{typeof(+),typeof(-)}, bc)
_isarithmetic(bc) = _istreeof(Union{typeof(+),typeof(-),typeof(*)}, bc)
_asksthezeros(bc::Broadcasted) = !_isarithmetic(bc) && _isstateless(bc)
_isstateless(bc::Broadcasted) = _carriesnovalue(bc.f) && _allstateless(bc.args...)
_isstateless(x) = true
_allstateless() = true
_allstateless(x, rest...) = _isstateless(x) && _allstateless(rest...)
_carriesnovalue(::Type) = true
_carriesnovalue(::F) where {F} = Base.issingletontype(F)
_istreeof(::Type{T}, bc::Broadcasted) where {T} = bc.f isa T && _alltreesof(T, bc.args...)
_istreeof(::Type, x) = true
_alltreesof(::Type) = true
_alltreesof(::Type{T}, x, rest...) where {T} = _istreeof(T, x) && _alltreesof(T, rest...)
# the arguments that make a sum dense: a dense vector or matrix, and a scalar, which every
# argument that is not a vector or a matrix is
_anydensifying() = false
_anydensifying(x, rest...) = _densifies(x) || _anydensifying(rest...)
_densifies(bc::Broadcasted) = _anydensifying(bc.args...)
_densifies(x::AbstractVecOrMat) = _isdenselike(x)
_densifies(x) = true

# Densifying the sparse arguments costs O(nnz) each, where generic broadcast would look up
# every entry of them by index.
_densifysparse(bc::Broadcasted) = Broadcasted(bc.f, map(_densifysparse, bc.args))
_densifysparse(S::Union{SparseVecOrMat,AdjOrTrans{<:Any,<:SparseVecOrMat}}) = Array(S)
# `Array` of a view of columns picked by a vector is the generic copy: go through the sparse one
_densifysparse(S::SparseViewOfColumns) = Array(copy(S))
_densifysparse(x) = x

_sparsifystructured(M::AbstractMatrix) = _isdenselike(M) ? _fullystored(M) : SparseMatrixCSC(M)
_sparsifystructured(V::AbstractVector) = _isdenselike(V) ? _fullystored(V) : SparseVector(V)
_sparsifystructured(S::SparseVecOrMat) = S
# stores the whole diagonal, as for the other banded types: a kernel that read a `-0.0` there
# as a structural zero would lose its sign
function _sparsifystructured(D::Diagonal)
    n = size(D, 1)
    return SparseMatrixCSC(n, n, collect(1:(n + 1)), collect(1:n), copyto!(Vector{eltype(D)}(undef, n), D.diag))
end
_sparsifystructured(S::SparseViewOfColumns) = copy(S)
_sparsifystructured(x) = x

# Dense arguments keep every entry stored, zeros included. No position of such an argument
# is structurally zero, so the kernels evaluate `f` on its actual values everywhere and
# `f(zeros...)`, which for e.g. `/` is `NaN` and would densify the result, is never needed.
_isdenselike(::Array) = true
_isdenselike(A::Union{Adjoint,Transpose,SubArray}) = _isdenselike(parent(A))
_isdenselike(x) = false

function _fullystored(A::AbstractVecOrMat)
    S = _densestructure!(spzeros(eltype(A), size(A)...))
    copyto!(getnzval(S), A)
    return S
end


# (12) map[!] over combinations of sparse and structured matrices
const SparseOrStructuredMatrix = Union{SparseMatrixCSCOrView,LinearAlgebra.StructuredMatrix}
map(f::Tf, A::SparseOrStructuredMatrix, Bs::Vararg{SparseOrStructuredMatrix,N}) where {Tf,N} =
    (_checksameshape(A, Bs...); _noshapecheck_map(f, _sparsifystructured(A), map(_sparsifystructured, Bs)...))
map!(f::Tf, C::AbstractSparseMatrixCSC, A::SparseOrStructuredMatrix, Bs::Vararg{SparseOrStructuredMatrix,N}) where {Tf,N} =
    (_checksameshape(C, A, Bs...); _noshapecheck_map!(f, C, _unaliasargs(C, _sparsifystructured(A), map(_sparsifystructured, Bs)...)...))

end
