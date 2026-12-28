# This file is a part of Julia. License is MIT: https://julialang.org/license

# converting Symmetric/Hermitian/Triangular/UpperHessenberg/SubArray of SparseMatrixCSC
# and Transpose/Adjoint of Triangular of SparseMatrixCSC to SparseMatrixCSC
for wr in (Symmetric, Hermitian, Transpose, Adjoint,
           UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular,
           UpperHessenberg, SubArray)

    @eval SparseMatrixCSC(A::$wr) = _sparsem(A)
    @eval SparseMatrixCSC{Tv}(A::$wr{Tv}) where Tv = _sparsem(A)
    @eval SparseMatrixCSC{Tv}(A::$wr) where Tv = SparseMatrixCSC{Tv}(_sparsem(A))
    @eval SparseMatrixCSC{Tv,Ti}(A::$wr) where {Tv,Ti} = SparseMatrixCSC{Tv,Ti}(_sparsem(A))
end
# a vector view converts to an `n x 1` matrix, as a sparse vector does
SparseMatrixCSC(A::SubArray{<:Any,1}) = SparseMatrixCSC(_sparsem(A))
SparseMatrixCSC{Tv}(A::SubArray{Tv,1}) where Tv = SparseMatrixCSC(_sparsem(A))

"""
    iswrsparse(::S)
    iswrsparse(::Type{S})

Returns `true` if type `S` is backed by a sparse array, and `false` otherwise.
"""
iswrsparse(::T) where T<:AbstractArray = iswrsparse(T)
iswrsparse(::Type) = false
iswrsparse(::Type{T}) where T<:AbstractSparseArray = true

"""
    depth(::Type{S})

Returns 0 for unwrapped S, and nesting depth for wrapped (nested) abstract arrays.
"""
depth(::T) where T = depth(T)
depth(::Type{T}) where T<:AbstractArray = 0

for wr in (Symmetric, Hermitian,
           LowerTriangular, UnitLowerTriangular, UpperTriangular, UnitUpperTriangular,
           UpperHessenberg, Transpose, Adjoint, SubArray,
           Diagonal, Bidiagonal, Tridiagonal, SymTridiagonal)

    pl = wr === SubArray ? :($wr{<:Any,<:Any,T}) : :($wr{<:Any,T})
    @eval iswrsparse(::Type{<:$pl}) where T = iswrsparse(T)
    @eval depth(::Type{<:$pl}) where T = depth(T) + 1
end

# convert parent and re-wrap in same wrapper
_sparsewrap(A::Symmetric) = Symmetric(_sparsem(parent(A)), A.uplo == 'U' ? :U : :L)
_sparsewrap(A::Hermitian) = Hermitian(_sparsem(parent(A)), A.uplo == 'U' ? :U : :L)
_sparsewrap(A::SubArray) = SubArray(_sparsem(parent(A)), A.indices)
for ty in ( LowerTriangular, UnitLowerTriangular,
            UpperTriangular, UnitUpperTriangular, UpperHessenberg,
            Transpose, Adjoint)

    @eval _sparsewrap(A::$ty) = $ty(_sparsem(parent(A)))
end
function _sparsewrap(A::Union{Diagonal,Bidiagonal,Tridiagonal,SymTridiagonal})
    dropzeros!(sparse(A))
end

# For pure sparse matrices and vectors return A.
# For wrapped sparse matrices or vectors convert to SparseMatrixCSC.
# Handle nested wrappers properly.
# Use abstract matrix fallback if A is not sparse.
function _sparsem(@nospecialize A::AbstractArray{Tv}) where Tv
    if iswrsparse(A)
        if depth(A) >= 1
            _sparsem(_sparsewrap(A))
        else
            A
        end
    else
        # a dense vector has no matrix constructor, as `Matrix(v)` has none
        A isa AbstractMatrix || throw(MethodError(SparseMatrixCSC, (A,)))
        # explicitly call abstract matrix fallback using getindex(A,...)
        invoke(SparseMatrixCSC{Tv,Int}, Tuple{AbstractMatrix}, A)
    end
end

_sparsem(A::AbstractSparseMatrixCSC) = A
# a wrapper of another sparse matrix type is re-wrapped around its CSC conversion, so the
# kernels below take it from there
_sparsem(A::AbstractSparseMatrix) = SparseMatrixCSC(A)
_sparsem(A::AbstractSparseVector) = A

# Transpose/Adjoint of sparse vector (returning sparse matrix)
function _sparsem(A::AdjOrTrans{<:Any,<:AbstractSparseVector})
    B = parent(A)
    return _rowmatrix(length(B), nonzeroinds(B), map(wrapperop(A), nonzeros(B)))
end
# the `1 x n` sparse matrix storing `nzval` at the columns `nzind` (sorted)
function _rowmatrix(n, nzind::AbstractVector{Ti}, nzval) where Ti
    colptr = fill!(Vector{Ti}(undef, n + 1), 0)
    colptr[1] = 1
    colptr[nzind .+ 1] .= 1
    cumsum!(colptr, colptr)
    rowval = fill!(similar(nzind), 1)
    SparseMatrixCSC(1, n, colptr, rowval, nzval)
end

function _sparsem(A::Union{Transpose{<:Any,<:AbstractSparseMatrixCSC},Adjoint{<:Any,<:AbstractSparseMatrixCSC}})
    ftranspose(parent(A), A isa Transpose ? transpose : adjoint)
end

# Symmetric/Hermitian of sparse matrix
_sparsem(A::SparseMatrixCSCSymmHerm) = _sparsem(A.uplo == 'U' ? nzrangeup : nzrangelo, A)
# view of sparse matrix
_sparsem(S::SubArray{<:Any,2,<:AbstractSparseMatrixCSC}) = getindex(parent(S),S.indices...)
# view of a sparse vector or of a column of a sparse matrix, which re-wrapping would recurse on
_sparsem(S::SubArray{<:Any,1,<:Union{AbstractSparseVector,AbstractSparseMatrixCSC}}) = getindex(parent(S),S.indices...)

# 4 cases: (Symmetric|Hermitian) variants (:U|:L)
function _sparsem(rangefun::Function, sA::SparseMatrixCSCSymmHerm{Tv}) where {Tv}
    A = parent(sA)
    rowval = getrowval(A)
    nzval = getnzval(A)
    m, n = size(A)
    Ti = eltype(rowval)
    fadj = sA isa Symmetric ? transpose : adjoint
    newcolptr = Vector{Ti}(undef, n+1)
    diagmap = fadj == transpose ? identity : real

    newcolptr[1] = 1
    colrange = rangefun === nzrangeup ? (1:n) : (n:-1:1)
    @inbounds for j = colrange
        r = rangefun(A, j); r1 = r.start; r2 = r.stop
        newcolptr[j+1] = r2 - r1 + 1
        for k = r1:r2
            row = rowval[k]
            if row != j
                newcolptr[row+1] += 1
            end
        end
    end
    cumsum!(newcolptr, newcolptr)
    nz = newcolptr[n+1] - 1
    newrowval = Vector{Ti}(undef, nz)
    newnzval = Vector{Tv}(undef, nz)
    @inbounds for j = 1:n
        newk = Int(newcolptr[j])
        for k = rangefun(A, j)
            i = rowval[k]
            nzv = nzval[k]
            if i != j
                newrowval[newk] = i
                newnzval[newk] = nzv
                newk += 1
                ni = newcolptr[i]
                newrowval[ni] = j
                newnzval[ni] = fadj(nzv)
                newcolptr[i] = ni + 1
            else
                newrowval[newk] = i
                newnzval[newk] = diagmap(nzv)
                newk += 1
            end
        end
        newcolptr[j] = newk
    end
    _sparse_gen(m, n, newcolptr, newrowval, newnzval)
end

# 4 cases: [Unit](Upper|Lower)Triangular of a sparse matrix or a view of its columns
function _sparsem(A::SparseTriangular{Tv}) where Tv
    S = parent(A)
    rowval = getrowval(S)
    nzval = getnzval(S)
    m, n = size(S)
    Ti = eltype(rowval)
    rangefun = A isa Union{UpperTriangular,UnitUpperTriangular} ? nzrangeup : nzrangelo
    unit = A isa Union{UnitUpperTriangular,UnitLowerTriangular}
    nz = nnz(S) + n * unit
    newcolptr = Vector{Ti}(undef, n+1)
    newrowval = Vector{Ti}(undef, nz)
    newnzval = Vector{Tv}(undef, nz)
    newcolptr[1] = 1
    uplo = rangefun == nzrangeup
    newk = 1
    @inbounds for j = 1:n
        newkk = newk
        if unit
            newk += !uplo
        end
        r = rangefun(S, j); r1 = r.start; r2 = r.stop
        for k = r1:r2
            i = rowval[k]
            if i != j || i == j && !unit
                newrowval[newk] = i
                newnzval[newk] = nzval[k]
                newk += 1
            end
        end
        if unit
            uplo && (newkk = newk)
            newrowval[newkk] = j
            newnzval[newkk] = one(Tv)
            newk += uplo
        end
        newcolptr[j+1] = newk
    end
    nz = newcolptr[n+1] - 1
    resize!(newrowval, nz)
    resize!(newnzval, nz)
    SparseMatrixCSC(m, n, newcolptr, newrowval, newnzval)
end

# an upper Hessenberg matrix, which has one diagonal below the main one
_sparsem(A::UpperHessenberg{<:Any,<:SparseMatrixCSCOrView}) = triu(_sparsem(parent(A)), -1)

# 8 cases: (Transpose|Adjoint){Tv,[Unit](Upper|Lower)Triangular}
function _sparsem(taA::AdjOrTrans{Tv,<:SparseTriangular}) where {Tv}

    sA = parent(taA)
    A = parent(sA)
    rowval = getrowval(A)
    nzval = getnzval(A)
    m, n = size(A)
    Ti = eltype(rowval)
    rangefun = sA isa Union{UpperTriangular,UnitUpperTriangular} ? nzrangeup : nzrangelo
    fadj = taA isa Transpose ? transpose : adjoint
    unit = sA isa Union{UnitUpperTriangular,UnitLowerTriangular}

    newcolptr = Vector{Ti}(undef, n+1)
    fill!(newcolptr, unit)
    newcolptr[1] = 1
    @inbounds for j = 1:n
        for k = rangefun(A, j)
            i = rowval[k]
            if i != j || i == j && !unit
                newcolptr[i+1] += 1
            end
        end
    end
    cumsum!(newcolptr, newcolptr)
    nz = newcolptr[n+1] - 1
    newrowval = Vector{Ti}(undef, nz)
    newnzval = Vector{Tv}(undef, nz)

    @inbounds for j = 1:n
        # column `j` of the result receives no other entry in this iteration, so its unit
        # diagonal goes in first, ahead of the entries of later iterations
        if unit
            ni = newcolptr[j]
            newrowval[ni] = j
            newnzval[ni] = fadj(one(Tv))
            newcolptr[j] = ni + 1
        end
        for k = rangefun(A, j)
            i = rowval[k]
            nzv = nzval[k]
            if i != j || i == j && !unit
                ni = newcolptr[i]
                newrowval[ni] = j
                newnzval[ni] = fadj(nzv)
                newcolptr[i] = ni + 1
            end
        end
    end
    _sparse_gen(n, m, newcolptr, newrowval, newnzval)
end

function _sparse_gen(m, n, newcolptr, newrowval, newnzval)
    @inbounds for j = n:-1:1
        newcolptr[j+1] = newcolptr[j]
    end
    newcolptr[1] = 1
    SparseMatrixCSC(m, n, newcolptr, newrowval, newnzval)
end

## Dense copies of sparse arrays, views of them and their adjoints/transposes, in
## O(length + nnz). The `Array` constructors copy through `copyto!`, so `Matrix(A)`, `Matrix(A')`,
## `Matrix(view(A, :, r))` and `Vector(view(A, :, j))` all reach these kernels. They address `dest`
## by the linear indices of `src`, so a matrix source goes into an `Array` of any shape with enough
## elements, and a vector source into a `Vector`.

# `zeroval` is called only when a zero is written, so a fully stored source whose eltype has
# no `zero` (a matrix of matrices) still copies. Iterating the `LinearIndices` itself is 2-3x slower.
# A zero of another type than the source's eltype (an affine expression for a variable of an
# optimization model) may be mutable, so each position gets its own, as `getindex` returns.
# The stored values `vals` of the source, with `op` applied, are checked to convert before
# anything is written, so that `dest` is left unchanged when one does not.
function _dense_copy_prelude!(dest, src, zeroval::F, op::G, vals) where {F,G}
    isrc = LinearIndices(src)
    checkbounds(dest, isrc)
    _checkstoredconvert(eltype(dest), eltype(src), op, vals)
    if length(src) > nnz(src)   # zero the part of dest spanned by src unless src is structurally dense
        z = zeroval()
        if z isa eltype(src)
            zd = convert(eltype(dest), z)
            @inbounds for i in eachindex(isrc)
                dest[i] = zd
            end
        else
            @inbounds for i in eachindex(isrc)
                dest[i] = zeroval()
            end
        end
    end
    return isrc
end
# A check that cannot fail compiles away.
_checkstoredconvert(::Type{T}, ::Type{<:T}, op, vals) where {T} = nothing
function _checkstoredconvert(::Type{T}, ::Type, op::F, vals) where {T,F}
    for v in vals
        convert(T, op(v))
    end
    return nothing
end

# The kernels read the source's buffers while writing `dest`, so a `dest` that shares one of
# them (`copyto!(nonzeros(S), S')`) is copied from a fresh source. Empty buffers are skipped:
# they report as aliased.
_sparseroot(x::Union{AbstractSparseVector,AbstractSparseMatrixCSC}) = x
_sparseroot(x::Union{SubArray,Adjoint,Transpose}) = _sparseroot(parent(x))
_storagebuffers(S::AbstractSparseMatrixCSC) = (getcolptr(S), getrowval(S), getnzval(S))
_storagebuffers(x::AbstractSparseVector) = (nonzeroinds(x), nonzeros(x))
_unaliasedcopy(S::AbstractSparseMatrixCSC) =
    SparseMatrixCSC(size(S)..., collect(getcolptr(S)), collect(getrowval(S)), collect(getnzval(S)))
_unaliasedcopy(x::AbstractSparseVector) = SparseVector(length(x), collect(nonzeroinds(x)), collect(nonzeros(x)))
_rewrap(::Union{AbstractSparseVector,AbstractSparseMatrixCSC}, R) = R
_rewrap(x::SubArray, R) = view(_rewrap(parent(x), R), parentindices(x)...)
_rewrap(x::Adjoint, R) = adjoint(_rewrap(parent(x), R))
_rewrap(x::Transpose, R) = transpose(_rewrap(parent(x), R))
# `ReadOnly` reports no data ids, but a fixed array's pattern can still share memory with `dest`
_unwrapreadonly(b) = b isa ReadOnly ? parent(b) : b
function _sourcealiases(dest, src)
    isempty(dest) && return false
    return any(b -> !isempty(b) && Base.mightalias(dest, _unwrapreadonly(b)), _storagebuffers(_sparseroot(src)))
end
_unaliasedsource(src) = _rewrap(src, _unaliasedcopy(_sparseroot(src)))

function _sparse_copyto!(dest::AbstractArray, src::SparseMatrixCSCOrView)
    _checkbuffers(parent(src))
    (dest === src || isempty(src)) && return dest
    _sourcealiases(dest, src) && return _sparse_copyto!(dest, _unaliasedsource(src))
    isrc = _dense_copy_prelude!(dest, src, () -> zero(eltype(src)), identity, view(getnzval(src), _storedinds(src)))
    @inbounds for col in axes(src, 2), ptr in getnzrange(src, col)
        dest[isrc[getrowval(src)[ptr], col]] = getnzval(src)[ptr]
    end
    return dest
end

function _sparse_copyto!(dest::AbstractVector, src::Union{AbstractSparseVector,SparseVectorOrView,SparseVectorPartialView})
    isempty(src) && return dest
    _sourcealiases(dest, src) && return _sparse_copyto!(dest, _unaliasedsource(src))
    isrc = _dense_copy_prelude!(dest, src, () -> zero(eltype(src)), identity, nonzeros(src))
    @inbounds for (i, v) in zip(nonzeroinds(src), nonzeros(src))
        dest[i] = v
    end
    return dest
end

function _sparse_copyto!(dest::AbstractArray, src::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC})
    P, op = parent(src), wrapperop(src)
    _checkbuffers(P)
    isempty(P) && return dest
    _sourcealiases(dest, src) && return _sparse_copyto!(dest, _unaliasedsource(src))
    isrc = _dense_copy_prelude!(dest, src, () -> op(zero(eltype(P))), op, getnzval(P))
    @inbounds for col in axes(P, 2), ptr in nzrange(P, col)
        dest[isrc[col, getrowval(P)[ptr]]] = op(getnzval(P)[ptr])
    end
    return dest
end

function _sparse_copyto!(dest::AbstractArray, src::AdjOrTransSparseVectorOrView)
    p, op = parent(src), wrapperop(src)
    isempty(p) && return dest
    _sourcealiases(dest, src) && return _sparse_copyto!(dest, _unaliasedsource(src))
    isrc = _dense_copy_prelude!(dest, src, () -> op(zero(eltype(p))), op, nonzeros(p))
    @inbounds for (i, v) in zip(nonzeroinds(p), nonzeros(p))
        dest[isrc[1, i]] = op(v)
    end
    return dest
end

copyto!(dest::Vector, src::Union{AbstractSparseVector,SparseVectorOrView,SparseVectorPartialView}) = _sparse_copyto!(dest, src)
for S in (:SparseMatrixCSCOrView, :(AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}), :AdjOrTransSparseVectorOrView)
    @eval copyto!(dest::AbstractMatrix, src::$S) = _sparse_copyto!(dest, src)
    @eval copyto!(dest::PermutedDimsArray, src::$S) = _sparse_copyto!(dest, src)   # ambiguity resolution
    @eval copyto!(dest::Array, src::$S) = _sparse_copyto!(dest, src)
    @eval copyto!(dest::Matrix, src::$S) = _sparse_copyto!(dest, src)   # ambiguity resolution
end
# A sparse destination takes the pattern of the source, as from a sparse matrix, in O(nnz):
# the dense kernels above would write every position of it. A destination of the shape and
# types of the source is transposed into directly; any other takes a sparse copy.
function copyto!(dest::AbstractSparseMatrixCSC, src::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC})
    P = parent(src)
    _checkbuffers(P)
    size(dest) == size(src) && eltype(dest) === eltype(src) && indtype(dest) === indtype(P) &&
        !_is_fixed(dest) && !_sourcealiases(dest, src) &&
        return halfperm!(dest, P, axes(P, 2), _adjtrans_fun(src))
    return copyto!(dest, copy(src))
end
function copyto!(dest::AbstractSparseMatrixCSC, src::AdjOrTransSparseVectorOrView)
    p = parent(src)
    return copyto!(dest, _rowmatrix(length(p), nonzeroinds(p), map(wrapperop(src), nonzeros(p))))
end

# The zero of an element type need not be of that type (a variable of an optimization model
# has an affine expression for a zero), so a dense copy made without naming an element type
# holds both. A structurally dense source needs no zero.
function _densearray(A)
    Tv = eltype(A)
    T = length(A) > nnz(A) ? promote_type(Tv, typeof(_densezero(A))) : Tv
    return Array{T}(A)
end
_densezero(A) = zero(eltype(A))
_densezero(A::AdjOrTrans) = wrapperop(A)(zero(eltype(parent(A))))
for S in (:AbstractSparseVector, :SparseVectorOrView, :SparseVectorPartialView)
    @eval Array(x::$S) = _densearray(x)
    @eval Vector(x::$S) = _densearray(x)
end
for S in (:SparseMatrixCSCOrView, :(AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}), :AdjOrTransSparseVectorOrView)
    @eval Array(A::$S) = _densearray(A)
    @eval Matrix(A::$S) = _densearray(A)
end
