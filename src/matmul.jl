# This file is a part of Julia. License is MIT: https://julialang.org/license

# Products: `*`, `mul!`, `lmul!`, `rmul!` and the kernels behind them, and the division by a
# number or a `Diagonal` (`/`, `ldiv!`, `rdiv!`), which scales the stored entries as those
# products do. The solves are in `solve.jl`.
#
# The product kernels are named `_<A>_<B>_mul[_<result>][!]` after their two factors:
#   sp       a sparse matrix (CSC, or a view of one)
#   spT      a transpose or adjoint of a sparse matrix, never the plain matrix
#   dense    a dense matrix
#   denseT   a transpose or adjoint of a dense matrix
#   symherm  a Symmetric or Hermitian sparse matrix
#   tri      a triangular matrix
#   spvec    a sparse vector
# The suffix names the result where the factors leave it open: `_dense!` writes into a dense
# destination, `_sparse` returns a new array, and `_hash`, `_rank` and `_spgemm`
# are the three algorithms for a sparse-vector result; `_inpattern!` adds into the entries that a
# sparse destination stores. A name without a suffix, such as
# `_sp_sp_mul` or `_sp_spvec_mul`, picks the kernel for its operands, and `_dispatch!` names the
# methods that pick one from the wrapper characters of `mul!`. `_dense_sp_mul!` also takes its
# sparse factor transposed, through `tfun`, which may be `identity`.
#
# Sections, in order:
# - Shared helpers: fixed-size indexing, size checks and scaling
# - Result containers for `*`
# - Dense destination: `mul!` methods that pick a kernel
# - Sparse * dense
# - Dense * sparse
# - Sparse * sparse into a dense destination
# - Sparse * sparse
# - Sparse destination
# - Triangular
# - Diagonal and banded, and division by a `Diagonal`
# - Scaling by a number, and division by one
# - Dense matrix * sparse vector
# - Sparse matrix * sparse vector, dense result
# - Sparse matrix * sparse vector, sparse result


# ---- Shared helpers: fixed-size indexing, size checks and scaling ----

_fix_size(M, nrow, ncol) = M

# An immutable fixed size wrapper for matrices to work around
# the performance issue caused by https://github.com/JuliaLang/julia/issues/60409
# This is more-of-less a stripped down version of FixedSizeArrays
# which we can't easily use without pulling that into the standard library.
struct _FixedSizeMatrix{Trans,R}
    ref::R
    nrow::Int
    ncol::Int
    function _FixedSizeMatrix{Trans}(ref::R, nrow, ncol) where {Trans,R}
        new{Trans,R}(ref, nrow, ncol)
    end
end
@inline Base.getindex(A::_FixedSizeMatrix{'N'}, i, j) =
    @inbounds Core.memoryrefnew(A.ref, A.nrow * (j - 1) + i, false)[]
@inline Base.setindex!(A::_FixedSizeMatrix{'N'}, v, i, j) =
    @inbounds Core.memoryrefnew(A.ref, A.nrow * (j - 1) + i, false)[] = v

@inline Base.getindex(A::_FixedSizeMatrix{'T'}, i, j) =
    @inbounds transpose(Core.memoryrefnew(A.ref, A.ncol * (i - 1) + j, false)[])
@inline Base.setindex!(A::_FixedSizeMatrix{'T'}, v, i, j) =
    @inbounds Core.memoryrefnew(A.ref, A.ncol * (i - 1) + j, false)[] = transpose(v)

@inline Base.getindex(A::_FixedSizeMatrix{'C'}, i, j) =
    @inbounds adjoint(Core.memoryrefnew(A.ref, A.ncol * (i - 1) + j, false)[])
@inline Base.setindex!(A::_FixedSizeMatrix{'C'}, v, i, j) =
    @inbounds Core.memoryrefnew(A.ref, A.ncol * (i - 1) + j, false)[] = adjoint(v)

@inline _fix_size(A::Matrix, nrow, ncol) = _FixedSizeMatrix{'N'}(A.ref, nrow, ncol)
@inline _fix_size(A::Transpose{<:Any,<:Matrix}, nrow, ncol) =
    _FixedSizeMatrix{'T'}(parent(A).ref, nrow, ncol)
@inline _fix_size(A::Adjoint{<:Any,<:Matrix}, nrow, ncol) =
    _FixedSizeMatrix{'C'}(parent(A).ref, nrow, ncol)

# The dispatchers below take LinearAlgebra's wrapper character, a `Char` of either case or a
# `WrapperChar`, uppercase it once, and pass a transpose or adjoint to the kernel as a function.
_tfun(t_uc) = t_uc == 'T' ? transpose : adjoint

# Slow non-inlined functions for throwing the error without messing up the caller
@noinline function _matmul_size_error(mC, nC, mA, nA, mB, nB, At, Bt)
    if At == 'N'
        Anames = "first", "second"
    else
        Anames = "second", "first"
    end
    if Bt == 'N'
        Bnames = "first", "second"
    else
        Bnames = "second", "first"
    end
    nA == mB ||
        throw(DimensionMismatch("$(Anames[2]) dimension of A, $nA, does not match the $(Bnames[1]) dimension of B, $mB"))
    mA == mC ||
        throw(DimensionMismatch("$(Anames[1]) dimension of A, $mA, does not match the first dimension of C, $mC"))
    nB == nC ||
        throw(DimensionMismatch("$(Bnames[2]) dimension of B, $nB, does not match the second dimension of C, $nC"))
    # unreachable
    throw(DimensionMismatch("Unknown dimension mismatch"))
end

@inline function _matmul_size(C, A, B, ::Val{At}, ::Val{Bt}) where {At,Bt}
    mC = size(C, 1)
    nC = size(C, 2)
    mA = size(A, 1)
    nA = size(A, 2)
    mB = size(B, 1)
    nB = size(B, 2)

    _mA, _nA = At == 'N' ? (mA, nA) : (nA, mA)
    _mB, _nB = Bt == 'N' ? (mB, nB) : (nB, mB)

    if (_nA != _mB) | (_mA != mC) | (_nB != nC)
        _matmul_size_error(mC, nC, _mA, _nA, _mB, _nB, At, Bt)
    end
    return mC, nC, mA, nA, mB, nB
end

@inline _matmul_size_AB(C, A, B) = _matmul_size(C, A, B, Val('N'), Val('N'))
@inline _matmul_size_AtB(C, A, B) = _matmul_size(C, A, B, Val('T'), Val('N'))
@inline _matmul_size_ABt(C, A, B) = _matmul_size(C, A, B, Val('N'), Val('T'))

# The kernels that add `A*B*α` to `C*β`, as `mul!` does. `C*β` is formed first. A zero `α`
# adds nothing, as for dense factors, so that a NaN in the factors does not reach `C`; `true`
# adds each term as it is, and any other `α` multiplies it. `_scale_dest!` returns whether
# there is a product to add.
@inline function _scale_dest!(C, α, β)
    isone(β) || LinearAlgebra._rmul_or_fill!(C, β)
    return !_iszero(α)
end
@inline _αscale(x, α) = α isa Bool ? x : x * α


# ---- Result containers for `*` ----

matop_dest(::typeof(*), A::QuasiStridedMatrix, b::AbstractSparseVector) =
    Vector{promote_op(matprod, eltype(A), eltype(b))}(undef, size(A, 1))
matop_dest(::typeof(*), A, B::QuasiSparseMatrix) =
    similar(A, promote_op(matprod, eltype(A), eltype(B)), (size(A, 1), size(B, 2)))
# sparse products with banded matrices should return sparse arrays
matop_dest(::typeof(*), A::BiTriSym, B::QuasiSparseMatrix) =
    similar(B, promote_op(matprod, eltype(A), eltype(B)), size(B))
matop_dest(::typeof(*), A::QuasiSparseMatrix, B::BiTriSym) =
    similar(A, promote_op(matprod, eltype(A), eltype(B)), (size(A, 1), size(B, 2)))

# needed for disambiguation with LinearAlgebra
matop_dest(::typeof(*), A::Diagonal, B::QuasiSparseMatrix) =
    similar(B, promote_op(matprod, eltype(A), eltype(B)), size(B))
matop_dest(::typeof(*), A::Diagonal, B::AbstractSparseMatrixCSC) =
    similar(B, promote_op(matprod, eltype(A), eltype(B)), size(B))
matop_dest(::typeof(*), A::Diagonal, B::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}) =
    _adjtrans_dest(B, promote_op(matprod, eltype(A), eltype(B)))
matop_dest(::typeof(*), A::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}, B::Diagonal) =
    _adjtrans_dest(A, promote_op(matprod, eltype(A), eltype(B)))
function _adjtrans_dest(A::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}, ::Type{T}) where T
    P = parent(A)
    return sizehint!(spzeros(T, indtype(P), size(A)...), nnz(P))
end


# ---- Dense destination: `mul!` methods that pick a kernel ----

# The dense factor arrives with its adjoint/transpose/symmetric/Hermitian wrapper stripped,
# so it is any matrix with fast scalar `getindex`: strided or not, or a structured dense
# type without a product of its own, such as `UpperHessenberg`.
mul!(C::StridedMatrix, tA, tB, A::SparseMatrixCSCOrSubArray, B::AbstractMatrix, alpha::Number, beta::Number) =
    _sp_dense_mul_dispatch!(C, tA, tB, _compressed(A), B, alpha, beta)
mul!(C::StridedMatrix, tA, tB, A::AbstractMatrix, B::SparseMatrixCSCOrSubArray, alpha::Number, beta::Number) =
    _dense_sp_mul_dispatch!(C, tA, tB, A, _compressed(B), alpha, beta)

mul!(C::StridedVecOrMat, tA, A::SparseMatrixCSCOrSubArray, B::AbstractVector, alpha::Number, beta::Number) =
    _sp_dense_mul_dispatch!(C, tA, 'N', _compressed(A), B, alpha, beta)

function LinearAlgebra._mul!(C::StridedMatrix, A::QuasiSparseMatrix, B::AbstractTriangular, alpha::Number, beta::Number)
    # The kernels scale `C` before they read `B`, which LinearAlgebra's `mul!` passes as a
    # triangle of `C` itself when `A` is a triangle, `alpha == 1` and `beta == 0`. A copy of
    # `B` keeps that call on the same kernel, and so the same result, as any other.
    B′ = LinearAlgebra.deepmightalias(C, B) ? copy(B) : B
    tA, P = _trimul_factor(A)
    return _sp_dense_mul_dispatch!(C, tA, LinearAlgebra.wrapper_char(B′), P, B′, alpha, beta)
end
# The kernels read an adjoint, transpose, symmetric or Hermitian wrapper of compressed
# storage in place. A triangle and an `UpperHessenberg` have no such kernel and are
# materialized, which is O(nnz).
_trimul_factor(A::Union{SparseMatrixCSCOrColumnSubset,AdjOrTrans{<:Any,<:SparseMatrixCSCOrColumnSubset},
                        HermOrSym{<:Any,<:SparseMatrixCSCOrColumnSubset}}) =
    LinearAlgebra.wrapper_char(A), LinearAlgebra._unwrap(A)
_trimul_factor(A::UpperHessenberg) = 'N', _sparsehessenberg(A)
_trimul_factor(A) = 'N', convert(SparseMatrixCSC, A)

# LinearAlgebra materializes the second of two symmetric/Hermitian factors, elementwise
# when it is sparse; the kernels take both wrappers as they are
LinearAlgebra.mul(A::HermOrSym{<:Any,<:DenseMatrixUnion}, B::SparseMatrixCSCSymmHerm) = LinearAlgebra._mul(A, B)
LinearAlgebra.mul(A::SparseMatrixCSCSymmHerm, B::HermOrSym{<:Any,<:DenseMatrixUnion}) = LinearAlgebra._mul(A, B)


# ---- Sparse * dense ----

Base.@constprop :aggressive function _sp_dense_mul_dispatch!(C, tA, tB, A, B, alpha, beta)
    tA_uc = _uppercase(tA)
    if tA_uc == 'N'
        _sp_dense_mul!(C, A, wrap(B, tB), alpha, beta)
    elseif tA_uc in ('T', 'C')
        _spT_dense_mul!(_tfun(tA_uc), C, A, wrap(B, tB), alpha, beta)
    elseif tA_uc in ('S', 'H')
        rangefun, diagop, odiagop = _symherm_ops(tA)
        _symherm_dense_mul!(rangefun, diagop, odiagop, C, A, wrap(B, tB), alpha, beta)
    else
        LinearAlgebra._generic_matmatmul!(C, wrap(A, tA), wrap(B, tB), alpha, beta)
    end
    return C
end

function _sp_dense_mul!(C, A, B, α, β)
    Cax2 = axes(C, 2)
    Aax2 = axes(A, 2)
    mC, nC, mA, nA, mB, nB = _matmul_size_AB(C, A, B)
    nzv = getnzval(A)
    rv = getrowval(A)
    _scale_dest!(C, α, β) || return
    B = _fix_size(B, mB, nB)
    C = _fix_size(C, mC, nC)
    for k in Cax2
        @inbounds for col in Aax2
            αxj = _αscale(B[col,k], α)
            for j in getnzrange(A, col)
                rvj = rv[j]
                C[rvj, k] = muladd(nzv[j], αxj, C[rvj, k])
            end
        end
    end
end

function _spT_dense_mul!(tfun::Function, C, A, B, α, β)
    Cax2 = axes(C, 2)
    Aax2 = axes(A, 2)
    mC, nC, mA, nA, mB, nB = _matmul_size_AtB(C, A, B)
    nzv = getnzval(A)
    rv = getrowval(A)
    _scale_dest!(C, α, β) || return
    C0 = zero(eltype(C)) # Pre-allocate for BigFloat/BigInt etc
    B = _fix_size(B, mB, nB)
    C = _fix_size(C, mC, nC)
    for k in Cax2
        @inbounds for col in Aax2
            tmp = C0
            for j in getnzrange(A, col)
                tmp = muladd(tfun(nzv[j]), B[rv[j], k], tmp)
            end
            C[col, k] = α isa Bool ? tmp + C[col, k] : muladd(tmp, α, C[col, k])
        end
    end
end

function _symherm_dense_mul!(rangefun::R, diagop::D, odiagop::O, C::StridedVecOrMat, A, B, α::Number, β::Number) where {R<:Function,D<:Function,O<:Function}
    n = size(A, 2)
    m = size(B, 2)
    n == size(B, 1) == size(C, 1) && m == size(C, 2) ||
        throw(DimensionMismatch("A has size $(size(A)), B has size $(size(B)), C has size $(size(C))"))
    rv = getrowval(A)
    nzv = getnzval(A)
    _scale_dest!(C, α, β) || return
    z = zero(eltype(C))
    @inbounds for k in axes(B,2)
        for col in axes(B,1)
            αxj = _αscale(B[col,k], α)
            sumcol = z
            for j = rangefun(A, col)
                row = rv[j]
                aarc = nzv[j]
                if row == col
                    sumcol += diagop(aarc) * B[row,k]
                else
                    C[row,k] += aarc * αxj
                    sumcol += odiagop(aarc) * B[row,k]
                end
            end
            C[col,k] += _αscale(sumcol, α)
        end
    end
end


# ---- Dense * sparse ----

Base.@constprop :aggressive function _dense_sp_mul_dispatch!(C, tA, tB, A, B, alpha, beta)
    X = wrap(A, tA)
    tB_uc = _uppercase(tB)
    if tB_uc == 'N'
        _dense_sp_mul!(identity, C, X, B, alpha, beta)
    elseif tB_uc in ('T', 'C')
        _dense_sp_mul!(_tfun(tB_uc), C, X, B, alpha, beta)
    elseif tB_uc in ('S', 'H')
        rangefun, diagop, odiagop = _symherm_ops(tB)
        _dense_symherm_mul!(rangefun, diagop, odiagop, C, X, B, alpha, beta)
    else
        LinearAlgebra._generic_matmatmul!(C, X, wrap(B, tB), alpha, beta)
    end
    return C
end


# `C = A * tfun(B) * α + C * β`, with `tfun === identity` for the plain product: column `src`
# of `A` is added into column `dst` of `C` once per stored entry of `B`
function _dense_sp_mul!(tfun::F, C::StridedMatrix, A::AbstractMatrix, B::SparseMatrixCSCOrColumnSubset, α::Number, β::Number) where {F<:Function}
    plain = tfun === identity
    Bax2 = axes(B, 2)
    Aax1 = axes(A, 1)
    mC, nC, mA, nA, mB, nB = plain ? _matmul_size_AB(C, A, B) : _matmul_size_ABt(C, A, B)
    rv = getrowval(B)
    nzv = getnzval(B)
    _scale_dest!(C, α, β) || return
    C = _fix_size(C, mC, nC)
    A = _fix_size(A, mA, nA)
    @inbounds for col in Bax2, k in getnzrange(B, col)
        Biα = _αscale(tfun(nzv[k]), α)
        dst, src = plain ? (col, rv[k]) : (rv[k], col)
        @simd for row in Aax1
            C[row, dst] = muladd(A[row, src], Biα, C[row, dst])
        end
    end
end

# With an adjoint/transpose `A` and a transposed `B`, a column of `A` is a strided row of its
# parent that every stored entry of the matching column of `B` would reread; it is copied
# out once per column instead.
function _dense_sp_mul!(tfun::F, C::StridedMatrix, A::AdjOrTrans, B::SparseMatrixCSCOrColumnSubset, α::Number, β::Number) where {F<:Function}
    Aax1 = axes(A, 1)
    mC, nC, mA, nA, mB, nB = _matmul_size_ABt(C, A, B)
    rv = getrowval(B)
    nzv = getnzval(B)
    _scale_dest!(C, α, β) || return
    C = _fix_size(C, mC, nC)
    buf = Vector{eltype(A)}(undef, mA)
    @inbounds for col in axes(B, 2)
        nzrng = getnzrange(B, col)
        isempty(nzrng) && continue
        for row in Aax1
            buf[row] = A[row, col]
        end
        for k in nzrng
            Biα = _αscale(tfun(nzv[k]), α)
            dst = rv[k]
            @simd for row in Aax1
                C[row, dst] = muladd(buf[row], Biα, C[row, dst])
            end
        end
    end
end

# the plain product with an adjoint/transpose `A` reads it along its rows, which are the
# columns of its parent; with a transposed `B` that would scatter across the rows of `C`
function _dense_sp_mul!(::typeof(identity), C::StridedMatrix, A::AdjOrTrans, B::SparseMatrixCSCOrColumnSubset, α::Number, β::Number)
    Aax1 = axes(A, 1)
    Bax2 = axes(B, 2)
    mC, nC, mA, nA, mB, nB = _matmul_size_AB(C, A, B)
    rv = getrowval(B)
    nzv = getnzval(B)
    _scale_dest!(C, α, β) || return
    C = _fix_size(C, mC, nC)
    A = _fix_size(A, mA, nA)
    @inbounds for row in Aax1, col in Bax2
        nzrng = getnzrange(B, col)
        isempty(nzrng) && continue
        tmp = C[row, col]
        for k in nzrng
            tmp = muladd(A[row, rv[k]], _αscale(nzv[k], α), tmp)
        end
        C[row, col] = tmp
    end
end

function _dense_symherm_mul!(rangefun::Function, diagop::Function, odiagop::Function, C::StridedMatrix, X::AbstractMatrix, A, α::Number, β::Number)
    Aax2 = axes(A, 2)
    Xax1 = axes(X, 1)
    mC, nC, mX, nX, mA, nA = _matmul_size_AB(C, X, A)
    rv = getrowval(A)
    nzv = getnzval(A)
    _scale_dest!(C, α, β) || return
    C = _fix_size(C, mC, nC)
    X = _fix_size(X, mX, nX)
    @inbounds for col in Aax2, k in rangefun(A, col)
        row = rv[k]
        if row == col
            Aiα = _αscale(diagop(nzv[k]), α)
            @simd for i in Xax1
                C[i, col] = muladd(X[i, col], Aiα, C[i, col])
            end
        else
            Aiα = _αscale(nzv[k], α)
            Atiα = _αscale(odiagop(nzv[k]), α)
            @simd for i in Xax1
                C[i, col] = muladd(X[i, row], Aiα, C[i, col])
            end
            @simd for i in Xax1
                C[i, row] = muladd(X[i, col], Atiα, C[i, row])
            end
        end
    end
end


# ---- Sparse * sparse into a dense destination ----

# With both factors sparse, only pairs of stored entries contribute: column `k` of `B` selects
# the columns of `A` that are added into column `k` of `C`. A wrapped or subset factor is
# materialized first, which is O(nnz).
function mul!(C::StridedMatrix, tA, tB, A::SparseMatrixCSCOrSubArray, B::SparseMatrixCSCOrSubArray, alpha::Number, beta::Number)
    A, B = _compressed(A), _compressed(B)
    _sp_sp_mul_dense!(C, _uppercase(tA) == 'N' ? A : sparse(wrap(A, tA)),
                       _uppercase(tB) == 'N' ? B : sparse(wrap(B, tB)), alpha, beta)
    return C
end
function _sp_sp_mul_dense!(C, A, B, α, β)
    mC, nC, mA, nA, mB, nB = _matmul_size_AB(C, A, B)
    rvA, nzA = getrowval(A), getnzval(A)
    rvB, nzB = getrowval(B), getnzval(B)
    _scale_dest!(C, α, β) || return
    C = _fix_size(C, mC, nC)
    @inbounds for k in axes(B, 2), q in getnzrange(B, k)
        bα = _αscale(nzB[q], α)
        for p in getnzrange(A, rvB[q])
            C[rvA[p], k] = muladd(nzA[p], bα, C[rvA[p], k])
        end
    end
end


# ---- Sparse * sparse ----

"""
    *(A::AbstractSparseMatrixCSC, B::AbstractSparseMatrixCSC)

Product of two sparse matrices, a `SparseMatrixCSC` whose index type is the promotion of
those of `A` and `B`.

The cost is proportional to the number of products of stored entries, not to the size of
the result. An entry is stored wherever such a product contributes, even when the
contributions cancel or a factor holds a stored zero; [`dropzeros!`](@ref) removes them.
A product with a sparse vector stores only the entries that are not zero.

The kind of array returned follows the other factor: a sparse matrix times a dense
`Vector` or `Matrix` is dense, and times a sparse vector or a `Diagonal`, `Bidiagonal`,
`Tridiagonal` or `SymTridiagonal` matrix it is sparse. The adjoint or transpose of a sparse
factor is read in place when the other factor is dense, and materialized, at a cost
proportional to its number of stored entries, when the other factor is sparse too.

# Examples
```jldoctest
julia> A = sparse([1.0 1.0; 0.0 1.0]); B = sparse([1.0 0.0; -1.0 1.0]);

julia> A * B
2×2 SparseMatrixCSC{Float64, Int64} with 4 stored entries:
  0.0  1.0
 -1.0  1.0
```
"""
*(A::SparseMatrixCSCOrView, B::SparseMatrixCSCOrView)
*(A::SparseOrTri, B::SparseOrTri) = _sp_sp_mul(A, B)
# Any other sparse factor is materialized into compressed columns or a triangle of them,
# at a cost proportional to its stored entries. The converted factors are multiplied with
# `*` again, which lands on the method above. A matrix times a sparse vector converts the
# same way, except that an adjoint or transpose of CSC is read in place.
const _SparseMulOperand = Union{SparseOrTri, SparseMatrixCSCSubArray, AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC},
                                SparseMatrixCSCSymmHerm, SparseAdjOrTransTriangular}
*(A::_SparseMulOperand, B::_SparseMulOperand) = _spmul_operand(A) * _spmul_operand(B)
*(A::Union{SparseOrTri,SparseMatrixCSCSubArray,SparseMatrixCSCSymmHerm,SparseAdjOrTransTriangular},
  x::Union{SparseVectorOrView,SparseVectorPartialView}) = _sp_spvec_mul(_spmul_operand(A), x)
*(A::Union{AbstractSparseMatrixCSC,AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}}, x::AbstractSparseVector) =
    _sp_spvec_mul(A, x)
# disambiguates the two methods above
*(A::AbstractSparseMatrixCSC, x::AbstractCompressedVector) = _sp_spvec_mul(A, x)
_spmul_operand(A::SparseOrTri) = A
_spmul_operand(A::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}) = copy(A)
_spmul_operand(A::SparseMatrixCSCSymmHerm) = sparse(A)
_spmul_operand(A::SparseAdjOrTransTriangular) = _sptriangular(A)
for W in (:UpperTriangular, :LowerTriangular, :UnitUpperTriangular, :UnitLowerTriangular)
    @eval _sptriangular(A::$W) = $W(copy(parent(A)))
end
# a 2-d view other than a contiguous column range has no compressed columns of its own
_spmul_operand(A::SparseMatrixCSCSubArray) = copy(A)
_spmul_operand(A::SparseMatrixCSCView) = A

# special cases of same twin Upper/LowerTriangular
_sp_sp_mul(A, B) = _sp_sp_mul_sparse(A, B)
_sp_sp_mul(A::UpperOrUnitUpperTriangular, B::UpperOrUnitUpperTriangular) = UpperTriangular(_sp_sp_mul_sparse(A, B))
_sp_sp_mul(A::UnitUpperTriangular, B::UnitUpperTriangular) = UnitUpperTriangular(_sp_sp_mul_sparse(A, B))
_sp_sp_mul(A::LowerOrUnitLowerTriangular, B::LowerOrUnitLowerTriangular) = LowerTriangular(_sp_sp_mul_sparse(A, B))
_sp_sp_mul(A::UnitLowerTriangular, B::UnitLowerTriangular) = UnitLowerTriangular(_sp_sp_mul_sparse(A, B))

# Sparse matrix multiplication as described in [Gustavson, 1978]:
# http://dl.acm.org/citation.cfm?id=355796

# Gustavson's algorithm: each result column is accumulated densely in `nzvalC`, with its rows
# marked in `xb`. Unless they came in order, its rows are then put in order by a sort, a scan
# of `xb`, or a bitmap of them and of its nonzero words, which is allocated the first time a
# column needs it.
# Unit triangular wrappers keep their diagonal implicitly, so they are materialized first.
# The added diagonal may not fit the parent's index type, in which case a wider one is used
# for the temporary; the result keeps the index type of the operands.
_explicitdiag(A) = A
_explicitdiag(A::UnitUpperTriangular{<:Any,<:SparseMatrixCSCOrView}) = sparse(UnitUpperTriangular(_fitsdiag(parent(A))))
_explicitdiag(A::UnitLowerTriangular{<:Any,<:SparseMatrixCSCOrView}) = sparse(UnitLowerTriangular(_fitsdiag(parent(A))))
# colptr[end] is one past the stored count
_fitsdiag(S) = nnz(S) + size(S, 2) < typemax(indtype(S)) ? S : SparseMatrixCSC{eltype(S),Int}(S)
function _sp_sp_mul_sparse(A::SparseOrTri, B::Union{SparseOrTri,AbstractCompressedVector,SubArray{<:Any,<:Any,<:AbstractSparseArray}})
    Tv = promote_op(matprod, eltype(A), eltype(B))
    Ti = promote_type(indtype(A), indtype(B))
    A = _explicitdiag(A)
    B = _explicitdiag(B)
    mA, nA = size(A)
    nB = size(B, 2)
    mB = size(B, 1)
    nA == mB || throw(DimensionMismatch("second dimension of A, $nA, does not match the first dimension of B, $mB"))

    nnzC = min(estimate_mulsize(A, B) * 11 ÷ 10 + mA, mA*nB)
    colptrC = Vector{Ti}(undef, nB+1)
    rowvalC = Vector{Ti}(undef, nnzC)
    nzvalC = Vector{Tv}(undef, nnzC)

    @inbounds begin
        ip = 1
        xb = fill(false, mA)
        bits = Memory{UInt64}(undef, 0)
        for i in axes(B,2)
            if ip + mA - 1 > nnzC
                nnzC += max(mA, nnzC>>2)
                resize!(rowvalC, nnzC)
                resize!(nzvalC, nnzC)
            end
            colptrC[i] = ip0 = ip
            ip = spcolmul!(rowvalC, nzvalC, xb, i, ip, A, B)
            if ip < 0
                ip = -ip
                isempty(bits) && (bits = _rowbitmaps(mA))
                _bitmaporder!(rowvalC, nzvalC, xb, bits, ip0, ip, ip0 - 1, mA)
            end
        end
        colptrC[nB+1] = ip
    end

    resize!(rowvalC, ip - 1)
    resize!(nzvalC, ip - 1)
    # Spare capacity counts as live for as long as the result does. A product of about one
    # entry per row has about as much of it as entries, which is not worth a copy.
    if nnzC > 3 * (ip - 1)
        sizehint!(rowvalC, ip - 1)
        sizehint!(nzvalC, ip - 1)
    end

    # This modification of Gustavson algorithm has sorted row indices
    C = SparseMatrixCSC(mA, nB, colptrC, rowvalC, nzvalC)
    return C
end

# process single rhs column and return the end of it, negated if its rows are left out of
# order for the bitmaps
function spcolmul!(rowvalC, nzvalC, xb, i, ip, A, B)
    SA = _storageparent(A); rowvalA = getrowval(SA); nzvalA = getnzval(SA)
    SB = _storageparent(B); rowvalB = getrowval(SB); nzvalB = getnzval(SB)
    mA = size(A, 1)
    ip0 = ip
    k0 = ip - 1
    @inbounds begin
        for jp in getnzrange(B, i)
            nzB = nzvalB[jp]
            j = rowvalB[jp]
            for kp in getnzrange(A, j)
                nzC = nzvalA[kp] * nzB
                k = rowvalA[kp]
                if xb[k]
                    nzvalC[k+k0] += nzC
                else
                    nzvalC[k+k0] = nzC
                    xb[k] = true
                    rowvalC[ip] = k
                    ip += 1
                end
            end
        end
        nz = ip - ip0
        if nz == 0
        elseif (sorting = prefer_sort(nz, mA)) || _inorder(rowvalC, ip0, ip-1)
            # in-place sort of indices, unless they came in order. Effort: O(nnz*ln(nnz)), or
            # O(nnz) in order.
            sorting && sort!(rowvalC, ip0, ip-1, QuickSort, Base.Order.Forward)
            for vp = ip0:ip-1
                k = rowvalC[vp]
                xb[k] = false
                nzvalC[vp] = nzvalC[k+k0]
            end
        elseif prefer_scan(nz, mA)
            # scan the dense result vector. Effort: O(mA).
            vp = ip0
            for k in axes(A,1)
                if xb[k]
                    xb[k] = false
                    rowvalC[vp] = k
                    nzvalC[vp] = nzvalC[k+k0]
                    vp += 1
                end
            end
        else
            return -ip
        end
    end
    return ip
end

# A bitmap of the rows of a column, in its first `cld(m, 64)` words, then one of its nonzero
# words.
function _rowbitmaps(m)
    nr = (m + 63) >> 6
    return fill!(Memory{UInt64}(undef, nr + ((nr + 63) >> 6)), 0)
end

# Visit the rows `rowvalC[ip0:ip-1]` in order through the bitmaps, up to the last row, and leave
# them clear. Effort: O(nnz + m/4096).
function _bitmaporder!(rowvalC, nzvalC, xb, bits::Memory{UInt64}, ip0, ip, k0, m)
    nr = (m + 63) >> 6
    @inbounds begin
        for vp = ip0:ip-1
            k = Int(rowvalC[vp])
            xb[k] = false
            w = (k - 1) >> 6
            bits[w+1] |= one(UInt64) << ((k - 1) & 63)
            bits[nr+(w>>6)+1] |= one(UInt64) << (w & 63)
        end
        vp = ip0
        for t in nr+1:length(bits)
            tbits = bits[t]
            tbits == 0 && continue
            bits[t] = 0
            while tbits != 0
                w = ((t - nr - 1) << 6) + trailing_zeros(tbits)
                tbits &= tbits - 1
                wbits = bits[w+1]
                bits[w+1] = 0
                while wbits != 0
                    k = (w << 6) + trailing_zeros(wbits) + 1
                    wbits &= wbits - 1
                    rowvalC[vp] = k
                    nzvalC[vp] = nzvalC[k+k0]
                    vp += 1
                end
            end
            vp == ip && break
        end
    end
    return nothing
end

# How to put the `nz` rows of a result column with `m` rows in order, measured on an AMD EPYC
# 9354. A sort beats the bitmaps on a column of up to 20 rows, and otherwise the bitmaps cost
# one word of the bitmap of nonzero words per 4096 rows beyond what a sort costs.
# Scanning `xb` costs O(m), but beats the bitmaps when its branch is predictable, in a column
# of nearly every row.
prefer_sort(nz::Integer, m::Integer) = nz <= 20 || 3 * Base.top_set_bit(nz) * nz < (m + 4095) >> 12
prefer_scan(nz::Integer, m::Integer) = 8nz > 7m
# whether `v[lo:hi]` is increasing, as the rows of a column of a banded `A` times another often are
function _inorder(v, lo, hi)
    @inbounds for i in lo:hi-1
        v[i] < v[i+1] || return false
    end
    return true
end

# The number of entries to allocate for `A*B`. Uniform random matrices give `(1-(1-p)^n)*m*k`,
# with `p` the chance that two entries meet, which is too large where rows collide. An evenly
# spaced sample of the columns of `B`, up to 1/64 of its entries, measures the rows of the result
# per entry of `B`, since the sampled columns may not be typical in length. This rate only lowers
# the estimate: a sample can miss the collisions, and a size too small is grown.
function estimate_mulsize(A, B)
    m, n = size(A)
    k = size(B, 2)
    p = (nnz(A) / (m * n)) * (nnz(B) / (n * k))
    estimate = p >= 1 ? m*k : p > 0 ? Int(ceil(-expm1(log1p(-p) * n)*m*k)) : 0
    (k < 1024 || estimate <= m) && return estimate
    rowvalA = getrowval(_storageparent(A))
    rowvalB = getrowval(_storageparent(B))
    xb = fill(false, m)
    step = k ÷ min(k >> 6, 1024)
    entries = 0
    distinct = 0
    @inbounds for i in (step + 1) >> 1:step:k
        entries += length(getnzrange(B, i))
        for jp in getnzrange(B, i), kp in getnzrange(A, rowvalB[jp])
            r = rowvalA[kp]
            distinct += !xb[r]
            xb[r] = true
        end
        for jp in getnzrange(B, i), kp in getnzrange(A, rowvalB[jp])
            xb[rowvalA[kp]] = false
        end
        entries > nnz(B) >> 6 && break
    end
    distinct == 0 && return estimate
    return min(estimate, ceil(Int, nnz(B) * (distinct / entries)))
end


# ---- Sparse destination ----

# A sparse destination takes the sparse product; its pattern becomes that of `A*B*α + C*β`.
# A fixed destination is checked against that pattern before it is written. A product
# `A*B'` whose entries `C` already stores, in short columns, is added in place.
Base.@constprop :aggressive function mul!(C::SparseMatrixCSCOrColumnSubset, tA, tB, A::SparseMatrixCSCOrSubArray,
                            B::SparseMatrixCSCOrSubArray, alpha::Number, beta::Number)
    mA, nA = LinearAlgebra.lapack_size(_uppercase(tA) in ('S', 'H') ? 'N' : tA, A)
    mB, nB = LinearAlgebra.lapack_size(_uppercase(tB) in ('S', 'H') ? 'N' : tB, B)
    nA == mB || throw(DimensionMismatch(lazy"matrix A has dimensions ($mA,$nA), matrix B has dimensions ($mB,$nB)"))
    size(C) == (mA, nB) || throw(DimensionMismatch(lazy"result C has dimensions $(size(C)), needs ($mA,$nB)"))
    iszero(alpha) && return LinearAlgebra._rmul_or_fill!(C, beta)
    _mul_inpattern!(C, tA, tB, A, B, alpha, beta) && return C
    P = _unwrapped_sparse(A, tA) * _unwrapped_sparse(B, tB)
    isone(alpha) || (P = P * alpha)
    # a column view times a scalar would be dense
    C0 = C isa AbstractSparseMatrixCSC ? C : copy(C)
    R = iszero(beta) ? P : isone(beta) ? P + C0 : P + C0 * beta
    # converting first leaves `C` untouched if its eltype cannot hold the result
    return _assign_sparse!(C, convert(SparseMatrixCSC{eltype(C),indtype(C)}, R))
end
_assign_sparse!(C::AbstractSparseMatrixCSC, R) = copyto!(C, R)
# a column view is assigned through its parent, whose sparse `setindex!` is O(nnz)
_assign_sparse!(C::SparseMatrixCSCColumnSubset, R) = (parent(C)[:, parentindices(C)[2]] = R; C)
# only contiguous column views have a sparse product of their own
_unwrapped_sparse(A, t) = t == 'N' && A isa SparseMatrixCSCOrView ? A : sparse(wrap(_compressed(A), t))

# `C = A*tfun(B)*α + C*β` in the stored entries of `C`, without allocating a transpose or a
# product. Returns whether it was done; if not, `C` is unchanged. With `β == 0` only a fixed
# `C` keeps the entries that the product does not have.
_mul_inpattern!(C, tA, tB, A, B, α, β) = false
Base.@constprop :aggressive function _mul_inpattern!(C::AbstractSparseMatrixCSC, tA, tB, A::SparseMatrixCSCOrView,
                            B::SparseMatrixCSCOrView, α::Number, β::Number)
    tB_uc = _uppercase(tB)
    _uppercase(tA) == 'N' && tB_uc in ('T', 'C') || return false
    iszero(β) && !_is_fixed(C) && return false
    return _sp_spT_mul_inpattern!(_tfun(tB_uc), C, A, B, α, β)
end
function _sp_spT_mul_inpattern!(tfun::F, C, A, B, α::Number, β::Number) where {F<:Function}
    # an eltype that the result would have to be converted to could throw midway
    TP = promote_op(matprod, eltype(A), promote_op(tfun, eltype(B)))
    Tα = α isa Bool ? TP : promote_op(*, TP, typeof(α))
    promote_op(+, Tα, promote_op(*, eltype(C), typeof(β))) === eltype(C) || return false
    _stores_sp_spT(C, A, B) || return false
    rvA, nzA = getrowval(A), getnzval(A)
    rvB, nzB = getrowval(B), getnzval(B)
    rvC, nzC = getrowval(C), getnzval(C)
    _scale_dest!(nzC, α, β)
    @inbounds for col in axes(B, 2), q in getnzrange(B, col)
        bα = _αscale(tfun(nzB[q]), α)
        k = Int(first(getnzrange(C, rvB[q])))
        for p in getnzrange(A, col)
            i = rvA[p]
            while rvC[k] != i; k += 1; end
            nzC[k] = muladd(nzA[p], bα, nzC[k])
        end
    end
    # the sum of two sparse matrices, which the other route forms, stores no zeros
    _is_fixed(C) || dropzeros!(C)
    return true
end
# Whether `C` stores every entry of `A*transpose(B)`, in columns short enough to find each entry
# by walking down its column. That costs about as much as forming the product at 4 entries, 40%
# more at 8 where many products meet in one entry, and several times more in long columns.
function _stores_sp_spT(C, A, B)
    rvA, rvB, rvC = getrowval(A), getrowval(B), getrowval(C)
    @inbounds for col in axes(B, 2)
        rngA = getnzrange(A, col)
        isempty(rngA) && continue
        for q in getnzrange(B, col)
            rngC = getnzrange(C, rvB[q])
            length(rngA) <= length(rngC) <= 4 || return false
            k, kend = Int(first(rngC)), Int(last(rngC))
            for p in rngA
                i = rvA[p]
                while k <= kend && rvC[k] < i; k += 1; end
                k <= kend && rvC[k] == i || return false
            end
        end
    end
    return true
end


# ---- Triangular ----

LinearAlgebra.generic_trimatmul!(C::StridedVecOrMat, uploc, isunitc, tfun::Function, A::SparseMatrixCSCOrView, B::AbstractVecOrMat) =
    _trimatmul!(C, uploc == 'U', isunitc == 'U', tfun, A, B)
LinearAlgebra.generic_trimatmul!(C::StridedVecOrMat, uploc, isunitc, ::Function, xA::AdjOrTrans{<:Any,<:SparseMatrixCSCOrView}, B::AbstractVecOrMat) =
    _trimatmul!(C, uploc == 'U', isunitc == 'U', conj, parent(xA), B)

# C = M * B for a triangle M of `f(A)`, computed column by column of A; C may be B.
# `F` keeps the method specialized on the forwarded `f`.
function _trimatmul!(C, upper::Bool, unit::Bool, f::F, A, B) where {F<:Function}
    require_one_based_indexing(C, A, B)
    checksquare(A)
    matmul_size_check(size(C), size(A), size(B))
    C !== B && copyto!(C, B)
    return upper ? _trimatmul!(C, Val(true), unit, f, A, B) : _trimatmul!(C, Val(false), unit, f, A, B)
end
# the triangle is a type parameter so that each column walk compiles to a unit-stride loop
function _trimatmul!(C, ::Val{upper}, unit::Bool, f::Function, A, B) where {upper}
    n = size(A, 2)
    aa = getnzval(A)
    ja = getrowval(A)
    ia = getcolptr(A)
    direct = f === identity || f === conj
    Z = zero(eltype(C))
    joff = 0
    for k in axes(B, 2)
        for j in (upper == direct ? (1:n) : (n:-1:1))
            i1 = Int(ia[j])
            i2 = Int(ia[j + 1]) - 1
            if direct
                bj = B[joff + j]
                done = unit
                for ii in (upper ? (i1:i2) : (i2:-1:i1))
                    jai = Int(ja[ii])
                    d = upper ? j - jai : jai - j
                    if d > 0
                        C[joff + jai] += f(aa[ii]) * bj
                    elseif d == 0
                        if !unit
                            C[joff + j] = f(aa[ii]) * bj
                            done = true
                        end
                    else
                        break
                    end
                end
                if !done
                    C[joff + j] = Z
                end
            else
                akku = Z
                for ii in (upper ? (i1:i2) : (i2:-1:i1))
                    jai = Int(ja[ii])
                    d = upper ? j - jai : jai - j
                    if d > 0
                        akku += f(aa[ii]) * B[joff + jai]
                    elseif d == 0 && !unit
                        akku += f(aa[ii]) * B[joff + j]
                    else
                        break
                    end
                end
                if unit
                    akku += oneunit(eltype(A)) * B[joff + j]
                end
                C[joff + j] = akku
            end
        end
        joff += n
    end
    return C
end

LinearAlgebra.generic_mattrimul!(C::StridedMatrix, uploc, isunitc, tfun::Function, A::AbstractMatrix, B::SparseMatrixCSCOrView) =
    _mattrimul!(C, uploc == 'U', isunitc == 'U', tfun, A, B)
LinearAlgebra.generic_mattrimul!(C::StridedMatrix, uploc, isunitc, ::Function, A::AbstractMatrix, xB::AdjOrTrans{<:Any,<:SparseMatrixCSCOrView}) =
    _mattrimul!(C, uploc == 'U', isunitc == 'U', conj, A, parent(xB))

# C = X * M, where M is the `upper` or lower triangle of B, elementwise `f` of it for
# `identity` and `conj`, or the `transpose`/`adjoint` `f` of it. The first kind gathers
# column `col` of C, the second scatters column `col` of X; either way the columns are
# visited so that none is written before its last read, and C may be X.
function _mattrimul!(C, upper::Bool, unit::Bool, f::Function, X, B)
    require_one_based_indexing(C, X)
    n = checksquare(B)
    size(X, 2) == n ||
        throw(DimensionMismatch(lazy"A has $(size(X, 2)) columns and B has $n rows"))
    size(C) == size(X) ||
        throw(DimensionMismatch(lazy"C has size $(size(C)), A * B has size $(size(X))"))
    rv = getrowval(B)
    nzv = getnzval(B)
    rows = axes(X, 1)
    gather = f === identity || f === conj
    @inbounds for col in (upper == gather ? (n:-1:1) : (1:n))
        rng = upper ? nzrangeup(B, col) : nzrangelo(B, col)
        kd = upper ? last(rng) : first(rng)
        hasdiag = !isempty(rng) && rv[kd] == col
        offdiag = !hasdiag ? rng : upper ? (first(rng):kd-1) : (kd+1:last(rng))
        if !gather
            for k in offdiag
                a = f(nzv[k])
                row = rv[k]
                @simd for i in rows
                    C[i, row] = muladd(X[i, col], a, C[i, row])
                end
            end
        end
        d = unit ? oneunit(eltype(B)) : hasdiag ? f(nzv[kd]) : zero(eltype(B))
        @simd for i in rows
            C[i, col] = X[i, col] * d
        end
        if gather
            for k in offdiag
                a = f(nzv[k])
                row = rv[k]
                @simd for i in rows
                    C[i, col] = muladd(X[i, row], a, C[i, col])
                end
            end
        end
    end
    return C
end


# ---- Diagonal and banded, and division by a `Diagonal` ----

# A banded factor has O(n) entries, so the product is formed from the stored entries of both
# factors; LinearAlgebra's kernel for a banded factor visits every entry of the other one.
*(A::QuasiSparseMatrix, B::BiTriSym) = _bandedmul(A, B)
*(A::BiTriSym, B::QuasiSparseMatrix) = _bandedmul(A, B)
_bandedmul(A, B) = LinearAlgebra.postop_proc(*, _bandedfactor(A) * _bandedfactor(B), A, B)
_bandedfactor(A::AbstractSparseMatrixCSC) = A
_bandedfactor(A::UpperHessenberg) = _sparsehessenberg(A)
_bandedfactor(A) = convert(SparseMatrixCSC, A)
# the generic conversion of an `UpperHessenberg` visits every entry
_sparsehessenberg(A::UpperHessenberg) = triu(convert(SparseMatrixCSC, parent(A)), -1)

function *(A::Diagonal, b::AbstractSparseVector)
    if size(A, 2) != length(b)
        throw(
            DimensionMismatch(lazy"The dimension of the matrix A $(size(A)) and of the vector b $(length(b))")
        )
    end
    T = promote_eltype(A, b)
    res = similar(b, T)
    nzind_b = nonzeroinds(b)
    nzval_b = nonzeros(b)
    nzval_res = nonzeros(res)
    for idx in eachindex(nzind_b)
        nzval_res[idx] = A.diag[nzind_b[idx]] * nzval_b[idx]
    end
    return res
end

(*)(Da::Diagonal, A::Union{SparseMatrixCSCOrView, AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}}, Db::Diagonal) = Da * (A * Db)
function (*)(Da::Diagonal, A::SparseMatrixCSC, Db::Diagonal)
    (size(Da, 2) == size(A,1) && size(A,2) == size(Db,1)) ||
        throw(DimensionMismatch("incompatible sizes"))
    T = promote_op(matprod, eltype(Da), promote_op(matprod, eltype(A), eltype(Db)))
    dest = similar(A, T)
    vals_dest = getnzval(dest)
    rows = getrowval(A)
    vals = getnzval(A)
    da, db = map(parent, (Da, Db))
    @inbounds for col in axes(A,2)
        dbcol = db[col]
        for i in nzrange(A, col)
            row = rows[i]
            val = vals[i]
            vals_dest[i] = da[row] * val * dbcol
        end
    end
    dest
end

# Whether `convert(TC, x)` succeeds for every `x::T`. Promotion is not enough: `Int` promotes
# to `UInt`, but `-1` does not convert. Any machine number converts to a float, at worst
# rounding or overflowing to `Inf`.
const _MachineReal = Union{Base.IEEEFloat,Base.BitInteger,Bool}
_storesafely(::Type{TC}, ::Type{T}) where {TC,T} = T <: TC
_storesafely(::Type{TC}, ::Type{T}) where {TC<:Union{Base.BitInteger,Bool},T<:Union{Base.BitInteger,Bool}} =
    typemin(TC) <= typemin(T) && typemax(T) <= typemax(TC)
_storesafely(::Type{<:Base.IEEEFloat}, ::Type{<:_MachineReal}) = true
_storesafely(::Type{<:Complex{<:Base.IEEEFloat}}, ::Type{<:Union{_MachineReal,Complex{<:_MachineReal}}}) = true
@inline function _diagmul_eltype(C, ::Type{TP}, alpha, beta) where {TP}
    Tα = isone(alpha) ? TP : promote_op(*, TP, typeof(alpha))
    return iszero(beta) ? Tα : promote_op(+, Tα, promote_op(*, eltype(C), typeof(beta)))
end
# The kernels change the pattern of `C` before they write its values, so a value that fails
# to convert to `eltype(C)` would leave `C` corrupted. When that can happen, `mul!` runs the
# kernel on this copy of `C` instead, whose eltype holds both the results (`R`) and the old
# values of `C`, then converts it into `C` with `_diagmul_store!`. The pattern of `A` is
# merged in here because doing it inserts zeros, and a `Union` eltype has no `zero`.
function _diagmul_widened(C, A, ::Type{R}, beta) where {R}
    W = SparseMatrixCSC(size(C)..., copy(getcolptr(C)), copy(getrowval(C)), copy(getnzval(C)))
    iszero(beta) || mergeinds!(W, A)
    T = _storesafely(R, eltype(C)) ? R : Union{R,eltype(C)}
    return SparseMatrixCSC(size(C)..., getcolptr(W), getrowval(W), convert(Vector{T}, getnzval(W)))
end
function _diagmul_store!(C, W)
    nzval = convert(Vector{eltype(C)}, view(getnzval(W), 1:nnz(W)))
    return copyto!(C, SparseMatrixCSC(size(W)..., getcolptr(W), getrowval(W), nzval))
end
function _diagmul_scale!(C, beta)
    Cnzval = getnzval(C)
    TC = eltype(C)
    if iszero(beta) || _storesafely(TC, promote_op(*, TC, typeof(beta)))
        LinearAlgebra._rmul_or_fill!(Cnzval, beta)
    else
        copyto!(Cnzval, convert(Vector{TC}, Cnzval * beta))
    end
    return C
end

# multiply by diagonal matrix as vector
"""
    mul!(C::AbstractSparseMatrixCSC, A::AbstractSparseMatrixCSC, D::Diagonal, α, β)
    mul!(C::AbstractSparseMatrixCSC, D::Diagonal, A::AbstractSparseMatrixCSC, α, β)

Store `A*D*α + C*β`, or `D*A*α + C*β`, in the sparse matrix `C`, and return `C`: the
columns, or the rows, of `A` scaled by the diagonal of `D`.

Unlike a dense destination, `C` takes a new sparsity pattern: that of `A` when `β` is zero,
and otherwise the union of the patterns of `A` and `C`. A fixed-pattern `C` keeps its
pattern instead, and `mul!` throws, with `C` unchanged, if a nonzero of the result falls
outside it. As for a dense destination, `C` must not share memory with `A` or `D`: scale
`A` in place with `rmul!(A, D)` or `lmul!(D, A)`.

A sparse destination also takes scaling by a number, with `mul!(C, A, b)`, and the product
of two sparse matrices, with `mul!(C, A, B, α, β)`, whose pattern becomes that of
`A*B*α + C*β`. With a dense destination, `mul!(C, A, B, α, β)` takes a sparse `A` and a
dense `B`, or the other way round, and reads the adjoint or transpose of a sparse factor in
place.
"""
function mul!(C::AbstractSparseMatrixCSC, A::AbstractSparseMatrixCSC, D::Diagonal, alpha::Number, beta::Number)
    LinearAlgebra.checkaliasing(C, A)
    LinearAlgebra.checkaliasing(C, D)
    m, n = size(A)
    lb = length(D.diag)
    n == lb || throw(DimensionMismatch(lazy"A has size ($m, $n) but D has size ($lb, $lb)"))
    size(A)==size(C) || throw(DimensionMismatch(lazy"A has size ($m, $n), D has size ($lb, $lb), C has size $(size(C))"))
    return _diagmul!(C, A, D, Val(false), alpha, beta)
end

function mul!(C::AbstractSparseMatrixCSC, D::Diagonal, A::AbstractSparseMatrixCSC, alpha::Number, beta::Number)
    LinearAlgebra.checkaliasing(C, D)
    LinearAlgebra.checkaliasing(C, A)
    m, n = size(A)
    lb = length(D.diag)
    m == lb || throw(DimensionMismatch(lazy"D has size ($lb, $lb) but A has size ($m, $n)"))
    size(A)==size(C) || throw(DimensionMismatch(lazy"A has size ($m, $n), D has size ($lb, $lb), C has size $(size(C))"))
    return _diagmul!(C, A, D, Val(true), alpha, beta)
end

# `C = D*A*α + C*β` for a `left` diagonal, else `C = A*D*α + C*β`, with the sizes checked
function _diagmul!(C, A, D, left::Val{L}, alpha, beta) where {L}
    iszero(alpha) && return _diagmul_scale!(C, beta)
    TP = L ? promote_op(matprod, eltype(D), eltype(A)) : promote_op(matprod, eltype(A), eltype(D))
    R = _diagmul_eltype(C, TP, alpha, beta)
    _storesafely(eltype(C), R) ||
        return _diagmul_store!(C, _diagscale!(_diagmul_widened(C, A, R, beta), A, D, left, alpha, beta))
    return _diagscale!(C, A, D, left, alpha, beta)
end

# Each stored entry of `A` times the diagonal entry of its row or its column, in the order
# of the product. `C` takes the pattern of `A`, merged with its own when `β` is not zero.
function _diagscale!(C, A, D, left::Val{L}, alpha, beta) where {L}
    rows_match = getrowval(C) == getrowval(A)
    cols_match = getcolptr(C) == getcolptr(A)
    identical_nzinds = rows_match && cols_match
    identical_nzinds || !_is_fixed(C) ||
        return _copyto_fixed!(C, L ? mul!(_writablecopy(C), D, A, alpha, beta) : mul!(_writablecopy(C), A, D, alpha, beta))
    a = isone(alpha) ? nothing : alpha
    if identical_nzinds || iszero(beta)
        identical_nzinds || copyinds!(C, A, copy_rows = !rows_match, copy_cols = !cols_match)
        resize!(getnzval(C), nnz(A))
        if iszero(beta)
            _diagscale_samepattern!(C, A, D.diag, left, a, nothing)
        else
            _diagscale_samepattern!(C, A, D.diag, left, a, beta)
        end
    else
        mergeinds!(C, A)
        _diagscale_merged!(C, A, D.diag, left, a, beta)
    end
    return C
end
# The products `a` and `β` scale by: `nothing` for an `α` of one and a `β` of zero, whose
# terms are left out rather than multiplied in
@inline _scaleby(x, ::Nothing) = x
@inline _scaleby(x, a) = x * a
@inline _diagterm(::Val{true}, d, v, row, col) = d[row] * v
@inline _diagterm(::Val{false}, d, v, row, col) = v * d[col]
function _diagscale_samepattern!(C, A, d, left, a, beta)
    Cnzval = getnzval(C)
    Anzval = getnzval(A)
    Arowval = getrowval(A)
    @inbounds for col in axes(A, 2), p in nzrange(A, col)
        t = _scaleby(_diagterm(left, d, Anzval[p], Arowval[p], col), a)
        Cnzval[p] = beta === nothing ? t : t + Cnzval[p] * beta
    end
end
function _diagscale_merged!(C, A, d, left, a, beta)
    Cnzval = getnzval(C)
    Crowval = getrowval(C)
    Anzval = getnzval(A)
    @inbounds for col in axes(C, 2), p in nzrange(C, col)
        row = Crowval[p]
        row_exists, row_ind_A = rowcheck_index(A, row, col)
        Cnzval[p] = row_exists ?
            _scaleby(_diagterm(left, d, Anzval[row_ind_A], row, col), a) + Cnzval[p] * beta :
            Cnzval[p] * beta
    end
end

# Adjoint/transpose of a sparse matrix with a `Diagonal`: the generic
# `Diagonal` kernel in LinearAlgebra visits every element of `C`. With `beta == 0` the
# adjoint is formed directly in `C` (one `halfperm!`, O(nnz)) and scaled in place;
# otherwise it is materialized once and handed to the CSC kernels above, which also
# covers `alpha == 0`, a destination whose index type or fixed structure `halfperm!` cannot
# write, and eltypes of `C`, `A` and the product that differ, so that no operand is converted
# before multiplying, as for dense (a real `Inf` times a complex one is not `complex(Inf)`
# times it).
function _adjtrans_into!(C::AbstractSparseMatrixCSC, A::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC})
    P = parent(A)
    return halfperm!(C, P, axes(P, 2), _adjtrans_fun(A))
end
_adjtrans_direct(C::AbstractSparseMatrixCSC, A::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}, D::Diagonal, alpha, beta) =
    !iszero(alpha) && iszero(beta) && !_is_fixed(C) &&
    indtype(C) === indtype(parent(A)) &&
    eltype(C) === eltype(A) === promote_op(matprod, eltype(A), eltype(D)) &&
    _storesafely(eltype(C), _diagmul_eltype(C, eltype(C), alpha, beta))

function mul!(C::AbstractSparseMatrixCSC, A::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}, D::Diagonal, alpha::Number, beta::Number)
    LinearAlgebra.checkaliasing(C, A)
    LinearAlgebra.checkaliasing(C, D)
    m, n = size(A)
    lb = length(D.diag)
    n == lb || throw(DimensionMismatch(lazy"A has size ($m, $n) but D has size ($lb, $lb)"))
    size(C) == (m, n) || throw(DimensionMismatch(lazy"A has size ($m, $n), D has size ($lb, $lb), C has size $(size(C))"))
    _adjtrans_direct(C, A, D, alpha, beta) || return mul!(C, copy(A), D, alpha, beta)
    rmul!(_adjtrans_into!(C, A), D)
    isone(alpha) || rmul!(C, alpha)
    return C
end

function mul!(C::AbstractSparseMatrixCSC, D::Diagonal, A::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}, alpha::Number, beta::Number)
    LinearAlgebra.checkaliasing(C, D)
    LinearAlgebra.checkaliasing(C, A)
    m, n = size(A)
    lb = length(D.diag)
    m == lb || throw(DimensionMismatch(lazy"D has size ($lb, $lb) but A has size ($m, $n)"))
    size(C) == (m, n) || throw(DimensionMismatch(lazy"A has size ($m, $n), D has size ($lb, $lb), C has size $(size(C))"))
    _adjtrans_direct(C, A, D, alpha, beta) || return mul!(C, D, copy(A), alpha, beta)
    lmul!(D, _adjtrans_into!(C, A))
    isone(alpha) || rmul!(C, alpha)
    return C
end

# LinearAlgebra forms `D * S'` as `(S * D')'` and `S' * D` as `(D' * S)'`, scaling a copy of `S`
# and then transposing that. This scales each entry as it is transposed into the result, as
# `d * op(s)` or `op(s) * d`, the order dense `D * M'` and `M' * D` and `mul!` use, so the sign
# of a zero follows dense.
LinearAlgebra.mul(D::Diagonal{<:Union{Real,Complex}}, A::AdjOrTrans{<:Union{Real,Complex},<:SparseMatrixCSC}) =
    _diagadjtransmul(A, D, Val(true))
LinearAlgebra.mul(A::AdjOrTrans{<:Union{Real,Complex},<:SparseMatrixCSC}, D::Diagonal{<:Union{Real,Complex}}) =
    _diagadjtransmul(A, D, Val(false))
function _diagadjtransmul(A, D, ::Val{L}) where {L}
    L ? matmul_size_check(size(D), size(A)) : matmul_size_check(size(A), size(D))
    P, op, d = parent(A), wrapperop(A), D.diag
    T = L ? promote_op(matprod, eltype(d), eltype(A)) : promote_op(matprod, eltype(A), eltype(d))
    C = _adjtrans_dest(A, T)
    _computecolptrs_halfperm!(C, P)
    rvP, nzP = getrowval(P), getnzval(P)
    cpC, rvC, nzC = getcolptr(C), resize!(getrowval(C), nnz(P)), resize!(getnzval(C), nnz(P))
    @inbounds for j in axes(P, 2), k in nzrange(P, j)
        i = rvP[k]
        q = cpC[i + 1]
        rvC[q] = j
        nzC[q] = convert(T, _diagterm(Val(L), d, op(nzP[k]), j, i))
        cpC[i + 1] = q + 1
    end
    return C
end

# Scale the stored entries of `A` into `C`, which either is `A` or takes its pattern:
# `C[i, j] = op(A[i, j], d[j])` columnwise, `C[i, j] = op(d[i], A[i, j])` rowwise. The
# argument order of `op` is kept for non-commutative eltypes. The callers check that
# `length(d)` matches the scaled dimension and that `size(C) == size(A)`. When a value might
# not convert to `eltype(C)`, the values go to a new vector that `C` takes once all are written.
function _scalecols!(C::AbstractSparseMatrixCSC, A::AbstractSparseMatrixCSC, d::AbstractVector, op::F) where {F}
    Anzval = getnzval(A)
    direct = _storesafely(eltype(C), promote_op(op, eltype(A), eltype(d)))
    Cnzval = direct ? _takepattern!(C, A) : Vector{eltype(C)}(undef, nnz(A))
    @inbounds for col in axes(A, 2)
        dcol = d[col]
        for p in nzrange(A, col)
            Cnzval[p] = op(Anzval[p], dcol)
        end
    end
    direct || _storescaled!(C, A, Cnzval)
    return C
end

function _scalerows!(C::AbstractSparseMatrixCSC, A::AbstractSparseMatrixCSC, d::AbstractVector, op::F) where {F}
    Anzval = getnzval(A)
    Arowval = getrowval(A)
    direct = _storesafely(eltype(C), promote_op(op, eltype(d), eltype(A)))
    Cnzval = direct ? _takepattern!(C, A) : Vector{eltype(C)}(undef, nnz(A))
    @inbounds for col in axes(A, 2), p in nzrange(A, col)
        Cnzval[p] = op(d[Arowval[p]], Anzval[p])
    end
    direct || _storescaled!(C, A, Cnzval)
    return C
end

function _scalerows!(x::AbstractSparseVector, d::AbstractVector, op::F) where {F}
    xnzval = nonzeros(x)
    xnzind = nonzeroinds(x)
    direct = _storesafely(eltype(x), promote_op(op, eltype(d), eltype(x)))
    vals = direct ? xnzval : similar(xnzval)
    @inbounds for p in eachindex(xnzind, xnzval)
        vals[p] = op(d[xnzind[p]], xnzval[p])
    end
    direct || copyto!(xnzval, vals)
    return x
end

function _checkscaledims(C, A, D::Diagonal, dim::Int)
    n = size(A, dim)
    k = length(D.diag)
    n == k || throw(DimensionMismatch("A has size $(size(A)) but D has size ($k, $k)"))
    size(C) == size(A) || throw(DimensionMismatch("A has size $(size(A)) but C has size $(size(C))"))
    return nothing
end

function _checknonsingular(D::Diagonal)
    i = findfirst(iszero, D.diag)
    isnothing(i) || throw(SingularException(i))
    return nothing
end

function rmul!(A::AbstractSparseMatrixCSC, D::Diagonal)
    _checkscaledims(A, A, D, 2)
    LinearAlgebra.checkaliasing(A, D)
    return _scalecols!(A, A, D.diag, *)
end

function lmul!(D::Diagonal, A::AbstractSparseMatrixCSC)
    _checkscaledims(A, A, D, 1)
    LinearAlgebra.checkaliasing(A, D)
    return _scalerows!(A, A, D.diag, *)
end

function LinearAlgebra._rdiv!(C::AbstractSparseMatrixCSC, A::AbstractSparseMatrixCSC, D::Diagonal)
    _checkscaledims(C, A, D, 2)
    _checknonsingular(D)
    return _scalecols!(C, A, D.diag, /)
end

rdiv!(A::AbstractSparseMatrixCSC, D::Diagonal) =
    (LinearAlgebra.checkaliasing(A, D); LinearAlgebra._rdiv!(A, A, D))

# `C` may be `A`, as in the 2-argument `ldiv!(D, A)`
function ldiv!(C::AbstractSparseMatrixCSC, D::Diagonal, A::AbstractSparseMatrixCSC)
    LinearAlgebra.checkaliasing(C, D)
    _checkscaledims(C, A, D, 1)
    _checknonsingular(D)
    return _scalerows!(C, A, D.diag, \)
end

ldiv!(D::Diagonal, A::AbstractSparseMatrixCSC) = ldiv!(A, D, A)

function ldiv!(D::Diagonal, x::AbstractSparseVector)
    LinearAlgebra.checkaliasing(x, D)
    _checkscaledims(x, x, D, 1)
    _checknonsingular(D)
    return _scalerows!(x, D.diag, \)
end


# ---- Scaling by a number, and division by one ----

# An entry that is not stored multiplies to `0 * b`, which is not zero for an infinite or
# NaN `b`. An eltype without a `zero` (`Any`, a matrix type) has only its stored values scaled.
_storesall(A::AbstractSparseMatrixCSC) = nnz(A) == widelength(A)
_storesall(x::SparseVectorOrView) = nnz(x) == length(x)
_rmulkeepszeros(A, b::Number) = (z = _implicit_zero(A); z isa UnknownZero || _iszero(z * b) || _storesall(A))
_lmulkeepszeros(b::Number, A) = (z = _implicit_zero(A); z isa UnknownZero || _iszero(b * z) || _storesall(A))

function mul!(C::AbstractSparseMatrixCSC, A::AbstractSparseMatrixCSC, b::Number)
    size(A)==size(C) || throw(DimensionMismatch("A has size $(size(A)) but C has size $(size(C))"))
    (_is_fixed(C) || !_rmulkeepszeros(A, b)) && return broadcast!(*, C, A, b)
    _storesafely(eltype(C), promote_op(*, eltype(A), typeof(b))) ||
        return _storescaled!(C, A, view(getnzval(A), 1:nnz(A)) * b)
    mul!(_takepattern!(C, A), getnzval(A), b)
    C
end

function mul!(C::AbstractSparseMatrixCSC, b::Number, A::AbstractSparseMatrixCSC)
    size(A)==size(C) || throw(DimensionMismatch("A has size $(size(A)) but C has size $(size(C))"))
    (_is_fixed(C) || !_lmulkeepszeros(b, A)) && return broadcast!(*, C, b, A)
    _storesafely(eltype(C), promote_op(*, typeof(b), eltype(A))) ||
        return _storescaled!(C, A, b * view(getnzval(A), 1:nnz(A)))
    mul!(_takepattern!(C, A), b, getnzval(A))
    C
end

rmul!(A::AbstractSparseMatrixCSC, b::Number) =
    _rmulkeepszeros(A, b) ? (rmul!(getnzval(A), b); A) : broadcast!(*, A, A, b)
lmul!(b::Number, A::AbstractSparseMatrixCSC) =
    _lmulkeepszeros(b, A) ? (lmul!(b, getnzval(A)); A) : broadcast!(*, A, b, A)

# an entry that is not stored divides to `0 / b`, which is not zero for a zero or NaN `b`
_divkeepszeros(A, b::Number) = nnz(A) == widelength(A) || _iszero(_densezero(A) / b)
rdiv!(A::Union{AbstractSparseMatrixCSC,AbstractCompressedVector}, b::Number) =
    _divkeepszeros(A, b) ? (rdiv!(nonzeros(A), b); A) : broadcast!(/, A, A, b)
ldiv!(b::Number, A::Union{AbstractSparseMatrixCSC,AbstractCompressedVector}) =
    _divkeepszeros(A, b) ? (ldiv!(b, nonzeros(A)); A) : broadcast!(\, A, b, A)

rmul!(x::SparseVectorOrView, a::Number) =
    _rmulkeepszeros(x, a) ? (rmul!(nonzeros(x), a); x) : broadcast!(*, x, x, a)
lmul!(a::Number, x::SparseVectorOrView) =
    _lmulkeepszeros(a, x) ? (lmul!(a, nonzeros(x)); x) : broadcast!(*, x, a, x)

(*)(x::SparseVectorOrView, a::Number) = _rmulkeepszeros(x, a) ?
    SparseVector(length(x), Vector(nonzeroinds(x)), nonzeros(x) * a) : x .* a
(*)(a::Number, x::SparseVectorOrView) = _lmulkeepszeros(a, x) ?
    SparseVector(length(x), Vector(nonzeroinds(x)), a * nonzeros(x)) : a .* x

function (/)(x::SparseVectorOrView, a::Number)
    # an entry that is not stored divides to `0 / a`, which is not zero for a zero or NaN `a`
    (iszero(a) || a != a) && return x ./ a
    return SparseVector(length(x), Vector(nonzeroinds(x)), nonzeros(x) / a)
end

# LinearAlgebra scales a unit triangular matrix by copying it into `similar` of the
# non-unit wrapper, which keeps a sparse parent's pattern with its values undefined, and
# then scaling the whole parent. Scale instead the sparse copy, which stores the diagonal
# and nothing outside the triangle.
for (T, UT) in ((:UpperTriangular, :UnitUpperTriangular), (:LowerTriangular, :UnitLowerTriangular))
    @eval begin
        (*)(A::$UT{<:Any,<:SparseMatrixCSCOrView}, x::Number) = $T(sparse(A)) * x
        (*)(x::Number, A::$UT{<:Any,<:SparseMatrixCSCOrView}) = x * $T(sparse(A))
        (/)(A::$UT{<:Any,<:SparseMatrixCSCOrView}, x::Number) = $T(sparse(A)) / x
        (\)(x::Number, A::$UT{<:Any,<:SparseMatrixCSCOrView}) = x \ $T(sparse(A))
    end
end


# ---- Dense matrix * sparse vector ----

# The kernels for a product with a sparse vector write `y` entry by entry, so the product
# for a fixed `y` is formed in a dense vector and copied, which checks it against the pattern
_mul_fixed!(y, tA, A, x, alpha, beta) = copyto!(y, mul!(Vector(y), tA, A, x, alpha, beta))

Base.@constprop :aggressive function mul!(y::AbstractVector, tA, A::StridedMatrix, x::AbstractSparseVector,
                                                        alpha::Number, beta::Number)
    _is_fixed(y) && return _mul_fixed!(y, tA, A, x, alpha, beta)
    tA_uc = _uppercase(tA)
    if tA_uc == 'N'
        _dense_spvec_mul!(y, A, x, alpha, beta)
    elseif tA_uc in ('T', 'C')
        _denseT_spvec_mul!(_tfun(tA_uc), y, A, x, alpha, beta)
    else
        _dense_spvec_mul!(y, wrap(A, tA), x, alpha, beta)
    end
    return y
end

function _dense_spvec_mul!(y::AbstractVector, A::AbstractMatrix, x::AbstractSparseVector, α::Number, β::Number)
    require_one_based_indexing(y, A, x)
    m, n = size(A)
    length(x) == n || throw(DimensionMismatch(
        "Matrix A has $n columns, but vector x has a length $(length(x))"))
    length(y) == m || throw(DimensionMismatch(
        "Matrix A has $m rows, but vector y has a length $(length(y))"))
    m == 0 && return
    β != one(β) && LinearAlgebra._rmul_or_fill!(y, β)
    _iszero(α) && return

    xnzind = nonzeroinds(x)
    xnzval = nonzeros(x)
    @inbounds for i = 1:length(xnzind)
        v = xnzval[i]
        if _isnotzero(v)
            j = xnzind[i]
            αv = v * α
            for r = 1:m
                y[r] += A[r,j] * αv
            end
        end
    end
end

function _denseT_spvec_mul!(tfun::Function,
                            y::AbstractVector, A::StridedMatrix, x::AbstractSparseVector,
                            α::Number, β::Number)
    require_one_based_indexing(y, A, x)
    n, m = size(A)
    length(x) == n || throw(DimensionMismatch(
        "Matrix A has $n rows, but vector x has a length $(length(x))"))
    length(y) == m || throw(DimensionMismatch(
        "Matrix A has $m columns, but vector y has a length $(length(y))"))
    m == 0 && return
    β != one(β) && LinearAlgebra._rmul_or_fill!(y, β)
    _iszero(α) && return

    xnzind = nonzeroinds(x)
    xnzval = nonzeros(x)
    _nnz = length(xnzind)
    _nnz == 0 && return

    Ty = promote_op(matprod, eltype(A), eltype(x))
    @inbounds for j = 1:m
        s = zero(Ty)
        for i = 1:_nnz
            s += tfun(A[xnzind[i], j]) * xnzval[i]
        end
        y[j] += s * α
    end
    return
end

# A triangle, of any parent and under any wrapper character, takes the kernel for any matrix,
# whose `getindex` leaves out the other triangle. A direct call with a character would
# otherwise take LinearAlgebra's generic kernel, which visits every entry of `x`.
LinearAlgebra._mul!(y::AbstractVector, A::UpperOrLowerTriangular, x::AbstractSparseVector,
                    alpha::Number, beta::Number) = _tri_spvec_mul!(y, A, x, alpha, beta)
Base.@constprop :aggressive mul!(y::AbstractVector, tA, A::UpperOrLowerTriangular, x::AbstractSparseVector,
                                 alpha::Number, beta::Number) = _tri_spvec_mul!(y, wrap(A, tA), x, alpha, beta)
function _tri_spvec_mul!(y, A, x, alpha, beta)
    _is_fixed(y) && return copyto!(y, _tri_spvec_mul!(Vector(y), A, x, alpha, beta))
    _dense_spvec_mul!(y, A, x, alpha, beta)
    return y
end


# ---- Sparse matrix * sparse vector, dense result ----

# * and mul!
mul!(y::AbstractVector, tA, A::AbstractSparseMatrixCSC, x::AbstractSparseVector, alpha::Number, beta::Number) =
    _sp_spvec_mul_dispatch!(y, tA, A, x, alpha, beta)
# disambiguates against the sparse matrix times dense vector method
mul!(y::StridedVector, tA, A::AbstractSparseMatrixCSC, x::AbstractSparseVector, alpha::Number, beta::Number) =
    _sp_spvec_mul_dispatch!(y, tA, A, x, alpha, beta)
Base.@constprop :aggressive function _sp_spvec_mul_dispatch!(y, tA, A, x, alpha, beta)
    _is_fixed(y) && return _mul_fixed!(y, tA, A, x, alpha, beta)
    tA_uc = _uppercase(tA)
    if tA_uc == 'N'
        _sp_spvec_mul_dense!(y, A, x, alpha, beta)
    elseif tA_uc in ('T', 'C')
        tfun = _tfun(tA_uc)
        _spT_spvec_mul_dense!((a,b) -> tfun(a) * b, y, A, x, alpha, beta)
    elseif tA_uc in ('S', 'H')
        # the stored triangle alone cannot be walked by the columns `x` selects
        _sp_spvec_mul_dense!(y, sparse(wrap(A, tA)), x, alpha, beta)
    else
        LinearAlgebra._generic_matvecmul!(y, 'N', wrap(A, tA), x, alpha, beta)
    end
    return y
end

function _sp_spvec_mul_dense!(y::AbstractVector, A::AbstractSparseMatrixCSC, x::AbstractSparseVector, α::Number, β::Number)
    require_one_based_indexing(y, A, x)
    m, n = size(A)
    length(x) == n || throw(DimensionMismatch(
        "Matrix A has $n columns, but vector x has a length $(length(x))"))
    length(y) == m || throw(DimensionMismatch(
        "Matrix A has $m rows, but vector y has a length $(length(y))"))
    _scale_dest!(y, α, β) || return

    xnzind = nonzeroinds(x)
    xnzval = nonzeros(x)
    Arowval = getrowval(A)
    Anzval = getnzval(A)

    @inbounds for i = 1:length(xnzind)
        v = xnzval[i]
        if _isnotzero(v)
            αv = v * α
            j = xnzind[i]
            for r = nzrange(A, j)
                y[Arowval[r]] += Anzval[r] * αv
            end
        end
    end
end

# `A' * x` dots each column of `A` with `x`. A loop over the columns pays a mispredicted exit
# for each, which outweighs a few stored entries, so the stored rows of `A` are scanned as one
# run instead, and the ones that `x` stores are summed into their columns, in the order of a
# merge. `x` is indexed by a bit per row with a running count per word, a quarter of a byte
# per row, or by a hash table of its rows where building the bits costs more than the hash
# table's lookups, which take about three times as long. Merging each column with `x` is left
# for an `x` that ends early: a step of a merge takes as long as the scan of four stored
# entries, and a column as long as that of `nnz(x) + 4`. The ranges were measured on an AMD
# EPYC 9354, up to 4*10^8 rows.
struct _SpvecBits
    words::Vector{UInt64}
    below::Vector{Int}
end
function _spvec_bits(m, xnzind)
    words = zeros(UInt64, ((m - 1) >> 6) + 1)
    for i in xnzind
        r = Int(i) - 1
        # `SparseVector` does not check its indices, and the merge only compares them
        0 <= r < m || return nothing
        @inbounds words[(r >> 6) + 1] |= one(UInt64) << (r & 63)
    end
    return _SpvecBits(words)
end
# with the count of the bits below each word
function _SpvecBits(words::Vector{UInt64})
    below = Vector{Int}(undef, length(words))
    c = 0
    @inbounds for w in eachindex(words)
        below[w] = c
        c += count_ones(words[w])
    end
    return _SpvecBits(words, below)
end
_spvec_count(pos::_SpvecBits) = isempty(pos.words) ? 0 : pos.below[end] + count_ones(pos.words[end])
# the number of set bits up to and including `bit`, of the word `w` that holds `word`
Base.@propagate_inbounds _spvec_rank(pos::_SpvecBits, w, word, bit) =
    pos.below[w] + count_ones(word & (bit - one(UInt64))) + 1
# at most half full; position 0 marks an empty slot
struct _SpvecSlots
    slots::Vector{Int}
    mask::Int
    shift::Int
end
@inline _spvec_slot(r, shift) = Int((Int(r) % UInt64 * 0x9E3779B97F4A7C15) >>> shift) + 1
function _spvec_slots(xnzind)
    bits = Base.top_set_bit(length(xnzind)) + 1
    mask = (1 << bits) - 1
    shift = 64 - bits
    slots = zeros(Int, 1 << bits)
    @inbounds for k in eachindex(xnzind)
        h = _spvec_slot(xnzind[k], shift)
        while slots[h] != 0
            h = (h & mask) + 1
        end
        slots[h] = k
    end
    return _SpvecSlots(slots, mask, shift)
end
function _spvec_positions(A, xnzind)
    m, n = size(A)
    k = length(xnzind)
    usehash = m >> 6 > 3nnz(A) + 4k
    4nnz(A) * (xnzind[end] / m) + n * (k + 4.0) <= nnz(A) && return nothing
    return usehash ? _spvec_slots(xnzind) : _spvec_bits(m, xnzind)
end
# 1 if `x` stores row `r`, and the position in `x` of a row it stores
Base.@propagate_inbounds function _spvec_has(pos::_SpvecBits, xnzind, r)
    r0 = Int(r) - 1
    return Int((pos.words[(r0 >> 6) + 1] >> (r0 & 63)) & one(UInt64))
end
Base.@propagate_inbounds function _spvec_index(pos::_SpvecBits, xnzind, r)
    r0 = Int(r) - 1
    w = (r0 >> 6) + 1
    return _spvec_rank(pos, w, pos.words[w], one(UInt64) << (r0 & 63))
end
Base.@propagate_inbounds _spvec_has(pos::_SpvecSlots, xnzind, r) = Int(_spvec_index(pos, xnzind, r) != 0)
Base.@propagate_inbounds function _spvec_index(pos::_SpvecSlots, xnzind, r)
    h = _spvec_slot(r, pos.shift)
    while true
        k = pos.slots[h]
        (k == 0 || xnzind[k] == r) && return k
        h = (h & pos.mask) + 1
    end
end

# Calls `out(j, s)` with the dot `s` of each column `j` of `A` with `x`, in the order of `j`;
# a column that shares no stored row with `x` may be left out. `tfun(a, b)` is the product of
# an entry of `A` and one of `x`.
function _spT_spvec_dots!(out::O, tfun::F, A::AbstractSparseMatrixCSC, x::AbstractSparseVector) where {O,F}
    xnzind = nonzeroinds(x)
    (isempty(xnzind) || size(A, 2) == 0) && return
    pos = _spvec_positions(A, xnzind)
    if pos === nothing
        _spcoldots_merge!(out, tfun, A, xnzind, nonzeros(x))
    else
        _spcoldots_scan!(out, tfun, A, pos, xnzind, nonzeros(x))
    end
    return
end
function _spcoldots_merge!(out::O, tfun::F, A, xnzind, xnzval) where {O,F}
    Arowval = getrowval(A)
    Anzval = getnzval(A)
    for j in axes(A, 2)
        s = _spdot_merge(tfun, Int(first(nzrange(A, j))), Int(last(nzrange(A, j))), Arowval, Anzval,
                         1, length(xnzind), xnzind, xnzval)
        out(j, s)
    end
end
function _spcoldots_scan!(out::O, tfun::F, A, pos::P, xnzind, xnzval) where {O,F,P}
    n = size(A, 2)
    colptr = getcolptr(A)
    Arowval = getrowval(A)
    Anzval = getnzval(A)
    z = _spdotzero(tfun, eltype(Anzval), eltype(xnzval))
    # the positions in a chunk are all written, so that the scan does not branch on a match
    L = 1024
    np = Int(colptr[n+1]) - 1
    hits = Vector{Int}(undef, min(L, np))
    j = 0
    jend = 1
    s = z
    @inbounds for lo in 1:L:np
        c = 0
        for p in lo:min(lo + L - 1, np)
            hits[c+1] = p
            c += _spvec_has(pos, xnzind, Arowval[p])
        end
        for i in 1:c
            p = hits[i]
            if p >= jend
                j != 0 && out(j, s)
                j = _spvec_nextcol(colptr, p, j, n)
                jend = Int(colptr[j+1])
                s = z
            end
            s += tfun(Anzval[p], xnzval[_spvec_index(pos, xnzind, Arowval[p])])
        end
    end
    j != 0 && out(j, s)
end
# the column that holds the stored position `p`, which lies past column `j`
@inline function _spvec_nextcol(colptr, p, j, n)
    lo = j + 1
    step = 1
    @inbounds while lo + step <= n && colptr[lo + step] <= p
        lo += step
        step <<= 1
    end
    return searchsortedlast(colptr, p, lo, min(lo + step, n), Base.Order.Forward)
end

function _spT_spvec_mul_dense!(tfun::F,
                          y::AbstractVector, A::AbstractSparseMatrixCSC, x::AbstractSparseVector,
                          α::Number, β::Number) where {F<:Function}
    require_one_based_indexing(y, A, x)
    m, n = size(A)
    length(x) == m || throw(DimensionMismatch(
        "Matrix A has $m rows, but vector x has a length $(length(x))"))
    length(y) == n || throw(DimensionMismatch(
        "Matrix A has $n columns, but vector y has a length $(length(y))"))
    _scale_dest!(y, α, β) || return
    # a column the scan leaves out still takes `0 * α`, as in a dense product
    z = _spdotzero(tfun, eltype(A), eltype(x))
    next = Ref(1)
    _spT_spvec_dots!(tfun, A, x) do j, s
        @inbounds for i in next[]:j-1
            y[i] += z * α
        end
        @inbounds y[j] += s * α
        next[] = j + 1
    end
    @inbounds for i in next[]:n
        y[i] += z * α
    end
end


# ---- Sparse matrix * sparse vector, sparse result ----

# Sparse matrix times sparse vector. `_sp_spvec_mul` takes the kernel for plain or adjoint CSC
# times an AbstractSparseVector, defined with the sparse vector products below, which stores
# no zeros. A view of a vector is read as the sparse vector it holds, and a view of a column
# range as its parent times `x` moved to those columns. A triangle takes
# `_sp_spvec_mul_spgemm`, with a range view read as the sparse vector it holds, and drops the
# zeros the same way. Other AbstractSparseVectors times a view or a wrapper take the generic
# product.
_spvec_operand(x::Union{AbstractCompressedVector,SparseColumnView,SparseVectorView}) = x
_spvec_operand(x::SparseVectorPartialView) = _sparsevector(x)
_sp_spvec_mul(A::AbstractSparseMatrixCSC, x) = _sp_spvec_mul(A, _sparsevector(x))
function _sp_spvec_mul(A::SparseMatrixCSCView, x)
    n = size(A, 2)
    length(x) == n || throw(DimensionMismatch(
        lazy"Matrix A has $n columns, but vector x has a length $(length(x))"))
    P = parent(A)
    xs = _sparsevector(x)
    off = first(parentindices(A)[2]) - 1
    return _sp_spvec_mul(P, SparseVector(size(P, 2), nonzeroinds(xs) .+ off, nonzeros(xs)))
end
_sp_spvec_mul(A::SparseTriangular, x) = dropzeros!(_sp_spvec_mul_spgemm(A, _spvec_operand(x)))

function _sp_spvec_mul(A::AbstractSparseMatrixCSC, x::AbstractSparseVector)
    require_one_based_indexing(A, x)
    m, n = size(A)
    # counting misses the cache once per entry of `x`, which a product that will take the
    # dense path should not pay; the average column length rules most of those out
    cutoff = 3m ÷ 10
    if m >= 64 && length(x) == n && nnz(A) * (length(nonzeroinds(x)) / max(n, 1)) < cutoff
        flops = _spmv_flops(A, x)
        flops < m >> 11 && return _sp_spvec_mul_hash(A, x, flops)
        flops < cutoff && return _sp_spvec_mul_rank(A, x)
    end
    T = promote_op(matprod, eltype(A), eltype(x))
    return _dense2sparsevec(T, mul!(Vector{T}(undef, m), A, x), min(nnz(A), m))
end

_sp_spvec_mul(xA::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}, x::AbstractSparseVector) =
    _spT_spvec_mul_sparse((a,b) -> wrapperop(xA)(a) * b, parent(xA), x, promote_op(matprod, eltype(xA), eltype(x)))

# The dense path costs O(m) however few rows the product touches, and allocates a vector of
# length m. With `f` products of stored entries there are two ways around it, whose ranges
# were measured on an AMD EPYC 9354, with GC, up to 10^8 rows:
# - below `f < m/2048`, a hash table of the rows touched, which takes nothing of length m.
# - below `f < 3m/10`, a bit per row with a running count per word, so that a row's position in
#   the result is the number of bits below it. It takes two walks of the columns, but sorts
#   nothing, and its only work space is a quarter of a byte per row. Around 10^4 rows, where
#   the dense vector stays in cache, it loses to the dense path from about `m/3`.
# Below 64 rows the dense vector takes under 512 bytes and is the fastest.
# The result is the one the dense path gives: `x`'s stored zeros are skipped, and entries
# that cancel are not stored.
function _spmv_flops(A, x)
    flops = 0
    @inbounds for j in nonzeroinds(x)
        flops += length(nzrange(A, j))
    end
    return flops
end

function _sp_spvec_mul_hash(A, x, flops)
    T = promote_op(matprod, eltype(A), eltype(x))
    xnzind = nonzeroinds(x)
    xnzval = nonzeros(x)
    Arowval = getrowval(A)
    Anzval = getnzval(A)
    # at most half full; row 0 marks an empty slot
    bits = Base.top_set_bit(flops) + 1
    mask = (1 << bits) - 1
    shift = 64 - bits
    slotrow = zeros(Int, 1 << bits)
    slotval = Vector{T}(undef, 1 << bits)
    ynzind = Vector{Int}(undef, flops)
    z = zero(T)
    nrows = 0
    @inbounds for i in eachindex(xnzind)
        v = xnzval[i]
        _isnotzero(v) || continue
        for p in nzrange(A, xnzind[i])
            r = Int(Arowval[p])
            h = _spvec_slot(r, shift)
            while true
                key = slotrow[h]
                if key == r
                    slotval[h] += Anzval[p] * v
                    break
                elseif key == 0
                    slotrow[h] = r
                    slotval[h] = z + Anzval[p] * v
                    nrows += 1
                    ynzind[nrows] = r
                    break
                end
                h = (h & mask) + 1
            end
        end
    end
    resize!(ynzind, nrows)
    sort!(ynzind, QuickSort, Base.Order.Forward)
    ynzval = Vector{T}(undef, nrows)
    @inbounds for k in 1:nrows
        r = ynzind[k]
        h = _spvec_slot(r, shift)
        while slotrow[h] != r
            h = (h & mask) + 1
        end
        ynzval[k] = slotval[h]
    end
    return dropzeros!(SparseVector(size(A, 1), ynzind, ynzval))
end

function _sp_spvec_mul_rank(A, x)
    m = size(A, 1)
    T = promote_op(matprod, eltype(A), eltype(x))
    xnzind = nonzeroinds(x)
    xnzval = nonzeros(x)
    Arowval = getrowval(A)
    Anzval = getnzval(A)
    words = zeros(UInt64, ((m - 1) >> 6) + 1)
    @inbounds for i in eachindex(xnzind)
        _isnotzero(xnzval[i]) || continue
        for p in nzrange(A, xnzind[i])
            r = Int(Arowval[p]) - 1
            words[(r >> 6) + 1] |= UInt64(1) << (r & 63)
        end
    end
    pos = _SpvecBits(words)
    nrows = _spvec_count(pos)
    ynzind = Vector{Int}(undef, nrows)
    ynzval = zeros(T, nrows)
    k = 0
    @inbounds for w in eachindex(words)
        word = words[w]
        while word != 0
            k += 1
            ynzind[k] = ((w - 1) << 6) + trailing_zeros(word) + 1
            word &= word - one(word)
        end
    end
    @inbounds for i in eachindex(xnzind)
        v = xnzval[i]
        _isnotzero(v) || continue
        for p in nzrange(A, xnzind[i])
            r = Int(Arowval[p]) - 1
            w = (r >> 6) + 1
            ynzval[_spvec_rank(pos, w, words[w], one(UInt64) << (r & 63))] += Anzval[p] * v
        end
    end
    return dropzeros!(SparseVector(m, ynzind, ynzval))
end

# exploit _sp_sp_mul_sparse for sparse vectors and column views
function _sp_spvec_mul_spgemm(A, B)
    _sp_sp_mul_sparse(A, B)[:,1]
end

function _spT_spvec_mul_sparse(tfun::F, A::AbstractSparseMatrixCSC{TvA,TiA}, x::AbstractSparseVector{TvX,TiX},
                         Tv = promote_op(matprod, TvA, TvX)) where {F<:Function,TvA,TiA,TvX,TiX}
    require_one_based_indexing(A, x)
    m, n = size(A)
    length(x) == m || throw(DimensionMismatch(
        "Matrix A has $m rows, but vector x has a length $(length(x))"))
    ynzind = Vector{promote_type(TiA, TiX)}()
    ynzval = Vector{Tv}()
    # the columns met, if the stored rows of `A` are spread evenly
    est = min(n, ceil(Int, nnz(A) * (length(nonzeroinds(x)) / max(m, 1))))
    sizehint!(ynzind, est)
    sizehint!(ynzval, est)
    _spT_spvec_dots!((j, s) -> _isnotzero(s) && (push!(ynzind, j); push!(ynzval, s)), tfun, A, x)
    return SparseVector(n, ynzind, ynzval)
end
