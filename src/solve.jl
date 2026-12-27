# This file is a part of Julia. License is MIT: https://julialang.org/license

# Solves: `\`, `/`, `ldiv!` and `factorize` with a sparse matrix, a sparse triangle or a
# sparse vector, and the kernels behind them. Division by a number or a `Diagonal` scales the
# stored entries, so it lives with the products in `matmul.jl`. The factorizations belong to
# the SuiteSparse solvers, in JuliaSparse/SuiteSparse.jl, and are reached only through the
# generic `lu`, `qr`, `lq`, `cholesky`, `factorize` and `\`, except the kernels written in
# Julia for a sparse right-hand side, the triangular solve and `sparselu`, in `sparselu.jl`.
# Sparse `lu` picks here the eltype a matrix is factorized in and the solver that factorizes
# it, and the determinant of a Hermitian matrix the factorization that it is taken from.
# Every route asks `_defaultsolver` of `solvers.jl` for the solver, which is the project's
# where the project names one, so that `\`, `factorize` and the determinants take the solver
# that `lu` and `cholesky` take.
#
# The solvers, those of SuiteSparse.jl among them, plug into the interface in `solvers.jl`,
# and the fill-reducing orderings of `sparselu`, SuiteSparse.jl's AMD and COLAMD among them,
# into the one in `sparselu.jl`. Change either only with a paired PR there.
#
# Names: `_trimatdiv!` solves with a sparse triangle into a dense destination, and is what
# LinearAlgebra's `generic_trimatdiv!` calls; `_bystructure` picks the method of `\` and
# `factorize` from the structure of a sparse matrix, `_sparsematrix_ldiv` is that method for
# `\` with a dense right-hand side and `_sparse_rhs_solve` for a sparse one, and the other
# `_sparse_*` helpers convert its factor and solution; `_factorization_ldiv` and
# `_factorization_rdiv` are `\` and `/` of a factorization and a sparse right-hand side;
# `_symherm_ldiv` is `\` for a `Symmetric` or `Hermitian` matrix, and `_hermitian_ldiv` its
# method for one that the default solver of `cholesky` takes, with `_hermitian_factorize` and
# `_symherm_factorize` the factorizations `factorize` returns for them; `_symherm_det`,
# `_symherm_logdet` and `_symherm_logabsdet` are `det`, `logdet` and `logabsdet` of a
# `Symmetric` or `Hermitian` matrix, and `_symherm_bysolver` chooses them;
# `_rdiv_factorization!` is `rdiv!` with a factorization of a solver, or its adjoint or transpose.
#
# Sections, in order:
# - Result containers for `\` and `/`
# - Sparse triangle \ dense
# - Dense triangle \ sparse vector
# - Sparse matrix \ dense: the method by structure
# - Sparse \ sparse and sparse / sparse triangle: a sparse solution
# - Sparse `lu`: the solver by eltype
# - `factorize`
# - `det` and `logabsdet` of a matrix of a narrow eltype
# - `det`, `logdet` and `logabsdet` of a Hermitian matrix
# - `rdiv!` with a factorization


# ---- Result containers for `\` and `/` ----

matop_dest(::typeof(\), A, b::AbstractSparseVector) =
    Vector{promote_op(\, eltype(A), eltype(b))}(undef, length(b))
matop_dest(::typeof(\), A::UnitUpperOrUnitLowerTriangular, b::AbstractSparseVector) =
    Vector{LinearAlgebra._inner_type_promotion(\, eltype(A), eltype(b))}(undef, length(b))
matop_dest(::typeof(\), A::Diagonal, b::AbstractSparseVector) =
    similar(b , promote_op(\, eltype(A), eltype(b)))
# solves return dense
matop_dest(::typeof(\), A, B::QuasiSparseMatrix) =
    Matrix{promote_op(\, eltype(A), eltype(B))}(undef, size(B))
# a `Diagonal` keeps the structure of the sparse operand, and its triangle
matop_dest(::typeof(\), A::Diagonal, B::QuasiSparseMatrix) =
    B isa SparseAdjOrTransTriangular ? similar(B, promote_op(\, eltype(A), eltype(B))) :
                                       similar(B, promote_op(\, eltype(A), eltype(B)), size(B))
matop_dest(::typeof(\), A::UnitUpperOrUnitLowerTriangular, B::QuasiSparseMatrix) =
    Matrix{LinearAlgebra._inner_type_promotion(\, eltype(A), eltype(B))}(undef, size(B))
matop_dest(::typeof(/), A::QuasiSparseMatrix, B) =
    Matrix{promote_op(/, eltype(A), eltype(B))}(undef, size(A))
matop_dest(::typeof(/), A::QuasiSparseMatrix, B::UnitUpperOrUnitLowerTriangular) =
    Matrix{LinearAlgebra._inner_type_promotion(/, eltype(A), eltype(B))}(undef, size(A))
matop_dest(::typeof(/), A::QuasiSparseMatrix, B::Diagonal) =
    A isa SparseAdjOrTransTriangular ? similar(A, promote_op(/, eltype(A), eltype(B))) :
                                       similar(A, promote_op(/, eltype(A), eltype(B)), size(A))


# ---- Sparse triangle \ dense ----

_uconvert_copyto!(c, b, oA) = (c .= Ref(oA) .\ b)
_uconvert_copyto!(c::AbstractArray{T}, b::AbstractArray{T}, _) where {T} = copyto!(c, b)

LinearAlgebra.generic_trimatdiv!(C::StridedVecOrMat, uploc, isunitc, tfun::Function, A::SparseMatrixCSCOrView, B::AbstractVecOrMat) =
    _trimatdiv!(C, uploc == 'U', isunitc == 'U', tfun, A, B)
LinearAlgebra.generic_trimatdiv!(C::StridedVecOrMat, uploc, isunitc, ::Function, xA::AdjOrTrans{<:Any,<:SparseMatrixCSCOrView}, B::AbstractVecOrMat) =
    _trimatdiv!(C, uploc == 'U', isunitc == 'U', conj, parent(xA), B)

# C = M \ B for a triangle M of `f(A)`, solved column by column of A; C may be B.
# `F` keeps the method specialized on the forwarded `f`.
function _trimatdiv!(C, upper::Bool, unit::Bool, f::F, A, B) where {F<:Function}
    n = size(A, 2)
    size(B, 1) == n ||
        throw(DimensionMismatch(lazy"second dimension of left hand side A, $n, and first dimension of right hand side B, $(size(B, 1)), must be equal"))
    size(C) == size(B) ||
        throw(DimensionMismatch(lazy"size of output, $(size(C)), does not match size of right hand side, $(size(B))"))
    # solving in place overwrites the right-hand side, so a singular triangle is found
    # first; one with no right-hand side to meet it in is singular all the same
    if !unit && (C === B || isempty(B))
        j = _trisingular(upper, A)
        j == 0 || throw(LinearAlgebra.SingularException(j))
    end
    C !== B && _uconvert_copyto!(C, B, oneunit(eltype(A)))
    return upper ? _trimatdiv!(C, Val(true), unit, f, A, B) : _trimatdiv!(C, Val(false), unit, f, A, B)
end
# The position in the storage of `A` of the diagonal entry of column `j`, which is the last
# entry of the upper triangle and the first of the lower one, and whether it is stored. A
# matrix that stores one triangle only has it at the end of the column, with no search.
@inline function _tridiagindex(upper::Bool, ja, i1::Int, i2::Int, j::Int)
    i1 > i2 && return (upper ? i2 : i1), false
    ii = upper ? i2 : i1
    @inbounds ja[ii] == j && return ii, true
    ii = upper ? searchsortedlast(ja, j, i1, i2, Base.Order.Forward) :
                 searchsortedfirst(ja, j, i1, i2, Base.Order.Forward)
    return ii, i1 <= ii <= i2 && @inbounds(ja[ii]) == j
end
# The first column of `A` whose diagonal entry is not stored or is a stored zero, or 0.
function _trisingular(upper::Bool, A)
    aa = getnzval(A)
    ja = getrowval(A)
    ia = getcolptr(A)
    for j in 1:size(A, 2)
        ii, hasdiag = _tridiagindex(upper, ja, Int(ia[j]), Int(ia[j + 1]) - 1, j)
        hasdiag && !iszero(aa[ii]) || return j
    end
    return 0
end
# A diagonal entry that is not stored or is a stored zero is singular, as a zero on the
# diagonal of a dense triangle is, and the first such column is the one reported, whichever
# the sweep meets first. The elements of `A` multiply and divide from the left, as they do
# in `M * X == B`.
function _trimatdiv!(C, ::Val{upper}, unit::Bool, f::Function, A, B) where {upper}
    n = size(A, 2)
    aa = getnzval(A)
    ja = getrowval(A)
    ia = getcolptr(A)
    direct = f === identity || f === conj
    for k in axes(B, 2), j in (upper == direct ? (n:-1:1) : (1:n))
        i1 = Int(ia[j])
        i2 = Int(ia[j + 1]) - 1
        if direct
            ii, hasdiag = _tridiagindex(upper, ja, i1, i2, j)
            cj = C[j,k]
            if hasdiag
                if !unit
                    d = f(aa[ii])
                    iszero(d) && throw(LinearAlgebra.SingularException(_trisingular(upper, A)))
                    cj = LinearAlgebra._ustrip(d) \ cj
                    C[j,k] = cj
                end
                ii += upper ? -1 : 1
            elseif !unit
                throw(LinearAlgebra.SingularException(_trisingular(upper, A)))
            end
            for i in (upper ? (ii:-1:i1) : (ii:i2))
                C[ja[i],k] -= LinearAlgebra._ustrip(f(aa[i])) * cj
            end
        else
            akku = C[j,k]
            done = false
            for ii in (upper ? (i1:i2) : (i2:-1:i1))
                jai = Int(ja[ii])
                d = upper ? j - jai : jai - j
                if d > 0
                    akku -= f(aa[ii]) * C[jai,k]
                elseif d == 0
                    if unit
                        akku = oneunit(eltype(A)) \ akku
                    else
                        a = f(aa[ii])
                        iszero(a) && throw(LinearAlgebra.SingularException(_trisingular(upper, A)))
                        akku = a \ akku
                    end
                    done = true
                    break
                else
                    break
                end
            end
            if !done && !unit
                throw(LinearAlgebra.SingularException(_trisingular(upper, A)))
            end
            C[j,k] = akku
        end
    end
    return C
end


# ---- Dense triangle \ sparse vector ----

# a triangular wrapper of a strided matrix, or of the adjoint or transpose of one: a view of
# its diagonal block is again strided, so the solve on the block can reach tuned BLAS; the
# generic LinearAlgebra methods handle every other backing
const StridedTriangularMaybeAdjOrTrans{T} =
    UpperOrLowerTriangular{T,<:Union{StridedMatrix, AdjOrTrans{<:Any,<:StridedMatrix}}}

# the indices of the solution that a triangular solve with right-hand side `b` can touch: a
# lower triangular solve reads nothing above the first stored entry, an upper one nothing
# below the last, and the rest of the solution is zero
_activerange(::LowerOrUnitLowerTriangular, b::AbstractCompressedVector) =
    Int(first(nonzeroinds(b))):Int(length(b))
_activerange(::UpperOrUnitUpperTriangular, b::AbstractCompressedVector) =
    1:Int(last(nonzeroinds(b)))

# the diagonal block `xA[r, r]` as the same triangular wrapper over a strided view
_subblock(xA::StridedTriangularMaybeAdjOrTrans, r::AbstractUnitRange) = _rewrap(xA, _subblock(parent(xA), r))
_subblock(A::StridedMatrix, r::AbstractUnitRange) = view(A, r, r)
_subblock(A::AdjOrTrans{<:Any,<:StridedMatrix}, r::AbstractUnitRange) = wrapperop(A)(view(parent(A), r, r))
for tri in (:LowerTriangular, :UnitLowerTriangular, :UpperTriangular, :UnitUpperTriangular)
    @eval _rewrap(::$tri, A::AbstractMatrix) = $tri(A)
end

# What a dense triangular solve checks whatever the right-hand side holds: the shapes, and
# that no diagonal entry is zero. The solve on the active block alone sees neither a
# right-hand side of another length nor the diagonal outside the block.
function _checktrisolve(xA::UpperOrLowerTriangular, b::AbstractVector)
    n = LinearAlgebra.checksquare(xA)
    length(b) == n || throw(DimensionMismatch(LazyString(
        "the triangular matrix has ", n, " rows but the right-hand side has length ", length(b))))
    xA isa UnitUpperOrUnitLowerTriangular && return nothing
    A = parent(xA)
    for i in 1:n
        iszero(A[i, i]) && throw(SingularException(i))
    end
    return nothing
end

# the eltype of the solution of a triangular solve: a unit triangle does not divide
_trisolve_eltype(xA::UpperOrLowerTriangular{TA}, ::AbstractVector{Tb}) where {TA<:Number,Tb<:Number} =
    xA isa UnitUpperOrUnitLowerTriangular ?
        typeof(zero(TA)*zero(Tb) + zero(TA)*zero(Tb)) :
        typeof((zero(TA)*zero(Tb) + zero(TA)*zero(Tb))/one(TA))

function \(xA::StridedTriangularMaybeAdjOrTrans{TA}, b::AbstractCompressedVector{Tb}) where {TA<:Number,Tb<:Number}
    _checktrisolve(xA, b)
    TAb = _trisolve_eltype(xA, b)
    r = convert(Array{TAb}, b)
    if nnz(b) != 0
        active = _activerange(xA, b)
        LinearAlgebra.ldiv!(convert(AbstractArray{TAb}, _subblock(xA, active)), view(r, active))
    end
    return r
end

function ldiv!(xA::StridedTriangularMaybeAdjOrTrans, b::AbstractCompressedVector)
    LinearAlgebra.checkaliasing(b, xA)
    _checktrisolve(xA, b)
    nnz(b) == 0 && return b
    active = _activerange(xA, b)
    # a solution that may not convert to the eltype of `b` is solved out of place and checked,
    # so that a failed conversion throws before `b` takes the dense pattern
    if eltype(xA) <: Number && eltype(b) <: Number && !_storesafely(eltype(b), _trisolve_eltype(xA, b))
        x = view(xA \ b, active)
        _checkconvertible(eltype(b), x)
        copyto!(view(nonzeros(b), _densify!(b, active)), x)
        return b
    end
    # store the whole active section up front rather than entry by entry during the solve,
    # which also lets the solve run on a dense vector and reach tuned BLAS
    stored = _densify!(b, active)
    LinearAlgebra.ldiv!(_subblock(xA, active), view(nonzeros(b), stored))
    return b
end

"""
    _densify!(x::AbstractCompressedVector, active::AbstractUnitRange{Int})

Make every index of `active` a stored entry of `x`, filling the new ones with zero, and
return the range of storage positions that then holds `x[active]`. A fixed pattern cannot
grow, so it must already cover `active`, which is checked before anything is written.
"""
function _densify!(x::AbstractCompressedVector, active::AbstractUnitRange{Int})
    inds = nonzeroinds(x)
    vals = nonzeros(x)
    k1 = searchsortedfirst(inds, first(active))
    k2 = searchsortedlast(inds, last(active))
    extra = length(active) - (k2 - k1 + 1)
    extra == 0 && return k1:k2
    _is_fixed(x) && throw(ArgumentError(LazyString("the pattern of the fixed sparse vector does not cover the entries ",
        first(active), ":", last(active), " that the in-place triangular solve stores; `A \\ b` returns a dense solution")))
    oldnnz = length(inds)
    resize!(inds, oldnnz + extra)
    resize!(vals, oldnnz + extra)
    for k in oldnnz:-1:k2+1
        inds[k+extra] = inds[k]
        vals[k+extra] = vals[k]
    end
    # spread the stored entries of the active section over their new positions from the
    # back, so that no entry is overwritten before it has been moved
    src = k2
    for i in last(active):-1:first(active)
        dst = k1 + (i - first(active))
        if src >= k1 && inds[src] == i
            vals[dst] = vals[src]
            src -= 1
        else
            vals[dst] = 0
        end
        inds[dst] = i
    end
    return k1:k2+extra
end


# ---- Sparse matrix \ dense: the method by structure ----

# An integer matrix takes the sparse `lu` branch of `\` and `factorize` below directly, which
# converts to floating point like dense `\` does: no solver takes its `cholesky`, so its
# Hermitian branch would come to the same LU of the full matrix through a copy. Every other
# eltype is solved as a `Hermitian` wrapper, which the solvers take, or else LinearAlgebra.
_hermitian_solve(A::AbstractSparseMatrixCSC) =
    !(eltype(A) <: Union{Integer, Complex{<:Integer}}) && ishermitian(A)

# `\` and `factorize` choose their method from the structure of `A`: the function for the
# branch that `A` falls in is applied to `A`. Every branch is a separate function, so that
# each caller's result stays inferrable.
function _bystructure(A::AbstractSparseMatrixCSC, diagonal, lower, upper, hermitian, square, tall, wide)
    m, n = size(A)
    if m == n
        if istril(A)
            return istriu(A) ? diagonal(A) : lower(A)
        elseif istriu(A)
            return upper(A)
        elseif _hermitian_solve(A)
            return hermitian(A)
        end
        return square(A)
    end
    return m > n ? tall(A) : wide(A)
end

# the solution is dense, so a diagonal is densified for the solve
_solve_factor(F) = F
_solve_factor(D::Diagonal) = Diagonal(Vector(diag(D)))
_sparse_solve(op, F, B) = \(op(_solve_factor(F)), B)
# LinearAlgebra's QR factorization, of the dense copy of a matrix that no solver takes, has an
# adjoint but, for a complex matrix, no transpose: transpose(A) \ B is conj(A' \ conj(B))
_sparse_solve(::typeof(transpose), F::Union{QR{<:Complex},LinearAlgebra.QRCompactWY{<:Complex}}, B) =
    conj!(adjoint(F) \ conj(B))
# The eltype that dense `\` gives, or `nothing` for an abstract eltype, which has no `one` and
# whose solution is returned as the solver gives it
_ldiv_eltype(A, B) = isconcretetype(eltype(A)) && isconcretetype(eltype(B)) ?
    typeof(one(eltype(A)) \ one(eltype(B))) : nothing
# the same in floating point, for a matrix that is converted to floating point to be solved
_float_ldiv_eltype(A, B) = _float_eltype(_ldiv_eltype(A, B))
_float_eltype(T::Type) = float(T)
_float_eltype(::Nothing) = nothing
# The solution of `op(A) \ B` with the factorization `F` of `A` has the eltype of dense `\`,
# converted to floating point where `F` works in floating point: a solver may factorize a
# matrix of rationals in floating point, or a narrower float in double precision, but the
# solution keeps the precision of `A` and `B`. A factorization in any other arithmetic, such as
# that of dual numbers, gives the eltype of dense `\` itself, which need not have a `float`.
_sparse_solversolve(op::O, F, A, B) where {O} =
    _convert_solution(_solution_eltype(eltype(F), A, B), _sparse_solve(op, F, B))
_solution_eltype(::Type{<:Union{AbstractFloat,Complex{<:AbstractFloat}}}, A, B) = _float_ldiv_eltype(A, B)
_solution_eltype(::Type, A, B) = _ldiv_eltype(A, B)
_convert_solution(T, X) = convert(AbstractArray{T}, X)
_convert_solution(::Nothing, X) = X
# The QR and LQ factorizations work in floating point, in the precision of the matrix, so a
# matrix of a narrower eltype than the floating-point solution is converted before it is
# factorized.
_qr_matrix(A, B) = _qr_matrix(A, _float_ldiv_eltype(A, B))
_qr_matrix(A, T::Type) = convert(AbstractMatrix{promote_type(float(eltype(A)), real(T))}, A)
_qr_matrix(A, ::Nothing) = A

# `op(A) \ B` for a sparse `A`, where `op` is `identity`, `adjoint` or `transpose`. A tall
# `A` takes the QR factorization; a tall `op(A)`, for a wide `A`, needs that of `op(A)`
# itself, while a wide `op(A)` takes the LQ factorization of `A`, or its QR when `op` is
# a transpose or adjoint, either of which gives the minimum-norm solution.
# A Hermitian `A` is solved as `Hermitian(A)`, which a solver may take, unless `hermitian`
# is `false`, when it takes the LU factorization as any other square matrix. Where no solver
# takes `lu` of `A` but `GenericSparseLU`, that is `sparselu`, in the arithmetic of `A`, as
# the dense `\` factorizes it, Hermitian or not unless a solver takes its `cholesky`.
function _sparsematrix_ldiv(op::F, A::AbstractSparseMatrixCSC, B::AbstractVecOrMat,
                            ::Val{hermitian} = Val(true)) where {F,hermitian}
    require_one_based_indexing(A, B)
    solve = X -> _sparse_solve(op, X, B)
    solversolve = X -> _sparse_solversolve(op, X, A, B)
    square = A -> solversolve(lu(A))
    # `hermitian = false` is the full matrix of a `Symmetric` or `Hermitian` one, which is
    # square, so that its solve compiles no route of a rectangular one, which may not trim
    tall = hermitian ? A -> solversolve(qr(_qr_matrix(A, B))) : _unreachable_rectangular
    wide = hermitian ? A -> _sparse_wide_ldiv(op, A, B) : _unreachable_rectangular
    # the solver of `cholesky` is asked for only once `A` is found to be Hermitian
    herm = hermitian ? A -> _hermitian_route(A) ? solve(Hermitian(A)) : square(A) : square
    return _bystructure(A, A -> solve(Diagonal(diag(A))), A -> solve(LowerTriangular(A)),
                        A -> solve(UpperTriangular(A)), herm, square, tall, wide)
end
# Whether `\` and `factorize` take a Hermitian `A` as `Hermitian(A)`: `lu` of its type has a
# default solver other than SparseArrays' own, or `cholesky` of it has one, or one that the
# project names. A matrix of an abstract eltype takes it too: `lu` narrows it to the values
# stored.
_hermitian_route(A::AbstractSparseMatrixCSC) =
    !(isconcretetype(eltype(A)) && _has_builtin_default(lu, SparseMatrixCSC{eltype(A),indtype(A)})) ||
    _cholesky_solves(eltype(A), indtype(A))
@noinline _unreachable_rectangular(A) =
    throw(DimensionMismatch(lazy"a Symmetric or Hermitian matrix is square, not $(size(A, 1))×$(size(A, 2))"))
_sparse_wide_ldiv(::typeof(identity), A, B) = _sparse_solversolve(identity, lq(_qr_matrix(A, B)), A, B)
_sparse_wide_ldiv(op, A, B) = _sparse_solversolve(identity, qr(op(_qr_matrix(A, B))), A, B)

\(A::AbstractSparseMatrixCSC, B::AbstractVecOrMat) = _sparsematrix_ldiv(identity, A, B)
\(xA::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}, B::AbstractVecOrMat) =
    _sparsematrix_ldiv(wrapperop(xA), parent(xA), B)
# A view, and the adjoint or transpose of one, is copied once, in O(nnz), into the matrix it
# stands for, and solved as that matrix with any right-hand side. LinearAlgebra's method would
# ask `qr` of a rectangular one for column pivoting, which a sparse `qr` does not take.
\(A::SparseMatrixCSCSubArray, B::AbstractVecOrMat) = SparseMatrixCSC(A) \ B
\(xA::AdjOrTrans{<:Any,<:SparseMatrixCSCSubArray}, B::AbstractVecOrMat) =
    wrapperop(xA)(SparseMatrixCSC(parent(xA))) \ B

\(A::Transpose{<:Complex,<:Hermitian{<:Complex,<:AbstractSparseMatrixCSC}}, B::VecOrMat) = copy(A) \ B

# `\` for a Hermitian matrix that a solver factorizes by `cholesky`, and whose `\` methods
# call this: the Cholesky factorization when `A` is positive definite, and otherwise the LU
# factorization of the full matrix.
function _hermitian_ldiv(A::HermOrSym{<:Any,<:SparseMatrixCSC}, B)
    T = typeof(one(eltype(A)) \ one(eltype(B)))
    F = cholesky(A; check = false)
    LinearAlgebra.issuccess(F) && return convert(AbstractArray{T}, \(F, B))
    return convert(AbstractArray{T}, \(lu(_symherm_full(A)), B))
end

# `\` for a `Symmetric` or `Hermitian` sparse matrix: a Hermitian matrix of floating-point
# numbers whose `cholesky` has a default solver other than SparseArrays' own, or one that the
# project names, which takes its index type, takes `_hermitian_ldiv`, and any other is solved
# as the full sparse matrix by its structure, with the LU where it is not triangular, as `\`
# of a sparse matrix that is not Hermitian.
# The right-hand sides are the strided ones, with a method for vectors and one for matrices,
# as in LinearAlgebra; any other, such as a range, keeps LinearAlgebra's method.
\(A::HermOrSym{<:Any,<:SparseMatrixCSCOrSubArray}, B::StridedVector) =
    _symherm_ldiv(_symherm_csc(A, eltype(A)), B)
\(A::HermOrSym{<:Any,<:SparseMatrixCSCOrSubArray}, B::Union{StridedMatrix,AdjOrTrans{<:Any,<:StridedVecOrMat}}) =
    _symherm_ldiv(_symherm_csc(A, eltype(A)), B)
# The solution is in floating point on every route, as it always has been, including the
# exact solve of a triangular or diagonal matrix of rationals, which `\` of the same
# `SparseMatrixCSC` returns in rationals.
function _symherm_ldiv(A, B)
    _cholesky_solves(A) && return _hermitian_ldiv(A, B)
    S = _symherm_full(A)
    return _convert_solution(_float_ldiv_eltype(S, B), _sparsematrix_ldiv(identity, S, B, Val(false)))
end
# the full matrix of `A`, with its indices widened to `Int` where `lu` of its floating-point
# type has a default solver for `Int` indices but not for the index type of `A`
function _symherm_full(A::HermOrSym)
    S = SparseMatrixCSC(A)
    T, Ti = eltype(S), indtype(S)
    return !_lu_solves(T, Ti) && _lu_solves(T, Int) ? convert(SparseMatrixCSC{T,Int}, S) : S
end
# Whether `\` of `A` takes `_hermitian_ldiv`: `A` is Hermitian, of floating-point numbers, and
# `cholesky` has a default solver for its type that keeps its index type. A matrix whose
# index type that solver would widen takes the LU, as it always has, and so does one whose
# default solver is `GenericSparseCholesky` or `DenseSolver` unless the project names it:
# the project's solver is taken here as by every other caller.
_cholesky_solves(A::HermOrSym) =
    A isa RealHermSymComplexHerm && _cholesky_solves(eltype(A), _solverindtype(A))
function _cholesky_solves(::Type{T}, ::Type{Ti}) where {T,Ti}
    T <: Union{AbstractFloat,Complex{<:AbstractFloat}} || return false
    MT = Hermitian{T,SparseMatrixCSC{T,Ti}}
    _keeps_builtin_route(cholesky, MT) && return false
    return _keepsindtype(sparse_matrixtype(cholesky, _defaultsolver(cholesky, MT), MT), Ti)
end
_keepsindtype(::Type{<:HermOrSym{<:Any,<:AbstractSparseMatrixCSC{<:Any,Ti}}}, ::Type{Ti}) where {Ti} = true
_keepsindtype(::Any, ::Type) = false

# `A` as the same wrapper of a `SparseMatrixCSC{T}`, which shares the buffers of a
# `SparseMatrixCSC` or a fixed pattern of one, and is a copy of any other parent
_symherm_csc(A::HermOrSym, ::Type{T}, ::Type{Ti} = _solverindtype(A)) where {T,Ti} =
    _symherm_wrap(A, convert(SparseMatrixCSC{T,Ti}, _cscparent(parent(A))))
_cscparent(P::AbstractSparseMatrixCSC) = _unsafe_unfix(P)
_cscparent(P) = SparseMatrixCSC(P)
_symherm_wrap(A::Symmetric, P) = Symmetric(P, sym_uplo(A.uplo))
_symherm_wrap(A::Hermitian, P) = Hermitian(P, sym_uplo(A.uplo))


# ---- Sparse \ sparse and sparse / sparse triangle: a sparse solution ----

# Whether the stored values of `A` are finite. The sparse kernels skip the parts of `A` that
# `B` does not reach, where a dense solve can turn an Inf or a NaN of `A` into a NaN of the
# solution, or throw; a matrix with one is solved as with a dense `B`, for the same result.
_allfinite(A::AbstractSparseMatrixCSC) = _allfinite(view(nonzeros(A), 1:nnz(A)))
# a view of columns stores its values in its parent; a value outside the view gives the same
# result on both routes
_allfinite(A::SparseMatrixCSCView) = _allfinite(parent(A))
# x - x is zero for a finite float and NaN otherwise; a sum without a branch, or an `init`,
# vectorizes
_allfinite(v::AbstractVector{<:Union{Base.IEEEFloat,Complex{<:Base.IEEEFloat}}}) =
    isempty(v) || iszero(sum(x -> x - x, v))
_allfinite(v::AbstractVector) = all(_isfinite, v)
_isfinite(x::Number) = isfinite(x)
_isfinite(x) = true

# A solution computed with a dense right-hand side, stored sparse. The assertion keeps the
# result inferred when inference gives up on the dense solve, as it does for an index type
# that the solvers do not take.
# A solution with more entries than `Ti` counts throws the error the sparse kernels throw.
function _sparse_solution(X, ::Type{T}, ::Type{Ti}) where {T,Ti}
    S = sparse(X)
    nnz(S) < typemax(Ti) || _throw_solution_overflow(Ti)
    return convert(SparseMatrixCSC{T,Ti}, S)::SparseMatrixCSC{T,Ti}
end

# The eltype a sparse right-hand side is solved in when `A` is factorized, and `A` in the
# eltype it is factorized in: floating point for rationals, as with a dense right-hand side.
const _RationalOrComplex = Union{Rational, Complex{<:Rational}}
_factoreltype(::Type{T}) where {T} = T
_factoreltype(::Type{T}) where {T<:_RationalOrComplex} = float(T)
_floatmatrix(A::AbstractSparseMatrixCSC) = A
_floatmatrix(A::AbstractSparseMatrixCSC{<:_RationalOrComplex}) =
    convert(SparseMatrixCSC{float(eltype(A)),indtype(A)}, A)

# `A \ B` for a sparse `B`: substitution for a triangular `A` and `sparselu` for any other
# square `A`, Hermitian or not, so that the result does not depend on the GPL solvers, unless
# the project names another solver of `lu`.
# Each branch returns the same sparse type, so the result is inferrable, except for rationals,
# whose triangle is solved exactly, as with a dense right-hand side. A rectangular `A`,
# or one that stores an Inf or a NaN, goes through its dense-right-hand-side solve.
function _sparse_rhs_solve(A::AbstractSparseMatrixCSC, B::SparseMatrixCSCOrView)
    require_one_based_indexing(A, B)
    m = size(A, 1)
    size(B, 1) == m ||
        throw(DimensionMismatch(lazy"the matrix has $m rows, but the right-hand side has $(size(B, 1))"))
    return _sparse_rhs_solve(A, B, _solve_eltype(eltype(A), eltype(B)), promote_type(indtype(A), _rhs_indtype(B)))
end
function _sparse_rhs_solve(A::AbstractSparseMatrixCSC, B::SparseMatrixCSCOrView, ::Type{T}, ::Type{Ti}) where {T,Ti}
    # As with a dense right-hand side, a triangle of rationals is solved exactly, while a matrix
    # of rationals that is factorized is factorized, and solved, in floating point: exact
    # elimination overflows `Rational{Int}`.
    Tf = _factoreltype(T)
    dense = A -> _sparse_solution(A \ Matrix(B), Tf, Ti)
    _allfinite(A) || return dense(A)
    lower = A -> _sptrisolve(A, true, false, B, T, Ti)
    square = A -> _sparse_rhs_lusolve(_floatmatrix(A), B, Tf, Ti)
    return _bystructure(A, lower, lower, A -> _sptrisolve(A, false, false, B, T, Ti), square,
                        square, dense, dense)
end
# The solve with the LU factorization of `A`: that of `sparselu`, which reaches only the
# blocks that `B` does, or of the project's solver of `lu` where the project names one that
# takes `A`, which solves through `sparse_ldiv` where it returns a `SparseFactorization`.
function _sparse_rhs_lusolve(A::AbstractSparseMatrixCSC, B, ::Type{Tf}, ::Type{Ti}) where {Tf,Ti}
    solver = _takes(lu, _projectsolver(lu), _solvertype(lu, A))
    (solver === nothing || solver isa GenericSparseLU) &&
        return _lusolve(_sparselu(A, nothing, :auto, true), B, Tf, Ti)
    F = lu(A; alg = solver)
    return _sparse_solution(F isa SparseFactorization ? F \ B : F \ Matrix(B), Tf, Ti)
end

# The kernels start the solution from the zero of its eltype, which an abstract eltype does
# not have, so a matrix or right-hand side of one is solved as with a dense right-hand side
_sparse_rhs_eltypes(A, B) = isconcretetype(eltype(A)) && isconcretetype(eltype(B))

function \(A::AbstractSparseMatrixCSC, B::SparseSolveRHS)
    _sparse_rhs_eltypes(A, B) || return A \ Array(B)
    return _rhs_shape(_sparse_rhs_solve(A, _rhs_matrix(B)), B)
end
for xformtype in (:Adjoint, :Transpose)
    @eval function \(A::($xformtype){<:Any,<:AbstractSparseMatrixCSC}, B::SparseSolveRHS)
        _sparse_rhs_eltypes(A, B) || return A \ Array(B)
        return _rhs_shape(_sparse_rhs_solve(copy(A), _rhs_matrix(B)), B)
    end
end
# a `Symmetric` or `Hermitian` wrapper, and the adjoint or transpose of one, are copied once,
# in O(nnz), into the matrix they stand for, as a view is for any right-hand side
\(A::HermOrSym{<:Any,<:SparseMatrixCSCOrColumnSubset}, B::SparseSolveRHS) = sparse(A) \ B
# LinearAlgebra's `B / A` solves with `adjoint(A)`, which wraps a complex `transpose(A)` twice
const _SparseNestedWrapper = Union{SparseMatrixCSCLazyConj,
    AdjOrTrans{<:Any,<:HermOrSym{<:Any,<:SparseMatrixCSCOrColumnSubset}},
    AdjOrTrans{<:Any,<:AdjOrTrans{<:Any,<:HermOrSym{<:Any,<:SparseMatrixCSCOrColumnSubset}}}}
\(A::_SparseNestedWrapper, B::SparseSolveRHS) = wrapperop(A)(sparse(parent(A))) \ B

_tri_eltype(A::UnitUpperOrUnitLowerTriangular, B) =
    LinearAlgebra._inner_type_promotion(\, eltype(A), eltype(B))
_tri_eltype(A, B) = _solve_eltype(eltype(A), eltype(B))

function \(A::SparseTriangular, B::SparseSolveRHS)
    _sparse_rhs_eltypes(A, B) || return A \ Array(B)
    Bm = _rhs_matrix(B)
    T = _tri_eltype(A, Bm)
    Ti = promote_type(indtype(A), _rhs_indtype(Bm))
    _allfinite(parent(A)) ||
        return _rhs_shape(_sparse_solution(A \ Matrix(Bm), T, Ti), B)
    X = _sptrisolve(parent(A), A isa LowerOrUnitLowerTriangular, A isa UnitUpperOrUnitLowerTriangular,
                    Bm, T, Ti)
    return _rhs_shape(X, B)
end
\(A::SparseAdjOrTransTriangular, B::SparseSolveRHS) = _sptriangular(A) \ B

# `B / T` for a sparse triangular `T` and a sparse `B` is sparse as well: X * T == B is
# transpose(T) * transpose(X) == transpose(B)
_sparsecsc(B::AbstractSparseMatrixCSC) = B
_sparsecsc(B::Union{SparseMatrixCSCColumnSubset,AdjOrTrans{<:Any,<:SparseMatrixCSCOrColumnSubset}}) = SparseMatrixCSC(B)
_sparsecsc(B::SparseMatrixCSCLazyConj) = _rhs_matrix(B)
function /(B::Union{SparseMatrixCSCOrColumnSubset,AdjOrTrans{<:Any,<:SparseMatrixCSCOrColumnSubset}},
           T::Union{SparseTriangular,SparseAdjOrTransTriangular})
    return copy(transpose(transpose(T) \ transpose(_sparsecsc(B))))
end

# `F \ B` and `B / F` for a factorization `F` that solves only a dense right-hand side, and a
# sparse `B`: the dense solution, stored sparse as `A \ B` stores it, in the index type that
# `F` and `B` promote to. A `SparseFactorization` takes these through `solvers.jl`.
# `_factorindtype(F)` is the index type of the factorization `F`, which `F'` and `transpose(F)`
# share. There is no fallback: a factorization without a method throws a `MethodError` here.
_factorindtype(F::Union{AdjointFactorization,TransposeFactorization}) = _factorindtype(parent(F))
function _factorization_ldiv(F, B::SparseSolveRHS)
    _sparse_rhs_eltypes(F, B) || return F \ Array(B)
    Bm = _rhs_matrix(B)
    T = _solve_eltype(eltype(F), eltype(Bm))
    Ti = promote_type(_factorindtype(F), _rhs_indtype(Bm))
    return _rhs_shape(_sparse_solution(F \ Matrix(Bm), T, Ti), B)
end
# `B / F` for a sparse `B` through `\` of the adjoints, X * F == B is F' * X' == B', or of the
# transposes where that unwraps `F`, as no solver takes the adjoint of a transpose
function _factorization_rdiv(B, F)
    op = F isa TransposeFactorization ? transpose : adjoint
    return copy(op(op(F) \ _sparsecsc(op(_rowmatrix(B)))))
end
_rowmatrix(B) = B
_rowmatrix(B::SparseRowVector) = SparseMatrixCSC(B)

# the `LU` with sparse factors that `lu` with a pivoting strategy gives for an eltype that no
# solver takes, from LinearAlgebra's method
const _LUSparseFactors = LU{<:Any,<:AbstractSparseMatrixCSC}
const _LUSparseFactorsOrWrapped = Union{_LUSparseFactors,AdjointFactorization{<:Any,<:_LUSparseFactors},
                                        TransposeFactorization{<:Any,<:_LUSparseFactors}}
_factorindtype(F::_LUSparseFactors) = indtype(F.factors)
\(F::_LUSparseFactorsOrWrapped, B::SparseSolveRHS) = _factorization_ldiv(F, B)
/(B::SparseRDivLHS, F::_LUSparseFactorsOrWrapped) = _factorization_rdiv(B, F)


# ---- Sparse `lu`: the solver by eltype ----

lu(A::AbstractSparseMatrixCSC; alg::Union{Nothing,SparseSolver} = nothing, kws...) =
    _solverfactorize(lu, alg, A; kws...)

# the eltype of a sparse matrix, or for an abstract one the type its stored values promote
# to, as LinearAlgebra's `_valeltype` gives it for a dense matrix, in O(nnz)
function _storedeltype(A::AbstractSparseMatrixCSC)
    T = eltype(A)
    isconcretetype(T) && return T
    V = Union{}
    nz = nonzeros(A)
    for j in axes(A, 2), k in nzrange(A, j)
        V = promote_type(V, typeof(nz[k]))
    end
    return V === Union{} ? T : V
end

# LinearAlgebra's generic `lu` of a wrapper or a view copies it into a sparse matrix, and hands
# that copy to this hook
LinearAlgebra._lu(A::AbstractSparseMatrixCSC; kwargs...) = lu(A; kwargs...)


# ---- `factorize` ----

# the factorization that `\` takes
function factorize(A::AbstractSparseMatrixCSC)
    return _bystructure(A, A -> Diagonal(diag(A)), A -> LowerTriangular(A), A -> UpperTriangular(A),
                        A -> _hermitian_route(A) ? factorize(Hermitian(A)) : lu(A), lu, qr, lq)
end

# a view is factorized as the matrix it stands for, as `\` solves it
function factorize(A::SparseMatrixCSCSubArray)
    S = SparseMatrixCSC(A)
    return factorize(S)
end

# A `Symmetric` or `Hermitian` sparse matrix is factorized as `\` solves it: by
# `_hermitian_factorize` where `\` takes `_hermitian_ldiv`, and otherwise as its full sparse
# matrix. LinearAlgebra's method would factorize it by Bunch-Kaufman, which `bunchkaufman`
# computes of a dense copy of the matrix, in O(n³) time, or by `lu` of the wrapper,
# which neither CHOLMOD nor the block triangular form of `sparselu` takes. A diagonal matrix
# gives the `Diagonal` that LinearAlgebra's method gives, built here so that its other
# branches, which `--trim` would compile, are not reached.
function factorize(A::HermOrSym{<:Any,<:SparseMatrixCSCOrSubArray})
    isdiag(A) && return Diagonal(convert(AbstractMatrix{float(eltype(A))}, A))
    S = _symherm_csc(A, eltype(A))
    return _cholesky_solves(S) ? _hermitian_factorize(S) : _symherm_factorize(S)
end
# the factorization that `_hermitian_ldiv` solves with: the Cholesky factorization when `A` is
# positive definite, its LDLᵀ factorization when that succeeds, and otherwise the LU
# factorization of the full matrix. The LDLᵀ factorization is a refactorization of the
# Cholesky one, which only a solver that computes `ldlt` too has; with another, a matrix
# that is not positive definite takes the LU factorization, as in `\`.
function _hermitian_factorize(A::HermOrSym{<:Any,<:AbstractSparseMatrixCSC})
    F = cholesky(A; check = false)
    LinearAlgebra.issuccess(F) && return F
    if _ldlt_refactorizes(_defaultsolver(cholesky, _solvertype(cholesky, A)), A)
        ldlt!(F, A; check = false)
        LinearAlgebra.issuccess(F) && return F
    end
    # an indefinite matrix may need pivoting, which only the LU does, as in `\`
    return lu(_symherm_full(A))
end
# whether `solver`, the solver of `cholesky` of `A`, computes `ldlt` of `A` too
_ldlt_refactorizes(solver, A) = _takes(ldlt, solver, _solvertype(ldlt, A)) !== nothing
# the factorization of the full matrix of `A`, as `\` takes it for one that no solver factorizes
# by `cholesky`: the LU factorization
_symherm_factorize(A::HermOrSym{<:Any,<:AbstractSparseMatrixCSC}) = lu(_symherm_full(A))


# ---- `det` and `logabsdet` of a matrix of a narrow eltype ----

# LinearAlgebra takes the determinant of a triangular matrix from its diagonal, in the eltype
# of the matrix, and of any other from its `lu`, which the solvers compute in double
# precision. Both are returned in the eltype of the matrix, as for a dense one, so that the
# result is inferred and its type does not depend on the stored values. `logdet` follows
# `logabsdet`.
const _NarrowFloat = Union{Float16, Float32, ComplexF16, ComplexF32}
const _NarrowSparseMatrix = Union{SparseMatrixCSCOrSubArray{<:_NarrowFloat},
                                  AdjOrTrans{<:_NarrowFloat,<:SparseMatrixCSCOrSubArray}}
function LinearAlgebra.det(A::_NarrowSparseMatrix)
    (istriu(A) || istril(A)) && return det(UpperTriangular(A))
    return convert(eltype(A), det(lu(A; check = false)))
end
function LinearAlgebra.logabsdet(A::_NarrowSparseMatrix)
    (istriu(A) || istril(A)) && return logabsdet(UpperTriangular(A))
    d, s = logabsdet(lu(A; check = false))
    return convert(real(eltype(A)), d), convert(eltype(A), s)
end


# ---- `det`, `logdet` and `logabsdet` of a Hermitian matrix ----

# LinearAlgebra takes these of a `Symmetric` or `Hermitian` matrix from its Bunch-Kaufman
# factorization, of a dense copy of a sparse matrix, or from `lu` of the wrapper,
# which only `GenericSparseLU` takes. A matrix of a concrete eltype takes the factorization
# that `\` takes instead, in its floating-point type.
# Where that type has a default solver for `lu`, with the index type of `A` or with `Int`,
# that is the Cholesky factorization when `A` is positive definite, and otherwise the LU
# factorization of the full matrix; a complex symmetric matrix, which is not Hermitian, takes
# the LU factorization. Without one, it is the LU factorization of the full matrix by
# `sparselu`, whose `det` is the product of its pivots, as that of LinearAlgebra's `LU`. A
# matrix of an abstract eltype keeps LinearAlgebra's factorization.
for (f, g) in ((:det, :_symherm_det), (:logdet, :_symherm_logdet), (:logabsdet, :_symherm_logabsdet))
    @eval begin
        LinearAlgebra.$f(A::RealHermSymComplexHerm{<:Real,<:SparseMatrixCSCOrSubArray}) = _symherm_bysolver($g, $f, A)
        LinearAlgebra.$f(A::Symmetric{<:Complex,<:SparseMatrixCSCOrSubArray}) = _symherm_bysolver($g, $f, A)
    end
end
function _symherm_bysolver(g::G, f::F, A) where {G,F}
    _lu_solves(eltype(A), _solverindtype(A)) && return g(_symherm_csc(A, float(eltype(A))))
    # an index type that the default solver does not take is widened to `Int`
    _lu_solves(eltype(A), Int) && return g(_symherm_csc(A, float(eltype(A)), Int))
    # the solver of `cholesky` that the project names is taken where `lu` has only `sparselu` too
    _cholesky_named(A) && return g(_symherm_csc(A, float(eltype(A))))
    # Without one, LinearAlgebra's methods of the LU factorization that `\` takes, or for an
    # abstract eltype of LinearAlgebra's factorization, with the real part for a Hermitian matrix
    eltype(A) <: Number && isconcretetype(eltype(A)) &&
        return _symherm_real(A, f(_symherm_lu(_symherm_csc(A, float(eltype(A))))))
    return _symherm_real(A, f(LinearAlgebra._factorize(A; check = false)))
end
# Whether `lu` has a default solver other than SparseArrays' own for a matrix of `float(T)` with
# indices of type `Ti`. The
# determinants above convert `A` to that eltype before they factorize it; `_symherm_full`
# asks it for `\` too, which factorizes `A` in its own eltype, so a number type without
# `float` throws there.
_lu_solves(::Type{T}, ::Type{Ti}) where {T<:Number,Ti} =
    isconcretetype(T) && !_has_builtin_default(lu, SparseMatrixCSC{float(T),Ti})
_lu_solves(::Type, ::Type) = false

# whether the project names a solver of `cholesky` that takes the Hermitian `A` in the
# floating-point type that the determinants convert it to
function _cholesky_named(A::RealHermSymComplexHerm{T}) where {T<:Number}
    solver = _projectsolver(cholesky)
    (solver === nothing || !isconcretetype(T)) && return false
    Tf = float(T)
    return _takes(cholesky, solver, Hermitian{Tf,SparseMatrixCSC{Tf,_solverindtype(A)}}) !== nothing
end
_cholesky_named(A) = false

function _symherm_detfactor(A::RealHermSymComplexHerm{<:Any,<:SparseMatrixCSC})
    # a matrix that only the solvers of SparseArrays take is factorized by `sparselu`, unless
    # the project names its solver of `cholesky`
    _keeps_builtin_route(cholesky, _solvertype(cholesky, A)) && return _symherm_lu(A)
    F = cholesky(A; check = false)
    LinearAlgebra.issuccess(F) && return F
    return _symherm_lu(A)
end
_symherm_detfactor(A::Symmetric{<:Complex,<:SparseMatrixCSC}) = _symherm_lu(A)
# the LU factorization of the full matrix of `A`, which for a singular matrix keeps a zero
# pivot, so that its determinant is zero
_symherm_lu(A) = lu(_symherm_full(A); check = false)

# The results have the types and the semantics of LinearAlgebra's, which takes `logabsdet`,
# `logdet` and `det` of its factorization in the floating-point type of `A`, and the real part
# of each for a Hermitian matrix. The sign of the determinant of a Hermitian matrix is real, so
# that `logdet` of a real matrix whose determinant is negative throws a `DomainError`, while
# that of a complex Hermitian one is the logarithm of the absolute value.
function _symherm_logabsdet_float(A)
    T = float(eltype(A))
    d, s = logabsdet(_symherm_detfactor(A))
    return convert(real(T), d), convert(T, _symherm_sign(A, s))
end
_symherm_sign(::Symmetric{<:Complex}, s) = s
_symherm_sign(::HermOrSym, s) = sign(real(s))
_symherm_real(::Symmetric{<:Complex}, x) = x
_symherm_real(::HermOrSym, x) = real(x)
_symherm_real(::HermOrSym, x::Tuple) = real.(x)
_symherm_real(::Symmetric{<:Complex}, x::Tuple) = x

function _symherm_logabsdet(A)
    d, s = _symherm_logabsdet_float(A)
    return _symherm_real(A, d), _symherm_real(A, s)
end
function _symherm_logdet(A)
    d, s = _symherm_logabsdet_float(A)
    return _symherm_real(A, d + log(s))
end
function _symherm_det(A)
    d, s = _symherm_logabsdet_float(A)
    return _symherm_real(A, exp(d) * s)
end

# ---- `rdiv!` with a factorization ----

# `X * G = B` for a factorization `G`, `F`, `F'` or `transpose(F)`, is solved in place as
# `op(G) * op(X) = op(B)`, with the `op`, `adjoint` or `transpose`, that unwraps `B`, or else
# `G`, so that neither side is wrapped twice and the solvers' in-place `ldiv!` takes both.
# The keywords, such as a workspace, go to `ldiv!`.
function _rdiv_factorization!(B::AbstractMatrix, G::Factorization; kws...)
    if B isa Adjoint
        ldiv!(adjoint(G), parent(B); kws...)
    elseif B isa Transpose
        ldiv!(transpose(G), parent(B); kws...)
    elseif G isa AdjointFactorization
        ldiv!(parent(G), adjoint(B); kws...)
    else
        ldiv!(transpose(G), transpose(B); kws...)
    end
    return B
end
