# This file is a part of Julia. License is MIT: https://julialang.org/license

# Solves: `\`, `/`, `ldiv!` and `factorize` with a sparse matrix, a sparse triangle or a
# sparse vector, and the kernels behind them. Division by a number or a `Diagonal` scales the
# stored entries, so it lives with the products in `matmul.jl`. The factorizations belong to
# the solvers, in `solvers/`, and are reached only through the generic `lu`, `qr`, `lq`,
# `cholesky`, `factorize` and `\`. Sparse `lu` picks here the eltype a matrix is factorized in
# and the solver that factorizes it, and the determinant of a Hermitian matrix the factorization
# that it is taken from.
#
# Names: `_trimatdiv!` solves with a sparse triangle into a dense destination, and is what
# LinearAlgebra's `generic_trimatdiv!` calls; `_bystructure` picks the method of `\` and
# `factorize` from the structure of a sparse matrix, `_sparse_ldiv` is that method for `\`,
# and the other `_sparse_*` helpers convert its factor and solution; `_hermitian_ldiv` is the
# method of `\` for a Hermitian matrix that a solver factorizes by `cholesky`; `_lu_eltype`
# is the eltype a solver takes a sparse matrix in for `lu`, and `_lu_fallback` is `lu` for a
# matrix that no solver takes; `_symherm_det`, `_symherm_logdet` and `_symherm_logabsdet` are
# `det`, `logdet` and `logabsdet` of a `Symmetric` or `Hermitian` matrix that the solvers take;
# `_rdiv_factorization!` is `rdiv!` with a factorization of a solver, or its adjoint or transpose.
#
# Sections, in order:
# - Result containers for `\` and `/`
# - Sparse triangle \ dense
# - Dense triangle \ sparse vector
# - Sparse matrix \ dense: the method by structure
# - Sparse `lu`: the solver by eltype
# - `factorize`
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

# For an integer eltype the Hermitian branches of `\` and `factorize` below would reach
# LinearAlgebra's generic `factorize(::HermOrSym)`, a dense Bunch-Kaufman in floating
# point, so they take the sparse `lu` branch instead, which converts to floating
# point like dense `\` does. Every other eltype is solved as a `Hermitian` wrapper, which
# the solvers take, or else LinearAlgebra.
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
# The eltype that dense `\` gives, in floating point: the sparse factorizations work in
# floating point, so the solution for a matrix of rationals stays in floating point. It is
# `nothing` for an abstract eltype, which has no `one` and whose solution is returned as the
# solver gives it.
_ldiv_eltype(A, B) = isconcretetype(eltype(A)) && isconcretetype(eltype(B)) ?
    float(typeof(one(eltype(A)) \ one(eltype(B)))) : nothing
# The sparse LU works in double precision and the QR and LQ in the precision of the matrix,
# so their solution is converted to that eltype, and for the QR and LQ a matrix of a narrower
# eltype than that is converted before it is factorized.
_sparse_solversolve(op, F, A, B) = _convert_solution(_ldiv_eltype(A, B), _sparse_solve(op, F, B))
_convert_solution(T, X) = convert(AbstractArray{T}, X)
_convert_solution(::Nothing, X) = X
_qr_matrix(A, B) = _qr_matrix(A, _ldiv_eltype(A, B))
_qr_matrix(A, T::Type) = convert(AbstractMatrix{promote_type(float(eltype(A)), real(T))}, A)
_qr_matrix(A, ::Nothing) = A

# `op(A) \ B` for a sparse `A`, where `op` is `identity`, `adjoint` or `transpose`. A tall
# `A` takes the QR factorization; a tall `op(A)`, for a wide `A`, needs that of `op(A)`
# itself, while a wide `op(A)` takes the LQ factorization of `A`, or its QR when `op` is
# a transpose or adjoint, either of which gives the minimum-norm solution.
# A Hermitian `A` is solved as `Hermitian(A)`, which a solver may take, unless `hermitian`
# is `false`, when it takes the LU factorization as any other square matrix.
function _sparse_ldiv(op::F, A::AbstractSparseMatrixCSC, B::AbstractVecOrMat,
                      ::Val{hermitian} = Val(true)) where {F,hermitian}
    require_one_based_indexing(A, B)
    solve = X -> _sparse_solve(op, X, B)
    solversolve = X -> _sparse_solversolve(op, X, A, B)
    square = A -> solversolve(lu(A))
    return _bystructure(A, A -> solve(Diagonal(diag(A))), A -> solve(LowerTriangular(A)),
                        A -> solve(UpperTriangular(A)), hermitian ? A -> solve(Hermitian(A)) : square,
                        square, A -> solversolve(qr(_qr_matrix(A, B))),
                        A -> _sparse_wide_ldiv(op, A, B))
end
_sparse_wide_ldiv(::typeof(identity), A, B) = _sparse_solversolve(identity, lq(_qr_matrix(A, B)), A, B)
_sparse_wide_ldiv(op, A, B) = _sparse_solversolve(identity, qr(op(_qr_matrix(A, B))), A, B)

\(A::AbstractSparseMatrixCSC, B::AbstractVecOrMat) = _sparse_ldiv(identity, A, B)
\(xA::AdjOrTrans{<:Any,<:AbstractSparseMatrixCSC}, B::AbstractVecOrMat) =
    _sparse_ldiv(wrapperop(xA), parent(xA), B)

\(A::Transpose{<:Complex,<:Hermitian{<:Complex,<:AbstractSparseMatrixCSC}}, B::VecOrMat) = copy(A) \ B

# `\` for a Hermitian matrix that a solver factorizes by `cholesky`, and whose `\` methods
# call this: the Cholesky factorization when `A` is positive definite, and otherwise the LU
# factorization of the full matrix.
function _hermitian_ldiv(A::HermOrSym{<:Any,<:SparseMatrixCSC}, B)
    T = typeof(one(eltype(A)) \ one(eltype(B)))
    F = cholesky(A; check = false)
    LinearAlgebra.issuccess(F) && return convert(AbstractArray{T}, \(F, B))
    full = SparseMatrixCSC{eltype(A), indtype(A)}(A)
    return convert(AbstractArray{T}, \(lu(full), B))
end


# ---- Sparse `lu`: the solver by eltype ----

# A solver in `solvers/` adds a method of `lu` for the eltypes and index types it takes, and a
# method of `_lu_eltype` that gives the eltype it takes a matrix of eltype `Tv` and index type
# `Ti` in: that eltype itself, or a wider one that the matrix is converted to. `nothing` means
# that no solver takes it.
_lu_eltype(::Type, ::Type) = nothing

function lu(A::AbstractSparseMatrixCSC; kws...)
    Tv, Ti = eltype(A), indtype(A)
    T = _lu_eltype(Tv, Ti)
    T === nothing || return lu(convert(SparseMatrixCSC{T,Ti}, A); kws...)
    return _lu_fallback(A; kws...)
end

# `lu` of a sparse matrix that no solver takes, in the eltype and index type it has. This is
# LinearAlgebra's generic `lu`, which factorizes a copy in place with its dense algorithm,
# spelled out so as to reach it without `invoke`. A solver that adds methods here decides
# instead what happens to the eltypes it does not take, such as converting them by `float`.
_lu_fallback(A; kws...) =
    lu!(LinearAlgebra._lucopy(A, LinearAlgebra.lutype(LinearAlgebra._valeltype(A))); kws...)

# LinearAlgebra's generic `lu` of a wrapper or a view copies it into a sparse matrix, and hands
# that copy to this hook
LinearAlgebra._lu(A::AbstractSparseMatrixCSC; kwargs...) = lu(A; kwargs...)


# ---- `factorize` ----

factorize(A::AbstractSparseMatrixCSC) =
    _bystructure(A, A -> Diagonal(diag(A)), A -> LowerTriangular(A), A -> UpperTriangular(A),
                 A -> factorize(Hermitian(A)), lu, qr, lq)

function factorize(A::RealHermSymComplexHerm{<:Union{Float32,Float64},<:AbstractSparseMatrixCSC})
    F = cholesky(A; check = false)
    LinearAlgebra.issuccess(F) && return F
    ldlt!(F, A; check = false)
    LinearAlgebra.issuccess(F) && return F
    # an indefinite matrix may need pivoting, which only the LU does, as in `\`
    return lu(A)
end


# ---- `det`, `logdet` and `logabsdet` of a Hermitian matrix ----

# LinearAlgebra takes these of a `Symmetric` or `Hermitian` matrix from its Bunch-Kaufman
# factorization, which reads every element of a sparse matrix. A solver that factorizes `A` by
# `cholesky` defines them to call these instead, which take the factorization that `\` takes:
# the Cholesky factorization when `A` is positive definite, and otherwise the LU factorization
# of the full matrix. A complex symmetric matrix, which is not Hermitian, takes the LU
# factorization.
function _symherm_detfactor(A::RealHermSymComplexHerm{<:Any,<:SparseMatrixCSC})
    F = cholesky(A; check = false)
    LinearAlgebra.issuccess(F) && return F
    return _symherm_lu(A)
end
_symherm_detfactor(A::Symmetric{<:Complex,<:SparseMatrixCSC}) = _symherm_lu(A)
function _symherm_lu(A)
    full = SparseMatrixCSC(A)
    return lu(full; check = false)
end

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
function _rdiv_factorization!(B::AbstractMatrix, G::Factorization)
    if B isa Adjoint
        _ldiv_unwrapped!(adjoint(G), parent(B))
    elseif B isa Transpose
        _ldiv_unwrapped!(transpose(G), parent(B))
    elseif G isa AdjointFactorization
        _ldiv_unwrapped!(parent(G), adjoint(B))
    else
        _ldiv_unwrapped!(transpose(G), transpose(B))
    end
    return B
end
# `adjoint(transpose(F))` and `transpose(adjoint(F))` of a complex `F` are `conj(F)`, which no
# solver takes: `conj(F) * Y = P` is `F * conj(Y) = conj(P)`, solved in a copy so that a solve
# that throws leaves `P` untouched.
_ldiv_unwrapped!(H::Union{AdjointFactorization{<:Any,<:TransposeFactorization},
                          TransposeFactorization{<:Any,<:AdjointFactorization}}, P) =
    copyto!(P, conj!(ldiv!(parent(parent(H)), conj(P))))
_ldiv_unwrapped!(H, P) = ldiv!(H, P)
