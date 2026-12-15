# This file is a part of Julia. License is MIT: https://julialang.org/license

# The interface that solvers plug into: `lu`, `cholesky`, `ldlt` and `qr` of a sparse matrix
# take the solver that factorizes it as the keyword `alg`, and otherwise the default one.
# SparseArrays owns these entry methods: they convert any form of sparse matrix to the one
# that the solver asks for, so that a solver defines `solver_matrixtype` and
# `solver_factorize` and no method of a LinearAlgebra function for a sparse matrix.
#
# Where no default solver takes a matrix, `lu` factorizes it in Julia (see `solve.jl`), and
# `cholesky` and `qr` go to LinearAlgebra's generic methods, as the methods of `_unsolved` do.
#
# Sections, in order:
# - The interface
# - From any form of sparse matrix to the one a solver takes
# - The entry methods
# - `lq`, through `qr`
# - Solving with a factorization
# - Refactorizing


# ---- The interface ----

"""
    SparseArrays.SparseSolver <: LinearAlgebra.Algorithm

Supertype of the solvers that factorize a sparse matrix. A solver is passed as the keyword
`alg` of `lu`, `cholesky`, `ldlt` or `qr`, as in
`lu(A; alg = SparseArrays.GilbertPeierls())`. A subtype defines
[`SparseArrays.solver_matrixtype`](@ref) and [`SparseArrays.solver_factorize`](@ref); its
fields can hold options.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.

See [Adding a solver](@ref man-sparse-solvers).
"""
abstract type SparseSolver <: LinearAlgebra.Algorithm end

"""
    SparseArrays.solver_matrixtype(f, alg::SparseArrays.SparseSolver, ::Type{MT})

The type of matrix in which the solver `alg` computes the factorization `f`, one of `lu`,
`cholesky`, `ldlt` and `qr`, of a matrix of type `MT`, or `nothing`, the default, if it does
not factorize one. The matrix is converted to that type, which is how a solver that works in
double precision takes a matrix of integers.

`MT` is a `SparseMatrixCSC{Tv,Ti}` for `lu` and `qr`. For `cholesky` and `ldlt` it is a
`Hermitian{Tv,SparseMatrixCSC{Tv,Ti}}`, also for a real symmetric matrix, or for a complex
symmetric one a `Symmetric{Tv,SparseMatrixCSC{Tv,Ti}}`. The result is the same wrapper, with
the element and index types that the solver takes.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
solver_matrixtype(f, ::SparseSolver, ::Type) = nothing

"""
    SparseArrays.solver_factorize(f, alg::SparseArrays.SparseSolver, A; kws...) -> F::Factorization

Compute the factorization `f`, one of `lu`, `cholesky`, `ldlt` and `qr`, of `A` with the solver
`alg`. The type of `A` is the one that [`SparseArrays.solver_matrixtype`](@ref) returned. `A`
may be the caller's own matrix, so the method must not change it, and must copy what it keeps.

The keywords are those of the call, without `alg`. `lu`, `cholesky` and `ldlt` take
`check::Bool = true`, for whether to throw when the factorization fails; a solver that cannot
return a failed factorization throws an `ArgumentError` for `check = false`.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
function solver_factorize end

"""
    SparseArrays.default_solver(f, ::Type{MT})

The solver that computes the factorization `f`, one of `lu`, `cholesky`, `ldlt` and `qr`, of a
matrix of type `MT` when the call has no `alg`, or `nothing` if there is none. `MT` is as for
[`SparseArrays.solver_matrixtype`](@ref).

`\\`, `factorize`, `det`, `logdet` and `logabsdet` of a sparse matrix also use the default
solvers. Only SparseArrays and SuiteSparse.jl add methods to this function. Another package
must not: loading it would change the result of `lu(A)` in code that does not use it.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
default_solver(f, ::Type) = nothing


# ---- From any form of sparse matrix to the one a solver takes ----

# the type that `solver_matrixtype` and `default_solver` are asked about, for `A`
_solvertype(f, A) = _solvertype(f, A, eltype(A), _solverindtype(A))
_solvertype(f::typeof(lu), A) = _solvertype(f, A, _solvereltype(A), _solverindtype(A))
_solvertype(::Union{typeof(lu),typeof(qr)}, A, ::Type{Tv}, ::Type{Ti}) where {Tv,Ti} =
    SparseMatrixCSC{Tv,Ti}
# a complex `Symmetric` matrix has an `ldlt` of its own; its `cholesky` is that of the
# `Hermitian` matrix it equals, if it is one
_solvertype(::typeof(cholesky), A, ::Type{Tv}, ::Type{Ti}) where {Tv,Ti} = Hermitian{Tv,SparseMatrixCSC{Tv,Ti}}
_solvertype(::typeof(ldlt), A, ::Type{Tv}, ::Type{Ti}) where {Tv,Ti} =
    A isa Symmetric && !(Tv <: Real) ? Symmetric{Tv,SparseMatrixCSC{Tv,Ti}} :
                                       Hermitian{Tv,SparseMatrixCSC{Tv,Ti}}

# for `lu`, an abstract eltype is narrowed to the values stored, as LinearAlgebra's `lu`
# does; the other factorizations go by the eltype, as LinearAlgebra's do
_solvereltype(A::AbstractSparseMatrixCSC) = _storedeltype(A)
_solvereltype(A) = isconcretetype(eltype(A)) ? eltype(A) : _storedeltype(SparseMatrixCSC(A))

_solverindtype(A) = indtype(A)
_solverindtype(A::Union{AdjOrTrans,HermOrSym,SubArray}) = _solverindtype(parent(A))

# `A` as the matrix of type `MT` that a solver takes, without a copy where `A` is one, or a
# wrapper or a fixed pattern of one
_solvermatrix(::Type{MT}, A::AbstractSparseMatrixCSC) where {MT<:SparseMatrixCSC} =
    convert(MT, _unsafe_unfix(A))
_solvermatrix(::Type{MT}, A) where {MT<:SparseMatrixCSC} = convert(MT, SparseMatrixCSC(A))
_solvermatrix(::Type{<:Symmetric{<:Any,MT}}, A::Symmetric) where {MT} =
    Symmetric(_solvermatrix(MT, parent(A)), Symbol(A.uplo))
# a `Symmetric` matrix of another eltype is checked to be Hermitian, below
_solvermatrix(::Type{<:Hermitian{<:Any,MT}}, A::RealHermSymComplexHerm) where {MT} =
    Hermitian(_solvermatrix(MT, parent(A)), Symbol(A.uplo))
function _solvermatrix(::Type{<:Hermitian{<:Any,MT}}, A) where {MT}
    checksquare(A)
    S = _solvermatrix(MT, A)
    ishermitian(S) || throw(ArgumentError("the sparse matrix is not symmetric or Hermitian. " *
        "Wrap it in `Hermitian` to use only one of its triangles."))
    return Hermitian(S, :L)
end


# ---- The entry methods ----

# `f(A)` with the solver `alg`, or the default one for `nothing`
function _solverfactorize(f::F, alg::Union{Nothing,SparseSolver}, A; kws...) where {F}
    MT = _solvertype(f, A)
    solver = alg === nothing ? default_solver(f, MT) : alg
    solver === nothing && return _unsolved(f, A; kws...)
    T = solver_matrixtype(f, solver, MT)
    T === nothing && _throwunsolvable(f, solver, A)
    return solver_factorize(f, solver, _solvermatrix(T, A); kws...)
end
@noinline _throwunsolvable(f, solver, A) =
    throw(ArgumentError(lazy"$(typeof(solver)) does not compute the `$f` factorization of a $(typeof(A)). Convert the matrix to an element type that it takes, or pass another solver as `alg`."))

function lu(A::SparseWrappedOrView; kws...)
    S = SparseMatrixCSC(A)
    return lu(S; kws...)
end
cholesky(A::SparseMaybeWrappedOrView; alg::Union{Nothing,SparseSolver} = nothing, kws...) =
    _solverfactorize(cholesky, alg, A; kws...)
# as specific as LinearAlgebra's method for any matrix of `Float16`
cholesky(A::SparseMaybeWrappedOrView{Float16}; alg::Union{Nothing,SparseSolver} = nothing, kws...) =
    _solverfactorize(cholesky, alg, A; kws...)
ldlt(A::SparseMaybeWrappedOrView; alg::Union{Nothing,SparseSolver} = nothing, kws...) =
    _solverfactorize(ldlt, alg, A; kws...)
qr(A::SparseMaybeWrappedOrView; alg::Union{Nothing,SparseSolver} = nothing, kws...) =
    _solverfactorize(qr, alg, A; kws...)

# A positional pivoting strategy. The solvers choose their own pivoting, so `NoPivot` for
# `cholesky` is the same as none, and another strategy is an error where a default solver takes
# the matrix; otherwise LinearAlgebra's methods for any matrix take it, as `_unsolved` does.
cholesky(A::SparseMaybeWrappedOrView, ::NoPivot; kws...) = cholesky(A; kws...)
cholesky(A::SparseMaybeWrappedOrView{Float16}, ::NoPivot; kws...) = cholesky(A; kws...)
cholesky(A::SparseMaybeWrappedOrView, p::RowMaximum; kws...) = _pivoted(cholesky, A, p; kws...)
cholesky(A::SparseMaybeWrappedOrView{Float16}, p::RowMaximum; kws...) = _pivoted(cholesky, A, p; kws...)
# LinearAlgebra's `lu` factorizes a copy of a `Symmetric` or `Hermitian` matrix
lu(A::Union{AbstractSparseMatrixCSC,SparseMatrixCSCSubArray,AdjOrTrans{<:Any,<:SparseMatrixCSCOrSubArray}},
   p::LinearAlgebra.PivotingStrategy; kws...) = _pivoted(lu, A, p; kws...)
qr(A::SparseMaybeWrappedOrView, p::LinearAlgebra.PivotingStrategy; kws...) = _pivoted(qr, A, p; kws...)
function _pivoted(f::F, A, p; kws...) where {F}
    default_solver(f, _solvertype(f, A)) === nothing || _throwpivoting(f)
    return _unsolved(f, A, p; kws...)
end
@noinline _throwpivoting(f) = error(lazy"Pivoting strategies are not supported by the sparse `$f`. Call `$f` without one, or with the solver's keywords.")

# The factorization of a matrix that has no default solver. These are LinearAlgebra's methods
# for any matrix, which hand a copy of it to the hooks `_cholesky`, `_lu` and `_qr`.
function _unsolved(::typeof(cholesky), A, p::Vararg{Any,N}; kws...) where {N}
    F = LinearAlgebra._cholesky(LinearAlgebra.cholcopy(A), p...; kws...)
    eltype(A) === Float16 || return F
    return F isa Cholesky ? Cholesky{Float16}(F) : F isa CholeskyPivoted ? CholeskyPivoted{Float16}(F) : F
end
_unsolved(::typeof(qr), A, p::Vararg{Any,N}; kws...) where {N} =
    LinearAlgebra._qr(LinearAlgebra.copy_similar(A, LinearAlgebra._qreltype(A)), p...; kws...)
_unsolved(::typeof(lu), A, p::LinearAlgebra.PivotingStrategy; kws...) =
    LinearAlgebra._lu(LinearAlgebra._lucopy(A, LinearAlgebra.lutype(LinearAlgebra._valeltype(A))), p; kws...)
function _unsolved(::typeof(ldlt), A::Union{SparseMatrixCSCSubArray,AdjOrTrans}; kws...)
    S = SparseMatrixCSC(A)
    return ldlt(S; kws...)
end
_unsolved(::typeof(ldlt), A; kws...) =
    throw(ArgumentError(lazy"no solver computes the `ldlt` factorization of a $(typeof(A)). SuiteSparse.jl has one for real and complex matrices of floating-point numbers."))
_unsolved(::typeof(ldlt), A::Symmetric{<:Complex}; kws...) =
    throw(ArgumentError(lazy"no solver computes the `ldlt` factorization of a $(typeof(A)), which is complex symmetric. Wrap the matrix in `Hermitian` if it is Hermitian, or use `lu`."))


# ---- `lq`, through `qr` ----

"""
    lq(A::SparseMatrixCSC; alg, kws...) -> F

Compute the LQ factorization of a sparse matrix `A` as the adjoint of the sparse QR
factorization of `A'`, that is `qr(A'; alg, kws...)'`. With SuiteSparse.jl, `F` is an
`AdjointQRSparse`, and the keywords are those of its `qr`.

The factorization `F` satisfies `A[F.prow, F.pcol] == F.L * F.Q`, where `F.L` is a lower
triangular sparse matrix and `F.Q` the adjoint of the `Q` of the QR factorization. `F \\ b`
solves the underdetermined system `A * x == b` for a wide `A` and returns the minimum-norm
solution, as for dense `lq`. When `A` is rank deficient and the system has no solution, it
returns the minimum-norm least-squares solution, as dense `\\` does. `F'` is the QR
factorization of `A'`, and `lq(A')` reuses `qr(A)` without a copy.

# Examples
```jldoctest
julia> A = sparse([1.0 0 1 0; 0 1 0 1]);

julia> F = lq(A);

julia> F.L * F.Q ≈ A[F.prow, F.pcol]
true

julia> F \\ [1.0, 2.0] ≈ Matrix(A) \\ [1.0, 2.0]
true
```
"""
function lq(A::SparseMatrixCSC; alg::Union{Nothing,SparseSolver} = nothing, kws...)
    _qrsolves(alg, A) || return _unsolvedlq(A; kws...)
    return adjoint(qr(copy(adjoint(A)); alg, kws...))
end
function lq(A::Adjoint{<:Any,<:SparseMatrixCSC}; alg::Union{Nothing,SparseSolver} = nothing, kws...)
    _qrsolves(alg, A) || return _unsolvedlq(A; kws...)
    return adjoint(qr(parent(A); alg, kws...))
end
function lq(A::Transpose{<:Any,<:SparseMatrixCSC}; alg::Union{Nothing,SparseSolver} = nothing, kws...)
    _qrsolves(alg, A) || return _unsolvedlq(A; kws...)
    return lq(copy(A); alg, kws...)
end

# whether a solver computes the `qr` factorization of `A`; otherwise `lq` is LinearAlgebra's
# method for any matrix
_qrsolves(alg::SparseSolver, A) = true
_qrsolves(::Nothing, A) = default_solver(qr, _solvertype(qr, A)) !== nothing
_unsolvedlq(A; kws...) = LinearAlgebra.lq!(LinearAlgebra.copy_similar(A, LinearAlgebra.lq_eltype(eltype(A))); kws...)


# ---- Solving with a factorization ----

"""
    SparseArrays.SparseFactorization{T,Ti} <: LinearAlgebra.Factorization{T}

Optional supertype of the factorization of a square sparse matrix, with element type `T` and
index type `Ti`, that a solver returns. A subtype defines `size` and
[`SparseArrays.solver_solve!`](@ref), and gets from it `ldiv!`, `rdiv!`, `\\` and `/` for the
factorization, its adjoint and its transpose, with a dense or a sparse right-hand side of any
element type. One that can be refactorized defines [`SparseArrays.solver_refactorize!`](@ref).

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
abstract type SparseFactorization{T,Ti<:Integer} <: Factorization{T} end

"""
    SparseArrays.solver_solve!(X, F::SparseArrays.SparseFactorization{T}, B, op; kws...) -> X

Solve `op(A) * X = B` for the matrix `A` that `F` factorizes, where `op` is `identity`,
`adjoint` or `transpose`. `X` and `B` are vectors or matrices of element type `T`, of the
same size, with `size(F, 1)` rows, in the layout of LAPACK: their columns have unit stride,
and each starts at least `size(F, 1)` elements after the one before. They are either the
same array, to solve in place, or do not overlap. The keywords are those of the call of
`ldiv!`, such as a workspace. The output of `ldiv!` shares no memory with `F` or with them,
as `LinearAlgebra.deepmightalias` tells, so `F` and a workspace define
`LinearAlgebra.aliasparts` for the arrays they hold.

A right-hand side of another element type is converted to `T` first. A complex one, for a
real `F`, is solved as its real and imaginary parts, side by side in one matrix.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
function solver_solve! end

const SparseFactorizationOrWrapped{T} = Union{SparseFactorization{T},
    AdjointFactorization{T,<:SparseFactorization}, TransposeFactorization{T,<:SparseFactorization}}

Base.transpose(F::SparseFactorization) = TransposeFactorization(F)
# as LinearAlgebra unwraps `transpose(F')` of a real `F`
Base.adjoint(F::TransposeFactorization{<:Real,<:SparseFactorization}) = parent(F)
Base.size(F::SparseFactorizationOrWrapped, d::Integer) = d <= 2 ? size(F)[d] : 1
_factorindtype(::SparseFactorization{<:Any,Ti}) where {Ti} = Ti

# the factorization and the `op` that `solver_solve!` takes for `F`
_solveop(F::SparseFactorization) = (F, identity)
_solveop(F::AdjointFactorization) = (parent(F), adjoint)
_solveop(F::TransposeFactorization) = (parent(F), transpose)

# a dense array that `solver_solve!` takes as it is: the layout of LAPACK, whose columns have
# unit stride and start at least a column apart, in increasing order
_solvable(::Type{T}, X) where {T} = false
_solvable(::Type{T}, X::StridedVecOrMat{T}) where {T} =
    (size(X, 1) <= 1 || stride(X, 1) == 1) && (size(X, 2) <= 1 || stride(X, 2) >= size(X, 1))

function _solverldiv!(X::AbstractVecOrMat, F::SparseFactorizationOrWrapped, B::AbstractVecOrMat; kws...)
    G, op = _solveop(F)
    T = eltype(G)
    require_one_based_indexing(X, B)
    n = checksquare(G)
    size(B, 1) == n ||
        throw(DimensionMismatch(lazy"$(nameof(typeof(G))) is $n×$n, but the right-hand side has $(size(B, 1)) rows"))
    size(X) == size(B) ||
        throw(DimensionMismatch(lazy"the output has size $(size(X)), but the right-hand side has size $(size(B))"))
    # the solve writes X while it reads F and the keywords, such as a workspace, through every path
    LinearAlgebra.checkaliasing(X, G)
    foreach(v -> LinearAlgebra.checkaliasing(X, v), values(kws))
    if _solvable(T, X) && _solvable(T, B)
        # copy rather than unalias: unaliasing a view copies its whole parent
        X !== B && Base.mightalias(X, B) && (B = copy(B))
        solver_solve!(X, G, B, op; kws...)
    elseif T <: Real && eltype(X) <: Complex
        k = size(B, 2)
        Y = Matrix{T}(undef, n, 2k)
        for j in 1:k, i in 1:n
            Y[i, j] = real(B[i, j])
            Y[i, k + j] = imag(B[i, j])
        end
        solver_solve!(Y, G, Y, op; kws...)
        Z = complex.(view(Y, :, 1:k), view(Y, :, k+1:2k))
        _checkconvertible(eltype(X), Z)
        copyto!(X, Z)
    else
        # B is converted, and the solution checked to convert, before X is written
        Y = copyto!(Array{T}(undef, size(B)), B)
        solver_solve!(Y, G, Y, op; kws...)
        _checkconvertible(eltype(X), Y)
        copyto!(X, Y)
    end
    return X
end

ldiv!(F::SparseFactorizationOrWrapped, B::AbstractVecOrMat; kws...) = _solverldiv!(B, F, B; kws...)
# for a vector and for a matrix, as specific as LinearAlgebra's methods for any factorization
ldiv!(X::AbstractVector, F::SparseFactorizationOrWrapped, B::AbstractVector; kws...) =
    _solverldiv!(X, F, B; kws...)
ldiv!(X::AbstractMatrix, F::SparseFactorizationOrWrapped, B::AbstractMatrix; kws...) =
    _solverldiv!(X, F, B; kws...)
ldiv!(X::AbstractVecOrMat, F::SparseFactorizationOrWrapped, B::AbstractVecOrMat; kws...) =
    _solverldiv!(X, F, B; kws...)
rdiv!(B::AbstractMatrix, F::SparseFactorizationOrWrapped) = _rdiv_factorization!(B, F)
\(F::SparseFactorizationOrWrapped, B::SparseSolveRHS) = _factorization_ldiv(F, B)
/(B::SparseRDivLHS, F::SparseFactorizationOrWrapped) = _factorization_rdiv(B, F)


# ---- Refactorizing ----

"""
    SparseArrays.solver_refactorize!(f, F::SparseArrays.SparseFactorization, A; kws...) -> F

Compute the factorization `f`, one of `lu`, `cholesky` and `ldlt`, of `A` in `F`, reusing its
memory and, where the solver can, its analysis of the pattern of the matrix that `F`
factorized. `lu!(F, A)`, `cholesky!(F, A)` and `ldlt!(F, A)` call this for any form of sparse
matrix `A`, converted as for [`SparseArrays.solver_matrixtype`](@ref) to a `SparseMatrixCSC`,
or for `cholesky` and `ldlt` a `Hermitian` or complex `Symmetric` of one, with the element and
index types of `A`. `A` may be the caller's own matrix, so the method must not change it. The
keywords are those of the call, such as `check`.

Without a method, these calls throw an `ArgumentError`.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
solver_refactorize!(f, F::SparseFactorization, A; kws...) =
    throw(ArgumentError(lazy"a $(typeof(F)) cannot be refactorized by `$(f)!`. Compute a new factorization with `$f`."))

_solverrefactorize!(f::Fn, F, A; kws...) where {Fn} =
    solver_refactorize!(f, F, _solvermatrix(_solvertype(f, A), A); kws...)

lu!(F::SparseFactorization, A::SparseMaybeWrappedOrView; kws...) = _solverrefactorize!(lu, F, A; kws...)
cholesky!(F::SparseFactorization, A::SparseMaybeWrappedOrView; kws...) =
    _solverrefactorize!(cholesky, F, A; kws...)
ldlt!(F::SparseFactorization, A::SparseMaybeWrappedOrView; kws...) = _solverrefactorize!(ldlt, F, A; kws...)

# A factorization that is not a `SparseFactorization` has its own methods of `cholesky!` and
# `ldlt!`, for a `SparseMatrixCSC`. A fixed-pattern matrix reaches them as the plain matrix
# that shares its buffers, which a refactorization only reads; the methods for a
# `SparseFactorization` above take it otherwise.
const _FixedOrHermSym = Union{FixedSparseCSC,HermOrSym{<:Any,<:FixedSparseCSC}}
_unfixed(A::FixedSparseCSC) = _unsafe_unfix(A)
_unfixed(A::HermOrSym) = _symherm_wrap(A, _unsafe_unfix(parent(A)))
cholesky!(F::Factorization, A::_FixedOrHermSym; kws...) = cholesky!(F, _unfixed(A); kws...)
ldlt!(F::Factorization, A::_FixedOrHermSym; kws...) = ldlt!(F, _unfixed(A); kws...)
cholesky!(F::SparseFactorization, A::_FixedOrHermSym; kws...) = _solverrefactorize!(cholesky, F, A; kws...)
ldlt!(F::SparseFactorization, A::_FixedOrHermSym; kws...) = _solverrefactorize!(ldlt, F, A; kws...)
