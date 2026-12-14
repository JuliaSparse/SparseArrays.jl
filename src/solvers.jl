# This file is a part of Julia. License is MIT: https://julialang.org/license

# The interface that solvers plug into: `lu`, `cholesky`, `ldlt` and `qr` of a sparse matrix
# take the solver that factorizes it as the keyword `alg`, and otherwise the default one.
# SparseArrays owns these entry methods: they convert any form of sparse matrix to the one
# that the solver asks for, so that a solver defines `solver_matrixtype` and
# `solver_factorize` and no method of a LinearAlgebra function for a sparse matrix.
#
# SuiteSparse.jl still defines its own methods of these functions, which are more specific and
# do not take `alg`. Where neither it nor a default solver takes a matrix, `lu` factorizes it
# in Julia (see `solve.jl`), and `cholesky` and `qr` go to LinearAlgebra's generic methods, as
# the methods of `_unsolved` do.
#
# Sections, in order:
# - The interface
# - From any form of sparse matrix to the one a solver takes
# - The entry methods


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

Only SparseArrays and SuiteSparse.jl add methods to this function. Another package must not:
loading it would change the result of `lu(A)` in code that does not use it.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
default_solver(f, ::Type) = nothing


# ---- From any form of sparse matrix to the one a solver takes ----

# the type that `solver_matrixtype` and `default_solver` are asked about, for `A`
_solvertype(f, A) = _solvertype(f, A, _solvereltype(A), _solverindtype(A))
_solvertype(::Union{typeof(lu),typeof(qr)}, A, ::Type{Tv}, ::Type{Ti}) where {Tv,Ti} =
    SparseMatrixCSC{Tv,Ti}
_solvertype(::Union{typeof(cholesky),typeof(ldlt)}, A, ::Type{Tv}, ::Type{Ti}) where {Tv,Ti} =
    A isa Symmetric && !(Tv <: Real) ? Symmetric{Tv,SparseMatrixCSC{Tv,Ti}} :
                                       Hermitian{Tv,SparseMatrixCSC{Tv,Ti}}

# an abstract eltype is narrowed to the values stored, as LinearAlgebra's `lu` does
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
_solvermatrix(::Type{<:Hermitian{<:Any,MT}}, A::HermOrSym) where {MT} =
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

# The factorization of a matrix that has no default solver. These are LinearAlgebra's methods
# for any matrix, which hand a copy of it to the hooks `_cholesky` and `_qr`.
function _unsolved(::typeof(cholesky), A; kws...)
    F = LinearAlgebra._cholesky(LinearAlgebra.cholcopy(A); kws...)
    return eltype(A) === Float16 && F isa Cholesky ? Cholesky{Float16}(F) : F
end
_unsolved(::typeof(qr), A; kws...) =
    LinearAlgebra._qr(LinearAlgebra.copy_similar(A, LinearAlgebra._qreltype(A)); kws...)
function _unsolved(::typeof(ldlt), A::Union{SparseMatrixCSCSubArray,AdjOrTrans}; kws...)
    S = SparseMatrixCSC(A)
    return ldlt(S; kws...)
end
_unsolved(::typeof(ldlt), A; kws...) =
    throw(ArgumentError(lazy"no solver computes the `ldlt` factorization of a $(typeof(A)). SuiteSparse.jl has one for real and complex matrices of floating-point numbers."))
