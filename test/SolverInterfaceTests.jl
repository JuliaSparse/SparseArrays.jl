# This file is a part of Julia. License is MIT: https://julialang.org/license

# Tests of what SparseArrays requires of a solver that plugs into its interface for sparse
# solvers, `SparseArrays.SparseSolver`. A package that provides a solver runs them from its
# own tests, on Julia's copy of this file:
#
#     using SparseArrays, LinearAlgebra, Test
#     include(joinpath(pkgdir(SparseArrays), "test", "SolverInterfaceTests.jl"))
#     using .SolverInterfaceTests
#     @testset "the solver interface" begin
#         test_solver(MySolver(), lu)
#         test_solver(MySolver(), cholesky; eltype = ComplexF64, indtype = Int32)
#     end
#
# `test_solver` builds its own small matrices, so it needs only the solver and the
# factorization. It tests in three tiers:
#
# 1. any solver: `sparse_matrixtype`, `sparse_factorize` and the keywords that solvers share;
# 2. a factorization that is a `SparseArrays.SparseFactorization`: the solves that
#    SparseArrays builds on `sparse_ldiv!`, each optional method that it defines, and that
#    it defines none of the functions that SparseArrays serves from them;
# 3. with `default = true`, what the docstring of `SparseArrays.sparse_solver_default` asks of
#    a solver that is a default one, or that a project names as its default: `\`,
#    `factorize`, `det` and `isposdef` of a sparse matrix call more than a solve.
#
# `test_factorization` runs the second tier on a factorization made in any other way.
#
# The interface is experimental, and so are these tests.
module SolverInterfaceTests

using Test
using LinearAlgebra
using SparseArrays
using SparseArrays: SparseFactorization, SparseSolver, SparseQ, getcolptr,
    sparse_matrixtype, sparse_solver_default, sparse_workspace

export test_solver, test_factorization

# test code runs once, so it is compiled without optimization
Base.Experimental.@compiler_options optimize=0

const HermitianKinds = Union{typeof(cholesky),typeof(ldlt),typeof(bunchkaufman)}

# Fixed matrices with the property each test relies on. The Hermitian ones are diagonally
# dominant, so positive definite, and complex with an antisymmetric imaginary part. Those
# that a solver is tested on store a zero, at the positions `stored`, and their last row and
# column hold one entry, so that a right-hand side in that row has a solution of one entry.
_values(::Type{T}, re, im) where {T} = convert(Matrix{T}, T <: Complex ? complex.(re, im) : re)
function _matrix(::Type{T}, ::Type{Ti}, re, im = zero(re), stored = ()) where {T,Ti}
    M = _values(T, re, im)
    foreach(p -> M[p...] = one(T), stored)
    A = SparseMatrixCSC{T,Ti}(sparse(M))
    foreach(p -> A[p...] = zero(T), stored)
    return A
end
const _SKEW = [0 1 0 -1 0; -1 0 0 0 0; 0 0 0 1 0; 1 0 -1 0 0; 0 0 0 0 0]
const STORED = ((1, 3), (3, 1))
# nonsingular and not symmetric
_general(T, Ti) = _matrix(T, Ti, [4 1 0 0 0; 2 5 1 0 0; 0 1 6 2 0; 1 0 0 3 0; 0 0 0 0 2],
                          [0 1 0 0 0; 0 0 1 0 0; 0 0 0 1 0; 1 0 0 0 0; 0 0 0 0 1], STORED)
# singular, with a matching of full size, so that only the arithmetic finds it
_singular(T, Ti) = _matrix(T, Ti, [1 2 0 0; 2 4 0 0; 0 0 3 1; 0 0 1 2])
_posdef(T, Ti) = _matrix(T, Ti, [6 1 0 2 0; 1 5 1 0 0; 0 1 7 1 0; 2 0 1 8 0; 0 0 0 0 3], _SKEW, STORED)
# Hermitian with eigenvalues of both signs
_indefinite(T, Ti) = _matrix(T, Ti, [1 2 0 0; 2 1 0 0; 0 0 3 1; 0 0 1 2])
# complex symmetric, not Hermitian, and nonsingular
complexsymmetric(T, Ti) = _matrix(T, Ti, [6 1 0 2; 1 5 1 0; 0 1 7 1; 2 0 1 8], [1 2 0 0; 2 1 0 0; 0 0 3 1; 0 0 1 2])
# tall, of full rank, and of rank 2
_tall(T, Ti) = _matrix(T, Ti, [1 2 0; 0 3 0; 4 1 0; 2 0 0; 0 0 5], [0 1 0; 0 0 0; 1 0 0; 0 0 0; 0 0 1], ((2, 1),))
_deficient(T, Ti) = _matrix(T, Ti, [1 2 0; 2 4 0; 0 0 1; 1 2 0; 0 0 2])

# `A` as the solver of `f` is given it: for a Hermitian factorization in a wrapper that names
# the triangle `uplo`, with other values in the other triangle, which a solver does not read
_operand(f, A, uplo::Symbol = :U) = f isa HermitianKinds ? Hermitian(onetriangle(A, uplo), uplo) : A
function onetriangle(A, uplo::Symbol)
    P = copy(A)
    rv, nz = rowvals(P), nonzeros(P)
    for j in axes(P, 2), k in nzrange(P, j)
        (uplo === :U ? rv[k] > j : rv[k] < j) && (nz[k] = -nz[k])
    end
    return P
end
_testmatrix(f, T, Ti) = f isa HermitianKinds ? _posdef(T, Ti) : f === qr ? _tall(T, Ti) : _general(T, Ti)
# the arrays that store a sparse matrix
storage_arrays(A) = (S = A isa SparseMatrixCSC ? A : parent(A); (getcolptr(S), rowvals(S), nonzeros(S)))
# with the pattern of `A`, and other values
doubled(A) = (S = copy(A); rmul!(nonzeros(S), 2); S)

# whether `F`, the argument `pos`, has a method of `h` of its own: one that does not take any
# `SparseFactorization` in its place, as those of SparseArrays and LinearAlgebra do
function _hashook(h, types::Type{<:Tuple}, pos::Int = 1)
    hasmethod(h, types) || return false
    anyF = ntuple(i -> i == pos ? SparseFactorization : fieldtype(types, i), fieldcount(types))
    return !(Tuple{typeof(h),anyF...} <: which(h, types).sig)
end

# The functions that SparseArrays serves for `F`, `F'` and `transpose(F)` from the kernels of
# a solver, with arrays of any kind and eltype, and of which `F` has a method of its own.
# Such a method serves `F` with those arrays alone, and leaves the rest to throw: a solver
# defines the kernel, `sparse_ldiv!`, `sparse_refactorize!` or `sparse_lowrankupdate!`.
function bypassed(F::SparseFactorization{T}) where {T}
    TF, V, M, S = typeof(F), Vector{T}, Matrix{T}, SparseMatrixCSC{T,Int}
    calls = ((\, 1, (TF, V)), (\, 1, (TF, M)), (\, 1, (TF, S)), (/, 2, (M, TF)),
             (ldiv!, 1, (TF, M)), (ldiv!, 2, (V, TF, V)), (ldiv!, 2, (M, TF, M)), (rdiv!, 2, (M, TF)),
             (lu!, 1, (TF, S)), (cholesky!, 1, (TF, S)), (ldlt!, 1, (TF, S)), (qr!, 1, (TF, S)),
             (lowrankupdate!, 1, (TF, V)), (lowrankdowndate!, 1, (TF, V)),
             (lowrankupdate, 1, (TF, V)), (lowrankdowndate, 1, (TF, V)))
    return unique!(Symbol[nameof(g) for (g, pos, types) in calls if _hashook(g, Tuple{types...}, pos)])
end

"""
    test_solver(alg::SparseArrays.SparseSolver, f; eltype = Float64, indtype = Int, default = false, exact = false)

Test that the solver `alg` computes the factorization `f`, one of `lu`, `cholesky`, `ldlt`,
`qr` and `bunchkaufman`, of a sparse matrix with the given element and index types as the
interface for solvers requires, in a `@testset`. With `default = true`, also test what a
default solver's factorizations support. With `exact = true`, also test that solving twice
gives the same bits, which a solver that uses several threads may not; otherwise the two
solutions are compared with `≈`.
"""
function test_solver(alg::SparseSolver, f; eltype::Type = Float64, indtype::Type = Int,
                     default::Bool = false, exact::Bool = false)
    T, Ti = eltype, indtype
    @testset "$(nameof(typeof(alg))), $f of $T with $Ti indices" begin
        A = _testmatrix(f, T, Ti)
        W = _operand(f, A)
        D = Matrix(W)
        # the solver takes the matrix, and says so from its type alone
        MT = sparse_matrixtype(f, alg, typeof(W))
        @test MT isa Type
        @test (@inferred sparse_matrixtype(f, alg, typeof(W))) === MT
        # it does not change the caller's matrix, which stores a zero
        stored = map(copy, storage_arrays(W))
        F = f(W; alg)
        @test storage_arrays(W) == stored
        # its factorization is of one type for the types of the solver and the matrix
        @test (@inferred f(W; alg)) isa Factorization
        @test size(F) == size(A)
        # a keyword that it does not take is an `ArgumentError`
        @test_throws ArgumentError f(W; alg, not_a_keyword_of_this_solver = nothing)
        b = convert(Vector{T}, 1:size(A, 1))
        @test F \ b ≈ D \ b
        F isa SparseFactorization && _test_factorization(F, W, exact)
        if f isa HermitianKinds
            # the triangle that the wrapper names is the one factorized
            @test f(_operand(f, A, :L); alg) \ b ≈ D \ b
        elseif f === qr
            # the adjoint and the transpose of the factorization of a tall matrix of full
            # rank give a solution of the underdetermined system, where they solve
            c = convert(Vector{T}, 1:size(A, 2))
            for op in (adjoint, transpose)
                x = result_or_nothing(() -> op(F) \ c)
                x === nothing || @test op(D) * x ≈ c
            end
        end
        # a complex symmetric matrix, for a solver that takes one, is not a Hermitian one
        if (f === ldlt || f === bunchkaufman) && T <: Complex &&
           sparse_matrixtype(f, alg, Symmetric{T,SparseMatrixCSC{T,Ti}}) !== nothing
            S = Symmetric(onetriangle(complexsymmetric(T, Ti), :U))
            c = convert(Vector{T}, 1:size(S, 1))
            @test f(S; alg) \ c ≈ Matrix(S) \ c
        end
        # refactorizing a matrix with the pattern of `A`, where the solver can
        if F isa SparseFactorization && f !== bunchkaufman &&
           _hashook(SparseArrays.sparse_refactorize!, Tuple{typeof(f),typeof(F),typeof(W)}, 2)
            f! = f === lu ? lu! : f === cholesky ? cholesky! : f === qr ? qr! : ldlt!
            # which leaves that matrix, and a copy of `F`, as they were
            G = hasmethod(copy, Tuple{typeof(F)}) ? copy(F) : nothing
            W2 = _operand(f, doubled(A))
            stored = map(copy, storage_arrays(W2))
            @test f!(F, W2) === F
            @test storage_arrays(W2) == stored
            @test F \ b ≈ Matrix(W2) \ b
            G === nothing || @test G \ b ≈ D \ b
            # a matrix with another pattern, of as many entries, is analyzed anew or
            # refused: it is not factorized with the analysis of the pattern of `A`
            p = size(A, 1):-1:1
            W3 = _operand(f, f === qr ? A[p, :] : A[p, p], :L)
            result_or_nothing(() -> f!(F, W3)) === nothing || @test F \ b ≈ Matrix(W3) \ b
        end
        shared_keyword_tests(alg, f, T, Ti, default)
        default && _test_default(alg, f, T, Ti)
    end
    return nothing
end

# what `g()` returns, or `nothing` where it throws
function result_or_nothing(g)
    try
        return g()
    catch e
        e isa InterruptException && rethrow()
        return nothing
    end
end

"""
    test_factorization(F::SparseArrays.SparseFactorization, A; exact = false)

Test that `F`, the factorization of the matrix `A`, solves as SparseArrays builds on its
`SparseArrays.sparse_ldiv!`, and each optional method of the interface that it defines, in a
`@testset`. [`test_solver`](@ref) runs these on the factorization of its solver, and
describes `exact`.
"""
function test_factorization(F::SparseFactorization, A::AbstractMatrix; exact::Bool = false)
    @testset "$(nameof(typeof(F)))" begin
        _test_factorization(F, A, exact)
    end
    return nothing
end

function _test_factorization(F::SparseFactorization{T}, A::AbstractMatrix, exact::Bool) where {T}
    D = Matrix(A)
    m, n = size(D)
    @test size(F) == (m, n)
    @test T === eltype(F)
    b = convert(Vector{T}, 1:m)
    B = convert(Matrix{T}, [i + 2j for i in 1:m, j in 1:2])
    # a sparse right-hand side whose second column has an entry in the last row only
    Bs = sparse([1:m; m], [fill(1, m); 2], [b; b[m]], m, 2)
    # a rectangular factorization solves with itself; a square one with its adjoint and
    # transpose too
    forms = m == n ? ((F, D), (F', copy(D')), (transpose(F), copy(transpose(D)))) : ((F, D),)
    for (G, R) in forms
        @test G \ b ≈ R \ b
        @test G \ B ≈ R \ B
        # right-hand sides of another eltype, and for a real factorization a complex one
        @test G \ collect(1:m) ≈ R \ (1:m)
        T <: Real && @test G \ (b .* (1 + 2im)) ≈ R \ (b .* (1 + 2im))
        # a sparse right-hand side has a sparse solution, which stores no zero
        X = G \ Bs
        @test X isa SparseMatrixCSC && X ≈ R \ Matrix(Bs) && !any(iszero, nonzeros(X))
        x = G \ sparsevec(b)
        @test x isa SparseVector && x ≈ R \ b
        Y = Matrix{T}(undef, n, 2)
        @test ldiv!(Y, G, B) === Y && Y ≈ R \ B
        # columns that are not contiguous are solved through a copy
        Z = zeros(T, 2m, 2)
        Z[1:2:end, :] = B
        @test ldiv!(Y, G, view(Z, 1:2:2m, :)) ≈ R \ B
        # and columns that start further apart than they are long, as LAPACK takes them,
        # are solved where they are
        Z[1:m, :] = B
        @test ldiv!(view(zeros(T, n + 1, 2), 1:n, :), G, view(Z, 1:m, :)) ≈ R \ B
        # a workspace, for a factorization that has one
        ws = sparse_workspace(G)
        @test ldiv!(Y, G, B; workspace = ws) ≈ R \ B
        if m == n
            @test ldiv!(G, copy(B)) ≈ R \ B
            @test B' / G ≈ B' / R
            @test rdiv!(copy(B'), G) ≈ B' / R
        end
    end
    # a solve changes nothing of the factorization that a later one reads, so solving
    # again gives the same solution
    x = F \ b
    @test exact ? F \ b == x : F \ b ≈ x
    # `F` names every array that it holds among its `LinearAlgebra.aliasparts`, those of
    # indices as well as those of its element type: a solve can be handed any of them as its
    # output, a permutation too, and then throws rather than overwrite what it reads
    @test isempty(filter(a -> !LinearAlgebra.deepmightalias(a, F), heldarrays(F)))
    # a factorization in single precision solves a right-hand side in double precision in
    # double precision, by its `LinearAlgebra.Factorization{S}(F)`
    if T === Float32 || T === ComplexF32
        x = F \ convert(Vector{widen(T)}, b)
        @test x isa Vector{widen(T)} && x ≈ D \ b
    end
    # the solves, the refactorizations and the low-rank updates of `F` are the methods of
    # SparseArrays, which call the kernels of the solver: it defines none of them for `F`
    @test bypassed(F) == Symbol[]
    # the determinants, for a solver that defines `logabsdet` of `F`, which is of a square
    # matrix only: `det` and `logdet` of `F` are then LinearAlgebra's, unless it defines
    # `det` too, and those of `F'` and `transpose(F)` are SparseArrays'
    if !_hashook(logabsdet, Tuple{typeof(F)})
        # `det` alone would leave `logdet` and `logabsdet` to throw
        @test !_hashook(det, Tuple{typeof(F)})
    elseif m == n
        @test det(F) ≈ det(D)
        @test det(F') ≈ det(D')
        @test all(logabsdet(F) .≈ logabsdet(D)) && logabsdet(F)[1] isa Real
    else
        @test_throws DimensionMismatch logabsdet(F)
    end
    # the rank is an `Int`, and the solver's estimate is of `F`, `F'` and `transpose(F)`;
    # `sparse_rank` is the name that SparseArrays keeps for the SuiteSparse.jl that Julia ships
    (_hashook(rank, Tuple{typeof(F)}) || _hashook(SparseArrays.sparse_rank, Tuple{typeof(F)})) &&
        @test rank(F) === rank(F') === denserank(D)
    _hashook(SparseArrays.rcond, Tuple{typeof(F)}) &&
        @test 0 <= SparseArrays.rcond(F) == SparseArrays.rcond(F') <= 1
    # low-rank updates leave `F` as it was, and a downdate undoes an update; a solver throws
    # an `ArgumentError` for a factorization that it cannot update, such as a complex one
    C = SparseMatrixCSC{T,SparseArrays.indtype(sparse(A))}(sparse(reshape(b, m, 1)))
    G = m == n && _hashook(SparseArrays.sparse_lowrankupdate!, Tuple{typeof(F),typeof(C)}) ?
        _updated(F, b) : nothing
    if G !== nothing
        @test G \ b ≈ (D + b * b') \ b
        @test F \ b ≈ D \ b
        _hashook(SparseArrays.sparse_lowrankdowndate!, Tuple{typeof(F),typeof(C)}) &&
            @test lowrankdowndate!(G, b) \ b ≈ D \ b
    end
    # the `Q` of a QR factorization, from `sparse_qmul!`
    if hasmethod(SparseArrays.sparse_qmul!, Tuple{Matrix{T},typeof(F),typeof(identity)})
        Q = SparseQ(F)
        @test size(Q) == (m, m) && size(Matrix(Q)) == (m, min(m, n))
        @test Q' * (Q * b) ≈ b
        @test Q * B ≈ Matrix{T}(Q * Matrix{T}(I, m, m)) * B
        @test B' * Q ≈ (Q' * B)'
        @test lmul!(Q, copyto!(view(zeros(T, m + 1, 2), 1:m, :), B)) ≈ Q * B
        _hashook(SparseArrays.sparse_qdet, Tuple{typeof(F)}) &&
            @test det(Q) ≈ det(Q * Matrix{T}(I, m, m))
    end
    return nothing
end

# the rank of a dense matrix, in double precision for an eltype that has no dense `svd`
denserank(D::Matrix{<:LinearAlgebra.BlasFloat}) = rank(D)
denserank(D::Matrix{<:Real}) = rank(convert(Matrix{Float64}, D))
denserank(D::Matrix) = rank(convert(Matrix{ComplexF64}, D))

function _updated(F, b)
    try
        return lowrankupdate(F, b)
    catch e
        e isa ArgumentError || rethrow()
        return nothing
    end
end

# the arrays that `x` holds in its fields, and in theirs, and that are not empty
heldarrays(x) = heldarrays!(Array[], Base.IdSet{Any}(), x, 8)
function heldarrays!(found::Vector{Array}, seen, @nospecialize(x), depth::Int)
    if x isa Array
        !isempty(x) && !any(a -> a === x, found) && push!(found, x)
    elseif depth > 0 && isstructtype(typeof(x)) &&
           !(x isa Union{Type,Module,Function,Task,Symbol,AbstractString,Number,IO}) && !(x in seen)
        ismutable(x) && push!(seen, x)
        for i in 1:nfields(x)
            isdefined(x, i) && heldarrays!(found, seen, getfield(x, i), depth - 1)
        end
    end
    return found
end

# The keywords that solvers share have one meaning. A solver takes `check = false`, and for
# `lu` `allowsingular = true`, as `SparseArrays.sparse_factorize` describes them, or throws
# an `ArgumentError` for it; a default solver takes `check = false`, which `_test_default`
# tests for `lu` and `cholesky`.
function shared_keyword_tests(alg, f, ::Type{T}, ::Type{Ti}, default::Bool) where {T,Ti}
    f === qr && return nothing
    # a matrix whose factorization fails, where every solver finds that it does
    fails = f === lu || f === cholesky
    S = f === lu ? _singular(T, Ti) : Hermitian(f === cholesky ? _indefinite(T, Ti) : _posdef(T, Ti))
    if !(fails && default)
        G = unlessrefused(() -> f(S; alg, check = false))
        G === nothing || @test issuccess(G) === !fails
    end
    if f === lu
        G = unlessrefused(() -> f(S; alg, allowsingular = true))
        G === nothing || @test issuccess(G; allowsingular = true) && !issuccess(G)
    end
    return nothing
end
# what `g()` returns, or `nothing` where it throws an `ArgumentError`
function unlessrefused(g)
    try
        return g()
    catch e
        e isa ArgumentError || rethrow()
        return nothing
    end
end

# What `\`, `factorize`, the determinants, `isposdef`, `rank` and `cond` of a sparse matrix
# call on the factorizations of a default solver, besides a solve.
function _test_default(alg, f, ::Type{T}, ::Type{Ti}) where {T,Ti}
    # A method of `sparse_solver_default` of the solver's package, for this type of matrix or
    # for every matrix that the solver takes, returns the solver: one that another package's
    # method is ambiguous with, or more specific than, does not make it the default.
    MT = f isa HermitianKinds ? Hermitian{T,SparseMatrixCSC{T,Ti}} : SparseMatrixCSC{T,Ti}
    root = Base.moduleroot(parentmodule(typeof(alg)))
    fallbacks = (which(sparse_solver_default, Tuple{Nothing,Type{Nothing}}),
                 which(sparse_solver_default, Tuple{Nothing}))
    declared(sig) = any(m -> !(m in fallbacks) && Base.moduleroot(m.module) === root && sig <: m.sig,
                        methods(sparse_solver_default))
    if declared(Tuple{typeof(sparse_solver_default),typeof(f),Type{MT}})
        @test sparse_solver_default(f, MT) isa typeof(alg)
    end
    if declared(Tuple{typeof(sparse_solver_default),typeof(f)})
        @test sparse_solver_default(f) isa typeof(alg)
    end
    if f === lu
        A = _general(T, Ti)
        D = Matrix(A)
        b = convert(Vector{T}, 1:size(A, 1))
        F = lu(A; alg)
        @test issuccess(F)
        @test F' \ b ≈ D' \ b
        @test transpose(F) \ b ≈ transpose(D) \ b
        @test det(F) ≈ det(D) && all(logabsdet(F) .≈ logabsdet(D))
        # a singular matrix throws, or with `check = false` gives a factorization that failed,
        # whose determinant is zero
        S = _singular(T, Ti)
        @test_throws SingularException lu(S; alg)
        G = lu(S; alg, check = false)
        @test !issuccess(G)
        @test iszero(det(G)) && first(logabsdet(G)) == -Inf
    elseif f === cholesky
        A = Hermitian(_posdef(T, Ti))
        F = cholesky(A; alg)
        @test issuccess(F) && isposdef(F)
        @test first(logabsdet(F)) ≈ first(logabsdet(Matrix(A)))
        # a matrix that is not positive definite fails without an error, and is then
        # refactorized as LDLᵀ, as `factorize` does
        N = Hermitian(_indefinite(T, Ti))
        G = cholesky(N; alg, check = false)
        @test !issuccess(G) && !isposdef(G)
        @test ldlt!(G, N; check = false) === G
        b = convert(Vector{T}, 1:size(N, 1))
        issuccess(G) && @test G \ b ≈ Matrix(N) \ b
    elseif f === ldlt
        N = Hermitian(_indefinite(T, Ti))
        @test issuccess(ldlt(N; alg, check = false)) isa Bool
    elseif f === qr
        # the least-squares solution of a tall matrix, the minimum-norm one from the adjoint,
        # and the rank that the tolerance `tol` finds
        A = _tall(T, Ti)
        D = Matrix(A)
        F = qr(A; alg)
        c = convert(Vector{T}, 1:size(A, 2))
        @test F' \ c ≈ D' \ c
        R = _deficient(T, Ti)
        @test rank(qr(R; alg, tol = sqrt(eps(real(float(T)))))) == 2
    end
    return nothing
end

end # module
