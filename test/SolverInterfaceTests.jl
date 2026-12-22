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
# 1. any solver: `sparse_matrixtype` and `sparse_factorize`;
# 2. a factorization that is a `SparseArrays.SparseFactorization`: the solves that
#    SparseArrays builds on `sparse_ldiv!`, and each optional hook that it defines;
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
    sparse_matrixtype, sparse_workspace

export test_solver, test_factorization

# test code runs once, so it is compiled without optimization
Base.Experimental.@compiler_options optimize=0

const HermitianKinds = Union{typeof(cholesky),typeof(ldlt),typeof(bunchkaufman)}

# Fixed matrices with the property each test relies on. The Hermitian ones are diagonally
# dominant, so positive definite, and complex with an antisymmetric imaginary part.
_values(::Type{T}, re, im) where {T} = convert(Matrix{T}, T <: Complex ? complex.(re, im) : re)
_matrix(::Type{T}, ::Type{Ti}, re, im = zero(re)) where {T,Ti} =
    SparseMatrixCSC{T,Ti}(sparse(_values(T, re, im)))
const _SKEW = [0 1 0 -1; -1 0 0 0; 0 0 0 1; 1 0 -1 0]
# nonsingular and not symmetric
_general(T, Ti) = _matrix(T, Ti, [4 1 0 0; 2 5 1 0; 0 1 6 2; 1 0 0 3], [0 1 0 0; 0 0 1 0; 0 0 0 1; 1 0 0 0])
# singular, with a matching of full size, so that only the arithmetic finds it
_singular(T, Ti) = _matrix(T, Ti, [1 2 0 0; 2 4 0 0; 0 0 3 1; 0 0 1 2])
_posdef(T, Ti) = _matrix(T, Ti, [6 1 0 2; 1 5 1 0; 0 1 7 1; 2 0 1 8], _SKEW)
# Hermitian with eigenvalues of both signs
_indefinite(T, Ti) = _matrix(T, Ti, [1 2 0 0; 2 1 0 0; 0 0 3 1; 0 0 1 2])
# tall, of full rank, and of rank 2
_tall(T, Ti) = _matrix(T, Ti, [1 0 2; 0 3 0; 4 0 1; 0 1 0; 2 0 0], [0 1 0; 0 0 0; 1 0 0; 0 0 1; 0 0 0])
_deficient(T, Ti) = _matrix(T, Ti, [1 2 0; 2 4 0; 0 0 1; 1 2 0; 0 0 2])

_operand(f, A) = f isa HermitianKinds ? Hermitian(A) : A
_testmatrix(f, T, Ti) = f isa HermitianKinds ? _posdef(T, Ti) : f === qr ? _tall(T, Ti) : _general(T, Ti)

# whether `F` has a method of the hook `h` of its own, at argument `pos`, besides the method
# for any `SparseFactorization`
function _hashook(h, types::Type{<:Tuple}, pos::Int = 1)
    hasmethod(h, types) || return false
    return Base.unwrap_unionall(which(h, types).sig).parameters[pos + 1] !== SparseFactorization
end

"""
    test_solver(alg::SparseArrays.SparseSolver, f; eltype = Float64, indtype = Int, default = false)

Test that the solver `alg` computes the factorization `f`, one of `lu`, `cholesky`, `ldlt`,
`qr` and `bunchkaufman`, of a sparse matrix with the given element and index types as the
interface for solvers requires, in a `@testset`. With `default = true`, also test what a
default solver's factorizations support.
"""
function test_solver(alg::SparseSolver, f; eltype::Type = Float64, indtype::Type = Int,
                     default::Bool = false)
    T, Ti = eltype, indtype
    @testset "$(nameof(typeof(alg))), $f of $T with $Ti indices" begin
        A = _testmatrix(f, T, Ti)
        W = _operand(f, A)
        D = Matrix(W)
        # the solver takes the matrix, and says so from its type alone
        MT = sparse_matrixtype(f, alg, typeof(W))
        @test MT isa Type
        @test (@inferred sparse_matrixtype(f, alg, typeof(W))) === MT
        # it does not change the caller's matrix
        stored = (copy(getcolptr(A)), copy(rowvals(A)), copy(nonzeros(A)))
        F = f(W; alg)
        @test F isa Factorization
        @test (getcolptr(A), rowvals(A), nonzeros(A)) == stored
        @test size(F) == size(A)
        # a keyword that it does not take is an `ArgumentError`
        @test_throws ArgumentError f(W; alg, not_a_keyword_of_this_solver = nothing)
        b = convert(Vector{T}, 1:size(A, 1))
        @test F \ b ≈ D \ b
        F isa SparseFactorization && _test_factorization(F, W)
        # refactorizing a matrix with the pattern of `A`, where the solver can
        if F isa SparseFactorization && f !== qr && f !== bunchkaufman &&
           _hashook(SparseArrays.sparse_refactorize!, Tuple{typeof(f),typeof(F),typeof(W)}, 2)
            f! = f === lu ? lu! : f === cholesky ? cholesky! : ldlt!
            W2 = _operand(f, A + A)
            @test f!(F, W2) === F
            @test F \ b ≈ Matrix(W2) \ b
        end
        default && _test_default(alg, f, T, Ti)
    end
    return nothing
end

"""
    test_factorization(F::SparseArrays.SparseFactorization, A)

Test that `F`, the factorization of the matrix `A`, solves as SparseArrays builds on its
`SparseArrays.sparse_ldiv!`, and each optional hook of the interface that it defines, in a
`@testset`. [`test_solver`](@ref) runs these on the factorization of its solver.
"""
function test_factorization(F::SparseFactorization, A::AbstractMatrix)
    @testset "$(nameof(typeof(F)))" begin
        _test_factorization(F, A)
    end
    return nothing
end

function _test_factorization(F::SparseFactorization{T}, A::AbstractMatrix) where {T}
    D = Matrix(A)
    m, n = size(D)
    @test size(F) == (m, n)
    @test T === eltype(F)
    b = convert(Vector{T}, 1:m)
    B = convert(Matrix{T}, [i + 2j for i in 1:m, j in 1:2])
    # a rectangular factorization solves with itself; a square one with its adjoint and
    # transpose too
    forms = m == n ? ((F, D), (F', copy(D')), (transpose(F), copy(transpose(D)))) : ((F, D),)
    for (G, R) in forms
        @test G \ b ≈ R \ b
        @test G \ B ≈ R \ B
        # right-hand sides of another eltype, and for a real factorization a complex one
        @test G \ collect(1:m) ≈ R \ (1:m)
        T <: Real && @test G \ (b .* (1 + 2im)) ≈ R \ (b .* (1 + 2im))
        # a sparse right-hand side has a sparse solution
        X = G \ sparse(B)
        @test X isa SparseMatrixCSC && X ≈ R \ B
        x = G \ sparsevec(b)
        @test x isa SparseVector && x ≈ R \ b
        Y = Matrix{T}(undef, n, 2)
        @test ldiv!(Y, G, B) === Y && Y ≈ R \ B
        # columns that are not contiguous are solved through a copy
        Z = zeros(T, 2m, 2)
        Z[1:2:end, :] = B
        @test ldiv!(Y, G, view(Z, 1:2:2m, :)) ≈ R \ B
        # a workspace, for a factorization that has one
        ws = sparse_workspace(G)
        @test ldiv!(Y, G, B; workspace = ws) ≈ R \ B
        if m == n
            @test ldiv!(G, copy(B)) ≈ R \ B
            @test B' / G ≈ B' / R
            @test rdiv!(copy(B'), G) ≈ B' / R
        end
    end
    # a solve only reads the factorization
    @test F \ b == F \ b
    # a factorization in single precision solves a right-hand side in double precision in
    # double precision, by its `LinearAlgebra.Factorization{S}(F)`
    if T === Float32 || T === ComplexF32
        x = F \ convert(Vector{widen(T)}, b)
        @test x isa Vector{widen(T)} && x ≈ D \ b
    end
    if m == n && _hashook(SparseArrays.sparse_logabsdet, Tuple{typeof(F)})
        @test det(F) ≈ det(D)
        @test det(F') ≈ det(D')
        @test all(logabsdet(F) .≈ logabsdet(D))
    end
    _hashook(SparseArrays.sparse_rank, Tuple{typeof(F)}) && @test rank(F) === _denserank(D)
    _hashook(SparseArrays.sparse_rcond, Tuple{typeof(F)}) && @test 0 <= SparseArrays.rcond(F) <= 1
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
        _hashook(SparseArrays.sparse_qdet, Tuple{typeof(F)}) && @test abs(det(Q)) ≈ 1
    end
    return nothing
end

# the rank of a dense matrix, in double precision for an eltype that has no dense `svd`
_denserank(D::Matrix{<:LinearAlgebra.BlasFloat}) = rank(D)
_denserank(D::Matrix{<:Real}) = rank(convert(Matrix{Float64}, D))
_denserank(D::Matrix) = rank(convert(Matrix{ComplexF64}, D))

function _updated(F, b)
    try
        return lowrankupdate(F, b)
    catch e
        e isa ArgumentError || rethrow()
        return nothing
    end
end

# What `\`, `factorize`, the determinants, `isposdef`, `rank` and `cond` of a sparse matrix
# call on the factorizations of a default solver, besides a solve.
function _test_default(alg, f, ::Type{T}, ::Type{Ti}) where {T,Ti}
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
