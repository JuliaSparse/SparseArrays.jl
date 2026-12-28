# This file is a part of Julia. License is MIT: https://julialang.org/license

module SparseCholeskyTests
# The LDLᵀ and Cholesky factorizations written in Julia, of the eltypes that no other solver
# takes, and through `alg` of any other.
#
# Sections, in order:
# - The factorizations
# - Forms of the operands
# - Orderings
# - Failed factorizations
# - Refactorization
# - The tests of the interface

using Test
using SparseArrays
using SparseArrays: GenericSparseCholesky, GenericSparseLDLt, SparseCholesky, SparseLU
using LinearAlgebra
include("testhelpers.jl")

# the tests that a package runs on its own solver, which define a module
isdefined(Main, :SolverInterfaceTests) ||
    Base.include(Main, joinpath(@__DIR__, "SolverInterfaceTests.jl"))

using Main.SolverInterfaceTests

# A Hermitian matrix of order 16 that is not positive definite. It is strictly diagonally
# dominant with diagonal entries of both signs, so that it has an LDLᴴ factorization in
# every order of its columns: the solver takes another order with SuiteSparse.jl than
# without. Its factor fills in, and no complex entry equals its conjugate.
function indefinite(::Type{T}) where {T}
    A = spzeros(T, 16, 16)
    edges = ((1, 4), (1, 8), (2, 5), (2, 8), (3, 4), (3, 7), (4, 6), (5, 8), (6, 7))
    for (i, j) in (edges..., (8, 9), map(e -> e .+ 8, edges)...)
        A[i, j] = T <: Complex ? T(1, isodd(i) ? 1 : -1) : T(1)
        A[j, i] = conj(A[i, j])
    end
    for i in 1:16
        A[i, i] = isodd(i) ? T(6 + i) : -T(6 + i)
    end
    return A
end

# the same with a positive diagonal, which makes it positive definite
function definite(::Type{T}) where {T}
    A = indefinite(T)
    for i in 2:2:16
        A[i, i] = -A[i, i]
    end
    return A
end


# ---- The factorizations ----

@testset "ldlt of a matrix that no other solver takes" begin
    A = indefinite(BigFloat)
    D = Matrix(A)
    F = @inferred ldlt(A)
    @test F isa SparseCholesky{BigFloat,Int} && issuccess(F) && size(F) == (16, 16)
    L = F.L
    @test mismatch(L, UnitLowerTriangular(Matrix(L))) === nothing
    @test L * F.D * F.U ≈ A[F.p, F.p] && F.U == L'
    @test any(<(0), F.D.diag) && nnz(L) > nnz(tril(A))
    b = BigFloat.(1:16)
    @test @inferred(F \ b) ≈ D \ b
    @test det(F) ≈ det(D)
    # what CHOLMOD's factorization gives too: the entries of L, the pivots and the matrix again
    @test nnz(F) == nnz(L) && diag(F) == F.D.diag && mismatch(sparse(F), D; approx=true) === nothing
    # a zero pivot throws, or with `check = false` gives a factorization that failed
    Z = sparse(BigFloat[0 1; 1 0])
    @test_throws ZeroPivotException(1) ldlt(Z)
    G = ldlt(Z; check=false)
    @test !issuccess(G)
    @test_throws ZeroPivotException(1) G \ b[1:2]
    # `ldlt!` factorizes another matrix of that size in the same object
    T = sparse(BigFloat[2 1; 1 -3])
    @test ldlt!(G, T) === G && G \ b[1:2] ≈ Matrix(T) \ b[1:2]
    # `shift` factorizes `A + shift*I`
    @test ldlt(A; shift=2) \ b ≈ (D + 2I) \ b
    @test_throws "takes the keywords `check`, `shift`, `perm` and `ordering` of `ldlt`, not `tol`" ldlt(A; tol=1)
end

@testset "cholesky of a matrix that no other solver takes" begin
    A = definite(BigFloat)
    D = Matrix(A)
    F = @inferred cholesky(A)
    @test F isa SparseCholesky{BigFloat,Int} && issuccess(F) && isposdef(F)
    L = F.L
    @test mismatch(L, LowerTriangular(Matrix(L))) === nothing
    @test L * F.U ≈ A[F.p, F.p] && F.U == L' && nnz(L) > nnz(tril(A))
    b = BigFloat.(1:16)
    @test @inferred(F \ b) ≈ D \ b
    @test logdet(F) ≈ logdet(D)
    # a matrix that is not positive definite throws, or with `check = false` fails; `ldlt!`
    # then computes its LDLᴴ factorization in the same object, and `cholesky!` another
    N = indefinite(BigFloat)
    @test isposdef(A) && !isposdef(N)
    @test_throws PosDefException cholesky(N)
    G = cholesky(N; check=false)
    @test !issuccess(G) && !isposdef(G)
    @test_throws PosDefException G \ b
    @test ldlt!(G, N) === G && issuccess(G) && !isposdef(G) && G \ b ≈ Matrix(N) \ b
    @test cholesky!(G, A) === G && isposdef(G) && G \ b ≈ D \ b
    # a pivoting strategy, which it does not take, makes no dense copy that was not asked for
    @test_throws "factorize a dense copy with" cholesky(A, RowMaximum())
end


# ---- Forms of the operands ----

# Each form of a Hermitian matrix is factorized, and refactorized, as the matrix that it stands
# for, whichever triangle and copy it takes
@testset "ldlt of every form of a matrix" begin
    S = sparse(ComplexF64[9 1+im 0 2; 1-im 8 3 0; 0 3 7 1-2im; 2 0 1+2im 6])
    b = ComplexF64[1, 3im, -1, 4]
    alg = GenericSparseLDLt()
    # standard: the transpose of a complex Hermitian matrix, which stays lazy
    forms = @static COMPREHENSIVE ? sparseforms(S; hermitian=true) : ("transpose of a Hermitian" => transpose(Hermitian(S)),)
    F = ldlt(S; alg)
    @test isempty(failingforms(A -> ldlt(A; alg) \ b ≈ Matrix(A) \ b, forms))
    @test isempty(failingforms(A -> ldlt!(F, A) === F && F \ b ≈ Matrix(A) \ b, forms))
    @static if COMPREHENSIVE
        # the form of a complex `Symmetric` matrix, which is not Hermitian, is kept
        C = S + im * I
        for A in (Symmetric(C), Symmetric(C, :L), Symmetric(copy(C')'), Symmetric(view(C, :, 1:4)))
            @test ldlt(A; alg) \ b ≈ Matrix(A) \ b && ldlt!(F, A) \ b ≈ Matrix(A) \ b
        end
    end
end

# Each form of a Hermitian matrix is factorized, and refactorized, as the matrix that it stands
# for, whichever triangle and copy it takes
@testset "cholesky of every form of a matrix" begin
    S = sparse(ComplexF64[9 1+im 0 2; 1-im 8 3 0; 0 3 7 1-2im; 2 0 1+2im 6])
    b = ComplexF64[1, 3im, -1, 4]
    alg = GenericSparseCholesky()
    # standard: the transpose of a complex Hermitian matrix, which stays lazy
    forms = @static COMPREHENSIVE ? sparseforms(S; hermitian=true) : ("transpose of a Hermitian" => transpose(Hermitian(S)),)
    F = cholesky(S; alg)
    @test isempty(failingforms(A -> cholesky(A; alg) \ b ≈ Matrix(A) \ b, forms))
    @test isempty(failingforms(A -> cholesky!(F, A) === F && F \ b ≈ Matrix(A) \ b, forms))
    @static if COMPREHENSIVE
        @test isempty(failingforms(A -> isposdef(A) && logdet(A) ≈ logdet(Matrix(A)), forms))
        # `\` and `factorize` take this factorization of each form, by its values
        Sb = SparseMatrixCSC{Complex{BigFloat},Int}(S)
        @test isempty(failingforms(A -> A \ b ≈ Matrix(A) \ b && issuccess(factorize(A)) && eltype(factorize(A)) == eltype(Sb),
                                   sparseforms(Sb; hermitian=true)))
    end
end

@static if COMPREHENSIVE
@testset "element types, triangles and complex symmetric matrices" begin
    alg = GenericSparseLDLt()
    # exact for rationals, and in floating point for integers
    A = indefinite(Rational{BigInt})
    F = @inferred ldlt(A; alg)
    @test F isa SparseCholesky{Rational{BigInt},Int} && F.L * F.D * F.L' == A[F.p, F.p]
    @test det(F) == det(Matrix(A)) && F \ (A * (1:16)) == 1:16
    # `sparse(F)` is in the order of the matrix, with its index type, and `diag(F)` is a copy
    A32 = SparseMatrixCSC{Rational{BigInt},Int32}(A)
    F = ldlt(A32; alg, perm=mod1.(7 .* (1:16), 16))
    @test mismatch(sparse(F), Matrix(A); Ti=Int32) === nothing && diag(F) !== F.D.diag
    @test ldlt(indefinite(Int); alg) isa SparseCholesky{Float64,Int}
    X = indefinite(DualNumber)
    @test ldlt(X) \ DualNumber.(1:16) ≈ Matrix(X) \ DualNumber.(1:16)
    # either triangle of a complex Hermitian matrix: the other one and the imaginary part
    # of the diagonal are not read
    C = indefinite(ComplexF64)
    Cd = Matrix(C)
    b = complex.(1.0:16, 16:-1.0:1)
    for uplo in (:U, :L)
        P = (uplo === :U ? triu(C) + 7 * tril(C, -1) : tril(C) + 7 * triu(C, 1)) + im * I
        F = ldlt(Hermitian(P, uplo); alg)
        @test F.L * F.D * F.L' ≈ C[F.p, F.p] && isreal(F.D)
        @test F \ b ≈ Cd \ b && F' \ b ≈ Cd \ b && transpose(F) \ b ≈ transpose(Cd) \ b
        @test all(logabsdet(F) .≈ logabsdet(Cd))
    end
    # a complex symmetric matrix is factorized as L * D * transpose(L)
    S = Symmetric(triu(C) + 7 * tril(C, -1) + im * I)
    Sd = Matrix(S)
    F = @inferred ldlt(S)
    @test F isa SparseCholesky{ComplexF64,Int} && F.L * F.D * transpose(F.L) ≈ Sd[F.p, F.p]
    @test F.U == transpose(F.L) && !isreal(F.D) && det(F) ≈ det(Sd) && sparse(F) ≈ Sd
    @test F \ b ≈ Sd \ b && F' \ b ≈ Sd' \ b && transpose(F) \ b ≈ Sd \ b
    @test occursin("L * D * transpose(L)", show_plain(F))
    # a solve with a workspace does not allocate
    R = indefinite(Float64)
    F = ldlt(R; alg)
    x, r = zeros(16), collect(1.0:16)
    @test allocated_bytes(ldiv!, x, F, r; workspace=SparseArrays.sparse_workspace(F)) == 0
    @test x ≈ Matrix(R) \ r
    # an output that is the permutation of `F` is refused, as one that is its values is
    @test_throws ArgumentError ldiv!(F.p, F, r)
    @test isperm(F.p) && F \ r ≈ x
    # sizes 0 and 1, and a stored zero, which is an entry of the pattern
    E = spzeros(BigFloat, 0, 0)
    @test isone(det(ldlt(E))) && ldlt(E) \ BigFloat[] == BigFloat[]
    O = sparse(fill(big(-2.0), 1, 1))
    @test ldlt(O) \ [1] == [-0.5]
    Sz = sparse([1, 2, 3, 1, 3], [1, 2, 3, 3, 1], Rational{Int}[2, 3, 4, 0, 0])
    @test nnz(ldlt(Sz; alg, perm=1:3).L) == 4
    # an element type without the arithmetic throws from that arithmetic, as for `lu`
    M = Hermitian(sparse(Meters.([1 2; 2 1])))
    @test_throws MethodError ldlt(M)
    # the pivots of a Hermitian matrix are multiplied as real numbers, so that a determinant
    # that overflows, or an infinite pivot, gives no NaN
    V = Hermitian(sparse(Diagonal(ComplexF64[1e200, 1e200, Inf])))
    @test det(ldlt(V; alg)) === complex(Inf) && logabsdet(ldlt(V; alg)) === (Inf, complex(1.0))
    # `shift` reaches a diagonal entry that is not stored, and `ldlt!` takes it too
    Z = sparse(Rational{Int}[0 1; 1 0])
    F = ldlt(Z; alg, shift=1 // 2)
    @test F.L * F.D * F.L' == (Z + I // 2)[F.p, F.p]
    @test ldlt!(F, Z; shift=2) === F && F.L * F.D * F.L' == (Z + 2I)[F.p, F.p]
    # The symmetric form requires a multiplication that commutes, which is known of real and
    # complex numbers alone: a `Symmetric` matrix of another eltype is refused, by `ldlt!`
    # before it writes, and the Hermitian form is exact for it. The conjugate of a matrix is
    # solved with through its factors for those numbers only too.
    Quaternion = quaternion_type()
    Q = sparse(reshape(Quaternion.(eachcol(fixturedense(Float64, 9, 4))...), 3, 3))
    H = Hermitian(Q + Q' + 40I)
    N = ldlt(H)
    L = N.L
    @test maximum(abs, L * N.D * L' - H[N.p, N.p]) < 1e-12
    @test_throws "requires real or complex numbers" ldlt(Symmetric(Q))
    @test_throws "Wrap a Hermitian matrix in `Hermitian`" ldlt!(N, Symmetric(Q))
    @test N.L === L && issuccess(N)
    @test_throws "only for real and complex numbers" transpose(N) \ Quaternion.(1.0:3, 0, 0, 0)
    # the default solver is inferred for either wrapper
    @test @inferred(SparseArrays._defaultsolver(ldlt, typeof(Symmetric(C)))) === alg
    @test propertynames(F) == (:L, :U, :D, :p, :info)
    @test_throws "has no property `P`" F.P
end
end

@static if COMPREHENSIVE
@testset "cholesky: element types, triangles and failures" begin
    alg = GenericSparseCholesky()
    # integers and rationals are factorized in floating point, and `Float16` in its own type
    for (T, S) in ((Int, Float64), (Rational{Int}, Float64), (Float16, Float16), (DualNumber, DualNumber))
        @test @inferred(cholesky(definite(T); alg)) isa SparseCholesky{S,Int}
    end
    # either triangle of a complex Hermitian matrix
    C = definite(ComplexF64)
    Cd = Matrix(C)
    b = complex.(1.0:16, 16:-1.0:1)
    for uplo in (:U, :L)
        P = (uplo === :U ? triu(C) + 7 * tril(C, -1) : tril(C) + 7 * triu(C, 1)) + im * I
        F = cholesky(Hermitian(P, uplo); alg)
        @test F.L * F.L' ≈ C[F.p, F.p] && all(x -> isreal(x) && real(x) > 0, diag(F.L))
        @test F \ b ≈ Cd \ b && F' \ b ≈ Cd \ b && transpose(F) \ b ≈ transpose(Cd) \ b
        @test det(F) ≈ det(Cd) && all(logabsdet(F) .≈ logabsdet(Cd))
    end
    F = cholesky(C; alg, perm=16:-1:1)
    @test F.p == 16:-1:1 && propertynames(F) == (:L, :U, :p, :info)
    @test_throws "has no `D`" F.D
    @test occursin("A[p, p] = L * L'", show_plain(F))
    # as CHOLMOD's gives them, `diag(F)` is the diagonal of L and `sparse(F)` the matrix in
    # its own order; `cholesky!` refuses a matrix of another size too
    @test diag(F) == diag(F.L) && nnz(F) == nnz(F.L) && mismatch(sparse(F), Cd; approx=true) === nothing
    C15 = C[1:15, 1:15]
    @test_throws "`cholesky!` factorizes a matrix of the size of the factorization" cholesky!(F, C15)
    @test size(F) == (16, 16) && F \ b ≈ Cd \ b
    # `shift` factorizes `A + shift*I`, in `cholesky!` too
    @test cholesky(C; alg, shift=2) \ b ≈ (Cd + 2I) \ b && cholesky!(F, C; shift=2) \ b ≈ (Cd + 2I) \ b
    @test_throws "`check`, `shift`, `perm` and `ordering` of `cholesky`, not `tol`" cholesky(C; alg, tol=1)
    @test_throws "`reuse_symbolic` of `cholesky!`, not `tol`" cholesky!(F, C; tol=1)
    # a factorization in rationals cannot hold a Cholesky factorization, whose square roots
    # would be rounded into rationals that grow with every operation
    R = definite(Rational{BigInt})
    G = ldlt(R; alg=GenericSparseLDLt())
    @test_throws "does not hold the square roots" cholesky!(G, R)
    @test issuccess(G) && G.L * G.D * G.L' == R[G.p, G.p]
    # the second pivot is zero, and one that is NaN is not positive either
    Z = sparse(BigFloat[4 2 0; 2 1 1; 0 1 3])
    @test_throws PosDefException(2) cholesky(Z)
    F = cholesky(Z; check=false)
    @test !issuccess(F) && mismatch(F.L, LowerTriangular(Matrix(F.L))) === nothing
    @test_throws PosDefException(2) det(F)
    # the exception names the row and column of the matrix, and `F.info` the position in `F.p`
    @test_throws PosDefException(2) cholesky(Z; perm=[3, 1, 2])
    @test cholesky(Z; perm=[3, 1, 2], check=false).info == 3
    @test startswith(show_plain(F), "Failed factorization")
    Zn = Hermitian(sparse(BigFloat[NaN 0; 0 1]))
    @test !issuccess(cholesky(Zn; check=false))
    # an infinite pivot is positive, as in a dense factorization, and a determinant that
    # overflows is infinite
    V = Hermitian(sparse(Diagonal(ComplexF64[1e200, 1e200, Inf])))
    @test issuccess(cholesky(V; alg)) && det(cholesky(V; alg)) === complex(Inf)
    # an element type without square roots has an `ldlt`
    @test_throws "`ldlt` computes" SparseArrays.sparse_factorize(cholesky, alg, Hermitian(opcount_sparse(sparse([4.0 1; 1 3]))))
    # an LDLᴴ factorization is positive definite where its `D` is positive
    @test isposdef(ldlt(definite(BigFloat))) && !isposdef(ldlt(Symmetric(triu(definite(Complex{BigFloat})))))
    # Hermitian `\`, `factorize` and `det` take this factorization, and the LU factorization of
    # a matrix that is not positive definite
    A = definite(BigFloat)
    @test factorize(Hermitian(A)) isa SparseCholesky{BigFloat,Int} && factorize(A) isa SparseCholesky{BigFloat,Int}
    b = ones(16)
    @test (A \ b)::Vector{BigFloat} ≈ Matrix(A) \ b && det(Symmetric(A)) ≈ det(Matrix(A))
    N = indefinite(BigFloat)
    @test factorize(N) isa SparseLU{BigFloat,Int} && N \ b ≈ Matrix(N) \ b
end
end


# ---- Orderings ----

@static if COMPREHENSIVE
@testset "the order of the columns" begin
    # `perm` and `ordering` reach the helper that every factorization written in Julia
    # shares, whose rule `symbolic.jl` tests
    A = indefinite(BigFloat)
    perm = mod1.(7 .* (1:16), 16)
    F = ldlt(A; perm)
    @test F.p == perm && F.L * F.D * F.L' ≈ A[perm, perm]
    F = ldlt(A; ordering=MockSymmetricOrdering(missing, true))
    @test F.p == 16:-1:1 && F.L * F.D * F.L' ≈ A[F.p, F.p]
    # `:amd` names the default ordering, whichever package provides it
    F = ldlt(A; ordering=:amd)
    @test isperm(F.p) && F.L * F.D * F.L' ≈ A[F.p, F.p]
    # a column that stores a row twice is refused, as `sparselu` refuses it
    T = spdiagm(-1 => ones(3), 0 => fill(4.0, 4), 1 => ones(3))
    rows = copy(rowvals(T))
    rows[3] = 2
    twice = SparseMatrixCSC(4, 4, SparseArrays.getcolptr(T), rows, nonzeros(T))
    @test_throws "whose column 2 stores row 2 twice" ldlt(Symmetric(twice, :L); alg=GenericSparseLDLt())
    @test_throws "whose column 2 stores row 2 twice" cholesky(Symmetric(twice, :L); alg=GenericSparseCholesky())
end
end


# ---- Failed factorizations ----

@static if COMPREHENSIVE
@testset "a zero pivot" begin
    # the third pivot is zero in the natural order
    A = sparse(Rational{Int}[2 1 0 0; 1 1 1 0; 0 1 2 1; 0 0 1 3])
    alg = GenericSparseLDLt()
    @test_throws ZeroPivotException(3) ldlt(A; alg, perm=1:4)
    F = ldlt(A; alg, perm=1:4, check=false)
    @test !issuccess(F) && !issuccess(F')
    # the factors of the rows before the pivot, in a valid pattern
    L = F.L
    @test mismatch(L, UnitLowerTriangular(Matrix(L))) === nothing
    @test (L * F.D * L')[1:2, 1:2] == A[1:2, 1:2]
    @test_throws ZeroPivotException(3) det(F)
    @test_throws ZeroPivotException(3) logabsdet(F)
    # it has its pivots and its pattern, and no matrix
    @test diag(F) == [2, 1 // 2, 0, 0] && nnz(F) == nnz(L)
    @test_throws ZeroPivotException(3) sparse(F)
    @test_throws ZeroPivotException(3) F \ sparse([1, 2, 3, 4])
    @test startswith(show_plain(F), "Failed factorization")
    # the exception names the row and column of the matrix, and `F.info` the position in `F.p`
    Z = sparse(Rational{Int}[1 0 0; 0 0 0; 0 0 1])
    @test_throws ZeroPivotException(2) ldlt(Z; alg, perm=[1, 3, 2])
    F = ldlt(Z; alg, perm=[1, 3, 2], check=false)
    @test F.info == 3 && F.p[F.info] == 2
    @test_throws ZeroPivotException(2) F \ [1, 2, 3]
    # which leaves the destination of an in-place solve as it was
    x = Rational{Int}[7, 7, 7]
    @test_throws ZeroPivotException(2) ldiv!(x, F, Rational{Int}[1, 2, 3])
    @test x == [7, 7, 7]
    # only a zero fails: a NaN or an infinite pivot is a pivot, as in a dense factorization
    for (value, pivots) in ((NaN, [1, NaN, NaN]), (Inf, [1, Inf, 1]))
        F = ldlt(Hermitian(sparse([1 1 0; 1 value 1; 0 1 1])); alg, perm=1:3)
        @test issuccess(F) && isequal(F.D.diag, pivots)
    end
end
end


# ---- Refactorization ----

@static if COMPREHENSIVE
@testset "ldlt! reuses the analysis of a matrix with the same pattern" begin
    A = indefinite(BigFloat)
    D = Matrix(A)
    b = BigFloat.(1:16)
    F = ldlt(A)
    L, p = F.L, F.p
    @test ldlt!(F, 2A) === F && F.L === L && F.p === p && F \ b ≈ 2D \ b
    G = copy(F)
    # another pattern, a given order and `reuse_symbolic = false` analyze the matrix anew
    T = sparse(SymTridiagonal(BigFloat.(4:19), ones(BigFloat, 15)))
    @test ldlt!(F, T) === F && F.L !== L && F \ b ≈ Matrix(T) \ b
    @test G \ b ≈ 2D \ b
    @test ldlt!(F, A; perm=16:-1:1).p == 16:-1:1 && F \ b ≈ D \ b
    L = F.L
    @test ldlt!(F, A; reuse_symbolic=false).L !== L && F \ b ≈ D \ b
    # an ordering that the caller named is that of the next analysis too
    F = ldlt(A; ordering=:natural)
    @test ldlt!(F, T).p == 1:16 && ldlt!(F, A; reuse_symbolic=false).p == 1:16
    # a complex symmetric matrix in the factorization of a Hermitian one
    C = indefinite(Complex{BigFloat})
    S = Symmetric(triu(C))
    H = ldlt(Hermitian(C))
    @test ldlt!(H, S) === H && H.L * H.D * transpose(H.L) ≈ S[H.p, H.p]
    # a matrix whose values do not convert leaves the factorization as it was
    L = F.L
    @test_throws InexactError ldlt!(F, Hermitian(C))
    @test F.L === L && F \ b ≈ D \ b
    @test_throws "`reuse_symbolic` of `ldlt!`, not `tol`" ldlt!(F, A; tol=1)
    # `F` keeps its element type: a matrix of a wider one is converted to it
    @test ldlt!(ldlt(indefinite(Float32); alg=GenericSparseLDLt()), indefinite(Float64)) isa SparseCholesky{Float32,Int}
    # a matrix of another size is refused whatever the keywords, as CHOLMOD refuses it, and
    # leaves the factorization as it was
    @test_throws DimensionMismatch ldlt!(F, sparse(BigFloat[2 1; 1 3]))
    @test_throws "of the size of the factorization, (16, 16)" ldlt!(F, T[1:15, 1:15]; reuse_symbolic=false)
    @test F.L === L && F \ b ≈ D \ b
    # a zero pivot leaves it failed
    Z = copy(A)
    Z[1, 1] = 0
    @test_throws ZeroPivotException(1) ldlt!(F, Z)
    @test !issuccess(F) && !issuccess(ldlt!(F, Z; check=false))
    # the arrays that `F.L` and `F.D` hand out are checked before they are written or read
    # without a bounds check: resized ones are not solved with, and are replaced
    F = ldlt(A)
    L = F.L
    resize!(nonzeros(L), 3)
    @test_throws "were resized" F \ b
    @test ldlt!(F, A) === F && F.L !== L && F \ b ≈ D \ b
    resize!(F.D.diag, 3)
    @test_throws DimensionMismatch F \ b
    @test ldlt!(F, A) === F && F \ b ≈ D \ b
end
end


# ---- The tests of the interface ----

@static if COMPREHENSIVE
@testset "the tests of the interface that a solver's package runs" begin
    test_solver(GenericSparseLDLt(), ldlt; default=true)
    test_solver(GenericSparseLDLt(), ldlt; eltype=Complex{BigFloat}, indtype=Int32, default=true)
    test_solver(GenericSparseLDLt(), ldlt; eltype=Float32, default=true)
    test_solver(GenericSparseCholesky(), cholesky; default=true)
    test_solver(GenericSparseCholesky(), cholesky; eltype=Complex{BigFloat}, indtype=Int32, default=true)
    test_solver(GenericSparseCholesky(), cholesky; eltype=Float32, default=true)
end
end
end # module
