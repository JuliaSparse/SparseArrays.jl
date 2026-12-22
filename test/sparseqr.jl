# This file is a part of Julia. License is MIT: https://julialang.org/license

module SparseQRTests

using Test
using SparseArrays
using SparseArrays: DenseSolver, GenericSparseQR, SparseQR
using LinearAlgebra
using LinearAlgebra: AdjointFactorization
include("testhelpers.jl")
# the tests that a package runs on its own solver, which define a module
isdefined(Main, :SolverInterfaceTests) ||
    Base.include(Main, joinpath(@__DIR__, "SolverInterfaceTests.jl"))
using Main.SolverInterfaceTests

# A 6×4 matrix of full column rank with an empty row, whose complex entries differ from
# their conjugates. `BigFloat` is an eltype that no solver of SuiteSparse.jl takes, so its
# `qr` is that of `GenericSparseQR` with or without SuiteSparse.jl.
tall(::Type{T}) where {T} = T <: Complex ?
    T[2 0 1+im 0; 0 3+im 0 0; 1+im 0 0 2; 0 0 0 0; 0 1 4 0; 3 0 0 1+2im] :
    T[2 0 1 0; 0 3 0 0; 1 0 0 2; 0 0 0 0; 0 1 4 0; 3 0 0 1]

@testset "qr and the least-squares solution of a matrix that no other solver takes" begin
    D = tall(BigFloat)
    A = sparse(D)
    F = @inferred qr(A)
    @test F isa SparseQR{BigFloat,Int} && size(F) == (6, 4) && rank(F) == 4
    @test istriu(F.R) && F.Q * F.R ≈ A[F.prow, F.pcol]
    b = BigFloat.(1:6)
    @test F \ b ≈ D \ b
    @test @inferred(A \ b) ≈ D \ b
end

# A 20×18 matrix of full column rank: the solver orders a matrix of 16 columns or more
banded(::Type{T}) where {T} = sparse([1:18; 2:18; 19; 20], [1:18; 1:17; 1; 18],
                                     T[fill(4, 18); fill(1, 17); 2; 3], 20, 18)

@testset "a column order, and a pivoting strategy" begin
    A = banded(BigFloat)
    D = Matrix(A)
    # the mock ordering reverses the columns
    F = qr(A; ordering=MockColumnOrdering())
    @test F.pcol == 18:-1:1 && F.Q * F.R ≈ A[F.prow, F.pcol]
    b = BigFloat.(1:20)
    @test F \ b ≈ D \ b
    # a pivoting strategy takes LinearAlgebra's factorization of a dense copy
    @test qr(A, ColumnNorm()) isa QRPivoted{BigFloat,Matrix{BigFloat}}
end

@static if COMPREHENSIVE
@testset "GenericSparseQR as a solver, complex" begin
    D = tall(ComplexF64)
    A = sparse(D)
    F = @inferred qr(A; alg=GenericSparseQR())
    @test F isa SparseQR{ComplexF64,Int} && F.Q * F.R ≈ A[F.prow, F.pcol]
    b = collect(1.0:6) .* (1 + 2im)
    @test F \ b ≈ D \ b
    @test mismatch(F \ sparse(b), D \ b; approx=true) === nothing
    # the adjoint and the transpose solve for the solution of minimum norm
    @test F' \ b[1:4] ≈ D' \ b[1:4] && transpose(F) \ b[1:4] ≈ transpose(D) \ b[1:4]
    @test_throws "takes the keywords `tol` and `ordering` of `qr`, not `check`" qr(
        A; alg=GenericSparseQR(), check=false)
    @test_throws "nonnegative real number" qr(A; alg=GenericSparseQR(), tol=-1)
    # the keyword `ordering` is the shared one: a value that is no column ordering throws
    @test_throws "the ordering must be one of :auto, :colamd, :natural" qr(
        A; alg=GenericSparseQR(), ordering=:amd)
    @test occursin("of a 6×4 matrix of rank 4", show_plain(F))
    # the factors are indexed with the index type of the matrix, which they can outgrow: a
    # full first column fills every reflector in
    N = sparse(Int8[1:30; 2:6], Int8[fill(1, 30); 2:6], 1.0, 30, 6)
    @test_throws "QR factors have more stored entries" qr(
        N; alg=GenericSparseQR(), ordering=:natural)
    # a column that stores a row twice, and more entries than the matrix has rows, which the
    # constructor accepts: the entry stored last counts, as in `Matrix`
    M = SparseMatrixCSC(3, 2, [1, 5, 6], [1, 2, 2, 3, 3], [1.0, 2.0, 3.0, 1.0, 1.0])
    G = qr(M; alg=GenericSparseQR())
    @test G.Q * G.R ≈ [1.0 0; 3 0; 1 1][G.prow, G.pcol]
    # a right-hand side of several columns is solved a block at a time, as one column is
    B = [b 2b 3b b .+ 1 b .- 1]
    @test F \ B == reduce(hcat, [F \ B[:, j] for j in 1:5])
    @test F' \ B[1:4, :] == reduce(hcat, [F' \ B[1:4, j] for j in 1:5])
    @test F.Q * B == reduce(hcat, [F.Q * B[:, j] for j in 1:5])
    # a workspace serves a vector and a matrix right-hand side, without allocating
    ws = SparseArrays.sparse_workspace(F)
    x, X = zeros(ComplexF64, 4), zeros(ComplexF64, 4, 5)
    @test ldiv!(X, F, B; workspace=ws) == F \ B && ldiv!(x, F, b; workspace=ws) == F \ b
    @test allocated_bytes(ldiv!, x, F, b; workspace=ws) == 0
    @test allocated_bytes(ldiv!, X, F, B; workspace=ws) == 0
    @test allocated_bytes(ldiv!, B, F', X; workspace=ws) == 0
end

@testset "lq, the minimum-norm solution of a wide matrix, and factorize" begin
    D = copy(transpose(tall(BigFloat)))
    W = sparse(D)
    c = BigFloat.(1:4)
    L = @inferred lq(W)
    @test L isa AdjointFactorization{BigFloat,SparseQR{BigFloat,Int}}
    @test istril(L.L) && L.L * L.Q ≈ W[L.prow, L.pcol]
    minimum_norm = D' * ((D * D') \ c)
    @test L \ c ≈ minimum_norm && W \ c ≈ minimum_norm
    A = sparse(tall(BigFloat))
    @test factorize(W) isa typeof(L) && factorize(A) isa SparseQR{BigFloat,Int}
    # a `Symmetric` or `Hermitian` matrix is factorized as the full matrix
    @test qr(Hermitian(sparse(BigFloat[2 1; 1 3]))) isa SparseQR{BigFloat,Int}
    X = sparse(DualNumber.([1.0 0 2; 0 3 4]))
    @test lq(X) isa AdjointFactorization{DualNumber,<:SparseQR}
    # the built-in default, but for an abstract eltype and for the eltypes whose dense `qr`
    # LAPACK computes, which keep the dense factorization
    default(T) = @inferred SparseArrays._defaultsolver(qr, SparseMatrixCSC{T,Int16})
    @test default(BigFloat) === default(Float16) === default(BigInt) === GenericSparseQR()
    @test default(Real) === default(Float64) === default(ComplexF32) === default(Int) ===
        default(Rational{Int}) === DenseSolver()
    I16 = SparseMatrixCSC{Float64,Int16}(sparse([1.0 0; 1 1; 0 1]))
    @test qr(I16) isa LinearAlgebra.QRCompactWY{Float64,Matrix{Float64}}
    @test qr(I16; alg=GenericSparseQR()) isa SparseQR{Float64,Int16}
    @test_throws "alg = SparseArrays.GenericSparseQR()" rank(I16)
end

@testset "rank and a rank-deficient matrix" begin
    # the second column is twice the first, the third is empty: of rank 2
    D = BigFloat[1 2 0 0; 2 4 0 1; 0 0 0 1; 1 2 0 0; 3 6 0 2]
    R = sparse(D)
    @test @inferred(rank(R)) === 2 && rank(R; tol=big"1e-30") === 2 && rank(R') === 2
    F = qr(R)
    @test rank(F) == 2 && F.Q * F.R ≈ R[F.prow, F.pcol]
    # The default tolerance is SPQR's rule with the `eps` of the arithmetic, which a column
    # that is dependent to 40 digits is above; `tol = 0` treats only an exact zero as zero,
    # and an arithmetic without `eps` takes it by default
    P = copy(R)
    P[5, 2] += big"1e-40"
    @test rank(qr(P)) == 3 && rank(qr(P; tol=big"1e-30")) == 2
    default_tol = SparseArrays._qr_tolerance(R, BigFloat, nothing)
    @test default_tol ≈ 20 * 9 * eps(BigFloat) * norm(D[:, 2])
    @test rank(qr(P; tol=0)) == 3
    @test iszero(SparseArrays._qr_tolerance(R, DualNumber, nothing))
    # a basic solution, zero in the columns treated as zero, with the least residual
    b = BigFloat.(1:5)
    x = F \ b
    S = D[:, [1, 4]]
    @test count(iszero, x) == 2 && norm(D * x - b) ≈ norm(S * (S \ b) - b)
    # the adjoint gives the least-squares solution of minimum norm whatever the rank
    c = BigFloat.(1:4)
    @test Float64.(F' \ c) ≈ pinv(Float64.(D')) * (1:4)
    # the default tolerance of `rank` is that of the arithmetic of the solver too
    @test SparseArrays._rank_roundoff(GenericSparseQR(), Float16) === eps(Float16)
    @test SparseArrays._rank_roundoff(GenericSparseQR(), Complex{BigFloat}) == eps(BigFloat)
    @test_throws "no solver computes" rank(sparse(Real[1 2; 2 4]))
end

# They test what the testsets above do in part, with every route of the shared layer.
@testset "the tests of the interface that a solver's package runs" begin
    test_solver(GenericSparseQR(), qr; default=true)
    test_solver(GenericSparseQR(), qr; eltype=Float32, default=true)
    test_solver(GenericSparseQR(), qr; eltype=Complex{BigFloat}, indtype=Int32,
                default=true)
end
end

end # module
