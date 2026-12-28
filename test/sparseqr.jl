# This file is a part of Julia. License is MIT: https://julialang.org/license

module SparseQRTests
# The QR factorization written in Julia, of the eltypes that no other solver takes, and
# through `alg` of any other: `qr`, `lq`, `rank` and the solves of a rectangular matrix.
#
# Sections, in order:
# - The factorization
# - Forms of the operands
# - Orderings
# - Refactorization
# - The tests of the interface

using Test
using SparseArrays
using SparseArrays: DenseSolver, GenericSparseQR, SparseQR, fixed
using LinearAlgebra
using LinearAlgebra: AdjointFactorization
include("testhelpers.jl")

# the tests that a package runs on its own solver, which define a module
isdefined(Main, :SolverInterfaceTests) ||
    Base.include(Main, joinpath(@__DIR__, "SolverInterfaceTests.jl"))

using Main.SolverInterfaceTests
using Main.SolverInterfaceTests: heldarrays

# A 6×4 matrix of full column rank with an empty row, whose complex entries differ from
# their conjugates. `BigFloat` is an eltype that no solver of SuiteSparse.jl takes, so its
# `qr` is that of `GenericSparseQR` with or without SuiteSparse.jl.
tall(::Type{T}) where {T} = T <: Complex ?
    T[2 0 1+im 0; 0 3+im 0 0; 1+im 0 0 2; 0 0 0 0; 0 1 4 0; 3 0 0 1+2im] :
    T[2 0 1 0; 0 3 0 0; 1 0 0 2; 0 0 0 0; 0 1 4 0; 3 0 0 1]

# A 20×18 matrix of full column rank: the solver orders a matrix of 16 columns or more
banded(::Type{T}) where {T} = sparse([1:18; 2:18; 19; 20], [1:18; 1:17; 1; 18],
                                     T[fill(4, 18); fill(1, 17); 2; 3], 20, 18)


# ---- The factorization ----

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
    # a column that stores a row twice, which the constructor accepts, throws as in `sparselu`
    M = SparseMatrixCSC(3, 2, [1, 5, 6], [1, 2, 2, 3, 3], [1.0, 2.0, 3.0, 1.0, 1.0])
    @test_throws "whose column 1 stores row 2 twice" qr(M; alg=GenericSparseQR())
    # A right-hand side of several columns is solved a block at a time, with the arithmetic
    # of one column, to the bit. The reflectors of a full matrix are long enough for the
    # order of a sum to show.
    K = sparse(fixturedense(ComplexF64, 12, 6))
    H = qr(K; alg=GenericSparseQR())
    C = fixturedense(ComplexF64, 12, 5)
    @test H \ C == reduce(hcat, [H \ C[:, j] for j in 1:5])
    @test H' \ C[1:6, :] == reduce(hcat, [H' \ C[1:6, j] for j in 1:5])
    @test H.Q * C == reduce(hcat, [H.Q * C[:, j] for j in 1:5])
    # a workspace serves a vector and a matrix right-hand side, without allocating
    B = [b 2b 3b b .+ 1 b .- 1]
    ws = SparseArrays.sparse_workspace(F)
    x, X = zeros(ComplexF64, 4), zeros(ComplexF64, 4, 5)
    @test ldiv!(X, F, B; workspace=ws) == F \ B && ldiv!(x, F, b; workspace=ws) == F \ b
    @test ldiv!(similar(B), transpose(F), X; workspace=ws) ≈ transpose(D) \ X
    @test allocated_bytes(ldiv!, x, F, b; workspace=ws) == 0
    @test allocated_bytes(ldiv!, X, F, B; workspace=ws) == 0
    @test allocated_bytes(ldiv!, B, F', X; workspace=ws) == 0
    @test allocated_bytes(ldiv!, B, transpose(F), X; workspace=ws) == 0
    # a right-hand side of an abstract eltype is solved in the eltype of its elements
    @test F \ Vector{Any}(b) isa Vector{Any} && F \ Vector{Any}(b) ≈ D \ b
end
end

@static if COMPREHENSIVE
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
    # the built-in default of every concrete eltype, those of LAPACK too, here with indices
    # that SPQR does not take; an abstract eltype is narrowed first, and has none of its own
    default(T) = @inferred SparseArrays._defaultsolver(qr, SparseMatrixCSC{T,Int16})
    @test default(BigFloat) === default(Float64) === default(ComplexF32) === default(Int) ===
        default(Rational{Int}) === GenericSparseQR()
    @test default(Real) === nothing
    I16 = SparseMatrixCSC{Float64,Int16}(sparse([1.0 0; 1 1; 0 1]))
    @test @inferred(qr(I16)) isa SparseQR{Float64,Int16} && rank(I16) === 2
    @test I16 \ [1.0, 2.0, 1.0] ≈ [1, 1] && qr(I16; tol=0, ordering=:natural).prow isa Vector{Int16}
    # integers and rationals are factorized in the floating-point type of dense `qr`
    R16 = SparseMatrixCSC{Rational{Int},Int16}(I16)
    @test qr(R16) isa SparseQR{Float64,Int16} && R16 \ [1, 2, 1] ≈ [1, 1]
    @test qr(I16; alg=DenseSolver()) isa LinearAlgebra.QRCompactWY{Float64,Matrix{Float64}}
end
end

@static if COMPREHENSIVE
@testset "rank and a rank-deficient matrix" begin
    # the second column is twice the first, the third is empty: of rank 2
    D = BigFloat[1 2 0 0; 2 4 0 1; 0 0 0 1; 1 2 0 0; 3 6 0 2]
    R = sparse(D)
    @test @inferred(rank(R)) === 2 && rank(R; tol=big"1e-30") === 2 && rank(R') === 2
    F = qr(R)
    @test rank(F) == 2 && F.Q * F.R ≈ R[F.prow, F.pcol]
    # The default tolerance is SPQR's rule with the `eps` of the arithmetic, which a column
    # that is dependent to 40 digits is above, for `rank` of the matrix too; `tol = 0`
    # treats only an exact zero as zero
    P = copy(R)
    P[5, 2] += big"1e-40"
    @test rank(qr(P)) == rank(P) == 3 && rank(qr(P; tol=big"1e-30")) == 2
    default_tol = SparseArrays.qr_tolerance(R, BigFloat, nothing)
    @test default_tol ≈ 20 * 9 * eps(BigFloat) * norm(D[:, 2])
    @test rank(qr(P; tol=0)) == 3
    # The rule of SPQR is at most `sqrt(eps)` of the largest norm of a column: for this
    # 40×20 `Float16` matrix with orthogonal columns it would pass that norm itself
    H = sparse([1:20; 21:40], [1:20; 1:20], Float16[fill(4, 20); 1:20], 40, 20)
    G = qr(H; alg=GenericSparseQR())
    h = Float16.(1:40)
    @test rank(G) == rank(SparseMatrixCSC{Float16,Int16}(H)) == 20 && G \ h ≈ Matrix(H) \ h
    # An arithmetic that is not a floating-point type takes the `eps` of `Float64`: the
    # second column is three times the first up to rounding
    X = sparse(DualNumber.([0.1 0.3 1; 0.3 0.9 0; 0.2 0.6 0; 0.7 2.1 1]))
    @test rank(qr(X)) == rank(X) == 2
    y = [0.1 1; 0.3 0; 0.2 0; 0.7 1] \ (1.0:4)
    @test [x.v for x in qr(X) \ DualNumber.(1.0:4)] ≈ [y[1], 0, y[2]]
    # a basic solution, zero in the columns treated as zero, with the least residual
    b = BigFloat.(1:5)
    x = F \ b
    S = D[:, [1, 4]]
    @test count(iszero, x) == 2 && norm(D * x - b) ≈ norm(S * (S \ b) - b)
    # the adjoint gives the least-squares solution of minimum norm whatever the rank
    c = BigFloat.(1:4)
    @test Float64.(F' \ c) ≈ pinv(Float64.(D')) * (1:4)
    # That solve stored the factorization of the rows of `R`. `F` names its arrays from then
    # on, as it names its own permutations, and a solve handed one as its output throws
    @test isempty(filter(a -> !LinearAlgebra.deepmightalias(a, F), heldarrays(F)))
    @test length(heldarrays(F)) > length(heldarrays(copy(F)))
    kept = getfield(F, :rows).factorization
    @test_throws "must not share memory" ldiv!(getfield(kept, :prow), F, b)
    @test_throws "must not share memory" ldiv!(F.pcol, F, b)
    @test rank(sparse(Real[1 2; 2 4])) === 1
end
end


# ---- Forms of the operands ----

# Each form of a matrix is factorized, and refactorized, as the matrix that it stands for
@testset "qr of every form of a matrix" begin
    S = sparse(ComplexF64[9 1+im 0 2; 4 8 3 0; 0 5-im 7 1; 2 0 2im 6])
    b = ComplexF64[1, 3im, -1, 4]
    alg = GenericSparseQR()
    # standard: the transpose of a complex Hermitian matrix, which stays lazy
    forms = @static COMPREHENSIVE ? sparseforms(S) : ("transpose of a Hermitian" => transpose(Hermitian(S)),)
    F = qr(S; alg)
    @test isempty(failingforms(A -> qr(A; alg) \ b ≈ Matrix(A) \ b, forms))
    @test isempty(failingforms(A -> qr!(F, A) === F && F \ b ≈ Matrix(A) \ b, forms))
    @static if COMPREHENSIVE
        @test isempty(failingforms(A -> lq(A; alg) \ b ≈ Matrix(A) \ b, forms))
        @test isempty(failingforms(A -> qr(A) \ b ≈ Matrix(A) \ b && lq(A) \ b ≈ Matrix(A) \ b && rank(A) == 4, forms))
        # every form of a rectangular matrix, tall and wide
        T = S[:, 1:2]
        for A in (view(S, :, 1:2), view(S, :, [1, 2]), view(S, [1, 2], :)', transpose(view(S, 1:2, :)),
                  view(S', :, 1:2), view(Hermitian(S), :, 1:2), fixed(copy(T)))
            @test qr(A; alg) \ b ≈ Matrix(A) \ b && lq(A'; alg) \ b[1:2] ≈ Matrix(A') \ b[1:2]
            @test A \ b ≈ Matrix(A) \ b && A' \ b[1:2] ≈ Matrix(A') \ b[1:2] && rank(A) == 2
        end
    end
end

@static if COMPREHENSIVE
@testset "an element type whose product does not commute" begin
    Quaternion = quaternion_type()
    q(i) = Quaternion.(eachcol(fixturedense(Float64, i, 4))...)
    # diagonally dominant, so nonsingular; four columns or more are solved a block at a time
    D = reshape(q(36), 6, 6) + 8I
    A = sparse(D)
    F = qr(A; alg=GenericSparseQR())
    B = reshape(q(24), 6, 4)
    @test D * (F \ B) ≈ B && D' * (F' \ B) ≈ B
    @test F.Q * B ≈ reduce(hcat, [F.Q * B[:, j] for j in 1:4])
    @test Matrix(B') * F.Q ≈ (F.Q' * B)'
end
end


# ---- Orderings ----

@testset "a column order, and a pivoting strategy" begin
    A = banded(BigFloat)
    D = Matrix(A)
    # the mock ordering reverses the columns
    F = qr(A; ordering=MockColumnOrdering())
    @test F.pcol == 18:-1:1 && F.Q * F.R ≈ A[F.prow, F.pcol]
    b = BigFloat.(1:20)
    @test F \ b ≈ D \ b
    # a pivoting strategy, which it does not take, makes no dense copy that was not asked for
    @test_throws "factorize a dense copy with" qr(A, ColumnNorm())
end


# ---- Refactorization ----

@testset "qr! of a SparseQR" begin
    A = banded(BigFloat)
    D = Matrix(A)
    b = BigFloat.(1:20)
    F = qr(A)
    G = copy(F)
    analysis = getfield(F, :symbolic)
    # a matrix with the pattern of `A` takes the order of the columns and the analysis of `F`
    B = copy(A)
    nonzeros(B) .*= 1 .+ (1:nnz(B)) ./ 100
    @test @inferred(qr!(F, B)) === F && getfield(F, :symbolic) === analysis
    @test F.Q * F.R ≈ B[F.prow, F.pcol] && F \ b ≈ Matrix(B) \ b
    # and leaves a copy as it was
    @test G \ b ≈ D \ b
    # a matrix of another pattern is ordered and analyzed anew, one of another size is refused
    C = B[20:-1:1, :]
    @test qr!(F, C) === F && getfield(F, :symbolic) !== analysis && F \ b ≈ Matrix(C) \ b
    @test_throws DimensionMismatch qr!(F, C[:, 1:17])
    # the factorization of the rows of `R`, which a solve with the adjoint of a
    # rank-deficient matrix computes and keeps, is that of the matrix factorized last
    R = sparse(BigFloat[1 2 0 0; 2 4 0 1; 0 0 0 1; 1 2 0 0; 3 6 0 2])
    c = BigFloat.(1:4)
    H = qr(R)
    @test Float64.(H' \ c) ≈ pinv(Float64.(Matrix(R'))) * (1:4)
    S = copy(R)
    nonzeros(S)[nzrange(S, 4)] .= [5, -1, 3]
    @test rank(qr!(H, S)) == 2 && Float64.(H' \ c) ≈ pinv(Float64.(Matrix(S'))) * (1:4)
    # `H` names every array that it then holds, those of the analysis that `qr!` keeps too
    @test isempty(filter(a -> !LinearAlgebra.deepmightalias(a, H), heldarrays(H)))
    @static if COMPREHENSIVE
        # whatever throws, `F` is as it was
        @test_throws InexactError qr!(F, im * C)
        @test_throws "`reuse_symbolic` of `qr!`, not `check`" qr!(F, C; check = false)
        @test_throws ArgumentError qr!(F, C; tol = -1)
        @test F.Q * F.R ≈ C[F.prow, F.pcol]
        # `F` keeps its types, and a named ordering, like `reuse_symbolic = false`, orders anew
        analysis = getfield(F, :symbolic)
        @test qr!(F, SparseMatrixCSC{Float64,Int32}(C)) isa SparseQR{BigFloat,Int} &&
            getfield(F, :symbolic) === analysis && F \ b ≈ Matrix(C) \ b
        @test qr!(F, C; ordering = MockColumnOrdering()).pcol == 18:-1:1
        @test getfield(qr!(F, C; reuse_symbolic = false), :symbolic) !== analysis
        # the tolerance is that of the call
        @test rank(qr!(F, C; tol = 10)) < 18 && rank(qr!(F, C)) == 18
    end
end


# ---- The tests of the interface ----

@static if COMPREHENSIVE
# They test what the testsets above do in part, with every route of the shared layer.
@testset "the tests of the interface that a solver's package runs" begin
    test_solver(GenericSparseQR(), qr; default=true)
    test_solver(GenericSparseQR(), qr; eltype=Float32, default=true)
    test_solver(GenericSparseQR(), qr; eltype=Complex{BigFloat}, indtype=Int32,
                default=true)
end
end
end # module
