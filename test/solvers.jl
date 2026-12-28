# This file is a part of Julia. License is MIT: https://julialang.org/license

module SolverTests
# The interface that solvers plug into, with solvers and factorizations of the tests' own, and
# what every sparse factorization shares through it: the solves, the determinants, `Q`, and
# the forms of matrix and right-hand side that they take.
#
# Sections, in order:
# - The matrix that a solver is handed
# - The default solver
# - Solving with a factorization
# - Forms of the operands
# - The tests of the interface

using Test
using SparseArrays
using SparseArrays: DenseSolver, GenericSparseLU, SparseLU, fixed, sparse_matrixtype, sparse_solver_default, sparselu
using LinearAlgebra
include("testhelpers.jl")

# the tests that a package runs on its own solver, which define a module
isdefined(Main, :SolverInterfaceTests) ||
    Base.include(Main, joinpath(@__DIR__, "SolverInterfaceTests.jl"))

using Main.SolverInterfaceTests


# ---- The matrix that a solver is handed ----

# SuiteSparse.jl has methods of its own for a `SparseMatrixCSC` and for some wrappers of one,
# which do not take `alg`. Every matrix here is one that they leave to SparseArrays.

@testset "a solver gets the matrix it asked for" begin
    D = [4 1 0; 1 3 1; 0 1 5]
    A = sparse(D)
    S = SparseMatrixCSC{Float64,Int}
    F = @inferred lu(A; alg=MockSolver(), check=false)
    @test F.f === lu && F.A isa S && F.A == D && F.kws === (; check=false)
    for f in (cholesky, ldlt)
        F = @inferred f(view(A, :, 1:3); alg=MockSolver())
        @test F.f === f && F.A isa Hermitian{Float64,S} && F.A == D && F.kws === (;)
    end
    F = @inferred qr(view(A, 1:2, :); alg=MockSolver())
    @test F.f === qr && F.A isa S && F.A == D[1:2, :]
    # `lu` of a `Symmetric` or `Hermitian` matrix takes the wrapper where the solver does
    F = @inferred lu(Symmetric(A); alg=MockSymmetricSolver())
    @test F.A isa Hermitian{Float64,S} && F.A == D
    @test lu(A; alg=MockSymmetricSolver()).A isa S
    @test lu(Symmetric(A); alg=MockSolver()).A isa S
    # `bunchkaufman` takes a solver too, and hands it the positional `rook` as a keyword
    F = @inferred bunchkaufman(Symmetric(A); alg=MockSolver())
    @test F.f === bunchkaufman && F.A isa Hermitian{Float64,S} && F.kws === (;)
    @test bunchkaufman(Symmetric(A), true; alg=MockSolver()).kws === (; rook=true)
    @test_throws "second argument" bunchkaufman(Symmetric(A), true; rook=false)
    # without a solver, LinearAlgebra's method computes it of a dense copy
    B = Symmetric(sparse(BigFloat.(D)))
    @test @inferred(bunchkaufman(B)) isa BunchKaufman{BigFloat,Matrix{BigFloat}}
    @test bunchkaufman(B) \ [1, 2, 3] ≈ D \ [1, 2, 3]
    # `lq` is the adjoint of the `qr` factorization of the adjoint
    W = sparse(D[1:2, :])
    for M in (W, copy(W')', transpose(copy(transpose(W))))
        F = parent(lq(M; alg=MockSolver(), tol=0.5))
        @test F.f === qr && F.A isa S && F.A == D[1:2, :]' && F.kws === (; tol=0.5)
    end
    # `cholesky` takes a complex `Symmetric` matrix as the `Hermitian` one it equals
    H = Hermitian{ComplexF64,SparseMatrixCSC{ComplexF64,Int}}
    @test SparseArrays._solvermatrix(H, Symmetric(complex(A))) == D
    @test_throws "is not Hermitian" SparseArrays._solvermatrix(H, Symmetric(A * im))
    @test_throws "symmetric matrix in `Symmetric`" SparseArrays._solvermatrix(H, A * im)
    @static if COMPREHENSIVE
        # a triangle that is not referenced is not read
        N = sparse([4 1 0; 7 3 1; 0 7 5])
        for (w, R) in ((adjoint, N'), (transpose, N'), (fixed, N), (N -> view(N, :, [1, 2, 3]), N),
                       (N -> view(N, 1:3, :)', N'), (Hermitian, D), (Symmetric, D),
                       (N -> Symmetric(view(N, :, 1:3)), D), (N -> Symmetric(copy(N'), :L), D))
            F = @inferred lu(w(N); alg=MockSolver())
            @test F.A isa S && F.A == R
        end
        F = cholesky(Symmetric(view(N, :, 1:3)); alg=MockSolver())
        @test F.A isa Hermitian{Float64,S} && F.A == D && F.A.uplo == 'U'
        F = cholesky(Hermitian(view(copy(N'), :, 1:3), :L); alg=MockSolver())
        @test F.A == D && F.A.uplo == 'L'
        A32 = SparseMatrixCSC{Int,Int32}(A)
        @test lu(A32; alg=MockSolver()).A isa SparseMatrixCSC{Float64,Int32}
        # an abstract eltype is narrowed to the values stored
        Aany = SparseMatrixCSC{Any,Int}(A)
        @test lu(Aany; alg=MockSolver()).A isa S && qr(Aany; alg=MockSolver()).A isa S
        @test cholesky(Aany; alg=MockSolver()).A isa Hermitian{Float64,S}
        @test det(Symmetric(SparseMatrixCSC{Real,Int}(A))) ≈ det(D)
        # the solver reads the matrix of the caller where that has the type it takes
        B = SparseMatrixCSC{BigFloat,Int}(A)
        @test SparseArrays._solvermatrix(typeof(B), B) === B
    end
    # a matrix of another CSC type is not copied either: a solver gets a `SparseMatrixCSC` that
    # shares its arrays if they are `Vector`s, and otherwise, if it reads the matrix through
    # its accessors, the matrix as it is
    C, V = ForeignCSC(A), ForeignCSC(A, x -> view(x, :))
    MT = sparse_matrixtype(lu, GenericSparseLU(), typeof(A))
    @test (@inferred SparseArrays._solvermatrix(MT, V)) === V
    for T in (MT, typeof(A))
        M = @inferred SparseArrays._solvermatrix(T, C)
        @test M isa SparseMatrixCSC && M == A && SparseArrays.getnzval(M) === SparseArrays.getnzval(C)
    end
    @test lu(V; alg=MockSolver()).A isa S
end

@testset "a matrix that the solver does not take" begin
    A = sparse([1 2; 3 4])
    @test sparse_matrixtype(lu, MockSolver(), SparseMatrixCSC{ComplexF64,Int}) === nothing
    @test_throws "MockSolver does not compute the `lu` factorization" lu(A * im; alg=MockSolver())
    @test_throws "is not symmetric or Hermitian" cholesky(view(A, :, 1:2); alg=MockSolver())
    @test_throws DimensionMismatch cholesky(view(A, :, 1:1); alg=MockSolver())
    @test_throws TypeError lu(A; alg=lu)
    # an eltype that stays abstract once it is that of the values stored
    M = SparseMatrixCSC{Any,Int}(2, 2, [1, 1, 1], Int[], Any[])
    @test_throws "no solver computes the `ldlt` factorization" ldlt(M)
    # loading a solver does not make it the default
    @test !(sparse_solver_default(lu, typeof(A)) isa MockSolver)
    # a default solver that does not take the matrix is passed over, for SparseArrays' own
    @test SparseArrays._defaultsolver(qr, SparseMatrixCSC{Meters,Int}) === DenseSolver()
    # a solver's keyword, where no solver takes the matrix
    M = sparse(Meters.([1 2; 3 4; 5 6]))
    @test_throws "computes without keywords, not `tol`" qr(M; tol=0.1)
    @test_throws "computes without keywords, not `tol`" lq(sparse(Meters.([1 3 5; 2 4 6])); tol=0.1)
end

@testset "a factorization that no sparse solver computes is that of a dense copy" begin
    D = BigFloat[4 1 0; 1 3 1; 0 1 5]
    A = sparse(D)
    F = @inferred cholesky(A; alg=DenseSolver(), pivot=RowMaximum())
    @test F isa CholeskyPivoted{BigFloat,Matrix{BigFloat}} && F.p == cholesky(D, RowMaximum()).p
    F = @inferred qr(A[:, 1:2])
    @test F isa QR{BigFloat,Matrix{BigFloat}} && F.R == qr(D[:, 1:2]).R
    F = @inferred lq(A[1:2, :])
    @test F isa LQ{BigFloat,Matrix{BigFloat}} && F.L == lq(D[1:2, :]).L
    F = @inferred lu(A; alg=DenseSolver(), pivot=RowMaximum())
    @test F isa LU{BigFloat,Matrix{BigFloat}} && F.factors == lu(D, RowMaximum()).factors
    # a positional pivoting strategy does not make a dense copy that was not asked for
    @test_throws "factorize a dense copy with `alg = SparseArrays.DenseSolver(), pivot = RowMaximum()`" lu(A, RowMaximum())
    # a view is factorized, and solved with, as the matrix it stands for; LinearAlgebra's
    # method would ask for the `qr` with column pivoting
    V = view(A, :, 1:2)
    @test factorize(V) isa QR{BigFloat,Matrix{BigFloat}} && V \ D[:, 3] ≈ D[:, 1:2] \ D[:, 3]
    # the transpose of a tall complex matrix is solved with that `qr`, which has an adjoint only
    C = sparse(Complex{BigFloat}[1 im; 2 1; 0 3im])
    @test (transpose(C) \ [1, 2im])::Vector{Complex{BigFloat}} ≈ transpose(Matrix(C)) \ [1, 2im]
    # an index type that no solver takes, in which the LQ factorization of the sparse matrix
    # itself could not be solved with
    W = SparseMatrixCSC{Float64,Int16}(sparse([1.0 0 2; 0 3 4]))
    @test W \ [1.0, 2.0] ≈ Matrix(W) \ [1.0, 2.0]
    # `cholesky` of a matrix of an abstract eltype is that of the values stored, and a dense copy
    # is factorized where `DenseSolver` is asked for
    @test SparseArrays._builtinsolver(cholesky, Hermitian{Real,SparseMatrixCSC{Real,Int}}) === nothing
    R = SparseMatrixCSC{Real,Int}(A)
    @test cholesky(R) isa SparseArrays.SparseCholesky{BigFloat,Int}
    S = sparse(Float64.(D))
    F = @inferred cholesky(S; alg=DenseSolver())
    @test F isa Cholesky{Float64,Matrix{Float64}} && F.U == cholesky(Float64.(D)).U
    @static if COMPREHENSIVE
        @test lu(S; alg=DenseSolver()) isa LU{Float64,Matrix{Float64}}
        @test qr(S; alg=DenseSolver(), pivot=ColumnNorm()) isa QRPivoted{Float64,Matrix{Float64}}
        @test lq(S; alg=DenseSolver()) isa LQ{Float64,Matrix{Float64}}
        @test bunchkaufman(S; alg=DenseSolver()) isa BunchKaufman{Float64,Matrix{Float64}}
        @test_throws "DenseSolver does not compute the `ldlt`" ldlt(S; alg=DenseSolver())
        @test_throws "computes without keywords, not `tol`" qr(S; alg=DenseSolver(), tol=0.1)
        @test_throws "`DenseSolver` takes the keywords `check`, `pivot` and `tol`" cholesky(A; alg=DenseSolver(), tol=0.1, shift=1)
        @test cholesky(A; alg=DenseSolver(), pivot=RowMaximum(), tol=0.0) isa CholeskyPivoted{BigFloat,Matrix{BigFloat}}
        R = sparse(BigFloat[1 2; 2 4])
        @test !issuccess(lu(R; alg=DenseSolver(), pivot=RowMaximum(), check=false))
        # pivoting strategies, the wrappers that LinearAlgebra's copies keep, and its errors
        F = @inferred qr(A[:, 1:2]; alg=DenseSolver(), pivot=ColumnNorm())
        @test F isa QRPivoted{BigFloat,Matrix{BigFloat}} && F.R == qr(D[:, 1:2], ColumnNorm()).R
        @test cholesky(Hermitian(A, :L); alg=DenseSolver()).L == cholesky(Hermitian(D, :L)).L
        @test isposdef(A) && !isposdef(-A)
        @test_throws PosDefException cholesky(-A)
        F = bunchkaufman(Hermitian(A, :L), true)
        @test F isa BunchKaufman{BigFloat,Matrix{BigFloat}} && F.D == bunchkaufman(Hermitian(D, :L), true).D
        X = sparse(DualNumber.(D))
        @test cholesky(X; alg=DenseSolver()) isa Cholesky{DualNumber,Matrix{DualNumber}}
        @test lq(X[1:2, :]) isa LQ{DualNumber,Matrix{DualNumber}}
    end
end

@testset "the version of the interface" begin
    A = sparse([2.0 1; 1 3])
    v = SparseArrays.sparse_solver_interface()
    # a solver states the versions that it is written for, and one that states none is
    # written for the first
    @test SparseArrays.sparse_solver_interface(MockSolver()) == 1
    @test (@inferred lu(A; alg=MockVersionSolver{v:v+1}())) isa LU
    # a solver of another version is refused where it is chosen, with both versions
    msg = "MockVersionSolver{$(v + 1)}` is written for version $(v + 1) of SparseArrays' " *
        "interface for solvers, and this SparseArrays implements version $v."
    @test_throws msg lu(A; alg=MockVersionSolver{v + 1}())
    @test_throws ArgumentError lu(A; alg=MockVersionSolver{0:v-1}())
end


# ---- The default solver ----

@testset "default solvers by tier" begin
    S = SparseMatrixCSC{Float64,Int}
    M = SparseMatrixCSC{Meters,Int}
    # the solver of a library is the default for every matrix that it takes, after the solver
    # of the package that defines the eltype, which the library's also takes, and before
    # SparseArrays' own, which this factorization has none of
    @test @inferred(SparseArrays._defaultsolver(mockfactorization, S)) === MockSolver()
    @test @inferred(SparseArrays._defaultsolver(mockfactorization, M)) === MockSymmetricSolver()
    @test @inferred(SparseArrays._defaultsolver(mockfactorization, SparseMatrixCSC{ComplexF64,Int})) === nothing
    # the project's solver comes before both
    @test SparseArrays._defaultsolver(mockfactorization, M, MockSolver()) === MockSolver()
end

# The preferences are read as SparseArrays is precompiled, so these test the reading of one
# without compiling SparseArrays again for it.
@testset "a project's default solver" begin
    prefs(p...) = Dict{String,Any}(p...)
    @test SparseArrays._parsesolver(lu, prefs()) === nothing
    @test SparseArrays._parsesolver(lu, prefs("lu" => "SparseArrays.GenericSparseLU")) === GenericSparseLU()
    # another package's solver is found among the loaded packages when it is first used
    s = SparseArrays._parsesolver(lu, prefs("lu" => "NotLoaded.Solver"))
    @test_throws "NotLoaded is not loaded" SparseArrays._resolve(lu, s)
    s = SparseArrays._NamedSolver("SparseArrays.GenericSparseLU", [:SparseArrays, :GenericSparseLU], nothing)
    @test SparseArrays._resolve(lu, s) === GenericSparseLU()
    # a key that SparseArrays does not have, such as a misspelt one, is a warning at load
    @test_logs (:warn, r"ignores the preference `luu`") SparseArrays.checkpreferences(prefs("luu" => "A.B", "qr" => "A.B"))
    @test_logs SparseArrays.checkpreferences(prefs("qr" => "A.B"))
    # it is the default only for the matrices it takes
    @test SparseArrays._takes(lu, GenericSparseLU(), SparseMatrixCSC{Float64,Int}) === GenericSparseLU()
    @test SparseArrays._takes(lu, GenericSparseLU(), SparseMatrixCSC{Any,Int}) === nothing
    # it comes before the default solvers, for every caller, and another matrix keeps its own
    MT = SparseMatrixCSC{Float64,Int}
    @test SparseArrays._defaultsolver(lu, MT, MockSolver()) === MockSolver()
    @test SparseArrays._defaultsolver(lu, SparseMatrixCSC{ComplexF64,Int}, MockSolver()) ===
        SparseArrays._defaultsolver(lu, SparseMatrixCSC{ComplexF64,Int}, nothing)
    @static if COMPREHENSIVE
        for (key, name, msg) in (("lu", "GenericSparseLU", "must name a solver type with its module"),
                                 ("lu", 1, "must name a solver type with its module"),
                                 ("lu", "SparseArrays.NoSolver", "has no NoSolver"),
                                 ("lu", "SparseArrays.SparseLU", "is not a solver"),
                                 ("cholesky", "SparseArrays.GenericSparseLU", "does not compute the `cholesky`"))
            f = key == "lu" ? lu : cholesky
            @test_throws msg SparseArrays._parsesolver(f, prefs(key => name))
        end
        s = SparseArrays._NamedSolver("SparseArrays.GenericSparseLU", [:SparseArrays, :GenericSparseLU], nothing)
        @test_throws "does not compute the `qr`" SparseArrays._resolve(qr, s)
        HT = Hermitian{Float64,MT}
        @test SparseArrays._defaultsolver(cholesky, HT, MockSolver()) === MockSolver()
        @test SparseArrays._defaultsolver(cholesky, HT, GenericSparseLU()) ===
            SparseArrays._defaultsolver(cholesky, HT, nothing)
        # `factorize` refactorizes a `cholesky` that failed as LDLᵀ only where the solver of
        # `cholesky` computes `ldlt` too; SparseArrays' own does not, and takes the LU
        # factorization, which pivots
        H = Hermitian(sparse([1.0 2; 2 1]))
        @test SparseArrays.ldlt_refactorizes(MockSolver(), H)
        @test !SparseArrays.ldlt_refactorizes(DenseSolver(), H)
        @test !SparseArrays.ldlt_refactorizes(SparseArrays.GenericSparseCholesky(), H)
    end
end

# `\`, `factorize` and the determinants take the Cholesky factorization of a Hermitian matrix
# from the solver that `cholesky` resolves to, here one that takes `Int32` indices only
@testset "every caller takes the solver of `cholesky`" begin
    D = [4.0 1 0; 1 3 1; 0 1 2]
    A = sparse(MockFloat.(D))
    b = [5.0, 5, 3]
    @test SparseArrays.hermitian_solver(A) === SparseArrays.hermitian_solver(Symmetric(A)) ===
        SparseArrays._defaultsolver(cholesky, typeof(Hermitian(A)))
    @test cholesky(A) isa MockLU{Float64,Int32}
    MOCK_LDIV_COLUMNS[] = 0
    @test A \ b ≈ D \ b && MOCK_LDIV_COLUMNS[] == 1
    @test Symmetric(A) \ [b b] ≈ D \ [b b] && MOCK_LDIV_COLUMNS[] == 2
    @test factorize(A) isa MockLU{Float64,Int32} && factorize(Hermitian(A)) isa MockLU{Float64,Int32}
    d, s = logabsdet(Symmetric(A))
    @test (Float64(d), Float64(s)) == logabsdet(cholesky(A))
    # an eltype that is not of floating-point numbers takes the LU factorization at once
    @test SparseArrays.hermitian_solver(sparse(Rational{BigInt}.(D))) === nothing
    @test !SparseArrays.own_default(cholesky, typeof(Hermitian(A)))
    @test SparseArrays.own_default(lu, SparseMatrixCSC{BigFloat,Int})
end

@testset "Symmetric and Hermitian matrices without a default solver" begin
    D = big.([4.0 1 0; 1 3 1; 0 1 5])
    b = [1.0, 2, 3]
    for A in (Hermitian(sparse(D)), Symmetric(view(sparse(D), :, 1:3), :L), Hermitian(fixed(sparse(D))))
        @test @inferred(A \ b) ≈ D \ b
        @test A \ [b b] ≈ D \ [b b]
        @test @inferred(det(A)) ≈ det(D)
        @test logabsdet(A)[1] ≈ logabsdet(D)[1]
    end
    Dc = D + [0 2im 0; 2im 0 0; 0 0 0]
    @test Symmetric(sparse(Dc)) \ b ≈ Dc \ b
    @test det(Symmetric(sparse(Dc))) ≈ det(Dc)
end

@testset "GenericSparseLU" begin
    A = sparse([2//1 0 1; 4 1 0; 0 0 5])
    F = @inferred lu(A; alg=GenericSparseLU(), tol=1)
    @test F isa SparseLU{Rational{Int},Int} && F.p == sparselu(A; tol=1).p
    @test F.L * F.U == A[F.p, F.q]
    singular = sparse([1 1; 1 1])
    @test_throws SingularException lu(singular; alg=GenericSparseLU())
    # with `check = false`, a singular matrix keeps a zero pivot
    G = lu(singular; alg=GenericSparseLU(), check=false)
    @test !issuccess(G) && issuccess(G; allowsingular=true) && iszero(det(G))
    @test_throws SingularException G \ [1, 2]
    # a structurally singular matrix fails even where rounding leaves its pivots nonzero
    S = sparse([0.6 0.7 0.1; 0.2 0 0; 0.7 0 0])
    @test_throws SingularException(3) lu(S; alg=GenericSparseLU())
    @test !issuccess(lu(S; alg=GenericSparseLU(), check=false))
    # a keyword of another solver
    @test_throws "takes the keywords `check`" lu(A; alg=GenericSparseLU(), control=zeros(20))
    # a solver as an argument
    @test_throws "as the keyword `alg`" lu(A, GenericSparseLU())
    # the error that every solver throws for a keyword that it does not take
    @test_throws "`MockSolver` takes the keywords `check` and `tol` of `lu`, not `q`" SparseArrays.throw_solver_keywords(
        lu, MockSolver(), (; q=1), (:check, :tol))
    @static if COMPREHENSIVE
        # a structurally singular matrix, factored as one block, names the same unmatched
        # column whether `lu` or a solve throws
        S = sparse([0//1 0 0; 1 -1 1; 0 0 1])
        G = lu(S; alg=GenericSparseLU(), allowsingular=true)
        @test !issuccess(G) && G.L * G.U == S[G.p, G.q]
        @test_throws SingularException(1) lu(S; alg=GenericSparseLU())
        @test_throws SingularException(1) G \ [1, 2, 3]
        # the sign of a singular determinant is a positive zero, as for a dense `LU`
        Z = sparse(Complex{Rational{Int}}[-1 0; 0 0])
        @test logdet(lu(Z; alg=GenericSparseLU(), check=false)) === log(complex(0.0))
        @test lu(A; alg=GenericSparseLU(), allowsingular=false, tol=1).p == F.p
        for f in (cholesky, ldlt, qr, bunchkaufman)
            @test_throws "as the keyword `alg`" f(Symmetric(A), SparseArrays.DenseSolver())
        end
    end
    @test_throws ArgumentError cholesky(view(A, :, 1:3); alg=GenericSparseLU())
end


# ---- Solving with a factorization ----

@testset "a factorization that solves through sparse_ldiv!" begin
    D = [4.0 1 0; 2 3 1; 0 1 5]
    F = MockLU(sparse(D))
    B = [1.0 2; 3 4; 5 6]
    for (G, M) in ((F, D), (F', D'), (transpose(F), transpose(D)))
        b = [1, 0, 2]
        @test @inferred(G \ b) ≈ M \ b
        @test G \ (b * im) ≈ M \ (b * im)
        @test G \ (b * 1.0im) ≈ M \ (b * 1.0im)
        X = zeros(6, 2)
        @test ldiv!(view(X, 1:2:5, :), G, B) ≈ M \ B
        @test B' / G ≈ B' / M
        @test rdiv!(copy(B'), G) ≈ B' / M
        # a factorization without a workspace has `nothing`, which `sparse_ldiv!` is not passed
        ws = SparseArrays.sparse_workspace(G)
        @test ws === nothing && ldiv!(zeros(3), G, b; workspace = ws) ≈ M \ b
        @test rdiv!(copy(B'), G; workspace = ws) ≈ B' / M
        x = G \ sparse(b)
        @test x isa SparseVector{Float64,Int} && x ≈ M \ b
        @test sparse(B') / G isa SparseMatrixCSC && sparse(B') / G ≈ B' / M
    end
    @static if COMPREHENSIVE
        # a sparse operand in a wrapper is solved as its sparse copy is, which stores no `-0.0`
        Fd = MockLU(sparse([-1.0 0 0; 0 2 0; 0 0 4]))
        Sy = Symmetric(sparse([0.0 0 4; 0 0 0; 4 0 8]))
        Xr = sparse(Sy) / Fd
        @test nnz(Xr) == 3 && exact_equal(Sy / Fd, Xr) && exact_equal(Fd \ Sy, Fd \ sparse(Sy))
        # a sparse output is written at once, with the entries that `copyto!` stores one at a
        # time: the ones it held, and a `-0.0`
        P = sparse([1.0 0 0; 0 0 0; 0 0 2.0])
        Z = [0.0 -0.0 3.0; 0.0 4.0 0.0; 0.0 0.0 0.0]
        @test exact_equal(SparseArrays.copysolution!(copy(P), Z), copyto!(copy(P), Z))
        @test exact_equal(parent(SparseArrays.copysolution!(copy(P)', Z)), parent(copyto!(copy(P)', Z)))
        @test rdiv!(sparse(Sy), Fd)::SparseMatrixCSC{Float64,Int} == Xr
    end
    @test transpose(F)' === F && size(F', 1) == 3 && size(F, 3) == 1
    # the determinants of `F`, `F'` and `transpose(F)`, from `logabsdet` of `F`
    Dc = D + im * [0 1 0; 0 0 1; 1 0 0]
    Fc = MockLU(sparse(Dc))
    for (G, M) in ((Fc, Dc), (Fc', Dc'), (transpose(Fc), transpose(Dc)))
        @test @inferred(det(G)) ≈ det(M) && logabsdet(G)[2] ≈ logabsdet(M)[2]
    end
    @test logdet(F') ≈ logdet(D) && issuccess(F') && issuccess(transpose(F))
    @test_throws "does not compute its determinant" det(MockQR(sparse(D)))
    # the rank and the solver's estimate, from the methods of `rank` and `rcond` for `F`
    G = MockQR(SparseMatrixCSC{Float64,Int32}([1.0 2; 2 4; 0 1e-20]))
    @test @inferred(rank(G)) === rank(G') === rank(transpose(G)) === 1
    @test_throws "does not reveal the rank" rank(F')
    @test @inferred(SparseArrays.rcond(F)) === SparseArrays.rcond(transpose(F)) ≈ 2.5 / 4.6
    @test_throws "no estimate of the reciprocal condition number" SparseArrays.rcond(G')
    # low-rank updates, from `sparse_lowrankupdate!` and `sparse_lowrankdowndate!`
    c = [1.0, 0, 2]
    @test @inferred(lowrankupdate(F, sparse([c c]))) \ c ≈ (D + 2c * c') \ c
    G = copy(F)
    @test lowrankdowndate!(lowrankupdate!(G, c), c) === G && G \ c ≈ D \ c
    # the copy of the adjoint, from `copy` of the factorization
    H = copy(F')
    @test H isa typeof(F') && parent(H) !== F && H \ c ≈ D' \ c
    @test_throws "cannot be updated" lowrankupdate!(MockQR(sparse(D)), c)
    @test_throws DimensionMismatch lowrankupdate(F, ones(2))
    @test_throws "a vector or a matrix" lowrankupdate!(F, ones(3, 1, 1))
    @static if COMPREHENSIVE
        # a copy in a wider eltype for a wider `C`; a `C` that does not convert leaves `G`
        F32 = MockLU(sparse(Float32.(D)))
        @test @inferred(lowrankdowndate(F32, c)) isa MockLU{Float64} && lowrankdowndate(F32, [1, 0, 2]) isa MockLU{Float32}
        @test_throws InexactError lowrankupdate!(G, c * im)
        @test G \ c ≈ D \ c
        @test_throws "cannot be downdated" lowrankdowndate!(MockQR(sparse(D)), c)
        @test_throws MethodError lowrankdowndate(MockQR(sparse(D)), c)
        H = copy(transpose(F))
        @test H isa typeof(transpose(F)) && parent(H) !== F && H \ c ≈ transpose(D) \ c
    end
    # a call that throws leaves its arguments as they were
    X = ones(2)
    @test_throws DimensionMismatch ldiv!(X, F, [1.0, 2.0])
    @test X == ones(2)
    @test_throws DimensionMismatch ldiv!(ones(3), F, ones(3, 2))
    # a vector holds the solution of a matrix of one column
    @test ldiv!(zeros(3), F, reshape([1.0, 0, 2], 3, 1)) ≈ D \ [1, 0, 2]
    factors = copy(F.lu.factors)
    @test_throws ArgumentError ldiv!(F, transpose(view(F.lu.factors, 1:1, :)))
    @test F.lu.factors == factors
    b = [1, 0, 2]
    @test_throws InexactError ldiv!(F, b)
    @test b == [1, 0, 2]
    @static if COMPREHENSIVE
        # a workspace shares no memory with the factorization
        X = fill(7.0, 3)
        @test_throws "workspace must not share memory" ldiv!(X, F', c; workspace = MockWorkspace(F.lu.factors))
        @test X == fill(7.0, 3)
        # an output that cannot hold any solution, such as a structured matrix or a sparse
        # one with a fixed pattern, is refused before it is written
        Dg = Diagonal(fill(7.0, 3))
        @test_throws ArgumentError ldiv!(F, Dg)
        @test_throws ArgumentError rdiv!(Dg, F)
        Xf = SparseArrays.FixedSparseCSC(sparse([7.0 0; 0 0; 0 7.0]))
        @test_throws ArgumentError ldiv!(Xf, F, B)
        @test Dg == Diagonal(fill(7.0, 3)) && nonzeros(Xf) == [7.0, 7.0]
        # a view of a matrix through a vector of indices holds any
        @test ldiv!(view(zeros(3, 3), :, [3, 1]), F, B) ≈ D \ B
    end
    # columns that overlap or run backwards are solved in a copy
    X = zeros(3, 2)
    @test ldiv!(view(X, :, 2:-1:1), F, B) ≈ D \ B && X ≈ (D \ B)[:, [2, 1]]
    # a sparse right-hand side of more columns than a dense block holds, with an empty column
    S = sparse([1, 3, 2, 3], [1, 1, 66, 70], [1.0, 2.0, 3.0, 4.0], 3, 70)
    X = F \ S
    @test X isa SparseMatrixCSC{Float64,Int} && X ≈ D \ Matrix(S) && nnz(X) == count(!iszero, D \ Matrix(S))
    @static if COMPREHENSIVE
        # a complex one takes the same blocks, the real and imaginary parts side by side: the
        # last block holds 6 columns of each
        Sc = S + im * sparse([2, 1], [3, 66], [5.0, 7.0], 3, 70)
        X = F \ Sc
        @test X isa SparseMatrixCSC{ComplexF64,Int} && X ≈ D \ Matrix(Sc) && MOCK_LDIV_COLUMNS[] == 12
        Dc = D + [0 im 0; 0 0 0; 2im 0 0]
        Fc = MockLU(sparse(Dc))
        @test Fc' \ B ≈ Dc' \ B
        @test transpose(Fc) \ B ≈ transpose(Dc) \ B
        # `transpose(F')` and `adjoint(transpose(F))` are `conj(F)`, for every solve
        Bc = B .+ im
        for G in (transpose(Fc'), adjoint(transpose(Fc)))
            @test G \ Bc ≈ conj(Dc) \ Bc && Bc' / G ≈ Bc' / conj(Dc)
            @test ldiv!(G, copy(Bc)) ≈ conj(Dc) \ Bc && ldiv!(similar(Bc), G, Bc) ≈ conj(Dc) \ Bc
            X = G \ sparse(Bc)
            @test X isa SparseMatrixCSC{ComplexF64,Int} && X ≈ conj(Dc) \ Bc
            # a sparse operand in a wrapper or a view of rows is solved sparse, as with `F`
            H = Hermitian(SparseMatrixCSC{ComplexF64,Int32}(sparse(Dc)))
            X = G \ H
            @test X isa SparseMatrixCSC{ComplexF64,Int32} && X ≈ conj(Dc) \ Matrix(H)
            X = view(sparse(Dc), 2:3, :) / G
            @test X isa SparseMatrixCSC{ComplexF64,Int} && X ≈ Dc[2:3, :] / conj(Dc)
            @test_throws "has 2 columns" view(sparse(Dc), 2:3, 1:2) / G
        end
        # and no factorization is wrapped a third time
        @test transpose(Fc')' === transpose(Fc) && transpose(transpose(Fc)') === Fc'
    end
    # a factorization with `sparse_ldiv_widens` solves in the eltype of a wider right-hand
    # side, which it is handed as it is rather than rounded to its own eltype
    W = MockWidening(sparse(D))
    bw = [big(1) / 3, 0, 2]
    xw = W \ bw
    @test xw isa Vector{BigFloat} && norm(D * xw - bw) < 1e-30
    @static if COMPREHENSIVE
        @test SparseArrays.sparse_ldiv_widens(W') && !SparseArrays.sparse_ldiv_widens(F')
        @test norm(D' * (W' \ [bw 2bw]) - [bw 2bw]) < 1e-30
        # a `Float32` one solves in `Float64` though it has no conversion to it
        W32 = MockWidening(sparse(Float32.(D)))
        @test (W32 \ c)::Vector{Float64} == D \ c
    end
end

@testset "a rectangular factorization that solves through sparse_ldiv!" begin
    D = [1.0 2 0; 0 3 1; 4 0 5; 1 1 1]
    F = MockQR(sparse(D))
    for (G, M) in ((F, D), (F', D'), (transpose(F), transpose(D)))
        b = collect(1.0:size(M, 1))
        @test @inferred(G \ b) ≈ M \ b
        @test G \ (b * 1.0im) ≈ M \ (b * 1.0im)
        @test ldiv!(zeros(size(M, 2), 2), G, [b 2b]) ≈ M \ [b 2b]
        x = G \ sparse(b)
        @test x isa SparseVector{Float64,Int} && x ≈ M \ b
        R = reshape(1.0:2size(M, 2), 2, :)
        @test R / G ≈ R / M
        @test sparse(R) / G isa SparseMatrixCSC && sparse(R) / G ≈ R / M
        @test_throws DimensionMismatch ldiv!(G, zeros(size(M, 1)))
        @test_throws DimensionMismatch G \ zeros(size(M, 2))
    end
    @test_throws "the solution has size (3,)" ldiv!(zeros(4), F, ones(4))
    @static if COMPREHENSIVE
        # the least-squares solution for each of more columns than a dense block holds
        S = sparse([1, 4, 2], [1, 66, 70], [1.0, 2.0, 3.0], 4, 70)
        @test F \ S isa SparseMatrixCSC{Float64,Int} && F \ S ≈ D \ Matrix(S)
        # `conj(F)` of a rectangular complex factorization, from the right too
        Dz = D + im * [0 1 0; 0 0 2; 1 0 0; 0 0 0]
        R = reshape(1.0:8.0, 2, 4) .- im
        for G in (transpose(MockQR(sparse(Dz))'), adjoint(transpose(MockQR(sparse(Dz)))))
            @test G \ R[1, :] ≈ conj(Dz) \ R[1, :] && R[:, 1:3] / G ≈ R[:, 1:3] / conj(Dz)
        end
    end
    # a factorization in `Float32` solves for a `Float64` right-hand side in `Float64`
    F32 = MockQR(sparse(Float32.(D)))
    b = [1.0, 2, 3, 4]
    @test F32 \ b == MockQR{Float64,Int}(Float32.(D)) \ b
end

@testset "the solution of `\\` has the eltype of the factorization's arithmetic" begin
    A = sparse(Rational{Int}[4 1 0; 2 3 1; 0 1 5])
    b = Rational{Int}[1, 0, 2]
    # a factorization in exact arithmetic gives the exact solution of dense `\`, and one in
    # floating point a floating-point solution
    @test SparseArrays._sparse_solversolve(identity, MockLU(A), A, b)::Vector{Rational{Int}} == Matrix(A) \ b
    @test SparseArrays._sparse_solversolve(identity, MockLU(float(A)), A, b) isa Vector{Float64}
end

@testset "refactorizing" begin
    D = [4.0 1 0; 2 3 1; 0 1 5]
    F = MockLU(sparse(D))
    b = [1.0, 2, 3]
    for A in (sparse(2D), fixed(sparse(2D)), view(sparse(2D), :, 1:3), sparse(2D')')
        @test lu!(F, A) === F
        @test F \ b ≈ 2D \ b
    end
    @test_throws "cannot be refactorized by `cholesky!`" cholesky!(F, sparse(D + D'))
    @test_throws "cannot be refactorized by `ldlt!`" ldlt!(F, Hermitian(fixed(sparse(D + D'))))
end

@testset "the Q of a QR and an LQ factorization, through sparse_qmul!" begin
    D = [1.0 2 0; 0 3 1; 4 0 5; 1 1 1]
    F = MockQR(sparse(D))
    Q, Qd = F.Q, qr(D).Q
    b, B = [1.0, 2, 3, 4], [1.0 2; 3 4; 5 6]
    @test @inferred(Q * b) ≈ Qd * b
    @test @inferred(Q' * (b * im)) ≈ Qd' * (b * im)
    # the thin shapes and a sparse operand
    @test Q * B ≈ Qd * B && B' * Q' ≈ B' * Qd'
    @test (sparse([b 2b]') * Q)::Matrix ≈ [b 2b]' * Qd
    # from the right through `sparse_rmulq!`, for a complex operand too, and through the
    # method for any factorization, which multiplies from the left
    @test ([b 2b]' * im) * Q' ≈ ([b 2b]' * im) * Qd'
    @test SparseArrays._rmulq_viaq!(Matrix([b 2b]'), F, adjoint) ≈ [b 2b]' * Qd'
    @test_throws DimensionMismatch Q' * B
    # the thin Q: columns for QR, rows for LQ
    L, Ld = SparseArrays.SparseQ(F'), lq(D').Q
    @test size(L) == size(Ld) && Matrix(L) ≈ Matrix(Ld) && Matrix(Q) ≈ Matrix(Qd)
    @test L' * B ≈ Ld' * B && B' * L ≈ B' * Ld
    # the determinant, through `sparse_qdet`
    Fc = MockQR(sparse(D + im * [0 1 0; 0 0 1; 1 0 0; 0 1 1]))
    dc = det(qr(Fc.A).Q)
    for (q, d) in ((Q, det(Qd)), (Fc.Q, dc), (Fc.Q', conj(dc)), (SparseArrays.SparseQ(Fc'), det(lq(Fc.A').Q)))
        @test @inferred(det(q)) ≈ d
    end
    @test !(dc ≈ conj(dc))
    @test_throws "does not compute the determinant of its" det(SparseArrays.SparseQ(MockLU(sparse([2.0 1; 1 3]))))
    # a call that throws leaves its operand as it was: one that cannot hold the product, and
    # a product that does not convert to the eltype of the operand in its second column
    Dg = Diagonal([1.0, 2, 3, 4])
    @test_throws MethodError lmul!(Q, Dg)
    @test_throws MethodError rmul!(Dg, Q)
    @test Dg == Diagonal([1.0, 2, 3, 4])
    P = MockQR(sparse([0.0 1 0 0; 1 0 0 0; 0 0 1 1; 0 0 1 -1])).Q
    C = Complex{Int}[1 0; 2 0; 0 1; 0 0]
    @test_throws InexactError lmul!(P, C)
    @test C == Complex{Int}[1 0; 2 0; 0 1; 0 0]
end


# ---- Forms of the operands ----

@static if COMPREHENSIVE
# Every form of right-hand side with every form of a factorization, and with its `Q`. The
# result is that of the dense arrays, and sparse for a sparse right-hand side of a solve.
@testset "every form of a right-hand side" begin
    S = sparse(ComplexF64[9 1+im 0 2; 4 8 3 0; 0 5-im 7 1; 2 0 2im 6])
    D = Matrix(S)
    rhs = rhsforms(ComplexF64[1 0; 3im 1; -1 2; 4 0])
    F, Q, Qd = MockLU(S), MockQR(S).Q, qr(D).Q
    for (G, M) in ((F, D), (F', D'), (transpose(F), transpose(D)), (transpose(F'), conj(D)))
        @test isempty(failingforms(B -> (X = G \ B; !issparse(X) && X ≈ M \ Array(B)), rhs.dense))
        @test isempty(failingforms(B -> (X = G \ B; X isa Union{SparseMatrixCSC,SparseVector} && X ≈ M \ Array(B)), rhs.sparse))
        @test isempty(failingforms(B -> (X = B' / G; !issparse(X) && X ≈ Array(B') / M), rhs.dense))
        @test isempty(failingforms(B -> (X = B' / G; issparse(X) && X ≈ Array(B') / M), rhs.sparse))
        # into a given output
        @test isempty(failingforms(B -> ldiv!(zeros(ComplexF64, size(B)), G, B) ≈ M \ Array(B), [rhs.dense; rhs.sparse]))
    end
    for (q, qd) in ((Q, Qd), (Q', Qd'))
        @test isempty(failingforms(B -> q * B ≈ qd * Array(B) && B' * q ≈ Array(B') * qd, [rhs.dense; rhs.sparse]))
    end
end
end

@static if COMPREHENSIVE
# The result types of the routes through the solvers are inferred, for every form of matrix
# and right-hand side: every pair of a wrapper and a right-hand side, with the eltypes that
# no solver takes and both index types in turn
@testset "inferred over wrappers, right-hand sides and factorizations" begin
    D = [4.0 1 0; 1 3 1; 0 1 5]
    eltis = ((BigFloat, Int), (DualNumber, Int32), (BigFloat, Int32), (DualNumber, Int))
    wrappers = (identity, M -> view(M, :, 1:3), adjoint, Hermitian, Symmetric, fixed)
    rhs = ((T, Ti) -> T.([1.0, 2, 3]), (T, Ti) -> T.([1.0 2; 3 4; 5 6]),
           (T, Ti) -> SparseVector{T,Ti}(sparsevec(T.([1.0, 0, 3]))),
           (T, Ti) -> SparseMatrixCSC{T,Ti}(sparse(T.([1.0 0; 0 4; 5 0]))))
    for (i, w) in enumerate(wrappers), (j, b) in enumerate(rhs)
        T, Ti = eltis[mod1(i + j, 4)]
        A = w(SparseMatrixCSC{T,Ti}(sparse(T.(D))))
        B = b(T, Ti)
        @test @inferred(A \ B) ≈ Matrix(A) \ Array(B)
        j == 1 && @test @inferred(lu(A)) isa SparseLU{T}
        j == 1 && A isa Union{Hermitian,Symmetric} && @test @inferred(det(A)) ≈ det(D)
    end
    # the factorizations, their adjoints and transposes, with each right-hand side
    for (i, F) in enumerate((A -> lu(A), sparselu, A -> MockLU(convert(SparseMatrixCSC{Float64}, A)))),
            (k, op) in enumerate((identity, adjoint, transpose)), (j, b) in enumerate(rhs)
        T, Ti = i == 3 ? (Float64, eltis[mod1(k + j, 4)][2]) : eltis[mod1(i + k + j, 4)]
        G = op(F(SparseMatrixCSC{T,Ti}(sparse(T.(D)))))
        B = b(T, Ti)
        @test @inferred(G \ B) ≈ op(D) \ Array(B)
    end
    # a solver passed as `alg`
    for (i, w) in enumerate(wrappers), f in (lu, qr)
        A = w(SparseMatrixCSC{Float64,eltis[mod1(i, 4)][2]}(sparse(D)))
        @test @inferred(f(A; alg=MockSolver())) isa MockFactorization
    end
end
end


# ---- The tests of the interface ----

# They test what the testsets above already do, so they run in comprehensive mode only.
@static if COMPREHENSIVE
@testset "the tests of the interface that a solver's package runs" begin
    test_solver(GenericSparseLU(), lu; default=true, exact=true)
    test_solver(GenericSparseLU(), lu; eltype=Complex{BigFloat}, indtype=Int32, default=true, exact=true)
    D = [4.0 1 0; 2 3 1; 0 1 5]
    test_factorization(MockLU(sparse(D)), D; exact=true)
    D = [1.0 0; 0 3; 4 1]
    test_factorization(MockQR(sparse(D)), D; exact=true)
end
end
end # module
