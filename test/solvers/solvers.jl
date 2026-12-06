# This file is a part of Julia. License is MIT: https://julialang.org/license

module SparseLinalgSolversTests
using Test

using SparseArrays
using Random
using LinearAlgebra
include("../testhelpers.jl")

@testset "explicit zeros" begin
    a = SparseMatrixCSC(2, 2, [1, 3, 5], [1, 2, 1, 2], [1.0, 0.0, 0.0, 1.0])
    @test lu(a)\[2.0, 3.0] ≈ [2.0, 3.0]
    @test cholesky(a)\[2.0, 3.0] ≈ [2.0, 3.0]
    @static if COMPREHENSIVE
    # a triangular matrix is solved by substitution, where a stored zero on the diagonal
    # is singular as it is for a dense matrix
    t = SparseMatrixCSC(2, 2, [1, 2, 4], [1, 1, 2], [1.0, 2.0, 0.0])
    @test_throws SingularException t \ [1.0, 1.0]
    end
end

@testset "complex left-division" begin
    a = I + 0.1*fixture(Float64, 5, 5)
    b = complex.(reshape(1.0:15, 5, 3), reshape(15:-1.0:1, 5, 3))
    @test (maximum(abs.(a\b - Array(a)\b)) < 1000*eps())
    @test (maximum(abs.(a'\b - Array(a')\b)) < 1000*eps())
    @static if COMPREHENSIVE
    @test (maximum(abs.(transpose(a)\b - Array(transpose(a))\b)) < 1000*eps())

    a = I + 0.1*fixture(ComplexF64, 5, 5)
    b = reshape(collect(1.0:15), 5, 3)
    @test (maximum(abs.(a\b - Array(a)\b)) < 1000*eps())
    @test (maximum(abs.(a'\b - Array(a')\b)) < 1000*eps())
    @test (maximum(abs.(transpose(a)\b - Array(transpose(a))\b)) < 1000*eps())
    end
end

@testset "sparse matrix cond" begin
    Random.seed!(1235)
    local A = sparse(reshape([1.0], 1, 1))
    @test cond(A, 1) == 1.0
    @test cond(spzeros(0, 0), 1) === cond(zeros(0, 0), 1) && cond(spzeros(0, 0), Inf) === cond(zeros(0, 0), Inf)
    @test_throws ArgumentError cond(A,2)
    @test_throws ArgumentError cond(A,3)
    Arect = spzeros(10, 6)
    @test_throws DimensionMismatch cond(Arect, 1)
    @test_throws ArgumentError cond(Arect,2)
    @test_throws DimensionMismatch cond(Arect, Inf)
    Ac = sprandn(20, 20,.5) + im*sprandn(20, 20,.5)
    Ar = sprandn(20, 20,.5) + eps()*I
    # For a discussion of the tolerance, see #14778
    @test 0.99 <= cond(Ar, 1) \ opnorm(Ar, 1) * opnorm(inv(Array(Ar)), 1) < 3
    @static if COMPREHENSIVE
    @test 0.99 <= cond(Ac, 1) \ opnorm(Ac, 1) * opnorm(inv(Array(Ac)), 1) < 3
    @test 0.99 <= cond(Ar, Inf) \ opnorm(Ar, Inf) * opnorm(inv(Array(Ar)), Inf) < 3
    end
    @test 0.99 <= cond(Ac, Inf) \ opnorm(Ac, Inf) * opnorm(inv(Array(Ac)), Inf) < 3
    @static if COMPREHENSIVE
    #issue 680
    A22 = sparse(randn(2,2))
    @test 0.99 ≤ cond(Array(A22), 1) / cond(A22, 1) < 3
    @test 0.99 ≤ cond(Array(A22), Inf) / cond(A22, Inf) < 3
    end
end

@testset "sparse matrix opnormestinv" begin
    Random.seed!(1235)
    Ac = sprandn(20,20,.5) + im* sprandn(20,20,.5)
    @static if COMPREHENSIVE
    Aci = ceil.(Int64, 100*sprand(20,20,.5)) + im*ceil.(Int64, sprand(20,20,.5))
    end
    Ar = sprandn(20,20,.5)
    # NOTE: opnormestinv is probabilistic, so requires a fixed seed (set above in Random.seed!(1234))
    @test SparseArrays.opnormestinv(Ac,3) ≈ opnorm(inv(Array(Ac)),1) atol=1e-4
    @static if COMPREHENSIVE
    @test SparseArrays.opnormestinv(Aci,3) ≈ opnorm(inv(Array(Aci)),1) atol=1e-4
    end
    @test SparseArrays.opnormestinv(Ar) ≈ opnorm(inv(Array(Ar)),1) atol=1e-4
    @test_throws ArgumentError SparseArrays.opnormestinv(Ac,0)
    @test_throws ArgumentError SparseArrays.opnormestinv(Ac,21)
    @test_throws DimensionMismatch SparseArrays.opnormestinv(fixture(Float64, 3, 5))
    @static if COMPREHENSIVE
    #issue 680
    A33 = sparse(randn(3,3))
    @test SparseArrays.opnormestinv(A33,3) ≈ opnorm(inv(Array(A33)),1) atol=1e-4
    # one block: the unit vector of the largest row of the first estimate gives the exact
    # norm, and the next sign vector repeats the first one, so it is drawn anew
    Ad = sparse(Diagonal([1.0, 0.1, 1.0]))
    @test SparseArrays.opnormestinv(Ad, 1) ≈ opnorm(inv(Array(Ad)), 1)
    end
end

@static if COMPREHENSIVE
@testset "factorization" begin
    local A
    @static if COMPREHENSIVE
    A = sparse(Diagonal(1.0:5)) + fixture(ComplexF64, 5, 5)
    A = A + copy(A')
    @test abs(det(factorize(Hermitian(A)))) ≈ abs(det(factorize(Array(A))))
    end
    A = sparse(Diagonal(1.0:5)) + fixture(ComplexF64, 5, 5)
    A = A*A'
    @test abs(det(factorize(Hermitian(A)))) ≈ abs(det(factorize(Array(A))))
    A = sparse(Diagonal(1.0:5)) + fixture(Float64, 5, 5)
    A = A + copy(transpose(A))
    @test abs(det(factorize(Symmetric(A)))) ≈ abs(det(factorize(Array(A))))
    @static if COMPREHENSIVE
    A = sparse(Diagonal(1.0:5)) + fixture(Float64, 5, 5)
    A = A*transpose(A)
    @test abs(det(factorize(Symmetric(A)))) ≈ abs(det(factorize(Array(A))))
    end
    C, b = A[:, 1:4], fill(1., size(A, 1))
    @test factorize(C)\b ≈ Array(C)\b
end
end

@testset "\\ and factorize choose the same method" begin
    square = sparse((@static COMPREHENSIVE ? Float32 : Float64)[4 1 0; 0 4 2; 1 0 4])
    herm = sparse([4.0 1 0; 1 4 1; 0 1 4])
    tall = sparse([2.0 0; 1 3; 0 1])
    wide = sparse([2.0 1 0; 0 3 1])
    b = [1.0, 2, 3]
    for (A, F) in ((square, SparseArrays.UMFPACK.UmfpackLU), (herm, SparseArrays.CHOLMOD.Factor),
                   (tall, SparseArrays.SPQR.QRSparse), (wide, SparseArrays.SPQR.AdjointQRSparse))
        @test factorize(A) isa F
        rhs = b[1:size(A, 1)]
        @test A \ rhs ≈ Matrix(A) \ rhs
    end
    # A' of a wide A is tall, so its least squares solve needs `qr(A')`
    @test wide' \ b ≈ Matrix(wide') \ b
    @static if COMPREHENSIVE
    # the adjoint solve converts its result to the eltype the plain solve gives
    x = square' \ Float32.(b)
    @test x isa Vector{Float32} && x ≈ Matrix(square') \ b
    # the least squares solve gives the eltype of dense `\`, and keeps the precision of `b`
    x = @inferred Float32.(tall) \ b
    @test x isa Vector{Float64} && x ≈ Matrix(tall) \ b
    # so does the solve of a transposed complex Hermitian matrix with a matrix right-hand side
    Ht = transpose(sparse(ComplexF32[4 im; -im 3]))
    @test @inferred(Ht \ Float32[1 2; 3 4]) isa Matrix{ComplexF32}
    # the solution for an abstract eltype is not converted, so a least squares solve takes
    # any right-hand side
    @test tall \ Any[1.0, 2, 3] ≈ Matrix(tall) \ b
    # the factorizations work in floating point, so the solution for a matrix of rationals
    # is not converted back to rationals (issue #1179)
    for M in (Rational{Int}[4 1 0; 0 4 2; 1 0 4], Rational{Int}[2 0; 1 3; 0 1])
        rhs = Rational{Int}.(1:size(M, 1))
        x = sparse(M) \ rhs
        @test x isa Vector{Float64} && x ≈ M \ rhs
    end
    end
    # when the Cholesky factorization of a Hermitian matrix fails, `factorize` returns
    # the LDLt factorization and `\` falls back to `lu`
    H = sparse([1.0 2 0; 2 1 0; 0 0 -3])
    F = factorize(H)
    @test F isa SparseArrays.CHOLMOD.Factor && !isposdef(F)
    @test H \ b ≈ Matrix(H) \ b
end

@testset "sparse right-hand side" begin
    # a rectangular matrix has no sparse solve of its own: the least squares and the
    # minimum-norm solution come from the dense solve, as a sparse array
    tall = sparse([1.0 0; 0 2; 1 1])
    B = sparse([1.0 0; 0 0; 0 3])
    @test mismatch(tall \ B, Matrix(tall) \ Matrix(B); approx=true, Ti=Int) === nothing
    # so does a factorization, its adjoint and `/`, in the index type of `F` and `B` promoted
    S = sparse([4.0 1 0; 1 4 1; 0 1 4])
    D, Bd = Matrix(S), Matrix(B)
    for F in (lu(S), cholesky(SparseMatrixCSC{Float64,Int32}(S)))
        @test mismatch(F \ B, D \ Bd; approx=true, Ti=Int) === nothing
        @test mismatch(F' \ view(B, :, 2), D' \ Bd[:, 2]; approx=true, Ti=Int) === nothing
        @test mismatch(copy(B') / F, Bd' / D; approx=true, Ti=Int) === nothing
    end
    @static if COMPREHENSIVE
    @inferred lu(S) \ B
    @inferred transpose(lu(S)) \ B
    @inferred cholesky(S) \ view(B, :, 1:2)
    wide = copy(tall')
    b = sparsevec([2], [1.0], 2)
    @test mismatch(wide \ b, Matrix(wide) \ Vector(b); approx=true, Ti=Int) === nothing
    @test mismatch(wide' \ B, Matrix(wide') \ Matrix(B); approx=true) === nothing
    @inferred tall \ B
    @inferred wide \ b
    # a square solve agrees with the dense-right-hand-side one, which uses `lu`
    A = sparse([4.0 1 0; 1 4 1; 0 2 4])
    @test mismatch(A \ B, A \ Matrix(B); approx=true) === nothing
    end
end

@static if COMPREHENSIVE
@testset "type stability of linear solve" begin
    for (elty, vecrhs) in ((Float64, true), (ComplexF64, false), (Float32, false))
        A = sparse(elty[4 1; 2 3])
        B = elty[1 2; 3 4]
        b = elty[1, 2]
        @inferred A \ (vecrhs ? b : B)
    end
end
end

@testset "integer Hermitian solve uses the sparse solvers" begin
    # `\` and `factorize` used to send a Hermitian integer matrix to LinearAlgebra's
    # generic `factorize`, a dense Bunch-Kaufman in `Rational{BigInt}`
    As = ((sparse([4 1 0; 1 4 1; 0 1 4]), Float64),
          (sparse(Complex{Int}[4 1+im 0; 1-im 4 1+im; 0 1-im 4]), ComplexF64))
    for (A, T) in (@static COMPREHENSIVE ? As : As[1:1])
        @test ishermitian(A)
        @test factorize(A) isa SparseArrays.UMFPACK.UmfpackLU{T}
    end
    for ((A, T), wrap, dense) in (@static COMPREHENSIVE ?
            ((As[1], identity, true), (As[2], transpose, true), (As[2], adjoint, false)) : ((As[1], identity, true),))
        elty = eltype(A)
        b, B = elty[1, 2, 3], elty[1 2; 3 4; 5 6]
        for M in (wrap(A),)
            for rhs in (dense ? (@static COMPREHENSIVE ? (b, B) : (b,)) : ())
                x = @inferred M \ rhs
                @test x isa Array{T}
                @test x ≈ Matrix(M) \ rhs
            end
            for rhs in (dense ? () : (sparsevec(b), sparse(B)))
                x = M \ rhs
                @test x isa AbstractSparseArray{T}
                @test x ≈ Matrix(M) \ rhs
            end
        end
    end
    @static if COMPREHENSIVE
    # a Hermitian `Rational` matrix is solved in floating point, as LinearAlgebra solves one
    A = sparse(Rational{Int}[2 1; 1 2])
    b = Rational{Int}[1, 0]
    for M in (A, A')
        x = M \ b
        @test x isa Vector{Float64}
        @test x ≈ Hermitian(Matrix(M)) \ b
    end
    end
end

@testset "Symmetric and Hermitian sparse matrices that CHOLMOD does not take" begin
    # these used to reach LinearAlgebra's dense Bunch-Kaufman, in O(n^3), and a `Float32`
    # parent that is not a `SparseMatrixCSC` gave a `Float32` solution of a `Float64` system
    H = sparse([4.0 1 0; 1 4 1; 0 1 4])
    C = sparse(ComplexF64[4 1+im 0; 1+im 4 2; 0 2 4])   # complex symmetric, not Hermitian
    b = [1.0, 2, 3]
    for M in (Hermitian(view(H, :, :)), Symmetric(view(H, 1:3, 1:3)), Symmetric(C),
              Symmetric(sparse([4 1 0; 1 4 1; 0 1 4])), Hermitian(SparseMatrixCSC{Float64,Int16}(H)),
              Hermitian(SparseArrays.FixedSparseCSC(Float32.(H))))
        x = @inferred M \ b
        @test x isa typeof(Matrix(M) \ b)
        @test x ≈ Matrix(M) \ b rtol = sqrt(eps(real(float(eltype(M)))))
    end
    # a diagonal matrix gives the eltype of the dense solve too
    @test @inferred(Symmetric(sparse(Rational{Int}[4 0; 0 4])) \ Rational{Int}[1, 2]) isa Vector{Float64}
end

@testset "det of a Symmetric or Hermitian sparse matrix" begin
    # it takes the Cholesky factorization of a positive definite matrix and the LU of another,
    # as `\` does, instead of LinearAlgebra's Bunch-Kaufman, which reads every element; its
    # result has the eltype of the dense one, here not the eltype that the solvers work in
    for A in (sparse(Float16[4 1; 1 4]), sparse(Float16[1 2; 2 1])), W in (Symmetric, Hermitian)
        @test @inferred(det(W(A))) isa Float16
        @test det(W(A)) ≈ det(W(Matrix(A)))
    end
end

@testset "AMD and COLAMD wrappers" begin
    L = SparseArrays.LibSuiteSparse
    # an arrow matrix pointing the wrong way: a good ordering puts the full column last
    n = 30
    A = sparse([1:n; fill(1, n - 1); 2:n], [1:n; 2:n; fill(1, n - 1)], 1.0)
    T, amd, colamd, recommended = Int === Int64 ?
        (Int64, L.amd_l_order, L.colamd_l, L.colamd_l_recommended) :
        (Int32, L.amd_order, L.colamd, L.colamd_recommended)
    Ap = Vector{T}(getcolptr(A) .- 1)
    Ai = Vector{T}(rowvals(A) .- 1)
    p = Vector{T}(undef, n)
    info = Vector{Cdouble}(undef, L.AMD_INFO)
    @test amd(n, Ap, Ai, p, C_NULL, info) == L.AMD_OK
    @test isperm(p .+ 1) && p[end] == 0
    @test info[L.AMD_LNZ + 1] == n - 1
    # COLAMD takes the row indices in a work array of the size it recommends, and returns
    # the column order in place of the column pointers
    work = Vector{T}(undef, recommended(nnz(A), n, n))
    copyto!(work, Ai)
    stats = Vector{T}(undef, L.COLAMD_STATS)
    @test colamd(n, n, length(work), work, Ap, C_NULL, stats) == 1
    @test stats[L.COLAMD_STATUS + 1] == L.COLAMD_OK
    @test isperm(Ap[1:n] .+ 1)
end

@testset "LibSuiteSparse names are not imported into SparseArrays" begin
    @test isdefined(SparseArrays.LibSuiteSparse, :cholmod_l_start)
    @test isdefined(SparseArrays.LibSuiteSparse, :umfpack_dl_symbolic)
    @test isdefined(SparseArrays.LibSuiteSparse, :CHOLMOD_OK)
    @test !isdefined(SparseArrays, :cholmod_l_start)
    @test !isdefined(SparseArrays, :umfpack_dl_symbolic)
    @test !isdefined(SparseArrays, :CHOLMOD_OK)
end

@testset "factorization of a fixed-pattern matrix" begin
    b = 0.1*fixture(Float64, 10, 10) + I
    a = SparseArrays.fixed(b)

    @test (lu(a) \ collect(1.0:10); true)
    @test b == a
    @test (qr(a + a') \ collect(1.0:10); true)
    @test b == a
    @static if COMPREHENSIVE
    # qr and rank read a fixed matrix as the plain one
    @test qr(a) \ collect(1.0:10) ≈ Matrix(b) \ collect(1.0:10)
    @test rank(a) == rank(Matrix(b)) == 10
    @test b == a
    end

    # `factorize` and `\` query `ishermitian`, which used to throw on a fixed matrix
    F = SparseArrays.fixed(sparse([4.0 1 0; 1 4 1; 0 1 4]))
    @test factorize(F) isa SparseArrays.CHOLMOD.Factor{Float64}
    @test F \ [1.0, 2, 3] ≈ Matrix(F) \ [1.0, 2, 3]
    # an indefinite Hermitian fixed matrix reaches `ldlt!`
    G = SparseArrays.fixed(sparse([1.0 2 0; 2 1 2; 0 2 1]))
    @test factorize(G) isa SparseArrays.CHOLMOD.Factor{Float64}
    @test G \ [1.0, 2, 3] ≈ Matrix(G) \ [1.0, 2, 3]
    @static if COMPREHENSIVE
    for T in (Float64, ComplexF64), wrap in (identity, Hermitian)
        Z = SparseArrays.fixed(sparse(T[1 2 0; 2 1 2; 0 2 1]))
        b = T[1, 2, 3]
        @test ldlt(wrap(Z)) \ b ≈ Matrix(Z) \ b
        P = SparseArrays.fixed(sparse(T[4 1 0; 1 4 1; 0 1 4]))
        @test cholesky!(cholesky(wrap(Z + 5I)), wrap(P)) \ b ≈ Matrix(P) \ b
        @test ldlt!(ldlt(wrap(P)), wrap(Z)) \ b ≈ Matrix(Z) \ b
    end
    @test ldlt(Symmetric(G)) \ [1.0, 2, 3] ≈ Matrix(G) \ [1.0, 2, 3]
    end
end


@testset "ldiv! with and without a workspace, $name" for (name, fact, M) in (
        ("lu", lu, sparse([4.0 1 0; 1 4 1; 0 1 4] + im * [0 1 0; 0 0 1; 1 0 0])),
        ("cholesky", cholesky, sparse(ComplexF64[4 1+im 0; 1-im 4 1; 0 1 4])),
        ("qr", qr, sparse([4.0 1 0; 1 4 1; 0 1 4] + im * [0 1 0; 0 0 1; 1 0 0])))
    F = fact(M)
    b = ComplexF64[1, 2, 3]
    ws = fact === lu ? SparseArrays.UMFPACK.UmfpackWS(F) :
         fact === cholesky ? SparseArrays.CHOLMOD.CholmodWS(F) : SparseArrays.SPQR.SpqrWS(F)
    # the adjoint of a Cholesky factorization solves the same system as the factorization,
    # so its transpose is the wrapper that takes a path of its own
    for wrap in (identity, (@static COMPREHENSIVE ? (adjoint, transpose) : fact === cholesky ? (transpose,) : (adjoint,))...)
        G, D = wrap(F), wrap(Matrix(M))
        x = D \ b
        # the default workspace and a matrix right-hand side do not depend on the wrapper
        @static if COMPREHENSIVE
        wrap === identity && @test ldiv!(similar(b), G, b) ≈ x
        end
        @test ldiv!(similar(b), G, b; workspace = ws) ≈ x
        @static if COMPREHENSIVE
        wrap === identity && @test ldiv!(G, copy(b)) ≈ x
        end
        @test ldiv!(G, copy(b); workspace = ws) ≈ x
        @static if COMPREHENSIVE
        wrap === identity && @test ldiv!(similar([b b]), G, [b b]; workspace = ws) ≈ [x x]
        # a workspace can be built from the wrapper as well
        if wrap !== identity
            wsG = fact === lu ? SparseArrays.UMFPACK.UmfpackWS(G) :
                  fact === cholesky ? SparseArrays.CHOLMOD.CholmodWS(G) : SparseArrays.SPQR.SpqrWS(G)
            @test typeof(wsG) === typeof(ws)
            @test ldiv!(similar(b), G, b; workspace = wsG) ≈ x
        end
        end
    end
end

@testset "ldiv! with a complex right-hand side and a real factorization, $name" for (name, fact) in (
        ("lu", lu), ("cholesky", cholesky), ("qr", qr))
    A = sparse([4.0 1 0; 1 4 1; 0 1 4])
    F = fact(A)
    b = ComplexF64[1, 2im, 3 - im]
    x = Matrix(A) \ b
    ws = fact === lu ? SparseArrays.UMFPACK.UmfpackWS(F) :
         fact === cholesky ? SparseArrays.CHOLMOD.CholmodWS(F) : SparseArrays.SPQR.SpqrWS(F)
    @test ldiv!(similar(b), F, b; workspace = similar(ws)) ≈ x
    @static if COMPREHENSIVE
    @test typeof(similar(ws)) === typeof(ws) && similar(ws) !== ws
    @test ldiv!(F, copy(b)) ≈ x
    @test ldiv!(similar([b b]), F, [b 2b]; workspace = ws) ≈ [x 2x]
    for wrap in (adjoint, transpose)
        @test ldiv!(similar(b), wrap(F), b; workspace = ws) ≈ wrap(Matrix(A)) \ b
        @test ldiv!(wrap(F), copy(b)) ≈ wrap(Matrix(A)) \ b
    end
    # the sizes are checked before the solution is written
    y = fill(7.0 + 0im, 3)
    @test_throws DimensionMismatch ldiv!(y, F, ComplexF64[1, 2])
    @test all(==(7), y)
    end
end

@testset "rdiv! of an adjoint or transpose matrix, $name" for (name, fact) in (
        ("lu", lu), ("cholesky", cholesky), ("qr", qr))
    A = sparse([4.0 1 0; 1 4 1; 0 1 4])
    P = ComplexF64[1 2im; 4 5; 1 1]
    # a complex B with a real factorization
    for wrap in (adjoint, transpose)
        B = wrap(copy(P))
        @test rdiv!(B, fact(A)) === B
        @test B ≈ wrap(P) / Matrix(A)
    end
    @static if COMPREHENSIVE
    # `adjoint(transpose(F))`, the conjugate of a complex factorization
    Ac = sparse(ComplexF64[4 1+im 0; 1-im 4 1; 0 1 4])
    F = fact(Ac)
    @test rdiv!(copy(P)', transpose(F)) ≈ P' / transpose(Matrix(Ac))
    # a real B with a complex factorization throws as dense does, before B is written
    B = [1.0 2 3; 4 5 6]
    @test_throws InexactError rdiv!(B, F)
    @test B == [1.0 2 3; 4 5 6]
    end
end

end # module
