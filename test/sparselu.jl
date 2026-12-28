# This file is a part of Julia. License is MIT: https://julialang.org/license

module SparseLUTests
# The LU factorization written in Julia, `sparselu` and `GenericSparseLU`, and the solves with
# a sparse right-hand side that take it or the sparse triangular solve. A test of one form of
# matrix, right-hand side or element type stands for the others only where every form walks
# the tables of `SparseTestHelpers`, in "Forms of the operands".
#
# Sections, in order:
# - The factorization
# - Forms of the operands
# - Orderings
# - Pivoting, blocks and singular matrices
# - Refactorization
# - The work that is done

using Test
using SparseArrays
using SparseArrays: sparselu, SparseLU
using LinearAlgebra
using Random
include("testhelpers.jl")

# A reducible matrix: 5 irreducible diagonal blocks of order 3, with no zero entry, in a
# scrambled order, each coupled to the next. Well conditioned, and no entry equals its
# conjugate.
function reducible(::Type{T}) where {T}
    n = 15
    A = spzeros(T, n, n)
    for b in 1:5
        r = 3(b - 1) .+ (1:3)
        A[r, r] = [T <: Complex ? T(1 + mod(i + 2j + b, 5), 1 + mod(2i + j + b, 3)) / 5 :
                   T(1 + mod(i + 2j + b, 5)) / 5 for i in 1:3, j in 1:3] + 4I
        b < 5 && (A[r[1], r[end] + 1] = T <: Complex ? T(1, 2) : T(1))
    end
    return A[mod1.(7 .* (1:n), n), mod1.(4 .* (1:n) .+ 1, n)]
end


# ---- The factorization ----

@testset "sparselu and sparse right-hand sides, $T" for T in (Float64, (@static COMPREHENSIVE ? (ComplexF64, BigFloat, Complex{BigFloat}, DualNumber) : ())...)
    A = reducible(T)
    n = size(A, 1)
    D = Matrix(A)
    F = sparselu(A)
    @test F isa SparseLU{T,Int} && size(F) == (n, n)
    L, U = F.L, F.U
    @test istril(L) && istriu(U) && all(isone, diag(L))
    @test L * U ≈ A[F.p, F.q]
    # only the diagonal blocks are factored: L is block diagonal
    @test nnz(L) <= 5 * 6
    b = T.(1:n)
    @test F \ b ≈ D \ b
    @test ldiv!(F, copy(b)) ≈ D \ b
    # the adjoint and the transpose, with a dense and a sparse right-hand side
    @test F' \ b ≈ D' \ b
    @test transpose(F) \ b ≈ transpose(D) \ b
    # one workspace serves `F` and its adjoint
    ws = SparseArrays.sparse_workspace(F)
    @test ldiv!(similar(b), F, b; workspace = ws) ≈ D \ b && ldiv!(F', copy(b); workspace = ws) ≈ D' \ b
    B = sparse([1, 4, 9, 15, 2, 11], [1, 1, 2, 3, 4, 4], T.(1:6), n, 4)
    @test mismatch(F \ B, D \ Matrix(B); approx=true) === nothing
    @test mismatch(F' \ B, D' \ Matrix(B); approx=true) === nothing
    # `\` returns a sparse solution for a sparse right-hand side, of either shape
    @test mismatch(A \ B, D \ Matrix(B); approx=true, Ti=Int) === nothing
    x = sparsevec([F.p[1]], [one(T)], n)
    @test mismatch(A \ x, D \ Vector(x); approx=true, Ti=Int) === nothing
    # the first block feeds no other, so its right-hand side reaches that block only
    @test nnz(A \ x) == 3
    # a triangular matrix is solved by substitution over the reach of the right-hand side
    Lt = tril(A[F.p, F.q]) + 4I
    e = sparsevec([n - 1], [one(T)], n)
    @test mismatch(Lt \ e, Matrix(Lt) \ Vector(e); approx=true) === nothing
    @test nnz(Lt \ e) <= 2
    @test mismatch(LowerTriangular(Lt) \ B, Matrix(Lt) \ Matrix(B); approx=true) === nothing
    @test mismatch(UpperTriangular(copy(Lt')) \ B, Matrix(Lt') \ Matrix(B); approx=true) === nothing
    # `/` goes through `\` of the adjoints, and of the transposes for a triangle
    C = copy(B')
    @test mismatch(C / A, Matrix(C) / D; approx=true) === nothing
    @test mismatch(C / LowerTriangular(Lt), Matrix(C) / Matrix(Lt); approx=true) === nothing
    # a permuted triangular matrix is recognized and is its own U factor
    P = Lt[mod1.(2 .* (1:n), n), mod1.(11 .* (1:n), n)]
    G = sparselu(P)
    @test SparseArrays._triangularorder(P) !== nothing && SparseArrays._triangularorder(A) === nothing
    @test G.L == I && istriu(G.U) && G.U == P[G.p, G.q]
    @test G \ b ≈ Matrix(P) \ b
    @test mismatch(P \ B, Matrix(P) \ Matrix(B); approx=true) === nothing
    @test_throws SingularException sparselu(sparse(T[1 1; 1 1]))
end

@testset "lu of an eltype that no solver takes, $T" for T in (DualNumber, (@static COMPREHENSIVE ? (BigFloat, Complex{BigFloat}) : ())...)
    # A[p, q] = LU in exact arithmetic, with the first pivot below the diagonal and fill-in
    # that cancels; the derivative of a `DualNumber` entry is its row
    M = [0 1 2.5 1; 4 2 0 1; 1 0.5 1 4.75; 2 3 1 0.5]
    A = sparse(T <: DualNumber ? DualNumber.(M, [i * !iszero(M[i, j]) for i in 1:4, j in 1:4]) : T.(M))
    # `lu`, `\` and `factorize` take `GenericSparseLU`, which is `sparselu`
    F = lu(A)
    @test F isa SparseLU{T,Int}
    @test mismatch(F.L * F.U, Matrix(A)[F.p, F.q]) === nothing
    # so does `lu` of every form of such a matrix, of a `Hermitian` one too, whose `lu`
    # LinearAlgebra's dense method computed; a rectangular one has no LU factorization here
    @test lu(view(A, :, :)) isa SparseLU{T,Int} && lu(A') isa SparseLU{T,Int}
    A16 = SparseMatrixCSC{T,Int16}(A)
    @test lu(A16) isa SparseLU{T,Int16}
    @test lu(Hermitian(A + A')) isa SparseLU{T}
    @test_throws DimensionMismatch lu(A[:, 1:3])
    x = T.(1:4)
    @test factorize(A) isa SparseLU{T}
    @test (A \ (A * x))::Vector{T} ≈ x
    # a sparse right-hand side has a sparse solution, as with the solvers
    Bs = sparse(T.([1 0; 0 0; 0 0; 0 2]))
    @test mismatch(F \ Bs, Matrix(A) \ Matrix(Bs); approx=true, Ti=Int) === nothing
    for op in (identity, adjoint, transpose), B in (copy(Bs'), Bs[:, 1]')
        @test mismatch(B / op(F), Matrix(B) / op(Matrix(A)); approx=true, Ti=Int) === nothing
    end
    @static if COMPREHENSIVE
        # a `Hermitian` matrix is factorized as `\` solves it, by `sparselu` (#1295)
        H = Hermitian(A + A')
        @test factorize(H) isa SparseLU{T}
        @test factorize(H) \ x ≈ Matrix(H) \ x
        @test A' \ (A' * x) == x
        @test transpose(A) \ (transpose(A) * x) == x
        @test det(F) == det(Matrix(A))
        S = sparse(T[1 1; 1 1])
        # the determinant of a `Hermitian` matrix takes `sparselu`, singular or not
        H = Hermitian(A + A')
        @test SparseArrays._symherm_lu(H) isa SparseLU{T}
        @test det(H) ≈ det(Matrix(H))
        @test SparseArrays._symherm_lu(Hermitian(S)) isa SparseLU{T}
        @test iszero(det(Hermitian(S)))
        @test_throws SingularException(2) lu(S)
        @test !issuccess(lu(S; check = false))
        @test S == sparse(T[1 1; 1 1])
        # `q` is taken as UMFPACK takes it, and its other keywords are not
        Fq = lu(A; q = [3, 1, 4, 2])
        @test Fq.q == [3, 1, 4, 2] && mismatch(Fq.L * Fq.U, Matrix(A)[Fq.p, Fq.q]; approx=true) === nothing
        @test_throws "`GenericSparseLU` takes the keywords" lu(A; control = zeros(20))
        # an abstract eltype takes the eltype of its values
        N = SparseMatrixCSC{Number}(A)
        @test lu(N) isa SparseLU{T}
        # a number without `float` takes the same route
        O = sparse(OpCount.(M))
        @test lu(O) isa SparseLU{OpCount{Float64}}
        @test getfield.(O \ OpCount.(1.0:4.0), :x) ≈ M \ (1:4)
        # the factors of `lu` are counted by the index type too: an arrow, in its natural
        # order, fills in completely, past what `Int8` counts in `L`
        arrow = sparse([1:16; fill(1, 15); 2:16], [1:16; 2:16; fill(1, 15)], T.([fill(4, 16); fill(1, 30)]))
        A8 = SparseMatrixCSC{T,Int8}(arrow)
        @test_throws ArgumentError lu(A8; ordering = :natural)
    end
end

@testset "`lu` and `\\` of dual numbers (#1214)" begin
    # `float` of a dual number is itself, so `lu` called itself on `float(A)` without end, and
    # a symmetric matrix reached it through the Hermitian solve
    n = 6
    A = spdiagm(-1 => fill(DualNumber(-1.0, 0.0), n - 1), 0 => fill(DualNumber(2.0, 1.0), n),
        1 => fill(DualNumber(-1.0, 0.0), n - 1))
    x = A \ DualNumber.(1:n)
    @test x isa Vector{DualNumber}
    # the derivative of the solution of A x = b, where only the diagonal of A changes, is -A⁻¹x
    A0 = Matrix(SymTridiagonal(fill(2.0, n), fill(-1.0, n - 1)))
    x0 = A0 \ (1:n)
    @test getfield.(x, :v) ≈ x0
    @test getfield.(x, :d) ≈ -(A0 \ x0)
    F = lu(A)
    @test F isa SparseLU{DualNumber,Int}
    @test nnz(F.L) + nnz(F.U) == nnz(A) + n
end

@static if COMPREHENSIVE
@testset "sparselu: random matrices" begin
    rng = MersenneTwister(1988)
    for _ in 1:300
        n = rand(rng, 1:12)
        T = rand(rng, STD_ELTYPES)
        A = sprand(rng, T, n, n, 0.6 * rand(rng)) + (rand(rng) < 0.7 ? 2I : 0I)
        if sprank(A) < n
            @test_throws SingularException sparselu(A)
            @test_throws SingularException A \ sprand(rng, T, n, 0.5)
            continue
        end
        D = Matrix(A)
        cond(D) > 1e8 && continue
        B = sprand(rng, T, n, 3, 0.3)
        b = sprand(rng, T, n, 0.3)
        for prune in (true, false), tol in (1.0, 0.01)
            F = sparselu(A; prune, tol)
            @test F.L * F.U ≈ A[F.p, F.q]
            @test mismatch(F \ B, D \ Matrix(B); approx=true) === nothing
            @test mismatch(F \ b, D \ Vector(b); approx=true) === nothing
            @test F \ Matrix(B) ≈ D \ Matrix(B)
        end
        # the determinant takes the signs of both permutations
        @test all(logabsdet(sparselu(A)) .≈ logabsdet(D)) && det(sparselu(A)) ≈ det(D)
        @test mismatch(A \ B, D \ Matrix(B); approx=true) === nothing
        @test mismatch(A' \ B, D' \ Matrix(B); approx=true) === nothing
        @test mismatch(transpose(A) \ b, transpose(D) \ Vector(b); approx=true) === nothing
    end
end
end


# ---- Forms of the operands ----

# Each form of a matrix is factorized, refactorized and solved with as the matrix that it
# stands for, whichever kernel or copy it takes
@testset "every form of a matrix" begin
    S = sparse(ComplexF64[9 1+im 0 2; 4 8 3 0; 0 5-im 7 1; 2 0 2im 6])
    b, B = ComplexF64[1, 3im, -1, 4], ComplexF64[1 0; 3im 1; -1 2; 4 0]
    alg = SparseArrays.GenericSparseLU()
    # standard: the transpose of a complex Hermitian matrix, which stays lazy
    forms = @static COMPREHENSIVE ? sparseforms(S) : ("transpose of a Hermitian" => transpose(Hermitian(S)),)
    F = lu(S; alg)
    @test isempty(failingforms(A -> lu(A; alg) \ b ≈ Matrix(A) \ b, forms))
    @test isempty(failingforms(A -> lu!(F, A) === F && F \ b ≈ Matrix(A) \ b, forms))
    # a solve with a sparse right-hand side is sparse, from either side
    @test isempty(failingforms(A -> mismatch(A \ sparse(B), Matrix(A) \ B; approx=true) === nothing, forms))
    @static if COMPREHENSIVE
        @test isempty(failingforms(A -> A \ B ≈ Matrix(A) \ B, forms))
        @test isempty(failingforms(A -> (x = A \ sparse(b); x isa SparseVector && x ≈ Matrix(A) \ b), forms))
        @test isempty(failingforms(A -> (X = sparse(B') / A; issparse(X) && X ≈ B' / Matrix(A)), forms))
        @test isempty(failingforms(A -> factorize(A) \ b ≈ Matrix(A) \ b, forms))
        @test isempty(failingforms(A -> det(A) ≈ det(Matrix(A)) && all(logabsdet(A) .≈ logabsdet(Matrix(A))), forms))
        # the estimate of sparse `cond` can fall below the exact value, not pass it
        @test isempty(failingforms(A -> 1 <= cond(A, 1) <= 1.001 * cond(Matrix(A), 1), forms))
        # a triangular matrix takes the triangular solve in every form, a fixed pattern too
        L = sparse(LowerTriangular(S))
        @test isempty(failingforms(A -> mismatch(A \ sparse(B), Matrix(A) \ B; approx=true) === nothing, sparseforms(L)))
        # No form reaches LinearAlgebra's methods for any matrix, which give the same solution
        # from a dense copy, or by indexing every entry: of 500 columns, that is 2 MB
        N = spdiagm(-1 => fill(0.5, 499), 0 => fill(4.0, 500), 1 => fill(-0.5, 499))
        c = ones(500)
        for f in (A -> A \ c, A -> c' / A, A -> factorize(A), A -> det(A), A -> logabsdet(A), A -> lu(A; alg))
            @test isempty(failingforms(A -> (f(A); allocated_bytes(f, A) < 700_000), sparseforms(N)))
        end
        # an `UpperHessenberg` is copied from its stored entries, of which it keeps a zero, and
        # not one element at a time
        Z = sparse([1, 1, 2, 3], [1, 2, 2, 1], [1.0, 0, 2, 3], 3, 3)
        @test mismatch(sparse(UpperHessenberg(Z)), [1.0 0 0; 0 2 0; 0 0 0]) === nothing && nnz(sparse(UpperHessenberg(Z))) == 3
    end
end

@static if COMPREHENSIVE
@testset "sparse right-hand sides: types, wrappers and views" begin
    rng = MersenneTwister(708)
    n = 8
    A = sprand(rng, n, n, 0.4) + 3I
    D = Matrix(A)
    B = sprand(rng, n, 3, 0.4)
    b = sprand(rng, n, 0.4)
    for W in (LowerTriangular, UnitLowerTriangular, UpperTriangular, UnitUpperTriangular)
        @test mismatch(W(A) \ B, W(D) \ Matrix(B); approx=true) === nothing
        @test mismatch(W(A) \ b, W(D) \ Vector(b); approx=true) === nothing
        @test mismatch(W(A)' \ B, W(D)' \ Matrix(B); approx=true) === nothing
        @test mismatch(W(view(A, :, 1:n)) \ view(B, :, 2:3), W(D) \ Matrix(B)[:, 2:3]; approx=true) === nothing
        # right division by the triangle, its adjoint and its transpose
        C = sprand(rng, 2, n, 0.5)
        @test mismatch(C / W(A), Matrix(C) / W(D); approx=true) === nothing
        @test mismatch(C / W(A)', Matrix(C) / W(D)'; approx=true) === nothing
        @test mismatch(B' / transpose(W(A)), Matrix(B') / transpose(W(D)); approx=true) === nothing
        @test mismatch(view(C, :, 1:n) / W(A), Matrix(C) / W(D); approx=true) === nothing
    end
    for M in (A, tril(A), triu(A), sparse(Diagonal(A)))
        @test mismatch(M \ view(B, :, 2:3), Matrix(M) \ Matrix(B)[:, 2:3]; approx=true) === nothing
        @test mismatch(M \ view(B, :, 2), Matrix(M) \ Matrix(B)[:, 2]; approx=true) === nothing
        @test mismatch(M \ copy(B')', Matrix(M) \ Matrix(B); approx=true) === nothing
        @test mismatch(B' / M, Matrix(B') / Matrix(M); approx=true) === nothing
        @inferred M \ B
        @inferred M \ b
        @inferred M' \ B
    end
    # a view of any columns, and of a range of a vector
    @test mismatch(A \ view(B, :, [3, 1]), D \ Matrix(B)[:, [3, 1]]; approx=true) === nothing
    @test mismatch(view(A, :, collect(1:n)) \ view(b, 1:n), D \ Vector(b); approx=true) === nothing
    # a square view of a range of columns on the left
    V = view([A spzeros(n, 2)], :, 1:n)
    @test mismatch(V \ b, D \ Vector(b); approx=true) === nothing
    @test sparselu(V).p == sparselu(A).p
    @static if COMPREHENSIVE
        # a view of rows too, whatever its structure, and its adjoint
        L = tril(A)
        @test mismatch(view(L, 1:n, :) \ b, Matrix(L) \ Vector(b); approx=true) === nothing
        @test mismatch(view(L, 1:n, :)' \ B, Matrix(L)' \ Matrix(B); approx=true) === nothing
        @test factorize(view(L, 1:n, :)) isa LowerTriangular{Float64,SparseMatrixCSC{Float64,Int}}
    end
    # a stored zero in the other triangle leaves the matrix triangular
    Z = tril(A)
    Z[1, n] = 1.0
    nonzeros(Z)[end] = 0.0
    @test mismatch(Z \ b, Matrix(Z) \ Vector(b); approx=true) === nothing
    # a missing or zero diagonal is singular, as for a dense triangle, wherever it is
    S = sparse([1.0 0 0; 1 0 0; 1 1 1])
    @test_throws SingularException LowerTriangular(S) \ sparsevec([3], [1.0], 3)
    @test_throws SingularException LowerTriangular(dropzeros(S)) \ sparsevec([3], [1.0], 3)
    @test mismatch(UnitLowerTriangular(S) \ sparsevec([1], [1.0], 3), [1.0, -1, 0]) === nothing
    # element and index types
    Ai = sparse([2 0 0; 1 2 0; 0 1 2])
    @test mismatch(Ai \ sparsevec([1], [1], 3), [0.5, -0.25, 0.125]; Ti=Int) === nothing
    @test mismatch(UnitLowerTriangular(Ai) \ sparsevec([1], [1], 3), [1, -1, 1]; Ti=Int) === nothing
    A32 = SparseMatrixCSC{Float32,Int32}(A)
    X = A32 \ SparseMatrixCSC{Float32,Int32}(B)
    @test mismatch(X, Matrix(A32) \ Matrix{Float32}(B); approx=true, Ti=Int32) === nothing
    @test sparselu(A32) isa SparseLU{Float32,Int32}
    # an output of a wider eltype is solved for in its precision, as `\` solves
    F32 = sparselu(A32)
    b64 = collect(1.0:size(A, 1))
    @test ldiv!(zeros(size(A, 1)), F32, b64) == F32 \ b64
    # which `SparseLU` solves in that precision without converting its factors
    @test SparseArrays._ldivfactor(F32', Float64) === F32'
    # nor rounds a right-hand side of a wider eltype to its own, which would overflow
    @test all(isfinite, F32' \ (big"1e50" .* b64))
    # a right-hand side with no columns, through the blocked solve of the adjoint
    @test size(F32' \ spzeros(Float32, Int32, size(A, 1), 0)) == (size(A, 1), 0)
    @test mismatch(A \ SparseMatrixCSC{ComplexF64,Int32}(B), D \ Matrix(B); Tv=ComplexF64, Ti=Int, approx=true) === nothing
    # a Hermitian matrix takes the same path, definite or not, and so does a wrapper of a view
    H = A + A'
    @test mismatch(H \ B, Matrix(H) \ Matrix(B); approx=true) === nothing
    Hi = sparse([1.0 2 0; 2 1 1; 0 1 1]); hb = sparsevec([1, 3], [1.0, 2.0], 3)
    @test mismatch(Hi \ hb, Matrix(Hi) \ Vector(hb); approx=true) === nothing
    @test mismatch(Hermitian(view(Hi, :, 1:3)) \ hb, Matrix(Hi) \ Vector(hb); approx=true) === nothing
    # right division solves with the adjoints: that of a complex symmetric matrix, and that of a
    # transpose, stay lazy
    Y = sparse(ComplexF64[4 1im 0; 1im 4 1; 0 1 4])
    R = sparse(ComplexF64[1 0 2im; 0 3 0])
    @test mismatch(@inferred(R / Symmetric(Y)), Matrix(R) / Matrix(Y); approx=true) === nothing
    @test mismatch(@inferred(transpose(copy(transpose(R))) / Y), Matrix(R) / Matrix(Y); approx=true) === nothing
    @test mismatch(@inferred(R / transpose(Hermitian(Y))), Matrix(R) / transpose(Matrix(Hermitian(Y))); approx=true) === nothing
    # the factorization of a fixed-pattern matrix
    @test mismatch(SparseArrays.fixed(A) \ B, D \ Matrix(B); approx=true) === nothing
    # factors with more entries than the index type of the matrix counts throw, with `\`
    # as with `sparselu`
    arrow = sparse([1:15; fill(1, 14); 2:15], [1:15; 2:15; fill(1, 14)], [fill(4.0, 15); fill(1.0, 28)])
    A8 = SparseMatrixCSC{Float64,Int8}(blockdiag(arrow, arrow))
    @test_throws ArgumentError sparselu(A8)
    @test_throws ArgumentError A8 \ SparseVector{Float64,Int8}(sparsevec([2], [1.0], 30))
    # equal candidates: the pivots do not depend on the order of the search, pruned or not
    Teq = sparse([1.0 0 0 1 0 0 1 -1; 1 1 0 1 0 0 0 1; 0 0 1 -1 -1 1 0 0; 1 0 1 0 -1 0 1 1;
                  0 1 0 0 1 0 0 0; 0 0 -1 1 0 1 -1 0; -1 1 0 -1 1 0 2 0; 1 0 0 0 0 -1 1 1])
    @test sparselu(Teq; tol=1, ordering=:natural).p == sparselu(Teq; tol=1, ordering=:natural, prune=false).p
    # printing
    @test occursin("2 diagonal blocks", sprint(show, MIME"text/plain"(), sparselu(sparse([1.0 2; 0 3]))))
    @test propertynames(sparselu(A)) == (:L, :U, :p, :q)
    @static if COMPREHENSIVE
        # the adjoint and transpose of a view on the left, and a view on either side of `/`
        V = view(A, :, 1:n)
        @test mismatch(V' \ b, D' \ Vector(b); approx=true) === nothing
        @test mismatch(transpose(V) \ b, transpose(D) \ Vector(b); approx=true) === nothing
        @test mismatch(sparse(B') / V, Matrix(B') / D; approx=true) === nothing
        @test mismatch(view(sparse(B'), :, 1:n) / A, Matrix(B') / D; approx=true) === nothing
        # a complex symmetric matrix is solved as the matrix it stands for
        Ac = sparse(ComplexF64[4 1im 0; 1im 4 1; 0 1 4])
        @test mismatch(Symmetric(Ac) \ sparsevec([1], [1.0], 3), Matrix(Ac) \ [1.0, 0, 0]; approx=true) === nothing
        # an abstract eltype has no zero to start a sparse solution from: it is solved as with
        # a dense right-hand side
        @test UnitUpperTriangular(SparseMatrixCSC{Real}(sparse([1.0 2; 0 1]))) \ sparsevec([2], [1.0], 2) == [-2.0, 1.0]
        # a solution with more entries than its index type counts
        L8 = SparseMatrixCSC{Float64,Int8}(spdiagm(0 => ones(20), -1 => ones(19)))
        B8 = SparseMatrixCSC{Float64,Int8}(sparse(ones(Int, 9), 1:9, 1.0, 20, 9))
        @test_throws ArgumentError LowerTriangular(L8) \ B8
        # the same error on the route of a dense right-hand side, for a matrix with an Inf
        nonzeros(L8)[end] = Inf
        @test_throws ArgumentError LowerTriangular(L8) \ B8
        @test mismatch(sparselu(A) \ view(B, :, [3, 1]), D \ Matrix(B)[:, [3, 1]]; approx=true) === nothing
        @test mismatch(view(sparse(B'), :, [3, 1, 2, 4:n...]) / A, Matrix(B')[:, [3, 1, 2, 4:n...]] / D; approx=true) === nothing
    end
end
end


# ---- Orderings ----

@testset "sparselu: the keyword `ordering`" begin
    # an arrow pointing the wrong way fills in completely in its natural order; AMD and COLAMD
    # come with SuiteSparse.jl, and are tested there
    n = 40
    A = sparse([1:n; fill(1, n - 1); 2:n], [1:n; 2:n; fill(1, n - 1)], [fill(4.0, n); fill(1.0, 2n - 2)])
    @test nnz(sparselu(A; ordering=:natural).L) == n * (n + 1) ÷ 2
    @test_throws ArgumentError sparselu(A; ordering=:metis)
    # the error names the type of a value that is no ordering, and does not print a vector
    @test_throws r"got a Vector\{Int\d+\}: a permutation" lu(A; alg = SparseArrays.GenericSparseLU(), ordering = collect(1:n))
    # a function is not an ordering: the error says to wrap it in one
    @test_throws "got a function: wrap it in a `SparseArrays.ColumnOrdering`" sparselu(A; ordering = B -> reverse(1:size(B, 2)))
end

@testset "sparselu: orderings through the interface" begin
    n = 40
    A = sparse([1:n; fill(1, n - 1); 2:n], [1:n; 2:n; fill(1, n - 1)], [fill(4.0, n); fill(1.0, 2n - 2)])
    b = collect(1.0:n)
    for ord in (MockSymmetricOrdering(3n, true), MockSymmetricOrdering(missing, true), MockColumnOrdering())
        F = lu(A; alg = SparseArrays.GenericSparseLU(), ordering = ord)
        @test F.q == n:-1:1 && nnz(F.L) == 2n - 1 && F \ b ≈ Matrix(A) \ b
    end
    # an ordering that reports a failure, with `false` or still with `nothing`, keeps the
    # natural order, and `true` is no result
    @test sparselu(A; ordering = MockSymmetricOrdering(false, true)).q == 1:n
    @test sparselu(A; ordering = MockSymmetricOrdering(nothing, true)).q == 1:n
    @test_throws "must return an integer, `missing`, or `false` where the ordering failed, got `true`" sparselu(A; ordering = MockSymmetricOrdering(true, true))
    # the default orderings, those of SparseArrays itself where no package gives others, turn
    # the arrow around, and the column one moves a column that meets every other one
    @test nnz(sparselu(A).L) == nnz(sparselu(A; ordering = :amd).L) == 2n - 1
    @test nnz(sparselu(A; ordering = SparseArrays.MinimumDegreeOrdering()).L) == 2n - 1
    B = spdiagm(0 => fill(4.0, n), 1 => ones(n - 1))
    B[:, 1] .= 1.0
    F = sparselu(B; ordering = SparseArrays.ColumnMinimumDegreeOrdering())
    @test nnz(sparselu(B; ordering = :natural).L) == n * (n + 1) ÷ 2 && nnz(F.L) == 2n - 1 && F \ b ≈ Matrix(B) \ b
    # `:auto` leaves a block of fewer than 16 columns as it is, and an ordering that the
    # caller names is taken whatever the size, as by the factorizations of a whole matrix
    S = A[1:8, 1:8]
    @test sparselu(S).q == 1:8 && sparselu(S; ordering = MockColumnOrdering()).q == 8:-1:1
    @test_throws "must write a permutation" sparselu(A; ordering = MockSymmetricOrdering(3n, false))
    @test_throws "must return an integer" sparselu(A; ordering = MockSymmetricOrdering(1.5, true))
    @static if COMPREHENSIVE
        # an ordering without a method of `ordering_permute!` throws, rather than keep the natural order
        @test_throws MethodError sparselu(A; ordering = MockMethodlessOrdering())
        # an ordering of neither kind is refused, as the other factorizations refuse it,
        # rather than taken for the natural order
        @test_throws "a `SparseArrays.SymmetricOrdering` or a `SparseArrays.ColumnOrdering`, got a" sparselu(A; ordering = MockKindlessOrdering())
    end
end

@testset "ordering_permute!: a column ordering of a rectangular pattern" begin
    # a tall 5×3 pattern is ordered padded with two empty columns, which are dropped
    colptr, rowval = [1, 3, 4, 6], [1, 5, 2, 3, 4]
    perm = zeros(Int, 3)
    @test SparseArrays.ordering_permute!(perm, MockColumnOrdering(), copy(colptr), copy(rowval), 5) === missing
    padded = zeros(Int, 5)
    SparseArrays.ordering_permute!(padded, MockColumnOrdering(), [colptr; 6; 6], copy(rowval))
    @test perm == filter(<=(3), padded) == 3:-1:1
    # a wide 2×4 pattern is ordered as it is
    perm = zeros(Int, 4)
    @test SparseArrays.ordering_permute!(perm, MockColumnOrdering(), [1, 2, 3, 3, 4], [2, 1, 2], 2) === missing
    @test perm == 4:-1:1
end

@static if COMPREHENSIVE
@testset "sparselu: orderings of large blocks" begin
    rng = MersenneTwister(1990)
    for _ in 1:40
        n = rand(rng, 20:80)
        T = rand(rng, STD_ELTYPES)
        A = sprand(rng, T, n, n, 3 / n) + 4I
        D = Matrix(A)
        B = sprand(rng, T, n, 2, 0.1)
        for ordering in (:auto, :colamd, :amd, :natural), tol in (1.0, 0.1)
            F = sparselu(A; ordering, tol)
            @test isperm(F.p) && isperm(F.q)
            @test F.L * F.U ≈ A[F.p, F.q]
            @test mismatch(F \ B, D \ Matrix(B); approx=true) === nothing
        end
    end
end
end

@testset "lu with the columns in the order `q`" begin
    alg = SparseArrays.GenericSparseLU()
    # a block triangular matrix is factorized as one block, its columns in the order `q`
    A = sparse([4.0 1 0 0 2; 1 4 1 0 0; 0 1 4 0 1; 0 0 0 3 1; 0 0 0 0 5])
    q = [5, 2, 1, 4, 3]
    F = @inferred lu(A; alg, q)
    @test F isa SparseLU{Float64,Int} && F.q == q && getfield(F, :blockptr) == [1, 6]
    @test F.L * F.U ≈ A[F.p, F.q] && F \ (A * (1:5)) ≈ 1:5
    # the diagonal entry of `A` is the pivot of each column where it passes `tol`
    @test F.p == q
    P = sparse([0.01 1; 1 1])
    @test lu(P; alg, q = [1, 2]).p == [2, 1] && lu(P; alg, q = [1, 2], tol = 0.001).p == [1, 2]
    # `lu!` of a matrix with that pattern keeps the order and the one block, also where it
    # chooses another pivot
    A2 = copy(A)
    nonzeros(A2) .*= 2 .+ (1:nnz(A)) ./ 10
    @test lu!(F, A2) === F && F.q == q && F.p == q && F \ (A2 * (1:5)) ≈ 1:5
    A2[5, 5] = 0.01
    @test lu!(F, A2).q == q && F.p != q && getfield(F, :blockptr) == [1, 6] && F \ (A2 * (1:5)) ≈ 1:5
    # `q` is given in place of an ordering, and is checked before anything is factorized
    @test_throws "pass one of them" lu(A; alg, q, ordering = :natural)
    @test_throws "`q` must be a permutation of 1:5" lu(A; alg, q = [1, 2, 3, 4])
    @test_throws "`q` must be a permutation of 1:5" lu(A; alg, q = [0, 1, 2, 3, 4])
    @static if COMPREHENSIVE
        # it is the default `lu` of an eltype that no other solver takes, in the index type
        A32 = SparseMatrixCSC{BigFloat,Int32}(A)
        F32 = lu(A32; q = Int32.(q))
        @test F32 isa SparseLU{BigFloat,Int32} && F32.q == q && F32 \ (A * (1:5)) ≈ 1:5
        @test_throws "as a vector of integers" lu(A; alg, q = (5, 2, 1, 4, 3))
        # a structurally singular matrix fails as without `q`, though nothing matched its
        # columns to rows, and a numerically singular one at its zero pivot
        S = sparse([0.6 0.7 0.1; 0.2 0 0; 0.7 0 0])
        @test_throws SingularException(3) lu(S; alg, q = [3, 1, 2])
        G = lu(S; alg, q = [3, 1, 2], check = false)
        @test !issuccess(G) && G.q == [3, 1, 2]
        S = sparse([1.0 2 0; 2 4 0; 0 0 1])
        @test_throws SingularException(2) lu(S; alg, q = [3, 1, 2])
        # a column that stores a row twice throws, and an empty matrix has an empty order
        S = SparseMatrixCSC(2, 2, [1, 3, 4], [1, 1, 2], [1.0, 2, 3])
        @test_throws "stores row 1 twice" lu(S; alg, q = [2, 1])
        S = spzeros(0, 0)
        @test lu(S; alg, q = Int[]).q == Int[]
    end
end


# ---- Pivoting, blocks and singular matrices ----

@static if COMPREHENSIVE
@testset "sparselu: the default pivot tolerance of a block" begin
    # A block that a symmetric ordering takes keeps a diagonal pivot down to 0.001 of the
    # largest candidate only when its pattern is nearly symmetric, and down to 0.1 otherwise.
    # The tolerance bounds the entries of L by its inverse. A stored diagonal is the one
    # `btfperm` matches, so each block here starts with 0.01 on its diagonal and 1 below it.
    n = 20
    S = spdiagm(-1 => ones(n - 1), 0 => fill(0.01, n), 1 => ones(n - 1))
    C = spdiagm(-1 => ones(n - 1), 0 => fill(0.01, n)) + sparse([1], [n], [1.0], n, n)
    ord = MockSymmetricOrdering(missing, true)
    @test maximum(abs, nonzeros(sparselu(S; ordering = ord).L)) > 10
    @test maximum(abs, nonzeros(sparselu(C; ordering = ord).L)) <= 10
    @test maximum(abs, nonzeros(sparselu(C; ordering = ord, tol = 0.001).L)) > 10
end
end

@static if COMPREHENSIVE
@testset "sparselu: pivoting and singular matrices" begin
    # a zero on the matched diagonal forces a row exchange inside the block
    A = sparse([0.0 1 1; 1 0 1; 1 1 0])
    F = sparselu(A)
    @test F.L * F.U ≈ A[F.p, F.q] && F \ [1.0, 2, 3] ≈ Matrix(A) \ [1.0, 2, 3]
    # the diagonal is kept when it is within `tol` of the largest entry
    A = sparse([1.0 2; 3 1e-3])
    @test sparselu(sparse([1.0 0.5; 3 4])).p == [1, 2]
    @test sparselu(sparse([1.0 0.5; 3 4]); tol=1).p == [2, 1]
    @test_throws ArgumentError sparselu(A; tol=2)
    @test_throws DimensionMismatch sparselu(spzeros(3, 4))
    # a column that stores a row twice, which only the `SparseMatrixCSC` constructor makes, has
    # no one value for that entry, and throws before an ordering sees it; rows that are out of
    # order are fine
    twice = SparseMatrixCSC(3, 3, [1, 3, 5, 6], [2, 2, 1, 2, 3], [1.0, 2, 3, 4, 5])
    @test_throws ArgumentError sparselu(twice)
    unsorted = SparseMatrixCSC(3, 3, [1, 3, 5, 6], [2, 1, 1, 2, 3], [1.0, 2, 3, 4, 5])
    @test sparselu(unsorted) \ [1.0, 2, 3] ≈ [2.0 3 0; 1 4 0; 0 0 5] \ [1.0, 2, 3]
    # numerically singular with a full structural rank, and a stored zero pivot
    @test_throws SingularException sparselu(sparse([1.0 2; 2 4]))
    @test_throws SingularException sparselu(sparse([1, 2], [1, 2], [1.0, 0.0]))
    @test_throws SingularException sparse([1, 2], [1, 2], [1.0, 0.0]) \ sparsevec([1], [1.0], 2)
    # empty
    F = sparselu(spzeros(0, 0))
    @test size(F) == (0, 0) && F \ spzeros(0, 2) == spzeros(0, 2)
    @test_throws DimensionMismatch F \ spzeros(3, 2)
    @test_throws DimensionMismatch sparse(1.0I, 3, 3) \ spzeros(4, 2)
    @test_throws DimensionMismatch LowerTriangular(sparse(1.0I, 3, 3)) \ spzeros(4)
    @test_throws DimensionMismatch ldiv!(sparselu(sparse(1.0I, 3, 3)), ones(4))
    # a real right-hand side cannot hold a complex solution, as for a dense factorization, and
    # is left as it was
    Bre = [1.0 2; 0 1]
    @test_throws InexactError ldiv!(sparselu(sparse(ComplexF64[1 0; 0 im])), Bre)
    @test Bre == [1.0 2; 0 1]
    # a solve checks before it writes: the output of `ldiv!` with a singular factorization, and
    # that of the kernel with a right-hand side of another size, are left as they were
    S = sparse([1.0 2; 2 4])
    F = lu(S; alg = SparseArrays.GenericSparseLU(), check = false)
    X = fill(7.0, 2)
    @test_throws SingularException ldiv!(X, F, [1.0, 2.0])
    @test X == [7.0, 7.0]
    X = fill(7.0, 2, 3)
    @test_throws DimensionMismatch SparseArrays.sparse_ldiv!(X, sparselu(sparse([4.0 1; 1 4])), ones(2, 2), identity)
    @test all(==(7.0), X)
    # an output that is one of the index arrays of `F` is refused, as one that is its values
    # is: the solution in integers was written over the row permutation, and `F` solved
    # another system afterwards
    A = sparse([2.0 1 0; 0 2 0; 1 0 2])
    F = sparselu(A)
    b = A * [1, 2, 3]
    @test_throws ArgumentError ldiv!(F.p, F, b)
    @test_throws ArgumentError ldiv!(F', F.q)
    @test (F.p, F.q) == ([3, 1, 2], [3, 1, 2]) && F \ b == [1, 2, 3]
end
end

@static if COMPREHENSIVE
@testset "sparselu: permuted triangular matrices and runs of 1×1 blocks" begin
    rng = MersenneTwister(1992)
    for _ in 1:300
        n = rand(rng, 0:30)
        T = rand(rng, STD_ELTYPES)
        kind = rand(rng, 1:3)
        if kind == 1       # upper or lower triangular, scrambled
            A = (rand(rng, Bool) ? triu : tril)(sprand(rng, T, n, n, 0.3)) + 2I
        else               # triangular, irreducible, triangular: runs around a larger block
            h = n ÷ 2
            A = blockdiag(sparse(triu(sprand(rng, T, h, h, 0.4))) + 2I, sprand(rng, T, 5, 5, 0.6) + 3I,
                          sparse(triu(sprand(rng, T, 3, 3, 0.5))) + 2I)
            A[1:h, (h + 1):end] = sprand(rng, T, h, 8, 0.2)
        end
        n = size(A, 1)
        A = A[randperm(rng, n), randperm(rng, n)]
        D = Matrix(A)
        (n > 0 && cond(D) > 1e8) && continue
        F = sparselu(A)
        order = SparseArrays._triangularorder(A)
        kind == 1 && n > 0 && @test order !== nothing
        order === nothing || @test istriu(A[order[1], order[2]])
        @test F.L * F.U ≈ A[F.p, F.q]
        b = rand(rng, T, n)
        B = sprand(rng, T, n, 3, 0.3)
        @test F \ b ≈ D \ b
        @test mismatch(F \ B, D \ Matrix(B); approx=true) === nothing
        @test F \ Matrix(B) ≈ D \ Matrix(B)
    end
    # a stored zero on the diagonal of a permuted triangular matrix is singular
    Z = sparse([1, 1, 2], [1, 2, 2], [1.0, 2.0, 0.0])[[2, 1], :]
    @test_throws SingularException sparselu(Z)
    # exact, and another index type
    R = sparse(Rational{BigInt}[2 3 0; 0 1 5; 0 0 4])[[3, 1, 2], [2, 3, 1]]
    F = sparselu(R)
    @test F.L * F.U == R[F.p, F.q] && F \ Rational{BigInt}[1, 2, 3] == Matrix(R) \ [1, 2, 3]
    @test sparselu(SparseMatrixCSC{Float32,Int32}(R)) isa SparseLU{Float32,Int32}
    # a solve that reaches few entries of a permuted triangular matrix stores only those
    n = 200
    U = sparse([1:n; 1:(n - 1)], [1:n; 2:n], 1.0)[randperm(rng, n), :]
    F = sparselu(U)
    x = F \ sparsevec([F.p[3]], [1.0], n)
    @test nnz(x) == 3 && U * x ≈ sparsevec([F.p[3]], [1.0], n)
    # an exact zero of the solution is not stored, by substitution or by `sparselu`
    @test nnz(sparse([1.0 0; 1 1]) \ sparsevec([1.0, 1.0])) == 1
    @test nnz(sparse([4.0 0 0; 0 2 1; 0 3 2]) \ sparsevec([0.0, 1.0, 1.5])) == 1
    # a matrix that stores a NaN is solved as with a dense right-hand side
    L = sparse([1.0 0; NaN 1]); b = sparsevec([2], [1.0], 2)
    @test isequal(Vector(L \ b), [0.0, NaN]) && isequal(Vector(LowerTriangular(L) \ b), [0.0, NaN])
    # a matrix of rationals is factorized in floating point, as with a dense right-hand side:
    # exact elimination overflows `Rational{Int}` here; a triangle is solved exactly
    T1 = spdiagm(-1 => fill(-1, 7), 0 => fill(3, 8), 1 => fill(-1, 7)); E = sparse(I, 8, 8)
    Ar = Rational{Int}.(kron(E, T1) + kron(T1, E) + spdiagm(1 => fill(1, 63)))
    @test (Ar \ sparsevec([1], [1//1], 64))::SparseVector{Float64} ≈ Float64.(Matrix(Ar)) \ [1; zeros(63)]
    @test (tril(Ar) \ sparsevec([1], [1//1], 64))::SparseVector{Rational{Int}} == Matrix(tril(Ar)) \ [1//1; zeros(Int, 63)]
end
end


# ---- Refactorization ----

@testset "lu! and copy of a SparseLU" begin
    alg = SparseArrays.GenericSparseLU()
    A = reducible(Float64)
    n = size(A, 1)
    b = collect(1.0:n)
    F = lu(A; alg)
    G = copy(F)
    values = nonzeros(F.L)
    # a matrix with the pattern of `A` keeps the block form, the order of the columns, the
    # pivots and the arrays of the factors: only their values are computed
    B = copy(A)
    nonzeros(B) .*= 1 .+ (1:nnz(B)) ./ 100
    @test @inferred(lu!(F, B)) === F
    @test nonzeros(F.L) === values && F.p == G.p && F.q == G.q
    @test F.L * F.U ≈ B[F.p, F.q] && F \ b ≈ Matrix(B) \ b
    # the copy shares the arrays that `lu!` only reads, and is still the factorization of `A`
    @test rowvals(G.L) === rowvals(F.L) && G \ b ≈ Matrix(A) \ b
    # a pivot that fails the pivot test is chosen again
    small = sparse([4.0 1; 1 4])
    P = lu(small; alg)
    @test lu!(P, sparse([1.0 1; 4 4.5])).p == [1, 2]
    @test lu!(P, sparse([0.1 1; 4 4.5])).p == [2, 1] && P \ [1.1, 8.5] ≈ [1, 1]
    # a matrix of another pattern is ordered and factorized anew, one of another size is refused
    C = sparse(B')
    @test lu!(F, C) === F && F.L * F.U ≈ C[F.p, F.q] && F \ b ≈ Matrix(C) \ b
    @test_throws DimensionMismatch lu!(F, C[1:3, 1:3])
    # a singular matrix throws, and leaves the factorization that `check = false` returns
    S = copy(C)
    nonzeros(S)[nzrange(S, 2)] .= 0
    @test_throws SingularException lu!(F, S)
    @test !issuccess(F) && det(F) == 0
    @test_throws SingularException F \ b
    @test lu!(F, S; check = false) === F && !issuccess(F)
    @test issuccess(lu!(F, C)) && F \ b ≈ Matrix(C) \ b
    @static if COMPREHENSIVE
        # what is refused is refused before `F` changes: an entry that does not convert, a
        # keyword, and a structurally singular matrix
        @test_throws InexactError lu!(F, im * C)
        @test_throws "`reuse_symbolic` of `lu!`, not `control`" lu!(F, C; control = zeros(20))
        @test_throws ArgumentError lu!(F, C; tol = 2)
        @test_throws ArgumentError lu!(F, C; q = n:-1:1, ordering = :natural)
        @test_throws SingularException lu!(F, spzeros(n, n))
        # an ordering that `lu` refuses, a function among them, and a matrix in which a
        # column stores a row twice, are refused as `lu` refuses them
        @test_throws "got a function: wrap it in a `SparseArrays.ColumnOrdering`" lu!(F, C; ordering = M -> 1:size(M, 2))
        rows = copy(rowvals(C))
        rows[2] = rows[1]
        @test_throws "whose column 1 stores row $(rows[1]) twice" lu!(F, SparseMatrixCSC(n, n, SparseArrays.getcolptr(C), rows, nonzeros(C)))
        @test F \ b ≈ Matrix(C) \ b
        # `F` keeps its types: a matrix of other ones is converted
        @test lu!(F, SparseMatrixCSC{BigFloat,Int32}(C)) isa SparseLU{Float64,Int} && F \ b ≈ Matrix(C) \ b
        # the tolerance and the ordering of the call are those of the later ones, and a
        # named ordering, like `reuse_symbolic = false`, orders the matrix anew
        @test lu!(P, sparse([1.0 1; 4 4.5]); tol = 1).p == [2, 1]
        @test lu!(P, sparse([4.0 1; 3.9 4])).p == [1, 2] && lu!(P, sparse([4.0 1; 4.1 4])).p == [2, 1]
        @test lu!(P, sparse([0.5 1; 4 4]); tol = 0.1, reuse_symbolic = false).p == [1, 2]
        @test lu!(P, sparse([0.5 1; 4 4]); ordering = :natural).p == [1, 2]
        # an order of the columns is that of the factorization, and of the later ones of a
        # matrix with that pattern
        @test lu!(F, C; q = n:-1:1).q == n:-1:1 && F \ b ≈ Matrix(C) \ b
        @test lu!(F, sparse(B')).q == n:-1:1 && lu!(F, C; reuse_symbolic = false).q != n:-1:1
        # a factorization of a structurally singular matrix fails whatever its pivots round to
        unmatched = sparse([1.0 2 0; 3 4 0; 0 0 0])
        Z = lu(unmatched; alg, check = false)
        @test_throws SingularException(3) lu!(Z, sparse([4.0 3 0; 2 1 0; 0 0 0]))
        @test !issuccess(lu!(Z, sparse([4.0 3 0; 2 1 0; 0 0 0]); check = false))
        # arithmetic that throws while the factors are overwritten leaves a factorization
        # that says so, and that `lu!` can use again
        R = sparse(Rational{Int8}[4 1 0; 1 4 1; 0 1 4])
        Q = lu(R; alg)
        @test_throws OverflowError lu!(Q, sparse(Rational{Int8}[100 1 0; 1 100 1; 0 1 100]))
        @test !issuccess(Q) && !issuccess(Q; allowsingular = true)
        @test_throws "holds no factorization" Q \ [1, 2, 3]
        @test_throws "holds no factorization" det(Q)
        @test lu!(Q, R) \ Rational{Int8}[5, 6, 5] == [1, 1, 1]
        # An arrow with its dense row and column last has no fill while its pivots are on the
        # diagonal. Where each is far smaller than the one before, every pivot is the row
        # that the last one filled, and U fills. `lu!` then gives up the order of the columns,
        # for the one that `lu` finds, unless the caller named that order.
        m = 12
        arrow = sparse([1:m; fill(m, m - 1); 1:(m - 1)], [1:m; 1:(m - 1); fill(m, m - 1)], [fill(4.0, m); fill(1.0, 2m - 2)])
        weak = copy(arrow)
        nonzeros(weak)[1:2:(2m - 3)] .= 10.0 .^ (-3:-2:(-2m + 1))
        H = lu(arrow; alg)
        @test !SparseArrays.lu_repivot!(H, weak, 1, [0.1], true) && nnz(H.U) == 2m - 1
        @test lu!(H, weak) === H && H.L * H.U ≈ weak[H.p, H.q]
        H = lu(arrow; alg, ordering = :natural)
        @test nnz(lu!(H, weak).U) > m^2 ÷ 3 && H.L * H.U ≈ weak[H.p, H.q]
    end
end


# ---- The work that is done ----

@testset "sparse solves cost their reach" begin
    # a unit lower bidiagonal matrix and a right-hand side near the end: two columns apply
    for n in (20, 200)
        S = opcount_sparse(sparse([1:n; 2:n], [1:n; 1:(n - 1)], 1.0))
        b = opcount_sparse(sparsevec([n - 1], [1.0], n))
        @test mulcount(() -> UnitLowerTriangular(S) \ b) == 1
        @test mulcount(() -> LowerTriangular(S) \ b) == 1
    end
    # independent 2×2 blocks: the solve touches the block of the right-hand side only
    for nblocks in (10, 100)
        n = 2nblocks
        S = opcount_sparse(blockdiag(fill(sparse([4.0 1; 1 3]), nblocks)...))
        F = sparselu(S)
        b = opcount_sparse(sparsevec([5], [1.0], n))
        @test mulcount(() -> F \ b) <= 2
        @test nnz(F \ b) == 2
    end
end

@static if COMPREHENSIVE
@testset "sparse solves: paths taken for speed" begin
    # the strict triangle comes from the column pointers when every diagonal is at the edge
    L = sparse([1:5; 2:5], [1:5; 1:4], [fill(2.0, 5); fill(-1.0, 4)])
    @test SparseArrays._diagonalatedge(L, true) && !SparseArrays._diagonalatedge(copy(L'), true)
    @test SparseArrays._diagonalatedge(copy(L'), false)
    # a column of 60 entries, here in runs of at most 9, is sorted by merging runs rather than
    # by insertion, through the second halves of its buffers
    A = sparse(ones(60, 60) + 60I)
    scrambled = mod1.(7 .* (1:60), 60)
    F = sparselu(A; ordering = MockGivenOrdering(scrambled))
    @test F.q == scrambled && F.L * F.U ≈ A[F.p, F.q]
    rows = [scrambled; zeros(Int, 60)]
    vals = Float64.(rows)
    SparseArrays.sortcolumn!(rows, vals, 60)
    @test rows[1:60] == 1:60 == vals[1:60]
    @test_throws BoundsError SparseArrays.sortcolumn!(scrambled, vals, 60)
    # a solve that reaches 2 of 200 rows sorts them without a dense work vector
    S = blockdiag(fill(sparse([4.0 1; 2 3]), 100)...)
    b = sparsevec([5, 6], [1.0, 2.0], 200)
    @test mismatch(sparselu(S) \ b, Matrix(S) \ Vector(b); approx=true) === nothing
    # `F \ B` for a sparse `B` takes the sparse solve of `SparseLU`, not that of any factorization
    @test which(SparseArrays.sparse_ldiv, Tuple{SparseLU{Float64,Int},SparseMatrixCSC{Float64,Int},typeof(identity)}).sig <:
        Tuple{Any,SparseLU,Any,Any}
end
end

@static if COMPREHENSIVE
@testset "sparselu: pruning changes the work, not the factors" begin
    # exact arithmetic, so that the order of the updates cannot show
    rng = MersenneTwister(1993)
    for _ in 1:30
        n = rand(rng, 30:60)
        P = sprand(rng, n, n, 3 / n) + I
        A = SparseMatrixCSC(n, n, copy(getcolptr(P)), copy(rowvals(P)),
                            Rational{BigInt}.(rand(rng, 1:9, nnz(P))))
        F = try
            sparselu(A)
        catch err
            err isa SingularException || rethrow()
            continue
        end
        G = sparselu(A; prune=false)
        @test F.L == G.L && F.U == G.U && F.p == G.p && F.q == G.q
        @test F.L * F.U == A[F.p, F.q]
        b = SparseVector(n, [1, n], Rational{BigInt}[1, 2])
        # `sparselu` works in the eltype of the matrix, so its solution is exact
        x = F \ b
        @test x isa SparseVector{Rational{BigInt},Int} && A * x == b
    end
    # a symmetric pattern is where pruning applies: every column is pruned by its first
    # off-diagonal pivot
    A = sparse(SymTridiagonal(fill(4.0, 50), fill(1.0, 49))) + sparse([1, 50], [50, 1], 1.0)
    @test sparselu(A).L ≈ sparselu(A; prune=false).L
    @test sparselu(A) \ ones(50) ≈ Matrix(A) \ ones(50)
end
end
end # module SparseLUTests
