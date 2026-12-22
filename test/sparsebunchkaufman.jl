# This file is a part of Julia. License is MIT: https://julialang.org/license

module SparseBunchKaufmanTests

using Test
using SparseArrays
using SparseArrays: GenericSparseBunchKaufman, SparseBunchKaufman
using LinearAlgebra
include("testhelpers.jl")
# the tests that a package runs on its own solver, which define a module
isdefined(Main, :SolverInterfaceTests) ||
    Base.include(Main, joinpath(@__DIR__, "SolverInterfaceTests.jl"))
using Main.SolverInterfaceTests

# An indefinite matrix whose first diagonal entries are zero, so that the first pivots are
# of order 2 or leave the diagonal: Hermitian, with an imaginary part that is not symmetric,
# or complex symmetric, with one that is. It is nonsingular and well conditioned.
function indefinite(::Type{T}, hermitian::Bool) where {T}
    re = [0 2 0 1 0; 2 0 3 0 0; 0 3 0 1 2; 1 0 1 5 0; 0 0 2 0 -4]
    T <: Complex || return convert(Matrix{T}, re)
    im = [0 1 0 2 0; 1 0 1 0 0; 0 1 0 1 1; 2 0 1 0 0; 0 0 1 0 0]
    return convert(Matrix{T}, complex.(re, hermitian ? im - 2 * tril(im) : im + Diagonal(1:5)))
end

@testset "bunchkaufman of a sparse matrix" begin
    D = indefinite(Float64, true)
    A = sparse(D)
    F = @inferred bunchkaufman(Symmetric(A, :L))
    @test F isa SparseBunchKaufman{Float64,Int} && issuccess(F) && F.uplo == 'L'
    L = F.L
    @test L isa SparseMatrixCSC{Float64,Int} && istril(L) && all(isone, diag(L))
    @test F.D isa Tridiagonal{Float64} && any(!iszero, F.D.dl)
    @test L * F.D * L' ≈ D[F.p, F.p] && F.P' * L * F.D * L' * F.P ≈ D
    b = [1.0, 2, 3, 4, 5]
    @test F \ b ≈ D \ b
    @test det(F) ≈ det(D) && inertia(F) == (3, 2, 0)
    # the upper form, for a wrapper that names the upper triangle, as the default one does
    U = @inferred bunchkaufman(Symmetric(A))
    @test U.uplo == 'U' && istriu(U.U) && all(isone, diag(U.U))
    @test U.U * U.D * U.U' ≈ D[U.p, U.p] && U.P' * U.U * U.D * U.U' * U.P ≈ D && U \ b ≈ D \ b
    # the hook checks the size of the output as well as that of the right-hand side
    @test_throws DimensionMismatch SparseArrays.sparse_ldiv!(zeros(2), F, ones(5), identity)
    @static if COMPREHENSIVE
        # the wrapper names the one triangle that is read, and a matrix that is not wrapped
        # is checked to be Hermitian, and gives the lower form
        @test bunchkaufman(Hermitian(tril(A), :L)).D == F.D == bunchkaufman(A).D && bunchkaufman(A).uplo == 'L'
        @test_throws "not symmetric or Hermitian" bunchkaufman(triu(A))
        # the upper form is the lower one in the reverse order, and what the dense one gives
        R = bunchkaufman(Symmetric(D, :U))
        @test bunchkaufman(Symmetric(triu(A), :U)).D == U.D == reverse(reverse(F.D; dims = 1); dims = 2) && U.p == reverse(F.p)
        @test U.U == reverse(reverse(L; dims = 1); dims = 2) && U.U isa SparseMatrixCSC{Float64,Int}
        @test det(U) ≈ det(R) && inertia(U) == inertia(R) && all(logabsdet(U) .≈ logabsdet(R))
        d, u, p = U
        rd, ru, rp = R
        @test d == U.D && u == U.U && p == U.p && istriu(u) && istriu(ru)
        @test_throws "requested L" U.L
        @test occursin("U factor", show_plain(U)) && occursin("U factor", show_plain(R))
        C = copy(U)
        @test C.uplo == 'U' && C \ b == U \ b && getfield(C, :lower) !== getfield(U, :lower)
        d, l, p = F
        @test d == F.D && l == L && p == F.p
        @test_throws "requested U" F.U
        @test occursin("L factor", show_plain(F))
        @test all(logabsdet(F) .≈ logabsdet(D))
        # rook pivoting, a given order, the natural one and the threshold of the dense test
        for G in (bunchkaufman(Symmetric(A, :L), true), bunchkaufman(Symmetric(A, :L); perm = [5, 1, 4, 2, 3]),
                  bunchkaufman(Symmetric(A, :L); ordering = :natural), bunchkaufman(Symmetric(A, :L); tol = 0.64))
            @test G.L * G.D * G.L' ≈ D[G.p, G.p] && G \ b ≈ D \ b
        end
        # in the natural order and with the threshold of the dense factorization, where no
        # pivot leaves the diagonal, the factorization is the dense one
        M = D + Diagonal([9.0, -9, 9, -9, 9])
        N = bunchkaufman(Symmetric(sparse(M), :L); ordering = :natural, tol = (1 + sqrt(17)) / 8)
        R = bunchkaufman(Symmetric(M, :L))
        @test N.p == R.p && N.D ≈ R.D && N.L ≈ R.L
        # A row with a zero diagonal waits for a neighbour, the first one in the order, so
        # that the test does not take its largest neighbour out of the order: both pivots
        # then stay on the diagonal. The natural order and a given one are kept as they are.
        K = sparse([0.0 1 2; 1 4 0; 2 0 4])
        @test bunchkaufman(Symmetric(K, :L)).p == [2, 1, 3] && isdiag(bunchkaufman(Symmetric(K, :L)).D)
        @test bunchkaufman(Symmetric(K, :L); ordering = :natural).p == bunchkaufman(Symmetric(K, :L); perm = 1:3).p == [3, 1, 2]
        @test_throws "takes the keywords `check`, `tol`, `perm` and `ordering`" bunchkaufman(Symmetric(A); shift = 0.1)
        @test_throws "pivot threshold" bunchkaufman(Symmetric(A); tol = 1)
        # `perm` and `ordering` reach the order that the factorizations share: one of the
        # two, and an ordering for a matrix of 16 columns or more, here one that reverses
        # them. The default ordering is AMD where SuiteSparse.jl is loaded.
        @test_throws "pass one of them" bunchkaufman(Symmetric(A); perm = [5, 1, 4, 2, 3], ordering = :natural)
        W = spdiagm(0 => [isodd(i) ? 3.0 : -3.0 for i in 1:20], -1 => ones(19))
        @test bunchkaufman(Symmetric(W, :L); ordering = MockSymmetricOrdering(missing, true)).p == 20:-1:1
        # a chain with an entry off it and two on its diagonal, which is otherwise zero
        Z = sparse([2:20; 7; 20; 15], [1:19; 7; 20; 3], [1.0:19; 3.0; -2.0; 1.5], 20, 20)
        G = bunchkaufman(Symmetric(Z, :L))
        @test G.L * G.D * G.L' ≈ Matrix(Symmetric(Z, :L))[G.p, G.p] && isperm(G.p)
        @test G \ collect(1.0:20) ≈ Matrix(Symmetric(Z, :L)) \ collect(1.0:20)
        # a column of zeros has no pivot: an error that names its row, or a failed factorization
        S = copy(A)
        S[:, 3] .= 0; S[3, :] .= 0
        @test_throws SingularException(3) bunchkaufman(Symmetric(S))
        G = bunchkaufman(Symmetric(S, :L); check = false)
        @test !issuccess(G) && iszero(det(G)) && logabsdet(G)[1] == -Inf
        @test G.L * G.D * G.L' ≈ Matrix(S)[G.p, G.p]
        @test_throws SingularException(3) G \ b
        @test occursin("Failed factorization", show_plain(G))
        # integers are factorized in rationals, exactly, and `Int32` indices are kept
        I32 = SparseMatrixCSC{Int,Int32}(sparse(indefinite(Int, true)))
        Q = @inferred bunchkaufman(Symmetric(I32))
        @test Q isa SparseBunchKaufman{Rational{BigInt},Int32}
        @test Q.U * Q.D * Q.U' == D[Q.p, Q.p] && det(Q) == 76
        @test Q \ [1, 2, 3, 4, 5] == Rational{BigInt}.(D) \ [1, 2, 3, 4, 5]
        # an eltype that the factorization does not take keeps LinearAlgebra's method for a
        # dense copy
        @test bunchkaufman(Symmetric(SparseMatrixCSC{Real,Int}(A))) isa BunchKaufman{Float64,Matrix{Float64}}
        # any concrete eltype with the arithmetic is factorized in its own, which the dense
        # method does not take
        X = bunchkaufman(Symmetric(sparse(DualNumber.(D))))
        @test X isa SparseBunchKaufman{DualNumber,Int} && X \ DualNumber.(b) ≈ D \ b
    end
end

@static if COMPREHENSIVE
@testset "bunchkaufman of a complex sparse matrix, $T" for T in (ComplexF64, Complex{BigFloat})
    b = T[1, 2im, 3, 4, 5 - im]
    # Hermitian, in the lower form, and the complex symmetric form with transposes, in the
    # upper one
    H = indefinite(T, true)
    F = @inferred bunchkaufman(Hermitian(sparse(H), :L))
    @test F isa SparseBunchKaufman{T,Int} && ishermitian(F) && !issymmetric(F)
    @test F.L * F.D * F.L' ≈ H[F.p, F.p] && ishermitian(F.D)
    S = indefinite(T, false)
    G = @inferred bunchkaufman(Symmetric(sparse(S)), true)
    @test issymmetric(G) && !ishermitian(G)
    @test G.U * G.D * transpose(G.U) ≈ S[G.p, G.p] && issymmetric(G.D)
    for (K, M) in ((F, H), (G, S))
        @test K \ b ≈ M \ b && K' \ b ≈ M' \ b && transpose(K) \ b ≈ transpose(M) \ b
        @test det(K) ≈ det(M) && all(logabsdet(K) .≈ logabsdet(M))
    end
    @test inertia(F) == inertia(bunchkaufman(Hermitian(H))) && inertia(G) == (nothing, nothing, 0)
end

@testset "the tests of the interface that a solver's package runs" begin
    test_solver(GenericSparseBunchKaufman(), bunchkaufman; default=true)
    test_solver(GenericSparseBunchKaufman(), bunchkaufman; eltype=Complex{BigFloat}, indtype=Int32, default=true)
    test_solver(GenericSparseBunchKaufman(), bunchkaufman; eltype=Float32, default=true)
end
end

end # module
