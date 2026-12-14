# This file is a part of Julia. License is MIT: https://julialang.org/license

module CHOLMODTests
using Test

using SparseArrays.CHOLMOD
using Serialization
using LinearAlgebra:
    I, cholesky, cholesky!, det, diag, eigmax, ishermitian, isposdef, issuccess,
    issymmetric, ldiv!, ldlt, ldlt!, logdet, norm, opnorm, Diagonal, Hermitian, Symmetric,
    PosDefException, ZeroPivotException, RowMaximum
using SparseArrays
using SparseArrays: getcolptr
using SparseArrays.LibSuiteSparse
include("../testhelpers.jl")

# CHOLMOD tests
Ti, Tv = only(core_itypes), Float64

@testset "based on deps/SuiteSparse-4.0.2/CHOLMOD/Demo/ index type $Ti" begin

# chm_rdsp(joinpath(Sys.BINDIR, "../../deps/SuiteSparse-4.0.2/CHOLMOD/Demo/Matrix/bcsstk01.tri"))
# because the file may not exist in binary distributions and when a system suitesparse library
# is used

## Result from C program
## ---------------------------------- cholmod_demo:
## norm (A,inf) = 3.57095e+09
## norm (A,1)   = 3.57095e+09
## CHOLMOD sparse:  A:  48-by-48, nz 224, upper.  OK
## CHOLMOD dense:   B:  48-by-1,   OK
## bnorm 1.97917
## Analyze: flop 6009 lnz 489
## Factorizing A
## CHOLMOD factor:  L:  48-by-48  simplicial, LDL'. nzmax 489.  nz 489  OK
## Ordering: AMD     fl/lnz       12.3  lnz/anz        2.2
## ints in L: 782, doubles in L: 489
## factor flops 6009 nnz(L)             489 (w/no amalgamation)
## nnz(A*A'):             224
## flops / nnz(L):      12.3
## nnz(L) / nnz(A):      2.2
## analyze cputime:        0.0000
## factor  cputime:         0.0000 mflop:      0.0
## solve   cputime:         0.0000 mflop:      0.0
## overall cputime:         0.0000 mflop:      0.0
## peak memory usage:            0 (MB)
## residual  2.5e-19 (|Ax-b|/(|A||x|+|b|))
## residual  1.3e-19 (|Ax-b|/(|A||x|+|b|)) after iterative refinement
## rcond     9.5e-06

    n = 48
    A = CHOLMOD.Sparse(n, n,
        Ti[0,1,2,3,6,9,12,15,18,20,25,30,34,36,39,43,47,52,58,
        62,67,71,77,84,90,93,95,98,103,106,110,115,119,123,130,136,142,146,150,155,
        161,167,174,182,189,197,207,215,224], # zero-based column pointers
        Ti[0,1,2,1,2,3,0,2,4,0,1,5,0,4,6,1,3,7,2,8,1,3,7,8,9,
        0,4,6,8,10,5,6,7,11,6,12,7,11,13,8,10,13,14,9,13,14,15,8,10,12,14,16,7,11,
        12,13,16,17,0,12,16,18,1,5,13,15,19,2,4,14,20,3,13,15,19,20,21,2,4,12,16,18,
        20,22,1,5,17,18,19,23,0,5,24,1,25,2,3,26,2,3,25,26,27,4,24,28,0,5,24,29,6,
        11,24,28,30,7,25,27,31,8,9,26,32,8,9,25,27,31,32,33,10,24,28,30,32,34,6,11,
        29,30,31,35,12,17,30,36,13,31,35,37,14,15,32,34,38,14,15,33,37,38,39,16,32,
        34,36,38,40,12,17,31,35,36,37,41,12,16,17,18,23,36,40,42,13,14,15,19,37,39,
        43,13,14,15,20,21,38,43,44,13,14,15,20,21,37,39,43,44,45,12,16,17,22,36,40,
        42,46,12,16,17,18,23,41,42,46,47],
        Tv[2.83226851852e6,1.63544753086e6,1.72436728395e6,-2.0e6,-2.08333333333e6,
        1.00333333333e9,1.0e6,-2.77777777778e6,1.0675e9,2.08333333333e6,
        5.55555555555e6,1.53533333333e9,-3333.33333333,-1.0e6,2.83226851852e6,
        -6666.66666667,2.0e6,1.63544753086e6,-1.68e6,1.72436728395e6,-2.0e6,4.0e8,
        2.0e6,-2.08333333333e6,1.00333333333e9,1.0e6,2.0e8,-1.0e6,-2.77777777778e6,
        1.0675e9,-2.0e6,2.08333333333e6,5.55555555555e6,1.53533333333e9,-2.8e6,
        2.8360994695e6,-30864.1975309,-5.55555555555e6,1.76741074446e6,
        -15432.0987654,2.77777777778e6,517922.131816,3.89003806848e6,
        -3.33333333333e6,4.29857058902e6,-2.6349902747e6,1.97572063531e9,
        -2.77777777778e6,3.33333333333e8,-2.14928529451e6,2.77777777778e6,
        1.52734651547e9,5.55555555555e6,6.66666666667e8,2.35916180402e6,
        -5.55555555555e6,-1.09779731332e8,1.56411143711e9,-2.8e6,-3333.33333333,
        1.0e6,2.83226851852e6,-30864.1975309,-5.55555555555e6,-6666.66666667,
        -2.0e6,1.63544753086e6,-15432.0987654,2.77777777778e6,-1.68e6,
        1.72436728395e6,-3.33333333333e6,2.0e6,4.0e8,-2.0e6,-2.08333333333e6,
        1.00333333333e9,-2.77777777778e6,3.33333333333e8,-1.0e6,2.0e8,1.0e6,
        2.77777777778e6,1.0675e9,5.55555555555e6,6.66666666667e8,-2.0e6,
        2.08333333333e6,-5.55555555555e6,1.53533333333e9,-28935.1851852,
        -2.08333333333e6,60879.6296296,-1.59791666667e6,3.37291666667e6,
        -28935.1851852,2.08333333333e6,2.41171296296e6,-2.08333333333e6,
        1.0e8,-2.5e6,-416666.666667,1.5e9,-833333.333333,1.25e6,5.01833333333e8,
        2.08333333333e6,1.0e8,416666.666667,5.025e8,-28935.1851852,
        -2.08333333333e6,-4166.66666667,-1.25e6,3.98587962963e6,-1.59791666667e6,
        -8333.33333333,2.5e6,3.41149691358e6,-28935.1851852,2.08333333333e6,
        -2.355e6,2.43100308642e6,-2.08333333333e6,1.0e8,-2.5e6,5.0e8,2.5e6,
        -416666.666667,1.50416666667e9,-833333.333333,1.25e6,2.5e8,-1.25e6,
        -3.47222222222e6,1.33516666667e9,2.08333333333e6,1.0e8,-2.5e6,
        416666.666667,6.94444444444e6,2.16916666667e9,-28935.1851852,
        -2.08333333333e6,-3.925e6,3.98587962963e6,-1.59791666667e6,
        -38580.2469136,-6.94444444444e6,3.41149691358e6,-28935.1851852,
        2.08333333333e6,-19290.1234568,3.47222222222e6,2.43100308642e6,
        -2.08333333333e6,1.0e8,-4.16666666667e6,2.5e6,-416666.666667,
        1.50416666667e9,-833333.333333,-3.47222222222e6,4.16666666667e8,
        -1.25e6,3.47222222222e6,1.33516666667e9,2.08333333333e6,1.0e8,
        6.94444444445e6,8.33333333333e8,416666.666667,-6.94444444445e6,
        2.16916666667e9,-3830.95098171,1.14928529451e6,-275828.470683,
        -28935.1851852,-2.08333333333e6,-4166.66666667,1.25e6,64710.5806113,
        -131963.213599,-517922.131816,-2.29857058902e6,-1.59791666667e6,
        -8333.33333333,-2.5e6,3.50487988027e6,-517922.131816,-2.16567078453e6,
        551656.941366,-28935.1851852,2.08333333333e6,-2.355e6,517922.131816,
        4.57738374749e6,2.29857058902e6,-551656.941367,4.8619365099e8,
        -2.08333333333e6,1.0e8,2.5e6,5.0e8,-4.79857058902e6,134990.2747,
        2.47238730198e9,-1.14928529451e6,2.29724661236e8,-5.57173510779e7,
        -833333.333333,-1.25e6,2.5e8,2.39928529451e6,9.61679848804e8,275828.470683,
        -5.57173510779e7,1.09411960038e7,2.08333333333e6,1.0e8,-2.5e6,
        140838.195984,-1.09779731332e8,5.31278103775e8], 1)
    @test CHOLMOD.norm_sparse(A, 0) ≈ 3.570948074697437e9
    @test CHOLMOD.norm_sparse(A, 1) ≈ 3.570948074697437e9
    @test_throws ArgumentError CHOLMOD.norm_sparse(A, 2)
    @test CHOLMOD.isvalid(A)

    x = fill(Tv(1.), n)
    b = A*x

    chma = ldlt(A)                      # LDL' form
    @test CHOLMOD.isvalid(chma)
    @test unsafe_load(pointer(chma)).is_ll == 0    # check that it is in fact an LDLt
    @test chma\b ≈ x
    @test nnz(ldlt(A, perm=1:size(A,1))) > nnz(chma)
    @test size(chma) == size(A)
    chmal = CHOLMOD.FactorComponent(chma, :L)
    @test size(chmal) == size(A)
    @test size(chmal, 1) == size(A, 1)

    chma = cholesky(A)                      # LL' form
    @test CHOLMOD.isvalid(chma)
    @test unsafe_load(pointer(chma)).is_ll == 1    # check that it is in fact an LLt
    @test chma\b ≈ x
    x2 = zero(x)
    @inferred ldiv!(x2, chma, b)
    @test x2 ≈ x
    @test nnz(chma) == 489
    @test nnz(cholesky(A, perm=1:size(A,1))) > nnz(chma)
    @test size(chma) == size(A)
    chmal = CHOLMOD.FactorComponent(chma, :L)
    @test size(chmal) == size(A)
    @test size(chmal, 1) == size(A, 1)

    @testset "factor and component solves with views (#496, #120)" begin
        F = cholesky(A)
        @static if COMPREHENSIVE
        B = Matrix{Tv}(hcat(b, 2b, 3b))
        Bt = Matrix(transpose(B[:, 2:3]))
        # complex right-hand sides for the real factor (#120), which LinearAlgebra handles
        # for `Vector` and `Matrix` but not for views or adjoint/transpose wrappers of them
        Z = complex.(B, 2B)
        Zt = Matrix(transpose(Z[:, 2:3]))
        # the right-hand side is converted the same way for every component, so one of
        # them, and `F.UP` as its adjoint, stands for all
        for sym in (:PtL,)
            C = getproperty(F, sym)
            ref = C \ Vector(b)
            @test C \ view(B, :, 1) ≈ ref
            @test C \ view(B, :, 2) ≈ 2ref
            @test C \ view(B, 1:n, 1) ≈ ref
            @test C \ view(B, :, 2:3) ≈ hcat(2ref, 3ref)
            @test C \ Bt' ≈ hcat(2ref, 3ref)
            @test C \ transpose(Bt) ≈ hcat(2ref, 3ref)
            @test C' \ view(B, :, 1) ≈ C' \ Vector(b)
            @test C' \ view(B, :, 2:3) ≈ C' \ B[:, 2:3]
            # a real factor component is a real linear map, so it solves for a complex
            # right-hand side componentwise
            zref = complex.(ref, 2ref)
            @test C \ Z[:, 1] ≈ zref
            @test C \ view(Z, :, 1) ≈ zref
            @test C \ view(Z, :, 2:3) ≈ hcat(2zref, 3zref)
            @test C \ Zt' ≈ conj(hcat(2zref, 3zref))   # the adjoint conjugates
            @test C \ transpose(Zt) ≈ hcat(2zref, 3zref)
            @test C' \ view(Z, :, 1) ≈ complex.(C' \ Vector(b), 2(C' \ Vector(b)))
        end
        for G in (F, F')
            zref = complex.(G \ Vector(b), 2(G \ Vector(b)))
            @test G \ Z[:, 1] ≈ zref
            @test G \ view(Z, :, 1) ≈ zref
            @test G \ view(Z, :, 2:3) ≈ hcat(2zref, 3zref)
            @test G \ Zt' ≈ conj(hcat(2zref, 3zref))
            @test G \ transpose(Zt) ≈ hcat(2zref, 3zref)
        end
        # a complex right-hand side of the other precision is solved in the precision of
        # the (real) factor, as a real one is
        Z2 = Complex{Tv === Float64 ? Float32 : Float64}.(Z)
        for G in (F, F.PtL')
            X = G \ Z2
            @test eltype(X) === Complex{Tv}
            @test X ≈ G \ Z rtol=sqrt(eps(Float32))
            @test G \ view(Z2, :, 1) ≈ X[:, 1] rtol=sqrt(eps(Float32))
        end
        end
        # the discourse example: a column of a dense workspace matrix
        W = zeros(Tv, n, 2); W[:, 1] .= b
        y = F.PtL \ view(W, :, 1)
        @test F.PtL' \ y ≈ x
    end

    @testset "eltype" begin
        @test eltype(Dense(fill(Tv(1.), 3))) == Tv
        @test eltype(A) == Tv
        @test eltype(chma) == Tv
    end
end


for Tv2 ∈ (@static COMPREHENSIVE ? (Float32, Float64) : (Float64,))
@testset "lp_afiro example ($Tv, $Ti) \\ ($Tv2, $Ti)" begin
    afiro = CHOLMOD.Sparse(27, 51,
        Ti[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,
        23,25,27,29,33,37,41,45,47,49,51,53,55,57,59,63,65,67,69,71,75,79,83,87,89,
        91,93,95,97,99,101,102],
        Ti[2,3,6,7,8,9,12,13,16,17,18,19,20,21,22,23,24,25,26,
        0,1,2,23,0,3,0,21,1,25,4,5,6,24,4,5,7,24,4,5,8,24,4,5,9,24,6,20,7,20,8,20,9,
        20,3,4,4,22,5,26,10,11,12,21,10,13,10,23,10,20,11,25,14,15,16,22,14,15,17,
        22,14,15,18,22,14,15,19,22,16,20,17,20,18,20,19,20,13,15,15,24,14,26,15],
        Tv[1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,
        1.0,-1.0,-1.06,1.0,0.301,1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,-1.06,1.0,0.301,
        -1.0,-1.06,1.0,0.313,-1.0,-0.96,1.0,0.313,-1.0,-0.86,1.0,0.326,-1.0,2.364,
        -1.0,2.386,-1.0,2.408,-1.0,2.429,1.4,1.0,1.0,-1.0,1.0,1.0,-1.0,-0.43,1.0,
        0.109,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,1.0,-0.43,1.0,1.0,0.109,-0.43,1.0,1.0,
        0.108,-0.39,1.0,1.0,0.108,-0.37,1.0,1.0,0.107,-1.0,2.191,-1.0,2.219,-1.0,
        2.249,-1.0,2.279,1.4,-1.0,1.0,-1.0,1.0,1.0,1.0], 0)
    afiro2 = CHOLMOD.aat(afiro, Ti[0:50;], Ti(1))
    CHOLMOD.change_stype!(afiro2, -1)
    chmaf = cholesky(afiro2)
    y = afiro'*fill(one(Tv), size(afiro,1))
    sol = @test_nowarn chmaf\convert(Dense{Tv2}, (afiro*y)) # least squares solution
    @test eltype(sol) == promote_type(Tv, Tv2)
    @test CHOLMOD.isvalid(sol)
    pred = afiro'*sol
    @test norm(afiro * (convert(Matrix, y) - convert(Matrix, pred))) <
        √(eps(Float32 <: Union{Tv, Tv2} ? Float32 : Float64)) # is this reasonable?
end
end

@testset "Check inputs to Sparse. Related to #20024" for t_ in (
    (2, 2, [1, 2], Ti[], Tv[]),
    (2, 2, [1, 2, 3], Ti[1], Tv[]),
    (2, 2, [1, 2, 3], Ti[], Tv[1.0]),
    (2, 2, [1, 2, 3], Ti[1], Tv[1.0]),
    (2, 2, [1, 2, 3], Ti[1, 2], Tv[1.0]),
    (2, 2, [1, 2, 3], Ti[1], Tv[1.0, 1.0]))
    @test_throws ArgumentError SparseMatrixCSC(t_...)
    @test_throws ArgumentError CHOLMOD.Sparse(t_[1], t_[2], t_[3] .- 1, t_[4] .- 1, t_[5])
end

@static if COMPREHENSIVE
@testset "Sparse rejects a SparseMatrixCSC with a buffer resized after construction (#20024)" begin
    for (buffer, name) in ((getcolptr, "colptr"), (rowvals, "rowval"), (nonzeros, "nzval"))
        A = sparse(Tv[4 1; 1 3])
        resize!(buffer(A), 2)
        @test_throws name CHOLMOD.Sparse(A)
    end
end

@testset "print_sparse and print_factor" begin
    A = sparse(Tv[4 1 0; 1 3 1; 0 1 2])
    S = CHOLMOD.Sparse(A)
    out = mktemp() do path, io
        redirect_stdout(io) do
            CHOLMOD.print_sparse(S, "S")
            CHOLMOD.print_factor(cholesky(A), "F")
            Libc.flush_cstdio()
        end
        close(io)
        read(path, String)
    end
    @test occursin("CHOLMOD sparse:  S:  3-by-3, nz 7, lower.  OK", out)
    @test occursin("CHOLMOD factor:  F:  3-by-3  simplicial, LL'", out)
    @test_throws "non-ASCII" CHOLMOD.print_sparse(S, "Σ")
end
end

@testset "Check common is still in default state" begin
    # This test intentionally depends on all the above tests!
    current_common = CHOLMOD.getcommon(Ti)
    default_common = Ref(cholmod_common())
    result = Ti === Int64 ? cholmod_l_start(default_common) : cholmod_start(default_common)
    @test result == CHOLMOD.TRUE
    @test current_common[].print == 0
    for name in (
        :nmethods,
        :postorder,
        :final_ll,
        :supernodal,
    )
        @test getproperty(current_common[], name) == getproperty(default_common[], name)
    end
end

@testset "ldiv! $Tv $Ti" begin
    local A, x, x2, b, X, X2, B
    A = fixture(Float64, 10, 10)
    A = I + A * A'
    A = convert(SparseMatrixCSC{Tv,Ti}, A)
    factor = cholesky(A)

    x = fill(Tv(1), 10)
    b = A * x
    x2 = zero(x)
    @inferred ldiv!(x2, factor, b)
    @test x2 ≈ x

    X = fill(Tv(1), 10, 5)
    B = A * X
    X2 = zero(X)
    @inferred ldiv!(X2, factor, B)
    @test X2 ≈ X

    # a caller-provided workspace keeps the Y/E buffers across calls
    ws = CHOLMOD.CholmodWS(factor)
    fill!(x2, 0)
    ldiv!(x2, factor, b; workspace = ws)
    @test x2 ≈ x
    ldiv!(X2, factor, B; workspace = ws)
    @test X2 ≈ X
    # a deepcopy gets its own, still empty, Y/E handles instead of sharing the ones a solve
    # allocated (which are freed below), and repeated references resolve to the same copy
    ws2, ws3 = deepcopy((ws, ws))
    @test ws2 === ws3 !== ws
    @test !CHOLMOD.free!(ws2)

    # a CHOLMOD.Dense right-hand side is passed to CHOLMOD as it is
    fill!(x2, 0)
    ldiv!(x2, factor, CHOLMOD.Dense(b))
    @test x2 ≈ x

    # with the workspace reused, the remaining 16 bytes come from CHOLMOD internals
    @test allocated_bytes(ldiv!, x2, factor, b; workspace = ws) <= 16
    @test CHOLMOD.free!(ws)
    @test !CHOLMOD.free!(ws)

    c = fill(Tv(1), size(x, 1) + 1)
    C = fill(Tv(1), size(X, 1) + 1, size(X, 2))
    y = fill(Tv(1), size(x, 1) + 1)
    Y = fill(Tv(1), size(X, 1) + 1, size(X, 2))
    @test_throws DimensionMismatch ldiv!(y, factor, b)
    @test_throws DimensionMismatch ldiv!(Y, factor, B)
    @test_throws DimensionMismatch ldiv!(x2, factor, c)
    @test_throws DimensionMismatch ldiv!(X2, factor, C)
    @test_throws DimensionMismatch ldiv!(X2, factor, b)
    @test_throws DimensionMismatch ldiv!(x2, factor, B)
    @static if COMPREHENSIVE
    # a workspace can be built from the adjoint it serves
    ws = CHOLMOD.CholmodWS(factor')
    @test ldiv!(fill!(x2, 0), factor', b; workspace = ws) ≈ x
    @test CHOLMOD.free!(ws)
    # a symbolic factorization has no values to solve with
    fill!(x2, 0)
    @test_throws "does not match the factorization" ldiv!(x2, CHOLMOD.symbolic(CHOLMOD.Sparse(A)), b)
    @test iszero(x2)
    end
end

@testset "ldiv! into views $Tv $Ti" begin
    local A, F, X, B
    A = fixture(Float64, 6, 6)
    A = I + A * A'
    A = convert(SparseMatrixCSC{Tv,Ti}, A)
    F = cholesky(A)
    X = Tv[i + j for i in 1:6, j in 1:8]
    B = A * X

    # contiguous column view output is fine. It overlaps the right-hand side here, shifted
    # by a column, and CHOLMOD solves four columns at a time: without a copy, the first
    # block of solutions would overwrite right-hand sides of the second
    P = hcat(B, zeros(Tv, 6))
    ldiv!(view(P, :, 2:9), F, view(P, :, 1:8))
    @test P[:, 2:9] ≈ X
    # non-contiguous outputs are rejected: CHOLMOD overwrites the leading dimension of the output
    Q = zeros(Tv, 9, 8)
    @test_throws ArgumentError ldiv!(view(Q, 1:6, :), F, B)
    @static if COMPREHENSIVE
    q = zeros(Tv, 12)
    @test_throws ArgumentError ldiv!(view(q, 1:2:11), F, B[:, 1])
    # so are right-hand sides whose elements are not adjacent
    x = zeros(Tv, 6)
    @test_throws "unit stride" ldiv!(x, F, view(q, 1:2:11))
    @test iszero(x)
    # a strided RHS is fine: CHOLMOD only reads it
    R = zeros(Tv, 9, 8)
    R[1:6, :] .= B
    @test ldiv!(zeros(Tv, 6, 8), F, view(R, 1:6, :)) ≈ X
    end
end

@static if COMPREHENSIVE
@testset "ldiv! with aliased solution and right-hand side $Ti" begin
    local A, F, B, ws
    A = SparseMatrixCSC{Tv,Ti}(sparse(Tv[4 1 0; 1 4 1; 0 1 4]))
    F = cholesky(A)
    B = A * Tv[1 2; 3 4; 5 6]
    @test ldiv!(view(B, :, 1), F, view(vec(B), 1:3)) ≈ [1, 3, 5]
    ws = CHOLMOD.CholmodWS(F)
    B = A * Tv[1 2 3; 4 5 6; 7 8 9]
    @test ldiv!(view(B, :, 2:3), F, view(B, :, 1:2); workspace = ws) ≈ [1 2; 4 5; 7 8]
end
end

@static if COMPREHENSIVE
@testset "isposdef(Factor) $elty $Ti" for elty in (Tv, (@static COMPREHENSIVE ? (Complex{Tv},) : ())...)
    local A, b, F, x
    o = elty <: Real ? elty(1) : elty(0, 1)
    b = elty[1, 2, 3]
    for (d, posdef) in ((-3, false), (9, true))
        A = SparseMatrixCSC{elty,Ti}(sparse(elty[4 2o 0; 2o' d 1; 0 1 5]))
        F = ldlt(Hermitian(A))
        x = F \ b
        @test isposdef(F) == posdef
        @test issuccess(F)
        @test F \ b == x
        @test A * x ≈ b
    end
    @test isposdef(cholesky(Hermitian(A)))
    @test !isposdef(ldlt(SparseMatrixCSC{elty,Ti}(sparse(elty[1 1; 1 1])); check = false))
end
end

for Tv ∈ (@static COMPREHENSIVE ? (Float32, Float64) : (Float64,))
@testset "per-type buffers should be concretely typed" begin
    @test @inferred(SparseArrays.CHOLMOD.getcommon()) isa Base.RefValue
    F = cholesky(sparse(Tv[2 1; 1 2]))
    ws = CHOLMOD.CholmodWS(F)
    @test @inferred((ws -> ws.Y[])(ws)) isa Ptr
end

@static if COMPREHENSIVE
@testset "test Sparse constructor Symmetric and Hermitian input (and issymmetric and ishermitian)" begin
    ACSC = fixture(Tv, 10, 10) + I
    @test issymmetric(Sparse(Symmetric(ACSC, :L)))
    @test issymmetric(Sparse(Symmetric(ACSC, :U)))
    @test ishermitian(Sparse(Hermitian(complex(ACSC), :L)))
    @test ishermitian(Sparse(Hermitian(complex(ACSC), :U)))
end
end

@testset "High level interface" for elty in (Tv, (@static COMPREHENSIVE ? (Tv === Float64 ? (Complex{Tv},) : ()) : ())...)
    local A, b
    A = Matrix(fixture(elty, 5, 5))
    b = Vector(fixturevec(elty, 5))
    ADense = CHOLMOD.Dense(A)
    bDense = CHOLMOD.Dense(b)

    @test_throws BoundsError ADense[6, 1]
    @test_throws BoundsError ADense[1, 6]
    @test copy(ADense) == ADense
    @test CHOLMOD.norm_dense(ADense, 1) ≈ opnorm(A, 1)
    @test CHOLMOD.norm_dense(ADense, 0) ≈ opnorm(A, Inf)
    @test_throws ArgumentError CHOLMOD.norm_dense(ADense, 2)
    @test_throws ArgumentError CHOLMOD.norm_dense(ADense, 3)

    @test CHOLMOD.norm_dense(bDense, 2) ≈ norm(b)
    @test CHOLMOD.check_dense(bDense)

    S = sparse(A)
    @test SparseMatrixCSC(ADense)::SparseMatrixCSC{elty, Int} == S
    @test mismatch(SparseMatrixCSC(ADense), A; Ti=Int) === nothing
    @test SparseMatrixCSC{elty}(ADense)::SparseMatrixCSC{elty, Int} == S
    @static if COMPREHENSIVE
    @test SparseMatrixCSC{elty, Int32}(ADense)::SparseMatrixCSC{elty, Int32} == S
    end

    AA = CHOLMOD.eye(3, Tv)
    unsafe_store!(convert(Ptr{Csize_t}, CHOLMOD.structpointer(AA)), 2, 1) # change size, but not stride, of Dense
    @test convert(Matrix, AA) == Matrix(I, 2, 3)
end

@testset "Low level interface" begin
    @test isa(CHOLMOD.zeros(3, 3, Tv), CHOLMOD.Dense{Tv})
    @test isa(CHOLMOD.zeros(3, 3), CHOLMOD.Dense{Float64})
    @test isa(CHOLMOD.ones(3, 3, Tv), CHOLMOD.Dense{Tv})
    @test isa(CHOLMOD.ones(3, 3), CHOLMOD.Dense{Float64})
    @test isa(CHOLMOD.eye(3, 4, Tv), CHOLMOD.Dense{Tv})
    @test isa(CHOLMOD.eye(3, 4), CHOLMOD.Dense{Float64})
    @test isa(CHOLMOD.eye(3, Tv), CHOLMOD.Dense{Tv})
    @test isa(CHOLMOD.eye(3), CHOLMOD.Dense{Float64})
end

end # for Tv

@testset "test Sparse constructor and read_sparse" begin
    # avoid dependenting on delimited files
    function writedlm(fn, title="", xs...)
        open(fn, "w") do file
            println(file, title)
            for i in xs
                println(file, i)
            end
        end
    end
    mktempdir() do temp_dir
        testfile = joinpath(temp_dir, "tmp.mtx")

        writedlm(testfile, "%%MatrixMarket matrix coordinate real symmetric","3 3 4","1 1 1","2 2 1","3 2 0.5","3 3 1")
        @test sparse(CHOLMOD.Sparse(testfile)) == [1 0 0;0 1 0.5;0 0.5 1]
        @static if COMPREHENSIVE
        # the requested precision is the one read
        S32 = open(io -> CHOLMOD.read_sparse(io, Float32, Ti), testfile)
        @test S32 isa CHOLMOD.Sparse{Float32,Ti}
        @test sparse(S32) == [1 0 0;0 1 0.5;0 0.5 1]
        end
        rm(testfile)

        writedlm(testfile, "%%MatrixMarket matrix coordinate complex Hermitian",
                        "3 3 4","1 1 1.0 0.0","2 2 1.0 0.0","3 2 0.5 0.5","3 3 1.0 0.0")
        @test sparse(CHOLMOD.Sparse(testfile)) == [1 0 0;0 1 0.5-0.5im;0 0.5+0.5im 1]
        @static if COMPREHENSIVE
        # from a C `FILE`, the element type is the one of the file
        Sc = open(testfile) do io
            file = Libc.FILE(io)
            try CHOLMOD.read_sparse(file, Ti) finally close(file) end
        end
        @test Sc isa CHOLMOD.Sparse{ComplexF64,Ti}
        @test sparse(Sc) == [1 0 0;0 1 0.5-0.5im;0 0.5+0.5im 1]
        end
        rm(testfile)

        # this also tests that the error message is correctly retrieved from the library
        writedlm(testfile, "%%MatrixMarket matrix coordinate real symmetric","%3 3 4","1 1 1","2 2 1","3 2 0.5","3 3 1")
        @test_throws CHOLMOD.CHOLMODException("indices out of range") sparse(CHOLMOD.Sparse(testfile))
        rm(testfile)
    end
end

@testset "Float32 factorization smoke test" begin
    A = sparse(Float32[4 1; 1 3])
    b = Float32[1, 2]
    F = cholesky(A)
    @test F \ b ≈ Float32[1/11, 7/11]
    @test isa(CHOLMOD.zeros(1, 1, ComplexF32), CHOLMOD.Dense{ComplexF32})
    @static if COMPREHENSIVE
    Ac = complex.(A)
    bc = complex.(b)
    @test cholesky(Ac) \ bc ≈ Matrix(Ac) \ bc
    @test mismatch(sparse(CHOLMOD.Sparse(Ac, 0)), Matrix(Ac); Ti=Int) === nothing
    end
end
@static if COMPREHENSIVE
@testset "Int32 factorization smoke test" begin
    A = SparseMatrixCSC{Float64,Int32}(sparse([4.0 1.0; 1.0 3.0]))
    b = [1.0, 2.0]
    @test cholesky(A) \ b ≈ Matrix(A) \ b
    # the entry points that have a separate C function per index type
    F = cholesky(A; perm = [2, 1])
    @test nonzeros(F \ sparse([1.0, 2.0])) ≈ [1/11, 7/11]
    @test CHOLMOD.lowrankupdate(F, [1.0, 0.0]) \ [1.0, 2.0] ≈ [1/14, 9/14]
    @test sparse(F) ≈ A
end
end

end # module

# This file is a part of Julia. License is MIT: https://julialang.org/license

module CHOLMODOpsTests
# Core Sparse/Dense/Factor operations, factor extraction and regression tests for CHOLMOD.
using Test

using SparseArrays.CHOLMOD
using SparseArrays.CHOLMOD: getcommon
using Serialization
using LinearAlgebra:
    I, cholesky, cholesky!, cond, det, diag, eigmax, factorize, ishermitian, isposdef, issuccess,
    issymmetric, ldiv!, ldlt, ldlt!, logabsdet, logdet, norm, opnorm, Diagonal, Hermitian, Symmetric,
    PosDefException, ZeroPivotException, RowMaximum, NoPivot, Adjoint
using SparseArrays
using SparseArrays: getcolptr
using SparseArrays.LibSuiteSparse
using SparseArrays.LibSuiteSparse: cholmod_l_allocate_sparse, cholmod_allocate_sparse
include("../testhelpers.jl")

# CHOLMOD tests
Ti, Tv = only(core_itypes), Float64

@static if COMPREHENSIVE
# The entries of `vals` that run with the index type `Ti2`: the index types take turns, so
# that each entry runs with one of them rather than with all.
eachonce(Ti2, vals) = vals[findfirst(==(Ti2), itypes):length(itypes):end]
end

@testset "Core functionality ($elty, $Ti)" for elty in (Tv, (@static COMPREHENSIVE ? (Complex{Tv},) : ())...)
    A1 = SparseMatrixCSC{elty,Ti}(fixture(elty, 5, 5))
    A1pd = A1'A1 + 10I
    A1pdSparse = CHOLMOD.Sparse(
        size(A1pd, 1),
        size(A1pd, 2),
        SparseArrays.decrement(getcolptr(A1pd)),
        SparseArrays.decrement(rowvals(A1pd)),
        nonzeros(A1pd))

    ## High level interface
    @test isa(CHOLMOD.Sparse(3, 3, Ti[0,1,3,4], Ti[0,2,1,2], fill(one(Tv), 4)), CHOLMOD.Sparse) # Sparse doesn't require columns to be sorted
    # nor the last column, and the conversion back sorts it
    @test mismatch(sparse(CHOLMOD.Sparse(3, 3, Ti[0,1,2,4], Ti[0,1,2,0], Tv[1,2,3,4])), Tv[1 0 4; 0 2 0; 0 0 3]; Ti=Ti) === nothing
    A1Sparse = CHOLMOD.Sparse(A1)
    @test A1Sparse*A1Sparse' ≈ A1*A1'
    for i ∈ axes(A1, 1)
        A1[i, i] = real(A1[i, i])
    end #Construct Hermitian matrix properly
    A1Sparse = CHOLMOD.Sparse(A1)
    @test_throws BoundsError A1Sparse[6, 1]
    @test_throws BoundsError A1Sparse[1, 6]
    @test mismatch(sparse(A1Sparse), Matrix(A1); Ti=Ti) === nothing
    @test CHOLMOD.sparse(CHOLMOD.Sparse(Hermitian(A1, :L))) == Hermitian(A1, :L)
    @test CHOLMOD.sparse(CHOLMOD.Sparse(Hermitian(A1, :U))) == Hermitian(A1, :U)
    @test_throws ArgumentError convert(SparseMatrixCSC{elty,Ti}, A1pdSparse)
    if elty <: Real
        @test_throws ArgumentError convert(Symmetric{Tv,SparseMatrixCSC{Tv,Ti}}, A1Sparse)
    else
        @test_throws ArgumentError convert(Hermitian{Complex{Tv},SparseMatrixCSC{Complex{Tv},Ti}}, A1Sparse)
    end
    @test copy(A1Sparse) == A1Sparse
    @test size(A1Sparse, 3) == 1
    if elty <: Real # multiplication only defined for real matrices in CHOLMOD
        @test A1Sparse*A1Sparse ≈ A1*A1
        @test A1Sparse'A1Sparse ≈ A1'A1

        @test A1pdSparse*A1pdSparse ≈ A1pd*A1pd
        @test A1pdSparse'A1pdSparse ≈ A1pd'A1pd
        @test A1pdSparse*A1pdSparse' ≈ A1pd*A1pd'

        @test_throws DimensionMismatch A1Sparse*CHOLMOD.eye(4, 5, elty)
    end

    # Factor
    @test_throws ArgumentError cholesky(A1)
    @test_throws ArgumentError cholesky(A1, shift=1.0)
    @test_throws ArgumentError ldlt(A1)
    @test_throws ArgumentError ldlt(A1, shift=1.0)
    C = A1 + copy(adjoint(A1))
    λmaxC = eigmax(Array(C))
    b = fill(one(Tv), size(A1, 1))
    @test_throws PosDefException cholesky(C - 2λmaxC*I)
    @test_throws PosDefException cholesky(C, shift=-2λmaxC)
    @test_throws ZeroPivotException ldlt(C - C[1,1]*I)
    @test_throws ZeroPivotException ldlt(C, shift=-real(C[1,1]))
    @test !isposdef(cholesky(C - 2λmaxC*I; check = false))
    @test !isposdef(cholesky(C, shift=-2λmaxC; check = false))
    @test !issuccess(ldlt(C - C[1,1]*I; check = false))
    @test !issuccess(ldlt(C, shift=-real(C[1,1]); check = false))
    F = cholesky(A1pd)
    tmp = IOBuffer()
    show(tmp, F)
    @test tmp.size > 0
    @test isa(CHOLMOD.Sparse(F), CHOLMOD.Sparse{elty})
    @test_throws DimensionMismatch F\CHOLMOD.Dense(fill(elty(1), 4))
    @test_throws DimensionMismatch F\CHOLMOD.Sparse(sparse(fill(elty(1), 4)))
    bT = ones(elty, 5)
    @static if COMPREHENSIVE
    @test F'\bT ≈ Array(A1pd)'\bT
    @test F'\sparse(bT) ≈ Array(A1pd)'\bT
    @test transpose(F)\bT ≈ conj(A1pd)'\bT
    @test copy(transpose(F))\bT ≈ conj(A1pd)'\bT
    @test vec(Array(F'\CHOLMOD.Sparse(sparse(bT)))) ≈ Array(A1pd)'\bT
    # a right-hand side of another precision is checked before it is converted
    @test_throws DimensionMismatch F\CHOLMOD.Dense(fill(1f0, 4))
    @test_throws DimensionMismatch F\CHOLMOD.Sparse(sparse(fill(1f0, 4)))
    end
    @test vec(Array(F\CHOLMOD.Sparse(sparse(bT)))) ≈ A1pd\bT
    # a single precision right-hand side is promoted to the precision of the factor
    bS = ones(Float32, 5)
    @test Vector(F\CHOLMOD.Dense(bS)) ≈ A1pd\bT
    @test vec(Array(F\CHOLMOD.Sparse(sparse(bS)))) ≈ A1pd\bT
    @test logdet(F) ≈ logdet(Array(A1pd))
    @test det(F) == exp(logdet(F))
    let # to test supernodal, we must use a larger matrix
        Ftmp = SparseMatrixCSC{Tv, Ti}(fixture(Tv, 100, 100))
        Ftmp = Ftmp'Ftmp + 10I
        @test logdet(cholesky(Ftmp)) ≈ logdet(Array(Ftmp))
    end
    @test logdet(ldlt(A1pd)) ≈ logdet(Array(A1pd))
    @test isposdef(A1pd)
    @test !isposdef(A1)
    @test !isposdef(A1 + copy(A1') |> t -> t - 2eigmax(Array(t))*I)

    ### cholesky!/ldlt!
    F = cholesky(A1pd)
    CHOLMOD.change_factor!(F, false, false, true, true)
    @test unsafe_load(pointer(F)).is_ll == 0
    CHOLMOD.change_factor!(F, true, false, true, true)
    @test CHOLMOD.Sparse(cholesky!(copy(F), A1pd)) ≈ sparse(CHOLMOD.Sparse(F)) # surprisingly, this can cause small ulp size changes so we cannot test exact equality
    @test size(F, 2) == 5
    @test size(F, 3) == 1
    @test_throws ArgumentError size(F, 0)

    F = cholesky(A1pdSparse, shift=2)
    @test isa(CHOLMOD.Sparse(F), CHOLMOD.Sparse{elty, Ti})
    @test CHOLMOD.Sparse(cholesky!(copy(F), A1pd, shift=2.0)) ≈ sparse(CHOLMOD.Sparse(F)) # surprisingly, this can cause small ulp size changes so we cannot test exact equality

    F = ldlt(A1pd)
    @test isa(CHOLMOD.Sparse(F), CHOLMOD.Sparse{elty, Ti})
    @test CHOLMOD.Sparse(ldlt!(copy(F), A1pd)) ≈ sparse(CHOLMOD.Sparse(F)) # surprisingly, this can cause small ulp size changes so we cannot test exact equality

    F = ldlt(A1pdSparse, shift=2)
    @test isa(CHOLMOD.Sparse(F), CHOLMOD.Sparse{elty, Ti})
    @test CHOLMOD.Sparse(ldlt!(copy(F), A1pd, shift=2.0)) ≈ sparse(CHOLMOD.Sparse(F)) # surprisingly, this can cause small ulp size changes so we cannot test exact equality

    @test isa(CHOLMOD.factor_to_sparse!(F), CHOLMOD.Sparse)
    @test_throws CHOLMOD.CHOLMODException CHOLMOD.factor_to_sparse!(F)

    ## Low level interface
    @test CHOLMOD.nnz(A1Sparse) == nnz(A1)
    @test CHOLMOD.speye(5, 5, elty) == Matrix(I, 5, 5)
    @test CHOLMOD.spzeros(5, 5, 5, elty) == zeros(elty, 5, 5)
    # room for entries that are not there is not part of the converted matrix
    @test mismatch(sparse(CHOLMOD.spzeros(5, 5, 5, elty)), zeros(elty, 5, 5); Ti=Ti) === nothing
    if elty <: Real
        @test CHOLMOD.copy(A1Sparse, 0, 1) == A1Sparse
        @test CHOLMOD.aat(A1Sparse, [0:size(A1,2)-1;], 1) ≈ A1*A1'
        @test CHOLMOD.aat(A1Sparse, [0:1;], 1) ≈ A1[:,1:2]*A1[:,1:2]'
        # integer values are converted
        @test CHOLMOD.Sparse(sparse([2 0; 1 3])) == CHOLMOD.Sparse(sparse(Tv[2 0; 1 3]))
    end
    @test CHOLMOD.Sparse(CHOLMOD.Dense(A1Sparse)) == A1Sparse

    @testset "Mixed inputs ($elty2)" for elty2 in (@static COMPREHENSIVE ?
            (elty <: Real ? (Tv, Complex{Tv}) : (ComplexF32,)) : (Tv,)), Tv2 in (real(elty2),)
        A2 = fixture(elty2, 5, 5)
        A2Sparse = CHOLMOD.Sparse(A2)
        if elty <: Real
            @test A1Sparse*A2Sparse ≈ A1*A2
            @test_throws DimensionMismatch CHOLMOD.Sparse(A1[:,1:4])*A2Sparse
            @test A1Sparse'A2Sparse ≈ A1'A2
            @test A1Sparse*A2Sparse' ≈ A1*A2'
        end
        if elty <: Real && elty2 <: Real
            @test CHOLMOD.horzcat(A1Sparse, A2Sparse, true) == [A1 A2]
            @test CHOLMOD.vertcat(A1Sparse, A2Sparse, true) == [A1; A2]
            svec = fill(one(elty2), 1)
            @test CHOLMOD.scale!(CHOLMOD.Dense(svec), CHOLMOD_SCALAR, A1Sparse) == A1Sparse
            svec = fill(one(elty2), 5)
            @test_throws DimensionMismatch CHOLMOD.scale!(CHOLMOD.Dense(svec), CHOLMOD_SCALAR, A1Sparse)
            @test CHOLMOD.scale!(CHOLMOD.Dense(svec), CHOLMOD_ROW, A1Sparse) == A1Sparse
            @test_throws DimensionMismatch CHOLMOD.scale!(CHOLMOD.Dense([svec; 1]), CHOLMOD_ROW, A1Sparse)
            @test CHOLMOD.scale!(CHOLMOD.Dense(svec), CHOLMOD_COL, A1Sparse) == A1Sparse
            @test_throws DimensionMismatch CHOLMOD.scale!(CHOLMOD.Dense([svec; 1]), CHOLMOD_COL, A1Sparse)
            @test CHOLMOD.scale!(CHOLMOD.Dense(svec), CHOLMOD_SYM, A1Sparse) == A1Sparse
            @test_throws DimensionMismatch CHOLMOD.scale!(CHOLMOD.Dense([svec; 1]), CHOLMOD_SYM, A1Sparse)
            @test_throws DimensionMismatch CHOLMOD.scale!(CHOLMOD.Dense(svec), CHOLMOD_SYM, CHOLMOD.Sparse(A1[:,1:4]))
            @test mismatch(sparse(A1Sparse), Matrix(A1); Ti=Ti) === nothing
            # a matrix with more rows than columns tells the row scaling from the column one
            R = fixture(elty2, 5, 3)
            svec = cumsum(svec)
            @test mismatch(sparse(CHOLMOD.scale!(CHOLMOD.Dense(svec), CHOLMOD_ROW, CHOLMOD.Sparse(R))), svec .* Matrix(R); Ti=Ti) === nothing
            @test mismatch(sparse(CHOLMOD.scale!(CHOLMOD.Dense(svec[1:3]), CHOLMOD_COL, CHOLMOD.Sparse(R))), Matrix(R) .* svec[1:3]'; Ti=Ti) === nothing
            @test_throws DimensionMismatch CHOLMOD.scale!(CHOLMOD.Dense(svec[1:3]), CHOLMOD_ROW, CHOLMOD.Sparse(R))
            @test_throws DimensionMismatch CHOLMOD.scale!(CHOLMOD.Dense(svec), CHOLMOD_COL, CHOLMOD.Sparse(R))
        else
            # CHOLMOD assumes Hermitian inputs for complex concatenation.
            @test_throws MethodError CHOLMOD.horzcat(A1Sparse, A2Sparse, true)
            @test_throws MethodError CHOLMOD.vertcat(A1Sparse, A2Sparse, true)
        end
        @test CHOLMOD.ssmult(A1Sparse, A2Sparse, 0, true, true) ≈ A1*A2
        d = fill(one(elty2), 5)
        @test A1Sparse*d ≈ A1*d
        @test A1Sparse'*d ≈ A1'*d
        @test A1pd \ d ≈ Matrix(A1pd) \ d
    end
    if elty <: Real
        # a single precision partner is promoted
        A3 = SparseMatrixCSC{Float32,Ti}(A1)
        # stored as its upper triangle, which the promotion has to keep
        A3Sparse = CHOLMOD.Sparse(A3, 1)
        @test A3Sparse isa CHOLMOD.Sparse{Float32,Ti}
        A3 = SparseMatrixCSC{Tv,Ti}(sparse(Symmetric(A3, :U)))
        @test CHOLMOD.ssmult(A1Sparse, A3Sparse, 0, true, true) ≈ A1*A3
        @test_throws DimensionMismatch CHOLMOD.ssmult(CHOLMOD.Sparse(A1[:,1:4]), A3Sparse, 0, true, true)
        @test CHOLMOD.horzcat(A1Sparse, A3Sparse, true) == [A1 A3]
        @test CHOLMOD.vertcat(A1Sparse, A3Sparse, true) == [A1; A3]
        @test CHOLMOD.scale!(CHOLMOD.Dense(ones(Float32, 1)), CHOLMOD_SCALAR, A1Sparse) == A1Sparse
        @test A1Sparse*ones(Float32, 5) ≈ A1*ones(Tv, 5)
        @static if COMPREHENSIVE
        @test A1Sparse*A3Sparse ≈ A1*A3
        @test A1Sparse'A3Sparse ≈ A1'A3
        @test A1Sparse*A3Sparse' ≈ A1*A3'
        for scaling in (CHOLMOD_ROW, CHOLMOD_COL, CHOLMOD_SYM)
            @test CHOLMOD.scale!(CHOLMOD.Dense(ones(Float32, 5)), scaling, A1Sparse) == A1Sparse
        end
        @test A1Sparse'*ones(Float32, 5) ≈ A1'*ones(Tv, 5)
        @test A1pd \ ones(Float32, 5) ≈ Matrix(A1pd) \ ones(Tv, 5)
        @test_throws "must be a vector" CHOLMOD.scale!(CHOLMOD.Dense(ones(Tv, 5, 2)), CHOLMOD_ROW, A1Sparse)
        @test mismatch(sparse(A1Sparse), Matrix(A1); Ti=Ti) === nothing
        end
    end
end

@testset "Symmetric and Hermitian wrappers and shift ($elty, $Ti)" for elty in STD_ELTYPES
    o = elty <: Real ? 1 : im
    M = elty[4 o 0; o' 3 1; 0 1 2]
    A1pd = SparseMatrixCSC{elty,Ti}(M)
    wrap = elty <: Real ? Symmetric : Hermitian
    @test CHOLMOD.issymmetric(Sparse(A1pd, 0)) == (elty <: Real)
    @test CHOLMOD.ishermitian(Sparse(A1pd, 0))
    # only the named triangle and the real part of the diagonal are read, so the other
    # triangle and the imaginary part of the diagonal hold something else
    ML, MU = copy(M), copy(M)
    ML[1, 2] = ML[1, 3] = ML[2, 3] = MU[2, 1] = MU[3, 1] = MU[3, 2] = 7
    if elty <: Complex
        ML[2, 2] = MU[2, 2] = elty(3, 1)
    end
    ML, MU = SparseMatrixCSC{elty,Ti}(ML), SparseMatrixCSC{elty,Ti}(MU)
    # the entries that equal their transposed entry, those that have one, and the
    # entries off and on the diagonal
    @test CHOLMOD.symmetry(Sparse(ML, 0), 2)[2:5] == (0, 4, 5, 3)
    for W in (wrap(ML, :L), wrap(MU, :U))
        @test Sparse(W) == M
    end
    for f in (cholesky, ldlt)
        for W in (wrap(ML, :L), wrap(MU, :U))
            @test CHOLMOD.Sparse(f(W)) == CHOLMOD.Sparse(f(A1pd))
        end
        F1 = CHOLMOD.Sparse(f(wrap(A1pd, :L), shift=2))
        F2 = CHOLMOD.Sparse(f(A1pd, shift=2))
        @test F1 == F2
    end
    @test sparse(Sparse(A1pd, 0)) == A1pd
    if elty <: Complex
        @test convert(Hermitian{elty,SparseMatrixCSC{elty,Ti}}, Sparse(A1pd)) == M
    end
end

@testset "extract factors" begin
    Af = Tv.([4 12 -16; 12 37 -43; -16 -43 98])
    As = sparse(Af)
    Lf = Tv.([2 0 0; 6 1 0; -8 5 3])
    LDf = Tv.([4 0 0; 3 1 0; -4 5 9])  # D is stored along the diagonal
    p = [2,3,1]
    p_inv = [3,1,2]

    @testset "cholesky, no permutation $Tv" begin
        Fs = cholesky(As, perm=[1:3;])
        @test sort(collect(propertynames(Fs))) == sort([:L, :U, :PtL, :UP, :p, :ptr])
        @test Fs.p == [1:3;]
        @test mismatch(@inferred(sparse(Fs.L))::SparseMatrixCSC{Tv, Ti}, Lf; approx=true) === nothing
        @test mismatch(sparse(Fs), Af; Ti=Ti, approx=true) === nothing
        @test_throws CHOLMOD.CHOLMODException("sparse: supported only for :L on LLt factorizations") sparse(Fs.U)
        @test_throws CHOLMOD.CHOLMODException("sparse: supported only for :L on LLt factorizations") sparse(Fs.PtL)
        @test_throws CHOLMOD.CHOLMODException("sparse: supported only for :L on LLt factorizations") sparse(Fs.UP)
    end

    @testset "cholesky, with permutation" begin
        Fs = cholesky(As, perm=p)
        @test Fs.p == p
        Afp = Af[p,p]
        Lfp = Matrix(cholesky(Afp).L)
        Ls = sparse(Fs.L)
        @test mismatch(Ls, Lfp; Ti=Ti, approx=true) === nothing
        @test Ls * Ls' ≈ Afp
        @static if COMPREHENSIVE
        P = sparse(1:3, Fs.p, ones(Tv, 3))
        @test P' * Ls * Ls' * P ≈ As
        end
        @test sparse(Fs) ≈ As
        b = Tv[1, 2, 3]
        bs = sparse(b)
        @test Fs\b ≈ Af\b ≈ (Fs\bs)::SparseVector
        @test Fs.UP\(Fs.PtL\b) ≈ Af\b
        @test Fs.L\b ≈ Lfp\b ≈ (Fs.L\bs)::SparseVector
        @test Fs.U\b ≈ Lfp'\b
        @test Fs.PtL\b ≈ Lfp\b[p]
        @test Fs.UP\b ≈ (Lfp'\b)[p_inv]
        @static if COMPREHENSIVE
        @test Fs.U'\b ≈ Lfp\b ≈ (Fs.U'\bs)::SparseVector
        @test (Fs.U\bs)::SparseVector ≈ Lfp'\b
        @test Fs.L'\b ≈ Lfp'\b ≈ (Fs.L'\bs)::SparseVector
        @test (Fs.PtL\bs)::SparseVector ≈ Lfp\b[p]
        @test (Fs.UP\bs)::SparseVector ≈ (Lfp'\b)[p_inv]
        @test Fs.PtL'\b ≈ (Lfp'\b)[p_inv] ≈ (Fs.PtL'\bs)::SparseVector
        @test Fs.UP'\b ≈ Lfp\b[p] ≈ (Fs.UP'\bs)::SparseVector
        # a lazy `Adjoint` wrapper solves as the component's own adjoint
        @test Adjoint(Fs.L)\b ≈ Lfp'\b
        @test CHOLMOD.get_perm(Fs.L) == p
        end
        @test_throws CHOLMOD.CHOLMODException Fs.PL
        @test_throws CHOLMOD.CHOLMODException Fs.UPt
        @test_throws CHOLMOD.CHOLMODException Fs.D
        @static if COMPREHENSIVE
        @test_throws CHOLMOD.CHOLMODException Fs.LD
        @test_throws CHOLMOD.CHOLMODException Fs.DU
        @test_throws CHOLMOD.CHOLMODException Fs.PLD
        @test_throws CHOLMOD.CHOLMODException Fs.DUPt
        end
    end

    @testset "ldlt, no permutation" begin
        Fs = ldlt(As, perm=[1:3;])
        @test sort(collect(propertynames(Fs))) == sort([:L, :U, :PtL, :UP, :D, :LD, :DU, :PtLD, :DUP, :p, :ptr])
        @test Fs.p == [1:3;]
        @test mismatch(@inferred(sparse(Fs.LD))::SparseMatrixCSC{Tv, Ti}, LDf; approx=true) === nothing
        @test mismatch(sparse(Fs), Af; Ti=Ti, approx=true) === nothing
        @test_throws CHOLMOD.CHOLMODException("sparse: supported only for :LD on LDLt factorizations") sparse(Fs.L)
        @static if COMPREHENSIVE
        @test_throws CHOLMOD.CHOLMODException("sparse: supported only for :LD on LDLt factorizations") sparse(Fs.U)
        @test_throws CHOLMOD.CHOLMODException("sparse: supported only for :LD on LDLt factorizations") sparse(Fs.PtL)
        @test_throws CHOLMOD.CHOLMODException("sparse: supported only for :LD on LDLt factorizations") sparse(Fs.UP)
        @test_throws CHOLMOD.CHOLMODException("sparse: supported only for :LD on LDLt factorizations") sparse(Fs.D)
        @test_throws CHOLMOD.CHOLMODException("sparse: supported only for :LD on LDLt factorizations") sparse(Fs.DU)
        @test_throws CHOLMOD.CHOLMODException("sparse: supported only for :LD on LDLt factorizations") sparse(Fs.PtLD)
        @test_throws CHOLMOD.CHOLMODException("sparse: supported only for :LD on LDLt factorizations") sparse(Fs.DUP)
        end
    end

    @testset "ldlt, with permutation" begin
        Fs = ldlt(As, perm=p)
        @test Fs.p == p
        @test sparse(Fs) ≈ As
        b = Tv[1, 2, 3]
        bs = sparse(b)
        Asp = As[p,p]
        LDp = sparse(ldlt(Asp, perm=[1,2,3]).LD)
        # LDp = sparse(Fs.LD)
        Lp, dp = CHOLMOD.getLd!(copy(LDp))
        Dp = sparse(Diagonal(dp))
        @test Fs\b ≈ Af\b ≈ (Fs\bs)::SparseVector
        @test Fs.UP\(Fs.PtLD\b) ≈ Af\b
        @test Fs.DUP\(Fs.PtL\b) ≈ Af\b
        @static if COMPREHENSIVE
        @test Fs.L\b ≈ Lp\b ≈ (Fs.L\bs)::SparseVector
        @test Fs.U\b ≈ Lp'\b ≈ (Fs.U\bs)::SparseVector
        end
        @test Fs.L'\b ≈ Lp'\b
        @test Fs.U'\b ≈ Lp\b
        @static if COMPREHENSIVE
        @test Fs.PtL\b ≈ Lp\b[p] ≈ (Fs.PtL\bs)::SparseVector
        @test Fs.UP\b ≈ (Lp'\b)[p_inv]
        @test Fs.PtL'\b ≈ (Lp'\b)[p_inv]
        end
        @test Fs.UP'\b ≈ Lp\b[p]
        @test Fs.D\b ≈ Dp\b
        @test Fs.D'\b ≈ Dp\b
        @test Fs.LD\b ≈ Dp\(Lp\b)
        @test Fs.DU'\b ≈ Dp\(Lp\b)
        @test Fs.LD'\b ≈ Lp'\(Dp\b)
        @test Fs.DU\b ≈ Lp'\(Dp\b)
        @test Fs.PtLD\b ≈ Dp\(Lp\b[p])
        @test Fs.DUP'\b ≈ Dp\(Lp\b[p])
        @test Fs.PtLD'\b ≈ (Lp'\(Dp\b))[p_inv]
        @test Fs.DUP\b ≈ (Lp'\(Dp\b))[p_inv]
        @test_throws CHOLMOD.CHOLMODException Fs.DUPt
        @test_throws CHOLMOD.CHOLMODException Fs.PLD
    end

    @testset "Element promotion and type inference" begin
        @static if COMPREHENSIVE
        @inferred cholesky(As)\fill(1, size(As, 1))
        @inferred ldlt(As)\fill(1, size(As, 1))
        end
        # the factor components are inferred from the property name, so a solve through
        # them is inferred too (the `F.UP \ (F.PtL \ b)` idiom of the docs)
        b = Tv[1, 2, 3]
        F = cholesky(As)
        @static if COMPREHENSIVE
        for (sym, component) in ((:L, F -> F.L), (:PtL, F -> F.PtL), (:UP, F -> F.UP), (:U, F -> F.L'))
            @test @inferred(component(F)) isa CHOLMOD.FactorComponent{Tv, sym, Ti}
        end
        end
        @test @inferred((F -> F.UP \ (F.PtL \ b))(F))::Vector{Tv} ≈ Matrix(As) \ b
        @static if COMPREHENSIVE
        F = ldlt(As)
        @test @inferred((F -> F.D)(F)) isa CHOLMOD.FactorComponent{Tv, :D, Ti}
        @test @inferred((F -> F.DUP \ (F.PtL \ b))(F))::Vector{Tv} ≈ Matrix(As) \ b
        end
    end
end

@testset "sparse(F) of an LL' factorization stays sparse, Ti = $Ti2" for Ti2 in (@static COMPREHENSIVE ? itypes : core_itypes)
    tridiag(T, n) = SparseMatrixCSC{T,Ti2}(spdiagm(-1 => fill(T <: Real ? T(1) : T(1, 1), n - 1),
        0 => fill(T(4), n), 1 => fill(T <: Real ? T(1) : T(1, -1), n - 1)))
    for T in (@static COMPREHENSIVE ? eachonce(Ti2, (Complex{Tv}, Tv)) : (Tv,))
        A = tridiag(T, 10)
        @test sparse(cholesky(A)) isa SparseMatrixCSC{T}
        @test mismatch(sparse(cholesky(A)), Matrix(A); Ti=Ti2, approx=true) === nothing
        # a dense intermediate would make the allocations grow quadratically
        F1, F2 = cholesky(tridiag(T, 250)), cholesky(tridiag(T, 2000))
        sparse(F1); sparse(F2)
        @test @allocated(sparse(F2)) < 16 * @allocated(sparse(F1))
    end
end

@testset "Issue 11747 - Wrong show method defined for FactorComponent" begin
    v = cholesky(sparse(Tv[ 10 1 1 1; 1 10 0 0; 1 0 10 0; 1 0 0 10])).L
    for s in (sprint(show, MIME("text/plain"), v), sprint(show, v))
        @test occursin("method:  simplicial", s)
        @test !occursin("#undef", s)
    end
    @static if COMPREHENSIVE
    F = CHOLMOD.Factor(v)
    @test sprint(show, MIME("text/plain"), F) == sprint(show, F)
    end
end

@static if COMPREHENSIVE
@testset "Issue with promotion during conversion to CHOLMOD.Dense" begin
    @test CHOLMOD.Dense(fill(1, 5)) == fill(1, 5, 1)
    @test CHOLMOD.Dense(fill(1f0, 5)) == fill(1, 5, 1)
    @test CHOLMOD.Dense(fill(1f0 + 0im, 5, 2)) == fill(1, 5, 2)
end
end

@testset "test \\ for Factor and StridedVecOrMat" begin
    x = Float64.(1:5)
    A = cholesky(sparse(Diagonal(x.\1)))
    @static if COMPREHENSIVE
    @test A\view(fill(1.,10),1:2:10) ≈ x
    @test A\view(Matrix(1.0I, 5, 5), :, :) ≈ Matrix(Diagonal(x))
    end
    @test A\view(Matrix(1.0I, 6, 5), 1:5, :) ≈ Matrix(Diagonal(x))
    # a complex right-hand side for a real factor
    z = fill(1.0im, 5)
    @test A\z ≈ im*x
    @test A'\z ≈ im*x
end

@testset "Test \\ for Factor and SparseVecOrMat" begin
    sparseI = sparse(1.0I, 100, 100)
    sparseb = fixturevec(Float64, 100)
    sparseB = fixture(Float64, 100, 100)
    chI = cholesky(sparseI)
    @test chI \ sparseb ≈ sparseb
    @test chI \ sparseB ≈ sparseB
    @test chI \ sparseI ≈ sparseI
    # a sparse right-hand side gives a `SparseMatrixCSC`, never a `Symmetric` or
    # `Hermitian` wrapper, so the solve is inferred
    A = sparse(Tv[4 1 0; 1 3 1; 0 1 2])
    B = sparse(Tv[1 0 0; 0 2 0; 3 0 1])
    Ad, Bd = Matrix(A), Matrix(B)
    Btd = Tv[1 0 3; 0 2 0; 0 0 1]
    for F in (cholesky(A), ldlt(A))
        @test mismatch(@inferred(F \ B)::SparseMatrixCSC{Tv, Ti}, Ad \ Bd; approx=true) === nothing
        @static if COMPREHENSIVE
        @test @inferred(F' \ B)::SparseMatrixCSC{Tv, Ti} ≈ Ad' \ Bd
        end
        @test mismatch(@inferred(F \ B')::SparseMatrixCSC{Tv, Ti}, Ad \ Bd'; approx=true) === nothing
        @test @inferred(F.PtL \ B)::SparseMatrixCSC{Tv, Ti} ≈ F.PtL \ Bd
        # a lazily transposed right-hand side is copied
        @test F \ transpose(B) ≈ Ad \ Btd
        @test F.PtL \ B' ≈ F.PtL \ Btd
        @test F.PtL \ transpose(B) ≈ F.PtL \ Btd
        @test F' \ B' ≈ Ad \ Btd
    end
    @static if COMPREHENSIVE
    Ac = sparse(Complex{Tv}[4 1+im 0; 1-im 3 1; 0 1 2])
    @test @inferred(cholesky(Ac) \ B)::SparseMatrixCSC{Complex{Tv}, Ti} ≈ Matrix(Ac) \ Bd
    @test_throws "sparse rhs" Symmetric(A) \ B
    end
end

@static if COMPREHENSIVE
@testset "Test that imaginary parts in Hermitian{T,SparseMatrixCSC{T}} are ignored" begin
    A = sparse([1,2,3,4,1], [1,2,3,4,2], [complex(2.0,1),2,2,2,1])
    Fs = cholesky(Hermitian(A))
    Fd = cholesky(Hermitian(Array(A)))
    @test sparse(Fs) ≈ Hermitian(A)
    @test Fs\fill(1., 4) ≈ Fd\fill(1., 4)
end
end

@testset "\\ '\\ and transpose(...)\\" begin
    # Test that \ and '\ and transpose(...)\ work for Symmetric and Hermitian. This is just
    # a dispatch exercise so it doesn't matter that the complex matrix has
    # zero imaginary parts
    # scaled so that Apre is indefinite and Apre + 10I diagonally dominant
    Apre = fixture(Tv, 10, 10) / 40 - I
    for A in (Symmetric(Apre), (@static COMPREHENSIVE ? (Hermitian(Apre),
              Symmetric(Apre + 10I), Hermitian(Apre + 10I),
              Hermitian(complex(Apre))) : ())...)
        local A, x, b
        x = @static COMPREHENSIVE ? fill(1, 10) : ones(Tv, 10)
        b = A*x
        @test @inferred A\b ≈ x
        @test transpose(A)\b ≈ A'\b
    end
    # a positive definite complex matrix
    A = Hermitian(SparseMatrixCSC{Complex{Tv},Ti}(Complex{Tv}[4 im 0; -im 3 1; 0 1 2]))
    x = Complex{Tv}[1, 1, 1]
    b = A*x
    @test @inferred A\b ≈ x
    @test A'\b ≈ x
    @test transpose(A)\b ≈ conj(A\conj(b))
end

@testset "Check that Symmetric{SparseMatrixCSC} can be constructed from CHOLMOD.Sparse" begin
    A = fixture(Tv, 10, 6)
    B = CHOLMOD.Sparse(A)
    C = B'B
    # Change internal representation to symmetric (upper/lower)
    o = fieldoffset(cholmod_sparse, findall(fieldnames(cholmod_sparse) .== :stype)[1])
    for uplo in (1, -1)
        unsafe_store!(Ptr{Cint}(pointer(C) + o), uplo)
        @test convert(Symmetric{Tv,SparseMatrixCSC{Tv,Int}}, C) ≈ Symmetric(A'A)
    end
    # CHOLMOD returns a column of this product with its two row indices out of order
    A = sparse(Ti[2, 1, 2], Ti[1, 2, 2], Tv[1, 2, 3])
    B = CHOLMOD.Sparse(A)
    @test mismatch(sparse(B'B), Matrix(A'A); Ti=Ti) === nothing
end

@testset "Test sparse low rank update for cholesky decomposition" begin
    A = SparseMatrixCSC{Tv,Int}(10, 5, [1,3,6,8,10,13], [6,7,1,2,9,3,5,1,7,6,7,9],
        Tv[-0.138843, 2.99571, -0.556814, 0.669704, -1.39252, 1.33814,
        1.02371, -0.502384, 1.10686, 0.262229, -1.6935, 0.525239])
    AtA = A'*A
    C0 = Tv[1., 2., 0, 0, 0]
    # Test both cholesky and LDLt, with and without automatic permutations
    for F in (cholesky(AtA), ldlt(AtA, perm=1:5))
        local F
        x0 = F\(b = ones(Tv, 5))
        #Test both sparse/dense and vectors/matrices
        for Ctest in (C0, sparse([C0 2*C0]), (@static COMPREHENSIVE ? (sparse(C0), [C0 2*C0]) : ())...)
            local x, C, F1
            C = copy(Ctest)
            F1 = copy(F)
            x = (AtA+C*C')\b

            #Test update
            F11 = CHOLMOD.lowrankupdate(F1, C)
            @test mismatch(sparse(F11), Array(AtA+C*C'); Ti=Int, approx=true) === nothing
            @test F11\b ≈ x
            #Make sure we get back the same factor again
            F10 = CHOLMOD.lowrankdowndate(F11, C)
            @test mismatch(sparse(F10), Array(AtA); Ti=Int, approx=true) === nothing
            @test F10\b ≈ x0

            #Test in-place update
            CHOLMOD.lowrankupdate!(F1, C)
            @test Array(sparse(F1)) ≈ AtA+C*C'
            @test F1\b ≈ x
            #Test in-place downdate
            CHOLMOD.lowrankdowndate!(F1, C)
            @test Array(sparse(F1)) ≈ AtA
            @test F1\b ≈ x0

            @test C == Ctest    #Make sure C didn't change
        end
    end
end

@static if COMPREHENSIVE
@testset "low rank update of a complex factorization, Ti = $Ti2" for Ti2 in core_itypes
    A = SparseMatrixCSC{Complex{Tv},Ti2}(Complex{Tv}[4 1 0; 1 3 1; 0 1 2])
    b = Complex{Tv}[1, 2, 3]
    F = cholesky(A)
    c = Complex{Tv}[1, 0, 0]
    @test_throws "only of real factorizations" CHOLMOD.lowrankupdate(F, c)
    @test_throws "only of real factorizations" CHOLMOD.lowrankdowndate(F, c)
    @test_throws ArgumentError CHOLMOD.lowrankupdate!(F, c)
    @test_throws ArgumentError CHOLMOD.lowrankdowndate!(F, c)
    @test sparse(F) ≈ A
    @test F \ b ≈ Matrix(A) \ b
    # a complex update of a real factorization promotes to a complex one
    @test_throws ArgumentError CHOLMOD.lowrankupdate(cholesky(real(A)), c)
end
end

@testset "Non-positive definite matrices" begin
    A = sparse(Tv[1 2; 2 1])
    B = sparse(Complex{Tv}[1 2; 2 1])
    for M in (Symmetric(A), Hermitian(B), (@static COMPREHENSIVE ? (B,) : ())...)
        F = cholesky(M; check = false)
        @test_throws PosDefException cholesky(M)
        @test_throws PosDefException cholesky!(F, M)
        @test !issuccess(cholesky(M; check = false))
        @test !issuccess(cholesky!(F, M; check = false))
    end
    A = sparse(Tv[0 0; 0 0])
    B = sparse(Complex{Tv}[0 0; 0 0])
    for M in (A, Hermitian(B), (@static COMPREHENSIVE ? (B, Symmetric(A)) : ())...)
        F = ldlt(M; check = false)
        @test_throws ZeroPivotException ldlt(M)
        @test_throws ZeroPivotException ldlt!(F, M)
        @test !issuccess(ldlt(M; check = false))
        @test !issuccess(ldlt!(F, M; check = false))
    end
end

@testset "failed column in PosDefException and ZeroPivotException, Ti = $Ti2" for Ti2 in (@static COMPREHENSIVE ? itypes : core_itypes)
    for T in (@static COMPREHENSIVE ? eachonce(Ti2, (ComplexF32, Tv)) : (Tv,))
        # CHOLMOD's 0-based failed column is reported 1-based, as dense `cholesky` does
        A = SparseMatrixCSC{T,Ti2}(sparse(Diagonal(T[1, 1, -1])))
        @test_throws PosDefException(3) cholesky(A; perm=1:3)
        F = cholesky(A; perm=1:3, check=false)
        @test_throws PosDefException(3) cholesky!(F, A)
        @test_throws PosDefException(3) F \ ones(T, 3)
        @test_throws PosDefException(3) F \ ones(Complex{Float32}, 3)
        @test_throws PosDefException(3) ldiv!(zeros(T, 3), F, ones(T, 3))
        Z = SparseMatrixCSC{T,Ti2}(sparse(Diagonal(T[1, 0, 1])))
        @test_throws ZeroPivotException(2) ldlt(Z; perm=1:3)
        G = ldlt(Z; perm=1:3, check=false)
        @test_throws ZeroPivotException(2) ldlt!(G, Z)
        @test_throws ZeroPivotException(2) G \ ones(T, 3)
    end
end

@testset "cholesky! and ldlt! reject a non-Hermitian matrix, Ti = $Ti2" for Ti2 in (@static COMPREHENSIVE ? itypes : core_itypes)
    for T in (Tv, (@static COMPREHENSIVE ? (Complex{Tv},) : ())...)
        A = SparseMatrixCSC{T,Ti2}(T[4 1 0; 1 3 1; 0 1 2])
        N = SparseMatrixCSC{T,Ti2}(T[4 1 0; 0 3 1; 0 0 2])
        b = T[1, 2, 3]
        for (f, f!) in ((cholesky, cholesky!), (ldlt, ldlt!))
            F = f(A)
            @test_throws ArgumentError f(N)
            @test_throws "not symmetric/Hermitian" f!(F, N)
            @test mismatch(sparse(F), Matrix(A); Ti=Ti2, approx=true) === nothing
            @test F \ b ≈ Matrix(A) \ b
        end
    end
end

@testset "det and logdet keep the sign of D, Ti = $Ti2" for Ti2 in (@static COMPREHENSIVE ? itypes : core_itypes)
    for T in ((@static COMPREHENSIVE ? eachonce(Ti2, (ComplexF32,)) : ())..., Tv, Complex{Tv})
        A = SparseMatrixCSC{T,Ti2}(sparse(Diagonal(T[2, -3, 1])))
        F = ldlt(A)
        @test det(F) ≈ -6
        @test logabsdet(F)[1] ≈ log(6)
        @test logabsdet(F)[2] ≈ -1
        if T <: Real
            @test_throws DomainError logdet(F)
        else
            @test logdet(F) ≈ log(6) + π*im
        end
        P = SparseMatrixCSC{T,Ti2}(T[4 1 0; 1 3 1; 0 1 2])
        @test det(ldlt(P)) ≈ 18
        @test logdet(ldlt(P)) ≈ log(18)
        @test logabsdet(cholesky(P))[1] ≈ log(18)
        @test det(cholesky(P)) ≈ 18
        # an indefinite matrix with off-diagonal entries and a permutation
        M = SparseMatrixCSC{T,Ti2}(T[4 1 0; 1 -3 1; 0 1 2])
        @test det(ldlt(M)) ≈ -30
        # an overflowing determinant is ±Inf with no NaN part
        big = floatmax(real(T)) / 4
        H = SparseMatrixCSC{T,Ti2}(sparse(Diagonal(T[big, big])))
        @test det(cholesky(H)) === T(Inf)
        @test det(ldlt(H)) === T(Inf)
        @test det(ldlt(-H)) === T(Inf)
        @test typeof(det(F)) === T
    end
    # a downdate that makes the matrix indefinite
    A = SparseMatrixCSC{Tv,Ti2}(Tv[4 1 0; 1 3 1; 0 1 2])
    v = Tv[0, 0, 2]
    G = CHOLMOD.lowrankdowndate(cholesky(A), v)
    @test det(G) ≈ det(Matrix(A) - v*v') ≈ -26
    @test_throws DomainError logdet(G)
end

@static if COMPREHENSIVE
@testset "permutation handling" begin
    @testset "default permutation" begin
        # Assemble arrow matrix
        A = sparse((@static COMPREHENSIVE ? 5 : Tv(5))*I,3,3)
        A[:,1] .= 1; A[1,:] .= A[:,1]

        # Ensure cholesky eliminates the fill-in
        @test cholesky(A).p[1] != 1
    end

    @testset "user-specified permutation" begin
        n = 100
        # an arrow matrix, which the default ordering permutes
        A = sparse(Tv(n)*I, n, n); A[:, 1] .= 1; A[1, :] .= 1; A[1, 1] = n
        @test cholesky(A, perm=1:n).p == 1:n
        # unless the analysis may prefer its own ordering
        @test CHOLMOD.symbolic(Sparse(A); perm=1:n, userperm_only=false).p != 1:n
    end

    @testset "invalid permutation, Ti = $Ti2" for Ti2 in core_itypes
        A = SparseMatrixCSC{Tv,Ti2}(Tv[4 1 0; 1 3 1; 0 1 2])
        for f in (cholesky, ldlt)
            for p in ([1, 1, 2], [0, 1, 2], [1, 2, 4])
                @test_throws ArgumentError f(A; perm=p)
            end
            @test_throws DimensionMismatch f(A; perm=[1, 2])
            @test_throws DimensionMismatch f(A; perm=1:4)
        end
        @test_throws BoundsError CHOLMOD.analyze_p(Sparse(A), Ti2[0, 1, 2, 3])
    end

    @testset "analyze_p and factorize! convert their arguments, Ti = $Ti2" for Ti2 in core_itypes
        A = SparseMatrixCSC{Tv,Ti2}(Tv[4 1 0; 1 3 1; 0 1 2])
        b = Tv[1, 2, 3]
        S = Sparse(A)
        Tp = Ti2 === Int32 ? Int64 : Int32
        @test_throws BoundsError CHOLMOD.analyze_p(S, Tp[0, 1])
        F = CHOLMOD.analyze_p(S, Tp[2, 1, 0])
        @test F.p == [3, 2, 1]
        @test CHOLMOD.factorize!(S, F) \ b ≈ Matrix(A) \ b
        S32 = Sparse(SparseMatrixCSC{Float32,Ti2}(2A))
        @test CHOLMOD.factorize!(S32, F) \ b ≈ Matrix(2A) \ b
        @test CHOLMOD.factorize_p!(S32, 1, F) \ b ≈ (Matrix(2A) + I) \ b
        @test F.p == [3, 2, 1]
    end
end
end

@testset "wrapped sparse matrices" begin
    A = fixture(Tv, 10, 10); A = A'A + I
    @test issuccess(cholesky(view(A, :, :)))
    @test issuccess(cholesky(Symmetric(view(A, :, :))))
    @test_throws ErrorException cholesky(view(A, :, :), RowMaximum())
    @test issuccess(cholesky(A, NoPivot()))
    @test issuccess(cholesky(view(A, :, :), NoPivot()))

    # each wrapper once, and in comprehensive mode each of them with the other element type or factorization
    cases = ((Tv, 1, cholesky), (Tv, 3, cholesky))
    @static COMPREHENSIVE && (cases = (cases..., (Complex{Tv}, 1, ldlt), (Complex{Tv}, 3, cholesky), (Tv, 2, ldlt)))
    for T in (Tv, (@static COMPREHENSIVE ? (Complex{Tv},) : ())...)
        B = fixture(T, 10, 10); B = B'B + I; b = T.(1:10) .+ (T <: Real ? 0 : im) .* (10:-1:1)
        for k in 1:3, f in (cholesky, ldlt)
            (T, k, f) in cases || continue
            W = (B', transpose(B), Hermitian(view(B, 1:8, 1:8)))[k]
            F = f(W)
            @test F isa CHOLMOD.Factor{T}
            @test Matrix(W) * (F \ b[1:size(W, 1)]) ≈ b[1:size(W, 1)]
        end
        F = cholesky(B)
        X = Matrix(fixture(T, 10, 2))
        @test ldiv!(F, copy(X)) ≈ F \ X
        @test ldiv!(F, copy(b)) ≈ F \ b
        @test ldiv!(F', copy(b)) ≈ F \ b
        # inv factorizes with CHOLMOD, also when cholesky fails and ldlt takes over
        for H in (Hermitian(B), Hermitian(B - 10I))
            @test factorize(H) isa CHOLMOD.Factor{T}
            @test inv(H) ≈ inv(Matrix(H))
        end
    end
    # the transpose of a complex matrix
    Bc = SparseMatrixCSC{Complex{Tv},Ti}(Complex{Tv}[4 im 0; -im 3 1; 0 1 2])
    bc = Complex{Tv}[1 + im, 2 - im, 3im]
    F = ldlt(transpose(Bc))
    @test F isa CHOLMOD.Factor{Complex{Tv}}
    @test transpose(Bc) * (F \ bc) ≈ bc
    @test Bc * ldiv!(transpose(F), copy(bc)) ≈ bc
    C = fixture(Complex{Tv}, 10, 10); C = C + transpose(C)
    for S in (Symmetric(C), (@static COMPREHENSIVE ? (Symmetric(view(C, 1:8, 1:8)),) : ())...), f in (cholesky, (@static COMPREHENSIVE ? (ldlt,) : ())...)
        @test_throws "Hermitian" f(S)
    end
end

@static if COMPREHENSIVE
@testset "solve with adjoint factorization and adjoint rhs" begin
    n = 10
    A = fixture(Tv, n, n)
    A = A'A + 10I

    B = Matrix(fixture(Float64, n, 2))
    Bt = Matrix(B')
    Bts = sparse(B')

    F = cholesky(A)'
    @test F \ B ≈ F \ Bt'
    @test F \ B ≈ F \ Bts'
    @test issparse(F \ Bts')
end
end

@testset "adjoint and transpose factorization with a sparse rhs, Ti = $Ti2" for Ti2 in (@static COMPREHENSIVE ? itypes : core_itypes)
    for T in (Tv, (@static COMPREHENSIVE ? (Complex{Tv},) : ())...)
        A = SparseMatrixCSC{T,Ti2}(T[4 1 0; 1 3 1; 0 1 2])
        F = cholesky(A)
        # a symmetric square rhs, which `Sparse` would otherwise mark symmetric
        S = sparse(T[1 2 0; 2 1 0; 0 0 5])
        N = fixture(T, 3, 5)
        v = fixturevec(T, 3)
        for op in (@static COMPREHENSIVE ? eachonce(Ti2, T <: Real ? (transpose, adjoint) : (adjoint, transpose)) : (adjoint,)),
                M in (op(Matrix(A)),)
            for B in (S, N)
                X = op(F) \ B
                @test X isa SparseMatrixCSC{T}
                @test mismatch(X, M \ Matrix(B); Ti=Ti2, approx=true) === nothing
            end
            x = op(F) \ v
            @test x isa SparseVector{T}
            @test mismatch(x, M \ Vector(v); Ti=Ti2, approx=true) === nothing
        end
    end
    # the transpose of a complex factorization is not its adjoint
    Ac = SparseMatrixCSC{Complex{Tv},Ti2}(Complex{Tv}[4 im 0; -im 3 1; 0 1 2])
    Nc = fixture(Complex{Tv}, 3, 5)
    Xc = transpose(cholesky(Ac)) \ Nc
    @test Xc isa SparseMatrixCSC{Complex{Tv}}
    @test transpose(Ac) * Xc ≈ Nc
end

@static if COMPREHENSIVE
@testset "copy and deepcopy are independent, Ti = $Ti2" for Ti2 in itypes
    A = SparseMatrixCSC{Tv,Ti2}(Tv[4 1 0; 1 3 1; 0 1 2])
    b = Tv[1, 2, 3]
    x = Matrix(A) \ b
    F = cholesky(A)
    G, H = copy(F), deepcopy(F)
    cholesky!(F, 2A)
    @test G \ b ≈ x
    @test H \ b ≈ x
    @test getfield(H, :ptr) != getfield(F, :ptr)
    @test copy(F') \ b ≈ x / 2
    S = CHOLMOD.Sparse(A)
    @test getfield(deepcopy(S), :ptr) != getfield(S, :ptr)
end

@testset "getindex with unsorted or unpacked buffers (#758), Ti = $Ti" begin
    # the product of two matrices with sorted row indices need not be sorted
    A = sparse(Ti[2, 1, 2], Ti[1, 2, 2], Tv[1, 2, 3])
    S = CHOLMOD.Sparse(A)
    P = S'S
    @test Array(P) == Matrix(sparse(P)) == Matrix(A'A)
    @test P[1, 2] == (A'A)[1, 2]
    @test_throws BoundsError P[0, 1]
    @test_throws BoundsError P[1, 3]

    # a matrix that is both unsorted and unpacked: room for three entries is
    # reserved in every column, column 1 stores rows 3 and 1 in that order,
    # column 2 stores row 2 and column 3 is empty
    U = CHOLMOD.allocate_sparse(3, 3, 9, false, false, 0, Tv, Ti)
    s = unsafe_load(CHOLMOD.typedpointer(U))
    unsafe_wrap(Array, s.p, 4) .= Ti[0, 3, 6, 9]
    unsafe_wrap(Array, s.nz, 3) .= Ti[2, 1, 0]
    rowval = unsafe_wrap(Array, s.i, 9)
    nzval = unsafe_wrap(Array, Ptr{Tv}(s.x), 9)
    rowval[1], nzval[1] = 2, 10 # U[3, 1]
    rowval[2], nzval[2] = 0, 20 # U[1, 1]
    rowval[4], nzval[4] = 1, 30 # U[2, 2]
    @test Array(U) == Tv[20 0 0; 0 30 0; 10 0 0]
    # the slots after each column's entries are not stored entries of the matrix
    for k in (3, 5, 6, 7, 8, 9)
        rowval[k], nzval[k] = 0, 99
    end
    @test Array(U) == Tv[20 0 0; 0 30 0; 10 0 0]
    M = SparseMatrixCSC(U)
    @test M == sparse(Tv[20 0 0; 0 30 0; 10 0 0]) && nnz(M) == 3
    @test sparse(U) == M
    V = CHOLMOD.allocate_sparse(3, 1, 3, true, false, 0, Tv, Ti)
    s = unsafe_load(CHOLMOD.typedpointer(V))
    unsafe_wrap(Array, s.p, 2) .= Ti[0, 3]
    unsafe_store!(s.nz, 1)
    unsafe_wrap(Array, s.i, 3) .= Ti[1, 0, 2]
    unsafe_wrap(Array, Ptr{Tv}(s.x), 3) .= Tv[5, 99, 99]
    @test sparsevec(V) == sparsevec([2], Tv[5], 3) && nnz(sparsevec(V)) == 1
    @static if COMPREHENSIVE
    # a conversion to another element type keeps the column counts of an unpacked matrix
    @test Array(convert(CHOLMOD.Sparse{Float32,Ti}, U)) == Float32[20 0 0; 0 30 0; 10 0 0]
    # a column of more than 16 unsorted entries is sorted on conversion too
    V = CHOLMOD.allocate_sparse(20, 1, 20, false, true, 0, Tv, Ti)
    s = unsafe_load(CHOLMOD.typedpointer(V))
    unsafe_wrap(Array, s.p, 2) .= Ti[0, 20]
    unsafe_wrap(Array, s.i, 20) .= 19:-1:0
    unsafe_wrap(Array, Ptr{Tv}(s.x), 20) .= 1:20
    @test mismatch(sparse(V), reshape(Tv[20:-1:1;], 20, 1); Ti=Ti) === nothing
    end
end
end

@testset "an error is reported with its own message, not that of an earlier one" begin
    # as if an unchecked call, such as a free in a finalizer, had reported an error
    task_local_storage(:cholmod_error_message, "an earlier error")
    S = CHOLMOD.Sparse(Symmetric(sparse(Tv[2 1; 1 2])))
    @test_throws CHOLMOD.CHOLMODException("input matrix must be unsymmetric") CHOLMOD.aat(S, Ti[], 1)
    # and a call that succeeds leaves no message behind
    task_local_storage(:cholmod_error_message, "an earlier error")
    CHOLMOD.Sparse(sparse(Tv[2 1; 1 2]))
    @test !haskey(task_local_storage(), :cholmod_error_message)
end

@testset "converting a Dense whose columns are padded copies its entries" begin
    # two rows, but columns three slots apart
    D = CHOLMOD.allocate_dense(2, 2, 3, Float32)
    buf = unsafe_wrap(Array, Ptr{Float32}(unsafe_load(CHOLMOD.structpointer(D)).x), (3, 2))
    buf .= Float32[1 4; 2 5; 99 99]
    @test Matrix(D) == Float32[1 4; 2 5]
    E = convert(CHOLMOD.Dense{Float64}, D)
    @test Matrix(E) == [1.0 4; 2 5]
    @test unsafe_load(CHOLMOD.structpointer(E)).d == 2
end

@testset "rcond (#118)" begin
    D = SparseMatrixCSC{Tv,Ti}(sparse(Diagonal(Tv[1, 2, 4])))
    # exact for a diagonal matrix, and the same estimate from LL' and LDL'
    @test CHOLMOD.rcond(cholesky(D)) === 0.25
    @test CHOLMOD.rcond(ldlt(D)) === 0.25
    @static if COMPREHENSIVE
    # 1-by-1 and singular special cases
    @test CHOLMOD.rcond(cholesky(SparseMatrixCSC{Tv,Ti}(sparse(Diagonal(Tv[3]))))) === 1.0
    S = SparseMatrixCSC{Tv,Ti}(sparse(Diagonal(Tv[1, 0])))
    @test CHOLMOD.rcond(cholesky(S; check=false)) === 0.0
    # the estimate never reports a matrix as worse conditioned than it is
    B = fixture(Tv, 20, 20)
    C = SparseMatrixCSC{Tv,Ti}(B*B' + 20I)
    @test CHOLMOD.rcond(cholesky(C)) >= 1/cond(Matrix{Float64}(C), 2) - sqrt(eps(Tv))
    end
end

@static if COMPREHENSIVE
@testset "CHOLMOD.Dense is strided over its data" begin
    M = Tv[1 2; 3 4]
    D = CHOLMOD.Dense(M)
    @test pointer(D) isa Ptr{Tv}
    @test Base.unsafe_convert(Ptr{Tv}, D) == pointer(D)
    @test strides(D) == (1, 2)
    @test Base.elsize(D) == sizeof(Tv)
    @test IndexStyle(D) == IndexLinear()
    @test mismatch(sparse(D), M; Ti=Int) === nothing
    @test_throws DimensionMismatch Vector(D)
    # copied back in column-major order, converting the elements
    @test copyto!(Base.zeros(Complex{Tv}, 2, 2), D) == M
    P = PermutedDimsArray(Base.zeros(Tv, 2, 2), (2, 1))
    @test copyto!(P, D) == M
    @test D * Tv[1, 1] == M * Tv[1, 1]
    @test D * D == M * M
    # a `Dense` destination receives the solution in its data
    A = SparseMatrixCSC{Tv,Ti}(Tv[4 1 0; 1 3 1; 0 1 2])
    b = Tv[1, 2, 3]
    X = CHOLMOD.Dense(Base.zeros(Tv, 3))
    @test ldiv!(X, cholesky(A), CHOLMOD.Dense(b)) === X
    @test Vector(X) ≈ Matrix(A) \ b
    @test CHOLMOD.check_dense(X)
end

@testset "low-rank updates reject a V with the wrong number of rows" begin
    F = cholesky(SparseMatrixCSC{Tv,Ti}(Tv[4 0 0; 0 4 0; 0 0 4]))
    for V in (Base.ones(Tv, 5, 1), Base.ones(Tv, 2, 1), sparse(Base.ones(Tv, 5, 1)), Base.ones(Tv, 5))
        @test_throws DimensionMismatch CHOLMOD.lowrankupdate(F, V)
        @test_throws DimensionMismatch CHOLMOD.lowrankdowndate(F, V)
        G = copy(F)
        @test_throws DimensionMismatch CHOLMOD.lowrankupdate!(G, V)
        @test_throws DimensionMismatch CHOLMOD.lowrankdowndate!(G, V)
        @test sparse(G) == sparse(F)
    end
    @static if COMPREHENSIVE
    G = copy(F)
    @test_throws DimensionMismatch CHOLMOD.lowrankupdowndate!(G, CHOLMOD.Sparse(sparse(Base.ones(Tv, 5, 1))), Cint(1))
    @test sparse(G) == sparse(F)
    # an update of another precision is converted to the one of the factor; a constant
    # column needs no permutation
    c = Base.ones(Float32, 3, 1)
    @test CHOLMOD.lowrankupdowndate!(G, CHOLMOD.Sparse(sparse(c)), Cint(1)) === G
    @test sparse(G) ≈ sparse(F) + c*c'
    end
end

@testset "copy takes the lock of the source" begin
    A = SparseMatrixCSC{Tv,Ti}(Tv[4 1 0; 1 3 1; 0 1 2])
    b = Tv[1, 2, 3]
    F = cholesky(A)
    lock(F.lock)
    t = @async copy(F)
    yield()
    @test !istaskdone(t)
    unlock(F.lock)
    @test timedwait(() -> istaskdone(t), 60; pollint=0.001) === :ok
    @test fetch(t) \ b ≈ Matrix(A) \ b
end

@static if COMPREHENSIVE
@testset "solves do not take the lock" begin
    A = SparseMatrixCSC{Tv,Ti}(Tv[4 1 0; 1 3 1; 0 1 2])
    b = Tv[1, 2, 3]
    F = cholesky(A)
    x = Matrix(A) \ b
    solves = (() -> F \ b ≈ x,
              () -> ldiv!(similar(b), F, b) ≈ x,
              () -> ldiv!(similar(b), F', b) ≈ x,
              () -> ldiv!(zeros(Tv, 3, 2), F, [b 2b]) ≈ [x 2x])
    tasks = @lock F.lock begin
        spawned = [Threads.@spawn(f()) for f in solves]
        @test timedwait(() -> all(istaskdone, spawned), 60; pollint=0.001) === :ok
        spawned
    end
    @test all(fetch, tasks)
end
end
end

end # module
