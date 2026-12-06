# This file is a part of Julia. License is MIT: https://julialang.org/license

module SparseIndexingTests

using Test
using SparseArrays
using SparseArrays: getcolptr, nonzeroinds, _show_with_braille_patterns
using LinearAlgebra
using Random
using Test: guardseed
include("testhelpers.jl")

@testset "getindex" begin
    ni = 23
    nj = 32
    a116 = reshape(1:(ni*nj), ni, nj)
    # `Float64` matrices, whose kernels the other suites compile too
    a116 = Matrix{Float64}(a116)
    s116 = sparse(a116)

    ad116 = diagm(0 => diag(a116))
    sd116 = sparse(ad116)

    # the fixture has more rows than columns, an empty row and column and a stored zero
    f116 = fixture(Float64, 9, 7)

    for (aa116, ss116) in ((a116, s116), (Matrix(f116), f116), (@static COMPREHENSIVE ? ((ad116, sd116),) : ())...)
        ij=11; i=3; j=3
        @test ss116[ij] == aa116[ij]
        @test ss116[(i,j)] == aa116[i,j]
        @test ss116[i,j] == aa116[i,j]
        @test ss116[i-1,j] == aa116[i-1,j]
        ss116[i,j] = 0
        @test ss116[i,j] == 0
        ss116[i,j] = aa116[i,j]

        @test ss116[:,:] == copy(ss116)

        @static if COMPREHENSIVE
        @test convert(SparseMatrixCSC{Float32,Int32}, ss116)[2:5,:] == convert(SparseMatrixCSC{Float32,Int32}, ss116[2:5,:])
        end

        # range indexing
        @test mismatch(ss116[i,:], aa116[i,:]) === nothing
        @test mismatch(ss116[:,j], aa116[:,j]) === nothing
        @test mismatch(ss116[i,1:2:end], aa116[i,1:2:end]) === nothing
        @test mismatch(ss116[1:2:end,j], aa116[1:2:end,j]) === nothing
        @test mismatch(ss116[i,end:-2:1], aa116[i,end:-2:1]) === nothing
        @test mismatch(ss116[end:-2:1,j], aa116[end:-2:1,j]) === nothing
        # float-range indexing is not supported
        # a linear range that starts and ends inside a column
        @test mismatch(ss116[ij:end-ij], aa116[ij:end-ij]) === nothing

        # sorted vector indexing
        @test mismatch(ss116[i,[3:2:end-3;]], aa116[i,[3:2:end-3;]]) === nothing
        @test mismatch(ss116[[3:2:end-3;],j], aa116[[3:2:end-3;],j]) === nothing
        @test mismatch(ss116[i,[end-3:-2:1;]], aa116[i,[end-3:-2:1;]]) === nothing
        @test mismatch(ss116[[end-3:-2:1;],j], aa116[[end-3:-2:1;],j]) === nothing

        # unsorted vector indexing with repetition
        p = [4, 1, 2, 3, 2, 6]
        @test mismatch(ss116[p,:], aa116[p,:]) === nothing
        @test mismatch(ss116[:,p], aa116[:,p]) === nothing
        @test mismatch(ss116[p,p], aa116[p,p]) === nothing

        # bool indexing
        li = (1:size(aa116,1)) .% 3 .!= 1
        lj = (1:size(aa116,2)) .% 4 .< 2
        @test mismatch(ss116[li,j], aa116[li,j]) === nothing
        @static if COMPREHENSIVE
        @test mismatch(ss116[li,:], aa116[li,:]) === nothing
        @test mismatch(ss116[:,lj], aa116[:,lj]) === nothing
        end
        @test mismatch(ss116[i,lj], aa116[i,lj]) === nothing
        @test mismatch(ss116[li,lj], aa116[li,lj]) === nothing

        # empty indices
        for empty in (1:0, Int[])
            @test mismatch(ss116[empty,:], aa116[empty,:]) === nothing
            @test mismatch(ss116[:,empty], aa116[:,empty]) === nothing
            @static if COMPREHENSIVE
            @test mismatch(ss116[empty,lj], aa116[empty,lj]) === nothing
            @test mismatch(ss116[li,empty], aa116[li,empty]) === nothing
            end
            @test mismatch(ss116[empty,empty], aa116[empty,empty]) === nothing
        end

        # out of bounds indexing
        @test_throws BoundsError ss116[0, 1]
        @test_throws BoundsError ss116[end+1, 1]
        @test_throws BoundsError ss116[1, 0]
        @test_throws BoundsError ss116[1, end+1]
        @test_throws BoundsError ss116[:, 0]
        @test_throws BoundsError ss116[:, end+1]
        for j in (1, (@static COMPREHENSIVE ? (1:size(s116,2), trues(size(s116, 2)), Int[]) : ())...)
            @test_throws BoundsError ss116[0:1, j]
            @test_throws BoundsError ss116[[0, 1], j]
            @test_throws BoundsError ss116[end:end+1, j]
            @test_throws BoundsError ss116[[end, end+1], j]
        end
        for i in (1, (@static COMPREHENSIVE ? (1:size(s116,1), trues(size(s116, 1)), Int[]) : ())...)
            @test_throws BoundsError ss116[i, 0:1]
            @test_throws BoundsError ss116[i, [0, 1]]
            @test_throws BoundsError ss116[i, end:end+1]
            @test_throws BoundsError ss116[i, [end, end+1]]
        end
    end

    # indexing by array of CartesianIndex (issue #30981)
    S = fixture(Float64, 5, 3)
    inds_sparse = S[findall(S .> 6)]
    M = Matrix(S)
    inds_dense = M[findall(M .> 6)]
    @test mismatch(inds_sparse, inds_dense) === nothing
    inds_out = Array([CartesianIndex(1, 1), CartesianIndex(0, 1)])
    @test_throws BoundsError S[inds_out]
    pop!(inds_out); push!(inds_out, CartesianIndex(1, 0))
    @test_throws BoundsError S[inds_out]
    pop!(inds_out); push!(inds_out, CartesianIndex(6, 1))
    @test_throws BoundsError S[inds_out]
    pop!(inds_out); push!(inds_out, CartesianIndex(1, 4))
    @test_throws BoundsError S[inds_out]

    @testset "indices lowered by to_indices (issue #42), $T" for T in (Float64, ComplexF64)
        A = fixture(T, 6, 6); c = isodd.(1:6)
        # The standard run indexes a real matrix and the adjoint of a complex one. The
        # wrappers take the complex matrix, whose adjoint differs from its transpose; every
        # form meets the plain matrix and one of the wrappers.
        for b in (T <: Real ? 1 : (@static COMPREHENSIVE ? (1:3) : 3))
            B = (A, transpose(A), A')[b]
            for I in ((1, c), (c, :), (c, c), (:, :), (2:5, c), (1, AllBut(3)), (AllBut(2), AllBut(3)),
                      (CartesianIndex(2), CartesianIndex(3)), (c, 2), (@static COMPREHENSIVE ?
                      ((:, c), ([3, 1], c), (AllBut(2), c), (Int32(2), Int32(3))) : ())...)[1+(isodd(b) ⊻ (T <: Real)):2:end]
                @test which(getindex, Base.typesof(B, I...)).module === SparseArrays
                @test B[I...] == B[to_indices(B, I)...] == Array(B)[I...]
                @test B[I...] isa Union{T,SparseVector{T,Int},SparseMatrixCSC{T,Int}}
            end
            @test B[5] == B[CartesianIndex(5, 1)] == B[5, 1, 1] == Array(B)[5]
            # a column conjugates under an adjoint, whichever forms the stride leaves to it
            @test mismatch(B[c, 2], Array(B)[c, 2]) === nothing
            # masks of the wrong length throw as they do for dense arrays
            @test_throws BoundsError B[trues(7), 1]
            @test_throws BoundsError B[1, trues(7)]
        end
        if T <: Real
        x = A[:, 1]; m = A .!= 0
        @test A[to_indices(A, (m,))...] == Array(A)[m]
        @static if COMPREHENSIVE
        @test A[to_indices(A, (vec(m),))...] == Array(A)[m]
        # a vector of `CartesianIndex{1}` indexes a row or a column, as for a dense matrix
        C = sparse([1.0 2 0; 0 3 4]); D = Array(C)
        @test mismatch(C[[CartesianIndex(1)], [1, 2]], D[[CartesianIndex(1)], [1, 2]]) === nothing
        # a matrix of rows of an adjoint indexes as it does for the plain matrix
        @test mismatch(C'[[1 2; 3 1], 2], D'[[1 2; 3 1], 2]) === nothing
        end
        @test A[1:2, :][false:true, c] == Array(A)[1:2, :][false:true, c]
        @static if COMPREHENSIVE
        M = sparse([1.0 2 0; 0 3 4])
        @test mismatch(M[false:true, 2], Array(M)[false:true, 2]) === nothing
        end
        @test which(getindex, typeof.((x, AllBut(2)))).module === SparseArrays
        @test x[AllBut(2)] == Array(x)[AllBut(2)]
        @test x[to_indices(x, (c,))...] == Array(x)[c]
        @test_throws BoundsError x[trues(7)]
        end
    end

    @static if COMPREHENSIVE
    @testset "StepRangeLen row ranges" begin
        A = sparse([1.0 2 0; 0 3 4]); D = Matrix(A)
        for I in (StepRangeLen(2, -1, 2), StepRangeLen(1, 0, 3))
            @test mismatch(A[I, :], D[I, :]) === nothing
        end
    end
    end

    # workaround issue #7197: comment out let-block
    #let S = SparseMatrixCSC(3, 3, UInt8[1,1,1,1], UInt8[], Int64[])
    S1290 = @static COMPREHENSIVE ? SparseMatrixCSC(3, 3, UInt8[1,1,1,1], UInt8[], Int64[]) : spzeros(3, 3)
        S1290[1,1] = 1
        # more hits than stored entries, from a repeated index
        @test mismatch(S1290[[1,1]], eltype(S1290)[1, 1]) === nothing
        S1290[5] = 2
        S1290[end] = 3
        @test S1290[end] == (S1290[1] + S1290[2,2])
        @test 6 == sum(diag(S1290))
        @test mismatch(S1290[[3,1],1], Array(S1290)[[3,1],1]) === nothing
        @static if COMPREHENSIVE
        @test S1290[[3,1],1] isa SparseVector{eltype(S1290),eltype(rowvals(S1290))}
        end

        # check that indexing with an abstract array returns matrix
        # with same colptr and rowval eltypes as input. Tests PR 24548
        r1 = S1290[[5,9]]
        r2 = S1290[[1 2;5 9]]
        @test isa(r1, SparseVector{eltype(S1290),eltype(rowvals(S1290))})
        @test isa(r2, SparseMatrixCSC{eltype(S1290),eltype(rowvals(S1290))})
    # end

    @static if COMPREHENSIVE
    @testset "index arrays that are not vectors or matrices" begin
        A = sparse([1.0 2 0; 0 3 4]); D = Array(A)
        I3 = reshape([1, 3, 4, 6, 1, 3, 4, 6], 2, 2, 2)
        @test A[I3] == D[I3] && A[I3] isa Array{Float64,3}
        C3 = reshape([CartesianIndex(1, 1), CartesianIndex(2, 3)], 1, 1, 2)
        @test A[C3] == D[C3]
        # a `CartesianIndex` with trailing ones is lowered as for a dense matrix, and an
        # element that is not an index throws as it does there
        T3 = reshape([CartesianIndex(1, 2, 1), CartesianIndex(2, 3, 1)], 1, 1, 2)
        @test A[T3]::Array{Float64,3} == D[T3]
        for X in (reshape(Any[true], 1, 1, 1), reshape(Any[1.0], 1, 1, 1))
            @test_throws ArgumentError A[X]
        end
        # a stored entry is copied; only an unstored one needs a `zero`
        As = SparseMatrixCSC(1, 1, [1, 2], [1], ["a"])
        @test As[fill(1)] == fill("a")
        # the zero of an entry that is not stored may be of another type, as in `Array(A)`
        Av = sparse([1], [1], [Variable(1)], 1, 2)
        @test Av[reshape([1, 2], 1, 1, 2)]::Array{Expression,3} == Array(Av)[reshape([1, 2], 1, 1, 2)]
        # the error is about the vector, not a matrix made of it
        @test_throws "SparseVector" sparse([1, 2, 3])[reshape([1, 4], 1, 1, 2)]
    end
    end

    @testset "empty sparse matrix indexing" begin
        for k = (@static COMPREHENSIVE ? (0:3) : (3,))
            @test issparse(spzeros(k,0)[:])
            @test isempty(spzeros(k,0)[:])
            @test issparse(spzeros(0,k)[:])
            @test isempty(spzeros(0,k)[:])
        end
    end
end

@testset "setindex" begin
    a = spzeros(10, 10)
    @static if COMPREHENSIVE
    @test count(!iszero, a) == count((!iszero).(a)) == 0
    @test count(!iszero, a') == count((!iszero).(a')) == 0
    @test count(!iszero, transpose(a)) == count(transpose((!iszero).(a))) == 0
    end
    a[1,:] .= 1
    @static if COMPREHENSIVE
    @test count(!iszero, a) == count((!iszero).(a)) == 10
    @test count(!iszero, a, init=2) == count((!iszero).(a), init=2) == 12
    @test count(!iszero, a, init=Int128(2))::Int128 == 12
    @test count(!iszero, a') == count(((!iszero).(a))') == 10
    @test count(!iszero, transpose(a)) == count(transpose((!iszero).(a))) == 10
    end
    @test a[1,:] == sparse(fill(1,10))
    a[:,2] .= 2
    @static if COMPREHENSIVE
    @test count(!iszero, a) == count((!iszero).(a)) == 19
    end
    @test a[:,2] == sparse(fill(2,10))
    b = copy(a)

    # Zero-assignment behavior of setindex!(A, v, i, j)
    a[1,3] = 0
    @test nnz(a) == 19
    @test count(!iszero, a) == 18
    a[2,1] = 0
    @test nnz(a) == 19
    @test count(!iszero, a) == 18

    # Zero-assignment behavior of setindex!(A, v, I, J)
    a[1,:] .= 0
    @test nnz(a) == 19
    @test count(!iszero, a) == 9
    a[2,:] .= 0
    @test nnz(a) == 19
    @test count(!iszero, a) == 8
    a[:,1] .= 0
    @test nnz(a) == 19
    @test count(!iszero, a) == 8
    a[:,2] .= 0
    @test nnz(a) == 19
    @test count(!iszero, a) == 0
    a = copy(b)
    a[:,:] .= 0
    @test nnz(a) == 19
    @test count(!iszero, a) == 0

    @testset "ranged -0.0 (#891)" begin
        A = spzeros(3, 3)
        A[1:2, 1:2] .= -0.0     # stored, as by A[i, j] = -0.0
        A[3, :] .= 0
        @test nnz(A) == 4 && all(signbit, nonzeros(A))
        @static if COMPREHENSIVE
        A = spzeros(BigFloat, 3, 3)
        A[1:2, 1:2] .= 0
        @test nnz(A) == 0
        A[1:2, 1:2] .= -big(0.0)
        @test nnz(A) == 4 && all(signbit, nonzeros(A))
        # an eltype with no `zero`
        B = sparse([1, 2], [1, 1], Any[1, 2.5], 3, 3)
        B[1:2, 3] .= 7
        B[1, 1:3] .= 7
        @test nnz(B) == 5 && B[1, :] == [7, 7, 7] && B[2, 3] === 7
        end
    end

    @testset "first insertion between stored rows" begin
        A = sparse([1, 3, 1, 3], [1, 1, 3, 3], [1.0, 3.0, 7.0, 9.0], 3, 3)
        D = Matrix(A)
        A[2, 1:3] .= 5.0    # column 1 inserts before its last stored row is merged
        D[2, 1:3] .= 5.0
        @test mismatch(A, D) === nothing && nnz(A) == 7
    end

    @static if COMPREHENSIVE
    @testset "decreasing ranges through a view" begin
        S = sparse([1.0 2 0; 0 3 4; 5 0 6]); E = Matrix(S)
        fill!(view(S, 3:-1:2, 3:-1:1), 7.0); fill!(view(E, 3:-1:2, 3:-1:1), 7.0)
        @test mismatch(S, E) === nothing
    end

    @testset "fill! of a stored block of a fixed pattern" begin
        F = SparseArrays.fixed(sparse([1.0 2 0; 3 4 0])); E = Matrix(F)
        V = view(F, 1:2, 1:2)
        @test fill!(V, 5.0) === V
        E[1:2, 1:2] .= 5.0
        @test mismatch(F, E) === nothing && SparseArrays._is_fixed(F)
    end

    @testset "scalar insertion into a buffer longer than the stored entries" begin
        S = sparse([1.0 0; 0 2]); push!(rowvals(S), 1); push!(nonzeros(S), 99.0)
        S[1, 2] = 5.0
        @test mismatch(S, [1.0 5; 0 2]) === nothing
    end
    end

    @testset "-0.0 handling in non-scalar setindex" begin
        negzeros(A) = count(v -> iszero(v) && signbit(v), nonzeros(A))
        A = spzeros(3, 3); A[1:2, 2:3] = fill(-0.0, 2, 2)
        @test nnz(A) == 4 && negzeros(A) == 4
        A = spzeros(3, 3); A[trues(3, 3)] = fill(-0.0, 9)
        @test nnz(A) == 9 && negzeros(A) == 9
        A = spzeros(3, 3); A[[2, 4]] = [-0.0, -0.0]
        @test nnz(A) == 2 && negzeros(A) == 2
        B = spzeros(2, 2); B[1, 1] = -0.0
        A = spzeros(3, 3); A[[3, 1], 1:2] = B
        @test nnz(A) == 1 && negzeros(A) == 1 && A[3, 1] === -0.0
        @static if COMPREHENSIVE
        A = spzeros(Union{Missing,Float64}, 3, 3); A[1:1, 1:1] = [missing;;]
        @test nnz(A) == 1 && ismissing(A[1, 1])
        A = sparse(1.0I, 3, 3); A[1:2, 2:3] = zeros(Int, 2, 2)
        @test nnz(A) == 3 && A[2, 2] === 0.0
        A = spzeros(BigFloat, 3, 3)
        A[1:2, 1:2] = fill(big(0), 2, 2); A[trues(3, 3)] = fill(big(0), 9); A[[3]] = [big(0)]
        @test nnz(A) == 0
        end
        A = sparse(1.0I, 3, 3); A[Int[], 1:2] = zeros(0, 2)
        @test A == I
    end

    # Zero-assignment behavior of setindex!(A, B::SparseMatrixCSC, I, J)
    a = copy(b)
    a[1:2,:] = spzeros(2, 10)
    @test nnz(a) == 19
    @test count(!iszero, a) == 8
    a[1:2,1:3] = sparse([1 0 1; 0 0 1])
    @test nnz(a) == 20
    @test count(!iszero, a) == 11
    a = copy(b)
    a[1:2,:] = let c = sparse(fill(1,2,10)); fill!(nonzeros(c), 0); c; end
    @test nnz(a) == 19
    @test count(!iszero, a) == 8
    a[1:2,1:3] = let c = sparse(fill(1,2,3)); c[1,2] = c[2,1] = c[2,2] = 0; c; end
    @test nnz(a) == 20
    @test count(!iszero, a) == 11

    a[1,:] = 1:10
    @test a[1,:] == sparse([1:10;])
    a[:,2] = 1:10
    @test a[:,2] == sparse([1:10;])

    a[1,1:0] = []
    @test a[1,:] == sparse([1; 1; 3:10])
    a[1:0,2] = []
    @test a[:,2] == sparse([1:10;])
    a[1,1:0] .= 0
    @test a[1,:] == sparse([1; 1; 3:10])
    a[1:0,2] .= 0
    @test a[:,2] == sparse([1:10;])
    a[1,1:0] .= 1
    @test a[1,:] == sparse([1; 1; 3:10])
    a[1:0,2] .= 1
    @test a[:,2] == sparse([1:10;])
    a[3,2:3] .= 1 # one stored, one new value
    @test a[3,2:3] == sparse([1; 1])
    a[5:6,1] .= 1 # only new values
    @test a[:,1] == sparse([1; 0; 0; 0; 1; 1; 0; 0; 0; 0;])
    a[2:4,2:3] .= 3 # two ranges
    @test nnz(a) == 24

    @test_throws BoundsError a[:,11] = spzeros(10,1)
    @test_throws BoundsError a[11,:] = spzeros(1,10)
    @test_throws BoundsError a[:,-1] = spzeros(10,1)
    @test_throws BoundsError a[-1,:] = spzeros(1,10)
    @test_throws BoundsError a[0:9] = spzeros(1,10)
    @test_throws BoundsError a[11,1] = 1
    @static if COMPREHENSIVE
    # an index that does not fit the index type is out of bounds too
    a8 = sparse(Int8[1], Int8[1], [1.0], 2, 2)
    @test_throws BoundsError a8[1000,1] = 1
    @test_throws BoundsError a8[1,1000] = 1
    end
    @test_throws BoundsError (a[:,11] .= 0; a)
    @test_throws BoundsError (a[11,:] .= 0; a)
    @test_throws BoundsError (a[:,-1] .= 0; a)
    @test_throws BoundsError (a[-1,:] .= 0; a)
    @test_throws BoundsError (a[0:9] .= 0; a)
    @test_throws BoundsError (a[:,11] .= 1; a)
    @test_throws BoundsError (a[11,:] .= 1; a)
    @test_throws BoundsError (a[:,-1] .= 1; a)
    @test_throws BoundsError (a[-1,:] .= 1; a)
    @test_throws BoundsError (a[0:9] .= 1; a)

    @test_throws DimensionMismatch a[1:2,1:2] = 1:3
    @test_throws DimensionMismatch a[1:2,1] = 1:3
    @test_throws DimensionMismatch a[1,1:2] = 1:3
    @test_throws DimensionMismatch a[1:2] = 1:3
end

@static if COMPREHENSIVE
@testset "setindex! of a block" begin
    A = spzeros(10, 20)
    A[1:5,1:10] .= 10
    A[1:5,1:10] .= 10
    @test count(!iszero, A) == 50
    @test A[1:5,1:10] == fill(10, 5, 10)
    A[6:10,11:20] .= 0
    @test count(!iszero, A) == 50
    A[6:10,11:20] .= 20
    @test count(!iszero, A) == 100
    @test A[6:10,11:20] == fill(20, 5, 10)
    A[4:8,8:16] .= 15
    @test count(!iszero, A) == 121
    @test A[4:8,8:16] == fill(15, 5, 9)

    ASZ = 1000
    TSZ = 800
    A = sparse([mod1(37k, ASZ) for k in 1:200], [mod1(73k, 2*ASZ) for k in 1:200], collect(1.0:200.0), ASZ, 2*ASZ)
    B = copy(A)
    nA = count(!iszero, A)
    x = A[1:TSZ, 1:(2*TSZ)]
    nx = count(!iszero, x)
    A[1:TSZ, 1:(2*TSZ)] .= 0
    nB = count(!iszero, A)
    @test nB == (nA - nx)
    A[1:TSZ, 1:(2*TSZ)] = x
    @test count(!iszero, A) == nA
    @test A == B
    A[1:TSZ, 1:(2*TSZ)] .= 10
    @test count(!iszero, A) == nB + 2*TSZ*TSZ
    A[1:TSZ, 1:(2*TSZ)] = x
    @test count(!iszero, A) == nA
    @test A == B
end
end

@testset "more stored entries than Ti counts" begin
    mk() = SparseMatrixCSC{Float64,Int8}(sparse(1.0I, 12, 12))
    E = Matrix(mk()); E[1:10, :] .= 1.0   # 122 entries fit, though nnz(S) plus the values assigned exceeds 127
    S = mk()
    @test_throws ArgumentError S[1:144] = ones(144)
    @test exact_equal(S, mk())
    @test_throws ArgumentError S[trues(12, 12)] .= 1.0
    @test exact_equal(S, mk())
    # of a repeated index only the last write is stored, so 240 values make 122 entries
    S = mk(); S[[1:10; 1:10], :] = ones(20, 12)
    @test mismatch(S, E; Ti=Int8) === nothing
    @static if COMPREHENSIVE
    S = mk()
    @test_throws ArgumentError fill!(view(S, :, :), 1.0)
    @test exact_equal(S, mk())
    # a row that is stored throughout is overwritten, though nnz(S) plus its length exceeds 127
    S = SparseMatrixCSC{Float64,Int8}(sparse(E)); fill!(view(S, 1, :), 2.0)
    E1 = copy(E); E1[1, :] .= 2.0
    @test mismatch(S, E1; Ti=Int8) === nothing
    S = mk(); S[findall(!iszero, vec(E))] = ones(122)
    @test mismatch(S, E; Ti=Int8) === nothing
    S = mk(); S[findall(!iszero, vec(E))] .= 1.0
    @test mismatch(S, E; Ti=Int8) === nothing
    S = mk()
    @test_throws ArgumentError S[:, :] = sparse(ones(12, 12))
    @test exact_equal(S, mk())
    # stored zeros of a sparse right-hand side are not counted
    V = sparse(ones(12, 12)); nonzeros(V)[1:30] .= 0
    S = mk(); S[:, :] = V
    @test mismatch(S, Matrix(V); Ti=Int8) === nothing
    # a value that a later write replaces still has to convert
    A = spzeros(Int, 1, 1)
    @test_throws InexactError A[[1, 1], [1]] = reshape([1.5, 2.0], 2, 1)
    @test nnz(A) == 0
    end
end

@testset "linear and logical setindex!" begin
    A = sparse(1.0I, 5, 5)
    lininds = 1:10
    X=reshape([trues(10); falses(15)],5,5)
    @test A[lininds] == A[X] == [1,0,0,0,0,0,1,0,0,0]
    A[lininds] = [1:10;]
    @test A[lininds] == A[X] == 1:10
    A[lininds] = zeros(Int, 10)
    @test nnz(A) == 13
    @test count(!iszero, A) == 3
    @test A[lininds] == A[X] == zeros(Int, 10)
    c = Vector(11:20); c[1] = c[3] = 0
    A[lininds] = c
    @test nnz(A) == 13
    @test count(!iszero, A) == 11
    @test A[lininds] == A[X] == c
    A = sparse(1.0I, 5, 5)
    A[lininds] = c
    @test nnz(A) == 12
    @test count(!iszero, A) == 11
    @test A[lininds] == A[X] == c

    @static if COMPREHENSIVE
    @testset "a value that does not convert" begin
        S0 = sparse([1 0 0; 0 2 0; 0 0 3])
        S = copy(S0)
        @test_throws InexactError S[[2, 4, 6]] = [7.0, 8.0, 8.5]
        @test exact_equal(S, S0)
    end
    end

    let # prevent assignment to I from overwriting UniformSampling in enclosing scope
        S = fixture(Float64, 50, 30)   # integer values, so that the sums are exact
        I = sparse([(i + 2j) % 5 == 0 for i in 1:50, j in 1:30])
        FS = Array(S)
        FI = Array(I)
        @test sparse(FS[FI]) == S[I] == S[FI]
        @test mismatch(S[I], FS[FI]) === nothing
        @test mismatch(S[FI], FS[FI]) === nothing
        @test mismatch(S[vec(FI)], FS[vec(FI)]) === nothing
        @test sum(S[FI]) + sum(S[.!FI]) == sum(S)
        @static if COMPREHENSIVE
        @test count(!iszero, I) == count(I)
        end

        sumS1 = sum(S)
        sumFI = sum(S[FI])
        nnzS1 = nnz(S)
        S[FI] .= 0
        sumS2 = sum(S)
        cnzS2 = count(!iszero, S)
        @test sum(S[FI]) == 0
        @test nnz(S) == nnzS1
        @test (sum(S) + sumFI) == sumS1

        S[FI] .= 10
        nnzS3 = nnz(S)
        @test sum(S) == sumS2 + 10*sum(FI)
        S[FI] .= 0
        @test sum(S) == sumS2
        @test nnz(S) == nnzS3
        @test count(!iszero, S) == cnzS2

        S[FI] .= [1:sum(FI);]
        @test sum(S) == sumS2 + sum(1:sum(FI))

        # density 1 draws nothing at random: every entry is stored, a third of them zeros
        S = sprand(50, 30, 1.0, k -> [Float64(i % 3) for i in 1:k])
        N = length(S) >> 2
        I = [4 * mod1(7k, N) for k in 1:N]   # 7 and 11 are coprime to N: two permutations, unsorted
        J = [mod1(11k, N) for k in 1:N]
        sumS1 = sum(S)
        sumS2 = sum(S[I])
        S[I] .= 0
        @test sum(S) == (sumS1 - sumS2)
        S[I] .= J
        @test sum(S) == (sumS1 - sumS2 + sum(J))
    end

    # setindex with a Matrix{Bool}
    Is = fill(false, 10, 10)
    Is[1, 1] = true
    Is[10, 10] = true
    A = sparse([1, 4, 7], [1, 5, 2], [1.0, 2.0, 3.0], 10, 10)
    A[Is] = [0.1, 0.5]
    @test A[1, 1] == 0.1
    @test A[10, 10] == 0.5
    A = spzeros(10, 10)
    A[Is] = [0.1, 0.5]
    @test nnz(A) == 2

    @testset "logical mask setindex!" begin
        # (2, 2) is a stored zero; the mask updates (1, 1) and (2, 2), inserts (2, 1) and
        # (4, 4), and leaves (3, 3) unstored because its value is zero
        A0 = sparse([1, 3, 2, 4, 1], [1, 1, 2, 3, 4], [1.0, 2.0, 0.0, 3.0, 4.0], 4, 4)
        M = BitMatrix([1 0 0 0; 1 1 0 0; 0 0 1 0; 0 0 0 1])
        Ms = sparse([1, 2, 2, 3, 3, 4], [1, 1, 2, 2, 3, 4], Bool[1, 1, 1, 0, 1, 1], 4, 4)   # a stored false
        x = [10.0, 20, 30, 0, 50]
        D = Matrix(A0); D[M] = x
        for mask in (M, Ms)   # findall(vec(I)), and the column walk of a sparse mask
            A = copy(A0)
            A[mask] = x
            @test mismatch(A, D) === nothing && nnz(A) == nnz(A0) + 2
        end
        # the value's length and the mask's shape are checked before anything is written
        A = copy(A0)
        @test_throws DimensionMismatch A[M] = ones(4)
        @test_throws DimensionMismatch A[falses(4, 4)] = [1.0]
        @test_throws BoundsError A[trues(15)] = ones(15)
        @test A == A0 && nnz(A) == nnz(A0)
        # a fixed pattern rejects the nonzero at (2, 1) before writing (1, 1), which the mask visits first
        F = SparseArrays.fixed(copy(A0))
        @test_throws ArgumentError F[M] = x
        @test F == A0 && nnz(F) == nnz(A0)
        # zeros outside the pattern are accepted and not stored
        F[M] = [10.0, 0, 30, 0, 0]
        @test F[1, 1] == 10 && F[2, 2] == 30 && nnz(F) == nnz(A0)
        # indices or values aliased with the storage are copied before the kernel writes
        A = sparse(reshape([2, 1], 2, 1)); A[nonzeros(A)] = [20, 10]
        @test A == [10; 20;;]
        # the kernel moves the row indices and rewrites the column pointers as it inserts
        A = sparse([3, 1], [2, 3], [2.0, 1.0], 3, 3); D = Matrix(A)
        L = copy(rowvals(A)); A[rowvals(A)] = [10.0, 20.0]; D[L] = [10.0, 20.0]
        @test mismatch(A, D) === nothing
        A = sparse([0 0 1; 0 0 1]); D = Matrix(A)
        x = copy(getcolptr(A)); A[[1, 5, 2, 3]] = getcolptr(A); D[[1, 5, 2, 3]] = x
        @test mismatch(A, D) === nothing
        for A in (sparse(reshape([1, 2], 2, 1)), (@static COMPREHENSIVE ? (SparseArrays.fixed(sparse(reshape([1, 2], 2, 1))),) : ())...)
            A[trues(2, 1)] = view(nonzeros(A), 2:-1:1)
            @test A == [2; 1;;]
        end
        # column views and transposes of a sparse mask are walked by stored entry too
        M2 = sparse([1, 4, 2], [2, 3, 3], [true, true, false], 4, 4)
        for mask in (view(M2, :, 2:3), transpose(M2), (@static COMPREHENSIVE ? (view(M2, :, [3, 1, 2]), M2') : ())...)
            @test which(SparseArrays._masklinearindices, (typeof(mask),)) !==
                  which(SparseArrays._masklinearindices, (Matrix{Bool},))
            A = spzeros(size(mask)); A[mask] = 1:count(mask)
            @test mismatch(A, setindex!(zeros(size(mask)), 1:count(mask), Matrix(mask))) === nothing && nnz(A) == count(mask)
        end
    end

    @static if COMPREHENSIVE
    @testset "masks of the wrong length" begin
        A = sparse([1.0 2 0; 0 3 4]); D = Matrix(A)
        for (I, J) in (([true], 1), ([true, false, false], 1), (1, [true, false]),
                       ([true], [true, false, true]), ([1, 2], [true, false]), ([true], [1]))
            S = copy(A)
            @test_throws BoundsError S[I, J] = fill(9.0, count(!iszero, I), count(!iszero, J))
            @test exact_equal(S, A)
            M = copy(D)
            @test_throws BoundsError M[I, J] = sparse(fill(9.0, count(!iszero, I), count(!iszero, J)))
            @test M == D
        end
    end
    end

    @testset "signed zero in scalar setindex! (#389)" begin
        A = spzeros(2, 2)
        A[1, 1] = -0.0
        A[2, 2] = 0.0
        @test nnz(A) == 1 && signbit(A[1, 1])
    end
end

@testset "dropstored!" begin
    A = spzeros(10, 10)
    # Introduce nonzeros in row and column two
    A[1,:] .= 1
    A[:,2] .= 2
    @test nnz(A) == 19

    # The bounds are those of each dimension: the last row and column are in range, and one
    # past either is not, whichever dimension is longer.
    for (m, n) in FIXTURE_SHAPES
        B = fixture(Float64, m, n)
        # Test argument bounds checking for dropstored!(A, i, j)
        @test_throws BoundsError SparseArrays.dropstored!(B, 0, 1)
        @test_throws BoundsError SparseArrays.dropstored!(B, 1, 0)
        @test_throws BoundsError SparseArrays.dropstored!(B, 1, n + 1)
        @test_throws BoundsError SparseArrays.dropstored!(B, m + 1, 1)
        @test nnz(SparseArrays.dropstored!(copy(B), m, n)) == nnz(B) - 1

        # Test argument bounds checking for dropstored!(A, I, J)
        @test_throws BoundsError SparseArrays.dropstored!(B, 0:1, 1:1)
        @test_throws BoundsError SparseArrays.dropstored!(B, 1:1, 0:1)
        @test_throws BoundsError SparseArrays.dropstored!(B, m:m+1, 1:1)
        @test_throws BoundsError SparseArrays.dropstored!(B, 1:1, n:n+1)
        @test nnz(SparseArrays.dropstored!(copy(B), m:m, n:n)) == nnz(B) - 1
        @test B == fixture(Float64, m, n)
    end

    # Test behavior of dropstored!(A, i, j)
    # --> Test dropping a single stored entry
    SparseArrays.dropstored!(A, 1, 2)
    @test nnz(A) == 18
    # --> Test dropping a single nonstored entry
    SparseArrays.dropstored!(A, 2, 1)
    @test nnz(A) == 18

    # Test behavior of dropstored!(A, I, J) and derivs.
    # --> Test dropping a single row including stored and nonstored entries
    SparseArrays.dropstored!(A, 1, :)
    @test nnz(A) == 9
    # --> Test dropping a single column including stored and nonstored entries
    SparseArrays.dropstored!(A, :, 2)
    @test nnz(A) == 0
    # --> Introduce nonzeros in rows one and two and columns two and three
    A[1:2,1:10] .= 1
    A[1:10,2:3] .= 2
    @test nnz(A) == 36
    # --> Test dropping multiple rows containing stored and nonstored entries
    SparseArrays.dropstored!(A, 1:3, :)
    @test nnz(A) == 14
    # --> Test dropping multiple columns containing stored and nonstored entries
    SparseArrays.dropstored!(A, :, 2:4)
    @test nnz(A) == 0
    # --> Introduce nonzeros in every other row
    A[1:2:9, :] .= 1
    @test nnz(A) == 50
    # --> Test dropping a block of the matrix towards the upper left
    SparseArrays.dropstored!(A, 2:5, 2:5)
    @test nnz(A) == 42
    # --> Test dropping all elements
    SparseArrays.dropstored!(A, :)
    @test nnz(A) == 0
    A[1:2:9, :] .= 1
    @test nnz(A) == 50
    SparseArrays.dropstored!(A, :, :)
    @test nnz(A) == 0
    @static if COMPREHENSIVE
        # a mask selects rows, it is not a vector of the indices 0 and 1
        A = sparse(1.0I, 3, 3)
        SparseArrays.dropstored!(A, [true, false, true], [1, 3])
        @test mismatch(A, [0.0 0 0; 0 1 0; 0 0 0]) === nothing && nnz(A) == 1
        @test_throws BoundsError SparseArrays.dropstored!(A, [true, true], [1])
        @test mismatch(A, [0.0 0 0; 0 1 0; 0 0 0]) === nothing && nnz(A) == 1
        # the bounds are checked even when nothing is stored
        A = spzeros(2, 2)
        @test_throws BoundsError SparseArrays.dropstored!(A, [5], [1])
        @test mismatch(A, zeros(2, 2)) === nothing && nnz(A) == 0
        # an empty index drops nothing
        A = sparse([11.0 21; 12 0])
        @test SparseArrays.dropstored!(A, Int[], [1, 2]) === A
        @test exact_equal(A, sparse([11.0 21; 12 0]))
        # an index that is the matrix's own storage is read while the storage is compacted
        A = sparse([11.0 21; 12 0])
        SparseArrays.dropstored!(A, view(rowvals(A), 1:1), 1:2)
        @test mismatch(A, [0.0 0; 12 0]) === nothing && nnz(A) == 1
        # a `Bool` is not a scalar index
        A = sparse([11.0 21; 12 0])
        @test_throws ArgumentError SparseArrays.dropstored!(A, true, 1)
        @test exact_equal(A, sparse([11.0 21; 12 0]))
        x = sparse([1, 2, 3])
        @test_throws ArgumentError SparseArrays.dropstored!(x, true)
        @test exact_equal(x, sparse([1, 2, 3]))
    end
end

@testset "test_getindex_algs" begin
    function test_getindex_algs(@nospecialize(S), @nospecialize(I), @nospecialize(J))
        D = Matrix(S)
        @test mismatch(S[I, J], D[I, J]) === nothing
        sortedI = sort(I)
        expected = D[sortedI, J]
        @test mismatch(S[sortedI, J], expected) === nothing
        for alg in (SparseArrays.getindex_I_sorted_bsearch_A,
                    SparseArrays.getindex_I_sorted_bsearch_I,
                    SparseArrays.getindex_I_sorted_linear,
                    SparseArrays.getindex_I_sorted_nocache)
            @test mismatch(alg(S, sortedI, J), expected) === nothing
        end
    end

    rng = MersenneTwister(12860)
    m, n = 128, 8
    indices = (Int[], [1], [m], [m, 1, m ÷ 2, 1],
               randperm(rng, m)[1:13], repeat(collect(1:m), 3))
    for density in ((@static COMPREHENSIVE ? (0.0, 0.01) : ())..., 0.1, 1.0)
        S = sprand(rng, m, n, density)
        isempty(nonzeros(S)) || (nonzeros(S)[1] = 0)
        for I in indices, J in (Int[], [n, 1, n], randperm(rng, n))
            test_getindex_algs(S, I, J)
        end
    end

    @testset "heuristic boundaries" begin
        # Keep the sparse-first condition false while crossing each strict threshold.
        for (m, n, stored_per_column, selected_rows) in (
                (1024, 8, 128, 128 + 255),
                (1024, 8, 128, 128 + 256),
                (1024, 8, 128, 128 + 257),
                (2048, 2, 1152, 1152 - 1023),
                (2048, 2, 1152, 1152 - 1024),
                (2048, 2, 1152, 1152 - 1025),
                (2048, 2, 16, 400))
            rows = round.(Int, range(1, m; length=stored_per_column))
            S = sparse(repeat(rows, n), repeat(1:n; inner=stored_per_column),
                       collect(1.0:(n * stored_per_column)), m, n)
            nonzeros(S)[1] = 0
            I = collect(1:selected_rows)
            test_getindex_algs(S, I, [n, 1, n])
        end
    end

    @testset "few columns do not allocate a cache of length size(A, 1)" begin
        m = 10^6
        S = sparse(1.0I, m, m)
        for I in ([2, 2, 5], collect(1:300)), J in (2, [2], [5, 2])
            S[I, J]
            @test (@allocated S[I, J]) < m
            @test S[I, J] == S[1:m, J][I, fill(:, ndims(J))...]
        end
    end

    @testset "more rows than stored entries does not walk I for every column" begin
        m, n = 10^4, 200
        S = sparse(collect(1:50:m), collect(1:n), 1.0, m, n)
        S[m, n] = 0
        @test m > nnz(S)
        I = CountedReads(2:2:m-2)
        R = S[I, 1:n]
        @test I.reads[] < 20 * length(I)
        @test mismatch(R, Matrix(S)[I.parent, 1:n]) === nothing
        # a short I still binary-searches the columns
        T = sparse(repeat(1:4:m, 2), repeat(1:2; inner=m÷4), 1.0, m, 2)
        @test mismatch(T[[5, 5, 6, m-3], [2, 1]], Matrix(T)[[5, 5, 6, m-3], [2, 1]]) === nothing
    end
end

@testset "getindex bounds checking" begin
    S = fixture(Float64, 5, 3)
    @test_throws BoundsError S[[0,1,2], [1,2]]
    @test_throws BoundsError S[[1,2], [0,1,2]]
    @test_throws BoundsError S[[0,2,1], [1,2]]
    @test_throws BoundsError S[[2,1], [0,1,2]]
    @static if COMPREHENSIVE
        @testset "a Bool is not a scalar index" begin
            A = sparse([1.0 2 0; 0 3 4])
            @test_throws ArgumentError A[true, 1]
            B = copy(A)
            @test_throws ArgumentError setindex!(B, 7.0, 1, true)
            @test exact_equal(B, A)
            x = sparse([1, 2, 3])
            @test_throws ArgumentError x[true]
            @test_throws ArgumentError setindex!(x, 7, true)
            @test exact_equal(x, sparse([1, 2, 3]))
        end
        @testset "an index that is not an integer throws, as for a dense array" begin
            A = sparse([1.0 2 0; 0 3 4; 5 0 6])
            @test_throws ArgumentError A[1.0:0.5:2.0, :]
            @test_throws ArgumentError A[[1.5, 3.0], 1]
            @test_throws ArgumentError A[2, Any[1, 2.0]]
            @test_throws ArgumentError A[:, 1][[1.0, 2.0]]
            @test mismatch(A[Any[2, 1], Int32[1, 3]], Matrix(A)[[2, 1], [1, 3]]) === nothing
        end
    end
end

@static if COMPREHENSIVE
@testset "row indexing a SparseMatrixCSC with non-Int integer type" begin
    local A = sparse(UInt32[1,2,3], UInt32[1,2,3], [1.0,2.0,3.0])
    @test A[1,1:3] == A[1,:] == [1,0,0]
end
end

@static if COMPREHENSIVE
@testset "column slices keep the index type, Ti = $Ti" for Ti in (Int32,)
    A = SparseMatrixCSC{Float64,Ti}(sparse([1, 3, 4, 2], [1, 1, 2, 3], [1.0, 0.0, 2.0, 3.0], 5, 3))
    M = Matrix(A)
    for j in 1:3, I in (1:5, 2:4, 3:3, 4:5, 2:1)
        @test mismatch(A[I, j], M[I, j]; Ti) === nothing
    end
    @test mismatch(A[1:5, 1], M[1:5, 1]; Ti) === nothing
    # so do the results that have no stored entry to copy
    @test mismatch(A[Int[], [1, 2]], M[Int[], [1, 2]]; Ti) === nothing
    @test mismatch(A[[2, 1], Int[]], M[[2, 1], Int[]]; Ti) === nothing
    @test mismatch(spzeros(Float64, Ti, 5, 3)[[2, 1], [1, 2]], zeros(2, 2); Ti) === nothing
    @test nnz(A[1:5, 1]) == 2 # stored zeros stay stored
    @static if COMPREHENSIVE
    @test mismatch(copy(view(A, :, 1)), M[:, 1]; Ti) === nothing
    @test mismatch(copy(view(A, 2:4, 1)), M[2:4, 1]; Ti) === nothing
    end
end
end

@testset "isstored" begin
    m = 5
    n = 4
    I = [1, 2, 5, 3]
    J = [2, 3, 4, 2]
    A = sparse(I, J, [1.0, 2, 3, 4], m, n)
    stored_indices = CartesianIndex.(I, J)
    unstored_indices = setdiff(CartesianIndices((m, n)), stored_indices)
    for c in stored_indices
        @test Base.isstored(A, c[1], c[2]) == true
    end
    for c in unstored_indices
        @test Base.isstored(A, c[1], c[2]) == false
    end

    # `isstored` for adjoint and transposed matrices:
    for trans in (adjoint, transpose)
        B = trans(A)
        stored_indices = CartesianIndex.(J, I)
        unstored_indices = setdiff(CartesianIndices((n, m)), stored_indices)
        for c in stored_indices
            @test Base.isstored(B, c[1], c[2]) == true
        end
        for c in unstored_indices
            @test Base.isstored(B, c[1], c[2]) == false
        end
    end
end


_length_or_count_or_five(::Colon) = 5
_length_or_count_or_five(x::AbstractVector{Bool}) = count(x)
_length_or_count_or_five(x) = length(x)

@testset "assigning a sparse block copies its storage" begin
    A = fixture(Float64, 6, 8); A0 = copy(A); B = 2 * fixture(Float64, 6, 3)
    # the sparse method, not the elementwise conversion of a lazy reshape
    @test which(SparseArrays._to_same_csc, typeof.((A, B, 1:6, 2:4))) !==
          which(SparseArrays._to_same_csc, typeof.((A, Matrix(B), 1:6, 2:4)))
    A[:, 2:4] = B
    @test A[:, 2:4] == B && A[:, [1, 5, 6, 7, 8]] == A0[:, [1, 5, 6, 7, 8]]
    A = copy(A0); A[:, :] = A
    @test A == A0
    A[:, 2] = sparse([1.0 0 2 0 0 3])   # 1×n into a column, #569
    @test mismatch(A[:, 2], [1.0, 0, 2, 0, 0, 3]) === nothing
    @static if COMPREHENSIVE
    K = SparseMatrixCSC{Float32,Int32}(A0); K[2:3, 2:3] = sparse([1.5 2; 3 4])
    @test K[2:3, 2:3] == [1.5 2; 3 4] && K isa SparseMatrixCSC{Float32,Int32}
    end
end

@testset "nonscalar setindex!" begin
    Is = (1:4, :, [], 5:-1:2, trues(5), setindex!(falses(5), true, 2), 3)
    Js = (:, 4:-1:1, [], 2:4, 4, falses(5), setindex!(trues(5), false, 3))
    # Each index form once, in an order that assigns every kind of value non-empty. Two
    # integers take no array, so an integer is also paired with a colon: for every kind of
    # value, since once the indices are lowered the kernels tell an integer from a vector
    # and nothing else. The dense reference has methods of its own for a mask beside a
    # range or another mask.
    cases = push!(eachvalue(Is, Js, 1:4), (3, 4, 1))
    @static COMPREHENSIVE && append!(cases, [(3, :, k) for k in 1:4], [(:, 4, k) for k in 1:4],
                                     [(Is[4], Js[7], 3), (Is[6], Js[7], 4)])
    # a destination with stored entries, a stored zero and an empty row and column to merge into
    F = fixture(Float64, 5, 5)
    for case in cases
        I, J, k = case[1], case[2], case[3]     # destructuring compiles a method per tuple type
        V = sparse(ones(_length_or_count_or_five(I)*_length_or_count_or_five(J)))
        M = sparse(ones(_length_or_count_or_five(I), _length_or_count_or_five(J)))
        if I isa Integer && J isa Integer
            @test_throws MethodError spzeros(5,5)[I, J] = V
            @test_throws MethodError spzeros(5,5)[I, J] = M
            continue
        end
        X = (V, Array(V), M, Array(M))[k]
        @test mismatch(setindex!(copy(F), X, I, J), setindex!(Matrix(F), k <= 2 ? V : M, I, J)) === nothing
    end
    @test setindex!(spzeros(5, 5), 1:25, :) == setindex!(zeros(5,5), 1:25, :) == reshape(1:25, 5, 5)
    @static if COMPREHENSIVE
    # a 1×n matrix value into a column is reshaped rather than silently zeroed, see #569
    @test setindex!(sparse(1.0I, 5, 5), reshape(1.0:5.0, 1, 5), :, 2) == setindex!(Matrix(1.0I, 5, 5), reshape(1.0:5.0, 1, 5), :, 2)
    @test setindex!(spzeros(5, 5), (25:-1:1).+spzeros(25), :) == setindex!(zeros(5,5), (25:-1:1).+spzeros(25), :) == reshape(25:-1:1, 5, 5)
    end
    for X in (1:20, sparse(1:20), (@static COMPREHENSIVE ?
            ((1:20) .+ spzeros(20, 1), collect(1:20)) : ())...)
        @test mismatch(setindex!(copy(F), X, 6:25), setindex!(Matrix(F), 1:20, 6:25)) === nothing
        @test mismatch(setindex!(copy(F), X, 21:-1:2), setindex!(Matrix(F), 1:20, 21:-1:2)) === nothing
        b = trues(25)
        b[[6, 8, 13, 15, 23]] .= false
        @test mismatch(setindex!(copy(F), X, b), setindex!(Matrix(F), X, b)) === nothing
    end
    @static if COMPREHENSIVE
    @testset "an index vector that is the matrix's own storage" begin
        S = sparse(Diagonal([1.0, 2, 3, 4])); E = Matrix(S)
        E[[1, 2, 3, 4], 2] = [10.0, 20, 30, 40]
        S[rowvals(S), 2] = [10.0, 20, 30, 40]
        @test mismatch(S, E) === nothing
        S = sparse(Diagonal([1.0, 2, 3, 4])); E = Matrix(S)
        E[2, [1, 2, 3, 4]] = [10.0, 20, 30, 40]
        S[2, rowvals(S)] = [10.0, 20, 30, 40]
        @test mismatch(S, E) === nothing
    end
    end
    # of a repeated index the last write wins and the pattern stays valid, see #811
    for Tv in (Float64,)
        S = sparse(Tv[1 0 2 0; 0 3 0 0; 4 0 0 5; 0 0 6 0])
        rowssorted(A) = all(j -> issorted(view(rowvals(A), nzrange(A, j)), lt=≤), axes(A, 2))
        for (I, J) in (([1, 1], [1]), ([2], [3, 3]), ([3, 1, 3, 1], [4, 2, 4]), ([1, 2, 2, 4], [1, 3, 3]))
            for V in (reshape(Tv.(1:length(I)*length(J)), length(I), length(J)),
                      sparse(Tv[iseven(i + j) for i in eachindex(I), j in eachindex(J)]))
                A = setindex!(copy(S), V, I, J)
                @test rowssorted(A)
                @test mismatch(A, setindex!(Matrix(S), V, I, J)) === nothing
            end
        end
        A = setindex!(copy(S), Tv[5, 6], [1, 1], 2)
        @test rowssorted(A) && A[1, 2] == 6 && nnz(A) == nnz(S) + 1
        for L in ([2, 7, 2], [16, 2, 16, 2, 5], [3, 3, 9, 9])
            x = Tv.(eachindex(L))
            A = setindex!(copy(S), x, L)
            @test rowssorted(A)
            @test mismatch(A, setindex!(Matrix(S), x, L)) === nothing
        end
    end
end

let
    a116 = Matrix{@static COMPREHENSIVE ? Int : Float64}(reshape(1:16, 4, 4))
    s116 = sparse(a116)

    @testset "sparse assignment" begin
        p = [4, 1, 3]
        a116[p, p] .= -1
        s116[p, p] .= -1
        @test mismatch(s116, a116) === nothing

        p = [2, 1, 4]
        a116[p, p] = reshape(1:9, 3, 3)
        s116[p, p] = reshape(1:9, 3, 3)
        @test mismatch(s116, a116) === nothing
    end
end

end # module
