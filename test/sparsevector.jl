# This file is a part of Julia. License is MIT: https://julialang.org/license

module SparseVectorTests

using Test
using SparseArrays
using SparseArrays: nonzeroinds, getcolptr, fixed
using LinearAlgebra
using Random
include("testhelpers.jl")

@testset "basic properties" begin
    spv_x1 = SparseVector(8, [2, 5, 6], [1.25, -0.75, 3.5])
    x = spv_x1
    @test isa(x, SparseVector{Float64,Int})
    @test eltype(x) == Float64
    @test ndims(x) == 1
    @test length(x) == 8
    @test size(x) == (8,)
    @test size(x,1) == 8
    @test size(x,2) == 1
    @test !isempty(x)

    @test count(!iszero, x) == 3
    @test nnz(x) == 3
    @test nnz(x') == nnz(transpose(x)) == nnz(view(x, :)') == 3
    @test SparseArrays.nonzeroinds(x) == [2, 5, 6]
    @test nonzeros(x) == [1.25, -0.75, 3.5]
    @test getrowval(x) === rowvals(x) === nonzeroinds(x)
    @test getnzval(x) === nonzeros(x)
    @test getrowval(view(x, :)) == getrowval(view(sparse(x), :, 1)) == [2, 5, 6]
    @test getnzval(view(x, :)) == getnzval(view(sparse(x), :, 1)) == [1.25, -0.75, 3.5]
    @test nonzeroinds(view(x, 2:6)) == [1, 4, 5] && nnz(view(x, 2:6)) == 3
    @static if COMPREHENSIVE
    # a range view keeps the parent's index type, whether or not it holds stored entries
    x32 = SparseVector{Float64,Int32}(x)
    @test @inferred(nonzeroinds(view(x32, 2:6)))::Vector{Int32} == [1, 4, 5]
    @test @inferred(nonzeroinds(view(x32, 3:4)))::Vector{Int32} == Int32[]
    @test @inferred(nonzeroinds(view(x32, 3:2)))::Vector{Int32} == Int32[]
    @test @inferred(nnz(view(x32, 2:6))) == 3
    end
    for T in (UpperTriangular(sparse(1.0I, 3, 3)), (@static COMPREHENSIVE ? (LowerTriangular(sparse(1.0I, 3, 3)),) : ())...)
        @test_throws MethodError getrowval(T)
        @test_throws MethodError getnzval(T)
        @test_throws MethodError rowvals(T)
        @test_throws MethodError nonzeros(T)
    end
    @test count(SparseVector(8, [2, 5, 6], [true,false,true])) == 2
    @static if COMPREHENSIVE
    # widened like dense
    @test count(SparseVector(8, [2, 5, 6], [true,false,true]), init=Int16(2)) === 4
    y = SparseVector(8, Int8[4], [5.0])
    @test y isa SparseVector{Float64,Int8}
    @test @inferred size(y) == (@inferred(length(y))::Int8,)
    # a size hint leaves the vector as it is
    z = copy(x)
    @test sizehint!(z, 10) === z && exact_equal(z, x)
    end
end

@testset "isstored" begin
    spv_x1 = SparseVector(8, [2, 5, 6], [1.25, -0.75, 3.5])
    x = spv_x1
    stored_inds = [2, 5, 6]
    nonstored_inds = [1, 3, 4, 7, 8]
    for i in stored_inds
        @test Base.isstored(x, i) == true
    end
    for i in nonstored_inds
        @test Base.isstored(x, i) == false
    end
end

@testset "conversion to dense Array" begin
    spv_x1 = SparseVector(8, [2, 5, 6], [1.25, -0.75, 3.5])
    x1_full = [0.0, 1.25, 0.0, 0.0, -0.75, 3.5, 0.0, 0.0]
    let x = spv_x1, xf = x1_full
        @test isa(Array(x), Vector{Float64})
        @test Array(x) == xf
        @test Vector(x) == xf
        @test collect(x) == xf
        for v in (x, view(x, :), view(x, 2:6), view(sparse(x), :, 1))
            @test which(copyto!, Tuple{Vector{Float64}, typeof(v)}).module == SparseArrays
            @test Vector(v)::Vector{Float64} == collect(v)
        end
        # issue #54
        y = SparseVector{ComplexF64,Int16}(x)
        @test promote_type(typeof(x), typeof(y)) === SparseVector{ComplexF64,Int}
        @test promote_type(Vector{Int}, typeof(x)) === Vector{Float64}
        @test promote(x, y) == (x, y)
        @static if COMPREHENSIVE
        @test eltype([x, y]) === SparseVector{ComplexF64,Int}
        end
    end
end
@testset "other constructors" begin
    spv_x1 = SparseVector(8, [2, 5, 6], [1.25, -0.75, 3.5])
    # construct empty sparse vector

    for dims in (8, (8,))
        @test exact_equal(spzeros(dims), SparseVector(8, Int[], Float64[]))
        @test exact_equal(spzeros(Float64, dims), SparseVector(8, Int[], Float64[]))
        @test exact_equal(spzeros(Float64, Int, dims), SparseVector(8, Int[], Float64[]))
        @static if COMPREHENSIVE
        @test exact_equal(spzeros(Float64, Int16, dims), SparseVector(8, Int16[], Float64[]))
        end
    end

    @testset "from list of indices and values" begin
        @test exact_equal(
            sparsevec(Int[], Float64[], 8),
            SparseVector(8, Int[], Float64[]))

        @test exact_equal(
            sparsevec(Int[], Float64[]),
            SparseVector(0, Int[], Float64[]))

        @test exact_equal(
            sparsevec([3, 3], [5.0, -5.0], 8),
            SparseVector(8, [3], [0.0]))

        @test exact_equal(
            sparsevec([2, 3, 6], [12.0, 18.0, 25.0]),
            SparseVector(6, [2, 3, 6], [12.0, 18.0, 25.0]))

        let x0 = SparseVector(8, [2, 3, 6], [12.0, 18.0, 25.0])
            @test exact_equal(
                sparsevec([2, 3, 6], [12.0, 18.0, 25.0], 8), x0)

            @test exact_equal(
                sparsevec([3, 6, 2], [18.0, 25.0, 12.0], 8), x0)

            @test exact_equal(
                sparsevec([2, 3, 4, 4, 6], [12.0, 18.0, 5.0, -5.0, 25.0], 8),
                SparseVector(8, [2, 3, 4, 6], [12.0, 18.0, 0.0, 25.0]))

            @test exact_equal(
                sparsevec([1, 1, 1, 2, 3, 3, 6], [2.0, 3.0, -5.0, 12.0, 10.0, 8.0, 25.0], 8),
                SparseVector(8, [1, 2, 3, 6], [0.0, 12.0, 18.0, 25.0]))

            @test exact_equal(
                sparsevec([2, 3, 6, 7, 7], [12.0, 18.0, 25.0, 5.0, -5.0], 8),
                SparseVector(8, [2, 3, 6, 7], [12.0, 18.0, 25.0, 0.0]))
        end

        @test exact_equal(
            sparsevec(Any[1, 3], [1, 1]),
            sparsevec([1, 3], [1, 1]))

        @test exact_equal(
            sparsevec(Any[1, 3], [1, 1], 5),
            sparsevec([1, 3], [1, 1], 5))

        # an index beyond the given length would be stored out of range
        @test_throws ArgumentError sparsevec([3, 5, 7], [0.1, 0.0, 3.2], 4)

        # duplicate Bool entries combine with `|`
        @test sparsevec([1,1], [true, true]) == sparsevec([1,1], [true, true], 1) == fill(true, 1)
    end
    @testset "from dictionary" begin
        function my_intmap(x)
            a = Dict{Int,eltype(x)}()
            for i in SparseArrays.nonzeroinds(x)
                a[i] = x[i]
            end
            return a
        end

        let x = spv_x1
            a = my_intmap(x)
            xc = sparsevec(a, 8)
            @test exact_equal(x, xc)

            xc = sparsevec(a)
            @test exact_equal(xc, SparseVector(6, [2, 5, 6], [1.25, -0.75, 3.5]))

            d = Dict{Int, Float64}((1 => 0.0, 2 => 1.0, 3 => 2.0))
            @test exact_equal(sparsevec(d), SparseVector(3, [1, 2, 3], [0.0, 1.0, 2.0]))
        end
    end
    @testset "sparsevec of a sparse matrix (issue #24)" begin
        A = sparse([1, 3, 2], [1, 1, 3], [1.0, 0.0, 2.0im], 3, 3)
        @test exact_equal(sparsevec(A), SparseVector(9, [1, 3, 8], [1.0, 0.0, 2.0im]))
        @test exact_equal(sparsevec(view(A, :, 2:3)), SparseVector(6, [5], [2.0im]))
    end
    @testset "fillstored!" begin
        x = SparseVector(8, [2, 3, 6], [12.0, 18.0, 25.0])
        y = LinearAlgebra.fillstored!(copy(x), 1)
        @test (x .!= 0) == (y .!= 0)
        @test exact_equal(y, SparseVector(8, [2, 3, 6], [1.0, 1.0, 1.0]))
    end

    @testset "sprand & sprandn" begin
        Random.seed!(20240)
        let xr = sprand(1000, 0.9)
            @test isa(xr, SparseVector{Float64,Int})
            @test length(xr) == 1000
            @test all(nonzeros(xr) .>= 0.0)
        end

        let xr = sprandn(1000, 0.9)
            @test isa(xr, SparseVector{Float64,Int})
            @test length(xr) == 1000
            if !isempty(nonzeros(xr))
                @test any(nonzeros(xr) .> 0.0) && any(nonzeros(xr) .< 0.0)
            end
        end

        let xr = sprandn(ComplexF64, 1000, 0.9)
            @test isa(xr, SparseVector{ComplexF64,Int})
            @test length(xr) == 1000
        end

        let xr = sprand(Bool, 1000, 0.9)
            @test isa(xr, SparseVector{Bool,Int})
            @test length(xr) == 1000
            @test all(nonzeros(xr))
        end

        let r1 = MersenneTwister(0), r2 = MersenneTwister(0)
            @test sprand(r1, 100, .9) == sprand(r2, 100, .9)
            @test sprandn(r1, 100, .9) == sprandn(r2, 100, .9)
            @test sprandn(r1, ComplexF64, 100, .9) == sprandn(r2, ComplexF64, 100, .9)
            @static if COMPREHENSIVE
            @test sprand(r1, Bool, 100, .9) == sprand(r2,  Bool, 100, .9)
            end
        end

        # test sprand with function inputs
        let xr = sprand(1000, 0.9, rand)
            @test isa(xr, SparseVector{Float64,Int})
            @test length(xr) == 1000
            if !isempty(nonzeros(xr))
                @test all(nonzeros(xr) .> 0.0)
            end
        end
        @test sprand(1000, 0.9, rand, Float64) isa SparseVector{Float64,Int}
        @static if COMPREHENSIVE
        # as documented, `rfn` takes `k` without an rng and `(rng, k)` with one, as for matrices
        let rfn1 = k -> rand(Int8, k), rfn2 = (r, k) -> rand(r, Int8, k)
            Random.seed!(1234)
            xv = sprand(20, 0.5, rfn1)
            Random.seed!(1234)
            xr = sprand(Random.default_rng(), 20, 0.5, rfn2)
            @test xv isa SparseVector{Int8,Int} && xr isa SparseVector{Int8,Int}
            @test xv == xr
            @test sprand(20, 1, 0.5, rfn1) isa SparseMatrixCSC{Int8,Int}
            @test sprand(MersenneTwister(5), 20, 1, 0.5, rfn2) isa SparseMatrixCSC{Int8,Int}
            # and with `T`, which the older `rfn(rng, T, k)` still accepts
            @test sprand(20, 0.5, rfn1, Float64) isa SparseVector{Float64,Int}
            @test sprand(MersenneTwister(5), 20, 0.5, rfn2, Float64) isa SparseVector{Float64,Int}
            @test sprand(MersenneTwister(5), 20, 0.5, (r, T, k) -> rand(r, T, k), Float64) isa SparseVector{Float64,Int}
            # without `T`, `rfn` is called once, for the values
            calls = Ref(0)
            sprand(MersenneTwister(5), 4, 4, 0.5, (r, k) -> (calls[] += 1; rand(r, Int8, k)))
            @test calls[] == 1
        end
        end
    end

    @testset "Undef initializer" for (Tv, Ti) in ((Float64, Int),)
        sz = (4,)
        for v in (SparseVector{Tv, Ti}(undef, sz),
                    SparseVector{Tv, Ti}(undef, sz...),
                    similar(SparseVector{Tv, Ti}, sz))
            @test size(v) == sz
            @test eltype(v) === Tv
            @test v == spzeros(Tv, sz...)
        end
    end
end
### Element access

@testset "getindex" begin
    spv_x1 = SparseVector(8, [2, 5, 6], [1.25, -0.75, 3.5])
    x1_full = [0.0, 1.25, 0.0, 0.0, -0.75, 3.5, 0.0, 0.0]
    @testset "single integer index" begin
        let x = spv_x1, xf = x1_full
            for i = 1:length(x)
                @test x[i] == xf[i]
            end
        end
    end
    @testset "generic array index" begin
        let x = fixturevec(Float64, 100)
            # unsorted, with a repeat, and never 1, whose stored zero `r` would keep
            I = [mod1(37k, 99) + 1 for k in [1:23; 1]]
            r = x[I]
            @test isa(r, SparseVector{Float64,Int})
            @test all(!iszero, nonzeros(r))
            @test mismatch(r, Array(x)[I]) === nothing
        end
    end
    @testset "boolean array index" begin
        @static if COMPREHENSIVE
        let x = fixture(Float64, 10, 10)
            I = [2, 3, 4, 6, 7, 10]   # not column 1, whose stored zero `r` would keep
            bI = falses(size(x, 2))
            bI[I] .= true
            r = x[1,bI]
            @test isa(r, SparseVector{Float64,Int})
            @test all(!iszero, nonzeros(r))
            @test Array(r) == Array(x)[1,bI]
        end
        end

        let x = fixturevec(Float64, 10)
            I = [2, 3, 5, 8, 10]   # not 1, whose stored zero `r` would keep
            bI = falses(length(x))
            bI[I] .= true
            r = x[bI]
            @test isa(r, SparseVector{Float64,Int})
            @test all(!iszero, nonzeros(r))
            @test mismatch(r, Array(x)[bI]) === nothing
            bI = falses(length(x), 1) # AbstractArray rather than AbstractVector
            bI[I, 1] .= true
            r = x[bI]
            @test isa(r, SparseVector{Float64,Int})
            @test all(!iszero, nonzeros(r))
            bIv = falses(length(x))
            bIv[I] .= true
            @test mismatch(r, Array(x)[bIv]) === nothing
        end

        @static if COMPREHENSIVE
        let x = fixture(ComplexF64, 3, 5)
            for t in (adjoint,)   # `transpose` takes the same method
                xt = t(x)
                @test xt[1,:] == t.(x[:,1])
                @test xt[2:4,:] == t(x[:,2:4])
            end
        end
        end
    end
    @testset "index with colon" begin
        @test issparse(spzeros(0)[:])
        @test isempty(spzeros(0)[:])
    end
end
@static if COMPREHENSIVE
@testset "setindex" begin
    spv_x1 = SparseVector(8, [2, 5, 6], [1.25, -0.75, 3.5])
    let xc = spzeros(Float64, 8)
        xc[3] = 2.0
        @test exact_equal(xc, SparseVector(8, [3], [2.0]))
    end

    let xc = copy(spv_x1)
        xc[5] = 2.0
        @test exact_equal(xc, SparseVector(8, [2, 5, 6], [1.25, 2.0, 3.5]))
    end

    let xc = copy(spv_x1)
        xc[3] = 4.0
        @test exact_equal(xc, SparseVector(8, [2, 3, 5, 6], [1.25, 4.0, -0.75, 3.5]))

        xc[1] = 6.0
        @test exact_equal(xc, SparseVector(8, [1, 2, 3, 5, 6], [6.0, 1.25, 4.0, -0.75, 3.5]))

        xc[8] = -1.5
        @test exact_equal(xc, SparseVector(8, [1, 2, 3, 5, 6, 8], [6.0, 1.25, 4.0, -0.75, 3.5, -1.5]))
    end

    let xc = copy(spv_x1)   # a range is spliced; the fallback would leave a stored zero at 6
        xc[4:6] = sparsevec([2], [9.0], 3)
        @test exact_equal(xc, SparseVector(8, [2, 5], [1.25, 9.0]))
        xc[4:6] = [1.0, 0.0, 0.0]
        @test exact_equal(xc, SparseVector(8, [2, 4], [1.25, 1.0]))
        @test_throws DimensionMismatch xc[4:6] = sparsevec([1], [1.0], 2)
        @test_throws BoundsError xc[7:9] = spzeros(3)
        # an index that does not fit the index type is out of bounds too
        @test_throws BoundsError SparseVector(8, Int8[2], [1.25])[1000] = 1.0
        @test exact_equal(xc, SparseVector(8, [2, 4], [1.25, 1.0]))
    end

    let xc = copy(spv_x1)
        xc[5] = 0.0
        @test exact_equal(xc, SparseVector(8, [2, 5, 6], [1.25, 0.0, 3.5]))

        xc[6] = 0.0
        @test exact_equal(xc, SparseVector(8, [2, 5, 6], [1.25, 0.0, 0.0]))

        xc[2] = 0.0
        @test exact_equal(xc, SparseVector(8, [2, 5, 6], [0.0, 0.0, 0.0]))

        xc[1] = 0.0
        @test exact_equal(xc, SparseVector(8, [2, 5, 6], [0.0, 0.0, 0.0]))
    end
end
end
@testset "dropstored!" begin
    x = SparseVector(10, [2, 7, 9], [2.0, 7.0, 9.0])
    # Test argument bounds checking for dropstored!(x, i)
    @test_throws BoundsError SparseArrays.dropstored!(x, 0)
    @test_throws BoundsError SparseArrays.dropstored!(x, 11)
    # Test behavior of dropstored!(x, i)
    # --> Test dropping a single stored entry
    @test exact_equal(SparseArrays.dropstored!(x, 2), SparseVector(10, [7, 9], [7.0, 9.0]))
    # --> Test dropping a single nonstored entry
    @test exact_equal(SparseArrays.dropstored!(x, 5), SparseVector(10, [7, 9], [7.0, 9.0]))
    # --> Test dropping the last stored entry
    @test exact_equal(SparseArrays.dropstored!(x, 9), SparseVector(10, [7], [7.0]))
end

@testset "isequal semantics match dense (issue #561)" begin
    # The stored-entries-only complexity guarantee is checked with an operation-counting
    # eltype in sparsematrix.jl ("== and isequal walk stored entries only").
    n = 1000
    v1 = spzeros(n); v1[1] = 1
    v2 = spzeros(n); v2[1] = 1
    @test isequal(v1, v2) && v1 == v2
    v2[n] = 2
    @test !isequal(v1, v2) && v1 != v2
    @test isequal(v1', v1') && isequal(transpose(v1), transpose(v1))
    @test !isequal(v1', v2') && !isequal(transpose(v1), transpose(v2))
    @test v1' == v1' && transpose(v1) == transpose(v1)
    # isequal semantics for NaN and signed zeros must match dense arrays
    x = sparsevec([1, 3, 5], [NaN, -0.0, 2.0], 6)
    for y in (sparsevec([1, 3, 5], [NaN, -0.0, 2.0], 6),   # identical
              sparsevec([1, 5], [NaN, 2.0], 6),            # -0.0 stored vs implicit 0.0
              sparsevec([1, 3, 5], [NaN, 0.0, 2.0], 6),    # -0.0 vs stored 0.0
              sparsevec([1, 2, 5], [NaN, 0.0, 2.0], 6),    # explicit stored zero
              sparsevec([1, 3, 5], [1.0, -0.0, 2.0], 6),   # NaN vs number
              sparsevec([2, 3, 5], [NaN, -0.0, 2.0], 6),   # NaN vs implicit zero
              sparsevec([1, 3, 5], [NaN, -0.0, 2], 6))     # different eltype
        @test isequal(x, y) == isequal(Vector(x), Vector(y))
        @test isequal(y, x) == isequal(Vector(y), Vector(x))
        @test (x == y) == (Vector(x) == Vector(y))
    end
    @static if COMPREHENSIVE
    # the adjoints of a real and a complex vector (issue #1185)
    for (x, y) in ((sparsevec([1], [1], 2), sparsevec([1], [1.0 + 0.0im], 2)),
                   (sparsevec([1], [1]), sparsevec([1], [1.0 + 0.0im])))
        @test isequal(x', y') == isequal(Array(x'), Array(y'))
        @test isequal(y', x') == isequal(Array(y'), Array(x'))
    end
    end
    @test !isequal(spzeros(3), spzeros(4))
    # unit-range views of sparse vectors compare through the same stored-entry merge as
    # sparse vectors, on either side, instead of the elementwise AbstractArray fallback
    p = sparsevec([1, 3, 5, 7], [1.0, 2.0, 0.0, 3.0], 9)
    q = sparsevec([2, 6], [2.0, 3.0], 6)        # the view's stored zero is implicit here
    @test view(p, 2:7) == q && isequal(q, view(p, 2:7))
    @test view(p, 2:7) != sparsevec([2, 4, 6], [2.0, 1.0, 3.0], 6) &&
          !isequal(view(p, 1:6), view(p, 2:7))
    @test nonzeros(view(p, 3:2)) == Float64[]   # empty view of a vector with stored entries
end

@testset "hash matches dense" begin
    # The stored-entries-only complexity guarantee is checked with an operation-counting
    # eltype in sparsematrix.jl ("hash walks stored entries only").
    n = 10^5
    v = spzeros(n); v[1] = 1
    w = copy(v); w[2] = 0.0   # explicitly stored zero must not change the hash
    @test hash(w) == hash(v) && isequal(w, v)
    # stored entries separated by runs of zeros of several lengths
    spread(len, p, q) = (I = [i for i in 1:len if i % p == 2 || i % q == 0]; sparsevec(I, float.(I), len))
    for len in ((@static COMPREHENSIVE ? (5, 100) : ())..., 40000), x in (spread(len, 13, 31), (@static COMPREHENSIVE ? (-spread(len, 3, 5),) : ())..., spzeros(len))
        k = min(3, nnz(x)); nonzeros(x)[1:k] .= [NaN, -0.0, 0.0][1:k]
        @test hash(x) == hash(Vector(x))
        @test hash(x, UInt(7)) == hash(Vector(x), UInt(7))
    end
end

@testset "findall and findnz" begin
    spv_x1 = SparseVector(8, [2, 5, 6], [1.25, -0.75, 3.5])
    x1_full = [0.0, 1.25, 0.0, 0.0, -0.75, 3.5, 0.0, 0.0]
    @test findall(!iszero, spv_x1) == findall(!iszero, x1_full)
    @test findall(spv_x1 .> 1) == findall(x1_full .> 1)
    @test findall(x->x>1, spv_x1) == findall(x->x>1, x1_full)
    @test findnz(spv_x1) == (findall(!iszero, x1_full), filter(x->x!=0, x1_full))
    let xc = SparseVector(8, [2, 3, 5], [1.25, 0, -0.75]), fc = Array(xc)
        @test findall(!iszero, xc) == findall(!iszero, fc)
        @test findnz(xc) == ([2, 3, 5], [1.25, 0, -0.75])
    end
    let Xc = spdiagm(spv_x1)
        @test all(isempty, findnz(@view Xc[:,1]))
        @test findnz(@view Xc[:,2]) == ([2], [1.25])
    end
    # a row vector's entries are those of its parent, conjugated for an adjoint
    let xc = fixturevec(ComplexF64, 6)
        @test findnz(xc') == (fill(1, 4), nonzeroinds(xc), conj(nonzeros(xc)))
        @test findnz(transpose(xc)) == (fill(1, 4), nonzeroinds(xc), nonzeros(xc))
    end
    # `Vector{Int}` like dense, whether or not the predicate holds at zero
    @testset "findall index type, Ti = $Ti" for Ti in (Int, (@static COMPREHENSIVE ? (Int32,) : ())...)
        x = SparseVector(6, Ti[2, 3, 5], [1.5, 0.0, -0.5])
        for (v, ps) in ((x, (>(0.5), iszero)),)
            d = Vector(v)
            for p in ps, w in (v, view(v, :))
                @test @inferred(findall(p, w)) == findall(p, d)
                @test typeof(findall(p, w)) === Vector{Int}
            end
            @test @inferred(findall(in(d[2:3]), v)) == findall(in(d[2:3]), d)
        end
        # a `CartesianIndex` start
        @test findnext(!iszero, x, CartesianIndex(3)) == 5
        @test findprev(!iszero, x, CartesianIndex(4)) == 2
        b = SparseVector(6, Ti[2, 3, 5], [true, false, true])
        @test @inferred(findall(b)) == findall(Vector(b)) == [2, 5]
        @test typeof(findall(b)) === Vector{Int}
        @test findall(p -> false, x) == Int[]
    end
    @static if COMPREHENSIVE
        # matches at irregular positions, none, and every stored entry
        y = SparseVector(9, [1, 3, 4, 6, 8, 9], [3.0, -1.0, 2.0, -4.0, 7.0, 5.0])
        for p in (>(0), >(9), !iszero)
            @test findall(p, y) == findall(p, Vector(y))
        end
        @test_throws TypeError findall(x -> 1, y)
        # an index beyond `typemax(Int)` is converted only when its entry matches
        n = big(typemax(Int)) + 10
        z = SparseVector(n, BigInt[1, n], [1.0, -1.0])
        @test findall(>(0), z) == [1]
        @test_throws InexactError findall(<(0), z)
    end
end

@testset "iteratenz (vector)" begin
    for i in 1:10
        A = sprandn(100, i / 100)
        @test collect(SparseArrays.iternz(A)) == collect(zip(findnz(A)...))
    end
    x = sprandn(100, 0.3)
    v = view(x, 20:70)
    @test collect(SparseArrays.iternz(v)) == collect(zip(findnz(SparseVector(v))...))
    @test length(SparseArrays.iternz(v)) == nnz(v)
    @static if COMPREHENSIVE
        A = sprandn(20, 30, 0.2)
        A[:, 7] .= 0
        dropzeros!(A)
        for v in (view(x, :), view(x, 5:4), view(x, 101:100), view(x, 1:100), view(x, 99:100),
                  view(spzeros(5), 2:4), view(A, :, 3), view(A, :, 7))
            @test collect(SparseArrays.iternz(v)) == collect(zip(findnz(SparseVector(v))...))
        end
        v = view(sparsevec(Int32[2, 5, 9], [1.0, 2.0, 3.0], 10), 4:10)
        @test typeof(first(SparseArrays.iternz(v))) == eltype(SparseArrays.iternz(v)) == Tuple{Int32, Float64}
        @test collect(SparseArrays.iternz(v)) == [(Int32(2), 2.0), (Int32(6), 3.0)]
    end
end
### Array manipulation

@testset "copy[!]" begin
    spv_x1 = SparseVector(8, [2, 5, 6], [1.25, -0.75, 3.5])

    let x = spv_x1
        xc = copy(x)
        @test isa(xc, SparseVector{Float64,Int})
        @test nonzeroinds(x) !== nonzeros(xc)
        @test nonzeros(x) !== nonzeros(xc)
        @test exact_equal(x, xc)
    end

    let x1 = SparseVector(8, [2, 5, 6], [12.2, 1.4, 5.0])
        x2 = SparseVector(8, [3, 4], [1.2, 3.4])
        copyto!(x2, x1)
        @test x2 == x1
        @static if COMPREHENSIVE   # more destination patterns on the same branches
        x2 = SparseVector(8, [2, 4, 8], [10.3, 7.4, 3.1])
        copyto!(x2, x1)
        @test x2 == x1
        x2 = SparseVector(8, [1, 3, 4, 7], [0.3, 1.2, 3.4, 0.1])
        copyto!(x2, x1)
        @test x2 == x1
        x2 = SparseVector(10, [3, 4], [1.2, 3.4])
        copyto!(x2, x1)
        @test x2[1:8] == x1
        @test x2[9:10] == spzeros(2)
        end
        x2 = SparseVector(10, [3, 4, 8, 9], [1.2, 3.4, 5.6, 17.8])   # an entry at the source's length
        copyto!(x2, x1)
        @test mismatch(x2, [Vector(x1); 17.8; 0.0]) === nothing
        @test x2[9] == 17.8
        @test x2[10] == 0
        x2 = SparseVector(10, [3, 4, 5, 6, 9], [8.3, 7.2, 1.2, 3.4, 17.8])
        copyto!(x2, x1)
        @test x2[1:8] == x1
        @test x2[9] == 17.8
        @test x2[10] == 0
        x2 = SparseVector(6, [3, 4], [1.2, 3.4])
        @test_throws BoundsError copyto!(x2, x1)
    end

    let x1 = sparse([2, 1, 2], [1, 3, 3], [12.2, 1.4, 5.0], 2, 4)
        x2 = SparseVector(8, [3, 4], [1.2, 3.4])
        copyto!(x2, x1)
        @test x2[:] == x1[:]
        @static if COMPREHENSIVE   # more destination patterns on the same branches
        x2 = SparseVector(8, [2, 4, 8], [10.3, 7.4, 3.1])
        copyto!(x2, x1)
        @test x2[:] == x1[:]
        x2 = SparseVector(8, [1, 3, 4, 7], [0.3, 1.2, 3.4, 0.1])
        copyto!(x2, x1)
        @test x2[:] == x1[:]
        x2 = SparseVector(10, [3, 4], [1.2, 3.4])
        copyto!(x2, x1)
        @test x2[1:8] == x1[:]
        @test x2[9:10] == spzeros(2)
        end
        x2 = SparseVector(10, [3, 4, 8, 9], [1.2, 3.4, 5.6, 17.8])   # an entry at the source's length
        copyto!(x2, x1)
        @test mismatch(x2, [Vector(x1[:]); 17.8; 0.0]) === nothing
        @test x2[9] == 17.8
        @test x2[10] == 0
        x2 = SparseVector(10, [3, 4, 5, 6, 9], [8.3, 7.2, 1.2, 3.4, 17.8])
        copyto!(x2, x1)
        @test x2[1:8] == x1[:]
        @test x2[9] == 17.8
        @test x2[10] == 0
        x2 = SparseVector(6, [3, 4], [1.2, 3.4])
        @test_throws BoundsError copyto!(x2, x1)
    end

    let x1 = SparseVector(8, [2, 5, 6], [12.2, 1.4, 5.0])
        x2 = sparse([1, 2], [2, 2], [1.2, 3.4], 2, 4)
        copyto!(x2, x1)
        @test x2[:] == x1[:]
        @static if COMPREHENSIVE   # more destination patterns on the same branches
        x2 = sparse([2, 2, 2], [1, 3, 4], [10.3, 7.4, 3.1], 2, 4)
        copyto!(x2, x1)
        @test x2[:] == x1[:]
        x2 = sparse([1, 1, 2, 1], [1, 2, 2, 4], [0.3, 1.2, 3.4, 0.1], 2, 4)
        copyto!(x2, x1)
        @test x2[:] == x1[:]
        x2 = sparse([1, 2], [2, 2], [1.2, 3.4], 2, 5)
        copyto!(x2, x1)
        @test x2[1:8] == x1
        @test x2[9:10] == spzeros(2)
        end
        x2 = sparse([1, 2, 1], [2, 2, 5], [1.2, 3.4, 17.8], 2, 5)
        copyto!(x2, x1)
        @test x2[1:8] == x1
        @test x2[9] == 17.8
        @test x2[10] == 0
        x2 = sparse([1, 2, 1, 2, 1], [2, 2, 3, 3, 5], [8.3, 7.2, 1.2, 3.4, 17.8], 2, 5)
        copyto!(x2, x1)
        @test x2[1:8] == x1
        @test x2[9] == 17.8
        @test x2[10] == 0
        x2 = sparse([1, 2], [2, 2], [1.2, 3.4], 2, 3)
        @test_throws BoundsError copyto!(x2, x1)
    end
    let x = 1:6
        x2 = spzeros(length(x))
        copyto!(x2, x) # copyto!(SparseVector, AbstractVector)
        @test mismatch(x2, collect(x), Tv=Float64) === nothing
    end
    # copyto! into a view of a sparse array splices the source into the parent (#401)
    let M = sparse([1, 3, 2, 1], [1, 1, 2, 3], [1.0, 2.0, 3.0, 4.0], 4, 3)
        for src in (sparsevec([2, 4], [5.0, 6.0]), [7.0, 0.0], (@static COMPREHENSIVE ? (sparsevec([1], [5.0], 3), 3) : ())...)
            A = copy(M); D = Matrix(M)
            src isa Int && (src = view(A, :, src))   # another column of the same matrix
            @test copyto!(view(A, :, 2), src) isa SubArray
            copyto!(view(D, :, 2), Vector(src))
            @test A == D && nnz(A) == count(!iszero, D)
        end
        A = sparse([1, 2], [1, 1], [1.0, 2.0], 3, 2)
        copyto!(view(A, :, 1), SparseVector(3, [2], [0.0])) # the fallback would keep both entries
        @test nnz(A) == 1 && A == spzeros(3, 2)
        @test_throws BoundsError copyto!(view(A, :, 1), sparsevec([1.0, 2, 3, 4]))
        @test nnz(A) == 1 && A == spzeros(3, 2)
        Af = SparseArrays.FixedSparseCSC(sparse([1, 2], [1, 1], [1.0, 2.0], 3, 2)) # a fixed parent takes entries within its pattern
        copyto!(view(Af, :, 1), sparsevec([2], [5.0], 3))
        @test nonzeros(Af) == [0.0, 5.0]
        @test_throws ArgumentError copyto!(view(Af, :, 1), sparsevec([3], [5.0], 3))
        @test nonzeros(Af) == [0.0, 5.0]
        copyto!(view(A, :, 1), [-0.0, 1.0])   # as `setindex!` would store
        @test signbit(A[1, 1]) && nnz(A) == 2
        @static if COMPREHENSIVE
        A = sparse(Int8.(1:125), [fill(Int8(2), 124); Int8(3)], ones(125), 125, 3)   # colptr cannot count two more
        @test_throws ArgumentError copyto!(view(A, :, 1), sparsevec([1, 2], [2.0, 3.0], 125))
        @test getcolptr(A) == [1, 1, 125, 126] && nnz(A) == 125
        end
    end
    let v = sparsevec([1, 4, 6], [1.0, 2.0, 3.0], 7)
        for (rng, src) in ((3:6, sparsevec([1, 3], [5.0, 6.0], 3)), (3:6, [7.0, 0.0]), (:, sparsevec([2], [5.0], 7)))
            x = copy(v); d = Vector(v); s = copy(src)
            copyto!(view(x, rng), src)
            copyto!(view(d, rng), Vector(src))
            @test x == d && nnz(x) == count(!iszero, d)
            @test src == s
        end
        @static if COMPREHENSIVE
        x = SparseVector(5, [1, 5], [1, 2])   # the source's indices are the parent's values
        copyto!(view(x, :), SparseVector(2, nonzeros(x), [7, 8]))
        @test x == [7, 8, 0, 0, 2]
        xf = SparseArrays.FixedSparseVector(copy(v))
        copyto!(view(xf, :), [5.0])
        @test xf == [5, 0, 0, 2, 0, 3, 0]
        end
    end
    let x = 1:9, x1 = spzeros(length(x)), x2 = spzeros(length(x)-1)
        @test_throws ArgumentError copy!(x2, x)
        copy!(x1, convert.(eltype(x1), collect(x))) # copy!(SparseVector, AbstractVector)
        @test mismatch(x1, collect(x), Tv=Float64) === nothing
    end
    @static if COMPREHENSIVE
    # a value that does not convert leaves the destination as it was
    let dst = sparsevec([1], [1], 5), src = sparsevec([1, 2, 3], [1.0, 2.5, 3.0], 5)
        @test_throws InexactError copy!(dst, src)
        @test mismatch(dst, [1, 0, 0, 0, 0]) === nothing && nnz(dst) == 1
        @test_throws InexactError copyto!(dst, src)
        @test mismatch(dst, [1, 0, 0, 0, 0]) === nothing && nnz(dst) == 1
        @test_throws InexactError copyto!(dst, sparse([1, 2], [1, 2], [0.5, 1.0]))
        @test mismatch(dst, [1, 0, 0, 0, 0]) === nothing && nnz(dst) == 1
        @test_throws InexactError copy!(dst, [1.0, 2.5, 0.0, 0.0, 0.0])
        @test mismatch(dst, [1, 0, 0, 0, 0]) === nothing && nnz(dst) == 1
        @test mismatch(copy!(dst, sparsevec([2, 4], [3.0, 4.0], 5)), [0, 3, 0, 4, 0]) === nothing
        f = SparseArrays.FixedSparseVector(sparsevec([1, 2], [1.0, 2.0], 4))
        @test_throws ArgumentError copy!(f, sparsevec([3], [5.0], 4))
        @test nonzeroinds(f) == [1, 2] && nonzeros(f) == [1.0, 2.0]
    end
    # a dense source of another eltype, and one that holds `-0.0`, which a sparse matrix
    # and a view of a sparse vector keep as well
    @test mismatch(copy!(spzeros(5), [1, 0, 2, 0, 0]), [1.0, 0, 2, 0, 0]) === nothing
    let x = copyto!(spzeros(2), [-0.0, 1.0])
        @test nnz(x) == 2 && signbit(x[1])
    end
    # `copy` of a view of one entry is a zero-dimensional array, as for dense
    @test copy(view(sparsevec([1, 2, 3]), 2))::Array{Int,0} == fill(2)
    @test copy(view(sparse([1 2; 3 4]), 1, 2))::Array{Int,0} == fill(2)
    end
end
@testset "vec/float/complex" begin
    a = SparseVector(8, [2, 5, 6], [12, 35, 72])
    # vec
    @test vec(a) == a

    # float
    af = float(a)
    @test float(af) == af
    @test isa(af, SparseVector{Float64,Int})
    @test exact_equal(af, SparseVector(8, [2, 5, 6], [12., 35., 72.]))
    @test sparsevec(transpose(transpose(af))) == af

    # complex
    acp = complex(af)
    @test complex(acp) == acp
    @test isa(acp, SparseVector{ComplexF64,Int})
    @test exact_equal(acp, SparseVector(8, [2, 5, 6], complex([12., 35., 72.])))
    @test sparsevec((acp')') == acp
    # a fixed vector reads as a plain one
    cf = complex(fixed(af))
    @test cf isa SparseVector{ComplexF64,Int} && cf == acp
    @static if COMPREHENSIVE
    # a writable result does not share its pattern with the argument
    for f in (float, complex)
        x = sparsevec([1], [1], 5); y = f(x); y[3] = 2
        @test exact_equal(x, sparsevec([1], [1], 5))
    end
    end
end

@testset "Type conversion" begin
    spv_x1 = SparseVector(8, [2, 5, 6], [1.25, -0.75, 3.5])
    x1_full = [0.0, 1.25, 0.0, 0.0, -0.75, 3.5, 0.0, 0.0]
    let x = convert(SparseVector, sparse([2, 5, 6], [1, 1, 1], [1.25, -0.75, 3.5], 8, 1))
        @test isa(x, SparseVector{Float64,Int})
        @test exact_equal(x, spv_x1)
    end
    @static if COMPREHENSIVE
    # the vector made from a one-column matrix shares no buffer with it
    let S = sparse([2, 5, 6], [1, 1, 1], [1.25, -0.75, 3.5], 8, 1), S0 = copy(S)
        for x in (SparseVector(S), convert(SparseVector, S))
            SparseArrays.dropstored!(x, 2); x[1] = 4.0; nonzeros(x) .= 0
            @test exact_equal(S, S0)
        end
        @test exact_equal(SparseVector{Float64}(S), spv_x1)
        F = SparseArrays.FixedSparseVector(S)
        @test F isa SparseArrays.FixedSparseVector{Float64,Int} && exact_equal(F, spv_x1)
    end
    end

    let x = spv_x1, xf = x1_full
        xc = convert(SparseVector, xf)
        @test isa(xc, SparseVector{Float64,Int})
        @test exact_equal(xc, x)

        xc = convert(SparseVector{ComplexF64}, x)
        @test isa(xc, SparseVector{ComplexF64,Int})
        @test exact_equal(xc, SparseVector(8, [2, 5, 6], ComplexF64[1.25, -0.75, 3.5]))

        @static if COMPREHENSIVE
        xc = convert(SparseVector{ComplexF64,Int}, x)
        @test isa(xc, SparseVector{ComplexF64,Int})
        @test exact_equal(xc, SparseVector(8, [2, 5, 6], ComplexF64[1.25, -0.75, 3.5]))
        end

        xm = convert(SparseMatrixCSC, x)
        @test isa(xm, SparseMatrixCSC{Float64,Int})
        @test mismatch(xm, reshape(xf, 8, 1)) === nothing

        xm = convert(SparseMatrixCSC{ComplexF64}, x)
        @test isa(xm, SparseMatrixCSC{ComplexF64,Int})
        @test mismatch(xm, reshape(xf, 8, 1), Tv=ComplexF64) === nothing

        xc = SparseVector(x)
        @test exact_equal(xc, x) && nonzeroinds(xc) !== nonzeroinds(x)
    end
    @static if COMPREHENSIVE
    # a dense vector of another eltype
    for T in (SparseVector{Float64,Int}, SparseVector{Float64})
        @test exact_equal(convert(T, [1, 0, 2]), SparseVector(3, [1, 3], [1.0, 2.0]))
        @test exact_equal(T([1, 0, 2]), SparseVector(3, [1, 3], [1.0, 2.0]))
    end
    @test exact_equal(SparseVector{Float32,Int}(SparseArrays.FixedSparseVector(spv_x1)),
                      SparseVector(8, [2, 5, 6], Float32[1.25, -0.75, 3.5]))
    end
end

@static if COMPREHENSIVE
@testset "Conversion from other issparse types" begin
    n = 10
    M = [mod1(i + 3j, 9) for i in 1:n, j in 1:n]
    D = Diagonal(M)
    Bl = Bidiagonal(M, :L)
    Bu = Bidiagonal(M, :U)
    T = Tridiagonal(M)
    S = SymTridiagonal(Symmetric(M))
    @test SparseMatrixCSC(D) == D
    @test SparseMatrixCSC(Bl) == Bl
    @test SparseMatrixCSC(Bu) == Bu
    @test SparseMatrixCSC(T) == T
    @test SparseMatrixCSC(S) == S
    # the constructors above forward to the typed ones, so one structure carries the types
    @test SparseMatrixCSC{Float64, Int16}(T) == T
end
end

@testset "repeat" begin
    spv_x1 = SparseVector(8, [2, 5, 6], [1.25, -0.75, 3.5])
    x1_full = [0.0, 1.25, 0.0, 0.0, -0.75, 3.5, 0.0, 0.0]
    for m = 0:3
        @test issparse(repeat(spv_x1, m))
        @test mismatch(repeat(spv_x1, m), repeat(x1_full, m)) === nothing
        for n = 0:3
            @test issparse(repeat(spv_x1, m, n))
            @test mismatch(repeat(spv_x1, m, n), repeat(x1_full, m, n)) === nothing
        end
    end
end

@static if COMPREHENSIVE
@testset "sparsemat: combinations with sparse matrix" begin
    let S = fixture(Float64, 4, 8)
        Sf = Array(S)
        @assert isa(Sf, Matrix{Float64})

        # get a single column
        for j = 1:size(S,2)
            col = S[:, j]
            @test isa(col, SparseVector{Float64,Int})
            @test length(col) == size(S,1)
            @test Array(col) == Sf[:,j]
        end

        # Get a reshaped vector
        v = S[:]
        @test isa(v, SparseVector{Float64,Int})
        @test length(v) == length(S)
        @test Array(v) == Sf[:]

        # Get a linear subset
        for i=0:length(S)
            v = S[1:i]
            @test isa(v, SparseVector{Float64,Int})
            @test length(v) == i
            @test Array(v) == Sf[1:i]
        end
        for i=1:length(S)+1
            v = S[i:end]
            @test isa(v, SparseVector{Float64,Int})
            @test length(v) == length(S) - i + 1
            @test Array(v) == Sf[i:end]
        end
        for i=0:div(length(S),2)
            v = S[1+i:end-i]
            @test isa(v, SparseVector{Float64,Int})
            @test length(v) == length(S) - 2i
            @test Array(v) == Sf[1+i:end-i]
        end
    end

    @static if COMPREHENSIVE
    let r = [1,10], S = sparse(r, r, float(r))   # two entries in a 10x10 matrix
        Sf = Array(S)
        @assert isa(Sf, Matrix{Float64})

        inds = [1,1,1,1,1,1]
        v = S[inds]
        @test isa(v, SparseVector{Float64,Int})
        @test length(v) == length(inds)
        @test Array(v) == Sf[inds]

        inds = [2,2,2,2,2,2]
        v = S[inds]
        @test isa(v, SparseVector{Float64,Int})
        @test length(v) == length(inds)
        @test Array(v) == Sf[inds]

        # get a single column
        for j = 1:size(S,2)
            col = S[:, j]
            @test isa(col, SparseVector{Float64,Int})
            @test length(col) == size(S,1)
            @test Array(col) == Sf[:,j]
        end

        # Get a reshaped vector
        v = S[:]
        @test isa(v, SparseVector{Float64,Int})
        @test length(v) == length(S)
        @test Array(v) == Sf[:]

        # Get a linear subset
        for i=0:length(S)
            v = S[1:i]
            @test isa(v, SparseVector{Float64,Int})
            @test length(v) == i
            @test Array(v) == Sf[1:i]
        end
        for i=1:length(S)+1
            v = S[i:end]
            @test isa(v, SparseVector{Float64,Int})
            @test length(v) == length(S) - i + 1
            @test Array(v) == Sf[i:end]
        end
        for i=0:div(length(S),2)
            v = S[1+i:end-i]
            @test isa(v, SparseVector{Float64,Int})
            @test length(v) == length(S) - 2i
            @test Array(v) == Sf[1+i:end-i]
        end
    end
    end
end
end

@testset "reverse" begin
    @testset "$name" for (name, s) in (("standard", sparsevec([2, 4, 5 ,8], [0.1, 0.2, 0.3, 0.4], 10)),
                (@static COMPREHENSIVE ? (("fixture", fixturevec(Float64, 20)),) : ())...,
                ("zeros", spzeros(4)),
                ("fixed", SparseArrays.fixed(sparsevec([2, 4, 5 ,8], [0.1, 0.2, 0.3, 0.4], 10))))
        w = collect(s)
        @testset for start in axes(s,1), stop in start:lastindex(s,1)
            srev = reverse(s, start, stop)
            @test nnz(srev) == nnz(s)
            @test mismatch(srev, reverse(w, start, stop)) === nothing
        end
    end
    @testset "views" for Ti in (Int, (@static COMPREHENSIVE ? (Int32,) : ())...)
        A = SparseMatrixCSC{ComplexF64,Ti}(sparse([1,3,4,4,6], [2,2,2,3,2], [1.0,2,3,4,5], 8, 3))
        A[4,2] = 0
        x = view(A, :, 2)
        xc = collect(x)
        @test which(reverse, (typeof(x),)).module === SparseArrays
        r = reverse(x)
        @test mismatch(r, reverse(xc), Ti=Ti) === nothing && r isa SparseVector{ComplexF64,Ti} && nnz(r) == 4
        r = reverse(x, 2, 5)
        @test mismatch(r, reverse(xc, 2, 5), Ti=Ti) === nothing && r isa SparseVector{ComplexF64,Ti} && nnz(r) == 4
        @test x == xc   # the parent is untouched
    end
    @testset "reverse! of a fixed pattern" begin
        # also when the pattern is its own mirror
        s = sparsevec([2, 5, 6, 9], [1.0, 2, 3, 4], 10)
        f = fixed(s)
        @test_throws ArgumentError reverse!(f)
        @test exact_equal(f, s)
    end
    @static if COMPREHENSIVE
    x = SparseVector(big(typemax(Int)) + 10, BigInt[1, 5], [1.0, 2.0])
    @test nonzeroinds(reverse(x)) == [big(typemax(Int)) + 6, big(typemax(Int)) + 10]
    @test nonzeroinds(reverse!(copy(x), 1, 5)) == [1, 5]
    end
end

## math

@testset "Arithmetic operations" begin
    spv_x1 = SparseVector(8, [2, 5, 6], [1.25, -0.75, 3.5])
    spv_x2 = SparseVector(8, [1, 2, 6, 7], [3.25, 4.0, -5.5, -6.0])

    @static if COMPREHENSIVE
    @testset "an entry that is not stored is still a zero operand" begin
        x = sparsevec([1, 3], [1.0, 0.0], 4); xd = Vector(x)
        for a in (0, 0.0, NaN, Inf, 2), v in (x, view(x, :))
            @test isequal(Vector(v / a), xd / a)
        end
        @test mismatch(x / 2, xd / 2) === nothing && nonzeroinds(x / 2) == [1, 3]
        a = sparsevec([1, 3], [Inf, 2.0], 4); b = sparsevec([2, 3], [1.0, NaN], 4)
        for f in (*, min, max), g in (map, broadcast)
            @test isequal(Vector(g(f, a, b)), g(f, Vector(a), Vector(b)))
            @test isequal(Vector(g(f, b, a)), g(f, Vector(b), Vector(a)))
        end
        # so it is for other `AbstractSparseVector` subtypes
        for g in (map, broadcast)
            @test mismatch(g(*, WrappedSparseVector(a), WrappedSparseVector(b)), g(*, Vector(a), Vector(b))) === nothing
        end
    end
    end

    let x = spv_x1, x2 = spv_x2
        # negate
        @test exact_equal(-x, SparseVector(8, [2, 5, 6], [-1.25, 0.75, -3.5]))

        # abs and abs2
        @test exact_equal(abs.(x), SparseVector(8, [2, 5, 6], abs.([1.25, -0.75, 3.5])))
        @test exact_equal(abs2.(x), SparseVector(8, [2, 5, 6], abs2.([1.25, -0.75, 3.5])))

        # plus and minus
        xa = SparseVector(8, [1,2,5,6,7], [3.25,5.25,-0.75,-2.0,-6.0])

        @test exact_equal(x + x, x * 2)
        @test exact_equal(x + x2, xa)
        @test exact_equal(x2 + x, xa)

        xb = SparseVector(8, [1,2,5,6,7], [-3.25,-2.75,-0.75,9.0,6.0])
        @test exact_equal(x - x, SparseVector(8, Int[], Float64[]))
        @test exact_equal(x - x2, xb)
        @test exact_equal(x2 - x, -xb)

        @test Array(x) + x2 == Array(xa)
        @test Array(x) - x2 == Array(xb)
        @test x + Array(x2) == Array(xa)
        @test x - Array(x2) == Array(xb)
        # sparse with dense is dense, as for matrices (#516); values are checked above
        @test x + Array(x2) isa Vector{Float64}
        @static if COMPREHENSIVE
        @test Array(x) - view(x2, :) isa Vector{Float64}
        @test view(Array(x), 1:8) + x2 isa Vector{Float64}
        @test x + reshape(Array(x2), 8, 1) isa Matrix{Float64}
        @test SparseVector(2, [1], Real[1.5]) + [1, 2] == [2.5, 2]
        @test sparse([2]) + fill(1) == [3]
        end
        # one pass: a single result array is allocated, not a dense copy of the sparse operand too
        let xs = sparsevec(1:10:1000, 1.0:100.0, 1000), yd = collect(1.0:1000.0), plus(a, b) = a + b, minus(a, b) = a - b
            plus(xs, yd); minus(yd, xs)
            @test @allocated(plus(xs, yd)) < 1.5 * sizeof(yd)
            @test @allocated(minus(yd, xs)) < 1.5 * sizeof(yd)
        end

        # `+` and `-` are the `map` kernels: `x + y`, `map(+, x, y)` and `x .+ y` agree and store
        # an entry only where the computed value is nonzero; a length mismatch throws even
        # under `@inbounds`; other `AbstractSparseVector` subtypes keep the sparse merge
        z = SparseVector(5, [1, 2, 3], [1.0, 0.0, 2.0]); w = SparseVector(5, [1, 4], [-1.0, 3.0])
        r = SparseVector(5, [3, 4], [2.0, 3.0])
        @test exact_equal(z + w, r) && exact_equal(map(+, z, w), r) && exact_equal(z .+ w, r)
        @static if COMPREHENSIVE
        inbounds_plus(a, b) = @inbounds a + b
        @test_throws DimensionMismatch inbounds_plus(view(z, 1:4), view(w, 1:3))
        end
        a = WrappedSparseVector(sparsevec([1, 3], [1.0, 2.0], 5))
        @test a + a isa SparseVector && a + a == [2, 0, 4, 0, 0]
        @test_throws DimensionMismatch a + WrappedSparseVector(sparsevec([1], [1.0], 4))
        # a view reads as the vector it stores with the parent's index type, and a fixed
        # input as a plain vector
        @static if COMPREHENSIVE
        A32 = SparseMatrixCSC{Float64,Int32}(sparse([1, 4], [2, 2], [-1.0, 3.0], 5, 2))
        @test exact_equal(view(A32, :, 2) - SparseVector{Float64,Int32}(z),
                          SparseVector{Float64,Int32}(SparseVector(5, [1, 3, 4], [-2.0, -2.0, 3.0])))
        end
        fr = SparseArrays.fixed(copy(z)) + w
        @test fr isa SparseVector && exact_equal(fr, r)

        # multiplies
        xm = SparseVector(8, [2, 6], [5.0, -19.25])
        @test exact_equal(x .* x, abs2.(x))
        @test exact_equal(x .* x2, xm)
        @test exact_equal(x2 .* x, xm)
        @test exact_equal(map(*, x, x2), xm)   # the merge over the common stored entries

        @test Array(x) .* x2 == Array(xm)
        @static if COMPREHENSIVE
        @test x .* Array(x2) == Array(xm)
        end

        # max & min
        @test exact_equal(max.(x, x), x)
        @test exact_equal(max.(x, x2),
            SparseVector(8, Int[1, 2, 6], Float64[3.25, 4.0, 3.5]))
        @static if COMPREHENSIVE
        @test exact_equal(min.(x, x2),
            SparseVector(8, Int[2, 5, 6, 7], Float64[1.25, -0.75, -5.5, -6.0]))
        end

    end

    test_vectors = [
        (spv_x1, spv_x2),
        (SparseVector(5, [1], [1.0]), SparseVector(5, [1], [3.0])),
        (SparseVector(5, [2], [1.0]), SparseVector(5, [1], [3.0])),
        (SparseVector(5, [1], [1.0]), SparseVector(5, [2], [3.0])),
        (SparseVector(5, [3], [2.0]), SparseVector(5, [4], [3.0])),
        (SparseVector(5, Int[], Float64[]), SparseVector(5, [4], [3.0])),
    ]
    @testset "View operations $((collect(xa), collect(xb))), op $op" for (xa, xb) in (@static COMPREHENSIVE ? test_vectors : test_vectors[[1, end]]), op in (-, +)
        r1 = op(@view(xa[1:end]), @view(xb[1:end]))
        @test r1 == op(xa, xb)
        @test r1 isa SparseVector
        r2 = op(@view(xa[2:end-1]), @view(xb[2:end-1]))
        @test r2 == op(xa, xb)[2:end-1]
        @test r2 isa SparseVector
        @static if COMPREHENSIVE
        r3 = op(@view(xb[1:end]), big.(xa))
        @test r3 == big.(op(xb, xa))
        @test r3 isa SparseVector
        end
        # empty views
        r4 = op(@view(xa[1:2]), @view(xb[1:2]))
        @test r4 == op(xa, xb)[1:2]
        @test r4 == @view(op(xa, xb)[1:2])
        @test r4 isa SparseVector
        r5 = op(@view(xa[end-1:end]), @view(xb[end-1:end]))
        @test r5 == op(xa, xb)[end-1:end]
        @test r5 isa SparseVector
    end

    ### Complex

    let x = spv_x1, x2 = spv_x2
        # complex
        @test exact_equal(complex.(x, x),
            SparseVector(8, [2,5,6], [1.25+1.25im, -0.75-0.75im, 3.5+3.5im]))
        @test exact_equal(complex.(x, x2),
            SparseVector(8, [1,2,5,6,7], [3.25im, 1.25+4.0im, -0.75+0.0im, 3.5-5.5im, -6.0im]))
        @test exact_equal(complex.(x2, x),
            SparseVector(8, [1,2,5,6,7], [3.25+0.0im, 4.0+1.25im, -0.75im, -5.5+3.5im, -6.0+0.0im]))

        # real, imag and conj

        @test real(x) === x
        @test exact_equal(imag(x), spzeros(Float64, length(x)))
        @test conj(x) === x

        xcp = complex.(x, x2)   # real and imag keep the pattern of xcp, zeros included
        @test real(xcp) == x && nonzeroinds(real(xcp)) == nonzeroinds(xcp)
        @test imag(xcp) == x2 && nonzeroinds(imag(xcp)) == nonzeroinds(xcp)
        @test exact_equal(conj(xcp), complex.(x, -x2))
    end
end
@static if COMPREHENSIVE
@testset "Zero-preserving math functions: sparse -> sparse" begin
    rnd_x0 = fixturevec(Float64, 50)
    rnd_x0f = Array(rnd_x0)
    rnd_x1 = fixturevec(Float64, 50) / 8   # fractional values, some of which `floor` takes to zero
    rnd_x1f = Array(rnd_x1)
    # every function takes the same broadcast kernel; these differ in their result at the
    # stored entries only
    x1operations = (floor,)
    x0operations = (sin,)
    @static if !COMPREHENSIVE
        x1operations, x0operations = (floor,), (sin,)
    end

    for (spvec, densevec, operations) in (
            (rnd_x0, rnd_x0f, x0operations),
            (rnd_x1, rnd_x1f, x1operations) )
        for op in operations
            spresvec = op.(spvec)
            @test spresvec == op.(densevec)
            @test nonzeroinds(spresvec) == nonzeroinds(spvec)   # the pattern is kept, zeros included
            resvaltype = typeof(op(zero(eltype(spvec))))
            resindtype = SparseArrays.indtype(spvec)
            @test isa(spresvec, SparseVector{resvaltype,resindtype})
        end
    end
end
end
@static if COMPREHENSIVE
@testset "Non-zero-preserving math functions: sparse -> dense" begin
    rnd_x0 = fixturevec(Float64, 50)
    rnd_x0f = Array(rnd_x0)
    # every function takes the same broadcast kernel
    for op in (exp,)
        spvec = rnd_x0
        densevec = rnd_x0f
        spresvec = op.(spvec)
        @test spresvec == op.(densevec)
        resvaltype = typeof(op(zero(eltype(spvec))))
        @test isa(spresvec, Vector{resvaltype})
    end
end
end

### Reduction

@static if COMPREHENSIVE
@testset "sum, norm" begin
    spv_x1 = SparseVector(8, [2, 5, 6], [1.25, -0.75, 3.5])
    x = spv_x1
    f = t -> abs(t) + one(t)
    @test sum(x) == 4.0
    @test sum(abs, x) == 5.5
    @test sum(abs2, x) == 14.375
    @static if COMPREHENSIVE
    @test @inferred(sum(t -> true, x)) === 8
    end
    @test @inferred(sum(f, x)) == 13.5

    @static if COMPREHENSIVE
    @test @inferred(sum(t -> true, spzeros(Float64, 8))) === 8
    end
    @test @inferred(sum(f, spzeros(Float64, 8))) === 8.0

    # reducing over an empty collection throws for an arbitrary `f`, as for dense
    @test @inferred(sum(abs2, spzeros(Float64, 0))) === 0.0
    @test_throws ArgumentError sum(f, spzeros(Float64, 0))

    @test norm(x) == sqrt(14.375)
    @test norm(x, 1) == 5.5
    @test norm(x, 2) == sqrt(14.375)
    @test norm(x, Inf) == 3.5
    # an entry that is not stored decides the norm for a negative `p`, as for dense
    xd = Vector(x)
    for p in (-Inf, -1, -0.5), v in (x, view(x, :), view(sparse(x), :, 1))
        @test norm(v, p) === norm(xd, p) === 0.0
    end
    @test norm(sparsevec([1, 2], [2.0, 3.0]), -Inf) === 2.0
    @test norm(sparsevec([1, 2], [2.0, 3.0]), -1) ≈ norm([2.0, 3.0], -1)
    @test isnan(norm(sparsevec([1], [NaN], 3), -1))
    @test norm(spzeros(3), -Inf) === 0.0

    # reductions along the dimension of an empty vector, and of a range view
    @test any(iszero, spzeros(0); dims=1) == any(iszero, zeros(0); dims=1)
    @test count(iszero, spzeros(0); dims=1) == count(iszero, zeros(0); dims=1)
    @test maximum(spzeros(0); dims=1, init=0.0) == maximum(zeros(0); dims=1, init=0.0)
    @test extrema(view(x, 1:3); dims=1) == extrema(view(xd, 1:3); dims=1)
end
end

@testset "maximum, minimum, findmax, findmin" begin
    spv_x1 = SparseVector(8, [2, 5, 6], [1.25, -0.75, 3.5])
    f = t -> abs(t) + one(t)
    let x = spv_x1
        @test maximum(x) == 3.5
        @test findmax(x) == findmax(Vector(x)) == (3.5, 6)
        @test findmax(x -> -x, x) == findmax(-x) == (0.75, 5)
        @test minimum(x) == -0.75
        @test findmin(x) == findmin(Vector(x)) == (-0.75, 5)
        @test findmin(SparseVector(3, [1, 2], [2.0, 2.0])) == (0.0, 3)   # the stored entries lead
        @static if COMPREHENSIVE
        @test findmin(x -> -x, x) == findmin(-x) == (-3.5, 6)
        end
        @test maximum(abs, x) == 3.5
        @test minimum(abs, x) == 0.0
        @static if COMPREHENSIVE
        @test @inferred(minimum(t -> true, x)) === true
        @test @inferred(maximum(t -> true, x)) === true
        end
        @test @inferred(minimum(f, x)) == 1.0
        @test @inferred(maximum(f, x)) == 4.5
        @static if COMPREHENSIVE
        @test @inferred(minimum(t -> t + one(t), x)) == 0.25
        @test @inferred(maximum(t -> -abs(t) + one(t), x)) == 1.0
        end
    end

    let x = abs.(spv_x1)
        @test maximum(x) == 3.5
        @test findmax(x) == findmax(Vector(x)) == (3.5, 6)
        @static if COMPREHENSIVE
        @test findmax(abs2, x) == findmax(abs2.(x)) == findmax(Vector(abs2.(x)))
        end
        @test minimum(x) == 0.0
        @test findmin(x) == findmin(Vector(x)) == (0.0, 1)
        @static if COMPREHENSIVE
        @test findmin(abs2, x) == findmin(abs2.(x)) == findmin(Vector(abs2.(x)))
        end
    end

    let x = -abs.(spv_x1)
        @test maximum(x) == 0.0
        @test findmax(x) == findmax(Vector(x)) == (0.0, 1)
        @test minimum(x) == -3.5
        @test findmin(x) == findmin(Vector(x)) == (-3.5, 6)
    end

    let x = SparseVector(3, [1, 2, 3], [-4.5, 2.5, 3.5])
        @test maximum(x) == 3.5
        @test findmax(x) == findmax(Vector(x)) == (3.5, 3)
        @test minimum(x) == -4.5
        @test findmin(x) == findmin(Vector(x)) == (-4.5, 1)
        @test maximum(abs, x) == 4.5
        @test minimum(abs, x) == 2.5
    end

    let x = SparseVector(3, [1, 2, 3], [4.5, 0.0, 3.5])
        @test minimum(x) == 0.0
        @test findmin(x) == findmin(Vector(x)) == (0.0, 2)
    end

    let x = SparseVector(3, [1, 2, 3], [-4.5, 0.0, -3.5])
        @test maximum(x) == 0.0
        @test findmax(x) == findmax(Vector(x)) == (0.0, 2)
    end

    for i in (2, 3)
        let x = SparseVector(4, [1, i, 4], [4.5, 0.0, 3.5])
            @test minimum(x) == 0.0
            @test findmin(x) == findmin(Vector(x)) == (0.0, 2)
        end

        let x = SparseVector(4, [1, i, 4], [-4.5, 0.0, -3.5])
            @test maximum(x) == 0.0
            @test findmax(x) == findmax(Vector(x)) == (0.0, 2)
        end
    end

    let x = spzeros(Float64, 8)
        @test maximum(x) == 0.0
        @test minimum(x) == 0.0
        @test maximum(abs, x) == 0.0
        @test minimum(abs, x) == 0.0
        @test @inferred(minimum(f, x)) === 1.0
        @test @inferred(maximum(f, x)) === 1.0
        @test @inferred(sum(f, x)) === 8.0   # every element is a structural zero, counted once
    end

    let x = spzeros(Float64, 0)
        @test_throws "reducing over an empty" minimum(f, x)
        @test_throws "reducing over an empty" maximum(f, x)
        @test_throws ArgumentError findmin(x)
        @test_throws ArgumentError findmax(x)
    end

    let
        v = spzeros(Bool, 5)
        @test !any(v)
        @test !all(v)
        @test iszero(v)
        @test count(v) == 0
        v = SparseVector(5, [1], [false])
        @test !any(v)
        @test !all(v)
        @test iszero(v)
        @test count(v) == 0
        v[2] = true
        @test any(v)
        @test !all(v)
        @test count(v) == 1
        v .= true
        @test any(v)
        @test all(v)
        @test count(v) == length(v)
    end

    let v = spzeros(0)
        @test all(!iszero, v)
        @test !any(iszero, v)
    end

    @static if COMPREHENSIVE
    # an `Int` index on every path, agreeing with dense, whatever the index type
    @testset "findmin/findmax index type" begin
        xs = (SparseVector(5, Int32[], Float64[]),               # no stored entries
              SparseVector(5, Int32[2, 4], [2.0, -1.0]),          # implicit zero first
              SparseVector(5, Int32[1, 2, 4], [2.0, 0.0, -1.0]),  # stored zero before the implicit one
              SparseVector(3, Int32[1, 2, 3], [-1.0, 2.0, 3.0]),  # all stored
              SparseVector(3, Int32[3], [-0.0]),
              SparseVector(3, Int32[2], [NaN]))
        fs = (t -> t^2 - t, t -> t == 0 ? NaN : t)   # ties with `f(0)`, NaN at the implicit zero
        for x in xs, (fun, arg) in ((findmin, argmin), (findmax, argmax))
            d = Vector(x)
            @test @inferred(fun(x)) === fun(d)
            @test @inferred(arg(x)) === arg(d)
            for f in fs
                @test @inferred(fun(f, x)) === fun(f, d)
            end
        end
    end
    end
end

### linalg

@testset "BLAS Level-1" begin

    let x = fixturevec(Float64, 16), x2 = sparsevec([1, 3, 4, 8, 9, 15, 16], [2.0, -1.5, 0.0, 4.0, 0.25, -3.0, 7.0], 16)
        xf = Array(x)
        xf2 = Array(x2)

        @testset "axpy!" begin
            for c in [1.0, -1.0, 2.0, -2.0]
                y = Array(x)
                @test LinearAlgebra.axpy!(c, x2, y) === y
                @test y == Array(x2 * c + x)
            end
        end
        @testset "dot" begin
            dv = dot(xf, xf2)
            @test dot(x, x) == sum(abs2, x)
            @test dot(x2, x2) == sum(abs2, x2)
            @test dot(x, x2) ≈ dv
            @test dot(x2, x) ≈ dv
            @test dot(Array(x), x2) ≈ dv
            @test dot(x, Array(x2)) ≈ dv
        end
    end

    let x = fixturevec(ComplexF64, 32),
        y = sparsevec([1, 3, 4, 8, 17, 31, 32], ComplexF64[2 - im, 1.5im, 0, 4 + 3im, -0.25 + im, -3 - 2im, 7im], 32)
        xf = Array(x)::Vector{ComplexF64}
        yf = Array(y)::Vector{ComplexF64}
        @test dot(x, x) ≈ dot(xf, xf)
        @test dot(x, y) ≈ dot(xf, yf)
        # a dense operand: the first argument is the one conjugated
        @test dot(xf, y) ≈ dot(xf, yf)
        @test dot(x, yf) ≈ dot(xf, yf)
        @static if COMPREHENSIVE
        # the same vector twice gives the type any other pair gives
        @test dot(x, x)::ComplexF64 == dot(x, copy(x))::ComplexF64
        @test (x'x)::ComplexF64 == dot(x, x)
        end
    end
    # one side far longer than the other is galloped through, not walked
    let i = collect(2:2:1000), v = ComplexF64.(i, -i), j = [1, 4, 5, 1000], w = [2.0 - im, 3im, 7.0, -im]
        x, y = sparsevec(i, v, 2000), sparsevec(j, w, 2000)
        xf, yf = Array(x), Array(y)
        @test dot(x, y) ≈ dot(xf, yf)
        @test dot(y, x) ≈ dot(yf, xf)
        # a merge reads every stored index of `x` up to the last of `y`
        c = CountedReads(i)
        @test SparseArrays._spdot(dot, 1, length(i), c, v, 1, length(j), j, w) ≈ dot(xf, yf)
        @test c.reads[] < length(i) ÷ 4
        c = CountedReads(i)
        @test SparseArrays._spdot(dot, 1, length(j), j, w, 1, length(i), c, v) ≈ dot(yf, xf)
        @test c.reads[] < length(i) ÷ 4
        @static if COMPREHENSIVE
        # an entry of the short side past the end of the long one, on either side
        z = sparsevec([4, 1500], [1.0, 2.0], 2000)
        @test dot(x, z) ≈ dot(xf, Array(z))
        @test dot(z, x) ≈ dot(Array(z), xf)
        # a range inside the long side
        @test SparseArrays._spdot(dot, 101, 400, i, v, 1, 3, [100, 202, 800], w) ≈ conj(v[101]) * w[2] + conj(v[400]) * w[3]
        @test SparseArrays._spdot(dot, 1, 3, [100, 202, 800], w, 101, 400, i, v) ≈ conj(w[2]) * v[101] + conj(w[3]) * v[400]
        # the same pairs as a merge: a stored zero still meets an `Inf`, and nothing else does
        s = sparsevec(i, [k == 4 ? 0.0 : 1.0 for k in i], 2000)
        @test isnan(dot(s, sparsevec([4], [Inf], 2000)))
        @test dot(s, sparsevec([3], [Inf], 2000)) == 0
        end
    end
    @static if COMPREHENSIVE
    # matrix-valued entries have no `zero`, but the result is a scalar
    let x = sparsevec([1, 3], [[1.0 2.0; 3.0 4.0], [0.5 -1.0; 2.0 0.25]], 4), y = sparsevec([3, 4], [[2.0 0.0; -1.0 3.0], [1.0 1.0; 0.0 5.0]], 4),
        yd = [zeros(2, 2) for _ in 1:4]
        yd[3], yd[4] = nonzeros(y)
        r = dot(nonzeros(x)[2], nonzeros(y)[1])
        @test dot(x, y) ≈ dot(x, yd) ≈ dot(yd, x)' ≈ r
        @test dot(x, spzeros(Matrix{Float64}, 4)) == 0
        @test dot(x, x) == dot(x, copy(x)) == sum(v -> dot(v, v), nonzeros(x))
    end
    # an abstract eltype has no inferable result type to take a `zero` of
    for T in (Real, Number)
        x = SparseVector{T,Int}(3, [1, 3], T[2, 3])
        @test dot(x, x) == dot(Vector(x), Vector(x)) == 13
        @test dot(x, copy(x)) == 13
        e = spzeros(T, 3)
        @test dot(e, e) == dot(e, copy(e)) == 0
    end
    # the constructor does not check the stored indices, so the kernels that index a dense
    # array with them must: an index past the end is an error, not a read or write there
    let x = SparseVector(3, [4], [1.0]), d = ones(3)
        @test_throws BoundsError dot(d, x)
        @test_throws BoundsError dot(x, d)
        @test_throws BoundsError x + d
        @test_throws BoundsError d - x
        @test_throws BoundsError x == d
        @test d == ones(3)
    end
    end
end

@testset "fkeep!" begin
    x = sparsevec(1:7, [3., 2., -1., 1., -2., -3., 3.], 7)
    # droptol
    xdrop = SparseArrays.droptol!(copy(x), 1.5)
    @test exact_equal(xdrop, SparseVector(7, [1, 2, 5, 6, 7], [3., 2., -2., -3., 3.]))
    SparseArrays.droptol!(xdrop, 2.5)
    @test exact_equal(xdrop, SparseVector(7, [1, 6, 7], [3., -3., 3.]))
    SparseArrays.droptol!(xdrop, 3.)
    @test exact_equal(xdrop, SparseVector(7, Int[], Float64[]))

    xdrop = copy(x)
    # This will keep index 1, 3, 4, 7 in xdrop
    f_drop(i, x) = (abs(x) == 1.) || (i in [1, 7])
    SparseArrays.fkeep!(f_drop, xdrop)
    @test exact_equal(xdrop, SparseVector(7, [1, 3, 4, 7], [3., -1., 1., 3.]))
    @test_deprecated SparseArrays.fkeep!(xdrop, f_drop)
    @static if COMPREHENSIVE
        @test allocated_bytes(dropzeros!, x) == 0
        # the entries visited before the throw are filtered and the others are kept
        x = sparsevec([1, 2, 3], [-1.0, 1.0, 2.0])
        @test_throws ErrorException SparseArrays.fkeep!((i, v) -> i == 3 ? error("stop") : v > 0, x)
        @test mismatch(x, [0.0, 1.0, 2.0]) === nothing && nnz(x) == 2
    end
end

@static if COMPREHENSIVE
@testset "dropzeros[!] with length=$m" for m in (10, (@static COMPREHENSIVE ? (20, 30) : ())...)
    v = sparsevec(1:3:m, inv.(1:3:m), m)
    struczerosv = findall(x -> x == 0, v)
    # the two sets share entries, which then hold a negative zero
    poszerosinds = struczerosv[1:2:end]
    negzerosinds = struczerosv[1:3:end]
    vposzeros = copy(v)
    vposzeros[poszerosinds] .= 2
    vnegzeros = copy(v)
    vnegzeros[negzerosinds] .= -2
    vbothsigns = copy(vposzeros)
    vbothsigns[negzerosinds] .= -2
    map!(x -> x == 2 ? 0.0 : x, nonzeros(vposzeros), nonzeros(vposzeros))
    map!(x -> x == -2 ? -0.0 : x, nonzeros(vnegzeros), nonzeros(vnegzeros))
    map!(x -> x == 2 ? 0.0 : x == -2 ? -0.0 : x, nonzeros(vbothsigns), nonzeros(vbothsigns))
    for vwithzeros in ((@static COMPREHENSIVE ? (vposzeros, vnegzeros) : ())..., vbothsigns)
        # Basic functionality / dropzeros!
        @test dropzeros!(copy(vwithzeros)) == v
        # Basic functionality / dropzeros
        @test dropzeros(vwithzeros) == v
        # Check trimming works as expected
        @test length(nonzeros(dropzeros!(copy(vwithzeros)))) == length(nonzeros(v))
        @test length(nonzeroinds(dropzeros!(copy(vwithzeros)))) == length(nonzeroinds(v))
    end
end
end

@static if COMPREHENSIVE
@testset "original dropzeros! test" begin
    xdrop = sparsevec(1:7, [3., 2., -1., 1., -2., -3., 3.], 7)
    nonzeros(xdrop)[[2, 4, 6]] .= 0.0
    SparseArrays.dropzeros!(xdrop)
    @test exact_equal(xdrop, SparseVector(7, [1, 3, 5, 7], [3, -1., -2., 3.]))
end
end

# It's tempting to share data between a SparseVector and a SparseMatrix,
# but if that's done, then modifications to one or the other will cause
# an inconsistent state:
@testset "a SparseVector and its SparseMatrixCSC conversion share no data" begin
    sv = sparse(1:10)
    sm = convert(SparseMatrixCSC, sv)
    sv[1] = 0
    @test Array(sm)[2:end] == 2:10
end

# Ensure that sparsevec with all-zero values returns an array of zeros
@test sparsevec([1,2,3],[0,0,0]) == [0,0,0]

@testset "stored zero semantics" begin
    # Compare stored zero semantics between SparseVector and SparseMatrixCSC
    let S = SparseMatrixCSC(10,1,[1,6],[1,3,5,6,7],[0,1,2,0,3]), x = SparseVector(10,[1,3,5,6,7],[0,1,2,0,3])
        @test nnz(S) == nnz(x) == 5
        for I = (:, 1:10, Vector(1:10))
            @test S[I,1] == S[I] == x[I] == x
            @test nnz(S[I,1]) == nnz(S[I]) == nnz(x[I]) == nnz(x)
        end
        for I = (2:9, 1:2, 9:10, [3,6,1], [10,9,8], [])
            @test S[I,1] == S[I] == x[I]
            @test nnz(S[I,1]) == nnz(S[I]) == nnz(x[I])
        end
        @test S[[1 3 5; 2 4 6]] == x[[1 3 5; 2 4 6]]
        @test nnz(S[[1 3 5; 2 4 6]]) == nnz(x[[1 3 5; 2 4 6]])
    end
end

@testset "Issue 14589" begin
    # test vectors with no zero elements
    let x = sparsevec(1:7, [3., 2., -1., 1., -2., -3., 3.], 7)
        @test mismatch(sort(x), sort(Vector(x))) === nothing
    end
    # test vectors with all zero elements
    let x = sparsevec(Int64[], Float64[], 7)
        @test mismatch(sort(x), sort(Vector(x))) === nothing
    end
    # test vector with sparsity approx 1/2
    let x = sparsevec(1:7, [3., 2., -1., 1., -2., -3., 3.], 15)
        @test mismatch(sort(x), sort(Vector(x))) === nothing
        # apply three distinct transformations where zeros sort into start/middle/end
        @test mismatch(sort(x, by=abs), sort(Vector(x), by=abs)) === nothing
        @static if COMPREHENSIVE
        @test Vector(sort(x, by=sign)) == sort(Vector(x), by=sign)
        @test Vector(sort(x, by=inv)) == sort(Vector(x), by=inv)
        end
    end
    @static if COMPREHENSIVE
    # the ordering is only evaluated at zero when there are structural zeros to place
    let x = sparsevec(1:4, [3, 1, -2, 2])
        @test Vector(sort(x, by = v -> 1 ÷ v)) == sort(Vector(x), by = v -> 1 ÷ v)
    end
    # stored values equal to zero under the ordering keep their order relative to the
    # structural zeros, as in the stable dense sort
    let x = sparsevec([1, 3], [0.3, 0.2], 4)
        @test mismatch(sort(x, by=round), sort(Vector(x), by=round)) === nothing
    end
    end
    # fixed vectors have read-only indices: `sort!` refuses and `sort` copies
    let x = sparsevec(1:7, [3., 2., -1., 1., -2., -3., 3.], 15), f = SparseArrays.fixed(x)
        @test_throws ArgumentError sort!(f)
        @test f == x
        @static if COMPREHENSIVE
        s = sort(f)
        @test s isa SparseVector
        @test Vector(s) == sort(Vector(x))
        @test f == x
        end
    end
end

@testset "sortslices" begin
    # The slices are the entries. The structural zeros at 2 and 5 and the stored zero at 3
    # tie, so the stored zero keeps its place between them, as in the stable dense sort,
    # while the stored `-0.0` sorts before them.
    x = SparseVector(6, [1, 3, 4, 6], [2.0, 0.0, -0.0, -1.0])
    S = sortslices(x; dims=1)
    @test mismatch(S, sortslices(Vector(x); dims=1)) === nothing
    @test nonzeroinds(S) == [1, 2, 4, 6]
    @static if COMPREHENSIVE
    # the reversed default ordering, an ordering applied to the slices themselves, a
    # trailing dimension, whose one slice is all of `x`, a view, a row vector, and the index
    # type
    for dims in (1, 2), kws in ((; rev=true), (; by=y -> abs(y[])))
        @test mismatch(sortslices(x; dims, kws...), sortslices(Vector(x); dims, kws...)) === nothing
    end
    @test mismatch(sortslices(view(x, 2:6); dims=1), sortslices(Vector(x)[2:6]; dims=1)) === nothing
    R = sortslices(x'; dims=2)
    @test R isa Adjoint{Float64,<:SparseVector}
    @test mismatch(parent(R), vec(sortslices(Matrix(x'); dims=2))) === nothing
    y = SparseVector{Float64,Int32}(x)
    @test mismatch(sortslices(y; dims=1), sortslices(Vector(x); dims=1); Ti=Int32) === nothing
    end
end
@static if COMPREHENSIVE
@testset "fill!" begin
    for (Tv, Ti) in ((Float64, Int), (Float64, BigInt))
        @testset "Tv = $Tv, Ti = $Ti" begin
            sptypes = (SparseMatrixCSC{Tv, Ti}, SparseVector{Tv, Ti})
            sizes = [(3, 4), (3,)]
            for (siz, Sp) in zip(sizes, sptypes)
                arr = reshape(Tv.(1:prod(siz)), siz...)
                sparr = Sp(arr)
                x = Tv(2.5)
                @test fill!(sparr, x) == fill(x, siz)
                @test fill!(sparr, 0) == fill(0, siz)
            end
        end
    end
    A = spzeros(0, 3)
    @test fill!(A, 1.0) === A && nnz(A) == 0
end
end

@testset "show" begin
    spv_x1 = SparseVector(8, [2, 5, 6], [1.25, -0.75, 3.5])
    @test occursin("1.25", string(spv_x1))
    @test occursin("-0.75", string(spv_x1))
    @test occursin("3.5", string(spv_x1))

    io = IOBuffer()
    show(io, MIME"text/plain"(), sparsevec(Int64[1], [1.0]))
    @test String(take!(io)) == "1-element $SparseVector{Float64, Int64} with 1 stored entry:\n  [1]  =  1.0"
    show(io, MIME"text/plain"(),  spzeros(Float64, Int64, 2))
    @test String(take!(io)) == "2-element $SparseVector{Float64, Int64} with 0 stored entries"
    @static if COMPREHENSIVE
    show(io, similar(sparsevec([1.5, 2.5, 3.5]), UndefElt))
    @test String(take!(io)) == "sparsevec([1, 2, 3], $UndefElt[#undef, #undef, #undef], 3)"
    end
    show(io, MIME"text/plain"(), similar(sparsevec([1.5, 2.5, 3.5]), UndefElt))
    @test String(take!(io)) == "3-element $SparseVector{$UndefElt, $Int} with 3 stored entries:\n  [1]  =  #undef\n  [2]  =  #undef\n  [3]  =  #undef"
    @static if COMPREHENSIVE
    # Test that we don't introduce unnecessary padding for long sparse arrays
    show(io, MIME"text/plain"(), SparseVector(div(typemax(Int32), 2), Int32[1], Int32[1]))
    @test String(take!(io)) == "1073741823-element $SparseVector{Int32, Int32} with 1 stored entry:\n  [1]  =  1"
    end
    # ensure that :limit=>true leads to truncation
    show(IOContext(io, :limit=>true), MIME"text/plain"(), sparsevec([1:20;], [1:20;]))
    @test contains(String(take!(io)), "\n        \u22ee\n")

    # ensure that a vector of sparsevecs doesn't use pretty printing for elements
    S = sparsevec(Int64[1,4], Int64[2,3])
    @test repr(S) == "sparsevec($(Int64[1,4]), $(Int64[2,3]), 4)"
    @test repr([S]) == "$SparseVector{Int64, Int64}[$(repr(S))]"
end

@static if COMPREHENSIVE
@testset "binary operations on sparse vectors with union eltype" begin
    A = SparseVector(2, [1,2], Union{Float64, Missing}[1, missing])
    for fun in (+,)
        if fun in (+, -)
            @test collect(skipmissing(Array(fun(A, A)))) == collect(skipmissing(Array(fun(Array(A), Array(A)))))
        end
        @static if COMPREHENSIVE
        @test collect(skipmissing(Array(map(fun, A, A)))) == collect(skipmissing(map(fun, Array(A), Array(A))))
        @test collect(skipmissing(Array(broadcast(fun, A, A)))) == collect(skipmissing(broadcast(fun, Array(A), Array(A))))
        end
    end
    @static if COMPREHENSIVE
    b = convert(SparseVector{Union{Float64, Missing}}, sparsevec([2, 7], [1.5, -2.0], 10)); b[[1, 7, 9]] .= missing
    C = convert(SparseVector{Union{Float64, Missing}}, sparsevec([1:4; 6:10], [0.5, -1.0, 2.0, -0.25, 3.0, 1.5, -4.0, 0.75, -2.5], 10)); C[[2, 5, 9]] .= missing
    CA = Array(C)
    D = convert(SparseVector{Union{Float64, Missing}}, spzeros(Float64, 10)); D[[3, 4, 10]] .= missing
    E = convert(SparseVector{Union{Float64, Missing}}, spzeros(Float64, 10))
    for B in (b, C, D, E), fun in (+, *, max)
        BA = Array(B)
        # reverse order for opposite nonzeroinds-structure
        if fun in (+, -)
            @test collect(skipmissing(Array(fun(B, C)))) == collect(skipmissing(Array(fun(BA, CA))))
            @test collect(skipmissing(Array(fun(C, B)))) == collect(skipmissing(Array(fun(CA, BA))))
        end
        @test collect(skipmissing(Array(map(fun, B, C)))) == collect(skipmissing(map(fun, BA, CA)))
        @test collect(skipmissing(Array(map(fun, C, B)))) == collect(skipmissing(map(fun, CA, BA)))
        @test collect(skipmissing(Array(broadcast(fun, B, C)))) == collect(skipmissing(broadcast(fun, BA, CA)))
        @test collect(skipmissing(Array(broadcast(fun, C, B)))) == collect(skipmissing(broadcast(fun, CA, BA)))
    end
    end
end
end

@testset "similar for SparseVector" begin
    A = SparseVector(10, Int[1, 3, 5, 7], Float64[1.0, 3.0, 5.0, 7.0])
    Tv, Ti = ComplexF64, Int16
    # test similar without specifications (preserves stored-entry structure)
    simA = similar(A)
    @test typeof(simA) == typeof(A)
    @test size(simA) == size(A)
    @test nonzeroinds(simA) == nonzeroinds(A)
    @test length(nonzeros(simA)) == length(nonzeros(A))
    # test similar with entry type specification (preserves stored-entry structure)
    simA = similar(A, Tv)
    @test typeof(simA) == SparseVector{Tv,eltype(nonzeroinds(A))}
    @test size(simA) == size(A)
    @test nonzeroinds(simA) == nonzeroinds(A)
    @test length(nonzeros(simA)) == length(nonzeros(A))
    # test similar with entry and index type specification (preserves stored-entry structure)
    simA = similar(A, Tv, Ti)
    @test typeof(simA) == SparseVector{Tv,Ti}
    @test size(simA) == size(A)
    @test nonzeroinds(simA) == nonzeroinds(A)
    @test length(nonzeros(simA)) == length(nonzeros(A))
    # test similar with Dims{1} specification (preserves nothing)
    simA = similar(A, (6,))
    @test typeof(simA) == typeof(A)
    @test size(simA) == (6,)
    @test length(nonzeroinds(simA)) == 0
    @test length(nonzeros(simA)) == 0
    @static if COMPREHENSIVE
    # test similar with entry type and Dims{1} specification (preserves nothing)
    simA = similar(A, Tv, (6,))
    @test typeof(simA) == SparseVector{Tv,eltype(nonzeroinds(A))}
    @test size(simA) == (6,)
    @test length(nonzeroinds(simA)) == 0
    @test length(nonzeros(simA)) == 0
    # test similar with entry type, index type, and Dims{1} specification (preserves nothing)
    simA = similar(A, Tv, Ti, (6,))
    @test typeof(simA) == SparseVector{Tv,Ti}
    @test size(simA) == (6,)
    @test length(nonzeroinds(simA)) == 0
    @test length(nonzeros(simA)) == 0
    end
    # test entry points to similar with entry type, index type, and non-Dims shape specification
    @test similar(A, Tv, Ti, 6, 6) == similar(A, Tv, Ti, (6, 6))
    @test similar(A, Tv, Ti, 6) == similar(A, Tv, Ti, (6,))
    # test similar with Dims{2} specification (preserves allocated storage space only, not stored-entry structure)
    simA = similar(A, (6,6))
    @test typeof(simA) == SparseMatrixCSC{eltype(nonzeros(A)),eltype(nonzeroinds(A))}
    @test size(simA) == (6,6)
    @test getcolptr(simA) == fill(1, 6+1)
    @test length(rowvals(simA)) == 0
    @test length(nonzeros(simA)) == 0
    @static if COMPREHENSIVE
    # test similar with entry type and Dims{2} specification (preserves allocated storage space only)
    simA = similar(A, Tv, (6,6))
    @test typeof(simA) == SparseMatrixCSC{Tv,eltype(nonzeroinds(A))}
    @test size(simA) == (6,6)
    @test getcolptr(simA) == fill(1, 6+1)
    @test length(rowvals(simA)) == 0
    @test length(nonzeros(simA)) == 0
    end
    # test similar with entry type, index type, and Dims{2} specification (preserves storage space only)
    simA = similar(A, Tv, Ti, (6,6))
    @test typeof(simA) == SparseMatrixCSC{Tv, Ti}
    @test size(simA) == (6,6)
    @test getcolptr(simA) == fill(1, 6+1)
    @test length(rowvals(simA)) == 0
    @test length(nonzeros(simA)) == 0
end

@static if COMPREHENSIVE
@testset "map preserves index types" begin
    v1 = spzeros(Float32, Int16, 10)
    v2 = spzeros(Float32, Int32, 10)
    @test eltype(typeof(SparseArrays.nonzeroinds(map(max, v1, v2)))) == Int32
end
end

@static if COMPREHENSIVE
@testset "Fast operations on full column views" begin
    n = 1000
    # every column of the fixture, the empty one and the one with a stored zero included, each few entries long
    A = kron(fixture(Float64, 10, 10), sparse(1.0I, 100, 100))
    for j in (@static COMPREHENSIVE ? (1:50:n) : (1, 501))
        Aj, Ajview = A[:, j], view(A, :, j)
        @test norm(Aj)          == norm(Ajview)
        @test dot(Aj, copy(Aj)) == dot(Ajview, Aj) # don't alias since it takes a different code path
        @test rmul!(Aj, 0.1)    == rmul!(Ajview, 0.1)
        @test lmul!(0.1, Aj)    == lmul!(0.1, Ajview)
        @test LinearAlgebra.axpy!(1.0, Aj,     sparse(fill(1., n))) ==
              LinearAlgebra.axpy!(1.0, Ajview, sparse(fill(1., n)))
        @test LinearAlgebra.lowrankupdate!(Matrix(1.0*I, n, n), fill(1.0, n), Aj) ==
              LinearAlgebra.lowrankupdate!(Matrix(1.0*I, n, n), fill(1.0, n), Ajview)
    end
end
end

@testset "lowrankupdate! with a sparse vector" begin
    # A += α*x*y' against BLAS for a rectangular complex update; the values are small
    # integers, so the two agree exactly
    x = nonzeros(fixturevec(ComplexF64, 6)); y = fixturevec(ComplexF64, 5); α = complex(2.0, -1.0)
    @test LinearAlgebra.lowrankupdate!(zeros(ComplexF64, 4, 5), x, y, α) ==
          BLAS.ger!(α, x, Vector(y), zeros(ComplexF64, 4, 5))
    @static if COMPREHENSIVE
    # `A` must be `length(x)` by `length(y)`
    for A in (zeros(ComplexF64, 3, 5), zeros(ComplexF64, 5, 5), zeros(ComplexF64, 4, 4), zeros(ComplexF64, 4, 6))
        @test_throws DimensionMismatch LinearAlgebra.lowrankupdate!(A, x, y, α)
        @test iszero(A)
    end
    end
end

@testset "diff" begin
    @testset "$T" for T in (Float64, ComplexF64)
        # stored zero at 5, consecutive entries at 3 and 4 that partly cancel, entries at both ends
        x = SparseVector(8, [1, 3, 4, 5, 8], T[1, 2, 2, 0, 3])
        v = Array(x)
        d = diff(x)
        @test which(diff, (typeof(x),)).module === SparseArrays
        @test d isa SparseVector{T,Int}
        @test mismatch(d, diff(v)) === nothing
        @test diff(x; dims=1) == diff(v; dims=1)
        @static if COMPREHENSIVE
        @test diff(SparseVector(8, Int32[1, 3], T[1, 2])) isa SparseVector{T,Int32}
        end
        for dims in (0, 2)
            @test_throws ArgumentError diff(v; dims)
            @test_throws ArgumentError diff(x; dims)
        end
        A = sparse([1, 2, 3], [2, 2, 2], T[1, 1, 2], 4, 3)
        for w in (view(A, :, 2), view(x, :))
            dw = diff(w)
            @test which(diff, (typeof(w),)).module === SparseArrays
            @test dw isa SparseVector{T,Int}
            @test mismatch(dw, diff(Array(w))) === nothing
        end
    end
    @testset "empty and length-1 inputs" begin
        for n in (0, 1, (@static COMPREHENSIVE ? (2,) : ())...)
            x = spzeros(n)
            d = diff(x)
            @test d isa SparseVector{Float64,Int}
            @test mismatch(d, diff(Array(x))) === nothing
        end
        @test mismatch(diff(SparseVector(1, [1], [2.0])), diff([2.0])) === nothing
        @test mismatch(diff(SparseVector(2, [2], [2.0])), diff([0.0, 2.0])) === nothing
    end
    @testset "O(nnz)" begin
        x = SparseVector(10^3, [1, 500, 10^3], [1.0, 2.0, 3.0])
        y = SparseVector(10^6, [1, 500, 10^6], [1.0, 2.0, 3.0])
        diff(x); diff(y)
        @test @allocated(diff(y)) == @allocated(diff(x))
    end
end

@static if COMPREHENSIVE
# the views read their indices through `nonzeroinds`, whose index type "basic properties",
# "Arithmetic operations" and "reverse" check on `Int32` parents
@testset "unary and scalar operations on sparse vector views, Ti = $Ti" for Ti in (Int,)
    A = SparseMatrixCSC{ComplexF64,Ti}(sparse([1, 3, 4, 2], [1, 1, 2, 3], [1.0 + im, 0.0im, 2.0, 3.0im], 5, 3))
    x = SparseVector{ComplexF64,Ti}(sparsevec([2, 4, 5], [1.0 + im, 0.0im, 2.0], 7))
    for v in (view(A, :, 1), view(A, :, 3), view(x, :), view(x, 2:6), view(x, 5:4))
        d = Array(v)
        T = SparseVector{ComplexF64,Ti}
        @test (-v)::T == -d
        @test conj(v)::T == conj(d)
        @test (v / 2.0)::T == d / 2.0
        @test ((1 + im) * v)::T == (1 + im) * d
        @test copy(v)::T == d
    end
    # the full-column and full-vector views scale in place through the parent's storage,
    # also when the parent's axes are not `Int`
    for v in (view(A, :, 1), view(x, :), view(SparseVector{ComplexF64,Int128}(x), :)), a in (1.0 + im,)
        @test which(*, (typeof(v), typeof(a))).module === SparseArrays
        @test which(*, (typeof(a), typeof(v))).module === SparseArrays
        @test which(/, (typeof(v), typeof(a))).module === SparseArrays
        @test which(rmul!, (typeof(v), typeof(a))).module === SparseArrays
        @test which(lmul!, (typeof(a), typeof(v))).module === SparseArrays
        p = copy(parent(v))
        w = view(p, parentindices(v)...)
        @test rmul!(w, a) === w && w == Array(v) * a
        p = copy(parent(v))
        w = view(p, parentindices(v)...)
        @test lmul!(a, w) === w && w == a * Array(v)
        @test nnz(p) == nnz(parent(v))
    end
    # the results are built from the stored entries, not from every element; the views have
    # the types compiled above
    B = SparseMatrixCSC{ComplexF64,Ti}(sparse([2, 5], [1, 1], [1.0, 2.0], 10^5, 2))
    y = SparseVector{ComplexF64,Ti}(sparsevec([3, 7], [1.0, 2.0], 10^5))
    for v in (view(B, :, 1), view(y, :), view(y, 2:10^5 - 1))
        for f in (-, w -> w / 2.0)
            f(v)
            @test @allocated(f(v)) < 10^4
        end
    end
    # `count` calls `f` on the stored entries and on one zero
    calls = Ref(0)
    @test count(z -> (calls[] += 1; !iszero(z)), view(SparseVector{ComplexF64,Int32}(y), :)) == 2 && calls[] == 3
    # a view converts with the parent's index type and stored zeros
    z = SparseVector{ComplexF64,Int32}(x)
    C = SparseMatrixCSC{ComplexF64,Int32}(A)
    for (v, u) in ((view(z, :), z), (view(C, :, 1), C[:, 1]), (view(z, 2:6), z[2:6])),
            f in (SparseVector, sparse, w -> vcat(w, w), w -> kron(w, z), w -> kron(w, C), w -> kron(w, w'))
        @test exact_equal(f(v), f(u))
    end
end
end

@testset "SparseVector circshift" begin
    n = 100
    v = fixturevec(Float64, n)
    for shift in (0,-1,1,5,-7,n+10)
        x = circshift(Vector(v), shift)
        w = circshift(v, shift)
        @test nnz(v) == nnz(w)
        @test mismatch(w, x) === nothing
        # test circshift!
        v1 = similar(v)
        circshift!(v1, v, shift)
        @test mismatch(v1, x) === nothing
        # test different in/out types
        y1 = spzeros(Int64, n)
        y2 = spzeros(Int64, n)
        v2 = floor.(100v)
        circshift!(y1, v2, shift)
        circshift!(y2, Vector(v2), shift)
        @test y1 == y2
    end
    @testset "fixed" for Ti in (Int, (@static COMPREHENSIVE ? (Int32,) : ())...)
        v = SparseVector{Float64,Ti}(sparsevec([2, 4, 5, 8], [0.1, 0.2, 0.3, 0.4], 10))
        v[5] = 0
        x = circshift(collect(v), 3)
        c = circshift(fixed(v), 3)   # a fixed source shifts into a plain copy
        @test mismatch(c, x, Ti=Ti) === nothing && c isa SparseVector{Float64,Ti} && nnz(c) == 4
        g = fixed(c)   # a fixed destination takes the shift that its pattern holds
        @test circshift!(g, 2v, 3) === g && g == 2x && nonzeroinds(g) == [1, 5, 7, 8]
        @test_throws ArgumentError circshift!(g, v, 2)
        @test g == 2x && nonzeroinds(g) == [1, 5, 7, 8]
    end
    @static if COMPREHENSIVE
    # an index plus the shift need not fit in the index type
    v8 = SparseVector{Float64,Int8}(100, Int8[3, 90], [1.0, 2.0])
    @test mismatch(circshift(v8, 50), circshift(Vector(v8), 50); Ti=Int8) === nothing
    end
    @test isempty(circshift(fixed(spzeros(0)), 1))
end

@static if COMPREHENSIVE
@testset "SparseColumnView properties" begin
    n = 10
    A = fixture(Float64, n, n)
    scv = view(A, :, 1)
    @test SparseArrays.indtype(scv) == SparseArrays.indtype(A)
    @test nnz(scv) == nnz(A[:, 1])
end
end

@testset "dense upper triangular solve with a sparse right-hand side" begin
    U = UpperTriangular([2.0 1.0 3.0; 0.0 4.0 1.0; 0.0 0.0 5.0])
    b = SparseVector(3, [2], [8.0])   # nothing below the last stored entry is touched
    @test (U \ b)::Vector{Float64} ≈ U \ Vector(b)
    @static if COMPREHENSIVE
    # the solve runs on the block the right-hand side reaches, but the shapes and the whole
    # diagonal are checked as a dense solve checks them
    for T in (U, U', LowerTriangular(Matrix(U')), UnitUpperTriangular(parent(U))), n in (2, 5)
        bn = SparseVector(n, [2], [8.0])
        @test_throws DimensionMismatch T \ bn
        @test_throws DimensionMismatch ldiv!(T, bn)
        @test exact_equal(bn, SparseVector(n, [2], [8.0]))
    end
    S = [2.0 1.0 3.0; 0.0 4.0 1.0; 0.0 0.0 0.0]   # the zero is outside the block `b` reaches
    for T in (UpperTriangular(S), LowerTriangular(Matrix(S'))'), rhs in (b, spzeros(3))
        bc = copy(rhs)
        @test_throws SingularException T \ bc
        @test_throws SingularException ldiv!(T, bc)
        @test exact_equal(bc, rhs)
        @test_throws SingularException T \ Vector(rhs)
    end
    @test UnitUpperTriangular(S) \ b ≈ UnitUpperTriangular(S) \ Vector(b)
    # an integer right-hand side takes a solution that converts to its eltype
    bi = SparseVector(3, [2], [8])
    @test ldiv!(U, bi) === bi
    @test mismatch(bi, [-1, 2, 0]) === nothing && nonzeroinds(bi) == 1:2
    end
end

end # module
