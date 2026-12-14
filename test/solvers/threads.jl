# This file is a part of Julia. License is MIT: https://julialang.org/license

module SparseProcessTests
using Test, SparseArrays, LinearAlgebra, Serialization
include("../testhelpers.jl")

include("testprocess.jl")

# A child process compiles everything it runs from scratch, so the standard suite starts
# one: `threads_child.jl` with four threads and one shared `lu` and `cholesky` factor.
@testset "threaded SuiteSparse tests" begin
    others = @static COMPREHENSIVE ? setdiff(pairwise((lu, cholesky, qr), (Float64, ComplexF64), itypes), threads_standard_cases()) : []
    for nt in (@static COMPREHENSIVE ? (1, 4) : (4,))
        @testset "default threads = $nt" begin
            cases = nt == 1 ? others[1:2:end] : [threads_standard_cases(); others]
            @test success(pipeline(threadsprocess(cases; threads=nt); stdout, stderr))
        end
    end
end
@static if COMPREHENSIVE
@testset "CHOLMOD ownership and lifetime, $Ti, $Tv" for (Ti, Tv) in ((first(itypes), Float64), (last(itypes), Float32))
    @test success(pipeline(lifetimeprocess(Ti, Tv); stdout, stderr))
end
end

@static if COMPREHENSIVE
@testset "a deserialized UmfpackLU initializes SuiteSparse before its first C call" begin
    mktemp() do path, io
        serialize(io, lu(sparse([4.0 1; 1 3])))
        close(io)
        script = """
            using LinearAlgebra, Serialization
            F = deserialize($(repr(path)))
            @test F \\ [1.0, 2.0] ≈ [4.0 1; 1 3] \\ [1.0, 2.0]
            L = SparseArrays.LibSuiteSparse
            # the allocator is no longer the C library's, which it is until initialization
            @test L.SuiteSparse_config_malloc_func_get() != cglobal(:malloc)
            """
        @test success(pipeline(testprocess(script); stdout, stderr))
    end
end
end

end # module
