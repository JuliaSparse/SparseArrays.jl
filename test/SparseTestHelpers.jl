# This file is a part of Julia. License is MIT: https://julialang.org/license

# The types, helpers and constants shared by the test suites. `testhelpers.jl` loads this
# module into `Main` once per process, so that every suite sees the same types and a
# kernel compiled for one of them in one suite is reused by the next. A type or helper a
# test needs is defined here, not in the suite.
module SparseTestHelpers

export COMPREHENSIVE, STD_ELTYPES, itypes, core_itypes, eachvalue, pairwise,
    same_pattern, exact_equal, WrappedSparseVector, OpCount, mulcount, eqcount,
    opcount_sparse, CountedReads, hasunionlocal, quaternion_type, SimpleSMatrix,
    NonCSCSparse, LegacyCSC, ForeignCSC, ConcatArray, KeysVector, AllBut, MockTropical, Variable, Expression, Meters,
    DualNumber, MockSolver, MockFactorization, MockLU, MockQR, MockWidening,
    MockSymmetricOrdering, MockColumnOrdering, MockMethodlessOrdering, MockKindlessOrdering,
    MockGivenOrdering,
    MockSymmetricSolver, MockWorkspace, MockFloat, OneSided, Tagged, CustomType, UndefElt, Positive,
    check_trisolve, check_scalar_broadcast, allocated_bytes, MockVersionSolver,
    show_plain, show_contents,
    mismatch, fixture, fixturevec, fixturepair, fixturedense, fixturestrided, FIXTURE_SHAPES,
    mockfactorization, sparseforms, rhsforms, failingforms

using Test
using LinearAlgebra: LinearAlgebra, Diagonal, Hermitian, LowerTriangular, Symmetric, Tridiagonal,
    UnitLowerTriangular, UnitUpperTriangular, UpperHessenberg, UpperTriangular
using SparseArrays: SparseArrays, SparseMatrixCSC, SparseVector, AbstractSparseMatrix,
    AbstractSparseMatrixCSC, AbstractSparseVector, FixedSparseCSC, FixedSparseVector,
    getcolptr, getrowval, getnzval, rowvals, nonzeros, nonzeroinds

# Field access on the sparse types is an error under test, so that kernels and tests go
# through the accessors. `ReadOnly` has a `getproperty` of its own and stays out.
for T in (SparseMatrixCSC, SparseVector, FixedSparseCSC, FixedSparseVector)
    @eval Base.getproperty(::$T, ::Symbol) = error("use accessor function")
end

# Whether the comprehensive tests run as well: the issue regressions and the wider corner
# cases, which the suites guard with `@static if COMPREHENSIVE`, so that a standard run
# does not even lower them. Set by `SPARSEARRAYS_TEST_COMPREHENSIVE=true` in the
# environment, which `runtests.jl` also sets for the `--comprehensive` argument.
const COMPREHENSIVE = get(ENV, "SPARSEARRAYS_TEST_COMPREHENSIVE", "false") == "true"

# The element types of standard mode. Test time is compilation, and one process runs
# every suite, so a kernel compiled for these types in one suite is reused by the others.
# Another type appears in standard mode only where that type is the point of the test.
const STD_ELTYPES = (Float64, ComplexF64)
# The C index types of the SuiteSparse solvers, and the one a build's `Int` selects.
const itypes = sizeof(Int) == 4 ? (Int32,) : (Int32, Int64)
const core_itypes = sizeof(Int) == 4 ? (Int32,) : (Int64,)

# A subset of the Cartesian product of `dims` in which every value of every dimension
# appears, as tuples: as many cases as the longest dimension, the shorter ones cycling.
function eachvalue(dims...)
    cols = map(d -> collect(Any, d), dims)
    n = maximum(length, cols)
    Any[map(c -> c[mod1(k, length(c))], cols) for k in 1:n]
end

# A subset of the Cartesian product of `dims` in which every pair of values of every two
# dimensions appears together, as tuples. Chosen greedily and deterministically.
function pairwise(dims...)
    cols = map(d -> collect(Any, d), dims)
    n = length(cols)
    all = vec(collect(Iterators.product(map(eachindex, cols)...)))
    n <= 2 && return Any[map(getindex, cols, c) for c in all]
    pairs(c) = ((i, j, c[i], c[j]) for i in 1:n for j in i+1:n)
    uncovered = Set{NTuple{4,Int}}()
    foreach(c -> union!(uncovered, pairs(c)), all)
    chosen = Any[]
    while !isempty(uncovered)
        c = all[argmax([count(in(uncovered), pairs(c)) for c in all])]
        setdiff!(uncovered, pairs(c))
        push!(chosen, map(getindex, cols, c))
    end
    chosen
end

# Whether sparse arrays have the same shape and stored pattern, whatever their values.
same_pattern(@nospecialize(A::AbstractSparseMatrixCSC), @nospecialize(B::AbstractSparseMatrixCSC)) =
    size(A) == size(B) && getcolptr(A) == getcolptr(B) && rowvals(A) == rowvals(B)
same_pattern(@nospecialize(x::AbstractSparseVector), @nospecialize(y::AbstractSparseVector)) =
    length(x) == length(y) && nonzeroinds(x) == nonzeroinds(y)
same_pattern(A, B, C...) = same_pattern(A, B) && same_pattern(B, C...)

# Whether two sparse vectors, or two sparse matrices, agree in eltype, index type, pattern
# and stored values, stored zeros included.
exact_equal(@nospecialize(x::AbstractSparseVector), @nospecialize(y::AbstractSparseVector)) =
    eltype(x) == eltype(y) && eltype(nonzeroinds(x)) == eltype(nonzeroinds(y)) &&
    same_pattern(x, y) && nonzeros(x) == nonzeros(y)
exact_equal(@nospecialize(A::AbstractSparseMatrixCSC), @nospecialize(B::AbstractSparseMatrixCSC)) =
    eltype(A) == eltype(B) && eltype(rowvals(A)) == eltype(rowvals(B)) &&
    same_pattern(A, B) && nonzeros(A) == nonzeros(B)

# An `AbstractSparseVector` that is not an `AbstractCompressedVector`, so that the generic
# sparse-vector paths are reached rather than the compressed-vector specializations.
struct WrappedSparseVector{Tv,Ti} <: SparseArrays.AbstractSparseVector{Tv,Ti}
    x::SparseVector{Tv,Ti}
end
Base.size(v::WrappedSparseVector) = size(v.x)
Base.getindex(v::WrappedSparseVector, i::Int) = v.x[i]
SparseArrays.nonzeros(v::WrappedSparseVector) = SparseArrays.nonzeros(v.x)
SparseArrays.nonzeroinds(v::WrappedSparseVector) = SparseArrays.nonzeroinds(v.x)
SparseArrays.nnz(v::WrappedSparseVector) = SparseArrays.nnz(v.x)

# An eltype that counts its scalar multiplications and comparisons, so that a kernel
# touching only the stored entries and a generic fallback visiting every element are told
# apart by an operation count rather than by timing.
struct OpCount{T} <: Number
    x::T
end
OpCount{T}(a::OpCount{T}) where {T} = a
const MULCOUNT = Ref(0)
const EQCOUNT = Ref(0)
Base.:*(a::OpCount, b::OpCount) = (MULCOUNT[] += 1; OpCount(a.x * b.x))
Base.:(==)(a::OpCount, b::OpCount) = (EQCOUNT[] += 1; a.x == b.x)
Base.isequal(a::OpCount, b::OpCount) = (EQCOUNT[] += 1; isequal(a.x, b.x))
Base.:+(a::OpCount, b::OpCount) = OpCount(a.x + b.x)
Base.:-(a::OpCount, b::OpCount) = OpCount(a.x - b.x)
Base.:-(a::OpCount) = OpCount(-a.x)
Base.:/(a::OpCount, b::OpCount) = OpCount(a.x / b.x)
Base.abs(a::OpCount) = OpCount(abs(a.x))
Base.isless(a::OpCount, b::OpCount) = isless(a.x, b.x)
Base.zero(::Type{OpCount{T}}) where {T} = OpCount(zero(T))
Base.zero(a::OpCount) = zero(typeof(a))
Base.one(::Type{OpCount{T}}) where {T} = OpCount(one(T))
Base.conj(a::OpCount) = OpCount(conj(a.x))
Base.adjoint(a::OpCount) = conj(a)
Base.transpose(a::OpCount) = a
Base.iszero(a::OpCount) = iszero(a.x)
Base.isone(a::OpCount) = isone(a.x)
Base.promote_rule(::Type{OpCount{T}}, ::Type{OpCount{U}}) where {T,U} = OpCount{promote_type(T, U)}
# the number of scalar multiplications, or of `==`/`isequal` comparisons, performed by `f()`
mulcount(f) = (MULCOUNT[] = 0; f(); MULCOUNT[])
eqcount(f) = (EQCOUNT[] = 0; f(); EQCOUNT[])
# the same sparse array with `OpCount` entries
opcount_sparse(S::SparseMatrixCSC) =
    SparseMatrixCSC(size(S)..., copy(getcolptr(S)), copy(rowvals(S)), OpCount.(nonzeros(S)))
opcount_sparse(x::SparseVector) =
    SparseVector(length(x), copy(nonzeroinds(x)), OpCount.(nonzeros(x)))

# An array that counts its element reads, to tell a kernel that reads each element once
# from one that rereads it for every stored entry.
struct CountedReads{T,N} <: AbstractArray{T,N}
    parent::Array{T,N}
    reads::Base.RefValue{Int}
end
CountedReads(A::AbstractArray) = CountedReads(Array(A), Ref(0))
Base.size(c::CountedReads) = size(c.parent)
Base.IndexStyle(::Type{<:CountedReads}) = IndexLinear()
Base.getindex(c::CountedReads, i::Int) = (c.reads[] += 1; c.parent[i])

# Whether inference gives some local or SSA value of `f(::types...)` a `Union` that
# contains both `T1` and `T2`. A counter seeded from an `Int32` index array and then
# incremented with an `Int` literal is the usual way such a union appears; the public
# call still infers, so `@inferred` cannot see it.
function hasunionlocal(@nospecialize(f), @nospecialize(types), @nospecialize(T1), @nospecialize(T2))
    ci, _ = only(Base.code_typed(f, types; optimize=false))
    slots = ci.slottypes === nothing ? Any[] : ci.slottypes
    any(T -> T isa Union && T1 <: T && T2 <: T, Iterators.flatten((slots, ci.ssavaluetypes)))
end

# Base's Quaternions.jl test helper, a noncommutative eltype. It is loaded into `Main`
# once, so that every suite in a process sees the same type, and at top level, because
# a test that loaded it itself would run in a world where the type is not yet defined.
isdefined(Main, :Quaternions) ||
    Base.include(Main, joinpath(Sys.BINDIR, "..", "share", "julia", "test", "testhelpers", "Quaternions.jl"))
quaternion_type() = Main.Quaternions.Quaternion

# A statically sized matrix eltype, in the spirit of StaticArrays, whose products and sums
# fix the result size in the type.
struct SimpleSMatrix{N,M,T} <: AbstractMatrix{T}
    m::Matrix{T}
end

SimpleSMatrix{N,M}(m::AbstractMatrix{T}) where {N,M,T} =
    size(m) == (N, M) ? SimpleSMatrix{N,M,T}(m) : throw(error("Wrong matrix size"))

Base.:*(a::SimpleSMatrix{N,O}, b::SimpleSMatrix{O,M}) where {N,O,M} =
    SimpleSMatrix{N,M}(a.m * b.m)

Base.:*(a::LinearAlgebra.Adjoint{<:Any, <:SimpleSMatrix{O,N}}, b::SimpleSMatrix{O,M}) where {N,O,M} =
    SimpleSMatrix{N,M}(adjoint(parent(a).m) * b.m)

Base.:*(a::SimpleSMatrix{N,O}, b::LinearAlgebra.Adjoint{<:Any, <:SimpleSMatrix{M,O}}) where {N,O,M} =
    SimpleSMatrix{N,M}(a.m * adjoint(parent(b).m))

Base.:+(a::SimpleSMatrix{N,M}, b::SimpleSMatrix{N,M}) where {N,M} =
    SimpleSMatrix{N,M}(a.m + b.m)

Base.:+(a::LinearAlgebra.Adjoint{<:Any, <:SimpleSMatrix{M,N}}, b::SimpleSMatrix{N,M}) where {N,M} =
    SimpleSMatrix{N,M}(adjoint(parent(a).m) + b.m)

Base.:+(a::LinearAlgebra.Adjoint{<:Any, <:SimpleSMatrix}, b::LinearAlgebra.Adjoint{<:Any, <:SimpleSMatrix}) =
    (a' + b')'

Base.:+(a::SimpleSMatrix{N,M}, b::LinearAlgebra.Adjoint{<:Any, <:SimpleSMatrix{M,N}}) where {N,M} =
    SimpleSMatrix{N,M}(a.m + adjoint(parent(b).m))

Base.:-(a::SimpleSMatrix{N,M}, b::SimpleSMatrix{N,M}) where {N,M} =
    SimpleSMatrix{N,M}(a.m - b.m)

Base.:-(a::LinearAlgebra.Adjoint{<:Any, <:SimpleSMatrix{M,N}}, b::SimpleSMatrix{N,M}) where {N,M} =
    SimpleSMatrix{N,M}(adjoint(parent(a).m) - b.m)

Base.:-(a::LinearAlgebra.Adjoint{<:Any, <:SimpleSMatrix}, b::LinearAlgebra.Adjoint{<:Any, <:SimpleSMatrix}) =
    (a' - b')'

Base.:-(a::SimpleSMatrix{N,M}, b::LinearAlgebra.Adjoint{<:Any, <:SimpleSMatrix{M,N}}) where {N,M} =
    SimpleSMatrix{N,M}(a.m - adjoint(parent(b).m))

Base.size(a::SimpleSMatrix{N,M}) where {N,M} = (N, M)

Base.length(a::SimpleSMatrix{N,M}) where {N,M} = N * M

Base.zero(::Type{S}) where {N,M,T,S<:SimpleSMatrix{N,M,T}} = SimpleSMatrix{N,M}(zeros(T, N, M))

Base.getindex(s::SimpleSMatrix, inds...) = getindex(s.m, inds...)

Base.convert(::Type{S}, value::Matrix) where {N,M,T,S<:SimpleSMatrix{N,M,T}} =
    SimpleSMatrix{N,M}(T.(value))

# A sparse matrix type that is not CSC, with nothing but `size` and scalar `getindex`.
struct NonCSCSparse{Tv,Ti} <: AbstractSparseMatrix{Tv,Ti}
    A::SparseMatrixCSC{Tv,Ti}
end
Base.size(S::NonCSCSparse) = size(S.A)
Base.getindex(S::NonCSCSparse, i::Int, j::Int) = S.A[i, j]

# A CSC matrix type from another package that implements `rowvals` and `nonzeros` rather
# than `getrowval` and `getnzval`. It needs `getcolptr` as every subtype does.
struct LegacyCSC{Tv,Ti} <: AbstractSparseMatrixCSC{Tv,Ti}
    A::SparseMatrixCSC{Tv,Ti}
end
Base.size(S::LegacyCSC) = size(S.A)
SparseArrays.getcolptr(S::LegacyCSC) = getcolptr(S.A)
SparseArrays.rowvals(S::LegacyCSC) = getrowval(S.A)
SparseArrays.nonzeros(S::LegacyCSC) = getnzval(S.A)

# A CSC matrix type from another package, with the accessors that a subtype implements.
# `ForeignCSC(S, wrap)` stores the arrays that `wrap` makes of those of `S`.
struct ForeignCSC{Tv,Ti,I<:AbstractVector{Ti},V<:AbstractVector{Tv}} <: AbstractSparseMatrixCSC{Tv,Ti}
    size::Tuple{Int,Int}
    colptr::I
    rowval::I
    nzval::V
end
ForeignCSC(S::SparseMatrixCSC, wrap = identity) =
    ForeignCSC(size(S), wrap(getcolptr(S)), wrap(getrowval(S)), wrap(getnzval(S)))
Base.size(S::ForeignCSC) = S.size
SparseArrays.getcolptr(S::ForeignCSC) = S.colptr
SparseArrays.getrowval(S::ForeignCSC) = S.rowval
SparseArrays.getnzval(S::ForeignCSC) = S.nzval

# An array type from another package that owns the `vcat`/`hcat`/`hvcat` of its own
# arrays with anything.
struct ConcatArray{T,N} <: AbstractArray{T,N}
    data::Array{T,N}
end
ConcatArray(x::AbstractArray) = ConcatArray(Array(x))
Base.size(x::ConcatArray) = size(x.data)
Base.getindex(x::ConcatArray, i::Int) = x.data[i]
Base.IndexStyle(::Type{<:ConcatArray}) = IndexLinear()
Base.vcat(x::AbstractMatrix, y::ConcatArray{<:Any,2}) = ConcatArray(vcat(x, y.data))
Base.hcat(x::AbstractMatrix, y::ConcatArray{<:Any,2}) = ConcatArray(hcat(x, y.data))
Base.hvcat(rows::Tuple{Vararg{Int}}, x::AbstractMatrix, y::ConcatArray{<:Any,2}) =
    ConcatArray(hvcat(rows, x, y.data))
Base.vcat(x::AbstractVector, y::ConcatArray{<:Any,1}) = ConcatArray(vcat(x, y.data))
Base.hcat(x::AbstractVector, y::ConcatArray{<:Any,1}) = ConcatArray(hcat(x, y.data))

# An array whose `parent` is not an array.
struct KeysVector{K} <: AbstractVector{K}
    parent::Dict{K,Int}
end
Base.size(k::KeysVector) = (length(k.parent),)
Base.getindex(k::KeysVector, i::Int) = sort!(collect(keys(k.parent)))[i]
Base.parent(k::KeysVector) = k.parent

# An index type lowered by `to_indices`, like `InvertedIndices.Not`.
struct AllBut; i::Int; end
Base.to_indices(A, inds, I::Tuple{AllBut,Vararg}) =
    (setdiff(inds[1], I[1].i), to_indices(A, Base.tail(inds), Base.tail(I))...)

# The forms of operand that a function of a sparse matrix takes, by name. A suite walks them
# all with `failingforms`, rather than a selection of its own, so that a form that a function
# does not take, or takes for another matrix, shows, and a new form is added in one place.
#
# `sparseforms(S)`: the square `S` in every type of matrix that stores one of its own, every
# view, and every wrapper of LinearAlgebra, one and two levels deep. Not all of them stand
# for `S`: a triangle, or `Symmetric(S)`, is another matrix, which `Matrix` gives. With
# `hermitian = true`, for a Hermitian `S`, only those that are Hermitian matrices too.
function sparseforms(S::SparseMatrixCSC{Tv}; hermitian::Bool = false) where {Tv}
    n = size(S, 2)
    adj, tra = copy(S'), copy(transpose(S))
    forms = Pair{String,AbstractMatrix{Tv}}[
        "SparseMatrixCSC" => S, "Int32 indices" => SparseMatrixCSC{Tv,Int32}(S),
        "fixed" => SparseArrays.fixed(copy(S)), "another CSC type" => ForeignCSC(S),
        "another CSC type, of views" => ForeignCSC(S, x -> view(x, :)),
        # views
        "view of columns" => view(S, :, 1:n), "view of listed columns" => view(S, :, collect(1:n)),
        "view of rows" => view(S, 1:n, :), "view of listed rows" => view(S, collect(1:n), :),
        "view of a fixed matrix" => view(SparseArrays.fixed(copy(S)), :, 1:n),
        # adjoints and transposes
        "adjoint" => adj', "transpose" => transpose(tra), "adjoint of a view" => view(adj, :, 1:n)',
        "transpose of a view of rows" => transpose(view(tra, 1:n, :)),
        "adjoint of a fixed matrix" => SparseArrays.fixed(copy(adj))',
        "transpose of an adjoint" => transpose(S'), "view of an adjoint" => view(adj', 1:n, 1:n),
        # `Hermitian`, and what it wraps and is wrapped in
        "Hermitian" => Hermitian(S), "Hermitian, lower" => Hermitian(S, :L),
        "Hermitian of a view" => Hermitian(view(S, :, 1:n)),
        "Hermitian of a fixed matrix" => Hermitian(SparseArrays.fixed(copy(S)), :L),
        "Hermitian of an adjoint" => Hermitian(adj'), "Hermitian of a transpose" => Hermitian(transpose(tra), :L),
        "transpose of a Hermitian" => transpose(Hermitian(S)), "view of a Hermitian" => view(Hermitian(S), 1:n, 1:n)]
    # a complex `Symmetric` matrix is not Hermitian
    hermitian && !(Tv <: Real) || append!(forms, [
        "Symmetric" => Symmetric(S), "Symmetric, lower" => Symmetric(S, :L),
        "Symmetric of a view" => Symmetric(view(S, :, 1:n)), "Symmetric of an adjoint" => Symmetric(adj'),
        "adjoint of a Symmetric" => Symmetric(S)', "view of a Symmetric" => view(Symmetric(S, :L), 1:n, 1:n)])
    hermitian || append!(forms, [
        "UpperTriangular" => UpperTriangular(S), "LowerTriangular" => LowerTriangular(S),
        "UnitUpperTriangular" => UnitUpperTriangular(S), "UnitLowerTriangular" => UnitLowerTriangular(S),
        "UpperTriangular of a view" => UpperTriangular(view(S, :, 1:n)),
        "UpperTriangular of an adjoint" => UpperTriangular(adj'), "UpperHessenberg" => UpperHessenberg(S)])
    return forms
end

# `rhsforms(B)`: the `n×2` dense matrix `B` as every form of right-hand side of a solve or
# operand of a product with `n` rows: `dense` ones, for which the result is dense, and
# `sparse` ones, for which that of a solve is sparse.
function rhsforms(B::Matrix{T}) where {T}
    n = size(B, 1)
    padded = zeros(T, 2n, 2)
    padded[1:n, :] = B
    spaced = zeros(T, 2n, 4)
    spaced[1:2:end, 1:2:end] = B
    S = SparseMatrixCSC(B)
    W = [S S S][:, 1:n]     # square, for the wrappers
    dense = Pair{String,AbstractVecOrMat}[
        "Vector" => B[:, 1], "Matrix" => B, "Matrix of integers" => [i + j for i in 1:n, j in 1:2],
        "range" => 1:n, "BitVector" => isodd.(1:n),
        "strided view" => view(padded, 1:n, :), "view that is not contiguous" => view(spaced, 1:2:2n, 1:2:4),
        "view of a column" => view(B, :, 1), "view of listed columns" => view(B, :, [2, 1]),
        "view of reversed columns" => view(B, :, 2:-1:1), "adjoint" => copy(B')',
        "transpose" => transpose(copy(transpose(B))), "reshaped" => reshape(view(B, :, :), n, :),
        "Symmetric" => Symmetric(Matrix(W)), "UpperTriangular" => UpperTriangular(Matrix(W)), "Diagonal" => Diagonal(B[:, 1]),
        "Tridiagonal" => Tridiagonal(B[2:n, 1], B[:, 1], B[2:n, 2])]
    sparse = Pair{String,AbstractVecOrMat}[
        "SparseVector" => S[:, 1], "view of a sparse column" => view(S, :, 1), "view of a SparseVector" => view(S[:, 1], 1:n),
        "fixed SparseVector" => SparseArrays.fixed(S[:, 1]), "SparseMatrixCSC" => S,
        "Int32 indices" => SparseMatrixCSC{T,Int32}(S), "fixed" => SparseArrays.fixed(copy(S)),
        "another CSC type" => ForeignCSC(S),
        "another CSC type, of views" => ForeignCSC(S, x -> view(x, :)),
        "view of sparse columns" => view(S, :, [2, 1]), "view of sparse rows" => view(S, 1:n, :),
        "sparse adjoint" => copy(S')', "sparse transpose" => transpose(copy(transpose(S))),
        "adjoint of a sparse view" => view(copy(S'), :, 1:n)', "sparse Symmetric" => Symmetric(W),
        "sparse Hermitian" => Hermitian(W, :L), "sparse UpperTriangular" => UpperTriangular(W),
        "sparse UnitLowerTriangular" => UnitLowerTriangular(W), "sparse UpperHessenberg" => UpperHessenberg(W)]
    return (; dense, sparse)
end

# the names of the `forms` for which `check` is not true, or throws, with what it throws
function failingforms(check, forms)
    failing = String[]
    for (name, A) in forms
        result = try
            check(A)
        catch e
            sprint(showerror, e; context = :limit => true)
        end
        result === true || push!(failing, result === false ? name : string(name, ": ", result))
    end
    return failing
end

# A semiring eltype whose `zero` is not the additive identity of its field.
struct MockTropical{T} <: Number
    n::T
end
MockTropical{T}(x::MockTropical{T}) where {T} = x
Base.zero(::Type{MockTropical{T}}) where {T} = MockTropical{T}(typemin(T))
Base.zero(x::MockTropical{T}) where {T} = zero(MockTropical{T})
Base.one(::Type{MockTropical{T}}) where {T} = MockTropical{T}(zero(T))
Base.one(x::MockTropical{T}) where {T} = one(MockTropical{T})
Base.:*(a::MockTropical{T}, b::MockTropical{T}) where {T} = MockTropical{T}(a.n + b.n)
Base.:+(a::MockTropical{T}, b::MockTropical{T}) where {T} = MockTropical{T}(max(a.n, b.n))
# what the operations ask for beyond `zero`, `+` and `*`: `sum` folds the `n` entries that are
# not stored in as `zero(T) * n`, `maximum` and `minimum` compare, and `A'` conjugates
Base.:*(a::MockTropical, n::Integer) = n > 0 ? a : zero(a)
Base.isless(a::MockTropical, b::MockTropical) = isless(a.n, b.n)
Base.conj(a::MockTropical) = a

# An element type whose zero, sums and differences are of another type.
struct Variable
    x::Int
end
mutable struct Expression
    x::Int
end
Base.:(==)(a::Expression, b::Expression) = a.x == b.x
Base.zero(::Type{Variable}) = Expression(0)
Base.convert(::Type{Expression}, v::Variable) = Expression(v.x)
Base.promote_rule(::Type{Variable}, ::Type{Expression}) = Expression
Base.transpose(a::Union{Variable,Expression}) = a
for op in (:+, :-)
    @eval Base.$op(a::Union{Variable,Expression}, b::Int) = Expression($op(a.x, b))
    @eval Base.$op(a::Int, b::Union{Variable,Expression}) = Expression($op(a, b.x))
end

# A quantity with a unit: `one` is the dimensionless identity, `oneunit` keeps the unit.
struct Meters <: Number
    x::Int
    Meters(x::Int) = new(x)
end
Base.zero(::Type{Meters}) = Meters(0)
Base.one(::Type{Meters}) = 1

# A solver whose factorization is a record of the call: the function, the matrix that
# SparseArrays handed to the solver and the keywords. It takes real matrices, in `Float64`.
struct MockSolver <: SparseArrays.SparseSolver end
struct MockFactorization{T,F,M<:AbstractMatrix{T},K} <: LinearAlgebra.Factorization{T}
    f::F
    A::M
    kws::K
end
SparseArrays.sparse_matrixtype(::Union{typeof(LinearAlgebra.lu),typeof(LinearAlgebra.qr)}, ::MockSolver,
    ::Type{<:SparseMatrixCSC{<:Real,Ti}}) where {Ti} = SparseMatrixCSC{Float64,Ti}
SparseArrays.sparse_matrixtype(::Union{typeof(LinearAlgebra.cholesky),
    typeof(LinearAlgebra.ldlt),typeof(LinearAlgebra.bunchkaufman)}, ::MockSolver,
    ::Type{<:LinearAlgebra.Hermitian{<:Real,<:SparseMatrixCSC{<:Any,Ti}}}) where {Ti} =
    LinearAlgebra.Hermitian{Float64,SparseMatrixCSC{Float64,Ti}}
SparseArrays.sparse_factorize(f, ::MockSolver, A; kws...) =
    MockFactorization{Float64,typeof(f),typeof(A),typeof(values(kws))}(f, A, values(kws))
# A default solver, of the eltype that the tests own, that does not take the matrices it is
# the default for, as SPQR's default for `qr` does not take `BigFloat`
SparseArrays.sparse_solver_default(::typeof(LinearAlgebra.qr), ::Type{<:SparseMatrixCSC{Meters}}) = MockSolver()

# A solver that is written for the versions `V` of the interface for solvers
struct MockVersionSolver{V} <: SparseArrays.SparseSolver end
SparseArrays.sparse_solver_interface(::MockVersionSolver{V}) where {V} = V
SparseArrays.sparse_matrixtype(::typeof(LinearAlgebra.lu), ::MockVersionSolver,
    ::Type{MT}) where {MT<:SparseMatrixCSC} = MT
SparseArrays.sparse_factorize(f, ::MockVersionSolver, A; kws...) = LinearAlgebra.lu(Matrix(A))

# A solver whose `lu` takes a `Symmetric` or `Hermitian` real matrix as it is, and any other
# real matrix as the full one
struct MockSymmetricSolver <: SparseArrays.SparseSolver end
SparseArrays.sparse_matrixtype(::typeof(LinearAlgebra.lu), ::MockSymmetricSolver,
    ::Type{<:LinearAlgebra.Hermitian{<:Real,<:SparseMatrixCSC{<:Any,Ti}}}) where {Ti} =
    LinearAlgebra.Hermitian{Float64,SparseMatrixCSC{Float64,Ti}}
SparseArrays.sparse_matrixtype(::typeof(LinearAlgebra.lu), ::MockSymmetricSolver,
    ::Type{<:SparseMatrixCSC{<:Real,Ti}}) where {Ti} = SparseMatrixCSC{Float64,Ti}
SparseArrays.sparse_factorize(f, ::MockSymmetricSolver, A; kws...) =
    MockFactorization{Float64,typeof(f),typeof(A),typeof(values(kws))}(f, A, values(kws))

# A factorization of the tests' own, which has a default solver in each tier that a package
# declares one in, so that no test changes the default solver of a factorization that
# another computes: `MockSolver` for every matrix that it takes, as SuiteSparse.jl's solvers
# are, and `MockSymmetricSolver` for a matrix of `Meters`, the eltype that the tests own.
# Both take that matrix.
function mockfactorization end
SparseArrays.sparse_matrixtype(::typeof(mockfactorization), ::Union{MockSolver,MockSymmetricSolver},
    ::Type{MT}) where {MT<:SparseMatrixCSC{<:Union{Real,Meters}}} = MT
SparseArrays.sparse_solver_default(::typeof(mockfactorization)) = MockSolver()
SparseArrays.sparse_solver_default(::typeof(mockfactorization),
    ::Type{<:AbstractSparseMatrixCSC{Meters}}) = MockSymmetricSolver()

# A factorization that solves through `SparseArrays.sparse_ldiv!` with a dense `lu`, and
# checks that it is handed the arrays that the interface promises.
mutable struct MockLU{T,Ti,F} <: SparseArrays.SparseFactorization{T,Ti}
    lu::F
end
MockLU(A::SparseMatrixCSC{T,Ti}) where {T,Ti} =
    (F = LinearAlgebra.lu(Matrix(A)); MockLU{T,Ti,typeof(F)}(F))
Base.size(F::MockLU) = size(F.lu)
LinearAlgebra.aliasparts(F::MockLU) = LinearAlgebra.aliasparts(F.lu)
# the columns of the right-hand side of the last solve with a `MockLU`
const MOCK_LDIV_COLUMNS = Ref(0)
export MOCK_LDIV_COLUMNS
function SparseArrays.sparse_ldiv!(X::StridedVecOrMat{T}, F::MockLU{T}, B::StridedVecOrMat{T}, op) where {T}
    size(X) == size(B) && (X === B || !Base.mightalias(X, B)) &&
        all(Y -> (size(Y, 1) <= 1 || stride(Y, 1) == 1) &&
            (size(Y, 2) <= 1 || stride(Y, 2) >= size(Y, 1)), (X, B)) || error("not the arrays promised")
    MOCK_LDIV_COLUMNS[] = size(B, 2)
    X === B || copyto!(X, B)
    return LinearAlgebra.ldiv!(op(F.lu), X)
end
LinearAlgebra.logabsdet(F::MockLU) = LinearAlgebra.logabsdet(F.lu)
SparseArrays.rcond(F::MockLU) = (d = abs.(LinearAlgebra.diag(F.lu.U)); minimum(d) / maximum(d))
LinearAlgebra.issuccess(F::MockLU) = LinearAlgebra.issuccess(F.lu)
function SparseArrays.sparse_refactorize!(::typeof(LinearAlgebra.lu), F::MockLU{T},
                                          A::SparseMatrixCSC) where {T}
    F.lu = LinearAlgebra.lu(Matrix{T}(A))
    return F
end
# low-rank updates, by factorizing the modified matrix anew
Base.copy(F::MockLU{T,Ti,G}) where {T,Ti,G} = MockLU{T,Ti,G}(copy(F.lu))
LinearAlgebra.Factorization{S}(F::MockLU{<:Any,Ti}) where {S,Ti} =
    (G = LinearAlgebra.Factorization{S}(F.lu); MockLU{S,Ti,typeof(G)}(G))
LinearAlgebra.Factorization{T}(F::MockLU{T}) where {T} = F
function SparseArrays.sparse_lowrankupdate!(F::MockLU{T,Ti}, C::SparseMatrixCSC{T,Ti}) where {T,Ti}
    F.lu = LinearAlgebra.lu(Matrix(F.lu) + C * C')
    return F
end
function SparseArrays.sparse_lowrankdowndate!(F::MockLU{T,Ti}, C::SparseMatrixCSC{T,Ti}) where {T,Ti}
    F.lu = LinearAlgebra.lu(Matrix(F.lu) - C * C')
    return F
end

# A floating-point type that the tests own, with the default solver of `cholesky` that they
# give it: one that takes a matrix in `Float64` and with `Int32` indices only, whatever the
# indices of the matrix, and returns a `MockLU` of the full matrix.
struct MockFloat <: AbstractFloat
    x::Float64
end
Base.Float64(a::MockFloat) = a.x
Base.zero(::Type{MockFloat}) = MockFloat(0.0)
Base.one(::Type{MockFloat}) = MockFloat(1.0)
Base.:(==)(a::MockFloat, b::MockFloat) = a.x == b.x
Base.promote_rule(::Type{MockFloat}, ::Type{Float64}) = Float64
struct MockInt32Solver <: SparseArrays.SparseSolver end
const MockFloatHermitian{Ti} = LinearAlgebra.Hermitian{MockFloat,SparseMatrixCSC{MockFloat,Ti}}
SparseArrays.sparse_matrixtype(::typeof(LinearAlgebra.cholesky), ::MockInt32Solver, ::Type{<:MockFloatHermitian}) =
    LinearAlgebra.Hermitian{Float64,SparseMatrixCSC{Float64,Int32}}
SparseArrays.sparse_factorize(::typeof(LinearAlgebra.cholesky), ::MockInt32Solver, A; check::Bool = true) =
    MockLU(SparseMatrixCSC(A))
SparseArrays.sparse_solver_default(::typeof(LinearAlgebra.cholesky), ::Type{MockFloatHermitian{Ti}}) where {Ti} =
    MockInt32Solver()

# A workspace that holds the array `w`, which the aliasing checks of a solve see
struct MockWorkspace{V<:AbstractArray}
    w::V
end
LinearAlgebra.aliasparts(ws::MockWorkspace) = (ws.w,)

# A factorization of any shape that solves through `SparseArrays.sparse_ldiv!` with dense
# `\`, least squares for a tall matrix, and checks that it is handed the arrays promised.
# It converts to a wider eltype as a dense factorization does.
struct MockQR{T,Ti} <: SparseArrays.SparseFactorization{T,Ti}
    A::Matrix{T}
end
MockQR(A::SparseMatrixCSC{T,Ti}) where {T,Ti} = MockQR{T,Ti}(Matrix(A))
LinearAlgebra.Factorization{S}(F::MockQR{<:Any,Ti}) where {S,Ti} = MockQR{S,Ti}(F.A)
LinearAlgebra.Factorization{T}(F::MockQR{T}) where {T} = F
Base.size(F::MockQR) = size(F.A)
LinearAlgebra.aliasparts(F::MockQR) = (F.A,)
LinearAlgebra.rank(F::MockQR) = LinearAlgebra.rank(F.A)
function SparseArrays.sparse_ldiv!(X::StridedVecOrMat{T}, F::MockQR{T}, B::StridedVecOrMat{T}, op) where {T}
    m, n = size(op(F.A))
    size(B, 1) == m && size(X, 1) == n && size(X, 2) == size(B, 2) &&
        (m == n && X === B || !Base.mightalias(X, B)) || error("not the arrays promised")
    return copyto!(X, op(F.A) \ B)
end
# its `Q` is that of the dense QR factorization of `A`
Base.getproperty(F::MockQR, d::Symbol) = d === :Q ? SparseArrays.SparseQ(F) : getfield(F, d)
function SparseArrays.sparse_qmul!(B::StridedVecOrMat{T}, F::MockQR{T}, op) where {T}
    size(B, 1) == size(F, 1) && (size(B, 1) <= 1 || stride(B, 1) == 1) || error("not the array promised")
    return LinearAlgebra.lmul!(op(LinearAlgebra.qr(F.A).Q), B)
end
# with the signature that the docstring gives it
function SparseArrays.sparse_rmulq!(C, F::MockQR{T}, op) where {T}
    size(C, 2) == size(F, 1) && (size(C, 1) <= 1 || stride(C, 1) == 1) || error("not the array promised")
    return LinearAlgebra.rmul!(C, op(LinearAlgebra.qr(F.A).Q))
end
SparseArrays.sparse_qdet(F::MockQR) = LinearAlgebra.det(LinearAlgebra.qr(F.A).Q)

# A factorization whose `SparseArrays.sparse_ldiv!` takes arrays of any eltype, as its
# `SparseArrays.sparse_ldiv_widens` declares, and which converts to no other eltype.
struct MockWidening{T,Ti} <: SparseArrays.SparseFactorization{T,Ti}
    A::Matrix{T}
end
MockWidening(A::SparseMatrixCSC{T,Ti}) where {T,Ti} = MockWidening{T,Ti}(Matrix(A))
Base.size(F::MockWidening) = size(F.A)
SparseArrays.sparse_ldiv_widens(::MockWidening) = true
SparseArrays.sparse_ldiv!(X::StridedVecOrMat{T}, F::MockWidening, B::StridedVecOrMat{T},
                          op) where {T} = copyto!(X, op(Matrix{T}(F.A)) \ B)

# Orderings that reverse the columns of a block, and check that they are handed the
# one-based pattern that the interface promises. The symmetric one returns `result`, and
# writes a permutation only if `valid`.
struct MockSymmetricOrdering{R} <: SparseArrays.SymmetricOrdering
    result::R
    valid::Bool
end
struct MockColumnOrdering <: SparseArrays.ColumnOrdering end
# An ordering that defines no method of `SparseArrays.ordering_permute!`
struct MockMethodlessOrdering <: SparseArrays.SymmetricOrdering end
# An ordering of neither kind, symmetric or column, which no factorization can apply
struct MockKindlessOrdering <: SparseArrays.SparseOrdering end
function mockorder!(perm::Vector{Int}, colptr::Vector{Int}, rowval::Vector{Int})
    n = length(perm)
    length(colptr) == n + 1 && colptr[1] == 1 && issorted(colptr) &&
        all(i -> 1 <= i <= n, view(rowval, 1:(colptr[n + 1] - 1))) &&
        all(j -> allunique(view(rowval, colptr[j]:(colptr[j + 1] - 1))), 1:n) || error("not the pattern promised")
    perm .= n:-1:1
    return perm
end
function SparseArrays.ordering_permute!(perm::Vector{Int}, ord::MockSymmetricOrdering,
                                        colptr::Vector{Int}, rowval::Vector{Int})
    mockorder!(perm, colptr, rowval)
    ord.valid || (perm[1] = perm[2])
    return ord.result
end
SparseArrays.ordering_permute!(perm::Vector{Int}, ::MockColumnOrdering, colptr::Vector{Int}, rowval::Vector{Int}) =
    (mockorder!(perm, colptr, rowval); missing)
# A column ordering that takes the columns of a block in the order it holds
struct MockGivenOrdering <: SparseArrays.ColumnOrdering
    order::Vector{Int}
end
SparseArrays.ordering_permute!(perm::Vector{Int}, ord::MockGivenOrdering, colptr::Vector{Int}, rowval::Vector{Int}) =
    (copyto!(perm, ord.order); missing)

# A dual number of forward-mode automatic differentiation, the value `v` with its derivative
# `d`: a `Real` that is not an `AbstractFloat` and whose `float` is itself, as
# `ForwardDiff.Dual` is. Equality compares the derivatives too, and order the values only.
struct DualNumber <: Real
    v::Float64
    d::Float64
end
DualNumber(x::DualNumber) = x
DualNumber(x::Real) = DualNumber(x, 0.0)
Base.promote_rule(::Type{DualNumber}, ::Type{<:Real}) = DualNumber
# `≈` compares as for `Float64`, as it does for `ForwardDiff.Dual`, rather than exactly
Base.rtoldefault(::Type{DualNumber}) = Base.rtoldefault(Float64)
Base.float(x::DualNumber) = x
Base.zero(::Type{DualNumber}) = DualNumber(0.0, 0.0)
Base.one(::Type{DualNumber}) = DualNumber(1.0, 0.0)
Base.:+(a::DualNumber, b::DualNumber) = DualNumber(a.v + b.v, a.d + b.d)
Base.:-(a::DualNumber, b::DualNumber) = DualNumber(a.v - b.v, a.d - b.d)
Base.:-(a::DualNumber) = DualNumber(-a.v, -a.d)
Base.:*(a::DualNumber, b::DualNumber) = DualNumber(a.v * b.v, a.d * b.v + a.v * b.d)
Base.:/(a::DualNumber, b::DualNumber) = DualNumber(a.v / b.v, (a.d * b.v - a.v * b.d) / b.v^2)
Base.sqrt(a::DualNumber) = (s = sqrt(a.v); DualNumber(s, a.d / 2s))
Base.abs(a::DualNumber) = a.v < 0 ? -a : a
Base.:(==)(a::DualNumber, b::DualNumber) = a.v == b.v && a.d == b.d
Base.:<(a::DualNumber, b::DualNumber) = a.v < b.v
Base.isfinite(a::DualNumber) = isfinite(a.v) && isfinite(a.d)

# An element type that equals a number from the left only, as an affine expression of an
# optimization model does.
struct OneSided
    x::Int
end
Base.zero(::Type{OneSided}) = OneSided(0)
Base.:(==)(a::OneSided, b::Number) = a.x == b
Base.transpose(a::OneSided) = a

# A number whose zero keeps the unit of a value, so that the type alone has none.
struct Tagged <: Number
    x::Int
    unit::Symbol
end
Base.zero(a::Tagged) = Tagged(0, a.unit)
Base.:(==)(a::Tagged, b::Tagged) = a.x == b.x && a.unit == b.unit

# A non-numeric eltype with a `zero` and an order.
struct CustomType
    x::String
end
Base.zero(::Type{CustomType}) = CustomType("")
Base.zero(x::CustomType) = zero(CustomType)
Base.isless(x::CustomType, y::CustomType) = isless(x.x, y.x)

# A non-isbits eltype, so that uninitialized storage holds `#undef`.
mutable struct UndefElt end
Base.zero(::Type{UndefElt}) = UndefElt()
Base.zero(x::UndefElt) = UndefElt()

# A callable that is not a `Function`.
struct Positive end
(::Positive)(x) = x > 0

# `mat \ spvec` and, where the eltype allows solving in place, `ldiv!(mat, spvec)` for a
# triangular `mat` and a sparse vector, against the solves with the dense vector. A unit
# triangle does not divide, so an integer solve stays integer.
function check_trisolve(@nospecialize(mat), @nospecialize(spvec))
    fspvec = Array(spvec)
    T = typeof(zero(eltype(mat))*zero(eltype(spvec)) + zero(eltype(mat))*zero(eltype(spvec)))
    if !(mat isa Union{LinearAlgebra.UnitLowerTriangular,LinearAlgebra.UnitUpperTriangular})
        T = typeof(zero(T)/one(eltype(mat)))
    end
    # a sparse triangle gives a sparse solution, a dense one a dense solution
    R = SparseArrays.issparse(mat) ? SparseArrays.SparseVector{T,SparseArrays.indtype(spvec)} : Vector{T}
    @test (mat \ spvec)::R ≈ mat \ fspvec
    if eltype(spvec) == T
        @test LinearAlgebra.ldiv!(mat, copy(spvec)) ≈ LinearAlgebra.ldiv!(mat, copy(fspvec))
    end
end

# `broadcast` and `broadcast!` of `f` over `sparseargs`, a mix of scalars and sparse arrays,
# against the dense result: value, type, inference, and the allocation of the in-place form.
# Specialized on its arguments, which `@inferred` and `@allocated` need.
function check_scalar_broadcast(f, sparseargs, alloc_limit=1028)
    denseargs = map(x -> x isa AbstractArray ? Array(x) : x, sparseargs)
    fX = broadcast(f, denseargs...)
    X = @inferred broadcast(f, sparseargs...)
    @test X == SparseArrays.sparse(fX)
    @test typeof(X) === typeof(SparseArrays.sparse(fX))
    @test (@inferred broadcast!(f, X, sparseargs...)) === X
    @test X == SparseArrays.sparse(fX)
    X = SparseArrays.sparse(fX)
    # Transposed sparse inputs require materializing CSC copies.
    extra = sum(x -> x isa LinearAlgebra.Transpose ? @allocated(SparseMatrixCSC(x)) + 128 : 0, sparseargs)
    @test (@allocated broadcast!(f, X, sparseargs...)) <= extra + alloc_limit
end

# Bytes allocated by `f(args...; kwargs...)`, after a call that compiles it. Measured here,
# where code is optimized, rather than in a suite module, which is not (`testhelpers.jl`):
# library code inlined into a suite is compiled without optimization and may allocate where
# the same code compiled as usual does not.
@noinline function allocated_bytes(f::F, args::Vararg{Any,N}; kwargs...) where {F,N}
    f(args...; kwargs...)
    return @allocated f(args...; kwargs...)
end

# The `text/plain` display of `X` on a limited screen, and that display without its
# summary line.
show_plain(@nospecialize(X); displaysize=(24, 80)) =
    sprint(show, "text/plain", X; context=(:limit=>true, :displaysize=>displaysize))
show_contents(@nospecialize(X); kwargs...) = last(split(show_plain(X; kwargs...), '\n'; limit=2))

# What is wrong with the stored structure of `S`, as a message, or `nothing`: the buffers
# must cover what the column pointers claim, and the indices of a column must be in range,
# sorted and unique. A kernel that gets this wrong can still compare equal to dense.
function structure_error(@nospecialize(S::AbstractSparseMatrixCSC))
    m, n = size(S)
    colptr, rowval, nzval = getcolptr(S), rowvals(S), nonzeros(S)
    length(colptr) == n + 1 || return "colptr has length $(length(colptr)) for $n columns"
    colptr[1] == 1 || return "colptr[1] is $(colptr[1])"
    for j in 1:n
        colptr[j] <= colptr[j+1] || return "colptr decreases at column $j"
    end
    stored = colptr[n+1] - 1
    length(rowval) >= stored && length(nzval) >= stored ||
        return "$stored stored entries, but $(length(rowval)) row indices and $(length(nzval)) values"
    for j in 1:n, k in colptr[j]:colptr[j+1]-1
        1 <= rowval[k] <= m || return "row index $(rowval[k]) in column $j is out of range"
        k > colptr[j] && rowval[k-1] >= rowval[k] &&
            return "the row indices of column $j are not sorted and unique"
    end
    return nothing
end
function structure_error(@nospecialize(x::AbstractSparseVector))
    inds = nonzeroinds(x)
    length(inds) == length(nonzeros(x)) ||
        return "$(length(inds)) indices, but $(length(nonzeros(x))) values"
    for k in eachindex(inds)
        1 <= inds[k] <= length(x) || return "index $(inds[k]) is out of range"
        k > 1 && inds[k-1] >= inds[k] && return "the indices are not sorted and unique"
    end
    return nothing
end

# The first way in which `S` is not a well-formed sparse result equal to the dense
# reference `D`, as a message, or `nothing`. Comparing `S == D` checks the values only: a
# result that is dense, has unsorted or repeated indices, or has the wrong element or index
# type passes it. `Tv` is the expected element type, that of `D` unless given (`nothing`
# skips the check); `Ti` the expected index type, checked when given; `approx` compares
# with `≈`. Write `@test mismatch(S, D) === nothing`, so that a failure shows the message.
function mismatch(@nospecialize(S), @nospecialize(D); Tv=eltype(D), Ti=nothing, approx::Bool=false)
    S isa Union{AbstractSparseMatrixCSC,AbstractSparseVector} ||
        return "the result is a $(typeof(S)), not a sparse array"
    size(S) == size(D) || return "size $(size(S)), expected $(size(D))"
    msg = structure_error(S)
    msg === nothing || return msg
    Tv === nothing || eltype(S) === Tv || return "eltype $(eltype(S)), expected $Tv"
    Ti === nothing || SparseArrays.indtype(S) === Ti ||
        return "index type $(SparseArrays.indtype(S)), expected $Ti"
    A = Array(S)
    (approx ? isapprox(A, D) : A == D || isequal(A, D)) ||
        return "the values differ from the dense reference"
    return nothing
end

# Fixtures for what a square random real matrix does not exercise. `fixture(T, m, n)` has
# an empty row, an empty column and a stored zero, and for a complex `T` no entry equals
# its conjugate, so that a swapped dimension, a stored zero taken for a structural one and
# a missing or extra `conj` each change a result. The values are fixed, not random.
const FIXTURE_SHAPES = ((5, 3), (3, 5), (4, 4))
fixturevalue(::Type{T}, i, j) where {T<:Complex} = T(i + j, i == 2j ? 1 : i - 2j)
fixturevalue(::Type{T}, i, j) where {T} = T(i + 3j)
function fixture(::Type{T}, m::Integer, n::Integer) where {T}
    I, J, V = Int[], Int[], T[]
    for j in 1:n, i in 1:m
        ((m > 2 && i == m - 1) || (n > 2 && j == 2) || (i + j) % 3 == 0) && continue
        push!(I, i); push!(J, j)
        push!(V, (i, j) == (1, 1) ? zero(T) : fixturevalue(T, i, j))
    end
    return SparseArrays.sparse(I, J, V, m, n)
end
# a sparse vector with gaps, an unstored last entry and a stored zero first
function fixturevec(::Type{T}, n::Integer) where {T}
    I = [i for i in 1:n-1 if i % 3 != 0]
    return SparseArrays.sparsevec(I, T[i == 1 ? zero(T) : fixturevalue(T, i, 1) for i in I], n)
end
# a fixture and its dense copy, each call a fresh pair, so that a testset owns its inputs
fixturepair(::Type{T}, m::Integer, n::Integer) where {T} = (A = fixture(T, m, n); (A, Matrix(A)))
fixturepair(::Type{T}, n::Integer) where {T} = (x = fixturevec(T, n); (x, Vector(x)))

# Fixed dense operands and right-hand sides: values of either sign, none zero and, for a
# complex `T`, none real, so that they cannot hide a dropped term or a missing `conj`.
fixturedensevalue(::Type{T}, k) where {T} = T <: Complex ? T(cos(k^2), sin(3k)) : T(cos(k^2))
fixturedense(::Type{T}, dims::Integer...) where {T} =
    reshape(T[fixturedensevalue(T, k) for k in 1:prod(dims)], dims)
# A sparse matrix that stores every `s`-th entry in column-major order, for a test that
# needs a density of `1/s` or a size that `fixture` does not suit.
fixturestrided(::Type{T}, m, n, s) where {T} =
    SparseArrays.sparse([mod1(k, m) for k in 1:s:m*n], [cld(k, m) for k in 1:s:m*n],
                        T[fixturedensevalue(T, k) for k in 1:s:m*n], m, n)

end # module
