```@meta
EditURL = "https://github.com/JuliaSparse/SparseArrays.jl/blob/main/docs/src/devdocs.md"
```

# [Sparse Arrays: Solver and Ordering Interfaces](@id man-sparse-devdocs)

```@meta
DocTestSetup = :(using SparseArrays, LinearAlgebra)
```

!!! warning "Experimental"
    Everything on this page is experimental. The interfaces are new in Julia 1.15, and
    their names, signatures and semantics may change, or be removed, in any later release
    of Julia, without a deprecation. A package that uses them follows those changes, and
    runs the [tests of the interface](@ref man-sparse-solver-tests) on each release of
    Julia that it supports.

This page is for the author of a package that provides a factorization of sparse matrices,
by wrapping a library or in Julia, or a fill-reducing ordering. To choose among the solvers
that are there, see [Choosing a solver](@ref man-sparse-choosing-solver).

SparseArrays owns the methods of `lu`, `cholesky`, `ldlt`, `qr`, `bunchkaufman`, `\`,
`factorize` and the other functions of LinearAlgebra for a sparse matrix, and everything
that is the same for every solver: the forms of a sparse matrix, the element types of a
right-hand side, adjoints and transposes, sparse right-hand sides. A solver provides the
kernels, as methods of the functions on this page, and defines no method of a function of
LinearAlgebra for a sparse matrix. SuiteSparse.jl, and the solvers of SparseArrays itself,
plug in this way.

The matrix is a `SparseMatrixCSC` in the memory of the host, and so are the arrays that a
kernel solves with, which [`SparseArrays.sparse_ldiv!`](@ref) describes. A solver whose
matrices are on a device, or distributed over processes, has matrix types of its own, and is
outside this interface.

## [Adding a solver](@id man-sparse-solvers)

A solver is a subtype of [`SparseArrays.SparseSolver`](@ref) with two methods:
[`SparseArrays.sparse_matrixtype`](@ref) says which matrices it takes, and in which element
and index types, and [`SparseArrays.sparse_factorize`](@ref) factorizes one. This solver
computes the LU factorization of a small sparse matrix as a dense one. It takes a matrix of
`Float64`, and one of `Int`, which is converted. It names the element types that it takes:
with `<:Real` in their place, a matrix of `BigFloat` would be rounded to `Float64` without
a word.

```jldoctest solver
julia> struct SmallSolver <: SparseArrays.SparseSolver end

julia> SparseArrays.sparse_matrixtype(::typeof(lu), ::SmallSolver,
               ::Type{<:SparseMatrixCSC{<:Union{Float64,Int},Ti}}) where {Ti} = SparseMatrixCSC{Float64,Ti}

julia> function SparseArrays.sparse_factorize(f::typeof(lu), alg::SmallSolver, A; check::Bool = true, kws...)
           isempty(kws) || SparseArrays.throw_solver_keywords(f, alg, kws, (:check,))
           return lu(Matrix(A); check)
       end

julia> A = sparse([2 1 0; 0 3 1; 1 0 4]);

julia> F = lu(A; alg = SmallSolver()); typeof(F)
LU{Float64, Matrix{Float64}, Vector{Int64}}

julia> F \ [3, 4, 5]
3-element Vector{Float64}:
 1.0
 1.0
 1.0

julia> SparseArrays.sparse_matrixtype(lu, SmallSolver(), SparseMatrixCSC{BigFloat,Int}) === nothing
true
```

```@docs
SparseArrays.SparseSolver
SparseArrays.sparse_matrixtype
SparseArrays.sparse_factorize
SparseArrays.throw_solver_keywords
```

## [The factorization](@id man-sparse-factorizations)

A solver may return a factorization of any type, which then needs its own methods of `\`,
`ldiv!`, `size` and `issuccess`. One that subtypes
[`SparseArrays.SparseFactorization`](@ref) needs `size`, one kernel,
[`SparseArrays.sparse_ldiv!`](@ref), and the `LinearAlgebra.aliasparts` that the kernel
asks for, which name every array that it holds, and each optional method listed with that
type gives it more; that type also says which functions of LinearAlgebra a factorization
defines, and which it leaves to SparseArrays. Here a second solver, for the same matrices,
returns such a factorization, and SparseArrays solves with its adjoint, from the right, and
with a sparse right-hand side:

```jldoctest solver
julia> struct SmallLU{T,Ti} <: SparseArrays.SparseFactorization{T,Ti}
           lu::LU{T,Matrix{T},Vector{Int}}
       end

julia> Base.size(F::SmallLU) = size(F.lu)

julia> LinearAlgebra.aliasparts(F::SmallLU) = (F.lu.factors, F.lu.ipiv)

julia> SparseArrays.sparse_ldiv!(X, F::SmallLU, B, op) = ldiv!(X, op(F.lu), B);

julia> struct SmallLUSolver <: SparseArrays.SparseSolver end

julia> SparseArrays.sparse_matrixtype(f::typeof(lu), ::SmallLUSolver, ::Type{MT}) where {MT} =
           SparseArrays.sparse_matrixtype(f, SmallSolver(), MT)

julia> function SparseArrays.sparse_factorize(f::typeof(lu), alg::SmallLUSolver, A::SparseMatrixCSC{T,Ti};
                                             check::Bool = true, kws...) where {T,Ti}
           isempty(kws) || SparseArrays.throw_solver_keywords(f, alg, kws, (:check,))
           return SmallLU{T,Ti}(lu(Matrix(A); check))
       end

julia> F = lu(A; alg = SmallLUSolver()); typeof(F)
SmallLU{Float64, Int64}

julia> F' \ [3, 4, 5] ≈ [1, 1, 1]
true

julia> [3 4 5] / F ≈ [1 1 1]
true

julia> F \ sparsevec([1, 2, 3], [3.0, 4.0, 5.0]) isa SparseVector
true
```

```@docs
SparseArrays.SparseFactorization
SparseArrays.sparse_ldiv!
SparseArrays.sparse_ldiv
SparseArrays.sparse_ldiv_widens
SparseArrays.sparse_refactorize!
SparseArrays.SparseQ
SparseArrays.sparse_qmul!
SparseArrays.sparse_rmulq!
SparseArrays.sparse_qdet
```

The workspace of a solve, [`SparseArrays.sparse_workspace`](@ref), and the estimate
[`SparseArrays.rcond`](@ref) are also what a user calls, and are listed in the
[manual](@ref stdlib-sparse-arrays). So are the methods for a low-rank update,
[`SparseArrays.sparse_lowrankupdate!`](@ref) and
[`SparseArrays.sparse_lowrankdowndate!`](@ref).

## [Default solvers](@id man-sparse-default-solvers)

The default solver of a matrix is chosen by tier: the solver that the project names, then
that of the package that defines the element type of the matrix, then SuiteSparse.jl's, then
one of SparseArrays. A package makes its solver the default for the matrices of a number
type of its own with one method of [`SparseArrays.sparse_solver_default`](@ref):

```julia
SparseArrays.sparse_solver_default(::typeof(lu), ::Type{<:SparseMatrixCSC{MyNumber}}) = MySolver()
```

Each tier is asked on its own, so the method competes with no other package's: however the
type of the matrix is written, it is neither ambiguous with SuiteSparse.jl's default nor
passed over for it. The docstring also says what more is asked of a default solver, and a
project that [names a solver](@ref man-sparse-default-solver) as its default asks the same
of it. For that, the factorization above takes two more methods, which give `issuccess` and
the determinants of `F`, `F'` and `transpose(F)`:

```jldoctest solver
julia> LinearAlgebra.issuccess(F::SmallLU) = issuccess(F.lu)

julia> LinearAlgebra.logabsdet(F::SmallLU) = logabsdet(F.lu)

julia> det(F') ≈ det(Matrix(A))
true
```

```@docs
SparseArrays.sparse_solver_default
```

Every function of SparseArrays that factorizes a sparse matrix asks one resolver for the
solver, with the type of the matrix: the solver that the project names, where it takes the
matrix, or else the one that `sparse_solver_default` returns, or else SparseArrays' own. So
a solver is taken by all of them, or by none:

- `lu(A)`, `cholesky(A)`, `ldlt(A)`, `qr(A)` and `bunchkaufman(A)` take the solver of that
  factorization, and so do the functions that one factorization defines: `isposdef(A)` is
  that of `cholesky`, `rank(A)` of `qr`, and `det(A)` of `lu`.
- `A \ b`, `factorize(A)` and `cond(A, p)` of a square matrix that is neither diagonal nor
  triangular, and `det`, `logdet` and `logabsdet` of a `Symmetric` or `Hermitian` one, take
  the factorization that [the manual tabulates](@ref man-sparse-linear-systems). A Hermitian
  matrix of real or complex floating-point numbers takes the Cholesky factorization, by the
  solver of `cholesky`, with `check = false`; where it fails, `factorize` takes the LDLᵀ
  factorization if that solver computes `ldlt` of the matrix too; and where that fails, or
  is not tried, the LU factorization of the full matrix, by the solver of `lu`. Any other
  square matrix takes that LU factorization at once.

The matrix is converted to the type that the solver's `sparse_matrixtype` returns, whoever
calls: a solver of `cholesky` that takes `Int32` indices only is handed a copy with `Int32`
indices by `A \ b` as by `cholesky(A)`. Nothing else decides the solver of a call: not
whether it is one of SparseArrays' own, nor the index type that it keeps.

## [The version of the interface](@id man-sparse-interface-version)

The interfaces of this page have one version, an integer, which
[`SparseArrays.sparse_solver_interface`](@ref) returns. A package states the version that
its solvers are written for with a method of that function, and SparseArrays refuses a
solver of another version where a factorization is asked of it, with one error that names
both versions:

```jldoctest solver
julia> SparseArrays.sparse_solver_interface(::Union{SmallSolver,SmallLUSolver}) = 1

julia> SparseArrays.sparse_solver_interface() in SparseArrays.sparse_solver_interface(SmallSolver())
true
```

The version is raised by one when a package that is written for the version before it can
stop working:

* a function or a type of this page is removed or renamed;
* SparseArrays calls a method with other arguments, or expects another result of it;
* a method may rely on less than it could, such as the form of the matrix that
  `sparse_factorize` is handed or the arrays that `sparse_ldiv!` is.

It stays as it is where every such package keeps working: for a new function, for a new
optional method, which has a fallback, for a new keyword that solvers share, and for a
function of LinearAlgebra that SparseArrays newly gives a factorization from the methods
that it has.

A package that supports a Julia on each side of a change states both versions, as the range
`1:2`, and chooses between its definitions by `SparseArrays.sparse_solver_interface()`. One
whose definitions would not load with another version, or that provides an ordering and no
solver, compares that with the version it is written for as it is loaded, and throws an
error that names both, as SuiteSparse.jl does.

```@docs
SparseArrays.sparse_solver_interface
```

## [Testing a solver](@id man-sparse-solver-tests)

SparseArrays ships tests of what this page asks of a solver, which a package runs on its
own solver from its test suite. `test_solver` builds small matrices of integers, in the
element and index types given, factorizes them with the solver, and tests the factorization,
each optional method that it defines, and, with `default = true`, what is asked of a default
solver. `test_factorization(F, A)` tests a factorization `F` of the matrix `A` made in any
other way. The two solvers of this page pass them:

```jldoctest solver; filter = r"\|.*"
julia> using Test

julia> include(joinpath(pkgdir(SparseArrays), "test", "SolverInterfaceTests.jl"));

julia> using .SolverInterfaceTests

julia> @testset "the solvers of this page" begin
           test_solver(SmallSolver(), lu)
           test_solver(SmallLUSolver(), lu; eltype = Int, indtype = Int32, default = true)
       end;
Test Summary:            | Pass  Total  Time
the solvers of this page |   68     68  8.2s
```

## [Adding an ordering](@id man-sparse-orderings)

Sparse solvers written in Julia order the columns of a matrix to reduce the fill of its
factors, as [`SparseArrays.sparselu`](@ref) orders each of its diagonal blocks. An ordering
is a subtype of [`SparseArrays.SymmetricOrdering`](@ref) or of
[`SparseArrays.ColumnOrdering`](@ref) with a method of
[`SparseArrays.ordering_permute!`](@ref), which orders a pattern and returns what its
docstring asks for, here `missing`. An ordering object is taken by the solvers written in
Julia; the solver of a library takes the orderings of its library. This one takes the
columns with the fewest entries first:

```jldoctest solver
julia> struct FewestFirst <: SparseArrays.ColumnOrdering end

julia> function SparseArrays.ordering_permute!(perm::Vector{Int}, ::FewestFirst,
                                               colptr::Vector{Int}, rowval::Vector{Int})
           sortperm!(perm, diff(colptr))
           return missing
       end

julia> n = 20; A = sparse([1:n; fill(1, n - 1); 2:n], [1:n; 2:n; fill(1, n - 1)], 4.0);

julia> nnz(lu(A; alg = SparseArrays.GenericSparseLU(), ordering = :natural).L)
210

julia> nnz(lu(A; alg = SparseArrays.GenericSparseLU(), ordering = FewestFirst()).L)
39
```

SparseArrays has one ordering of each kind itself, minimum degree orderings written in
Julia, which its solvers take where the caller names none. A package that provides others
does not replace them: only SuiteSparse.jl does, with AMD and COLAMD, and a caller names any
other as the keyword `ordering`.

```@docs
SparseArrays.SparseOrdering
SparseArrays.SymmetricOrdering
SparseArrays.ColumnOrdering
SparseArrays.ordering_permute!
SparseArrays.default_ordering
```

```@meta
DocTestSetup = nothing
```
