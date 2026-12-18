```@meta
EditURL = "https://github.com/JuliaSparse/SparseArrays.jl/blob/main/docs/src/index.md"
```

# Sparse Arrays

```@meta
DocTestSetup = :(using SparseArrays, LinearAlgebra)
```

The `SparseArrays` stdlib module provides sparse vectors and
[sparse matrices](https://en.wikipedia.org/wiki/Sparse_matrix): arrays with enough zeros
that storing only the other entries saves space and time compared to dense arrays.

```@contents
Pages = ["index.md", "SparseArrays.md"]
Depth = 2:4
```

## [Sparse Vectors and Matrices](@id man-sparse-vectors-matrices)

### [Compressed Sparse Column (CSC) Sparse Matrix Storage](@id man-csc)

In Julia, sparse matrices are stored in the [Compressed Sparse Column (CSC) format](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_column_.28CSC_or_CCS.29).
Julia sparse matrices have the type [`SparseMatrixCSC{Tv,Ti}`](@ref), where `Tv` is the
type of the stored values, and `Ti` is the integer type for storing column pointers and
row indices. The internal representation of `SparseMatrixCSC` is as follows:

```julia
struct SparseMatrixCSC{Tv,Ti<:Integer} <: AbstractSparseMatrixCSC{Tv,Ti}
    m::Int                  # Number of rows
    n::Int                  # Number of columns
    colptr::Vector{Ti}      # Column j is in colptr[j]:(colptr[j+1]-1)
    rowval::Vector{Ti}      # Row indices of stored values
    nzval::Vector{Tv}       # Stored values, typically nonzeros
end
```

CSC storage makes access to the entries of a column fast, and access by row considerably
slower. Inserting previously unstored entries one at a time is slow as well, because every
entry beyond the point of insertion has to be moved one place over. See
[Performance tips](@ref man-sparse-performance).

A `SparseMatrixCSC` may store explicit zeros. [`nnz`](@ref) counts the stored entries,
including stored zeros, and [`count(!iszero, x)`](@ref) counts the numerical nonzeros.
[`dropzeros`](@ref), and the in-place [`dropzeros!`](@ref), remove stored zeros.

```jldoctest
julia> A = sparse([1, 1, 2, 3], [1, 3, 2, 3], [0, 1, 2, 0])
3×3 SparseMatrixCSC{Int64, Int64} with 4 stored entries:
 0  ⋅  1
 ⋅  2  ⋅
 ⋅  ⋅  0

julia> dropzeros(A)
3×3 SparseMatrixCSC{Int64, Int64} with 2 stored entries:
 ⋅  ⋅  1
 ⋅  2  ⋅
 ⋅  ⋅  ⋅
```

Arrays in CSC format from another application or library can be wrapped, without copying,
with `SparseMatrixCSC(m, n, colptr, rowval, nzval)`. Within each column the row indices
must be sorted and unique, which the constructor does *not* check; the
[`SparseMatrixCSC`](@ref) docstring lists the invariants. Arrays from a 0-based source,
such as C or SciPy, need `1` added to `colptr` and `rowval`. To sort the row indices of a
matrix `A` wrapped this way, transpose it twice, `copy(transpose(copy(transpose(A))))`.

The arrays of an `m × n` matrix in compressed sparse row (CSR) format are the CSC arrays of
its transpose, so build the `n × m` matrix from them and transpose it:

```jldoctest
julia> rowptr = [1, 3, 4]; colval = [1, 3, 2]; nzval = [1.0, 2.0, 3.0];  # 2 × 3 CSR

julia> copy(transpose(SparseMatrixCSC(3, 2, rowptr, colval, nzval)))
2×3 SparseMatrixCSC{Float64, Int64} with 3 stored entries:
 1.0   ⋅   2.0
  ⋅   3.0   ⋅
```

### Sparse Vector Storage

Sparse vectors are stored in a close analog of the CSC format. They have the type
[`SparseVector{Tv,Ti}`](@ref), where `Tv` is the type of the stored values and `Ti` the
integer type of the indices. The internal representation is as follows:

```julia
struct SparseVector{Tv,Ti<:Integer} <: AbstractSparseVector{Tv,Ti}
    n::Ti               # Length of the sparse vector
    nzind::Vector{Ti}   # Indices of stored values
    nzval::Vector{Tv}   # Stored values, typically nonzeros
end
```

Like a `SparseMatrixCSC`, a `SparseVector` can store explicit zeros. Its length is stored
in the index type, so `length(x)` is a `Ti` rather than an `Int`.

### Sparse Vector and Matrix Constructors

The simplest way to create a sparse array is [`spzeros`](@ref), the equivalent of
[`zeros`](@ref) for dense arrays:

```jldoctest
julia> spzeros(3)
3-element SparseVector{Float64, Int64} with 0 stored entries
```

[`sparse`](@ref) builds a sparse matrix from a vector `I` of row indices, a vector `J` of
column indices and a vector `V` of stored values, known as the
[COO (coordinate) format](https://en.wikipedia.org/wiki/Sparse_matrix#Coordinate_list_.28COO.29):
`sparse(I,J,V)` returns `S` such that `S[I[k], J[k]] = V[k]`. Its vector equivalent
[`sparsevec`](@ref) takes the index vector `I` and the values `V`, and returns `R` such that
`R[I[k]] = V[k]`. Values given for the same position are added.

```jldoctest sparse_function
julia> I = [1, 4, 3, 5]; J = [4, 7, 18, 9]; V = [1, 2, -5, 3];

julia> S = sparse(I,J,V)
5×18 SparseMatrixCSC{Int64, Int64} with 4 stored entries:
 ⋅  ⋅  ⋅  1  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅   ⋅
 ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅   ⋅
 ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  -5
 ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  2  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅   ⋅
 ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  3  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅  ⋅   ⋅

julia> R = sparsevec(I,V)
5-element SparseVector{Int64, Int64} with 4 stored entries:
  [1]  =  1
  [3]  =  -5
  [4]  =  2
  [5]  =  3
```

[`findnz`](@ref) is the inverse of [`sparse`](@ref) and [`sparsevec`](@ref): it returns the
indices and values of the stored entries, including stored zeros.
[`findall(!iszero, x)`](@ref) returns the indices of the nonzero entries of `x`, excluding
stored zeros, and `sparse` also accepts the positions as such a vector of `CartesianIndex`es.

```jldoctest sparse_function
julia> findnz(S)
([1, 4, 5, 3], [4, 7, 9, 18], [1, 2, 3, -5])

julia> findnz(R)
([1, 3, 4, 5], [1, -5, 2, 3])

julia> sparse(findall(!iszero, S), [1, 2, 3, -5]) == S
true
```

[`sparse`](@ref) also converts a dense array to a sparse one, the [`Array`](@ref)
constructor converts back, and [`issparse`](@ref) tells whether an array is sparse.

```jldoctest
julia> sparse([1.0, 0.0, 1.0])
3-element SparseVector{Float64, Int64} with 2 stored entries:
  [1]  =  1.0
  [3]  =  1.0

julia> issparse(spzeros(5))
true
```

Other constructors build common matrices directly. `sparse(I, n, n)` is the identity,
[`spdiagm`](@ref) places vectors on diagonals, and [`blockdiag`](@ref) puts matrices along
the diagonal of a larger one. [`sprand`](@ref) and [`sprandn`](@ref) return a random vector
or matrix in which each entry is stored with probability `d`, with uniformly or normally
distributed values.

```jldoctest
julia> spdiagm(0 => [1, 2, 3], 1 => [4, 5])
3×3 SparseMatrixCSC{Int64, Int64} with 5 stored entries:
 1  4  ⋅
 ⋅  2  5
 ⋅  ⋅  3

julia> blockdiag(sparse(2I, 2, 2), sparse([3 4])) == [2 0 0 0; 0 2 0 0; 0 0 3 4]
true
```

### Sparse matrix operations

Sparse arrays support the operations of dense arrays, and a result is sparse unless it
would store every entry. The subsections below give the rules for each kind of operation.
[`indtype`](@ref) returns the index type `Ti` of a sparse array.

#### [Arithmetic](@id man-sparse-arithmetic)

| Operation | Result |
|:----------|:-------|
| `A + B`, `A - B` of sparse arrays, or with a `Diagonal` or `I` | sparse, without the zeros it computes |
| `A + D`, `A - D` with a dense array `D` | dense |
| `-A`, `2A`, `A / 2` | sparse, with the stored entries of `A` |
| `A / 0` | sparse with every entry stored, as `0 / 0` is `NaN` |

Elementwise operations written with dot syntax, such as `A .* B` or `A .+ 1`, follow the
rules of [Broadcasting and `map`](@ref man-sparse-broadcast).

#### [Indexing and assignment](@id man-sparse-indexing)

Indexing with ranges, vectors, colons or a logical mask returns a sparse array: `A[I, J]`
is a `SparseMatrixCSC`, and `A[:, j]`, `A[i, :]`, `A[:]` and `A[mask]` are `SparseVector`s.
A scalar index returns the element, which is zero when it is not stored.

Assigning to a stored entry overwrites its value, even with zero: the entry stays stored
until [`dropzeros!`](@ref) removes it. Assigning zero to an entry that is not stored
changes nothing, and assigning any other value inserts the entry, which moves every stored
entry after it. Indexing, and especially assignment, is therefore expensive one element at a
time; see [Performance tips](@ref man-sparse-performance).

#### [Concatenation](@id man-sparse-concatenation)

`[A B]`, `[A; B]` and `[A B; C D]` return a sparse array when at least one argument is
sparse. A dense argument contributes its nonzeros, and a `Diagonal` or `I` its diagonal.
[`sparse_hcat`](@ref), [`sparse_vcat`](@ref) and [`sparse_hvcat`](@ref) return a sparse
array even when no argument is sparse.

The index type of the result is promoted over the sparse arguments, wherever they are,
and is `Int` when none is sparse. A dense argument, a number or `I` adds none, so with a
dense `D`, `[A32; D]` and `[D; A32]` both have the `Int32` indices of `A32`. A result too
large for that index type throws an `ArgumentError`.

!!! note
    To find a sparse argument anywhere, SparseArrays adds methods to concatenation of dense
    arrays and numbers, so loading it recompiles code that concatenates them. To
    concatenate a very large number of arrays, prefer `reduce(hcat, As)`,
    `reduce(vcat, As)` or `stack(As)` to splatting them, as in `cat(As...; dims = 3)`.

#### [Reductions](@id man-sparse-reductions)

`sum(A)` and the other reductions over all entries visit the stored entries only. Along a
dimension, as in `sum(A; dims = 2)`, the result is dense. With `sparse = true`, such as
`sum(A; dims = 2, sparse = true)`, it is sparse instead: it stores an entry only for the
rows of `A` that store one, and its cost is proportional to the number of stored entries.
`prod`, `maximum`, `minimum`, `count`, `any`, `all` and `mapreduce` accept the keyword too.

#### [Broadcasting and `map`](@id man-sparse-broadcast)

[`broadcast`](@ref) (including dot syntax such as `A .* B`) and [`map`](@ref) over sparse
arrays return a sparse result when the function maps zeros to zero. To decide, the function
is evaluated once on the zeros of the arguments' element types:

| Arguments | `f(0, 0, ...)` is zero | `f(0, 0, ...)` is not zero |
|:----------|:-----------------------|:---------------------------|
| one sparse array | sparse, with the stored entries of the argument | `Array` |
| several sparse arrays | sparse, storing only the nonzero results | `Array` |
| sparse arrays and a scalar | the scalar is folded into `f`; then as above | sparse with every entry stored; `Array` if `f` is made only of `+` and `-` |

So `2 .* A`, `abs.(A)` and `Float64.(A)` keep the stored zeros of `A`, just as `2A`, `-A`
and `float(A)` do, while a combination of several sparse arrays drops the zeros it computes:

```jldoctest sparsebroadcast
julia> A = sparse([1, 1, 2, 3], [1, 2, 2, 3], [1, 0, -2, 3])
3×3 SparseMatrixCSC{Int64, Int64} with 4 stored entries:
 1   0  ⋅
 ⋅  -2  ⋅
 ⋅   ⋅  3

julia> B = sparse([1, 1, 3], [1, 3, 3], [1, 5, -3]);

julia> A .+ B
3×3 SparseMatrixCSC{Int64, Int64} with 3 stored entries:
 2   ⋅  5
 ⋅  -2  ⋅
 ⋅   ⋅  ⋅

julia> iszero.(A)
3×3 BitMatrix:
 0  1  1
 1  0  1
 1  1  0

julia> A .+ 2
3×3 Matrix{Int64}:
 3  2  2
 2  0  2
 2  2  5
```

A result such as `2 .* A .+ 1` or `A .^ 0`, sparse with every entry stored, needs more
memory than the equivalent `Array`; convert to dense first when that is what is meant.

Arguments that are not sparse arrays are handled as follows:

| Argument | Treatment |
|:---------|:----------|
| a `Vector` or `Matrix`, or its adjoint or transpose | converted to sparse, so `A .* D` is sparse; a broadcast made only of `+` and `-` returns an `Array`, as `A + D` does |
| a `Diagonal`, `Bidiagonal`, `Tridiagonal` or `SymTridiagonal` matrix | converted to sparse |
| a view of whole columns of a sparse matrix, or of a range of a sparse vector | treated as a sparse array |
| anything else: a tuple, a range, a triangular or `Symmetric` wrapper, a view of some rows, an array of more than two dimensions | the generic broadcast, which visits every element and returns an `Array` |

```jldoctest sparsebroadcast
julia> A .* Diagonal([1, 2, 3])
3×3 SparseMatrixCSC{Int64, Int64} with 3 stored entries:
 1   ⋅  ⋅
 ⋅  -4  ⋅
 ⋅   ⋅  9

julia> typeof(A .* (1:3))
Matrix{Int64} (alias for Array{Int64, 2})
```

Whether a result is sparse depends on the value `f(0, 0, ...)`, so its type is inferred
only when the compiler can evaluate `f` there, as it does for the standard number types.
A broadcast made only of `+`, `-` and `*` is always inferable.

`map` over sparse arrays always returns a sparse array, with every entry stored when
`f(0, 0, ...)` is not zero. It requires all arguments to have the same shape, whereas
`broadcast` expands singleton dimensions, with a sparse vector behaving as a one-column
matrix.

[`broadcast!`](@ref), [`map!`](@ref) and `.=` with a sparse destination overwrite its stored
pattern with that of the result. The destination may also be one of the arguments, as in
`C .= C .+ C'`. One exception: `C .= 0` calls [`fill!`](@ref), which keeps the pattern of `C`
and sets the stored values to zero.

To apply a function to the stored values only, leaving the pattern untouched whatever the
function returns for zero, broadcast over [`nonzeros`](@ref) instead:

```jldoctest sparsebroadcast
julia> C = A .* B;

julia> nonzeros(C) .= nonzeros(C) .+ 9;

julia> C
3×3 SparseMatrixCSC{Int64, Int64} with 2 stored entries:
 10  ⋅  ⋅
  ⋅  ⋅  ⋅
  ⋅  ⋅  0
```

#### [Products](@id man-sparse-products)

The functions of LinearAlgebra have methods for sparse arrays. Products, `dot`, `kron` and
the norms are implemented in this package, and the docstrings of those that behave
differently for sparse arrays are listed under
[Linear algebra](@ref stdlib-sparse-linalg-api). The factorizations, and the solves that use
them, call [SuiteSparse](https://github.com/DrTimothyAldenDavis/SuiteSparse) through
[SuiteSparse.jl](https://github.com/JuliaSparse/SuiteSparse.jl), whose documentation
describes them.

SparseArrays loads SuiteSparse.jl when it is itself loaded, so that the factorizations work
without `using SuiteSparse`. An app compiled with `juliac` bundles the libraries of the
packages in its manifest only: one that factorizes a sparse matrix, or solves with one that
is not triangular for a dense right-hand side, adds SuiteSparse.jl to its project, or the
first such call throws.

The result of [`*`](@ref Base.:*(::SparseArrays.SparseMatrixCSCOrView, ::SparseArrays.SparseMatrixCSCOrView))
follows the other factor:

| Product of a sparse matrix with | Result |
|:--------------------------------|:-------|
| a `Vector` or a `Matrix` | dense |
| a sparse vector | `SparseVector` |
| a sparse matrix | `SparseMatrixCSC` |
| a `Diagonal`, `Bidiagonal`, `Tridiagonal` or `SymTridiagonal` matrix | `SparseMatrixCSC` |

`mul!(y, A, x)` writes the product into `y`, and `mul!(y, A, x, α, β)` computes
`A*x*α + y*β` in place. A sparse destination is supported only for
[scaling by a `Diagonal`](@ref SparseArrays.mul!(::SparseArrays.AbstractSparseMatrixCSC, ::SparseArrays.AbstractSparseMatrixCSC, ::SparseArrays.Diagonal, ::Number, ::Number))
or a number. Products with `A'` and `transpose(A)` do not materialize the transpose when
the other factor is dense or a sparse vector: see
[Lazy `transpose` and `adjoint`](@ref man-sparse-lazy-transpose).

- `dot(x, y)` of sparse or dense vectors and matrices visits the stored entries only, and
  `dot(x, A, y)` computes `x' * A * y` without forming `A * y`.
- [`kron`](@ref kron(::SparseArrays.AbstractSparseMatrixCSC, ::SparseArrays.AbstractSparseMatrixCSC)) of two sparse arrays, or of a sparse array and a dense or `Diagonal`
  matrix, is sparse.

```jldoctest sparselinalg
julia> A = sparse([2.0 1 0; 0 3 1; 1 0 4]); x = [1.0, 2.0, 3.0];

julia> y = similar(x); mul!(y, A, x)
3-element Vector{Float64}:
  4.0
  9.0
 13.0

julia> dot(x, A, x)
61.0
```

#### [Norms and condition numbers](@id man-sparse-norms)

- `norm(A, p)` treats `A` as a vector of its entries, so `norm(A)` is the Frobenius norm.
  [`opnorm(A, p)`](@ref SparseArrays.opnorm(::SparseArrays.AbstractSparseMatrixCSC, ::Real))
  is the operator norm for `p` equal to `1`, `2` or `Inf`; for `p = 2` it is an iterative
  estimate.
- [`cond(A, p)`](@ref SparseArrays.cond(::SparseArrays.AbstractSparseMatrixCSC, ::Real))
  for `p` equal to `1` or `Inf` estimates the norm of the inverse from a factorization. The
  2-norm condition number is not available; use `cond(Array(A))` for a matrix small enough.
- [`inv(A)`](@ref inv(::SparseArrays.AbstractSparseMatrixCSC)) throws, since the inverse
  is usually dense: solve with `A \ B` instead.

```jldoctest sparselinalg
julia> norm(A, 1), opnorm(A, 1), opnorm(A, Inf)
(12.0, 5.0, 5.0)
```

#### [Sparse right-hand sides](@id man-sparse-rhs)

When `A` and `B` are both sparse, `A \ B` returns a sparse solution. So do `B / A`,
`A' \ B`, and solves with a view of `A` or with its triangular, `Symmetric` or `Hermitian`
wrapper. The method depends on the structure of `A`:

* Triangular: substitution, visiting only the entries that the nonzeros of `B` reach.
* Other square, Hermitian or not: [`SparseArrays.sparselu`](@ref), which splits `A` into
  the irreducible blocks of [`btfperm`](@ref) and solves only the blocks that the nonzeros
  of `B` reach, or the solver of `lu` that the
  [project names](@ref man-sparse-default-solver), if it names one.
* Rectangular: the dense solve, stored as sparse.

A factorization from `lu`, `cholesky` or `qr` also returns a sparse solution for a sparse
`B`, from its own solve.

The solution is sparse only when `A` is reducible. When `A` is irreducible, as the matrix
of a connected mesh is, every entry of the solution is stored, and `A \ Matrix(B)` is
faster. To solve with many sparse right-hand sides, factor once with
`F = SparseArrays.sparselu(A)`; each `F \ b` then solves only the blocks that `b` reaches.

```jldoctest
julia> A = sparse([2.0 1 0 0; 1 2 0 0; 0 0 4 0; 0 0 1 5]);

julia> A \ sparsevec([3], [8.0], 4)
4-element SparseVector{Float64, Int64} with 2 stored entries:
  [3]  =  2.0
  [4]  =  -0.4

julia> length(btfperm(A).colblocks) - 1
3
```

#### [Diagonals, triangles and permutations](@id man-sparse-structure)

- `tr(A)` sums the diagonal, and [`diag(A, k)`](@ref SparseArrays.diag(::SparseArrays.SparseMatrixCSCOrView{Tv,Ti}, ::Integer) where {Tv,Ti})
  returns the `k`th diagonal as a `SparseVector` of the entries stored on it.
- `triu(A, k)` and `tril(A, k)` return a new `SparseMatrixCSC` with the stored entries of a
  triangle, stored zeros included. [`triu!`](@ref SparseArrays.triu!(::SparseArrays.AbstractSparseMatrixCSC, ::Integer))
  and [`tril!`](@ref SparseArrays.tril!(::SparseArrays.AbstractSparseMatrixCSC, ::Integer))
  remove the other entries from `A` in place, changing its sparsity pattern.
- [`permute`](@ref) applies a row and a column permutation in one pass.

### [Performance tips](@id man-sparse-performance)

Sparse code is fast when its cost is proportional to the number of stored entries, and the
[CSC layout](@ref man-csc) determines which operations have that property.

#### Iterate over stored entries by column

The stored entries of column `j` are located at the positions [`nzrange(A, j)`](@ref nzrange) of
[`rowvals(A)`](@ref rowvals) and [`nonzeros(A)`](@ref nonzeros). Looping over the columns, and over
that range within each column, visits every stored entry once and in memory order, without
searching. For example, a matrix-vector product can be written as:

```jldoctest perftips
julia> A = sparse([1, 1, 2, 3], [1, 3, 2, 3], [1.0, 2.0, 3.0, 4.0]);

julia> function mymul(A::SparseMatrixCSC, x::Vector)
           y = zeros(promote_type(eltype(A), eltype(x)), size(A, 1))
           rows, vals = rowvals(A), nonzeros(A)
           for j in axes(A, 2), k in nzrange(A, j)
               y[rows[k]] += vals[k] * x[j]
           end
           return y
       end;

julia> mymul(A, [1.0, 10.0, 100.0]) == A * [1.0, 10.0, 100.0]
true
```

The same three accessors work on a [`SparseVector`](@ref), which is treated as a single
column, and on a view of whole columns such as `@view A[:, j]` or `@view A[:, 2:3]`. They
are not defined for a triangular, `Symmetric` or `Hermitian` wrapper; work on its `parent`.
[`getcolptr`](@ref), [`getrowval`](@ref) and [`getnzval`](@ref) return the three storage
vectors of a matrix themselves.

In contrast, scalar indexing `A[i, j]` has to do a binary search of column `j` for row `i`. A
loop over all `(i, j)` of an `m`-by-`n` matrix therefore performs `m * n` searches, however few
entries are stored.

#### Build a matrix from its entries in one call

Storing a value at a position that has no stored entry yet moves all the later entries, so
filling `spzeros(m, n)` one element at a time takes time proportional to `nnz(A)` for each
insertion. `sizehint!` avoids reallocating, but not moving the entries. Instead, collect the
row indices, column indices and values in three vectors and call [`sparse`](@ref) once.
Entries with the same position are added together, or combined with the function passed as
the last argument, as in `sparse(I, J, V, m, n, max)`.

To change many entries of an existing matrix, convert it to that form with
[`findnz`](@ref), work on the three vectors, and rebuild it.

#### Slice columns, not rows

`A[:, j]` copies one contiguous range of the stored entries. `A[i, :]` has to search every column for
row `i`, so its cost grows with the number of columns even when the row is empty. When an algorithm
works row by row, transpose the matrix once and work on the columns of the result. `permutedims(A)`
and `copy(transpose(A))` build the transposed matrix in time proportional to `nnz(A)`.

```jldoctest perftips
julia> At = permutedims(A);

julia> At[:, 1] == A[1, :]
true
```

#### Choose a smaller index type

The index type `Ti` is used for the column pointers and for one row index per stored entry. With `Float64`
values, `Int32` indices reduce the memory per stored entry from 16 to 12 bytes. `Ti` is taken from the
index vectors given to [`sparse`](@ref), can be given to [`spzeros`](@ref), and an existing matrix is
converted with the type constructor. Both dimensions have to be at most `typemax(Ti)`, and the number of
stored entries has to be less than `typemax(Ti)`. Operations between matrices with different
index types promote to the wider one, so use one index type consistently.

```jldoctest perftips
julia> A32 = SparseMatrixCSC{Float64,Int32}(A)
3×3 SparseMatrixCSC{Float64, Int32} with 4 stored entries:
 1.0   ⋅   2.0
  ⋅   3.0   ⋅
  ⋅    ⋅   4.0

julia> spzeros(Float64, Int8, 200, 200)
ERROR: ArgumentError: number of rows (m = 200) does not fit in Ti = Int8
[...]
```

#### [Lazy `transpose` and `adjoint`](@id man-sparse-lazy-transpose)

`transpose(A)` and `A'` do not copy; they return `Transpose` and `Adjoint` wrappers around
`A`. What happens to a wrapper depends on the function:

- Products with dense vectors and matrices (including `mul!`) and with sparse vectors, `\`,
  `==`, and `A'[i, :]`, which is a column slice of `A`, work on the wrapper without
  materializing the transpose.
- Products with another sparse matrix, broadcasting (which includes `+` and `-`), `map`,
  concatenation, `kron` and `findnz` first copy the wrapper into a new `SparseMatrixCSC`,
  in time proportional to `nnz(A)`, on every call.
- Other functions, such as `sum`, `norm` and indexing other than by row, reach generic
  `AbstractMatrix` methods that visit the wrapper element by element.

When a transposed matrix is used more than once, or is passed to code outside the first
group, materialize it with `copy`, or with `sparse` when the argument may or may not be a
wrapper.

```jldoctest perftips
julia> A' * [1.0, 10.0, 100.0]
3-element Vector{Float64}:
   1.0
  30.0
 402.0

julia> copy(A')
3×3 SparseMatrixCSC{Float64, Int64} with 4 stored entries:
 1.0   ⋅    ⋅
  ⋅   3.0   ⋅
 2.0   ⋅   4.0
```

#### Keep results free of stored zeros

Assigning zero to a stored entry, and cancellation in a matrix product, leave explicitly
stored zeros behind. They are harmless for correctness but are visited by every kernel.
[`dropzeros!`](@ref) removes them, [`droptol!`](@ref) removes entries of small magnitude,
and [`fkeep!`](@ref) keeps the entries for which a predicate of `(i, j, v)` is true, all in
place.

```jldoctest perftips
julia> B = copy(A); B[1, 1] = 0; nnz(B)
4

julia> nnz(dropzeros!(B))
3

julia> fkeep!((i, j, v) -> i == j, B)
3×3 SparseMatrixCSC{Float64, Int64} with 2 stored entries:
 ⋅   ⋅    ⋅
 ⋅  3.0   ⋅
 ⋅   ⋅   4.0
```

## [Specialized Sparse Arrays](@id man-sparse-specialized)

### [User-defined element types](@id man-sparse-eltype)

A sparse array can store values of any type `T`. Building one from indices and values,
copying, slicing, concatenating and permuting it, and reading a stored entry call nothing
on the elements. Everything else rests on three things:

- **`zero(T)`** is the value of an entry that is not stored. It is called on the type, not
  on a value, by whatever has to produce such an entry: indexing, `setindex!`,
  `Matrix(A)`, a product with a dense array or a sparse vector, `A + B`, `map`,
  broadcasting and the reductions.
- **`iszero(x)`** decides whether a value has to be stored. [`sparse`](@ref) of a dense
  array, [`dropzeros!`](@ref), `A + B`, `map` and broadcasting call it. It falls back to
  `x == zero(x)`.
- **The arithmetic of the operation itself**: `+` and `*` for a product, `isless` for
  `maximum`, `minimum` and `sort`, and so on. `sum` adds the `n` entries that are not
  stored in one step, as `zero(T) * n`, so it also needs the product of an element with an
  integer.

The sparse kernels skip the entries that are not stored, so they assume that `zero(T)`
behaves as a zero: `x + zero(T) == x`, and a product with `zero(T)` is zero. A type that
defines `zero`, `+` and `*` is enough for most of the package, and every `Number`
qualifies. For other element types:

- Multiplying two sparse matrices needs only `*` and `+`, not `zero(T)`. So a matrix of
  elements that have no `zero(T)`, such as `Matrix{Float64}`, can be stored and multiplied
  by another, but not indexed at an entry that is not stored.
- `c * A`, `A * c` and `A / c` are defined for a scalar `c` that is a `Number`. For any
  other element type, use `map` or broadcasting.
- The sparse factorizations work in real and complex floating
  point. A matrix of integers or rationals is converted to `Float64` first. So `\`, `det`
  and `logabsdet` of a matrix of rationals return floating point unless it is triangular,
  where those of a dense square matrix of rationals are exact. A matrix of another element
  type, such as `BigFloat`, is factorized in its own arithmetic: `lu`, and `\` with a square
  one, by `SparseArrays.sparselu`, and `qr`, `lq`, `cholesky` and `bunchkaufman` by
  LinearAlgebra's dense factorizations of a dense copy, which they return, as with
  [`SparseArrays.DenseSolver`](@ref).

### [Sparse arrays with a fixed pattern](@id man-sparse-fixed)

!!! warning "Experimental"
    `fixed`, `FixedSparseCSC` and `FixedSparseVector` are experimental and not exported.

Writing into a `SparseMatrixCSC` can change which entries it stores. `W .= M .- γ .* J`
drops an entry of `W` wherever the difference is zero, and `W[i, j] = v` inserts one. Code
that has derived something from the pattern of `W`, such as a symbolic factorization or
the positions of its entries in `nonzeros(W)`, is then silently out of date.

A fixed sparse array rules that out. It is a **destination whose sparsity pattern never
changes**: the stored values can be overwritten, and no entry can be added or removed.
[`SparseArrays.fixed`](@ref) makes one, with the arguments of [`sparse`](@ref) or from a
sparse array, which it copies. Three rules describe everything a fixed array does; the
[`SparseArrays.FixedSparseCSC`](@ref) docstring lists the functions each one covers.

**A write lands inside the pattern or throws.** A write, such as `W .= ...`, `copyto!`,
`mul!` or `W[i, j] = v`, stores a value at each stored entry, a zero included, and leaves
the pattern alone. What is written need not fill the pattern: the stored entries it leaves
out become zero. A write that needs an entry where the pattern has none throws an
`ArgumentError`, and the kernels of this package check for that before they change any
value. Writing through `nonzeros(W)` is always allowed.

```jldoctest fixedpattern
julia> J = sparse([1.0 2 0; 0 3 0; 4 0 5]); M = sparse(1.0I, 3, 3);

julia> nnz(M .- J)   # the entry at (1, 1) cancels and is not stored
4

julia> W = SparseArrays.fixed(M + J);

julia> W .= M .- J
3×3 SparseArrays.FixedSparseCSC{Float64, Int64} with 5 stored entries:
  0.0  -2.0    ⋅
   ⋅   -2.0    ⋅
 -4.0    ⋅   -4.0

julia> W[1, 3] = 1.0
ERROR: ArgumentError: cannot store a new entry at (1, 3) in a FixedSparseCSC, its sparsity pattern is read-only
[...]
```

**A function that exists to change the pattern throws.** [`dropzeros!`](@ref),
[`droptol!`](@ref), [`fkeep!`](@ref), `tril!`, `sort!`, `permute!` and the like refuse a
fixed array as the argument they change. Their out-of-place forms work, because of the next
rule.

```jldoctest fixedpattern
julia> dropzeros!(W)
ERROR: ArgumentError: cannot `dropzeros!` a FixedSparseCSC: it would change the sparsity pattern, which is read-only; apply it to a writable copy, `SparseMatrixCSC(A)`
[...]
```

**Reading a fixed array gives an ordinary result.** As an operand, a fixed array behaves
as the `SparseMatrixCSC` or `SparseVector` with the same entries, and what comes back is
what that array would give. Being fixed is a property of one array, not of its values, so
it does not carry over to indexing, arithmetic, broadcasting, concatenation or `similar`.
Only `copy(W)` is fixed, and shares the pattern of `W`; `SparseArrays.fixed(A)` fixes any
other result, and `SparseMatrixCSC(W)` gives a writable copy.

```jldoctest fixedpattern
julia> typeof(2W), typeof(similar(W))
(SparseMatrixCSC{Float64, Int64}, SparseMatrixCSC{Float64, Int64})

julia> V = copy(W); rowvals(V) === rowvals(W)
true
```

The factorizations accept a fixed matrix, which is what makes reusing a symbolic
factorization safe: see "Reusing a factorization" on the Sparse Linear Solvers page.

### [Adding a solver](@id man-sparse-solvers)

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.

`lu`, `cholesky`, `ldlt`, `qr` and `bunchkaufman` of a sparse matrix take the solver that
computes the factorization as the keyword `alg`. Without it, they use the default solver for
the element and index type of the matrix. `lu` and `qr` of a `Symmetric` or `Hermitian`
matrix hand that wrapper to a solver that takes it, so that the solver can make use of the
symmetry, and the full matrix to any other.

A package provides a solver with a type and two methods. The type is a subtype of
[`SparseArrays.SparseSolver`](@ref). [`SparseArrays.sparse_matrixtype`](@ref) says which
matrices the solver takes, and in which element and index types, and
[`SparseArrays.sparse_factorize`](@ref) factorizes one. SparseArrays does the rest: it turns
a view, an adjoint, a `Symmetric` or `Hermitian` wrapper or a matrix of another element type
into the matrix that the solver asked for, and throws when the solver takes none. The
keywords of the call are the options of one factorization, and reach `sparse_factorize`;
fields of the solver carry options to every call that it is passed to, where the caller
cannot give the solver's keywords. This solver computes the LU factorization of a small
sparse matrix as a dense one:

```jldoctest solver
julia> struct SmallSolver <: SparseArrays.SparseSolver end

julia> SparseArrays.sparse_matrixtype(::typeof(lu), ::SmallSolver,
               ::Type{<:SparseMatrixCSC{<:Real,Ti}}) where {Ti} = SparseMatrixCSC{Float64,Ti}

julia> SparseArrays.sparse_factorize(::typeof(lu), ::SmallSolver, A; kws...) =
               lu(Matrix(A); kws...)

julia> A = sparse([2 1 0; 0 3 1; 1 0 4]);

julia> F = lu(A; alg = SmallSolver()); typeof(F)
LU{Float64, Matrix{Float64}, Vector{Int64}}

julia> F \ [3, 4, 5]
3-element Vector{Float64}:
 1.0
 1.0
 1.0
```

The factorization can be of any type. For the functions that use one, give it methods of
`\`, `ldiv!`, `size` and `issuccess`. The factorization can instead subtype
[`SparseArrays.SparseFactorization`](@ref) and define one method,
[`SparseArrays.sparse_ldiv!`](@ref), which solves with a dense right-hand side of its own
element type, for a square or a rectangular matrix. SparseArrays gives it `ldiv!`, `\` and
`/`, also for its adjoint and transpose and for a sparse right-hand side, which has a sparse
solution, and for a square matrix `ldiv!` and `rdiv!` in place. One whose `sparse_ldiv!`
takes arrays of any element type declares it with [`SparseArrays.sparse_ldiv_widens`](@ref),
and then solves for a right-hand side of a wider element type, such as `BigFloat`, in that
type and without a copy of its factors. To refactorize a
matrix with the same pattern, it defines [`SparseArrays.sparse_refactorize!`](@ref), which
`lu!(F, A)`, `cholesky!(F, A)` and `ldlt!(F, A)` call for any form of sparse matrix `A`. For
determinants, it defines [`SparseArrays.sparse_logabsdet`](@ref), and
[`SparseArrays.sparse_det`](@ref) where it computes the determinant otherwise than from its
logarithm: SparseArrays gives `det`, `logdet` and `logabsdet` of the factorization, its
adjoint and its transpose, and `issuccess` of the adjoint and transpose. A factorization
that reveals the rank, such as that of `qr`, defines [`SparseArrays.sparse_rank`](@ref),
which gives `rank` of the factorization, its adjoint and its transpose, and `rank` of a
sparse matrix. One with the solver's own estimate of the reciprocal condition number defines
[`SparseArrays.sparse_rcond`](@ref), which gives [`SparseArrays.rcond`](@ref). A `cholesky`
factorization defines `LinearAlgebra.isposdef`, as `Cholesky` and `CHOLMOD.Factor` do,
which `isposdef` of a sparse matrix calls. A factorization that solves with scratch space
defines [`SparseArrays.sparse_workspace`](@ref), and its `sparse_ldiv!` takes that space as
the keyword `workspace`: `ldiv!(x, F, b; workspace)` and `rdiv!(B, F; workspace)` with
`workspace = SparseArrays.sparse_workspace(F)` then solve without allocating. To update the
factorization of a Hermitian matrix by a low-rank modification, it defines
[`SparseArrays.sparse_lowrankupdate!`](@ref), [`SparseArrays.sparse_lowrankdowndate!`](@ref)
and `copy`: SparseArrays gives `lowrankupdate!`, `lowrankdowndate!`, `lowrankupdate` and
`lowrankdowndate`, with any vector or matrix. A QR factorization returns its `Q` as a
[`SparseArrays.SparseQ`](@ref), and that of its adjoint, the LQ factorization, too. It
defines [`SparseArrays.sparse_qmul!`](@ref), which multiplies a dense operand of its element
type by `Q` or `Q'` from the left: SparseArrays gives every product with `Q` and `Q'`, and
`Matrix(Q)`. One that can also apply `Q` to the rows of an operand in place defines
[`SparseArrays.sparse_rmulq!`](@ref), which products from the right then call instead of
`sparse_qmul!` on a transposed copy, and for `det(Q)` [`SparseArrays.sparse_qdet`](@ref).

The keywords of the call, without `alg`, go to the solver, which may take any. Solvers give
the ones they share the same meaning: `check`, and for `lu` `allowsingular`, as for dense
`lu`; `q` for a column order given to `lu`, and `perm` for the order given to `cholesky` and
`ldlt`; and `reuse_symbolic` for a refactorization. A solver throws an `ArgumentError` that
names the keywords it takes for one that it does not take, with
[`SparseArrays.throw_solver_keywords`](@ref), and for a value that it does not
support. [`SparseArrays.sparse_factorize`](@ref) and
[`SparseArrays.sparse_refactorize!`](@ref) list them.

SparseArrays takes no lock around a solve, so several tasks can solve with one factorization
at once: a solve only reads the factorization, and keeps its scratch space in the call or in
a workspace passed as a keyword. A refactorization writes the factorization, and neither
SparseArrays nor a user runs one while another task uses it. A solve writes its workspace,
so each task makes its own with `sparse_workspace`: tasks that share one get wrong results,
without an error.

`\`, `factorize`, `det`, `logdet` and `logabsdet` of a sparse matrix choose the factorization
from its structure, and compute it with the default solver: a Hermitian matrix of
floating-point numbers takes `cholesky`, and the LU factorization if it is not positive
definite, and a square matrix that is not triangular takes `lu`. They call more on these
factorizations than a solve, such as `issuccess`, `logabsdet` and `ldlt!`, which the
docstring of [`SparseArrays.sparse_solver_default`](@ref) lists. Loading a package must not
change these results, nor that of `lu(A)`, for a matrix of types it does not define: it adds
a method to [`SparseArrays.sparse_solver_default`](@ref) only for an element type of its
own, such as a number type, and none to these functions for a sparse matrix.

SparseArrays ships tests of what this section asks of a solver, which a package runs on its
own solver from its test suite. `test_solver` builds small matrices of the element and index
types given, factorizes them with the solver, and tests the factorization, each hook that it
defines, and, with `default = true`, what a default solver's factorizations support:

```julia
using SparseArrays, LinearAlgebra, Test
include(joinpath(pkgdir(SparseArrays), "test", "SolverInterfaceTests.jl"))
using .SolverInterfaceTests

test_solver(MySolver(), lu)
test_solver(MySolver(), cholesky; eltype = ComplexF64, indtype = Int32, default = true)
```

#### [Choosing a project's default solver](@id man-sparse-default-solver)

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.

A project chooses the default solver of `lu`, `cholesky`, `ldlt`, `qr` or `bunchkaufman`
with a preference of SparseArrays: the name of a solver type, with its package, which is
constructed with no arguments. This project computes `lu` with
[`SparseArrays.GenericSparseLU`](@ref):

```toml
[deps]
SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"

[preferences.SparseArrays]
lu = "SparseArrays.GenericSparseLU"
```

The preferences can also go in a `LocalPreferences.toml` next to the `Project.toml`, under
`[SparseArrays]`. Julia reads them only for a package that the project lists, so a project
that does not depend on SparseArrays directly lists it under `[extras]`. SparseArrays reads
them as it is precompiled, so changing one compiles it, and the packages that use it, again.

The project's solver comes before the default ones, for the matrices it takes; any other
matrix keeps its default solver. Every function that takes a default solver takes it:
`lu(A)` and the other factorizations without `alg`, and `\`, `factorize`, `lq`, `det`,
`logdet`, `logabsdet`, `isposdef`, `rank` and `cond`, which call them. With a sparse
right-hand side, `\` factorizes a square matrix with the project's solver of `lu` instead of
`sparselu`. Some of these ask for a failed factorization instead of an error, with
`check = false`, as `\` and `factorize` do of the `cholesky` that they try first for a
Hermitian matrix. A solver that a project names for `lu` or `cholesky` therefore supports
`check = false`, and these functions throw its `ArgumentError` if it does not. They call more
on its factorizations than a solve, which the docstring of
[`SparseArrays.sparse_solver_default`](@ref) lists.

A solver of another package, such as `"Package.Type"` or `"Package.Module.Type"`, is looked
up among the loaded packages when it is first used, and the factorization throws if its
package is not loaded: loading a package still changes no default. As its type is not known
when SparseArrays is compiled, `lu(A)` is then not inferred. A preference that SparseArrays
does not have is a warning as it is precompiled, and one that names no solver an error.

#### [Adding an ordering](@id man-sparse-orderings)

!!! warning "Experimental"
    The interface for orderings is new in Julia 1.15 and may still change.

Sparse solvers written in Julia order the columns of a matrix to reduce the fill of its
factors: [`SparseArrays.sparselu`](@ref) orders each of its diagonal blocks. A package
provides an ordering with a type and a method of [`SparseArrays.ordering_permute!`](@ref),
which orders a pattern. The type subtypes [`SparseArrays.SymmetricOrdering`](@ref) for an
ordering of a square pattern `B` that orders `B + Bᵀ`, for pivots on the diagonal: it is given
the pattern of `B`, which need not be symmetric, and forms `B + Bᵀ` itself where it needs to.
Or it subtypes [`SparseArrays.ColumnOrdering`](@ref) for an ordering of the columns for any row
pivoting, which a solver can also ask to order a rectangular pattern; for that the interface
pads the pattern to a square one, unless the package orders it directly.

A solver that takes an ordering from its caller takes it as the keyword `ordering`, as
`sparselu` and `lu` with `alg = SparseArrays.GenericSparseLU()` do. This ordering takes the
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

A solver takes the orderings that [`SparseArrays.default_ordering`](@ref) gives, AMD and
COLAMD once SuiteSparse.jl is loaded, when its caller names none; for `sparselu` that is the
default `ordering = :auto`, and the values `:amd` and `:colamd`.

```@meta
DocTestSetup = nothing
```

## [SparseArrays API](@id stdlib-sparse-arrays)

```@docs
SparseArrays
```

### Types

```@docs
SparseArrays.AbstractSparseArray
SparseArrays.AbstractSparseVector
SparseArrays.AbstractSparseMatrix
SparseArrays.AbstractSparseMatrixCSC
SparseArrays.SparseVector
SparseArrays.SparseMatrixCSC
```

### Constructors

```@docs
SparseArrays.sparse
SparseArrays.sparse!
SparseArrays.sparsevec
SparseArrays.spzeros
SparseArrays.spzeros!
SparseArrays.spdiagm
SparseArrays.blockdiag
SparseArrays.sprand
SparseArrays.sprandn
Base.similar(::SparseArrays.AbstractSparseMatrixCSC, ::Type)
```

### Stored entries

```@docs
SparseArrays.issparse
SparseArrays.nnz
SparseArrays.findnz
SparseArrays.nonzeros
SparseArrays.rowvals
SparseArrays.nzrange
SparseArrays.getcolptr
SparseArrays.getrowval
SparseArrays.getnzval
SparseArrays.indtype
```

### Removing stored entries

```@docs
SparseArrays.dropzeros
SparseArrays.dropzeros!
SparseArrays.droptol!
SparseArrays.fkeep!
```

### Permuting, transposing and sorting

```@docs
SparseArrays.permute
Base.permute!(::SparseArrays.AbstractSparseMatrixCSC{Tv,Ti}, ::SparseArrays.AbstractSparseMatrixCSC{Tv,Ti}, ::AbstractVector{<:Integer}, ::AbstractVector{<:Integer}) where {Tv,Ti}
SparseArrays.btfperm
SparseArrays.BTFPermutation
SparseArrays.sprank
SparseArrays.ftranspose!
SparseArrays.transpose!(::SparseArrays.AbstractSparseMatrixCSC{Tv,Ti}, ::SparseArrays.AbstractSparseMatrixCSC{Tv,Ti}) where {Tv,Ti}
SparseArrays.adjoint!(::SparseArrays.AbstractSparseMatrixCSC{Tv,Ti}, ::SparseArrays.AbstractSparseMatrixCSC{Tv,Ti}) where {Tv,Ti}
Base.sort!(::SparseArrays.AbstractSparseMatrixCSC)
Base.sort(::SparseArrays.AbstractSparseMatrixCSC)
Base.sortslices(::SparseArrays.AbstractSparseMatrixCSC)
Base.sortslices(::SparseArrays.AbstractCompressedVector)
Base.sort!(::Union{SparseArrays.AbstractCompressedVector, SparseArrays.SparseColumnView})
```

### Concatenation

```@docs
SparseArrays.sparse_hcat
SparseArrays.sparse_vcat
SparseArrays.sparse_hvcat
```

### Fixed pattern (experimental)

```@docs
SparseArrays.fixed
SparseArrays.FixedSparseCSC
SparseArrays.FixedSparseVector
```

### Solvers (experimental)

```@docs
SparseArrays.SparseSolver
SparseArrays.sparse_matrixtype
SparseArrays.sparse_factorize
SparseArrays.throw_solver_keywords
SparseArrays.sparse_solver_default
SparseArrays.SparseFactorization
SparseArrays.sparse_ldiv!
SparseArrays.sparse_ldiv
SparseArrays.sparse_ldiv_widens
SparseArrays.sparse_refactorize!
SparseArrays.sparse_logabsdet
SparseArrays.sparse_det
SparseArrays.sparse_rank
SparseArrays.sparse_rcond
SparseArrays.rcond
SparseArrays.sparse_workspace
SparseArrays.sparse_lowrankupdate!
SparseArrays.sparse_lowrankdowndate!
SparseArrays.SparseQ
SparseArrays.sparse_qmul!
SparseArrays.sparse_rmulq!
SparseArrays.sparse_qdet
SparseArrays.GenericSparseLU
SparseArrays.DenseSolver
SparseArrays.SparseOrdering
SparseArrays.SymmetricOrdering
SparseArrays.ColumnOrdering
SparseArrays.ordering_permute!
SparseArrays.default_ordering
```

### [Linear algebra](@id stdlib-sparse-linalg-api)

```@docs
Base.:*(::SparseArrays.SparseMatrixCSCOrView, ::SparseArrays.SparseMatrixCSCOrView)
SparseArrays.mul!(::SparseArrays.AbstractSparseMatrixCSC, ::SparseArrays.AbstractSparseMatrixCSC, ::SparseArrays.Diagonal, ::Number, ::Number)
Base.kron(::SparseArrays.AbstractSparseMatrixCSC, ::SparseArrays.AbstractSparseMatrixCSC)
Base.kron!(::SparseArrays.SparseMatrixCSC, ::SparseArrays.AbstractSparseMatrixCSC, ::SparseArrays.AbstractSparseMatrixCSC)
SparseArrays.diag(::SparseArrays.SparseMatrixCSCOrView{Tv,Ti}, ::Integer) where {Tv,Ti}
SparseArrays.tril!(::SparseArrays.AbstractSparseMatrixCSC, ::Integer)
SparseArrays.triu!(::SparseArrays.AbstractSparseMatrixCSC, ::Integer)
SparseArrays.opnorm(::SparseArrays.AbstractSparseMatrixCSC, ::Real)
SparseArrays.cond(::SparseArrays.AbstractSparseMatrixCSC, ::Real)
SparseArrays.rank(::SparseArrays.AbstractSparseMatrixCSC)
SparseArrays.lq(::SparseArrays.SparseMatrixCSC)
Base.inv(::SparseArrays.AbstractSparseMatrixCSC)
SparseArrays.sparselu
SparseArrays.SparseLU
```

## Noteworthy External Sparse Packages

Other Julia packages provide further sparse formats and operations:

1. [SuiteSparseGraphBLAS.jl](https://github.com/JuliaSparse/SuiteSparseGraphBLAS.jl) is a wrapper over the fast, multithreaded SuiteSparse:GraphBLAS C library.

2. [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl) exposes the [CUSPARSE](https://docs.nvidia.com/cuda/cusparse/index.html) library for GPU sparse matrix operations.

3. [SparseMatricesCSR.jl](https://github.com/gridap/SparseMatricesCSR.jl) provides a Julia native implementation of the Compressed Sparse Rows (CSR) format.

4. [MKLSparse.jl](https://github.com/JuliaSparse/MKLSparse.jl) accelerates SparseArrays sparse-dense matrix operations using Intel's MKL library.

5. [SparseArrayKit.jl](https://github.com/Jutho/SparseArrayKit.jl) provides multidimensional sparse arrays.

6. [LuxurySparse.jl](https://github.com/QuantumBFS/LuxurySparse.jl) provides static sparse array formats, as well as a coordinate format.

7. [ExtendableSparse.jl](https://github.com/j-fu/ExtendableSparse.jl) enables fast insertion into sparse matrices using a lazy approach to new stored indices.

8. [Finch.jl](https://github.com/willow-ahrens/Finch.jl) supports extensive multidimensional sparse array formats and operations through a mini tensor language and compiler, all in native Julia. Support for COO, CSF, CSR, CSC and more, as well as operations like broadcast, reduce, etc. and custom operations.

External packages providing sparse direct solvers:
1. [SuiteSparse.jl](https://github.com/JuliaSparse/SuiteSparse.jl) wraps CHOLMOD, UMFPACK and SPQR, which give the sparse `lu`, `cholesky`, `ldlt` and `qr`.
2. [KLU.jl](https://github.com/JuliaSparse/KLU.jl)
3. [Pardiso.jl](https://github.com/JuliaSparse/Pardiso.jl/)

External packages providing solvers for iterative solution of eigensystems and singular value decompositions:
1. [ArnoldiMethod.jl](https://github.com/JuliaLinearAlgebra/ArnoldiMethod.jl)
2. [KrylovKit](https://github.com/Jutho/KrylovKit.jl)
3. [Arpack.jl](https://github.com/JuliaLinearAlgebra/Arpack.jl)

External packages for working with graphs:
1. [Graphs.jl](https://github.com/JuliaGraphs/Graphs.jl)
