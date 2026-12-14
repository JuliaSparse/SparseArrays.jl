# SparseArrays

| **Documentation**                                                 | **Build Status**                                                                                |
|:-----------------------------------------------------------------:|:-----------------------------------------------------------------------------------------------:|
|  [![][docs-img]][docs-url] | [![][ci-img]][ci-url] [![][codecov-img]][codecov-url] |

[docs-img]: https://img.shields.io/badge/docs-blue.svg
[docs-url]: https://sparsearrays.juliasparse.org/dev/

[ci-img]: https://github.com/JuliaSparse/SparseArrays.jl/actions/workflows/ci.yml/badge.svg?branch=main
[ci-url]: https://github.com/JuliaSparse/SparseArrays.jl/actions/workflows/ci.yml?query=branch%3Amain

[codecov-img]: https://codecov.io/gh/JuliaSparse/sparsearrays.jl/branch/main/graph/badge.svg
[codecov-url]: https://codecov.io/gh/JuliaSparse/sparsearrays.jl

SparseArrays.jl provides functionality for working with sparse arrays in Julia.

This package ships as part of the Julia stdlib, so its version is tied to the Julia
version: each Julia release bundles a fixed copy, and it cannot be upgraded separately.

```julia
using SparseArrays, LinearAlgebra

A = sparse([1, 2, 3, 3], [1, 2, 1, 3], [4.0, 5.0, 1.0, 6.0])  # rows, columns, values
A[3, 1]          # 1.0
nnz(A)           # 4 stored entries
x = A \ ones(3)  # sparse direct solve
```

## Contributing

Development happens against Julia nightly. To run the tests:

```sh
julia +nightly --project -e 'using Pkg; Pkg.test()'
```

That runs the standard mode, which is also what Julia's own CI runs. The comprehensive
mode adds the tests guarded with `COMPREHENSIVE` and `test/issues.jl`. Run it before a
pull request that touches a kernel, since only the coverage job in CI runs it:

```sh
julia +nightly --project -e 'using Pkg; Pkg.test(test_args=["--comprehensive"])'
```

To run just the standalone regressions, use `test_args=["issues"]`, and `!issues`
excludes them.

[AGENTS.md](AGENTS.md) has the conventions this repository follows, the commands for
running a single test file, the whitespace check and the doctests, and links to the
skills in [`.agents/skills`](.agents/skills), which cover particular tasks such as
writing tests or opening a pull request. The SuiteSparse solvers (CHOLMOD, UMFPACK, SPQR)
and orderings (AMD, COLAMD) are developed in
[SuiteSparse.jl](https://github.com/JuliaSparse/SuiteSparse.jl).
