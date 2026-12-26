# This file is a part of Julia. License is MIT: https://julialang.org/license

# Pure-Julia supernodal sparse LU with threshold partial pivoting: the left-looking
# supernodal factorization of Demmel, Eisenstat, Gilbert, Li and Liu (SIMAX 20(3), 1999),
# processed in panels. A square matrix with a nearly symmetric pattern or a strong diagonal
# takes the symmetric strategy: the maximum-weight matching and scaling that Schenk and
# Gärtner (FGCS 20(3), 2004) apply before a factorization, an AMD ordering of A + Aᵀ, and
# panels from its supernodes. Any other matrix takes the unsymmetric one: a COLAMD ordering of A and panels
# from its column elimination tree.
#
# The matching, the symmetric pattern and the elimination tree, postorder and supernode
# amalgamation of the analysis are ported from LinearSolve.jl's `src/SupernodalLU` (MIT,
# Copyright (c) 2021 SciML and contributors). The AMD and COLAMD orderings are the default
# ones of the ordering interface in `sparselu.jl`, which SuiteSparse.jl gives; without them
# the columns keep their natural order.
#
# The factorization is a `SparseFactorization` of the solver interface in `solvers.jl`,
# which gives it `\`, `/`, `ldiv!` and `rdiv!` from `sparse_ldiv!`, `lu!` from
# `sparse_refactorize!`, and its determinants from `sparse_det` and `sparse_logabsdet`.

module Supernodal

using LinearAlgebra
using LinearAlgebra: SingularException
using ..SparseArrays: SparseArrays, SparseMatrixCSC, AbstractSparseMatrixCSC, getcolptr,
    rowvals, nonzeros, nnz, SparseSolver, SparseFactorization, SymmetricOrdering,
    ColumnOrdering, default_ordering, ordering_permute!, _maxmatching
import ..SparseArrays: sparse_matrixtype, sparse_factorize, sparse_ldiv!,
    sparse_refactorize!, sparse_det, sparse_logabsdet, sparse_workspace, sparse_ldiv_widens,
    throw_solver_keywords

include("ordering.jl")
include("symbolic.jl")
include("matching.jl")
include("numeric.jl")
include("solve.jl")
include("factorization.jl")

end # module
