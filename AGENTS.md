# AGENTS.md

Guidance for agents and other contributors to SparseArrays.jl. Follow it unless a
maintainer says otherwise.

SparseArrays is a Julia stdlib: `SparseMatrixCSC`, `SparseVector`, sparse broadcast and
linear algebra, and the sparse solves written in Julia. The SuiteSparse solvers (CHOLMOD,
UMFPACK, SPQR) and orderings (AMD, COLAMD) are in JuliaSparse/SuiteSparse.jl.

## Skills

Procedures for particular tasks live in skills. Read the one that fits before you start:

- [`pull-request`](.agents/skills/pull-request/SKILL.md): branch, title and body of a
  pull request, and the measurements it shows.
- [`write-tests`](.agents/skills/write-tests/SKILL.md): adding, changing or reorganizing
  a test. The repository's suites and helpers are in the Tests section below.
- [`restructure-code`](.agents/skills/restructure-code/SKILL.md): whether and how to
  restructure code: moves within and between files, renames, merged kernels, operand
  normalization, each step proven behaviour-neutral.
- [`manual-page`](.agents/skills/manual-page/SKILL.md): `docs/src/index.md`, which is
  `SparseArrays.md` in Julia's manual, `docs/src/devdocs.md`, the page for the authors of
  solvers and orderings, and the docstrings they list.
- [`fixed-pattern`](.agents/skills/fixed-pattern/SKILL.md): `FixedSparseCSC` and
  `FixedSparseVector`. The helpers are `_checkpatternwritable`, `_is_fixed` and
  `_writablecopy`, in `src/fixed.jl`.
- [`test-time`](.agents/skills/test-time/SKILL.md): measuring test time and cutting a
  test grid.
- [`release-history`](.agents/skills/release-history/SKILL.md): `HISTORY.md`, a high-level
  record of what each release changes for users.
- [`backport`](.agents/skills/backport/SKILL.md): a backport PR from the branch
  `backports-release-1.x` into `release-1.x`, for the PRs labelled `backport 1.x`. Each
  PR is cherry-picked with `-x` and then loses its label. Unlike other PRs, the backport
  PR is merged with a merge commit, so each pick stays one commit on the release branch.

## Being a stdlib

- Develop and test on `julia +nightly`; the `julia` compat tracks the next release. No
  `@static if VERSION` branches: an older Julia gets a backport.
- LinearAlgebra is pinned in lockstep. No version-sniffing shims for its internals; a
  change to a hook shared with it needs a paired PR there.
- Base runs these tests serially, without ParallelTestRunner, with `--depwarn=error`, and
  a flaky test fails the version bump. Keep `test/runtests.jl`'s serial fallback, and
  keep test time down.
- The code must stay trimmable (`juliac --trim=safe`, checked by the `trim` CI job).
- No new dependencies. Package load is measured in sysimage invalidations: do not define
  methods that Base or LinearAlgebra already provide generically.
- Every source and test file starts with the Julia MIT license banner.

## SuiteSparse

SparseArrays neither calls nor wraps SuiteSparse; JuliaSparse/SuiteSparse.jl does. Its
solvers give the sparse `lu`, `cholesky`, `ldlt` and `qr` of the eltypes they take through
the solver interface of `solvers.jl`, like any other package's, and the AMD and COLAMD
orderings of `sparselu` through the ordering interface of `sparselu.jl`; it uses only public
names of SparseArrays. Change either interface only with a paired PR there. Raise
`sparse_solver_interface()` by one, in the PR that makes the change, when a package written
for the interface as it was can stop working (a name removed or renamed, a method called
with other arguments or expected to return something else, a guarantee to a method
withdrawn), and only once Julia ships a SuiteSparse.jl that states both versions; an
addition that has a fallback leaves it. SuiteSparse.jl uses SparseArrays, so
SparseArrays cannot depend on it: `src/suitesparse.jl` loads it once SparseArrays is
loaded, as Julia loads an extension. SuiteSparse.jl owns `UMFPACK`, `CHOLMOD`, `SPQR` and
`LibSuiteSparse`, and its `__init__` assigns them to the globals SparseArrays declares for
compatibility; those are not constants, so new code uses
`SuiteSparse.CHOLMOD`. SparseArrays loads it also while a `juliac` app is compiled, which
bundles the libraries of the packages in its manifest only, so an app that calls the solvers
adds SuiteSparse.jl to its project. If it cannot be loaded,
`lu` and `\` of a square matrix take `sparselu`, whose blocks the minimum degree orderings
of `minimumdegree.jl` order.

The tests here must pass whether or not SuiteSparse.jl is loaded. A test of a sparse `lu`,
`qr`, `cholesky`, `ldlt` or `factorize` of a floating-point, integer or rational eltype, of
a solve with such a matrix that is square and not triangular and a dense right-hand side,
or that is rectangular, or of the AMD and COLAMD orderings, goes in SuiteSparse.jl. A
sparse right-hand side takes the dense route for a rectangular matrix, one that stores an
Inf or a NaN, and an abstract eltype. `.ci/check-suitesparse-usage.jl` enforces this, but
cannot see a factorization of a sparse variable.

## Layout

Files in `src/` and `test/` are named by area. `sparsevector.jl` holds everything for
vectors except products (`matmul.jl`), solves (`solve.jl`) and concatenation
(`concatenation.jl`); `matmul.jl` also holds the division by a number or a `Diagonal`,
which scales like a product; `solve.jl` holds `\`, `/`, `ldiv!` with triangles,
`factorize` and the choice of eltype and solver for sparse `lu`, and reaches the solvers
of SuiteSparse.jl only through the generic functions; `solvers.jl` holds the interface that
solvers plug into and the methods of `cholesky`, `ldlt` and `qr`; `btfperm.jl` holds the block triangular form, and
`sparselu.jl` the factorization and solves written in Julia: `sparselu`, the triangular
solve and LU behind `\` with a sparse right-hand side, and `lu` of an eltype that no solver
takes; `minimumdegree.jl` holds the minimum degree orderings, the default ones where
SuiteSparse.jl gives none;
`symbolic.jl` holds the symbolic analysis that the factorizations written in Julia
share: elimination trees, column counts, symmetric patterns and the fill-reducing order of
a whole matrix; `sparsecholesky.jl` and `sparsebunchkaufman.jl` hold the factorizations of
`ldlt` and of `bunchkaufman` written in Julia, each with its solver and its factorization
type;
`linalg.jl` holds `dot`, `kron`, norms and the LinearAlgebra wrappers; the shared dispatch
aliases live in `SparseArrays.jl`.

## Commands

```sh
julia +nightly --project -e 'using Pkg; Pkg.test(test_args=["fixed"])'   # one suite; omit test_args for all
julia +nightly --project -e 'using Pkg; Pkg.test(test_args=["--comprehensive"])'
julia +nightly --project -e 'using Test, LinearAlgebra, SparseArrays; include("test/fixed.jl")'
julia +nightly --project -e 'using Pkg; Pkg.test(test_args=["ambiguous", "aqua"])'   # run only when named
julia +nightly --project=docs -e 'using Pkg; Pkg.instantiate(); include("docs/make.jl")'
julia .ci/check-whitespace.jl
julia .ci/check-suitesparse-usage.jl
julia +nightly --project=docs .ci/check-manual-docstrings.jl docs/missing-from-manual.txt
```

To run the serial fallback that Julia's CI uses, and to measure one suite (the first
line, with `JULIA_OBJCACHE=0`, gives the figure that matters):

```sh
JULIA_OBJCACHE=0 JULIA_LOAD_PATH="@:@stdlib" julia +nightly --project --startup-file=no test/runtests.jl
JULIA_OBJCACHE=0 julia +nightly --project --startup-file=no --threads=1 --check-bounds=yes .ci/measure-tests.jl higherorderfns --verbose
```

The trimmed app is built by the `trim` job in `.github/workflows/ci.yml`. Comprehensive
mode runs only in the coverage CI job.

## Architecture

The target for new and restructured code. Older code moves toward it in its own
restructuring PRs, not as part of an unrelated change.

Where code lives:

- **One home per function.** A function lives in the file for its area, together with
  its relatives: the in-place and out-of-place forms, the vector and matrix methods, and
  the methods on views and on adjoint and transpose wrappers.
- **One layout per file.** A file opens as `matmul.jl` does: what it holds, the names of
  its kernels and what they mean, and `# Sections, in order:` with a line `# - Title` for
  each, in dispatch order. Each section begins with `# ---- Title ----`. The files of the
  factorizations have one order: the factorization, the solver, its analysis and orderings,
  the numeric factorization, refactorization, products with `Q`, solves, determinant. The
  test suites of the factorizations are laid out in the same way.
- **One loop per algorithm.** When the vector and matrix versions, or the in-place and
  out-of-place versions, run the same loop, they share one kernel. An out-of-place method
  allocates its result and calls the in-place kernel rather than repeating its loop.
- **Public methods are thin.** A public method checks and normalizes its arguments and
  calls an internal helper, one with a plain name that is neither exported nor `public`;
  internal callers go to that helper, never to a public signature.

How an operation dispatches:

- **Entry methods are few.** They dispatch on unions of operand kinds, normalize each
  operand in one place, and call a private function that picks the kernel. A method
  exists to dispatch or to resolve an ambiguity, not once per combination of wrappers.
  Every dispatcher of an operation normalizes its input the same way.
- **Kernels are named after what they take and return**, and a file with a family of
  kernels states its naming scheme at the top.
- **The long tail goes through a copy.** A rare operand form is copied once, in O(nnz),
  into the form an existing kernel takes. A dedicated kernel stays only where a
  measurement shows it beats the copy on the common cases.
- **No generic dense fallbacks.** No form of a sparse operand reaches LinearAlgebra's methods
  for any matrix, which index it one element at a time or factorize a dense copy, for the
  same result. A form without a method of its own joins the union of those that are copied
  (`SparseCopiedForm` in `solve.jl`). A dense copy is made only where the caller asks, with
  `alg = SparseArrays.DenseSolver()`.
- **One operation, one set of semantics.** Every route of an operation gives the same
  stored zeros, index type, results for special values and coefficients, and errors.
  When two routes disagree, send both to one kernel rather than patching each.
- **Variants are parameters, not copies.** When kernels differ in one term, pass the
  difference as a parameter (a `Val`, a function such as `identity` or `adjoint`, or
  `nothing` for a trivial coefficient), so one loop body still compiles to each
  specialized loop. Shared preambles (size checks, scaling the destination) are one
  `@inline` helper.

## Coding conventions

- **Sparse kernels are O(nnz).** An elementwise `AbstractArray` fallback reached by a
  sparse type is a bug. Specializing a function means specializing its relatives
  (equality, hashing, adjoint and transpose wrappers, views) too.
- **Validate before mutating.** In-place kernels check shapes, aliasing and pattern
  compatibility up front and throw with the destination untouched: a cheap direct check
  first, an expensive dry run only if that fails. That includes checking that values
  convert and that sizes and positions fit the index type.
- **Unalias** with `Base.mightalias` / `Base.unalias`, comparing only the buffers you write:
  structurally empty arrays report as aliased.
- **Never infer structure from `nnz`.** Stored zeros are the recurring trap; walk the column.
- **Use the storage accessors** (`getnzval`, `getrowval`, `getcolptr`, `nzrange`, `parent`;
  `nonzeros`, `nonzeroinds`), never fields, never indexed `setindex!` into a pattern you
  already know, never `findnz` to materialize. A kernel, a solver's too, takes any
  `AbstractSparseMatrixCSC` and reads it through `getcolptr`, `getrowval` and `getnzval`, the
  only accessors that a subtype has to define: it may have no `rowvals` or `nonzeros`, and the
  arrays need not be `Vector`s.
- **Follow dense semantics**: the correct result, which agrees with that of the dense array,
  comes before the one that an older release gave, and a change to it is listed in the
  history. That holds for shapes, promotion,
  aliasing, NaN and signed zeros. Products and solves follow the dense factor: sparse
  times dense is dense, sparse times a banded structured type stays sparse, and a solve
  with a sparse matrix returns sparse for a sparse right-hand side and dense for a dense
  one. A result that would store every entry is dense (sparse `+` or `-` with a dense
  array or a scalar, a broadcast of a function that is not zero at zero). Decide it from
  the function and argument types so it stays inferable, and look at the shape of the
  result before densifying an argument.
- **Extend, don't shadow.** Qualify any definition that shares a Base or LinearAlgebra name.
- **No new name starts with an underscore.** A function, type or constant is internal by
  being neither exported nor `public`, and has a plain name that says what it is. Check
  first that the name is not one of Base, LinearAlgebra or SparseArrays already.
- **Dispatch narrowly.** Cross-file `Union` aliases live in one section of
  `SparseArrays.jl`; reuse LinearAlgebra's, and do not add one when an existing one fits.
  Prefer `Matrix`/`Vector` to `AbstractMatrix` where a wider signature would capture
  structured types. Views are first-class: define methods on the view aliases too.
- **Elements are opaque.** `zero(Tv)` may be another type or not exist: take the implicit
  zero from `_densezero` and do not convert it. Do not `copy` an element, and do not
  assume a reducer commutes. Check a change to an arithmetic result type against JuMP's
  and MutableArithmetics' test suites.
- **Keep kernels trimmable**: `f::F` and `Vararg{T,N}` for arguments that are only passed on.
- **Prefer an explicit helper to `invoke`** for fallbacks: tooling cannot model `invoke`
  chains.
- **Errors name the type, the reason and the alternative when there is one.**
  `ArgumentError` for values, `DimensionMismatch` for shapes.
- **`@inbounds` only where the bounds are provably checked.**
- **Comments say why**, for genuinely tricky code, and describe the current state.
- **Internal helpers are not API.** Public surface changes are explicit and documented.
  Still, Julia and its other stdlibs call some internals (SuiteSparse.jl extends and calls
  those listed under SuiteSparse): search them before removing an internal name.

## Tests

- `test/runtests.jl` lists the suites for ParallelTestRunner and for the serial fallback.
  Selectors match suite names by prefix and `!prefix` excludes. `--comprehensive` sets
  `SPARSEARRAYS_TEST_COMPREHENSIVE=true`, which selects comprehensive mode.
- `test/SparseTestHelpers.jl` is the shared module, loaded once per process by the
  `testhelpers.jl` that every suite includes first, which also sets
  `@compiler_options optimize=0`. It holds the guard `COMPREHENSIVE`, the type sets,
  the fixtures, the comparison `mismatch`, the grid helpers, and every type a test
  defines.
- `sparseforms`, `rhsforms` and `failingforms` of that module are the tables of every wrapper,
  view and array type that an operand comes in, and the check that walks them. The suite of a
  function that takes sparse operands walks them for each argument, and for the solves the
  allocation too, as a dense fallback gives the right values.
- `issues.jl` is the issue suite. `ambiguous.jl` and `aqua.jl` run only when named, and load Aqua through
  `with_aqua` so a failure leaves Base CI's worker usable.
- Placement: triangular products and solves in `triangular.jl`; all concatenation in
  `concatenation.jl`; every other product in `matmul.jl`, except the vector `axpy!` and
  `dot` in `sparsevector.jl`; `transpose`, `adjoint` and `permute` in `sparsematrix.jl`;
  `btfperm` and `sprank` in `btfperm.jl`; the symbolic analysis and the minimum degree
  orderings in `symbolic.jl`;
  `sparselu`, `lu` of an eltype that no solver takes, and `\` with a sparse matrix and a
  sparse right-hand side in `sparselu.jl`, except the routes to SuiteSparse above; the
  factorizations written in Julia of a matrix that no other solver takes in the test file
  of the same name; the interface for solvers, with a mock solver, in `solvers.jl`.
- `test/trim/` is not a suite but an app the `trim` job builds with `juliac --trim=safe`.
  It cannot use `show`, which does not trim, or BLAS.

## Changes

- Each change in its own git worktree and branch off `main`, one logical change per PR.
- Behaviour-neutral restructuring, behaviour changes and style-only changes go in
  separate PRs. Never let an editor reformat a functional PR.
- A change users would notice adds an entry to `HISTORY.md` or extends one; the history
  stays high level.
- Sweep sparse against dense locally; commit only the reproducer.
