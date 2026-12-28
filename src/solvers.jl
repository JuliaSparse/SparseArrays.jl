# This file is a part of Julia. License is MIT: https://julialang.org/license

# The interface that solvers plug into, which `docs/src/devdocs.md` documents with the
# docstrings here: `lu`, `cholesky`, `ldlt`, `qr` and `bunchkaufman` of
# a sparse matrix take the solver that factorizes it as the keyword `alg`, and otherwise the
# default one.
# SparseArrays owns these entry methods: they convert any form of sparse matrix to the one
# that the solver asks for, so that a solver defines `sparse_matrixtype` and
# `sparse_factorize` and no method of a LinearAlgebra function for a sparse matrix.
#
# Where no other solver takes a matrix, SparseArrays' own do: `_builtinsolver` names the one
# of each factorization, which is a factorization written in Julia or `DenseSolver`, the
# factorization of a dense copy of the matrix by LinearAlgebra's methods. A factorization
# that has neither throws.
#
# Sections, in order:
# - The interface
# - The project's default solvers
# - From any form of sparse matrix to the one a solver takes
# - The entry methods
# - `DenseSolver`
# - `lq`, through `qr`
# - Solving with a factorization
# - Workspaces
# - Determinants
# - Rank and the reciprocal condition number
# - Low-rank updates
# - Products with `Q`
# - The determinant of `Q`
# - Refactorizing


# ---- The interface ----

"""
    SparseArrays.SparseSolver <: LinearAlgebra.Algorithm

Supertype of the solvers that factorize a sparse matrix. A solver is passed as the keyword
`alg` of `lu`, `cholesky`, `ldlt`, `qr` or `bunchkaufman`, as in
`lu(A; alg = SparseArrays.GenericSparseLU())`. A subtype defines
[`SparseArrays.sparse_matrixtype`](@ref) and [`SparseArrays.sparse_factorize`](@ref).

The keywords of the call, such as `check`, are the options of that one factorization, and
reach `sparse_factorize`; the solvers of SparseArrays and SuiteSparse.jl take all their
options as keywords. Fields of a solver carry options to every call that it is passed to, for
a caller that chooses the solver but cannot give the call its keywords.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.

See [Choosing a solver](@ref man-sparse-choosing-solver), and for a package that provides
one [Adding a solver](@ref man-sparse-solvers).
"""
abstract type SparseSolver <: LinearAlgebra.Algorithm end

"""
    SparseArrays.sparse_matrixtype(f, alg::SparseArrays.SparseSolver, ::Type{MT})

The type of matrix in which the solver `alg` computes the factorization `f`, one of `lu`,
`cholesky`, `ldlt`, `qr` and `bunchkaufman`, of a matrix of type `MT`, or `nothing`, the
default, if it does not factorize one. The matrix is converted to that type, which is how a
solver that works in double precision takes a matrix of integers. The answer depends on
`f` and the types of `alg` and `MT` only, never on a value, so that the solver of a call is
inferred, and an app that calls it can be trimmed.

A matrix that is already of the type returned is handed over as it is, without a copy, and
so is one of another [`SparseArrays.AbstractSparseMatrixCSC`](@ref) type whose accessors
return a `Vector` each, as a `SparseMatrixCSC` that shares them. Any other is copied whole,
its values too. A solver that reads the matrix only through [`SparseArrays.getcolptr`](@ref),
[`getrowval`](@ref) and [`getnzval`](@ref) can return `AbstractSparseMatrixCSC{Tv,Ti}` in
place of `SparseMatrixCSC{Tv,Ti}`, also in a wrapper: it is then handed one with any other
arrays as it is, and compiled for its type. So a solver that copies the indices anyway, to
another width or to count from zero, returns the index type of `MT` and narrows as it
copies.

`MT` is a `SparseMatrixCSC{Tv,Ti}` for `lu` and `qr`, or a wrapper, below. For `cholesky`,
`ldlt` and `bunchkaufman` it is a `Hermitian{Tv,SparseMatrixCSC{Tv,Ti}}`, also for a real
symmetric matrix, or for a complex symmetric one a `Symmetric{Tv,SparseMatrixCSC{Tv,Ti}}`.
The result is the same wrapper, with the element and index types that the solver takes.

`lu` and `qr` of a `Symmetric` or `Hermitian` matrix ask first for that wrapper, as for
`ldlt`, so that a solver can make use of the symmetry, and with `nothing` for the
`SparseMatrixCSC` of the full matrix. A method that returns `MT` for any `MT` is then handed
the wrapper. `lu` of one of an abstract eltype asks only for the full matrix. The element type
of `MT` is never abstract where the values stored promote to a concrete one, which it then is.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
sparse_matrixtype(f, ::SparseSolver, ::Type) = nothing

"""
    SparseArrays.sparse_factorize(f, alg::SparseArrays.SparseSolver, A; kws...) -> F::Factorization

Compute the factorization `f`, one of `lu`, `cholesky`, `ldlt`, `qr` and `bunchkaufman`, of
`A` with the solver `alg`. The type of `A` is the one that
[`SparseArrays.sparse_matrixtype`](@ref) returned. `A` may be the caller's own matrix, so
the method must not change it, and must copy what it keeps. It returns a factorization of
one concrete type for the types of `alg` and `A`, so that the result of the call is inferred.

A `Hermitian` or `Symmetric` `A` names the triangle to read, as `A.uplo`, and the other
triangle of its parent may hold anything; a matrix that the caller did not wrap arrives as
`Hermitian(S, :L)`, with both triangles stored. A library that takes a matrix by rows takes
the arrays of `A` as those of its transpose, without a copy: its
[`SparseArrays.sparse_ldiv!`](@ref) then solves with the transpose of what it holds for
`identity`, with what it holds for `transpose`, and with the conjugate for `adjoint`.

The keywords are those of the call, without `alg`. A solver may take any, and gives those
it shares with others the same name and meaning:

* `check::Bool = true`, for `lu`, `cholesky`, `ldlt` and `bunchkaufman`: whether to throw
  when the factorization fails. With `check = false`, `issuccess(F)` tells.
* `allowsingular::Bool = false`, for `lu`, as for dense `lu`: whether a singular matrix
  whose factors are finite, with zeros on the diagonal of `U`, is a success. Then
  `check = true` does not throw for it, and `issuccess(F; allowsingular = true)` is `true`.
* `q`, for `lu`, and `perm`, for `cholesky`, `ldlt` and `bunchkaufman`: a permutation
  vector, the fill-reducing order of the columns to use instead of the solver's own. A
  solver that also pivots on columns starts from it, and may return another.
* `ordering = :auto`: the way to find a fill-reducing order of the columns. `:auto` is the
  solver's choice, which may be to leave a small matrix as it is, and `:natural` none: the
  solver keeps the columns in their order, and moves one only for another reason, as a
  solver that pivots on columns does. `:amd`, for `cholesky`, `ldlt`, `bunchkaufman` and
  `lu`, is an approximate minimum degree ordering of a symmetric pattern, and `:colamd`,
  for `lu` and `qr`, one of the columns of any pattern; the one that a factorization does
  not take is an `ArgumentError`, as any other value is. A solver may tie an ordering to
  the way it chooses its pivots, and take another where the one named does not apply to
  the matrix. The solvers of SparseArrays take AMD and COLAMD from SuiteSparse.jl, as
  [`SparseArrays.default_ordering`](@ref) gives them. Where it is not loaded, `:auto`,
  `:amd` and `:colamd` are the minimum degree orderings of SparseArrays itself. A solver
  may take other values too, as those of SparseArrays take a
  [`SparseArrays.SparseOrdering`](@ref): an ordering object is taken by the solvers written
  in Julia, and the solver of a library takes the orderings of its library. It is not given
  together with `q` or `perm`.
* `rook::Bool`, for `bunchkaufman`, given as `true` only: rook pivoting, which
  `bunchkaufman(A, true)` asks for. As for a dense matrix, the call takes `rook` only as
  that positional argument.

A solver throws an `ArgumentError` for a keyword that it does not take, naming those it
takes, with [`SparseArrays.throw_solver_keywords`](@ref), and for a value that it does not
support, such as `check = false` from one that cannot return a failed factorization.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
function sparse_factorize end

"""
    SparseArrays.throw_solver_keywords(f, alg::SparseArrays.SparseSolver, kws, names)

Throw the `ArgumentError` of the solver `alg` for the keywords `kws` of `f` that it does not
take, which names the keywords that it takes, the tuple of symbols `names`. `f` is the
function called, a factorization such as `lu` or a refactorization such as `lu!`. A method
of [`SparseArrays.sparse_factorize`](@ref) or [`SparseArrays.sparse_refactorize!`](@ref)
collects the keywords that it does not name, and calls this where there are any, so that
every solver words the error alike:

```julia
function SparseArrays.sparse_factorize(f::typeof(lu), alg::MySolver, A; check::Bool = true, kws...)
    isempty(kws) || SparseArrays.throw_solver_keywords(f, alg, kws, (:check,))
    ...
end
```

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
@noinline throw_solver_keywords(f, alg::SparseSolver, kws, names::Tuple{Vararg{Symbol}}) =
    throw(ArgumentError(LazyString("`", nameof(typeof(alg)), "` takes the keywords ", _keywordlist(names),
        " of `", f, "`, not ", _keywordlist(keys(kws)))))
_keywordlist(names) = join(map(n -> string('`', n, '`'), collect(names)), ", ", " and ")

"""
    SparseArrays.sparse_solver_interface() -> Int
    SparseArrays.sparse_solver_interface(alg::SparseArrays.SparseSolver)

The version of the interface for solvers and orderings that this SparseArrays implements,
and the version that the solver `alg` is written for, which its package states with a
method for its solvers:

```julia
SparseArrays.sparse_solver_interface(::MySolver) = 1
```

A solver that is written for another version is not called: a factorization that takes it,
as `alg` or as the default solver, throws an `ArgumentError` that names both versions,
where a method that SparseArrays no longer calls, or calls with other arguments, would fail
inside a solve. A package that works with several versions returns them all, as the range
`1:2`, and chooses between its definitions by the version of SparseArrays. A solver without
a method is written for version 1, the first.
[The version of the interface](@ref man-sparse-interface-version) says when the version
changes.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
sparse_solver_interface() = 1
# A solver of SparseArrays is of its version, and a solver of another package that states
# none is of the first.
sparse_solver_interface(alg::SparseSolver) =
    parentmodule(typeof(alg)) === (@__MODULE__) ? sparse_solver_interface() : 1
# Refuse a solver of another version where it is chosen, as `alg` or as the default. The
# versions and the module of a type are constants, so for a solver of this version the check
# compiles to nothing.
@inline check_solver_interface(solver::SparseSolver) =
    sparse_solver_interface() in sparse_solver_interface(solver) || throw_solver_interface(solver)
@noinline throw_solver_interface(solver::SparseSolver) = throw(ArgumentError(LazyString(
    "`", typeof(solver), "` is written for version ", sparse_solver_interface(solver),
    " of SparseArrays' interface for solvers, and this SparseArrays implements version ",
    sparse_solver_interface(), ". Use a version of the solver's package that is written ",
    "for version ", sparse_solver_interface(), ", or a Julia whose SparseArrays implements ",
    "the solver's version.")))

"""
    SparseArrays.sparse_solver_default(f, ::Type{MT})
    SparseArrays.sparse_solver_default(f)

A default solver of the factorization `f`, one of `lu`, `cholesky`, `ldlt`, `qr` and
`bunchkaufman`, or `nothing`, which both forms return unless a package adds a method. A call
without `alg` takes the default solver of its matrix, whose type `MT` is as for
[`SparseArrays.sparse_matrixtype`](@ref). The default solvers are in tiers, and the solver
of the matrix is that of the first tier whose solver takes it, which is to say that its
`sparse_matrixtype` returns a type for `MT`:

1. the solver that the project names with a preference; see
   [Choosing a project's default solver](@ref man-sparse-default-solver);
2. `sparse_solver_default(f, MT)`, the solver of the package that defines the element type
   of `MT`, such as its own number type;
3. `sparse_solver_default(f)`, the solver of SuiteSparse.jl, the solver library that Julia
   ships and SparseArrays loads, for every matrix that it takes;
4. a solver of SparseArrays.

The tier decides, and not how specific a method is: the solver of a package for its element
type comes before SuiteSparse.jl's however the signature of either method is written, and
after the project's. A package adds a method of the first form only for a matrix of an
element type that it defines: for any other, loading it would change the result of `lu(A)`
in code that does not use it. For the same reason only SuiteSparse.jl adds methods of the
second form; any other solver library is taken as `alg`, or named by the project. As for
`sparse_matrixtype`, the answer depends on types only.

`\\`, `factorize`, `lq`, `det`, `logdet`, `logabsdet`, `cond`, `rank` and `isposdef` of a
sparse matrix also use the default solvers, and call more on their factorizations than a
solve, as they do with a solver that a project names:

- `lu`, `cholesky` and `ldlt` take `check = false`, and their factorizations define
  `LinearAlgebra.issuccess`. With `check = true`, `lu` of a singular matrix throws a
  `LinearAlgebra.SingularException`, as dense `lu` does, which `cond` catches.
- The factorizations of `lu` and of `cholesky` define `LinearAlgebra.logabsdet`, those of
  `lu` also for one that failed, which gives a zero determinant as a dense one does.
- `factorize` of a Hermitian matrix that is not positive definite refactorizes its
  `cholesky` factorization `F` as LDLᵀ with `ldlt!(F, A; check = false)`, which for a
  [`SparseArrays.SparseFactorization`](@ref) calls [`SparseArrays.sparse_refactorize!`](@ref).
- `\\` solves with `F`, `F'` and, for `lu`, `transpose(F)`. That of `qr` gives the
  least-squares solution for a tall matrix, and that of its adjoint the minimum-norm solution
  for a wide one, as `lq` does.
- `qr` takes the keyword `tol`, and its factorization defines `LinearAlgebra.rank`.
- The factorizations of `cholesky` define `LinearAlgebra.isposdef`, which `isposdef` of a
  sparse matrix calls on `cholesky(Hermitian(A); check = false)`.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
sparse_solver_default(f, ::Type) = nothing
sparse_solver_default(f) = nothing

# The solver that `f` of a matrix of type `MT` takes when the call has no `alg`: that of the
# first tier whose solver takes `MT`, or `nothing`. The tiers are the project's default
# solver, the solver of the package of the eltype, SuiteSparse.jl's, and SparseArrays' own.
# Every caller that needs the default asks here, the factorizations and `\`, `factorize` and
# the determinants where they choose between their routes, so that the order is decided in
# one place and one solver computes all of them. Each tier is asked by a function of its own,
# so that no solver competes with that of another tier by how specific the signature of its
# method is: a package cannot be ambiguous with SuiteSparse.jl, or less specific than it, for
# its own eltype, nor SuiteSparse.jl with a solver of SparseArrays. A solver that does not
# take `MT` is passed over, so that a matrix that it cannot factorize takes the route it
# takes without that solver. Some of these callers ask for a failed factorization rather than
# an error, with `check = false`, which a solver that is a default therefore supports.
_defaultsolver(f::F, ::Type{MT}) where {F,MT} = _defaultsolver(f, MT, _projectsolver(f))
# `preferred` is the project's default solver of `f`, or `nothing`
function _defaultsolver(f::F, ::Type{MT}, preferred::Union{Nothing,SparseSolver}) where {F,MT}
    solver = _takes(f, preferred, MT)
    solver === nothing || return solver
    solver = _takes(f, sparse_solver_default(f, MT), MT)
    solver === nothing || return solver
    solver = _takes(f, sparse_solver_default(f), MT)
    return solver === nothing ? _builtinsolver(f, MT) : solver
end
# The default solvers of SparseArrays, after SuiteSparse.jl's, a method for each
# factorization; one without a method has none. A matrix whose default solver is one of
# them, which `has_builtin_default` tells, keeps `sparselu` in `\`, `factorize` and `det`.
_builtinsolver(f, ::Type) = nothing
_builtinsolver(::typeof(lu), ::Type{<:SparseMatrixCSC}) = GenericSparseLU()
_builtinsolver(::typeof(cholesky), ::Type) = DenseSolver()
_builtinsolver(f::typeof(qr), ::Type{MT}) where {MT} = solver_or_fallback(f, GenericSparseQR(), nothing, MT)
_builtinsolver(::typeof(bunchkaufman), ::Type) = DenseSolver()
# `solver` where it takes a matrix of type `MT`, and `fallback` otherwise
solver_or_fallback(f::F, solver::SparseSolver, fallback, ::Type{MT}) where {F,MT} =
    sparse_matrixtype(f, solver, MT) === nothing ? fallback : solver
# whether `solver` is none of those that factorize a matrix as a sparse one
_densedefault(solver) = solver === nothing || solver isa DenseSolver
# Whether `solver` is one of SparseArrays' own, or none: each solver of SparseArrays adds a
# method beside its type.
is_builtin_solver(solver) = false
is_builtin_solver(::Nothing) = true
# whether `f` of a matrix of type `MT` has no default solver other than SparseArrays' own
has_builtin_default(f::F, ::Type{MT}) where {F,MT} = is_builtin_solver(_defaultsolver(f, MT))

# ---- The project's default solvers ----

# A project chooses the default solver of a factorization with a preference of SparseArrays,
# such as `lu = "SparseArrays.GenericSparseLU"` under `[preferences.SparseArrays]` in its
# `Project.toml` or `LocalPreferences.toml`. The preferences are read as SparseArrays is
# precompiled, which Julia records, as Preferences.jl does, so that changing one compiles it
# again. Without one, each default is the constant `nothing`, which `_defaultsolver` passes
# over. A solver of SparseArrays is constructed then; one of another package is a
# `_NamedSolver`, found among the loaded packages when it is first used.
const _SOLVER_PREFERENCES = ("lu", "cholesky", "ldlt", "qr", "bunchkaufman")

mutable struct _NamedSolver
    const name::String
    const path::Vector{Symbol}
    @atomic solver::Union{Nothing,SparseSolver}
end

# the project's default solver of `f`, or `nothing`
_projectsolver(f::F) where {F} = _resolve(f, _preferredsolver(f))
_preferredsolver(f) = nothing
_preferredsolver(::typeof(lu)) = _PROJECT_SOLVERS.lu
_preferredsolver(::typeof(cholesky)) = _PROJECT_SOLVERS.cholesky
_preferredsolver(::typeof(ldlt)) = _PROJECT_SOLVERS.ldlt
_preferredsolver(::typeof(qr)) = _PROJECT_SOLVERS.qr
_preferredsolver(::typeof(bunchkaufman)) = _PROJECT_SOLVERS.bunchkaufman
_takes(f, ::Nothing, ::Type) = nothing
_takes(f::F, solver::SparseSolver, ::Type{MT}) where {F,MT} =
    sparse_matrixtype(f, solver, MT) === nothing ? nothing : solver

_resolve(f, solver::Union{Nothing,SparseSolver}) = solver
# A package that is not loaded is an error, except while a package is precompiled, which
# loads only its dependencies: there, the call takes the default solver without it.
function _resolve(f, s::_NamedSolver)
    solver = @atomic :acquire s.solver
    solver === nothing || return solver
    root = _loadedpackage(first(s.path))
    if root === nothing
        Base.generating_output() && return nothing
        throw(ArgumentError(lazy"the project's preferences name $(s.name) as a default solver of SparseArrays, but $(first(s.path)) is not loaded. Load it, as with `using $(first(s.path))`, or remove the preference."))
    end
    solver = _checkcomputes(f, _namedsolver(root, s.path, s.name), s.name)
    Base.generating_output() || @atomic :release s.solver = solver
    return solver
end
function _loadedpackage(name::Symbol)
    found = nothing
    for m in Base.loaded_modules_array()
        nameof(m) === name || continue
        found === nothing ||
            throw(ArgumentError(lazy"the project's preferences name a solver of $name, but two loaded packages have that name"))
        found = m
    end
    return found
end

# the solver that `name`, the path `path` from the module `root`, names, constructed with no
# arguments
function _namedsolver(root::Module, path::Vector{Symbol}, name::String)
    m = root
    for i in 2:length(path)
        isdefined(m, path[i]) ||
            throw(ArgumentError(lazy"the solver $name of the project's preferences is not defined: $m has no $(path[i])"))
        x = getglobal(m, path[i])
        i == length(path) && return _constructsolver(x, name)
        x isa Module ||
            throw(ArgumentError(lazy"the solver $name of the project's preferences is not defined: $m.$(path[i]) is not a module"))
        m = x
    end
end
function _constructsolver(T, name)
    T isa Type && T <: SparseSolver ||
        throw(ArgumentError(lazy"the preference $name of SparseArrays is not a solver: it must name a subtype of `SparseArrays.SparseSolver`"))
    applicable(T) ||
        throw(ArgumentError(lazy"the solver $name of the project's preferences must be constructed with no arguments, as $name()"))
    return T()
end

# `solver`, if it computes the factorization `f` of some matrix: it has a method of
# `sparse_matrixtype` for `f` besides the fallback
function _checkcomputes(f, solver::SparseSolver, name)
    length(methods(sparse_matrixtype, (typeof(f), typeof(solver), Type))) > 1 ||
        throw(ArgumentError(lazy"the preference `$f = $(repr(name))` of SparseArrays names a solver that does not compute the `$f` factorization"))
    return solver
end

# The preferences, read as SparseArrays is precompiled. A value that names no solver is an
# error.
function _projectsolvers()
    uuid = Base.PkgId(@__MODULE__).uuid
    prefs = Base.get_preferences(uuid)
    if Base.generating_output()
        foreach(key -> Base.record_compiletime_preference(uuid, key), _SOLVER_PREFERENCES)
    end
    return (lu = _parsesolver(lu, prefs), cholesky = _parsesolver(cholesky, prefs),
            ldlt = _parsesolver(ldlt, prefs), qr = _parsesolver(qr, prefs),
            bunchkaufman = _parsesolver(bunchkaufman, prefs))
end
# An unknown key, such as a misspelt one, is a warning, so that a project shared with a later
# Julia can name a factorization that this one does not know. Julia compiles SparseArrays
# again only for a key that it knows, so the keys are checked each time SparseArrays is
# loaded, when the cache of a session before the key was written would hide a warning given
# as SparseArrays is precompiled.
function checkpreferences(prefs::Dict{String,Any} = Base.get_preferences(Base.PkgId(@__MODULE__).uuid))
    unknown = sort!(filter!(!in(_SOLVER_PREFERENCES), collect(keys(prefs))))
    isempty(unknown) && return
    @warn LazyString("SparseArrays ignores the ", length(unknown) == 1 ? "preference " : "preferences ",
        join(("`" * key * "`" for key in unknown), ", ", " and "), " of this project, which it does not have. ",
        "Its preferences are ", join(("`" * key * "`" for key in _SOLVER_PREFERENCES), ", ", " and "),
        ", each the name of a solver.")
    return
end
function _parsesolver(f, prefs::Dict{String,Any})
    key = string(f)
    haskey(prefs, key) || return nothing
    name = prefs[key]
    path = name isa String ? split(name, '.') : String[]
    length(path) >= 2 && all(Base.isidentifier, path) ||
        throw(ArgumentError(lazy"the preference `$key = $(repr(name))` of SparseArrays must name a solver type with its module, as \"Package.Type\" or \"Package.Module.Type\""))
    syms = Symbol.(path)
    first(syms) === nameof(@__MODULE__) || return _NamedSolver(name, syms, nothing)
    return _checkcomputes(f, _namedsolver(@__MODULE__, syms, name), name)
end


# ---- From any form of sparse matrix to the one a solver takes ----

# the type that `sparse_matrixtype` and `_defaultsolver` are asked about, for `A`
_solvertype(f, A) = _solvertype(f, A, _solvereltype(A), _solverindtype(A))
_solvertype(::Union{typeof(lu),typeof(qr)}, A, ::Type{Tv}, ::Type{Ti}) where {Tv,Ti} =
    SparseMatrixCSC{Tv,Ti}
# a complex `Symmetric` matrix has an `ldlt` and a `bunchkaufman` of its own; its `cholesky`
# is that of the `Hermitian` matrix it equals, if it is one
_solvertype(::typeof(cholesky), A, ::Type{Tv}, ::Type{Ti}) where {Tv,Ti} = Hermitian{Tv,SparseMatrixCSC{Tv,Ti}}
_solvertype(::Union{typeof(ldlt),typeof(bunchkaufman)}, A,
            ::Type{Tv}, ::Type{Ti}) where {Tv,Ti} =
    A isa Symmetric && !(Tv <: Real) ? Symmetric{Tv,SparseMatrixCSC{Tv,Ti}} :
                                       Hermitian{Tv,SparseMatrixCSC{Tv,Ti}}

# an abstract eltype is narrowed to the type that the values stored promote to
_solvereltype(A::AbstractSparseMatrixCSC) = _storedeltype(A)
_solvereltype(A) = isconcretetype(eltype(A)) ? eltype(A) : _storedeltype(SparseMatrixCSC(A))

_solverindtype(A) = indtype(A)
_solverindtype(A::Union{AdjOrTrans,HermOrSym,UpperHessenberg,SubArray}) = _solverindtype(parent(A))

# `A` as the matrix of type `MT` that a solver takes, without a copy where `A` is one, or a
# wrapper or a fixed pattern of one. `MT` may be `AbstractSparseMatrixCSC{Tv,Ti}`, of a solver
# that reads the matrix through its accessors only. It too gets a `SparseMatrixCSC` where one
# can share the arrays of `A`, so that it is not compiled again for the type of `A`.
_solvermatrix(::Type{AbstractSparseMatrixCSC{Tv,Ti}}, A::AbstractSparseMatrixCSC{Tv,Ti}) where {Tv,Ti} =
    sharedcsc(A, identity)
_solvermatrix(::Type{AbstractSparseMatrixCSC{Tv,Ti}}, A) where {Tv,Ti} =
    _solvermatrix(SparseMatrixCSC{Tv,Ti}, A)
_solvermatrix(::Type{MT}, A::AbstractSparseMatrixCSC) where {MT<:SparseMatrixCSC} =
    convert(MT, sharedcsc(A))
_solvermatrix(::Type{MT}, A) where {MT<:SparseMatrixCSC} = convert(MT, SparseMatrixCSC(A))
_solvermatrix(::Type{<:Symmetric{<:Any,MT}}, A::Symmetric) where {MT} =
    Symmetric(_solvermatrix(MT, parent(A)), Symbol(A.uplo))
# a `Symmetric` matrix of another eltype is checked to be Hermitian, below
_solvermatrix(::Type{<:Hermitian{<:Any,MT}}, A::RealHermSymComplexHerm) where {MT} =
    Hermitian(_solvermatrix(MT, parent(A)), Symbol(A.uplo))
function _solvermatrix(::Type{<:Hermitian{<:Any,MT}}, A) where {MT}
    checksquare(A)
    S = _solvermatrix(MT, A)
    ishermitian(S) || _thrownothermitian(A)
    return Hermitian(S, :L)
end
# `A` as a `SparseMatrixCSC` to read only: one that shares the arrays of `A` where its
# accessors return a `Vector` each, and otherwise `other(A)`, by default a copy
sharedcsc(A::SparseMatrixCSC, other = SparseMatrixCSC) = A
sharedcsc(A::FixedSparseCSC, other = SparseMatrixCSC) = _unsafe_unfix(A)
function sharedcsc(A::AbstractSparseMatrixCSC{Tv,Ti}, other::F = SparseMatrixCSC) where {Tv,Ti,F}
    colptr, rowval, nzval = getcolptr(A), getrowval(A), getnzval(A)
    colptr isa Vector{Ti} && rowval isa Vector{Ti} && nzval isa Vector{Tv} || return other(A)
    return SparseMatrixCSC{Tv,Ti}(size(A)..., colptr, rowval, nzval)
end
# the type for a solver that takes a matrix of the type `MT` in any CSC storage
anycsctype(::Type{<:SparseMatrixCSC{Tv,Ti}}) where {Tv,Ti} = AbstractSparseMatrixCSC{Tv,Ti}
anycsctype(::Type{<:Hermitian{Tv,<:SparseMatrixCSC{Tv,Ti}}}) where {Tv,Ti} = Hermitian{Tv,AbstractSparseMatrixCSC{Tv,Ti}}
anycsctype(::Type{<:Symmetric{Tv,<:SparseMatrixCSC{Tv,Ti}}}) where {Tv,Ti} = Symmetric{Tv,AbstractSparseMatrixCSC{Tv,Ti}}
# which of `Symmetric` and `Hermitian` to wrap a matrix in is chosen by its type, so that
# the result is inferred: a complex symmetric matrix that is not wrapped is not taken as one
@noinline _thrownothermitian(A) = throw(ArgumentError(
    eltype(A) <: Real ?
        "the sparse matrix is not symmetric or Hermitian. " *
        "Wrap it in `Hermitian` to use only one of its triangles." :
    A isa Symmetric ?
        "the complex `Symmetric` matrix is not Hermitian, as `cholesky` requires. " *
        "Use `bunchkaufman` or `lu` for a complex symmetric matrix." :
        "the sparse matrix is not Hermitian. Wrap it in `Hermitian` to use only one of " *
        "its triangles, or a complex symmetric matrix in `Symmetric` for `ldlt` or " *
        "`bunchkaufman`."))


# ---- The entry methods ----

# `f(A)` with the solver `alg`, or the default one for `nothing`
function _solverfactorize(f::F, alg::Union{Nothing,SparseSolver}, A; kws...) where {F}
    MT = _solvertype(f, A)
    solver = alg === nothing ? _defaultsolver(f, MT) : alg
    solver === nothing && return _unsolved(f, A; kws...)
    check_solver_interface(solver)
    # the caller's own matrix, of which it makes the one dense copy
    solver isa DenseSolver && return _densefactorize(f, A; kws...)
    T = _matrixtype(f, solver, A, MT)
    T === nothing && _throwunsolvable(f, solver, A)
    return sparse_factorize(f, solver, _solvermatrix(T, A); kws...)
end
# the type that `solver` takes `A` in: for `lu` and `qr` of a `Symmetric` or `Hermitian`
# matrix, the wrapper where the solver takes it, as for `ldlt`, and otherwise that of `MT`
_matrixtype(f::F, solver, A, ::Type{MT}) where {F,MT} = sparse_matrixtype(f, solver, MT)
function _matrixtype(f::Union{typeof(lu),typeof(qr)}, solver, A::HermOrSym,
                     ::Type{MT}) where {Tv,Ti,MT<:SparseMatrixCSC{Tv,Ti}}
    T = sparse_matrixtype(f, solver, _solvertype(ldlt, A, Tv, Ti))
    return T === nothing ? sparse_matrixtype(f, solver, MT) : T
end
@noinline _throwunsolvable(f, solver, A) =
    throw(ArgumentError(lazy"$(typeof(solver)) does not compute the `$f` factorization of a $(typeof(A)). Convert the matrix to an element type that it takes, or pass another solver as `alg`."))

function lu(A::SparseWrappedOrView; kws...)
    S = SparseMatrixCSC(A)
    return lu(S; kws...)
end
# a solver may take a `Symmetric` or `Hermitian` matrix as it is, see `_matrixtype`. One of
# an abstract eltype is copied to the full matrix once, whose values give the eltype.
function lu(A::SparseSymmHerm;
            alg::Union{Nothing,SparseSolver} = nothing, kws...)
    isconcretetype(eltype(A)) && return _solverfactorize(lu, alg, A; kws...)
    S = SparseMatrixCSC(A)
    return lu(S; alg, kws...)
end
# a triangle is factorized as the matrix it is, as a solver chooses the order of its pivots
function lu(A::Union{SparseTriangular,SparseAdjOrTransTriangular}; kws...)
    S = SparseMatrixCSC(A)
    return lu(S; kws...)
end
cholesky(A::SparseMaybeWrappedOrView; alg::Union{Nothing,SparseSolver} = nothing, kws...) =
    _solverfactorize(cholesky, alg, A; kws...)
# as specific as LinearAlgebra's method for any matrix of `Float16`
cholesky(A::SparseMaybeWrappedOrView{Float16}; alg::Union{Nothing,SparseSolver} = nothing, kws...) =
    _solverfactorize(cholesky, alg, A; kws...)
ldlt(A::SparseMaybeWrappedOrView; alg::Union{Nothing,SparseSolver} = nothing, kws...) =
    _solverfactorize(ldlt, alg, A; kws...)
# LinearAlgebra's positional `rook` reaches a solver as the keyword `rook = true`; as for a
# dense matrix, the call takes no keyword `rook`
function bunchkaufman(A::SparseMaybeWrappedOrView, rook::Bool = false;
                      alg::Union{Nothing,SparseSolver} = nothing, kws...)
    haskey(kws, :rook) && _throwrookkeyword()
    return rook ? _solverfactorize(bunchkaufman, alg, A; rook, kws...) :
                  _solverfactorize(bunchkaufman, alg, A; kws...)
end
@noinline _throwrookkeyword() = throw(ArgumentError("`bunchkaufman` takes `rook` as its " *
    "second argument, not as a keyword. Call `bunchkaufman(A, true)` for rook pivoting."))
qr(A::SparseMaybeWrappedOrView; alg::Union{Nothing,SparseSolver} = nothing, kws...) =
    _solverfactorize(qr, alg, A; kws...)

# A solver is the keyword `alg`. As an argument it would reach LinearAlgebra's methods of `lu`
# and `qr` for any matrix, which copy the matrix and then throw a `MethodError` of `lu!` or `qr!`.
for f in (:lu, :cholesky, :ldlt, :qr, :bunchkaufman)
    @eval $f(A::SparseMaybeWrappedOrView, alg::SparseSolver; kws...) = throwpositionalsolver($f, alg)
end
@noinline throwpositionalsolver(f, alg) = throw(ArgumentError(LazyString("`", f, "` of a sparse ",
    "matrix takes its solver as the keyword `alg`, not as an argument. Call `", f, "(A; alg = ",
    typeof(alg), "())`.")))

# A triangular wrapper of a sparse matrix is not a form that a solver takes. It is copied once,
# in O(nnz), into the sparse matrix it equals, where LinearAlgebra's `qr` and `lq` would run
# the dense algorithm on a sparse copy, entry by entry.
function qr(A::Union{SparseTriangular,SparseAdjOrTransTriangular}; kws...)
    S = sparse(A)
    return qr(S; kws...)
end
function lq(A::Union{SparseTriangular,SparseAdjOrTransTriangular}; kws...)
    S = sparse(A)
    return lq(S; kws...)
end

# A positional pivoting strategy. The solvers choose their own pivoting, so `NoPivot` for
# `cholesky` is the same as none, and another strategy is an error: a dense copy of the matrix,
# which `DenseSolver` factorizes with one as its keyword `pivot`, is made only where it is asked
# for, or where `DenseSolver` is the default without a strategy too.
cholesky(A::SparseMaybeWrappedOrView, ::NoPivot; kws...) = cholesky(A; kws...)
cholesky(A::SparseMaybeWrappedOrView{Float16}, ::NoPivot; kws...) = cholesky(A; kws...)
cholesky(A::SparseMaybeWrappedOrView, p::RowMaximum; kws...) = _pivoted(cholesky, A, p; kws...)
cholesky(A::SparseMaybeWrappedOrView{Float16}, p::RowMaximum; kws...) = _pivoted(cholesky, A, p; kws...)
lu(A::SparseMaybeWrappedOrView, p::LinearAlgebra.PivotingStrategy; kws...) = _pivoted(lu, A, p; kws...)
qr(A::SparseMaybeWrappedOrView, p::LinearAlgebra.PivotingStrategy; kws...) = _pivoted(qr, A, p; kws...)
function _pivoted(f::F, A, p; kws...) where {F}
    _densedefault(_defaultsolver(f, _solvertype(f, A))) || _throwpivoting(f, A, p)
    return _densefactorize(f, A; pivot = p, kws...)
end
@noinline _throwpivoting(f, A, p) = throw(ArgumentError(LazyString("Pivoting strategies are not ",
    "supported by the sparse `", f, "` of a ", typeof(A), ", whose solver chooses its own ",
    "pivoting. Call `", f, "` without one, or with the solver's keywords, or factorize a dense ",
    "copy with `alg = SparseArrays.DenseSolver(), pivot = ", nameof(typeof(p)), "()`.")))

# `ldlt` of a matrix that no solver takes, which LinearAlgebra does not compute of a dense one
function _unsolved(::typeof(ldlt), A::Union{SparseMatrixCSCSubArray,AdjOrTrans}; kws...)
    S = SparseMatrixCSC(A)
    return ldlt(S; kws...)
end
_unsolved(::typeof(ldlt), A; kws...) =
    throw(ArgumentError(lazy"no solver computes the `ldlt` factorization of a $(typeof(A)). SuiteSparse.jl has one for real and complex matrices of floating-point numbers."))
_unsolved(f, A; kws...) =
    throw(ArgumentError(lazy"no solver computes the `$f` factorization of a $(typeof(A)). Convert the matrix to a concrete element type that a solver takes."))
_unsolved(::typeof(ldlt), A::Symmetric{<:Complex}; kws...) =
    throw(ArgumentError(lazy"no solver computes the `ldlt` factorization of a $(typeof(A)), which is complex symmetric. Wrap the matrix in `Hermitian` if it is Hermitian, or use `lu`."))


# ---- `DenseSolver` ----

"""
    SparseArrays.DenseSolver()

SparseArrays' solver that factorizes a dense copy of a sparse matrix by LinearAlgebra's
method for a `Matrix`, and returns its factorization, such as a `Cholesky` of a `Matrix`: it
computes `lu`, `cholesky`, `qr` and `bunchkaufman`, of any element type that those methods
take. It is the default solver of `cholesky` and `bunchkaufman` of a matrix that no
other solver takes, and `lq` of a matrix whose `qr` it computes is LinearAlgebra's `lq` of a
dense copy. It does not compute `ldlt`, which LinearAlgebra has no method for.

No other matrix is copied to a dense one unless `alg` asks for it. A pivoting strategy, as in
`qr(A, ColumnNorm())`, which the sparse solvers do not take, is an error for a matrix that
one of them factorizes, and `qr(A; alg = SparseArrays.DenseSolver(), pivot = ColumnNorm())`
factorizes the dense copy.

The dense copy of an `m×n` matrix holds `m*n` entries, and the factorization takes the time
of a dense one, so `alg = SparseArrays.DenseSolver()` suits a small matrix, or one whose
factors would fill in anyway. The copy is of the matrix as it is given, in the `Symmetric`
or `Hermitian` wrapper it has, and is factorized as LinearAlgebra factorizes that dense
matrix: `cholesky` of a matrix that is not wrapped checks that it is Hermitian, as for a
dense one.

The keywords are those of LinearAlgebra's method: `check`, for `lu` `allowsingular`, and for
`cholesky` with a pivoting strategy `tol`. `pivot` is a `LinearAlgebra` pivoting strategy for
`lu`, `cholesky` or `qr`, such as `RowMaximum()` or `ColumnNorm()`; a positional strategy,
as in `qr(A, ColumnNorm())`, reaches it as that keyword where it is the default solver. `qr`
takes no other keyword.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.

# Examples
```jldoctest
julia> A = sparse([4.0 1 0; 1 3 1; 0 1 2]);

julia> F = cholesky(A; alg = SparseArrays.DenseSolver());

julia> typeof(F)
Cholesky{Float64, Matrix{Float64}}

julia> F.L * F.U ≈ A
true
```
"""
struct DenseSolver <: SparseSolver end
is_builtin_solver(::DenseSolver) = true
sparse_matrixtype(::Union{typeof(lu),typeof(qr)}, ::DenseSolver, ::Type{MT}) where {MT<:SparseMatrixCSC} = MT
sparse_matrixtype(::Union{typeof(cholesky),typeof(bunchkaufman)}, ::DenseSolver,
                  ::Type{MT}) where {MT<:HermOrSym{<:Any,<:SparseMatrixCSC}} = MT
# The entry methods hand `DenseSolver` the caller's own matrix, in any form, so that its
# dense copy is the only copy; a matrix in the form that `sparse_matrixtype` names is one.
sparse_factorize(f, ::DenseSolver, A; kws...) = _densefactorize(f, A; kws...)

# LinearAlgebra's methods for a dense matrix, of one dense copy of `A` in the eltype and the
# wrapper that LinearAlgebra's methods copy a matrix into: their algorithms fill the whole
# matrix in, and on sparse storage they would also write it element by element. `pivot` is
# a pivoting strategy, or `nothing` for that of LinearAlgebra's method.
_densefactorize(f, A; kws...) = _throwunsolvable(f, DenseSolver(), A)
function _densefactorize(f::typeof(cholesky), A; pivot = nothing, check::Bool = true, tol = nothing, kws...)
    isempty(kws) || throw_solver_keywords(f, DenseSolver(), kws, (:check, :pivot, :tol))
    # `tol` is a keyword of LinearAlgebra's method for a pivoting strategy only
    F = tol === nothing ? _withpivot(LinearAlgebra._cholesky, _cholcopy(A), pivot; check) :
                          _withpivot(LinearAlgebra._cholesky, _cholcopy(A), pivot; check, tol)
    eltype(A) === Float16 || return F
    return F isa Cholesky ? Cholesky{Float16}(F) : F isa CholeskyPivoted ? CholeskyPivoted{Float16}(F) : F
end
# LinearAlgebra's `qr` takes no keywords: one is a solver's, such as `tol` or `ordering`
function _densefactorize(::typeof(qr), A; pivot = nothing, kws...)
    isempty(kws) || _throwdensekeywords(qr, A, kws)
    return _withpivot(LinearAlgebra._qr, _densematrix(A, LinearAlgebra._qreltype(A)), pivot)
end
function _densefactorize(f::typeof(lu), A; pivot = nothing, check::Bool = true,
                         allowsingular::Bool = false, kws...)
    isempty(kws) || throw_solver_keywords(f, DenseSolver(), kws, (:check, :allowsingular, :pivot))
    M = _densematrix(A, LinearAlgebra.lutype(LinearAlgebra._valeltype(A)))
    return _withpivot(LinearAlgebra._lu, M, pivot; check, allowsingular)
end
# as LinearAlgebra's `bkcopy_oftype`, which keeps a complex `Symmetric` matrix as it is
function _densefactorize(f::typeof(bunchkaufman), A; rook::Bool = false, check::Bool = true, kws...)
    isempty(kws) || throw_solver_keywords(f, DenseSolver(), kws, (:check,))
    M = _densecopy(A, LinearAlgebra._bktype(LinearAlgebra._valeltype(A)))
    return LinearAlgebra.bunchkaufman!(M, rook; check)
end
_withpivot(f::F, M, ::Nothing; kws...) where {F} = f(M; kws...)
_withpivot(f::F, M, pivot; kws...) where {F} = f(M, pivot; kws...)
# `A` as a `Matrix{T}`, and as the same `Symmetric` or `Hermitian` wrapper of one, copied in
# O(nnz) besides filling the dense matrix
_densematrix(A, ::Type{T}) where {T} = copyto!(Matrix{T}(undef, size(A)), A)
_densecopy(A, ::Type{T}) where {T} = _densematrix(A, T)
_densecopy(A::HermOrSym, ::Type{T}) where {T} = _symherm_wrap(A, _densematrix(parent(A), T))
# as LinearAlgebra's `cholcopy`, which takes a complex `Symmetric` matrix as the full matrix
_cholcopy(A) = _densecopy(A, LinearAlgebra.choltype(A))
_cholcopy(A::Symmetric{<:Complex}) = _densematrix(A, LinearAlgebra.choltype(A))
@noinline _throwdensekeywords(f, A, kws) =
    throw(ArgumentError(LazyString("no solver computes the `", f, "` factorization of a ", typeof(A),
        ", which LinearAlgebra's method computes without keywords, not ", _keywordlist(keys(kws)),
        ". Call `", f, "` without keywords, or ", _solveralternative(), ".")))
# the alternative that an error offers for a matrix that no solver takes
_solveralternative() = _suitesparse_loaded() ?
    "convert the matrix to an element and index type that a solver takes" :
    "load SuiteSparse.jl and convert the matrix to an element and index type that its solvers take"

# ---- `lq`, through `qr` ----

"""
    lq(A::SparseMatrixCSC; alg, kws...) -> F

Compute the LQ factorization of a sparse matrix `A` as the adjoint of the sparse QR
factorization of `A'`, that is `qr(A'; alg, kws...)'`. With SuiteSparse.jl, `F` is an
`AdjointQRSparse`, and the keywords are those of its `qr`; for a matrix whose `qr`
[`SparseArrays.GenericSparseQR`](@ref) computes, `F` is the adjoint of a
[`SparseArrays.SparseQR`](@ref), and the keywords are those of that solver. A view, an
adjoint, a transpose, or a `Symmetric` or `Hermitian` wrapper of a sparse matrix has the
factorization of the sparse matrix it equals.

The factorization `F` satisfies `A[F.prow, F.pcol] == F.L * F.Q`, where `F.L` is a lower
triangular sparse matrix and `F.Q` the adjoint of the `Q` of the QR factorization, which is
square; as for dense `lq`, `Matrix(F.Q)` is its first `minimum(size(A))` rows. `F \\ b`
solves the underdetermined system `A * x == b` for a wide `A` and returns the minimum-norm
solution, as for dense `lq`. When `A` is rank deficient and the system has no solution, it
returns the minimum-norm least-squares solution, as dense `\\` does. `F'` is the QR
factorization of `A'`, and `lq(A')` reuses `qr(A)` without a copy.

# Examples
```jldoctest
julia> A = sparse([1.0 0 1 0; 0 1 0 1]);

julia> F = lq(A);

julia> F.L * F.Q ≈ A[F.prow, F.pcol]
true

julia> F \\ [1.0, 2.0] ≈ Matrix(A) \\ [1.0, 2.0]
true
```
"""
function lq(A::SparseMaybeWrappedOrView; alg::Union{Nothing,SparseSolver} = nothing, kws...)
    solver = alg === nothing ? _defaultsolver(qr, _solvertype(qr, A)) : alg
    solver === nothing && return _unsolved(lq, A; kws...)
    solver isa DenseSolver && return _denselq(A; kws...)
    return adjoint(qr(lqadjoint(A); alg, kws...))
end
# `A'` as a matrix that `qr` takes: the parent of an adjoint and a matrix that is its own
# adjoint as they are, and any other form as one copy of the adjoint of the matrix it equals
lqadjoint(A::Adjoint{<:Any,<:SparseMatrixCSCOrSubArray}) = parent(A)
lqadjoint(A::RealHermSymComplexHerm) = A
lqadjoint(A::AbstractSparseMatrixCSC) = copy(adjoint(A))
function lqadjoint(A)
    S = SparseMatrixCSC(A)
    return copy(adjoint(S))
end

# LinearAlgebra's `lq` of a dense copy, where `DenseSolver` is asked for its `qr`
function _denselq(A; kws...)
    isempty(kws) || _throwdensekeywords(lq, A, kws)
    return LinearAlgebra.lq!(_densematrix(A, LinearAlgebra.lq_eltype(eltype(A))))
end


# ---- Solving with a factorization ----

"""
    SparseArrays.SparseFactorization{T,Ti} <: LinearAlgebra.Factorization{T}

Optional supertype of the factorization of a sparse matrix, square or rectangular, with
element type `T` and index type `Ti`, that a solver returns. A subtype defines `size` and
[`SparseArrays.sparse_ldiv!`](@ref), and gets from it `ldiv!`, `\\` and `/` for the
factorization, its adjoint and its transpose, with a dense or a sparse right-hand side of any
element type, and for a square matrix `ldiv!(F, B)` and `rdiv!(B, F)`, which solve in place.

Each further method that a subtype defines gives it more:

| A subtype defines | SparseArrays gives |
|:---|:---|
| [`SparseArrays.sparse_ldiv`](@ref) | the solve of a sparse right-hand side without making it dense |
| `LinearAlgebra.Factorization{S}(F)`, or [`SparseArrays.sparse_ldiv_widens`](@ref) | solves in a wider eltype than that of `F`, below |
| [`SparseArrays.sparse_workspace`](@ref) | `ldiv!` and `rdiv!` that solve without allocating |
| [`SparseArrays.sparse_refactorize!`](@ref) | `lu!`, `cholesky!`, `ldlt!` and `qr!` |
| `LinearAlgebra.logabsdet`, and where it helps `LinearAlgebra.det` | `det`, `logdet` and `logabsdet` of `F'` and `transpose(F)` |
| `LinearAlgebra.rank` | `rank` of `F'` and `transpose(F)` |
| `SparseArrays.rcond` | that of `F'` and `transpose(F)` |
| [`SparseArrays.sparse_lowrankupdate!`](@ref), [`SparseArrays.sparse_lowrankdowndate!`](@ref) and `copy` | `lowrankupdate!`, `lowrankdowndate!`, `lowrankupdate` and `lowrankdowndate` |
| `copy` | `copy` of `F'` and `transpose(F)` |
| [`SparseArrays.sparse_qmul!`](@ref), and where it helps [`SparseArrays.sparse_rmulq!`](@ref) | every product with the `Q` of a QR factorization, which it returns as a [`SparseArrays.SparseQ`](@ref) |
| [`SparseArrays.sparse_qdet`](@ref) | `det` of that `Q` |
| `LinearAlgebra.issuccess`, for a factorization that can fail | `issuccess` of `F'` and `transpose(F)` |

`F \\ B`, `B / F` and `ldiv!(X, F, B)`, for a dense `B` whose solution or `X` has a wider
floating-point eltype `S` than `F`, such as a `B` of `Float64` and a factorization in
`Float32`, first convert `F` with `LinearAlgebra.Factorization{S}(F)`, as for a dense
factorization. A subtype in a narrower eltype than `Float64` or `ComplexF64` defines that
conversion, unless its `sparse_ldiv!` takes arrays of any eltype, which it declares with
[`SparseArrays.sparse_ldiv_widens`](@ref).

SparseArrays takes no lock around a solve, so several tasks can solve with one factorization
at the same time, and then call `sparse_ldiv!`, `size` and `Factorization{S}(F)` on it at
the same time. Every method that a solve calls is written for that: it changes nothing of
`F` that a caller can read, and keeps its scratch space in the call, or in a workspace
passed as a keyword, which each task makes its own with
[`SparseArrays.sparse_workspace`](@ref). A factorization may complete itself on first use:
the first solve that needs something derived from the factors, such as a second
factorization, may compute it and keep it in `F` for the later ones. It is then stored
atomically, so that another task finds none or all of it, and tasks that compute it at the
same time store the same. `copy(F)` and `Factorization{S}(F)` need not carry it over: what
they return computes it again on first use. `sparse_refactorize!` writes `F`, and
SparseArrays never calls it while another task uses `F`; a user must not either.

A subtype defines the functions that the table names without a link, and `size`,
`getproperty` for its factors, `LinearAlgebra.isposdef` and `LinearAlgebra.aliasparts`, as
any factorization does: for its own type, and not for `F'` or `transpose(F)`. Three of
them have more to say. Several tasks can call each with one `F` at the same time, as above,
and without a method each throws an `ArgumentError`.

* `LinearAlgebra.logabsdet(F)` returns `(d, s)` as `logabsdet(A)` gives them for the square
  matrix `A` that `F` factorizes: `d` is real, and `s` has the eltype `T`, or its real type
  for a solver whose determinants are real. `det(F)` and `logdet(F)` are then those of
  LinearAlgebra for any factorization: `det(F)` is `exp(d) * s`, which rounds, and is `Inf`
  or zero where the determinant is beyond the range of its type. A solver that computes
  the determinant another way, such as the product of the pivots, which is exact for a
  rational eltype, also defines `LinearAlgebra.det(F)`. A factorization of a rectangular
  matrix throws a `DimensionMismatch`, as `LinearAlgebra.checksquare(F)` does. One that
  failed, where `issuccess(F)` is `false`, returns what LinearAlgebra's factorization of
  the same kind returns, such as `(-Inf, 0)` for a singular LU factorization, or throws as
  it throws.
* `LinearAlgebra.rank(F)` returns as an `Int` the numerical rank of `A`, as the solver found
  it with the tolerance given to the factorization, such as the keyword `tol` of `qr`, and
  takes no keyword. A factorization that reveals the rank, such as a QR factorization
  with column pivoting, defines it, and one that does not, such as LU, defines none.
  `rank(A; tol)` of a sparse matrix is `rank(qr(A; tol))`.
* [`SparseArrays.rcond`](@ref)`(F)` returns the solver's own estimate of the reciprocal
  condition number of `A`.

A subtype defines no method of `\\`, `/`, `ldiv!`, `rdiv!`, `lu!`, `cholesky!`, `ldlt!`, `qr!`, the
low-rank updates or a product with its `Q`. Those of SparseArrays serve `F`, `F'` and
`transpose(F)`, with arrays of any kind and eltype, and call the methods of the table that
have a link: a method of one of them that a subtype defined for itself would serve `F` with
the arrays it names alone, and leave the rest to throw.

A factorization from a default solver supports more, which
[`SparseArrays.sparse_solver_default`](@ref) lists.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
abstract type SparseFactorization{T,Ti<:Integer} <: Factorization{T} end

"""
    SparseArrays.sparse_ldiv!(X, F::SparseArrays.SparseFactorization{T}, B, op; kws...) -> X

Solve `op(A) * X = B` for the matrix `A` that `F` factorizes, where `op` is `identity`,
`adjoint` or `transpose`. For a rectangular `A`, `X` is the solution that the solver defines,
such as the least-squares solution of an overdetermined system. `X` and `B` are vectors or
matrices of element type `T` with as many columns as each other: `B` has `size(op(A), 1)`
rows and `X` has `size(op(A), 2)`. Both are in the memory of the host and in the layout of
LAPACK, an `Array` or a view of one: their columns have unit stride, and each starts at
least as many elements after the one before as the array has rows. A right-hand side or an
output of any other kind, such as an array on a device, is copied to an `Array` for the
call. For a square `A` they are either the same array, to solve in place, or do not overlap;
for a rectangular one they do not overlap. A method writes `X` only: a `B` that is not `X`
can be the array of the caller of `\\` or `ldiv!`, and is left as it is. The keywords are
those of the user's call of `ldiv!` or `rdiv!`, such as `workspace`, the one that
[`SparseArrays.sparse_workspace`](@ref) gives for `F`, which is passed only when it is not
`nothing`. The output of that call shares no memory with `F` or with them, as
`LinearAlgebra.deepmightalias` tells, so `F` and a workspace define
`LinearAlgebra.aliasparts` for the arrays they hold: every one of them, an array of indices
such as a permutation as well as the values, since `ldiv!` can be handed any of them as its
output. SparseArrays also checks that a workspace shares no memory with `F`; a method that
reads `B` while it writes its workspace checks those two against each other itself.

A right-hand side of another element type is converted to `T` first, and `F` to a wider
floating-point eltype than its own, as [`SparseArrays.SparseFactorization`](@ref) describes,
if the solution or the output of `ldiv!` has one. A complex right-hand side, for a real `F`,
is solved as its real and imaginary parts, side by side in one matrix. A factorization that
takes `X` and `B` of any element type declares it with
[`SparseArrays.sparse_ldiv_widens`](@ref), and is handed them in a wider one instead.

Several tasks can call it with one `F` at the same time, as
[`SparseArrays.SparseFactorization`](@ref) describes.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
function sparse_ldiv! end

const SparseFactorizationOrWrapped{T} = Union{SparseFactorization{T},
    AdjointFactorization{T,<:SparseFactorization}, TransposeFactorization{T,<:SparseFactorization}}
const AdjOrTransSparseFactorization{T} = Union{AdjointFactorization{T,<:SparseFactorization},
    TransposeFactorization{T,<:SparseFactorization}}

"""
    SparseArrays.sparse_ldiv(F::SparseArrays.SparseFactorization, B::SparseMatrixCSC{S,Ti}, op) -> X::SparseMatrixCSC{S,Ti}

The sparse solution `X` of `op(A) * X = B` for a sparse `B`, as
[`SparseArrays.sparse_ldiv!`](@ref) defines the solution for a dense one. `F \\ B`, `F' \\ B`,
`B / F` and their transposes call it, with a sparse vector as a matrix of one column. `S` is
the eltype of the solution, which is that of `F` unless the right-hand side is complex for a
real `F`, or needs a wider floating-point type, and `Ti` is the index type that those of `F`
and of the right-hand side promote to: `B` arrives converted to both, and `X` is of the type
of `B`, whatever the index type of `F`. `X` stores the nonzero entries of the solution only.

The method for any factorization solves a block of columns at a time with `sparse_ldiv!`,
with each block made dense, where the arrays that `sparse_ldiv!` is handed have the eltype
`S`, or its real part for a complex right-hand side of a real `F`, and makes the whole
right-hand side dense for any other `S`. A solver that can solve with a sparse right-hand side
without making it dense defines a method for its factorization, which may be for some `op`
or `S` only.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
function sparse_ldiv(F::SparseFactorization, B::SparseMatrixCSC{S,Ti}, op::Op) where {S,Ti,Op}
    # the factorization and the eltype of the arrays it is handed, as for a dense right-hand side
    G = _ldivfactor(F, S)
    R = _ldiveltype(G, S)
    R === S || (R <: Real && S === Complex{R}) || return _sparse_solution(op(F) \ Matrix(B), S, Ti)
    return ldiv_in_blocks(G, B, op, R)
end
# The solve a block of columns at a time, so that the dense right-hand side and solution take
# m and n times the width of a block, not of `B`, in arrays of eltype `R`: the eltype `S` of
# the solution, or its real part, with the real parts of a block of `c` columns in the first
# `c` columns and the imaginary parts in the next, as `_solverldiv!` lays them out.
function ldiv_in_blocks(F::SparseFactorization, B::SparseMatrixCSC{S,Ti}, op::Op, ::Type{R}) where {S,Ti,Op,R}
    m, n = op === identity ? size(F) : reverse(size(F))
    size(B, 1) == m ||
        throw(DimensionMismatch(lazy"the factorization solves for $m rows, but the right-hand side has $(size(B, 1))"))
    k = size(B, 2)
    colptr = Vector{Ti}(undef, k + 1)
    colptr[1] = 1
    rowval = Ti[]
    nzval = S[]
    nz = 0
    w = max(1, min(k, _SPARSE_LDIV_BLOCK))
    Y = Matrix{R}(undef, m, blockcolumns(R, S, w))
    X = m == n ? Y : Matrix{R}(undef, n, blockcolumns(R, S, w))
    Bp = getcolptr(B); Bi = getrowval(B); Bx = getnzval(B)
    # one workspace for every block
    wskw = _workspacekw(sparse_workspace(F))
    for j0 in 1:w:k
        c = min(w, k - j0 + 1)
        cols = 1:blockcolumns(R, S, c)
        Yc = view(Y, :, cols)
        fill!(Yc, zero(R))
        for jj in 1:c, p in Bp[j0 + jj - 1]:(Bp[j0 + jj] - 1)
            setblockentry!(Yc, Bx[p], Bi[p], jj, c)
        end
        Xc = m == n ? Yc : view(X, :, cols)
        sparse_ldiv!(Xc, F, Yc, op; wskw...)
        # the entries of the block are counted, so that the solution grows once for each
        nzc = 0
        for jj in 1:c, i in 1:n
            nzc += !iszero(blockentry(S, Xc, i, jj, c))
        end
        nzc < typemax(Ti) - nz || _throw_solution_overflow(Ti)
        resize!(rowval, nz + nzc)
        resize!(nzval, nz + nzc)
        for jj in 1:c
            for i in 1:n
                x = blockentry(S, Xc, i, jj, c)
                if !iszero(x)
                    nz += 1
                    rowval[nz] = i
                    nzval[nz] = x
                end
            end
            colptr[j0 + jj] = nz + 1
        end
    end
    return SparseMatrixCSC{S,Ti}(n, k, colptr, rowval, nzval)
end
const _SPARSE_LDIV_BLOCK = 64
# the columns that a block of `c` right-hand sides of eltype `S` takes in arrays of eltype
# `R`, and its entry `(i, jj)`, written and read
@inline blockcolumns(::Type{S}, ::Type{S}, c::Int) where {S} = c
@inline blockcolumns(::Type{R}, ::Type{Complex{R}}, c::Int) where {R<:Real} = 2c
@inline setblockentry!(Y::AbstractMatrix{S}, v::S, i, jj::Int, c::Int) where {S} = (Y[i, jj] = v; nothing)
@inline setblockentry!(Y::AbstractMatrix{R}, v::Complex{R}, i, jj::Int, c::Int) where {R<:Real} =
    (Y[i, jj] = real(v); Y[i, c + jj] = imag(v); nothing)
@inline blockentry(::Type{S}, X::AbstractMatrix{S}, i::Int, jj::Int, c::Int) where {S} = X[i, jj]
@inline blockentry(::Type{Complex{R}}, X::AbstractMatrix{R}, i::Int, jj::Int, c::Int) where {R<:Real} =
    complex(X[i, jj], X[i, c + jj])

# `F \ B` for a sparse `B`, through `sparse_ldiv`, or for an abstract eltype through the dense
# solve, as for any factorization
function _solversparsediv(F::SparseFactorizationOrWrapped, B::SparseSolveRHS)
    _sparse_rhs_eltypes(F, B) || return F \ Array(B)
    G, op = _solveop(F)
    Bm = _rhs_matrix(B)
    S = _solve_eltype(eltype(G), eltype(Bm))
    Ti = promote_type(_factorindtype(G), _rhs_indtype(Bm))
    return _rhs_shape(sparse_ldiv(G, convert(SparseMatrixCSC{S,Ti}, Bm), op)::SparseMatrixCSC{S,Ti}, B)
end

Base.transpose(F::SparseFactorization) = TransposeFactorization(F)
# as LinearAlgebra unwraps `transpose(F')` of a real `F`
Base.adjoint(F::TransposeFactorization{<:Real,<:SparseFactorization}) = parent(F)
# no factorization is wrapped more than twice: the adjoint of `transpose(F')` of a complex `F`
# is `transpose(F)`, and the transpose of `adjoint(transpose(F))` is `F'`
Base.adjoint(F::TransposeFactorization{T,<:AdjointFactorization{T,<:SparseFactorization}}) where {T<:Complex} =
    transpose(parent(parent(F)))
Base.transpose(F::AdjointFactorization{T,<:TransposeFactorization{T,<:SparseFactorization}}) where {T<:Complex} =
    adjoint(parent(parent(F)))
Base.size(F::SparseFactorizationOrWrapped, d::Integer) = d <= 2 ? size(F)[d] : 1
# the copy of an adjoint or a transpose wraps `copy` of the factorization, which a solver defines
Base.copy(F::AdjointFactorization{<:Any,<:SparseFactorization}) = AdjointFactorization(copy(parent(F)))
Base.copy(F::TransposeFactorization{<:Any,<:SparseFactorization}) = TransposeFactorization(copy(parent(F)))
_factorindtype(::SparseFactorization{<:Any,Ti}) where {Ti} = Ti

# the factorization and the `op` that `sparse_ldiv!` takes for `F`
_solveop(F::SparseFactorization) = (F, identity)
_solveop(F::AdjointFactorization) = (parent(F), adjoint)
_solveop(F::TransposeFactorization) = (parent(F), transpose)

# a dense array that `sparse_ldiv!` takes as it is: the layout of LAPACK, whose columns have
# unit stride and start at least a column apart, in increasing order
_solvable(::Type{T}, X) where {T} = false
_solvable(::Type{T}, X::StridedVecOrMat{T}) where {T} =
    (size(X, 1) <= 1 || stride(X, 1) == 1) && (size(X, 2) <= 1 || stride(X, 2) >= size(X, 1))

function _solverldiv!(X::AbstractVecOrMat, F::SparseFactorizationOrWrapped, B::AbstractVecOrMat;
                      workspace = nothing, kws...)
    # a workspace is for `F` in its own eltype, and `F` converted to a wider one takes none
    ws = _converts(F, eltype(X)) ? nothing : workspace
    kws = (; _workspacekw(ws)..., kws...)
    G, op = _solveop(_ldivfactor(F, eltype(X)))
    # the eltype of the arrays that `sparse_ldiv!` is handed
    T = _ldiveltype(G, eltype(X))
    require_one_based_indexing(X, B)
    m, n = size(F)
    size(B, 1) == m ||
        throw(DimensionMismatch(lazy"$(nameof(typeof(G))) is $m×$n, but the right-hand side has $(size(B, 1)) rows"))
    # a vector output takes the solution of a matrix of one column, as CHOLMOD's `ldiv!` did
    sizeX = B isa AbstractVector ? (n,) : (n, size(B, 2))
    size(X, 1) == n && size(X, 2) == size(B, 2) ||
        throw(DimensionMismatch(lazy"the output has size $(size(X)), but the solution has size $sizeX"))
    # the solve writes X while it reads F and the keywords, such as a workspace, through every path
    LinearAlgebra.checkaliasing(X, G)
    foreach(v -> LinearAlgebra.checkaliasing(X, v), values(kws))
    # and it writes the workspace while it reads F
    _checkworkspace(ws, G)
    # a solver is handed a vector or a matrix for both; another output is written from a copy
    if _solvable(T, X) && _solvable(T, B) && ndims(X) == ndims(B)
        # copy rather than unalias: unaliasing a view copies its whole parent
        X !== B && Base.mightalias(X, B) && (B = copy(B))
        sparse_ldiv!(X, G, B, op; kws...)
    elseif T <: Real && eltype(X) <: Complex
        k = size(B, 2)
        Y = Matrix{T}(undef, m, 2k)
        for j in 1:k, i in 1:m
            Y[i, j] = real(B[i, j])
            Y[i, k + j] = imag(B[i, j])
        end
        # a square system is solved in place
        Z = m == n ? Y : Matrix{T}(undef, n, 2k)
        sparse_ldiv!(Z, G, Y, op; kws...)
        W = complex.(view(Z, :, 1:k), view(Z, :, k+1:2k))
        _checkconvertible(eltype(X), W)
        copysolution!(X, W)
    else
        # B is converted, and the solution checked to convert, before X is written
        Y = copyto!(Array{T}(undef, size(B)), B)
        Z = m == n ? Y : Array{T}(undef, sizeX)
        sparse_ldiv!(Z, G, Y, op; kws...)
        _checkconvertible(eltype(X), Z)
        copysolution!(X, Z)
    end
    return X
end
# The dense solution `Z` into the output `X`, as `copyto!(X, Z)` writes it. For a sparse
# matrix, or the adjoint or transpose of one, as `rdiv!` solves into, `copyto!` stores one
# entry at a time, each moving the entries stored after it: these store the same entries
# at once.
copysolution!(X, Z) = copyto!(X, Z)
copysolution!(X::SparseMatrixCSC, Z::AbstractMatrix) = storedense!(X, Z)
copysolution!(X::AdjOrTrans{<:Any,<:SparseMatrixCSC}, Z::AbstractMatrix) =
    (storedense!(parent(X), wrapperop(X)(Z)); X)
# `X[i, j] = Z[i, j]` for every entry of a `Z` whose entries convert, in one pass: an entry
# that `X` stores keeps its place, and another is stored unless it is the implicit zero, as
# `setindex!` decides. `X` is written once the entries are counted.
function storedense!(X::SparseMatrixCSC{Tv,Ti}, Z::AbstractMatrix) where {Tv,Ti}
    m, n = size(X)
    size(Z) == (m, n) ||
        throw(DimensionMismatch(lazy"the output has size $(size(X)), but the solution has size $(size(Z))"))
    colptr = getcolptr(X); rowval = getrowval(X); nzval = nonzeros(X)
    newptr = Vector{Int}(undef, n + 1)
    newrowval = Ti[]
    newnzval = Tv[]
    sizehint!(newrowval, length(rowval))
    sizehint!(newnzval, length(rowval))
    for j in 1:n
        newptr[j] = length(newrowval) + 1
        k, kend = Int(colptr[j]), Int(colptr[j + 1]) - 1
        for i in 1:m
            v = convert(Tv, Z[i, j])
            stored = k <= kend && rowval[k] == i
            stored && (k += 1)
            if stored || !_isimplicitzero(v, Tv)
                push!(newrowval, i)
                push!(newnzval, v)
            end
        end
    end
    newptr[n + 1] = length(newrowval) + 1
    _checknnzfits(Ti, length(newrowval))
    copyto!(colptr, newptr)
    copyto!(resize!(rowval, length(newrowval)), newrowval)
    copyto!(resize!(nzval, length(newnzval)), newnzval)
    return X
end

# The eltype in which `\`, `/` and `ldiv!` solve with the factorization `F` of eltype `T` for
# a solution of eltype `S`: a wider floating-point eltype than `T`, as dense `\` converts its
# factorization and dense `ldiv!` computes in the eltype of its output, rather than rounding the
# right-hand side to `T`. A real factorization stays real for a complex solution. An `F` whose
# `sparse_ldiv!` takes arrays of any eltype, as that of `SparseLU` does, solves in the eltype
# that `T` and `S` promote to, as a dense `LU` of any eltype does.
_ldiveltype(F, ::Type{S}) where {S} =
    sparse_ldiv_widens(F) ? promote_type(eltype(F), S) : _ldiveltype(eltype(F), S)
function _ldiveltype(::Type{T}, ::Type{S}) where {T,S}
    R = promote_type(T, S)
    R = T <: Real && R <: Complex ? real(R) : R
    return R !== T && R <: BlasFloat ? R : T
end
# The factorization that solves in that eltype: `F` converted to it, unless its `sparse_ldiv!`
# takes arrays of any eltype, which then saves a copy of the factors at every solve.
_ldivfactor(F, ::Type{S}) where {S} = _converts(F, S) ? Factorization{_ldiveltype(F, S)}(F) : F
_converts(F, ::Type{S}) where {S} = !(_ldiveltype(F, S) === eltype(F) || sparse_ldiv_widens(F))

"""
    SparseArrays.sparse_ldiv_widens(F::SparseArrays.SparseFactorization) -> Bool

Whether the [`SparseArrays.sparse_ldiv!`](@ref) of `F` takes an `X` and a `B` of any element
type that the eltype of `F` promotes to, not only of its own. It is `false` unless a solver
defines it as `true` for its factorization. `\\`, `/`, `ldiv!` and `rdiv!` then hand
`sparse_ldiv!` arrays of the eltype that the eltype of `F` and that of the solution, or of
the output of `ldiv!`, promote to, instead of converting `F` with
`LinearAlgebra.Factorization{S}(F)`. A solve then makes no copy of the factors, and does not
round a right-hand side of an eltype that `F` is not converted to, such as `BigFloat`, to
that of `F`. A complex right-hand side, for a real `F`, is handed over in complex arrays,
and the `workspace` of the call is passed on whatever the eltype of the arrays.

The answer depends on the type of `F` only, and `F'` and `transpose(F)` answer as `F`.
Products with a [`SparseArrays.SparseQ`](@ref) do not ask: they convert `F` and the operand
as [`SparseArrays.sparse_qmul!`](@ref) describes.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
sparse_ldiv_widens(F::SparseFactorization) = false
sparse_ldiv_widens(F::Union{AdjointFactorization{<:Any,<:SparseFactorization},
                            TransposeFactorization{<:Any,<:SparseFactorization}}) =
    sparse_ldiv_widens(parent(F))

# `F \ B` and `B / F` for a dense `B`, of any shape. For a square `F` these give what
# LinearAlgebra's `ldiv!` and `rdiv!` of a copy of `B` give.
function _solverdiv(F::SparseFactorizationOrWrapped, B::AbstractVecOrMat)
    require_one_based_indexing(B)
    S = promote_op(\, eltype(F), eltype(B))
    G = _ldivfactor(F, S)
    X = similar(B, S, B isa AbstractVector ? (size(G, 2),) : (size(G, 2), size(B, 2)))
    # a sparse `B` that is no `SparseSolveRHS`, such as a `Symmetric` one or a view of rows,
    # is solved as its sparse copy is, a block of columns at a time
    X isa Union{SparseMatrixCSC,SparseVector} && _sparse_rhs_eltypes(F, B) &&
        return convert(typeof(X), _solversparsediv(F, sparse(B)))
    return ldiv!(X, G, B)
end
function _solverrdiv(B::AbstractMatrix, F::SparseFactorizationOrWrapped)
    require_one_based_indexing(B)
    S = promote_op(/, eltype(B), eltype(F))
    G = _ldivfactor(F, S)
    checkrdivcolumns(B, G)
    X = similar(B, S, (size(B, 1), size(G, 1)))
    # a sparse `B` that is no `SparseRDivLHS`, as in `_solverdiv`
    X isa SparseMatrixCSC && _sparse_rhs_eltypes(F, B) &&
        return convert(typeof(X), _factorization_rdiv(sparse(B), F))
    # X * G == B is G' * X' == B', or with transposes where that unwraps `G`, as `rdiv!` solves it
    if G isa AdjointFactorization
        ldiv!(adjoint(X), parent(G), _columns(adjoint(B)))
    else
        ldiv!(transpose(X), transpose(G), _columns(transpose(B)))
    end
    return X
end
checkrdivcolumns(B, F) = size(B, 2) == size(F, 2) ||
    throw(DimensionMismatch(lazy"the right-hand side has $(size(B, 2)) columns, but the factorization is $(size(F, 1))×$(size(F, 2))"))
# the adjoint or transpose of a row vector unwraps to a vector, which is one column here
_columns(B::AbstractVector) = reshape(B, :, 1)
_columns(B::AbstractMatrix) = B

# The outputs of `ldiv!` and `rdiv!`: arrays that can hold any solution, so that a call with
# another, such as a structured matrix or a sparse matrix with a fixed pattern, throws before
# it writes, as the products with `Q` do. They are the arrays that store every entry and the
# sparse matrices and vectors, and the views, reshapes, adjoints and transposes of those.
holdsany(::Union{DenseArray,SparseMatrixCSC,SparseVector}) = true
holdsany(X::Union{SubArray,Base.ReshapedArray,Base.ReinterpretArray,PermutedDimsArray,AdjOrTrans}) =
    holdsany(parent(X))
holdsany(X) = false
checksolveoutput(X) = holdsany(X) ? nothing : throw_solveoutput(X)
@noinline throw_solveoutput(X) =
    throw(ArgumentError(lazy"a solve cannot write its solution to a $(typeof(X)), which may not store every entry of it; solve into an `Array` or a `SparseMatrixCSC`, or with `\` or `/`"))

ldiv!(F::SparseFactorizationOrWrapped, B::AbstractVecOrMat; kws...) =
    (checksquare(F); checksolveoutput(B); _solverldiv!(B, F, B; kws...))
# for a vector and for a matrix, as specific as LinearAlgebra's methods for any factorization
ldiv!(X::AbstractVector, F::SparseFactorizationOrWrapped, B::AbstractVector; kws...) =
    (checksolveoutput(X); _solverldiv!(X, F, B; kws...))
ldiv!(X::AbstractMatrix, F::SparseFactorizationOrWrapped, B::AbstractMatrix; kws...) =
    (checksolveoutput(X); _solverldiv!(X, F, B; kws...))
ldiv!(X::AbstractVecOrMat, F::SparseFactorizationOrWrapped, B::AbstractVecOrMat; kws...) =
    (checksolveoutput(X); _solverldiv!(X, F, B; kws...))
rdiv!(B::AbstractMatrix, F::SparseFactorizationOrWrapped; kws...) =
    (checksolveoutput(B); _rdiv_factorization!(B, F; kws...))
# `\` and `/` for each form of factorization, as specific as LinearAlgebra's methods for it,
# for a complex right-hand side of a real factorization among them
for W in (:(SparseFactorization{T}), :(AdjointFactorization{T,<:SparseFactorization}),
          :(TransposeFactorization{T,<:SparseFactorization}))
    @eval begin
        \(F::$W, B::AbstractVecOrMat) where {T} = _solverdiv(F, B)
        \(F::$W, B::VecOrMat{Complex{T}}) where {T<:BlasReal} = _solverdiv(F, B)
        \(F::$W, B::SparseSolveRHS) where {T} = _solversparsediv(F, B)
        /(B::AbstractMatrix, F::$W) where {T} = _solverrdiv(B, F)
        /(B::Union{Matrix{Complex{T}},AdjOrTrans{Complex{T},Vector{Complex{T}}}}, F::$W) where {T<:BlasReal} =
            _solverrdiv(B, F)
        /(B::SparseRDivLHS, F::$W) where {T} = _factorization_rdiv(B, F)
    end
end
/(B::Matrix{Complex{T}}, F::AdjointFactorization{T,<:SparseFactorization}) where {T<:BlasReal} =
    _solverrdiv(B, F)
/(B::Adjoint{Complex{T},Vector{Complex{T}}}, F::AdjointFactorization{T,<:SparseFactorization}) where {T<:BlasReal} =
    _solverrdiv(B, F)
/(B::Transpose{Complex{T},Vector{Complex{T}}}, F::TransposeFactorization{T,<:SparseFactorization}) where {T<:BlasReal} =
    _solverrdiv(B, F)

# `transpose(F')` and `adjoint(transpose(F))` of a complex factorization are `conj(F)`, which
# no solver takes, and which `factorize` returns for the transpose of a wide complex matrix:
# `conj(F) * X = B` is `F * conj(X) = conj(B)`. A solve with one conjugates a copy of its
# right-hand side, solves with `F`, and conjugates the solution, here and nowhere else. In
# place it solves in that copy, so that a solve that throws leaves `B` untouched. `\` and `/`
# are for a complex eltype, which LinearAlgebra's methods for a real one cannot meet.
for W in (:(AdjointFactorization{T,<:TransposeFactorization{T,<:SparseFactorization}}),
          :(TransposeFactorization{T,<:AdjointFactorization{T,<:SparseFactorization}}))
    @eval begin
        \(F::$W, B::AbstractVecOrMat) where {T<:Complex} = conjldiv(parent(parent(F)), B)
        /(B::AbstractMatrix, F::$W) where {T<:Complex} = conjrdiv(B, parent(parent(F)))
        ldiv!(F::$W, B::AbstractVecOrMat; kws...) where {T} =
            copyto!(B, conjsolution!(ldiv!(parent(parent(F)), conj(B); kws...)))
        # for a vector and for a matrix, as for `F` itself
        ldiv!(X::AbstractVector, F::$W, B::AbstractVector; kws...) where {T} =
            conjsolution!(ldiv!(X, parent(parent(F)), conj(B); kws...))
        ldiv!(X::AbstractMatrix, F::$W, B::AbstractMatrix; kws...) where {T} =
            conjsolution!(ldiv!(X, parent(parent(F)), conj(B); kws...))
        ldiv!(X::AbstractVecOrMat, F::$W, B::AbstractVecOrMat; kws...) where {T} =
            conjsolution!(ldiv!(X, parent(parent(F)), conj(B); kws...))
    end
end
# `conj(F) \ B` and `B / conj(F)`. A sparse `B` that `\` and `/` with `F` solve as its sparse
# copy, such as a `Symmetric` one or a view of rows, is solved as that copy here too, and the
# solution has the type they return: `conj` of such a `B` may be a dense matrix.
function conjldiv(F, B::AbstractVecOrMat)
    if !(B isa SparseSolveRHS) && _sparse_rhs_eltypes(F, B)
        X = similar(B, promote_op(\, eltype(F), eltype(B)), map(zero, size(B)))
        X isa Union{SparseMatrixCSC,SparseVector} &&
            return convert(typeof(X), conjsolution!(F \ conj(sparse(B))))
    end
    return conjsolution!(F \ conj(B))
end
function conjrdiv(B::AbstractMatrix, F)
    if !(B isa SparseRDivLHS) && _sparse_rhs_eltypes(F, B)
        X = similar(B, promote_op(/, eltype(B), eltype(F)), (0, 0))
        if X isa SparseMatrixCSC
            checkrdivcolumns(B, F)
            return convert(typeof(X), conjsolution!(conj(sparse(B)) / F))
        end
    end
    return conjsolution!(conj(B) / F)
end
# the conjugate of a solution in place, which for a sparse one is that of its stored entries
conjsolution!(X::Union{SparseMatrixCSC,SparseVector}) = (map!(conj, nonzeros(X), nonzeros(X)); X)
conjsolution!(X) = map!(conj, X, X)


# ---- Workspaces ----

"""
    SparseArrays.sparse_workspace(F) -> workspace

The scratch space with which `ldiv!(X, F, B; workspace)`, `ldiv!(F, B; workspace)` and
`rdiv!(B, F; workspace)` solve without allocating, for a
`SparseArrays.SparseFactorization` `F`, its adjoint or its transpose, or `nothing`
for a factorization that needs none. One workspace serves `F`, `F'` and `transpose(F)`, `F`
after it is refactorized with `lu!`, `cholesky!`, `ldlt!` or `qr!`, and any other factorization of
the same type, element type and index type, growing on its first solve with a larger one.

A solve with a dense `X` and `B` of the element type of `F`, whose columns have unit stride,
then allocates nothing for most solvers. Another `X` or `B` is solved through a copy, which
allocates. So is the `B` of `rdiv!`, whose rows are the right-hand sides, unless it is the
adjoint or the transpose of such a matrix, as in `rdiv!(X', F; workspace)`. Where the
solution has a wider element type than `F`, such as `Float64` for a
`Float32` factorization, `F` is converted to it and the workspace is not used, unless `F`
solves in a wider element type itself, as `SparseArrays.sparse_ldiv_widens` tells.

```julia
F = lu(A)
ws = SparseArrays.sparse_workspace(F)
for b in eachcol(B)
    ldiv!(x, F, b; workspace = ws)
end
```

A solve writes its workspace, so tasks that solve with one `F` at the same time each make
their own: one workspace shared by two of them gives wrong results, without an error.

```julia
@sync for cols in Iterators.partition(axes(B, 2), cld(size(B, 2), Threads.nthreads()))
    Threads.@spawn begin
        ws = SparseArrays.sparse_workspace(F)
        for j in cols
            ldiv!(view(X, :, j), F, view(B, :, j); workspace = ws)
        end
    end
end
```

A solver defines a method for its factorization, which several tasks can call with one `F`
at the same time, and its
`SparseArrays.sparse_ldiv!` takes the workspace as the keyword `workspace`. Without
a method it is `nothing`, and `sparse_ldiv!` is passed no `workspace` then.
SparseArrays throws an `ArgumentError` for a workspace that shares memory with the output of
a solve or with `F`, as `SparseArrays.sparse_ldiv!` describes.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
sparse_workspace(F::SparseFactorization) = nothing
sparse_workspace(F::Union{AdjointFactorization{<:Any,<:SparseFactorization},
                          TransposeFactorization{<:Any,<:SparseFactorization}}) = sparse_workspace(parent(F))
# the keywords that hand a workspace to `sparse_ldiv!`: none for `nothing`
_workspacekw(::Nothing) = (;)
_workspacekw(ws) = (; workspace = ws)
# Throws if the workspace shares memory with the factorization `F`, which a solve reads while
# it writes the workspace. `_solverldiv!` checks the output against every keyword, the
# workspace among them, and a `sparse_ldiv!` that reads the right-hand side while it writes
# its workspace checks those two, which only the solver can tell: one message serves all three.
_checkworkspace(::Nothing, F) = nothing
@inline function _checkworkspace(ws, F)
    LinearAlgebra.deepmightalias(ws, F) && _throw_workspace_aliasing()
    return nothing
end
@noinline _throw_workspace_aliasing() =
    throw(ArgumentError("the workspace must not share memory with the output, the right-hand side or the factorization"))

# The workspace of the factorizations written in Julia: one vector, which a solve in the
# eltype `T` of the factorization permutes a column of the right-hand side into. A solve in
# another eltype, or without a workspace, allocates its own with `_scratch`.
struct ScratchWorkspace{T}
    y::Vector{T}
end
LinearAlgebra.aliasparts(ws::ScratchWorkspace) = (ws.y,)
_scratch(ws::ScratchWorkspace{T}, ::Type{T}, n::Int) where {T} = resize!(ws.y, n)
_scratch(ws, ::Type{T}, n::Int) where {T} = Vector{T}(undef, n)


# ---- Determinants ----

# A solver defines `LinearAlgebra.logabsdet`, and where it helps `LinearAlgebra.det`, for its
# own factorization, as the docstring of `SparseFactorization` asks. `det` and `logdet` of
# one that defines `logabsdet` alone are LinearAlgebra's methods for any `Factorization`.
# The methods here give those of `F'` and `transpose(F)`, and the error of a factorization
# that defines none.
LinearAlgebra.logabsdet(F::SparseFactorization) =
    (checksquare(F); throw(ArgumentError(lazy"a $(typeof(F)) does not compute its determinant")))

# the determinant of the adjoint is the conjugate, and that of the transpose the same
function LinearAlgebra.logabsdet(F::AdjOrTransSparseFactorization)
    G, op = _solveop(F)
    checksquare(G)
    d, s = logabsdet(G)
    return d, op === adjoint ? conj(s) : s
end
function LinearAlgebra.det(F::AdjOrTransSparseFactorization)
    G, op = _solveop(F)
    checksquare(G)
    d = det(G)
    return op === adjoint ? conj(d) : d
end
LinearAlgebra.issuccess(F::AdjOrTransSparseFactorization; kws...) = issuccess(parent(F); kws...)


# ---- Rank and the reciprocal condition number ----

# A solver whose factorization reveals the rank defines `LinearAlgebra.rank` for it. The
# tolerance is the factorization's, so `rank` of `F` takes no `atol` or `rtol`.
LinearAlgebra.rank(F::SparseFactorization) = Int(sparse_rank(F))
LinearAlgebra.rank(F::AdjOrTransSparseFactorization) = Int(rank(parent(F)))

"""
    SparseArrays.rcond(F::SparseArrays.SparseFactorization) -> Real

The solver's own estimate of the reciprocal condition number of the matrix `A` that `F`
factorizes, between `0` for a singular matrix and `1`. It costs little, as the solver
computes it with the factorization, but its accuracy depends on the solver. Those of CHOLMOD
and UMFPACK are the ratio of the smallest to the largest entry on the diagonal of a factor,
and can be off by orders of magnitude in either direction; `1 / cond(A, 1)` of the sparse
matrix `A` estimates the reciprocal condition number in the 1-norm far better, for about the
cost of another factorization. Use `rcond` to detect a singular or badly conditioned
factorization, not to measure conditioning.

`rcond(F')` and `rcond(transpose(F))` return `rcond(F)`. That is the solver's estimate for
`A`, which names no norm: the reciprocal condition numbers of `A` and its transpose are the
same in the 2-norm, but in the 1-norm that of the transpose is that of `A` in the ∞-norm.

A solver that computes such an estimate defines a method for its factorization, which
several tasks can call with one `F` at the same time, and says in its documentation how it
estimates and in which norm. A
factorization without one throws an `ArgumentError`. `cond` of a sparse matrix does not
call it.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
rcond(F::SparseFactorization) =
    throw(ArgumentError(lazy"a $(typeof(F)) has no estimate of the reciprocal condition number of the matrix it factorizes. Call `cond(A, 1)` of the sparse matrix `A`."))
rcond(F::AdjOrTransSparseFactorization) = rcond(parent(F))

# The SuiteSparse.jl that Julia ships defines the determinants, the rank and the estimate
# of its factorizations under these four names, the hooks that the methods above replace.
# Three are those functions under another name, so that its methods are theirs; the rank
# it returns is of the index type, so `rank` converts it. They are not public, and go once
# Julia ships a SuiteSparse.jl that does not name them.
const sparse_logabsdet = LinearAlgebra.logabsdet
const sparse_det = LinearAlgebra.det
const sparse_rcond = rcond
sparse_rank(F::SparseFactorization) =
    throw(ArgumentError(lazy"a $(typeof(F)) does not reveal the rank of the matrix it factorizes. Call `rank(A)` of the sparse matrix `A`, which factorizes it with `qr`."))


# ---- Low-rank updates ----

"""
    SparseArrays.sparse_lowrankupdate!(F::SparseArrays.SparseFactorization{T,Ti}, C::SparseMatrixCSC{T,Ti}) -> F

Change `F`, the factorization of a Hermitian matrix `A`, in place into one of `A + C*C'`,
without factorizing that matrix anew. `C` has as many rows as `A` and any number of columns.
`lowrankupdate!(F, C)` and `lowrankupdate(F, C)` call it, for a vector or a matrix `C`, dense
or sparse, of any element type, converted to a `SparseMatrixCSC` with the element and index
types of `F`: a vector is a matrix of one column, and a `C` of that type already is passed
as it is. `C` may be the caller's own matrix, so the method must not change it. The kind of
factorization may change, such as an LLᵀ factorization into an LDLᵀ one, but `F` stays a
factorization of the modified matrix.

`lowrankupdate(F, C)` calls it on a copy of `F`: `copy(F)`, which a solver that defines this
method also defines, or `LinearAlgebra.Factorization{S}(F)` for a `C` whose eltype widens that
of `F` to a wider floating-point eltype `S`, as `\\` widens `F`.

A solver defines it for a factorization that it can update. Without a method,
`lowrankupdate!(F, C)` throws an `ArgumentError`; `lowrankupdate(F, C)` first copies `F`, so it
throws that error too, or a `MethodError` for a factorization that defines no `copy`.
SparseArrays never calls it while another task uses `F`; a user must not either.
[`SparseArrays.sparse_lowrankdowndate!`](@ref) is the downdate.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
sparse_lowrankupdate!(F::SparseFactorization, C) =
    throw(ArgumentError(lazy"a $(typeof(F)) cannot be updated by a low-rank modification of its matrix. Compute a new factorization of the modified matrix instead."))

"""
    SparseArrays.sparse_lowrankdowndate!(F::SparseArrays.SparseFactorization{T,Ti}, C::SparseMatrixCSC{T,Ti}) -> F

Change `F`, the factorization of a Hermitian matrix `A`, in place into one of `A - C*C'`,
without factorizing that matrix anew. `lowrankdowndate!(F, C)` and `lowrankdowndate(F, C)`
call it, with `C` and on a copy of `F` as for [`SparseArrays.sparse_lowrankupdate!`](@ref).

`A - C*C'` may be indefinite or singular even when `A` is positive definite. The solver
documents what `F` is then: a factorization that represents an indefinite matrix, such as an
LDLᵀ one, may stay valid, and one that cannot represent the result throws or leaves
`issuccess(F) == false`.

A solver defines it for a factorization that it can downdate; without a method, the calls
throw as for [`SparseArrays.sparse_lowrankupdate!`](@ref). SparseArrays never calls it while
another task uses `F`; a user must not either.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
sparse_lowrankdowndate!(F::SparseFactorization, C) =
    throw(ArgumentError(lazy"a $(typeof(F)) cannot be downdated by a low-rank modification of its matrix. Compute a new factorization of the modified matrix instead."))

# `hook!` is `sparse_lowrankupdate!` or `sparse_lowrankdowndate!`. `C` is checked and
# converted before `F` changes, so a `C` that does not convert leaves `F` as it was.
function _lowrankmodify!(hook!::H, F::SparseFactorization{T,Ti}, C::AbstractArray) where {H,T,Ti}
    _lowrankcheck(F, C)
    hook!(F, _lowrankmatrix(SparseMatrixCSC{T,Ti}, C))
    return F
end
# a copy of `F`, in a wider floating-point eltype for a wider `C`, as `\` widens `F`
function _lowrankmodify(hook!::H, F::SparseFactorization{T}, C::AbstractArray) where {H,T}
    _lowrankcheck(F, C)
    S = promote_type(T, eltype(C))
    G = S !== T && S <: BlasFloat ? Factorization{S}(F) : copy(F)
    return _lowrankmodify!(hook!, G, C)
end
function _lowrankcheck(F, C)
    ndims(C) <= 2 ||
        throw(ArgumentError(lazy"a low-rank update takes a vector or a matrix `C`, not a $(typeof(C))"))
    require_one_based_indexing(C)
    n = checksquare(F)
    size(C, 1) == n ||
        throw(DimensionMismatch(lazy"the factorization is of a matrix with $n rows, but the update has $(size(C, 1))"))
    return nothing
end
# `C` as the `SparseMatrixCSC` that the hooks take: the caller's own if it is one already, and
# for a vector a matrix of one column
_lowrankmatrix(::Type{M}, C::AbstractMatrix) where {M} = convert(M, C)
_lowrankmatrix(::Type{M}, C::AbstractSparseVector) where {M} = M(C)
_lowrankmatrix(::Type{M}, C::AbstractVector) where {M} = convert(M, reshape(C, :, 1))

# `C::AbstractArray`, not `AbstractVecOrMat`, so that a solver's own methods for any array
# are more specific than these rather than ambiguous with them
LinearAlgebra.lowrankupdate!(F::SparseFactorization, C::AbstractArray) =
    _lowrankmodify!(sparse_lowrankupdate!, F, C)
LinearAlgebra.lowrankdowndate!(F::SparseFactorization, C::AbstractArray) =
    _lowrankmodify!(sparse_lowrankdowndate!, F, C)
LinearAlgebra.lowrankupdate(F::SparseFactorization, C::AbstractArray) =
    _lowrankmodify(sparse_lowrankupdate!, F, C)
LinearAlgebra.lowrankdowndate(F::SparseFactorization, C::AbstractArray) =
    _lowrankmodify(sparse_lowrankdowndate!, F, C)


# ---- Products with `Q` ----

"""
    SparseArrays.SparseQ{T,F} <: LinearAlgebra.AbstractQ{T}

The orthogonal or unitary factor `Q` of a QR factorization `F`, a
[`SparseArrays.SparseFactorization{T}`](@ref), which a solver returns as `F.Q` with
`SparseArrays.SparseQ(F)`, or of the LQ factorization `F'` that `lq` makes of it, which
`F'.Q` returns as `SparseArrays.SparseQ(F')`. As for dense `qr` and `lq`, the `Q` of an
`m×n` QR factorization is `m×m`, and `Matrix(Q)` is its first `min(m, n)` columns, the thin
`Q`; the `Q` of an `m×n` LQ factorization is `n×n`, and `Matrix(Q)` is its first `min(m, n)`
rows.

A solver defines [`SparseArrays.sparse_qmul!`](@ref) for `F`, and `Q` and `Q'` get from it
`*`, `lmul!`, `rmul!` and `mul!` with a dense or a sparse operand of any element type,
`Matrix`, `sparse` and the rest of LinearAlgebra's `AbstractQ` interface. `*` also takes the
thin shapes, as for a dense `Q`: the `Q` of a QR factorization multiplies an operand of
`min(m, n)` rows from the left, and its adjoint one of `min(m, n)` columns from the right; for
an LQ factorization, the other way round. A product with a sparse operand is dense, as `Q` is.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
struct SparseQ{T,F<:Union{SparseFactorization{T},AdjointFactorization{T,<:SparseFactorization{T}}}} <: AbstractQ{T}
    factorization::F
end

"""
    SparseArrays.sparse_qmul!(B, F::SparseArrays.SparseFactorization{T}, op) -> B

Overwrite `B` with `op(Q) * B`, where `Q` is the `m×m` orthogonal or unitary factor of the QR
factorization `F` of an `m×n` matrix, and `op` is `identity` or `adjoint`. `B` is a vector or
a matrix of element type `T` with `m` rows, in the layout of LAPACK, as for
[`SparseArrays.sparse_ldiv!`](@ref), and shares no memory with `F`.

SparseArrays builds every product with a [`SparseArrays.SparseQ`](@ref) from the left on it,
and those from the right on [`SparseArrays.sparse_rmulq!`](@ref), whose method for any
factorization calls it. It converts an operand of another element type as `sparse_ldiv!`
converts a right-hand side: a complex one, for a real `F`, is multiplied as its real and
imaginary parts, side by side in one matrix; `F` is converted with
`LinearAlgebra.Factorization{S}(F)` for an operand of a wider floating-point eltype `S`; and an
operand of any other eltype is converted to `T`.

Several tasks can call it with one `F` at the same time, as
[`SparseArrays.SparseFactorization`](@ref) describes.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
function sparse_qmul! end

"""
    SparseArrays.sparse_rmulq!(C, F::SparseArrays.SparseFactorization{T}, op) -> C

Overwrite `C` with `C * op(Q)`, where `Q` is the `m×m` factor of the QR factorization `F` that
[`SparseArrays.sparse_qmul!`](@ref) multiplies from the left, and `op` is `identity` or
`adjoint`. `C` is a matrix of element type `T` with `m` columns, in the layout of LAPACK, and
shares no memory with `F`; a complex `C`, for a real `F`, is multiplied as its real and
imaginary parts, one above the other.

Every product with a [`SparseArrays.SparseQ`](@ref) from the right calls it. The method for
any factorization multiplies a transposed copy of `C` with `sparse_qmul!`, which takes two
copies of `C`. A solver that can apply `Q` to the rows of `C` in place defines it, so that a
product from the right costs no more than the work of `Q`.

Several tasks can call it with one `F` at the same time, as
[`SparseArrays.SparseFactorization`](@ref) describes.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
sparse_rmulq!(C, F::SparseFactorization, op) = _rmulq_viaq!(C, F, op)
# `C` is not typed above, so that a solver's method for its factorization is more specific
# than that one, however it types `C`, rather than ambiguous with it.
# `C * op(Q)` as `(op(Q)' * C')'`, through the blocked transposes of LinearAlgebra
function _rmulq_viaq!(C::StridedMatrix{T}, F, op) where {T}
    Y = adjoint!(Matrix{T}(undef, size(C, 2), size(C, 1)), C)
    sparse_qmul!(Y, F, op === identity ? adjoint : identity)
    return adjoint!(C, Y)
end

const SparseQOrAdj{T} = Union{SparseQ{T},AdjointQ{T,<:SparseQ{T}}}

# the QR factorization, and the `op` of its `Q` that `sparse_qmul!` takes for `Q`: the `Q` of
# an LQ factorization `F'` is the adjoint of that of `F`
_qop(Q::SparseQ) = _solveop(getfield(Q, :factorization))
function _qop(Q::AdjointQ{<:Any,<:SparseQ})
    F, op = _qop(parent(Q))
    return F, op === identity ? adjoint : identity
end

Base.size(Q::SparseQ) = (m = size(_qop(Q)[1], 1); (m, m))
LinearAlgebra.aliasparts(Q::SparseQ) = LinearAlgebra.aliasparts(getfield(Q, :factorization))
# the columns of the thin `Q` of the QR factorization, or the rows of that of the LQ one
_qwidth(Q::SparseQOrAdj) = min(size(_qop(Q)[1])...)
convert(::Type{AbstractQ{S}}, Q::SparseQ) where {S} =
    SparseQ(Factorization{S}(getfield(Q, :factorization)))
convert(::Type{AbstractQ{T}}, Q::SparseQ{T}) where {T} = Q
# the thin `Q`, as for a dense one
function Matrix{S}(Q::SparseQ) where {S}
    m, w = size(Q, 1), _qwidth(Q)
    return _qop(Q)[2] === identity ? lmul!(Q, Matrix{S}(I, m, w)) : rmul!(Matrix{S}(I, w, m), Q)
end

# the operands that `lmul!` and `rmul!` overwrite: they can hold any product, so that a call
# throws, as for one of a structured matrix, before it writes
const _QWritable = Union{StridedVecOrMat, AdjOrTrans{<:Any,<:StridedVecOrMat}, SparseMatrixCSC, SparseVector}
lmul!(Q::SparseQOrAdj, B::_QWritable) = _qlmul!(Q, B)
rmul!(B::_QWritable, Q::SparseQOrAdj) = _qrmul!(B, Q)

# `op(Q) * B` in `B`, of any eltype and layout
function _qlmul!(Q::SparseQOrAdj, B::AbstractVecOrMat)
    require_one_based_indexing(B)
    F, op = _qop(Q)
    m = size(Q, 1)
    size(B, 1) == m ||
        throw(DimensionMismatch(lazy"Q is $m×$m, but the operand has $(size(B, 1)) rows"))
    LinearAlgebra.checkaliasing(B, F)
    return _qmulin!(B, F, op, false)
end
# `B * op(Q)` in `B`, of any eltype and layout
function _qrmul!(B::AbstractVecOrMat, Q::SparseQOrAdj)
    require_one_based_indexing(B)
    F, op = _qop(Q)
    m = size(Q, 1)
    size(B, 2) == m ||
        throw(DimensionMismatch(lazy"Q is $m×$m, but the operand has $(size(B, 2)) columns"))
    LinearAlgebra.checkaliasing(B, F)
    _qmulin!(_columns(B), F, op, true)
    return B
end

# `op(Q) * B`, or with `right` `B * op(Q)`, in `B`, through `sparse_qmul!` or
# `sparse_rmulq!`, with the eltypes of `_solverldiv!` for an `F` that takes arrays of its
# own eltype only, whatever `sparse_ldiv_widens` says of its solve. The product is checked
# to convert to the eltype of `B` before `B` is written.
function _qmulin!(B::AbstractVecOrMat, F, op, right::Bool)
    S = _ldiveltype(eltype(F), eltype(B))
    G = S === eltype(F) ? F : Factorization{S}(F)
    T = eltype(G)
    if _solvable(T, B)
        _qkernel!(B, G, op, right)
    elseif T <: Real && eltype(B) <: Complex
        # the real and imaginary parts side by side, or for `right` one above the other
        p, q = size(B, 1), size(B, 2)
        Y = right ? Matrix{T}(undef, 2p, q) : Matrix{T}(undef, p, 2q)
        for j in 1:q, i in 1:p
            Y[i, j] = real(B[i, j])
            Y[right ? p + i : i, right ? j : q + j] = imag(B[i, j])
        end
        _qkernel!(Y, G, op, right)
        for j in 1:q, i in 1:p
            convert(eltype(B), complex(Y[i, j], Y[right ? p + i : i, right ? j : q + j]))
        end
        for j in 1:q, i in 1:p
            B[i, j] = complex(Y[i, j], Y[right ? p + i : i, right ? j : q + j])
        end
    else
        Y = copyto!(Array{T}(undef, size(B)), B)
        _qkernel!(Y, G, op, right)
        _checkconvertible(eltype(B), Y)
        copyto!(B, Y)
    end
    return B
end
_qkernel!(B, F, op, right::Bool) = right ? sparse_rmulq!(B, F, op) : sparse_qmul!(B, F, op)

# The products that allocate their result, which is dense, as `Q` is. As for a dense `Q`, the
# `Q` of a QR factorization takes from the left an operand with the rows of the thin `Q`, and
# zero rows below them, and its adjoint from the right one with its columns.
function _qmul(Q::SparseQOrAdj, B::AbstractVecOrMat)
    require_one_based_indexing(B)
    m, mB = size(Q, 1), size(B, 1)
    thin = _qop(Q)[2] === identity
    mB == m || (thin && mB == _qwidth(Q)) ||
        throw(DimensionMismatch(thin ? lazy"Q is $m×$m, but the operand has $mB rows, not $m or $(_qwidth(Q))" :
                                       lazy"Q is $m×$m, but the operand has $mB rows"))
    S = promote_op(matprod, eltype(Q), eltype(B))
    X = B isa AbstractVector ? Vector{S}(undef, m) : Matrix{S}(undef, m, size(B, 2))
    if mB == m
        copyto!(X, B)
    else
        copyto!(view(X, 1:mB, :), B)
        fill!(view(X, mB+1:m, :), zero(S))
    end
    return _qlmul!(Q, X)
end
function _qmul(B::AbstractMatrix, Q::SparseQOrAdj)
    require_one_based_indexing(B)
    m, nB = size(Q, 1), size(B, 2)
    thin = _qop(Q)[2] === adjoint
    nB == m || (thin && nB == _qwidth(Q)) ||
        throw(DimensionMismatch(thin ? lazy"Q is $m×$m, but the operand has $nB columns, not $m or $(_qwidth(Q))" :
                                       lazy"Q is $m×$m, but the operand has $nB columns"))
    S = promote_op(matprod, eltype(B), eltype(Q))
    X = Matrix{S}(undef, size(B, 1), m)
    if nB == m
        copyto!(X, B)
    else
        copyto!(view(X, :, 1:nB), B)
        fill!(view(X, :, nB+1:m), zero(S))
    end
    F, op = _qop(Q)
    return _qmulin!(X, F, op, true)
end
*(Q::SparseQOrAdj, B::AbstractVector) = _qmul(Q, _qoperand(B))
*(Q::SparseQOrAdj, B::AbstractMatrix) = _qmul(Q, _qoperand(B))
*(B::AbstractMatrix, Q::SparseQOrAdj) = _qmul(_qoperand(B), Q)
# a vector is a column, so it is multiplied by Q from the right only when Q is 1×1
*(b::AbstractVector, Q::SparseQOrAdj) = vec(_qmul(reshape(_qoperand(b), :, 1), Q))
# a row vector stays one, as for any Q
*(u::LinearAlgebra.AdjointAbsVec, Q::SparseQOrAdj) = (Q'u')'
# a sparse operand is read once into a dense copy, which the product then reads entry by entry
_qoperand(B) = B
_qoperand(B::Union{SparseQMatOperand,SparseQVecOperand}) = Array(B)


# ---- The determinant of `Q` ----

"""
    SparseArrays.sparse_qdet(F::SparseArrays.SparseFactorization{T}) -> d

The determinant of the `m×m` orthogonal or unitary factor `Q` of the QR factorization `F`,
that [`SparseArrays.sparse_qmul!`](@ref) multiplies by, as `det` gives it for a dense `Q`:
`±1` for a real `T`, and a number of modulus one for a complex one, of type `T`. `det` of
a [`SparseArrays.SparseQ`](@ref), of its adjoint, which is the conjugate, and of the `Q` of
the LQ factorization `F'` call it, and `logdet` and `logabsdet` call `det`. A solver
defines it for a QR factorization, from the reflectors that it stores `Q` as; without a
method, `det` throws an `ArgumentError`.

Several tasks can call it with one `F` at the same time, as
[`SparseArrays.SparseFactorization`](@ref) describes.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
sparse_qdet(F::SparseFactorization) =
    throw(ArgumentError(lazy"a $(typeof(F)) does not compute the determinant of its `Q`"))

function LinearAlgebra.det(Q::SparseQOrAdj)
    F, op = _qop(Q)
    d = sparse_qdet(F)
    return op === adjoint ? conj(d) : d
end


# ---- Refactorizing ----

"""
    SparseArrays.sparse_refactorize!(f, F::SparseArrays.SparseFactorization, A; kws...) -> F

Compute the factorization `f`, one of `lu`, `cholesky`, `ldlt` and `qr`, of `A` in `F`,
reusing its memory and, where the solver can, its analysis of the pattern of the matrix that
`F` factorized. `lu!(F, A)`, `cholesky!(F, A)`, `ldlt!(F, A)` and `qr!(F, A)` call this for
any form of sparse matrix `A`, converted with the element and index types of `A` to a
`SparseMatrixCSC`, or for `cholesky` and `ldlt` a `Hermitian` or complex `Symmetric` of one.
`lu!` and `qr!` hand over the full matrix also for a `Symmetric` or `Hermitian` `A`, even
where `lu` or `qr` handed the solver the wrapper. `A` may be the caller's own matrix, so
the method must not change it.

The keywords are those of the call: `check`, and for `lu` `allowsingular`, `q` and for
`cholesky` and `ldlt` `perm`, as for [`SparseArrays.sparse_factorize`](@ref), for `qr` those
that the solver takes, and
`reuse_symbolic::Bool = true`, whether to reuse the analysis of the pattern of the matrix
that `F` factorized; with `false`, or a given `q` or `perm`, the pattern of `A` is analyzed
anew. An `A` with another pattern than the one analyzed is analyzed anew too, or refused
with an error: it is never factorized with the analysis of another pattern. What a solve
derived from the factors of the matrix that `F` factorized and kept in `F`, as
[`SparseArrays.SparseFactorization`](@ref) lets it, is discarded. A solver throws
an `ArgumentError` for a keyword that it does not take, naming those it takes, with
[`SparseArrays.throw_solver_keywords`](@ref). SparseArrays never calls it while another task
uses `F`.

Without a method, these calls throw an `ArgumentError`.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
sparse_refactorize!(f, F::SparseFactorization, A; kws...) =
    throw(ArgumentError(lazy"a $(typeof(F)) cannot be refactorized by `$(f)!` with a $(typeof(A)). Compute a new factorization with `$f`."))

_solverrefactorize!(f::Fn, F, A; kws...) where {Fn} =
    sparse_refactorize!(f, F, _solvermatrix(refactorizetype(F, _solvertype(f, A)), A); kws...)
# the type that `F` is refactorized with a matrix of the type `MT` in
refactorizetype(::SparseFactorization, ::Type{MT}) where {MT} = MT

lu!(F::SparseFactorization, A::SparseMaybeWrappedOrView; kws...) = _solverrefactorize!(lu, F, A; kws...)
cholesky!(F::SparseFactorization, A::SparseMaybeWrappedOrView; kws...) =
    _solverrefactorize!(cholesky, F, A; kws...)
ldlt!(F::SparseFactorization, A::SparseMaybeWrappedOrView; kws...) = _solverrefactorize!(ldlt, F, A; kws...)
# LinearAlgebra's `qr!` takes a matrix, which it overwrites with its factorization; this one
# takes a factorization and the matrix to factorize in it, as `lu!` does
qr!(F::SparseFactorization, A::SparseMaybeWrappedOrView; kws...) = _solverrefactorize!(qr, F, A; kws...)
# a matrix in any other form, such as a triangle, is refactorized as the sparse matrix it is
for f! in (:lu!, :cholesky!, :ldlt!, :qr!)
    @eval $f!(F::SparseFactorization, A::AbstractMatrix; kws...) = $f!(F, SparseMatrixCSC(A); kws...)
end

# A factorization that is not a `SparseFactorization` has its own methods of `cholesky!` and
# `ldlt!`, for a `SparseMatrixCSC`. A fixed-pattern matrix reaches them as the plain matrix
# that shares its buffers, which a refactorization only reads; the methods for a
# `SparseFactorization` above take it otherwise.
const _FixedOrHermSym = Union{FixedSparseCSC,HermOrSym{<:Any,<:FixedSparseCSC}}
_unfixed(A::FixedSparseCSC) = _unsafe_unfix(A)
_unfixed(A::HermOrSym) = _symherm_wrap(A, _unsafe_unfix(parent(A)))
cholesky!(F::Factorization, A::_FixedOrHermSym; kws...) = cholesky!(F, _unfixed(A); kws...)
ldlt!(F::Factorization, A::_FixedOrHermSym; kws...) = ldlt!(F, _unfixed(A); kws...)
cholesky!(F::SparseFactorization, A::_FixedOrHermSym; kws...) = _solverrefactorize!(cholesky, F, A; kws...)
ldlt!(F::SparseFactorization, A::_FixedOrHermSym; kws...) = _solverrefactorize!(ldlt, F, A; kws...)
