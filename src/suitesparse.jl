# This file is a part of Julia. License is MIT: https://julialang.org/license

# SuiteSparse.jl holds the SuiteSparse solvers and the AMD and COLAMD orderings. It uses
# SparseArrays, so SparseArrays cannot depend on it: SparseArrays loads it once it is itself
# loaded, as Julia loads an extension, so that sparse `lu`, `cholesky`, `qr` and `\` use the
# solvers wherever SparseArrays is loaded.

# SuiteSparse.jl owns these modules, and assigns them here in its `__init__`, for the code
# that reaches them through SparseArrays. They cannot be constants, which Julia does not add
# to a module that is already compiled, so a call such as
# `SparseArrays.CHOLMOD.Sparse(A)` in a function is not inferred; one through
# `SuiteSparse.CHOLMOD`, or a name from `using SparseArrays.CHOLMOD: Sparse`, is.
global LibSuiteSparse::Module, UMFPACK::Module, CHOLMOD::Module, SPQR::Module

# whether SuiteSparse.jl is loaded, and its solvers with it
_suitesparse_loaded() = isdefined(@__MODULE__, :UMFPACK)

const _SuiteSparse = Base.PkgId(Base.UUID("4607b0f0-06f3-5cda-b6b1-a6196a1729e9"), "SuiteSparse")

# Called as each package is loaded. SuiteSparse.jl itself loads SparseArrays, and is then
# already loading. A session, but not the process that precompiles a package, is also told
# of the preferences that SparseArrays does not have, see `_checkpreferences` in `solvers.jl`.
function _load_suitesparse(pkg::Base.PkgId)
    pkg == Base.PkgId(SparseArrays) || return
    invokelatest(_require_suitesparse)
    Base.generating_output() || invokelatest(_checkpreferences)
    return
end

# The loader is called dynamically, so that invalidating its code leaves this compiled.
function _require_suitesparse()
    @lock Base.require_lock haskey(Base.package_locks, _SuiteSparse) && return
    if invokelatest(Base.locate_package, _SuiteSparse) !== nothing
        Base.generating_output(true) && invokelatest(_precompile_suitesparse)
        invokelatest(Base.require, _SuiteSparse)
    elseif !Base.generating_output(true)
        # the environment does not reach Julia's stdlibs
        invokelatest(Base.require_stdlib, _SuiteSparse)
    end
    return
end

# A process that precompiles a package does not compile the packages it loads: Pkg does so
# beforehand, but no manifest says that a user of SparseArrays needs SuiteSparse.jl. The lock
# is Pkg's, so that one process compiles it and every other one uses that cache.
function _precompile_suitesparse()
    path = Base.locate_package(_SuiteSparse)
    while !Base.isprecompiled(_SuiteSparse)
        # `nothing` after waiting for another process, which may have failed
        result = Base.maybe_cachefile_lock(_SuiteSparse, path) do
            Base.isprecompiled(_SuiteSparse) || Base.compilecache(_SuiteSparse, devnull, devnull)
        end
        result isa Exception && return
    end
    return
end

__init__() = (push!(Base.package_callbacks, _load_suitesparse); nothing)
