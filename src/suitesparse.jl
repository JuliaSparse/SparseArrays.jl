# This file is a part of Julia. License is MIT: https://julialang.org/license

# SuiteSparse.jl holds the SuiteSparse solvers and the AMD and COLAMD orderings. It uses
# SparseArrays, so SparseArrays cannot depend on it: SparseArrays loads it once it is itself
# loaded, as Julia loads an extension, so that sparse `lu`, `cholesky`, `qr` and `\` use the
# solvers wherever SparseArrays is loaded. The names below are those of its modules and
# helpers that code reaches through SparseArrays; they are assigned when it loads. `juliac`
# runs no `__init__` while it builds, so a trimmed app has the solvers only if it loads
# SuiteSparse.jl itself.

global LibSuiteSparse::Module, UMFPACK::Module, CHOLMOD::Module, SPQR::Module
global increment::Function, increment!::Function, decrement::Function, decrement!::Function

const _SuiteSparse = Base.PkgId(Base.UUID("4607b0f0-06f3-5cda-b6b1-a6196a1729e9"), "SuiteSparse")

# Called as each package is loaded. SuiteSparse.jl is loaded with SparseArrays, unless it is
# itself loading, as it loads SparseArrays; its names are bound once it is loaded.
function _load_suitesparse(pkg::Base.PkgId)
    if pkg == _SuiteSparse
        _bind_suitesparse(Base.root_module(pkg))
    elseif pkg == Base.PkgId(SparseArrays)
        @lock Base.require_lock haskey(Base.package_locks, _SuiteSparse) && return
        # A package that is precompiled before SuiteSparse.jl is precompiled without it; its
        # methods take precedence once SuiteSparse.jl is loaded.
        Base.generating_output(true) && !Base.isprecompiled(_SuiteSparse) && return
        if Base.locate_package(_SuiteSparse) !== nothing
            _bind_suitesparse(Base.require(_SuiteSparse))
        elseif !Base.generating_output(true)
            # the environment does not reach Julia's stdlibs
            _bind_suitesparse(Base.require_stdlib(_SuiteSparse))
        end
    end
    return
end

function _bind_suitesparse(SuiteSparse::Module)
    for name in (:LibSuiteSparse, :UMFPACK, :CHOLMOD, :SPQR,
                 :increment, :increment!, :decrement, :decrement!)
        isdefined(SuiteSparse, name) && setglobal!(SparseArrays, name, getfield(SuiteSparse, name))
    end
    return
end

__init__() = (push!(Base.package_callbacks, _load_suitesparse); nothing)
