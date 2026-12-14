#!/usr/bin/env julia
# This file is a part of Julia. License is MIT: https://julialang.org/license

# SuiteSparse lives in JuliaSparse/SuiteSparse.jl, and the tests here must pass whether or
# not it is loaded (see AGENTS.md). This lint fails when a Julia file under `src/` or
# `test/` names a SuiteSparse module, type or library, or factorizes a sparse literal,
# which reaches SuiteSparse.jl's solvers when it is loaded. It cannot see a factorization
# of a sparse variable, so it is a backstop for review, not a replacement.
# `src/suitesparse.jl`, which loads SuiteSparse.jl and binds its modules, is exempt.

const roots = ("src", "test")
const exempt = ("src/suitesparse.jl",)
const suitesparse_names = r"\b(CHOLMOD|UMFPACK|SPQR|LibSuiteSparse|SuiteSparse_jll|UmfpackLU|QRSparse|libcholmod|libumfpack|libspqr|libsuitesparseconfig|libamd|libcolamd)\b"
const sparse_factorization = r"\b(lu|qr|cholesky|ldlt|factorize)!?\(\s*(sparse|sprand|sprandn|spdiagm|spzeros|SparseMatrixCSC|SparseVector)\b"

const is_gha = something(tryparse(Bool, get(ENV, "GITHUB_ACTIONS", "false")), false)

function files_to_check(repo)
    paths = String[]
    for root in roots, (dir, _, names) in walkdir(joinpath(repo, root))
        for name in names
            path = relpath(joinpath(dir, name), repo)
            endswith(name, ".jl") && !(path in exempt) && push!(paths, path)
        end
    end
    return sort!(paths)
end

function check_file(repo, path)
    errors = Tuple{Int,String}[]
    in_docstring = false
    for (lineno, line) in enumerate(eachline(joinpath(repo, path)))
        toggles = isodd(count("\"\"\"", line))
        if in_docstring || toggles
            toggles && (in_docstring = !in_docstring)
            continue
        end
        startswith(lstrip(line), '#') && continue
        m = something(match(suitesparse_names, line), match(sparse_factorization, line), Some(nothing))
        m === nothing || push!(errors, (lineno, m.match))
    end
    return errors
end

function check_suitesparse_usage()
    repo = dirname(@__DIR__)
    nerrors = 0
    for path in files_to_check(repo), (lineno, text) in check_file(repo, path)
        nerrors += 1
        msg = "`$text`: SuiteSparse and the tests of its solvers belong in JuliaSparse/SuiteSparse.jl"
        println(stderr, "$path:$lineno -- $msg")
        is_gha && println(stdout, "::error title=SuiteSparse usage check,file=", path, ",line=", lineno, "::", msg)
    end
    if nerrors == 0
        println(stderr, "SuiteSparse usage check found no issues.")
        exit(0)
    else
        println(stderr, "SuiteSparse usage check found $nerrors issues.")
        exit(1)
    end
end

check_suitesparse_usage()
