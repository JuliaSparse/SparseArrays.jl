#!/usr/bin/env julia
# This file is a part of Julia. License is MIT: https://julialang.org/license

# Julia's manual takes `docs/src/index.md` of SparseArrays and of SuiteSparse.jl, and a build
# of Julia without GPL libraries leaves the page of SuiteSparse.jl out. Julia's `doc/make.jl`
# counts the public docstrings that its manual does not include and expects one count from
# both kinds of build. A docstring of SparseArrays that only the page of SuiteSparse.jl
# covers, or a docstring of SuiteSparse.jl that its page does not include, makes the two
# counts differ. Only the build with GPL libraries runs on a pull request to Julia, so the
# other one then fails after the stdlib bump has merged.
#
# This builds both manuals, each from the `index.md` pages alone as Julia does, and fails
# when they miss different docstrings. Given a file, it also fails when the docstrings
# missing from the manual are not the ones the file names, one line for each: a change to
# that list changes `known_missing_from_manual` in Julia's `doc/make.jl` by as much, in the
# stdlib bump.
#
# Run it in the docs project: julia --project=docs .ci/check-manual-docstrings.jl [list]

using Documenter: Documenter, makedocs
using Logging: NullLogger, with_logger
using SparseArrays, SuiteSparse

# the public docstrings of `mods` that a manual made of their `index.md` pages leaves out
function missing_from_manual(mods::Vector{Module})
    mktempdir() do root
        src = mkpath(joinpath(root, "src"))
        pages = map(mods) do m
            page = string(nameof(m), ".md")
            cp(joinpath(pkgdir(m), "docs", "src", "index.md"), joinpath(src, page))
            page
        end
        # a page refers to the rest of Julia's manual, so its cross-references do not resolve
        doc = with_logger(NullLogger()) do
            makedocs(; root, modules = mods, pages, sitename = "manual", checkdocs = :public,
                warnonly = true, doctest = false, remotes = nothing, debug = true,
                format = Documenter.HTML(size_threshold = nothing, edit_link = nothing,
                    repolink = nothing))
        end
        missed = String[]
        for (binding, signatures) in Documenter.missingbindings(doc), sig in signatures
            push!(missed, sig === Union{} ? string(binding) : string(binding, " :: ", sig))
        end
        return sort!(missed)
    end
end

function main(args)
    without = missing_from_manual(Module[SparseArrays])
    with = missing_from_manual(Module[SparseArrays, SuiteSparse])
    ok = true
    if without != with
        ok = false
        println(stderr, """
            Julia's manual would miss different docstrings with and without the page of SuiteSparse.jl,
            which a build of Julia without GPL libraries leaves out.""")
        only_without = setdiff(without, with)
        if !isempty(only_without)
            println(stderr, "\nCovered only by the page of SuiteSparse.jl; list them in `docs/src/index.md` of SparseArrays:")
            foreach(s -> println(stderr, "    ", s), only_without)
        end
        only_with = setdiff(with, without)
        if !isempty(only_with)
            println(stderr, "\nMissing from the page of SuiteSparse.jl; list them in its `docs/src/index.md`:")
            foreach(s -> println(stderr, "    ", s), only_with)
        end
    end
    if !isempty(args)
        # by name only: the printed signature of a method can change with the version of Julia
        names = sort!(String[first(split(s, " :: ")) for s in without])
        expected = filter!(!isempty, readlines(args[1]))
        if expected != names
            ok = false
            println(stderr, """

                The docstrings missing from Julia's manual are not the ones in `$(args[1])`,
                which has a line for each. List a new one in `docs/src/index.md`, or update the file
                and change `known_missing_from_manual` in Julia's `doc/make.jl` by as much in the
                stdlib bump. Missing now:""")
            foreach(s -> println(stderr, "    ", s), names)
        end
    end
    ok || exit(1)
    println(length(without), " public docstrings are missing from Julia's manual, with or without the page of SuiteSparse.jl")
end

main(ARGS)
