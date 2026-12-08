# This file is a part of Julia. License is MIT: https://julialang.org/license

using Test, LinearAlgebra, SparseArrays

# The suite inventory, shared by ParallelTestRunner and the serial fallback. A suite is
# named by its path under `test/` without the extension. Command-line selectors match
# those names by prefix, and a `!prefix` selector excludes instead. `issues` names
# both issue suites; a broad prefix does not enable them in standard mode.
testfiles = ["allowscalar.jl", "fixed.jl", "higherorderfns.jl",
             "sparsematrix.jl", "constructors.jl", "indexing.jl", "reductions.jl",
             "sparsevector.jl", "issues.jl", "linalg.jl", "matmul.jl",
             "triangular.jl", "concatenation.jl", "btfperm.jl", "sparselu.jl",
             "supernodal.jl", "ambiguous.jl", "aqua.jl"]

@static if Base.USE_GPL_LIBS
    append!(testfiles, "solvers/" .* ["cholmod.jl", "spqr.jl", "solvers.jl", "threads.jl", "issues.jl"])
end

# Read the command line only when this file runs as the program (`Pkg.test` or
# `julia test/runtests.jl`), which includes it into `Main`. Julia's own test driver
# includes it into a sandbox module, and its process `ARGS` hold the driver's options,
# not ours. Work on a copy so the global `ARGS` of an including process stay unchanged.
test_args = @__MODULE__() === Main ? copy(ARGS) : String[]

# `--comprehensive` selects comprehensive mode: the tests the suites guard with
# `@static if COMPREHENSIVE` run as well, and so do `issues.jl` and `solvers/issues.jl`.
# It is passed on through the environment, which the test workers inherit.
let i = findfirst(==("--comprehensive"), test_args)
    if i !== nothing
        deleteat!(test_args, i)
        ENV["SPARSEARRAYS_TEST_COMPREHENSIVE"] = "true"
    end
end
const comprehensive = get(ENV, "SPARSEARRAYS_TEST_COMPREHENSIVE", "false") == "true"

suitename(f) = splitext(f)[1]

# Expand the group selector for both runners, including ParallelTestRunner's own
# prefix filtering. The GPL guard still controls whether the solver suite exists.
for selector in ("issues", "!issues")
    selector in test_args && push!(test_args, selector == "issues" ? "solvers/issues" : "!solvers/issues")
end

# Suites that run only when a selector names them. The ambiguity check in `ambiguous.jl`
# and the other Aqua checks in `aqua.jl` get their own CI job; `issues.jl` and
# `solvers/issues.jl` hold regressions only, and run in comprehensive mode.
skipped_by_default(name) = name in ("ambiguous", "aqua") ||
    (!comprehensive && name in ("issues", "solvers/issues"))

matches(name, selectors) = any(sel -> startswith(name, sel), selectors)
enabled(name, includes) = !skipped_by_default(name) ||
    (name in ("issues", "solvers/issues") ? name in includes : matches(name, includes))

# ParallelTestRunner comes from the Pkg.test target; Julia base CI runs this
# file without it and falls back to the serial path.
if Base.find_package("ParallelTestRunner") !== nothing
    using ParallelTestRunner
    # ParallelTestRunner sizes its worker pool from the CPU count and free memory; use the
    # CPU count unless the caller chose a job count, on the command line or in the
    # environment. `--jobs` may be given only once, so it must not be added twice.
    if !any(a -> a == "--jobs" || startswith(a, "--jobs="), test_args) && !haskey(ENV, "PTR_NUM_JOBS")
        push!(test_args, "--jobs=$(Sys.CPU_THREADS)")
    end
    get(ENV, "CI", "false") == "true" && push!(test_args, "--verbose")
    testsuite = Dict{String,Expr}(suitename(f) => :(include($(joinpath(@__DIR__, f))))
                                  for f in testfiles)
    args = parse_args(test_args)
    filter_tests!(testsuite, args)
    # `--list` shows the whole catalog; otherwise a skipped-by-default suite runs only
    # when an include selector names it.
    if args.list === nothing
        includes = filter(!startswith("!"), args.positionals)
        for name in collect(keys(testsuite))
            enabled(name, includes) || delete!(testsuite, name)
        end
    end
    runtests(SparseArrays, args; testsuite)
else
    names = map(suitename, testfiles)
    options = filter(startswith("-"), test_args)
    if options == ["--list"]
        println("Available tests:")
        foreach(name -> println(" - ", name), sort(names))
    elseif !isempty(options)
        error("the serial test runner takes suite selectors only, not $(join(options, " ")); " *
              "run the tests through Pkg.test for ParallelTestRunner's options")
    else
        selectors = filter(!startswith("-"), test_args)
        excludes = lstrip.(filter(startswith("!"), selectors), '!')
        includes = filter(!startswith("!"), selectors)
        selected = filter(names) do name
            (isempty(includes) || matches(name, includes)) &&
                enabled(name, includes) && !matches(name, excludes)
        end
        isempty(selected) && error("no test suite matches $(repr(selectors)); the suites are $(join(names, ", "))")
        for f in testfiles
            suitename(f) in selected && include(f)
        end
    end
end
