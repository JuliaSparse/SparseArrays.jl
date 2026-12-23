# This file is a part of Julia. License is MIT: https://julialang.org/license

# The solver of the interface in `solvers.jl`, and the factorization it returns.
#
# Sections, in order:
# - The solver
# - The factorization
# - Refactorizing
# - Solving
# - The determinant


# ---- The solver ----

"""
    SparseArrays.SupernodalSolver()

The supernodal LU of SparseArrays, for the keyword `alg` of `lu`, written in Julia. It
factorizes a sparse matrix of any number type, such as `Float32`, `BigFloat` or a dual
number of automatic differentiation, in the element type that dense `lu` takes, square or
rectangular. It is not a default solver: a call names it as `alg`, or a project as its
default solver of `lu`, with the preference `lu = "SparseArrays.SupernodalSolver"`.

The factorization is a left-looking supernodal LU with threshold partial pivoting over all
rows, after Demmel et al.[^DEGLL99]. A square `A` with a nearly symmetric pattern, or whose
diagonal entries are mostly not small in their columns, is ordered by AMD on the pattern of
`A + Aᵀ`, after a maximum-weight matching with row and column scaling, which Schenk and
Gärtner describe[^SG04], when much of its diagonal is missing or when its rows are permuted
away from a symmetric pattern; any other `A` is ordered by COLAMD. The orderings are the default ones of [`SparseArrays.sparselu`](@ref), from
SuiteSparse.jl; without them the columns keep their natural order. The matching needs a
floating-point element type, and without it partial pivoting alone keeps the factorization
stable.

`lu(A; alg = SparseArrays.SupernodalSolver())` takes the keywords `check` and
`allowsingular` of dense `lu`, and `q`, a column ordering to use instead of the
fill-reducing one, a permutation of `1:n` or `0:n-1`; the factorization still postorders
it by its elimination tree, so `F.q` can differ from it. With `allowsingular = true`, a
singular `A` whose factors are finite is not an error, and
`issuccess(F; allowsingular = true)` is `true` for it.

The factorization `F` has the components `L` (unit lower triangular, m×min(m, n)), `U`
(upper triangular, min(m, n)×n), `p` and `q`, the row and column permutations, and `Rs`,
the row scaling, with `F.L * F.U ≈ (F.Rs .* A)[F.p, F.q]`. `F` supports `issuccess`, `nnz`,
`copy` and refactorization with `lu!`, and for a square `A` also `\\`, `/`, `ldiv!`,
`adjoint`, `transpose`, `det` and `logabsdet`. Solves take no lock, so several tasks can
solve with one `F` at once; `lu!` must not run on `F` while another task reads it.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.

[^DEGLL99]: Demmel, James W., Eisenstat, Stanley C., Gilbert, John R., Li, Xiaoye S. and Liu, Joseph W. H. (1999). A supernodal approach to sparse partial pivoting. SIAM Journal on Matrix Analysis and Applications, 20(3), 720–755. [doi:10.1137/S0895479895291765](https://doi.org/10.1137/S0895479895291765)

[^SG04]: Schenk, Olaf and Gärtner, Klaus (2004). Solving unsymmetric sparse systems of linear equations with PARDISO. Future Generation Computer Systems, 20(3), 475–487. [doi:10.1016/j.future.2003.07.011](https://doi.org/10.1016/j.future.2003.07.011)

# Examples
```jldoctest
julia> A = sparse([4.0 1.0 0.0; 1.0 4.0 1.0; 0.0 1.0 4.0]);

julia> F = lu(A; alg = SparseArrays.SupernodalSolver());

julia> F.L * F.U ≈ (F.Rs .* A)[F.p, F.q]
true

julia> F \\ [5.0, 6.0, 5.0]
3-element Vector{Float64}:
 1.0
 1.0
 1.0
```
"""
struct SupernodalSolver <: SparseSolver end

# the eltype a matrix of eltype `Tv` is factorized in, that of dense `lu`, or `nothing`
_lueltype(::Type{Tv}) where {Tv} = isconcretetype(Tv) && isconcretetype(LinearAlgebra.lutype(Tv)) ?
    LinearAlgebra.lutype(Tv) : nothing

function sparse_matrixtype(::typeof(lu), ::SupernodalSolver, ::Type{<:SparseMatrixCSC{Tv,Ti}}) where {Tv<:Number,Ti}
    T = _lueltype(Tv)
    return T === nothing ? nothing : SparseMatrixCSC{T,Ti}
end
function sparse_factorize(f::typeof(lu), alg::SupernodalSolver, A::SparseMatrixCSC; check::Bool = true,
                          allowsingular::Bool = false,
                          q::Union{Nothing, AbstractVector{<:Integer}} = nothing, kws...)
    isempty(kws) || throw_solver_keywords(f, alg, kws, (:check, :allowsingular, :q))
    return supernodal_lu(A; check, allowsingular, q)
end


# ---- The factorization ----

# Supernodal LU factorization of the sparse matrix `A`, in the eltype `_factor_eltype`
# gives. `ordering` and `matching` are as for `_analyze_and_factor`, and `q` is a column
# order to use in place of the fill-reducing one, one- or zero-based. `check = true` throws
# `SingularException` when the factorization did not succeed, as `allowsingular` decides.
function supernodal_lu(
        A::AbstractSparseMatrixCSC; check::Bool = true, allowsingular::Bool = false,
        ordering::Symbol = :auto, matching::Union{Symbol, Bool} = :auto,
        q::Union{Nothing, AbstractVector{<:Integer}} = nothing
    )
    qinit = _column_order(q, size(A, 2))
    S = convert(SparseMatrixCSC{_factor_eltype(A), SparseArrays.indtype(A)}, A)
    F = _analyze_and_factor(S, ordering, matching, qinit)
    check && _checksuccess(F, allowsingular)
    return F
end

# The eltype of dense `lu` of `A`, or for an abstract eltype that of the types of its stored
# values, which dense `lu` narrows to in the same way.
function _factor_eltype(A::AbstractSparseMatrixCSC)
    T = eltype(A)
    (isconcretetype(T) || nnz(A) == 0) && return LinearAlgebra.lutype(T)
    return LinearAlgebra.lutype(mapreduce(typeof, promote_type, view(nonzeros(A), 1:nnz(A))))
end

function _column_order(q::Union{Nothing, AbstractVector{<:Integer}}, n::Int)
    q === nothing && return nothing
    length(q) == n || throw(DimensionMismatch(
        "the column order has length $(length(q)) but the matrix has $n columns"))
    p = Vector{Int}(q)
    n > 0 && minimum(p) == 0 && (p .+= 1)
    isperm(p) || throw(ArgumentError("the column order is not a permutation of 1:$n or 0:$(n - 1)"))
    return p
end

# A factorization fails when the matrix is structurally singular, a pivot is zero or a
# pivot is not finite. The first two leave valid factors with a U that is rank-deficient, up
# to rounding, which `allowsingular = true` accepts, as for dense `lu`.
LinearAlgebra.issuccess(F::SupernodalLU; allowsingular::Bool = false) =
    F.nonfinite == 0 && (allowsingular || (F.unmatched == 0 && F.zeropiv == 0))

_checksuccess(F::SupernodalLU, allowsingular::Bool = false) =
    issuccess(F; allowsingular) || throw(SingularException(_failedpivot(F)))

# The pivot position that a failed factorization reports: a zero pivot, one that is not
# finite, or that of the column that a structurally singular matrix leaves unmatched.
function _failedpivot(F::SupernodalLU)
    F.zeropiv != 0 && return F.zeropiv
    F.nonfinite != 0 && return F.nonfinite
    return something(findfirst(==(F.unmatched), F.qfac), 0)
end

Base.size(F::SupernodalLU) = (F.m, F.n)

# Entries stored in L and U, including the unit diagonal and the explicit zeros of the
# dense supernode blocks.
SparseArrays.nnz(F::SupernodalLU) = length(F.sn.nzval) + length(F.Ux)

function Base.show(io::IO, F::SupernodalLU)
    print(io, summary(F), " of a ", F.m, "×", F.n, " sparse matrix with ", nnz(F),
        " stored entries in L and U")
    return nothing
end
Base.show(io::IO, ::MIME"text/plain", F::SupernodalLU) = show(io, F)

Base.propertynames(F::SupernodalLU, private::Bool = false) =
    (:L, :U, :p, :q, :Rs, (private ? fieldnames(typeof(F)) : ())...)

# `(F.Rs .* A)[F.p, F.q] ≈ F.L * F.U`, with L m×min(m, n) and U min(m, n)×n. The column
# scaling of the matching is folded into U.
function Base.getproperty(F::SupernodalLU{<:Any, Ti}, d::Symbol) where {Ti}
    if d === :L || d === :U
        return _extract_factor(F, d)
    elseif d === :p
        return convert(Vector{Ti}, getfield(F, :rowperm)[_rowpositions(F)[2]])
    elseif d === :q
        return Vector{Ti}(getfield(F, :qfac))
    elseif d === :Rs
        return copy(getfield(F, :rscale))
    else
        return getfield(F, d)
    end
end

# The position of every row of B in L, and the rows in position order: the pivot rows,
# then for a tall matrix the rows without a pivot, in increasing order.
function _rowpositions(F::SupernodalLU)
    m = F.m
    pivrow = F.pivrow
    pos = zeros(Int, m)
    for (k, r) in enumerate(pivrow)
        pos[r] = k
    end
    order = copy(pivrow)
    for r in 1:m
        if pos[r] == 0
            push!(order, r)
            pos[r] = length(order)
        end
    end
    return pos, order
end

function _extract_factor(F::SupernodalLU{Tv, Ti}, which::Symbol) where {Tv, Ti}
    (; m, n, npiv, xsup, sn, Up, Ui, Ux, cscale) = F
    colperm = F.qfac
    npos = min(m, n)
    pos = _rowpositions(F)[1]
    Is = Ti[]
    Js = Ti[]
    Vs = Tv[]
    for s in 1:nsuper(F)
        f = xsup[s]
        nc = xsup[s + 1] - f
        rows = _rows(sn, s)
        nr = length(rows)
        V = _vals(sn, s)
        for a in 1:nc
            j = f + a - 1
            off = (a - 1) * nr
            if which === :L
                push!(Is, j); push!(Js, j); push!(Vs, one(Tv))
                for b in (a + 1):nr
                    push!(Is, pos[rows[b]]); push!(Js, j); push!(Vs, V[off + b])
                end
            else
                for b in 1:a
                    push!(Is, f + b - 1); push!(Js, j); push!(Vs, V[off + b] / cscale[colperm[j]])
                end
            end
        end
    end
    if which === :L
        # the positions without a pivot, of the rows a wide rank-deficient matrix leaves
        for k in (npiv + 1):npos
            push!(Is, k); push!(Js, k); push!(Vs, one(Tv))
        end
        return SparseArrays.sparse(Is, Js, Vs, m, npos)
    end
    for j in 1:n
        cj = cscale[colperm[j]]
        for p in Up[j]:(Up[j + 1] - 1)
            push!(Is, Ui[p]); push!(Js, j); push!(Vs, Ux[p] / cj)
        end
    end
    return SparseArrays.sparse(Is, Js, Vs, npos, n)
end

function Base.copy(F::SupernodalLU{Tv}) where {Tv}
    @lock F.lock begin
        return typeof(F)(
            F.m, F.n, F.colperm, F.panels, copy(F.qfac), F.npiv, F.nnzu, F.nsnrow, F.nsnval, copy(F.pivrow), copy(F.xsup), copy(F.sn),
            copy(F.Up), copy(F.Ui), copy(F.Ux), F.zeropiv, F.nonfinite,
            F.unmatched, F.ordering, F.matching, F.qinit, F.colptr, F.rowval, F.rowperm, F.rscale,
            F.cscale, F.matched, ReentrantLock()
        )
    end
end

# The arrays a solve reads, for the aliasing checks of `ldiv!`
LinearAlgebra.aliasparts(F::SupernodalLU) = (getfield(F, :qfac), getfield(F, :pivrow),
    getfield(F, :xsup), getfield(F, :sn).rowptr, getfield(F, :sn).rowval,
    getfield(F, :sn).valptr, getfield(F, :sn).nzval, getfield(F, :Up), getfield(F, :Ui),
    getfield(F, :Ux), getfield(F, :rowperm), getfield(F, :rscale), getfield(F, :cscale))

# `F` in the eltype `S`, for `\` and `/` with a right-hand side of a wider one, such as a
# factorization in `Float32` and a solution in `Float64`
LinearAlgebra.Factorization{S}(F::SupernodalLU{S}) where {S} = F
function LinearAlgebra.Factorization{S}(F::SupernodalLU{Tv, Ti}) where {S, Tv, Ti}
    R = _scaletype(S)
    sn = F.sn
    return SupernodalLU{S, Ti, R}(
        F.m, F.n, F.colperm, F.panels, copy(F.qfac), F.npiv, F.nnzu, F.nsnrow, F.nsnval, copy(F.pivrow), copy(F.xsup),
        Supernodes{S}(copy(sn.rowptr), copy(sn.rowval), copy(sn.valptr), convert(Vector{S}, sn.nzval)),
        copy(F.Up), copy(F.Ui), convert(Vector{S}, F.Ux), F.zeropiv, F.nonfinite,
        F.unmatched, F.ordering, F.matching, F.qinit, F.colptr, F.rowval, F.rowperm,
        convert(Vector{R}, F.rscale), convert(Vector{R}, F.cscale), F.matched, ReentrantLock()
    )
end


# ---- Refactorizing ----

# `lu!(F, A)`. When `A` has the size and pattern of the matrix `F` factorizes,
# `reuse_symbolic = true` and no `q` is given, the ordering, matching and scaling of `F` are
# kept and only the numerical factorization is redone; otherwise `A` is analyzed afresh, in
# the column order `q` when given.
function sparse_refactorize!(
        ::typeof(lu), F::SupernodalLU{Tv, Ti}, A::SparseMatrixCSC; check::Bool = true,
        allowsingular::Bool = false, reuse_symbolic::Bool = true,
        q::Union{Nothing, AbstractVector{<:Integer}} = nothing, kws...
    ) where {Tv, Ti}
    isempty(kws) || throw_solver_keywords(lu!, SupernodalSolver(), kws,
                                          (:check, :allowsingular, :reuse_symbolic, :q))
    Tv <: Real && !(eltype(A) <: Real) && throw(ArgumentError(
        "cannot refactorize the real $(typeof(F)) with a matrix of eltype $(eltype(A)); use lu(A) instead"))
    qinit = q === nothing ? nothing : _column_order(q, size(A, 2))
    S = convert(SparseMatrixCSC{Tv, Ti}, A)
    @lock F.lock begin
        # a matching that failed on the old values, singular or not finite, is redone
        if reuse_symbolic && q === nothing && F.unmatched == 0 && F.nonfinite == 0 &&
                size(S) == size(F) && getcolptr(S) == F.colptr && rowvals(S) == F.rowval
            _refactor!(F, S)
        else
            if q === nothing
                qinit = F.qinit !== nothing && size(S, 2) == F.n ? F.qinit : nothing
            end
            G = _analyze_and_factor(S, F.ordering, F.matching, qinit)
            for f in fieldnames(SupernodalLU)
                f === :lock || setfield!(F, f, getfield(G, f))
            end
        end
        check && _checksuccess(F, allowsingular)
    end
    return F
end


# ---- Solving ----

# X := op(F) \ B, whose sizes the interface has checked, for an `X` and a `B` of any eltype,
# which `sparse_ldiv_widens` declares. Only a square matrix is solved.
function sparse_ldiv!(X::StridedVecOrMat{T}, F::SupernodalLU, B::StridedVecOrMat{T}, op::Op;
                      workspace::Union{Nothing, SolveWork} = nothing) where {T,Op}
    F.m == F.n || throw(DimensionMismatch(
        "a solve needs the LU factorization of a square matrix, not of a $(F.m)×$(F.n) one; use qr instead"))
    _checksuccess(F)
    X === B || copyto!(X, B)
    return _ldiv!(F, X, op, workspace)
end
sparse_ldiv_widens(::SupernodalLU) = true
sparse_workspace(F::SupernodalLU{Tv}) where {Tv} = SolveWork{Tv}(F.n)


# ---- The determinant ----

function _permsign(p::AbstractVector{Int})
    seen = falses(length(p))
    s = 1
    for i in eachindex(p)
        seen[i] && continue
        j = i
        len = 0
        while !seen[j]
            seen[j] = true
            j = p[j]
            len += 1
        end
        iseven(len) && (s = -s)
    end
    return s
end

# P·B·Q = L·U with B = (Dr·A·Dc)[rowperm, :], so det(A) is the product of the pivots
# times the signs of the three permutations, divided by the scalings. `det` takes that
# product as dense `det(lu(A))` does, so that a number type without `log` has one. The
# interface has checked that `F` is square. Rounding can hide the zero pivot of a
# structurally singular matrix, whose determinant is zero.
_structurallyzero(F::SupernodalLU) = F.unmatched != 0 && F.nonfinite == 0
function sparse_det(F::SupernodalLU{Tv}) where {Tv}
    _structurallyzero(F) && return zero(Tv)
    d = one(Tv)
    (; xsup, sn) = F
    for s in 1:nsuper(F)
        nr = sn.rowptr[s + 1] - sn.rowptr[s]
        V = _vals(sn, s)
        for a in 1:(xsup[s + 1] - xsup[s])
            d *= V[(a - 1) * nr + a]
        end
    end
    for x in F.rscale
        d /= x
    end
    for x in F.cscale
        d /= x
    end
    return _permsign(F.pivrow) * _permsign(F.qfac) * _permsign(F.rowperm) * d
end
function sparse_logabsdet(F::SupernodalLU{Tv}) where {Tv}
    # the type of a logarithm, which is a float for a rational eltype too
    la = log(one(real(Tv)))
    _structurallyzero(F) && return (oftype(la, -Inf), zero(Tv))
    sg = one(Tv)
    (; xsup, sn) = F
    for s in 1:nsuper(F)
        nr = sn.rowptr[s + 1] - sn.rowptr[s]
        V = _vals(sn, s)
        for a in 1:(xsup[s + 1] - xsup[s])
            d = V[(a - 1) * nr + a]
            iszero(d) && return (oftype(la, -Inf), zero(Tv))
            la += log(abs(d))
            sg *= sign(d)
        end
    end
    for x in F.rscale
        la -= log(x)
    end
    for x in F.cscale
        la -= log(x)
    end
    sg *= _permsign(F.pivrow) * _permsign(F.qfac) * _permsign(F.rowperm)
    return (la, sg)
end
