# This file is a part of Julia. License is MIT: https://julialang.org/license

# Solve phase. With P·B[:, q] = L·U, a solve with B runs L forward over the supernodes in
# the row space of B, then U backward in pivot positions. A solve with Bᵀ runs Uᵀ forward
# in pivot positions, then Lᵀ backward in the row space. `f` is applied to every factor
# entry: `conj` for the adjoint, `identity` otherwise.

# x := x - the contribution of supernode s to L \ x, in the row space of B: a unit lower
# solve on its block rows, then a product onto the rows below.
function _lsolve_super!(x::AbstractVector, F::SupernodalLU, s::Int, seg::AbstractVector, tbuf::AbstractVector)
    rows = _rows(F.sn, s)
    V = _vals(F.sn, s)
    nr = length(rows)
    nc = F.xsup[s + 1] - F.xsup[s]
    @inbounds for a in 1:nc
        seg[a] = x[rows[a]]
    end
    if nr * nc <= 4 * UPDATE_SCALAR_MAX
        @inbounds for a in 1:nc
            sa = seg[a]
            iszero(sa) && continue
            off = (a - 1) * nr
            for b in (a + 1):nc
                seg[b] -= V[off + b] * sa
            end
            for b in (nc + 1):nr
                x[rows[b]] -= V[off + b] * sa
            end
        end
    else
        M = reshape(V, nr, nc)
        sv = view(seg, 1:nc)
        ldiv!(UnitLowerTriangular(view(M, 1:nc, 1:nc)), sv)
        nb = nr - nc
        if nb > 0
            tv = view(tbuf, 1:nb)
            mul!(tv, view(M, (nc + 1):nr, 1:nc), sv)
            @inbounds for b in 1:nb
                x[rows[nc + b]] -= tbuf[b]
            end
        end
    end
    @inbounds for a in 1:nc
        x[rows[a]] = seg[a]
    end
    return x
end

# Up to this width a solve with the diagonal block of a supernode uses scalar loops.
const SOLVE_SCALAR_WIDTH = 16

# The leading nc×nc block of the nr×nc values V of a supernode, which holds U in its upper
# triangle and L, unit lower triangular, below.
_diagblock(V::AbstractVector, nr::Int, nc::Int) = view(reshape(V, nr, nc), 1:nc, 1:nc)

# the transpose of M, or for `f = conj` its adjoint
_flip(::typeof(conj), M) = adjoint(M)
_flip(::typeof(identity), M) = transpose(M)

# z := U \ z in pivot positions.
function _usolve!(z::AbstractVector, F::SupernodalLU)
    (; xsup, sn, Up, Ui, Ux) = F
    @inbounds for s in nsuper(F):-1:1
        f = xsup[s]
        l = xsup[s + 1] - 1
        nc = l - f + 1
        nr = sn.rowptr[s + 1] - sn.rowptr[s]
        V = _vals(sn, s)
        if nc > SOLVE_SCALAR_WIDTH
            ldiv!(UpperTriangular(_diagblock(V, nr, nc)), view(z, f:l))
        else
            for a in nc:-1:1
                off = (a - 1) * nr
                za = z[f + a - 1] / V[off + a]
                z[f + a - 1] = za
                iszero(za) && continue
                for b in 1:(a - 1)
                    z[f + b - 1] -= V[off + b] * za
                end
            end
        end
        for j in l:-1:f
            zj = z[j]
            iszero(zj) && continue
            for p in Up[j]:(Up[j + 1] - 1)
                z[Ui[p]] -= Ux[p] * zj
            end
        end
    end
    return z
end

# z := Uᵀ \ z in pivot positions, with `f` applied to the entries of U.
function _utsolve!(z::AbstractVector, F::SupernodalLU, f::Fn) where {Fn}
    (; xsup, sn, Up, Ui, Ux) = F
    @inbounds for s in 1:nsuper(F)
        fs = xsup[s]
        l = xsup[s + 1] - 1
        nc = l - fs + 1
        nr = sn.rowptr[s + 1] - sn.rowptr[s]
        V = _vals(sn, s)
        # the entries of Ux are in the rows of earlier supernodes
        for j in fs:l
            acc = z[j]
            for p in Up[j]:(Up[j + 1] - 1)
                acc -= f(Ux[p]) * z[Ui[p]]
            end
            z[j] = acc
        end
        if nc > SOLVE_SCALAR_WIDTH
            ldiv!(_flip(f, UpperTriangular(_diagblock(V, nr, nc))), view(z, fs:l))
        else
            for a in 1:nc
                off = (a - 1) * nr
                acc = z[fs + a - 1]
                for b in 1:(a - 1)
                    acc -= f(V[off + b]) * z[fs + b - 1]
                end
                z[fs + a - 1] = acc / f(V[off + a])
            end
        end
    end
    return z
end

# w := Lᵀ \ w in the row space of B, with `f` applied to the entries of L.
function _ltsolve!(w::AbstractVector, F::SupernodalLU, f::Fn, seg::AbstractVector, tbuf::AbstractVector) where {Fn}
    (; xsup, sn) = F
    @inbounds for s in nsuper(F):-1:1
        rows = _rows(sn, s)
        V = _vals(sn, s)
        nr = length(rows)
        nc = xsup[s + 1] - xsup[s]
        if nr * nc > 4 * UPDATE_SCALAR_MAX
            sv = view(seg, 1:nc)
            for a in 1:nc
                sv[a] = w[rows[a]]
            end
            nb = nr - nc
            if nb > 0
                tv = view(tbuf, 1:nb)
                for b in 1:nb
                    tv[b] = w[rows[nc + b]]
                end
                mul!(sv, _flip(f, view(reshape(V, nr, nc), (nc + 1):nr, 1:nc)), tv, -1, 1)
            end
            ldiv!(_flip(f, UnitLowerTriangular(_diagblock(V, nr, nc))), sv)
            for a in 1:nc
                w[rows[a]] = sv[a]
            end
            continue
        end
        for a in nc:-1:1
            off = (a - 1) * nr
            acc = w[rows[a]]
            for b in (a + 1):nr
                acc -= f(V[off + b]) * w[rows[b]]
            end
            w[rows[a]] = acc
        end
    end
    return w
end

# Scratch for one solve, with the element type of the right-hand side. A solve writes
# nothing to `F`, so that tasks can solve with one factorization in parallel, each with its
# own workspace.
struct SolveWork{T}
    w::Vector{T}
    z::Vector{T}
    seg::Vector{T}
    tbuf::Vector{T}
end
SolveWork{T}(n::Int) where {T} = SolveWork{T}(ntuple(_ -> Vector{T}(undef, n), 4)...)
LinearAlgebra.aliasparts(ws::SolveWork) = (ws.w, ws.z, ws.seg, ws.tbuf)

# the caller's workspace, grown to the size of the solve, or a new one when there is none for
# this element type
function _workspace(ws::SolveWork{T}, ::Type{T}, n::Int) where {T}
    foreach(v -> length(v) < n && resize!(v, n), (ws.w, ws.z, ws.seg, ws.tbuf))
    return ws
end
_workspace(_, ::Type{T}, n::Int) where {T} = SolveWork{T}(n)

# b := op(A) \ b, through B = (Dr·A·Dc)[rowperm, :].
function _ldiv_vec!(F::SupernodalLU, b::AbstractVector, op::Op, ws) where {Op}
    (; w, z, seg, tbuf) = ws
    (; n, pivrow, rowperm, rscale, cscale) = F
    q = F.qfac
    if op === identity
        @inbounds for i in 1:n
            r = rowperm[i]
            w[i] = rscale[r] * b[r]
        end
        for s in 1:nsuper(F)
            _lsolve_super!(w, F, s, seg, tbuf)
        end
        @inbounds for k in 1:n
            z[k] = w[pivrow[k]]
        end
        _usolve!(z, F)
        @inbounds for j in 1:n
            c = q[j]
            b[c] = cscale[c] * z[j]
        end
    else
        fn = op === adjoint ? conj : identity
        @inbounds for k in 1:n
            c = q[k]
            z[k] = cscale[c] * b[c]
        end
        _utsolve!(z, F, fn)
        @inbounds for k in 1:n
            w[pivrow[k]] = z[k]
        end
        _ltsolve!(w, F, fn, seg, tbuf)
        @inbounds for i in 1:n
            r = rowperm[i]
            b[r] = rscale[r] * w[i]
        end
    end
    return b
end

function _ldiv!(F::SupernodalLU, B::AbstractVecOrMat{T}, op::Op, workspace) where {T, Op}
    ws = _workspace(workspace, T, F.n)
    B isa AbstractVector && return _ldiv_vec!(F, B, op, ws)
    for col in axes(B, 2)
        _ldiv_vec!(F, view(B, :, col), op, ws)
    end
    return B
end
