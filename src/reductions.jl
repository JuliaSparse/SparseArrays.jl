# This file is a part of Julia. License is MIT: https://julialang.org/license

## Reductions

# Reductions along a dimension return a dense `Array`, as for dense input. A sparse result
# (issue #43) is opt-in with the keyword `sparse = true`, see `_mapreduce_dim_sparse` below.
# Covers views and adjoints so they reduce like their copy (#377), where Base's `similar`
# would otherwise give a sparse result.
function Base.reducedim_initarray(A::Union{SparseMatrixCSCOrColumnSubset,AdjOrTrans{<:Any,<:SparseMatrixCSCOrColumnSubset},
                                           AdjOrTransSparseVectorOrView},
                                  region, v0, ::Type{R}) where {R}
    fill!(Array{R}(undef, Base.to_shape(Base.reduced_indices(A, region))), v0)
end

# Base seeds `maximum`, `minimum` and `extrema` along a dimension from the first slice and,
# when `A` is empty, takes `map(f, slice)` as the result, which for a sparse `A` is sparse.
# Only that case needs a dense copy of the (empty) slice; otherwise Base reduces the slice
# to a scalar seed and fills through `reducedim_initarray`, which is dense above.
function _reducedim_init_dense(f::F, op::G, A, region) where {F,G}
    ri = Base.reduced_indices(A, region)   # also validates `region`
    any(i -> isempty(axes(A, i)), region) && Base._empty_reduce_error()
    A1 = view(A, ri...)
    isempty(A1) && return map(f, Array(A1))
    # the assertion hides Base's empty-slice branch, which is sparse here, from inference
    return invoke(Base.reducedim_init, Tuple{typeof(f), typeof(op), AbstractArray, typeof(region)},
                  f, op, A, region)::Array
end
for T in (:SparseMatrixCSCOrColumnSubset, :(AdjOrTrans{<:Any,<:SparseMatrixCSCOrColumnSubset}), :SparseVectorOrView,
          :AdjOrTransSparseVectorOrView)
    @eval begin
        Base.reducedim_init(f::F, op::typeof(max), A::$T, region) where {F} = _reducedim_init_dense(f, op, A, region)
        Base.reducedim_init(f::F, op::typeof(min), A::$T, region) where {F} = _reducedim_init_dense(f, op, A, region)
        Base.reducedim_init(f::F, op::typeof(Base._extrema_rf), A::$T, region) where {F<:Base.ExtremaMap} =
            _reducedim_init_dense(f, op, A, region)
        # Base seeds these with zero, from no slice; disambiguates from the `max` method above
        Base.reducedim_init(f::Union{typeof(abs),typeof(abs2)}, op::typeof(max), A::$T, region) =
            Base.reducedim_initarray(A, region, zero(f(zero(eltype(A)))), Base._realtype(f, eltype(A)))
    end
end

# General mapreduce
function _mapreducezeros(f::F, op::G, ::Type{T}, nzeros::Integer, v0) where {F,G,T}
    nzeros == 0 && return v0

    # Reduce over first zero
    zeroval = f(zero(T))
    v = op(v0, zeroval)
    isequal(v, v0) && return v

    # Reduce over remaining zeros
    for i = 2:nzeros
        lastv = v
        v = op(v, zeroval)
        # Bail out early if we reach a fixed point
        isequal(v, lastv) && break
    end

    v
end

function Base._mapreduce(f::F, op::G, ::Base.IndexCartesian, A::SparseMatrixCSCOrColumnSubset{T}) where {F,G,T}
    z = nnz(A)
    n = widelength(A)
    if n == 0
        Base.mapreduce_empty(f, op, T)
    elseif !_commutes(f, op, T)
        # every entry is stored, so skip `f(0)`: it might throw
        z == n ? Base._mapreduce(f, op, nzvalview(A)) : _mapreduce_ordered(f, op, A)
    elseif z == 0
        _mapreducezeros(f, op, T, n-z-1, f(zero(T)))
    else
        _mapreducezeros(f, op, T, n-z, Base._mapreduce(f, op, nzvalview(A)))
    end
end

# Whether the kernels may reorder the values `f` produces before combining them with `op`.
# Every `op` is assumed associative, but only these are trusted to commute. `*` commutes only
# when `f` returns real or complex numbers, which is decided from the inferred type.
# There is one type argument per array being reduced.
_commutes(f, ::Union{typeof(+),typeof(Base.add_sum),typeof(max),typeof(min),typeof(|),typeof(&),
                     typeof(Base.or_any),typeof(Base.and_all),typeof(Base._extrema_rf)}, ::Vararg{Type,N}) where {N} = true
_commutes(f::F, ::Union{typeof(*),typeof(Base.mul_prod)}, Ts::Vararg{Type,N}) where {F,N} =
    Base.promote_op(f, Ts...) <: Union{Real,Complex}
_commutes(f, op, ::Vararg{Type,N}) where {N} = false

# Reduction for an `op` that may not commute: every position is visited in order, stored or
# not. Each run of unstored positions is collapsed into one value (`_foldunstored`) and
# combined with the stored entry after it, so the accumulator takes one call of `op` per
# stored entry. The caller ensures `A` has an unstored entry, so `f(0)` can be evaluated.
function _mapreduce_ordered(f::F, op::G, A::SparseMatrixCSCOrColumnSubset{T}) where {F,G,T}
    rf = Base.BottomRF(op)
    rowval, nzval = getrowval(A), getnzval(A)
    m = size(A, 1)
    z, idem = _unstoredvalue(f, op, T, nnz(A), 1, widelength(A))
    v, dropout = _foldstored(f, op, z, nzvalview(A))
    dropout && return v
    v = Base._InitialValue()
    unstored = widen(0)   # spans columns, so it can exceed typemax(Int)
    @inbounds for col in axes(A, 2)
        prev = 0
        for k in getnzrange(A, col)
            row = Int(rowval[k])
            v = rf(v, _afterunstored(op, z, idem, unstored + (row - prev - 1), f(nzval[k])))
            unstored, prev = widen(0), row
        end
        unstored += m - prev
    end
    return unstored == 0 ? v : rf(v, _foldunstored(op, z, idem, unstored))
end
function _mapreduce_ordered(f::F, op::G, A::SparseVectorOrView{T}) where {F,G,T}
    rf = Base.BottomRF(op)
    nzind, nzval = nonzeroinds(A), nonzeros(A)
    z, idem = _unstoredvalue(f, op, T, nnz(A), 1, length(A))
    v, dropout = _foldstored(f, op, z, nzval)
    dropout && return v
    v = Base._InitialValue()
    prev = 0
    @inbounds for k in eachindex(nzind, nzval)
        i = Int(nzind[k])
        v = rf(v, _afterunstored(op, z, idem, i - prev - 1, f(nzval[k])))
        prev = i
    end
    n = length(A) - prev
    return n == 0 ? v : rf(v, _foldunstored(op, z, idem, n))
end
# Fast path of `_mapreduce_ordered`: fold the stored values alone, in order, and check in the
# same pass whether `z = f(0)` is a two-sided identity for each of them, in value and type.
# If it is, the unstored entries cannot change the result wherever they lie, and the flag
# returned is `true`. The loop is `@simd`, so that a plain `op` such as `(a, b) -> a + b`
# vectorizes; chunks are combined pairwise, as in Base's reductions.
function _foldstored(f::F, op::G, z, nzval::AbstractVector) where {F,G}
    isempty(nzval) && return z, false
    # an `op` with no identity, such as `vcat`, fails here before the full pass
    _isidentity(op, z, f(@inbounds nzval[1])) || return z, false
    return _foldstored(f, op, z, nzval, firstindex(nzval), lastindex(nzval))
end
function _foldstored(f::F, op::G, z, nzval::AbstractVector, lo::Int, hi::Int) where {F,G}
    if hi - lo < 1024
        x = f(@inbounds nzval[lo])
        dropout = _isidentity(op, z, x)
        v = Base.reduce_first(op, x)
        @inbounds @simd for k in lo+1:hi
            x = f(nzval[k])
            dropout &= _isidentity(op, z, x)
            v = op(v, x)
        end
        return v, dropout
    end
    mid = (lo + hi) >>> 1
    v, dropout = _foldstored(f, op, z, nzval, lo, mid)
    dropout || return v, false
    w, dropout = _foldstored(f, op, z, nzval, mid + 1, hi)
    return op(v, w), dropout
end
@inline _isidentity(op::G, z, x) where {G} = _sameas(op(z, x), x) & _sameas(op(x, z), x)
@inline _sameas(y, x) = typeof(y) === typeof(x) && (isbits(x) ? y === x : isequal(y, x))
# Returns `z`, which is `f(0)` as `op` first sees it, and `idem`, whether `op(z, z)` is `z` in
# value and type, in which case a run of unstored entries of any length is just `z`.
# `op(z, z)` is evaluated only if two unstored entries must be adjacent, because `nslices`
# slices of length `len` holding `nstored` entries cannot separate them all. Otherwise
# the dense reduction would never compute it, and it might throw; `idem` is then `nothing`.
function _unstoredvalue(f::F, op::G, ::Type{T}, nstored::Integer, nslices::Integer, len::Integer) where {F,G,T}
    z = Base.reduce_first(op, f(zero(T)))
    2 * Int128(nstored) < Int128(nslices) * (Int128(len) - 1) || return z, nothing
    zz = op(z, z)
    return z, typeof(zz) === typeof(z) && isequal(zz, z)
end
# `z` folded with itself over `n > 0` consecutive positions, by repeated squaring
@inline function _foldunstored(op::G, z, idem::Union{Nothing,Bool}, n) where {G}
    (idem === true || n == 1) && return z
    p = r = z
    n -= 1
    while n > 0
        isodd(n) && (r = op(r, p))
        n >>= 1
        n > 0 && (p = op(p, p))
    end
    return r
end
# a run of `n` unstored positions folded, then combined with the stored value `x` after it
@inline _afterunstored(op::G, z, idem::Union{Nothing,Bool}, n, x) where {G} = n == 0 ? x : op(_foldunstored(op, z, idem, n), x)

# Specialized mapreduce for +/*/min/max/_extrema_rf. The entries a sparse array does not
# store are folded in at once, as `reduce_first` of `f(0)` (an `Int` for `sum` and `prod` of
# small integers, as for dense input) times or to the power of their count, in the type the
# accumulator `v0` has reached: `init` or another mapped value may have widened it.
_mapreducezeros(f::F, op::Union{typeof(Base.add_sum),typeof(+)}, ::Type{T}, nzeros::Integer, v0) where {F,T} =
    nzeros == 0 ? Base.reduce_first(op, v0) : op(_addzeros(_unstored(op, f, T, v0), nzeros), v0)
_mapreducezeros(f::F, op::Union{typeof(Base.mul_prod),typeof(*)},::Type{T}, nzeros::Integer, v0) where {F,T} =
    nzeros == 0 ? Base.reduce_first(op, v0) : op(_powzeros(_unstored(op, f, T, v0), nzeros), v0)
# `z` to the power of `nzeros`. An eltype may define `^` for an `Int` power only, so a count
# from `widelength` is split into `Int` powers, as `_addzeros` splits it into factors.
_powzeros(z, nzeros) = z^nzeros
function _powzeros(z, nzeros::Int128)
    nzeros <= typemax(Int) && return z^Int(nzeros)
    q, r = divrem(nzeros, typemax(Int))
    return (z^typemax(Int))^Int(q) * z^Int(r)
end
_unstored(op, f, ::Type{T}, v0) where T = _widen(Base.reduce_first(op, f(zero(T))), v0)
_widen(z, v0) = _widen(z, typeof(v0))
_widen(z, ::Type{S}) where S = convert(promote_type(typeof(z), S), z)
# `nzeros` copies of `z` added up, in the type `+` keeps for them, as when dense input is
# summed: a small integer, or a complex number of them, wraps rather than widening to the
# count's `Int`, and a `Rational{Int8}` and the like is converted back from the product with
# the count. A count from `widelength` is an `Int128`, which would widen `Complex{Int}` and
# the like, so it is split into `Int` factors.
_addzeros(z, nzeros) = _sumtype(z, z * nzeros)
function _addzeros(z, nzeros::Int128)
    nzeros <= typemax(Int) && return _addzeros(z, Int(nzeros))
    q, r = divrem(nzeros - 1, typemax(Int))
    return _sumtype(z, z * Int(q) * typemax(Int) + z * Int(r + 1))
end
_addzeros(z::Base.BitInteger, nzeros) = z * (nzeros % typeof(z))
_addzeros(z::Base.BitInteger, nzeros::Int128) = z * (nzeros % typeof(z))
_addzeros(z::Complex{<:Base.BitInteger}, nzeros) = complex(_addzeros(real(z), nzeros), _addzeros(imag(z), nzeros))
_addzeros(z::Complex{<:Base.BitInteger}, nzeros::Int128) = complex(_addzeros(real(z), nzeros), _addzeros(imag(z), nzeros))
_sumtype(z, y) = convert(Base.promote_op(+, typeof(z), typeof(z)), y)
_mapreducezeros(f::F, op::Union{typeof(min),typeof(max)}, ::Type{T}, nzeros::Integer, v0) where {F,T} =
    nzeros == 0 ? v0 : op(v0, f(zero(T)))
_mapreducezeros(f::Base.ExtremaMap, op::typeof(Base._extrema_rf), ::Type{T}, nzeros::Integer, v0) where {T} =
    nzeros == 0 ? v0 : op(v0, f(zero(T)))

# Specialized mapreduce for any and all
# Each value of the predicate is checked to be Boolean, as the dense reductions check it:
# `|` and `&` would absorb another value next to a `missing`, or combine two of them.
_boolean(v::Union{Bool,Missing}) = v
_boolean(v) = v::Bool
_booleanpredicate(f::F) where {F} = _boolean ∘ f
Base._any(f, A::SparseMatrixCSCOrColumnSubset, ::Colon) =
    iszero(widelength(A)) ? false : Base._mapreduce(_booleanpredicate(f), |, IndexCartesian(), A)
Base._all(f, A::SparseMatrixCSCOrColumnSubset, ::Colon) =
    iszero(widelength(A)) ? true  : Base._mapreduce(_booleanpredicate(f), &, IndexCartesian(), A)

function Base._mapreduce(f::F, op::Union{typeof(Base.mul_prod),typeof(*)}, ::Base.IndexCartesian, A::SparseMatrixCSCOrColumnSubset{T}) where {F,T}
    nnzA = nnz(A)
    nzeros = widelength(A) - nnzA
    if nzeros == 0
        # No zeros, so don't compute f(0) since it might throw
        Base._mapreduce(f, op, nzvalview(A))
    elseif !_commutes(f, op, T)
        _mapreduce_ordered(f, op, A)
    else
        v = _powzeros(Base.reduce_first(op, f(zero(T))), nzeros)
        (nnzA == 0 || (_iszero(v) && Base.promote_op(f, T) <: Integer)) && return v
        r = v*Base._mapreduce(f, op, nzvalview(A))
        # A zero ends the product unless a stored `Inf` or `NaN` makes it `NaN`. The product
        # of the stored entries may also have overflowed to one; folding them into the zero
        # instead cannot.
        (_iszero(r) || !_iszero(v)) ? r : mapfoldl(f, op, nzvalview(A); init=v)
    end
end

# The `sparse` keyword, the opt-in for a sparse result (issue #43): `sum(A; dims = 2, sparse = true)`
# and the other reductions along a dimension return a `SparseMatrixCSC` (a `SparseVector` for a
# sparse vector) that stores an entry only for the rows or columns of `A` that store one (all of
# them when a slice that stores
# nothing reduces to something nonzero, as for `f(0) != 0`), in time proportional to
# nnz(A) + length(result) rather than to length(A). Base's `sum`, `prod`, `maximum` and
# `minimum` forward unknown keywords to `mapreduce`, so the `mapreduce` method serves them all; `any`,
# `all` and `count` do not and get their own methods below. A view without compressed storage
# is reduced as its copy. `dims::D` compiles each method for the type of `dims`, as Base does: the
# default `:` is a `Function`, which is not specialized on otherwise, and the kernels would then
# be compiled to iterate a function (#1365).
for T in (:SparseMatrixCSCOrSubArray, :(AdjOrTrans{<:Any,<:SparseMatrixCSCOrColumnSubset}), :SparseVectorOrView,
          :AdjOrTransSparseVectorOrView)
    @eval Base.@constprop :aggressive function Base.mapreduce(f, op, A::$T; dims::D=:, init=Base._InitialValue(), sparse::Bool=false) where {D}
        sparse || return Base._mapreduce_dim(f, op, init, _compressed(A), dims)
        dims === (:) && throw(ArgumentError("a sparse result needs a reduction along a dimension, pass `dims`"))
        return _mapreduce_dim_sparse(f, op, init, _compressed(A), dims)
    end
    for (fname, _fname, op) in ((:any, :_any, :(Base.or_any)), (:all, :_all, :(Base.and_all)))
        @eval begin
            Base.$fname(A::$T; dims::D=:, sparse::Bool=false) where {D} = Base.$fname(identity, A; dims, sparse)
            Base.@constprop :aggressive Base.$fname(f, A::$T; dims::D=:, sparse::Bool=false) where {D} =
                sparse ? mapreduce(f, $op, A; dims, sparse) : Base.$_fname(f, _compressed(A), dims)
        end
    end
    @eval begin
        Base.count(A::$T; dims::D=:, init=0, sparse::Bool=false) where {D} = count(identity, A; dims, init, sparse)
        Base.@constprop :aggressive Base.count(f, A::$T; dims::D=:, init=0, sparse::Bool=false) where {D} =
            sparse ? mapreduce(Base._bool(f), Base.add_sum, A; dims, init, sparse) : Base._count(f, _compressed(A), dims, init)
    end
end

# What Base's `count(f, A; init)` returns, which sums `f`'s `Bool`s onto `init` with `add_sum`:
# `init` for an empty array, else `init + n` in the type of `add_sum(init, false)`, which
# widens a small integer or a `Bool`.
_count_total(init, n, len) = iszero(len) ? init : (v = Base.add_sum(init, false); v + oftype(v, n))

# `mapreduce` of a binary `f` over two sparse arrays of one shape (#33), without the array
# `map(f, A, B)` that Base's method reduces. `op` is taken to be associative, and to be
# commutative only where it is known to be, so the mapped values keep the order of the elements.
# A reduction along a dimension, an empty array and a shape mismatch are left to Base's method.
for T in (:SparseVectorOrView, :SparseMatrixCSCOrColumnSubset)
    @eval function Base.mapreduce(f::F, op::G, A::$T, B::$T; dims::D=:, init=Base._InitialValue(), kw...) where {F,G,D}
        (dims === (:) && isempty(kw) && size(A) == size(B) && !iszero(widelength(A))) ||
            return reduce(op, map(f, A, B); dims, init, kw...)
        return _commutes(f, op, eltype(A), eltype(B)) ? _mapreduce_unordered(f, op, init, A, B) :
                                                         _mapreduce_ordered(f, op, init, A, B)
    end
end

# An `op` not known to commute is folded over the positions in their order. A zero is taken
# only where an entry is not stored, as an array that stores every entry need not have one.
function _mapreduce_ordered(f::F, op::G, init, A::AbstractArray{Ta}, B::AbstractArray{Tb}) where {F,G,Ta,Tb}
    rf = Base.BottomRF(op)
    Ai, Av, Bi, Bv = getrowval(A), getnzval(A), getrowval(B), getnzval(B)
    m = size(A, 1)
    v = init
    unstored = widen(0)   # positions that neither array stores, since the last one folded
    @inbounds for col in axes(A, 2)
        ra, rb = getnzrange(A, col), getnzrange(B, col)
        ia, ib = first(ra), first(rb)
        ea, eb = last(ra), last(rb)
        prev = 0
        while ia <= ea && ib <= eb
            row = Int(min(Ai[ia], Bi[ib]))
            x, ia, ib = _merge_step(f, Ai, Av, ia, Bi, Bv, ib)
            v = rf(_foldunstored(f, rf, v, Ta, Tb, unstored + (row - prev - 1)), x)
            unstored, prev = widen(0), row
        end
        while ia <= ea
            row = Int(Ai[ia])
            v = rf(_foldunstored(f, rf, v, Ta, Tb, unstored + (row - prev - 1)), f(Av[ia], zero(Tb)))
            unstored, prev = widen(0), row
            ia += 1
        end
        while ib <= eb
            row = Int(Bi[ib])
            v = rf(_foldunstored(f, rf, v, Ta, Tb, unstored + (row - prev - 1)), f(zero(Ta), Bv[ib]))
            unstored, prev = widen(0), row
            ib += 1
        end
        unstored += m - prev
    end
    v = _foldunstored(f, rf, v, Ta, Tb, unstored)
    v isa Base._InitialValue && throw(ArgumentError("reducing over an empty collection is not allowed"))
    return v
end
# `v` folded with `f` at `n` consecutive positions that neither array stores. The mapped values
# there are all one value, so regrouping them, which an associative `op` allows, folds the
# run in O(log(n)) calls of `op`.
@inline function _foldunstored(f::F, rf, v, ::Type{Ta}, ::Type{Tb}, n) where {F,Ta,Tb}
    n == 0 && return v
    z = f(zero(Ta), zero(Tb))
    v = rf(v, z)
    n == 1 && return v
    op = rf.rf
    p = r = _widen(Base.reduce_first(op, z), v)
    n -= 2
    while n > 0
        isodd(n) && (r = op(r, p))
        n >>= 1
        n > 0 && (p = op(p, p))
    end
    return op(v, r)
end

# Where `op` commutes the merge feeds two accumulators in turn, as a single chain of `op` is
# bound by its latency, which is long for `max` and `min` of floats, and the positions
# neither array stores are folded in last.
function _mapreduce_unordered(f::F, op::G, init, A::AbstractArray{Ta}, B::AbstractArray{Tb}) where {F,G,Ta,Tb}
    rf = Base.BottomRF(op)
    Ai, Av, Bi, Bv = getrowval(A), getnzval(A), getrowval(B), getnzval(B)
    v, w = init, Base._InitialValue()
    stored = 0   # positions that either array stores
    @inbounds for col in axes(A, 2)
        ra, rb = getnzrange(A, col), getnzrange(B, col)
        ia, ib = first(ra), first(rb)
        ea, eb = last(ra), last(rb)
        while ia <= ea && ib <= eb
            x, ia, ib = _merge_step(f, Ai, Av, ia, Bi, Bv, ib)
            v = rf(v, x)
            stored += 1
            (ia <= ea && ib <= eb) || break
            x, ia, ib = _merge_step(f, Ai, Av, ia, Bi, Bv, ib)
            v, w = _fold_second(rf, v, w, x, init)
            stored += 1
        end
        stored += (ea - ia + 1) + (eb - ib + 1)
        while ia < ea
            v = rf(v, f(Av[ia], zero(Tb)))
            v, w = _fold_second(rf, v, w, f(Av[ia+1], zero(Tb)), init)
            ia += 2
        end
        ia == ea && (v = rf(v, f(Av[ia], zero(Tb))))
        while ib < eb
            v = rf(v, f(zero(Ta), Bv[ib]))
            v, w = _fold_second(rf, v, w, f(zero(Ta), Bv[ib+1]), init)
            ib += 2
        end
        ib == eb && (v = rf(v, f(zero(Ta), Bv[ib])))
    end
    w isa Base._InitialValue || (v = v isa Base._InitialValue ? w : op(v, w))
    nzeros = widelength(A) - stored
    if v isa Base._InitialValue   # nothing stored and no `init`: seed with one unstored position
        v = rf(v, f(zero(Ta), zero(Tb)))
        nzeros -= 1
    end
    return _mapreducezeros(z -> f(z, zero(Tb)), op, Ta, nzeros, v)
end
# With an `init` there is one accumulator: `init` may have widened it, as for small integers,
# and a second one seeded with a mapped value would not be.
@inline _fold_second(rf, v, w, x, ::Base._InitialValue) = v, rf(w, x)
@inline _fold_second(rf, v, w, x, init) = rf(v, x), w
# `f` at the next position that `A` or `B` stores, and the indices past it
Base.@propagate_inbounds function _merge_step(f::F, Ai, Av::AbstractVector{Ta}, ia, Bi, Bv::AbstractVector{Tb}, ib) where {F,Ta,Tb}
    ja, jb = Ai[ia], Bi[ib]
    if ja == jb
        return f(Av[ia], Bv[ib]), ia + 1, ib + 1
    elseif ja < jb
        return f(Av[ia], zero(Tb)), ia + 1, ib
    else
        return f(zero(Ta), Bv[ib]), ia, ib + 1
    end
end

# The slices are reduced the way Base's dense result is: seeded with `init` when given and
# otherwise with `mapreduce_first` of their first element, with the entries a slice does not
# store folded in through `_mapreducezeros`.
_seed(f, op, ::Base._InitialValue, x) = Base.mapreduce_first(f, op, x)
_seed(f, op, init, x) = op(init, f(x))
# element type of the dense result, taken from Base's initialization of a 1 x 1 stand-in with
# `A`'s element type. Base may map the stand-in's entry, so it is a zero only if `A` has one.
_reduced_eltype(f, op, ::Base._InitialValue, A::AbstractArray{T}) where T =
    eltype(Base.reducedim_init(f, op, fill!(Matrix{T}(undef, 1, 1), nnz(A) == length(A) > 0 ? _firststored(A) : zero(T)), 1))
_reduced_eltype(f, op, init, A) = typeof(init)
_firststored(A::AbstractVector) = first(nonzeros(A))
_firststored(A::AbstractMatrix) = getnzval(A)[first(getnzrange(A, 1))]
# the reduction of a slice with no entries at all, as Base initializes the dense result
_reduced_empty(f, op, ::Base._InitialValue, ::Type{T}) where T =
    Base.reducedim_init(f, op, Matrix{T}(undef, 0, 1), 1)[1]
_reduced_empty(f, op, init, ::Type{T}) where T = init
# the reduction of a slice of length `len` that stores nothing
_reduce_unstored(f, op, init, ::Type{T}, len) where T =
    len == 0 ? _reduced_empty(f, op, init, T) : _mapreducezeros(f, op, T, len - 1, _seed(f, op, init, zero(T)))

function _sparse_reduced_eltype(f, op, init, A)
    Tr = _reduced_eltype(f, op, init, A)
    applicable(zero, Tr) || throw(ArgumentError("cannot store a sparse result of element type $Tr, " *
        "which has no zero (as for `extrema`); reduce without `sparse = true`"))
    return Tr
end

# A slice of `A'` is a slice of `A` along the other dimension. Reducing both dimensions folds
# the elements in their order, which the parent does not share.
function _mapreduce_dim_sparse(f, op, init, A::AdjOrTrans, dims)
    1 in dims && 2 in dims && return _mapreduce_dim_sparse(f, op, init, copy(A), dims)
    g = A isa Adjoint ? adjoint : transpose
    return permutedims(_mapreduce_dim_sparse(f ∘ g, op, init, parent(A), map(_switch_dim12, dims)), (2, 1))
end
_switch_dim12(d) = d == 1 ? 2 : d == 2 ? 1 : d
# the single row is the parent: reduced along the columns it folds the parent, and reduced
# along the row alone there is an entry per element
function _mapreduce_dim_sparse(f, op, init, A::AdjOrTransSparseVectorOrView, dims)
    r = _mapreduce_dim_sparse(f ∘ wrapperop(A), op, init, parent(A), map(_switch_dim12, dims))
    return _rowmatrix(length(r), nonzeroinds(r), nonzeros(r))
end

function _mapreduce_dim_sparse(f, op, init, A::SparseVectorOrView{T,Ti}, dims) where {T,Ti}
    Base.reduced_indices(A, dims)   # validates `dims`
    Tr = _sparse_reduced_eltype(f, op, init, A)
    # a dimension beyond 1: every entry is a slice of its own
    1 in dims || return convert(SparseVector{Tr,Ti}, map(x -> _seed(f, op, init, x), A isa SubArray ? copy(A) : A))
    v = isempty(A) ? _reduced_empty(f, op, init, T) : _seed(identity, op, init, mapreduce(f, op, A))
    return nnz(A) > 0 || !isequal(v, zero(Tr)) ? SparseVector(1, Ti[1], Tr[v]) : spzeros(Tr, Ti, 1)
end

function _mapreduce_dim_sparse(f, op, init, A::SparseMatrixCSCOrColumnSubset{T,Ti}, dims) where {T,Ti}
    m, n = size(A)
    rm, rn = map(length, Base.reduced_indices(A, dims))   # also validates `dims`
    Tr = _sparse_reduced_eltype(f, op, init, A)
    if rm == rn == 1
        R = spzeros(Tr, Ti, 1, 1)
        v = isempty(A) ? _reduced_empty(f, op, init, T) : _seed(identity, op, init, mapreduce(f, op, A))
        if nnz(A) > 0 || !isequal(v, zero(Tr))
            push!(getrowval(R), 1)
            push!(getnzval(R), v)
            getcolptr(R)[2] = 2
        end
        return R
    elseif (rm == 1 || rn == 1) && !_inorder(f, op, A)
        return _mapreduce_dim_sparse_ordered(f, op, init, A, dims, Tr, rm == 1)
    elseif rm == 1
        return _mapreducerows_sparse!(f, op, init, spzeros(Tr, Ti, 1, n), A)
    elseif rn == 1
        return _mapreducecols_sparse!(f, op, init, spzeros(Tr, Ti, m, 1), A)
    else
        # a dimension beyond 2: every entry is a slice of its own
        return convert(SparseMatrixCSC{Tr,Ti}, map(x -> _seed(f, op, init, x), A isa SubArray ? copy(A) : A))
    end
end

# `sparse = true` for an `op` that may not commute. The two sparse kernels below fold each
# slice's stored entries before its unstored ones, so they cannot be used. The dense
# reduction folds in order, in time proportional to nnz(A) + length(result) as well; its
# result is stored in the pattern those kernels would give.
function _mapreduce_dim_sparse_ordered(f, op, init, A::SparseMatrixCSCOrColumnSubset{T,Ti}, dims, ::Type{Tr},
                                       alongrows::Bool) where {T,Ti,Tr}
    m, n = size(A)
    D = Base._mapreduce_dim(f, op, init, A, dims)
    stores = fill(false, alongrows ? n : m)
    if alongrows
        @inbounds for col in 1:n
            stores[col] = !isempty(getnzrange(A, col))
        end
    else
        @inbounds for i in view(getrowval(A), _storedinds(A))
            stores[i] = true
        end
    end
    # a slice that stores nothing is kept when its reduction is not a zero
    z = zero(Tr)
    @inbounds for i in eachindex(stores)
        stores[i] || (stores[i] = !isequal(D[i], z))
    end
    inds = convert(Vector{Ti}, findall(stores))
    vals = Tr[D[i] for i in inds]
    alongrows || return SparseMatrixCSC(m, 1, Ti[1, length(inds) + 1], inds, vals)
    colptr = Vector{Ti}(undef, n + 1)
    colptr[1] = 1
    @inbounds for col in 1:n
        colptr[col + 1] = colptr[col] + stores[col]
    end
    return SparseMatrixCSC(1, n, colptr, fill!(inds, 1), vals)
end

# `R` is a structurally empty `1 x n` sparse matrix: its columns are built in order
function _mapreducerows_sparse!(f, op, init, R::SparseMatrixCSC, A::SparseMatrixCSCOrColumnSubset{T}) where T
    nzval = getnzval(A)
    m, n = size(A)
    z = zero(eltype(R))
    # the reduction of a column that stores nothing; when every column is full it is not
    # needed and f(0) is not evaluated, since it might throw
    zunstored = nnz(A) == m*n && m > 0 ? z : _reduce_unstored(f, op, init, T, m)
    store_unstored = !isequal(zunstored, z)
    Rcolptr, Rrowval, Rnzval = getcolptr(R), getrowval(R), getnzval(R)
    nstored = store_unstored ? n : count(col -> !isempty(getnzrange(A, col)), 1:n)
    resize!(Rrowval, nstored)
    fill!(Rrowval, 1)
    resize!(Rnzval, nstored)
    k = 0
    @inbounds for col in 1:n
        rng = getnzrange(A, col)
        if isempty(rng)
            store_unstored || (Rcolptr[col+1] = k + 1; continue)
            v = zunstored
        else
            r = _seed(f, op, init, nzval[first(rng)])
            @simd for j in first(rng)+1:last(rng)
                r = op(r, f(nzval[j]))
            end
            v = _mapreducezeros(f, op, T, m - length(rng), r)
        end
        k += 1
        Rnzval[k] = v
        Rcolptr[col+1] = k + 1
    end
    return R
end

# `R` is a structurally empty `m x 1` sparse matrix. With enough stored entries the rows are
# reduced in a dense workspace that is then compressed into `R`; a hypersparse `A` instead has
# its stored entries sorted by row so that only the rows storing something are ever visited.
function _mapreducecols_sparse!(f, op, init, R::SparseMatrixCSC, A::SparseMatrixCSCOrColumnSubset{T}) where T
    m, n = size(A)
    Tr = eltype(R)
    z = zero(Tr)
    rows = view(getrowval(A), _storedinds(A))
    vals = view(getnzval(A), _storedinds(A))
    nz = length(rows)
    zunstored = nz == m*n && n > 0 ? z : _reduce_unstored(f, op, init, T, n)
    store_unstored = !isequal(zunstored, z)
    Rcolptr, Rrowval, Rnzval = getcolptr(R), getrowval(R), getnzval(R)
    if store_unstored || 8 * nz >= m
        W = Vector{Tr}(undef, m)
        cnt = zeros(Int, m)   # stored entries seen in each row
        @inbounds for j in eachindex(rows, vals)
            i = rows[j]
            W[i] = cnt[i] == 0 ? _seed(f, op, init, vals[j]) : op(W[i], f(vals[j]))
            cnt[i] += 1
        end
        resize!(Rrowval, m)
        resize!(Rnzval, m)
        k = 0
        @inbounds for i in 1:m
            if cnt[i] > 0
                k += 1
                Rrowval[k] = i
                Rnzval[k] = _mapreducezeros(f, op, T, n - cnt[i], W[i])
            elseif store_unstored
                k += 1
                Rrowval[k] = i
                Rnzval[k] = zunstored
            end
        end
        resize!(Rrowval, k)
        resize!(Rnzval, k)
    else
        perm = sortperm(rows; alg=Base.Sort.DEFAULT_STABLE)   # keeps each row's entries in column order
        s = 1
        @inbounds while s <= nz
            row = rows[perm[s]]
            r = _seed(f, op, init, vals[perm[s]])
            t = s + 1
            while t <= nz && rows[perm[t]] == row
                r = op(r, f(vals[perm[t]]))
                t += 1
            end
            push!(Rrowval, row)
            push!(Rnzval, _mapreducezeros(f, op, T, n - (t - s), r))
            s = t
        end
    end
    Rcolptr[2] = length(Rnzval) + 1
    return R
end

# General mapreducedim
function _mapreducerows!(f, op, R::AbstractArray, A::SparseMatrixCSCOrColumnSubset{T}) where T
    require_one_based_indexing(A, R)
    rowval = getrowval(A)
    nzval = getnzval(A)
    m, n = size(A)
    @inbounds for col in axes(A,2)
        r = R[1, col]
        @simd for j in getnzrange(A, col)
            r = op(r, f(nzval[j]))
        end
        R[1, col] = _mapreducezeros(f, op, T, m-length(getnzrange(A, col)), r)
    end
    R
end

function _mapreducecols!(f, op, R::AbstractArray, A::SparseMatrixCSCOrColumnSubset{Tv,Ti}) where {Tv,Ti}
    require_one_based_indexing(A, R)
    rowval = getrowval(A)
    nzval = getnzval(A)
    m, n = size(A)
    rownz = fill(convert(Ti, n), m)
    @inbounds for col in axes(A,2)
        @simd for j in getnzrange(A, col)
            row = rowval[j]
            R[row, 1] = op(R[row, 1], f(nzval[j]))
            rownz[row] -= 1
        end
    end
    @inbounds for i = 1:m
        R[i, 1] = _mapreducezeros(f, op, Tv, Int(rownz[i]), R[i, 1])
    end
    R
end

# The kernels above fold each slice's stored entries first and its unstored ones last. That
# matches element order only when `op` commutes or every entry is stored; otherwise the
# kernels below fold the unstored entries where they lie.
_inorder(f, op, A::AbstractArray{T}) where {T} = _commutes(f, op, T) || nnz(A) == widelength(A)
function _mapreducerows_ordered!(f::F, op::G, R::AbstractArray, A::SparseMatrixCSCOrColumnSubset{T}) where {F,G,T}
    require_one_based_indexing(A, R)
    rowval, nzval = getrowval(A), getnzval(A)
    m = size(A, 1)
    z, idem = _unstoredvalue(f, op, T, nnz(A), size(A, 2), m)
    @inbounds for col in axes(A, 2)
        r = R[1, col]
        prev = 0
        for j in getnzrange(A, col)
            row = Int(rowval[j])
            r = op(r, _afterunstored(op, z, idem, row - prev - 1, f(nzval[j])))
            prev = row
        end
        R[1, col] = prev == m ? r : op(r, _foldunstored(op, z, idem, m - prev))
    end
    R
end
function _mapreducecols_ordered!(f::F, op::G, R::AbstractArray, A::SparseMatrixCSCOrColumnSubset{T}) where {F,G,T}
    require_one_based_indexing(A, R)
    rowval, nzval = getrowval(A), getnzval(A)
    m, n = size(A)
    z, idem = _unstoredvalue(f, op, T, nnz(A), m, n)
    lastcol = zeros(Int, m)   # the last column folded into each row
    @inbounds for col in axes(A, 2), j in getnzrange(A, col)
        row = rowval[j]
        R[row, 1] = op(R[row, 1], _afterunstored(op, z, idem, col - lastcol[row] - 1, f(nzval[j])))
        lastcol[row] = col
    end
    @inbounds for i in 1:m
        lastcol[i] == n || (R[i, 1] = op(R[i, 1], _foldunstored(op, z, idem, n - lastcol[i])))
    end
    R
end

function Base._mapreducedim!(f::F, op::G, R::AbstractArray, A::SparseMatrixCSCOrColumnSubset{T}) where {F,G,T}
    require_one_based_indexing(A, R)
    lsiz = Base.check_reducedims(R,A)
    isempty(A) && return R

    if size(R, 1) == size(R, 2) == 1
        # Reduction along both columns and rows
        R[1, 1] = op(R[1, 1], mapreduce(f, op, A))
    elseif size(R, 1) == 1
        # Reduction along rows
        _inorder(f, op, A) ? _mapreducerows!(f, op, R, A) : _mapreducerows_ordered!(f, op, R, A)
    elseif size(R, 2) == 1
        # Reduction along columns
        _inorder(f, op, A) ? _mapreducecols!(f, op, R, A) : _mapreducecols_ordered!(f, op, R, A)
    else
        # Reduction along a dimension > 2
        # Compute op(R, f(A))
        m, n = size(A)
        rowval = getrowval(A)
        nzval = getnzval(A)
        if nnz(A) == m*n
            # No zeros, so don't compute f(0) since it might throw
            @inbounds for col in axes(A,2)
                @simd for j in getnzrange(A, col)
                    R[rowval[j], col] = op(R[rowval[j], col], f(nzval[j]))
                end
            end
        else
            zeroval = f(zero(T))
            @inbounds for col in axes(A,2)
                lastrow = 0
                for j in getnzrange(A, col)
                    row = rowval[j]
                    @simd for i = lastrow+1:row-1 # Zeros before this nonzero
                        R[i, col] = op(R[i, col], zeroval)
                    end
                    R[row, col] = op(R[row, col], f(nzval[j]))
                    lastrow = row
                end
                @simd for i = lastrow+1:m         # Zeros at end
                    R[i, col] = op(R[i, col], zeroval)
                end
            end
        end
    end
    R
end

# LinearAlgebra forwards the commutative reductions of an adjoint or transpose to its parent;
# this covers the others. Reducing both dimensions folds the elements in their order, which
# the parent does not share.
function Base._mapreducedim!(f, op, R::AbstractMatrix, A::AdjOrTrans{<:Any,<:SparseMatrixCSCOrColumnSubset})
    if size(R, 1) == size(R, 2) == 1
        Base._mapreducedim!(f, op, R, copy(A))
    else
        Base._mapreducedim!(f ∘ (A isa Adjoint ? adjoint : transpose), op, PermutedDimsArray(R, (2, 1)), parent(A))
    end
    return R
end

# The single row is the parent, folded in its own order when the reduction is along the
# columns, and mapped entry by entry when it is along the row alone.
function Base._mapreducedim!(f, op, R::AbstractMatrix, A::AdjOrTransSparseVectorOrView)
    Base.check_reducedims(R, A)
    g = f ∘ wrapperop(A)
    if size(R, 2) == 1
        isempty(A) || (R[1, 1] = op(R[1, 1], Base._mapreduce(g, op, IndexCartesian(), parent(A))))
    else
        Base.mapreducedim!(g, op, vec(R), parent(A))
    end
    return R
end

# Specialized mapreducedim for + cols to avoid allocating a
# temporary array when f(0) == 0
function _mapreducecols!(f, op::typeof(+), R::AbstractArray, A::SparseMatrixCSCOrColumnSubset{Tv,Ti}) where {Tv,Ti}
    require_one_based_indexing(A, R)
    rowval = getrowval(A)
    nzval = getnzval(A)
    m, n = size(A)
    if nnz(A) == m*n
        # No zeros, so don't compute f(0) since it might throw
        @inbounds for col in axes(A,2)
            @simd for j in getnzrange(A, col)
                R[rowval[j], 1] = op(R[rowval[j], 1], f(nzval[j]))
            end
        end
    else
        zeroval = _widen(f(zero(Tv)), eltype(R))
        if isequal(zeroval, zero(Tv))
            # Case where f(0) == 0
            @inbounds for col in axes(A,2)
                @simd for j in getnzrange(A, col)
                    R[rowval[j], 1] += f(nzval[j])
                end
            end
        else
            # Case where f(0) != 0
            rownz = fill(convert(Ti, n), m)
            @inbounds for col in axes(A,2)
                @simd for j in getnzrange(A, col)
                    row = rowval[j]
                    R[row, 1] += f(nzval[j])
                    rownz[row] -= 1
                end
            end
            for i = 1:m
                # a row stored in full has no `f(0)` to add, which need not be finite
                rownz[i] == 0 || (R[i, 1] += _addzeros(zeroval, rownz[i]))
            end
        end
    end
    R
end

# any(pred, A, dims = 1) => mapreduce(pred, |, A, dims = 1)
# `R` holds the initial value of each column, which the column's reduction is folded into.
# With `negate`, `pred` is the negated predicate of an `&` reduction, see below.
function _mapreducerows!(pred::P, ::typeof(|), R::AbstractMatrix{Bool}, A::SparseMatrixCSCOrColumnSubset{Tv},
                         negate::Bool = false) where {P, Tv}
    nzval = getnzval(A)
    m, n = size(A)
    @inbounds for ii in axes(A,2)
        # an initial value that already decides the column
        R[1, ii] == negate || continue
        rng = getnzrange(A, ii)
        len = length(rng)
        if len < m && pred(zero(Tv))
            # an unstored entry satisfies the predicate
            r = true
        else
            # reduce over the stored values
            r = false
            for jj in rng
                r = pred(nzval[jj])
                r && break
            end
        end
        R[1, ii] = r != negate
    end
    return R
end
# all(pred, A, dims = 1) => mapreduce(pred, &, A, dims = 1) == .!mapreduce(!pred, |, A, dims = 1)
_mapreducerows!(pred::P, ::typeof(&), R::AbstractMatrix{Bool},
                A::SparseMatrixCSCOrColumnSubset) where {P} = _mapreducerows!(!pred, |, R, A, true)

# findmax/min and argmax/min methods
# find the first entry of the sparse matrix that is not stored - return its cartesian index
# A stored zero is not one of them: it may be a `-0.0`, which `isless` tells from `zero(Tv)`,
# so `_findr` compares it like any other stored value.
function _findz(A::AbstractSparseMatrixCSC{Tv,Ti}, rows=axes(A,1), cols=axes(A,2)) where {Tv,Ti}
    rowval = getrowval(A)
    row = 0
    rowmin = rows[1]; rowmax = rows[end]
    allrows = (rows == axes(A,1))
    @inbounds for col in cols
        r1::Int = first(nzrange(A, col))
        r2::Int = last(nzrange(A, col))
        if !allrows && (r1 <= r2)
            r1 += searchsortedfirst(view(rowval, r1:r2), rowmin) - 1
            (r1 <= r2 ) && (r2 = searchsortedlast(view(rowval, r1:r2), rowmax) + r1 - 1)
        end
        row = rowmin
        while (r1 <= r2) && (row == rowval[r1])
            r1 += 1
            row += 1
        end
        (row <= rowmax) && (return CartesianIndex(row, col))
    end
    return CartesianIndex(0, 0)
end

function _findr(op, A::AbstractSparseMatrixCSC{Tv}, region) where {Tv}
    require_one_based_indexing(A)
    Ti = eltype(keys(A))
    i1 = first(keys(A))
    N = nnz(A)
    L = widelength(A)
    if L == 0
        if prod(map(length, Base.reduced_indices(A, region))) != 0
            throw(ArgumentError("array slices must be non-empty"))
        else
            ri = Base.reduced_indices0(A, region)
            return (zeros(Tv, ri), zeros(Ti, ri))
        end
    end

    colptr = getcolptr(A); rowval = getrowval(A); nzval = getnzval(A); m = size(A, 1); n = size(A, 2)
    zval = zero(Tv)
    szA = size(A)

    # Dense finds the first of the entries that compare equal, so a stored value replaces the
    # zero of an unstored entry it ties with when it comes before it.
    if region == 1 || region == (1,)
        (N == 0) && (return (fill(zval,1,n), collect(CartesianIndices((1, n)))))
        S = Vector{Tv}(undef, n); I = Vector{Ti}(undef, n)
        @inbounds for i = 1 : n
            Sc = zval; Ic = _findz(A, 1:m, i:i)
            if Ic == CartesianIndex(0, 0)
                j = colptr[i]
                Ic = CartesianIndex(rowval[j], i)
                Sc = nzval[j]
            end
            for j = nzrange(A, i)
                if op(nzval[j], Sc) || (rowval[j] < Ic[1] && !op(Sc, nzval[j]))
                    Sc = nzval[j]
                    Ic = CartesianIndex(rowval[j], i)
                end
            end
            S[i] = Sc; I[i] = Ic
        end
        return(reshape(S,1,n), reshape(I,1,n))
    elseif region == 2 || region == (2,)
        (N == 0) && (return (fill(zval,m,1), collect(CartesianIndices((m, 1)))))
        S = Vector{Tv}(undef, m)
        I = Vector{Ti}(undef, m)
        @inbounds for row in 1:m
            S[row] = zval; I[row] = _findz(A, row:row, 1:n)
            if I[row] == CartesianIndex(0, 0)
                I[row] = CartesianIndex(row, 1)
                S[row] = A[row,1]
            end
        end
        @inbounds for i = 1 : n, j = nzrange(A, i)
            row = rowval[j]
            if op(nzval[j], S[row]) || (i < I[row][2] && !op(S[row], nzval[j]))
                S[row] = nzval[j]
                I[row] = CartesianIndex(row, i)
            end
        end
        return (reshape(S,m,1), reshape(I,m,1))
    elseif region == (1,2)
        (N == 0) && (return (fill(zval,1,1), fill(i1,1,1)))
        hasz = nnz(A) != widelength(A)
        Sv = hasz ? zval : nzval[1]
        Iv::(Ti) = hasz ? _findz(A) : i1
        @inbounds for i = 1 : size(A, 2), j = nzrange(A, i)
            if op(nzval[j], Sv) || (CartesianIndex(rowval[j], i) < Iv && !op(Sv, nzval[j]))
                Sv = nzval[j]
                Iv = CartesianIndex(rowval[j], i)
            end
        end
        return (fill(Sv,1,1), fill(Iv,1,1))
    else
        throw(ArgumentError("invalid value for region; must be 1, 2, or (1,2)"))
    end
end

# whether `a` replaces the best value so far `b`, by the test of Base's dense `findmin` and
# `findmax`, so that the result agrees with dense on `NaN`, `missing` and signed zeros
_isless_fm(a, b)    = Base.isgreater(b, a)
_isgreater_fm(a, b) = isless(b, a)

findmin(A::AbstractSparseMatrixCSC{Tv}, region::Union{Integer,Tuple{Integer},NTuple{2,Integer}}) where {Tv} =
    _findr(_isless_fm, A, region)
findmax(A::AbstractSparseMatrixCSC{Tv}, region::Union{Integer,Tuple{Integer},NTuple{2,Integer}}) where {Tv} =
    _findr(_isgreater_fm, A, region)
findmin(A::AbstractSparseMatrixCSC; dims::Union{Nothing,Integer,Tuple{Integer},NTuple{2,Integer}} = nothing) =
    isnothing(dims) ? (r = findmin(A, (1,2)); (r[1][1], r[2][1])) : findmin(A, dims)
findmax(A::AbstractSparseMatrixCSC; dims::Union{Nothing,Integer,Tuple{Integer},NTuple{2,Integer}} = nothing) =
    isnothing(dims) ? (r = findmax(A, (1,2)); (r[1][1], r[2][1])) : findmax(A, dims)

argmin(A::AbstractSparseMatrixCSC) = findmin(A)[2]
argmax(A::AbstractSparseMatrixCSC) = findmax(A)[2]
