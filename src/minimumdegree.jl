# This file is a part of Julia. License is MIT: https://julialang.org/license

# The fill-reducing orderings that SparseArrays itself provides: a minimum degree ordering
# of a symmetric pattern, and of the columns of a pattern through the rows that join them.
# They are the `default_ordering` of each kind where no package gives another, and are
# written from the papers below, which the comments name by their authors.
#
# The minimum degree algorithm eliminates, at each step, a variable with the fewest
# neighbours in the graph of what is left of the matrix. This file follows
#
# - A. George and J. W. H. Liu, "A fast implementation of the minimum degree algorithm
#   using quotient graphs", ACM Trans. Math. Softw. 6(3), 1980, pp. 337-358, for the
#   quotient graph: an eliminated variable becomes an element, which stands for the clique
#   of its neighbours, an element is absorbed into the next one that reaches it, and the
#   lists of the graph take no more room than those of the matrix did.
# - A. George and J. W. H. Liu, "The evolution of the minimum degree ordering algorithm",
#   SIAM Review 31(1), 1989, pp. 1-19, for mass elimination and for indistinguishable
#   variables, which are merged into one supervariable, and J. W. H. Liu, "Modification of
#   the minimum-degree algorithm by multiple elimination", ACM Trans. Math. Softw. 11(2),
#   1985, pp. 141-153, for the external degree, which does not count a supervariable's own
#   variables.
# - P. R. Amestoy, T. A. Davis and I. S. Duff, "An approximate minimum degree ordering
#   algorithm", SIAM J. Matrix Anal. Appl. 17(4), 1996, pp. 886-905, for the bound that
#   stands for the external degree and costs no more than a scan of the lists of a
#   variable, for the sizes of the parts of the elements outside the new one that it needs
#   (their Algorithm 2), for aggressive absorption, and for the hash of the lists that
#   finds the candidates for a supervariable, which they take from C. Ashcraft, "Compressed
#   graphs and the minimum degree algorithm", SIAM J. Sci. Comput. 16(6), 1995,
#   pp. 1404-1411.
# - T. A. Davis, J. R. Gilbert, S. I. Larimore and E. G. Ng, "A column approximate minimum
#   degree ordering algorithm", ACM Trans. Math. Softw. 30(3), 2004, pp. 353-376, for the
#   column kind: each row of `A` is a clique of the graph of `AᵀA`, so the rows are the
#   elements of a quotient graph of `AᵀA` that is as large as `A`, and the product is never
#   formed. That paper and P. R. Amestoy, T. A. Davis and I. S. Duff, "Algorithm 837: AMD,
#   an approximate minimum degree ordering algorithm", ACM Trans. Math. Softw. 30(3), 2004,
#   pp. 381-388, set aside the rows and columns with more than a multiple of the square
#   root of the order entries, which would make the work quadratic; the rule here has that
#   form.
#
# Names: a node of the quotient graph is a variable, in `1:variables`, or an element; a
# variable that is eliminated becomes the element of the same number, and the rows of the
# column kind are the elements after the variables. `symmetric_quotient_graph` and
# `column_quotient_graph` build the graph of each kind, `minimum_degree!` eliminates it,
# one pivot at a time through `form_element!`, `measure_elements!`, `update_variables!`,
# `merge_indistinguishable!` and `finish_element!`, and `write_order!` gives the order.
#
# Sections, in order:
# - The orderings
# - The quotient graph
# - Building the graph of each kind
# - Elimination
# - The order


# ---- The orderings ----

public MinimumDegreeOrdering, ColumnMinimumDegreeOrdering

"""
    SparseArrays.MinimumDegreeOrdering(; dense = 10.0)

A minimum degree ordering written in Julia, a [`SparseArrays.SymmetricOrdering`](@ref): it
orders the pattern of `B + Bᵀ` for a square pattern `B`, by eliminating at each step a
variable with the fewest neighbours, as an approximate degree counts them, and predicts the
fill of the Cholesky factor. It is the default symmetric ordering of the solvers written in
Julia where no package provides another, which SuiteSparse.jl does with AMD, and a solver
takes it at any time as `ordering = SparseArrays.MinimumDegreeOrdering()`.

A variable with more than `max(16, dense * sqrt(n))` neighbours, of the `n` of the pattern,
is set aside and ordered last, so that an arrow or the dense row of a constraint does not
make the work quadratic; the ordering then predicts no fill. `dense = Inf` sets none aside.

The order depends on the pattern alone, not on the order in which a column stores its
rows, and is the same on every run.

!!! warning "Experimental"
    The interface for orderings is new in Julia 1.15 and may still change.
"""
struct MinimumDegreeOrdering <: SymmetricOrdering
    dense::Float64
    function MinimumDegreeOrdering(dense::Real)
        dense >= 0 || throw(ArgumentError(lazy"`dense` must not be negative or NaN, got $dense"))
        return new(Float64(dense))
    end
end
MinimumDegreeOrdering(; dense::Real = 10.0) = MinimumDegreeOrdering(dense)

"""
    SparseArrays.ColumnMinimumDegreeOrdering(; dense = 10.0)

A minimum degree ordering of the columns of a pattern `A`, square or rectangular, written
in Julia, a [`SparseArrays.ColumnOrdering`](@ref): it orders the pattern of `AᵀA`, which
bounds the factors of a factorization that pivots on rows freely, without forming the
product, in room in proportion to the entries of `A`. It is the default column ordering of
the solvers written in Julia where no package provides another, which SuiteSparse.jl does
with COLAMD, and a solver takes it at any time as
`ordering = SparseArrays.ColumnMinimumDegreeOrdering()`.

A row with more than `max(16, dense * sqrt(n))` entries, of the `n` columns, is not read,
and a column with more than `max(16, dense * sqrt(m))`, of the `m` rows, is ordered last.
`dense = Inf` keeps them all.

The order depends on the pattern alone, not on the order in which a column stores its
rows, and is the same on every run.

!!! warning "Experimental"
    The interface for orderings is new in Julia 1.15 and may still change.
"""
struct ColumnMinimumDegreeOrdering <: ColumnOrdering
    dense::Float64
    function ColumnMinimumDegreeOrdering(dense::Real)
        dense >= 0 || throw(ArgumentError(lazy"`dense` must not be negative or NaN, got $dense"))
        return new(Float64(dense))
    end
end
ColumnMinimumDegreeOrdering(; dense::Real = 10.0) = ColumnMinimumDegreeOrdering(dense)

# The orderings of SparseArrays itself, which `default_ordering` falls back to
builtin_ordering(::Type{SymmetricOrdering}) = MinimumDegreeOrdering()
builtin_ordering(::Type{ColumnOrdering}) = ColumnMinimumDegreeOrdering()
builtin_ordering(::Type{<:SparseOrdering}) = nothing

function ordering_permute!(perm::Vector{Int}, ord::MinimumDegreeOrdering, colptr::Vector{Int},
                           rowval::Vector{Int})
    graph = symmetric_quotient_graph(colptr, rowval, length(perm), ord.dense)
    # the count of the fill leaves out the rows of the variables that are set aside
    counted = graph.remaining == length(perm)
    below = minimum_degree!(perm, graph, true)
    return counted ? below : missing
end

# The rows are in `1:m`, so a tall pattern is ordered as it is, and not through the padded
# square form of the fallback. The columns keep the order of their elimination: a postorder
# changes neither the bound on the fill nor, as measured, the time of a factorization, but
# the place of the columns that meet a row that was left out as dense, and with it the fill
# of an LU factorization, which was several times larger in most of the cases measured.
ordering_permute!(perm::Vector{Int}, ord::ColumnMinimumDegreeOrdering, colptr::Vector{Int},
                  rowval::Vector{Int}) =
    ordering_permute!(perm, ord, colptr, rowval, length(perm))
function ordering_permute!(perm::Vector{Int}, ord::ColumnMinimumDegreeOrdering, colptr::Vector{Int},
                           rowval::Vector{Int}, m::Int)
    m >= 0 || throw(ArgumentError(lazy"a pattern cannot have $m rows"))
    graph = column_quotient_graph(colptr, rowval, m, length(perm), ord.dense)
    minimum_degree!(perm, graph, false)
    return missing
end

# The number of entries past which a row or a column of a pattern with `n` of the other is
# set aside
function dense_limit(dense::Float64, n::Int)
    limit = max(16.0, dense * sqrt(n))
    return limit < n ? floor(Int, limit) : n
end


# ---- The quotient graph ----

# The graph of the matrix that is left after some variables are eliminated, as George and
# Liu store it. The nodes `1:variables` are the variables, and the list of a variable that
# is not eliminated holds first the elements that it belongs to, `elements[i]` of them, and
# then the variables that an entry of the matrix still joins it to. A variable that is
# eliminated becomes an element, and its list holds the variables that it joins, which are
# a clique. The list of the node `v` is `lists[start[v]:start[v] + len[v] - 1]`.
#
# A variable stands for the `weight[i]` variables that are indistinguishable from it, itself
# included, and those have weight zero and `joined[v]`, the variable that they joined; a
# variable that is eliminated has weight zero too. `absorber[e]` is the element that an
# element was absorbed into, and is zero while the element is in use. `degree[i]` bounds
# the external degree of a variable, and is the weight of the list of an element.
#
# The variables of degree `d` are a doubly linked list from `head[d + 1]` through `next`
# and `previous`. While a variable is in the element that is being formed it is in none,
# and `next` links it to the others with its hash, from `bucket`, and `previous` holds the
# hash. `member[i] == p` says that `i` is in the element `p`, which no later element
# repeats; `stamp` marks a node for one use, with the value `tag` or above, and `tag` grows
# past every stamp before the next.
mutable struct QuotientGraph
    const variables::Int
    const lists::Vector{Int}
    const start::Vector{Int}
    const len::Vector{Int}
    const elements::Vector{Int}
    const weight::Vector{Int}
    const degree::Vector{Int}
    const head::Vector{Int}
    const next::Vector{Int}
    const previous::Vector{Int}
    const bucket::Vector{Int}
    const member::Vector{Int}
    const joined::Vector{Int}
    const stamp::Vector{Int}
    const absorber::Vector{Int}
    # the variables in the order of their elimination, `eliminated` of them
    const pivots::Vector{Int}
    eliminated::Int
    # the first position of `lists` after those in use
    free::Int
    tag::Int
    # `tag` starts again from one past this value, which leaves room for every stamp
    taglimit::Int
    # no variable has a degree below this
    lowest::Int
    # the weight of the variables that are not eliminated
    remaining::Int
    # the weight of the pivot that is being eliminated
    pivotweight::Int
    # the entries below the diagonal of the Cholesky factor so far
    below::Float64
end

# The graph of `variables` variables and `nodes` nodes in all, from the lists of its nodes,
# which end before `free`, the number of elements at the start of each, and the weight and
# the degree of each node. The variables of weight zero are set aside.
function QuotientGraph(variables::Int, lists::Vector{Int}, start::Vector{Int}, len::Vector{Int},
                       elements::Vector{Int}, weight::Vector{Int}, degree::Vector{Int}, free::Int)
    nodes = length(start)
    graph = QuotientGraph(variables, lists, start, len, elements, weight, degree,
                          zeros(Int, variables), zeros(Int, variables), zeros(Int, variables),
                          zeros(Int, variables), zeros(Int, variables), zeros(Int, variables),
                          zeros(Int, nodes), zeros(Int, nodes), Vector{Int}(undef, variables),
                          0, free, 1, typemax(Int) - 2 * nodes - 2, 0, sum(weight), 0, 0.0)
    # the lowest index first among the variables of one degree
    for i in variables:-1:1
        weight[i] > 0 && link_degree!(graph, i)
    end
    return graph
end

# Put the variable `i` at the head of the list of its degree
@inline function link_degree!(graph::QuotientGraph, i::Int)
    head = graph.head
    slot = graph.degree[i] + 1
    first = head[slot]
    graph.next[i] = first
    graph.previous[i] = 0
    first == 0 || (graph.previous[first] = i)
    head[slot] = i
    return nothing
end

# Take the variable `i` out of the list of its degree
@inline function unlink_degree!(graph::QuotientGraph, i::Int)
    after = graph.next[i]
    before = graph.previous[i]
    after == 0 || (graph.previous[after] = before)
    if before == 0
        graph.head[graph.degree[i] + 1] = after
    else
        graph.next[before] = after
    end
    return nothing
end

# Let `tag` pass every stamp, the largest of which is `tag + span`. Where it would come
# near the largest integer, which an `Int32` does at a few tens of thousands of variables,
# every stamp is cleared and it starts again.
function advance_tag!(graph::QuotientGraph, span::Int)
    if graph.tag >= graph.taglimit - span
        fill!(graph.stamp, 0)
        graph.tag = 1
    else
        graph.tag += span + 1
    end
    return nothing
end

# Make room for `needed` entries after the lists in use, and return where they start. The
# lists that are no longer in use are squeezed out first, and `lists` grows only where that
# does not give the room.
function reserve!(graph::QuotientGraph, needed::Int)
    if needed > length(graph.lists) - graph.free + 1
        compact_lists!(graph)
        shortfall = needed - (length(graph.lists) - graph.free + 1)
        shortfall > 0 && resize!(graph.lists, length(graph.lists) + shortfall + length(graph.lists) ÷ 4)
    end
    return graph.free
end

# Move the lists in use to the start of `lists`, in the order in which they lie. The first
# entry of each is kept in `start` while the negated node marks its place, so that one pass
# over `lists` finds every list where it starts.
function compact_lists!(graph::QuotientGraph)
    lists, start, len = graph.lists, graph.start, graph.len
    for v in eachindex(start)
        if len[v] > 0
            position = start[v]
            start[v] = lists[position]
            lists[position] = -v
        end
    end
    stop = graph.free - 1
    read = 1
    write = 1
    while read <= stop
        v = -lists[read]
        if v > 0
            count = len[v]
            lists[write] = start[v]
            start[v] = write
            copyto!(lists, write + 1, lists, read + 1, count - 1)
            write += count
            read += count
        else
            read += 1
        end
    end
    graph.free = write
    return nothing
end


# ---- Building the graph of each kind ----

@noinline throw_pattern_size(n::Int, given::Int) =
    throw(DimensionMismatch(lazy"a pattern of $n columns needs `colptr` of length $(n + 1), got $given"))
@noinline throw_pattern_row(i::Int, m::Int) =
    throw(ArgumentError(lazy"the pattern stores the row $i, which is not one of its $m rows"))

# The number of entries of the pattern `colptr`, `rowval` of `n` columns, which the column
# pointers must hold in order
function pattern_length(colptr::Vector{Int}, rowval::Vector{Int}, n::Int)
    length(colptr) == n + 1 || throw_pattern_size(n, length(colptr))
    colptr[1] == 1 && issorted(colptr) && colptr[n + 1] - 1 <= length(rowval) ||
        throw(ArgumentError("the column pointers of the pattern must start at 1, not decrease, and end within its row indices"))
    return colptr[n + 1] - 1
end

# The room that the graph of `entries` entries and `nodes` nodes starts with. An element
# is formed after the lists in use, from lists that are free only once it is there, and
# when the room is used up the lists are squeezed, which costs a pass over all of them.
elbow_room(entries::Int, nodes::Int) = entries + entries ÷ 4 + nodes

# The graph of the pattern of `B + Bᵀ` without its diagonal, for the square pattern `B` of
# order `n` in `colptr`, `rowval`: no elements yet, and each variable with its neighbours
# in increasing order, so that the graph, and with it the order, depends on the pattern
# alone and not on the order in which a column stores its rows. Two counting passes give
# the entries by rows and then by columns, both in increasing order, and the neighbours of
# a variable are its row and its column merged, in O(nnz) whether or not `B` is symmetric.
# A variable with more than `dense_limit(dense, n)` neighbours is set aside.
function symmetric_quotient_graph(colptr::Vector{Int}, rowval::Vector{Int}, n::Int, dense::Float64)
    pattern_length(colptr, rowval, n)
    row_start = zeros(Int, n + 1)
    for j in 1:n, position in colptr[j]:(colptr[j + 1] - 1)
        i = rowval[position]
        1 <= i <= n || throw_pattern_row(i, n)
        i == j || (row_start[i + 1] += 1)
    end
    row_start[1] = 1
    for i in 1:n
        row_start[i + 1] += row_start[i]
    end
    entries = row_start[n + 1] - 1
    columns = Vector{Int}(undef, entries)
    filled = row_start[1:n]
    column_start = zeros(Int, n + 1)
    for j in 1:n, position in colptr[j]:(colptr[j + 1] - 1)
        i = rowval[position]
        if i != j
            columns[filled[i]] = j
            filled[i] += 1
            column_start[j + 1] += 1
        end
    end
    column_start[1] = 1
    for j in 1:n
        column_start[j + 1] += column_start[j]
    end
    rows = Vector{Int}(undef, entries)
    copyto!(filled, 1, column_start, 1, n)
    for i in 1:n, position in row_start[i]:(row_start[i + 1] - 1)
        j = columns[position]
        rows[filled[j]] = i
        filled[j] += 1
    end
    lists = Vector{Int}(undef, 2 * entries)
    start = Vector{Int}(undef, n)
    len = Vector{Int}(undef, n)
    free = 1
    for v in 1:n
        start[v] = free
        in_column = column_start[v]
        column_stop = column_start[v + 1] - 1
        in_row = row_start[v]
        row_stop = row_start[v + 1] - 1
        last = 0
        while in_column <= column_stop || in_row <= row_stop
            if in_row > row_stop || (in_column <= column_stop && rows[in_column] <= columns[in_row])
                u = rows[in_column]
                in_column += 1
            else
                u = columns[in_row]
                in_row += 1
            end
            # an entry and its transpose, or an entry that a column stores again
            if u != last
                lists[free] = u
                free += 1
                last = u
            end
        end
        len[v] = free - start[v]
    end
    weight = ones(Int, n)
    limit = dense_limit(dense, n)
    if any(>(limit), len)
        for v in 1:n
            len[v] > limit && (weight[v] = 0)
        end
        free = drop_set_aside!(lists, start, len, weight, n)
    end
    resize!(lists, elbow_room(free - 1, n))
    return QuotientGraph(n, lists, start, len, zeros(Int, n), weight, copy(len), free)
end

# Empty the list of each of the `n` variables that is set aside, which has weight zero,
# take those variables out of the lists of the others, move the lists together to the
# start of `lists`, and return the first position after them
function drop_set_aside!(lists::Vector{Int}, start::Vector{Int}, len::Vector{Int},
                         weight::Vector{Int}, n::Int)
    free = 1
    for v in 1:n
        first = start[v]
        start[v] = free
        if weight[v] > 0
            for position in first:(first + len[v] - 1)
                u = lists[position]
                if weight[u] > 0
                    lists[free] = u
                    free += 1
                end
            end
        end
        len[v] = free - start[v]
    end
    return free
end

# The graph of the pattern of `AᵀA` for the `m×n` pattern `A` in `colptr`, `rowval`, as
# Davis, Gilbert, Larimore and Ng start from it: the columns are the variables, and each
# row is an element already, the node `n + i` for the row `i`, whose list is the columns
# with an entry in it. A row with more than `dense_limit(dense, n)` entries is left out, as
# is one that joins no two columns, and a column with more than `dense_limit(dense, m)`
# entries is set aside. An entry that a column stores again is read once, and every list
# is in increasing order, so the graph depends on the pattern alone.
function column_quotient_graph(colptr::Vector{Int}, rowval::Vector{Int}, m::Int, n::Int, dense::Float64)
    pattern_length(colptr, rowval, n)
    nodes = n + m
    len = zeros(Int, nodes)
    seen = zeros(Int, m)
    for j in 1:n, position in colptr[j]:(colptr[j + 1] - 1)
        i = rowval[position]
        1 <= i <= m || throw_pattern_row(i, m)
        if seen[i] != j
            seen[i] = j
            len[j] += 1
        end
    end
    weight = ones(Int, n)
    column_limit = dense_limit(dense, m)
    for j in 1:n
        len[j] > column_limit && (weight[j] = 0)
    end
    # the entries of each row in the columns that are kept
    fill!(seen, 0)
    for j in 1:n
        len[j] = 0
        weight[j] > 0 || continue
        for position in colptr[j]:(colptr[j + 1] - 1)
            i = rowval[position]
            if seen[i] != j
                seen[i] = j
                len[n + i] += 1
            end
        end
    end
    row_limit = dense_limit(dense, n)
    for i in 1:m
        2 <= len[n + i] <= row_limit || (len[n + i] = 0)
    end
    # the rows of each column that are kept
    fill!(seen, 0)
    for j in 1:n
        weight[j] > 0 || continue
        for position in colptr[j]:(colptr[j + 1] - 1)
            i = rowval[position]
            if seen[i] != j
                seen[i] = j
                len[n + i] > 0 && (len[j] += 1)
            end
        end
    end
    start = Vector{Int}(undef, nodes)
    entries = 0
    for v in 1:nodes
        start[v] = entries + 1
        entries += len[v]
    end
    lists = Vector{Int}(undef, elbow_room(entries, nodes))
    # the columns of each row, and then the rows of each column, in increasing order.
    # `degree` counts what a row holds so far, and ends as its weight.
    degree = zeros(Int, nodes)
    fill!(seen, 0)
    for j in 1:n
        weight[j] > 0 || continue
        for position in colptr[j]:(colptr[j + 1] - 1)
            i = rowval[position]
            if seen[i] != j && len[n + i] > 0
                seen[i] = j
                lists[start[n + i] + degree[n + i]] = j
                degree[n + i] += 1
            end
        end
    end
    elements = zeros(Int, n)
    for e in (n + 1):nodes, position in start[e]:(start[e] + len[e] - 1)
        j = lists[position]
        lists[start[j] + elements[j]] = e
        elements[j] += 1
    end
    # a bound on the degree of a column, as the sum of its rows without it
    kept = sum(weight)
    for j in 1:n
        outside = 0
        for position in start[j]:(start[j] + len[j] - 1)
            outside = min(outside + len[lists[position]] - 1, kept - 1)
        end
        degree[j] = outside
    end
    return QuotientGraph(n, lists, start, len, elements, weight, degree, entries + 1)
end


# ---- Elimination ----

# Eliminate every variable of `graph` that is not set aside, write the order to `perm`, and
# return the number of entries below the diagonal of the Cholesky factor of what was
# eliminated, in that order. With `postorder` the pivots are taken in a postorder of the
# tree of the elements, which has the same fill, and without it in the order of their
# elimination.
function minimum_degree!(perm::Vector{Int}, graph::QuotientGraph, postorder::Bool)
    while graph.remaining > 0
        p = lowest_degree_variable(graph)
        form_element!(graph, p)
        span = measure_elements!(graph, p)
        update_variables!(graph, p)
        advance_tag!(graph, span)
        merge_indistinguishable!(graph, p)
        finish_element!(graph, p)
    end
    write_order!(perm, graph, postorder)
    below = graph.below
    return below < typemax(Int) / 4 ? trunc(Int, below) : typemax(Int) ÷ 4
end

# A variable of the lowest degree, the one that entered its list last
function lowest_degree_variable(graph::QuotientGraph)
    head = graph.head
    lowest = graph.lowest
    # a variable remains, and each is in the list of its degree
    while head[lowest + 1] == 0
        lowest += 1
    end
    graph.lowest = lowest
    return head[lowest + 1]
end

# Eliminate the variable `p`: its list becomes that of the element `p`, the variables that
# it is joined to by an entry or through an element, which are absorbed into it. They leave
# the lists of their degrees until the element is finished. A variable without elements
# keeps its list, which only loses the variables that are gone; any other is formed after
# the lists in use.
function form_element!(graph::QuotientGraph, p::Int)
    lists, start, len, weight, member = graph.lists, graph.start, graph.len, graph.weight, graph.member
    unlink_degree!(graph, p)
    member[p] = p
    graph.pivotweight = weight[p]
    graph.remaining -= weight[p]
    weight[p] = 0
    elements = graph.elements[p]
    total = 0
    if elements == 0
        first = start[p]
        write = first
        for position in first:(first + len[p] - 1)
            i = lists[position]
            if weight[i] > 0
                member[i] = p
                total += weight[i]
                unlink_degree!(graph, i)
                lists[write] = i
                write += 1
            end
        end
    else
        needed = len[p] - elements
        for position in start[p]:(start[p] + elements - 1)
            needed += len[lists[position]]
        end
        first = reserve!(graph, needed)
        write = first
        # the lists may have moved
        own = start[p]
        for position in own:(own + len[p] - 1)
            if position < own + elements
                e = lists[position]
                from = start[e]
                count = len[e]
                graph.absorber[e] = p
                len[e] = 0
            else
                from = position
                count = 1
            end
            for source in from:(from + count - 1)
                i = lists[source]
                if weight[i] > 0 && member[i] != p
                    member[i] = p
                    total += weight[i]
                    unlink_degree!(graph, i)
                    lists[write] = i
                    write += 1
                end
            end
        end
        graph.free = write
    end
    start[p] = first
    len[p] = write - first
    graph.elements[p] = 0
    graph.degree[p] = total
    return nothing
end

# For each element `e` that a variable of the new element `p` belongs to, leave in
# `stamp[e] - tag` the weight of the variables of `e` outside `p`, by taking the weight of
# each variable of `p` off that of the elements it is in: Algorithm 2 of Amestoy, Davis and
# Duff. Returns the largest of the weights of those elements, which bounds the stamps.
function measure_elements!(graph::QuotientGraph, p::Int)
    lists, start, elements, weight = graph.lists, graph.start, graph.elements, graph.weight
    stamp, degree, absorber = graph.stamp, graph.degree, graph.absorber
    tag = graph.tag
    span = 0
    for position in start[p]:(start[p] + graph.len[p] - 1)
        i = lists[position]
        own = weight[i]
        first = start[i]
        for inner in first:(first + elements[i] - 1)
            e = lists[inner]
            absorber[e] == 0 || continue
            if stamp[e] >= tag
                stamp[e] -= own
            else
                span = max(span, degree[e])
                stamp[e] = tag + degree[e] - own
            end
        end
    end
    return span
end

# Bring the list of each variable `i` of the new element `p` up to date, and with it the
# bound on its degree. The elements that were absorbed leave the list, and so does one
# with no variable outside `p`, which is absorbed too although `p` did not reach it
# (aggressive absorption); the variables that are gone or in `p` leave it, as `p` joins `i`
# to them now; and `p` enters it as an element. `degree[i]` becomes the lesser of what it
# was and the weight outside `p` of what the list holds, to which `finish_element!` adds
# the weight of `p`: the bound of Amestoy, Davis and Duff.
#
# A variable whose list is then empty but for `p` is indistinguishable from the pivot, and
# is eliminated with it (mass elimination). Any other goes into the bucket of the hash of
# its list, for `merge_indistinguishable!`.
function update_variables!(graph::QuotientGraph, p::Int)
    lists, start, len, weight, degree = graph.lists, graph.start, graph.len, graph.weight, graph.degree
    stamp, absorber, member, bucket = graph.stamp, graph.absorber, graph.member, graph.bucket
    tag = graph.tag
    # no degree is more than the weight of the variables that remain, which bounds the sums
    remaining = graph.remaining
    for position in start[p]:(start[p] + len[p] - 1)
        i = lists[position]
        first = start[i]
        elements = graph.elements[i]
        stop = first + len[i] - 1
        outside = 0
        listhash = UInt(0)
        write = first
        for inner in first:(first + elements - 1)
            e = lists[inner]
            absorber[e] == 0 || continue
            beyond = stamp[e] - tag
            if beyond > 0
                outside = min(outside + beyond, remaining)
                listhash += e % UInt
                lists[write] = e
                write += 1
            else
                absorber[e] = p
                len[e] = 0
            end
        end
        kept_elements = write - first
        first_variable = first + elements
        write = first_variable
        for inner in first_variable:stop
            j = lists[inner]
            if weight[j] > 0 && member[j] != p
                outside = min(outside + weight[j], remaining)
                listhash += j % UInt
                lists[write] = j
                write += 1
            end
        end
        kept_variables = write - first_variable
        if kept_elements == 0 && kept_variables == 0
            graph.joined[i] = p
            graph.pivotweight += weight[i]
            graph.remaining -= weight[i]
            degree[p] -= weight[i]
            weight[i] = 0
            len[i] = 0
            continue
        end
        degree[i] = min(degree[i], outside)
        # `p` goes after the elements that are kept. The list lost an element that `p`
        # absorbed or the variable `p`, so it has the room: either a gap where elements
        # left, which the last variables then close, or a free position after the
        # variables, to which the first of them moves.
        gap = elements - kept_elements
        if gap == 0
            first_variable + kept_variables <= stop ||
                throw(AssertionError("the list of a variable of the new element lost no entry"))
            lists[first_variable + kept_variables] = lists[first_variable]
            lists[first_variable] = p
        else
            lists[first + kept_elements] = p
            for moved in 1:min(gap - 1, kept_variables)
                lists[first + kept_elements + moved] = lists[first_variable + kept_variables - moved]
            end
        end
        graph.elements[i] = kept_elements + 1
        len[i] = kept_elements + 1 + kept_variables
        slot = (listhash % UInt(length(bucket))) % Int + 1
        graph.next[i] = bucket[slot]
        bucket[slot] = i
        graph.previous[i] = listhash % Int
    end
    return nothing
end

# Merge the variables of the new element `p` that are indistinguishable: those with the
# same list, which the elimination treats alike from here on. Each bucket of the hash
# holds the candidates, and two of them with one hash, one length and as many elements are
# compared entry by entry, through the stamps of the entries of the first.
function merge_indistinguishable!(graph::QuotientGraph, p::Int)
    lists, start, len, weight = graph.lists, graph.start, graph.len, graph.weight
    stamp, bucket, next, elements = graph.stamp, graph.bucket, graph.next, graph.elements
    # the hash of the list of each variable of `p`, as `update_variables!` left it
    listhash = graph.previous
    for position in start[p]:(start[p] + len[p] - 1)
        candidate = lists[position]
        weight[candidate] > 0 || continue
        slot = (listhash[candidate] % UInt % UInt(length(bucket))) % Int + 1
        i = bucket[slot]
        # zero once the bucket was compared
        bucket[slot] = 0
        while i != 0 && next[i] != 0
            tag = graph.tag
            for inner in start[i]:(start[i] + len[i] - 1)
                stamp[lists[inner]] = tag
            end
            before = i
            j = next[i]
            while j != 0
                after = next[j]
                same = len[j] == len[i] && elements[j] == elements[i] && listhash[j] == listhash[i]
                if same
                    for inner in start[j]:(start[j] + len[j] - 1)
                        same = stamp[lists[inner]] == tag
                        same || break
                    end
                end
                if same
                    weight[i] += weight[j]
                    weight[j] = 0
                    graph.joined[j] = i
                    len[j] = 0
                    next[before] = after
                else
                    before = j
                end
                j = after
            end
            advance_tag!(graph, 0)
            i = next[i]
        end
    end
    return nothing
end

# Finish the element `p`: its list keeps the variables that are neither eliminated with it
# nor merged into another, and each of them gets its degree, the bound that
# `update_variables!` left plus the weight of the rest of `p`, and at most that of all the
# other variables that remain, and enters the list of that degree.
function finish_element!(graph::QuotientGraph, p::Int)
    lists, start, len, weight, degree = graph.lists, graph.start, graph.len, graph.weight, graph.degree
    first = start[p]
    stop = first + len[p] - 1
    total = degree[p]
    write = first
    for position in first:stop
        i = lists[position]
        own = weight[i]
        own > 0 || continue
        degree[i] = min(degree[i] + total - own, graph.remaining - own)
        link_degree!(graph, i)
        graph.lowest = min(graph.lowest, degree[i])
        lists[write] = i
        write += 1
    end
    len[p] = write - first
    # an element formed after the lists in use gives back what it did not need
    stop + 1 == graph.free && (graph.free = write)
    count = Float64(graph.pivotweight)
    graph.below += count * total + count * (count - 1) / 2
    graph.eliminated += 1
    graph.pivots[graph.eliminated] = p
    return nothing
end


# ---- The order ----

# Write to `perm` the order of the elimination: each pivot, followed by the variables that
# were eliminated with it, in increasing order, and after them all the variables that were
# set aside, in increasing order. With `postorder` the pivots are taken in a postorder of
# the tree of the elements, see `postorder_pivots!`.
function write_order!(perm::Vector{Int}, graph::QuotientGraph, postorder::Bool)
    n = graph.variables
    joined = graph.joined
    pivots = postorder ? postorder_pivots!(graph) : graph.pivots
    # the place of each pivot in the order, zero for any other variable
    place = fill!(graph.member, 0)
    for k in 1:graph.eliminated
        place[pivots[k]] = k
    end
    # where the variables of each pivot go, from how many they are
    position = zeros(Int, graph.eliminated + 1)
    for v in 1:n
        pivot = pivot_of!(joined, place, v)
        pivot == 0 || (position[place[pivot] + 1] += 1)
    end
    position[1] = 1
    for k in 1:graph.eliminated
        position[k + 1] += position[k]
    end
    aside = position[graph.eliminated + 1]
    for k in 1:graph.eliminated
        perm[position[k]] = pivots[k]
        position[k] += 1
    end
    for v in 1:n
        place[v] == 0 || continue
        pivot = joined[v]
        if pivot == 0
            perm[aside] = v
            aside += 1
        else
            perm[position[place[pivot]]] = v
            position[place[pivot]] += 1
        end
    end
    return perm
end

# The pivots in a postorder of the tree in which each element is a child of the element
# that absorbed it, the children of one in the order of their elimination. The first
# variable of an element to be eliminated absorbs the element or one that had absorbed it,
# so the parent of a pivot in the elimination tree is above it in this tree as well, and an
# order that takes every element after those below it has the fill of the order of the
# elimination. In a postorder each subtree is consecutive as well, which keeps the columns
# that a column of the factor is computed from close to it (Amestoy, Davis and Duff end
# with the same step). The search keeps its own stack, and takes the lists of the degrees
# and of the hashes, which are free once the elimination is over, as work space.
function postorder_pivots!(graph::QuotientGraph)
    pivots, absorber = graph.pivots, graph.absorber
    first_child, sibling, stack, postorder = fill!(graph.head, 0), graph.next, graph.previous, graph.bucket
    for k in graph.eliminated:-1:1
        p = pivots[k]
        parent = absorber[p]
        if parent != 0
            sibling[p] = first_child[parent]
            first_child[parent] = p
        end
    end
    numbered = 0
    for k in 1:graph.eliminated
        absorber[pivots[k]] == 0 || continue
        depth = 1
        stack[1] = pivots[k]
        while depth > 0
            p = stack[depth]
            child = first_child[p]
            if child != 0
                first_child[p] = sibling[child]
                depth += 1
                stack[depth] = child
            else
                numbered += 1
                postorder[numbered] = p
                depth -= 1
            end
        end
    end
    return postorder
end

# The pivot with which the variable `v` was eliminated, zero for one that was set aside.
# `joined` leads from a variable to the one it was merged into, and at last to a pivot,
# which has a `place`; the walk leaves every variable on it pointing at the pivot.
function pivot_of!(joined::Vector{Int}, place::Vector{Int}, v::Int)
    pivot = v
    while place[pivot] == 0
        pivot = joined[pivot]
        pivot == 0 && return 0
    end
    while v != pivot
        after = joined[v]
        joined[v] = pivot
        v = after
    end
    return pivot
end
