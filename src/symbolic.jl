# This file is a part of Julia. License is MIT: https://julialang.org/license

# The symbolic analysis that the factorizations written in Julia share: what the pattern of
# a matrix tells about its factors before any arithmetic.
#
# A pattern is the pair `colptr`, `rowval` of a `SparseMatrixCSC`, as two `Vector{Int}`s:
# the rows of column j are `rowval[colptr[j]:colptr[j + 1] - 1]`, without duplicates. A
# symmetric pattern holds both (i, j) and (j, i), and no diagonal unless a function says
# that it may.
#
# The elimination tree of a symmetric pattern (J. W. H. Liu, "The role of elimination trees
# in sparse factorization", SIAM J. Matrix Anal. Appl. 11(1), 1990, pp. 134-172) has column
# j as a child of the row of the first entry below the diagonal in column j of the Cholesky
# factor. The pattern of row i of that factor is then the columns on the paths of the tree
# from the entries of row i of the matrix up to i, its row subtree (Liu, "A compact row
# storage scheme for Cholesky factors using elimination trees", ACM Trans. Math. Softw.
# 12(2), 1986, pp. 127-148), which gives the tree, the column counts and the factorization
# itself. The column elimination tree of A is that of AᵀA (J. R. Gilbert and E. G. Ng,
# "Predicting structure in nonsymmetric sparse matrix factorizations", in Graph Theory and
# Sparse Matrix Computation, Springer, 1993), which bounds the factors of an LU
# factorization with row pivoting and gives those of a QR factorization.
#
# `elimination_tree` with its link step, `tree_children`, `tree_postorder`,
# `plus_transpose_pattern` and `permuted_symmetric_pattern` are derived from `etree_sym`,
# `_children_csr`, `postorder_tree`, `sym_pattern` and `permute_pattern` of the
# `SupernodalLU` code of LinearSolve.jl (MIT, see `LICENSE.md`), and
# `cholesky_column_counts` from its `col_structure`, counting the rows that it stores. The
# rest is written here from the papers above: `column_elimination_tree`, which takes that
# link step, `tree_path!`, `symmetric_pattern` and the orders.
#
# Names: `elimination_tree` and `column_elimination_tree` return a tree as the vector of
# the parent of each column, 0 for a root; `tree_postorder` orders one;
# `tree_path!` records the path from a node toward the root, which the row subtrees are
# made of; `cholesky_column_counts` counts the entries of a Cholesky factor from its tree;
# `plus_transpose_pattern` builds the symmetric pattern of `A + Aᵀ`, `symmetric_pattern`
# that of a `Symmetric` or `Hermitian` wrapper, and `permuted_symmetric_pattern` that of a
# symmetric permutation; `symmetric_fill_ordering` and `column_fill_ordering` order a
# whole matrix to reduce the fill of its factors, through the ordering interface of
# `sparselu.jl`, and `given_permutation` checks an order that the caller gives instead;
# `symmetric_factor_order` and `column_factor_order` choose between the two, as the
# keywords `perm` and `ordering` of a factorization say.
#
# Sections, in order:
# - Elimination trees
# - Column counts of a Cholesky factor
# - Symmetric patterns
# - Fill-reducing order of a whole matrix


# ---- Elimination trees ----

# The elimination tree of the symmetric pattern `colptr`, `rowval` of order `n`, of which
# only the entries above the diagonal are read, so the upper triangle alone serves, with or
# without a diagonal. For each column k in order, each entry in a row i < k links the
# subtree that holds i below k.
function elimination_tree(colptr::Vector{Int}, rowval::Vector{Int}, n::Int)
    parent = zeros(Int, n)
    root_link = collect(1:n)
    for k in 1:n
        for position in colptr[k]:(colptr[k + 1] - 1)
            i = rowval[position]
            i < k && link_subtree!(parent, root_link, i, k)
        end
    end
    return parent
end

# The step that builds an elimination tree (Liu, 1990): the root of the subtree that holds
# the column `i` becomes a child of the column `k`, unless it is `k`. `root_link` points
# from a column toward the root of its subtree, and is halved on every walk, so a tree
# costs nearly O(nnz).
@inline function link_subtree!(parent::Vector{Int}, root_link::Vector{Int}, i::Int, k::Int)
    root = i
    while root_link[root] != root
        root_link[root] = root_link[root_link[root]]
        root = root_link[root]
    end
    if root != k
        parent[root] = k
        root_link[root] = k
    end
    return nothing
end

# The column elimination tree of `A[:, column_order]`, which is the elimination tree of
# `A[:, column_order]ᵀ * A[:, column_order]`, without forming that product: the columns with
# an entry in one row are a clique of the product, and so lie on one path of its tree
# (Gilbert and Ng, 1993), which the links of each column to the column before it in each of
# its rows give already. `previous_column[i]` is the last column seen with an entry in row i.
#
# Every index is checked here: a column of `column_order` that is not one of `A`, and a row
# that is not in `1:m`, throw a `BoundsError`. A factorization on this tree relies on that
# where it then reads the same columns and rows `@inbounds`, so this loop takes none.
function column_elimination_tree(A::AbstractSparseMatrixCSC, column_order::Vector{Int})
    m, n = size(A)
    length(column_order) == n ||
        throw(DimensionMismatch(lazy"the column order has length $(length(column_order)), but the matrix has $n columns"))
    rows = rowvals(A)
    parent = zeros(Int, n)
    root_link = collect(1:n)
    previous_column = zeros(Int, m)
    for j in 1:n
        for position in nzrange(A, column_order[j])
            i = rows[position]
            k = previous_column[i]
            k == 0 || link_subtree!(parent, root_link, k, j)
            previous_column[i] = j
        end
    end
    return parent
end

# The children of every node of the forest `parent`, as a pattern: those of node v are
# `children[child_pointer[v]:child_pointer[v + 1] - 1]`, in increasing order.
function tree_children(parent::Vector{Int})
    n = length(parent)
    child_pointer = zeros(Int, n + 2)
    for v in 1:n
        p = parent[v]
        p != 0 && (child_pointer[p + 2] += 1)
    end
    child_pointer[1] = 1
    child_pointer[2] = 1
    for v in 1:n
        child_pointer[v + 2] += child_pointer[v + 1]
    end
    # child_pointer[p + 1] is now where the next child of p goes, and ends as the start of
    # the children of p + 1
    children = Vector{Int}(undef, child_pointer[n + 2] - 1)
    for v in 1:n
        p = parent[v]
        if p != 0
            children[child_pointer[p + 1]] = v
            child_pointer[p + 1] += 1
        end
    end
    return resize!(child_pointer, n + 1), children
end

# A postorder of the forest `parent`: `postorder[k]` is the node numbered k, every node
# after all of its descendants, the children of a node in increasing order, and each
# subtree numbered consecutively. Renumbering the columns of a matrix in the postorder of
# its elimination tree leaves the fill of its factors unchanged. The search keeps its own
# stack of nodes, and for each the position of its next child.
function tree_postorder(parent::Vector{Int})
    n = length(parent)
    child_pointer, children = tree_children(parent)
    postorder = Vector{Int}(undef, n)
    node_stack = Vector{Int}(undef, n)
    next_child = Vector{Int}(undef, n)
    numbered = 0
    for root in 1:n
        parent[root] == 0 || continue
        depth = 1
        node_stack[1] = root
        next_child[1] = child_pointer[root]
        while depth > 0
            v = node_stack[depth]
            position = next_child[depth]
            if position < child_pointer[v + 1]
                next_child[depth] = position + 1
                depth += 1
                node_stack[depth] = children[position]
                next_child[depth] = child_pointer[children[position]]
            else
                numbered += 1
                postorder[numbered] = v
                depth -= 1
            end
        end
    end
    return postorder
end


# Put the path of the tree `parent` from the node `start` up to the first node marked `k`
# before `pattern[top:end]`, mark its nodes with `k`, and return the new `top`. A node `i`
# is marked `k` where `mark[i] == k`; the caller marks `k` itself, or another ancestor of
# `start`, before the walk, so that it ends. Each path is put before those found so far,
# so that `pattern[top:end]` has every node before its ancestors once the walks from the
# entries of a row are done: the row subtree of Liu (1986), in the order in which a
# triangular solve takes its columns. The path in progress is kept at the start of
# `pattern`, which it cannot outgrow while `pattern` has room for every node below `k`.
# The caller guarantees that `start` and the nodes above it index `mark` and `parent`.
@inline function tree_path!(pattern::Vector{Int}, mark::Vector{Int}, parent::Vector{Int},
                            start::Int, k::Int, top::Int)
    path_length = 0
    node = start
    @inbounds begin
        while mark[node] != k
            path_length += 1
            pattern[path_length] = node
            mark[node] = k
            node = parent[node]
        end
        while path_length > 0
            top -= 1
            pattern[top] = pattern[path_length]
            path_length -= 1
        end
    end
    return top
end


# ---- Column counts of a Cholesky factor ----

# The number of entries strictly below the diagonal in each column of the Cholesky factor of
# a matrix with the symmetric pattern `colptr`, `rowval` of order `n`, whose elimination
# tree is `parent`. As for the tree, only the entries above the diagonal are read. Row i of
# the factor has an entry in every column on the path of the tree from each entry j < i of
# row i of the matrix up to i, so each such path is walked until it meets a column already
# counted for row i: O(nnz(L)).
function cholesky_column_counts(colptr::Vector{Int}, rowval::Vector{Int}, parent::Vector{Int}, n::Int)
    counts = zeros(Int, n)
    counted_for_row = zeros(Int, n)
    for i in 1:n
        counted_for_row[i] = i
        for position in colptr[i]:(colptr[i + 1] - 1)
            j = rowval[position]
            j < i || continue
            while counted_for_row[j] != i
                counts[j] += 1
                counted_for_row[j] = i
                j = parent[j]
                j == 0 && break
            end
        end
    end
    return counts
end


# ---- Symmetric patterns ----

# The pattern of `A + Aᵀ` without its diagonal, for a square `A`, with the rows of each
# column in increasing order, in O(nnz) and without a comparison sort: the pattern of `Aᵀ`
# by a counting pass, then column j of `A` merged with row j of `A`, each row taken once,
# and a last counting pass, which sorts the columns.
function plus_transpose_pattern(A::AbstractSparseMatrixCSC)
    n = checksquare(A)
    rows = rowvals(A)
    nz = nnz(A)
    transpose_pointer = zeros(Int, n + 1)
    for j in 1:n, position in nzrange(A, j)
        transpose_pointer[rows[position] + 1] += 1
    end
    transpose_pointer[1] = 1
    for i in 1:n
        transpose_pointer[i + 1] += transpose_pointer[i]
    end
    next_in_row = transpose_pointer[1:n]
    transpose_columns = Vector{Int}(undef, nz)
    for j in 1:n, position in nzrange(A, j)
        i = rows[position]
        transpose_columns[next_in_row[i]] = j
        next_in_row[i] += 1
    end
    seen_in_column = zeros(Int, n)
    colptr = Vector{Int}(undef, n + 1)
    rowval = Vector{Int}(undef, 2nz)
    count = 0
    colptr[1] = 1
    for j in 1:n
        seen_in_column[j] = j
        for position in nzrange(A, j)
            i = rows[position]
            if seen_in_column[i] != j
                seen_in_column[i] = j
                count += 1
                rowval[count] = i
            end
        end
        for position in transpose_pointer[j]:(transpose_pointer[j + 1] - 1)
            i = transpose_columns[position]
            if seen_in_column[i] != j
                seen_in_column[i] = j
                count += 1
                rowval[count] = i
            end
        end
        colptr[j + 1] = count + 1
    end
    resize!(rowval, count)
    return permuted_symmetric_pattern(colptr, rowval, collect(1:n), n)
end

# The pattern of `B[perm, perm]` for the symmetric pattern `colptr`, `rowval` of `B`, of
# order `n`, with the rows of each column in increasing order whatever their order in `B`.
# The old columns are read in the order of their new index, as rows: the pattern is
# symmetric, so that is a transpose pass, which fills every new column in increasing order.
function permuted_symmetric_pattern(colptr::Vector{Int}, rowval::Vector{Int}, perm::Vector{Int}, n::Int)
    length(perm) == n ||
        throw(DimensionMismatch(lazy"the permutation has length $(length(perm)), but the pattern has $n columns"))
    inverse = invperm(perm)
    permuted_colptr = zeros(Int, n + 1)
    for j in 1:n
        permuted_colptr[inverse[j] + 1] = colptr[j + 1] - colptr[j]
    end
    permuted_colptr[1] = 1
    for j in 1:n
        permuted_colptr[j + 1] += permuted_colptr[j]
    end
    next_in_column = permuted_colptr[1:n]
    permuted_rowval = Vector{Int}(undef, length(rowval))
    for new_row in 1:n
        old = perm[new_row]
        for position in colptr[old]:(colptr[old + 1] - 1)
            new_column = inverse[rowval[position]]
            permuted_rowval[next_in_column[new_column]] = new_row
            next_in_column[new_column] += 1
        end
    end
    return permuted_colptr, permuted_rowval
end


# The pattern of the matrix that the `Symmetric` or `Hermitian` `A` stands for, without its
# diagonal: each entry of the triangle that `A` reads, and its transpose, in O(nnz). The
# other triangle of the parent may hold anything, and is skipped. The rows of a column are
# in no order.
function symmetric_pattern(A::HermOrSym{<:Any,<:AbstractSparseMatrixCSC})
    stored = parent(A)
    n = size(stored, 2)
    rows = rowvals(stored)
    upper = A.uplo == 'U'
    colptr = zeros(Int, n + 1)
    for j in 1:n, position in nzrange(stored, j)
        i = Int(rows[position])
        (upper ? i < j : i > j) || continue
        colptr[i + 1] += 1
        colptr[j + 1] += 1
    end
    colptr[1] = 1
    for j in 1:n
        colptr[j + 1] += colptr[j]
    end
    next_in_column = colptr[1:n]
    rowval = Vector{Int}(undef, colptr[n + 1] - 1)
    for j in 1:n, position in nzrange(stored, j)
        i = Int(rows[position])
        (upper ? i < j : i > j) || continue
        rowval[next_in_column[j]] = i
        next_in_column[j] += 1
        rowval[next_in_column[i]] = j
        next_in_column[i] += 1
    end
    return colptr, rowval
end

# ---- Fill-reducing order of a whole matrix ----

# The order in which to eliminate the columns, and with them the rows, of a matrix with the
# symmetric pattern `colptr`, `rowval` of order `n`, to reduce the fill of a factorization
# whose pivots stay on the diagonal: column `perm[k]` comes k-th. `ordering` is `:natural`,
# `:auto` or `:amd`, which both take the default symmetric ordering, or a
# `SymmetricOrdering`. Where there is no default ordering, `:auto` gives the natural order
# and `:amd` throws; where an ordering fails, the order is the natural one. The pattern is
# not changed.
function symmetric_fill_ordering(colptr::Vector{Int}, rowval::Vector{Int}, n::Int, ordering)
    ord = whole_matrix_ordering(SymmetricOrdering, ordering)
    (ord === nothing || n == 0) && return collect(1:n)
    return symmetric_fill_ordering!(copy(colptr), copy(rowval), n, ord)
end
# The same with the ordering `ord` itself, of a pattern that is not read again: an ordering
# may overwrite the pattern it is given.
function symmetric_fill_ordering!(colptr::Vector{Int}, rowval::Vector{Int}, n::Int, ord::SymmetricOrdering)
    perm = collect(1:n)
    result = ordering_permute!(perm, ord, colptr, rowval)
    return checked_ordering!(perm, result, ord, n)
end

# The order of the columns of the `m×n` matrix `A` to reduce the fill of a factorization that
# pivots on rows freely, such as a QR factorization or an LU factorization with partial
# pivoting: column `perm[k]` comes k-th. `ordering` is `:natural`, `:auto` or `:colamd`,
# which both take the default column ordering, or a `ColumnOrdering`. Where there is no
# default ordering, `:auto` gives the natural order and `:colamd` throws; where an ordering
# fails, the order is the natural one. A column of `A` that stores a row twice throws, with
# any `ordering`: see `refuse_repeated_rows`.
function column_fill_ordering(A::AbstractSparseMatrixCSC, ordering)
    m, n = size(A)
    ord = whole_matrix_ordering(ColumnOrdering, ordering)
    refuse_repeated_rows(A)
    perm = collect(1:n)
    (ord === nothing || n == 0) && return perm
    colptr = Vector{Int}(getcolptr(A))
    rowval = Vector{Int}(view(rowvals(A), 1:nnz(A)))
    result = ordering_permute!(perm, ord, colptr, rowval, m)
    return checked_ordering!(perm, result, ord, n)
end

# Throw the `ArgumentError` of `sparselu` if a column of `A` stores a row twice, as a matrix
# from the constructor of a `SparseMatrixCSC` can: such an entry has no one value, and an
# ordering is promised a pattern without duplicates. Every factorization written in Julia
# refuses the matrix here, whichever order it takes, before it reads a value. The rows of
# a column are distinct where they increase, as those of a valid matrix do, which one pass
# over the row indices tells; only a matrix that fails it takes the marks of
# `checkdistinctrows`, which names the column and the row.
function refuse_repeated_rows(A::AbstractSparseMatrixCSC)
    rows = rowvals(A)
    increasing = true
    for j in axes(A, 2)
        range = nzrange(A, j)
        for position in (first(range) + 1):last(range)
            increasing &= rows[position - 1] < rows[position]
        end
    end
    increasing || checkdistinctrows(A)
    return nothing
end

# The ordering of the kind `Kind` that the keyword `ordering` of a factorization names, or
# `nothing` for the natural order. The keyword is an ordering of that kind, `:natural`, or
# `:auto` or the name of the default ordering of the kind, `:amd` or `:colamd`, which both
# take that default. Where there is none, `:auto` is the natural order and the name throws,
# as any other value does, and as they do for `sparselu`.
function whole_matrix_ordering(::Type{Kind}, ordering) where {Kind<:SparseOrdering}
    check_ordering_keyword(ordering, Kind, false)
    ordering isa Kind && return ordering
    return ordering === :natural ? nothing : default_ordering(Kind)
end

# `perm`, as the ordering `ord` wrote it for the `n` columns of a matrix and returned
# `result`: the natural order where the ordering failed, and an error where it did not write
# a permutation
function checked_ordering!(perm::Vector{Int}, result, ord::SparseOrdering, n::Int)
    check_ordering_result(result, ord, perm, n, Int[], "matrix") && return perm
    resize!(perm, n)
    perm .= 1:n
    return perm
end

# The order that a caller gives a factorization instead of a fill-reducing one, as the
# keyword `name`, such as `perm` or `q`: a copy as a `Vector{Int}`, checked to be a
# permutation of `1:n`, which the analysis then indexes with.
function given_permutation(order::AbstractVector{<:Integer}, n::Int, name::Symbol)
    require_one_based_indexing(order)
    perm = Vector{Int}(undef, n)
    valid = length(order) == n
    if valid
        for k in 1:n
            valid = 1 <= order[k] <= n
            valid || break
            perm[k] = Int(order[k])
        end
    end
    valid && _isperm!(Int[], perm, n) ||
        throw(ArgumentError(lazy"`$name` must be a permutation of 1:$n, the order of the $n columns of the matrix"))
    return perm
end

# The order in which a factorization takes the columns of a matrix, from its keywords
# `perm`, the order itself, which the keyword is called `name`, and `ordering`, the way to
# find one that reduces the fill, as the docstring of `sparse_factorize` describes them:
# column `order[k]` comes k-th. A caller gives one of the two, so `ordering` is `:auto`
# beside a `perm`. `symmetric_factor_order` is for a factorization whose pivots stay on the
# diagonal, of the matrix that the wrapper `A` stands for, and `column_factor_order` for
# one that pivots on rows freely. A factorization that takes no order from its caller
# passes `nothing` as `perm`.
#
# Both are where a factorization first meets its matrix, so both throw for one in which a
# column stores a row twice, as `sparselu` does, once the keywords are checked and whatever
# they say: see `refuse_repeated_rows`. For a wrapper it is the parent that is scanned, the
# triangle that is not read too, so that a matrix is refused by every factorization or by
# none.
function symmetric_factor_order(A::HermOrSym{<:Any,<:AbstractSparseMatrixCSC}, perm, ordering,
                                name::Symbol = :perm)
    n = checksquare(A)
    if perm !== nothing
        order = given_factor_order(perm, ordering, n, name)
        refuse_repeated_rows(parent(A))
        return order
    end
    ord = factor_ordering(SymmetricOrdering, ordering, n)
    refuse_repeated_rows(parent(A))
    (ord === nothing || n == 0) && return collect(1:n)
    # the pattern is built for the ordering alone, which may overwrite it
    colptr, rowval = symmetric_pattern(A)
    return symmetric_fill_ordering!(colptr, rowval, n, ord)
end
function column_factor_order(A::AbstractSparseMatrixCSC, perm, ordering, name::Symbol = :perm)
    n = size(A, 2)
    if perm !== nothing
        order = given_factor_order(perm, ordering, n, name)
        refuse_repeated_rows(A)
        return order
    end
    ord = factor_ordering(ColumnOrdering, ordering, n)
    return column_fill_ordering(A, ord === nothing ? :natural : ord)
end
# The ordering of the kind `Kind` that `ordering` names for the `n` columns of a matrix, or
# `nothing` for the natural order. `:auto` is the choice of the solver, which leaves a
# matrix as small as a block that `:auto` does not order for `sparselu` in its natural order:
# it cannot fill in much. An ordering that the caller names is taken whatever the size, as
# `sparselu` takes it for a block of any size.
function factor_ordering(::Type{Kind}, ordering, n::Int) where {Kind<:SparseOrdering}
    ord = whole_matrix_ordering(Kind, ordering)
    return ordering === :auto && n < _ORDERING_MIN_BLOCK ? nothing : ord
end
function given_factor_order(perm, ordering, n::Int, name::Symbol)
    ordering === :auto ||
        throw(ArgumentError(lazy"`$name` is the order of the columns itself, and `ordering` a way to find one: pass one of them"))
    perm isa AbstractVector{<:Integer} ||
        throw(ArgumentError(lazy"`$name` must be a permutation of 1:$n as a vector of integers, not a $(typeof(perm))"))
    return given_permutation(perm, n, name)
end
