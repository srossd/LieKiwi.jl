# Networks of invariant tensors, evaluated by recoupling alone.
#
# The state of a partially contracted diagram is an invariant vector of V_{x₁} ⊗ … ⊗ V_{xₙ}, the
# product of its open legs.  It is stored in the basis of left-associated fusion trees
#
#     1 ⊗ x₁ → c₁ (μ₁),   c₁ ⊗ x₂ → c₂ (μ₂),   …,   cₙ₋₁ ⊗ xₙ → 1 (μₙ),
#
# Three moves evaluate any diagram:
#
#   * a new vertex (a, b, c) appends 1 ⊗ a → a, a ⊗ b → c̄ (μ), c̄ ⊗ c → 1 to every tree;
#   * exchanging two neighbouring legs is a local change of basis;
#   * contracting neighbouring legs a, ā with the invariant of V_a ⊗ V_ā projects on
#     c_{k−1} = c_{k+1}, with a factor for each channel.
#
# They are computed from the modules of the legs alone, see `small_legs.jl`.  The alternative, used if
# that loses too many digits, are trees of the raw (rational gauge) intertwiners of `symbols.jl`, with
# `_exchange_blocks` and the raw F-symbols F^{p a ā}_p[e, 1].
#
# The vertices of the diagram and the cups are the raw ones, so that the result is rational.
# Normalizing them only multiplies each entry of the result by one overall factor √scale2: hence
# every entry of a closed diagram is ±√(rational), and the whole computation also runs over a prime
# field.

# A leg of a diagram: the number of its edge, and whether it is the second end of the edge, which
# carries the conjugate irrep.
const _Leg = Tuple{Int, Bool}
const _Legs = Vector{_Leg}
_leg_irrep(irreps, (x, second)::_Leg) = second ? conjugate(irreps[x]) : irreps[x]

# the vector v along dimension n, to broadcast against an array with N dimensions
_along(v::AbstractVector, n::Int, N::Int) = reshape(v, ntuple(d -> d == n ? length(v) : 1, N))

# ---------------------------------------------------------------------------
# Local moves
# ---------------------------------------------------------------------------

_channels(p::Irrep, a::Irrep) = [Irrep(p.algebra, copy(l)) for l in sort!(collect(keys(_fusion_rules(p, a))))]

"""
    _exchange_blocks(p, a, b, d, T)

The exchange of the legs `a`, `b` in the trees `(p ⊗ a → e) ⊗ b → d`: a dictionary with, for
each `e`, the list of `e′ => M`, where the tree with labels `(e, μ, ν)` is
`Σ M[μ, ν, μ′, ν′] · (tree (p ⊗ b → e′ μ′) ⊗ a → d ν′)`, all in the raw gauge.
"""
function _exchange_blocks(p::Irrep, a::Irrep, b::Irrep, d::Irrep, ::Type{T}) where {T}
    key = (:exchange, p.algebra, p.dynkin_labels, a.dynkin_labels, b.dynkin_labels, d.dynkin_labels, T)
    return _memo(key) do
        side(x, y) = [(e, A, B, _left_vectors(A, B)) for e in _channels(p, x) if nsymbol(e, y, d) > 0
                      for (A, B) in ((intertwiner(p, x, e; T), intertwiner(e, y, d; T)),)]
        # the exchanged trees, with their blocks reordered to V_p ⊗ V_a ⊗ V_b
        new = [(e, A, B, Dict((kp, ka, kb) => permutedims(v, (1, 3, 2, 4, 5)) for ((kp, kb, ka), v) in L))
               for (e, A, B, L) in side(b, a)]
        out = Dict{Vector{Int}, Vector{Pair{Irrep, Array{T, 4}}}}()
        for (e, A, B, L) in side(a, b)
            out[e.dynkin_labels] = map(new) do (e′, A′, B′, L′)
                M = _overlap(A.Ma, A.Mb, B.Mb, L, L′, A.N, B.N, A′.N, B′.N, T)
                for ν in 1:B′.N, μ in 1:A′.N
                    M[:, :, μ, ν] ./= A′.norms2[μ] * B′.norms2[ν]
                end
                e′ => M
            end
        end
        return out
    end::Dict{Vector{Int}, Vector{Pair{Irrep, Array{T, 4}}}}
end

# the matrix M of the tree with intermediate irrep e′
_matrix_to(blocks, e′) = last(blocks[findfirst(((r, _),) -> r == e′, blocks)::Int])

# The state is a dictionary of blocks.  The key lists the irreps c₁, …, cₙ of the trees, as numbers in
# an _IrrepTable.  The block has the coefficients for all multiplicity labels: it is an array with
# the dimensions (N₁, …, Nₙ, channels of the vertices placed so far…), stored as a vector.
struct _IrrepTable
    irreps::Vector{Irrep}
    index::Dict{Vector{Int}, Int}
end
_IrrepTable(g::LieAlgebra) = _IrrepTable([_unit(g)], Dict(zeros(Int, lie_rank(g)) => 1))
_number!(t::_IrrepTable, r::Irrep) = get!(t.index, r.dynkin_labels) do
    push!(t.irreps, r)
    length(t.irreps)
end

struct _Block{T}
    mult::Vector{Int}                      # N₁, …, Nₙ (shared between blocks, not to be modified)
    x::Vector{T}
end
const _TreeState{T} = Dict{Vector{Int}, _Block{T}}

# number of the irrep coupled before leg k + 1
_coupled(key, k) = k == 0 ? 1 : key[k]

# y[i, j′, l] += Σ_j x[i, j, l] M[j, j′], with i running over 1:A
function _add_product!(y::Vector{T}, x::Vector{T}, M::Matrix{T}, A::Int) where {T}
    n, n′ = size(M)
    for l in 0:(length(x) ÷ (A * n) - 1), j′ in 1:n′, j in 1:n
        m = M[j, j′]
        iszero(m) && continue
        dy, dx = A * (j′ - 1 + n′ * l), A * (j - 1 + n * l)
        @inbounds @simd for i in 1:A
            y[dy + i] += x[dx + i] * m
        end
    end
    return y
end

# Drop the blocks that vanish.  With floating-point numbers a block that should cancel is left with
# round-off, and would spread through all later moves.  The trees are orthonormal, so entries of
# different blocks are comparable, and the error of the state is at least of the order of eps times its
# largest entry: smaller blocks carry no information.
_drop_zeros!(state::_TreeState) = filter!(kv -> !all(iszero, last(kv).x), state)
function _drop_zeros!(state::_TreeState{T}) where {T <: AbstractFloat}
    size(block) = maximum(abs, block.x; init = zero(T))
    cutoff = _noise_level(T) * maximum(size, values(state); init = zero(T))
    return filter!(kv -> size(last(kv)) > cutoff, state)
end
_noise_level(::Type{T}) where {T <: AbstractFloat} = 64 * eps(T)

# The gauge of the trees, and with it the way the moves are computed:
#   * `_RawGauge()`: the vertices of `intertwiner`; exchanges build V_p, V_e, V_e′ near their
#     highest weights;
#   * `_LegGauge()`: the vertices of `_gauge_basis`; moves only use the modules of the legs, see
#     `small_legs.jl`.
# Closed diagrams do not depend on it, as the vertices of the diagram are always the raw ones.
struct _RawGauge end
struct _LegGauge end

# coefficients of the raw vertices of p ⊗ a → e (columns) in the basis of the gauge
_raw_vertices(::_RawGauge, p, a, e, ::Type{T}) where {T} = (N = nsymbol(p, a, e); Matrix{T}(I, N, N))
_raw_vertices(::_LegGauge, p, a, e, ::Type{T}) where {T} = _raw_in_gauge_basis(p, a, e, T)

# the pairs e′ => M of the exchange, and the matrix of factors of the contraction, for the channel e
_exchange_row(::_RawGauge, p, a, b, d, e, ::Type{T}) where {T} =
    _exchange_blocks(p, a, b, d, T)[e.dynkin_labels]
_exchange_row(::_LegGauge, p, a, b, d, e, ::Type{T}) where {T} =
    _entry(_leg_exchange(p, a, b, d, T), e.dynkin_labels)
_contraction(::_RawGauge, p, a, e, ::Type{T}) where {T} =
    fsymbol(p, a, conjugate(a), p, e, _unit(p.algebra); T, normalized = false).F[:, :, 1, 1]
_contraction(::_LegGauge, p, a, e, ::Type{T}) where {T} = _entry(_leg_contraction(p, a, T), e.dynkin_labels)

# append the vertex (a, b, c), with all its channels
function _append_vertex(state::_TreeState{T}, table, a, b, c, gauge) where {T}
    cb, one_ = conjugate(c), table.irreps[1]
    new = [_number!(table, a), _number!(table, cb), 1]
    # 1 ⊗ a → a and c̄ ⊗ c → 1 have one channel
    C = _raw_vertices(gauge, a, b, cb, T) .* only(_raw_vertices(gauge, one_, a, a, T)) .*
        only(_raw_vertices(gauge, cb, c, one_, T))
    out = _TreeState{T}()
    for (key, block) in state
        X = reshape(block.x, prod(block.mult), :)
        out[vcat(key, new)] = _Block{T}(vcat(block.mult, 1, size(C, 1), 1),
            [X[i, v] * C[ν, μ] for i in axes(X, 1), ν in axes(C, 1), v in axes(X, 2), μ in axes(C, 2)][:])
    end
    return out
end

# exchange the legs k (irrep a) and k + 1 (irrep b)
function _exchange_legs(state::_TreeState{T}, table, k::Int, a, b, gauge) where {T}
    out = _TreeState{T}()
    sizehint!(out, length(state))
    # for the irreps p, e, d: the irreps e′, their multiplicities, and the matrices
    Row = Vector{Tuple{Int, Int, Int, Matrix{T}}}
    rows = Dict{NTuple{3, Int}, Row}()
    new = Int[]
    for (key, block) in state
        ped = (_coupled(key, k - 1), key[k], key[k + 1])
        row = get!(rows, ped) do
            p, e, d = (table.irreps[i] for i in ped)
            Row([(_number!(table, e′), size(M, 3), size(M, 4), reshape(M, size(M, 1) * size(M, 2), :))
                 for (e′, M) in _exchange_row(gauge, p, a, b, d, e, T)])
        end
        A = prod(view(block.mult, 1:(k - 1)); init = 1)
        copy!(new, key)
        for (i, N, N′, M) in row
            new[k] = i
            target = get(out, new, nothing)
            if target === nothing
                mult = block.mult
                if (mult[k], mult[k + 1]) != (N, N′)
                    mult = copy(mult)
                    mult[k], mult[k + 1] = N, N′
                end
                target = _Block{T}(mult, zeros(T, length(block.x) ÷ size(M, 1) * size(M, 2)))
                out[copy(new)] = target
            end
            _add_product!(target.x, block.x, M, A)
        end
    end
    return _drop_zeros!(out)
end

# contract the legs k (irrep a) and k + 1 (irrep ā) with the raw invariant of V_a ⊗ V_ā
function _contract_legs(state::_TreeState{T}, table, k::Int, a, gauge) where {T}
    out = _TreeState{T}()
    factors = Dict{NTuple{2, Int}, Matrix{T}}()
    for (key, block) in state
        p, e = _coupled(key, k - 1), key[k]
        p == key[k + 1] || continue
        F = get!(factors, (p, e)) do
            reshape(_contraction(gauge, table.irreps[p], a, table.irreps[e], T), :, 1)
        end
        target = get!(out, deleteat!(copy(key), k:(k + 1))) do
            _Block{T}(deleteat!(copy(block.mult), k:(k + 1)), zeros(T, length(block.x) ÷ length(F)))
        end
        _add_product!(target.x, block.x, F, prod(view(block.mult, 1:(k - 1)); init = 1))
    end
    return _drop_zeros!(out)
end

# ---------------------------------------------------------------------------
# Order of the contraction
# ---------------------------------------------------------------------------

# Contract every edge with both ends among the open legs, nearest pair first.
# `op(:exchange, k)` and `op(:contract, k)` are called for each move.
function _close_edges!(op, legs::_Legs)
    while true
        best = (0, 0)
        for j in eachindex(legs), i in 1:(j - 1)
            legs[i][1] == legs[j][1] && (best == (0, 0) || j - i < best[2] - best[1]) && (best = (i, j))
        end
        i, j = best
        i == 0 && return
        for k in i:(j - 2)
            op(:exchange, k)
            legs[k], legs[k + 1] = legs[k + 1], legs[k]
        end
        op(:contract, j - 1)
        deleteat!(legs, (j - 1):j)
    end
end

# Add the vertex v to the open legs, and return the cost of its moves.  An exchange with n legs open
# costs roughly the number of trees, taken as 4ⁿ.
function _add_vertex!(legs::_Legs, vertices::Vector{_Legs}, v::Int)
    append!(legs, vertices[v])
    cost = Ref(4.0^length(legs))
    _close_edges!(legs) do move, _
        move == :exchange && (cost[] += 4.0^length(legs))
    end
    return cost[]
end

# From every starting vertex, add the vertex that is cheapest next, and keep the best order.
function _greedy_order(vertices::Vector{_Legs})
    n = length(vertices)
    best, bestcost = collect(1:n), Inf
    for start in 1:n
        legs = _Leg[]
        total = _add_vertex!(legs, vertices, start)
        order = [start]
        while length(order) < n && total < bestcost
            left = setdiff(1:n, order)
            steps = map(left) do v
                new = copy(legs)
                cost = _add_vertex!(new, vertices, v)
                return cost + 4.0^length(new), cost, new
            end
            i = argmin(first.(steps))
            _, cost, legs = steps[i]
            push!(order, left[i])
            total += cost
        end
        total < bestcost && ((best, bestcost) = (order, total))
    end
    return best, bestcost
end

# Improve an order by simulated annealing: move one vertex at a time, and accept an increase of
# log(cost) with the usual probability while the temperature falls.  The random numbers are the same
# in every call, so the result is reproducible unless the time limit (in seconds) is reached.
# Never worse than the given order.
function _anneal_order(vertices::Vector{_Legs}, order::Vector{Int}, cost::Float64;
                       sweeps::Int = 1500, time_limit::Float64 = 1.0)
    n = length(vertices)
    seed = 0x9e3779b97f4a7c15
    random() = begin                       # xorshift64, uniform in (0, 1]
        seed ⊻= seed << 13; seed ⊻= seed >> 7; seed ⊻= seed << 17
        ((seed >> 11) + 1) / 2.0^53
    end
    best, bestcost = copy(order), cost
    # legs[i], costs[i]: open legs and total cost before the i-th vertex of `order`
    legs, costs = [_Leg[] for _ in 1:(n + 1)], zeros(n + 1)
    new, newlegs, newcosts = copy(order), [_Leg[] for _ in 1:(n + 1)], zeros(n + 1)
    # fill legs and costs from position i on; false if the cost exceeds the bound
    function follow!(legs, costs, order, i, bound)
        for j in i:n
            copy!(legs[j + 1], legs[j])
            costs[j + 1] = costs[j] + _add_vertex!(legs[j + 1], vertices, order[j])
            costs[j + 1] <= bound || return false
        end
        return true
    end
    follow!(legs, costs, order, 1, Inf)
    order = copy(order)
    steps, stop = sweeps * n, time() + time_limit
    for step in 1:steps
        step % 256 == 0 && time() > stop && break
        temperature = 0.05^(step / steps)
        i, j = ceil(Int, n * random()), ceil(Int, n * random())
        i == j && continue
        copy!(new, order)
        insert!(new, j, popat!(new, i))
        from = min(i, j)
        copy!(newlegs[from], legs[from])
        newcosts[from] = costs[from]
        follow!(newlegs, newcosts, new, from, costs[end] * random()^(-temperature)) || continue
        order, new = new, order
        for l in from:(n + 1)
            legs[l], newlegs[l] = newlegs[l], legs[l]
            costs[l] = newcosts[l]
        end
        costs[end] < bestcost && (bestcost = costs[end]; copy!(best, order))
    end
    return best, bestcost
end

# Order of the vertices.  Diagrams that are cheap in the greedy order are not worth a search.
function _vertex_order(vertices::Vector{_Legs})
    order, cost = _greedy_order(vertices)
    return cost < 4.0^8 ? order : first(_anneal_order(vertices, order, cost))
end

# ---------------------------------------------------------------------------
# Closed diagrams of one simple algebra, or one u(1)
# ---------------------------------------------------------------------------

# The diagram with the given vertices, `irreps` being those of the edges.  Returns
# `(value, scale2)`, arrays with one index per vertex.
function _raw_diagram(vertices::Vector{_Legs}, irreps::Vector{<:Irrep}, ::Type{T}) where {T}
    order = _vertex_order(vertices)
    evaluate(gauge) = _raw_diagram(vertices, irreps, T, gauge, order)
    return _small_legs_or(() -> evaluate(_RawGauge()), () -> evaluate(_LegGauge()), T)
end

# The same for a given gauge and order of the vertices; the result does not depend on them.
# `observe(state, table)` is called after each move.
function _raw_diagram(vertices::Vector{_Legs}, irreps::Vector{<:Irrep}, ::Type{T}, gauge,
                      order::Vector{Int}; observe = Returns(nothing)) where {T}
    g = first(irreps).algebra
    triples = [Tuple(_leg_irrep(irreps, leg) for leg in v) for v in vertices]
    N = Tuple(nsymbol(a, b, conjugate(c)) for (a, b, c) in triples)
    value, scale2 = zeros(T, N), ones(T, N)
    any(iszero, N) && return value, scale2

    # normalization of the vertices and of the cups
    sgn = 1
    for (n, (a, b, c)) in enumerate(triples)
        cb = conjugate(c)
        nμ = intertwiner(a, b, cb; T).norms2
        n1 = intertwiner(cb, c, _unit(g); T).norms2[1]
        scale2 ./= _along(nμ .* n1, n, length(N))
        sgn *= onej(c)
    end

    table = _IrrepTable(g)
    state = _TreeState{T}(Int[] => _Block{T}(Int[], [one(T)]))
    legs = _Leg[]
    for v in order
        state = _append_vertex(state, table, triples[v]..., gauge)
        append!(legs, vertices[v])
        _close_edges!(legs) do move, k
            a = _leg_irrep(irreps, legs[k])
            if move == :exchange
                state = _exchange_legs(state, table, k, a, _leg_irrep(irreps, legs[k + 1]), gauge)
            else
                state = _contract_legs(state, table, k, a, gauge)
                # the edge is joined with Z of its first end; Z_ā = ϰ_a Z_aᵀ
                legs[k][2] && (sgn *= onej(a))
                scale2 .*= T(dimension(a)) / intertwiner(a, conjugate(a), _unit(g); T).norms2[1]
            end
            observe(state, table)
        end
    end
    # the only tree left is the empty one; the channels are in the order of the contraction
    haskey(state, Int[]) || return value, scale2
    value = permutedims(reshape(state[Int[]].x, N[order]), invperm(order))
    return sgn .* value, scale2
end

# u(1): each invariant is 1 if its charges add up to zero
function _raw_diagram(vertices::Vector{_Legs}, irreps::Vector{<:U1Irrep}, ::Type{T}) where {T}
    N = Tuple(Int(iszero(sum(_leg_irrep(irreps, leg).charge for leg in v))) for v in vertices)
    return ones(T, N), ones(T, N)
end

# products: the invariants are products, with channels ordered as in TensorKitSectors (the
# channel of the last factor runs fastest)
function _raw_diagram(vertices::Vector{_Legs}, irreps::Vector{<:ProductIrrep}, ::Type{T}) where {T}
    return _kron_factors(i -> _raw_diagram(vertices, [r.factors[i] for r in irreps], T), first(irreps))
end

# (value, scale2) of a product algebra, from f(i) = (value, scale2) of its factor i
function _kron_factors(f, r::ProductIrrep)
    parts = map(f, eachindex(r.factors))
    return _kron_all(first.(parts)), _kron_all(last.(parts))
end
_kron_all(As) = foldl(_kron_nd, As)
function _kron_nd(A::AbstractArray, B::AbstractArray)
    sB = size(B)
    return [A[CartesianIndex(cld.(Tuple(I), sB))] * B[CartesianIndex(mod1.(Tuple(I), sB))]
            for I in CartesianIndices(size(A) .* sB)]
end

_common_algebra(rs) = all(r -> r.algebra == first(rs).algebra, rs) ||
    throw(ArgumentError("irreps of different algebras: " * join(unique(string(r.algebra) for r in rs), ", ")))

# value·√scale2, entry by entry
_unitary(value, scale2, ::Type{T}) where {T} = _normalise.(value, inv.(scale2), T)

# ---------------------------------------------------------------------------
# User interface
# ---------------------------------------------------------------------------

# A parsed diagram.  The channel of a vertex is an integer, `:` for all channels, a vector of
# coefficients or a TensorKit tensor.  If `adapted[n]`, the first two refer to `symmetric_channels`.
struct _Diagram{R <: AbstractIrrep}
    edges::Vector{Any}                 # labels, in order of appearance
    irreps::Vector{R}                  # of the edges, at their first ends
    seconds::Vector{R}                 # and at their second ends
    vertices::Vector{_Legs}
    channels::Vector{Any}
    adapted::Vector{Bool}
end
_leg_irreps(D::_Diagram, n::Int) = [second ? D.seconds[x] : D.irreps[x] for (x, second) in D.vertices[n]]

# `conjugate_edges` are the labels of the edges with second ends in conjugate(real_form, a) instead
# of conjugate(a)
function _parse_diagram(vertices, irreps, basis::Symbol, real_form = nothing, conjugate_edges = ())
    isempty(vertices) && throw(ArgumentError("a diagram needs at least one vertex"))
    rep = irreps isa AbstractVector ? Dict(irreps) : irreps
    edges, legs, channels = Any[], _Legs[], Any[]
    second = Set{Int}()                # edges that have appeared twice
    for v in vertices
        labels, μ = v isa Pair ? v : (v, :)
        push!(channels, μ === nothing ? Colon() : μ)
        push!(legs, map(collect(Any, labels)) do x
            haskey(rep, x) || throw(ArgumentError("no irrep given for the edge $(repr(x))"))
            i = findfirst(isequal(x), edges)
            i === nothing && (push!(edges, x); return (length(edges), false))
            i in second && throw(ArgumentError("the edge $(repr(x)) appears more than twice"))
            push!(second, i)
            return (i, true)
        end)
    end
    rs = [rep[x] for x in edges]
    _common_algebra(rs)

    for x in conjugate_edges
        i = findfirst(isequal(x), edges)
        i in second || throw(ArgumentError("the conjugate edge $(repr(x)) must appear twice in the diagram"))
    end
    seconds = map(edges, rs) do x, r
        any(isequal(x), conjugate_edges) ? conjugate(real_form, r) : conjugate(r)
    end
    D = _Diagram(edges, rs, seconds, legs, channels, fill(false, length(legs)))
    for (n, μ) in enumerate(channels)
        μ isa Union{Integer, Colon, Symbol, Partition, AbstractVector} || continue
        length(legs[n]) == 3 || throw(ArgumentError(
            "vertex $n has $(length(legs[n])) legs, not three: give its tensor as `labels => tensor`"))
        if μ isa Union{Symbol, Partition}
            D.channels[n] = _channel_of_type(μ, _leg_irreps(D, n)...)
            D.adapted[n] = true
        else
            D.adapted[n] = basis == :symmetric && !(μ isa AbstractVector)
        end
    end
    return D
end

# the numbers of the edges that appear once, in the order of the labels `open` if given
function _open_edges(D::_Diagram, open)
    outer = setdiff(eachindex(D.edges), [x for v in D.vertices for (x, second) in v if second])
    open === nothing && return outer
    legs = Int[something(findfirst(isequal(x), D.edges), 0) for x in open]
    (issetequal(legs, outer) && allunique(legs)) || throw(ArgumentError(
        "`open` must list the labels that appear once: $(join(repr.(D.edges[outer]), ", "))"))
    return legs
end

# (D, coefficients, open, T), where coefficients[n] is the channel of the vertex n in the basis of
# `threej`, or a matrix with the channels of a free index as columns; in ext/LieKiwiTensorKitExt.jl
function _contract_with_tensorkit end

"""
    contract_diagram(vertices, irreps; T = Float64, normalized = true, channels = :threej,
                     method = :auto, open = nothing, real_form = nothing, conjugate_edges = [])

Contract a network of invariant tensors.

* `irreps` maps each edge label to its irrep (a `Dict`, a `NamedTuple` or a vector of pairs), of a
  simple algebra, u(1) or a product.
* `vertices` is a vector with one entry per vertex:
    - `(:a, :b, :c)`, the invariant [`threej`](@ref) of its three legs, for every
      multiplicity label;
    - `(:a, :b, :c) => μ`, for one multiplicity label (an integer);
    - `(:a, :b, :c) => λ`, for the channel with a given symmetry under permutations of its equal
      legs: `:symmetric`, `:antisymmetric` or a `Partition`.  There must be exactly one;
    - `(:a, :b, :c) => u`, for the combination of channels with coefficients `u` (a vector) †;
    - `(:a, :b, …) => t`, any invariant TensorMap `t` in `V_a ⊗ V_b ⊗ … ← 1`, with any number
      of legs †.

An edge label that appears twice is contracted.  Its first appearance (in the order of
`vertices`) is a leg in the irrep `irreps[label]`, its second a leg in the conjugate irrep, and
they are joined with the 2j symbol [`twoj`](@ref) of the first.  For a pseudoreal irrep, or a
self-conjugate one written as conjugate, exchanging the two ends can change the sign.
A label that appears once is an open leg †; `open` lists these labels in the order wanted for the
result (default: order of appearance).

A closed diagram gives a number and an open one a TensorMap `V_open₁ ⊗ … ← 1`.  If some
vertices have no `μ`, the result is an array of these, with one index per such vertex, in order.

* `channels = :threej` labels the channels of each vertex as [`threej`](@ref) does.
  `channels = :symmetric` uses the basis of [`symmetric_channels`](@ref), adapted to the
  permutations of equal legs.
* `T = Float64` or `BigFloat` gives floating-point numbers.
* `T = Rational{BigInt}` gives exact values.  Every entry of a closed diagram is a
  [`SqrtRational`](@ref), `±√q`.
* `normalized = false` returns `(value, scale2)`, both with scalar type `T`, such that the
  diagram is `value · √scale2`, entry by entry.  This is the form available over a prime field
  `LieKiwi.Fp{P}`.

† needs `using TensorKit` and a floating-point `T`.

`method = :recoupling` evaluates a closed diagram with LieKiwi's own symbols, and
`method = :tensorkit` contracts it with TensorKit.  `:auto` uses TensorKit only for the
features marked †.

# Conjugate edges

`conjugate_edges` lists the labels of edges that are complex-conjugated with respect to the real form
`real_form`, a [`RealForm`](@ref) of the algebra of the diagram.  Such an edge has a leg in `a` at its first
end and a leg in [`conjugate`](@ref)`(real_form, a)`, instead of the dual of `a`, at its second end.
They are joined with `M =` [`conjugation_map`](@ref)`(real_form, a)` instead of the 2j symbol:
`Σᵢⱼ s[… j …] M[i, j] t[… i …]`, with `j` the index of the first end.  For the compact form this is
an ordinary edge.

`M` contains the Cartan involution θ.  If the conjugate edges are those between two groups of
vertices, with all first ends in one group, the result is covariant under the whole real form, with
`θX` in place of `X` acting on the open legs of the second group.  Other diagrams, such as a loop
through a single conjugate edge, are only invariant under K.

LieKiwi evaluates these diagrams by contracting explicit arrays, so the cost grows with the dimensions
of the irreps.  TensorKit is not used: open legs give a plain array, with the legs in the order of
`open`, and vertices cannot be tensors.  Exact and prime-field `T` are available for closed diagrams.

```julia
G = SU(2) × SU(2)
# tr σ^μ, for σ^μ the invariant of (½,0) ⊗ (0,½) ⊗ (½,½): only the time component is not zero
contract_diagram([(:s, :s, :V) => 1], (s = G([1], [0]), V = G([1], [1]));
                 real_form = RealForm(G, :so31), conjugate_edges = [:s])
```

# Example

```julia
o = Irrep(SU(3), 1, 1)
# tetrahedron: size (2, 2, 2, 2), one multiplicity index per vertex
contract_diagram([(1, 2, 3), (1, 5, 6), (2, 6, 4), (3, 4, 5)], Dict(i => o for i in 1:6);
                 T = Rational{BigInt})
# the same with four (normalized) structure constants fᵃᵇᶜ: ±1/16
contract_diagram([v => :antisymmetric for v in [(1, 2, 3), (1, 5, 6), (2, 6, 4), (3, 4, 5)]],
                 Dict(i => o for i in 1:6); T = Rational{BigInt})
```
"""
function contract_diagram(vertices, irreps; T::Type = Float64, normalized::Bool = true,
                          channels::Symbol = :threej, method::Symbol = :auto, open = nothing,
                          real_form::Union{Nothing, RealForm} = nothing, conjugate_edges = ())
    channels in (:threej, :symmetric) || throw(ArgumentError("channels must be :threej or :symmetric"))
    method in (:auto, :recoupling, :tensorkit) ||
        throw(ArgumentError("method must be :auto, :recoupling or :tensorkit"))
    if !isempty(conjugate_edges)
        real_form === nothing && throw(ArgumentError("`conjugate_edges` needs a `real_form`"))
        method == :auto || throw(ArgumentError("diagrams with conjugate edges need `method = :auto`"))
        D = _parse_diagram(vertices, irreps, channels, real_form, conjugate_edges)
        conjugated = [i for (i, x) in enumerate(D.edges) if any(isequal(x), conjugate_edges)]
        return _contract_conjugate(D, real_form, conjugated, open, T, normalized)
    end
    D = _parse_diagram(vertices, irreps, channels)
    closed = sum(length, D.vertices) == 2 * length(D.edges)
    simple = closed && all(μ -> μ isa Union{Integer, Colon}, D.channels)

    if method == :tensorkit || (method == :auto && !simple)
        _isfloat(T) && normalized || throw(ArgumentError(
            "open legs, combinations of channels, tensors as vertices and `method = :tensorkit` need a " *
            "floating-point `T` and `normalized = true`"))
        isempty(methods(_contract_with_tensorkit)) &&
            throw(ArgumentError("this diagram needs TensorKit: run `using TensorKit` first"))
        coefficients = map(eachindex(D.channels)) do n
            D.adapted[n] || return D.channels[n]
            U = symmetric_channels(_leg_irreps(D, n)...; T).U
            return U[:, _check_channel(D.channels[n], size(U, 2), " of vertex $n")]
        end
        return _contract_with_tensorkit(D, coefficients, open, T)
    end

    simple || throw(ArgumentError(
        "`method = :recoupling` needs a closed diagram of three-leg vertices with integer channels"))
    open === nothing || isempty(open) || throw(ArgumentError("the diagram has no open legs"))
    normalized && _check_normalisable(T)
    value, scale2 = _adapt_channels(_raw_diagram(D.vertices, D.irreps, T)..., D, T)
    selected = [_check_channel(μ, size(value, n), " of vertex $n") for (n, μ) in enumerate(D.channels)]
    value, scale2 = value[selected...], scale2[selected...]
    return normalized ? _unitary(value, scale2, T) : (value = value, scale2 = scale2)
end

_check_channel(::Colon, N, where = "") = Colon()
function _check_channel(μ::Integer, N, where = "")
    1 <= μ <= N || throw(ArgumentError("multiplicity label $μ$where out of range 1:$N"))
    return Int(μ)
end

# from the channels of `threej` to those of `symmetric_channels`, at the vertices marked in D
function _adapt_channels(value, scale2, D::_Diagram, ::Type{T}) where {T}
    any(D.adapted) || return value, scale2
    if _isfloat(T)
        # the scale of the raw channels depends on the scalar type: normalize them first
        value, scale2 = _unitary(value, scale2, T), ones(T, size(value))
    end
    for n in findall(D.adapted)
        rs = _leg_irreps(D, n)
        if _isfloat(T)
            value = _apply(transpose(symmetric_channels(rs...; T).U), value, n)
        else
            # scale2 contains 1/(norm² of the raw channel μ), wanted is 1/(norm² of channel i)
            ch = _adapted_channels(rs...)
            value = _apply(T.(ch.W), value, n)
            scale2 = scale2 .* _along(T.(ch.n ./ ch.norms), n, ndims(value))
        end
    end
    return value, scale2
end

# the square matrix M applied to the index n of A
_apply(M::AbstractMatrix, A::AbstractArray, n::Int) =
    isempty(A) ? A : mapslices(x -> M * x, A; dims = n)

# ---------------------------------------------------------------------------
# 9j symbols
# ---------------------------------------------------------------------------

"""
    ninej(j₁, j₂, j₁₂, j₃, j₄, j₃₄, j₁₃, j₂₄, J; T = Float64, normalized = true) -> Array

The 9j recoupling coefficient

    ⟨((j₁ j₂)j₁₂ (j₃ j₄)j₃₄) J | ((j₁ j₃)j₁₃ (j₂ j₄)j₂₄) J⟩ ,

read along the rows of the 9j symbol `{j₁ j₂ j₁₂; j₃ j₄ j₃₄; j₁₃ j₂₄ J}`.  Its six indices
are the multiplicity labels of the three rows, `(j₁ j₂ → j₁₂)`, `(j₃ j₄ → j₃₄)`,
`(j₁₂ j₃₄ → J)`, then of the three columns, `(j₁ j₃ → j₁₃)`, `(j₂ j₄ → j₂₄)`,
`(j₁₃ j₂₄ → J)`.  Like [`fsymbol`](@ref) it is a unitary matrix, from the row labels
`(j₁₂, j₃₄, μ…)` to the column labels `(j₁₃, j₂₄, ν…)`.  It is related to Wigner's
symbol for su(2) by

    ninej = √((2j₁₂+1)(2j₃₄+1)(2j₁₃+1)(2j₂₄+1)) · {9j}.

The arguments are irreps of a simple algebra, u(1) or a product.  With
`T = Rational{BigInt}` the entries are exact [`SqrtRational`](@ref)s.  `normalized = false`
returns `(value, scale2)` with scalar type `T` (also `LieKiwi.Fp{P}`), the symbol being
`value · √scale2` entry by entry.
"""
function ninej(a::AbstractIrrep, b::AbstractIrrep, e::AbstractIrrep,
               c::AbstractIrrep, d::AbstractIrrep, f::AbstractIrrep,
               g::AbstractIrrep, h::AbstractIrrep, J::AbstractIrrep;
               T::Type = Float64, normalized::Bool = true)
    js = (a, b, e, c, d, f, g, h, J)
    _common_algebra(js)
    normalized && _check_normalisable(T)
    value, scale2 = _raw_ninej(js, T)
    return normalized ? _unitary(value, scale2, T) : (value = value, scale2 = scale2)
end

# the vertices x ⊗ y → z of the rows, then of the columns
_ninej_vertices((a, b, e, c, d, f, g, h, J)) =
    ((a, b, e), (c, d, f), (e, f, J), (a, c, g), (b, d, h), (g, h, J))

# Both trees are expanded in the trees ((a b → e) c → x) d → J and ((a c → g) b → x) d → J with
# F-symbols, and these differ by the exchange of b and c.
function _raw_ninej(js::NTuple{9, Irrep}, ::Type{T}) where {T}
    a, b, e, c, d, f, g, h, J = js
    vertices = _ninej_vertices(js)
    N = map(v -> nsymbol(v...), vertices)
    value, scale2 = zeros(T, N), ones(T, N)
    any(iszero, N) && return value, scale2
    norms = [intertwiner(v...; T).norms2 for v in vertices]
    for (n, nμ) in enumerate(norms)
        scale2 ./= _along(nμ, n, 6)
    end
    for x in _channels(e, c)
        (nsymbol(x, d, J) > 0 && nsymbol(g, b, x) > 0) || continue
        L = fsymbol(e, c, d, J, x, f; T, normalized = false)      # [ν, ρ, m2, m3]
        R = fsymbol(g, b, d, J, x, h; T, normalized = false)      # [σ, ρ, n2, n3]
        # tree (e; m1, ν) = Σ M[m1, ν, n1, σ] · tree (g; n1, σ), so ⟨g-tree, e-tree⟩ = M · norms²
        M = _matrix_to(_exchange_blocks(a, b, c, x, T)[e.dynkin_labels], g)
        nν, nρ = L.norms[1], L.norms[2]
        for I in CartesianIndices(value)
            m1, m2, m3, n1, n2, n3 = Tuple(I)
            s = zero(T)
            for ν in axes(L.F, 1), ρ in axes(L.F, 2), σ in axes(R.F, 1)
                s += L.F[ν, ρ, m2, m3] / (nν[ν] * nρ[ρ]) * M[m1, ν, n1, σ] * R.F[σ, ρ, n2, n3]
            end
            value[I] += s * norms[4][n1]
        end
    end
    return value, scale2
end

function _raw_ninej(js::NTuple{9, U1Irrep}, ::Type{T}) where {T}
    N = map(((x, y, z),) -> Int(x.charge + y.charge == z.charge), _ninej_vertices(js))
    return ones(T, N), ones(T, N)
end

_raw_ninej(js::NTuple{9, ProductIrrep}, ::Type{T}) where {T} =
    _kron_factors(i -> _raw_ninej(map(r -> r.factors[i], js), T), first(js))
