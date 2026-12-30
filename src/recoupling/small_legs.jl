# Recoupling of small legs a, b on a large irrep p, without modules of the intermediate irreps.
#
# Trees as vectors of V_a ⊗ V_b
# -----------------------------
# By the Parthasarathy–Ranga Rao–Varadarajan theorem a highest-weight vector X of weight d in
# V_p ⊗ U is fixed by its component v_p ⊗ u along the highest-weight vector of V_p, and u runs over
#
#     S(p, d; U) = { u ∈ U(d − p) : Eᵢ^{⟨p,αᵢ^∨⟩+1} u = 0 for all i }.
#
# For U = V_a this is the multiplicity space of p ⊗ a → e; `_vertex_basis` chooses a basis w_μ.
# For U = V_a ⊗ V_b the tree (p ⊗ a → e, w) ⊗ b → d, w′ becomes the vector u ∈ S(p, d; V_a ⊗ V_b)
# with two properties:
#
# 1. Its components of V_a-weight ν vanish unless ν = e − p or ν < e − p, and that of ν = e − p
#    is w ⊗ w′.
# 2. It is an eigenvector of the Casimir operator that couples p to a.  As X is killed by every
#    e_α, this operator acts on u as
#        (p, h⁽ᵃ⁾) − Σ_{α>0} f_α⁽ᵃ⁾ (e_α⁽ᵃ⁾ + e_α⁽ᵇ⁾),        (e_α, f_α) = 1.
#    The terms with e_α⁽ᵃ⁾ act on V_a(ν) as the number ½(C(a) − (ν, ν + 2ρ)), and those with e_α⁽ᵇ⁾
#    lower the V_a-weight.
#
# So u follows from its leading component by going down the weights of V_a,
#
#     ½(|e + ρ|² − |p + ν + ρ|²) u_ν = − Σ_{α>0} (f_α ⊗ e_α) u_{ν+α}.
#
# u_ν = 0 unless p + ν is a weight of V_e, and then the factor on the left is positive.  There is
# nothing to diagonalize, and multiplicities and root lengths need no special treatment.
#
# Moves
# -----
# * Exchange of a and b is the flip V_a ⊗ V_b → V_b ⊗ V_a.  By property 1 the coefficients in the
#   trees (p ⊗ b → e′) ⊗ a → d follow from the components of V_b-weight e′ − p, highest first.
# * Contraction of a and b = ā pairs u with the invariant vector of V_a ⊗ V_ā.
#
# p enters only through its Dynkin labels.
#
# Norms and floating-point numbers
# --------------------------------
# The norm of a vertex X : V_e → V_p ⊗ V_a also follows from u.  Bending the leg a of X gives a vertex
# X̃ : V_p → V_e ⊗ V_ā, and the loop V_p → V_e ⊗ V_ā → V_p ⊗ V_a ⊗ V_ā → V_p is a contraction as
# above, equal to ⟨X, X⟩ up to dimensions (`_vertex_grams`).
#
# Exact types use any basis w_μ.  With floating-point numbers the vertices are orthonormalized, so
# that the exchanges are orthogonal matrices.  For large legs the recursion and the triangular solve
# lose digits, up to all of them (su(2) with spins above 40 in Float64).  This shows as a loss of
# orthogonality, and raises `_SmallLegsError`; the callers then build the large modules after all.
# The same error is raised if a denominator vanishes modulo a prime.

struct _SmallLegsError <: Exception end
Base.showerror(io::IO, ::_SmallLegsError) = print(io, "recoupling of small legs failed (loss of precision, ",
                                                  "or a vanishing denominator modulo a prime)")
_check_stable(ok::Bool) = ok ? nothing : throw(_SmallLegsError())
# an entry that is there unless the rank of some vertices came out wrong
_entry(dict, key) = (_check_stable(haskey(dict, key)); dict[key])

# Modulo a small prime, powers of Eᵢ and dimensions of irreps can vanish: do not try
_small_legs_allowed(::Type{T}) where {T} = true
_small_legs_allowed(::Type{Fp{P}}) where {P} = P > 2^20

# small(), or large() if that is not possible
function _small_legs_or(large, small, ::Type{T}) where {T}
    _small_legs_allowed(T) || return large()
    try
        return small()
    catch err
        err isa _SmallLegsError || rethrow()
    end
    return large()
end

# M Mᵀ = c·1, to 3/4 of the digits
_is_orthogonal(M::AbstractMatrix{T}, c::T = one(T)) where {T <: AbstractFloat} =
    maximum(abs, M * transpose(M) - c * I; init = zero(T)) <= eps(T)^(3 // 4) * c

# ---------------------------------------------------------------------------
# Root vectors
# ---------------------------------------------------------------------------

# How to build the positive roots: root r is root `sub[r]` plus the simple root `simple[r]`
# (`sub[r] = 0` for a simple root).  With E_α = [Eᵢ, E_β] and F_α = [F_β, Fᵢ],
# f_α ⊗ e_α = scale[r] · F_α ⊗ E_α if (e_α, f_α) = 1 for the form with (αᵢ, αᵢ) = 2 half[i].
struct _RootTable
    roots::Vector{Vector{Int}}             # Dynkin labels, by height
    simple::Vector{Int}
    sub::Vector{Int}
    scale::Vector{Rational{Int}}
    half::Vector{Int}                      # (αᵢ, αᵢ)/2: 1 for short roots
end

function _root_table(g::LieAlgebra)
    return _memo((:root_table, g)) do
        ad = algebra_data(g)
        number = Dict(α => r for (r, α) in enumerate(ad.pos_roots))
        half = ad.norms .÷ minimum(ad.norms)
        simple, sub = Int[], Int[]
        n2, scale = Rational{Int}[], Rational{Int}[]
        for (α, coords) in zip(ad.pos_roots, ad.pos_roots_simple)
            αs(i) = view(ad.α, :, i)
            if sum(coords) == 1
                i, β, m = findfirst(!iszero, coords), 0, 1 // 1
            else
                i = findfirst(i -> haskey(number, α .- αs(i)), 1:ad.n)::Int
                β = number[α .- αs(i)]
                # [eᵢ, e_β] = ±(s + 1) e_α in a Chevalley basis, with β − s αᵢ the end of the string
                s = 0
                while haskey(number, α .- (s + 2) .* αs(i))
                    s += 1
                end
                m = n2[β] * (s + 1)^2
            end
            push!(simple, i); push!(sub, β); push!(n2, m)
            # the coroot normalization has (e_α, f_α) = 2/(α, α), and (α, α) = Σᵢ nᵢ αᵢ^∨(α) (αᵢ, αᵢ)/2
            push!(scale, sum(coords .* α .* half) // 2 // m)
        end
        return _RootTable(ad.pos_roots, simple, sub, scale, half)
    end::_RootTable
end

# A leg: its module, the index of the weights ν + α, and the root vectors, built on demand
struct _LegData{T}
    M::IrrepModule{T}
    roots::_RootTable
    up::Matrix{Int}                        # up[r, k]: index of the weight k + α_r, or 0
    below::Matrix{Int}                     # simple-root coordinates of (highest weight) − (weight k)
    strings::Vector{Int}                   # Eᵢ^{strings[i] + 1} = 0
    E::Dict{Tuple{Int, Int}, Matrix{T}}    # (r, k) ↦ E_α : V(k) → V(k + α)
    F::Dict{Tuple{Int, Int}, Matrix{T}}    # (r, k) ↦ F_α : V(k + α) → V(k)
    lock::ReentrantLock
end

function _leg_data(a::Irrep, ::Type{T}) where {T}
    return _memo((:leg_data, a.algebra, a.dynkin_labels, T)) do
        M = _module(a, :lowering, T)
        ws, roots = M.ws, _root_table(a.algebra)
        up = [get(ws.index, w .+ α, 0) for α in roots.roots, w in ws.weights]
        n = size(ws.up, 1)
        below = zeros(Int, n, length(ws))
        for k in 2:length(ws)
            i = findfirst(!iszero, view(ws.up, :, k))::Int
            below[:, k] = below[:, ws.up[i, k]]
            below[i, k] += 1
        end
        strings = [maximum(w[i] for w in ws.weights) for i in 1:n]
        D = Dict{Tuple{Int, Int}, Matrix{T}}
        return _LegData{T}(M, roots, up, below, strings, D(), D(), ReentrantLock())
    end::_LegData{T}
end

function _root_raise(L::_LegData{T}, r::Int, k::Int) where {T}
    lock(L.lock) do
        get!(L.E, (r, k)) do
            i, β, ws = L.roots.simple[r], L.roots.sub[r], L.M.ws
            _ensure!(L.M, k)
            β == 0 && return L.M.E[i, k]
            X = zeros(T, ws.mult[L.up[r, k]], ws.mult[k])
            kβ, ki = L.up[β, k], ws.up[i, k]
            kβ == 0 || (X += L.M.E[i, kβ] * _root_raise(L, β, k))
            ki == 0 || (X -= _root_raise(L, β, ki) * L.M.E[i, k])
            return X
        end
    end
end

function _root_lower(L::_LegData{T}, r::Int, k::Int) where {T}
    lock(L.lock) do
        get!(L.F, (r, k)) do
            i, β, ws = L.roots.simple[r], L.roots.sub[r], L.M.ws
            _ensure!(L.M, k)
            β == 0 && return L.M.F[i, k]
            X = zeros(T, ws.mult[k], ws.mult[L.up[r, k]])
            kβ, ki = L.up[β, k], ws.up[i, k]
            kβ == 0 || (X += _root_lower(L, β, k) * L.M.F[i, kβ])
            ki == 0 || (X -= L.M.F[i, k] * _root_lower(L, β, ki))
            return X
        end
    end
end

# ---------------------------------------------------------------------------
# Vertices
# ---------------------------------------------------------------------------

"""
    _vertex_basis(L, p, k) -> Matrix

Basis (columns) of `{w ∈ V_a(ν) : Eᵢ^{pᵢ+1} w = 0}`, with `ν` the weight number `k` of the leg `L`:
the multiplicity space of `p ⊗ a → p + ν`.  It is empty if `p + ν` is not dominant.
"""
function _vertex_basis(L::_LegData{T}, p::Vector{Int}, k::Int) where {T}
    M, ws = L.M, L.M.ws
    m = ws.mult[k]
    # larger labels give no condition, which leaves few different p
    q = min.(p, L.strings)
    return _memo((:vertex_basis, M.ws.irrep.algebra, M.ws.irrep.dynkin_labels, q, k, T)) do
        any(<(0), p .+ ws.weights[k]) && return zeros(T, m, 0)
        _ensure!(M, k)
        ops = Matrix{T}[]
        for i in eachindex(q)
            op, cur = Matrix{T}(I, m, m), k
            for _ in 0:q[i]
                next = ws.up[i, cur]
                next == 0 && (cur = 0; break)
                op, cur = M.E[i, cur] * op, next
            end
            cur == 0 || push!(ops, op)
        end
        return isempty(ops) ? Matrix{T}(I, m, m) : _nullspace(reduce(vcat, ops))
    end::Matrix{T}
end

# coordinates in the basis W (independent columns)
_coordinates(W::AbstractMatrix{T}, x::AbstractVecOrMat{T}) where {T} =
    size(W, 1) == size(W, 2) == 1 ? x ./ W[1, 1] : _left_inverse(W) * x

# ---------------------------------------------------------------------------
# Trees
# ---------------------------------------------------------------------------

# The trees (p ⊗ a → e, μ) ⊗ b → d, ν as vectors of V_a ⊗ V_b, with the given layout:
# blocks[q][:, t] is the block q of the tree t = μ + N_a (ν − 1), or is empty where the tree vanishes.
struct _Tree{T}
    e::Vector{Int}
    lead::Int                              # number of the leading block
    Wa::Matrix{T}                          # the bases of the two vertices
    Wb::Matrix{T}
    blocks::Vector{Matrix{T}}
end

# Z += s · (F ⊗ E) Y, for blocks Y (ma′ × mb′) in the columns of a matrix
function _add_pair!(Z::Matrix{T}, s::T, F::Matrix{T}, E::Matrix{T}, Y::Matrix{T}) where {T}
    if length(F) == 1 && length(E) == 1
        f = s * F[1, 1] * E[1, 1]
        for t in axes(Y, 2)
            Z[1, t] += f * Y[1, t]
        end
        return Z
    end
    ma, mb, na, nb = size(F, 1), size(E, 1), size(F, 2), size(E, 2)
    for t in axes(Y, 2)
        X = F * reshape(view(Y, :, t), na, nb) * transpose(E)
        for (l, x) in enumerate(X)
            Z[l, t] += s * x
        end
    end
    return Z
end

"""
    _leg_trees(p, a, b, d, T, basis; only = nothing) -> (layout, trees)

All trees `(p ⊗ a → e) ⊗ b → d` as vectors of `V_a ⊗ V_b`, by decreasing `e − p` (the canonical order
of the weights of `V_a`), or those with `e = only`.  `basis` is `_vertex_basis` or `_gauge_basis`.
See the top of this file.
"""
function _leg_trees(p::Vector{Int}, a::Irrep, b::Irrep, d::Vector{Int}, ::Type{T}, basis;
                    only::Union{Nothing, Vector{Int}} = nothing) where {T}
    A, B = _leg_data(a, T), _leg_data(b, T)
    wa, wb, table = A.M.ws, B.M.ws, A.roots
    layout = PairLayout(wa, wb, d .- p)
    nq = length(layout.ka)
    trees = _Tree{T}[]
    # block number of each weight of V_a
    position = Dict(ka => q for (q, ka) in enumerate(layout.ka))
    for q0 in 1:nq
        k0 = layout.ka[q0]
        only === nothing || only == p .+ wa.weights[k0] || continue
        Wa = basis(A, p, k0)
        size(Wa, 2) == 0 && continue
        e = p .+ wa.weights[k0]
        Wb = basis(B, e, layout.kb[q0])
        size(Wb, 2) == 0 && continue
        N = size(Wa, 2) * size(Wb, 2)
        blocks = fill(zeros(T, 0, 0), nq)
        blocks[q0] = kron(Wb, Wa)
        for q in (q0 + 1):nq
            ka, kb = layout.ka[q], layout.kb[q]
            # ½(|e + ρ|² − |e − β + ρ|²) with β = Σ nᵢ αᵢ
            gap2 = 0
            above = true
            for i in eachindex(e)
                n = A.below[i, ka] - A.below[i, k0]
                n < 0 && (above = false; break)
                gap2 += n * table.half[i] * (2 * (e[i] + 1) - wa.weights[k0][i] + wa.weights[ka][i])
            end
            (above && gap2 > 0) || continue
            Z = zeros(T, wa.mult[ka] * wb.mult[kb], N)
            found = false
            for r in eachindex(table.roots)
                kau = A.up[r, ka]
                kau == 0 && continue
                qu = get(position, kau, 0)
                (qu == 0 || isempty(blocks[qu])) && continue
                found = true
                _add_pair!(Z, T(-2 * table.scale[r]), _root_lower(A, r, ka),
                           _root_raise(B, r, layout.kb[qu]), blocks[qu])
            end
            found || continue
            gap = T(gap2)
            _check_stable(!iszero(gap))
            Z ./= gap
            blocks[q] = Z
        end
        push!(trees, _Tree{T}(e, q0, Wa, Wb, blocks))
    end
    return layout, trees
end

# ---------------------------------------------------------------------------
# Moves
# ---------------------------------------------------------------------------

# for each e, the pairs e′ => M
const _LegBlocks{T} = Dict{Vector{Int}, Vector{Pair{Irrep, Array{T, 4}}}}

"""
    _leg_exchange(p, a, b, d, T)

The exchange of the legs `a`, `b` in the trees `(p ⊗ a → e) ⊗ b → d`, like [`_exchange_blocks`](@ref)
but in the gauge of `_gauge_basis`: for each `e` the list of `e′ => M`, where the tree `(e, μ, ν)` is
`Σ M[μ, ν, μ′, ν′] · (tree (p ⊗ b → e′ μ′) ⊗ a → d ν′)`.
"""
function _leg_exchange(p::Irrep, a::Irrep, b::Irrep, d::Irrep, ::Type{T}) where {T}
    key = (:leg_exchange, p.algebra, p.dynkin_labels, a.dynkin_labels, b.dynkin_labels, d.dynkin_labels, T)
    return _memo(() -> _build_leg_exchange(p.dynkin_labels, a, b, d.dynkin_labels, T), key)::_LegBlocks{T}
end

function _build_leg_exchange(p::Vector{Int}, a::Irrep, b::Irrep, d::Vector{Int}, ::Type{T}) where {T}
    layout, old = _leg_trees(p, a, b, d, T, _gauge_basis)
    layout′, new = a == b ? (layout, old) : _leg_trees(p, b, a, d, T, _gauge_basis)
    wa, wb = _leg_data(a, T).M.ws, _leg_data(b, T).M.ws
    dual = map(t -> (_left_inverse(t.Wa), _left_inverse(t.Wb)), new)
    out = _LegBlocks{T}()
    for t in old
        Na, Nb = size(t.Wa, 2), size(t.Wb, 2)
        row = Pair{Irrep, Array{T, 4}}[]
        for (j, s) in enumerate(new)
            # the component of V_b-weight e′ − p, which is block (ka, kb) of the old layout
            kb, ka = layout′.ka[s.lead], layout′.kb[s.lead]
            ma, mb = wa.mult[ka], wb.mult[kb]
            Y = t.blocks[layout.block[(ka, kb)]]
            X = isempty(Y) ? zeros(T, mb, ma, Na * Nb) :
                permutedims(reshape(Y, ma, mb, Na * Nb), (2, 1, 3))
            # minus the trees with higher e′
            for (i, (_, M)) in enumerate(row)
                Z = new[i].blocks[s.lead]
                isempty(Z) && continue
                X -= reshape(Z * transpose(reshape(M, Na * Nb, :)), mb, ma, Na * Nb)
            end
            # = Σ M[μ, ν, μ′, ν′] w_μ′ ⊗ w′_ν′
            Lb, La = dual[j]
            M = zeros(T, Na * Nb, size(Lb, 1), size(La, 1))
            for n in 1:(Na * Nb)
                M[n, :, :] = Lb * X[:, :, n] * transpose(La)
            end
            push!(row, Irrep(a.algebra, s.e) => reshape(M, Na, Nb, size(Lb, 1), size(La, 1)))
        end
        _isfloat(T) && _check_stable(_is_orthogonal(
            reduce(hcat, (reshape(M, Na * Nb, :) for (_, M) in row); init = zeros(T, Na * Nb, 0))))
        out[t.e] = row
    end
    return out
end

"""
    _leg_contraction(p, a, T)

The contraction of the legs `a`, `ā` with the raw invariant vector of `V_a ⊗ V_ā` (that of
`intertwiner(a, ā, 1)`): for each `e` the matrix of the factors that multiply the trees
`(p ⊗ a → e, μ) ⊗ ā → p, ν`.
"""
function _leg_contraction(p::Irrep, a::Irrep, ::Type{T}) where {T}
    key = (:leg_contraction, p.algebra, p.dynkin_labels, a.dynkin_labels, T)
    return _memo(key) do
        out = _build_leg_contraction(p.dynkin_labels, a, T, _gauge_basis)
        _isfloat(T) && for (e, K) in out
            _check_stable(_is_orthogonal(K, one(T) / _loop_factor(p.dynkin_labels, a, e, T)))
        end
        return out
    end::Dict{Vector{Int}, Matrix{T}}
end

function _build_leg_contraction(p::Vector{Int}, a::Irrep, ::Type{T}, basis; only = nothing) where {T}
    layout, trees = _leg_trees(p, a, conjugate(a), p, T, basis; only)
    dual = _dual_cup(a, T)
    return Dict(t.e => begin
        Na, Nb = size(t.Wa, 2), size(t.Wb, 2)
        x = zeros(T, Na * Nb)
        for (q, Y) in enumerate(t.blocks)
            isempty(Y) || (x += transpose(Y) * dual[layout.ka[q]])
        end
        reshape(x, Na, Nb)
    end for t in trees)
end

# the raw invariant vector of V_a ⊗ V_ā, with both indices lowered: one block per weight of V_a
function _dual_cup(a::Irrep, ::Type{T}) where {T}
    return _memo((:dual_cup, a.algebra, a.dynkin_labels, T)) do
        X = intertwiner(a, conjugate(a), _unit(a.algebra); T)
        L, Ma, Mb = X.layouts[1], X.Ma, X.Mb
        out = Dict{Int, Vector{T}}()
        for (q, (ka, kb)) in enumerate(zip(L.ka, L.kb))
            m = Ma.ws.mult[ka]
            C = reshape(X.phi[1][_blockrange(L, q, m, m), 1, 1], m, m)
            out[ka] = vec(_metric_apply(Ma, ka, Matrix(transpose(_metric_apply(Mb, kb, Matrix(transpose(C)))))))
        end
        return out
    end::Dict{Int, Vector{T}}
end

# dim p · dim a / (dim e · norm² of the invariant vector of V_a ⊗ V_ā)
function _loop_factor(p::Vector{Int}, a::Irrep, e::Vector{Int}, ::Type{T}) where {T}
    dim(λ) = big(dimension(Irrep(a.algebra, copy(λ))))
    _check_stable(!iszero(T(dim(e))) && !iszero(T(dim(p) * dimension(a))))
    return T(dim(p) * dimension(a)) / T(dim(e)) / intertwiner(a, conjugate(a), _unit(a.algebra); T).norms2[1]
end

"""
    _vertex_grams(p, a, T; only = nothing)

For each `e` in `p ⊗ a`, or only one, the Gram matrix of the vertices `V_e → V_p ⊗ V_a` with the basis
`_vertex_basis`, computed without `V_p` and `V_e`.
"""
function _vertex_grams(p::Vector{Int}, a::Irrep, ::Type{T}; only = nothing) where {T}
    A, Ab = _leg_data(a, T), _leg_data(conjugate(a), T)
    cup = intertwiner(a, conjugate(a), _unit(a.algebra); T)
    loops = _build_leg_contraction(p, a, T, _vertex_basis; only)
    return Dict(e => begin
        k, kb = A.M.ws.index[e .- p], Ab.M.ws.index[p .- e]
        W = _vertex_basis(A, p, k)
        m = size(W, 1)
        C = reshape(cup.phi[1][_blockrange(cup.layouts[1], cup.layouts[1].block[(k, kb)], m, m), 1, 1], m, m)
        # the bent vertices Σᵢⱼ C[i, j] ⟨w, xᵢ⟩ yⱼ
        bent = _coordinates(_vertex_basis(Ab, e, kb), transpose(C) * _metric_apply(A.M, k, W))
        _loop_factor(p, a, e, T) * K * bent
    end for (e, K) in loops)
end

# The basis of the vertices p ⊗ a → e used for diagrams: `_vertex_basis`, orthonormalized for floats
_gauge_basis(L::_LegData, p::Vector{Int}, k::Int) = _vertex_basis(L, p, k)
function _gauge_basis(L::_LegData{T}, p::Vector{Int}, k::Int) where {T <: AbstractFloat}
    W = _vertex_basis(L, p, k)
    size(W, 2) == 0 && return W
    a = L.M.ws.irrep
    bases = _memo((:gauge_bases, a.algebra, a.dynkin_labels, p, T)) do
        Dict(e => begin
            R = cholesky(Symmetric((G + transpose(G)) / 2); check = false)
            _check_stable(issuccess(R))
            _vertex_basis(L, p, L.M.ws.index[e .- p]) / R.U
        end for (e, G) in _vertex_grams(p, a, T))
    end::Dict{Vector{Int}, Matrix{T}}
    return _entry(bases, p .+ L.M.ws.weights[k])
end

# The raw vertices of p ⊗ a → e in the basis `_gauge_basis`: raw μ = Σ_ν C[ν, μ] w_ν.  This builds
# V_p, for vertices of the diagram, whose irreps are all small.
function _raw_in_gauge_basis(p::Irrep, a::Irrep, e::Irrep, ::Type{T}) where {T}
    X = intertwiner(p, a, e; T)
    L = _leg_data(a, T)
    k = L.M.ws.index[e.dynkin_labels .- p.dynkin_labels]
    u = X.phi[1][_blockrange(X.layouts[1], 1, 1, L.M.ws.mult[k]), 1, :]
    W = _gauge_basis(L, p.dynkin_labels, k)
    _check_stable(size(W, 2) == X.N)
    return _coordinates(W, u)
end

# ---------------------------------------------------------------------------
# F-symbols
# ---------------------------------------------------------------------------

# The raw vertices μ of p ⊗ a → e, those of `intertwiner(p, a, e)`, computed without V_p and V_e:
# (U, C, norms²), with U[:, μ] the component of the vertex μ along v_p, and U = _vertex_basis · C
function _raw_vertex(p::Irrep, a::Irrep, e::Irrep, ::Type{T}) where {T}
    key = (:raw_vertex, p.algebra, p.dynkin_labels, a.dynkin_labels, e.dynkin_labels, T)
    return _memo(key) do
        L = _leg_data(a, T)
        k = L.M.ws.index[e.dynkin_labels .- p.dynkin_labels]
        W = _vertex_basis(L, p.dynkin_labels, k)
        G = _entry(_vertex_grams(p.dynkin_labels, a, T; only = e.dynkin_labels), e.dynkin_labels)
        pivots = T <: Fp && T !== Fp{_P61} ? _raw_vertex(p, a, e, Fp{_P61}).pivots : nothing
        C, norms2, used = _multiplicity_basis(G, Matrix(transpose(_metric_apply(L.M, k, W))), pivots,
                                              "$(p.dynkin_labels) ⊗ $(a.dynkin_labels) → $(e.dynkin_labels)")
        return (U = W * C, C = C, norms2 = norms2, pivots = used)
    end::@NamedTuple{U::Matrix{T}, C::Matrix{T}, norms2::Vector{T}, pivots::Vector{Int}}
end

# The raw F-symbol for exact types, with the modules of b, c and f only.  The tree
# (a ⊗ b → e) ⊗ c → d is a vector of V_b ⊗ V_c; its projection on V_f is a vertex of a ⊗ f → d.
function _fsymbol_small_legs(a::Irrep, b::Irrep, c::Irrep, d::Irrep, e::Irrep, f::Irrep, ::Type{T}) where {T}
    A, B, D = _raw_vertex(a, b, e, T), _raw_vertex(e, c, d, T), _raw_vertex(a, f, d, T)
    C = intertwiner(b, c, f; T)
    layout, trees = _leg_trees(a.dynkin_labels, b, c, d.dynkin_labels, T, _vertex_basis; only = e.dynkin_labels)
    tree = only(trees)
    kf = C.Mc.ws.index[d.dynkin_labels .- a.dynkin_labels]
    Φ = _phi(C, kf)                                  # total_bc × m_f × N_C, with the same layout
    NA, NB, NC, ND = length(A.norms2), length(B.norms2), C.N, length(D.norms2)
    # ⟨φ_κ(f_m), tree⟩ for the trees in the basis `_vertex_basis`
    Y = zeros(T, size(Φ, 2), NC, NA * NB)
    for (q, block) in enumerate(tree.blocks)
        isempty(block) && continue
        ka, kb = layout.ka[q], layout.kb[q]
        lowered = kron(C.Mb.gram[kb], C.Ma.gram[ka]) * block
        r = _blockrange(layout, q, C.Ma.ws.mult[ka], C.Mb.ws.mult[kb])
        for κ in 1:NC
            Y[:, κ, :] += transpose(Φ[r, :, κ]) * lowered
        end
    end
    raw = kron(B.C, A.C)
    F = zeros(T, NA, NB, NC, ND)
    for κ in 1:NC
        y = _coordinates(D.U, _solve(C.Mc.gram[kf], Y[:, κ, :] * raw))
        F[:, :, κ, :] = reshape(transpose(D.norms2 .* y), NA, NB, ND)
    end
    return (F = F, norms = (A.norms2, B.norms2, C.norms2, D.norms2))
end
