# Exact and floating-point evaluation of 9j symbols and diagrams by recoupling, checked
# against contractions of explicit Clebsch–Gordan arrays (no TensorKit).
module DiagramTests

using Test, LinearAlgebra
using LieKiwi
using TensorOperations: @tensor, ncon

const Q = Rational{BigInt}
const P = LieKiwi.Fp{LieKiwi._P61}

r2(j) = Irrep(SU(2), [Int(2j)])
const o = Irrep(SU(3), 1, 1)
const q = Irrep(SU(3), 1, 0)
const qb = Irrep(SU(3), 0, 1)

function ninej_dense(a, b, e, c, d, f, g, h, J)
    t1, t2, t3, t4, t5, t6 = (fusion_tensor(x...) for x in
        ((a, b, e), (c, d, f), (e, f, J), (a, c, g), (b, d, h), (g, h, J)))
    @tensor x[m1, m2, m3, n1, n2, n3] := ((t1[a, b, e, m1] * t3[e, f, J, m3]) * (t4[a, c, g, n1] * t6[g, h, J, n3])) *
                                         (t2[c, d, f, m2] * t5[b, d, h, n2])
    return x ./ dimension(J)
end

# a closed diagram from dense 3j arrays: second ends are multiplied with Z of the first end
function diagram_dense(vertices, irreps)
    seen = Set()
    tensors, inds = Any[], Vector{Int}[]
    for (n, v) in enumerate(vertices)
        second = map(x -> x in seen || (push!(seen, x); false), collect(v))
        rs = [s ? conjugate(irreps[x]) : irreps[x] for (x, s) in zip(v, second)]
        t = threej(rs...)
        for k in 1:3
            second[k] || continue
            t = ncon([t, twoj(irreps[v[k]])], [[i == k ? 1 : -i for i in 1:4], [-k, 1]])
        end
        push!(tensors, t); push!(inds, [v..., -n])
    end
    return ncon(tensors, inds)
end

# residue of a rational modulo 2⁶¹ − 1
residue(x::Rational) = P(x)

const TETRAHEDRON = [(1, 2, 3), (1, 5, 6), (2, 6, 4), (3, 4, 5)]
const PRISM = [(1, 2, 3), (1, 4, 5), (2, 6, 4), (3, 7, 8), (5, 9, 7), (6, 8, 9)]
const K33 = [(1, 2, 3), (4, 5, 6), (7, 8, 9), (1, 4, 7), (2, 5, 8), (3, 6, 9)]

@testset "Diagrams by recoupling" begin
    @testset "9j symbols" begin
        for js in ((q, qb, o, qb, q, o, o, o, o), ntuple(_ -> o, 9), (q, q, qb, o, q, q, q, qb, o),
                   ntuple(i -> Irrep(G_series(2), i in (2, 4) ? [0, 1] : [1, 0]), 9),
                   ntuple(i -> Irrep(Sp(4), i in (1, 2, 4) ? [2, 0] : i in (3, 7) ? [0, 1] : [1, 0]), 9))
            y = ninej_dense(js...)
            x = ninej(js...; T = Q)
            @test eltype(x) == SqrtRational && maximum(abs, y) > 1e-3
            @test Float64.(x) ≈ y
            @test ninej(js...) ≈ y
            # the raw form, over Q and modulo a prime
            raw, mod = ninej(js...; T = Q, normalized = false), ninej(js...; T = P, normalized = false)
            @test sqrt.(Float64.(raw.scale2)) .* Float64.(raw.value) ≈ y
            @test mod.value == residue.(raw.value) && mod.scale2 == residue.(raw.scale2)
        end
        # all of su(2) up to spin 3/2 in a representative slice, with half-integers and signs
        J = 0:(1 // 2):(3 // 2)
        tri(a, b, c) = abs(a - b) <= c <= a + b && isinteger(a + b + c)
        bad = n = 0
        for a in J, b in J, e in J, c in J, d in J, f in J, g in J, h in J, k in J
            tri(a, b, e) && tri(c, d, f) && tri(e, f, k) && tri(a, c, g) && tri(b, d, h) && tri(g, h, k) || continue
            js = r2.((a, b, e, c, d, f, g, h, k))
            n += 1
            bad += !isapprox(Float64(only(ninej(js...; T = Q))), only(ninej_dense(js...)); atol = 1e-12)
        end
        @test n == 1616 && bad == 0
        # exact unitarity over the intermediate irreps, in the raw gauge
        es = LieKiwi._channels(o, o)
        s = zeros(Q, 2, 2)
        for g in es, h in es
            x = ninej(o, o, o, o, o, o, g, h, o; T = Q, normalized = false)
            isempty(x.value) && continue
            for I in CartesianIndices(size(x.value)[4:6])
                s[1, 1] += x.value[1, 1, 1, I]^2 * x.scale2[1, 1, 1, I]
                s[2, 2] += x.value[2, 1, 2, I]^2 * x.scale2[2, 1, 2, I]
                # different rows: up to the common norms, orthogonal
                s[1, 2] += x.value[1, 1, 1, I] * x.value[2, 1, 2, I] * x.scale2[1, 1, 1, I]
            end
        end
        @test s == Matrix{Q}(I, 2, 2)
        @test size(ninej(q, q, o, q, q, o, o, o, o)) == (0, 0, 2, 0, 0, 2)
        @test_throws ArgumentError ninej(o, o, o, o, o, o, o, o, r2(1))
        @test_throws ArgumentError ninej(ntuple(_ -> o, 9)...; T = P)
    end

    @testset "Closed diagrams" begin
        for (name, vs) in (("tetrahedron", TETRAHEDRON), ("prism", PRISM), ("K33", K33))
            irr = Dict(i => o for i in 1:9)
            y = diagram_dense(vs, irr)
            x = contract_diagram(vs, irr; T = Q)
            @test Float64.(x) ≈ y
            @test contract_diagram(vs, irr) ≈ y
            raw = contract_diagram(vs, irr; T = Q, normalized = false)
            mod = contract_diagram(vs, irr; T = P, normalized = false)
            @test mod.value == residue.(raw.value) && mod.scale2 == residue.(raw.scale2)
        end
        # complex and pseudoreal irreps, where the ends of an edge matter
        h = r2(1 // 2)
        for (vs, irr) in (
                (TETRAHEDRON, Dict(1 => o, 2 => o, 3 => o, 4 => q, 5 => qb, 6 => q)),
                (TETRAHEDRON, Dict(1 => r2(1), 2 => h, 3 => h, 4 => r2(1), 5 => h, 6 => h)),
                (TETRAHEDRON, Dict(1 => h, 2 => r2(3 // 2), 3 => r2(1), 4 => h, 5 => r2(3 // 2), 6 => r2(1))),
                (PRISM, Dict(1 => q, 2 => q, 3 => q, 4 => qb, 5 => o, 6 => o, 7 => q, 8 => qb, 9 => qb)),
                (K33, Dict(1 => h, 2 => h, 3 => r2(1), 4 => h, 5 => r2(1), 6 => h, 7 => r2(1), 8 => h, 9 => h)))
            y = diagram_dense(vs, irr)
            x = contract_diagram(vs, irr; T = Q)
            @test size(x) == size(y) && isapprox(Float64.(x), y; atol = 1e-12)
            isempty(y) || @test maximum(abs, y) > 1e-3
        end
        # Θ graphs and tadpoles; loops with both ends on one vertex
        one3 = Irrep(SU(3), 0, 0)
        for vs in ([(1, 1, 2), (3, 3, 2)], [(2, 1, 1), (3, 2, 3)], [(1, 2, 1), (2, 3, 3)])
            irr = Dict(1 => q, 2 => one3, 3 => o)
            @test Float64.(contract_diagram(vs, irr; T = Q)) ≈ diagram_dense(vs, irr)
            @test abs(only(contract_diagram(vs, irr; T = Q)))^2 == SqrtRational(3 * 8)
        end
        # disconnected pieces multiply
        θ = [(1, 2, 3), (1, 2, 3)]
        x = contract_diagram(θ, Dict(i => o for i in 1:3); T = Q)
        two = contract_diagram([θ; [(4, 5, 6), (4, 5, 6)]], merge(Dict(i => o for i in 1:3), Dict(4 => q, 5 => q, 6 => q)); T = Q)
        @test two[:, :, 1, 1] == x .* only(contract_diagram(θ, Dict(i => q for i in 1:3); T = Q))
        # labels, selected channels
        full = contract_diagram(TETRAHEDRON, Dict(i => o for i in 1:6); T = Q)
        part = contract_diagram([(1, 2, 3) => 2, (1, 5, 6), (2, 6, 4) => 1, (3, 4, 5)], Dict(i => o for i in 1:6); T = Q)
        @test part == full[2, :, 1, :]
        @test contract_diagram([(:a, :b, :c) => 1, (:a, :b, :c) => 1], (a = q, b = qb, c = o); T = Q) isa SqrtRational
        @test size(contract_diagram(θ, Dict(1 => q, 2 => q, 3 => o))) == (0, 0)

        @test_throws ArgumentError contract_diagram(θ, Dict(1 => o, 2 => o))
        @test_throws ArgumentError contract_diagram([(1, 1, 1)], Dict(1 => o))
        @test_throws ArgumentError contract_diagram(θ, Dict(1 => o, 2 => o, 3 => r2(1)))
        @test_throws ArgumentError contract_diagram([(1, 2, 3) => 3, (1, 2, 3)], Dict(i => o for i in 1:3))
        @test_throws ArgumentError contract_diagram([(1, 2, 3)], Dict(i => o for i in 1:3); T = Q)
        @test_throws ArgumentError contract_diagram(θ, Dict(i => o for i in 1:3); T = P)
        @test_throws ArgumentError contract_diagram(θ, Dict(i => o for i in 1:3); method = :other)
    end

    # the moves of `small_legs.jl` against those with the vertices of `intertwiner`
    @testset "Recoupling of small legs" begin
        LK = LieKiwi
        legs(vs) = (seen = Set(); [LK._Leg[(x, x in seen || (push!(seen, x); false)) for x in v] for v in vs])
        evaluate(vs, irr, T, gauge, order = LK._vertex_order(legs(vs))) =
            LK._raw_diagram(legs(vs), [irr[i] for i in 1:length(irr)], T, gauge, order)
        all_edges(r, vs) = Dict(i => r for i in 1:(3 * length(vs) ÷ 2))
        h, v, t8 = r2(1 // 2), r2(1), Irrep(SU(3), 2, 2)
        spin7, vec7, adj7 = Irrep(SO(7), 0, 0, 1), Irrep(SO(7), 1, 0, 0), adjoint_irrep(SO(7))
        s4, r16 = Irrep(Sp(4), 1, 0), Irrep(Sp(4), 1, 1)
        s27 = Irrep(E_series(6), 1, 0, 0, 0, 0, 0)
        @test dimension(s27) == 27
        cases = [[(vs, all_edges(o, vs)) for vs in (TETRAHEDRON, PRISM, K33)];
            # complex and pseudoreal irreps
            (TETRAHEDRON, Dict(1 => o, 2 => o, 3 => o, 4 => q, 5 => qb, 6 => q));
            (TETRAHEDRON, Dict(1 => v, 2 => h, 3 => h, 4 => v, 5 => h, 6 => h));
            (TETRAHEDRON, Dict(1 => h, 2 => r2(3 // 2), 3 => v, 4 => h, 5 => r2(3 // 2), 6 => v));
            (PRISM, Dict(1 => q, 2 => q, 3 => q, 4 => qb, 5 => o, 6 => o, 7 => q, 8 => qb, 9 => qb));
            (K33, Dict(1 => h, 2 => h, 3 => v, 4 => h, 5 => v, 6 => h, 7 => v, 8 => h, 9 => h));
            [(vs, Dict(1 => q, 2 => Irrep(SU(3), 0, 0), 3 => o)) for vs in
                ([(1, 1, 2), (3, 3, 2)], [(2, 1, 1), (3, 2, 3)], [(1, 2, 1), (2, 3, 3)])];
            ([(1, 2, 3), (1, 2, 3)], Dict(i => s27 for i in 1:3));
            # multiplicities, also at the vertices of the trees only
            (TETRAHEDRON, all_edges(t8, TETRAHEDRON));
            (TETRAHEDRON, Dict(1 => t8, 2 => t8, 3 => t8, 4 => o, 5 => o, 6 => o));
            # roots of different lengths
            (TETRAHEDRON, all_edges(Irrep(G_series(2), 1, 0), TETRAHEDRON));
            (K33, all_edges(Irrep(G_series(2), 0, 1), K33));
            (TETRAHEDRON, Dict(1 => r16, 2 => r16, 3 => Irrep(Sp(4), 2, 0), 4 => s4, 5 => s4, 6 => Irrep(Sp(4), 2, 0)));
            (TETRAHEDRON, Dict(1 => spin7, 2 => spin7, 3 => adj7, 4 => vec7, 5 => spin7, 6 => spin7));
            (PRISM, all_edges(adj7, PRISM));
            (TETRAHEDRON, all_edges(adjoint_irrep(Sp(6)), TETRAHEDRON));
            (TETRAHEDRON, all_edges(Irrep(F_series(4), 0, 0, 0, 1), TETRAHEDRON))]
        for (vs, irr) in cases
            for T in (Q, P)
                @test evaluate(vs, irr, T, LK._LegGauge()) == evaluate(vs, irr, T, LK._RawGauge())
            end
            x, y = evaluate(vs, irr, Float64, LK._LegGauge()), evaluate(vs, irr, Q, LK._LegGauge())
            @test isapprox(x[1] .* sqrt.(x[2]), Float64.(y[1]) .* sqrt.(Float64.(y[2])); atol = 1e-13)
        end
        # the order of the vertices does not matter
        for (vs, irr) in ((K33, all_edges(o, K33)), (PRISM, all_edges(Irrep(G_series(2), 0, 1), PRISM)),
                          (TETRAHEDRON, all_edges(t8, TETRAHEDRON)))
            n = length(vs)
            results = [evaluate(vs, irr, P, LK._LegGauge(), order)
                       for order in (1:n, n:-1:1, [2:2:n; 1:2:n], circshift(1:n, 2)) .|> collect]
            @test !all(iszero, results[1][1]) || irr[1] != t8
            @test allequal(results)
        end

        # vertices and F-symbols without the modules of the large irreps
        for (a, b, c) in ((Irrep(SU(3), 3, 2), o, o), (Irrep(SU(3), 4, 1), q, t8), (Irrep(SO(7), 1, 1, 1), spin7, vec7),
                          (Irrep(G_series(2), 1, 1), Irrep(G_series(2), 0, 1), Irrep(G_series(2), 1, 0)),
                          (Irrep(Sp(4), 2, 2), r16, s4), (r2(5), v, h))
            n = 0
            for e in LK._channels(a, b), d in LK._channels(e, c), f in LK._channels(b, c)
                nsymbol(a, f, d) > 0 && (n += 1) <= 12 || continue
                @test LK._fsymbol_small_legs(a, b, c, d, e, f, P) == LK._fsymbol_overlap(a, b, c, d, e, f, :lowering, P)
            end
            e = last(LK._channels(a, b))
            for T in (Q, LK.Fp{2305843009213693921})
                X, Y = LK._raw_vertex(a, b, e, T), intertwiner(a, b, e; T)
                @test X.norms2 == Y.norms2 && X.pivots == Y.pivots
            end
        end

        # large legs lose digits in Float64: this is noticed
        j = r2(30)
        big_spin = Dict(i => j for i in 1:6)
        @test_throws LK._SmallLegsError evaluate(TETRAHEDRON, big_spin, Float64, LK._LegGauge())
        @test contract_diagram(TETRAHEDRON, big_spin) ≈ Float64.(contract_diagram(TETRAHEDRON, big_spin; T = Q))
        # a small prime, for which dimensions of intermediate irreps vanish
        F101 = LK.Fp{101}
        @test contract_diagram(TETRAHEDRON, all_edges(o, TETRAHEDRON); T = F101, normalized = false).value ==
              F101.(contract_diagram(TETRAHEDRON, all_edges(o, TETRAHEDRON); T = Q, normalized = false).value)
    end

    # cubic graphs in LCF notation: a cycle 1, …, n and the chords i — i + jumps[i]
    function lcf(jumps, n)
        chords = Dict{Tuple{Int, Int}, Int}()
        return map(0:(n - 1)) do i
            chord = get!(() -> n + length(chords) + 1, chords, minmax(i, mod(i + jumps[mod1(i + 1, length(jumps))], n)))
            (mod1(i, n), i + 1, chord)
        end
    end
    HEAWOOD, TUTTE_COXETER = lcf([5, -5], 14), lcf([-13, -9, 7, -7, 9, 13], 30)

    @testset "Order of the contraction" begin
        LK = LieKiwi
        function open_legs(vs, order)
            legs, n = LK._Leg[], 0
            for v in order
                LK._add_vertex!(legs, vs, v)
                n = max(n, length(legs))
            end
            @test isempty(legs)
            return n
        end
        for (graph, bound) in ((HEAWOOD, 7), (lcf([5, 7, -7, 7, -7, -5], 18), 8), (TUTTE_COXETER, 12))
            seen = Set{Int}()
            vs = [LK._Leg[(x, x in seen || (push!(seen, x); false)) for x in v] for v in graph]
            order, cost = LK._greedy_order(vs)
            # without the time limit, for slow machines
            better, bettercost = LK._anneal_order(vs, order, cost; time_limit = Inf)
            @test isperm(better) && bettercost <= cost
            @test bettercost ≈ (legs = LK._Leg[]; sum(v -> LK._add_vertex!(legs, vs, v), better))
            @test open_legs(vs, better) <= bound < open_legs(vs, order)
            @test LK._anneal_order(vs, order, cost; time_limit = Inf) == (better, bettercost)
            @test LK._anneal_order(vs, better, bettercost; sweeps = 1)[2] <= bettercost
        end
    end

    # Blocks that cancel are dropped in Float64 as well, and do not spread as round-off.  Without this
    # the peaks of these diagrams are about 1300 instead of 588, and 6300 instead of 3738.
    @testset "Round-off is dropped" begin
        LK = LieKiwi
        for (graph, r) in ((HEAWOOD, adjoint_irrep(F_series(4))),
                           (lcf([5, 7, -7, 7, -7, -5], 18), adjoint_irrep(G_series(2))))
            seen = Set{Int}()
            vs = [LK._Leg[(x, x in seen || (push!(seen, x); false)) for x in v] for v in graph]
            order = LK._vertex_order(vs)
            peaks = map((Float64, P)) do T
                peak = Ref(0)
                LK._raw_diagram(vs, fill(r, 3 * length(vs) ÷ 2), T, LK._LegGauge(), order;
                                observe = (state, _) -> (peak[] = max(peak[], length(state))))
                peak[]
            end
            @test peaks[1] == peaks[2] > 500
        end
        # not at the cost of small entries, compared with the largest
        block(x) = LK._Block{Float64}(Int[], [x])
        state = LK._TreeState{Float64}([1] => block(1.0), [2] => block(1e-12), [3] => block(1e-15), [4] => block(0.0))
        @test Set(keys(LK._drop_zeros!(state))) == Set([[1], [2]])
        @test isempty(LK._drop_zeros!(LK._TreeState{Float64}([1] => block(0.0))))
    end

    # The 56 of e₇ on a Hamiltonian cycle and the adjoint on the chords.  The values are for vertices
    # (Tᵃ)ᵢⱼ and roots of length² 2: these have norm² dim(56) C(56) = 56 · 57/2, those of
    # contract_diagram have norm 1.
    @testset "Large diagrams of e₇" begin
        s56, adj = Irrep(E_series(7), 0, 0, 0, 0, 0, 0, 1), adjoint_irrep(E_series(7))
        dimension(s56) == 56 || (s56 = Irrep(E_series(7), 0, 0, 0, 0, 0, 1, 0))
        @test dimension(s56) == 56
        irr(n) = Dict(i => i <= n ? s56 : adj for i in 1:(3n ÷ 2))
        norm2 = 56 * big(57) // 2
        heawood, tutte = big(26549756856) // 2^7, -big(20217290138890929) // 4096
        @test only(contract_diagram(HEAWOOD, irr(14); T = Q)) == SqrtRational(heawood / norm2^7)
        @test only(contract_diagram(HEAWOOD, irr(14))) ≈ Float64(heawood / norm2^7)
        @test only(contract_diagram(TUTTE_COXETER, irr(30))) ≈ Float64(tutte / norm2^15)
        mod = contract_diagram(TUTTE_COXETER, irr(30); T = P, normalized = false)
        @test only(mod.value)^2 * only(mod.scale2) == residue((tutte / norm2^15)^2)
    end

    @testset "Product algebras" begin
        G = ProductAlgebra(SU(3), SU(2), U1(:Y))
        U, Qd, D = G([1, 0], [0], 2 // 3), G([1, 0], [1], 1 // 6), G([0, 0], [1], 1 // 2)
        yuk = contract_diagram([(:u, :q, :d), (:u, :q, :d)], (u = U, q = conjugate(Qd), d = conjugate(D)); T = Q)
        @test abs(only(yuk)) == 1
        # wrong hypercharge: no invariant
        @test size(contract_diagram([(:u, :q, :d), (:u, :q, :d)], (u = U, q = conjugate(Qd), d = D))) == (0, 0)
        A(l) = G([1, 1], [l], 0)
        x = ninej(Qd, conjugate(Qd), A(2), conjugate(Qd), Qd, A(2), A(0), A(0), A(0); T = Q)
        c = ninej(q, qb, o, qb, q, o, o, o, o; T = Q)
        w = only(ninej(r2.((1 // 2, 1 // 2, 1, 1 // 2, 1 // 2, 1, 0, 0, 0))...; T = Q))
        @test x == c .* w
    end

    @testset "Vertex symmetry" begin
        parts(λ) = λ === nothing ? nothing : λ.parts
        # dense channels, and how they transform under exchanges of the legs
        function channels(a, b, c)
            types, U = symmetric_channels(a, b, c)
            t = threej(a, b, c)
            V = Float64.(U)
            @test V' * V ≈ I
            @test symmetric_channels(a, b, c; T = Float64).U ≈ V
            return parts.(types), [sum(V[μ, i] * t[:, :, :, μ] for μ in axes(V, 1)) for i in axes(V, 2)]
        end
        swap12(t) = permutedims(t, (2, 1, 3))
        swap23(t) = permutedims(t, (1, 3, 2))
        swap13(t) = permutedims(t, (3, 2, 1))

        G = ProductAlgebra(SU(3), SU(2))
        mixed = Irrep(Sp(4), 2, 1)
        for r in (o, q, r2(1), Irrep(SU(3), 2, 2), Irrep(G_series(2), 2, 0), Irrep(Sp(4), 2, 0), Irrep(SU(4), 1, 0, 1), mixed)
            types, ts = channels(r, r, r)
            # as many channels of type λ as singlets in the plethysm s_λ[r]
            for λ in ([3], [2, 1], [1, 1, 1])
                n = get(plethysm(r, SymmetricIrrep(λ)).components, Irrep(r.algebra, zeros(Int, lie_rank(r.algebra))), 0)
                @test count(==(λ), types) == n * (λ == [2, 1] ? 2 : 1)
            end
            i = 1
            while i <= length(ts)
                if types[i] == [2, 1]
                    v, w = ts[i], ts[i + 1]
                    @test swap12(v) ≈ v && swap12(w) ≈ -w
                    @test swap23(v) ≈ -v / 2 + sqrt(3) / 2 * w && swap23(w) ≈ sqrt(3) / 2 * v + w / 2
                    i += 2
                else
                    ε = types[i] == [3] ? 1 : -1
                    @test swap12(ts[i]) ≈ ε * ts[i] && swap23(ts[i]) ≈ ε * ts[i]
                    i += 1
                end
            end
        end
        @test count(==([2, 1]), parts.(symmetric_channels(mixed, mixed, mixed).types)) == 2
        # two equal legs, in any position
        a, r, rb = o, Irrep(SU(3), 2, 1), Irrep(SU(3), 1, 2)
        t8 = Irrep(SU(3), 2, 2)
        for (legs, swap) in (((o, o, t8), swap12), ((t8, o, o), swap23), ((o, t8, o), swap13),
                             ((t8, t8, o), swap12), ((o, t8, t8), swap23), ((t8, o, t8), swap13),
                             ((r2(1 // 2), r2(1), r2(1 // 2)), swap13), ((r2(1 // 2), r2(1 // 2), r2(0)), swap12))
            types, ts = channels(legs...)
            @test all(swap(t) ≈ (λ == [2] ? 1 : -1) * t for (λ, t) in zip(types, ts))
        end
        @test symmetric_channels(a, r, rb).types == fill(nothing, nsymbol(a, r, conjugate(rb)))
        @test symmetric_channels(a, r, rb).U == Matrix(I, 2, 2)
        # products: 8 ⊗ 3 of su(3) × su(2)
        @test parts.(symmetric_channels(ntuple(_ -> G([1, 1], [2]), 3)...).types) == [[3], [1, 1, 1]]

        # four structure constants: 1/(2 dim g) for every algebra; four d's of su(n)
        tetra(g, λ; T = Q, kw...) = contract_diagram([v => λ for v in TETRAHEDRON], Dict(i => adjoint_irrep(g) for i in 1:6); T, kw...)
        for g in (SU(2), SU(3), SU(4), SU(5), SO(7), SO(8), Sp(4), Sp(6), G_series(2), F_series(4))
            @test tetra(g, :antisymmetric) == 1 // (2 * dimension(g))
        end
        for n in 3:5
            @test tetra(SU(n), :symmetric) == (n^2 - 12) // (2 * (n^2 - 4) * (n^2 - 1))
        end
        # the whole array in the adapted basis; the number of f's must be even
        x = contract_diagram(TETRAHEDRON, Dict(i => o for i in 1:6); T = Q, channels = :symmetric)
        @test all(isodd(sum(Tuple(I))) == false || iszero(x[I]) for I in CartesianIndices(x))
        @test x[2, 2, 2, 2] == tetra(SU(3), :antisymmetric) == tetra(SU(3), Partition(1, 1, 1))
        U = Float64.(symmetric_channels(o, o, o).U)
        y = contract_diagram(TETRAHEDRON, Dict(i => o for i in 1:6))
        @test Float64.(x) ≈ [sum(U[J[1], I[1]] * U[J[2], I[2]] * U[J[3], I[3]] * U[J[4], I[4]] * y[J] for J in CartesianIndices(y))
                             for I in CartesianIndices(y)]
        @test contract_diagram(TETRAHEDRON, Dict(i => o for i in 1:6); channels = :symmetric) ≈ Float64.(x)
        # irreps with several channels of one type, and floating-point selection by type
        irr = Dict(1 => t8, 2 => t8, 3 => t8, 4 => o, 5 => o, 6 => o)
        @test contract_diagram(TETRAHEDRON, irr; channels = :symmetric) ≈
              Float64.(contract_diagram(TETRAHEDRON, irr; T = Q, channels = :symmetric))
        @test tetra(SU(3), :symmetric; T = Float64) ≈ -3 / 80
        @test tetra(SU(3), :symmetric; T = BigFloat) ≈ big(-3) / 80 rtol = 1e-60
        fl = contract_diagram(TETRAHEDRON, irr; channels = :symmetric, normalized = false)
        @test sqrt.(fl.scale2) .* fl.value ≈ contract_diagram(TETRAHEDRON, irr; channels = :symmetric)
        raw = contract_diagram(TETRAHEDRON, Dict(i => o for i in 1:6); T = Q, channels = :symmetric, normalized = false)
        mod = contract_diagram(TETRAHEDRON, Dict(i => o for i in 1:6); T = P, channels = :symmetric, normalized = false)
        @test mod.value == residue.(raw.value) && mod.scale2 == residue.(raw.scale2)

        θ = [(1, 2, 3), (1, 2, 3)]
        d8, d27 = Dict(i => o for i in 1:3), Dict(i => t8 for i in 1:3)
        @test contract_diagram([(1, 2, 3) => 2, (1, 2, 3)], d8; T = Q, channels = :symmetric)[1] == 0
        @test_throws ArgumentError contract_diagram([v => :symmetric for v in θ], d27; T = Q)          # two channels
        @test_throws ArgumentError contract_diagram([v => :antisymmetric for v in θ], Dict(i => q for i in 1:3) |> d -> merge(d, Dict(3 => o)); T = Q)
        @test_throws ArgumentError contract_diagram([v => :other for v in θ], d8; T = Q)
        @test_throws ArgumentError contract_diagram([v => :symmetric for v in θ], Dict(1 => q, 2 => qb, 3 => o); T = Q)
        @test_throws ArgumentError contract_diagram(θ, d8; channels = :other)
    end

    @testset "SqrtRational arithmetic" begin
        x, y = SqrtRational(-1, 1 // 2), SqrtRational(1, 9 // 4)
        @test x * x == SqrtRational(1 // 2) && x * y == SqrtRational(-1, 9 // 8) && x / x == SqrtRational(1)
        @test x^2 == SqrtRational(1 // 2) && x^3 == x * x * x && x^-1 == inv(x) && SqrtRational(0)^0 == one(SqrtRational)
        @test 2 * x == SqrtRational(-1, 2 // 1) && y / 3 == SqrtRational(1 // 2) && abs(x) == -x
        @test string(y) == "3/2" && string(x) == "-√(1/2)" && string(SqrtRational(-2)) == "-2"
        @test x * x == 1 // 2 && hash(x * x) == hash(1 // 2) && x != 1
        @test_throws DivideError inv(SqrtRational(0))
    end
end

end # module
