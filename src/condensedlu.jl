# Condensing inside the solver (CONDENSE = 1), as GEMPACK condenses a model, but on the numbers of each Newton step.
# Most unknowns are eliminated by substitution before the LU: an eliminated unknown is given by one equation (its
# pivot), and the eliminated ones depend on each other in no circle, so each is a linear function of the kept
# unknowns and substitution needs no factorization. Only the kept system S is factored (by the NJ_LU solver). The
# step is the full LU's: a step whose residual in J x = b says otherwise is solved again with the full LU (counted
# in `fallbacks`; CONDENSE_LOG = 1 prints the plan and each such step to stderr).
mutable struct CondensedLU
    J::SparseMatrixCSC{Float64,Int}
    order::Vector{Int}                    # the eliminated equations, each after the ones it depends on
    colof::Vector{Int}                    # the unknown an eliminated equation gives
    gone::BitVector                       # the eliminated unknowns
    ke::Vector{Int}                       # kept equations
    ky::Vector{Int}                       # kept unknowns
    ymap::Vector{Int}
    Jt::SparseMatrixCSC{Float64,Int}      # J by rows
    Zp::Vector{Vector{Int}}               # eliminated unknown j = d[j] + Zv[j] . x[Zp[j]], Zp[j] kept unknowns
    Zv::Vector{Vector{Float64}}
    K::Any                                # the LU of S
    full::Any                             # the LU of J, when this J could not be condensed
    fallbacks::Int
end
const PIVOT = 0.01                        # a pivot is at least this share of the largest entry of its equation, columns scaled to 1

# Which unknowns to eliminate, on the pattern and the sizes of the first Jacobian of a solve.
function condense_plan(J)
    N = size(J, 1); I, C, V = findnz(J); A = abs.(V)
    cmax = zeros(N); for (c, a) in zip(C, A); cmax[c] = max(cmax[c], a); end; A ./= max.(cmax[C], floatmin())
    rmax = zeros(N); for (i, a) in zip(I, A); rmax[i] = max(rmax[i], a); end
    ok = A .>= PIVOT .* rmax[I]; rowof, colof = matching(sparse(I[ok], C[ok], 1.0, N, N))
    # equation i depends on equation k when the unknown k gives occurs in i
    rows = rowvals(J); alive = colof .> 0; out = [Int[] for _ in 1:N]; inn = [Int[] for _ in 1:N]
    for j in 1:N; k = rowof[j]; k == 0 && continue; for t in nzrange(J, j); i = rows[t]; (i != k && alive[i]) && (push!(out[i], k); push!(inn[k], i)); end; end
    core = copy(alive)
    while true                            # set aside what is on no circle, then keep the busiest 2% of what is left; ponytail: greedy, a better cut keeps fewer
        od = [core[i] ? count(k -> core[k], out[i]) : 0 for i in 1:N]; nd = [core[i] ? count(k -> core[k], inn[i]) : 0 for i in 1:N]
        q = [i for i in 1:N if core[i] && (od[i] == 0 || nd[i] == 0)]
        while !isempty(q); i = pop!(q); core[i] || continue; core[i] = false
            for k in out[i]; core[k] && (nd[k] -= 1) == 0 && push!(q, k); end; for k in inn[i]; core[k] && (od[k] -= 1) == 0 && push!(q, k); end; end
        c = findall(core); isempty(c) && break
        w = partialsort!(c, 1:max(1, length(c) ÷ 50); by=i -> -od[i] * nd[i]); core[w] .= false; alive[w] .= false
    end
    deg = [alive[i] ? count(k -> alive[k], out[i]) : -1 for i in 1:N]; q = findall(==(0), deg); order = Int[]
    while !isempty(q); i = pop!(q); push!(order, i); for k in inn[i]; alive[k] && (deg[k] -= 1) == 0 && push!(q, k); end; end
    length(order) == count(alive) || error("condensing: the eliminated equations are in a circle")
    gone = falses(N); gone[colof[order]] .= true; ky = findall(.!gone); ymap = zeros(Int, N); ymap[ky] .= 1:length(ky)
    order, colof, gone, findall(.!alive), ky, ymap
end

function condensed_lu(J)
    t = time(); F = CondensedLU(J, condense_plan(J)..., J, Vector{Int}[], Vector{Float64}[], nothing, nothing, 0)
    get(ENV, "CONDENSE_LOG", "0") == "1" && println(stderr, "condensing: $(size(J, 1)) unknowns, $(length(F.ky)) kept, plan $(round(time() - t, digits=2)) s")
    condense!(F, J)
end

function condense!(F::CondensedLU, J)     # the numbers: every eliminated unknown as a combination of kept ones, then S and its LU
    N = size(J, 1); F.J = J; F.full = nothing; Jt = F.Jt = sparse(transpose(J)); rv, nz = rowvals(Jt), nonzeros(Jt)
    gone, Zp, Zv = F.gone, [Int[] for _ in 1:N], [Float64[] for _ in 1:N]; F.Zp, F.Zv = Zp, Zv
    w = zeros(N); seen = falses(N); idx = Int[]; good = true
    function row!(i, skip)                # equation i over the kept unknowns, in w[idx]; returns the pivot
        piv = 0.0; empty!(idx)
        for t in nzrange(Jt, i); j, v = rv[t], nz[t]
            if j == skip; piv = v
            elseif gone[j]; for (p, u) in zip(Zp[j], Zv[j]); seen[p] || (seen[p] = true; push!(idx, p)); w[p] += v * u; end
            else seen[j] || (seen[j] = true; push!(idx, j)); w[j] += v; end
        end
        piv
    end
    clear() = for p in idx; w[p] = 0.0; seen[p] = false; end
    for i in F.order; j = F.colof[i]; piv = row!(i, j); good &= isfinite(piv) && piv != 0
        Zp[j] = copy(idx); Zv[j] = [-w[p] / piv for p in idx]; clear(); end
    I, C, V = Int[], Int[], Float64[]
    for (r, i) in enumerate(F.ke); row!(i, 0); for p in idx; push!(I, r); push!(C, F.ymap[p]); push!(V, w[p]); end; clear(); end
    S = sparse(I, C, V, length(F.ke), length(F.ky))        # the same pattern at every step: stored zeros stay
    good && (F.K = F.K === nothing ? baselu(S) : relu!(F.K, S))
    good && issuccess(F.K) || tofull!(F)
    F
end
tofull!(F) = (F.fallbacks += 1; F.full = baselu(F.J); get(ENV, "CONDENSE_LOG", "0") == "1" && println(stderr, "condensing: full LU for this step"); F)
LinearAlgebra.issuccess(F::CondensedLU) = F.full === nothing ? issuccess(F.K) : issuccess(F.full)

function Base.:\(F::CondensedLU, b::AbstractVector)
    F.full === nothing || return F.full \ b
    rv, nz, gone = rowvals(F.Jt), nonzeros(F.Jt), F.gone; x = zeros(length(b))
    part(i) = (c = 0.0; for t in nzrange(F.Jt, i); gone[rv[t]] && (c += nz[t] * x[rv[t]]); end; c)   # the eliminated unknowns' share of equation i
    for i in F.order; j = F.colof[i]; x[j] = 0.0; x[j] = (b[i] - part(i)) / F.Jt[j, i]; end
    y = F.K \ [b[i] - part(i) for i in F.ke]
    x[F.ky] = y; for j in findall(gone); x[j] += dot(F.Zv[j], view(x, F.Zp[j])); end
    # the check: x must solve J x = b as the full LU would
    norm(F.J * x - b, Inf) <= 1e-10 * (opnorm(F.J, Inf) * norm(x, Inf) + norm(b, Inf)) && return x
    tofull!(F); issuccess(F.full) ? F.full \ b : fill(NaN, length(b))
end
LinearAlgebra.ldiv!(F::CondensedLU, b::StridedVector{Float64}) = copyto!(b, F \ b)
LinearAlgebra.adjoint(::CondensedLU) = error("condensing needs a fresh LU every step: set ALWAYS_LU=1")
