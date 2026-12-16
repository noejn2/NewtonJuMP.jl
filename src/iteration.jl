struct BroydenPreconditioner{F}
    factor::F
    updates::Vector{Tuple{Vector{Float64},Vector{Float64}}}
end

BroydenPreconditioner(factor) = BroydenPreconditioner(factor, Tuple{Vector{Float64},Vector{Float64}}[])

function LinearAlgebra.ldiv!(P::BroydenPreconditioner, b::AbstractVector)
    weights = [dot(v, b) for (_, v) in P.updates]
    ldiv!(P.factor, b)
    for (weight, (u, _)) in zip(weights, P.updates)
        axpy!(weight, u, b)
    end
    return b
end

function update_broyden!(P, step, residual_change)
    image = ldiv!(P, copy(residual_change))
    denominator = dot(step, image)
    scale = norm(step) * norm(image)
    isfinite(denominator) && abs(denominator) > sqrt(eps(Float64)) * scale || return
    # H_new = H + (step - H * residual_change) * (step' * H) / denominator.
    right = adjoint(P.factor) \ step
    for (u, v) in P.updates
        axpy!(dot(u, step), v, right)
    end
    left = (step .- image) ./ denominator
    all(isfinite, left) && all(isfinite, right) || return
    push!(P.updates, (left, right))
    return
end

function newton(o, t0, kept, vars, x, U, lo, hi, resid, jac)   # one Newton solve from x, which is left at the last iterate
    m = o.model
    y, ylo, yhi = x[U], lo[U], hi[U]
    name(j) = (s = MOI.get(m, MOI.VariableName(), vars[U[j]]); isempty(s) ? "variable $(U[j])" : s)
    eqname(i) = (s = MOI.get(m, MOI.ConstraintName(), kept.eqs[i]); isempty(s) ? "equation $i" : s)
    maxit, wall = get(o.options, "max_iter", 60), get(o.options, "max_wall_time", Inf)
    it, res = 0, NaN
    gmres_iteration_limit = parse(Int, get(ENV, "GMRES_LIMIT", "500"))
    refresh_lu = true
    preconditioner = nothing
    pending_update = nothing
    retry_with_lu = false
    iteration_start = time_ns()
    gmres_iterations = nothing
    α = ones(length(y))
    caps = Int[]                          # per iteration, the variable whose lower bound capped the step (0: none)
    out(status, raw) = (x[U] .= y; merge!(o.x, Dict(zip(vars, x))); (status, raw, it))
    why(r) = largest(r, caps, eqname, name)
    singular(K) = dependent(isumf(K) ? K : lu(kept.J; check=false), kept.J, eqname, name)

    while true
        if !retry_with_lu
            iteration_start = time_ns()
            gmres_iterations = nothing
        end
        x[U] .= y
        r = resid(x)
        res = maximum(abs, r)
        isfinite(res) || return out(MOI.NUMERICAL_ERROR, "the equations cannot be evaluated at iteration $it" *
            (all(isnan, r) ? "" : ": not finite in " * some(findall(!isfinite, r), eqname)))
        res < 1e-7 && break
        it == maxit && return out(MOI.ITERATION_LIMIT, @sprintf("no convergence in %d iterations, max|residual| %.1e", it, res) * why(r))
        time() - t0 > wall && return out(MOI.TIME_LIMIT, @sprintf("wall time reached, max|residual| %.1e", res) * why(r))
        J = jac(x)
        K = kept.K
        attempted_gmres = !refresh_lu && get(ENV, "ALWAYS_LU", "1") == "0"
        used_gmres = false
        if attempted_gmres && !retry_with_lu
            if pending_update !== nothing
                previous_y, previous_residual = pending_update
                update_broyden!(preconditioner, y - previous_y, r - previous_residual)
                pending_update = nothing
            end
            z, history = try
                gmres(J, r; Pl=preconditioner, reltol=1e-10, maxiter=gmres_iteration_limit, log=true)
            catch e                       # a singular Jacobian: take this step with LU, which reports it
                e isa Union{SingularException, LinearAlgebra.LAPACKException} || rethrow()   # LAPACKException on Julia 1.10
                fill(NaN, length(r)), nothing
            end
            gmres_iterations = history === nothing ? nothing : niters(history)
            used_gmres = all(isfinite, z)
        end
        if used_gmres
            dy = -z
        else
            K = kept.K === nothing ? (kept.K = newlu(J)) : relu!(kept.K, J)
            issuccess(K) || return out(MOI.NUMERICAL_ERROR, "singular Jacobian at iteration $it" * singular(K) * why(r))
            # Size UMFPACK's next initial allocation from the last factorization.
            isumf(K) && (K.control[SparseArrays.UMFPACK.JL_UMFPACK_ALLOC_INIT] = -1.2 * K.info[SparseArrays.LibSuiteSparse.UMFPACK_VARIABLE_PEAK + 1])
            dy = -(K \ r)
            preconditioner = BroydenPreconditioner(K)
            pending_update = nothing
        end
        all(isfinite, dy) || return out(MOI.NUMERICAL_ERROR, "Newton step not finite at iteration $it" * singular(K) * why(r))
        sc = max.(abs.(y), 1.0)
        nd = norm(dy ./ sc)
        nd < 1e-10 && res < 1e-5 && break         # the residual is at its floating-point floor
        reference = used_gmres ? norm((K \ r) ./ sc) : nd
        fill!(α, 1.0)
        for j in eachindex(y)
            distance = y[j] - ylo[j]
            if isfinite(ylo[j]) && distance > 1e-6 && dy[j] < -0.9 * distance
                α[j] = 0.9 * distance / -dy[j]
            end
        end
        α_min, tightest = findmin(α)
        α .= min.(α, 5 * α_min)
        held = α_min < 1 ? tightest : 0
        damping = 1.0
        accepted = α_min == 1
        while !accepted
            x[U] .= y .+ damping .* α .* dy
            rt = resid(x)
            if all(isfinite, rt) #&& norm((K \ rt) ./ sc) <= (1 - damping * α_min / 4) * reference
                accepted = true
                break
            end
            damping /= 1.1
            damping < 1e-8 && break
        end
        if !accepted && used_gmres
            retry_with_lu = true
            continue
        end
        push!(caps, held)
        accepted || return out(MOI.SLOW_PROGRESS, @sprintf("no acceptable step at iteration %d, max|residual| %.1e", it, res) * singular(K) * why(r))
        refresh_lu = used_gmres && gmres_iterations >= gmres_iteration_limit
        retry_with_lu = false
        method = used_gmres ? "GMRES" : attempted_gmres ? "LU fallback" : "LU"
        gmres_report = gmres_iterations === nothing ? "" : "  GMRES iterations $gmres_iterations"
        # Use the next iteration's residual evaluation to complete the secant pair.
        pending_update = used_gmres && !refresh_lu ? (copy(y), r) : nothing
        y .+= damping .* α .* dy
        iteration_seconds = (time_ns() - iteration_start) / 1e9
        say(o, @sprintf("    iteration %2d  max|residual| %.2e  step %.2e  min α %.3g%s  time %.3g s  %s%s",
            it, res, nd, damping * α_min, held > 0 ? "  held by $(name(held))" : "", iteration_seconds, method, gmres_report))
        it += 1
    end
    bad = findall(j -> y[j] < ylo[j] - 1e-6 || y[j] > yhi[j] + 1e-6, eachindex(y))
    isempty(bad) || return out(MOI.LOCALLY_INFEASIBLE, "solution outside the bounds on $(length(bad)) variables: " *
        some(bad, j -> y[j] < ylo[j] ? "$(name(j)) = $(y[j]) < lower bound $(ylo[j])" : "$(name(j)) = $(y[j]) > upper bound $(yhi[j])", 20))
    return out(MOI.LOCALLY_SOLVED, @sprintf("converged, max|residual| %.1e", res))
end
