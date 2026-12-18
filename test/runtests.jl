using NewtonJuMP, JuMP, Test

@testset "NewtonJuMP" begin
    m = Model(NewtonJuMP.Optimizer)
    @variable(m, x >= 0, start = 1)
    @variable(m, y, start = 2)
    @variable(m, p)
    fix(p, 3.0)
    @constraint(m, c, x^2 + y == p)
    @constraint(m, log(x) == log(y))
    optimize!(m)                                 # x = y, x² + x = 3
    @test termination_status(m) == MOI.LOCALLY_SOLVED && primal_status(m) == MOI.FEASIBLE_POINT
    v = value(x)
    @test isapprox(v, (sqrt(13) - 1) / 2; atol=1e-8) && isapprox(value(y), v; atol=1e-8)
    k = unsafe_backend(m).kept                   # what the solve built from the equations
    mo = unsafe_backend(m).model                 # the solver's copy of the model
    fix(p, 6.0)                                  # a new parameter, from the last solution: x = y = 2
    @test MOI.get(unsafe_backend(m), MOI.ResultCount()) == 0 && MOI.get(unsafe_backend(m), MOI.TerminationStatus()) == MOI.OPTIMIZE_NOT_CALLED
    set_start_value.([x, y], v)
    optimize!(m)
    @test isapprox(value(x), 2; atol=1e-8) && barrier_iterations(m) > 0 && solve_time(m) >= 0
    @test unsafe_backend(m).kept === k           # a repeat solve: reused
    @test unsafe_backend(m).model === mo         # and not copied in again: the new values were written in place
    set_normalized_coefficient(c, y, 2.0)        # an equation changes, its sparsity does not: x² + 2x = 6, nothing reused
    optimize!(m)
    @test isapprox(value(x), sqrt(7) - 1; atol=1e-8) && unsafe_backend(m).kept !== k
    @test unsafe_backend(m).model !== mo         # copied in again
    unfix(p); fix(y, 1.5)                        # another closure, same equations: x = y, p = x² + 2y, nothing reused
    optimize!(m)
    @test isapprox(value(p), 5.25; atol=1e-8)
    f(a, b) = (MOI.ScalarNonlinearFunction(:log, Any[MOI.ScalarNonlinearFunction(:+, Any[index(x), a])]), MOI.EqualTo(b))
    @test NewtonJuMP.same(f(1.0, 0.0), f(1.0, 0.0)) && !NewtonJuMP.same(f(1.0, 0.0), f(2.0, 0.0)) && !NewtonJuMP.same(f(1.0, 0.0), f(1.0, 1.0))
    @constraint(m, x + y == 1)                   # three equations, two unknowns
    optimize!(m)
    @test termination_status(m) == MOI.INVALID_MODEL

    # Continuation. Two sectors with CES technology, labour that moves between them and equal
    # budget shares: X = A, L = 1, q = A[2] / A[1]. Productivity of sector 1 goes from 1 to 50.
    s = Model(NewtonJuMP.Optimizer)
    ρ = (0.7 - 1) / 0.7
    @variable(s, X[1:2] >= 0, start = 1)
    @variable(s, L[1:2] >= 0, start = 1)
    @variable(s, q >= 0, start = 1)
    @variable(s, A[1:2])
    fix.(A, [50.0, 1.0])
    @constraint(s, [i = 1:2], X[i] == A[i] * (0.5 * L[i]^ρ + 0.5)^(1 / ρ))
    @constraint(s, L[1] + L[2] == 2)
    @constraint(s, q * A[1]^ρ * (X[1] / L[1])^(1 - ρ) == A[2]^ρ * (X[2] / L[2])^(1 - ρ))
    @constraint(s, q * X[1] == X[2])
    set_attribute(s, "continuation_steps", 4)
    optimize!(s)                                 # nothing solved before: one solve from the start values (the solution at A = 1), and it fails
    n = barrier_iterations(s)
    @test termination_status(s) in (MOI.SLOW_PROGRESS, MOI.NUMERICAL_ERROR, MOI.ITERATION_LIMIT) &&
          primal_status(s) != MOI.FEASIBLE_POINT && !occursin("continuation", raw_status(s))
    fix(A[1], 1.0)
    optimize!(s)                                 # the benchmark, which is remembered
    fix(A[1], 50.0)
    optimize!(s)                                 # the same shock, in 4 steps from the benchmark
    @test termination_status(s) == MOI.LOCALLY_SOLVED && occursin("continuation in 4 steps", raw_status(s)) &&
          isapprox(value.([X; L; q]), [50, 1, 1, 1, 0.02]; atol=1e-5)
    fix(A[1], -1.0)
    optimize!(s)                                 # no solution from A = 0 on: the path stops short
    @test termination_status(s) == MOI.NUMERICAL_ERROR && primal_status(s) != MOI.FEASIBLE_POINT &&
          occursin("continuation stopped", raw_status(s)) && value(A[1]) == -1
    fix(A[1], 1.0)
    optimize!(s)                                 # in 4 steps from A = 50: the failure did not replace what is remembered
    @test occursin("continuation in 4 steps", raw_status(s)) && isapprox(value(X[1]), 1; atol=1e-5)
    set_attribute(s, "continuation_steps", 1)
    fix(A[1], 50.0)
    optimize!(s)                                 # the whole shock fails as it did first; halved from the benchmark until the steps solve
    @test termination_status(s) == MOI.LOCALLY_SOLVED && occursin("continuation", raw_status(s)) &&
          barrier_iterations(s) > n && isapprox(value(q), 0.02; atol=1e-5)
    set_attribute(s, "continuation_steps", 2.5)
    @test_throws ArgumentError optimize!(s)

    # a solve that fails names equations and variables in raw_status
    names(s, what) = (d = match(Regex(what * " ([^;]*)"), s); d === nothing ? String[] : sort(split(d[1], ", ")))
    m = Model(NewtonJuMP.Optimizer)
    @variable(m, price, start = 1)
    @variable(m, quantity, start = 2)
    @constraint(m, supply, price + quantity == 1)
    @constraint(m, again, price + quantity == 1)                # an equation written twice: full structural rank
    optimize!(m)
    s = raw_status(m)
    @test termination_status(m) == MOI.NUMERICAL_ERROR && startswith(s, "singular Jacobian at iteration 0")
    @test names(s, "dependent equations") == ["again", "supply"] && names(s, "undetermined variables") == ["price", "quantity"]
    @test names(s, "largest residuals:") == ["again = 2.0e+00", "supply = 2.0e+00"]

    m = Model(NewtonJuMP.Optimizer)                         # two equations in price alone, idle in none: structural rank 1 of 2
    @variable(m, price, start = 1)
    @variable(m, idle, start = 1)
    @constraint(m, supply, price == 2)
    @constraint(m, alone, 2price == 1)
    optimize!(m)
    s = raw_status(m)
    @test occursin("structural rank 1 of 2", s) && names(s, "unmatched variables") == ["idle"] && names(s, "unmatched equations") ⊆ ["alone", "supply"]
    @test names(s, "dependent equations") == ["alone", "supply"] && names(s, "undetermined variables") == ["idle"]

    m = Model(NewtonJuMP.Optimizer)                         # hours = wage + rent with another right-hand side: the pivot is zero or tiny
    @variable(m, v[1:5], start = 1)
    @constraint(m, wage, 2v[1] + v[2] + 3v[5] == 1)
    @constraint(m, land, v[1] + 4v[2] + v[3] == 2)
    @constraint(m, rent, 3v[2] + v[3] + 2v[4] == 3)
    @constraint(m, sea, v[1] + v[3] + 7v[4] == 4)
    @constraint(m, hours, 2v[1] + 4v[2] + v[3] + 2v[4] + 3v[5] == 5)
    optimize!(m)
    @test termination_status(m) != MOI.LOCALLY_SOLVED && names(raw_status(m), "dependent equations") == ["hours", "rent", "wage"]

    m = Model(NewtonJuMP.Optimizer)                         # capital ends below its lower bound and labor above its upper bound
    @variable(m, capital >= 2, start = 3)
    @variable(m, labor <= 5, start = 0)
    @variable(m, 0 <= share <= 1, start = 0.5)
    @constraint(m, kfix, capital == 1)
    @constraint(m, lfix, labor == 7)
    @constraint(m, sfix, share^2 == 0.04)
    optimize!(m)
    s = raw_status(m)
    @test termination_status(m) == MOI.LOCALLY_INFEASIBLE && occursin("on 2 variables", s) && !occursin("share", s)
    @test occursin(r"capital = \S+ < lower bound 2\.0", s) && occursin(r"labor = \S+ > upper bound 5\.0", s)
    set_attribute(m, "max_iter", 3)              # stopped while the lower bound of capital holds the steps
    optimize!(m)
    s = raw_status(m)
    @test termination_status(m) == MOI.ITERATION_LIMIT && occursin(r"largest residuals: kfix = \S+, sfix = \S+, lfix = 0\.0e\+00", s)
    @test occursin("lower bound of capital for 3 consecutive iterations", s)
end

@testset "Independent bound step sizes" begin
    model = Model(NewtonJuMP.Optimizer)
    set_attribute(model, "max_iter", 1)
    @variable(model, x >= 2, start = 4)
    @variable(model, y, start = 0)
    @constraint(model, x == 1)
    @constraint(model, y == 7)
    optimize!(model)
    @test termination_status(model) == MOI.ITERATION_LIMIT
    @test value(x) ≈ 2.2
    @test value(y) ≈ 7.0
end

@testset "Step size ratio cap" begin
    model = Model(NewtonJuMP.Optimizer)
    set_attribute(model, "max_iter", 1)
    @variable(model, x >= 2, start = 4)
    @variable(model, y, start = 0)
    @constraint(model, x == -16)
    @constraint(model, y == 10)
    optimize!(model)
    @test termination_status(model) == MOI.ITERATION_LIMIT
    @test value(x) ≈ 2.2
    @test value(y) ≈ 4.5
end

@testset "Broyden preconditioner" begin
    J = [4.0 1.0; 2.0 3.0]
    P = NewtonJuMP.BroydenPreconditioner(NewtonJuMP.lu(NewtonJuMP.sparse(J)))
    H = inv(J)
    for (step, change) in (([1.0, 2.0], [2.0, 3.0]), ([2.0, -1.0], [3.0, 1.0]))
        image = H * change
        H += (step - image) * (step' * H) / (step' * image)
        NewtonJuMP.update_broyden!(P, step, change)
        @test NewtonJuMP.ldiv!(P, copy(change)) ≈ step
        @test NewtonJuMP.ldiv!(P, [1.0, 1.0]) ≈ H * [1.0, 1.0]
    end
    NewtonJuMP.update_broyden!(P, [0.0, 0.0], [1.0, 1.0])
    @test length(P.updates) == 2
end

@testset "Singular Jacobian under GMRES" begin
    model = Model(NewtonJuMP.Optimizer)                 # atan from 2 overshoots until its slope is 0: GMRES meets a singular Jacobian
    @variable(model, x, start = 2.0)
    @constraint(model, atan(x) == 0)
    optimize!(model)
    @test termination_status(model) == MOI.NUMERICAL_ERROR
end

@testset "Time limit" begin
    model = Model(NewtonJuMP.Optimizer)
    set_time_limit_sec(model, 5)
    @test time_limit_sec(model) == 5.0 && get_attribute(model, "max_wall_time") == 5.0
    set_time_limit_sec(model, nothing)
    @test time_limit_sec(model) === nothing
end

@testset "Condensing" begin
    n = 300; J = NewtonJuMP.sprandn(n, n, 0.01) + 10 * NewtonJuMP.I; b = randn(n)
    F = NewtonJuMP.condensed_lu(J)
    @test 0 < length(F.ky) < n && F.fallbacks == 0                    # some unknowns eliminated, some kept
    @test F \ b ≈ J \ b
    J2 = copy(J); J2.nzval .*= 1 .+ rand(length(J2.nzval))            # the next step: same pattern, new numbers
    @test NewtonJuMP.condense!(F, J2) \ b ≈ J2 \ b && F.fallbacks == 0
    for c in ("0", "1")                                               # an equation written twice: reported, not solved through
        withenv("CONDENSE" => c) do
            m = Model(NewtonJuMP.Optimizer); set_silent(m)
            @variable(m, x[1:20] >= 0, start = 1); @variable(m, p); fix(p, 3.0)
            @constraint(m, [k in 1:2], x[1]^2 + x[20] == p); @constraint(m, [i in 2:19], log(x[i]) == log(x[i-1]) + 0.01 * i)
            optimize!(m); @test termination_status(m) == MOI.NUMERICAL_ERROR
        end
    end
    sol = map(("0", "1")) do c
        withenv("CONDENSE" => c) do
            m = Model(NewtonJuMP.Optimizer); set_silent(m)
            @variable(m, x[1:20] >= 0, start = 1); @variable(m, p); fix(p, 3.0)
            @constraint(m, x[1]^2 + x[20] == p); @constraint(m, [i in 2:20], log(x[i]) == log(x[i-1]) + 0.01 * i)
            optimize!(m); @test termination_status(m) == MOI.LOCALLY_SOLVED
            value.(x)
        end
    end
    @test sol[1] ≈ sol[2] rtol = 1e-10
end
