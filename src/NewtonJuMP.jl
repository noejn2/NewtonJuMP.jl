# Newton solver for square JuMP models (as many equations as free variables, no objective, no
# inequalities): a drop-in for Ipopt, Model(NewtonJuMP.Optimizer) or set_optimizer(model, NewtonJuMP.Optimizer).
#
# Residuals and the sparse Jacobian come from MOI's automatic differentiation.
# Every step is a fresh sparse LU (MUMPS, AMF ordering), which reuses the symbolic analysis.
# With ALWAYS_LU = 0 (the default up to 0.2) only the first step uses LU; later steps use GMRES
# (reltol 1e-10, 500 inner iterations), preconditioned by that LU with a Broyden update after each
# step. Reaching the GMRES limit makes the next step a fresh LU; a step is redone with a fresh LU
# when GMRES gives a direction that is not finite or no shortened step can be evaluated.
#
# A step that no lower bound caps is taken in full. A variable keeps at least 10% of its distance
# to its lower bound in one step, and the other variables' steps are cut to at most 5 times the
# shortest one. A capped step is shortened by 1.1 until the equations can be evaluated. The
# residual norm is not used to accept a step: it is a poor guide when the equations span 1e-6 to
# 1e6 in scale.
# Fixed variables are parameters. Bounds are not part of the system: a solution outside the
# bounds is reported as LOCALLY_INFEASIBLE.
#
# A repeat solve has the variables, the equations and the fixed and bounded variables of the last
# one: only the values of the fixed variables and of the bounds, and the start values, are new. It
# keeps the evaluator, the pattern of the Jacobian and the symbolic analysis of its LU. JuMP writes
# those new values into the solver's model in place. After any other change it copies the model in
# again, and the copy is compared with the last one to tell a repeat solve.
#
# Continuation: the fixed values are the shock. The solution of the last solve that converged is
# remembered through the repeat solves. When the fixed values have moved since,
# "continuation_steps" k > 1 moves them from the old values to the new in k equal steps, one
# Newton solve per step, the first from the remembered solution and each next one from the
# solution before. A step that ends in SLOW_PROGRESS, NUMERICAL_ERROR or ITERATION_LIMIT (at
# k = 1 the whole shock, solved from the start values) is tried again from the last solution on
# the path at half its length, down to 1/64 of the shock; a halved step is not lengthened again.
# The log has a line per step and the iterations of all solves are counted.
#
# A solve that fails says why in raw_status, by the JuMP names: the five equations with the largest
# residuals, the variable whose lower bound held the last steps, the variables outside their bounds
# (twenty at most). For a singular Jacobian: the equations and variables that a maximum matching of
# its pattern leaves out (structural rank), then the linearly dependent equations and the variables
# they leave undetermined, from the null vectors of the LU factors (an equation written twice has
# full structural rank), five at most of each. The same when no step is found and a pivot is under
# 1e-10 of the largest.
#
# Options: "max_iter" (per Newton solve, default 60), "max_wall_time" (s, for the whole call), "continuation_steps" (default 1). Other options
# are accepted and ignored.
#
# Linear solver, by environment variable: NJ_LU = mumps (default) | umfpack | pardiso. MUMPS_ORD sets the MUMPS
# ordering (2 AMF, the default; 7 automatic); PARDISO (Intel MKL, x86 only) uses MKL_NUM_THREADS cores. ALWAYS_LU = 1
# (default) refactors at every step; 0 tries GMRES first. Measured on GTAP models up to 16 x 24, MUMPS with AMF and
# a fresh LU every step beat UMFPACK with GMRES reuse by up to 6 times and zero-Hessian Ipopt in every case.
# CONDENSE = 1 (default since 0.5) eliminates most unknowns by substitution before each LU and factors only the rest
# (condensedlu.jl); the Newton step is the same. CONDENSE = 0 factors the whole Jacobian, as does ALWAYS_LU = 0.
#
# Test: julia --project -e "using Pkg; Pkg.test()"
#
# Files: MOI_wrapper.jl (the Optimizer, what JuMP calls, repeat-solve detection), solve.jl (the model
# read into a system, continuation), iteration.jl (one Newton solve), diagnostics.jl (why a solve failed),
# mumpslu.jl, pardisolu.jl (the linear solvers), condensedlu.jl (condensing before the LU).
module NewtonJuMP

using MathOptInterface, SparseArrays, LinearAlgebra, Printf
using IterativeSolvers: gmres, niters
const MOI = MathOptInterface
const MOIU = MOI.Utilities

include("mumpslu.jl")
include("condensedlu.jl")
include("pardisolu.jl")
include("MOI_wrapper.jl")
include("solve.jl")
include("iteration.jl")
include("diagnostics.jl")

# Compiled at install, so the first solve of a session does not pay for it: what JuMP calls, on a
# two-equation model (log x = log y, x^2 + y = p), and a repeat solve with a new p. Compiled code
# depends on types, not sizes: it serves a model of any size. MUMPS, without and with condensing, and PARDISO likewise where MKL is available.
using PrecompileTools: @setup_workload, @compile_workload
@setup_workload begin
    nl(h, a...) = MOI.ScalarNonlinearFunction(h, Any[a...])
    @compile_workload begin
        src = MOIU.UniversalFallback(MOIU.Model{Float64}())
        x, y, p = MOI.add_variables(src, 3)
        MOI.add_constraint(src, x, MOI.GreaterThan(0.0))
        p_fix = MOI.add_constraint(src, p, MOI.EqualTo(3.0))
        MOI.add_constraint(src, nl(:-, nl(:+, nl(:^, x, 2), y), p), MOI.EqualTo(0.0))
        MOI.add_constraint(src, nl(:-, nl(:log, x), nl(:log, y)), MOI.EqualTo(0.0))
        MOI.set.(src, MOI.VariablePrimalStart(), [x, y], [1.0, 2.0])
        o = MOIU.CachingOptimizer(src, Optimizer())
        MOI.set(o, MOI.Silent(), true)
        MOI.optimize!(o)
        MOI.get(o, MOI.TerminationStatus()); MOI.get(o, MOI.VariablePrimal(), [x, y])
        MOI.set(o, MOI.ConstraintSet(), p_fix, MOI.EqualTo(6.0))
        MOI.optimize!(o)
        MOI.get(o, MOI.VariablePrimal(), x)
        withenv("CONDENSE" => "0") do
            c = MOIU.CachingOptimizer(src, Optimizer()); MOI.set(c, MOI.Silent(), true); MOI.optimize!(c)
        end
        if MKL_jll.is_available()   # PARDISO only where MKL ships (x86_64 Linux and Windows); skipped elsewhere
            for c in ("0", "1")
                withenv("NJ_LU" => "pardiso", "CONDENSE" => c) do
                    q = MOIU.CachingOptimizer(src, Optimizer()); MOI.set(q, MOI.Silent(), true); MOI.optimize!(q)
                end
            end
        end
    end
end

end
