# NewtonJuMP.jl

Newton solver for square JuMP models (as many equations as free variables, no objective,
no inequalities).

Residuals and the sparse Jacobian come from automatic differentiation. Each Newton step is a
sparse LU (MUMPS with AMF ordering).

## Affiliation

This is a third-party package, maintained by Noé J Nava and Maros Ivanic. It is not a project
of the JuMP developers.

## Install

```julia
using Pkg
Pkg.add("NewtonJuMP")
```

Julia 1.10 or later, JuMP 1.30 or later.

## Use

```julia
using JuMP, NewtonJuMP

model = Model(NewtonJuMP.Optimizer)           # or set_optimizer(model, NewtonJuMP.Optimizer)

@variable(model, A); fix(A, 100.0)        # a fixed variable is a parameter, not an unknown
@variable(model, p >= 0, start = 3.0)     # unknowns: give start values (the default is 0)
@variable(model, q >= 0, start = 50.0)
@constraint(model, demand, q == A * p^(-0.5))
@constraint(model, supply, q == 100 * p^1.5)

optimize!(model)
termination_status(model)                 # LOCALLY_SOLVED, with p = 1 and q = 100

p0, q0 = value(p), value(q)               # read the values before you change the model
fix(A, 120.0)                             # a shock: move the parameter and solve again
set_start_value(p, p0)
set_start_value(q, q0)
optimize!(model)                          # p = 1.2^(1/2)
```

## The model

- Equations are `==` constraints: affine, quadratic or nonlinear. There is no objective.
- The model is square: one equation per free variable. If it is not, the solve ends in
  `INVALID_MODEL`.
- A fixed variable is a parameter. Change it with `fix` and solve again.
- Bounds are not part of the system. A lower bound limits its own variable's step. A variable keeps at least 10%
  of its distance to it in one step. Both bounds are checked after convergence, and a solution
  outside them is `LOCALLY_INFEASIBLE`.
- Start values matter: Newton converges from a nearby point. A variable without one starts at 0.

## Options

| Option                   | Default | Meaning                                                                                       |
| ------------------------ | ------- | --------------------------------------------------------------------------------------------- |
| `"max_iter"`           | 60      | Maximum iterations of one Newton solve. |
| `"max_wall_time"`      | none    | Seconds, for the whole `optimize!` call. `set_time_limit_sec(model, s)` sets it too.        |
| `"continuation_steps"` | 1       | Number of steps in which a shock is applied (see Continuation).                               |

Set them with `set_attribute(model, "max_iter", 25)`. `set_silent(model)` turns the log off.
Any other option, Ipopt's included, is accepted and ignored. `"continuation_steps"` is a positive
integer: anything else is an `ArgumentError` at `optimize!`.

## Results

| `termination_status` | Meaning                                                   |
| ---------------------- | --------------------------------------------------------- |
| `LOCALLY_SOLVED`     | Converged, inside the bounds.                             |
| `LOCALLY_INFEASIBLE` | Converged, outside the bounds.                            |
| `ITERATION_LIMIT`    | `max_iter` reached.                                     |
| `TIME_LIMIT`         | `max_wall_time` reached.                                |
| `SLOW_PROGRESS`      | No shortened step where the equations can be evaluated.   |
| `NUMERICAL_ERROR`    | Singular Jacobian, or equations that cannot be evaluated. |
| `INVALID_MODEL`      | Not square.                                               |

The last iterate is always returned, as Ipopt does, so `value` works after a failed solve.
`primal_status` is `FEASIBLE_POINT` only with `LOCALLY_SOLVED`: check it before you trust the
values. `raw_status` has the message, `barrier_iterations` the Newton iterations and `solve_time`
the seconds. There are no duals.

## Method

The solve converges when `max|residual| < 1e-7`, or when the scaled step is under `1e-10` with the
residual under `1e-5` (the residual is then at its floating-point floor).

A step that no lower bound caps is taken in full. When a variable would lose more than 90% of its
distance to its lower bound, its own step is shortened to keep 10%, and the steps of the other
variables are cut to at most 5 times the shortest one. If the equations cannot be evaluated at
the capped step, such as `log` of a negative number, the step is shortened by a factor of 1.1
until they can. A full step that lands where they cannot be evaluated ends in `NUMERICAL_ERROR`.
The residual norm is not used to accept a step: it is a poor guide when the equations span 1e-6
to 1e6 in scale.

## Solving the same model again

Scenarios, sensitivity runs and year-by-year paths solve one model many times. When only the
values of fixed variables, the values of bounds or the start values have changed since the last
solve, the solver keeps the derivative evaluator, the Jacobian pattern and the symbolic analysis
of the LU, so the next solve starts without set-up. Any other change to the model sets them up
again.

Within a solve, every step is a fresh LU, which reuses the symbolic analysis. The iteration log
reports the time and the method of each step.

## Linear solver

Set by environment variable before the solve:

| Variable | Values |
|---|---|
| `NJ_LU` | `mumps` (default), `umfpack`, `pardiso` (Intel MKL, x86 only; `MKL_NUM_THREADS` sets the cores) |
| `MUMPS_ORD` | MUMPS ordering: `2` AMF (default), `7` automatic |
| `ALWAYS_LU` | `1` (default) a fresh LU every step; `0` the first step LU, later steps GMRES preconditioned by it |
| `CONDENSE` | `1` (default) condensing first; `0` the LU of the whole Jacobian (also what `ALWAYS_LU=0` uses) |

With `ALWAYS_LU=0`, GMRES uses a relative tolerance of 1e-10 and a limit of 500 inner iterations, with
a Broyden update of the preconditioner after each step; reaching the limit makes the next step a
fresh LU, and so does a GMRES direction that is not finite or a step that cannot be evaluated.
`NJ_LU=umfpack ALWAYS_LU=0` is the behaviour of version 0.2. On GTAP models up to 16 regions by 24
sectors, the default was up to 6 times faster than that, and faster than Ipopt with a zero Hessian
in every case measured.

With `CONDENSE=1` (new in 0.4, the default since 0.5), most unknowns are eliminated by substitution before each LU, as GEMPACK
condenses a model, but on the numbers of each Newton step: an eliminated unknown is given by one
equation, and only the system in the remaining unknowns is factored. The Newton step is the same as
without it; a step that does not solve the full system to rounding is solved again with the full LU.

## Continuation

The fixed values are the shock. The solver remembers the fixed values and the solution of the last
solve that converged, for as long as the model changes only in the values of fixed variables, the
values of bounds and the start values. When you move fixed values and solve again:

```julia
set_attribute(model, "continuation_steps", 4)
```

moves them from the old values to the new in 4 equal steps, with one Newton solve per step: the
first from the remembered solution, each next one from the solution of the step before.

A step that ends in `SLOW_PROGRESS`, `NUMERICAL_ERROR` or `ITERATION_LIMIT` is tried again from the
last solution on the path at half its length, down to 1/64 of the shock. A halved step is not
lengthened again. This also happens at the default of 1: the whole shock is solved from the start
values, and if that fails it is retried in halves from the remembered solution.

The first solve of a model has no remembered solution: it is one solve from the start values.

```
  Newton: 25% of the shock: converged, max|residual| 3.9e-10; 7 iterations
  Newton: 50% of the shock: converged, max|residual| 1.9e-10; 5 iterations
  Newton: 75% of the shock: converged, max|residual| 5.0e-14; 4 iterations
  Newton: 100% of the shock: converged, max|residual| 7.1e-15; 4 iterations
  Newton: converged, max|residual| 7.1e-15; continuation in 4 steps; 20 iterations, 0.1 s
```

`raw_status` gives the number of steps, and `barrier_iterations` counts the iterations of all
solves, failed ones included. `max_iter` applies to each Newton solve. If the path stops short,
`raw_status` says at what share of the shock, and the last iterate is returned at the fixed values
you asked for.

## Diagnostics

A solve that fails says why in `raw_status(model)`, by the JuMP names:

- **No convergence** (`ITERATION_LIMIT`, `TIME_LIMIT`, `SLOW_PROGRESS`, `NUMERICAL_ERROR`): the five
  equations with the largest residuals, largest first, and the variable whose lower bound held the
  last steps, with the number of iterations it held them.
- **Equations that cannot be evaluated** at the start values: the equations whose value is not
  finite, five at most. None is named when the evaluation itself fails, as `log` of a negative
  number does.
- **Singular Jacobian**: the linearly dependent equations and the variables they leave
  undetermined, five at most of each, from the null vectors of the LU factors. When the pattern of
  the Jacobian is itself short of rank, the structural rank comes first, with the equations and
  variables that a maximum matching leaves out. The same is reported when no step is found and a
  pivot is under 1e-10 of the largest.
- **Outside the bounds** (`LOCALLY_INFEASIBLE`): the variables outside their bounds, twenty at
  most, each with its value and the bound.

A list that is cut ends in `and N more`.

```
singular Jacobian at iteration 0: linearly dependent equations supply, again; undetermined variables price, quantity; largest residuals: supply = 2.0e+00, again = 2.0e+00
no convergence in 3 iterations, max|residual| 3.5e+00; largest residuals: lfix = -3.5e+00, kfix = 1.0e+00, sfix = 1.1e-01; step held by the lower bound of capital for 3 consecutive iterations
solution outside the bounds on 2 variables: capital = 1.0 < lower bound 2.0, labor = 7.0 > upper bound 5.0
```

An equation without a name is `equation 3`, and a variable without one is `variable 3`. JuMP does
not pass on the names given after the first `optimize!`: call
`MOI.Utilities.reset_optimizer(model)` before you solve again to see them.

## Test

```
julia --project -e 'using Pkg; Pkg.test()'
```

## Maintainers

Noé J Nava and Maros Ivanic. Report bugs and ask questions in the
[issues](https://github.com/noejn2/NewtonJuMP.jl/issues).

## License

MIT. See [LICENSE](LICENSE).
