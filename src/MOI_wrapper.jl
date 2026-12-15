mutable struct Kept                         # what a solve builds from the equations and the set of fixed variables
    ev::MOI.Nonlinear.Evaluator
    rhs::Vector{Float64}
    eqs::Vector{MOI.ConstraintIndex}        # equation i of the system, to name it when the solve fails
    J::SparseMatrixCSC{Float64,Int}         # J[:, U]: the pattern stays, the values are written in place
    at::Vector{Int}                         # entry e of the evaluator's Jacobian is added to J.nzval[at[e]] (0: fixed column)
    K::Any   # refactored by lu!, which reuses the symbolic analysis
end

mutable struct Optimizer <: MOI.AbstractOptimizer
    model::MOIU.UniversalFallback{MOIU.Model{Float64}}
    options::Dict{String,Any}
    x::Dict{MOI.VariableIndex,Float64}      # the last iterate, converged or not (as Ipopt returns it)
    status::MOI.TerminationStatusCode
    raw::String
    iterations::Int
    seconds::Float64
    # What a repeat solve reuses. It outlives MOI.empty!, which JuMP calls at every change to the model that is not written in place.
    last::Union{Nothing,MOIU.UniversalFallback{MOIU.Model{Float64}}}   # the model of the last solve (see copy_to)
    kept::Union{Nothing,Kept}
    solved::Vector{Float64}                 # the point of the last solve that converged (empty: none): where continuation starts
    Optimizer() = new(MOIU.UniversalFallback(MOIU.Model{Float64}()), Dict{String,Any}(),
        Dict{MOI.VariableIndex,Float64}(), MOI.OPTIMIZE_NOT_CALLED, "", 0, 0.0, nothing, nothing, Float64[])
end

# --- what JuMP needs from a solver: the model is copied in whole; after that only new values are written in place ---
const Bound = Union{MOI.EqualTo{Float64},MOI.GreaterThan{Float64},MOI.LessThan{Float64},MOI.Interval{Float64}}
const Equation = Union{MOI.ScalarAffineFunction{Float64},MOI.ScalarQuadraticFunction{Float64},MOI.ScalarNonlinearFunction}
MOI.get(::Optimizer, ::MOI.SolverName) = "NewtonJuMP"
MOI.is_empty(o::Optimizer) = MOI.is_empty(o.model)
MOI.empty!(o::Optimizer) = (o.model = MOIU.UniversalFallback(MOIU.Model{Float64}()); empty!(o.x); o.status = MOI.OPTIMIZE_NOT_CALLED; nothing)
function MOI.copy_to(o::Optimizer, src::MOI.ModelLike)
    MOI.empty!(o)                           # a new model: o.last still holds the model of the last solve, to compare with
    map = MOI.copy_to(o.model, src)
    rep = try
        o.last !== nothing && repeated(o.last, o.model)
    catch                                   # ponytail: stored() reads MOI internals; if an MOI update moves them, every solve sets up anew
        false
    end
    rep && (o.last = o.model)               # otherwise the last model stays until another one is set up (see solve!)
    return map
end

# A repeat solve: model b has the variables, the equations and the fixed and bounded variables of model a. Start values
# and the values of the fixed variables and of the bounds are not compared: they are read at every solve.
function repeated(a, b)
    MOI.get(a, MOI.ListOfVariableIndices()) == MOI.get(b, MOI.ListOfVariableIndices()) || return false
    FS = MOI.get(a, MOI.ListOfConstraintTypesPresent())
    FS == MOI.get(b, MOI.ListOfConstraintTypesPresent()) || return false
    return all(FS) do (F, S)
        c = MOI.get(a, MOI.ListOfConstraintIndices{F,S}())
        c == MOI.get(b, MOI.ListOfConstraintIndices{F,S}()) && (F == MOI.VariableIndex || all(c -> same(stored(a, c), stored(b, c)), c))
    end
end
# The (function, set) of a constraint as the model stores it: MOI.get copies the function, and copying every equation of
# both models takes as long as copy_to itself.
stored(m, c) = m isa MOIU.VectorOfConstraints ? m.constraints[c] : stored(MOIU.constraints(m, c), c)
# Exactly the same (MOI has isapprox only). Not recursive: a sum built in a loop is a tree as deep as it is long.
function same(f::MOI.ScalarNonlinearFunction, g::MOI.ScalarNonlinearFunction)
    todo = [(f, g)]
    while !isempty(todo)
        f, g = pop!(todo)
        f.head == g.head && length(f.args) == length(g.args) || return false
        for (a, b) in zip(f.args, g.args)
            if a isa MOI.ScalarNonlinearFunction && b isa MOI.ScalarNonlinearFunction
                push!(todo, (a, b))
            else
                same(a, b) || return false
            end
        end
    end
    return true
end
same(f::F, g::F) where {F<:Union{MOI.ScalarAffineFunction{Float64},MOI.ScalarQuadraticFunction{Float64}}} =
    all(i -> isequal(getfield(f, i), getfield(g, i)), 1:nfields(f))
same((f, s)::Tuple, (g, t)::Tuple) = s == t && same(f, g)
same(f, g) = isequal(f, g)
MOI.supports_constraint(::Optimizer, ::Type{MOI.VariableIndex}, ::Type{<:Bound}) = true
MOI.supports_constraint(::Optimizer, ::Type{<:Equation}, ::Type{MOI.EqualTo{Float64}}) = true
MOI.supports(::Optimizer, ::Union{MOI.ObjectiveSense,MOI.Silent,MOI.TimeLimitSec,MOI.RawOptimizerAttribute}) = true
MOI.supports(::Optimizer, ::MOI.VariablePrimalStart, ::Type{MOI.VariableIndex}) = true
MOI.set(o::Optimizer, a::MOI.RawOptimizerAttribute, v) = (o.options[a.name] = v; nothing)
# A new value of a fixed variable or of a bound, or a new start value, is written into the model in place: JuMP then keeps
# the optimizer attached and does not copy the model in again. Any other change is not allowed, and JuMP falls back on copy_to.
# As after MOI.empty!, there is no result until the next solve.
unsolved!(o::Optimizer) = (isempty(o.x) || empty!(o.x); o.status = MOI.OPTIMIZE_NOT_CALLED; nothing)
MOI.set(o::Optimizer, a::MOI.ConstraintSet, c::MOI.ConstraintIndex{MOI.VariableIndex,S}, s::S) where {S<:Bound} = (MOI.set(o.model, a, c, s); unsolved!(o))
MOI.set(o::Optimizer, a::MOI.VariablePrimalStart, v::MOI.VariableIndex, x::Union{Nothing,Real}) = (MOI.set(o.model, a, v, x); unsolved!(o))
MOI.get(o::Optimizer, a::MOI.RawOptimizerAttribute) = o.options[a.name]
MOI.set(o::Optimizer, ::MOI.Silent, v) = (o.options["silent"] = v; nothing)
MOI.get(o::Optimizer, ::MOI.Silent) = get(o.options, "silent", false)
# set_time_limit_sec is the option "max_wall_time"; nothing removes the limit.
MOI.set(o::Optimizer, ::MOI.TimeLimitSec, v::Union{Nothing,Real}) = (v === nothing ? delete!(o.options, "max_wall_time") : (o.options["max_wall_time"] = Float64(v)); nothing)
MOI.get(o::Optimizer, ::MOI.TimeLimitSec) = get(o.options, "max_wall_time", nothing)
MOI.get(o::Optimizer, ::MOI.TerminationStatus) = o.status
MOI.get(o::Optimizer, ::MOI.RawStatusString) = o.raw
MOI.get(o::Optimizer, ::MOI.ResultCount) = isempty(o.x) ? 0 : 1
MOI.get(o::Optimizer, a::MOI.PrimalStatus) = a.result_index != 1 || isempty(o.x) ? MOI.NO_SOLUTION :
                                             o.status == MOI.LOCALLY_SOLVED ? MOI.FEASIBLE_POINT : MOI.UNKNOWN_RESULT_STATUS
MOI.get(::Optimizer, ::MOI.DualStatus) = MOI.NO_SOLUTION
MOI.get(o::Optimizer, a::MOI.VariablePrimal, v::MOI.VariableIndex) = (MOI.check_result_index_bounds(o, a); o.x[v])
MOI.get(::Optimizer, ::MOI.ObjectiveValue) = 0.0
MOI.get(o::Optimizer, ::MOI.SolveTimeSec) = o.seconds
MOI.get(o::Optimizer, ::MOI.BarrierIterations) = Int64(o.iterations)

say(o, s) = get(o.options, "silent", false) || (println(s); flush(stdout))

function MOI.optimize!(o::Optimizer)
    t0 = time()
    o.status, o.raw, o.iterations = solve!(o, t0)
    o.seconds = time() - t0
    say(o, @sprintf("  Newton: %s; %d iterations, %.1f s", o.raw, o.iterations, o.seconds))
    return
end
