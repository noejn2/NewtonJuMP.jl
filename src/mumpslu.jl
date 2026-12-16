# MUMPS behind the four calls NewtonJuMP makes of its LU: lu, lu! on the same pattern, ldiv! and \ (also with the adjoint).
import MUMPS
mutable struct MumpsLU
    m::Any
    n::Int
    err::Int
end
_run!(F, job) = (F.m.job = job; MUMPS.invoke_mumps!(F.m); F.err = Int(F.m.infog[1]); F)
function mumps_lu(J; ordering=parse(Int, get(ENV, "MUMPS_ORD", "2")))
    m = MUMPS.Mumps{Float64}(MUMPS.mumps_unsymmetric, MUMPS.default_icntl, MUMPS.default_cntl64; backend=MUMPS.Sequential())
    for (i, v) in ((1, 0), (2, 0), (3, 0), (4, 0), (7, ordering), (10, 0), (14, 50), (24, 1)); MUMPS.set_icntl!(m, i, v; displaylevel=0); end
    MUMPS.associate_matrix!(m, J); F = MumpsLU(m, size(J, 1), 0)
    _run!(F, MUMPS.ANALYZE); F.err < 0 ? F : mumps_lu!(F, J)
end
mumps_lu!(F::MumpsLU, J) = (copyto!(F.m._a_gc_haven, J.nzval); _run!(F, MUMPS.FACTOR))
function _solve!(F, b, trans)
    MUMPS.set_icntl!(F.m, 9, trans ? 0 : 1; displaylevel=0)
    GC.@preserve b begin; F.m.rhs = pointer(b); F.m.nrhs = 1; F.m.lrhs = F.n; _run!(F, MUMPS.SOLVE); end
    F.err < 0 && error("MUMPS solve failed, INFOG(1) = $(F.err)"); b
end
# ICNTL(24) = 1 counts null pivots (INFOG(28)): a singular Jacobian is reported as such, as UMFPACK does, and not solved through
LinearAlgebra.issuccess(F::MumpsLU) = F.err >= 0 && F.m.infog[28] == 0
LinearAlgebra.ldiv!(F::MumpsLU, b::StridedVector{Float64}) = _solve!(F, b, false)
Base.:\(F::MumpsLU, b::AbstractVector) = _solve!(F, Vector{Float64}(b), false)
LinearAlgebra.adjoint(F::MumpsLU) = MumpsAdj(F)
struct MumpsAdj; F::MumpsLU; end
Base.:\(A::MumpsAdj, b::AbstractVector) = _solve!(A.F, Vector{Float64}(b), true)
