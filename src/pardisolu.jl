# Intel MKL PARDISO behind the same calls as mumpslu.jl. Multi-core: MKL_NUM_THREADS sets the cores. Intel-type CPUs only.
# J is handed over by rows (iparm(12) = 0): that form is applied in parallel, the transposed one runs on one core.
import MKL_jll, Libdl
mutable struct PardisoLU
    pt::Vector{Int}; iparm::Vector{Int}; n::Int; ia::Vector{Int}; ja::Vector{Int}; a::Vector{Float64}
    from::Vector{Int}                     # a[k] is J.nzval[from[k]]
    err::Int
end
const PARDISO = Ref{Ptr{Cvoid}}(C_NULL)
function _pardiso!(F::PardisoLU, phase, b=Float64[0], x=Float64[0])
    PARDISO[] == C_NULL && (PARDISO[] = Libdl.dlsym(Libdl.dlopen(MKL_jll.libmkl_rt), :pardiso_64))
    err = Ref(0)
    ccall(PARDISO[], Cvoid, (Ptr{Int}, Ref{Int}, Ref{Int}, Ref{Int}, Ref{Int}, Ref{Int}, Ptr{Float64}, Ptr{Int}, Ptr{Int}, Ptr{Int},
        Ref{Int}, Ptr{Int}, Ref{Int}, Ptr{Float64}, Ptr{Float64}, Ref{Int}),
        F.pt, 1, 1, 11, phase, F.n, F.a, F.ia, F.ja, C_NULL, 1, F.iparm, 0, b, x, err)
    F.err = err[]; F
end
function pardiso_lu(J)
    MKL_jll.is_available() || error("NJ_LU=pardiso needs Intel MKL, which is not available on this computer (MKL ships for x86_64 Linux and Windows). Use the default, NJ_LU=mumps.")
    T = sparse(transpose(SparseMatrixCSC(size(J)..., J.colptr, J.rowval, collect(1:nnz(J)))))
    ip = zeros(Int, 64)
    for (i, v) in ((1, 1), (2, parse(Int, get(ENV, "PARDISO_ORD", "2"))), (10, parse(Int, get(ENV, "PARDISO_EPS", "4"))), (11, 1), (13, 1), (18, -1), (19, -1), (21, 1)); ip[i] = v; end
    F = PardisoLU(zeros(Int, 64), ip, size(J, 1), T.colptr, T.rowval, J.nzval[T.nzval], T.nzval, 0)
    finalizer(f -> _pardiso!(f, -1), F)
    _pardiso!(F, 11); F.err != 0 ? F : _pardiso!(F, 22)
end
pardiso_lu!(F::PardisoLU, J) = (F.a .= view(J.nzval, F.from); _pardiso!(F, 22))
function _solve(F::PardisoLU, b, trans)
    F.iparm[12] = trans ? 2 : 0; F.iparm[25] = trans ? 0 : 2; x = similar(b); _pardiso!(F, 33, b, x); F.iparm[12] = 0
    F.err != 0 && error("PARDISO solve failed, error $(F.err)"); x
end
LinearAlgebra.issuccess(F::PardisoLU) = F.err == 0
LinearAlgebra.ldiv!(F::PardisoLU, b::StridedVector{Float64}) = copyto!(b, _solve(F, Vector{Float64}(b), false))
# PARDISO cannot swap rows across blocks: it nudges a bad pivot by 10^-PARDISO_EPS instead, so one plain solve is only roughly
# right. A few GMRES steps with the factor as preconditioner make it exact (gtap-fast-solver does the same). ldiv! stays plain.
function Base.:\(F::PardisoLU, b::AbstractVector)
    x, h = gmres(transpose(SparseMatrixCSC(F.n, F.n, F.ia, F.ja, F.a)), Vector{Float64}(b); Pl=F, reltol=1e-12, maxiter=50, restart=50, log=true)
    REFINE[] = max(REFINE[], niters(h)); x
end
const REFINE = Ref(0)                     # most GMRES steps any solve needed
LinearAlgebra.adjoint(F::PardisoLU) = PardisoAdj(F)
struct PardisoAdj; F::PardisoLU; end
Base.:\(A::PardisoAdj, b::AbstractVector) = _solve(A.F, Vector{Float64}(b), true)

# which factorization: NJ_LU = mumps (default) | umfpack | pardiso; condensing first (condensedlu.jl) unless CONDENSE = 0
# or ALWAYS_LU = 0 (GMRES needs the LU of the whole Jacobian)
baselu(J) = (w = get(ENV, "NJ_LU", "mumps"); w == "mumps" ? mumps_lu(J) : w == "pardiso" ? pardiso_lu(J) : lu(J; check=false))
newlu(J) = get(ENV, "CONDENSE", "1") == "1" && get(ENV, "ALWAYS_LU", "1") == "1" ? condensed_lu(J) : baselu(J)
relu!(K::CondensedLU, J) = condense!(K, J)
relu!(K::MumpsLU, J) = mumps_lu!(K, J)
relu!(K::PardisoLU, J) = pardiso_lu!(K, J)
relu!(K, J) = lu!(K, J; check=false)
isumf(K) = !(K isa Union{MumpsLU,PardisoLU,CondensedLU})
