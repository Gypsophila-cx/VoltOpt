module Ex5ContinuousPseudospectrum

include(joinpath(@__DIR__, "..", "..", "src", "VoltMat", "voltmat_leg.jl"))
using .VoltMat_Leg
using LinearAlgebra, SparseArrays, Random, Test, Printf
using FastGaussQuadrature, SpecialFunctions

export build_volterra_plan, resolvent_solve!, continuous_pse, continuous_pse_grid,
       PseOptions, QRCache, validate, bessel_kernel, RefinedPoint,
       refinement_run, refinement_summary

bessel_kernel(x, y) = -im * besselj(1, 2 * (x-y) + x*y)

# Independent implementation of Deng--Liu--Xu, Algorithms 2.1/3.1 and
# (3.2)--(3.5), (4.41). PseSp's baqsv!/baqrf!/invLanczos were consulted;
# no PseSp assembly or private storage/BLAS code is imported.
mutable struct VolterraPlan
    C_Khat::Matrix{ComplexF64}
    kernel_info::NamedTuple
    operator_scale::Float64
    A::SparseMatrixCSC{ComplexF64,Int}
    lower::Int
    upper::Int
    capacity::Int
    max_capacity::Int
    constructions::Int
end

function complex_coefficients(K, n, m=n)
    complex.(VoltMat_Leg.legendre_interp_coeffs_Khat((x,y)->real(K(x,y)),n,m),
             VoltMat_Leg.legendre_interp_coeffs_Khat((x,y)->imag(K(x,y)),n,m))
end

function normalized_matrix(C, M, operator_scale)
    # This is the ONLY matrix construction backend, including expansion and
    # validation SVD matrices. N is a degree, M is a coefficient count.
    Br, ir = VoltMat_Leg.voltmat_leg(real.(C), M-1; return_info=true, dropzeros_tol=0.0)
    Bi, ii = VoltMat_Leg.voltmat_leg(imag.(C), M-1; return_info=true, dropzeros_tol=0.0)
    B = complex.(Br) + im .* Bi
    d = sqrt.((2 .* (0:M-1) .+ 1) ./ 2)
    A = spdiagm(1 ./ d) * B * spdiagm(d ./ operator_scale)
    dropzeros!(A) # exact zeros only
    return A, max(ir.bandwidth, ii.bandwidth)
end

function build_volterra_plan(K; kernel_tol=5e-15, operator_scale=1.0,
                             initial_capacity=128, max_capacity=8192,
                             interpolation_n=24)
    isfinite(operator_scale) && operator_scale>0 || throw(ArgumentError("operator_scale must be finite and positive"))
    isfinite(kernel_tol) && kernel_tol>0 || throw(ArgumentError("kernel_tol must be finite and positive"))
    1 <= initial_capacity <= max_capacity || throw(ArgumentError("invalid capacity limits"))
    # Explicit plateau control: do not silently accept tol^(2/3). Bound the
    # number of interpolation refinements; report the actual tail/roundoff floor.
    kw = (;tol=Float64(kernel_tol), plateau_tol=Float64(kernel_tol),
           nmin=interpolation_n,mmin=interpolation_n,maxiters=3,growth=1.25,
           nmax=128,mmax=128,warn_exceed_max=false)
    Cr, ir = VoltMat_Leg.adaptive_legendre_interp_coeffs_Khat((x,y)->real(K(x,y));kw...)
    Ci, ii = VoltMat_Leg.adaptive_legendre_interp_coeffs_Khat((x,y)->imag(K(x,y));kw...)
    C = zeros(ComplexF64,max(size(Cr,1),size(Ci,1)),max(size(Cr,2),size(Ci,2)))
    C[axes(Cr)...] .+= Cr
    C[axes(Ci)...] .+= im .* Ci
    initial_capacity > size(C,1) || throw(ArgumentError("initial capacity must exceed kernel bandwidth"))
    A, declared_band = normalized_matrix(C,initial_capacity,operator_scale)
    rows, cols, vals = findnz(A)
    # The existing assembly returns a symmetric-band representation. Use its
    # declared width even when the first block contains accidental zero bands.
    lower = max(declared_band,maximum(rows.-cols;init=0))
    upper = max(declared_band,maximum(cols.-rows;init=0))
    info = (;real_info=ir,imag_info=ii,kernel_tol,plateau_tol=kernel_tol,
            interpolation_n,dropzeros_tol=0.0)
    VolterraPlan(C,info,operator_scale,A,lower,upper,initial_capacity,max_capacity,1)
end

function ensure_capacity!(plan::VolterraPlan, requested::Int)
    requested <= plan.capacity && return true
    requested > plan.max_capacity && return false
    capacity = min(plan.max_capacity,max(requested,2plan.capacity))
    A, _ = normalized_matrix(plan.C_Khat,capacity,plan.operator_scale)
    plan.A, plan.capacity = A, capacity
    plan.constructions += 1
    return true
end

function operator_block(plan, rows, cols; adjoint=false)
    ensure_capacity!(plan,max(rows,cols)) || throw(ArgumentError("block exceeds max_capacity"))
    adjoint ? copy(Base.adjoint(plan.A[1:cols,1:rows])) : plan.A[1:rows,1:cols]
end

mutable struct QRCache
    owner::Union{Nothing,VolterraPlan}
    shift::ComplexF64
    isadjoint::Bool
    lower::Int
    upper::Int
    steps::Int
    filled::Int
    W::Matrix{ComplexF64}
    reflectors::Matrix{ComplexF64}
end
QRCache() = QRCache(nothing,0, false,0,0,0,0,zeros(ComplexF64,0,0),zeros(ComplexF64,0,0))

function prepare!(cache,plan,z,isadjoint)
    if cache.owner !== plan || cache.shift != z || cache.isadjoint != isadjoint
        cache.owner, cache.shift, cache.isadjoint = plan, z, isadjoint
        cache.lower, cache.upper = isadjoint ? (plan.upper,plan.lower) : (plan.lower,plan.upper)
        cache.steps = cache.filled = 0
        cache.W = zeros(ComplexF64,2cache.lower+cache.upper+1,0)
        cache.reflectors = zeros(ComplexF64,cache.lower+1,0)
    end
end

function qr_capacity!(cache,plan,needed)
    ensure_capacity!(plan,needed) || return false
    old = size(cache.W,2)
    if old < needed
        n = min(plan.max_capacity,max(needed,2old,min(128,plan.max_capacity)))
        W = zeros(ComplexF64,size(cache.W,1),n)
        H = zeros(ComplexF64,size(cache.reflectors,1),n)
        W[:,1:old] = cache.W
        H[:,1:old] = cache.reflectors
        cache.W, cache.reflectors = W,H
    end
    true
end

function extend_qr!(cache,plan,k)
    l, u = cache.lower, cache.upper
    w = l+u
    qr_capacity!(cache,plan,k+w+l) || return :max_capacity
    W, H = cache.W, cache.reflectors
    # New columns lie beyond the support of every previous reflection.
    for j in cache.filled+1:k+w
        for i in max(1,j-u):j+l
            a = cache.isadjoint ? conj(plan.A[j,i]) : plan.A[i,j]
            W[w+1+i-j,j] = -a
        end
        W[w+1,j] += cache.isadjoint ? conj(cache.shift) : cache.shift
    end
    cache.filled = k+w
    h = @view H[:,k]
    h .= @view W[w+1:w+l+1,k]
    nx = norm(h)
    isfinite(nx) || return :nonfinite_qr
    nx > 0 || return :singular_qr
    phase = iszero(h[1]) ? one(ComplexF64) : h[1]/abs(h[1])
    # H_k = I-2*h*h' is Hermitian/unitary for complex coefficients too.
    # Scale first, avoiding overflow in x1 + phase*norm(x).
    h ./= nx
    h[1] += phase
    h ./= norm(h)
    @inbounds for j in k:k+w
        a = zero(ComplexF64)
        offset = w+1+k-j
        for t in 0:l
            a += conj(h[t+1])*W[offset+t,j]
        end
        a *= 2
        for t in 0:l
            W[offset+t,j] -= h[t+1]*a
        end
    end
    W[w+1,k] = -phase*nx
    W[w+2:w+l+1,k] .= 0
    cache.steps = k
    :ok
end

struct SolveResult
    coefficients::Vector{ComplexF64}
    active_n::Int
    relative_residual::Float64
    converged::Bool
    reason::Symbol
end

Base.@kwdef struct PseOptions
    p::Int = 20
    max_cycles::Int = 10
    tol_lanczos::Float64 = 1e-3
    tol_solve::Float64 = eps(Float64)
    C_L::Float64 = 100.0
    reorth::Bool = true
    min_steps::Int = 1
    solve_min_n::Int = 0
    roundoff_stop::Bool = true
end

Base.@kwdef struct PseResult
    pse::Float64 = NaN
    log10_pse::Float64 = NaN
    dof_v::Int = 0
    dof_w::Int = 0
    dof_max::Int = 0
    lanczos_steps::Int = 0
    restart_cycles::Int = 0
    qr_residual_v::Float64 = 0.0
    qr_residual_w::Float64 = 0.0
    ritz_residual::Float64 = NaN
    ritz_threshold::Float64 = NaN
    roundoff_indicator::Float64 = NaN
    status::Symbol = :uninitialized
    plot_valid::Bool = false
    operator_scale::Float64 = 1.0
    raw_pse::Float64 = NaN
end

dot_extended(u,v) = dot(@view(u[1:min(length(u),length(v))]),@view(v[1:min(length(u),length(v))]))
function axpy_extended!(a,u,v)
    if length(v)<length(u)
        old = length(v)
        resize!(v,length(u))
        v[old+1:end] .= 0
    end
    @inbounds for i in eachindex(u)
        v[i] += a*u[i]
    end
    v
end

"""Adaptive R(z)*R(z) Lanczos. Every point owns independent forward/adjoint QR state."""
function continuous_pse(plan,z;options=PseOptions(),u0=ones(ComplexF64,20),witness=nothing)
    o = options
    o.p>=2 && o.max_cycles>=1 || throw(ArgumentError("p>=2 and max_cycles>=1 required"))
    all(x->isfinite(x)&&x>0,(o.tol_lanczos,o.tol_solve,o.C_L)) || throw(ArgumentError("invalid tolerances"))
    z == 0 && return PseResult(pse=0,log10_pse=-Inf,status=:spectral_point,
                               operator_scale=plan.operator_scale,raw_pse=0)
    u = ComplexF64.(u0)
    nu = norm(u)
    isfinite(nu) && nu>0 || throw(ArgumentError("u0 must have a finite positive norm"))
    u ./= nu
    U = Vector{ComplexF64}[]
    H = zeros(Float64,o.p,o.p) # fresh, including all restart couplings
    cv,cw = QRCache(),QRCache()
    dv=dw=steps=restarts=0
    rv=rw=0.0
    residual=threshold=indicator=raw=NaN
    function finish(status,success=false)
        PseResult(pse=success ? raw : NaN,log10_pse=success ? log10(raw) : NaN,
            dof_v=dv,dof_w=dw,dof_max=max(dv,dw),lanczos_steps=steps,
            restart_cycles=restarts,qr_residual_v=rv,qr_residual_w=rw,
            ritz_residual=residual,ritz_threshold=threshold,roundoff_indicator=indicator,
            status=status,plot_valid=success && indicator<1,
            operator_scale=plan.operator_scale,raw_pse=raw)
    end
    first_step = 1
    for cycle in 1:o.max_cycles
        beta = 0.0
        local eig
        for j in first_step:o.p
            push!(U,copy(u))
            steps += 1
            v = resolvent_solve!(cv,plan,z,u;tol_solve=o.tol_solve,min_n=o.solve_min_n)
            dv=max(dv,v.active_n); rv=max(rv,v.relative_residual)
            v.converged || return finish(Symbol("qr_v_",v.reason))
            witness===nothing || (witness[]=copy(v.coefficients))
            w = resolvent_solve!(cw,plan,z,v.coefficients;adjoint=true,tol_solve=o.tol_solve,min_n=o.solve_min_n)
            dw=max(dw,w.active_n); rw=max(rw,w.relative_residual)
            w.converged || return finish(Symbol("qr_w_",w.reason))
            r = w.coefficients
            if j==first_step && cycle>1
                # Retained Ritz vectors all couple to the new vector.
                for i in 1:j-1
                    axpy_extended!(-H[i,j],U[i],r)
                end
            elseif j>1
                axpy_extended!(-H[j-1,j],U[j-1],r)
            end
            alpha = real(dot_extended(u,r))
            isfinite(alpha) || return finish(:nonfinite_lanczos)
            H[j,j]=alpha
            axpy_extended!(-alpha,u,r)
            if o.reorth || (cycle>1 && j==first_step)
                for pass in 1:2, q in U
                    axpy_extended!(-dot_extended(q,r),q,r)
                end
            end
            beta = norm(r)
            isfinite(beta) || return finish(:nonfinite_lanczos)
            eig = eigen(Symmetric(H[1:j,1:j]))
            theta = eig.values[end]
            isfinite(theta) && theta>0 || return finish(:invalid_ritz_value)
            raw = inv(sqrt(theta))
            isfinite(raw) && raw>0 || return finish(:nonfinite_pse)
            indicator = o.C_L*eps(Float64)/raw
            residual = beta*abs(eig.vectors[end,end])
            relative_threshold = o.roundoff_stop ? max(o.tol_lanczos,indicator) : o.tol_lanczos
            threshold = theta*relative_threshold
            # The residual is evaluated only after expansion, when the
            # external coupling is a single last column, including restart.
            if residual/theta <= relative_threshold && (steps>=o.min_steps || beta<=10eps(Float64)*abs(theta))
                status = indicator>o.tol_lanczos ? :roundoff_limited : :converged
                beta<=10eps(Float64)*abs(theta) && (status = indicator>o.tol_lanczos ? :roundoff_limited : :invariant_subspace)
                return finish(status,true)
            end
            beta>10eps(Float64)*abs(theta) || return finish(:numerical_breakdown)
            u = r ./ beta
            if j<o.p
                H[j,j+1]=H[j+1,j]=beta
            end
        end
        cycle == o.max_cycles && return finish(:max_cycles)
        keep = ceil(Int,o.p/2)
        idx = o.p-keep+1:o.p
        Y = eig.vectors[:,idx]
        retained = Vector{ComplexF64}[]
        for k in 1:keep
            q = ComplexF64[]
            for i in 1:o.p
                axpy_extended!(Y[i,k],U[i],q)
            end
            push!(retained,q)
        end
        U = retained
        fill!(H,0)
        for k in 1:keep
            H[k,k] = eig.values[idx[k]]
            H[k,keep+1] = H[keep+1,k] = beta*Y[end,k]
        end
        first_step = keep+1
        restarts += 1
    end
    finish(:max_cycles)
end

function continuous_pse_grid(plan,ptx,pty;options=PseOptions(),progress=true)
    results = Matrix{PseResult}(undef,length(pty),length(ptx))
    started = time()
    maxdof=failed=0
    for i in eachindex(ptx)
        for j in eachindex(pty)
            r = continuous_pse(plan,ptx[i]+im*pty[j];options)
            results[j,i]=r
            maxdof=max(maxdof,r.dof_max)
            failed += !isfinite(r.pse) && r.status != :spectral_point
        end
        progress && @printf("column %d/%d; elapsed %.1fs; max active length %d; failed %d\n",i,length(ptx),time()-started,maxdof,failed)
        progress && flush(stdout)
    end
    results
end

"""Solve (zI-A)x=rhs, or (conj(z)I-A*)x=rhs, with a cached infinite-band QR."""
function resolvent_solve!(cache::QRCache,plan::VolterraPlan,z,rhs;
                         adjoint=false,tol_solve=eps(Float64),min_n=0)
    isfinite(tol_solve) && tol_solve>0 || throw(ArgumentError("invalid solve tolerance"))
    prepare!(cache,plan,ComplexF64(z),adjoint)
    nr = length(rhs)
    normrhs = norm(rhs)
    normrhs == 0 && return SolveResult(ComplexF64[],0,0,true,:zero_rhs)
    isfinite(z) && isfinite(normrhs) || return SolveResult(ComplexF64[],0,Inf,false,:nonfinite_rhs)
    nr <= plan.max_capacity || return SolveResult(ComplexF64[],0,1,false,:max_capacity)
    l, w = cache.lower, cache.lower+cache.upper
    y = zeros(ComplexF64,max(nr,min(128,plan.max_capacity)))
    y[1:nr] = rhs
    relative_residual = 1.0
    n = 0
    while true
        k = n+1
        if k > cache.steps
            reason = extend_qr!(cache,plan,k)
            reason == :ok || return SolveResult(ComplexF64[],n,relative_residual,false,reason)
        end
        needed = max(nr,k+l)
        if needed > length(y)
            old = length(y)
            resize!(y,min(plan.max_capacity,max(needed,2old)))
            y[old+1:end] .= 0
        end
        h = @view cache.reflectors[:,k]
        a = zero(ComplexF64)
        @inbounds for t in 0:l
            a += conj(h[t+1])*y[k+t]
        end
        @inbounds for t in 0:l
            y[k+t] -= 2h[t+1]*a
        end
        n = k
        # Include RHS entries beyond n+l, even when the QR frontier has not
        # reached their support. This is the full rectangular residual.
        relative_residual = norm(@view y[n+1:max(nr,n+l)])/normrhs
        isfinite(relative_residual) || return SolveResult(ComplexF64[],n,Inf,false,:nonfinite_qr)
        if relative_residual <= tol_solve && n>=min_n
            x = copy(y[1:n])
            @inbounds for i in n:-1:1
                for j in i+1:min(n,i+w)
                    x[i] -= cache.W[w+1+i-j,j]*x[j]
                end
                x[i] /= cache.W[w+1,i]
            end
            all(isfinite,x) || return SolveResult(x,n,relative_residual,false,:nonfinite_solution)
            return SolveResult(x,n,relative_residual,true,:converged)
        end
    end
end

# Independent quadrature only for a few validation actions; never an assembly
# backend. The input and output use orthonormal Legendre coefficients.
function quadrature_action(K, u, nout; Q=100)
    xs, ws = gausslegendre(Q)
    d = sqrt.((2 .* (0:max(length(u),nout)-1) .+ 1) ./ 2)
    result = zeros(ComplexF64,nout)
    for (x,wx) in zip(xs,ws)
        integral = zero(ComplexF64)
        for (t,wt) in zip(xs,ws)
            y = (x+1)*t/2+(x-1)/2
            py = VoltMat_Leg.legendre_values(y,length(u)-1)
            integral += wt*K(x,y)*sum(py .* d[1:length(u)] .* u)*(x+1)/2
        end
        result .+= wx*integral .* VoltMat_Leg.legendre_values(x,nout-1) .* d[1:nout]
    end
    result
end

function validate_adapter()
    @testset "VoltMat_Leg adapter" begin
        @test isdefined(@__MODULE__, :build_volterra_plan)
        if isdefined(@__MODULE__, :build_volterra_plan)
            p = build_volterra_plan((x,y)->1.0; initial_capacity=32, max_capacity=256)
            A = operator_block(p, 21, 20)
            @test issparse(A)
            @test A[1,1] ≈ 1.0 atol=2e-14
            @test A[2,1] ≈ inv(sqrt(3)) atol=2e-14
            @test A[1,2] ≈ -inv(sqrt(3)) atol=2e-14
            @test A[21,20] ≈ inv(sqrt(39*41)) atol=2e-14
            old = copy(p.A)
            ensure_capacity!(p, 128)
            @test norm(p.A[1:32,1:32]-old) < 2e-14
            rng = MersenneTwister(521)
            u, v = randn(rng, ComplexF64,20), randn(rng,ComplexF64,21)
            @test dot(A*u,v) ≈ dot(u,operator_block(p,20,21; adjoint=true)*v) rtol=2e-14
            for K in ((x,y)->(1+2im)+(0.3-im)*x+(0.2+0.4im)*y+x*y/5, bessel_kernel)
                pk = build_volterra_plan(K)
                uk = randn(rng,ComplexF64,8)
                actual = operator_block(pk,40,8)*uk
                expected = quadrature_action(K,uk,40)
                err = norm(actual-expected)/norm(expected)
                @printf("quadrature action relative error: %.3e; C size=%s\n",err,string(size(pk.C_Khat)))
                @test err < 2e-12
            end
        end
    end
end

function validate_qr()
    @testset "adaptive QR" begin
        @test isdefined(@__MODULE__, :resolvent_solve!)
        if isdefined(@__MODULE__, :resolvent_solve!)
            plan = build_volterra_plan((x,y)->1.0; initial_capacity=24,max_capacity=256)
            cache = QRCache()
            rhs = zeros(ComplexF64,40); rhs[end] = 1
            z = 0.7+0.3im
            s = resolvent_solve!(cache,plan,z,rhs)
            @test s.converged
            @test s.active_n >= 40
            @test plan.capacity > 24
            @test s.relative_residual <= eps(Float64)
            n = s.active_n
            block = operator_block(plan,n+plan.lower,n)
            residual = -block*s.coefficients
            residual[1:n] .+= z .* s.coefficients
            residual[1:length(rhs)] .-= rhs
            @test norm(residual) < 2e-14
            factored = cache.steps
            s2 = resolvent_solve!(cache,plan,z,rhs)
            @test cache.steps == factored
            @test s2.coefficients ≈ s.coefficients
            rhs2 = ComplexF64[1,im,0.3]
            reused = resolvent_solve!(cache,plan,z,rhs2)
            @test reused.converged && cache.steps == factored
            nr = reused.active_n
            residual2 = -operator_block(plan,nr+plan.lower,nr)*reused.coefficients
            residual2[1:nr] .+= z .* reused.coefficients
            residual2[1:3] .-= rhs2
            @test norm(residual2)/norm(rhs2) < 2e-14
            s3 = resolvent_solve!(cache,plan,z,rhs2;adjoint=true)
            @test s3.converged
            N = 100
            br = zeros(ComplexF64,N); br[1:3] = rhs2
            ref = (conj(z)*I-Matrix(operator_block(plan,N,N;adjoint=true)))\br
            @test norm(s3.coefficients-ref[1:s3.active_n])/norm(ref) < 2e-14
            @test cache.isadjoint
            s4 = resolvent_solve!(cache,plan,z+0.1,rhs2)
            @test s4.converged
            @test cache.shift == z+0.1 && !cache.isadjoint
            @test resolvent_solve!(cache,plan,z,zeros(ComplexF64,4)).reason == :zero_rhs
            small = build_volterra_plan((x,y)->1.0;initial_capacity=16,max_capacity=16)
            @test !resolvent_solve!(QRCache(),small,0.01,ComplexF64[1]).converged
            zero_plan = build_volterra_plan((x,y)->0.0;initial_capacity=24,max_capacity=24)
            # Last feasible QR step: success must precede the capacity check.
            last_n = 24-(2zero_plan.lower+zero_plan.upper)
            last_rhs = zeros(ComplexF64,last_n); last_rhs[end]=1
            @test resolvent_solve!(QRCache(),zero_plan,1.0,last_rhs).converged
        end
    end
end

function validate(;output_dir=nothing)
    validate_adapter()
    validate_qr()
    validate_lanczos()
    validate_bessel(;output_dir)
    validate_refinement(;output_dir)
end

function validate_lanczos()
    @testset "operator Lanczos" begin
        @test isdefined(@__MODULE__, :continuous_pse)
        if isdefined(@__MODULE__, :continuous_pse)
            zero_plan = build_volterra_plan((x,y)->0.0)
            r0 = continuous_pse(zero_plan,0.7+0.2im)
            @test r0.status == :invariant_subspace
            @test r0.pse ≈ abs(0.7+0.2im) rtol=5e-15
            @test r0.lanczos_steps == 1
            @test continuous_pse(zero_plan,0).status == :spectral_point
            for z in (ComplexF64(NaN),ComplexF64(Inf),ComplexF64(1e-200))
                bad=continuous_pse(zero_plan,z)
                @test startswith(string(bad.status),"qr_")
                @test isnan(bad.pse) && isnan(bad.log10_pse) && !bad.plot_valid
            end
            p = build_volterra_plan(bessel_kernel)
            limited = continuous_pse(p,0.5+0.3im;options=PseOptions(p=2,max_cycles=1,tol_lanczos=1e-15))
            @test limited.status == :max_cycles
            @test isnan(limited.pse) && !limited.plot_valid
            restarted = continuous_pse(p,0.5+0.3im;options=PseOptions(p=4,max_cycles=15,tol_lanczos=1e-9))
            @test restarted.restart_cycles > 0
            @test restarted.plot_valid
            ref = svdvals((0.5+0.3im)*I-Matrix(operator_block(p,128,128)))[end]
            @test abs(restarted.pse/ref-1) < 1e-8
            fresh = continuous_pse(p,-0.5+0.3im;options=PseOptions(tol_lanczos=1e-9))
            @test abs(fresh.pse/restarted.pse-1) < 1e-8
            small = build_volterra_plan((x,y)->1.0;initial_capacity=24,max_capacity=24)
            failed = continuous_pse(small,0.01)
            @test startswith(string(failed.status),"qr_")
            @test !failed.plot_valid && isnan(failed.pse)
        end
    end
end

function validate_bessel(;output_dir=nothing)
    @testset "Bessel accuracy and references" begin
        plan = build_volterra_plan(bessel_kernel)
        @printf("kernel diagnostics: %s\n",string(plan.kernel_info))
        A128 = copy(plan.A)
        ensure_capacity!(plan,256)
        overlap = norm(plan.A[1:128,1:128]-A128)
        @test overlap < 1e-14
        J = spdiagm((-1.0).^(0:127))
        reflection = norm(A128'+J*A128*J)
        @test reflection < 2e-13
        C30 = complex_coefficients(bessel_kernel,30)
        C40 = complex_coefficients(bessel_kernel,40)
        A30,_ = normalized_matrix(C30,128,1.0)
        A40,_ = normalized_matrix(C40,128,1.0)
        delta30 = norm(A30-A128)
        delta40 = norm(A40-A30)
        @printf("overlap %.3e; reflection %.3e; interpolation matrix deltas %.3e / %.3e\n",overlap,reflection,delta30,delta40)
        Ctail=copy(C40)
        Ctail[1:size(plan.C_Khat,1),1:size(plan.C_Khat,2)] .= 0
        @printf("40x40 coefficient tail outside production block: %.3e\n",norm(Ctail))
        @test max(delta30,delta40) < 2e-13
        rng=MersenneTwister(1104)
        u=zeros(ComplexF64,40); u[[1,9,25,40]]=randn(rng,ComplexF64,4)
        action_error=norm(operator_block(plan,70,40)*u-quadrature_action(bessel_kernel,u,70;Q=140))
        @printf("higher mode quadrature action absolute error %.3e\n",action_error)
        @test action_error<3e-13
        av=operator_block(plan,64+plan.lower,64)
        u=randn(rng,ComplexF64,64); v=randn(rng,ComplexF64,64+plan.lower)
        @test dot(av*u,v) ≈ dot(u,operator_block(plan,64,64+plan.lower;adjoint=true)*v) rtol=3e-14
        for z in (0.5+0.3im,0.3-0.4im), adj in (false,true)
            rhs=randn(rng,ComplexF64,8)
            s=resolvent_solve!(QRCache(),plan,z,rhs;adjoint=adj)
            @test s.converged
            n=s.active_n; m=n+(adj ? plan.upper : plan.lower)
            residual=-operator_block(plan,m,n;adjoint=adj)*s.coefficients
            residual[1:n] .+= (adj ? conj(z) : z).*s.coefficients
            residual[1:8] .-= rhs
            actual=norm(residual)/norm(rhs)
            br=zeros(ComplexF64,256); br[1:8]=rhs
            ref=((adj ? conj(z) : z)*I-Matrix(operator_block(plan,256,256;adjoint=adj)))\br
            solution_error=norm(s.coefficients-ref[1:n])/norm(ref)
            @printf("QR z=%s adj=%s n=%d tail=%.3e actual=%.3e solution_error=%.3e\n",string(z),string(adj),n,s.relative_residual,actual,solution_error)
            @test actual<5e-13
            @test solution_error<5e-13
        end
        points=ComplexF64[-0.6-0.6im,0.6-0.6im,0.3-0.3im,0.1-0.15im,0.03-0.08im,
                          0.01-0.02im,0.2+0.2im,0+0.05im,0-0.1im,0-0.02im]
        lines=["x,y,pse_default,pse_tight,svd128,svd256,svd_relative_change,relative_error,roundoff_indicator,status,dof_max,steps"]
        for z in points
            rd=continuous_pse(plan,z)
            rt=continuous_pse(plan,z;options=PseOptions(tol_lanczos=1e-10))
            s128=svdvals(z*I-Matrix(A128))[end]
            s256=svdvals(z*I-Matrix(plan.A))[end]
            stability=abs(s128-s256)/s256
            rel=abs(rt.pse-s256)/s256
            @printf("reference z=%s pse=%.6e SVD128/256=%.6e/%.6e rel=%.3e indicator=%.3e %s\n",string(z),rt.pse,s128,s256,rel,rt.roundoff_indicator,string(rt.status))
            @test isfinite(rt.pse) && rt.pse>0
            @test rt.pse <= abs(z)*(1+1e-8)
            if s256>1e-8
                @test stability<2e-7
                @test rel<2e-7
                @test abs(rd.pse/s256-1)<2e-3
            end
            push!(lines,join((real(z),imag(z),rd.pse,rt.pse,s128,s256,stability,rel,rt.roundoff_indicator,rt.status,rt.dof_max,rt.lanczos_steps),","))
        end
        for z in (0.3-0.3im,0.2+0.2im)
            r=continuous_pse(plan,z;options=PseOptions(tol_lanczos=1e-10))
            alt=continuous_pse(plan,z;options=PseOptions(tol_lanczos=1e-10),u0=randn(rng,ComplexF64,25))
            reflected=continuous_pse(plan,-conj(z);options=PseOptions(tol_lanczos=1e-10))
            @test abs(alt.pse/r.pse-1)<2e-8
            @test abs(reflected.pse/r.pse-1)<2e-8
        end
        scaled=build_volterra_plan(bessel_kernel;operator_scale=2.0)
        @test continuous_pse(scaled,0.3+0.2im).pse ≈ continuous_pse(plan,0.6+0.4im).pse/2 rtol=2e-6
        if output_dir !== nothing
            mkpath(output_dir)
            write(joinpath(output_dir,"ex5_validation_references.csv"),join(lines,"\n")*"\n")
        end
    end
end

include(joinpath(@__DIR__, "ex5_precision.jl"))

end # module
