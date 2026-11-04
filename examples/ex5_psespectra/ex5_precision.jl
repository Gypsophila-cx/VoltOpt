# Example-local precision specialization. No Float64 matrix is promoted and no
# alternative kernel assembly is introduced. The current VoltMat_Leg source
# and this example's QR/Lanczos definitions are evaluated with BigFloat scalar
# arithmetic in an isolated module. The production source is never modified.

hp_div(a::Integer,b::Integer) = BigFloat(a)/BigFloat(b)
hp_div(a,b) = a/b
hp_sqrt(a::Integer) = sqrt(BigFloat(a))
hp_sqrt(a) = sqrt(a)

function hp_eigen(A)
    B=Matrix(A); n=size(B,1)
    V=Matrix{eltype(B)}(I,n,n)
    for sweep in 1:80
        off=maximum((abs(B[i,j]) for j in 2:n for i in 1:j-1);init=zero(eltype(B)))
        off <= 8eps(BigFloat)*maximum(abs,B;init=one(BigFloat)) && break
        for q in 2:n, p in 1:q-1
            b=B[p,q]
            abs(b)<=eps(BigFloat)*max(abs(B[p,p]),abs(B[q,q])) && continue
            iszero(b) && continue
            tau=(B[q,q]-B[p,p])/(2b)
            t=(tau>=0 ? one(tau) : -one(tau))/(abs(tau)+sqrt(1+tau*tau))
            c=inv(sqrt(1+t*t)); s=t*c
            app,aqq=B[p,p],B[q,q]
            B[p,p]=app-t*b; B[q,q]=aqq+t*b
            B[p,q]=B[q,p]=0
            for k in 1:n
                if k!=p && k!=q
                    a,d=B[k,p],B[k,q]
                    B[k,p]=B[p,k]=c*a-s*d
                    B[k,q]=B[q,k]=s*a+c*d
                end
                a,d=V[k,p],V[k,q]
                V[k,p]=c*a-s*d; V[k,q]=s*a+c*d
            end
        end
        sweep==80 && error("high-precision symmetric Jacobi eigensolver did not converge")
    end
    idx=sortperm(diag(B))
    (;values=diag(B)[idx],vectors=V[:,idx])
end

function precision_expression(x)
    x===:Float64 && return :BigFloat
    x===:ComplexF64 && return :(Complex{BigFloat})
    x isa AbstractFloat && return :(parse(BigFloat,$(string(x))))
    x isa Expr || return x
    y=Expr(x.head,map(precision_expression,x.args)...)
    if y.head==:call
        y.args[1]===:/ && (y.args[1]=GlobalRef(@__MODULE__,:hp_div))
        y.args[1]===:sqrt && (y.args[1]=GlobalRef(@__MODULE__,:hp_sqrt))
        y.args[1]===:eigen && (y.args[1]=GlobalRef(@__MODULE__,:hp_eigen))
        y.args[1]===Symbol("./") && return Expr(:.,GlobalRef(@__MODULE__,:hp_div),Expr(:tuple,y.args[2:end]...))
    elseif y.head==:. && y.args[1]===:sqrt
        y.args[1]=GlobalRef(@__MODULE__,:hp_sqrt)
    end
    y
end

function precision_module()
    isdefined(@__MODULE__,:Ex5HighPrecision) && return Ex5HighPrecision
    backend_path=joinpath(@__DIR__,"..","..","src","VoltMat","voltmat_leg.jl")
    backend=precision_expression(Meta.parse(read(backend_path,String)))
    source=first(split(read(joinpath(@__DIR__,"ex5_continuous_pseudospectrum.jl"),String),"# Independent quadrature";limit=2))*"\nend"
    source=replace(source,"module Ex5ContinuousPseudospectrum"=>"module Ex5HighPrecision")
    source=replace(source,"include(joinpath(@__DIR__, \"..\", \"..\", \"src\", \"VoltMat\", \"voltmat_leg.jl\"))"=>"")
    core=precision_expression(Meta.parse(source))
    pushfirst!(core.args[3].args,backend)
    Core.eval(@__MODULE__,core)
    Ex5HighPrecision
end

function bessel_kernel_big(x,y)
    t=(2*(x-y)+x*y)/2
    term=t; result=t
    for k in 1:300
        term *= -t*t/(k*(k+1))
        result += term
        abs(term)<=eps(BigFloat)*max(abs(result),one(BigFloat)) && return -im*result
    end
    error("Bessel series did not converge")
end

function high_precision_plan(;bits=128,interpolation_n=36,capacity=256,kernel_tol="1e-27")
    m=precision_module()
    setprecision(BigFloat,bits) do
        Base.invokelatest(m.build_volterra_plan,bessel_kernel_big;
            kernel_tol=BigFloat(kernel_tol),interpolation_n,
            initial_capacity=capacity,max_capacity=2048)
    end
end

function high_precision_pse(plan,z;bits=128,tol=1e-10,seed=0,tol_solve="1e-28",witness=nothing)
    m=precision_module()
    setprecision(BigFloat,bits) do
        o=Base.invokelatest(m.PseOptions;p=30,max_cycles=12,
            tol_lanczos=BigFloat(tol),tol_solve=BigFloat(tol_solve),C_L=BigFloat(100))
        u=seed==0 ? ones(Complex{BigFloat},20) : Complex{BigFloat}.(randn(MersenneTwister(seed),ComplexF64,23))
        Base.invokelatest(m.continuous_pse,plan,Complex{BigFloat}(z);options=o,u0=u,witness)
    end
end

# A bound is deliberately NOT stored in pse: for any nonzero finite vector v,
# rho(z) <= ||(zI-A)v||/||v||. Evaluating this with the independently rebuilt
# high-precision matrix can classify the deep interior even when Float64
# cannot determine rho itself. The 1e-25 kernel allowance is checked against
# the higher-resolution/high-precision construction in validate_refinement.
function sublevel_bound(hp,plan,z)
    s=resolvent_solve!(QRCache(),plan,z,ones(ComplexF64,20)/sqrt(20))
    s.converged && !isempty(s.coefficients) || return Inf
    witness_bound(hp,z,s.coefficients)
end

function witness_bound(hp,z,coefficients)
    isempty(coefficients) && return Inf
    setprecision(BigFloat,128) do
        v=Complex{BigFloat}.(coefficients); v./=norm(v)
        n=length(v); m=n+hp.lower
        Base.invokelatest(precision_module().ensure_capacity!,hp,m) || return Inf
        r=-(hp.A[1:m,1:n]*v)
        r[1:n] .+= Complex{BigFloat}(z).*v
        Float64(norm(r)+BigFloat("1e-25"))
    end
end

mutable struct RefinedPoint
    initial::PseResult
    retry::PseResult
    final::PseResult
    plot_log10::Float64
    source::Symbol
    precision_bits::Int
    upper_bound::Float64
    resolution_mask::Bool
end

function RefinedPoint(r::PseResult)
    # -Inf at the spectral point has no finite log-interpolation value. A
    # sentinel such as -16 would fabricate the position of a tiny cusp.
    r.status==:spectral_point && return RefinedPoint(r,PseResult(),r,NaN,:spectral_point,64,0.0,false)
    RefinedPoint(r,PseResult(),r,r.plot_valid ? r.log10_pse : NaN,
                 r.plot_valid ? :float64 : :unresolved,64,NaN,false)
end

function narrow_result(r)
    PseResult((convert(T,getfield(r,n)) for (n,T) in zip(fieldnames(PseResult),fieldtypes(PseResult)))...)
end

function precision_failure(h)
    values=NamedTuple{fieldnames(PseResult)}(Tuple(getfield(h,n) for n in fieldnames(PseResult)))
    PseResult(;merge(values,(pse=NaN,log10_pse=NaN,status=:precision_floor,
                            plot_valid=false,raw_pse=h.pse))...)
end

function rescue_point!(r,plan,hp,z;retry=false,force=false)
    z==0 && return r
    if retry
        o=PseOptions(p=40,max_cycles=20,tol_lanczos=1e-10,tol_solve=eps()/32,
                     min_steps=4,solve_min_n=128,roundoff_stop=false)
        r.retry=continuous_pse(plan,z;options=o,u0=randn(MersenneTwister(1104),ComplexF64,23))
    end
    # Never convert an invalid Ritz value into a positive pse. A separate
    # variational bound only labels points well below ALL requested contours.
    r.upper_bound=sublevel_bound(hp,plan,z)
    if r.upper_bound<1e-15 && !force
        r.final=PseResult(status=:bounded_below_levels,operator_scale=plan.operator_scale)
        r.plot_log10=NaN
        r.source=:sublevel_bound
        r.precision_bits=128
        return r
    end
    witness=Ref(Complex{BigFloat}[])
    h=narrow_result(high_precision_pse(hp,z;witness))
    r.upper_bound=min(r.upper_bound,witness_bound(hp,z,witness[]))
    if isfinite(h.pse) && h.pse>1e-20 && h.plot_valid
        r.final=h; r.plot_log10=h.log10_pse; r.source=:rescue128; r.precision_bits=128
    elseif r.upper_bound<1e-15
        r.final=precision_failure(h); r.plot_log10=NaN; r.source=:sublevel_bound; r.precision_bits=128
    else
        r.final=precision_failure(h); r.plot_log10=NaN; r.source=:unresolved; r.precision_bits=128
    end
    r
end

function mixed_contour_cells(x,y,records;levels=-14:-7)
    cells=Tuple{Int,Int}[]
    for i in 1:length(x)-1,j in 1:length(y)-1
        rr=(records[j,i],records[j+1,i],records[j,i+1],records[j+1,i+1])
        any(r->!isfinite(r.plot_log10),rr) || continue
        # Bounds only classify below/above; they are NEVER contour samples.
        for level in levels
            low=any(r->(isfinite(r.plot_log10)&&r.plot_log10<level) ||
                       (isfinite(r.upper_bound)&&r.upper_bound<10.0^level) ||
                       r.source==:spectral_point,rr)
            high=any(r->isfinite(r.plot_log10)&&r.plot_log10>=level,rr)
            if low&&high
                push!(cells,(j,i));break
            end
        end
    end
    cells
end

function rescue_contour_cells!(records,plan,hp,x,y)
    cells=mixed_contour_cells(x,y,records)
    vertices=Set{Tuple{Int,Int}}()
    for (j,i) in cells, v in ((j,i),(j+1,i),(j,i+1),(j+1,i+1))
        records[v...].source==:sublevel_bound && push!(vertices,v)
    end
    println("targeted boundary rescue: ",length(vertices)," previously bounded vertices");flush(stdout)
    for (k,(j,i)) in enumerate(sort!(collect(vertices)))
        rescue_point!(records[j,i],plan,hp,x[i]+im*y[j];force=true)
        k%10==0 && (println("boundary rescue ",k,"/",length(vertices));flush(stdout))
    end
    mixed_contour_cells(x,y,records)
end

function mask_unresolved_cusp!(records,x,y,cells)
    # Tiny disconnected contour fragments inside an unresolved cell cluster
    # are not stable under grid refinement. Exclude this cluster from the
    # plot only; final/initial numerical values and their provenance survive.
    isempty(cells) && return 0
    xmin=minimum(x[i] for (j,i) in cells); xmax=maximum(x[i+1] for (j,i) in cells)
    ymin=minimum(y[j] for (j,i) in cells); ymax=maximum(y[j+1] for (j,i) in cells)
    for i in eachindex(x),j in eachindex(y)
        r=records[j,i]
        if xmin<=x[i]<=xmax && ymin<=y[j]<=ymax && isfinite(r.plot_log10)
            r.plot_log10=NaN; r.resolution_mask=true
        end
    end
    count(r->r.resolution_mask,records)
end

function rescue_grid!(records,plan,hp,x,y;main_grid=false)
    candidates=[(j,i) for i in eachindex(x) for j in eachindex(y)
                if records[j,i].initial.status!=:spectral_point &&
                   # A decade of margin above the highest target low level
                   # (1e-12). Validated Float64 errors outside this region are
                   # much smaller than the local spatial discretization error.
                   (!records[j,i].initial.plot_valid || records[j,i].initial.pse<1e-11)]
    started=time()
    for (k,(j,i)) in enumerate(candidates)
        r=records[j,i]
        rescue_point!(r,plan,hp,x[i]+im*y[j];retry=main_grid && !r.initial.plot_valid,
                      force=main_grid && r.initial.status==:invalid_ritz_value)
        if k%10==0 || k==length(candidates)
            @printf("rescue %d/%d; %.1fs; HP values %d; sublevel bounds %d\n",k,length(candidates),time()-started,
                count(r->r.source==:rescue128,records),count(r->r.source==:sublevel_bound,records));flush(stdout)
        end
    end
    length(candidates)
end

function local_axes(x,y,results;factor=4)
    # The low 1e-12..1e-14 contours determine the centre; the 1e-7 envelope
    # and a three-main-cell guard allow entire levels -14..-7 on ONE grid.
    indices=findall(r->(!isfinite(r.pse) || (r.pse>0 && r.pse<=1e-7)),results)
    dx=(last(x)-first(x))/(length(x)-1); dy=(last(y)-first(y))/(length(y)-1)
    xmin=isempty(indices) ? -0.025 : minimum(x[I[2]] for I in indices)
    xmax=isempty(indices) ? 0.025 : maximum(x[I[2]] for I in indices)
    ymin=isempty(indices) ? -0.04 : minimum(y[I[1]] for I in indices)
    ymax=isempty(indices) ? 0.01 : maximum(y[I[1]] for I in indices)
    hx=dx/factor; hy=dy/factor
    # Symmetric x and zero-anchored y include the exact spectral point.
    mx=ceil(Int,(max(abs(xmin),abs(xmax))+3dx)/hx)
    lo=floor(Int,(min(ymin,-dy)-3dy)/hy)
    hi=ceil(Int,(max(ymax,dy)+3dy)/hy)
    collect(-mx:mx).*hx,collect(lo:hi).*hy
end

function refinement_run(plan,x,y,results;quick=false)
    started=time()
    records=RefinedPoint.(results)
    hp=high_precision_plan()
    ensure_capacity!(plan,512)
    main_candidates=rescue_grid!(records,plan,hp,x,y;main_grid=true)
    # Quick still samples the low contours, at a modest local 0.002 spacing.
    if quick
        lx=collect(-20:20).*0.002; ly=collect(-30:10).*0.002
    else
        lx,ly=local_axes(x,y,results)
    end
    local_raw=continuous_pse_grid(plan,lx,ly;progress=true)
    local_records=RefinedPoint.(local_raw)
    local_candidates=rescue_grid!(local_records,plan,hp,lx,ly)
    excluded=rescue_contour_cells!(local_records,plan,hp,lx,ly)
    # No blending: use a whole level from either main or local data. Every
    # local boundary must be above the highest local level (-7).
    boundary=vcat(local_records[1,:],local_records[end,:],local_records[:,1],local_records[:,end])
    all(r->isfinite(r.plot_log10)&&r.plot_log10>-7,boundary) || error("local grid does not contain all low contour levels")
    checks=Tuple{Int,Float64,Float64,Float64}[]
    ix=argmin(abs.(lx)); hy=ly[2]-ly[1]
    for level in (-12,-13,-14)
        fine=contour_axis_crossing(ly,local_records[:,ix],level)
        coarse=contour_axis_crossing(ly[1:2:end],local_records[1:2:end,ix],level)
        root=imag(contour_reference_point(hp,level))
        @assert isfinite(fine)&&isfinite(coarse)
        @assert abs(fine-root)<hy/2 && abs(coarse-fine)<hy/2
        push!(checks,(level,fine,coarse,root))
    end
    symmetry=maximum((abs(local_records[j,i].final.pse/local_records[j,end+1-i].final.pse-1)
        for i in eachindex(lx) for j in eachindex(ly)
        if local_records[j,i].source in (:float64,:rescue128) && local_records[j,end+1-i].source in (:float64,:rescue128));init=0.0)
    @assert symmetry<1e-8
    mask_unresolved_cusp!(local_records,lx,ly,excluded)
    (;records,lx,ly,local_records,hp,main_candidates,local_candidates,checks,excluded,symmetry,
      seconds=time()-started,interpolated=0)
end

function contour_axis_crossing(y,records,level)
    # Lower imaginary-axis crossing, separated from the unresolved microscopic
    # cusp at zero. Used for coarse/fine position checks, not a rho substitute.
    for j in 1:length(y)-1
        a,b=records[j].plot_log10,records[j+1].plot_log10
        if isfinite(a)&&isfinite(b)&&a>=level>=b && y[j+1]<0
            return y[j]+(y[j+1]-y[j])*(level-a)/(b-a)
        end
    end
    NaN
end

function refinement_summary(io,ref)
    allr=vcat(vec(ref.records),vec(ref.local_records))
    println(io,"local grid: ",(length(ref.lx),length(ref.ly)))
    println(io,"local region: ",((first(ref.lx),last(ref.lx)),(first(ref.ly),last(ref.ly))))
    println(io,"local spacing: ",(ref.lx[2]-ref.lx[1],ref.ly[2]-ref.ly[1]))
    println(io,"initial abnormal main/local: ",(count(r->!r.initial.plot_valid,ref.records),count(r->!r.initial.plot_valid&&r.initial.status!=:spectral_point,ref.local_records)))
    println(io,"rescue candidates main/local: ",(ref.main_candidates,ref.local_candidates))
    println(io,"rescue recovered point values: ",count(r->r.source==:rescue128,allr))
    for (name,rr) in (("main",ref.records),("local",ref.local_records))
        abnormal=[r for r in rr if !r.initial.plot_valid && r.initial.status!=:spectral_point]
        println(io,"initial abnormal ",name," -> recovered/bounded/unclassified: ",
            (count(r->r.source==:rescue128,abnormal),count(r->r.source==:sublevel_bound,abnormal),
             count(r->r.source==:unresolved,abnormal)))
    end
    println(io,"deep interior classified by upper bounds (rho unresolved): ",count(r->r.source==:sublevel_bound,allr))
    println(io,"unclassified unresolved points: ",count(r->r.source==:unresolved,allr))
    println(io,"final unresolved rho values (excluding known z=0): ",count(r->r.source in (:sublevel_bound,:unresolved),allr))
    println(io,"final numerical plot samples main/local: ",(count(r->isfinite(r.plot_log10),ref.records),count(r->isfinite(r.plot_log10),ref.local_records)))
    println(io,"plot interpolation points: ",ref.interpolated)
    println(io,"valid numerical samples excluded only for unresolved cusp geometry: ",count(r->r.resolution_mask,allr))
    println(io,"refinement/rescue seconds: ",ref.seconds)
    for (l,fine,coarse,root) in ref.checks
        println(io,"level 1e",l," lower-axis fine/coarse/HP root: ",(fine,coarse,root)," fine-root error ",abs(fine-root)," fine-coarse change ",abs(fine-coarse))
    end
    println(io,"local reflected-pair max relative difference: ",ref.symmetry)
    println(io,"excluded contour-active cells touching unresolved/spectral points: ",length(ref.excluded))
    if !isempty(ref.excluded)
        println(io,"unsupported contour-cell extent: ",((minimum(ref.lx[i] for (j,i) in ref.excluded),maximum(ref.lx[i+1] for (j,i) in ref.excluded)),
            (minimum(ref.ly[j] for (j,i) in ref.excluded),maximum(ref.ly[j+1] for (j,i) in ref.excluded))))
    end
    println(io,"No grid seam: entire levels -14:-7 use local grid; -6:-1 use main grid.")
    println(io,"1e-14: precision verified at representative points by 128/192-bit rebuilds and independent dense QR; spatial accuracy remains limited by local cell size, especially the microscopic cusp at zero.")
    println(io,"Sublevel bounds and the exact spectral point remain masked; no finite log sentinel, smoothing, or contour cap is inserted.")
end

function dense_precision_reference(plan,z,N;bits=192)
    setprecision(BigFloat,bits) do
        B=Complex{BigFloat}(z)*Matrix{Complex{BigFloat}}(I,N,N)-Matrix(plan.A[1:N,1:N])
        F=qr(B); G=qr(Matrix(B'))
        u=ones(Complex{BigFloat},N);u./=norm(u)
        last=BigFloat(Inf); value=last
        for k in 1:12
            v=F\u; w=G\v
            theta=real(dot(u,w)); value=inv(sqrt(theta))
            abs(value/last-1)<BigFloat("1e-25") && return value
            u=w/norm(w); last=value
        end
        error("independent dense QR reference did not converge")
    end
end

function contour_reference_point(hp,level;x=0.0)
    a,b=-0.028,-0.008
    fa=Float64(high_precision_pse(hp,x+im*a).log10_pse)-level
    fb=Float64(high_precision_pse(hp,x+im*b).log10_pse)-level
    fa>0 && fb<0 || error("reference contour root is not bracketed")
    y=(a+b)/2
    for k in 1:18
        # Bracketed secant; a midpoint step avoids endpoint stagnation.
        y=clamp((a*fb-b*fa)/(fb-fa),a+0.05*(b-a),b-0.05*(b-a))
        f=Float64(high_precision_pse(hp,x+im*y).log10_pse)-level
        abs(f)<1e-8 && return x+im*y
        f>0 ? ((a,fa)=(y,f)) : ((b,fb)=(y,f))
    end
    abs(b-a)<1e-9 || error("reference contour position did not stabilize")
    x+im*y
end

function validate_refinement(;output_dir=nothing)
    @testset "precision rescue and local contours" begin
        hp=high_precision_plan()
        reference=high_precision_plan(bits=192,interpolation_n=48,capacity=384,kernel_tol="1e-39")
        delta=norm(hp.A-reference.A[1:hp.capacity,1:hp.capacity])
        println("128/192-bit operator difference: ",delta);flush(stdout)
        @test delta<BigFloat("1e-25")
        setprecision(BigFloat,128) do
            m=precision_module()
            p=Base.invokelatest(m.build_volterra_plan,(x,y)->one(BigFloat);
                kernel_tol=BigFloat("1e-27"),interpolation_n=8,initial_capacity=32)
            @test abs(p.A[2,1]-inv(sqrt(BigFloat(3))))<BigFloat("1e-34")
            for (x,t) in ((-0.8,-0.4),(0.1,0.6),(0.9,-0.7),(0.99,0.95))
                xb,tb=BigFloat(x),BigFloat(t)
                px=Base.invokelatest(m.VoltMat_Leg.legendre_values,xb,size(hp.C_Khat,1)-1)
                pt=Base.invokelatest(m.VoltMat_Leg.legendre_values,tb,size(hp.C_Khat,2)-1)
                err=abs(sum(px.*(hp.C_Khat*pt))-bessel_kernel_big(xb,(xb+1)*tb/2+(xb-1)/2))
                println("high precision physical-kernel sample error: ",err)
                @test err<BigFloat("1e-25")
            end
        end
        p64=build_volterra_plan(bessel_kernel;initial_capacity=512,max_capacity=16384)
        old_points=ComplexF64[]
        for x in (-0.006112852664576803,0.006112852664576803), y in (-0.01096989966555184,-0.007424749163879599,-0.0038795986622073577)
            push!(old_points,x+im*y)
        end
        for x in (-0.0020376175548589342,0.0020376175548589342), y in (-0.01451505016722408,-0.01096989966555184,-0.007424749163879599,-0.0038795986622073577,-0.00033444816053511704)
            push!(old_points,x+im*y)
        end
        for z in old_points
            r=RefinedPoint(continuous_pse(p64,z))
            rescue_point!(r,p64,hp,z;retry=true,force=r.initial.status==:invalid_ritz_value)
            println("old abnormal z=",z," initial=",r.initial.status," retry64=",(r.retry.pse,r.retry.status,r.retry.lanczos_steps),
                " final=",(r.final.pse,r.final.status)," source=",r.source," upper_bound=",r.upper_bound);flush(stdout)
            @test r.source in (:rescue128,:sublevel_bound)
        end
        for (level,x) in ((-12,0.0),(-13,0.0),(-14,0.0),(-14,0.004))
            z=contour_reference_point(hp,level;x)
            a=high_precision_pse(hp,z)
            b=high_precision_pse(reference,z;bits=192,tol=1e-14,tol_solve="1e-40",seed=77)
            c=dense_precision_reference(reference,z,128)
            d=dense_precision_reference(reference,z,160)
            opposite=high_precision_pse(hp,-conj(z);seed=31)
            tight=high_precision_pse(hp,z;tol=1e-13,tol_solve="1e-32",seed=17)
            println("contour 1e",level," z=",z," hp128=",Float64(a.pse)," hp192=",Float64(b.pse),
                " dense128/160=",(Float64(c),Float64(d))," relative precision difference=",Float64(abs(a.pse/b.pse-1)),
                " tightened/seed difference=",Float64(abs(tight.pse/a.pse-1)));flush(stdout)
            @test abs(a.pse/b.pse-1)<1e-8
            @test abs(c/d-1)<1e-12
            @test abs(b.pse/d-1)<1e-10
            @test abs(opposite.pse/a.pse-1)<1e-9
            @test abs(tight.pse/a.pse-1)<1e-9
            @test abs(log10(Float64(a.pse))-level)<1e-7
        end
        # Guard against interpreting a sublevel bound as an estimated pse.
        zz=0.0020376175548589342-0.0038795986622073577im
        rr=RefinedPoint(continuous_pse(p64,zz))
        rescue_point!(rr,p64,hp,zz)
        @test rr.source==:sublevel_bound && rr.upper_bound<1e-15
        @test isnan(rr.final.pse) && isnan(rr.plot_log10)
        @test isnan(RefinedPoint(PseResult(pse=0,log10_pse=-Inf,status=:spectral_point)).plot_log10)
        x=collect(range(-0.4,0.4;length=320)); y=collect(range(-0.5,0.2;length=300))
        sample=fill(PseResult(pse=1.0),300,320)
        sample[210,160]=PseResult(pse=1e-14)
        lx,ly=local_axes(x,y,sample)
        @test 0 in lx && 0 in ly && lx == -reverse(lx)
        @test lx[2]-lx[1] < (x[2]-x[1])/3
        testgrid=RefinedPoint.(fill(PseResult(pse=1e-14,log10_pse=-14,plot_valid=true),3,3))
        @test mask_unresolved_cusp!(testgrid,[-1.,0.,1.],[-1.,0.,1.],[(1,1)])==4
        @test all(r->r.final.pse==1e-14,testgrid)
        @test all(r->r.initial.pse==1e-14,testgrid)
        @test count(r->isnan(r.plot_log10),testgrid)==4
        @test count(r->r.source==:float64,testgrid)==9
    end
end
