# Grid-only experiment. The production algorithms and all PseOptions stay unchanged.
# Run --pilot first; --local8 and --band16 are explicit, bounded follow-up stages.
include(joinpath(@__DIR__, "ex5_continuous_pseudospectrum.jl"))
using .Ex5ContinuousPseudospectrum
using LinearAlgebra, Printf, SHA
const E5 = Ex5ContinuousPseudospectrum
const OUT64 = joinpath(@__DIR__, "data", "float64_grid")
const STEM64 = "ex5_volterra_schur_besselj1"
const HEADER64 = "x,y,pse,log10_pse,dof_v,dof_w,dof_max,lanczos_steps,restart_cycles,qr_residual_v,qr_residual_w,ritz_residual,ritz_threshold,roundoff_indicator,status,plot_valid,operator_scale,raw_pse"
const DEFAULT_LEVELS = -13:-1

function read64(path)
    rows = Dict{Tuple{Float64,Float64},E5.PseResult}()
    open(path) do io
        @assert join(split(readline(io), ',')[1:18], ',') == HEADER64
        for line in eachline(io)
            c = split(line, ',') # Only ORIGINAL Float64 fields are accessed.
            f(k) = parse(Float64, c[k]); n(k) = parse(Int, c[k])
            rows[(f(1), f(2))] = E5.PseResult(pse=f(3), log10_pse=f(4),
                dof_v=n(5), dof_w=n(6), dof_max=n(7), lanczos_steps=n(8),
                restart_cycles=n(9), qr_residual_v=f(10), qr_residual_w=f(11),
                ritz_residual=f(12), ritz_threshold=f(13), roundoff_indicator=f(14),
                status=Symbol(c[15]), plot_valid=n(16)==1, operator_scale=f(17), raw_pse=f(18))
        end
    end
    rows
end

function write64(path, rows)
    open(path, "w") do io
        println(io, HEADER64)
        for ((x,y),r) in sort!(collect(rows); by=first)
            println(io, join((x,y,r.pse,r.log10_pse,r.dof_v,r.dof_w,r.dof_max,
                r.lanczos_steps,r.restart_cycles,r.qr_residual_v,r.qr_residual_w,
                r.ritz_residual,r.ritz_threshold,r.roundoff_indicator,r.status,
                Int(r.plot_valid),r.operator_scale,r.raw_pse), ','))
        end
    end
end

axes64(rows) = (sort!(unique(first.(keys(rows)))), sort!(unique(last.(keys(rows)))))
function bisect_axis(a)
    b = Vector{Float64}(undef, 2length(a)-1)
    b[1:2:end] = a; b[2:2:end] = (a[1:end-1] + a[2:end])/2
    b
end
log64(r) = r.plot_valid && isfinite(r.log10_pse) ? r.log10_pse : NaN

function sample!(rows, plan, x, y)
    get!(rows, (x,y)) do
        continuous_pse(plan, ComplexF64(x,y); options=PseOptions())
    end
end

function statistics(io, stage, rows, added, elapsed, allocated)
    println(io, "stage=$stage points=$(length(rows)) new=$added seconds=$elapsed allocated_bytes=$allocated peak_rss_bytes=$(Sys.maxrss()) retained_bytes=$(Base.summarysize(rows))")
    println(io, "valid=$(count(r->r.plot_valid,values(rows))) rejected=$(count(r->!r.plot_valid,values(rows))) nonfinite=$(count(r->!isfinite(r.pse),values(rows))) spectral=$(count(r->r.status==:spectral_point,values(rows)))")
    for s in sort!(unique(r.status for r in values(rows)); by=string)
        println(io, "status $s $(count(r->r.status==s,values(rows)))")
    end
end

# Extracted unchanged from the validated experiment below. Both the default
# run and the experiment use this SAME selection and parent-vertex reuse.
function refined_coordinates64(prior,px,py;full_grid=false)
    x,y=bisect_axis(px),bisect_axis(py)
    selected=Set{Tuple{Float64,Float64}}()
    if full_grid
        union!(selected,((xx,yy) for xx in x for yy in y))
    else
        for i in 1:length(px)-1,j in 1:length(py)-1
            all(haskey(prior,(px[ii],py[jj])) for ii in i:i+1 for jj in j:j+1) || continue
            rr=[prior[(px[ii],py[jj])] for ii in i:i+1 for jj in j:j+1]
            zz=log64.(rr); finite=filter(isfinite,zz)
            active=any(l->!isempty(finite) && minimum(finite)<=l<=maximum(finite),(-12,-13))
            edge=any(r->!r.plot_valid,rr) && !isempty(finite) && minimum(finite)<-10
            if active || edge
                for ii in max(1,2i-3):min(length(x),2i+3), jj in max(1,2j-3):min(length(y),2j+3)
                    push!(selected,(x[ii],y[jj]))
                end
            end
        end
    end
    x,y,selected
end

function refine64(plan,prior,px,py;full_grid=false,progress=true)
    x,y,selected=refined_coordinates64(prior,px,py;full_grid)
    rows=Dict(k=>prior[k] for k in selected if haskey(prior,k))
    for (n,(xx,yy)) in enumerate(sort!(collect(selected)))
        sample!(rows,plan,xx,yy)
        progress && n%4000==0 && (println("Float64 refinement $n/$(length(selected))");flush(stdout))
    end
    rows,x,y
end

function grid64(rows)
    x,y=axes64(rows)
    z=fill(NaN,length(y),length(x))
    for ((xx,yy),r) in rows
        z[searchsortedfirst(y,yy),searchsortedfirst(x,xx)]=log64(r)
    end
    (;x,y,z)
end

"""Compute without reading ANY CSV/reference file. Only grid sizes vary in quick mode."""
function compute_default64(;quick=false,progress=true)
    BLAS.set_num_threads(1)
    plan=build_volterra_plan(bessel_kernel)
    x=collect(range(-0.4,0.4;length=quick ? 24 : 320))
    y=collect(range(-0.5,0.2;length=quick ? 22 : 300))
    raw=continuous_pse_grid(plan,x,y;options=PseOptions(),progress)
    main=Dict((xx,yy)=>raw[j,i] for (i,xx) in enumerate(x) for (j,yy) in enumerate(y))
    lx,ly = quick ? ([-2.,0.,2.].*(0.8/319/4),[-34.,-33.,-32.].*(0.7/299/4)) : E5.local_axes(x,y,raw)
    E5.ensure_capacity!(plan,512)
    local_raw=continuous_pse_grid(plan,lx,ly;options=PseOptions(),progress)
    prior=Dict((xx,yy)=>local_raw[j,i] for (i,xx) in enumerate(lx) for (j,yy) in enumerate(ly))
    local8=prior
    for stage in (8,16,32)
        # Each validated experiment stage started with the same default plan.
        plan=build_volterra_plan(bessel_kernel); E5.ensure_capacity!(plan,512)
        prior,lx,ly=refine64(plan,prior,lx,ly;full_grid=stage==8,progress)
        stage==8 && (local8=prior)
    end
    @assert eltype(plan.C_Khat)==ComplexF64 && eltype(plan.A)==ComplexF64
    @assert !isdefined(E5,:Ex5HighPrecision)
    (;main,local8,bands=prior)
end

function main64(args=ARGS)
    length(args)==1 && args[1] in ("--pilot", "--local8", "--band16", "--band32", "--verify") || error("Choose --pilot, --local8, --band16, --band32 or --verify")
    mkpath(OUT64); BLAS.set_num_threads(1)
    basepath = joinpath(OUT64, "local4.csv")
    base = read64(basepath); x4,y4 = axes64(base)
    @assert (length(x4),length(y4)) == (101,100)
    build = @timed build_volterra_plan(bessel_kernel)
    plan = build.value
    @assert eltype(plan.C_Khat) == ComplexF64 && eltype(plan.A) == ComplexF64
    E5.ensure_capacity!(plan,512) # Same preparation as existing refinement_run.
    # Warm up on a reused point, checking compatibility with frozen raw results.
    key = (x4[1],y4[1]); check = continuous_pse(plan,ComplexF64(key...))
    @assert abs(check.pse/base[key].pse-1) < 1e-12
    @assert check.plot_valid == base[key].plot_valid
    stage = args[1][3:end]
    open(joinpath(OUT64,stage*"_summary.txt"),"w") do io
        println(io,"Julia $(VERSION); options=$(PseOptions()); assembly_seconds=$(build.time)")
        println(io,"C_Khat=$(size(plan.C_Khat)); A_type=$(eltype(plan.A)); BLAS_threads=$(BLAS.get_num_threads())")
        if stage == "verify"
            # Repeat fixed coordinates: sampling density cannot alter their values.
            probes=Dict{Tuple{Float64,Float64},E5.PseResult}()
            for target in ((0.0,-0.02),(0.0,-0.0177),(0.0,-0.016),(0.006,-0.01),(-0.006,-0.01))
                k=(x4[argmin(abs.(x4.-target[1]))],y4[argmin(abs.(y4.-target[2]))])
                r=sample!(probes,plan,k...); old=base[k]
                @assert r.status==old.status && r.plot_valid==old.plot_valid
                @assert isequal(r.pse,old.pse)
                println(io,"replayed_exactly=$k status=$(r.status) valid=$(r.plot_valid)")
            end
            @assert PseOptions().C_L*eps(Float64)>1e-14
            @assert PseOptions()==PseOptions(20,10,1e-3,eps(Float64),100.0,true,1,0,true)
            # Independent coordinates taken from the FROZEN validation log.
            # These probes are written separately and never used by plot generation.
            for k in ((0.0,-0.01970966271249544),(0.0,-0.017702637989553693),
                      (0.0,-0.016040742034459148),(0.004,-0.015086873926082232),
                      (0.0,-0.02),(0.0,-0.016))
                r=sample!(probes,plan,k...)
                println(io,"frozen_reference_probe=$k pse=$(r.pse) status=$(r.status) valid=$(r.plot_valid)")
            end
            write64(joinpath(OUT64,"verification_samples.csv"),probes)
            println(io,"verification assertions passed")
        elseif stage == "pilot"
            # Frozen Float64 inputs and the original baseline hash manifest
            # are preserved; a pilot replay only updates its own diagnostics.
            axis = Dict(k=>r for (k,r) in base if k[1]==0.0)
            nold = length(axis)
            timed = @timed open(joinpath(OUT64,"axis_convergence.csv"),"w") do c
                println(c,"factor,level,left_y,right_y,raw_crossing,valid_crossing,left_indicator,right_indicator")
                # Refine only the three cells bracketing the target levels. No reference coordinates used.
                for factor in (4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384)
                    ys = sort!(last.(collect(keys(axis))))
                    pending = Float64[]
                    for level in (-12,-13,-14)
                        for j in 1:length(ys)-1
                            a,b = axis[(0.0,ys[j])],axis[(0.0,ys[j+1])]
                            if isfinite(a.log10_pse) && isfinite(b.log10_pse) && a.log10_pse>=level>=b.log10_pse && ys[j+1]<0
                                cross=ys[j]+(ys[j+1]-ys[j])*(level-a.log10_pse)/(b.log10_pse-a.log10_pse)
                                valid=a.plot_valid && b.plot_valid ? cross : NaN
                                println(c,join((factor,level,ys[j],ys[j+1],cross,valid,a.roundoff_indicator,b.roundoff_indicator),','))
                                push!(pending,(ys[j]+ys[j+1])/2); break
                            end
                        end
                    end
                    factor<16384 && foreach(y->sample!(axis,plan,0.0,y),unique(pending))
                end
            end
            write64(joinpath(OUT64,"axis_samples.csv"),axis)
            statistics(io,stage,axis,length(axis)-nold,timed.time,timed.bytes)
        else
            prior = stage=="local8" ? base : read64(joinpath(OUT64,stage=="band16" ? "local8.csv" : "band16.csv"))
            px,py=x4,y4
            for _ in 1:(stage=="local8" ? 0 : stage=="band16" ? 1 : 2)
                px,py=bisect_axis(px),bisect_axis(py)
            end
            x,y,selected=refined_coordinates64(prior,px,py;full_grid=stage=="local8")
            rows=Dict(k=>prior[k] for k in selected if haskey(prior,k)); nold=length(rows)
            timed=@timed for (n,(xx,yy)) in enumerate(sort!(collect(selected)))
                sample!(rows,plan,xx,yy)
                n%2000==0 && (@printf("%s %d/%d elapsed %.1fs\n",stage,n,length(selected),time()-started64);flush(stdout))
            end
            write64(joinpath(OUT64,stage*".csv"),rows)
            statistics(io,stage,rows,length(rows)-nold,timed.time,timed.bytes)
            println(io,"grid_shape=$(length(x))x$(length(y)); prior_reused=$nold; max_capacity=$(plan.capacity)")
        end
        @assert !isdefined(E5,:Ex5HighPrecision) # BigFloat specialization was NEVER instantiated.
        println(io,"high_precision_module_instantiated=false")
    end
    print(read(joinpath(OUT64,stage*"_summary.txt"),String))
end

const started64=time()
if abspath(PROGRAM_FILE) == @__FILE__
    main64()
end
