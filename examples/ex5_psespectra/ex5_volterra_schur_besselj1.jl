# ex5_volterra_schur_besselj1.jl
# The historical "schur" filename is retained for command/output compatibility.
# Production: VoltMat_Leg -> orthonormal L2 -> adaptive QR -> operator Lanczos.
# Reference: Deng, Liu, Xu, DOI 10.1137/24M1720135, Algorithms 2.1/3.1, (4.41).
ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
const THIS_DIR = @__DIR__
const DATA_DIR = joinpath(THIS_DIR, "data")
const FIGURES_DIR = joinpath(THIS_DIR, "figures")
include(joinpath(THIS_DIR, "ex5_float64_grid.jl"))
include(joinpath(THIS_DIR, "ex5_validate_float64.jl"))
using .Ex5ContinuousPseudospectrum
using LinearAlgebra, Printf, Plots
using Plots.PlotMeasures

const nptx = 320
const npty = 300
const ax = (-0.4, 0.4)
const ay = (-0.5, 0.2)
const OUTPUT_STEM = "ex5_volterra_schur_besselj1"

function savefig_pdf_png(fig, pdf_path::AbstractString)
    png_path = replace(pdf_path, r"\.pdf$" => ".png")
    savefig(fig, pdf_path)
    savefig(fig, png_path)
    return png_path
end

function write_pseudospectrum_csv(path, ptx, pty, results)
    open(path,"w") do io
        println(io,"x,y,pse,log10_pse,dof_v,dof_w,dof_max,lanczos_steps,restart_cycles,qr_residual_v,qr_residual_w,ritz_residual,ritz_threshold,roundoff_indicator,status,plot_valid,operator_scale,raw_pse,retry64_pse,retry64_status,retry64_steps,retry64_dof,final_pse,final_log10_pse,final_status,final_dof,final_steps,precision_bits,plot_log10_pse,plot_source,plot_field_valid,rho_upper_bound,final_qr_residual_v,final_qr_residual_w,final_ritz_residual,final_ritz_threshold,final_roundoff_indicator,plot_resolution_mask")
        for i in eachindex(ptx), j in eachindex(pty)
            point=results[j,i]; r=point.initial; f=point.final; t=point.retry
            # Julia's shortest Float64 representation round-trips exactly.
            println(io,join((ptx[i],pty[j],r.pse,r.log10_pse,r.dof_v,r.dof_w,r.dof_max,
                r.lanczos_steps,r.restart_cycles,r.qr_residual_v,r.qr_residual_w,
                r.ritz_residual,r.ritz_threshold,r.roundoff_indicator,r.status,
                Int(r.plot_valid),r.operator_scale,r.raw_pse,t.pse,t.status,t.lanczos_steps,t.dof_max,
                f.pse,f.log10_pse,f.status,f.dof_max,f.lanczos_steps,point.precision_bits,
                point.plot_log10,point.source,Int(isfinite(point.plot_log10)),point.upper_bound,
                f.qr_residual_v,f.qr_residual_w,f.ritz_residual,f.ritz_threshold,f.roundoff_indicator,
                Int(point.resolution_mask)),","))
        end
    end
end

function write_summary(io,plan,results,pse_time,assembly_time,plot_time,options,ref,total_time)
    println(io,"operator: original V on unweighted L2([-1,1]) / operator_scale")
    println(io,"operator_scale: ",plan.operator_scale)
    println(io,"grid: ",size(results,2)," x ",size(results,1))
    println(io,"calculation and plot region: ",(ax,ay))
    println(io,"kernel coefficient counts: ",size(plan.C_Khat))
    println(io,"kernel diagnostics: ",plan.kernel_info)
    println(io,"bandwidths: ",(plan.lower,plan.upper))
    println(io,"matrix capacity: ",plan.capacity,"; VoltMat_Leg constructions: ",plan.constructions)
    println(io,"options: ",options)
    println(io,"assembly seconds: ",assembly_time)
    println(io,"grid seconds: ",pse_time)
    println(io,"plot seconds: ",plot_time)
    println(io,"max active coefficient count: ",maximum(r.dof_max for r in results))
    println(io,"max Lanczos steps: ",maximum(r.lanczos_steps for r in results))
    println(io,"max restart cycles: ",maximum(r.restart_cycles for r in results))
    println(io,"max QR tail residual v/w: ",(maximum(r.qr_residual_v for r in results),maximum(r.qr_residual_w for r in results)))
    println(io,"plot_valid points: ",count(r->r.plot_valid,results))
    println(io,"roundoff_indicator >= 1: ",count(r->r.roundoff_indicator>=1,results))
    println(io,"NaN pse: ",count(r->isnan(r.pse),results),"; infinite pse: ",count(r->isinf(r.pse),results))
    for s in sort!(unique([r.status for r in results]);by=string)
        println(io,"status ",s,": ",count(r->r.status==s,results))
    end
    refinement_summary(io,ref)
    println(io,"total seconds (assembly + grids + rescue + plotting): ",total_time)
    println(io,"Requested contours: 10^-14,...,10^-1. Original Float64 fields/status remain unchanged; plotting uses separately labelled fields.")
    println(io,"Roundoff indicator is a scale estimate, not an error certificate; see README and validation references.")
end

function plot_pdf(path, ptx, pty, logpse;local_x=nothing,local_y=nothing,local_logpse=nothing,
                  bands=nothing,levels=DEFAULT_LEVELS)
    colorbar_ticks = first(levels):2:last(levels)
    colorbar_y = collect(range(first(levels), last(levels), length = 512))
    colorbar_z = repeat(colorbar_y, 1, 2)

    p_main = plot(;
        # GR clips a contour exactly on its z/colour upper boundary. Keep
        # every requested level strictly inside that boundary; the separate
        # colourbar below still displays the requested interval exactly.
        clims = (first(levels)-1e-8, last(levels)+1e-8),
        colorbar = false,
        linewidth = 0.9,
        aspect_ratio = :auto,
        xlims = ax,
        ylims = ay,
        grid = false,
        xlabel = "",
        ylabel = "",
        title = "",
        framestyle = :box,
        right_margin = 1mm,
    )

    # GR can remap a subset of levels using that series' data range. Assign
    # each level its explicit colour from the single shared scale.
    palette=cgrad(:turbo)
    for level in levels
        use_local=local_logpse!==nothing && level<=-7
        x,y,z=use_local ? (local_x,local_y,local_logpse) : (ptx,pty,logpse)
        bands!==nothing && level in (-13,-12) && ((x,y,z)=(bands.x,bands.y,bands.z))
        c=palette[(level-first(levels))/(last(levels)-first(levels))]
        contour!(p_main,x,y,z;levels=[level],color=cgrad([c,c]),
            clims=(first(levels)-1e-8,last(levels)+1e-8),
            linewidth=0.9,colorbar=false,xlims=ax,ylims=ay,aspect_ratio=:auto)
    end

    p_bar = heatmap(
        [0.0, 1.0],
        colorbar_y,
        colorbar_z;
        color = cgrad(:turbo),
        clims = (first(levels), last(levels)),
        colorbar = false,
        xaxis = false,
        xticks = false,
        yticks = colorbar_ticks,
        ymirror = true,
        ytickfontsize = 8,
        grid = false,
        xlabel = "",
        ylabel = "",
        title = "",
        framestyle = :box,
        left_margin = 1mm,
        right_margin = 8mm,
    )

    plot_layout = @layout [a{0.95w} b{0.02w}]
    plt = plot(p_main, p_bar; layout = plot_layout, size = (720, 480))
    savefig_pdf_png(plt, path)

    return plt
end


function reference_grid(path)
    rows=Dict{Tuple{Float64,Float64},Float64}()
    for line in Iterators.drop(eachline(path),1)
        c=split(line,',')
        rows[(parse(Float64,c[1]),parse(Float64,c[2]))]=parse(Float64,c[29])
    end
    x,y=axes64(rows); z=[rows[(xx,yy)] for yy in y,xx in x]
    (;x,y,z)
end

function reference_main(args)
    all(a->a in ("--quick","--validate","--plot-only"),args) || error("Reference options: --quick, --validate, --plot-only")
    # Frozen reference/ data and pictures are never overwritten, even explicitly.
    reference_root=joinpath(THIS_DIR,"reference")
    reference_output=joinpath(reference_root,"recomputed")
    # Small Ritz and validation matrices: avoid multithreaded BLAS overhead.
    BLAS.set_num_threads(1)
    if "--validate" in args
        validate(output_dir=joinpath(reference_output,"data","validation"))
        "--quick" in args || return nothing
    end
    quick = "--quick" in args
    data_dir = joinpath(reference_output,quick ? "quick" : "data")
    figures_dir = joinpath(reference_output,quick ? "quick_figures" : "figures")
    mkpath(data_dir); mkpath(figures_dir)
    csv_path = joinpath(data_dir,OUTPUT_STEM*"_pseudospectrum.csv")
    pdf_path = joinpath(figures_dir,OUTPUT_STEM*".pdf")
    if "--plot-only" in args
        source=isfile(csv_path) ? data_dir : joinpath(reference_root,"data")
        g=reference_grid(joinpath(source,OUTPUT_STEM*"_pseudospectrum.csv"))
        l=reference_grid(joinpath(source,OUTPUT_STEM*"_local.csv"))
        return plot_pdf(pdf_path,g.x,g.y,g.z;local_x=l.x,local_y=l.y,local_logpse=l.z,levels=-14:-1)
    end
    options = PseOptions()
    started=time()
    local plan
    assembly_time = @elapsed plan=build_volterra_plan(bessel_kernel)
    println("Fixed kernel coefficient counts: ",size(plan.C_Khat),"; operator_scale=",plan.operator_scale)
    ptx=collect(range(ax[1],ax[2];length=quick ? 24 : nptx))
    pty=collect(range(ay[1],ay[2];length=quick ? 22 : npty))
    local results
    pse_time = @elapsed results=continuous_pse_grid(plan,ptx,pty;options)
    ref=refinement_run(plan,ptx,pty,results;quick)
    write_pseudospectrum_csv(csv_path,ptx,pty,ref.records)
    local_path=joinpath(data_dir,OUTPUT_STEM*"_local.csv")
    write_pseudospectrum_csv(local_path,ref.lx,ref.ly,ref.local_records)
    logpse = [r.plot_log10 for r in ref.records]
    local_logpse = [r.plot_log10 for r in ref.local_records]
    plot_time = @elapsed plot_pdf(pdf_path,ptx,pty,logpse;local_x=ref.lx,local_y=ref.ly,local_logpse,levels=-14:-1)
    total_time=time()-started
    summary_path=joinpath(data_dir,OUTPUT_STEM*"_summary.txt")
    open(summary_path,"w") do io
        write_summary(io,plan,results,pse_time,assembly_time,plot_time,options,ref,total_time)
    end
    write_summary(stdout,plan,results,pse_time,assembly_time,plot_time,options,ref,total_time)
    println("saved CSV: ",csv_path)
    println("saved PDF/PNG: ",pdf_path)
    return ref
end

function main(args=ARGS)
    "--reference" in args && return reference_main(filter(!=("--reference"),args))
    all(a->a in ("--quick","--validate","--reuse-frozen","--plot-only"),args) ||
        error("Options: --quick, --validate, --reuse-frozen, --plot-only, --reference")
    length(args)<=1 || error("Choose one default-mode option")
    BLAS.set_num_threads(1)
    if "--quick" in args || "--validate" in args
        return validate_default64(;full="--validate" in args)
    end
    started=time()
    mkpath(DATA_DIR); mkpath(FIGURES_DIR)
    paths=(main=joinpath(DATA_DIR,OUTPUT_STEM*"_pseudospectrum.csv"),
           local8=joinpath(DATA_DIR,OUTPUT_STEM*"_local.csv"),
           bands=joinpath(DATA_DIR,OUTPUT_STEM*"_bands.csv"))
    mode="--reuse-frozen" in args ? "frozen Float64 reuse" : "--plot-only" in args ? "plot only" : "fresh Float64 calculation"
    data = if "--reuse-frozen" in args
        (main=read64(joinpath(OUT64,"main.csv")),local8=read64(joinpath(OUT64,"local8.csv")),
         bands=read64(joinpath(OUT64,"band32.csv")))
    elseif "--plot-only" in args
        (main=read64(paths.main),local8=read64(paths.local8),bands=read64(paths.bands))
    else
        compute_default64()
    end
    @assert !isdefined(E5,:Ex5HighPrecision)
    @assert length(data.main)==96000 && length(data.local8)==39999
    if !("--plot-only" in args)
        for name in propertynames(paths); write64(getproperty(paths,name),getproperty(data,name)); end
    end
    g,l,b=grid64(data.main),grid64(data.local8),grid64(data.bands)
    @assert (first(g.x),last(g.x),first(g.y),last(g.y))==(-0.4,0.4,-0.5,0.2)
    boundary=vcat(l.z[1,:],l.z[end,:],l.z[:,1],l.z[:,end])
    @assert all(v->isfinite(v)&&v>-7,boundary)
    plotting=@elapsed plot_pdf(joinpath(FIGURES_DIR,OUTPUT_STEM*".pdf"),g.x,g.y,g.z;
        local_x=l.x,local_y=l.y,local_logpse=l.z,bands=b)
    if !("--plot-only" in args)
        open(joinpath(DATA_DIR,OUTPUT_STEM*"_summary.txt"),"w") do io
            println(io,"Frozen default: Float64 VoltMat_Leg + continuous Lanczos + adaptive QR")
            println(io,"mode: $mode; Julia $(VERSION); options: $(PseOptions())")
            println(io,"region: [-0.4,0.4] x [-0.5,0.2]; main: 320x300; local h/8: 201x199")
            println(io,"whole levels -6:-1: main; -11:-7: local h/8; -13:-12: h/32 bands via h/16")
            println(io,"levels and colorbar: -13:-1; no 1e-14 contour; no BigFloat/rescue/filling/smoothing")
            for name in propertynames(data)
                rows=getproperty(data,name)
                statistics(io,string(name),rows,mode=="fresh Float64 calculation" ? -1 : 0,NaN,0)
            end
            println(io,"plot seconds: $plotting; execution seconds: $(time()-started)")
            println(io,"Incremental sampling timings are NOT inferred from reused data; historical summaries are in reference/source_snapshot.zip under float64_experiment/.")
            println(io,"new=-1 means fresh evaluations across intermediate grids were not counted in this final-dataset summary.")
            println(io,"Origin geometry remains unresolved locally; finite values and failure states are preserved.")
            println(io,"Frozen reference is separate in reference/; code/data version: data/float64_grid/default_freeze.toml")
        end
    end
    println("Saved Float64 outputs; levels -13:-1; mode=$mode; elapsed $(time()-started)s")
    data
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
