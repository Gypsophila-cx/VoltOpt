# ex5_volterra_schur_besselj1.jl
# The historical "schur" filename is retained for command/output compatibility.
# Production: VoltMat_Leg -> orthonormal L2 -> adaptive QR -> operator Lanczos.
# Reference: Deng, Liu, Xu, DOI 10.1137/24M1720135, Algorithms 2.1/3.1, (4.41).
ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
const THIS_DIR = @__DIR__
const DATA_DIR = joinpath(THIS_DIR, "data")
const FIGURES_DIR = joinpath(THIS_DIR, "figures")
include(joinpath(THIS_DIR, "ex5_continuous_pseudospectrum.jl"))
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

function plot_pdf(path, ptx, pty, logpse;local_x=nothing,local_y=nothing,local_logpse=nothing)
    levels = -14:1:-1
    colorbar_ticks = -14:2:-2
    colorbar_y = collect(range(first(levels), last(levels), length = 512))
    colorbar_z = repeat(colorbar_y, 1, 2)

    p_main = plot(;
        # GR clips a contour exactly on its z/colour upper boundary. Keep
        # every requested level strictly inside that boundary; the separate
        # colourbar below still displays the requested [-14,-1] interval.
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
    # each level its explicit colour from the single shared [-14,-1] scale.
    palette=cgrad(:turbo)
    for level in levels
        use_local=local_logpse!==nothing && level<=-7
        x,y,z=use_local ? (local_x,local_y,local_logpse) : (ptx,pty,logpse)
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


function main(args=ARGS)
    all(a->a in ("--quick","--validate"),args) || error("Options: --validate or --quick; no option runs the full 320x300 grid.")
    # Small Ritz and validation matrices: avoid multithreaded BLAS overhead.
    BLAS.set_num_threads(1)
    if "--validate" in args
        validate(output_dir=joinpath(DATA_DIR,"validation"))
        "--quick" in args || return nothing
    end
    quick = "--quick" in args
    data_dir = quick ? joinpath(DATA_DIR,"quick") : DATA_DIR
    figures_dir = quick ? joinpath(FIGURES_DIR,"quick") : FIGURES_DIR
    mkpath(data_dir); mkpath(figures_dir)
    csv_path = joinpath(data_dir,OUTPUT_STEM*"_pseudospectrum.csv")
    pdf_path = joinpath(figures_dir,OUTPUT_STEM*".pdf")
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
    plot_time = @elapsed plot_pdf(pdf_path,ptx,pty,logpse;local_x=ref.lx,local_y=ref.ly,local_logpse)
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

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
