# Integration checks for the frozen grid strategy; no alternate solver/options.
using Test
using TOML

function validate_default64(;full=true)
    @testset "Float64 default contract" begin
        @test isdefined(@__MODULE__, :refined_coordinates64)
        @test isdefined(@__MODULE__, :grid64)
        @test isdefined(@__MODULE__, :compute_default64)
        @test isdefined(@__MODULE__, :DEFAULT_LEVELS)
        if isdefined(@__MODULE__, :DEFAULT_LEVELS)
            @test DEFAULT_LEVELS == -13:-1
        end
    end
    isdefined(@__MODULE__, :refined_coordinates64) || return
    @testset "Float64 mask and standalone computation" begin
        @test PseOptions()==PseOptions(20,10,1e-3,eps(Float64),100.0,true,1,0,true)
        # No input CSV or reference directory is needed by the compute path.
        fresh=compute_default64(;quick=true,progress=false)
        @test all(r->r isa E5.PseResult,values(fresh.main))
        @test !isempty(fresh.local8) && !isempty(fresh.bands)
        @test !isdefined(E5,:Ex5HighPrecision)
        masked=Dict((0.,0.)=>E5.PseResult(pse=0,log10_pse=-Inf,status=:spectral_point),
                    (1.,0.)=>E5.PseResult(pse=1e-15,log10_pse=-15,plot_valid=false),
                    (0.,1.)=>E5.PseResult(pse=1e-12,log10_pse=-12,plot_valid=true))
        g=grid64(masked)
        @test isnan(g.z[1,1]) && isnan(g.z[1,2]) && isnan(g.z[2,2])
        @test g.z[2,1]==-12
    end
    full || return
    @testset "Frozen full-grid reuse and selection" begin
        base=read64(joinpath(OUT64,"local4.csv")); x4,y4=axes64(base)
        @test (length(x4),length(y4))==(101,100)
        px,py=x4,y4
        for (name,count_expected) in (("local8",39999),("band16",7401),("band32",17177))
            prior=base
            x,y,selected=refined_coordinates64(prior,px,py;full_grid=name=="local8")
            current=read64(joinpath(OUT64,name*".csv"))
            @test length(current)==count_expected
            @test Set(keys(current))==selected
            @test all(isequal(current[k],prior[k]) for k in intersect(keys(current),keys(prior)))
            g=grid64(current)
            @test count(isfinite,g.z)==count(r->r.plot_valid,values(current))
            @test all(v->isnan(v)||v>log10(100eps(Float64)),g.z)
            if name=="local8"
                boundary=vcat(g.z[1,:],g.z[end,:],g.z[:,1],g.z[:,end])
                @test all(v->isfinite(v)&&v>-7,boundary)
            end
            base=current; px,py=x,y
        end
    end
    manifest=joinpath(OUT64,"default_freeze.toml")
    if isfile(manifest)
        @testset "Frozen sources, experiment and reference hashes" begin
            for file in TOML.parsefile(manifest)["files"]
                # Formal exports can be regenerated (PDF metadata/timing changes).
                file["role"]=="formal_output" && continue
                @test bytes2hex(sha256(read(joinpath(@__DIR__,file["path"]))))==file["sha256"]
            end
        end
    end
end
