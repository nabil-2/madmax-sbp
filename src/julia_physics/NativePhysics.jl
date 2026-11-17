module SBPPhysics
using LinearAlgebra

module BoostFractor
using AbstractFFTs, Adapt, FFTW, LinearAlgebra
include("boostfractor/boost_fractor.jl")
include("boostfractor/boost_fractor_transformer.jl")
include("boostfractor/beam_coupling.jl")
include("boostfractor/types.jl")
include("boostfractor/modes.jl")
include("boostfractor/propagation_cpu.jl")
include("boostfractor/transformer_cpu.jl")
include("boostfractor/compatibility.jl")
end

module MADBead
using LinearAlgebra, SpecialFunctions
const c_const = 299792458
const ϵ0 = 8.85418782e-12
include("madbead/bead_finite_size.jl")
include("madbead/field_1D_physics.jl")
include("madbead/local_response.jl")
end

const BF = BoostFractor
const REQUESTED_BACKEND = lowercase(get(ENV, "MADMAX_SBP_BACKEND", "auto"))
REQUESTED_BACKEND in ("auto", "cpu", "cuda") || error("MADMAX_SBP_BACKEND must be auto, cpu or cuda")
const USE_CUDA = if REQUESTED_BACKEND == "cpu"
    false
else
    @eval import CUDA
    available = CUDA.functional()
    REQUESTED_BACKEND == "cuda" && !available && error("CUDA requested but no functional NVIDIA device is available")
    if available
        CUDA.device!(parse(Int, get(ENV, "MADMAX_SBP_CUDA_DEVICE", "0")))
        CUDA.allowscalar(false)
    end
    available
end
if USE_CUDA
    include("boostfractor/BoostFractorCUDAExt.jl")
    include("CUDAAdapter.jl")
end
const CONTEXTS = Dict{Int,Any}()
scalar(a, k) = only(a[k])

function new_context(a)
    x, y, f = vec(a["x"]), vec(a["y"]), vec(a["frequency"])
    coords = BF.SeedCoordinateSystem(X=x, Y=y)
    n = size(a["basis"],2)
    fields = reshape(ComplexF64.(a["basis"]),length(x),length(y),1,n)
    basis = BF.ModeBasis(n,0,fields,ComplexF64.(vec(a["kt"])))
    radius = scalar(a,"radius")
    initial = BF._mode_coefficients(coords,basis;disk_radius=radius,frequency=f[1])
    id = length(CONTEXTS)+1
    CONTEXTS[id] = (;coords,basis,f,radius,initial,gpu=Dict{Any,Any}())
    return Dict("context"=>[id],"initial"=>initial,"cuda"=>[Int(USE_CUDA)],"threads"=>[Threads.nthreads()])
end

function stack(a; solve=true)
    ctx = CONTEXTS[Int(scalar(a,"context"))]
    coords, basis, f, radius = ctx.coords, ctx.basis, ctx.f, ctx.radius
    n, nr, nf = length(basis.kt),length(a["epsilon"]),length(f)
    boundary = BF.SeedSetupBoundaries(coords;diskno=(nr-2)÷2,
        distance=vec(a["distances"]),epsilon=ComplexF64.(vec(a["epsilon"])),
        relative_surfaces=ComplexF64.(a["relative"]))
    grid = if USE_CUDA
        cuda_matrices(ctx, boundary)
    else
        values = zeros(ComplexF64,n,n,nr,nf,1,1,1)
        Threads.@threads for j in eachindex(f)
            values[:,:,:,j,1,1,1] = BF.calc_propagation_matrices(BF.CPUBackend(),boundary,coords,basis;
                frequency=f[j],disk_radius=radius)
        end
        values
    end
    P = permutedims(grid[:,:,:,:,1,1,1], (4,3,1,2))
    trace=zeros(ComplexF64,nf,nr,2,n)
    B=reshape(basis.fields,:,n)
    if solve
        incident = a["input_field"] * conj.(B)
        emitted_columns, reflected_columns = BF.transformer_sweep(boundary,coords,basis,f,grid;
            disk_radius=radius,emit=ctx.initial,reflect=permutedims(incident),threaded=true)
        emitted, reflected = permutedims(emitted_columns), permutedims(reflected_columns)
        received=zeros(nf);total=zeros(nf);termination=zeros(nf)
        aperture = reshape(coords.X.^2,:,1) .+ reshape(coords.Y.^2,1,:) .<= radius^2
        area_ratio=sum(aperture)*coords.dx*coords.dy/(pi*radius^2)
        Threads.@threads for j in eachindex(f)
            matrices = @view grid[:,:,:,j,1,1,1]
            traced=BF.transformer_trace_back(vec(reflected[j,:]),vec(incident[j,:]),boundary,coords,basis;
                frequency=f[j],disk_radius=radius,propagation_matrices=matrices,emit=ctx.initial)
            trace[j,:,:,:]=traced
            field=vec(a["input_field"][j,:])
            emitted_grid=B*vec(emitted[j,:])
            overlap=BF.unnormalized_match(emitted_grid,conj.(field);dx=1.0,dy=1.0)
            received[j]=abs2(overlap)*area_ratio
            total[j]=sum(abs2,emitted_grid)*area_ratio
            termination[j]=norm(traced[1,2,:])/norm(incident[j,:])
        end
    end
    result=Dict{String,Any}("P"=>P)
    if solve
        merge!(result,Dict("trace"=>trace,"emitted"=>emitted,"reflected"=>reflected,
            "incident"=>incident,"beta_received"=>received,"beta_total"=>total,
            "mirror_termination_residual"=>termination))
    end
    return result
end

function sample_point(field,a,p)
    i,j=Int(a["ix"][p])+1,Int(a["iy"][p])+1
    w=a["weights"][:,p]
    return w[1]*field[i,j]+w[2]*field[i+1,j]+w[3]*field[i,j+1]+w[4]*field[i+1,j+1]
end

function air(a; samples=false)
    USE_CUDA && return cuda_air(a; samples=samples)
    ctx=CONTEXTS[Int(scalar(a,"context"))]
    indices=Int.(vec(a["indices"])).+1
    ds=vec(a["distances"])
    nx,ny=length(ctx.coords.X),length(ctx.coords.Y)
    result=samples ? zeros(ComplexF64,length(indices),length(ds)) : zeros(ComplexF64,length(ds),length(indices),nx,ny)
    Threads.@threads for j in eachindex(indices)
        fi=indices[j]
        front=dropdims(BF.modes2field(vec(a["vectors"][j,:]),ctx.coords,ctx.basis);dims=3)
        workspace=BF.CPUPropagatorWorkspace(front,ctx.coords;disk_radius=ctx.radius)
        for (p,d) in enumerate(ds)
            field=copy(front)
            BF.propagator_cpu!(field,d,ctx.radius,1.0-0.0im,0.0,0.0,a["surface"],
                BF.wavelength(ctx.f[fi]),ctx.coords,workspace)
            if samples
                result[j,p]=sample_point(field,a,p)
            else
                result[p,j,:,:]=field
            end
        end
    end
    return Dict("field"=>result)
end

function exterior(a; samples=false)
    USE_CUDA && return cuda_exterior(a; samples=samples)
    ctx=CONTEXTS[Int(scalar(a,"context"))]
    indices=Int.(vec(a["indices"])).+1
    ds=vec(a["distances"])
    nx,ny=length(ctx.coords.X),length(ctx.coords.Y)
    result=samples ? zeros(ComplexF64,length(indices),length(ds),2) : zeros(ComplexF64,length(ds),length(indices),nx,ny,2)
    Threads.@threads for j in eachindex(indices)
        fi=indices[j]
        front=reshape(ComplexF64.(a["input_field"][j,:]),nx,ny)
        k=2pi/BF.wavelength(ctx.f[fi])
        # SBP-specific continuation of the measured input beam: discard
        # evanescent components before continuing it towards increasing z.
        prop=[k^2-kx^2-ky^2>=0 for kx in ctx.coords.kX_fft,ky in ctx.coords.kY_fft]
        incoming=BF.FFTW.ifft(BF.FFTW.fft(front).*prop)
        outgoing=dropdims(BF.modes2field(vec(a["reflected"][j,:]),ctx.coords,ctx.basis);dims=3)
        workspace=BF.CPUPropagatorWorkspace(front,ctx.coords;disk_radius=Inf)
        surface=zeros(nx,ny)
        for (p,d) in enumerate(ds),direction in 1:2
            # Conjugation reverses the propagating-wave phase while retaining
            # decaying evanescent numerics. The propagator itself is upstream.
            field=direction==1 ? conj.(incoming) : copy(outgoing)
            BF.propagator_cpu!(field,d,Inf,1.0-0.0im,0.0,0.0,surface,
                BF.wavelength(ctx.f[fi]),ctx.coords,workspace)
            direction==1 && (field=conj.(field))
            if samples
                result[j,p,direction]=sample_point(field,a,p)
            else
                result[p,j,:,:,direction]=field
            end
        end
    end
    return Dict("waves"=>result)
end

function full_model(a)
    p=Dict{String,Float64}(replace(k,"parameter__"=>"")=>Float64(only(v)) for (k,v) in a if startswith(k,"parameter__"))
    isinf(p["σ_m"]) && (p["σ_m"]=1e100) # native routines require finite epsilon
    f=scalar(a,"frequency")
    z=p["z_m"].-vec(a["z"])
    de=MADBead.calc_δ_e_mie(p["ϵ_b"],p["r_b"];f=f,N=3)
    dc=MADBead.calc_δ_c_mie(p["ϵ_b"],p["r_b"];f=f,N=3)
    field=MADBead.E_field_1D_z_param(z,p;f=f)
    q=MADBead.E_field2_conv_1D_z_param(z,p;f=f,δ=de,δc=dc)
    integral=MADBead.int_dz_E_param(p;f=f)
    return Dict("field"=>field,"bead_magnitude"=>sqrt.(abs.(q)),"integral"=>[-1im*integral])
end

function dispatch(command,a)
    if command=="backend"
        device = USE_CUDA ? CUDA.name(CUDA.device()) : "CPU"
        return Dict("cuda"=>[Int(USE_CUDA)],"threads"=>[Threads.nthreads()],
                    "device_utf8"=>Int.(codeunits(device)))
    end
    command=="context" && return new_context(a)
    command=="stack" && return stack(a)
    command=="matrices" && return stack(a;solve=false)
    command=="air_fields" && return air(a)
    command=="air_samples" && return air(a;samples=true)
    command=="exterior_fields" && return exterior(a)
    command=="exterior_samples" && return exterior(a;samples=true)
    command=="full_model" && return full_model(a)
    if command=="bead_factors"
        f=a["frequency"];r=scalar(a,"radius");eps=scalar(a,"epsilon");n=Int(scalar(a,"order"))
        return Dict("delta_e"=>map(x->MADBead.calc_δ_e_mie(eps,r;f=x,N=n),f),
                    "delta_c"=>map(x->MADBead.calc_δ_c_mie(eps,r;f=x,N=n),f))
    elseif command=="bead_q"
        inward,outward=a["inward"],a["outward"]
        de,dc=a["delta_e"],a["delta_c"]
        result=similar(inward)
        for j in axes(inward,1),p in axes(inward,2)
            result[j,p]=MADBead.local_response((outward[j,p],inward[j,p]),1.0+0im,de[j],dc[j])
        end
        return Dict("squared"=>result)
    end
    error("Unknown command: $command")
end
end
