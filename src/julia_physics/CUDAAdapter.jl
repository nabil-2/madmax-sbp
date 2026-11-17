# GPU scheduling and bead readout adapters. Propagation phases and the matrix
# pipeline call the copied BoostFractor CUDA implementation, with unchanged math.
const GPU = BoostFractorCUDAExt

function cuda_matrices(ctx, boundary)
    plan = get(ctx.gpu, :matrix_plan, nothing)
    if plan === nothing
        plan = BF.prepare_propagation_matrix_grid(BF.CUDABackend(parse(Int,get(ENV,"MADMAX_SBP_CUDA_DEVICE","0"))), boundary,
            ctx.coords,ctx.basis,[0.0],ctx.f;disk_radius=ctx.radius)
        ctx.gpu[:matrix_plan] = plan
    else
        # Reuse allocations and FFT plans, never results for an old geometry.
        copyto!(plan.workspace.surfaces,permutedims(ComplexF64.(boundary.relative_surfaces),(2,3,1)))
        foreach(empty!,plan.gpu_cases_by_region)
        foreach(empty!,plan.perfect_cases_by_region)
        empty!(plan.gpu_regions);empty!(plan.perfect_regions)
        for case in BF._enumerate_propagation_cases(boundary,ctx.coords,[0.0],ctx.f,[0.0],[0.0])
            air = BF._is_air_permittivity(case.eps)
            perfect = !air && BF._perfect_solid(case.tilt_x,case.tilt_y,
                all(iszero,@view(boundary.relative_surfaces[case.region,:,:])))
            push!(perfect ? plan.perfect_cases_by_region[case.region] : plan.gpu_cases_by_region[case.region],case)
            plan.air_region[case.region]=air
        end
        for r in eachindex(boundary.eps)
            isempty(plan.gpu_cases_by_region[r]) || push!(plan.gpu_regions,r)
            isempty(plan.perfect_cases_by_region[r]) || push!(plan.perfect_regions,r)
        end
        plan.active_gpu_cases=sum(length,plan.gpu_cases_by_region)
        plan.perfect_solid_cases=sum(length,plan.perfect_cases_by_region)
    end
    return BF.run_propagation_matrix_grid!(plan)
end

function cuda_basis(ctx)
    return get!(ctx.gpu,:basis) do
        CUDA.CuArray(reshape(ctx.basis.fields,:,size(ctx.basis.fields,4)))
    end
end

function bead_workspace(ctx, maximum_cases)
    limit=parse(Int,get(ENV,"MADMAX_SBP_CUDA_BATCH","512"))
    limit>0 || error("MADMAX_SBP_CUDA_BATCH must be positive")
    capacity=min(limit,maximum_cases)
    key=(:bead_workspace,capacity)
    existing=get(ctx.gpu,key,nothing)
    if existing===nothing
        nx,ny=length(ctx.coords.X),length(ctx.coords.Y)
        # One scalar field per lane: fields from different frequencies and
        # different bead z are batched together, not one FFT launch per bead.
        basis=BF.ModeBasis(1,0,zeros(ComplexF64,nx,ny,1,1),ComplexF64[0])
        boundaries=BF.SeedSetupBoundaries(ctx.coords;diskno=0)
        existing=GPU.GPUPropagationWorkspace(ctx.coords,basis,boundaries;
            disk_radius=ctx.radius,maximum_cases=capacity)
        ctx.gpu[key]=existing
    end
    return existing
end

function source_spectrum(ctx, source, aperture_limited)
    nx,ny=length(ctx.coords.X),length(ctx.coords.Y)
    nf=size(source,2)
    key=(:source_buffer,nf)
    state=get!(ctx.gpu,key) do
        field=CUDA.zeros(ComplexF64,nx,ny,nf)
        (;field,plan=GPU.plan_fft!(field,(1,2)))
    end
    state.field .= reshape(source,nx,ny,nf)
    if aperture_limited
        matrix_plan=get(ctx.gpu,:matrix_plan,nothing)
        mask=matrix_plan===nothing ? bead_workspace(ctx,nf).aperture : matrix_plan.workspace.aperture
        state.field .*= reshape(mask,nx,ny,1)
    end
    GPU._apply_fft_plan!(state.field,state.plan)
    return reshape(state.field,nx*ny,nf)
end

function cuda_propagate(ctx,spectrum,distances,indices,surface,a;
                        samples=false,reverse_phase=false)
    nf,np=length(indices),length(distances)
    nx,ny=length(ctx.coords.X),length(ctx.coords.Y)
    count=nf*np
    workspace=bead_workspace(ctx,count)
    capacity=workspace.capacity
    copyto!(@view(workspace.surfaces[:,:,1]),ComplexF64.(surface))
    result=samples ? CUDA.zeros(ComplexF64,count) : zeros(ComplexF64,np,nf,nx,ny)
    for first_lane in 1:capacity:count
        last_lane=min(first_lane+capacity-1,count)
        lanes=collect(first_lane:last_lane)
        local_f=mod.(lanes.-1,nf).+1
        point=div.(lanes.-1,nf).+1
        valid=length(lanes)
        cases=[BF.PropagationCase(1,indices[j],1,1,1,Float64(distances[p]),1.0-0.0im,0.0,0.0)
               for (j,p) in zip(local_f,point)]
        GPU._fill_case_parameters!(workspace,cases,ctx.f)
        fill!(workspace.fields,0)
        destination = @view reshape(workspace.fields,nx*ny,capacity)[:,1:valid]
        destination .= spectrum[:,CUDA.CuArray(local_f)]
        GPU._fill_kphase!(workspace)
        phase=reshape(workspace.kphase,nx,ny,1,1,capacity)
        workspace.fields .*= reverse_phase ? conj.(phase) : phase
        GPU._apply_fft_plan!(workspace.fields,workspace.ifft_plan)
        GPU._fill_xyphase!(workspace,1)
        workspace.fields .*= reshape(workspace.xyphase,nx,ny,1,1,capacity)
        if samples
            # Integer gather and bilinear x/y weights only; no new propagation
            # equations or radial cutoff are introduced by this readout.
            ix=Int.(a["ix"][point]).+1;iy=Int.(a["iy"][point]).+1
            base=ix.+nx.*(iy.-1).+nx*ny.*(0:valid-1)
            address=CUDA.CuArray(base)
            weights=CUDA.CuArray(a["weights"][:,point])
            flat=vec(workspace.fields)
            values=vec(@view(weights[1,:])).*flat[address] .+
                   vec(@view(weights[2,:])).*flat[address.+1] .+
                   vec(@view(weights[3,:])).*flat[address.+nx] .+
                   vec(@view(weights[4,:])).*flat[address.+nx.+1]
            copyto!(result,first_lane,values,1,valid)
        else
            grids=Array(@view(workspace.fields[:,:,1,1,1:valid]))
            for (lane,(j,p)) in enumerate(zip(local_f,point))
                result[p,j,:,:]=@view grids[:,:,lane]
            end
        end
    end
    CUDA.synchronize()
    return samples ? reshape(Array(result),nf,np) : result
end

function cuda_air(a;samples=false)
    ctx=CONTEXTS[Int(scalar(a,"context"))]
    indices=Int.(vec(a["indices"])).+1
    source=cuda_basis(ctx)*permutedims(CUDA.CuArray(a["vectors"]))
    spectrum=source_spectrum(ctx,source,true)
    result=cuda_propagate(ctx,spectrum,vec(a["distances"]),indices,a["surface"],a;samples=samples)
    return Dict("field"=>result)
end

function cuda_exterior(a;samples=false)
    ctx=CONTEXTS[Int(scalar(a,"context"))]
    indices=Int.(vec(a["indices"])).+1
    nx,ny=length(ctx.coords.X),length(ctx.coords.Y)
    distances=vec(a["distances"])
    surface=zeros(nx,ny)
    incoming_spectrum=source_spectrum(ctx,permutedims(CUDA.CuArray(a["input_field"])),false)
    kx=CUDA.CuArray(reshape(ctx.coords.kX_fft,nx,1,1))
    ky=CUDA.CuArray(reshape(ctx.coords.kY_fft,1,ny,1))
    k0=CUDA.CuArray(reshape(2pi.*ctx.f[indices]./BF._SPEED_OF_LIGHT,1,1,:))
    reshape(incoming_spectrum,nx,ny,:) .*= k0.^2 .- kx.^2 .- ky.^2 .>= 0
    inward=cuda_propagate(ctx,incoming_spectrum,distances,indices,surface,a;
                         samples=samples,reverse_phase=true)
    source=cuda_basis(ctx)*permutedims(CUDA.CuArray(a["reflected"]))
    outgoing_spectrum=source_spectrum(ctx,source,false)
    outward=cuda_propagate(ctx,outgoing_spectrum,distances,indices,surface,a;samples=samples)
    return Dict("waves"=>cat(inward,outward;dims=ndims(inward)+1))
end
