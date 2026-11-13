#=
Generate independent regression data using the UNMODIFIED legacy Julia API.

Run with BoostFractor commit acf4f491fe633ab05c3b8abbafe6d6288e42aba0:
    julia --project=/path/to/BoostFractor.jl tests/reference/native_boostfractor.jl OUTPUT
Then run tests/reference/pack_native_reference.py OUTPUT.
This is a small synthetic verification, not a measurement reanalysis.
=#
using BoostFractor, LinearAlgebra, TOML
const BF = BoostFractor
const PIN = "acf4f491fe633ab05c3b8abbafe6d6288e42aba0"
const ROOT = dirname(dirname(pathof(BF)))
strip(read(`git -C $ROOT rev-parse HEAD`, String)) == PIN || error("Wrong BoostFractor revision")
success(`git -C $ROOT diff --quiet HEAD -- src/boost_fractor.jl src/boost_fractor_transformer.jl`) || error("Native source is modified")
length(ARGS) == 1 || error("Pass an output directory")
out = abspath(ARGS[1]); mkpath(out)
metadata = Dict{String,Any}("commit"=>PIN, "arrays"=>Dict{String,Any}())
function save(name, data)
    array = Array(data)
    dtype = eltype(array) <: Complex ? "complex128" : "float64"
    array = dtype == "complex128" ? ComplexF64.(array) : Float64.(array)
    file = name*".bin"
    open(joinpath(out,file),"w") do io; write(io,vec(array)); end
    metadata["arrays"][name] = Dict("file"=>file,"dtype"=>dtype,"shape"=>collect(size(array)))
end
nxy=64; radius=.15; extent=.6
axis=collect(-nxy÷2:nxy÷2-1).*(extent/nxy)
coords=SeedCoordinateSystem(X=axis,Y=axis)
modes=SeedModes(coords;ThreeDim=true,Mmax=2,Lmax=1,diskR=radius)
basis=ModeBasis(modes); B=reshape(basis.fields,:,size(basis.fields,4)); n=size(B,2)
freq=[20.1e9,20.825e9,21.6e9]; nf=length(freq); nc=2
X=reshape(axis,:,1); Y=reshape(axis,1,:)
disks=[7.803,17.656,27.511]
distances=[0.,disks[1]*1e-3,.001,(disks[2]-disks[1])*1e-3-.001,.001,(disks[3]-disks[2])*1e-3-.001,.001,0.]
slopes=zeros(nc,3,2)
slopes[2,:,:]=[.001 -.002; -.0025 .003; .004 .0015]
surfaces=zeros(nc,3,2,nxy,nxy)
for d in 1:3
    surfaces[2,d,1,:,:] = -d*2e-5 .* (.4 .+ (X.^2 .+ 0.3 .* X.*Y .- 0.6 .* Y.^2)./radius^2)
    surfaces[2,d,2,:,:] = d*3e-5 .* (.2 .+ (0.5 .* X.^2 .- 0.2 .* X.*Y .+ 0.7 .* Y.^2)./radius^2)
end
permittivity=ComplexF64[1e30,1,9.3*(1-1e-5im),1,9.3*(1-1e-5im),1,9.3*(1-1e-5im),1]
initial=BF.axion_induced_modes(coords,modes;diskR=radius)
input = zeros(ComplexF64,nxy*nxy,nf)
for j in 1:nf
    w=.105+.001*j
    field=sqrt(2*coords.dx*coords.dy/(pi*w*w)).*exp.(-((X.-.008).^2 .+ (Y.+.013).^2)./w^2).*exp.(im.*(2 .* X .- 1.3 .* Y))
    input[:,j]=vec(field)
end
P=zeros(ComplexF64,n,n,8,nf,nc)
emitted=zeros(ComplexF64,n,nf,nc); reflected=similar(emitted)
trace=zeros(ComplexF64,8,2,n,nf,nc)
partial_distances=[.0017,.0053,.0111]
partial=zeros(ComplexF64,n,length(partial_distances),nf,nc,3,2)
relative=zeros(nc,8,nxy,nxy)
# Grid points on both sides of the disk edge, at distinct physical bead heights.
bead_ix=[9,17,25,33,41,49,57]; bead_iy=34; np=length(bead_ix)
bead_xy=hcat(axis[bead_ix],fill(axis[bead_iy],np))
bead_z=zeros(np,3)
bead_waves=zeros(ComplexF64,np,nf,nc,3,2)
for c in 1:nc
    heights=zeros(8,nxy,nxy)
    for d in 1:3, side in 1:2
        heights[2d+side-1,:,:]=slopes[c,d,1].*X .+ slopes[c,d,2].*Y .+ surfaces[c,d,side,:,:]
    end
    relative[c,2:8,:,:]=diff(heights;dims=1)
    boundary=SeedSetupBoundaries(coords;diskno=3,distance=copy(distances),epsilon=copy(permittivity),
        relative_surfaces=ComplexF64.(relative[c,:,:,:]))
    for j in 1:nf
        propagation=calc_propagation_matrices(boundary,coords,modes;f=freq[j],diskR=radius)
        for r in 1:8; P[:,:,r,j,c]=propagation[r]; end
        incoming=B'*input[:,j]
        emitted[:,j,c],reflected[:,j,c]=transformer(boundary,coords,modes;f=freq[j],diskR=radius,
            propagation_matrices=propagation,reflect=incoming)
        # Trace with native G diag(P,P^-1), explicitly storing direction blocks.
        current=vcat(incoming,reflected[:,j,c])
        trace[8,1,:,j,c]=current[1:n]; trace[8,2,:,j,c]=current[n+1:2n]
        for r in 8:-1:2
            current=BF.get_boundary_matrix(sqrt(boundary.eps[r]),sqrt(boundary.eps[r-1]),propagation[r],modes)*current
            trace[r-1,1,:,j,c]=current[1:n]; trace[r-1,2,:,j,c]=current[n+1:2n]
        end
        for (g,r) in enumerate((2,4,6))
            zl=g==1 ? 0. : disks[g-1]*1e-3+.001
            zr=disks[g]*1e-3
            bead_z[:,g]=(zl+zr)/2 .+ collect(range(-.00025,.00025;length=np))
            vin=trace[r,1,:,j,c]
            vout=propagation[r]\trace[r,2,:,j,c]
            for point in 1:np
                incoming_grid=reshape(B*vin,nxy,nxy)
                outgoing_grid=reshape(B*vout,nxy,nxy)
                fin=BF.propagator(incoming_grid,zr-bead_z[point,g],radius,1.0-0.0im,0.,0.,heights[r,:,:],299792458.0/freq[j],coords)
                fout=BF.propagator(outgoing_grid,bead_z[point,g]-zl,radius,1.0-0.0im,0.,0.,-heights[r-1,:,:],299792458.0/freq[j],coords)
                bead_waves[point,j,c,g,1]=fin[bead_ix[point],bead_iy]
                bead_waves[point,j,c,g,2]=fout[bead_ix[point],bead_iy]
            end
        end
        for (g,r) in enumerate((2,4,6)), (q,d) in enumerate(partial_distances)
            pin=BF.propagation_matrix(d,radius,1.0-0.0im,0.,0.,heights[r,:,:],299792458.0/freq[j],coords,modes)
            pout=BF.propagation_matrix(d,radius,1.0-0.0im,0.,0.,-heights[r-1,:,:],299792458.0/freq[j],coords,modes)
            partial[:,q,j,c,g,1]=pin*trace[r,1,:,j,c]
            partial[:,q,j,c,g,2]=pout*(propagation[r]\trace[r,2,:,j,c])
        end
    end
end
for (name,value) in ["x_m"=>axis,"y_m"=>axis,"basis"=>B,"kt_per_m"=>basis.kt,"frequency_hz"=>freq,
    "slopes"=>slopes,"surfaces"=>surfaces,"disk_nearface_mm"=>disks,"input_field"=>input,"initial"=>initial,
    "P"=>P,"emitted"=>emitted,"reflected"=>reflected,"trace"=>trace,"relative_heights"=>relative,
    "partial_distances"=>partial_distances,"partial"=>partial,
    "bead_xy_m"=>bead_xy,"bead_z_m"=>bead_z,"bead_waves"=>bead_waves]
    save(name,value)
end
open(joinpath(out,"manifest.toml"),"w") do io; TOML.print(io,metadata;sorted=true); end
println("Native Julia reference generated: ",out)
