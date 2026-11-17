# Binary array transport only; all field mathematics lives in NativePhysics.jl
# and its attributed upstream includes. A process is reused, not model results.
include("NativePhysics.jl")
using .SBPPhysics
SBPPhysics.LinearAlgebra.BLAS.set_num_threads(parse(Int,get(ENV,"OPENBLAS_NUM_THREADS","1")))
# Threaded frequency sweeps wrap numerical failures in TaskFailedException.
# Preserve the underlying exception category so Python's fit can handle a
# singular trial geometry just as it handles a serial linear-algebra failure.
function failure_kind(error)
    if error isa TaskFailedException
        stack=Base.current_exceptions(error.task)
        isempty(stack) || return failure_kind(first(stack).exception)
    elseif error isa CompositeException && !isempty(error.exceptions)
        return failure_kind(first(error.exceptions))
    end
    return string(nameof(typeof(error)))
end
function read_string(io)
    return String(read(io,Int(read(io,UInt32))))
end
function write_string(io,s)
    bytes=codeunits(s);write(io,UInt32(length(bytes)));write(io,bytes)
end
function read_arrays(io)
    result=Dict{String,Any}()
    for _ in 1:Int(read(io,UInt32))
        key=read_string(io);kind=read(io,UInt8);ndim=Int(read(io,UInt8))
        dims=Tuple(Int(read(io,UInt64)) for _ in 1:ndim)
        T=kind==1 ? Float64 : kind==2 ? ComplexF64 : Int64
        data=Vector{T}(undef,prod(dims));read!(io,data)
        result[key]=reshape(data,dims)
    end
    return result
end
function write_arrays(io,arrays)
    write(io,UInt32(length(arrays)))
    for (key,value) in arrays
        array=Array(value)
        kind=eltype(array)<:Complex ? 2 : eltype(array)<:Integer ? 3 : 1
        array=kind==2 ? ComplexF64.(array) : kind==3 ? Int64.(array) : Float64.(array)
        write_string(io,key);write(io,UInt8(kind));write(io,UInt8(ndims(array)))
        for dim in size(array);write(io,UInt64(dim));end
        write(io,vec(array))
    end
end
println("READY");flush(stdout)
while !eof(stdin)
    command=readline(stdin)
    isempty(command) && continue
    command=="exit" && break
    try
        args=read_arrays(stdin)
        result=SBPPhysics.dispatch(command,args)
        println("OK");write_arrays(stdout,result)
    catch err
        println("ERR");write_string(stdout,failure_kind(err));write_string(stdout,sprint(showerror,err,catch_backtrace()))
    end
    flush(stdout)
end
