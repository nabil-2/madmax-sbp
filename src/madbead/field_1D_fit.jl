# SBP Monte Carlo policy; field/integral physics is included from the original
# MADBead source under ../julia_physics/madbead/ by MADBead.jl.
function fit_E_z_MC(ν,z,∫dA_E,p0_all,keys_optim,keys_fixed,keys_helper,N_mc)
    keys_all = [keys_optim...,keys_fixed...]
    nparam_optim = length(keys_optim)
    nparam_all = length(p0_all)
    p_all_ν_mc = DataFrame("f"=>ν)
    p0_rand = DataFrame((i=>(getfield(p0_all[i],:val).+getfield(p0_all[i],:err)*randn(N_mc)) for i in keys(p0_all))...)
    [p_all_ν_mc[!,key].=[p0_rand[!,key]] for key in keys(p0_all)];

    r_b = p0_all["r_b"]
    V_b = 4/3*π*r_b^3
    ϵ_b = p0_all["ϵ_b"]
    α_0 = 3*(ϵ_b-1)*V_b/(ϵ_b+2)

    r_b_rand = p0_rand[!,"r_b"]
    V_b_rand = 4/3*π*r_b_rand.^3
    ϵ_b_rand = p0_rand[!,"ϵ_b"]
    α_0_rand = @. 3*(ϵ_b_rand-1)*V_b_rand/(ϵ_b_rand+2)


    δ_mie_rand = [MADBead.calc_δ_e_mie(ϵ_b_rand[i],r_b_rand[i];f=f) for i in 1:N_mc, f in ν]
    δc_mie_rand = [MADBead.calc_δ_c_mie(ϵ_b_rand[i],r_b_rand[i];f=f) for i in 1:N_mc, f in ν];

    p_res = zeros(length(keys_optim),length(ν),N_mc)
    lower = fill(-Inf, nparam_optim)
    upper = fill(Inf, nparam_optim)
    for (k, key) in enumerate(keys_optim)
        if startswith(key, "d_v_") || startswith(key, "d_d_") || key == "r_b"
            lower[k] = 0.0
        end
    end
    Threads.@threads for f in 1:length(ν)
        ref = getfield.(abs.(∫dA_E[f,:]),:val)
        ref_err = abs.(getfield.(abs.(∫dA_E[f,:]),:err))
        ref_err[.!isfinite.(ref_err)] .= 0.0
        for i in 1:N_mc
            ref_rand = ref .+ ref_err .* randn(length(ref))

            scale = α_0.val/α_0_rand[i]
            if !(isfinite(scale) && scale > 0)
                scale = 1.0
            end
            ref_rand = ref_rand .* sqrt(scale)

            finite_mask = isfinite.(z) .& isfinite.(ref_rand)
            z_fit = z[finite_mask]
            ref_fit = ref_rand[finite_mask]

            p0_optim = [p0_rand[i,key] for key in keys_optim]
            p0_optim[1] = mean(ref_fit)/2
            function model(z,p::Array{T}) where T<:Real
                p1 = Dict{String,T}()
                [p1[keys_optim[j]]=p[j] for j in 1:length(p)]
                [p1[key]=p0_rand[i,key] for key in keys_fixed]
                [p1[key]=p0_all[key].val for key in keys_helper]
                E_abs = sqrt.(abs.(MADBead.E_field2_conv_1D_z_param(z,p1;
                            f=ν[f],δ=δ_mie_rand[i,f],δc=δc_mie_rand[i,f])))
                if any(!isfinite, E_abs)
                    return fill(1e12, length(z))
                end
                return E_abs
            end
            try
                fitlsq = curve_fit(model,z_fit,ref_fit,p0_optim;autodiff=:forwarddiff,lower=lower,upper=upper)
                p_fit = coef(fitlsq)
                if all(isfinite, p_fit)
                    p_res[:,f,i] = p_fit
                else
                    p_res[:,f,i] = p0_optim
                end
            catch
                p_res[:,f,i] = p0_optim
            end
        end
    end
    for f in 1:length(ν),k in 1:length(keys_optim)
            p_all_ν_mc[f,keys_optim[k]] = p_res[k,f,:]
    end
    return  p_all_ν_mc
end
