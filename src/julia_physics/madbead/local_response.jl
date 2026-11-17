# Adapter for arbitrary local travelling waves. The expression below is copied
# verbatim from E_field2_conv_1D_z in field_1D_fit.jl (see SOURCES.json).
# That upstream function embeds it in a 1D stack traversal; its public API does
# not accept the local waves produced by a 3D solver.
function local_response(RL, phase_term, δ, δc)
    E2_sub = δ*(RL[1]^2*phase_term .+ RL[2]^2*conj.(phase_term)) .+ 2*δc*RL[1]*RL[2]
    return E2_sub
end
