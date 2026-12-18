function vals2cheb(v::AbstractVector)
    N = length(v) - 1
    
    # Extend evenly to length 2N without duplicating the endpoints.
    V = vcat(v, v[end-1:-1:2])
    
    C = real.(fft(V)) ./ N
    
    # Keep the nonnegative frequencies and halve the two endpoint modes.
    coeffs = C[1:N+1]
    coeffs[1] /= 2.0
    coeffs[end] /= 2.0
    
    return coeffs
end