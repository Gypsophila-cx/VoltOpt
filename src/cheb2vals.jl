using FFTW

function cheb2vals_lobatto_fft(C::AbstractMatrix)
    N = size(C, 1)
    
    # Double the endpoint coefficients to compensate for the DCT-I weights.
    C_scaled = copy(C)
    C_scaled[1, :] .*= 2.0
    C_scaled[end, :] .*= 2.0
    
    # Transform each column along the first dimension.
    V = FFTW.r2r(C_scaled, FFTW.REDFT00, 1) ./ 2.0
    
    return V
end

function cheb2vals_2d_fft(C::AbstractMatrix)
    N = size(C, 1)
    
    C_scaled = copy(C)
    
    # Apply the endpoint correction on both axes. Corners receive a factor of four.
    C_scaled[1, :] .*= 2.0
    C_scaled[end, :] .*= 2.0
    
    C_scaled[:, 1] .*= 2.0
    C_scaled[:, end] .*= 2.0
    
    V = FFTW.r2r(C_scaled, FFTW.REDFT00)
    
    # The inverse scaling contributes a factor of 1/2 per axis.
    V ./= 4.0
    
    return V
end