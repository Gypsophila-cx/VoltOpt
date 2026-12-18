using FFTW

# =======================================================================================
"""
    cheb2_vals2coeffs(V::AbstractMatrix{T}; tol=eps()) where T<:Real

Convert values on a tensor grid of Chebyshev extrema to coefficients.
Trim trailing rows and columns whose maximum absolute entry is at most `tol`.
"""
function cheb2_vals2coeffs(V::AbstractMatrix{T}; tol=eps()) where T<:Real
    Nx, Ny = size(V)
    if Nx < 2 || Ny < 2
        error("The input matrix must have at least two rows and two columns.")
    end
    
    C_raw = FFTW.r2r(V, FFTW.REDFT00)
    
    C = C_raw ./ ((Nx - 1) * (Ny - 1))
    
    # Halve the endpoint coefficients once per axis.
    C[1, :] ./= 2.0
    C[end, :] ./= 2.0
    C[:, 1] ./= 2.0
    C[:, end] ./= 2.0
    
    # Retain at least the constant mode in each direction.
    n_eff, m_eff = 1, 1
    
    for i in Nx:-1:1
        if maximum(abs, @view C[i, :]) > tol
            n_eff = i
            break
        end
    end
    
    for j in Ny:-1:1
        if maximum(abs, @view C[:, j]) > tol
            m_eff = j
            break
        end
    end
    
    return C[1:n_eff, 1:m_eff]
end

# =======================================================================================
"""
Interpolate `K(x, y)` on successively finer Lobatto grids and return its Chebyshev coefficients.
"""
function adaptive_cheb2_coeffmat(K::Function; tol=eps(), max_N=1024, initial_N=16)
    N = initial_N
    
    while N <= max_N
        # Use the same N Lobatto nodes on both axes.
        x = cos.( (0:N-1) .* (π / (N-1)) )
        y = x
        
        V = [K(xi, yj) for xi in x, yj in y]
        
        C = FFTW.r2r(V, FFTW.REDFT00)
        
        # Normalize the two unscaled DCT-I transforms.
        C ./= (N - 1)^2
        
        # K(x,y) ≈ sum( C[i,j] * T_{i-1}(x) * T_{j-1}(y) )
        C[1, :] ./= 2; C[N, :] ./= 2
        C[:, 1] ./= 2; C[:, N] ./= 2
        
        # Check the last two modes on both axes before truncating.
        max_c = maximum(abs, C)
        tail_error = max(maximum(abs, C[N-1:N, :]), maximum(abs, C[:, N-1:N]))
        
        if tail_error <= tol * max_c || tail_error <= eps()
            return truncate_coeffs_robust(C, tol)
        end
        
        N *= 2
    end
    
    @warn "Grid limit max_N=$(max_N) reached. The coefficient tail may exceed tol=$(tol)."
    return C
end

"""
Trim small or nearly flat tails from both axes of the coefficient matrix.
"""
function truncate_coeffs_robust(C::Matrix{Float64}, tol::Float64)
    max_c = maximum(abs, C)
    if max_c == 0 
        return C[1:1, 1:1] 
    end
    
    n, m = size(C)
    
    row_norms = [maximum(abs, @view C[i, :]) for i in 1:n]
    col_norms = [maximum(abs, @view C[:, j]) for j in 1:m]
    
    # Choose independent row and column cutoffs.
    row_cut = find_chop_index(row_norms, max_c, tol)
    col_cut = find_chop_index(col_norms, max_c, tol)
    
    return C[1:row_cut, 1:col_cut]
end

"""
Return the number of modes to retain from the nonincreasing envelope of `norms`.
"""
function find_chop_index(norms::Vector{Float64}, max_c::Float64, tol::Float64)
    N = length(norms)
    
    # A reverse cumulative maximum bridges zeros caused by parity.
    env = reverse(accumulate(max, reverse(norms)))
    
    # Bound the relative threshold below by machine precision.
    abs_threshold = max(tol * max_c, eps() * max_c)
    
    cut_idx = N
    for k in N:-1:1
        tail_max = env[k]
        tail_min = env[end] + eps() * max_c # Guard against a zero denominator.
        
        is_below_tol = tail_max <= abs_threshold
        
        # A low, nearly flat tail can be discarded even above the tolerance.
        is_flat_plateau = (tail_max < max_c * 1e-11) && (tail_max / tail_min < 100.0)
        
        if is_below_tol || is_flat_plateau
            cut_idx = k - 1
        else
            break
        end
    end
    
    return max(1, cut_idx)
end

# =======================================================================================
"""
    cheb_intmat(N::Int; square::Bool=false)

Build the Chebyshev coefficient matrix for integration from -1 to x.
The input consists of `N` coefficients for modes 0 through `N-1`.

The default `(N+1) × N` matrix retains the highest mode of the antiderivative.
Set `square=true` to omit this mode and return an `N × N` matrix.
"""
function cheb_intmat(N::Int; square::Bool=false)
    if N < 1
        error("N must be at least 1.")
    end
    
    S = zeros(Float64, N + 1, N)
    
    # The first mode satisfies C_1 = c_0 - c_2/2.
    if N >= 1
        S[2, 1] = 1.0
    end
    if N >= 3
        S[2, 3] = -0.5
    end
    
    # For n >= 2, C_n = (c_(n-1) - c_(n+1))/(2n).
    for n in 2:N
        S[n+1, n] = 1.0 / (2.0 * n)
        if n + 2 <= N
            S[n+1, n+2] = -1.0 / (2.0 * n)
        end
    end
    
    # Choose the constant term so the antiderivative vanishes at -1.
    for n in 1:N
        sign_val = (n % 2 == 1) ? 1.0 : -1.0
        S[1, :] .+= sign_val .* S[n+1, :]
    end
    
    if square
        return S[1:N, :]
    else
        return S
    end
end

# =======================================================================================
"""
    cheb_multmat(a::AbstractVector{T}, N::Int) where T <: Number

Build the truncated Chebyshev multiplication matrix for a function
with coefficient vector `a`.

The `N × N` matrix retains product modes 0 through `N-1`.
"""
function cheb_multmat(a::AbstractVector{T}, N::Int) where T <: Number
    n = length(a) - 1
    
    M = zeros(T, N, N)
    
    for k in 0:n
        for j in 0:N-1
            # Sum-frequency term in the Chebyshev product.
            d1 = k + j
            if d1 < N
                M[d1 + 1, j + 1] += a[k + 1] / 2.0
            end
            
            # Difference-frequency term.
            d2 = abs(k - j)
            if d2 < N
                M[d2 + 1, j + 1] += a[k + 1] / 2.0
            end
        end
    end
    
    return M
end