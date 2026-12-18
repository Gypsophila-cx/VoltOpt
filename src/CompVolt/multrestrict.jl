using FastTransforms, LinearAlgebra

function multrestrict(c::AbstractVector{<:Real})
    c_float = float.(c)
    T = eltype(c_float)
    N = length(c_float) - 1
    C = zeros(T, N + 1, N + 1)

    # Combine adjacent modes before converting the first row to Chebyshev form.
    c_mod = copy(c_float)
    c_mod[1] *= 2.0
    c_new = similar(c_float)
    @inbounds for i in 1:N
        c_new[i] = (c_mod[i] + c_mod[i+1]) / 2.0
    end
    c_new[N+1] = c_mod[N+1] / 2.0

    ll = leg2cheb(c_new)                           
    C[1, :] .= ll

    # Nonzero diagonals of the upper triangular operators S0 and K.
    @inline S0_diag0(I) = I == 1 ? 1.0 : 0.5
    @inline S0_diag2(I) = -0.5

    @inline K_diag0(I) = -0.5 * (I - 1)
    @inline K_diag1(I) = 1.0 * I
    @inline K_diag2(I) = -0.5 * (I + 1)

    # Solve each row by back substitution, starting with the two boundary columns.
    @inbounds for k in 1:N
        let I = N + 1
            u_val = ((k - 1) * S0_diag0(I) + K_diag0(I)) * C[k, I]
            D0_LHS = k * S0_diag0(I) - K_diag0(I)
            C[k+1, I] = u_val / D0_LHS
        end

        if k < N
            let I = N
                # The first superdiagonal of S0 vanishes.
                u_val = ((k - 1) * S0_diag0(I) + K_diag0(I)) * C[k, I] + 
                        K_diag1(I) * C[k, I+1]
                
                rhs_eff = u_val + K_diag1(I) * C[k+1, I+1]
                D0_LHS = k * S0_diag0(I) - K_diag0(I)
                C[k+1, I] = rhs_eff / D0_LHS
            end
        end

        for I in N-1:-1:k+1
            u_val = ((k - 1) * S0_diag0(I) + K_diag0(I)) * C[k, I] +
                    K_diag1(I) * C[k, I+1] +
                    ((k - 1) * S0_diag2(I) + K_diag2(I)) * C[k, I+2]

            rhs_eff = u_val + K_diag1(I) * C[k+1, I+1] -
                      (k * S0_diag2(I) - K_diag2(I)) * C[k+1, I+2]

            D0_LHS = k * S0_diag0(I) - K_diag0(I)
            C[k+1, I] = rhs_eff / D0_LHS
        end
    end

    # Restore the row normalization and recover the constant coefficient.
    @views C[2:end, :] .*= 2.0

    sum_c1 = zero(T)
    @inbounds @simd for j in 2:N+1
        sum_c1 += C[1, j]
    end
    C[1, 1] = sum(c_float) - sum_c1

    # Mirror the upper triangle, writing each lower column contiguously.
    @inbounds for i in 1:N+1
        for j in i+1:N+1
            C[j, i] = C[i, j]
        end
    end

    return C
end