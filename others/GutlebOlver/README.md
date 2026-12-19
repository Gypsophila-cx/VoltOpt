# Gutleb–Olver comparison methods

This Julia package provides the sparse comparison solvers used by VoltOpt
for second-kind Volterra integral equations and first-order Volterra
integro-differential equations. It has its own project environment.

The Volterra construction follows Gutleb and Olver [1]. It uses the
bivariate Clenshaw recurrence on the triangle described by Olver, Townsend
and Vasil [2]. The integro-differential solver follows Gutleb [3].
The implementation adapts the authors’ public Julia examples in
[SparseVolterraExamples.jl](https://github.com/TSGut/SparseVolterraExamples.jl)
to assemble the operator directly in banded storage.

## Run the examples

From the VoltOpt root, run

```bash
julia --project=others/GutlebOlver -e "using Pkg; Pkg.instantiate(); Pkg.test()"
julia --project=others/GutlebOlver others/GutlebOlver/examples/solve_simple_secondkind_sparse.jl
julia --project=others/GutlebOlver others/GutlebOlver/examples/solve_section522_k100_sparse.jl
```

For interactive use, start `julia --project=others/GutlebOlver` from the
same directory. The projection and assembly steps are available separately.

```julia
using GutlebOlver

rhs, info = build_go_rhs_coefficients(x -> sin(x), 32; alpha=0, beta=1)
plan = precompute_triangular_kernel_plan(12, true)
coeffs = triangular_kernel_coeffs_from_plan(plan, (x, y) -> y * exp(x^2))
Vraw = triVolterraFullKernelOpP01_strictband_from_coeffs(coeffs, 128, true)

simple = solve_simple_secondkind_sparse(N=32)
result = solve_section522_k100_sparse(N=128, kerneldepth=12)
```

## Constructing an operator

1. Project the right-hand side onto a shifted Jacobi basis with
   `build_go_rhs_coefficients`. The result contains `N` coefficients and
   diagnostics including the tail norm and validation error.
2. Build a triangular kernel plan once per depth and orientation. With
   `flip=true`, the plan samples `K(1-X,Y)`. Reuse the plan for different
   kernels on the same grid.
3. Apply the operator-valued Clenshaw recurrence to the triangular
   coefficients to construct the banded operator `Vraw`. Weighted lowering
   and reflection return the result to the physical interval. The final
   Jacobi conversion depends on the equation.

| Equation | Target Jacobi parameters | System |
|---|---|---|
| $u + Vu = f$ | $(0,1)$ | $I+V$ |
| $u = g + Vu$ | $(0,1)$ | $I-V$ |
| $u' - Vu = g$ with prescribed $u(0)$ | $(1,2)$ | Evaluation row for $u(0)$ followed by rows of $D-V$ |

The differential system has a banded body and a dense initial-value row.
The assembled system uses `SparseMatrixCSC`. Its upper bandwidth can reach
`N-1` even when the body has narrow bands. Use `safe_nnz`, `safe_bandwidth`
and `safe_density` to inspect storage without forming a dense matrix.

See the [module exports](src/GutlebOlver.jl) for the public interface and
the [stability study](../../test/go_instability/README.md) for the effect
of kernel depth on rounding errors.

## Regression example

The regression uses Gutleb’s high-order example [3] with kernel
$K(x,y)=y e^{x^2}$ and exact solution $u(x)=\arctan(kx)$.
See [equations (22)–(23) in the preprint](https://arxiv.org/pdf/2005.06081#page=15).
The [stored reference values](test/golden_section522_k100.toml) use
`k=100`, `N=128` and `kerneldepth=12`. The maximum absolute error
is about `9.40e-8`, and the relative residual in the body is about `1.12e-7`.

| Operator | Nonzeros | Lower and upper bandwidth |
|---|---:|---:|
| Raw Volterra operator | 2,812 | (11, 11) |
| Differential system body | 3,273 | (12, 14) |
| Complete system | 3,388 | (13, 127) |

## References

1. T. S. Gutleb and S. Olver, [A sparse spectral method for Volterra integral equations using orthogonal polynomials on the triangle](https://doi.org/10.1137/19M1267441), *SIAM Journal on Numerical Analysis* **58** (2020), 1993–2018.

2. S. Olver, A. Townsend and G. Vasil, [A sparse spectral method on triangles](https://doi.org/10.1137/19M1245888), *SIAM Journal on Scientific Computing* **41** (2019), A3728–A3756.

3. T. S. Gutleb, [A fast sparse spectral method for nonlinear integro-differential Volterra equations with general kernels](https://doi.org/10.1007/s10444-021-09866-7), *Advances in Computational Mathematics* **47** (2021), Article 42.
