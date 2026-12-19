# Adaptive evaluation of nonlinear Volterra integrals

The input to `compVolt_nonlinear_fast` is a kernel and a vector of Chebyshev
coefficients. An oscillatory kernel can require a finer quadrature grid than
the degree of the input polynomial suggests. The adaptive evaluator doubles
the grid degree until both the integral values and the new coefficients
satisfy the tolerance.

```julia
using VoltOpt

cu = [1.0, 0.5]  # u(t) = 1 + t/2
K(x, t, z) = cos(40 * (x - t)) * z
result = compVolt_nonlinear_fast(K, cu; M0=16, tol=1e-10, Mmax=1024,
                                 return_info=true)
@show result.converged result.M result.eta result.theta
```

## Methods compared

The [benchmark](bench_nonlinear_volterra_clenshaw_vs_compvolt.jl) compares
two ways to evaluate the input polynomial on the transformed integration
grid. The direct method uses Clenshaw’s recurrence [1] at each point.
VoltOpt instead forms restriction coefficients and evaluates them with
cosine transforms, as described in the [VoltOpt preprint](../../README.md#preprint).

Both methods use Clenshaw–Curtis quadrature [2] for integration and the
same refinement tests below. The oscillation experiment compares the
adaptive VoltOpt result with a finer fixed-grid evaluation.

## Choosing a grid

A grid of degree `M` has `M+1` Chebyshev–Lobatto points per axis.
Pass `M`, `Nquad` or `grid` to use a fixed grid. By default the returned
coefficient vector has length `M+1` and can be longer than the input.
Use `truncate_output=true` only when the calling iteration needs the original
vector length. This discards higher modes regardless of their size.

Each refinement compares degrees `M` and `2M`. For nodal integrals `v` and
output coefficients `c`, the two indicators in Julia indexing are

```julia
eta = maximum(abs, vM .- v2M[1:2:end]) / max(1, maximum(abs, v2M))
theta = maximum(abs, c2M[M+2:2M+1]) / max(1, maximum(abs, c2M))
```

The first checks agreement at shared nodes. The second measures modes
`M+1` through `2M`. The finer grid is accepted when both are at most `tol`
(default `100eps(T)` for the real floating-point type `T`).

The two-dimensional workspace grows roughly fourfold at each doubling.
Set `Mmax` to bound the degree or `max_refinements` to limit the number of
doublings (default 8). If a limit prevents convergence, the default call
raises an error. With `return_info=true`, check `converged` before using
`coefficients` from the finest completed grid. Nonfinite kernel or transform
values raise an error identifying the stage and grid degree.

## Reproduce the oscillation experiment

From the repository root, run

```bash
julia --project=. test/compvolt_adaptive/runtests.jl
julia --project=. test/compvolt_adaptive/run_adaptive_oscillation.jl
matlab -batch "run('test/compvolt_adaptive/plot_adaptive_oscillation.m')"
```

The experiment keeps a degree-16 interpolant of $u(t)=e^t$ fixed and varies
$\omega$ in $K(x,t,z)=\cos(\omega(x-t))z$. It starts at degree 16 with
`tol=1e-10`, `Mmax=1024` and at most seven refinements. In the
[stored results](data/adaptive_oscillation.csv), the accepted degree grows
from 32 at frequency 0 to 512 at frequency 160.

The reference uses the same input coefficients on a fixed grid of degree
`max(2 * accepted_M, 256)`. Both outputs are evaluated at 1,025 common
Lobatto points. The maximum difference measures agreement with this finer
calculation and excludes the input interpolation error.
The timing columns report the minimum, lower quartile and median of the
adaptive evaluation after warmup. Input preparation and reference
calculations are excluded.

## References

1. C. W. Clenshaw, [A note on the summation of Chebyshev series](https://doi.org/10.1090/S0025-5718-1955-0071856-0), *Mathematical Tables and Other Aids to Computation* **9** (1955), 118–120.

2. C. W. Clenshaw and A. R. Curtis, [A method for numerical integration on an automatic computer](https://doi.org/10.1007/BF01386223), *Numerische Mathematik* **2** (1960), 197–205.
