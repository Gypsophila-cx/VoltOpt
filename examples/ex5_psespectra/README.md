# Example 5. Pseudospectra of a Volterra operator

This example computes contours of the reciprocal resolvent norm on
unweighted $L^2([-1,1])$ for the Volterra operator

```math
(Vu)(x)=-\mathrm{i}\int_{-1}^x J_1\bigl(2(x-y)+xy\bigr)u(y)\,dy,
\qquad \rho(z)=\frac{1}{\|(zI-V)^{-1}\|}.
```

A contour at level $\varepsilon$ traces points where $\rho(z)=\varepsilon$.
VoltOpt constructs the [banded Legendre matrix](../../README.md#legendre-specialization)
and rescales it to an orthonormal basis. The pseudospectrum calculation
follows Deng, Liu and Xu [1]. It uses adaptive QR solves to apply the
resolvent and its adjoint within a Lanczos iteration.

The [Julia implementation](ex5_continuous_pseudospectrum.jl) follows
Algorithms 2.1 and 3.1 of [1]. The authors’ [PseSp code](https://github.com/kuandeng/PseSp)
served as a reference for the QR and Lanczos routines. The local grid
refinement and plotting masks described below are specific to this example.

The filename retains `schur` for compatibility. The default computation uses
`Float64` and `ComplexF64` throughout.

## Run the example

Run these commands from the VoltOpt root after [installing the dependencies](../../README.md#installation-and-environment).
To reproduce the figures from the supplied samples, run

```bash
julia --project=. examples/ex5_psespectra/ex5_volterra_schur_besselj1.jl --reuse-frozen
matlab -batch "run('examples/ex5_psespectra/ex5_plot.m')"
```

Julia writes the CSV files and its own figures. The MATLAB command is optional.
To recompute every grid from the kernel, omit `--reuse-frozen`. Both approaches
replace the CSV exports and summary in `data/` and the Julia plots in `figures/`.

| Julia option | Operation |
|---|---|
| `--plot-only` | Redraw the Julia figures from the three exported CSV files. |
| `--quick` | Run the sampling and masking checks on small grids without writing the full outputs. |
| `--validate` | Also check the stored refinement grids, shared samples, boundaries and file hashes against [the snapshot manifest](data/float64_grid/default_freeze.toml). |
| `--reference` | Run the separate reference calculation with high-precision refinement near the origin. |

The hash checks compare exact file bytes, including line endings, with the
recorded snapshot. A change in a source file or project metadata can cause a
hash mismatch independently of the numerical checks.

## Reading the data

The main grid covers $[-0.4,0.4]\times[-0.5,0.2]$ in the complex plane.
Here $h$ denotes the spacing in each coordinate. The solver starts with a
local grid at $h/4$, reuses shared vertices and refines selected cells at
$h/16$ and $h/32$. Each contour comes from one grid.

| CSV suffix after `ex5_volterra_schur_besselj1` | Sampling | Contour levels |
|---|---|---|
| `_pseudospectrum.csv` | 320 × 300 main grid | $10^{-1}$ through $10^{-6}$ |
| `_local.csv` | 201 × 199 local grid at $h/8$ | $10^{-7}$ through $10^{-11}$ |
| `_bands.csv` | 17,177 sampled points at $h/32$ in the supplied data | $10^{-12}$ and $10^{-13}$ |

Use the `x` and `y` columns to locate samples in the sparse bands.
Reshaping those rows into a rectangular grid would misplace the samples.
The CSV files preserve raw values, solver diagnostics and status codes.
The plots use finite `log10_pse` values with `plot_valid=1` and leave unsampled
or rejected points and the origin blank.

## Accuracy near the origin

The roundoff check requires $\rho(z)>100\,\mathrm{eps}(\mathrm{Float64})$,
approximately $2.22\times10^{-14}$. The default plot therefore stops at
$10^{-13}$. The check is a screening criterion, not a bound on contour error.

In the supplied data, the lower imaginary-axis crossings at $10^{-12}$ and
$10^{-13}$ differ from the high-precision reference by about
$5.65\times10^{-8}$ and $2.41\times10^{-8}$, respectively. These comparisons
apply to the resolved arcs. Gaps and short segments remain near the origin,
so the plots do not establish whether the contours close at the cusp.

## Reference figures

The reference plot includes the $10^{-14}$ level. To redraw it from saved
data without repeating the high-precision computation, run

```bash
julia --project=. examples/ex5_psespectra/ex5_volterra_schur_besselj1.jl --reference --plot-only
matlab -batch "setenv('VOLTOPT_EX5_MODE','reference'); run('examples/ex5_psespectra/ex5_plot.m')"
```

Reference runs write to `reference/recomputed/`, preserving the supplied
[reference data](reference/data/) and [figures](reference/figures/).
Use `--reference --validate` for the reference solver checks.
The [source archive](reference/source_snapshot.zip) contains the comparison
scripts, intermediate measurements and figures for the refinement study.

## References

1. K. Deng, X. Liu and K. Xu, [A continuous approach to computing the pseudospectra of linear operators](https://doi.org/10.1137/24M1720135), *SIAM Journal on Scientific Computing* **48** (2026), A3293–A3319.
