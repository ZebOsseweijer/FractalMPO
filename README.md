# FractalMPO

Code for

> Z. F. Osseweijer, J. Malag, J. L. Lado, T. V. C. Antão, and A. Moustaj,
> *Topological states in fractals through a self-similar tensor network encoding*,
> [arXiv:2611.12546](https://arxiv.org/abs/2611.12546).

`FractalMPO` encodes tight-binding Hamiltonians on the Sierpiński gasket as matrix product
operators (MPOs). Each core of the MPO represents one length scale of the gasket, so the
bond dimension does not grow with the generation *g*. On top of this encoding the package
implements, for the flux kagome model on the gasket:

- the density of states by the kernel polynomial method (KPM), including stochastic-trace
  ("typicality") KPM up to *g* = 17;
- momentum-resolved spectral functions A(k, E), obtained by projecting onto plane waves;
- Fermi projectors by SP2 / McWeeny purification, and a hybrid scheme that combines an
  MPO projector with exact eigenstates from sparse diagonalization;
- the real-space Chern number (RSCN) as an MPO contraction, and the local Chern marker and
  local density of states (LDOS) resolved scale by scale.

## Installation

Requires Julia 1.10 (the `Manifest.toml` was resolved with 1.10.3). From the repository root:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

The GPU paths use CUDA.jl and need an NVIDIA GPU; the library itself loads without one.

## Usage

The library lives in `src/` (module `FractalMPO`). Everything that runs a calculation or
makes a plot is a script in `scripts/`. Run scripts from the repository root, with the
repository as the active project:

```sh
julia --project=. scripts/<topic>/local/<script>.jl [args]
sbatch jobs/<topic>/<job>.sh        # runs a scripts/<topic>/cluster/ script
```

Each script documents its arguments and environment variables in its header.
Outputs go to `data/Results/` and `data/Figures/` (see `resultsdir` / `figuresdir` in
`src/FractalMPO.jl`). The data is not part of this repository.

The job files in `jobs/` are Slurm scripts written for the Aalto Triton cluster
(`env.sh` loads its modules and sets the Julia depot). Paths, partitions and modules
must be adapted for other clusters.

## Layout

```
src/
  FractalMPO.jl          module, exports, data paths
  TensorNetworks/        generic MPO/MPS tools: KPM, purification, topological markers
  Sierpinski/            gasket geometry, Hamiltonian MPOs, exact C3-sector spectra,
                         momentum-resolved spectral functions
scripts/<topic>/{local,cluster}/
  lattice/               lattice and automaton plots, checks of the MPOs against dense matrices
  dos/                   density of states, exact spectra, LDOS
  local_kspace/          momentum-resolved spectral functions
  rscn/                  real-space Chern number
  local_chern/           local Chern marker
jobs/<topic>/            Slurm job files for the cluster scripts
test/                    consistency checks of the library against dense calculations
```

## Figures

| Figure | Content | Jobs (`jobs/`) | Scripts (`scripts/`) |
|---|---|---|---|
| 1(a), 1(d) | lattice with fluxes; MPO automaton | – | `lattice/local/Sierpinski_flux.jl`, `lattice/local/visualize_mpo_automaton.jl` |
| 3(a,b) | DOS, *g* = 17, without and with flux | `dos/run_dos_typicality_g17_batches_{noflux,flux}.sh`, `dos/run_dos_typicality_g17_combine_{noflux,flux}.sh` | `dos/cluster/batch_dos_kpm_typicality_g17.jl`, `dos/cluster/combine_dos_kpm_typicality_g17.jl`, `dos/local/plot_DOS.jl` |
| 3(c) | A(k, E) along Γ–K–M–Γ, *g* = 10 | `local_kspace/run_paper_kspace_moments_g10.sh` | `local_kspace/cluster/paper_kspace_moments_g10.jl`, `local_kspace/local/paper_kspace_sparse_moments_g10.jl`, `local_kspace/local/plot_paper_kspace_g10.jl` |
| 3(d), main | RSCN vs. Fermi energy, *g* = 10 | `rscn/run_RSCN_fillings_g10.sh` | `dos/local/flux_exact_spectrum_C3.jl`, `dos/local/safe_fillings.jl` (in-gap fillings), `rscn/cluster/rscn_scan_fillings.jl`, `rscn/cluster/rscn_scan_fillings_combine.jl` |
| 3(d), inset | RSCN by the hybrid method | – | `rscn/local/window_eigvecs_c3.jl`, `rscn/local/sp2_p0_cache.jl`, `rscn/local/rscn_hybrid_window_mpo.jl`, `rscn/local/plot_hybrid_mpo_regions.jl` |
| 4(a,c) | local Chern marker, *g* = 10 | – | `rscn/local/window_eigvecs_c3.jl`, `rscn/local/sp2_p0_cache.jl`, `local_chern/local/window_projector_mpo.jl`, `local_chern/local/hybrid_local_C_paper.jl`, `local_chern/local/replot_hybrid_local_C.jl` |
| 4(b,d) | LDOS, *g* = 10 | – | `dos/local/ldos_blocks_paper.jl`, `dos/local/replot_ldos_blocks.jl` |

Within a row, scripts are listed in the order they are run. Figure 2 is a schematic.

## Citation

If you use this code, please cite the paper above (arXiv:2611.12546).

## License

Copyright (C) 2026 Aalto University. Released under the GNU General Public License v3.0,
see [LICENSE](LICENSE).
