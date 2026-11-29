"""
    FractalMPO

Library code of the project: generic MPO/MPS tools (`TensorNetworks/`) and the
Sierpinski-gasket lattice, Hamiltonians and spectral tools built on them
(`Sierpinski/`). Only function definitions live here; everything that runs a
calculation is a script under `scripts/` that starts with `using FractalMPO`.

Run scripts with the repository as the active project (`julia --project=<repo>`,
or `JULIA_PROJECT=@.` from `env.sh`), otherwise `using FractalMPO` is not found.
With Revise loaded first, edits to these files are picked up automatically.
"""
module FractalMPO

using ITensors, ITensorMPS, LinearAlgebra, SparseArrays
using CUDA, Adapt, NDTensors
using JLD2, ProgressMeter, TimerOutputs, Printf
using Random, Statistics
using QuanticsTCI
import TensorCrossInterpolation as TCI
import Quantics as Quantics

# ---------------------------------------------------------------------------
#   Data locations: <repo>/data/{Results,Figures}. Scripts build every output
#   (and stored-input) path from these, so they can move without breaking.
# ---------------------------------------------------------------------------
const DATA_DIR = joinpath(dirname(@__DIR__), "data")

"`resultsdir(parts...)` = <repo>/data/Results/parts... (not created; use mkpath)."
resultsdir(parts::AbstractString...) = joinpath(DATA_DIR, "Results", parts...)

"`figuresdir(parts...)` = <repo>/data/Figures/parts... (not created; use mkpath)."
figuresdir(parts::AbstractString...) = joinpath(DATA_DIR, "Figures", parts...)

export resultsdir, figuresdir

# Order matters only for types used in signatures; everything else is late-bound.
include("TensorNetworks/TNhelper.jl")
include("TensorNetworks/KPM.jl")
include("TensorNetworks/TDVP_DOS.jl")
include("TensorNetworks/Purification.jl")
include("TensorNetworks/TopoInv.jl")
include("Sierpinski/SGhelper.jl")
include("Sierpinski/Hamils.jl")
include("Sierpinski/LocalSpectral.jl")
include("Sierpinski/ExactC3.jl")

# Functions starting with `_` are internal and not exported; a script that
# needs one imports it explicitly, e.g. `using FractalMPO: _gpu_gc!`.

# TensorNetworks/TNhelper.jl
export to_device_like, run_gpu, bonddims, clean_GPU, index_to_digits, digits_to_index,
       mpo_dag, mpo_add, add_mpos, rescale_mpo, trace_mpo, mpo_dense, mps_dense,
       dense_to_mpo, mpo_diagonal_mps, mps2mpo, identity_mpo, identity_mpo_like,
       basis_state_mps, basis_states_mps, basis_state_mps_like, product_mpo, mpo_element,
       typical_mps, typical_mps_ensemble, low_lying_states

# TensorNetworks/KPM.jl
export jackson_kernel, load_Tn, moments_to_dense, dos_from_kpm_mpos, ldos_kpm_tn,
       reconstruct_nocc, KPM_save_Tn, KPM_tn, dos_kpm_tn,
       symmetrize_phs_moments, KPM_tn_timed, KPM_mps, KPM_mps_gpu, KPM_tn_gpu,
       dos_kpm_tn_gpu, dos_kpm_mps_typical_gpu, ldos_kpm_dense, KPM_dense,
       ldos_greensfunction, calculate_kpm_scaling, calc_kpm_bonddim_vs_order,
       dos_kpm_mps_typical, reconstruct_ldos, double_rescale_params, reconstruct_dos,
       jackson_window_weight, kpm_nmom_for_width,
       fermi_projector_from_files, fermi_projector_from_TNlist, fermi_projector_coefficients

# TensorNetworks/TDVP_DOS.jl
export choose_dt, gaussian_window, apply_window, dos_tdvp_tn, dos_tdvp_tn_gpu,
       reconstruct_dos_tdvp, reconstruct_nocc_tdvp

# TensorNetworks/Purification.jl
export fermi_projector_purification, fermi_projector_sp2, fermi_projector_eigenstates,
       sp2_mu_filter, sp2_mu_branches, sp2_mu_niter, fermi_projector_sp2_mu

# TensorNetworks/TopoInv.jl
export get_sin_op, get_cos_op, additive_trig_mpo, trig_ops, chern_marker_operator,
       ring_diagonal, chern_marker_diagonal,
       local_chern_marker, block_chern_marker, ipr, density_marker_mpo,
       corner_prefix_projector_mpo, wedge_charge, region_from_pos,
       prefix_region_projector_mpo, real_space_chern_marker

# Sierpinski/SGhelper.jl
export Point2D, Triangle2D, midpoint, triangle_center, subdivide_triangle,
       digits_to_triangle, digits_to_pos, positions, sub_set_digits, sub_set_states,
       triangle_matrix, subdivision_affine_matrices, position_mpo, outer_edge_digits,
       hole_loop_digits, embedded_hole_loop_digits

# Sierpinski/Hamils.jl
export shift_operator, hophamil_mpo, sierpinski_gasket_mpo, sierpinski_gasket_flux_mpo,
       triangle_honeycomb_mpo, sier_potential_mpo,
       H_sier_pot_mpo, H_haldane_base4_mpo, H_fractal_haldane_mpo, H_fractal_haldane_2_mpo

# Sierpinski/LocalSpectral.jl
export gasket_vertices, gasket_site_position, gasket_lattice_vectors,
       gasket_reciprocal_vectors, gasket_high_symmetry_points, kpath, planewave_mps,
       chebyshev_mpo_foreach, kpm_probe_moments, mpo_block_matrix, mps_block_vector,
       kpm_block_moments, kpm_block_moments_mps, block_site_positions,
       block_spectral_function, block_planewave_mps, dense_chern_marker,
       sparse_hamiltonian_from_mpo, sparse_block_moments, sparse_diagonal_moments

# Sierpinski/ExactC3.jl
export c3_perm, c3_sector_isometry, window_eigs, count_below

end # module
