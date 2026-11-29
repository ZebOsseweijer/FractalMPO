#!/bin/bash -l
#SBATCH --job-name=RSCN_fillings_g10
#SBATCH --array=1-36
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=min-cuda-cc:80
#SBATCH --gpus=1
#SBATCH --output=logs/paper/%x-%A_%a.out
#SBATCH --error=logs/paper/%x-%A_%a.err

set -euo pipefail

# RSCN (real-space Chern marker), g=10, four marker regions per SP2 solve
# (prefixes 313, 33113, 3131, 313121 -> nu_2187, nu_243, nu_729, nu_81), flux model (phi=pi/6), at the exact
# in-gap fillings of flux_spectrum_C3_g10_phi=pi6_fermi_levels.txt.
#
# 432 gaps = 216 PHS pairs -> 216 SP2 + marker solves, split over the array:
# task k takes every NTASKS-th filling starting at k (36 tasks -> 6 each).
# NTASKS is fixed rather than read from the array size, so a test submission
# (sbatch --array=1) runs exactly task 1's share. To re-split, change NTASKS
# and --array together; preview the assignment with
#   julia --project=. scripts/rscn/cluster/rscn_scan_fillings.jl <levels> 0 36
#
# GPU, ComplexF64 (RSCN_GPU=0 runs the same script on the CPU). The only
# timing reference is SP2 at Nocc=N/3, g=10, F64, cutoff 1e-15 (2026-09-23,
# CPU): 26 iterations, chi=68, 576 s. Smaller gaps take more iterations and
# may need larger chi, so --time is a guess: time one task first
# (sbatch --array=1). --mem is host memory only; the MPOs live on the GPU.
#
# F64 cuSOLVER limit (InexactErrorDiagnostic.md 5.4): for cutoffs <= 1e-12 zipup
# goes through legacy gesvd, which fails (MethodError: iterate(::Nothing))
# once its (9chi_C) x (chi_A chi_B) matrix exceeds ~4e8 elements, i.e.
# chi ~ 350 in SP2's apply(X, X). The chi=68 above is far below that; a task
# that crashes this way at a small-gap filling has hit it.
#
# Each filling is checkpointed to its own file, so a timed-out task can be
# resubmitted unchanged and resumes where it stopped.
#
# Afterwards:
#   array_jobid=$(sbatch --parsable jobs/rscn/run_RSCN_fillings_g10.sh)
#   then, once done: julia --project=. scripts/rscn/cluster/rscn_scan_fillings_combine.jl <levels>

PROJECT_DIR="$WRKDIR/FractalMPO"

cd "$PROJECT_DIR"
mkdir -p logs/paper

source "$PROJECT_DIR/env.sh"

LEVELS="$PROJECT_DIR/data/Results/exact_spectrum/flux_spectrum_C3_g10_phi=pi6_fermi_levels.txt"
if [ ! -f "$LEVELS" ]; then
    echo "ERROR: Fermi-level file not found: $LEVELS" >&2
    exit 1
fi

echo "Job ID:       $SLURM_JOB_ID"
echo "Array job ID: $SLURM_ARRAY_JOB_ID"
NTASKS="${NTASKS:-36}"
echo "Array task:   $SLURM_ARRAY_TASK_ID / $NTASKS"
echo "Host:         $(hostname)"
echo "Julia:        $(which julia)"
echo "Julia version: $(julia --version)"
echo "Threads:      $SLURM_CPUS_PER_TASK"
echo "GPU devices:  ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Levels:       $LEVELS"

nvidia-smi

julia \
    --project="$PROJECT_DIR" \
    --threads="$SLURM_CPUS_PER_TASK" \
    "$PROJECT_DIR/scripts/rscn/cluster/rscn_scan_fillings.jl" \
    "$LEVELS" "$SLURM_ARRAY_TASK_ID" "$NTASKS"
