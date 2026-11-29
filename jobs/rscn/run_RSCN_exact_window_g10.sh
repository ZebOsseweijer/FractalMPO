#!/bin/bash -l
#SBATCH --job-name=RSCN_exact_window_g10
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --output=logs/paper/%x-%j.out
#SBATCH --error=logs/paper/%x-%j.err

set -euo pipefail

# Exact (C3-sector) Kitaev marker at g=10 at EVERY non-degenerate gap with
# E_F in [1.4, 1.6] (~1169 fillings; the NH=999 run has only 32 there), for the
# region [3,1,3,1,2] of the window eigenvector plots (exact_c3_window_eigvecs.jl),
# plus its C3 image [1,2,1,2,3] as a rotation check (must match to roundoff).
# Same diagonalization cost as run_RSCN_exact_g10.sh; the sweep itself is cheap.
# Output: data/Results/exact_spectrum/rscn_exact_g10_prefix<digits>_E1.4_1.6.{jld2,png,pdf}

PROJECT_DIR="$WRKDIR/FractalMPO"

cd "$PROJECT_DIR"
mkdir -p logs/paper

source "$PROJECT_DIR/env.sh"

echo "Job ID:       $SLURM_JOB_ID"
echo "Host:         $(hostname)"
echo "Julia:        $(which julia)"
echo "Threads:      $SLURM_CPUS_PER_TASK"

RSCN_EXACT_WINDOW=1.4,1.6 julia \
    --project="$PROJECT_DIR" \
    "$PROJECT_DIR/scripts/rscn/cluster/rscn_exact_c3.jl" \
    10 3,1,3,1,2 1,2,1,2,3
