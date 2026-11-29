#!/bin/bash -l
#SBATCH --job-name=RSCN_exact_g10
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --output=logs/paper/%x-%j.out
#SBATCH --error=logs/paper/%x-%j.err

set -euo pipefail

# Exact (C3-sector) Kitaev marker at g=10 at the 831 gaps of the NH=999 Fermi-level
# file, for several marker regions from one diagonalization: [3,3,1,1] (the
# region of the MPO array job), a nested size series around [3,1,3,1], and its
# C3 image [1,2,1,2] as a rotation check (must match [3,1,3,1] to roundoff).
# Three dense 19683x19683 complex eigenproblems with eigenvectors dominate;
# eigenvalues alone took 15-19 min per sector locally. Peak memory ~20-25 GB.
# Output: data/Results/exact_spectrum/rscn_exact_g10_prefix<digits>.{jld2,png,pdf}

PROJECT_DIR="$WRKDIR/FractalMPO"

cd "$PROJECT_DIR"
mkdir -p logs/paper

source "$PROJECT_DIR/env.sh"

LEVELS="$PROJECT_DIR/data/Results/exact_spectrum/flux_spectrum_C3_g10_phi=pi6_fermi_levels_nh999.txt"

echo "Job ID:       $SLURM_JOB_ID"
echo "Host:         $(hostname)"
echo "Julia:        $(which julia)"
echo "Threads:      $SLURM_CPUS_PER_TASK"

julia \
    --project="$PROJECT_DIR" \
    "$PROJECT_DIR/scripts/rscn/cluster/rscn_exact_c3.jl" \
    10 3,3,1,1 3,3,1,1,3 3,3,2,1 3,3,2,1,3 3,1,3 3,1,3,1 3,1,3,1,2 3,1,3,1,2,1 1,2,1,2 "$LEVELS"
