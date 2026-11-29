#!/bin/bash -l
#SBATCH --job-name=paper_kspace_g10
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --array=0-59
#SBATCH --output=logs/paper_kspace/%x-%A_%a.out
#SBATCH --error=logs/paper_kspace/%x-%A_%a.err

set -euo pipefail

# TN KPM moments for the paper k-space figure, g=10 flux pi/6: 5 BZ scales x 200 k
# (Nmom 1024) + 2 blocks x 257 kx + 2 blocks x 129 kx (Nmom 2048) = 1772 independent k.
# Triton run (4 threads/task, more threads cost ~5x the core-hours per k): 3.3-5.8 h per
# array task, ~1100 core-hours in total, < 2 GB per process.
# Each k is written to its own file and existing files are skipped, so a task that
# times out can simply be resubmitted (same array size, so the task split is unchanged).
#
#   mkdir -p logs/paper_kspace     # must exist before sbatch: Slurm opens --output first
#   sbatch jobs/local_kspace/run_paper_kspace_moments_g10.sh
#   rsync -av triton:/scratch/work/ossewez1/FractalMPO/data/Results/local_kspace/paper_g10/moments/ \
#         data/Results/local_kspace/paper_g10/moments/

PROJECT_DIR="$WRKDIR/FractalMPO"

cd "$PROJECT_DIR"
mkdir -p logs/paper_kspace

source "$PROJECT_DIR/env.sh"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "Job ID:       $SLURM_ARRAY_JOB_ID [$SLURM_ARRAY_TASK_ID / $SLURM_ARRAY_TASK_COUNT]"
echo "Host:         $(hostname)"
echo "Julia:        $(which julia)"
echo "Threads:      $SLURM_CPUS_PER_TASK"

julia \
    --project="$PROJECT_DIR" \
    --threads="$SLURM_CPUS_PER_TASK" \
    "$PROJECT_DIR/scripts/local_kspace/cluster/paper_kspace_moments_g10.jl" \
    "$SLURM_ARRAY_TASK_ID" "$SLURM_ARRAY_TASK_COUNT" "$@"
