#!/bin/bash -l
#SBATCH --job-name=RSCN_fillings_cpu
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=logs/paper/%x-%A_%a.out
#SBATCH --error=logs/paper/%x-%A_%a.err

set -euo pipefail

# CPU rerun of rscn_scan_fillings.jl, ONE filling per array task, for the
# fillings the GPU array job (run_RSCN_fillings_g10.sh) did not produce.
#
# Input: a file with one Nocc per line, e.g. the one written by
# rscn_scan_fillings_combine.jl. Array task k solves line k:
#
#   LIST=data/Results/flux/rscn_fillings_g10_missing.txt
#   sbatch --array=1-$(wc -l < $LIST) jobs/rscn/run_RSCN_fillings_cpu.sh $LIST
#
# Output goes to the same per-filling files as the GPU job, so the combine
# step picks them up unchanged. Memory: zipup holds a (9chi) x chi^2 tensor,
# ~9 chi^3 x 16 B (chi=600: 31 GB, chi=800: 74 GB, chi=1200: 250 GB).

PROJECT_DIR="$WRKDIR/FractalMPO"

cd "$PROJECT_DIR"
mkdir -p logs/paper

source "$PROJECT_DIR/env.sh"

LIST="${1:?usage: sbatch --array=1-<n> run_RSCN_fillings_cpu.sh <nocc_list.txt>}"
LEVELS="$PROJECT_DIR/data/Results/exact_spectrum/flux_spectrum_C3_g10_phi=pi6_fermi_levels.txt"

NOCC=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST" | tr -d '[:space:]')
if [ -z "$NOCC" ]; then
    echo "ERROR: no Nocc on line $SLURM_ARRAY_TASK_ID of $LIST" >&2
    exit 1
fi

export RSCN_NOCC="$NOCC"
export RSCN_GPU=0

echo "Job ID:       $SLURM_JOB_ID"
echo "Array job ID: $SLURM_ARRAY_JOB_ID"
echo "Array task:   $SLURM_ARRAY_TASK_ID"
echo "Host:         $(hostname)"
echo "Julia:        $(which julia)"
echo "Julia version: $(julia --version)"
echo "Threads:      $SLURM_CPUS_PER_TASK"
echo "List:         $LIST"
echo "Nocc:         $NOCC"

julia \
    --project="$PROJECT_DIR" \
    "$PROJECT_DIR/scripts/rscn/cluster/rscn_scan_fillings.jl" \
    "$LEVELS" 1 1
