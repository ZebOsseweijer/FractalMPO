#!/bin/bash -l
#SBATCH --job-name=DOS_g17_noflux
#SBATCH --time=18:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --gres=min-cuda-cc:90
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

# DOS (GPU KPM), g=17, no-flux model (phi=0). Same system size as run_RSCN.sh.

PROJECT_DIR="$WRKDIR/FractalMPO"

cd "$PROJECT_DIR"
mkdir -p logs

source "$PROJECT_DIR/env.sh"

echo "Job ID:       $SLURM_JOB_ID"
echo "Host:         $(hostname)"
echo "Julia:        $(which julia)"
echo "Julia version: $(julia --version)"
echo "Threads:      $SLURM_CPUS_PER_TASK"
echo "GPU devices:  ${CUDA_VISIBLE_DEVICES:-unset}"

nvidia-smi

julia \
    --project="$PROJECT_DIR" \
    --threads="$SLURM_CPUS_PER_TASK" \
    "$PROJECT_DIR/scripts/dos/cluster/spectrum.jl" 0
