#!/bin/bash -l
#SBATCH --job-name=BENCH_dos_typicality_g17_gpu
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=min-cuda-cc:70,min-vram:32g
#SBATCH --gpus=1
#SBATCH --output=logs/paper/%x-%j.out
#SBATCH --error=logs/paper/%x-%j.err

set -euo pipefail

# g=17 GPU timing for 1 typicality-KPM sample at production params
# (Nmom=1500). Run this FIRST -- the CPU counterpart job
# (bench_dos_kpm_typicality_g17_cpu.sh) reads this job's result to bound
# its own runtime, so submit it with a dependency on this job's ID:
#
#   gpu_jobid=$(sbatch --parsable jobs/dos/bench_dos_kpm_typicality_g17_gpu.sh)
#   sbatch --dependency=afterok:$gpu_jobid jobs/dos/bench_dos_kpm_typicality_g17_cpu.sh
#
# --time=04:00:00 is a rough upper bound: the g=13 proxy took ~11min/
# sample, and g=17 could plausibly take substantially longer given
# larger expected bond dimensions -- if this times out, just resubmit
# with more time (only 1 sample is being timed, nothing to lose).
#
# GPU pinned to cuda-cc:70 (Volta, e.g. V100) with >=32GB VRAM
# specifically, rather than the min-cuda-cc:80 used elsewhere in this
# repo's jobs -- a deliberate choice for this benchmark, not a default.

PROJECT_DIR="$WRKDIR/FractalMPO"

cd "$PROJECT_DIR"
mkdir -p logs/paper

source "$PROJECT_DIR/env.sh"

echo "Job ID:       $SLURM_JOB_ID"
echo "Host:         $(hostname)"
echo "Julia:        $(which julia)"
echo "GPU devices:  ${CUDA_VISIBLE_DEVICES:-unset}"

nvidia-smi

julia \
    --project="$PROJECT_DIR" \
    --threads="$SLURM_CPUS_PER_TASK" \
    "$PROJECT_DIR/scripts/dos/cluster/bench_dos_kpm_typicality_g17.jl" gpu
