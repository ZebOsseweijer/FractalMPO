#!/bin/bash -l
#SBATCH --job-name=BENCH_C_op_g17
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --gres=min-cuda-cc:80,min-vram:80g
#SBATCH --gpus=1
#SBATCH --output=logs/paper/%x-%j.out
#SBATCH --error=logs/paper/%x-%j.err

set -euo pipefail

# Bond dimensions of the SP2 projector P (and Q = 1 - P) and of the local
# Chern marker operator C_op at g=17, flux model, filling 1/3 (the trivial
# gap at g=6, exact at g=17: Nocc = 3^16 = 43046721). The earlier default
# 318/729 (Nocc = 56332746) failed in SP2 in job 20387435.
#
#   sbatch jobs/local_chern/bench_C_op_g17.sh                      # defaults
#   sbatch jobs/local_chern/bench_C_op_g17.sh <Nocc> <maxdim> <Λ>  # overrides
#
# --time=24:00:00 is a guess: at g=6 on CPU, C_op took ~10 min for ~20
# MPO x MPO products at bond dim ~600; at g=17 with maxdim=3000 on GPU each
# product is far larger and nothing has been timed yet. The result file is
# written after the projector stage, so a time-out/OOM during C_op still
# records P's bond dimensions -- resubmit with more time or a lower maxdim.
#
# >=80 GB VRAM requested because bond dims up to maxdim=3000 on both sides
# of an MPO x MPO apply are expected to be memory-bound. GPU memory is
# sampled every 30 s with nvidia-smi into logs/paper/<job>-<id>.gpumem.csv,
# which catches the true peak (the script itself only records the CUDA.jl
# pool after each stage).

PROJECT_DIR="$WRKDIR/FractalMPO"

cd "$PROJECT_DIR"
mkdir -p logs/paper

source "$PROJECT_DIR/env.sh"

echo "Job ID:       $SLURM_JOB_ID"
echo "Host:         $(hostname)"
echo "Julia:        $(which julia)"
echo "Threads:      $SLURM_CPUS_PER_TASK"
echo "GPU devices:  ${CUDA_VISIBLE_DEVICES:-unset}"

nvidia-smi

GPUMEM_LOG="logs/paper/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.gpumem.csv"
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu \
    --format=csv -l 30 > "$GPUMEM_LOG" &
GPUMEM_PID=$!
trap 'kill $GPUMEM_PID 2>/dev/null || true' EXIT

julia \
    --project="$PROJECT_DIR" \
    --threads="$SLURM_CPUS_PER_TASK" \
    "$PROJECT_DIR/scripts/local_chern/cluster/bench_C_op_g17.jl" "$@"

echo "Peak GPU memory used (nvidia-smi, 30 s sampling):"
tail -n +2 "$GPUMEM_LOG" | awk -F', ' '{gsub(/ MiB/, "", $2); if ($2 > m) m = $2} END {print m " MiB"}'
