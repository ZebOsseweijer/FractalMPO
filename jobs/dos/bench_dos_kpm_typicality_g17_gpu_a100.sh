#!/bin/bash -l
#SBATCH --job-name=BENCH_dos_typicality_g17_a100
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gpus=a100:1
#SBATCH --output=logs/paper/%x-%j.out
#SBATCH --error=logs/paper/%x-%j.err

set -euo pipefail

# g=17 GPU timing for 1 typicality-KPM sample, pinned specifically to an
# A100 (via --gpus=a100:1, an exact type request). This is the "weak
# GPU" data point for this repo's CUDA_Runtime_jll pin (LocalPreferences.toml,
# version = "13.0", min compute capability 7.5): V100 (cc 7.0) can't run
# at all under that pin (fails with a ptxas "sm_70 not defined" error),
# so A100 (cc 8.0) is the slowest GPU in Triton's fleet (V100, A100,
# H100, H200, B300) that actually works here -- the pin is believed
# deliberate (B300/Blackwell needs a recent toolkit), so it is NOT being
# changed to accommodate V100.
#
# bench_dos_kpm_typicality_g17.jl tags its saved GPU result file by the
# actual CUDA device name (data/Results/bench_dos_kpm_typicality_g17_gpu_<name>.jld2),
# so this run's result won't collide with the earlier H200 one -- check
# the log / that file to confirm SLURM actually gave you an A100.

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
