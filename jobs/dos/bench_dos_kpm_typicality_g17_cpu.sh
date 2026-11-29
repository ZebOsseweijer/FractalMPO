#!/bin/bash -l
#SBATCH --job-name=BENCH_dos_typicality_g17_cpu
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/paper/%x-%j.out
#SBATCH --error=logs/paper/%x-%j.err

set -euo pipefail

# g=17 CPU timing for 1 typicality-KPM sample at production params
# (Nmom=1500), for comparison against the GPU benchmark results (H200,
# and now A100 -- see bench_dos_kpm_typicality_g17_gpu_a100.sh; V100
# can't run under this repo's CUDA_Runtime_jll pin, min cc 7.5).
#
# This job bounds its own run to 1.1x the FASTEST already-completed GPU
# result via `timeout` -- if CPU is dramatically slower than even the
# fastest GPU there's no need to let it run to completion (same
# principle used for the earlier local laptop g=13 benchmark). It
# specifically points at the H200 result
# (bench_dos_kpm_typicality_g17_gpu.jld2, from the original benchmark
# run, before the script was updated to tag GPU result files by device
# name) since that's the tightest, most conservative bound -- if CPU
# doesn't even beat the fastest card, it certainly won't beat a weaker
# one either. Run this any time after that H200 result exists (no
# --dependency needed on the new V100 job).
#
# Two things fixed after the first attempt didn't even reach the first
# KPM log line before its budget ran out:
# - OPENBLAS_NUM_THREADS/OMP_NUM_THREADS are pinned to cpus-per-task
#   below. Left unset, BLAS can detect and try to use every core on the
#   physical node rather than just the 8 this job's cgroup actually
#   grants, causing thread oversubscription/thrashing (consistent with
#   the ~30% CPU efficiency seen).
# - Package precompilation (this script does `using CUDA` even on the
#   CPU path, and Julia's compiled-code cache can be invalidated by a
#   CPU-microarchitecture mismatch vs. wherever it was last built) now
#   happens in an UNTIMED warm-up step before the timed/bounded run --
#   the previous attempt's `timeout` wrapped precompilation together
#   with the actual computation, so a slow first-time compile could
#   have consumed the entire budget before any real KPM step ran.

PROJECT_DIR="$WRKDIR/FractalMPO"

cd "$PROJECT_DIR"
mkdir -p logs/paper

source "$PROJECT_DIR/env.sh"

export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "Job ID: $SLURM_JOB_ID"
echo "Host:   $(hostname)"
echo "Julia:  $(which julia)"
echo "cpus-per-task: $SLURM_CPUS_PER_TASK (BLAS/OMP/MKL threads pinned to match)"

GPU_RESULT="$PROJECT_DIR/data/Results/bench_dos_kpm_typicality_g17_gpu.jld2"
if [[ ! -f "$GPU_RESULT" ]]; then
    echo "ERROR: GPU benchmark result not found at $GPU_RESULT -- run/finish the GPU benchmark job first." >&2
    exit 1
fi

T_GPU=$(julia --project="$PROJECT_DIR" -e 'using JLD2; print(JLD2.load(ARGS[1], "t_elapsed"))' "$GPU_RESULT")
LIMIT=$(awk "BEGIN { printf \"%d\", $T_GPU * 1.1 }")
echo "GPU t_elapsed = ${T_GPU}s, bounding CPU run to ${LIMIT}s (1.1x)"

echo "Warming up package precompilation (untimed, not counted against the ${LIMIT}s budget)..."
t_warm0=$(date +%s)
julia --project="$PROJECT_DIR" -e 'using ITensors, ITensorMPS, LinearAlgebra, CUDA, Adapt, Random, JLD2'
echo "Warm-up done in $(( $(date +%s) - t_warm0 ))s"

set +e
timeout "$LIMIT" julia \
    --project="$PROJECT_DIR" \
    --threads="$SLURM_CPUS_PER_TASK" \
    "$PROJECT_DIR/scripts/dos/cluster/bench_dos_kpm_typicality_g17.jl" cpu
exit_status=$?
set -e

if [[ $exit_status -eq 124 ]]; then
    echo "CPU run exceeded ${LIMIT}s (1.1x GPU time) and was killed -- GPU wins at g=17, no need for an exact CPU number."
else
    exit $exit_status
fi
