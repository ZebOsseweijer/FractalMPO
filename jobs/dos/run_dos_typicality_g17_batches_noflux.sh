#!/bin/bash -l
#SBATCH --job-name=DOS_typicality_g17_noflux_batch
#SBATCH --array=1-100%15
#SBATCH --time=07:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=min-cuda-cc:80
#SBATCH --gpus=1
#SBATCH --output=logs/paper/%x-%A_%a.out
#SBATCH --error=logs/paper/%x-%A_%a.err

set -euo pipefail

# Typicality-KPM (stochastic-trace, MPS-state) DOS, g=17, NO-FLUX model
# (phi=0). 100 independent batches of 20 samples each (2000 samples
# total), saved under data/Results/noflux/. See
# run_dos_typicality_g17_batches_flux.sh for the phi=pi/6 twin (same
# parameters otherwise) -- batch_dos_kpm_typicality_g17.jl takes the
# flux_tag as its second argument and picks phi/bounds/output subfolder
# from it.
#
# --time sizing: the pre-fix numbers (A100 ~450s/sample, H200 ~360s)
# came from double-rescaled runs (see d50f37f / double_rescale_params in
# KPM.jl), which squeezed the spectrum and effectively ran at ~1/3 the
# nominal Chebyshev resolution -- max bond dim ~150. With single rescaling
# the flux model reaches bond dim ~550 and an A100 takes 700-1050s/sample.
# --gres=min-cuda-cc:80 lets the scheduler hand out anything from A100
# up (V100 is excluded by this floor, and can't run under this repo's
# CUDA_Runtime_jll pin anyway), so A100 is the worst case: 20 samples/batch
# x 1050s = 21000s (5.8h), padded to --time=07:00:00 (~1.2x; fits the short partition) for
# per-sample variance and per-task startup/precompilation overhead.
# No-flux is expected to be cheaper but has not been re-measured post-fix,
# so it is capped at the same (safe) 07:00:00. Checkpointing (see
# batch_dos_kpm_typicality_g17.jl) means an under-estimate here just costs
# a cheap resubmit of whichever tasks time out, not lost work.
# --mem sizing: measured MaxRSS on the H200/A100 benchmark jobs was
# ~2.6-2.9GB; 16G gives a comfortable ~5.5x margin.
#
# batch_dos_kpm_typicality_g17.jl checkpoints after every sample and
# resumes from where it left off, so a task killed by walltime (or a
# transient node fault) only loses the one sample in flight, not the
# whole batch -- safe to just resubmit the same array index for any task
# that didn't finish.
#
# After all 100 tasks are done (or you've decided to stop waiting on
# stragglers), run the dependent combine job. Uses --dependency=afterany
# (NOT afterok): with 100 independent long GPU jobs run unattended over
# days, some individual tasks failing/timing out is expected, and
# afterok would mean the combine step never runs at all if even one
# task fails. combine_dos_kpm_typicality_g17.jl tolerates missing/
# partial batches itself (reports what's missing, uses whatever
# completed):
#   array_jobid=$(sbatch --parsable jobs/dos/run_dos_typicality_g17_batches_noflux.sh)
#   sbatch --dependency=afterany:$array_jobid jobs/dos/run_dos_typicality_g17_combine_noflux.sh

PROJECT_DIR="$WRKDIR/FractalMPO"

cd "$PROJECT_DIR"
mkdir -p logs/paper

source "$PROJECT_DIR/env.sh"

echo "Job ID:       $SLURM_JOB_ID"
echo "Array job ID: $SLURM_ARRAY_JOB_ID"
echo "Array task:   $SLURM_ARRAY_TASK_ID"
echo "Host:         $(hostname)"
echo "Julia:        $(which julia)"
echo "Julia version: $(julia --version)"
echo "Threads:      $SLURM_CPUS_PER_TASK"
echo "GPU devices:  ${CUDA_VISIBLE_DEVICES:-unset}"

nvidia-smi

julia \
    --project="$PROJECT_DIR" \
    --threads="$SLURM_CPUS_PER_TASK" \
    "$PROJECT_DIR/scripts/dos/cluster/batch_dos_kpm_typicality_g17.jl" "$SLURM_ARRAY_TASK_ID" noflux
