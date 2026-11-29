#!/bin/bash -l
#SBATCH --job-name=RSCNf32c5_g17_flux
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --gres=min-cuda-cc:80
#SBATCH --gpus=1
#SBATCH --output=logs/paper/%x-%j.out
#SBATCH --error=logs/paper/%x-%j.err

set -euo pipefail

# RSCN (real-space Chern marker, GPU), g=17, flux model (phi=pi/6).
# Variant of run_RSCN.sh: ComplexF32, cutoff 1e-5, SP2 relative tol 1e-5,
# niter 300, 60 energies, marker computed regardless of SP2 convergence.
# Same script as run_RSCN.sh (rscn_scan.jl); the settings are the RSCN_*
# variables exported below.
#
# Results are rewritten after every point, so a walltime kill still leaves
# the finished (mid-spectrum first) points in the .jld2.
#
#   combine_jobid=$(sbatch --parsable jobs/dos/run_dos_typicality_g17_combine_flux.sh)
#   sbatch --dependency=afterok:$combine_jobid jobs/rscn/run_RSCN_f32_c1e-5.sh

# Must stay EVEN: an odd nE puts a grid point at E=0 (phi=pi/6 flat band).
RSCN_NE="${RSCN_NE:-60}"
# Fixed settings of this variant (see the header of rscn_scan.jl).
export RSCN_METHOD=sp2 RSCN_PREC=F32 RSCN_CUTOFF=1e-5 RSCN_TOL=1e-5 RSCN_NITER=300
# sbatch passes the submitting shell's environment on; drop the remaining
# rscn_scan.jl settings so a leftover export cannot change this run.
unset RSCN_MAXDIM MCW_TOL MCW_ALG

PROJECT_DIR="$WRKDIR/FractalMPO"

cd "$PROJECT_DIR"
mkdir -p logs/paper

source "$PROJECT_DIR/env.sh"

echo "Job ID:       $SLURM_JOB_ID"
echo "Host:         $(hostname)"
echo "Julia:        $(which julia)"
echo "Julia version: $(julia --version)"
echo "Threads:      $SLURM_CPUS_PER_TASK"
echo "GPU devices:  ${CUDA_VISIBLE_DEVICES:-unset}"
echo "nE:           $RSCN_NE"

nvidia-smi

DOS_FILE=$(ls "$PROJECT_DIR"/data/Results/flux/kpm_typicality_g17_Nmom1500_combined*_PHS.jld2 2>/dev/null | head -n1)
if [ -z "$DOS_FILE" ]; then
    echo "ERROR: no combined flux DOS file found under data/Results/flux/ -- has the combine job run?" >&2
    exit 1
fi
echo "DOS file:     $DOS_FILE"

julia \
    --project="$PROJECT_DIR" \
    --threads="$SLURM_CPUS_PER_TASK" \
    "$PROJECT_DIR/scripts/rscn/cluster/rscn_scan.jl" "$DOS_FILE" "$RSCN_NE"
