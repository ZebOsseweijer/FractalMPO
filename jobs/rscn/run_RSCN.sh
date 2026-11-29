#!/bin/bash -l
#SBATCH --job-name=RSCN_g17_flux
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --gres=min-cuda-cc:80
#SBATCH --gpus=1
#SBATCH --output=logs/paper/%x-%j.out
#SBATCH --error=logs/paper/%x-%j.err

set -euo pipefail

# RSCN (real-space Chern marker, GPU), g=17, flux model (phi=pi/6).
#
# rscn_scan.jl no longer computes its own DOS/moments -- it reads them from
# a combined typicality file produced by combine_dos_kpm_typicality_g17.jl
# (run_dos_typicality_g17_combine_flux.sh). Run this only after that job has
# produced data/Results/flux/kpm_typicality_g17_Nmom1500_combined*_PHS.jld2 --
# submit as a dependent job on the combine step, same pattern as the
# combine scripts themselves:
#
#   combine_jobid=$(sbatch --parsable jobs/dos/run_dos_typicality_g17_combine_flux.sh)
#   sbatch --dependency=afterok:$combine_jobid jobs/rscn/run_RSCN.sh
#
# flux only: rscn_scan.jl assumes/relies on PHS moment-symmetrization
# (mirrors nu(Nocc) = nu(N-Nocc)), which combine only applies for flux --
# it refuses a noflux file outright.
#
# The combined file's name embeds nsamples_total, which depends on how many
# batches had finished when combine ran, so it is globbed rather than
# hardcoded -- this fails loudly (via `ls`) if combine hasn't produced one
# yet, rather than silently reusing some corrupted/nonexistent path.

# Working precision of the SP2 projector and the marker chain (F32 | F64).
# ComplexF32 halves every tensor in that chain, which both halves the GPU
# memory at maxdim=3000 and halves the bytes of the shared cuSOLVER workspace
# behind the Int32 Lwork overflow recorded in
# docs/InexactErrorDiagnostic.md.
#
# It is NOT free accuracy-wise. The truncation cutoffs have to be raised from
# 1e-13/1e-10 to 1e-7/1e-6 (eps(Float32)=1.2e-7, so the old ones sit below the
# noise floor and discard nothing), and because Tr(P) is extensive that looser
# cutoff loosens the SP2 occupation tolerance to ~cutoff*N, i.e. ~13 states out
# of 1.29e8 at g=17. The float format itself is no longer a factor there:
# fermi_projector_sp2 accumulates its traces in Float64 whatever the MPO's
# eltype. Validate an F32 scan against an F64 one at small g before trusting a
# production figure.
RSCN_PREC="${RSCN_PREC:-F32}"
export RSCN_PREC
# rscn_scan.jl reads all its settings from RSCN_*/MCW_* variables, and sbatch
# passes the submitting shell's environment on. Pin the ones not set here so a
# leftover export cannot silently change this run.
export RSCN_METHOD=sp2
unset RSCN_CUTOFF RSCN_TOL RSCN_NITER RSCN_MAXDIM MCW_TOL MCW_ALG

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
echo "RSCN_PREC:    $RSCN_PREC"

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
    "$PROJECT_DIR/scripts/rscn/cluster/rscn_scan.jl" "$DOS_FILE"
