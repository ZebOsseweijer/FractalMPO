#!/bin/bash -l
#SBATCH --job-name=RSCNmcw_g17_flux
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --gres=min-cuda-cc:80
#SBATCH --gpus=1
#SBATCH --output=logs/paper/%x-%j.out
#SBATCH --error=logs/paper/%x-%j.err

set -euo pipefail

# RSCN by McWEENY purification (real-space Chern marker, GPU), g=17, flux
# model (phi=pi/6). Companion to run_RSCN.sh, which drives SP2 by occupation;
# this one drives McWeeny by Fermi ENERGY.
#
# THIS JOB DOES NOT CONVERGE, BY DESIGN. McWeeny's tolerance is an absolute
# trace difference and at g=17 (N=1.29e8) nothing reaches it, so every one of
# the nE points will exhaust RSCN_NITER and emit a non-convergence warning. The
# marker is computed anyway. A log full of those warnings is the expected
# output, not a failed run -- see the header of rscn_scan.jl for what
# the resulting nu(E) can and cannot be used for (short version: treat each nu
# as a lower bound on |nu| of unquantified tightness until validated against
# an exact small-g calculation at the same settings).
#
# Run after the combine job has produced the moments, same dependency pattern
# as run_RSCN.sh:
#
#   combine_jobid=$(sbatch --parsable jobs/dos/run_dos_typicality_g17_combine_flux.sh)
#   sbatch --dependency=afterok:$combine_jobid jobs/rscn/run_RSCN_mcweeny.sh
#
# flux only: the script refuses a noflux file outright.

# Working precision. F32 is the default because this is a GPU job: it halves
# every tensor in the chain and halves the bytes of the shared cuSOLVER
# workspace behind the Int32 Lwork overflow in InexactErrorDiagnostic.md.
# The accuracy cost is NOT negligible -- measured |nu - nu_exact| at g=8 was
# 1.3e-3 for F32 against 4.1e-7 for F64 -- and it cannot be reduced by
# tightening the cutoff, since 1e-7 is already at eps(Float32)=1.2e-7.
RSCN_PREC="${RSCN_PREC:-F32}"

# 200 McWeeny iterations per energy, as specified. Every point uses the full
# budget (see above), so this multiplies the walltime directly: nE x RSCN_NITER
# squarings plus nE marker evaluations.
RSCN_NITER="${RSCN_NITER:-200}"

# Number of energy points. MUST STAY EVEN on the symmetric window: an odd nE
# puts a grid point at E=0, which sits inside the phi=pi/6 flat band where the
# occupied subspace is not basis-independent and nu is not well defined.
RSCN_NE="${RSCN_NE:-20}"

# Halved relative to run_RSCN.sh's 3000: fermi_projector_purification squares
# at 2*maxdim internally, so 1500 here gives the same 3000-wide intermediate.
RSCN_MAXDIM="${RSCN_MAXDIM:-1500}"

RSCN_METHOD=mcweeny
export RSCN_METHOD RSCN_PREC RSCN_NITER RSCN_MAXDIM
# sbatch passes the submitting shell's environment on; drop the SP2-only and
# cutoff settings of rscn_scan.jl so a leftover export cannot change this run.
# (MCW_TOL / MCW_ALG stay overridable, as before.)
unset RSCN_CUTOFF RSCN_TOL

PROJECT_DIR="$WRKDIR/FractalMPO"

cd "$PROJECT_DIR"
mkdir -p logs/paper

source "$PROJECT_DIR/env.sh"

echo "Job ID:        $SLURM_JOB_ID"
echo "Host:          $(hostname)"
echo "Julia:         $(which julia)"
echo "Julia version: $(julia --version)"
echo "Threads:       $SLURM_CPUS_PER_TASK"
echo "GPU devices:   ${CUDA_VISIBLE_DEVICES:-unset}"
echo "RSCN_PREC:     $RSCN_PREC"
echo "RSCN_NITER:    $RSCN_NITER"
echo "RSCN_MAXDIM:   $RSCN_MAXDIM"
echo "nE:            $RSCN_NE"

nvidia-smi

DOS_FILE=$(ls "$PROJECT_DIR"/data/Results/flux/kpm_typicality_g17_Nmom1500_combined*_PHS.jld2 2>/dev/null | head -n1)
if [ -z "$DOS_FILE" ]; then
    echo "ERROR: no combined flux DOS file found under data/Results/flux/ -- has the combine job run?" >&2
    exit 1
fi
echo "DOS file:      $DOS_FILE"

julia \
    --project="$PROJECT_DIR" \
    --threads="$SLURM_CPUS_PER_TASK" \
    "$PROJECT_DIR/scripts/rscn/cluster/rscn_scan.jl" "$DOS_FILE" "$RSCN_NE"
