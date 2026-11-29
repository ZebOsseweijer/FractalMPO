#!/bin/bash -l
#SBATCH --job-name=DOS_typicality_g17_noflux_combine
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/paper/%x-%j.out
#SBATCH --error=logs/paper/%x-%j.err

set -euo pipefail

# Combine all g=17 NO-FLUX (phi=0) typicality batches (up to 2000
# samples total) from data/Results/noflux/. Run once every task of
# run_dos_typicality_g17_batches_noflux.sh has finished (successfully or
# not) -- submit as a dependent job:
#
#   array_jobid=$(sbatch --parsable jobs/dos/run_dos_typicality_g17_batches_noflux.sh)
#   sbatch --dependency=afterany:$array_jobid jobs/dos/run_dos_typicality_g17_combine_noflux.sh
#
# (afterany waits for every task in the array to finish, regardless of
# exit status -- deliberate, since combine_dos_kpm_typicality_g17.jl
# tolerates missing/partial batches on its own and reports what's
# missing rather than requiring a perfect 100/100.) CPU-only. PHS
# symmetrization is SKIPPED for noflux -- the no-flux model's hardcoded
# bounds (-2.2, 3.2) are not centred at 0 (center=0.5), so the odd-
# Chebyshev-moment-vanishes assumption behind PHS symmetrization does
# not hold here; see combine_dos_kpm_typicality_g17.jl's header.

PROJECT_DIR="$WRKDIR/FractalMPO"

cd "$PROJECT_DIR"
mkdir -p logs/paper

source "$PROJECT_DIR/env.sh"

echo "Job ID: $SLURM_JOB_ID"
echo "Host:   $(hostname)"
echo "Julia:  $(which julia)"

julia \
    --project="$PROJECT_DIR" \
    --threads="$SLURM_CPUS_PER_TASK" \
    "$PROJECT_DIR/scripts/dos/cluster/combine_dos_kpm_typicality_g17.jl" noflux
