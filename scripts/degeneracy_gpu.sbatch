#!/bin/bash
#SBATCH --account=unihh2
#SBATCH --partition=allgpu
#SBATCH --constraint=GPUx1&[H200|A100|V100]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=sbp-degeneracy
#SBATCH --output=outputs/degeneracy/jobs/%A_%a.out
#SBATCH --error=outputs/degeneracy/jobs/%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MADMAX_SBP_BLAS_THREADS=1
export MADMAX_SBP_JULIA_THREADS=12 MADMAX_SBP_BACKEND=cuda MPLBACKEND=Agg
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-$PWD/outputs/native_julia/depot:$PWD/../spider-bead-pull-ai/src-ai/three_d/runtime/depot:${HOME}/.julia}"
exec /software/mamba/2024.01/bin/python -u -m src.degeneracy_batch "$@"
