#!/usr/bin/env bash
#SBATCH --job-name=sbp-cuda-tests
#SBATCH --account=unihh2
#SBATCH --partition=maxgpu,comgpu
#SBATCH --constraint=A100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/cuda_runtime/tests_%j.out
#SBATCH --error=outputs/cuda_runtime/tests_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p outputs/cuda_runtime
export CUDA_VISIBLE_DEVICES=0
export MADMAX_SBP_BACKEND=cuda
export MADMAX_SBP_JULIA_THREADS="${SLURM_CPUS_PER_TASK}"
export MADMAX_SBP_BLAS_THREADS=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -u -m unittest discover -s tests -v
