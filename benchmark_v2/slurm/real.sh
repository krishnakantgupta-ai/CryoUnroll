#!/bin/bash
#SBATCH --job-name=cub_real
#SBATCH --partition=braf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=logs/real_%j.out
#SBATCH --error=logs/real_%j.err
# Real-data benchmark: classical methods, CryoUnroll training + reconstruction,
# held-out-tilt test. Resubmit the same script if it stops: finished steps are skipped.
set -e
source $HOME/miniconda3/bin/activate cubench
cd $SLURM_SUBMIT_DIR
echo "Host: $(hostname)  GPU: ${CUDA_VISIBLE_DEVICES:-not-set}"
nvidia-smi
python scripts/run_real.py --config configs/real.yaml --steps classical train cryounroll wedgetest summary
