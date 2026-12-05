#!/bin/bash
#SBATCH --job-name=cub_synth
#SBATCH --partition=braf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=logs/synth_%j.out
#SBATCH --error=logs/synth_%j.err
# Synthetic benchmark (ground truth): phantoms, classical methods, CryoUnroll, metrics.
set -e
source $HOME/miniconda3/bin/activate cubench
cd $SLURM_SUBMIT_DIR
echo "Host: $(hostname)  GPU: ${CUDA_VISIBLE_DEVICES:-not-set}"
nvidia-smi
python scripts/run_synthetic.py --config configs/synthetic.yaml --steps generate classical train cryounroll metrics
