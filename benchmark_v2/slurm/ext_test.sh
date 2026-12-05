#!/bin/bash
#SBATCH --job-name=cub_ext1
#SBATCH --partition=braf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/ext1_%j.out
#SBATCH --error=logs/ext1_%j.err
# One-phantom test of IsoNet and DeepDeWedge (synthetic 'main' condition).
set -e
source $HOME/miniconda3/bin/activate cubench
cd $SLURM_SUBMIT_DIR
echo "Host: $(hostname)"
nvidia-smi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/run_synthetic.py --config configs/synthetic_ext1.yaml --steps external
