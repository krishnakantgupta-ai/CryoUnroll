#!/bin/bash
#SBATCH --job-name=cub_extds
#SBATCH --partition=braf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=logs/extds_%j.out
#SBATCH --error=logs/extds_%j.err
# DeepDeWedge and IsoNet, one model per dataset (synthetic 'main' condition).
set -e
source $HOME/miniconda3/bin/activate cubench
cd $SLURM_SUBMIT_DIR
nvidia-smi
python scripts/run_synthetic.py --config configs/synthetic.yaml --steps external_ds metrics
