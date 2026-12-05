#!/bin/bash
#SBATCH --job-name=cub_test
#SBATCH --partition=braf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/test_%j.out
#SBATCH --error=logs/test_%j.err
set -e
source $HOME/miniconda3/bin/activate cubench
cd $SLURM_SUBMIT_DIR
echo "Host: $(hostname)  GPU: ${CUDA_VISIBLE_DEVICES:-not-set}"
nvidia-smi
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m pytest tests -q
