#!/bin/bash
#SBATCH --job-name=sasrec_train
#SBATCH --gres=gpu:1
#SBATCH --account=nils
#SBATCH --qos=normal
#SBATCH --time=24:00:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

cd /shared/home/bilal.ashfaq/Data\ Mining\ Proj

source /shared/home/bilal.ashfaq/miniconda3/etc/profile.d/conda.sh
conda activate dm_proj

echo "===== GPU INFO ====="
nvidia-smi

echo "===== CUDA CHECK ====="
python -c "import torch; print('cuda available:', torch.cuda.is_available())"
python -c "import torch; print('device:', torch.cuda.get_device_name(0))"

echo "===== START TRAINING ====="
python -u train_sasrec.py

echo "===== TRAINING FINISHED ====="