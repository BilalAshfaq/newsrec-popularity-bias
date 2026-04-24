#!/bin/bash
#SBATCH --job-name=eval_all
#SBATCH --account=nils
#SBATCH --qos=normal
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

cd /shared/home/bilal.ashfaq/Data\ Mining\ Proj

source /shared/home/bilal.ashfaq/miniconda3/etc/profile.d/conda.sh
conda activate dm_proj

echo "===== START EVALUATION ====="
python -u eval_sasrec.py --model all

echo "===== POPULARITY ====="
python -u popularity_analysis.py --model all

echo "===== TRADEOFF PLOT ====="
python -u make_tradeoff_plot.py

echo "===== DONE ====="