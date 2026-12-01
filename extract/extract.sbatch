#!/bin/bash
# Only use this if Honeydew has SLURM (`which sbatch` prints a path).
# Submit from the repo root:  sbatch extract/extract.sbatch
#SBATCH --job-name=dino-extract
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/extract_%j.out
# If the cluster requires it, add: #SBATCH --partition=<name from `sinfo`>

set -euo pipefail
source .venv/bin/activate            # or: conda activate nmep-sae
export HF_HOME=/scratch/nmep-sae/hf_cache
DATA=/scratch/nmep-sae/data

python extract/extract.py --data $DATA --layer 10 --batch-size 64
python extract/sanity_check.py --data $DATA --out viz/pca_rgb.png
chmod g+rw $DATA/acts.npy $DATA/acts_meta.json
