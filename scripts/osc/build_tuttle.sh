#!/bin/bash
#SBATCH --account=PAS2136
#SBATCH --job-name=twinfield-tuttle
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.log
module load ffmpeg 2>/dev/null
source ~/tfenv/bin/activate
cd ~/twinfield
DOWN=2 python splat/build_scene.py videos/P2190219.MP4 --name tuttle-park-1110 --fps 1.5 --iters 4000
