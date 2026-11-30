#!/bin/bash
#SBATCH --account=PAS2136
#SBATCH --job-name=twinfield-build
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.log
# Recommended scene build on a Pitzer V100: COLMAP on CUDA with sequential matching,
# incremental mapper, gsplat training. Measured 3:51 for 275 frames (job 58042183), PSNR 22.35 dB.
# For the best quality (8:01, 22.93 dB) drop --matcher sequential.
#
# Usage: sbatch scripts/osc/build_gpu.sh videos/P2190219.MP4 tuttle-park-1110
# Needs the environment from scripts/osc/setup_env.sh.
set -eu
VIDEO=${1:-videos/P2190219.MP4}
NAME=${2:-tuttle-park-1110}
module purge
module load gcc/12.3.0 cuda/12.6.2     # gcc 12, not the default Intel compiler, for gsplat's CUDA build
module load ffmpeg 2>/dev/null || true
source ~/tfenv/bin/activate
export CC=gcc CXX=g++ CUDAHOSTCXX=g++ TORCH_CUDA_ARCH_LIST=7.0
cd ~/twinfield
DOWN=2 python splat/build_scene.py "$VIDEO" --name "$NAME" --fps 1.5 --iters 4000 \
  --matcher sequential --raster gsplat 2>&1 | tee "build_$NAME.log"
