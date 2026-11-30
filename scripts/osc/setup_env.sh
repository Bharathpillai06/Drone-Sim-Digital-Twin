#!/bin/bash
# One-time Python environment for Twinfield on OSC Pitzer (V100 GPUs). Run on a login node.
# Each pin below fixes a problem we hit; see docs/OSC_GPU.md.
set -eu
module purge
module load gcc/12.3.0 cuda/12.6.2
[ -d ~/tfenv ] || python3.11 -m venv ~/tfenv
source ~/tfenv/bin/activate
pip install -q --upgrade pip
# torch: the default cu132 wheels dropped the V100 (sm_70). cu126 still ships sm_70 kernels.
pip install -q "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
# COLMAP with CUDA (the plain pycolmap wheel is CPU only)
pip uninstall -y -q pycolmap 2>/dev/null || true
pip install -q pycolmap-cuda12==4.2.1
pip install -q numpy pillow scipy imageio-ffmpeg mujoco pytest ninja gsplat==1.5.3
# Compile gsplat's CUDA extension once (about 2 min). It is cached in ~/.cache/torch_extensions.
export CC=gcc CXX=g++ CUDAHOSTCXX=g++ TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=8
python -c "from gsplat.cuda._backend import _C; print('gsplat CUDA extension:', _C is not None)"
python -c "import torch, pycolmap; print('torch', torch.__version__, torch.cuda.get_arch_list()); print('pycolmap CUDA', pycolmap.has_cuda)"
