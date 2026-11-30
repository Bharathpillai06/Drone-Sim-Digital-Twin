#!/bin/bash
#SBATCH --account=PAS2136
#SBATCH --job-name=twinfield-gsplat
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log
# Experiment 3 (job 58042144): gsplat training vs the torch rasterizer (714 s, 23.67 dB).
# Results: docs/RESULTS_2026-11-29.md, section 3.
set -u
module purge; module load gcc/12.3.0 cuda/12.6.2
source ~/tfenv/bin/activate
export CC=gcc CXX=g++ CUDAHOSTCXX=g++ TORCH_CUDA_ARCH_LIST=7.0
cd ~/twinfield
T=~/twinfield/runs/gsplat_${SLURM_JOB_ID}; mkdir -p $T
stamp(){ echo "$1,$(date +%s.%N)" >> $T/stamps.csv; }
run(){ # name, source work dir, iters
  rm -rf scenes/gs-$1; mkdir -p scenes/gs-$1/work
  cp -r $2/images $2/telemetry.json $2/colmap $2/align.json scenes/gs-$1/work/
  cd scenes/gs-$1/work
  D=$(python -c "i=$3;print(','.join(str(int(i*f)) for f in (0.15,0.35,0.55)))")
  stamp train_$1_start
  ITERS=$3 KMAX=128 MAXN=90000 DENSIFY_AT=$D DOWN=2 RASTER=gsplat python ~/twinfield/splat/train_gs.py > $T/train_$1.log 2>&1
  stamp train_$1_done
  python ~/twinfield/splat/eval/splat_eval.py --device cuda --no-save --out $T/eval_$1 > $T/eval_$1.log 2>&1
  stamp eval_$1_done
  cd ~/twinfield
}
run base4000 scenes/tuttle-park-1110-gpu/work 4000
run base2000 scenes/tuttle-park-1110-gpu/work 2000
run gseq4000 scenes/opt-global_seq/work 4000
echo ALL_DONE >> $T/stamps.csv
