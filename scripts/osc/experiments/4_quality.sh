#!/bin/bash
#SBATCH --account=PAS2136
#SBATCH --job-name=twinfield-quality
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log
# Experiment 4 (job 58042183): SSIM loss and 10k iterations, plus incremental mapper + sequential matching.
# Results: docs/RESULTS_2026-11-29.md, section 4.
set -u
module purge; module load gcc/12.3.0 cuda/12.6.2
source ~/tfenv/bin/activate
export CC=gcc CXX=g++ CUDAHOSTCXX=g++ TORCH_CUDA_ARCH_LIST=7.0
cd ~/twinfield
T=~/twinfield/runs/quality_${SLURM_JOB_ID}; mkdir -p $T
stamp(){ echo "$1,$(date +%s.%N)" >> $T/stamps.csv; }
SRC=scenes/tuttle-park-1110-gpu/work
rm -rf scenes/opt-inc_seq; mkdir -p scenes/opt-inc_seq/work
cp -r $SRC/images $SRC/telemetry.json scenes/opt-inc_seq/work/
stamp sfm_inc_seq_start
python splat/build_scene.py videos/P2190219.MP4 --name opt-inc_seq --fps 1.5 --matcher sequential --stop-after align > $T/sfm_inc_seq.log 2>&1
stamp sfm_inc_seq_done
run(){ # name, source work dir, iters, ssim weight
  rm -rf scenes/q-$1; mkdir -p scenes/q-$1/work
  cp -r $2/images $2/telemetry.json $2/colmap $2/align.json scenes/q-$1/work/
  cd scenes/q-$1/work
  D=$(python -c "i=$3;print(','.join(str(int(i*f)) for f in (0.15,0.35,0.55)))")
  stamp train_$1_start
  ITERS=$3 SSIM_W=$4 KMAX=128 MAXN=90000 DENSIFY_AT=$D DOWN=2 RASTER=gsplat python ~/twinfield/splat/train_gs.py > $T/train_$1.log 2>&1
  stamp train_$1_done
  python ~/twinfield/splat/eval/splat_eval.py --device cuda --no-save --out $T/eval_$1 > $T/eval_$1.log 2>&1
  stamp eval_$1_done
  cd ~/twinfield
}
run gseq_4k_ssim scenes/opt-global_seq/work 4000 0.2
run gseq_10k_ssim scenes/opt-global_seq/work 10000 0.2
run base_10k_ssim $SRC 10000 0.2
run incseq_4k scenes/opt-inc_seq/work 4000 0
run incseq_10k_ssim scenes/opt-inc_seq/work 10000 0.2
echo ALL_DONE >> $T/stamps.csv
