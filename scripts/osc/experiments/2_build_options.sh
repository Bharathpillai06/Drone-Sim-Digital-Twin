#!/bin/bash
#SBATCH --account=PAS2136
#SBATCH --job-name=twinfield-buildopt
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log
# Experiment 2 (job 58023528): SfM variants on the same 275 frames, then torch training.
# (The gsplat runs in this job failed to compile; experiment 3 redoes them.)
# Results: docs/RESULTS_2026-11-29.md, section 2.
set -u
module load cuda/12.6.2 2>/dev/null
source ~/tfenv/bin/activate
cd ~/twinfield
T=~/twinfield/runs/buildopt_${SLURM_JOB_ID}; mkdir -p $T
SRC=scenes/tuttle-park-1110-gpu/work
stamp(){ echo "$1,$(date +%s.%N)" >> $T/stamps.csv; }
stamp start
for v in "inc_base|" "inc_prior|--pose-priors" "global|--mapper global" "global_seq|--mapper global --matcher sequential"; do
  n=${v%%|*}; f=${v#*|}
  rm -rf scenes/opt-$n; mkdir -p scenes/opt-$n/work
  cp -r $SRC/images $SRC/telemetry.json scenes/opt-$n/work/     # reuse frames: only SfM is timed
  stamp sfm_${n}_start
  python splat/build_scene.py videos/P2190219.MP4 --name opt-$n --fps 1.5 $f --stop-after align > $T/sfm_$n.log 2>&1
  stamp sfm_${n}_done
  cp scenes/opt-$n/work/align.json $T/align_$n.json 2>/dev/null
done
rm -rf scenes/train-torch; mkdir -p scenes/train-torch/work
cp -r $SRC/images $SRC/telemetry.json $SRC/colmap $SRC/align.json scenes/train-torch/work/
cd scenes/train-torch/work
stamp train_torch_start
ITERS=4000 KMAX=128 MAXN=90000 DENSIFY_AT=600,1400,2200 DOWN=2 RASTER=torch python ~/twinfield/splat/train_gs.py > $T/train_torch.log 2>&1
stamp train_torch_done
python ~/twinfield/splat/eval/splat_eval.py --device cuda --no-save --out $T/eval_torch > $T/eval_torch.log 2>&1
stamp eval_torch_done
echo ALL_DONE >> $T/stamps.csv
