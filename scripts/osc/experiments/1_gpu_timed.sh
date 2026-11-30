#!/bin/bash
#SBATCH --account=PAS2136
#SBATCH --job-name=twinfield-gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log
# Experiment 1 (job 58022428): full rebuild with every CUDA step on the GPU, each stage timed,
# then the 30-config mission sweep without rendering and 3 missions with rendering.
# Results: docs/RESULTS_2026-11-29.md, section 1.
set -u
module load ffmpeg 2>/dev/null
source ~/tfenv/bin/activate
cd ~/twinfield
NAME=tuttle-park-1110-gpu
T=~/twinfield/runs/gpu_${SLURM_JOB_ID}; mkdir -p $T
stamp(){ echo "$1,$(date +%s.%N)" >> $T/stamps.csv; }
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 2 > $T/gpu_util.csv 2>&1 &
MON=$!
{ echo "host=$(hostname) cpus=$SLURM_CPUS_PER_TASK"; nvidia-smi -L;
  python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())";
  python -c "import pycolmap;print('pycolmap',pycolmap.__version__,'cuda',pycolmap.has_cuda)";
  python -c "import torch;torch.zeros(1).cuda();print('sm70 ok')"; } > $T/env.txt 2>&1
stamp start
DOWN=2 python splat/build_scene.py videos/P2190219.MP4 --name $NAME --fps 1.5 --iters 4000 > $T/build.log 2>&1
stamp build_done
cd scenes/$NAME/work
python ../../../splat/eval/splat_eval.py --device cuda --out $T/eval_cuda > $T/eval.log 2>&1
stamp eval_cuda_done
python ../../../splat/eval/splat_eval.py --device cuda --yaw-offset 90 --no-save --out $T/eval_yaw90 > $T/eval_yaw90.log 2>&1
stamp eval_yaw90_done
python ../../../splat/eval/splat_eval.py --device cpu --step 30 --no-save --out $T/eval_cpu30 > $T/eval_cpu.log 2>&1
stamp eval_cpu_done
cd ~/twinfield
COMMON="--scene $NAME --start-lat 40.1906852722168 --start-lon -83.05410552024841 --area -20 -2 4 4 --scenario splat/dynamics/scenarios/tuttle1110_crossing.json"
for m in lawnmower orbit; do for h in 5 8 12; do for gp in -90 -45 -20; do for yo in 0 90; do
  [ $m = orbit ] && [ $gp = -90 ] && continue
  EXTRA=""; [ $m = orbit ] && EXTRA="--orbit-center -8 1 --orbit-radius 10"
  python splat/dynamics/run.py $COMMON --mission $m --height $h --gimbal-pitch $gp --cam-yaw-offset $yo $EXTRA --out $T/norender/${m}_${h}_${gp}_${yo} >> $T/norender.log 2>&1
done; done; done; done
stamp missions_norender_done
for cfg in "lawnmower 8 -45 0" "lawnmower 12 -90 0" "orbit 12 -45 0"; do set -- $cfg
  EXTRA=""; [ $1 = orbit ] && EXTRA="--orbit-center -8 1 --orbit-radius 10"
  python splat/dynamics/run.py $COMMON --mission $1 --height $2 --gimbal-pitch $3 --cam-yaw-offset $4 $EXTRA --render --device cuda --out $T/render/$1_$2_$3_$4 >> $T/render.log 2>&1
done
stamp missions_render_done
kill $MON
echo ALL_DONE >> $T/stamps.csv
