# Scene build pipeline

How `splat/build_scene.py` turns drone video into a scene, what each option does, and which
settings to use. Benchmarks behind the recommendations: `RESULTS_2026-11-29.md`.

## Stages

```
video(s)
  │ 1. extract          ffmpeg frames             -> work/images/
  │ 2. frame_telemetry  ANAFI GPS per frame       -> work/telemetry.json
  │ 3. make_pairs       which frames to match     -> work/pairs.txt
  │ 4. sfm              COLMAP camera poses       -> work/colmap/sparse/0/
  │ 5. align            fit poses to GPS (meters) -> work/align.json
  │ 6. train            Gaussian splat            -> work/out/  (runs train_gs.py)
  │ 7. export           copy files for the app    -> scenes/<name>/
  ▼
scenes/<name>/  scene_splat.b64.txt, scene_meta.json, occupancy.json, track.json
```

Each stage skips itself if its output exists. To redo a stage, delete its output (for
example `work/colmap/` to redo SfM, `work/out/` to retrain).

## Options

| Flag | Default | What it does |
|---|---|---|
| `--name` | video file name | scene folder name under `scenes/` |
| `--fps` | 1.0 | frames sampled per second of video |
| `--width` | 1280 | frame width in pixels |
| `--iters` | 1200 | training iterations |
| `--matcher` | `pairs` | `pairs`: GPS and time-based pair list. `sequential`: each frame against its next 15 (plus quadratic overlap) |
| `--mapper` | `incremental` | `incremental`: COLMAP's standard mapper. `global`: GLOMAP, faster but less accurate here |
| `--pose-priors` | off | store per-frame GPS as COLMAP pose priors (incremental mapper uses them) |
| `--raster` | `torch` | training renderer. `torch` runs anywhere. `gsplat` needs CUDA and is about 15x faster |
| `--ssim-weight` | 0 | add an SSIM term to the L1 loss |
| `--stop-after align` | off | stop before training (solve poses on CPU, train later on GPU) |
| `--tag-size` | none | printed ArUco tag edge in meters, for scale without GPS |

`train_gs.py` also reads environment variables: `DOWN` (resolution divisor, default 4),
`DEVICE`, `KMAX`, `MAXN`, `DENSIFY_AT`, `RASTER`, `SSIM_W`, `RESUME`.

## Recommended settings

| Goal | Command | V100 time | PSNR |
|---|---|---|---|
| Fast build | `--matcher sequential --raster gsplat --iters 4000` | 3:51 | 22.35 dB |
| Best quality | `--raster gsplat --iters 4000` | 8:01 | 22.93 dB |
| No NVIDIA GPU | defaults (`--raster torch`) | hours on CPU | |

All with `DOWN=2 --fps 1.5`. On OSC, `scripts/osc/build_gpu.sh` runs the fast build.

Settings that did not help in testing: `--pose-priors` (3 min slower, same result),
`--mapper global` (fastest SfM, 1.35 dB worse splat), `--ssim-weight 0.2` and 10k iterations
(lower PSNR). Details in `RESULTS_2026-11-29.md`.

## Where the time goes

Old default on a V100, 19:09 total:

```
SfM   7:15  ██████████████▊
train 11:54 ████████████████████████▎
```

Recommended fast build, 3:51 total:

```
SfM   3:19  ██████▊
train 0:32  █
```

Inside SfM, the incremental solve is the slow part (6:01 of 7:15 with GPS pairs). Sequential
matching cuts it to 2:50 because there are far fewer pairs to reason about.
