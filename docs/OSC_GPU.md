# Running on OSC (Pitzer GPUs)

How to build scenes and run experiments on the Ohio Supercomputer Center cluster, and the
problems we hit getting everything onto the GPU.

## One-time setup

From a Pitzer login node, with the repo at `~/twinfield`:

```bash
bash scripts/osc/setup_env.sh
```

It creates `~/tfenv` and prints the torch, pycolmap and gsplat CUDA status at the end. Expect
`sm_70` in torch's arch list, `pycolmap CUDA True` and `gsplat CUDA extension: True`.

## Building a scene

```bash
sbatch scripts/osc/build_gpu.sh videos/P2190219.MP4 tuttle-park-1110
squeue -u $USER                      # check it's running
tail -f build_tuttle-park-1110.log   # follow progress
```

About 4 minutes on a V100 for a 3-minute clip. Output lands in `scenes/<name>/`.

## Scripts in `scripts/osc/`

| Script | What it does |
|---|---|
| `setup_env.sh` | One-time Python environment with the CUDA builds pinned |
| `build_gpu.sh` | Recommended build: CUDA COLMAP, sequential matching, gsplat training |
| `build_sfm.sh` | Old: poses only, on 48 CPU cores |
| `build_tuttle.sh` | Old: full build on a GPU node, torch rasterizer |
| `build_train_cpu.sh` | Old: training on CPU |
| `experiments/1_gpu_timed.sh` | Every stage timed on GPU, mission sweep with and without rendering |
| `experiments/2_build_options.sh` | SfM mapper, matcher and prior variants |
| `experiments/3_gsplat.sh` | gsplat vs torch training |
| `experiments/4_quality.sh` | SSIM loss, longer training, incremental + sequential |

Experiment results: `docs/RESULTS_2026-11-29.md`. Each experiment writes to
`~/twinfield/runs/<name>_<jobid>/`, with a `stamps.csv` of stage start and end times.

## Problems we hit

| Symptom | Cause | Fix |
|---|---|---|
| COLMAP log says `Creating SIFT CPU feature extractor` | the `pycolmap` wheel from PyPI is CPU only | `pip install pycolmap-cuda12==4.2.1` |
| `CUDA error: no kernel image is available for execution on the device` | torch 2.15 cu132 wheels dropped the V100 (sm_70) | `torch==2.14.1+cu126` from the PyTorch cu126 index. There is no 2.15 cu126 wheel |
| `libcupti.so.12: cannot open shared object file` | installed torch with `--no-deps`, so its CUDA libraries were missing | reinstall torch with dependencies |
| gsplat compile: 100 errors in torch headers (`SymFloat is undefined`) | nvcc used the default Intel `icpc` as host compiler | `module load gcc/12.3.0 cuda/12.6.2` and `export CC=gcc CXX=g++ CUDAHOSTCXX=g++` |
| gsplat compile: `ninja` not found | the venv wasn't activated, so its `ninja` wasn't on PATH | `source ~/tfenv/bin/activate` before compiling |
| `nvidia-smi` missing | it's a login node | only GPU compute nodes have it; check inside a job |

gsplat compiles its CUDA code the first time it's imported (about 2 minutes) and caches it in
`~/.cache/torch_extensions/`. `setup_env.sh` does this once so jobs don't pay for it.

## Moving files without SSH

If you only have OnDemand in a browser, the files API accepts uploads by HTTP PUT to
`/pun/sys/dashboard/files/api/v1/fs/<absolute path>` with the page's CSRF token in an
`X-CSRF-Token` header. The upload button endpoint returned 404 for us. Commands typed in the
OnDemand shell can redirect output to a file, which you then download through the same API.
