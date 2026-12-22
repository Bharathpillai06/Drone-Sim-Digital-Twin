# scripts/

Launchers and cluster jobs. Every script changes to the repo root first, so run them from
anywhere.

## windows/

| Script | What it does |
|---|---|
| `setup_windows.bat` | One-time: `.venv` with server deps, downloads Godot 3.5.3, runs a smoke benchmark |
| `build_scene.bat` | Drag videos onto it to build a scene (installs `.venv-splat` on first run) |
| `build_exe.bat` | Builds `dist\Twinfield.exe`, the offline flight-sim viewer |
| `run_sim.bat` | Runs the flight sim from Python without building the exe |
| `run_mission.bat` | Runs a mission script, streamed to an open Twinfield window (`--headless` for no window) |
| `run_server.bat` | Starts the Twinflie mission-control server (HTTP 5000, UDP 20003/20004) |
| `open_godot.bat` | Opens the Godot client in the Godot 3.5.3 editor |
| `run_bench.bat` | Telemetry benchmark with 1 to 40 mock drones, appends to `bench/results.csv` |

## linux/

| Script | What it does |
|---|---|
| `setup.sh` | Install selected [Linux profiles](../docs/LINUX.md) in a dedicated environment |
| `run.sh` | Run missions, dynamics, the viewer, scene builds, mock telemetry or tests |
| `setup_ubuntu.sh` | Separate ANAFI laptop setup with Olympe and a mock smoke test |

## osc/

SLURM jobs for the Ohio Supercomputer Center. See `docs/OSC_GPU.md`.

| Script | What it does |
|---|---|
| `setup_env.sh` | One-time Python environment with CUDA builds of torch, pycolmap and gsplat |
| `build_gpu.sh` | Recommended scene build on a V100, about 4 minutes |
| `build_sfm.sh`, `build_tuttle.sh`, `build_train_cpu.sh` | Older builds (CPU poses, torch training) |
| `experiments/1_gpu_timed.sh` ... `4_quality.sh` | Benchmarks behind `docs/RESULTS_2026-11-29.md` |
