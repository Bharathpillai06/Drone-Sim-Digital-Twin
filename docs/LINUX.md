# Running Twinfield on Linux

The bundled Tuttle Park scene supports local CPU simulation. No GPU, drone,
display server or Olympe installation is needed for the headless examples.
The test matrix targets Ubuntu 22.04 with Python 3.10 and Ubuntu 24.04 with
Python 3.11 on x86-64. Use Python 3.11 to compare against the
[Phase 1 reference](PHASE_1_BASELINE.md).

## First flight

On Ubuntu, install the distribution's Python and matching venv package if missing:

```bash
sudo apt update
sudo apt install python3 python3-venv
```

From the repository root:

```bash
bash scripts/linux/setup.sh
bash scripts/linux/run.sh square
bash scripts/linux/run.sh test -q -rxX
bash scripts/linux/run.sh dynamics --mission orbit --out "runs/first orbit"
```

The square should reach four waypoints and land. The last command writes
`summary.json`, `trajectory.csv`, `detections.csv`, `drone_log.csv` and
`topdown.png`. Use a fresh output path per experiment. Add `--no-plot` for
numerical output only. See [dynamic object options](../splat/dynamics/README.md)
for motion definitions and camera settings.

## Environment and commands

The installer creates `.venv-linux` in the checkout. It uses `python3` by default.
Select another interpreter on first creation with
`PYTHON=python3.11 bash scripts/linux/setup.sh sim mock`.
Subsequent calls reuse the environment and add profiles. The launcher uses its
interpreter directly. No activation is required. Relative input and output paths
are resolved from the repository root even when the script is invoked elsewhere.

| Setup argument | Installed features | Commands after setup |
| --- | --- | --- |
| `core` | Standard library only | `square`, `orbit`, `lawnmower`, `replay`, `viewer` |
| `dynamics` | MuJoCo and NumPy | `dynamics --no-plot` |
| `sim` (default) | Dynamics, Matplotlib and pytest | `dynamics`, `test` |
| `mock` | Server and emulator dependencies | `mock` |
| `build` | Reconstruction, PyTorch and evaluation packages | `build` |

All profiles include core commands. Pass options after a command, for example
`bash scripts/linux/run.sh orbit --radius 6 --height 3`. Use
`bash scripts/linux/run.sh dynamics --help` to inspect the underlying parser.

### Local viewer

```bash
bash scripts/linux/run.sh viewer --no-browser --port 8800
```

Open the printed loopback URL. From a second terminal in the checkout, run
`bash scripts/linux/run.sh square --viz http://127.0.0.1:8800` to stream the
mission. Use the actual printed port if 8800 was busy. Stop the server with
Ctrl+C. Only scenes containing `scene_splat.b64.txt` appear in the viewer.
The bundled `tuttle-park-1110` scene is suitable for headless dynamics.

### Mock telemetry

```bash
bash scripts/linux/setup.sh mock
bash scripts/linux/run.sh mock --n 1 3 --secs 5 --label smoke
```

Leave TCP 5000 and UDP 20003/20004 free. This launcher binds HTTP to loopback
and appends to `runs/mock/results.csv`. Pass `--out` to select a different CSV.
The legacy Python entry point retains its original output default.
The [ANAFI installer](../scripts/linux/setup_ubuntu.sh) is a separate,
hardware-specific workflow using `.venv` and Olympe.

### Optional scene build

```bash
bash scripts/linux/setup.sh build
bash scripts/linux/run.sh build "/path/to/clip.mp4" --name my-field
```

PyTorch can be a large download. For a CPU-only wheel, install the desired
PyTorch build into `.venv-linux` before adding the build profile. For cluster
CUDA and gsplat instructions see [OSC GPU](OSC_GPU.md). Use a distinct scene
name when changing build parameters to avoid reusing cached results.
Camera rendering with `--render` additionally requires trained work files,
including `out/ckpt.pt`. Install system FFmpeg for MP4 output.

## Cross-platform checks

The [CI workflow](../.github/workflows/simulation.yml) uses an isolated checkout
with spaces in its path. It runs a core mission before installing simulation and
mock dependencies, checks the two test suites, plots a trajectory and verifies
nonzero mock telemetry rates. The viewer test starts on a free loopback port
without opening a browser. Three strict expected failures are documented in
the Phase 1 report. A newly passing case requires reviewing its marker.

On Windows the existing batch files remain available. In Git Bash use
`PYTHON=python bash scripts/linux/setup.sh sim mock` with a Windows Python
executable on PATH. Git Bash uses `.venv-bash` so Linux and Windows never
reuse each other's interpreters. In WSL use Linux Python and preferably a
checkout in the Linux filesystem. If WSL cannot boot, the installer cannot
repair the host virtualization service. Use an Ubuntu runner for Linux checks.

Shell scripts are checked out with LF and batch files with CRLF. If a pre-existing
checkout still shows carriage returns, inspect `git ls-files --eol '*.sh'`
and convert affected scripts to LF before running them.
