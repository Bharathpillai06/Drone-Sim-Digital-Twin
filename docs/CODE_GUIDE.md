# Twinfield code guide

A plain-language tour of every file: what it does, what goes in, what comes out, and how
it connects to the rest. Read the "Big picture" first, then jump to whatever file you're in.

The Python files listed here have comments throughout: a summary box at the top, then notes
on the lines that need them. Comments were added without changing any code (a script
compared each file's parsed code before and after).

---

## Big picture

There are two systems in this repo that share one drone (the Parrot ANAFI).

```
 A. MISSION CONTROL (forked from Twinflie)          B. SITE TWIN (new)

 Godot app  --HTTP: flight plans-->  Flask server    drone video --> build_scene.py --> scenes/<name>/
     ^                                    |                               (frames, COLMAP, splat)
     +----UDP: live positions-------------+                                      |
                                          |                          +-----------+-----------+
                              picks a drone class by URL             |                       |
                    crazyflie / mock:// / anafi://            sim app (browser)      hackio_sim.py (Python)
                                                              fly in the 3D park      headless pretend drone
                                                                                            |
                                                                       missions.py  dynamics/run.py  eval/
                                                                       (plans)      (moving animals, (splat
                                                                                     camera checks)  accuracy)
```

The two halves don't talk to each other yet.

### Coordinates, everywhere

- **ENU meters**: x = east, y = north, z = up. Origin (0, 0, 0) = the first GPS fix in the
  video, which is normally the takeoff spot.
- **Yaw / heading**: degrees clockwise from north (0 = north, 90 = east), like the ANAFI.
- **Gimbal pitch**: 0 = camera level, -90 = straight down.
- GPS lat/lon <-> ENU: `missions.ll_to_enu` / `enu_to_ll` (and `anafi_geo.py` on the server).
- three.js (the 3D viewer) uses y as up, so `train_gs.py` rotates everything on export.

### Words you'll see

| Word | Meaning |
|---|---|
| splat / Gaussian splat | the 3D park, made of ~75,000 fuzzy colored blobs |
| COLMAP / SfM | tool that works out where the camera was for every video frame |
| pose | a camera's position + which way it points |
| occupancy grid | list of 0.5 m cubes that are "solid" in the splat (for collisions) |
| telemetry | the drone's own log: GPS, height, speed, camera angle, battery |
| ghost | the Godot drone that shows where the real drone is right now |
| MuJoCo | physics engine; moves the animals/people in `splat/dynamics/` |

---

## Building a scene: `splat/`

Run order: `build_scene.py` calls everything else.

### `splat/build_scene.py`  (main pipeline)
Turns a video into a scene you can fly in.
- **In:** one or more videos. ANAFI videos give GPS automatically.
- **Out:** `scenes/<name>/` with `scene_splat.b64.txt`, `scene_meta.json`, `occupancy.json`,
  `track.json`. Work files in `scenes/<name>/work/`.
- **Steps:** `extract` (ffmpeg frames) -> `frame_telemetry` (GPS per frame) -> `make_pairs`
  (which frames to compare) -> `sfm` (COLMAP poses) -> `align` (into real meters, z up) ->
  `train` (runs `train_gs.py`) -> `export` (copy files for the app).
- Every step skips itself if its output exists, so a crashed run resumes.
- `--stop-after align`: do the CPU-heavy part, stop before training (used on the cluster).
- Speed options: `--matcher sequential`, `--mapper global`, `--raster gsplat`. All flags and
  recommended settings: `BUILD_PIPELINE.md`.
- Run: `python splat/build_scene.py clip.mp4 --name my-field` (or drag onto `scripts/windows/build_scene.bat`).

### `splat/mp4meta.py`
Reads the hidden telemetry track inside an ANAFI MP4, with no ffmpeg.
- **Out:** one dict per frame: `lat`, `lon`, `alt_m`, `ground_distance_m`, `gps_sv`
  (satellites), `v_north/east/down`, camera `yaw/pitch/roll`, `hfov/vfov`, `battery_pct`, `state`.
- The build only keeps position, yaw and FOV from this. Everything else is still in the video.
- Run alone: `python splat/mp4meta.py video.MP4`.

### `splat/train_gs.py`
Fits the Gaussian splat to the frames. The math-heavy file.
- **In (run inside `work/`):** `colmap/sparse/0`, `images/`, `align.json`.
- **Out:** `out/scene.splat`, `out/scene_meta.json`, `out/occupancy.json`, `out/ckpt.pt`,
  `out/preview_*.png`.
- `render()` draws the blobs from a camera. It's 5 stages; stage 4 (blending blobs per pixel)
  is about 95% of the time.
- Training loop: render a frame, compare to the real one, nudge every blob, repeat. Every so
  often `densify()` splits blobs where it's still wrong and deletes see-through ones.
- Settings via environment variables: `ITERS`, `DOWN`, `KMAX`, `MAXN`, `DENSIFY_AT`, `DEVICE`, `RESUME`,
  `RASTER`, `SSIM_W`.
- `RASTER=gsplat` swaps `render()` for gsplat's CUDA kernels (about 15x faster). The training
  loop, `densify()` and the sky model stay the same. The torch `render()` stays the default and
  is the one `splat_eval.py` times stage by stage.
- `SSIM_W=0.2` adds an SSIM term to the loss. In testing it raised SSIM and lowered PSNR.
- Runs on CUDA if available, else CPU.
- Simplifications vs the real 3DGS method: one color per blob (no view-dependent color),
  L1 loss by default, 15,000 green "lawn" seed blobs at z = 0.

### `splat/prep.py`, `splat/sfm.py`, `splat/make_track.py`  (legacy)
The original hand-run scripts for the first `tuttle-park` scene. Video names are hardcoded.
`build_scene.py` does all of this now. Kept as simpler examples of each step.

### `scripts/osc/`  (cluster jobs)
SLURM scripts for OSC. `setup_env.sh` builds the CUDA environment once, `build_gpu.sh` is the
recommended build, `experiments/` holds the benchmark jobs. See `OSC_GPU.md`.

---

## Flying in the scene

### `splat/app/sim_launcher.py`
Small local web server for the sim page. Works offline.
- Serves the page, the bundled three.js and splat viewer, and `scenes/<name>/` files.
- `POST /api/pose` / `GET /api/pose`: a Python script sends drone poses here and the page shows them.
- Run: `scripts/windows/run_sim.bat` or `python splat/app/sim_launcher.py tuttle-park-1110`. Opens `http://127.0.0.1:8800/#<scene>`.
- `scripts/windows/build_exe.bat` packs it into `dist/Twinfield.exe` with PyInstaller.

### `splat/app/web/index.html`  (and `splat/site/index.html`, same page for hosting)
The sim page itself (JavaScript). Loads the splat, flies the drone model in the browser
(velocity and attitude modes, chase/FPV/free cameras), replays the recorded flight.
Uses the same drone constants as `hackio_sim.py`. Not commented in this pass.

### `splat/sim/hackio_sim.py`
The pretend drone, in Python, no window, ~60x faster than real time.
- `Sim("tuttle-park-1110")` loads the scene's occupancy grid, track and GPS origin.
- Commands: `takeoff`, `goto`, `velocity`, `attitude`, `hover`, `fly_path`, `land`, `fly_recorded_track`.
- Physics: tilt makes it accelerate (`a = g * tan(tilt)`), tilt and climb ease toward the
  command, drag slows it. No wind, motors or battery.
- `sim.log`: one row per 0.01 s step. `report()`, `save_log()`.
- `viz="http://127.0.0.1:8800"` streams the flight to the sim page so you can watch.

### `splat/sim/missions.py`
Mission planning and scoring.
- `lawnmower(area, height)`: back-and-forth survey; line spacing from the camera footprint.
- `orbit(center, radius, height)`: circle with the camera aimed at the center.
- `fly(sim, plan)`: fly it in `hackio_sim`, then score with `coverage` or `orbit_quality`.
- `write_olympe_script(plan, origin, path)`: writes a script that flies the plan on a real
  ANAFI, with safety limits (`check_limits`: 30 m high, 60 m from takeoff).

### `splat/sim/examples/*.py`
Short runnable demos: `square_mission`, `lawnmower_mission`, `orbit_mission`,
`replay_real_flight`, `my_controller` (template for your own controller).

### `splat/sim/tests/test_sim.py`
`pytest splat/sim/tests`: takeoff height, goto, tilt limit, landing, mission helpers.

---

## Moving objects and camera checks: `splat/dynamics/`  (new)
See `splat/dynamics/README.md` for full usage.

| File | What it does |
|---|---|
| `scenario.py` | Loads the scenario JSON: which objects, spawn time and place (ENU or lat/lon), motion |
| `world.py` | MuJoCo physics: ground + low occupancy cubes as walls + one body per object |
| `camera.py` | Could the drone camera see it? Field of view, range, pixel size, line of sight |
| `run.py` | Command line: fly a mission, step MuJoCo alongside, check every camera frame, write results |
| `render_cam.py` | Optional: renders the drone camera view from the splat with the objects added (`--render`) |
| `scenarios/*.json` | Example scenarios (deer, person, dog) |
| `tests/test_dynamics.py` | `pytest splat/dynamics/tests` |

---

## Measuring the splat: `splat/eval/`  (new)

### `splat/eval/splat_eval.py`
Scores the splat against the real frames and times each render stage.
- Loads `train_gs.py` itself up to its training loop, so it renders exactly the way training did.
- Per frame: mean RGB difference, PSNR, SSIM, render time, time per render stage.
- `--yaw-offset 90`: turn every camera right 90 degrees to see views the drone never filmed.
- Run from `scenes/<name>/work/`: `python ../../../splat/eval/splat_eval.py --step 10`.

---

## Mission control server (forked Twinflie): `python server/classe refactoring/`

Original by Conti, Santoro, Santoro (ARSLab, Catania). The ANAFI and mock backends are new.

| File | What it does |
|---|---|
| `main.py` | Flask app. HTTP routes: `/connect_to/url/<url>`, `/route` (POST a flight plan), `/falli_partire` (start), `/stats`. Runs `UDP_listener` (Godot subscribes) and `UDP_sender` (sends all drone positions 5x a second) |
| `classes/drones_collection.py` | Holds every connected drone. `add_drone(url)` picks the class by URL prefix. `movement()` walks each drone through its route. Builds the telemetry JSON |
| `classes/point_list.py` | `Route`: a drone's list of path points, plus the waiting logic for "meeting point" sync between drones |
| `classes/uav/UAV_ciccio.py` | The Crazyflie class actually used (cflib). `go_to`, `take_off`, `land`, `spinning`, position logging |
| `classes/uav/UAV.py` | Older Crazyflie class (MotionCommander `move_by`). Not the one in use |
| `classes/uav/unict_swarm.py` | Upstream swarm helper library (850 lines). Not used by the server path |
| `classes/uav/UAVEvents.py` | Names of the events a drone fires (CONNECTED, POSITION_READY...) |
| `classes/uav/MockUAV.py` | **New.** Fake drone for testing with no hardware (`mock://`) |
| `classes/uav/mock_patterns.py` | **New.** Fixed circle flight for the benchmark, so the client knows the true position |
| `classes/uav/AnafiUAV.py` | **New.** Real ANAFI via Olympe (`anafi://`), with geofence and dead reckoning between GPS fixes |
| `classes/uav/anafi_geo.py` | **New.** GPS <-> local meters, world <-> drone-body directions |

Known issues (see project notes): one UDP socket per Godot drone node so traffic grows with
N squared, positions sent as `str(dict)`, fixed 5 Hz sender, no connect timeout in `add_drone`.

## Godot client: `godot client/`  (Godot 3.5, forked, not commented)

| Script | Role |
|---|---|
| `scripts/TouchObject.gd` | A drone in the scene: its path points, route generation, UDP telemetry, ghost |
| `scripts/DroneManager.gd` | Adds drones (`addDrone(url)`) |
| `scripts/SceneManager.gd` | App state: selecting / editing / adding points |
| `scripts/PathPoint.gd`, `PathLine.gd` | Path points and the line drawn between them |
| `scripts/GUIManager.gd`, `gui/*.gd`, `AddingPointMenu.gd` | Menus and panels |
| `scripts/SelectionManager.gd`, `MousePointer.gd` | Clicking and selecting things |
| `scripts/FPSCamera.gd` | Free-fly camera |
| `scripts/gui/PlayerAnimation.gd` | Plays the simulated route before flying |
| `scripts/network_scene/*.gd` | A separate network-test scene |

## Benchmarks: `bench/`

| File | What it does |
|---|---|
| `run_bench.py` | Starts the server with N mock drones plus a fake Godot client; writes `bench/results.csv` (traffic, latency, ghost error) |
| `godot_emulator.py` | Headless copy of what `TouchObject.gd` does with telemetry, with timing |
| `anafi_check.py` | Connects to a real ANAFI, never flies, prints how often each telemetry event arrives |
| `anafi_meta.py` | Older ffprobe-based version of `mp4meta.py` that writes a CSV |

## Launchers: `scripts/`

Windows `.bat` launchers in `scripts/windows/`, the Ubuntu setup in `scripts/linux/`, cluster
jobs in `scripts/osc/`. Each one is listed in `scripts/README.md`.
