# Twinfield

A digital twin of the field you fly in. Built at HackOHI/O 2026 on top of [Twinflie](https://github.com/UniCT-ARSLab/Twinflie).

A simulator for drone missions, built from drone video of the place you want to fly.

Record a video of an area, and this project aims to rebuild it as a 3D Gaussian splat, drops a simple 6-DOF drone model into it, and lets you fly missions with velocity or attitude commands. With an ANAFI(More to come), it also replays the real flight from the drone's own GPS log, so you can compare the simulated drone against the real one.

Demo scene: Tuttle Park, Columbus OH, rebuilt from two 1 min ANAFI flights on 24 Oct 2026.

## Demo

![Flying the Tuttle Park scene in FPV](docs/demo-preview.gif)

[Watch the full 41 s demo video](docs/HackIO-2026-demo.mp4): takeoff, velocity mode, FPV, attitude mode, and the autopilot flying the real ANAFI GPS track.

## What it does

| Part | What you get |
|---|---|
| Video to 3D world | `splat/build_scene.py`: frames, camera poses (COLMAP), Gaussian splat training. Works for any location. About 4 minutes on one GPU, or hours on CPU. |
| Real-world scale | ANAFI GPS read straight from the MP4 metadata (camera path fits GPS to 0.67 m median at Tuttle Park), or a printed ArUco tag(Measured image for depth estimation) for any other camera. |
| Drone model | Position + roll, pitch, yaw. Tilt-driven acceleration, first-order attitude and climb response, drag, 25° tilt and speed limits. |
| Control | Velocity mode (x/y/z velocity + yaw rate), attitude mode (roll, pitch, yaw rate, climb; same inputs as ANAFI manual control), and an autopilot that flies the recorded GPS track and reports tracking error. |
| Views | Chase, FPV (drone camera inside the splat), free orbit. |
| Collision warning | Occupancy grid built from the splat's opaque Gaussians. |
| Desktop app | `Twinfield.exe` runs offline and lists every scene you build. |
| Real drone link | `AnafiUAV` drives a Parrot ANAFI through Olympe; `MockUAV` and a benchmark measure the digital-twin telemetry path. |

## Quick start (Windows)

1. Build a scene: drag your videos onto `scripts/windows/build_scene.bat` (first run installs the tools, about 1 GB).
2. Build the app: double-click `scripts/windows/build_exe.bat`, then run `dist\Twinfield.exe`.
3. Fly: `W/S` forward/back, `A/D` left/right, `R/F` climb/descend, `Q/E` yaw, `T` take off, `C` change camera.

## Quick start (Linux)

Use Python 3.10 or 3.11 with venv support. From the repository root:

```bash
bash scripts/linux/setup.sh
bash scripts/linux/run.sh square
bash scripts/linux/run.sh dynamics --mission orbit --out runs/first-orbit
bash scripts/linux/run.sh viewer --no-browser
```

Open the local URL printed by the viewer. The bundled scene works without training,
drone hardware or CUDA. See the [Linux guide](docs/LINUX.md) for a minimal setup,
mock telemetry, scene building and tests.

On macOS with the build dependencies installed, use `python splat/build_scene.py video.mp4 --name my-field`, then `python splat/app/sim_launcher.py`.

With an NVIDIA GPU, add `--matcher sequential --raster gsplat` for a build about 5x faster. See
[docs/BUILD_PIPELINE.md](docs/BUILD_PIPELINE.md). OSC cluster: [docs/OSC_GPU.md](docs/OSC_GPU.md).

## Scripted simulations (test your control code)

`splat/sim/hackio_sim.py` runs the same drone model as the sim page, headless, from Python (standard library only). Write a mission or a controller, run it, and check the result in code or in a test.

```python
from hackio_sim import Sim

sim = Sim("tuttle-park")                 # add viz="http://127.0.0.1:8800" to watch it in Twinfield.exe
sim.takeoff(2.0)
sim.goto(10, 5, 2)                       # metres: x east, y north, z up (origin = takeoff spot)
sim.velocity(vx=1.0, vz=0, seconds=3, frame="body")
sim.attitude(roll_deg=0, pitch_deg=-10, yaw_rate=0, vz=0, seconds=2)
sim.land()
print(sim.report())                      # flight time, distance, max speed, collisions
sim.save_log("flight.csv")
```

Other calls: `state()`, `hover()`, `fly_recorded_track()` (flies the real ANAFI GPS path and returns tracking error), `in_collision()`, `near_obstacle()`, `path_is_clear(a, b)`, `reset()`.

- Examples: `splat/sim/examples/square_mission.py`, `replay_real_flight.py`, and `my_controller.py` (a template: fill in `control(state, t)`).
- Watch a script live: open `Twinfield.exe`, then run `scripts/windows/run_mission.bat` (or add `--viz http://127.0.0.1:8800` to any example). The page switches to SCRIPT mode and follows the scripted drone.
- Real-world missions (`splat/sim/missions.py`), with the settings commercial missions use:
  - Lawnmower grid for mapping or a search-and-rescue sweep: `lawnmower(polygon, height, side_overlap=0.75)` picks line spacing from the ANAFI camera footprint and the line angle that gives the shortest path, then `fly()` scores photo coverage and overlap. `python splat/sim/examples/lawnmower_mission.py`
  - Orbit a point of interest with the camera locked on it: `orbit(center, radius, height)`, scored on radius and aim error. `python splat/sim/examples/orbit_mission.py`
  - `--export anafi_mission.py` on either example writes an Olympe script that flies the same waypoints on the real ANAFI (`moveTo`, gimbal pitch, video recording). It refuses plans over 30 m high or 60 m from takeoff and asks you to type FLY first.
- Tests: `pytest splat/sim/tests`. At Tuttle Park the square mission reaches every waypoint with a clear path, and replaying the real flight tracks it with 0.23 m mean error.

## Capturing a good scene

Fly or walk a full slow circle around the area with the camera aimed at the center, at two heights, in steady light, with nothing moving through the shot. Lock exposure and keep the zoom at 1x. Add a printed ArUco tag (DICT_4X4_50, id 0) if the camera has no GPS.

## Limitations

The Tuttle Park scene is a proof of concept. Most of its blur came from the footage and the hardware, not the pipeline.

- **Camera angle.** The footage was not shot for reconstruction. In the main clip the camera faced north-northwest in about 95% of frames while the drone flew forward, with the gimbal between 0° and -21°. There was no orbit around the area. The splat only looks right from roughly the directions the drone actually looked, and it smears when you turn around.
- **Wind.** Wind pushed the drone off its line and made the footage less steady, and gusts show up in the GPS track. The sim has no wind model, so the autopilot's tracking error compares a calm simulated drone against a real one that was being blown around.
- **Time.** This was built in 24hrs. I got one short session at the field (about 3 minutes of video, flown near sunset), so the light was low, shadows moved, and auto exposure changed from 2.7 to 8 ms during the flight. A person also walks through one clip. I didn't get an ArUco tag into the shot, so scale comes from GPS alone (consumer GPS wanders 1 to 2 m).
- **No NVIDIA GPU at the hackathon.** Everything ran on CPU: about 35 minutes to solve camera poses for 165 frames and about 25 minutes to train at 320x180, so I couldn't iterate. Since then the pipeline runs on GPU: 3:51 for 275 frames on one V100 (`docs/RESULTS_2026-11-29.md`).
- **Scene content.** An open lawn is hard to reconstruct: the grass looks the same everywhere and the tree line is too far away to give much depth. Most of the detail sits along the path the drone actually flew.
- **Sim model.** The drone model is intentionally simple. It has no thrust, body-rate or motor model and no wind. Collision checking only warns when the drone gets close to something; the drone doesn't physically stop or bounce. Splat-Nav-style ellipsoid collision and corridor planning are not built yet.
- **Telemetry support.** Automatic GPS scaling only works with ANAFI videos (Parrot video metadata). Other cameras need the ArUco tag, or the scene uses approximate units.

## Next steps

- Re-fly Tuttle Park on a calm day: a full orbit at about 2 m and 4 m with the camera on the center, plus an ArUco tag.
- Train at full resolution now that GPU training takes under a minute.
- Learning-rate decay so longer training helps (10k iterations currently does worse than 4k).
- Add wind and a thrust plus body-rate drone model, then compare sim and real tracks again.
- Mission editor with Splat-Nav-style safe corridors.

## Layout

```
splat/            video -> scene pipeline, splat trainer, flight sim, missions, dynamics, eval
  build_scene.py    one-command scene builder
  train_gs.py       Gaussian splat trainer (torch or gsplat)
  sim/              headless Python drone sim, mission planners, examples, tests
  dynamics/         moving objects (MuJoCo), camera detection, optional rendering
  eval/             PSNR, SSIM and render timing
  app/, site/       offline desktop app and the web sim page
scenes/           built scenes (Tuttle Park included)
scripts/          launchers: windows/, linux/, osc/ (cluster jobs and benchmarks)
docs/             code guide, build pipeline, OSC guide, results, figures
bench/            ANAFI telemetry tools and the digital-twin latency benchmark
python server/    Twinflie mission-control server, with MockUAV and AnafiUAV added
godot client/     Twinflie Godot client
```

Start with [docs/CODE_GUIDE.md](docs/CODE_GUIDE.md) for what each file does, or
[docs/README.md](docs/README.md) for all the docs.

## Built on

- [Twinflie](https://github.com/UniCT-ARSLab/Twinflie) (Conti, Santoro, Santoro, IEEE DASC 2023), the digital-twin UAV orchestrator this repo started from. Its original README is in `docs/TWINFLIE_README.md`.
- FiGS / SOUS VIDE (Stanford MSL) for the video-to-splat-to-drone-sim approach, and Splat-Nav for splat-based collision ideas.
- [COLMAP](https://colmap.github.io/) via pycolmap, [three.js](https://threejs.org/), [GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D), Parrot [Olympe](https://github.com/Parrot-Developers/olympe).
