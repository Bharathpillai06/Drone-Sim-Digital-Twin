# splat/dynamics: moving objects and "would the drone see it?"

Command-line experiments that run before anything is drawn in an engine. A drone flies a
mission in a Twinfield scene. Animals or people move through the scene in MuJoCo. At every
camera frame a geometric camera model decides whether each object was detectable.

```
 mission + params  -->  hackio_sim (drone flies, logs every 0.01 s)
                                   |
 scenario JSON     -->  MuJoCo world (objects move, bump into obstacles)   } stepped together
                                   |                                        } at camera rate
                         camera.py: in view? close enough? big enough? not blocked?
                                   |
                         summary.json, detections.csv, trajectory.csv, topdown.png
```

Later the same scenario JSON can drive the visuals: the splat engine draws the park, MuJoCo
supplies each object's pose.

## Quick start

```
pip install mujoco matplotlib
python splat/dynamics/run.py --scene tuttle-park-1110 \
    --start-lat 40.1906852722168 --start-lon -83.05410552024841 \
    --mission lawnmower --height 8 --speed 3 --gimbal-pitch -45 \
    --scenario splat/dynamics/scenarios/tuttle1110_crossing.json --out runs/test1
```

Prints one line per object (frames detected, time to first detection, closest range, why it
was missed) and the time each stage took. A run takes about half a second.

## Parameters

| Group | Flag | Meaning |
|---|---|---|
| start | `--start-lat --start-lon` or `--start-x --start-y` | takeoff point (GPS needs a scene with a GPS origin) |
| mission | `--mission lawnmower\|orbit\|square` | flight pattern |
| | `--height`, `--speed` | m above takeoff, m/s |
| | `--area X0 Y0 X1 Y1` | survey box, meters relative to the start |
| | `--line-angle`, `--side-overlap` | lawnmower line direction (deg from north), strip overlap |
| | `--orbit-center X Y`, `--orbit-radius R` | orbit, relative to the start |
| camera | `--gimbal-pitch` | 0 level, -90 straight down (default: the mission's own) |
| | `--cam-yaw-offset` | degrees added to the drone heading (90 = camera faces right) |
| | `--hfov --vfov` | field of view (ANAFI 69 x 42.3) |
| | `--fps` | camera frames checked per second (10) |
| | `--min-pixels`, `--max-range` | smallest object height on screen that counts (12 px), max range (60 m) |
| objects | `--scenario file.json` | which objects move where (default: one deer) |
| | `--ignore-below` | occupied cells below this height (0.5 m) are lawn noise, not walls |
| | `--no-occlusion` | ignore the scene geometry for line of sight |
| rendering | `--render` | render the drone camera view from the splat at each camera frame |
| | `--render-work` | scene work folder with `out/ckpt.pt` (default `scenes/<scene>/work`) |
| | `--render-every N` | render every Nth camera frame |
| | `--device cuda\|cpu` | where to render (default cuda if available) |
| | `--no-video` | keep the frames, skip `camera.mp4` |

## Scenario file

```json
{"objects": [
  {"id": "deer1", "kind": "deer",
   "spawn": {"t": 8.0, "lat": 40.19069, "lon": -83.05436},
   "motion": {"type": "linear", "speed": 1.2, "heading_deg": 90}},
  {"id": "person1", "kind": "person", "spawn": {"t": 0, "pos": [2, -4]},
   "motion": {"type": "waypoints", "speed": 1.0, "points": [[-10, -4], {"lat": 40.19, "lon": -83.054}]}},
  {"id": "dog1", "kind": "dog", "size": {"radius": 0.2, "height": 0.6},
   "spawn": {"t": 15, "pos": [-6, -8]}, "motion": {"type": "linear", "speed": 2.5, "heading_deg": 10},
   "despawn_t": 45}
]}
```

- `spawn.t`: when it appears (seconds after mission start). `pos` is ENU meters; `lat`/`lon` also works.
- `motion.type`: `static`, `linear` (constant speed and compass heading) or `waypoints`.
- `kind` sets a default size (deer, person, dog, car) and is the label the frontend will use
  to pick a model. Swap the model without touching physics.

## What "detected" means

All four must hold at a camera frame:
1. **In view**: the object's middle projects inside the image (ANAFI FOV, gimbal tilt, heading + offset).
2. **In range**: within `--max-range`.
3. **Big enough**: at least `--min-pixels` tall on a 1280x720 image.
4. **Not blocked**: a ray from the camera to the object doesn't hit an occupied cell.

This is the best case for any real detector: it says the object was *visible*, not that a
neural network would have fired. Missed frames are labeled with the reason:
`outside_fov`, `behind_camera`, `out_of_range`, `too_small`, `occluded`.

## How the physics works (world.py)

- Ground plane at z = 0. Occupied cells between 0.5 m and 3 m become static boxes (merged
  along x). Each object is a capsule on x/y slide joints with velocity actuators, plus a z slide
  under gravity.
- Each step the motion type sets a target velocity; the actuator pushes toward it. Contact
  with a box stops the object, which is reported as `blocked_by_obstacle_t`.
- Physics step 5 ms. The drone stays in `hackio_sim`; it is not in MuJoCo (yet).

## Outputs

| File | Contents |
|---|---|
| `summary.json` | settings, flight result, per-object detection stats, timing per stage, realtime factor |
| `detections.csv` | one row per object per camera frame: positions, detected, reason, range, pixels, image u/v |
| `trajectory.csv` | object positions over time (feed this to the renderer later) |
| `drone_log.csv` | the drone's full 100 Hz log |
| `topdown.png` | map: obstacles, drone path, object paths, orange = detected |
| `frames/`, `camera.mp4` | with `--render`: the drone camera view, objects drawn in as colored blobs |

## Rendering (`render_cam.py`)

`--render` loads the trained splat (`out/ckpt.pt`) through `train_gs.py`, adds each moving
object as a small stack of colored Gaussians, renders the drone camera view, then removes them.
Detection still uses the geometric model in `camera.py`; rendering only produces the images.

Cost on a V100 (orbit at 12 m, 537 frames): 10.6 s to load the splat, 0.025 s per frame,
26 s total vs 1.7 s without rendering. On CPU it is about 3.9 s per frame. See
`docs/RESULTS_2026-11-29.md`.

## Limits

- Objects stop at obstacles instead of walking around them.
- The occupancy grid comes from the splat, so floaters count as walls. In tuttle-park-1110
  every object in the test scenario got stuck on one within 1-8 s of appearing.
- The drone ignores the objects (it flies its mission regardless). Reacting to a detection
  (follow, avoid) is the next step.
- The mission flown in the sim is not the same code as the exported Olympe script.

## Tests

`pytest splat/dynamics/tests`: lat/lon spawn, speed and heading, spawn time, blocking,
waypoints, camera field of view, yaw offset, occlusion, minimum size.
