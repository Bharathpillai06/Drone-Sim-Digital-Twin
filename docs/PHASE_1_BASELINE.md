This is a test file exclusively for AI assistant to test and check back-- Xixian Wang

# Phase 1 — simulation baseline and code audit

Reference commit `abae74feea9d2f0ff5e37d332fa4c862e6d523f4`. Measurements were taken on Windows x64 (build 26200, Core i7-13700HX), CPython 3.11.15, CPU only. No production code was changed. Values below describe this checkout and fixture, including known defects. Use them to investigate drift, not as performance targets.

## Reproduce

From the repository root in an activated, isolated Python 3.11 environment, use a fresh output directory for each run. The square, survey and orbit examples overwrite their respective log files in the current directory.

```sh
python -m pip install pytest==9.2.0 mujoco==4.2.0 numpy==2.4.6
python -m pytest -q -rxX splat/sim/tests splat/dynamics/tests
python splat/sim/examples/square_mission.py
python splat/sim/examples/lawnmower_mission.py
python splat/sim/examples/orbit_mission.py
python splat/sim/examples/replay_real_flight.py
python splat/dynamics/run.py --no-plot --out runs/reference-survey
python splat/dynamics/run.py --scene tuttle-park-1110 --scenario splat/dynamics/scenarios/tuttle1110_crossing.json --mission orbit --orbit-center -8 1 --orbit-radius 10 --height 12 --gimbal-pitch -45 --no-plot --out runs/reference-orbit
```

For the top-down figure, install matplotlib 3.11.2 and omit `--no-plot`. The orbit starts at ENU (0, 0), equivalent to the explicit GPS origin in the [published command](RESULTS_2026-11-27.md#commands). The survey area has no effect on an orbit.

The two existing suites passed 21/21 before changes. With [the new tests](../splat/dynamics/tests/test_baseline.py), 22 passed and 3 failed as expected. The passing CLI test cross-checks trajectory, detection records, flight log and summary. Run the new file with `--runxfail` to expose the three defects directly. Strict XPASS requires removing the marker when a fix lands. Keep discovery scoped to the two suites. Legacy server scripts named like tests can start services or interact with hardware.

## Flight reference

| Case | Result | Timing scope |
| --- | --- | --- |
| Square, 6 m sides | 4/4 legs clear and reached, landed, 29.93 m traveled | 24.11 s simulated, full flight |
| Survey example, 5 m | 7 strips, 176 photos, 100% modeled coverage, 0.047 m mean cross-track error | 55.97 s on path |
| Orbit example, 3 m high, 6 m radius | 0.038 m mean radius error, 0.01° mean aim error | 22.54 s on path |
| Recorded track | 0.23 m mean, 0.58 m p95, 6.80 m max error | 113.91 s simulated |
| Default dynamics survey, 8 m | 100% modeled coverage, deer visible 45/533 frames, first low-speed flag at 25.58 s | 63.23 s simulated |

All five cases recorded zero occupied drone steps. The replay peak occurs at 92.40 s near several 1.67 m changes between 0.1 s track samples. Inspect the source track before attributing the peak to controller tuning. Replay resets altitude to ground and compares a post-step position to the pre-step target in `hackio_sim.py::fly_recorded_track`.

## Published orbit with three objects

The 12 m orbit completed in 53.68 simulated seconds with 0.013 m mean radius error. The drone occupied grid cells for 33 consecutive 10 ms steps in one sequence. The field `flight.collisions` counts steps. The 537 camera samples include takeoff, transit and landing. Visibility is geometric, using the larger of projected height and width, a 12 px minimum, 60 m range and grid occlusion.

| Object | Visible / alive | Visible | First speed flag after spawn | XY path | XY path after flag |
| --- | ---: | ---: | ---: | ---: | ---: |
| Deer | 88 / 457 | 19.3% | 1.00 s | 0.41 m | 0.01 m |
| Person | 289 / 537 | 53.8% | 7.79 s | 8.92 m | 1.16 m |
| Dog | 193 / 300 | 64.3% | 2.41 s | 6.80 m | 0.87 m |

All percentages match the corresponding [historical row](RESULTS_2026-11-27.md#4-detection-sweep-mujoco-objects--camera-model). For each object, sum Euclidean XY distances between consecutive rows of `trajectory.csv` at 10 Hz, using the rounded coordinates. For the last column include segments starting at or after `blocked_by_obstacle_t`. Subtract spawn time (8, 0, 15 s respectively) from this absolute timestamp to obtain delay. The flag records a single speed drop below 25% of command after a grace period. It establishes neither continuous blockage nor obstacle identity. Compare with clear ground and a known wall before filtering scene geometry.

Three consecutive calls to `run.run` in one interpreter with plotting disabled took 0.412, 0.409 and 0.412 s by external monotonic clock. All produced identical hit counts. Three fresh CLI processes took 0.907, 0.937 and 0.938 s including startup and polling. A separate three-call process peaked at 77.5 MiB working set (psutil). One plotted run reported 4.079 s internally, including 3.689 s in output. Separate plotting, loading and rendering from physics when comparing machines. The internal total sums selected stages and omits overhead such as JPEG writes.

## Other checks and limits

- The loopback launcher with `--port 0 --no-browser` returned HTTP 200 for the home page, scene index, Tuttle Park metadata and pose endpoint. Only `tuttle-park` has the bundled web splat. The 1110 scene supports headless tests. Browser rendering and the Godot GUI were not exercised.
- Mock telemetry used `TWINFLIE_HTTP_HOST=127.0.0.1` and `bench/run_bench.py::one_run(n, 5, "phase1")` to avoid appending to tracked results. With 1 and 3 drones respectively, each averaged 5 Hz, transport p95 was 17.67 and 53.93 ms, and server transmit rate was 6.29 and 54.59 kbps. These are individual smoke runs after one connection reset in a restricted environment. Dependencies included Flask 3.1.3, gevent 26.9.0, pymitter 1.1.3, cflib 0.1.34 and psutil 7.2.2.
- WSL2 Ubuntu 22.04 was registered but startup returned `HCS_E_SERVICE_NOT_AVAILABLE`. Linux execution remains unverified. No drone, OSC job, video rebuild, checkpoint render or CUDA training was used. Source flight clips and scene work checkpoints were absent from this checkout.

## Audit and acceptance criteria

| Priority | Evidence | Next check |
| --- | --- | --- |
| Phase 2 | All ten shell scripts had LF in Git and CRLF in the Windows checkout. The Ubuntu installer targets Olympe and server dependencies. | Enforce LF for shell scripts. Test clean Ubuntu installation in a path with spaces, simulation without drone dependencies, loopback HTTP, mock telemetry and Windows parity. |
| Phase 3 | Both `render_cam._load_trainer` and `splat_eval.py` execute a text prefix of `train_gs.py`. Evaluation also matches exact source lines. | Extract an importable renderer before reformatting training code. Compare images and timing keys on a fixed checkpoint. Keep this separate from CLI refactoring. |
| Phase 3 | `main.py` starts HTTP on import. UDP removal can raise while a manual lock is held. Two server trees have byte-identical point_list, UAV, UAVEvents and unict_swarm modules. | Guard startup, test duplicate subscription and unmatched stop, map callers before consolidation. Keep hardware paths isolated. |
| Phase 4 | Default car radius 0.9 m and height 1.5 m collapse the capsule axis. A despawned body still deflects a walker. At 30 FPS the orbit produced 1,790 samples instead of approximately 1,610. | Choose valid geometry, disable inactive contacts and schedule samples by elapsed time. Pass the three strict regression cases without markers. |
| Phase 4 | `run.py` accepts zero FPS and incomplete GPS pairs. Camera FOV overrides do not propagate to survey spacing or coverage. `--ignore-below` changes physics boxes alone. | Validate inputs before flight, distinguish planning and sensing optics, and test physical contact separately from visual occlusion. |
| Phase 5 | `build_scene.py` skips telemetry, reconstruction or training when output files exist. `runs/latest` can retain old frames. Summary omits scenario contents and the obstacle cutoff. | Isolate run directories and fingerprint inputs, settings, code and dependencies. Verify changing a matcher or training parameter actually runs the affected stage. |
| Phase 6 | Historical rates include long periods of limited motion. Training quality was evaluated on training views. | Report moving-only and all-alive visibility, motion distance and contact duration. Compare reconstruction methods on the same source frames and report held-out quality separately when available. |

Static scan of the original Python trees with Ruff 0.17.8 (`ruff check --select F,E9 --statistics splat bench "python server"`) reported 49 diagnostics, including 33 unused imports and eight undefined `pygame` references across the two copies of `unict_swarm.py`. These are diagnostics, not 49 independent runtime failures. No bulk fixes were applied.
