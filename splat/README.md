# splat/

Everything that turns drone video into a flyable 3D scene, and the tools that fly and test
missions in it.

| Path | What it is | Docs |
|---|---|---|
| `build_scene.py` | Main pipeline: video to scene, one command | `docs/BUILD_PIPELINE.md` |
| `train_gs.py` | Gaussian splat trainer (torch or gsplat rasterizer) | below |
| `mp4meta.py` | Reads ANAFI GPS and camera telemetry from the MP4 | below |
| `prep.py`, `sfm.py`, `make_track.py` | Legacy step-by-step scripts for the first scene | below |
| `app/` | Desktop launcher and offline web sim (`Twinfield.exe`) | below |
| `site/` | Same sim page, for static hosting | |
| `sim/` | Headless Python drone sim, mission planners, examples, tests | top-level `README.md` |
| `dynamics/` | Moving objects (MuJoCo) and camera detection checks, optional splat rendering | `dynamics/README.md` |
| `eval/` | PSNR, SSIM and render timing of a trained splat | `eval/README.md` |

## Build a scene

```bash
python splat/build_scene.py clip1.mp4 clip2.mp4 --name my-field        # ANAFI: GPS scale, automatic
python splat/build_scene.py walkaround.mov --name lab --tag-size 0.18   # any camera + printed ArUco tag
python splat/build_scene.py anything.mp4 --name test                    # no GPS or tag: arbitrary units

# NVIDIA GPU with gsplat installed: about 4 minutes instead of 19
DOWN=2 python splat/build_scene.py clip.mp4 --name my-field --fps 1.5 --iters 4000 \
    --matcher sequential --raster gsplat
```

On Windows, drag videos onto `scripts/windows/build_scene.bat`. The scene lands in
`scenes/<name>/`. Steps are cached in `scenes/<name>/work/`, so rerunning resumes.

For a good scene, fly or walk a full circle around the area with the camera aimed at the
center, slowly, in steady light.

## train_gs.py

Fits the splat to the frames. Run inside `scenes/<name>/work/` (build_scene.py does this).
Settings come from environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `ITERS` | 1500 | training iterations |
| `DOWN` | 4 | divide frame size by this (2 = 640x360) |
| `RASTER` | `torch` | `gsplat` for fused CUDA kernels |
| `SSIM_W` | 0 | weight of an SSIM loss term |
| `KMAX`, `MAXN` | 192, 120000 | blobs per tile per pass, max blobs |
| `DENSIFY_AT` | 250,...,1250 | iterations where blobs are split or cloned |
| `DEVICE` | cuda if available | force `cpu` or `cuda` |
| `RESUME` | off | continue from `out/ckpt.pt` |

## Legacy scripts

The original hand-run steps for the first `tuttle-park` scene (video names are hardcoded):

1. Extract frames with ffmpeg and telemetry CSVs with `bench/anafi_meta.py`.
2. `python prep.py`: match frames to telemetry and build a GPS-guided pair list.
3. `python sfm.py --fresh`: COLMAP features, matching, incremental mapping.
4. `python train_gs.py`: align to GPS, train, export.
5. `python make_track.py`: write the recorded flight as `site/track.json`.

`build_scene.py` does all of this now. The legacy scripts are kept as simpler examples.

## Desktop app

`scripts/windows/build_exe.bat` builds `dist/Twinfield.exe` with PyInstaller. It serves the sim
offline (three.js and the splat viewer are bundled in `app/web/vendor`) and opens it in your
browser. Scenes live in `scenes/` next to the exe. `scripts/windows/run_sim.bat` runs the same
thing from Python without building.
