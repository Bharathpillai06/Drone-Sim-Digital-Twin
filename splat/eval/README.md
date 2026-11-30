# splat/eval: how good is the splat, and how long does it take to draw?

`splat_eval.py` renders the trained splat from every real camera pose, compares it to the
real frame, and times each stage of the renderer.

```
cd scenes/tuttle-park-1110/work            # needs images/, colmap/sparse/0, align.json, out/ckpt.pt
python ../../../splat/eval/splat_eval.py                    # all frames
python ../../../splat/eval/splat_eval.py --step 10          # every 10th frame (faster)
python ../../../splat/eval/splat_eval.py --yaw-offset 90    # cameras turned right 90 deg (no metrics)
python ../../../splat/eval/splat_eval.py --device cuda      # on a GPU
```

Outputs (in `--out`, default `eval/`):

| File | Contents |
|---|---|
| `summary.json` | median/mean/min/max of each metric, render time per frame, mean time per render stage |
| `per_frame.csv` | frame, render_s, metrics_s, mae_rgb_0_255, psnr_db, ssim |
| `stage_timing.csv` | per frame: project_and_cov2d, tile_bin_and_sort, composite, sky_and_assemble (seconds) |
| `renders.npz` | the real and rendered images, for making figures (`--no-save` to skip) |

Metrics:
- **Mean RGB difference** (0-255): average absolute pixel difference.
- **PSNR** (dB): 10 * log10(1 / mean squared error). Higher is better; +10 dB = 10x less error.
- **SSIM** (0-1): compares brightness, contrast and structure in small windows. Catches blur.

How it works: the script reads `splat/train_gs.py`, cuts it off at the training loop, inserts
timing marks at four lines inside `render()`, and runs it with `RESUME=1` so it loads
`out/ckpt.pt`. That way it renders exactly the way training did. If `render()` changes and a
mark can't be placed, the script stops and says which one.

Caveat: scoring on training frames is a best case. For an honest score, hold out frames
(e.g. every 8th) when training and score only those.
