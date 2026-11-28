"""Score a trained splat against its real frames, and time each render stage.

Run from a scene's work folder (the one with images/, colmap/, align.json, out/ckpt.pt):

  cd scenes/tuttle-park-1110/work
  python ../../../splat/eval/splat_eval.py                      # every frame, metrics + timing
  python ../../../splat/eval/splat_eval.py --step 10 --out eval10
  python ../../../splat/eval/splat_eval.py --yaw-offset 90 --out eval_yaw90   # novel views

It loads splat/train_gs.py up to its training loop, so the data loading, GPS alignment and
render() are exactly what trained the checkpoint. Timing marks are inserted into render() at
stage boundaries; on CUDA each mark synchronizes so the numbers are real.

Metrics per frame (only when the view matches a real photo, i.e. --yaw-offset 0):
  mean absolute RGB difference (0-255), PSNR (dB), SSIM.
Outputs in --out: per_frame.csv, summary.json, stage_timing.csv, renders.npz (unless --no-save).
"""
import argparse
import csv
import json
import math
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--step", type=int, default=1, help="use every Nth frame")
ap.add_argument("--down", default=None, help="image downscale used in training (default: env DOWN or 2)")
ap.add_argument("--device", default=None, help="cpu or cuda (default: trainer's choice)")
ap.add_argument("--yaw-offset", type=float, default=0.0, help="rotate each camera about world up, deg")
ap.add_argument("--out", default="eval")
ap.add_argument("--no-save", action="store_true", help="skip renders.npz")
ap.add_argument("--trainer", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                  "train_gs.py"))
args = ap.parse_args()

os.environ["RESUME"] = "1"
os.environ.setdefault("DOWN", args.down or os.environ.get("DOWN", "2"))
if args.device:
    os.environ["DEVICE"] = args.device

# ------------------------------------------------------------------ load the trainer, add timing marks
src = open(args.trainer, encoding="utf-8").read().replace("\r", "")
head = src.split("# ---------------------------------------------------------------- train\n")[0]
MARKS = [  # (line that starts with, insert after it?, stage name that ends here)
    ("    rad = (3 * torch.sqrt(lam))", True, "project_and_cov2d"),
    ("    rank = torch.arange(len(tid)", True, "tile_bin_and_sort"),
    ("    Tfin = Trun", False, "composite"),
    ("    return img, idx, mean2d, sel", False, "sky_and_assemble"),
]
lines, out_lines, in_render = head.split("\n"), [], False
for ln in lines:
    for start, after, name in MARKS:
        if in_render and ln.startswith(start) and not after:
            out_lines.append(f'    _mark("{name}")')
    out_lines.append(ln)
    if ln.startswith("def render("):
        in_render = True
        out_lines.append('    _mark(None)')
    for start, after, name in MARKS:
        if in_render and ln.startswith(start) and after:
            out_lines.append(f'    _mark("{name}")')
patched = "\n".join(out_lines)
missing = [n for _, _, n in MARKS if f'_mark("{n}")' not in patched]
if missing:
    sys.exit(f"could not place timing marks {missing}: train_gs.py render() changed")

_T = {"last": 0.0, "acc": {}}


def _mark(name):
    import torch
    if torch.cuda.is_available() and str(globals().get("DEV", "cpu")).startswith("cuda"):
        torch.cuda.synchronize()
    now = time.perf_counter()
    if name:
        _T["acc"][name] = _T["acc"].get(name, 0.0) + now - _T["last"]
    _T["last"] = now


t_load = time.perf_counter()
g = {"__name__": "train_gs_eval", "_mark": _mark}
exec(compile(patched, args.trainer, "exec"), g)
t_load = time.perf_counter() - t_load

import numpy as np  # noqa: E402
import torch  # noqa: E402
from skimage.metrics import peak_signal_noise_ratio as _psnr, structural_similarity as _ssim  # noqa: E402

imgs, render = g["imgs"], g["render"]
os.makedirs(args.out, exist_ok=True)


def rotated(d, deg):
    """Same camera position, turned deg about world up. Positive = clockwise seen from above (turn right),
    matching compass yaw in hackio_sim and the dynamics camera model."""
    if not deg:
        return d
    c, s = math.cos(math.radians(-deg)), math.sin(math.radians(-deg))
    Rz = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=d["Rt"].dtype, device=d["Rt"].device)
    C = -(d["Rt"].T @ d["tt"])                       # camera center in world
    R_new = d["Rt"] @ Rz.T                           # view directions rotate by Rz
    e = dict(d); e["Rt"] = R_new; e["tt"] = -(R_new @ C)
    return e


rows, stage_rows, keep = [], [], {}
t_all = time.perf_counter()
with torch.no_grad():
    for j in range(0, len(imgs), args.step):
        d = rotated(imgs[j], args.yaw_offset)
        _T["acc"] = {}
        t0 = time.perf_counter()
        r = render(d)[0].clamp(0, 1)
        if r.is_cuda:
            torch.cuda.synchronize()
        t_render = time.perf_counter() - t0
        r = r.cpu().numpy()
        row = {"frame": d["name"], "render_s": round(t_render, 4)}
        t0 = time.perf_counter()
        if not args.yaw_offset:
            gt = d["img"].cpu().numpy()
            row.update(mae_rgb_0_255=float(np.abs(r - gt).mean() * 255), psnr_db=float(_psnr(gt, r, data_range=1.0)),
                       ssim=float(_ssim(gt, r, channel_axis=2, data_range=1.0)))
            keep[d["name"]] = ((gt * 255).astype(np.uint8), (r * 255).astype(np.uint8))
        else:
            keep[d["name"]] = (None, (r * 255).astype(np.uint8))
        row["metrics_s"] = round(time.perf_counter() - t0, 4)
        rows.append(row)
        stage_rows.append({"frame": d["name"], **{k: round(v, 5) for k, v in _T["acc"].items()}})
        if len(rows) % 20 == 0:
            print(f"{len(rows)} frames, {(time.perf_counter() - t_all) / len(rows):.2f} s/frame", flush=True)
t_all = time.perf_counter() - t_all


def stat(vals):
    a = np.array(vals, dtype=float)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "min": float(a.min()), "max": float(a.max())}


with open(os.path.join(args.out, "per_frame.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(os.path.join(args.out, "stage_timing.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(stage_rows[0])); w.writeheader(); w.writerows(stage_rows)
stages = [n for _, _, n in MARKS]
summ = {"frames": len(rows), "resolution": [imgs[0]["W"], imgs[0]["H"]], "gaussians": int(len(g["means"])),
        "device": str(g.get("DEV", "cpu")), "yaw_offset_deg": args.yaw_offset,
        "timing_s": {"load_data_and_checkpoint": round(t_load, 2), "render_and_score_all": round(t_all, 2),
                     "render_per_frame": stat([r["render_s"] for r in rows]),
                     "metrics_per_frame": stat([r["metrics_s"] for r in rows]),
                     "render_stage_mean": {s: round(float(np.mean([x.get(s, 0) for x in stage_rows])), 5)
                                           for s in stages}}}
if not args.yaw_offset:
    for k in ("mae_rgb_0_255", "psnr_db", "ssim"):
        summ[k] = stat([r[k] for r in rows])
json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
if not args.no_save:
    names = list(keep)
    np.savez_compressed(os.path.join(args.out, "renders.npz"), names=np.array(names),
                        splat=np.stack([keep[n][1] for n in names]),
                        **({"real": np.stack([keep[n][0] for n in names])} if not args.yaw_offset else {}))
print(json.dumps(summ, indent=1))
