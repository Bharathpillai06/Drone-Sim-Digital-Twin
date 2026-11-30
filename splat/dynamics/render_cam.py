"""Render the drone camera's view of the splat, with the moving objects inserted as Gaussians.

Used by run.py --render. Loads splat/train_gs.py up to its training loop (like splat_eval.py) so
it uses the same render() and the trained checkpoint, on CUDA when available.

How objects get "into the env": each frame, every live object is turned into a small cluster of
extra Gaussians (a vertical stack of blobs shaped like its capsule, in its kind's color) and
appended to the scene's Gaussians just for that render. The renderer then sorts them by depth
with everything else, so trees in front hide the object and the object hides what's behind it.
"""
import math
import os
import sys
import time

import numpy as np

KIND_COLORS = {"deer": (0.55, 0.35, 0.18), "person": (0.85, 0.15, 0.15), "dog": (0.95, 0.85, 0.2),
               "car": (0.2, 0.3, 0.85)}


def _load_trainer(work_dir, trainer, device):
    """Exec train_gs.py up to its training section inside work_dir. Returns its globals."""
    os.environ["RESUME"] = "1"
    os.environ.setdefault("DOWN", "2")
    if device:
        os.environ["DEVICE"] = device
    src = open(trainer, encoding="utf-8").read().replace("\r", "")
    head = src.split("# ---------------------------------------------------------------- train\n")[0]
    cwd = os.getcwd()
    os.chdir(work_dir)
    try:
        g = {"__name__": "train_gs_render"}
        exec(compile(head, trainer, "exec"), g)
    finally:
        os.chdir(cwd)
    return g


class SplatCamera:
    """Renders from a drone pose. Intrinsics (focal length, image size) come from the real frames."""

    def __init__(self, work_dir, trainer=None, device=None, yaw_offset_deg=0.0):
        trainer = trainer or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train_gs.py")
        t0 = time.perf_counter()
        self.g = _load_trainer(work_dir, trainer, device)
        self.load_s = time.perf_counter() - t0
        import torch
        self.torch = torch
        self.dev = self.g["DEV"]
        ref = self.g["imgs"][0]
        self.W, self.H, self.f, self.cx, self.cy = ref["W"], ref["H"], ref["f"], ref["cx"], ref["cy"]
        self.yaw_offset = yaw_offset_deg
        # keep the scene's own tensors so objects can be appended per frame and removed after
        self.base = {k: self.g[k].detach() for k in ("means", "log_s", "quats", "opac", "col")}

    def pose(self, pos, yaw_deg, pitch_deg):
        """World->camera rotation and translation for a camera at pos (ENU), heading yaw, tilt pitch.
        Camera axes: x right, y down, z forward (same as COLMAP and camera.py)."""
        h, p = math.radians(yaw_deg + self.yaw_offset), math.radians(pitch_deg)
        fwd = np.array([math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p)])
        right = np.array([math.cos(h), -math.sin(h), 0.0])
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd])
        t = -R @ np.asarray(pos, dtype=float)
        return R, t

    def _object_gaussians(self, objects):
        """Small vertical stacks of blobs, one stack per live object."""
        torch, dev = self.torch, self.dev
        M, S, C = [], [], []
        for o in objects:
            n = max(3, int(o["height"] / (o["radius"] * 0.8)))
            for k in range(n):
                z = o["z"] + o["radius"] + (o["height"] - 2 * o["radius"]) * k / max(1, n - 1)
                M.append([o["x"], o["y"], z]); S.append([o["radius"] * 0.6] * 3)
                C.append(KIND_COLORS.get(o.get("kind"), (1.0, 0.0, 1.0)))
        if not M:
            return None
        n = len(M)
        col = torch.tensor(C, dtype=torch.float32, device=dev).clamp(0.02, 0.98)
        return {"means": torch.tensor(M, dtype=torch.float32, device=dev),
                "log_s": torch.log(torch.tensor(S, dtype=torch.float32, device=dev)),
                "quats": torch.tensor([[1.0, 0, 0, 0]] * n, device=dev),
                "opac": torch.full((n,), 4.0, device=dev),                 # sigmoid(4) = 0.98, solid
                "col": torch.log(col / (1 - col))}

    def render(self, pos, yaw_deg, pitch_deg, objects=()):
        """Returns (H x W x 3 uint8 image, seconds spent rendering)."""
        torch, g = self.torch, self.g
        R, t = self.pose(pos, yaw_deg, pitch_deg)
        d = {"W": self.W, "H": self.H, "f": self.f, "cx": self.cx, "cy": self.cy,
             "Rt": torch.tensor(R, dtype=torch.float32, device=self.dev),
             "tt": torch.tensor(t, dtype=torch.float32, device=self.dev)}
        extra = self._object_gaussians([o for o in objects if o.get("alive")])
        for k, v in self.base.items():                               # scene + this frame's objects
            g[k] = torch.cat([v, extra[k]]) if extra else v
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            img = g["render"](d)[0].clamp(0, 1)
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        for k, v in self.base.items():
            g[k] = v
        return (img.cpu().numpy() * 255).astype(np.uint8), dt
