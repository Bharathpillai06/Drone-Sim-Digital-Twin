"""Minimal Gaussian splatting trainer (PyTorch, tile-based alpha compositing).

Run inside a scene work folder (build_scene.py does this):
Input : colmap/sparse/0, images/, align.json (COLMAP -> world similarity, world z = up, ground at z=0)
Output: out/scene.splat (antimatter15 .splat, three.js frame: x=E, y=Up, z=-N),
        out/occupancy.json, out/scene_meta.json, out/preview_*.png

Kept deliberately small: DC color only, L1 loss, simple clone/split/prune.
Runs at low resolution so it trains on a 2-core CPU.
"""
# ============================================================================================
# PLAIN-WORDS SUMMARY
#
# A Gaussian splat describes a scene as tens of thousands of fuzzy colored blobs ("Gaussians").
# Each blob has:
#     means  - its center (x, y, z) in meters
#     log_s  - its size along 3 axes (stored as log so it can never go negative)
#     quats  - its rotation (a quaternion w, x, y, z)
#     opac   - how solid it is (stored before a sigmoid, so 0..1 after)
#     col    - its color, one RGB value (stored before a sigmoid, so 0..1 after)
# plus a sky gradient (horizon color, overhead color) for pixels no blob covers.
#
# Training loop, repeated ITERS times:
#   1. pick one real video frame and its camera pose (from COLMAP)
#   2. render() draws all the blobs from that camera
#   3. compare to the real frame: loss = average absolute pixel difference
#   4. PyTorch works out how to nudge every blob to reduce the loss, and Adam applies it
#   5. every so often, densify(): split or copy blobs in places that are still wrong, and
#      delete blobs that became see-through
#
# render() is a plain-PyTorch version of the tile rasterizer from the original 3DGS paper
# (Kerbl et al. 2023). Real implementations do this in a custom CUDA kernel; doing it with
# tensor operations is slower but runs anywhere, including CPU.
#
# Settings come from environment variables (build_scene.py sets them):
#   ITERS  training steps              DOWN   image shrink factor (2 = 640x360 from 1280x720)
#   KMAX   blobs blended per pass       MAXN   max number of blobs
#   DENSIFY_AT  steps to densify at     DEVICE "cpu" or "cuda" (default: cuda if available)
#   RESUME=1    load out/ckpt.pt instead of starting fresh (splat/eval/splat_eval.py uses this)
#   RASTER      "torch" (default, pure PyTorch) or "gsplat" (fused CUDA kernels, ~15x faster on GPU)
#   SSIM_W      weight of the SSIM loss term, 0..1 (default 0 = plain L1)
#
# NOTE: splat/eval/splat_eval.py loads this file up to the "train" section line and hooks into
# a few lines of render(). If you edit render(), keep these lines starting the same way:
#   "    rad = (3 * torch.sqrt(lam))", "    rank = torch.arange(len(tid)", "    Tfin = Trun",
#   "    return img, idx, mean2d, sel"
# ============================================================================================
import json, math, os, sys, time
import numpy as np
import torch
import pycolmap                    # reads COLMAP's camera poses and points
from PIL import Image
from scipy.spatial import cKDTree  # fast nearest-neighbor search, for initial blob sizes

DEV = torch.device(os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))   # leave one core for the OS
print("device:", DEV, flush=True)
torch.manual_seed(0)               # same random choices every run, so results are repeatable
ITERS = int(os.environ.get("ITERS", 1500))
DOWN = int(os.environ.get("DOWN", 4))          # 1280x720 -> 320x180
TILE = 16                                       # the image is split into 16x16-pixel tiles
KMAX = int(os.environ.get("KMAX", 192))
MAXN = int(os.environ.get("MAXN", 120000))
DENSIFY_AT = tuple(int(x) for x in os.environ.get("DENSIFY_AT", "250,500,750,1000,1250").split(","))
os.makedirs("out", exist_ok=True)

# ---------------------------------------------------------------- data
# Load every frame COLMAP managed to place, with its camera pose and lens.
rec = pycolmap.Reconstruction("colmap/sparse/0")
imgs = []
for im in rec.images.values():
    if not im.has_pose:                 # COLMAP couldn't place this frame; skip it
        continue
    cam = rec.cameras[im.camera_id]
    f, cx, cy = cam.params[0], cam.params[1], cam.params[2]    # focal length and image center, px
    # Pose as a 3x4 matrix [R | t]: a world point X lands at R @ X + t in camera coordinates.
    T = im.cam_from_world().matrix() if callable(im.cam_from_world) else im.cam_from_world.matrix()
    imgs.append({"name": im.name, "R": np.array(T[:, :3]), "t": np.array(T[:, 3]),
                 "f": f, "cx": cx, "cy": cy, "w": cam.width, "h": cam.height})
imgs.sort(key=lambda d: d["name"])
print(len(imgs), "registered images,", len(rec.points3D), "points", flush=True)

# --- similarity COLMAP -> world, computed by build_scene.py (GPS, ArUco tag, or camera-up fallback)
align = json.load(open("align.json"))
s, Ra, ta = align["scale"], np.array(align["R"]), np.array(align["t"])
res = np.array([align.get("residual_median_m", float("nan"))])   # how well GPS fit, for scene_meta
print(f"align: {align.get('method')}, scale {s:.3f}", flush=True)

# express cameras in ENU: X_enu = s Ra X + ta  ->  X = Ra^T (X_enu - ta)/s
# Rewrite every camera pose so it works directly on world coordinates in meters.
for d in imgs:
    R_new = d["R"] @ Ra.T
    t_new = s * d["t"] - R_new @ ta
    d["R"], d["t"] = R_new, t_new          # cam = R_new X_enu + t_new (camera units = meters)
    # Shrink the image (and the lens numbers with it) by DOWN to keep training fast.
    sc = 1.0 / DOWN
    img = Image.open(f"images/{d['name']}").convert("RGB")
    W, H = int(round(d["w"] * sc)), int(round(d["h"] * sc))
    d["img"] = torch.from_numpy(np.asarray(img.resize((W, H), Image.LANCZOS))).float().to(DEV) / 255.0
    d["W"], d["H"] = W, H
    d["f"], d["cx"], d["cy"] = d["f"] * sc, d["cx"] * sc, d["cy"] * sc
    d["Rt"] = torch.tensor(d["R"], dtype=torch.float32, device=DEV)    # torch copies for render()
    d["tt"] = torch.tensor(d["t"], dtype=torch.float32, device=DEV)

# ---------------------------------------------------------------- init gaussians
# Start with one blob per COLMAP 3D point, colored like that point.
P = np.array([p.xyz for p in rec.points3D.values()])
RGB = np.array([p.color for p in rec.points3D.values()]) / 255.0
P = (s * (Ra @ P.T)).T + ta                       # COLMAP units -> world meters
# Throw away wild outliers: more than 400 m away, below -3 m or above 60 m.
keep = (np.abs(P[:, 0]) < 400) & (np.abs(P[:, 1]) < 400) & (P[:, 2] > -3) & (P[:, 2] < 60)
P, RGB = P[keep], RGB[keep]
camc = np.array([-d["R"].T @ d["t"] for d in imgs])   # camera centers
lo, hi = camc.min(0) - 25, camc.max(0) + 25           # area the cameras covered, plus 25 m
# seed the lawn: the footage is mostly grass, which has few sparse points
# 15,000 extra green blobs scattered flat at z = 0 over that area. This is also why views
# away from the flight path show "just lawn": these seeds are all that exists there.
ng = 15000
gp = np.stack([np.random.uniform(lo[0], hi[0], ng), np.random.uniform(lo[1], hi[1], ng), np.zeros(ng)], 1)
P = np.concatenate([P, gp]); RGB = np.concatenate([RGB, np.tile([[0.25, 0.4, 0.2]], (ng, 1))])
# Starting size of each blob = average distance to its 3 nearest neighbors (0.02 to 3 m).
dist, _ = cKDTree(P).query(P, k=4)                  # k=4 because the nearest "neighbor" is itself
sc0 = np.clip(dist[:, 1:].mean(1), 0.02, 3.0)
N = len(P)
print("init gaussians:", N, flush=True)

def inv_sigmoid(x): return math.log(x / (1 - x))    # value v such that sigmoid(v) = x
# The trainable tensors. requires_grad=True tells PyTorch to compute how the loss changes
# with respect to each of them.
means = torch.tensor(P, dtype=torch.float32, device=DEV, requires_grad=True)
log_s = torch.tensor(np.log(np.stack([sc0] * 3, 1)), dtype=torch.float32, device=DEV, requires_grad=True)
quats = torch.zeros(N, 4, device=DEV); quats[:, 0] = 1; quats.requires_grad_(True)   # (1,0,0,0) = no rotation
opac = torch.full((N,), inv_sigmoid(0.3), device=DEV, requires_grad=True)           # start 30% opaque
col = torch.tensor(np.log(np.clip(RGB, 0.02, 0.98) / (1 - np.clip(RGB, 0.02, 0.98))), dtype=torch.float32, device=DEV, requires_grad=True)
sky = torch.tensor([[0.8, 0.85, 0.95], [0.55, 0.65, 0.75]], device=DEV, requires_grad=True)   # horizon, zenith

def make_opt():
    """Adam optimizer with a separate learning rate (step size) for each kind of parameter."""
    return torch.optim.Adam([
        {"params": [means], "lr": 0.004}, {"params": [log_s], "lr": 0.005},
        {"params": [quats], "lr": 0.001}, {"params": [opac], "lr": 0.05},
        {"params": [col], "lr": 0.02}, {"params": [sky], "lr": 0.01}])
if os.environ.get("RESUME"):
    # Continue from a saved checkpoint instead of the fresh blobs built above.
    ck = torch.load("out/ckpt.pt", map_location=DEV)
    means, log_s, quats, opac, col, sky = [ck[k].detach().requires_grad_(True) for k in ("means", "log_s", "quats", "opac", "col", "sky")]
    print("resumed from checkpoint with", len(means), "gaussians", flush=True)
opt = make_opt()

# ---------------------------------------------------------------- renderer
def quat_to_rot(q):
    """N quaternions (w, x, y, z) -> N 3x3 rotation matrices."""
    q = q / q.norm(dim=1, keepdim=True)          # make them unit length first
    w, x, y, z = q.unbind(1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)

def render(d, want_grad2d=False):
    """Draw all blobs from camera d. Returns (image H x W x 3, visible blob ids, 2D centers, on-screen ids).

    Stages (each is timed by splat/eval/splat_eval.py):
      1. project: move blob centers into the camera frame and onto the image
      2. cov2d:   work out each blob's 2D ellipse on screen and how many pixels it reaches
      3. tile bin + sort: list which blobs touch which 16x16 tile, nearest first
      4. composite: for every pixel, blend its blobs front to back (this is ~95% of the time)
      5. sky + assemble: fill leftover transparency with the sky, stitch tiles into one image
    """
    W, H, f, cx, cy = d["W"], d["H"], d["f"], d["cx"], d["cy"]
    # --- 1. project
    Xc = means @ d["Rt"].T + d["tt"]            # blob centers in camera coordinates (z = depth)
    z = Xc[:, 2]
    vis = z > 0.3                               # only blobs at least 0.3 m in front of the camera
    idx = vis.nonzero().squeeze(1)
    Xc, z = Xc[idx], z[idx]
    u = f * Xc[:, 0] / z + cx                   # pinhole camera: pixel column
    v = f * Xc[:, 1] / z + cy                   # pinhole camera: pixel row
    mean2d = torch.stack([u, v], 1)
    if want_grad2d:
        mean2d.retain_grad()                    # densify() uses this gradient to find bad areas
    # --- 2. cov2d: each blob's 3D shape -> its 2D ellipse on the image
    Rq = quat_to_rot(quats[idx])
    S = torch.exp(log_s[idx])
    M = Rq * S[:, None, :]                      # rotation times scale
    cov3 = M @ M.transpose(1, 2)                # 3D covariance (the blob's shape)
    Wc = d["Rt"]
    # J = how a small 3D move near the blob changes its pixel position (Jacobian of projection)
    J = torch.zeros(len(idx), 2, 3, device=DEV)
    J[:, 0, 0] = f / z; J[:, 0, 2] = -f * Xc[:, 0] / z ** 2
    J[:, 1, 1] = f / z; J[:, 1, 2] = -f * Xc[:, 1] / z ** 2
    T = J @ Wc
    cov2 = T @ cov3 @ T.transpose(1, 2)         # 2D covariance on the image
    # +0.3 px blur so tiny blobs still cover at least part of a pixel
    a = cov2[:, 0, 0] + 0.3; b = cov2[:, 0, 1]; c = cov2[:, 1, 1] + 0.3
    det = (a * c - b * b).clamp(min=1e-6)
    conic = torch.stack([c / det, -b / det, a / det], 1)    # inverse covariance, used for falloff
    mid = 0.5 * (a + c)
    lam = mid + torch.sqrt((mid * mid - det).clamp(min=0.01))   # biggest eigenvalue = longest axis
    rad = (3 * torch.sqrt(lam)).detach().clamp(max=140)   # reach = 3 standard deviations, max 140 px
    ud, vd = u.detach(), v.detach()
    # keep blobs whose reach overlaps the image and that are not microscopic
    on = (ud + rad > 0) & (ud - rad < W) & (vd + rad > 0) & (vd - rad < H) & (rad > 0.3)
    sel = on.nonzero().squeeze(1)
    # --- 3. tile bin + sort: for each blob, every tile its square reach touches
    ntx, nty = math.ceil(W / TILE), math.ceil(H / TILE)           # tiles across, tiles down
    x0 = ((ud[sel] - rad[sel]) / TILE).floor().clamp(0, ntx - 1).long()
    x1 = ((ud[sel] + rad[sel]) / TILE).floor().clamp(0, ntx - 1).long()
    y0 = ((vd[sel] - rad[sel]) / TILE).floor().clamp(0, nty - 1).long()
    y1 = ((vd[sel] + rad[sel]) / TILE).floor().clamp(0, nty - 1).long()
    nx, ny = x1 - x0 + 1, y1 - y0 + 1
    cnt = nx * ny                                  # number of tiles each blob touches
    # Make one (tile, blob) entry per touch, without a Python loop:
    gid = torch.repeat_interleave(sel, cnt)        # blob id, repeated once per tile it touches
    start = torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
    k = torch.arange(len(gid), device=DEV) - start # 0, 1, 2... within each blob's run
    nxr = torch.repeat_interleave(nx, cnt)
    tx = torch.repeat_interleave(x0, cnt) + k % nxr
    ty = torch.repeat_interleave(y0, cnt) + torch.div(k, nxr, rounding_mode="floor")
    tid = ty * ntx + tx                            # tile number
    # One sort puts entries in tile order, and nearest-first inside each tile:
    # key = tile * 1,000,000 + depth
    key = tid.double() * 1e6 + z.detach()[gid].double().clamp(max=9.9e5)
    order = torch.argsort(key)
    tid, gid = tid[order], gid[order]
    ntile = ntx * nty
    tcount = torch.bincount(tid, minlength=ntile)   # blobs per tile
    tstart = torch.cumsum(tcount, 0) - tcount       # where each tile's run begins
    rank = torch.arange(len(tid), device=DEV) - tstart[tid]   # 0 = nearest blob in its tile
    # pixel centers per tile
    py, px = torch.meshgrid(torch.arange(TILE, device=DEV), torch.arange(TILE, device=DEV), indexing="ij")
    tyy, txx = torch.div(torch.arange(ntile, device=DEV), ntx, rounding_mode="floor"), torch.arange(ntile, device=DEV) % ntx
    PX = (txx[:, None] * TILE + px.reshape(1, -1)).float() + 0.5     # (T, 256)
    PY = (tyy[:, None] * TILE + py.reshape(1, -1)).float() + 0.5
    op_all = torch.sigmoid(opac[idx]); rgb_all = torch.sigmoid(col[idx])   # stored values -> 0..1
    # --- 4. composite
    # front-to-back compositing in chunks of KMAX gaussians, so crowded tiles are not truncated
    # out  = color collected so far for every pixel of every tile
    # Trun = light still getting through ("transmittance"): starts at 1, drops as blobs cover it
    out = torch.zeros(ntile, TILE * TILE, 3, device=DEV)
    Trun = torch.ones(ntile, TILE * TILE, device=DEV)
    # NOTE: at most 6*KMAX blobs per tile are blended; blobs past that in crowded tiles are
    # dropped. That's a speed shortcut and one source of the blocky tile artifacts.
    kcap = min(int(tcount.max()), 6 * KMAX) if len(tid) else 0
    for k0 in range(0, kcap, KMAX):
        act = (tcount > k0).nonzero().squeeze(1)   # tiles that still have blobs in this chunk
        m = (rank >= k0) & (rank < k0 + KMAX)      # entries in this chunk
        # table[tile, j] = id of the j-th blob of this chunk in that tile (-1 = none)
        pos = torch.full((ntile,), -1, dtype=torch.long, device=DEV); pos[act] = torch.arange(len(act), device=DEV)
        table = torch.full((len(act), KMAX), -1, dtype=torch.long, device=DEV)
        table[pos[tid[m]], rank[m] - k0] = gid[m]
        valid = table >= 0
        tg = table.clamp(min=0)
        mu = mean2d[tg]; cn = conic[tg]
        # distance from each pixel to each blob center
        dx = PX[act][:, :, None] - mu[:, None, :, 0]
        dy = PY[act][:, :, None] - mu[:, None, :, 1]
        # Gaussian falloff: power = -0.5 * d^T * inverse_covariance * d
        power = -0.5 * (cn[:, None, :, 0] * dx * dx + cn[:, None, :, 2] * dy * dy) - cn[:, None, :, 1] * dx * dy
        # alpha = how much this blob covers this pixel (capped at 0.99, ignored below 1/255)
        alpha = (op_all[tg][:, None, :] * torch.exp(power.clamp(max=0))).clamp(max=0.99)
        alpha = alpha * valid[:, None, :] * (alpha > 1 / 255)
        # Tl = light left before each blob, within this chunk (product of (1 - alpha) in front)
        Tl = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :, :1]), 1 - alpha[:, :, :-1]], 2), 2)
        T0 = Trun[act]                              # light left from earlier chunks
        w = alpha * Tl * T0[:, :, None]             # each blob's final weight in each pixel
        out = out.index_add(0, act, torch.einsum("tpk,tkc->tpc", w, rgb_all[tg]))   # add weighted colors
        Trun = Trun.index_copy(0, act, T0 * Tl[:, :, -1] * (1 - alpha[:, :, -1]))   # light left after chunk
    Tfin = Trun
    # --- 5. sky + assemble
    # sky: blend horizon->zenith by how far up the pixel ray points
    ray = torch.stack([(PX - cx) / f, (PY - cy) / f, torch.ones_like(PX)], -1) @ d["Rt"]  # cam->world dirs
    up = (ray[..., 2] / ray.norm(dim=-1)).clamp(0, 1)[..., None]   # 0 = level, 1 = straight up
    bg = sky[0] * (1 - up) + sky[1] * up
    out = out + Tfin[..., None] * bg               # whatever light got through shows the sky
    # tiles -> image
    img = out.view(nty, ntx, TILE, TILE, 3).permute(0, 2, 1, 3, 4).reshape(nty * TILE, ntx * TILE, 3)[:H, :W]
    return img, idx, mean2d, sel

# ---------------------------------------------------------------- optional gsplat renderer
# RASTER=gsplat swaps render() for gsplat's fused CUDA kernels (pip install gsplat). Same inputs
# and outputs as render() above, so training, densify() and the sky model are unchanged. Only
# the drawing is faster. The pure-PyTorch render() stays the default and is what splat_eval.py
# times stage by stage.
RASTER = os.environ.get("RASTER", "torch")
if RASTER == "gsplat":
    from gsplat import rasterization
    render_torch = render

    def render(d, want_grad2d=False):
        W, H, f, cx, cy = d["W"], d["H"], d["f"], d["cx"], d["cy"]
        vm = torch.eye(4, device=DEV); vm[:3, :3] = d["Rt"]; vm[:3, 3] = d["tt"]   # world -> camera
        K = torch.tensor([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=torch.float32, device=DEV)
        rgb, alpha, meta = rasterization(
            means, quats, torch.exp(log_s), torch.sigmoid(opac), torch.sigmoid(col),
            vm[None], K[None], W, H, near_plane=0.3, packed=False)
        m2d = meta["means2d"]                   # (1, N, 2) pixel centers
        if want_grad2d:
            m2d.retain_grad()                   # densify() reads this gradient
        # sky, same model as render(): blend horizon -> zenith by how far up each ray points
        py, px = torch.meshgrid(torch.arange(H, device=DEV), torch.arange(W, device=DEV), indexing="ij")
        ray = torch.stack([(px + 0.5 - cx) / f, (py + 0.5 - cy) / f, torch.ones(H, W, device=DEV)], -1) @ d["Rt"]
        up = (ray[..., 2] / ray.norm(dim=-1)).clamp(0, 1)[..., None]
        bg = sky[0] * (1 - up) + sky[1] * up
        img = rgb[0] + (1 - alpha[0]) * bg
        rad = meta["radii"][0]
        on = (rad > 0).all(-1) if rad.dim() == 2 else rad > 0
        allid = torch.arange(len(means), device=DEV)
        return (img, allid, m2d[0] if not want_grad2d else _Grad2D(m2d), on.nonzero().squeeze(1))

    class _Grad2D:
        """Lets the training loop read mean2d.grad as (N, 2) while gsplat keeps it as (1, N, 2)."""
        def __init__(self, t): self.t = t
        @property
        def grad(self): return None if self.t.grad is None else self.t.grad[0]
    print("renderer: gsplat", flush=True)

# ---------------------------------------------------------------- optional SSIM loss
# SSIM_W=0.2 trains on (1-w)*L1 + w*(1-SSIM), the standard 3DGS loss. Default 0 = plain L1.
SSIM_W = float(os.environ.get("SSIM_W", 0))
_g = torch.exp(-(torch.arange(11, device=DEV) - 5.0) ** 2 / (2 * 1.5 ** 2)); _g = _g / _g.sum()
_win = (_g[:, None] * _g[None, :]).expand(3, 1, 11, 11).contiguous()
def ssim(a, b):
    """Mean SSIM of two H x W x 3 images in 0..1 (11x11 Gaussian window, sigma 1.5)."""
    a = a.permute(2, 0, 1)[None]; b = b.permute(2, 0, 1)[None]
    f = lambda x: torch.nn.functional.conv2d(x, _win, padding=5, groups=3)
    ma, mb = f(a), f(b)
    va, vb, cov = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))).mean()

# ---------------------------------------------------------------- train
grad_acc = torch.zeros(len(means), device=DEV); grad_n = torch.zeros(len(means), device=DEV)
t0 = time.time()
def save_preview(it):
    """Save out/preview_<j>.png: real frame on the left, current render on the right."""
    with torch.no_grad():
        for j in (0, len(imgs) // 2):
            img, *_ = render(imgs[j])
            both = torch.cat([imgs[j]["img"], img.clamp(0, 1)], 1)
            Image.fromarray((both.cpu().numpy() * 255).astype(np.uint8)).save(f"out/preview_{j}.png")

def densify():
    """Add detail where the render is still wrong, remove blobs that faded out.

    "Wrong" = blobs whose 2D position had the biggest average gradient (top 4%): the optimizer
    keeps trying to move them, which means one blob isn't enough there.
      - small hot blobs (< 0.15 m) are cloned (copied in place)
      - big hot blobs are split into two smaller ones (each 1.6x smaller), placed randomly
        inside the original
      - any blob below 1% opacity is deleted (pruned)
    Afterwards the optimizer is rebuilt because the tensors changed size.
    """
    global means, log_s, quats, opac, col, opt, grad_acc, grad_n
    g = grad_acc / grad_n.clamp(min=1)            # average screen-space gradient per blob
    with torch.no_grad():
        big = torch.exp(log_s).max(1).values      # each blob's largest axis, meters
        # densify the top 4% by view-space gradient (absolute thresholds depend on units/resolution)
        thr = torch.quantile(g[grad_n > 0], 0.96) if (grad_n > 0).any() else float("inf")
        hot = (g >= thr) & (grad_n > 0)
        clone = hot & (big < 0.15)
        split = hot & ~clone
        room = MAXN - len(means)
        if room <= 0:                              # at the blob cap: only prune
            clone[:] = False; split[:] = False
        newm = [means[clone]]
        if split.any():
            # new center = old center + a random offset inside the old blob's shape
            samp = torch.randn(int(split.sum()), 3, device=DEV) * torch.exp(log_s[split])
            newm.append(means[split] + (quat_to_rot(quats[split]) @ samp[:, :, None]).squeeze(-1))
        nm = torch.cat(newm)
        ns = torch.cat([log_s[clone], log_s[split] - math.log(1.6)])
        nq = torch.cat([quats[clone], quats[split]]); no = torch.cat([opac[clone], opac[split]])
        nc = torch.cat([col[clone], col[split]])
        if split.any():
            log_s[split] -= math.log(1.6)          # the original of a split blob shrinks too
        keep = torch.sigmoid(opac) > 0.01
        M_ = torch.cat([means[keep], nm]); S_ = torch.cat([log_s[keep], ns]); Q_ = torch.cat([quats[keep], nq])
        O_ = torch.cat([opac[keep], no]); C_ = torch.cat([col[keep], nc])
    means = M_.detach().requires_grad_(True); log_s = S_.detach().requires_grad_(True)
    quats = Q_.detach().requires_grad_(True); opac = O_.detach().requires_grad_(True)
    col = C_.detach().requires_grad_(True)
    opt = make_opt()
    grad_acc = torch.zeros(len(means), device=DEV); grad_n = torch.zeros(len(means), device=DEV)
    print(f"  densify: clone {int(clone.sum())} split {int(split.sum())} prune {int((~keep).sum())} -> {len(means)}", flush=True)

order = np.random.permutation(len(imgs))           # visit frames in a shuffled order
for it in range(1, ITERS + 1):
    d = imgs[order[it % len(order)]]
    if it % len(order) == 0:
        order = np.random.permutation(len(imgs))   # reshuffle after each full pass
    img, idx, mean2d, sel = render(d, want_grad2d=True)
    loss = (img - d["img"]).abs().mean()           # L1 loss: mean absolute pixel difference
    if SSIM_W > 0:                                 # optional: blend in structural similarity
        loss = (1 - SSIM_W) * loss + SSIM_W * (1 - ssim(img, d["img"]))
    opt.zero_grad()
    loss.backward()                                # compute gradients for every parameter
    opt.step()                                     # nudge every parameter
    with torch.no_grad():
        quats /= quats.norm(dim=1, keepdim=True)   # keep rotations valid (unit quaternions)
        if mean2d.grad is not None:
            gn = mean2d.grad.norm(dim=1)
            grad_acc[idx] += gn; grad_n[idx] += (gn > 0).float()   # running totals for densify()
    if it in DENSIFY_AT:
        densify()
    if it % 50 == 0:
        print(f"it {it} loss {loss.item():.4f} N {len(means)} {(time.time()-t0)/it:.2f}s/it", flush=True)
    if it % 300 == 0:
        save_preview(it)
        torch.save({"means": means, "log_s": log_s, "quats": quats, "opac": opac, "col": col, "sky": sky},
                   "out/ckpt.pt")

# ---------------------------------------------------------------- export .splat (three.js frame)
# The .splat file format (from antimatter15/splat) is 32 bytes per blob:
#   position 3 x float32, scale 3 x float32, color RGBA 4 x uint8, rotation 4 x uint8
with torch.no_grad():
    o = torch.sigmoid(opac)
    keep = o > 0.05                                 # drop nearly invisible blobs
    m = means[keep].cpu().numpy(); sc = torch.exp(log_s[keep]).cpu().numpy(); q = quats[keep].cpu().numpy()
    c = torch.sigmoid(col[keep]).cpu().numpy(); o = o[keep].cpu().numpy()
order = np.argsort(-(o * sc.prod(1)))               # most important (big + solid) first
# ENU -> three.js (x=E, y=U, z=-N): rotation Rx(-90deg)
# three.js uses y as up; our world uses z as up. Rotate positions and orientations to match.
Rm = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)
qr = np.array([math.cos(-math.pi / 4), math.sin(-math.pi / 4), 0, 0])   # quat of Rm (w,x,y,z)
def qmul(a, b):
    """Quaternion multiply: one quaternion a times many quaternions b (N x 4)."""
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b.T
    return np.stack([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2], 1)
buf = bytearray()
mt = (Rm @ m.T).T
qt = qmul(qr, q)
qt /= np.linalg.norm(qt, axis=1, keepdims=True)
for i in order:
    buf += np.asarray(mt[i], np.float32).tobytes() + np.asarray(sc[i], np.float32).tobytes()
    buf += bytes([int(c[i, 0]*255), int(c[i, 1]*255), int(c[i, 2]*255), int(o[i]*255)])
    buf += bytes(np.clip(qt[i] * 128 + 128, 0, 255).astype(np.uint8))   # -1..1 -> 0..255
open("out/scene.splat", "wb").write(buf)
json.dump({"sky": sky.detach().tolist(), "count": len(order),
           "align_median_m": (None if np.isnan(np.median(res)) else float(np.median(res))), "align_scale": float(s),
           "align_method": align.get("method"), "name": align.get("name"), "origin": align.get("origin"),
           "units": align.get("units", "m")}, open("out/scene_meta.json", "w"))
# occupancy for collision warnings: opaque gaussians above the lawn, 0.5 m cells (ENU indices)
# A cell is "solid" if any blob with opacity > 0.5 sits in it, between 0.4 m and 30 m high.
# Floaters (stray blobs in mid-air) count too, which is why this grid is noisy.
cell = 0.5
solid = (o > 0.5) & (m[:, 2] > 0.4) & (m[:, 2] < 30)
cells = sorted({tuple(int(v) for v in np.floor(p / cell)) for p in m[solid]})
json.dump({"cell": cell, "cells": cells}, open("out/occupancy.json", "w"))
print("occupied cells:", len(cells))
print(f"exported {len(order)} gaussians, {len(buf)/1e6:.1f} MB, total {time.time()-t0:.0f}s")
