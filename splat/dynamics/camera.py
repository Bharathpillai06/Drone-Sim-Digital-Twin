"""Can the drone's camera see an object? A geometric detection model.

An object counts as detected at a time step when all of these hold:
  1. it is inside the camera's field of view (ANAFI 69 x 42.3 deg by default),
  2. it is within max_range_m,
  3. its image is at least min_pixels tall (a stand-in for "big enough for a detector to fire"),
  4. the line from the camera to it is not blocked by the scene's occupancy grid.

This does not run a neural network. It answers "was the object in a position where a detector
could have seen it", which is the upper bound on what any real detector would get.

Camera frame: x right, y down, z forward (OpenCV). The camera hangs from the drone with a gimbal:
heading = drone yaw + yaw_offset_deg, tilt = gimbal_pitch_deg (0 = level, -90 = straight down).
"""
import math

D2R = math.pi / 180


class Camera:
    def __init__(self, hfov_deg=69.0, vfov_deg=42.3, width_px=1280, height_px=720,
                 max_range_m=60.0, min_pixels=12, yaw_offset_deg=0.0):
        self.hfov, self.vfov = hfov_deg, vfov_deg
        self.W, self.H = width_px, height_px
        self.fx = (width_px / 2) / math.tan(hfov_deg / 2 * D2R)
        self.fy = (height_px / 2) / math.tan(vfov_deg / 2 * D2R)
        self.max_range = max_range_m
        self.min_pixels = min_pixels
        self.yaw_offset = yaw_offset_deg

    def to_cam(self, p, cam_pos, yaw_deg, pitch_deg):
        """ENU point -> camera frame (x right, y down, z forward)."""
        dx, dy, dz = p[0] - cam_pos[0], p[1] - cam_pos[1], p[2] - cam_pos[2]
        h = (yaw_deg + self.yaw_offset) * D2R
        fwd_h = (math.sin(h), math.cos(h))           # level forward (E, N)
        right = (math.cos(h), -math.sin(h))
        xr = dx * right[0] + dy * right[1]
        xf = dx * fwd_h[0] + dy * fwd_h[1]
        t = pitch_deg * D2R                          # negative = looking down
        zc = xf * math.cos(t) + dz * math.sin(t)
        yc = xf * math.sin(t) - dz * math.cos(t)
        return xr, yc, zc

    def project(self, p, cam_pos, yaw_deg, pitch_deg):
        xc, yc, zc = self.to_cam(p, cam_pos, yaw_deg, pitch_deg)
        if zc <= 0.05:
            return None
        return self.W / 2 + self.fx * xc / zc, self.H / 2 + self.fy * yc / zc, zc

    def check(self, obj, cam_pos, yaw_deg, pitch_deg, occ=None, cell=0.5):
        """Return a dict: detected, reason, range_m, pixels, u, v."""
        base = (obj["x"], obj["y"], obj["z"])
        top = (obj["x"], obj["y"], obj["z"] + obj["height"])
        mid = (obj["x"], obj["y"], obj["z"] + obj["height"] / 2)
        rng = math.dist(cam_pos, mid)
        res = {"detected": False, "range_m": round(rng, 2), "pixels": 0.0, "u": None, "v": None}
        if rng > self.max_range:
            res["reason"] = "out_of_range"; return res
        pm, pb, pt = (self.project(q, cam_pos, yaw_deg, pitch_deg) for q in (mid, base, top))
        if pm is None:
            res["reason"] = "behind_camera"; return res
        u, v, _ = pm
        res["u"], res["v"] = round(u, 1), round(v, 1)
        if not (0 <= u < self.W and 0 <= v < self.H):
            res["reason"] = "outside_fov"; return res
        # apparent size: vertical extent of the body, or its width if seen from above
        tall = abs(pb[1] - pt[1]) if pb and pt else 0.0
        wide = 2 * obj["radius"] * self.fx / max(pm[2], 1e-6)
        res["pixels"] = round(max(tall, wide), 1)
        if res["pixels"] < self.min_pixels:
            res["reason"] = "too_small"; return res
        if occ and self._blocked(cam_pos, mid, occ, cell, obj):
            res["reason"] = "occluded"; return res
        res["detected"], res["reason"] = True, "visible"
        return res

    @staticmethod
    def _blocked(a, b, occ, cell, obj, step=0.25):
        """Ray-march through the occupancy grid, ignoring cells around the object itself."""
        n = max(1, int(math.dist(a, b) / step))
        skip = obj["radius"] + cell
        for i in range(1, n):
            q = [a[j] + (b[j] - a[j]) * i / n for j in range(3)]
            if math.hypot(q[0] - b[0], q[1] - b[1]) < skip:
                continue
            if tuple(int(math.floor(v / cell)) for v in q) in occ:
                return True
        return False
