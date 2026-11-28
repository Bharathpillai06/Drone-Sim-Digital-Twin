"""MuJoCo physics backend for dynamic objects in a Twinfield scene.

Builds a MuJoCo model from the scene: a ground plane at z=0, the low part of the occupancy grid as
static boxes (what an animal can bump into), and one body per scenario object. Each object rides on
x/y slide joints driven by velocity actuators and a z slide under gravity, so it keeps to the ground,
follows its commanded velocity, and stops against obstacles instead of passing through them.

Frame: ENU meters, same as the splat and hackio_sim. Yaw is a compass heading (deg from north).
"""
import math

import mujoco
import numpy as np

D2R = math.pi / 180


def _box_runs(cells, cell, zmax_cells, zmin_cells=0):
    """Merge occupied cells into runs along x to cut the geom count. Returns (cx, cy, cz, hx, hy, hz)."""
    low = sorted(c for c in cells if zmin_cells <= c[2] <= zmax_cells)
    boxes, i = [], 0
    while i < len(low):
        x0, y, z = low[i]
        x1 = x0
        while i + 1 < len(low) and low[i + 1] == (x1 + 1, y, z):
            i += 1; x1 += 1
        n = x1 - x0 + 1
        boxes.append(((x0 + n / 2) * cell, (y + 0.5) * cell, (z + 0.5) * cell, n * cell / 2, cell / 2, cell / 2))
        i += 1
    return boxes


class World:
    """Physics for the scenario objects. step_to(t) advances time; poses() reads them out."""

    def __init__(self, objects, occ=(), cell=0.5, obstacle_height_m=3.0, ignore_below_m=0.5, timestep=0.005):
        """ignore_below_m: occupied cells entirely below this height are skipped. In splat scenes the
        lowest layer is mostly lawn floaters, not real obstacles."""
        self.objects = objects
        self.timestep = timestep
        self.boxes = _box_runs(occ, cell, int(obstacle_height_m / cell), int(round(ignore_below_m / cell))) if occ else []
        xml = self._mjcf()
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.t = 0.0
        self._idx = {}
        for o in objects:
            jx = self.model.joint(f"{o['id']}_x"); jy = self.model.joint(f"{o['id']}_y")
            jz = self.model.joint(f"{o['id']}_z")
            self._idx[o["id"]] = dict(qx=jx.qposadr[0], qy=jy.qposadr[0], qz=jz.qposadr[0],
                                      vx=jx.dofadr[0], vy=jy.dofadr[0],
                                      ax=self.model.actuator(f"{o['id']}_vx").id,
                                      ay=self.model.actuator(f"{o['id']}_vy").id)
            o["_wp"] = 0
            o["_blocked_t"] = None
            o["_heading"] = o["heading0"]
        self._park_all()

    def _mjcf(self):
        geoms = "\n".join(
            f'<geom type="box" pos="{b[0]:.3f} {b[1]:.3f} {b[2]:.3f}" size="{b[3]:.3f} {b[4]:.3f} {b[5]:.3f}" '
            f'contype="1" conaffinity="1" rgba=".4 .5 .3 1"/>' for b in self.boxes)
        bodies, acts = [], []
        for o in self.objects:
            r, h = o["radius"], o["height"]
            half = max(0.0, h / 2 - r)
            bodies.append(f'''
    <body name="{o["id"]}" pos="0 0 0">
      <joint name="{o["id"]}_x" type="slide" axis="1 0 0" damping="0"/>
      <joint name="{o["id"]}_y" type="slide" axis="0 1 0" damping="0"/>
      <joint name="{o["id"]}_z" type="slide" axis="0 0 1" damping="5"/>
      <geom type="capsule" fromto="0 0 {r:.3f} 0 0 {r + 2 * half:.3f}" size="{r:.3f}" mass="60"
            friction="0.0 0.005 0.0001" contype="1" conaffinity="1"/>
    </body>''')
            acts.append(f'<velocity name="{o["id"]}_vx" joint="{o["id"]}_x" kv="2000"/>'
                        f'<velocity name="{o["id"]}_vy" joint="{o["id"]}_y" kv="2000"/>')
        return f'''<mujoco model="twinfield">
  <option timestep="{self.timestep}" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="ground" type="plane" size="500 500 0.1" friction="0.001 0.001 0.0001" contype="1" conaffinity="1"/>
    {geoms}
    {"".join(bodies)}
  </worldbody>
  <actuator>{"".join(acts)}</actuator>
</mujoco>'''

    # ------------------------------------------------------------------ control
    def _alive(self, o):
        return o["t_spawn"] <= self.t < o["t_despawn"]

    def _park_all(self):
        """Objects not spawned yet sit far away underground so they touch nothing."""
        for k, o in enumerate(self.objects):
            ix = self._idx[o["id"]]
            self.data.qpos[ix["qx"]] = 1e4 + 10 * k
            self.data.qpos[ix["qy"]] = 1e4
            self.data.qpos[ix["qz"]] = 0.0
            o["_spawned"] = False

    def _command(self, o):
        """Desired (vE, vN) for an object's motion type, and its heading."""
        m, ix = o["motion"], self._idx[o["id"]]
        if m["type"] == "linear":
            h = m.get("heading_deg", o["heading0"]) * D2R
            return m["speed"] * math.sin(h), m["speed"] * math.cos(h)
        if m["type"] == "waypoints" and o["_wp"] < len(m["points"]):
            x, y = self.data.qpos[ix["qx"]], self.data.qpos[ix["qy"]]
            tx, ty = m["points"][o["_wp"]]
            d = math.hypot(tx - x, ty - y)
            if d < 0.3:
                o["_wp"] += 1
                return self._command(o)
            return m["speed"] * (tx - x) / d, m["speed"] * (ty - y) / d
        return 0.0, 0.0

    def step_to(self, t):
        """Advance physics to time t (seconds since mission start)."""
        while self.t + 1e-9 < t:
            for o in self.objects:
                ix = self._idx[o["id"]]
                if self._alive(o) and not o["_spawned"]:
                    self.data.qpos[ix["qx"]], self.data.qpos[ix["qy"]] = o["x0"], o["y0"]
                    self.data.qpos[ix["qz"]] = 0.0
                    self.data.qvel[ix["vx"]] = self.data.qvel[ix["vy"]] = 0.0
                    o["_spawned"] = True
                vx, vy = self._command(o) if self._alive(o) else (0.0, 0.0)
                if abs(vx) + abs(vy) > 1e-6:
                    o["_heading"] = math.degrees(math.atan2(vx, vy)) % 360
                self.data.ctrl[ix["ax"]], self.data.ctrl[ix["ay"]] = vx, vy
            mujoco.mj_step(self.model, self.data)
            self.t += self.timestep
            for o in self.objects:
                ix = self._idx[o["id"]]
                want = math.hypot(self.data.ctrl[ix["ax"]], self.data.ctrl[ix["ay"]])
                got = math.hypot(self.data.qvel[ix["vx"]], self.data.qvel[ix["vy"]])
                if o["_blocked_t"] is None and self._alive(o) and self.t - o["t_spawn"] > 1.0 and want > 0.2 \
                        and got < 0.25 * want:
                    o["_blocked_t"] = round(self.t, 2)

    def poses(self):
        """{id: {"x","y","z","yaw_deg","alive","height","radius"}} at the current time."""
        out = {}
        for o in self.objects:
            ix = self._idx[o["id"]]
            out[o["id"]] = {"x": float(self.data.qpos[ix["qx"]]), "y": float(self.data.qpos[ix["qy"]]),
                            "z": float(self.data.qpos[ix["qz"]]), "yaw_deg": o["_heading"],
                            "alive": self._alive(o) and o["_spawned"],
                            "height": o["height"], "radius": o["radius"], "kind": o["kind"],
                            "blocked_t": o["_blocked_t"]}
        return out
