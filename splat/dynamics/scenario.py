"""Load and check a dynamic-object scenario file.

A scenario says which objects appear, where, when and how they move. Positions can be given in
ENU meters ("pos": [x, y, z]) or GPS ("lat", "lon"); GPS is converted with the scene's origin.

    {
      "objects": [
        {"id": "deer1", "kind": "deer",
         "size": {"radius": 0.35, "height": 1.2},
         "spawn": {"t": 5.0, "lat": 40.19071, "lon": -83.05405},
         "motion": {"type": "linear", "speed": 1.2, "heading_deg": 90}}
      ]
    }

Motion types: "static", "linear" (constant speed and compass heading), "waypoints"
(list of [x, y] or {"lat", "lon"} visited in order at "speed"). "kind" is a label for the frontend;
physics only uses "size".
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sim"))
import missions  # noqa: E402

KIND_SIZES = {"deer": (0.35, 1.2), "person": (0.25, 1.75), "dog": (0.2, 0.6), "car": (0.9, 1.5)}
MOTION_TYPES = ("static", "linear", "waypoints")


def _xy(spec, origin):
    if "pos" in spec:
        return float(spec["pos"][0]), float(spec["pos"][1])
    if "lat" in spec and "lon" in spec:
        if not origin:
            raise ValueError("lat/lon given but the scene has no GPS origin in scene_meta.json")
        return missions.ll_to_enu(spec["lat"], spec["lon"], origin)
    if isinstance(spec, (list, tuple)):
        return float(spec[0]), float(spec[1])
    raise ValueError(f"position needs 'pos' or 'lat'/'lon': {spec}")


def load(path_or_dict, origin=None):
    """Return a list of normalized objects with ENU positions. origin: scene_meta["origin"]."""
    raw = path_or_dict if isinstance(path_or_dict, dict) else json.load(open(path_or_dict))
    objs, seen = [], set()
    for i, o in enumerate(raw.get("objects", [])):
        oid = o.get("id", f"obj{i}")
        if oid in seen:
            raise ValueError(f"duplicate object id {oid}")
        seen.add(oid)
        kind = o.get("kind", "deer")
        r_def, h_def = KIND_SIZES.get(kind, KIND_SIZES["deer"])
        size = o.get("size", {})
        spawn = o.get("spawn", {})
        x, y = _xy(spawn, origin) if spawn else (0.0, 0.0)
        m = dict(o.get("motion", {"type": "static"}))
        if m.get("type", "static") not in MOTION_TYPES:
            raise ValueError(f"{oid}: motion type must be one of {MOTION_TYPES}")
        m.setdefault("type", "static")
        m["speed"] = float(m.get("speed", 0.0))
        if m["type"] == "waypoints":
            m["points"] = [_xy(p, origin) for p in m.get("points", [])]
            if not m["points"]:
                raise ValueError(f"{oid}: waypoints motion needs 'points'")
        objs.append({"id": oid, "kind": kind, "radius": float(size.get("radius", r_def)),
                     "height": float(size.get("height", h_def)), "t_spawn": float(spawn.get("t", 0.0)),
                     "t_despawn": float(o.get("despawn_t", 1e9)), "x0": x, "y0": y,
                     "heading0": float(spawn.get("heading_deg", m.get("heading_deg", 0.0))), "motion": m})
    return objs
