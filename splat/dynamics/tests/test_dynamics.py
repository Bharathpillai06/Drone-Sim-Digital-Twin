"""pytest splat/dynamics/tests  -- checks for the scenario loader, MuJoCo world and camera model."""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import scenario  # noqa: E402
from camera import Camera  # noqa: E402
from world import World, _box_runs  # noqa: E402

ORIGIN = {"lat": 40.0, "lon": -83.0}


def _obj(**kw):
    o = {"id": "a", "kind": "deer", "spawn": {"t": 0.0, "pos": [0, 0]},
         "motion": {"type": "linear", "speed": 1.0, "heading_deg": 90}}
    o.update(kw)
    return scenario.load({"objects": [o]}, ORIGIN)


def test_latlon_spawn_converts_to_enu():
    objs = _obj(spawn={"t": 0, "lat": 40.0, "lon": -83.0})
    assert abs(objs[0]["x0"]) < 1e-6 and abs(objs[0]["y0"]) < 1e-6


def test_linear_motion_speed_and_heading():
    w = World(_obj())
    w.step_to(5.0)
    p = w.poses()["a"]
    assert abs(p["x"] - 5.0) < 0.15 and abs(p["y"]) < 0.05      # 1 m/s east for 5 s
    assert abs(p["z"]) < 0.05                                    # stays on the ground


def test_spawn_time_respected():
    w = World(_obj(spawn={"t": 3.0, "pos": [2, 2]}))
    w.step_to(1.0)
    assert not w.poses()["a"]["alive"]
    w.step_to(3.5)
    p = w.poses()["a"]
    assert p["alive"] and math.hypot(p["x"] - 2.5, p["y"] - 2) < 0.2


def test_obstacle_blocks_object():
    occ = {(4, y, z) for y in range(-2, 3) for z in range(1, 4)}  # wall at x = 2.0-2.5 m, 0.5-2 m tall
    w = World(_obj(), occ, 0.5)
    w.step_to(6.0)
    p = w.poses()["a"]
    assert p["x"] < 2.0 and p["blocked_t"] is not None


def test_waypoints_visited_in_order():
    objs = _obj(motion={"type": "waypoints", "speed": 2.0, "points": [[0, 4], [4, 4]]})
    w = World(objs)
    w.step_to(6.0)
    p = w.poses()["a"]
    assert math.hypot(p["x"] - 4, p["y"] - 4) < 0.4


def test_box_runs_merge_along_x():
    boxes = _box_runs({(0, 0, 1), (1, 0, 1), (2, 0, 1)}, 0.5, 6, 1)
    assert len(boxes) == 1 and abs(boxes[0][3] - 0.75) < 1e-9


def test_camera_sees_object_below_when_pointing_down():
    cam = Camera()
    o = {"x": 0, "y": 0, "z": 0, "height": 1.2, "radius": 0.35}
    d = cam.check(o, (0, 0, 10), 0.0, -90.0)
    assert d["detected"] and abs(d["u"] - 640) < 2


def test_camera_misses_object_behind():
    cam = Camera()
    o = {"x": 0, "y": -20, "z": 0, "height": 1.2, "radius": 0.35}
    d = cam.check(o, (0, 0, 5), 0.0, -20.0)                      # facing north, object south
    assert not d["detected"] and d["reason"] in ("behind_camera", "outside_fov")


def test_camera_yaw_offset_turns_right():
    o = {"x": 15, "y": 0, "z": 0, "height": 1.2, "radius": 0.35}  # due east
    assert not Camera().check(o, (0, 0, 3), 0.0, -10.0)["detected"]
    assert Camera(yaw_offset_deg=90).check(o, (0, 0, 3), 0.0, -10.0)["detected"]


def test_camera_occlusion():
    cam = Camera()
    o = {"x": 0, "y": 10, "z": 0, "height": 1.2, "radius": 0.35}
    wall = {(x, 10, z) for x in range(-4, 4) for z in range(0, 8)}   # y = 5-5.5 m
    assert cam.check(o, (0, 0, 2), 0.0, -5.0)["detected"]
    assert cam.check(o, (0, 0, 2), 0.0, -5.0, wall, 0.5)["reason"] == "occluded"


def test_too_small_when_far():
    cam = Camera(min_pixels=40)
    o = {"x": 0, "y": 55, "z": 0, "height": 0.6, "radius": 0.2}
    assert cam.check(o, (0, 0, 2), 0.0, 0.0)["reason"] == "too_small"
