"""Fly a mission in a Twinfield scene with MuJoCo-driven objects and check what the camera sees.

Headless, command line only. The drone flies with the existing kinematic model (hackio_sim),
the objects move in MuJoCo, and a geometric camera model decides at each camera frame whether
each object was detectable. Nothing is rendered; this is the step before putting it in the engine.

Examples (run from the repo root):
  python splat/dynamics/run.py --scene tuttle-park --mission lawnmower --height 8 --speed 3
  python splat/dynamics/run.py --mission orbit --orbit-radius 10 --height 6 --cam-yaw-offset 90
  python splat/dynamics/run.py --start-lat 40.00788 --start-lon -83.01778 \\
      --scenario splat/dynamics/scenarios/deer_crossing.json --out runs/deer1

Outputs in --out: summary.json, detections.csv, trajectory.csv, topdown.png (if matplotlib).
"""
import argparse
import csv
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "sim"))
sys.path.insert(0, HERE)
from hackio_sim import Sim  # noqa: E402
import missions  # noqa: E402
import scenario as scen  # noqa: E402
from camera import Camera  # noqa: E402
from world import World  # noqa: E402

DEFAULT_SCENARIO = {"objects": [
    {"id": "deer1", "kind": "deer", "spawn": {"t": 10.0, "pos": [-8, 9]},
     "motion": {"type": "linear", "speed": 1.2, "heading_deg": 90}}]}


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_argument_group("scene and start")
    g.add_argument("--scene", default="tuttle-park", help="folder in scenes/ or a path")
    g.add_argument("--start-lat", type=float); g.add_argument("--start-lon", type=float)
    g.add_argument("--start-x", type=float, default=0.0); g.add_argument("--start-y", type=float, default=0.0)
    g = ap.add_argument_group("mission")
    g.add_argument("--mission", choices=["lawnmower", "orbit", "square"], default="lawnmower")
    g.add_argument("--height", type=float, default=8.0, help="m above takeoff")
    g.add_argument("--speed", type=float, default=3.0, help="m/s")
    g.add_argument("--area", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   default=[-4, 0, 10, 18], help="lawnmower/square box in ENU m around the start")
    g.add_argument("--line-angle", type=float, help="lawnmower line direction, deg from north")
    g.add_argument("--side-overlap", type=float, default=0.7)
    g.add_argument("--orbit-center", type=float, nargs=2, default=[3, 9])
    g.add_argument("--orbit-radius", type=float, default=8.0)
    g = ap.add_argument_group("camera")
    g.add_argument("--gimbal-pitch", type=float, help="deg, 0 level, -90 down (default: mission's own)")
    g.add_argument("--cam-yaw-offset", type=float, default=0.0, help="deg added to drone heading")
    g.add_argument("--hfov", type=float, default=missions.ANAFI_HFOV)
    g.add_argument("--vfov", type=float, default=missions.ANAFI_VFOV)
    g.add_argument("--fps", type=float, default=10.0, help="camera frames checked per second")
    g.add_argument("--min-pixels", type=float, default=12.0)
    g.add_argument("--max-range", type=float, default=60.0)
    g = ap.add_argument_group("objects and output")
    g.add_argument("--scenario", help="scenario JSON (default: one deer crossing the area)")
    g.add_argument("--ignore-below", type=float, default=0.5,
                   help="m; occupied cells below this are treated as lawn noise, not obstacles")
    g.add_argument("--no-occlusion", action="store_true", help="ignore the occupancy grid for line of sight")
    g.add_argument("--out", default="runs/latest")
    g.add_argument("--no-plot", action="store_true")
    g = ap.add_argument_group("rendering (optional, uses the splat + GPU)")
    g.add_argument("--render", action="store_true",
                   help="render the drone camera view of the splat at each camera frame, objects inserted as Gaussians")
    g.add_argument("--render-work", help="scene work folder with out/ckpt.pt (default: scenes/<scene>/work)")
    g.add_argument("--render-every", type=int, default=1, help="render every Nth camera frame")
    g.add_argument("--device", help="cuda or cpu for rendering (default: cuda if available)")
    g.add_argument("--no-video", action="store_true", help="keep frames, skip making mp4")
    return ap.parse_args(argv)


def build_plan(a, start):
    sx, sy = start
    x0, y0, x1, y1 = a.area
    box = [(sx + x0, sy + y0), (sx + x1, sy + y0), (sx + x1, sy + y1), (sx + x0, sy + y1)]
    if a.mission == "lawnmower":
        plan = missions.lawnmower(box, a.height, side_overlap=a.side_overlap, angle_deg=a.line_angle,
                                  speed=a.speed)
    elif a.mission == "orbit":
        c = (sx + a.orbit_center[0], sy + a.orbit_center[1])
        plan = missions.orbit(c, a.orbit_radius, a.height, speed=a.speed)
    else:
        plan = {"type": "square", "waypoints": [(p[0], p[1], a.height) for p in box + box[:1]],
                "height_m": a.height, "speed_mps": a.speed, "gimbal_pitch_deg": -30.0}
    if a.gimbal_pitch is not None:
        plan["gimbal_pitch_deg"] = a.gimbal_pitch
    return plan


def fly_square(sim, plan):
    sim.takeoff(plan["height_m"])
    res = sim.fly_path(plan["waypoints"], speed=plan["speed_mps"])
    sim.land()
    return res


def run(a):
    T = {}
    t = time.perf_counter()
    sim = Sim(a.scene)
    origin = sim.meta.get("origin")
    if a.start_lat is not None and a.start_lon is not None:
        if not origin:
            sys.exit("--start-lat/--start-lon need a scene with a GPS origin")
        start = missions.ll_to_enu(a.start_lat, a.start_lon, origin)
    else:
        start = (a.start_x, a.start_y)
    sim.reset(*start)
    objects = scen.load(a.scenario or DEFAULT_SCENARIO, origin)
    T["load_scene_s"] = time.perf_counter() - t

    t = time.perf_counter()
    plan = build_plan(a, start)
    T["plan_mission_s"] = time.perf_counter() - t

    t = time.perf_counter()
    res = fly_square(sim, plan) if plan["type"] == "square" else missions.fly(sim, plan)
    T["fly_drone_s"] = time.perf_counter() - t

    t = time.perf_counter()
    world = World(objects, sim.occ, sim.cell, ignore_below_m=a.ignore_below)
    T["build_physics_s"] = time.perf_counter() - t

    cam = Camera(a.hfov, a.vfov, min_pixels=a.min_pixels, max_range_m=a.max_range,
                 yaw_offset_deg=a.cam_yaw_offset)
    occ = None if a.no_occlusion else sim.occ
    pitch = plan["gimbal_pitch_deg"]
    every = max(1, int(round(1.0 / (a.fps * sim.dt))))
    rcam, t_render, n_render = None, 0.0, 0
    if a.render:
        from render_cam import SplatCamera
        from PIL import Image
        work = a.render_work or os.path.join(os.path.dirname(os.path.dirname(HERE)), "scenes", a.scene, "work")
        t0 = time.perf_counter()
        rcam = SplatCamera(work, device=a.device, yaw_offset_deg=a.cam_yaw_offset)
        T["load_renderer_s"] = time.perf_counter() - t0
        os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    frame_i = 0
    det_rows, traj_rows = [], []
    t_phys = t_cam = 0.0
    for k, r in enumerate(sim.log):
        if k % every:
            continue
        tt, x, y, z, yaw = r[0], r[1], r[2], r[3], r[9]
        t0 = time.perf_counter(); world.step_to(tt); t_phys += time.perf_counter() - t0
        poses = world.poses()
        t0 = time.perf_counter()
        for oid, o in poses.items():
            if not o["alive"]:
                continue
            d = cam.check(o, (x, y, z), yaw, pitch, occ, sim.cell)
            det_rows.append({"t": tt, "object": oid, "drone_x": x, "drone_y": y, "drone_z": z, "drone_yaw": yaw,
                             "obj_x": round(o["x"], 3), "obj_y": round(o["y"], 3), **d})
            traj_rows.append((tt, oid, round(o["x"], 3), round(o["y"], 3), round(o["z"], 3)))
        t_cam += time.perf_counter() - t0
        if rcam is not None and frame_i % a.render_every == 0:
            img, dt = rcam.render((x, y, z), yaw, pitch, list(poses.values()))
            t_render += dt; n_render += 1
            Image.fromarray(img).save(os.path.join(a.out, "frames", f"f_{n_render:05d}.jpg"), quality=90)
        frame_i += 1
    T["physics_s"], T["detection_s"] = t_phys, t_cam
    if rcam is not None:
        T["render_s"] = t_render
        T["render_frames"] = n_render
        T["render_per_frame_s"] = t_render / max(1, n_render)
        if not a.no_video:
            import shutil, subprocess
            ff = shutil.which("ffmpeg")
            if ff:
                t0 = time.perf_counter()
                subprocess.run([ff, "-v", "error", "-y", "-framerate", str(a.fps / a.render_every),
                                "-i", os.path.join(a.out, "frames", "f_%05d.jpg"), "-c:v", "libx264",
                                "-pix_fmt", "yuv420p", os.path.join(a.out, "camera.mp4")], check=False)
                T["video_s"] = time.perf_counter() - t0

    t = time.perf_counter()
    os.makedirs(a.out, exist_ok=True)
    per_obj = {}
    for o in objects:
        rows = [d for d in det_rows if d["object"] == o["id"]]
        hits = [d for d in rows if d["detected"]]
        reasons = {}
        for d in rows:
            reasons[d["reason"]] = reasons.get(d["reason"], 0) + 1
        per_obj[o["id"]] = {
            "kind": o["kind"], "frames_alive": len(rows), "frames_detected": len(hits),
            "detected_pct": round(100 * len(hits) / max(1, len(rows)), 1),
            "first_detect_t": hits[0]["t"] if hits else None,
            "time_to_first_detect_s": round(hits[0]["t"] - o["t_spawn"], 2) if hits else None,
            "closest_range_m": min((d["range_m"] for d in rows), default=None),
            "max_pixels": max((d["pixels"] for d in rows), default=0), "reasons": reasons,
            "blocked_by_obstacle_t": world.poses()[o["id"]]["blocked_t"]}
    summary = {"scene": a.scene, "origin": origin, "start_enu": [round(v, 2) for v in start],
               "start_latlon": missions.enu_to_ll(*start, origin) if origin else None,
               "mission": {k: plan[k] for k in plan if k not in ("waypoints", "yaws_deg", "polygon")},
               "camera": {"hfov": a.hfov, "vfov": a.vfov, "gimbal_pitch_deg": pitch,
                          "yaw_offset_deg": a.cam_yaw_offset, "fps": a.fps, "min_pixels": a.min_pixels,
                          "max_range_m": a.max_range, "occlusion": not a.no_occlusion},
               "flight": {**{k: v for k, v in res.items() if not isinstance(v, (list, dict))},
                          "sim_time_s": round(sim.t, 2)},
               "physics_boxes": len(world.boxes), "objects": per_obj}
    with open(os.path.join(a.out, "detections.csv"), "w", newline="") as f:
        if det_rows:
            w = csv.DictWriter(f, fieldnames=list(det_rows[0])); w.writeheader(); w.writerows(det_rows)
    with open(os.path.join(a.out, "trajectory.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["t", "object", "x", "y", "z"]); w.writerows(traj_rows)
    sim.save_log(os.path.join(a.out, "drone_log.csv"))
    if not a.no_plot:
        _plot(a.out, sim, plan, det_rows, objects)
    T["write_outputs_s"] = time.perf_counter() - t
    T["total_s"] = sum(v for k, v in T.items() if k.endswith("_s") and k != "render_per_frame_s")
    summary["timing_s"] = {k: round(v, 4) for k, v in T.items()}
    summary["render"] = ({"device": str(rcam.dev), "size": [rcam.W, rcam.H], "frames": n_render}
                         if rcam is not None else None)
    summary["realtime_factor"] = round(sim.t / max(T["total_s"], 1e-9), 1)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    return summary


def _plot(out, sim, plan, det_rows, objects):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(9, 8), dpi=110)
    if sim.occ:
        ax.scatter([c[0] * sim.cell for c in sim.occ], [c[1] * sim.cell for c in sim.occ], s=1, c="#9aa3ad",
                   alpha=.25, label="occupied cells")
    ax.plot([r[1] for r in sim.log], [r[2] for r in sim.log], color="#2f6f8f", lw=1.5, label="drone")
    for o in objects:
        rows = [d for d in det_rows if d["object"] == o["id"]]
        ax.plot([d["obj_x"] for d in rows], [d["obj_y"] for d in rows], color="#1d2430", lw=1, ls="--")
        hits = [d for d in rows if d["detected"]]
        ax.scatter([d["obj_x"] for d in hits], [d["obj_y"] for d in hits], s=14, color="#e07a1f",
                   zorder=3, label=f"{o['id']} detected")
        if rows:
            ax.annotate(o["id"], (rows[0]["obj_x"], rows[0]["obj_y"]))
    ax.set_aspect("equal"); ax.set_xlabel("east (m)"); ax.set_ylabel("north (m)")
    ax.set_title(f"{plan['type']} at {plan['height_m']} m, gimbal {plan['gimbal_pitch_deg']} deg")
    ax.legend(fontsize=8, loc="upper right")
    xs = [r[1] for r in sim.log] + [d["obj_x"] for d in det_rows]
    ys = [r[2] for r in sim.log] + [d["obj_y"] for d in det_rows]
    ax.set_xlim(min(xs) - 8, max(xs) + 8); ax.set_ylim(min(ys) - 8, max(ys) + 8)
    plt.tight_layout(); plt.savefig(os.path.join(out, "topdown.png")); plt.close(fig)


if __name__ == "__main__":
    s = run(parse())
    for oid, o in s["objects"].items():
        print(f"{oid}: detected in {o['frames_detected']}/{o['frames_alive']} frames ({o['detected_pct']}%), "
              f"first after {o['time_to_first_detect_s']} s, closest {o['closest_range_m']} m, reasons {o['reasons']}"
              + (f", blocked at t={o['blocked_by_obstacle_t']} s" if o['blocked_by_obstacle_t'] else ""))
    print("timing:", s["timing_s"], "| realtime x", s["realtime_factor"])
