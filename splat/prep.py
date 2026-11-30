"""Match each extracted frame to its telemetry row, compute local ENU, and write
COLMAP pair list + per-image telemetry. Frames are named <video>_<second>.jpg (1 fps)."""
# ============================================================================================
# LEGACY SCRIPT (first tuttle-park scene, Oct 2026). build_scene.py does all of this now for
# any video. Kept because it shows the idea in its simplest form.
#
# What it does, in plain words:
#   1. Looks at every frame image we pulled out of the two ANAFI videos.
#   2. For each frame, finds the telemetry row (GPS, altitude, camera angle) recorded at the
#      same moment in the video.
#   3. Turns GPS lat/lon into local meters (east, north, up) around the first GPS fix.
#   4. Decides which pairs of frames COLMAP should try to match (frames close in time, or
#      close in space and facing a similar way). Fewer pairs = much faster COLMAP.
#   5. Writes pairs.txt (for COLMAP) and telemetry.json (for later steps).
#
# Inputs : splatprep/images/*.jpg, P2150215_meta.csv, P2160216_meta.csv (from mp4meta.py)
# Outputs: pairs.txt, telemetry.json
# ============================================================================================
import csv, glob, json, math, os

EARTH_R = 6378137.0   # Earth radius in meters (WGS84 equator). Used to turn degrees into meters.

# All frame file names, sorted so the order is stable. Example name: "P2150215_12.jpg"
imgs = sorted(os.path.basename(p) for p in glob.glob("splatprep/images/*.jpg"))

# Telemetry for each of the two videos, read from the CSVs mp4meta.py wrote.
# Each CSV row is one telemetry sample: time in video, lat, lon, altitude, camera angles...
meta = {v: list(csv.DictReader(open(f"{v}_meta.csv"))) for v in ("P2150215", "P2160216")}

# The origin of our local coordinate system = the first GPS fix of the first video.
lat0 = float(meta["P2150215"][0]["lat"]); lon0 = float(meta["P2150215"][0]["lon"])
# Ground height = drone altitude minus its measured distance to the ground at that moment.
alt0 = float(meta["P2150215"][0]["alt_m"]) - float(meta["P2150215"][0]["ground_distance_m"])

# ---------------------------------------------------------------- per-frame telemetry
tele = {}
for name in imgs:
    v, sec = name[:-4].split("_")      # "P2150215_12.jpg" -> video "P2150215", second "12"
    t = int(sec)
    rows = meta[v]
    # Pick the telemetry row whose video time is closest to this frame's time.
    r = min(rows, key=lambda x: abs(float(x["t_video_s"]) - t))
    la, lo = float(r["lat"]), float(r["lon"])
    # Lat/lon -> meters. East shrinks with cos(latitude) because longitude lines get closer
    # together away from the equator. Fine for small areas (a park).
    e = math.radians(lo - lon0) * EARTH_R * math.cos(math.radians(lat0))
    n = math.radians(la - lat0) * EARTH_R
    u = float(r["alt_m"]) - alt0          # height above the ground at the origin
    tele[name] = {"video": v, "t": float(r["t_video_s"]), "enu": [e, n, u],
                  "ground_distance": float(r["ground_distance_m"]),
                  # camera orientation as a quaternion (w, x, y, z) and as yaw/pitch angles
                  "cam_q": [float(r[k]) for k in ("cam_qw", "cam_qx", "cam_qy", "cam_qz")],
                  "cam_yaw": float(r["cam_yaw_deg"]), "cam_pitch": float(r["cam_pitch_deg"]),
                  "state": r["state"]}

# ---------------------------------------------------------------- which frames to match
# COLMAP finds the camera positions by matching features between pairs of images. Trying
# every pair is slow (n^2), so we only list pairs that probably overlap.
pairs = set()
for i, a in enumerate(imgs):
    for b in imgs[i + 1:]:
        ta, tb = tele[a], tele[b]
        same = ta["video"] == tb["video"]
        # Rule 1: same video and within 6 seconds of each other -> they see similar things.
        if same and abs(ta["t"] - tb["t"]) <= 6:
            pairs.add((a, b)); continue
        # Rule 2: within 6 m of each other AND camera pointing within 45 deg -> likely overlap.
        d = math.dist(ta["enu"][:2], tb["enu"][:2])
        dyaw = abs((ta["cam_yaw"] - tb["cam_yaw"] + 180) % 360 - 180)   # smallest angle difference
        if d < 6 and dyaw < 45:
            pairs.add((a, b))

# ---------------------------------------------------------------- write outputs
with open("pairs.txt", "w") as f:          # COLMAP format: "imageA imageB" per line
    for a, b in sorted(pairs):
        f.write(f"{a} {b}\n")
json.dump({"origin": {"lat": lat0, "lon": lon0, "alt_ground": alt0}, "frames": tele},
          open("telemetry.json", "w"), indent=1)
print(len(imgs), "images,", len(pairs), "pairs")
