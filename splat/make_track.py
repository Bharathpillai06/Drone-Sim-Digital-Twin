"""Recorded ANAFI flight (P2150215) -> site/track.json in the same ENU frame as the splat."""
# ============================================================================================
# LEGACY SCRIPT (first tuttle-park scene). build_scene.py writes track.json itself now.
#
# Takes the real flight's GPS log and saves it as a path in local meters, so the sim can
# replay it ("Fly recorded path" in the app, fly_recorded_track() in hackio_sim.py).
#
# Input : telemetry.json (for the origin), P2150215_meta.csv (the flight's telemetry)
# Output: site/track.json  {"t": [seconds], "enu": [[east, north, height]], "yaw": [deg]}
# ============================================================================================
import csv, json, math
EARTH_R = 6378137.0                       # Earth radius in meters, to turn degrees into meters
o = json.load(open("telemetry.json"))["origin"]     # same origin as the splat -> same frame
rows = list(csv.DictReader(open("P2150215_meta.csv")))
out = {"t": [], "enu": [], "yaw": []}
last = -1
for r in rows:
    t = float(r["t_video_s"])
    # Keep at most one sample every 0.1 s, and skip rows with no GPS fix yet.
    if t - last < 0.1 or r["lat"] == "":
        continue
    last = t
    # Lat/lon -> meters east/north of the origin (same formula as prep.py).
    e = math.radians(float(r["lon"]) - o["lon"]) * EARTH_R * math.cos(math.radians(o["lat"]))
    n = math.radians(float(r["lat"]) - o["lat"]) * EARTH_R
    out["t"].append(round(t, 2))
    # Height comes from the drone's ground-distance sensor, which is better than GPS altitude.
    out["enu"].append([round(e, 3), round(n, 3), round(float(r["ground_distance_m"]), 3)])
    out["yaw"].append(round(float(r["cam_yaw_deg"]) % 360, 1))   # heading, 0-360 deg
# light smoothing of GPS jitter (5-sample moving average on E/N)
# Each point becomes the average of itself and up to 2 neighbors on each side.
E = [p[0] for p in out["enu"]]; N = [p[1] for p in out["enu"]]
for i in range(len(E)):
    a, b = max(0, i - 2), min(len(E), i + 3)
    out["enu"][i][0] = round(sum(E[a:b]) / (b - a), 3); out["enu"][i][1] = round(sum(N[a:b]) / (b - a), 3)
json.dump(out, open("site/track.json", "w"))
print(len(out["t"]), "samples")
