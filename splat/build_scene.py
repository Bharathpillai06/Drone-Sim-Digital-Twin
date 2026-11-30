"""Turn drone or phone video of ANY location into a scene for the flight sim.

  python splat/build_scene.py my_field.mp4 [more.mp4 ...] --name my-field
  (Windows: drag videos onto build_scene.bat)
  python splat/build_scene.py walk.mov --name lab --tag-size 0.18   # phone video + printed ArUco tag

Output: scenes/<name>/ with scene_splat.b64.txt, scene_meta.json, occupancy.json, track.json
(the sim launcher and the web page load these). Work files go in scenes/<name>/work/.

How the scene gets real-world scale and "up":
  1. ANAFI video  -> per-frame GPS + height in the MP4 metadata (automatic)
  2. --tag-size   -> a printed ArUco tag (DICT_4X4_50, id 0) lying flat on the ground
  3. neither      -> up = average camera up, ground = lowest 5% of points, units arbitrary
Steps are cached: rerun with the same --name to resume (delete work/ to start over).
Needs: pip install pycolmap torch numpy pillow scipy imageio-ffmpeg  (opencv-python for --tag-size)
"""
# ============================================================================================
# PLAIN-WORDS SUMMARY: the whole "video -> 3D park" pipeline in one script.
#
#   step 1  extract()          pull frames out of the video with ffmpeg (default 1 per second)
#   step 1b frame_telemetry()  read the ANAFI GPS for each frame (mp4meta.py)
#   step 2  make_pairs()       choose which frame pairs COLMAP should compare
#   step 2b sfm()              COLMAP: solve where the camera was for every frame
#   step 3  align()            scale + rotate COLMAP's result into real meters, z pointing up
#   step 4  train()            fit the Gaussian splat (runs train_gs.py in a subprocess)
#   step 4b export()           copy the finished scene files where the sim app looks for them
#
# Every step checks whether its output already exists and skips itself if so ("cached"), so if
# a run dies halfway you just run the same command again.
#
# The --stop-after align flag lets you split the job: do steps 1-3 on a CPU machine (COLMAP
# likes many CPU cores), then run again on a GPU machine to train. See scripts/osc/ for the OSC
# cluster jobs and docs/BUILD_PIPELINE.md for the fast settings.
# ============================================================================================
import argparse, glob, json, math, os, shutil, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))     # the splat/ folder
sys.path.insert(0, HERE)                               # so "import mp4meta" works from anywhere
from mp4meta import read_telemetry  # noqa: E402

EARTH_R = 6378137.0          # Earth radius in meters, for lat/lon -> meters


def log(*a):
    """print() with a timestamp. These lines are what the build logs show."""
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def ffmpeg_exe():
    """Find an ffmpeg program: the one bundled with the imageio-ffmpeg package, else the system one."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if not exe:
            sys.exit("ffmpeg not found: pip install imageio-ffmpeg")
        return exe


def umeyama(X, Y):
    """Best similarity transform (scale s, rotation R, shift t) so that s*R*X + t ~= Y.

    X and Y are matching point lists (N x 3). Here X = camera centers from COLMAP (unknown scale
    and orientation) and Y = the same cameras' GPS positions in meters. This is the classic
    Umeyama (1991) least-squares solution using an SVD.
    """
    mx, my = X.mean(0), Y.mean(0)               # centroids
    Xc, Yc = X - mx, Y - my                     # center both clouds on the origin
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))   # SVD of the cross-covariance matrix
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))   # avoid returning a mirror image
    R = U @ D @ Vt                              # best rotation
    s = np.trace(np.diag(S) @ D) / (Xc ** 2).sum(1).mean()    # best scale
    return s, R, my - s * R @ mx                # shift that lines up the centroids


# ------------------------------------------------------------------ 1. frames + telemetry
def extract(videos, work, fps, width):
    """Save frames from every video as work/images/v<video#>_<frame#>.jpg."""
    img_dir = os.path.join(work, "images")
    if os.path.isdir(img_dir) and os.listdir(img_dir):
        log("frames: cached"); return
    os.makedirs(img_dir, exist_ok=True)
    ff = ffmpeg_exe()
    for i, v in enumerate(videos):
        tag = f"v{i}"                       # first video -> v0, second -> v1, ...
        # fps=N        keep N frames per second
        # scale=W:-2   resize to width W, height chosen to keep the aspect ratio (even number)
        # -q:v 2       high JPEG quality
        # -frame_pts 1 name files by frame number, which lets us work out each frame's time
        subprocess.run([ff, "-v", "error", "-i", v, "-vf", f"fps={fps},scale={width}:-2", "-q:v", "2",
                        "-frame_pts", "1", os.path.join(img_dir, f"{tag}_%06d.jpg")], check=True)
    log("frames:", len(os.listdir(img_dir)))


def frame_telemetry(videos, work, fps):
    """For each frame, look up the drone's GPS position, height and heading at that moment.

    Writes work/telemetry.json:
      {"origin": {"lat", "lon"},                 <- first GPS fix = (0, 0) of our local frame
       "frames": {"v0_000012.jpg": {"enu": [east_m, north_m, height_m], "yaw": deg,
                                    "hfov": deg, "t": seconds, "video": 0}, ...}}
    Videos with no ANAFI metadata (phone video) just get no entries.
    """
    path = os.path.join(work, "telemetry.json")
    if os.path.exists(path):
        return json.load(open(path))
    per = {}
    origin = None
    for i, v in enumerate(videos):
        rows = [r for r in read_telemetry(v) if r["gps_ok"]]    # drop samples without a GPS fix
        log(f"{os.path.basename(v)}: {len(rows)} telemetry rows" + ("" if rows else " (no ANAFI metadata)"))
        if not rows:
            continue
        if origin is None:
            origin = {"lat": rows[0]["lat"], "lon": rows[0]["lon"]}
        for name in sorted(glob.glob(os.path.join(work, "images", f"v{i}_*.jpg"))):
            base = os.path.basename(name)
            t = int(base[:-4].split("_")[1]) / fps              # frame number -> seconds into video
            r = min(rows, key=lambda x: abs(x["t_video_s"] - t))   # nearest telemetry sample
            e = math.radians(r["lon"] - origin["lon"]) * EARTH_R * math.cos(math.radians(origin["lat"]))
            n = math.radians(r["lat"] - origin["lat"]) * EARTH_R
            # Height uses ground_distance (drone's own sensors), not GPS altitude, which is noisier.
            per[base] = {"enu": [e, n, r["ground_distance_m"]], "yaw": r["cam_yaw_deg"],
                         "hfov": r["hfov_deg"], "t": t, "video": i}
    out = {"origin": origin, "frames": per}
    json.dump(out, open(path, "w"))
    return out


# ------------------------------------------------------------------ 2. pairs + SfM
def make_pairs(work, tele):
    """Write work/pairs.txt: the frame pairs COLMAP should try to match.

    Matching every frame against every other is slow. We list only pairs likely to overlap:
      - same video and within 6 frames of each other, or
      - (with GPS) within 6 m and facing within 45 degrees, or
      - (without GPS) every 4th frame against every other 4th frame, so COLMAP can still
        notice when the camera comes back to a place it saw before ("loop closure").
    """
    names = sorted(os.listdir(os.path.join(work, "images")))
    fr = tele["frames"]
    pairs = set()
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            va, vb = a.split("_")[0], b.split("_")[0]                     # video tags
            ia, ib = int(a[:-4].split("_")[1]), int(b[:-4].split("_")[1]) # frame numbers
            if va == vb and abs(ia - ib) <= 6:
                pairs.add((a, b)); continue
            if a in fr and b in fr:
                d = math.dist(fr[a]["enu"][:2], fr[b]["enu"][:2])
                dyaw = abs((fr[a]["yaw"] - fr[b]["yaw"] + 180) % 360 - 180)
                if d < 6 and dyaw < 45:
                    pairs.add((a, b))
            elif (ia % 4 == 0 and ib % 4 == 0):          # no GPS: sparse all-to-all for loop closure
                pairs.add((a, b))
    with open(os.path.join(work, "pairs.txt"), "w") as f:
        for a, b in sorted(pairs):
            f.write(f"{a} {b}\n")
    log("image pairs:", len(pairs))


def write_pose_priors(p, db_path, tele):
    """Store each frame's GPS position (local ENU meters) in the COLMAP database as a pose prior.

    The incremental mapper uses them when use_prior_position is on: they pull the solved camera
    centers toward GPS, which helps registration and puts the model close to metric scale. The
    global mapper in pycolmap 4.2.1 has no prior option, so for it the priors are only stored.
    """
    fr = tele["frames"]
    db = p.Database.open(db_path) if hasattr(p.Database, "open") else p.Database(db_path)
    n = 0
    for img in db.read_all_images():
        f = fr.get(img.name)
        if not f:
            continue
        pr = p.PosePrior()
        pr.corr_data_id = img.data_id
        pr.position = np.array(f["enu"], dtype=float)
        pr.position_covariance = np.diag([4.0, 4.0, 9.0])   # ~2 m horizontal, 3 m vertical GPS noise
        pr.coordinate_system = p.PosePriorCoordinateSystem.CARTESIAN
        db.write_pose_prior(pr); n += 1
    db.close()
    log(f"camera poses: wrote {n} GPS pose priors")
    return n


def sfm(work, tele, width, mapper="incremental", matcher="pairs", priors=False):
    """Run COLMAP (Structure from Motion) to solve every frame's camera pose.

    Result: work/colmap/sparse/0/ with cameras.bin (lens), images.bin (one pose per frame) and
    points3D.bin (the sparse 3D point cloud). See sfm.py for the same steps explained slowly.
    """
    import pycolmap as p
    sparse = os.path.join(work, "colmap", "sparse", "0")
    if os.path.exists(os.path.join(sparse, "images.bin")):
        log("camera poses: cached"); return
    db = os.path.join(work, "colmap", "database.db")
    os.makedirs(os.path.dirname(db), exist_ok=True)
    if os.path.exists(db):
        os.remove(db)                       # a half-finished database from a crashed run: start clean
    reader = p.ImageReaderOptions(); reader.camera_model = "SIMPLE_RADIAL"
    hf = next((v["hfov"] for v in tele["frames"].values()), None)
    if hf:   # ANAFI reports its field of view per frame
        # Give COLMAP the lens up front: focal length (px) = (width/2) / tan(HFOV/2).
        # Assumes 16:9 frames for the image center.
        h = round(width * 9 / 16)
        reader.camera_params = f"{(width / 2) / math.tan(math.radians(hf) / 2):.1f},{width / 2},{h / 2},0"
    ext = p.FeatureExtractionOptions(); ext.num_threads = -1      # -1 = use every CPU core
    ext.sift.max_num_features = 6000; ext.sift.peak_threshold = 0.004   # low threshold: grass has weak texture
    log("camera poses: extracting features")
    p.extract_features(db, os.path.join(work, "images"), camera_mode=p.CameraMode.SINGLE,
                       reader_options=reader, extraction_options=ext, device=p.Device.auto)
    npri = write_pose_priors(p, db, tele) if priors else 0
    log(f"camera poses: matching ({matcher})")
    if matcher == "sequential":
        # video frames are in order: match each frame to its next 15, plus quadratic overlap
        so = p.SequentialPairingOptions(); so.overlap = 15; so.quadratic_overlap = True
        p.match_sequential(db, pairing_options=so, device=p.Device.auto)
    else:
        po = p.ImportedPairingOptions(); po.match_list_path = os.path.join(work, "pairs.txt")
        p.match_image_pairs(db, pairing_options=po, device=p.Device.auto)
    out = os.path.join(work, "colmap", "sparse")
    os.makedirs(out, exist_ok=True)
    log(f"camera poses: solving ({mapper} mapper, priors={'on' if npri else 'off'})")
    if mapper == "global":
        # GLOMAP: rotation averaging + global positioning, then one bundle adjustment
        gopts = p.GlobalPipelineOptions()
        recs = p.global_mapping(db, os.path.join(work, "images"), out, options=gopts)
    else:
        opts = p.IncrementalPipelineOptions(); opts.mapper.init_min_tri_angle = 4.0   # forward flight: small baselines OK
        if npri:
            opts.use_prior_position = True
            opts.use_robust_loss_on_prior_position = True
        recs = p.incremental_mapping(db, os.path.join(work, "images"), out, options=opts)
    if not recs:
        sys.exit("COLMAP could not solve camera poses. Use slower, sharper, more textured footage.")
    # COLMAP can return several disconnected models; keep the one with the most frames.
    best = max(recs, key=lambda k: recs[k].num_reg_images())
    if best != 0:   # keep the largest model as sparse/0
        shutil.rmtree(sparse, ignore_errors=True)
        shutil.move(os.path.join(out, str(best)), sparse)
    log(f"camera poses: {recs[best].num_reg_images()} images, {recs[best].num_points3D()} points")


# ------------------------------------------------------------------ 3. alignment to a metric, z-up world
def align(work, tele, tag_size, name):
    """Work out how to turn COLMAP's coordinates into real meters with z = up.

    COLMAP's output has no real size and no idea which way is up. We fix that with one of:
      1. GPS: fit COLMAP's camera centers onto the GPS positions (umeyama). Best option.
      2. ArUco tag: a printed square of known size on the ground gives scale and "up".
      3. Fallback: guess "up" from the average camera orientation; size stays arbitrary.
    Saves work/align.json with scale, R (3x3) and t so that  world = scale * R @ colmap + t.
    Returns (that dict, cams) where cams[name] = (R_cam, t_cam, camera_center) in COLMAP units.
    """
    import pycolmap as p
    rec = p.Reconstruction(os.path.join(work, "colmap", "sparse", "0"))
    cams = {}
    for im in rec.images.values():
        if im.has_pose:
            # cam_from_world is a 3x4 matrix [R | t]. Newer pycolmap makes it a method.
            T = im.cam_from_world().matrix() if callable(im.cam_from_world) else im.cam_from_world.matrix()
            R, t = np.array(T[:, :3]), np.array(T[:, 3])
            cams[im.name] = (R, t, -R.T @ t)            # -R^T t = where the camera is in the world
    fr = tele["frames"]
    gps = [n for n in cams if n in fr]                 # frames that have both a pose and GPS
    result = {"name": name, "origin": tele.get("origin")}
    if len(gps) >= 5:
        C = np.array([cams[n][2] for n in gps]); G = np.array([fr[n]["enu"] for n in gps])
        s, R, t = umeyama(C, G)
        r = np.linalg.norm((s * (R @ C.T)).T + t - G, axis=1)     # leftover error per camera, meters
        result.update(method="gps", units="m", residual_median_m=float(np.median(r)))
        log(f"align: GPS, median camera-vs-GPS error {np.median(r):.2f} m")
    elif tag_size:
        s, R, t, med = align_aruco(work, cams, rec, tag_size)
        result.update(method="aruco", units="m", residual_median_m=med)
    else:
        # In COLMAP's camera frame, -y points up in the image. Average that over all cameras
        # to guess the world's up direction (people hold cameras roughly level).
        ups = np.array([-c[0][1] for c in cams.values()])      # camera -y axis in COLMAP world = image up
        up = ups.mean(0); up /= np.linalg.norm(up)
        # Build a right-handed frame (x, y, z) with z = up.
        z = up; x = np.cross([0, 1, 0] if abs(up[1]) < 0.9 else [1, 0, 0], z); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z]); s = 1.0
        # Put the ground (lowest 5% of points) at z = 0 and center the scene.
        P = np.array([pt.xyz for pt in rec.points3D.values()]) @ R.T
        t = -np.array([P[:, 0].mean(), P[:, 1].mean(), np.percentile(P[:, 2], 5)])
        result.update(method="camera-up", units="arbitrary")
        log("align: no GPS or tag, using camera up direction; units are arbitrary")
    result.update(scale=float(s), R=np.asarray(R).tolist(), t=np.asarray(t).tolist())
    json.dump(result, open(os.path.join(work, "align.json"), "w"), indent=1)
    return result, cams


def align_aruco(work, cams, rec, tag_size):
    """Alignment from a printed ArUco tag lying flat on the ground (option 2 above).

    In each frame where the tag is visible, OpenCV's solvePnP tells us where the camera was
    relative to the tag, in meters. Fitting COLMAP's camera centers onto those positions gives
    scale and orientation, with the tag's center as the origin and its normal as up.
    """
    import cv2
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                  cv2.aruco.DetectorParameters())
    h = tag_size / 2
    # The tag's 4 corners in its own frame (meters), in the order OpenCV reports them.
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
    C_col, C_tag = [], []          # same cameras: center in COLMAP units, center in tag meters
    for name, (R, t, C) in cams.items():
        im = cv2.imread(os.path.join(work, "images", name), cv2.IMREAD_GRAYSCALE)
        corners, ids, _ = det.detectMarkers(im)
        if ids is None or 0 not in ids.ravel():        # we only use tag id 0
            continue
        cam = rec.cameras[next(i.camera_id for i in rec.images.values() if i.name == name)]
        f, cx, cy = cam.params[:3]
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])   # camera matrix from COLMAP's lens
        ok, rv, tv = cv2.solvePnP(obj, corners[list(ids.ravel()).index(0)][0], K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            Rt, _ = cv2.Rodrigues(rv)                  # rotation vector -> matrix
            C_tag.append((-Rt.T @ tv).ravel()); C_col.append(C)
    if len(C_col) < 3:
        sys.exit(f"ArUco tag (DICT_4X4_50 id 0) seen in only {len(C_col)} frames; need 3+.")
    s, R, t = umeyama(np.array(C_col), np.array(C_tag))   # tag frame: z = tag normal = up
    r = np.linalg.norm((s * (R @ np.array(C_col).T)).T + t - np.array(C_tag), axis=1)
    log(f"align: ArUco tag in {len(C_col)} frames, median error {np.median(r):.2f} m")
    return s, R, t, float(np.median(r))


# ------------------------------------------------------------------ 4. train + export
def train(work, iters, raster="torch", ssim_w=0.0):
    """Train the splat by running train_gs.py inside work/. Settings are passed as env variables:
    ITERS  = training steps
    KMAX   = how many blobs each screen tile blends per pass (speed knob)
    MAXN   = cap on the number of blobs
    DENSIFY_AT = steps at which blobs are split/cloned (15%, 35% and 55% of training)."""
    if os.path.exists(os.path.join(work, "out", "scene.splat")):
        log("splat: cached"); return
    env = dict(os.environ, ITERS=str(iters), KMAX="128", MAXN="90000", RASTER=raster, SSIM_W=str(ssim_w),
               DENSIFY_AT=",".join(str(int(iters * f)) for f in (0.15, 0.35, 0.55)))
    log(f"splat: training {iters} steps with the {raster} rasterizer (CPU: about 1.5 s per step; much faster on CUDA)")
    subprocess.run([sys.executable, os.path.join(HERE, "train_gs.py")], cwd=work, env=env, check=True)


def export(work, scene_dir, tele, al, cams):
    """Copy the finished files from work/out/ into scenes/<name>/ where the app loads them.

    scene_splat.b64.txt  the splat, base64 text so the web page can embed it
    scene_meta.json      sky colors, GPS origin, alignment info
    occupancy.json       which 0.5 m cubes are solid (for collision warnings)
    track.json           the real flight path (GPS), or the solved camera path if no GPS
    """
    import base64
    out = os.path.join(work, "out")
    raw = open(os.path.join(out, "scene.splat"), "rb").read()
    open(os.path.join(scene_dir, "scene_splat.b64.txt"), "w").write(base64.b64encode(raw).decode())
    for f in ("scene_meta.json", "occupancy.json"):
        shutil.copy(os.path.join(out, f), scene_dir)
    # recorded path: GPS track if we have one, otherwise the solved camera path
    fr = tele["frames"]
    track = {"t": [], "enu": [], "yaw": []}
    if fr:
        items = sorted(fr.values(), key=lambda v: (v["video"], v["t"]))
        items = [v for v in items if v["video"] == items[0]["video"]]   # first video only
        for v in items:
            track["t"].append(round(v["t"] - items[0]["t"], 2)); track["enu"].append([round(x, 3) for x in v["enu"]])
            track["yaw"].append(round(v["yaw"] % 360, 1))
    else:
        # No GPS: use COLMAP's camera centers, moved into the world frame with align.json.
        s, R, t = al["scale"], np.array(al["R"]), np.array(al["t"])
        for i, name in enumerate(sorted(cams)):
            Rc, tc, C = cams[name]
            p = s * R @ C + t                                  # camera center in world
            fwd = R @ (Rc.T @ np.array([0, 0, 1.0]))           # camera looking direction in world
            track["t"].append(float(i)); track["enu"].append([round(float(x), 3) for x in p])
            track["yaw"].append(round(math.degrees(math.atan2(fwd[0], fwd[1])) % 360, 1))
    json.dump(track, open(os.path.join(scene_dir, "track.json"), "w"))
    log(f"scene ready: {scene_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--name", help="scene name, e.g. tuttle-park (default: first video's file name)")
    ap.add_argument("--scenes", default=os.path.join(os.path.dirname(HERE), "scenes"))
    ap.add_argument("--fps", type=float, default=1.0, help="frames per second to sample (1 = 1 frame/s)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--stop-after", choices=["align"], help="stop after camera poses + alignment (run SfM on CPU, train later on GPU)")
    ap.add_argument("--mapper", choices=["incremental", "global"], default="incremental",
                    help="COLMAP mapper: incremental (default) or global (GLOMAP, faster)")
    ap.add_argument("--matcher", choices=["pairs", "sequential"], default="pairs",
                    help="pairs = GPS/temporal pair list (default); sequential = COLMAP sequential matcher")
    ap.add_argument("--raster", choices=["torch", "gsplat"], default="torch",
                    help="training rasterizer: torch (default, runs anywhere) or gsplat (CUDA, ~15x faster)")
    ap.add_argument("--ssim-weight", type=float, default=0.0, help="weight of an SSIM loss term (0 = L1 only)")
    ap.add_argument("--pose-priors", action="store_true", help="feed per-frame GPS to COLMAP as pose priors")
    ap.add_argument("--tag-size", type=float, help="edge of the printed ArUco tag in meters, e.g. 0.18")
    a = ap.parse_args()
    # Default scene name: first video's file name, lowercase, spaces -> dashes.
    a.name = a.name or os.path.splitext(os.path.basename(a.videos[0]))[0].lower().replace(" ", "-")
    scene_dir = os.path.join(a.scenes, a.name)
    work = os.path.join(scene_dir, "work")
    os.makedirs(work, exist_ok=True)
    videos = [os.path.abspath(v) for v in a.videos]
    # The pipeline, in order. Each step skips itself if its output already exists.
    extract(videos, work, a.fps, a.width)
    tele = frame_telemetry(videos, work, a.fps)
    make_pairs(work, tele)
    sfm(work, tele, a.width, a.mapper, a.matcher, a.pose_priors)
    al, cams = align(work, tele, a.tag_size, a.name)
    if a.stop_after == "align":
        log("stopping after align (--stop-after align)"); return
    train(work, a.iters, a.raster, a.ssim_weight)
    export(work, scene_dir, tele, al, cams)


if __name__ == "__main__":
    main()
