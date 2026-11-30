# ============================================================================================
# LEGACY SCRIPT (first tuttle-park scene). build_scene.py does this step now.
#
# Structure from Motion (SfM) with COLMAP: works out where the camera was, and which way it
# pointed, for every frame, by matching visual features between images. Output is a "sparse
# reconstruction": camera poses + a cloud of 3D points. The splat trainer starts from this.
#
# Three COLMAP stages:
#   1. feature extraction  - find distinctive spots (SIFT features) in each image
#   2. feature matching    - match those spots between the image pairs listed in pairs.txt
#   3. incremental mapping - start from two images, then add images one at a time, solving
#                            for camera poses and 3D points as it goes
#
# Inputs : splatprep/images/*.jpg, pairs.txt (from prep.py)
# Outputs: colmap/database.db (features + matches), colmap/sparse/0/ (poses + points)
# Flags  : --fresh  delete the old database and redo features and matching
# ============================================================================================
import os, shutil, sys, time
import pycolmap as p     # Python bindings for COLMAP

os.makedirs("colmap", exist_ok=True)
db = "colmap/database.db"          # COLMAP stores features and matches in this SQLite file
if "--fresh" in sys.argv and os.path.exists(db):
    os.remove(db)
t0 = time.time()

# ---------------------------------------------------------------- camera model
reader = p.ImageReaderOptions()
# SIMPLE_RADIAL = one focal length, a center point, and one lens-distortion number.
reader.camera_model = "SIMPLE_RADIAL"
# We give COLMAP a starting guess for the lens instead of letting it guess from scratch.
# ANAFI 4K video at 1280x720: HFOV 69.0 deg -> f = 640/tan(34.5 deg) = 931.2 px
# Params are: focal length (px), center x, center y, distortion.
reader.camera_params = "931.2,640,360,0"

# ---------------------------------------------------------------- 1 + 2: features and matching
ext = p.FeatureExtractionOptions()
ext.num_threads = 2
ext.sift.max_num_features = 6000     # up to 6000 feature points per image
ext.sift.peak_threshold = 0.004      # grass is low contrast; keep more features
if not os.path.exists(db):           # skip if a previous run already did this (it's slow)
    # SINGLE camera mode: every frame came from the same camera, so share one lens model.
    p.extract_features(db, "splatprep/images", camera_mode=p.CameraMode.SINGLE,
                       reader_options=reader, extraction_options=ext, device=p.Device.cpu)
    print(f"features done {time.time()-t0:.0f}s", flush=True)
    m = p.FeatureMatchingOptions(); m.num_threads = 2
    po = p.ImportedPairingOptions(); po.match_list_path = "pairs.txt"   # only match listed pairs
    p.match_image_pairs(db, matching_options=m, pairing_options=po, device=p.Device.cpu)
    print(f"matching done {time.time()-t0:.0f}s", flush=True)

# ---------------------------------------------------------------- 3: mapping
shutil.rmtree("colmap/sparse", ignore_errors=True)   # always redo mapping from a clean folder
os.makedirs("colmap/sparse")
opts = p.IncrementalPipelineOptions()
opts.num_threads = 2
# The drone mostly flies forward, so the angle between two views of a point is small.
# Lowering the minimum triangulation angle lets COLMAP start even with small baselines.
opts.mapper.init_min_tri_angle = 4.0     # forward motion: allow smaller baselines
# May produce several separate models if some images can't be connected; we use model 0.
recs = p.incremental_mapping(db, "splatprep/images", "colmap/sparse", options=opts)
for k, r in recs.items():
    print(k, r.summary(), flush=True)
print(f"total {time.time()-t0:.0f}s")
