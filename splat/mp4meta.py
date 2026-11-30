"""Read Parrot ANAFI per-frame telemetry straight from an MP4, no ffmpeg/ffprobe needed.

Parses the MP4 box tree, finds the timed-metadata track whose sample entry is 'mett'
(Parrot video metadata), and decodes each sample as format v3 (see bench/anafi_meta.py).
Returns [] for videos from other cameras, so callers can fall back gracefully.
"""
# ============================================================================================
# PLAIN-WORDS SUMMARY
#
# An ANAFI video file has a hidden extra "track" next to the video and audio: a stream of small
# binary records, one per video frame, with GPS, altitude, speed, camera angle, battery, etc.
# This file reads that stream with nothing but Python's standard library.
#
# How an MP4 is laid out: everything is a "box" (also called an atom). A box is
#     [4-byte size][4-byte type like 'moov'][contents...]
# and boxes nest inside each other, like folders. The path we follow is:
#     moov -> trak (one per track) -> mdia -> minf -> stbl (sample table)
# The sample table says where each record sits in the file and at what time.
#
# Main entry point: read_telemetry(path) -> list of dicts, one per telemetry sample.
# Command line:    python splat/mp4meta.py video.MP4
# ============================================================================================
import math
import struct      # unpacks raw bytes into numbers. ">" = big-endian (MP4 uses big-endian)

# The drone's flight state is stored as a number; this turns it into a word.
FLYING_STATES = {0: "landed", 1: "takingoff", 2: "hovering", 3: "flying", 4: "landing",
                 5: "emergency", 6: "usertakeoff", 7: "motor_ramping", 8: "emergency_landing"}


# ---------------------------------------------------------------- walking the MP4 box tree
def _boxes(f, start, end):
    """Yield (type, content_start, box_end) for every box between byte offsets start and end."""
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        size, typ = struct.unpack(">I4s", f.read(8))     # 4-byte size, then 4-letter type
        hdr = 8
        if size == 1:                                     # size 1 means "real size is a 64-bit number next"
            size = struct.unpack(">Q", f.read(8))[0]; hdr = 16
        elif size == 0:                                   # size 0 means "box runs to the end"
            size = end - pos
        if size < hdr:                                    # corrupt box: stop instead of looping forever
            return
        yield typ.decode("latin-1"), pos + hdr, pos + size
        pos += size                                       # jump to the next box at this level


def _find(f, start, end, path):
    """Follow a path of box types, e.g. ["minf", "stbl"], and return (start, end) of the last one."""
    for typ, s, e in _boxes(f, start, end):
        if typ == path[0]:
            return (s, e) if len(path) == 1 else _find(f, s, e, path[1:])
    return None


def _read(f, s, e):
    """Read the raw bytes between offsets s and e."""
    f.seek(s); return f.read(e - s)


def _sample_table(f, stbl):
    """Decode a track's sample table. Returns (format, sizes, file offsets, timestamps).

    The table is split across several small boxes:
      stsd - what kind of samples these are (we want 'mett' = Parrot metadata)
      stsz - size in bytes of every sample
      stco / co64 - where each "chunk" (group of samples) starts in the file
      stsc - how many samples are in each chunk
      stts - how long each sample lasts, which gives each sample's timestamp
    """
    s, e = stbl
    tab = {t: (bs, be) for t, bs, be in _boxes(f, s, e)}     # type -> (start, end) for each child box
    stsd = _read(f, *tab["stsd"])
    fmt = stsd[12:16].decode("latin-1")                      # 4-letter sample format code
    stsz = _read(f, *tab["stsz"])
    fixed, n = struct.unpack(">II", stsz[4:12])              # fixed size (0 = varies) and sample count
    sizes = [fixed] * n if fixed else list(struct.unpack(f">{n}I", stsz[12:12 + 4 * n]))
    if "stco" in tab:                                        # 32-bit chunk offsets (files < 4 GB)
        b = _read(f, *tab["stco"]); m = struct.unpack(">I", b[4:8])[0]
        chunks = list(struct.unpack(f">{m}I", b[8:8 + 4 * m]))
    else:                                                    # 64-bit chunk offsets (big files)
        b = _read(f, *tab["co64"]); m = struct.unpack(">I", b[4:8])[0]
        chunks = list(struct.unpack(f">{m}Q", b[8:8 + 8 * m]))
    b = _read(f, *tab["stsc"]); m = struct.unpack(">I", b[4:8])[0]
    # each entry: (first chunk number this rule applies to, samples per chunk, description index)
    stsc = [struct.unpack(">III", b[8 + 12 * i:20 + 12 * i]) for i in range(m)]
    b = _read(f, *tab["stts"]); m = struct.unpack(">I", b[4:8])[0]
    # each entry: (how many samples, duration of each in timescale units)
    stts = [struct.unpack(">II", b[8 + 8 * i:16 + 8 * i]) for i in range(m)]
    # sample offsets
    # Walk the chunks; inside a chunk, samples sit back to back, so add up their sizes.
    offsets, si = [], 0
    for ci, off in enumerate(chunks, start=1):
        per = next(spc for first, spc, _ in reversed(stsc) if first <= ci)   # samples in this chunk
        for _ in range(per):
            if si >= n:
                break
            offsets.append(off); off += sizes[si]; si += 1
    # Timestamps: running sum of sample durations.
    times, t = [], 0
    for count, delta in stts:
        for _ in range(count):
            times.append(t); t += delta
    return fmt, sizes, offsets, times[:n]


# ---------------------------------------------------------------- decoding one record
def q(v, frac):
    """Fixed-point to float. The ANAFI stores e.g. latitude as an integer scaled by 2^22."""
    return v / float(1 << frac)


def _ypr(w, x, y, z):
    """Quaternion (w, x, y, z) -> yaw, pitch, roll in degrees (standard aerospace formulas)."""
    yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
    roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    return yaw, pitch, roll


def parse_v3(buf):
    """Decode one Parrot metadata record (format v3, starts with bytes 'P3'). None if not v3."""
    if len(buf) < 72 or buf[0:2] != b"P3":
        return None
    # The record layout, field by field (H = 2-byte unsigned, i = 4-byte signed, h = 2-byte
    # signed, I = 4-byte unsigned, b/B = 1-byte). Names with _ in front are read but unused.
    v = struct.unpack(">HHiiiihhhhhhhhhhhhhhhhHHHHHHIbBBB", buf[:72])
    (_id, length, gd, lat, lon, alt_sv, vn, ve, vd, _vair, dw, dx, dy, dz, _bw, _bx, _by, _bz,
     fw, fx, fy, fz, exp, gain, _r, _b, hfov, vfov, _link, rssi, batt, state, _mode) = v
    # fw..fz = camera ("frame") orientation quaternion, scaled by 2^14
    cam = [q(fw, 14), q(fx, 14), q(fy, 14), q(fz, 14)]
    yaw, pitch, roll = _ypr(*cam)
    sv = alt_sv & 0xFF          # low 8 bits = number of GPS satellites; the rest = altitude
    r = {"ground_distance_m": q(gd, 16),            # height above ground from the drone's sensors
         "lat": q(lat, 22), "lon": q(lon, 22),      # GPS position in degrees
         "alt_m": q(alt_sv >> 8, 8), "gps_sv": sv,  # GPS altitude (m) and satellite count
         "v_north": q(vn, 8), "v_east": q(ve, 8), "v_down": q(vd, 8),   # velocity, m/s
         "cam_q": cam, "cam_yaw_deg": yaw, "cam_pitch_deg": pitch, "cam_roll_deg": roll,
         "hfov_deg": q(hfov, 8), "vfov_deg": q(vfov, 8),   # current lens field of view
         "battery_pct": batt,
         "state": FLYING_STATES.get(state, str(state))}
    # Trust GPS only if we see satellites and the numbers are sane (0,0 means "no fix").
    r["gps_ok"] = sv > 0 and abs(r["lat"]) <= 90 and not (r["lat"] == 0 and r["lon"] == 0)
    return r


# ---------------------------------------------------------------- main entry point
def read_telemetry(path):
    """[{t_video_s, ...decoded fields}] for an ANAFI MP4, or [] if it has no Parrot metadata."""
    with open(path, "rb") as f:
        f.seek(0, 2); end = f.tell()                 # file size
        moov = _find(f, 0, end, ["moov"])            # 'moov' holds the description of every track
        if not moov:
            return []
        for typ, s, e in _boxes(f, *moov):
            if typ != "trak":                        # one 'trak' per track (video, audio, metadata...)
                continue
            mdia = _find(f, s, e, ["mdia"])
            if not mdia:
                continue
            hdlr = _find(f, *mdia, ["hdlr"])         # handler: what kind of track this is
            mdhd = _find(f, *mdia, ["mdhd"])         # media header: holds the timescale
            stbl = _find(f, *mdia, ["minf", "stbl"]) # sample table
            if not (hdlr and mdhd and stbl):
                continue
            if _read(f, *hdlr)[8:12] != b"meta":     # we only want metadata tracks
                continue
            md = _read(f, *mdhd)
            # timescale = ticks per second; where it sits depends on the box version (0 or 1)
            timescale = struct.unpack(">I", md[12:16] if md[0] == 0 else md[20:24])[0]
            fmt, sizes, offsets, times = _sample_table(f, stbl)
            if fmt != "mett":                        # 'mett' = Parrot's telemetry format
                continue
            rows = []
            for size, off, t in zip(sizes, offsets, times):
                f.seek(off)
                r = parse_v3(f.read(size))
                if r:
                    r["t_video_s"] = t / timescale   # seconds since the video started
                    rows.append(r)
            return rows
    return []                                        # not an ANAFI video (no Parrot metadata)


if __name__ == "__main__":
    # Quick check from the command line: how many rows, and what the first one looks like.
    import sys
    rows = read_telemetry(sys.argv[1])
    print(len(rows), "telemetry rows")
    if rows:
        print({k: rows[0][k] for k in ("t_video_s", "lat", "lon", "alt_m", "ground_distance_m", "hfov_deg", "state")})
