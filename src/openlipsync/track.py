"""Find where the mouth goes on every frame.

face   MediaPipe Face Landmarker (runs locally). Gives the lip line, the head's
       size, tilt and turn, so the mouth follows the face, scales with it and
       switches to the 3/4 and profile drawings as the head turns.
point  For animals, objects and drawings: start from a point you give (--x/--y)
       and follow the texture around it with optical flow. Follows moves, zoom
       and rotation.

Both write the same per-frame track: x, y (lip line centre, px), width (sprite
px), angle (deg, clockwise), turn (deg, + = facing frame right).
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np

from . import media
from .timing import CACHE

FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/latest/face_landmarker.task")

# MediaPipe face mesh landmark ids
UPPER_INNER, LOWER_INNER = 13, 14
EYE_R_OUT, EYE_L_OUT = 33, 263          # the subject's right / left eye outer corners
NOSE_TIP, CHEEK_R, CHEEK_L = 1, 234, 454
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
CHIN = 152

SIZE_PER_EYE_SPAN = 0.78   # sprite width per (3D) outer-eye-corner distance, at --mouth-scale 1
ANALYSIS_WIDTH = 720
DROP = 0.035              # lip line sits this fraction of the sprite width below the real one
DROP_PROFILE = 0.07       # extra drop when side on
LIPS_SMOOTH = 2.0         # how much the lip outline (for the cover) is smoothed over time, in frames at 30 fps


def _need(mod: str):
    try:
        return __import__(mod)
    except ImportError:
        raise SystemExit("tracking needs the extra packages: pip install 'openlipsync[track]' "
                         "(mediapipe + opencv, Python 3.10-3.12)")


def face_model() -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / "face_landmarker.task"
    if not p.exists():
        print("openlipsync: downloading the face tracking model (one time, 4 MB) ...", file=sys.stderr)
        urllib.request.urlretrieve(FACE_MODEL_URL, p.with_suffix(".part"))
        p.with_suffix(".part").rename(p)
    return p


def _analysis_size(W: int, H: int) -> tuple[int, int]:
    if W <= ANALYSIS_WIDTH:
        return W, H
    w = ANALYSIS_WIDTH
    h = int(round(H * w / W / 2)) * 2
    return w, h


# ---------------------------------------------------------------- face

def _thumb(img: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2HSV), (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)


def find_cuts(thumbs: list) -> list[int]:
    """Frame indices where a new shot starts (a hard cut), from how much the picture
    changes between neighbouring frames compared with its usual change."""
    if len(thumbs) < 3:
        return []
    diffs = np.array([0.0] + [float(np.mean(np.abs(a - b))) for a, b in zip(thumbs, thumbs[1:])])
    typical = np.median(diffs[1:]) + 1e-6
    cuts = []
    for i in range(1, len(diffs)):
        local = np.median(diffs[max(1, i - 8):i + 9])
        if diffs[i] > 18 and diffs[i] > 4 * max(typical, local * 0.5) and (not cuts or i - cuts[-1] > 3):
            cuts.append(i)
    return cuts


def face_jumps(frames: list) -> list[int]:
    """Cuts between two angles of the same person can look alike to find_cuts; the
    face itself gives them away: it jumps in place, size or turn in one frame."""
    out = []
    prev = None
    for i, f in enumerate(frames):
        if f is None:
            continue
        if prev is not None and i - prev[0] <= 2:
            p = prev[1]
            move = math.hypot(f["x"] - p["x"], f["y"] - p["y"]) / max(1.0, p["span"])
            grow = abs(f["span"] - p["span"]) / max(1.0, p["span"])
            spin = abs(f["turn_eyes"] - p["turn_eyes"])
            if move > 0.35 or grow > 0.15 or spin > 14:
                out.append(i)
        prev = (i, f)
    return out


def track_face(src, W: int, H: int, fps: float, n: int, loop: bool = True, progress=None) -> dict:
    _need("cv2")
    mp = _need("mediapipe")
    from mediapipe.tasks.python import BaseOptions, vision

    aw, ah = _analysis_size(W, H)

    def options(mode):
        return vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(face_model())), running_mode=mode, num_faces=1,
            min_face_detection_confidence=0.35, min_face_presence_confidence=0.35, min_tracking_confidence=0.4)

    frames, lips, thumbs = [], [], []
    with vision.FaceLandmarker.create_from_options(options(vision.RunningMode.VIDEO)) as lm, \
            vision.FaceLandmarker.create_from_options(options(vision.RunningMode.IMAGE)) as still:
        for i, img in enumerate(media.read_frames(src, aw, ah, fps, n / fps, loop=loop)):
            if i >= n:
                break
            thumbs.append(_thumb(img))
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=img),
                                      int(round(i * 1000 / fps)))
            mirrored = False
            if not res.face_landmarks:
                # MediaPipe often finds a profile facing one way but not the other: try the mirror image
                flip = np.ascontiguousarray(img[:, ::-1])
                res = still.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=flip))
                mirrored = bool(res.face_landmarks)
            if not res.face_landmarks:
                frames.append(None)
                lips.append(None)
            else:
                pts = res.face_landmarks[0]
                f = _face_frame(pts, W, H)
                lp = [(pts[k].x * W, pts[k].y * H) for k in LIPS_OUTER]
                if mirrored:
                    f = dict(f, x=W - f["x"], angle=-f["angle"], turn_eyes=-f["turn_eyes"], turn_nose=-f["turn_nose"])
                    lp = [(W - x, y) for x, y in lp]
                frames.append(f)
                lips.append(lp)
            if progress:
                progress(i + 1, n)
    cuts = sorted(set(find_cuts(thumbs)) | set(face_jumps(frames)))
    cuts = [c for i, c in enumerate(cuts) if i == 0 or c - cuts[i - 1] > 3]
    found = sum(f is not None for f in frames)
    filled, lips = _fill_and_smooth(frames, fps, cuts, lips)
    return {"mode": "face", "fps": fps, "width": W, "height": H, "found": found, "cuts": cuts,
            "frames": filled, "lips": lips, "cover": cover_ovals(filled, lips, cuts, fps)}


def _face_frame(pts, W: int, H: int) -> dict:
    def p3(k):
        return np.array([pts[k].x * W, pts[k].y * H, pts[k].z * W])

    up, lo = p3(UPPER_INNER), p3(LOWER_INNER)
    x, y = (up[:2] + lo[:2]) / 2
    er, el = p3(EYE_R_OUT), p3(EYE_L_OUT)
    v = el - er                                   # from the subject's right eye to their left eye
    span = float(np.linalg.norm(v))               # 3D, so it doesn't shrink when the head turns
    roll = math.degrees(math.atan2(v[1], v[0]))
    # turn from the eye line's depth tilt, cross-checked with where the nose sits between the cheeks
    turn_eyes = math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))
    cr, cl, nose = p3(CHEEK_R), p3(CHEEK_L), p3(NOSE_TIP)
    face_w = max(1e-6, abs(cl[0] - cr[0]))
    off = ((nose[0] - (cr[0] + cl[0]) / 2) / (face_w / 2))
    turn_nose = math.degrees(math.asin(max(-1.0, min(1.0, off))))
    return {"x": float(x), "y": float(y), "span": span, "angle": roll,
            "turn_eyes": turn_eyes, "turn_nose": turn_nose}


# ---------------------------------------------------------------- point

def track_point(src, W: int, H: int, fps: float, n: int, x: float, y: float, width: float,
                loop: bool = True, progress=None) -> dict:
    cv2 = _need("cv2")
    aw, ah = _analysis_size(W, H)
    s = aw / W
    cx, cy, scale, rot = x * s, y * s, 1.0, 0.0
    box = max(24.0, width * s * 0.9)
    prev, pts = None, None
    frames = []
    for i, img in enumerate(media.read_frames(src, aw, ah, fps, n / fps, loop=loop)):
        if i >= n:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        if prev is not None and pts is not None and len(pts) >= 6:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, winSize=(21, 21), maxLevel=3)
            good_old, good_new = pts[st[:, 0] == 1], nxt[st[:, 0] == 1]
            if len(good_new) >= 6:
                m, inl = cv2.estimateAffinePartial2D(good_old, good_new, method=cv2.RANSAC,
                                                     ransacReprojThreshold=2.0)
                if m is not None:
                    a, b = m[0, 0], m[1, 0]
                    ds, dr = math.hypot(a, b), math.degrees(math.atan2(b, a))
                    cx, cy = m @ np.array([cx, cy, 1.0])
                    scale *= ds
                    rot += dr
                    pts = good_new[inl[:, 0] == 1].reshape(-1, 1, 2) if inl is not None else good_new.reshape(-1, 1, 2)
        if pts is None or len(pts) < 20:
            r = box * scale
            mask = np.zeros_like(gray)
            cv2.circle(mask, (int(cx), int(cy)), int(r), 255, -1)
            found = cv2.goodFeaturesToTrack(gray, 80, 0.01, 4, mask=mask)
            pts = found.astype(np.float32) if found is not None else None
        prev = gray
        frames.append({"x": cx / s, "y": cy / s, "width": width * scale, "angle": rot, "turn": 0.0})
        if progress:
            progress(i + 1, n)
    while len(frames) < n:
        frames.append(dict(frames[-1]) if frames else {"x": x, "y": y, "width": width, "angle": 0.0, "turn": 0.0})
    return {"mode": "point", "fps": fps, "width": W, "height": H, "found": n,
            "frames": _smooth(frames, {"x": 1.0, "y": 1.0, "width": 2.0, "angle": 2.0}), "cuts": []}


# ---------------------------------------------------------------- clean-up

def _gauss(values: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or len(values) < 3:
        return values
    r = int(math.ceil(sigma * 3))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(values, r, mode="edge")
    return np.convolve(padded, k, mode="valid")


def _smooth(frames: list[dict], sigmas: dict) -> list[dict]:
    out = [dict(f) for f in frames]
    for key, sig in sigmas.items():
        vals = _gauss(np.array([f[key] for f in frames], float), sig)
        for f, v in zip(out, vals):
            f[key] = float(v)
    return out


def _fill_and_smooth(frames: list, fps: float, cuts: list[int] | None = None, lips: list | None = None):
    """Per shot (cuts split the video into shots, and nothing is blended across a
    cut): fill frames where the face was lost (linear between neighbours, held at
    the shot's ends), then smooth out landmark jitter. A shot with no face at all
    gets hidden=True. Lips polygons are filled the same way so the real mouth is
    covered on every frame."""
    n = len(frames)
    bounds = [0] + sorted(c for c in (cuts or []) if 0 < c < n) + [n]
    keys = next((list(f.keys()) for f in frames if f is not None), None)
    out: list[dict] = []
    out_lips: list = [None] * n
    scale = fps / 30
    sig = {"x": 0.6 * scale, "y": 0.6 * scale, "span": 2.5 * scale, "angle": 1.5 * scale,
           "turn_eyes": 2.0 * scale, "turn_nose": 2.0 * scale}
    for a, b in zip(bounds, bounds[1:]):
        seg = frames[a:b]
        idx = [i for i, f in enumerate(seg) if f is not None]
        if not idx or keys is None:
            out += [{"hidden": True, "lost": True, "cut": i == 0 and a > 0} for i in range(b - a)]
            continue
        cols = {k: np.interp(np.arange(b - a), idx, [seg[i][k] for i in idx]) for k in keys}
        part = [{k: float(cols[k][i]) for k in keys} for i in range(b - a)]
        part = _smooth(part, sig)
        for i, f in enumerate(part):
            f["lost"] = seg[i] is None
            f["hidden"] = False
            f["cut"] = i == 0 and a > 0
        out += part
        if lips is not None:
            lidx = [i for i in idx if lips[a + i] is not None]
            if lidx:
                arr = np.array([lips[a + i] for i in lidx], float)          # (k, points, 2)
                flat = arr.reshape(len(lidx), -1)
                filled = np.stack([np.interp(np.arange(b - a), lidx, flat[:, j]) for j in range(flat.shape[1])], 1)
                # smooth every outline point over time so the cover glides instead of jittering
                filled = np.stack([_gauss(filled[:, j], LIPS_SMOOTH * scale) for j in range(filled.shape[1])], 1)
                for i in range(b - a):
                    out_lips[a + i] = filled[i].reshape(-1, 2).tolist()
    return out, out_lips


def cover_ovals(frames: list[dict], lips: list, cuts: list[int], fps: float) -> list:
    """A smooth oval per frame that the lip cover fills: centred on the lips, lined
    up with the head's tilt, and sized to the biggest the mouth gets over the
    surrounding half second, so it doesn't pump as the mouth opens and closes. All
    of it is smoothed over time within each shot."""
    n = len(frames)
    raw = []
    for f, lp in zip(frames, lips):
        if not lp or f.get("hidden"):
            raw.append(None)
            continue
        pts = np.array(lp, float)
        a = math.radians(f.get("angle", 0.0))
        ax, pp = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        u, v = pts @ ax, pts @ pp
        cu, cv = (u.max() + u.min()) / 2, (v.max() + v.min()) / 2
        c = cu * ax + cv * pp
        raw.append([c[0], c[1], (u.max() - u.min()) / 2, (v.max() - v.min()) / 2, f.get("angle", 0.0)])
    out: list = [None] * n
    bounds = [0] + sorted(c for c in cuts if 0 < c < n) + [n]
    scale = fps / 30
    win = max(1, int(round(0.25 * fps)))
    for a0, b0 in zip(bounds, bounds[1:]):
        idx = [i for i in range(a0, b0) if raw[i] is not None]
        if not idx:
            continue
        arr = np.array([np.interp(np.arange(a0, b0), idx, [raw[i][k] for i in idx]) for k in range(5)])
        for k in (2, 3):  # size: rolling max, so it holds the open-mouth size
            m = arr[k].copy()
            for i in range(len(m)):
                m[i] = arr[k][max(0, i - win):i + win + 1].max()
            arr[k] = m
        for k, sig in ((0, 2.5), (1, 2.5), (2, 4.0), (3, 4.0), (4, 3.0)):
            arr[k] = _gauss(arr[k], sig * scale)
        for j, i in enumerate(range(a0, b0)):
            out[i] = {"cx": float(arr[0][j]), "cy": float(arr[1][j]), "rx": float(arr[2][j]),
                      "ry": float(arr[3][j]), "angle": float(arr[4][j])}
    return out


# ---------------------------------------------------------------- track -> placement

def placements(track: dict, mouth_scale: float = 1.0, profile_at: float = 70.0, turn_source: str = "eyes"):
    """Turn a raw track into per-frame (x, y, width, angle, turn)."""
    out = []
    lips_all = track.get("lips") or []
    for i, f in enumerate(track["frames"]):
        if f.get("hidden"):
            out.append(None)
            continue
        if track["mode"] == "face":
            if turn_source == "eyes":
                t = f["turn_eyes"]
            elif turn_source == "nose":
                t = f["turn_nose"]
            else:
                t = (f["turn_eyes"] + f["turn_nose"]) / 2
            # cartoon snap: past `profile_at` degrees, draw the full profile
            t = max(-90.0, min(90.0, t * 90.0 / profile_at))
            # the eye line can't measure tilt once one eye is hidden: fade it out toward profile
            trust = max(0.0, min(1.0, 2.2 * math.cos(math.radians(min(90.0, abs(f[turn_key(turn_source)]) * 90.0 / profile_at)))))
            width = f["span"] * SIZE_PER_EYE_SPAN * mouth_scale
            # the cartoon opens mostly downward: sit its lip line a touch below the real one,
            # along the face's own "down" (which tilts with the head)
            # (more so as the head turns: in profile the opening hangs below the lip line)
            side_on = abs(math.sin(math.radians(t)))
            drop = width * (DROP + DROP_PROFILE * side_on ** 2)
            ang = math.radians(f["angle"] * trust)
            x = f["x"]
            lp = lips_all[i] if i < len(lips_all) else None
            if lp and abs(t) > 45:
                # side on, the real lips stick out past the inner lip line: put the
                # cartoon's front edge at the very front of the lips so it covers them
                xs = [q[0] for q in lp]
                front = max(xs) if t > 0 else min(xs)
                x += (front - x) * min(1.0, (abs(t) - 45) / 35)
            out.append({"x": x - drop * math.sin(ang), "y": f["y"] + drop * math.cos(ang),
                        "width": width, "angle": f["angle"] * trust, "turn": t})
        else:
            out.append({"x": f["x"], "y": f["y"], "width": f["width"] * mouth_scale,
                        "angle": f["angle"], "turn": f.get("turn", 0.0)})
    return out


def turn_key(source: str) -> str:
    return {"eyes": "turn_eyes", "nose": "turn_nose"}.get(source, "turn_eyes")


def save(track: dict, path) -> None:
    Path(path).write_text(json.dumps(track))


def load(path) -> dict:
    return json.loads(Path(path).read_text())
