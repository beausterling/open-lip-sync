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

def track_face(src, W: int, H: int, fps: float, n: int, loop: bool = True, progress=None) -> dict:
    _need("cv2")
    mp = _need("mediapipe")
    from mediapipe.tasks.python import BaseOptions, vision

    aw, ah = _analysis_size(W, H)
    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(face_model())),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
        min_face_detection_confidence=0.4, min_face_presence_confidence=0.4, min_tracking_confidence=0.4,
    )
    frames = []
    lips = []
    with vision.FaceLandmarker.create_from_options(opts) as lm:
        for i, img in enumerate(media.read_frames(src, aw, ah, fps, n / fps, loop=loop)):
            if i >= n:
                break
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=img),
                                      int(round(i * 1000 / fps)))
            if not res.face_landmarks:
                frames.append(None)
                lips.append(None)
            else:
                pts = res.face_landmarks[0]
                frames.append(_face_frame(pts, W, H))
                lips.append([(pts[k].x * W, pts[k].y * H) for k in LIPS_OUTER])
            if progress:
                progress(i + 1, n)
    found = sum(f is not None for f in frames)
    return {"mode": "face", "fps": fps, "width": W, "height": H, "found": found,
            "frames": _fill_and_smooth(frames, fps), "lips": lips}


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
            "frames": _smooth(frames, {"x": 1.0, "y": 1.0, "width": 2.0, "angle": 2.0})}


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


def _fill_and_smooth(frames: list, fps: float) -> list[dict]:
    """Fill frames where the face was lost (linear between neighbours, held at the
    ends), then smooth out landmark jitter."""
    idx = [i for i, f in enumerate(frames) if f is not None]
    if not idx:
        return []
    keys = list(frames[idx[0]].keys())
    filled = []
    for key in keys:
        known = np.array([frames[i][key] for i in idx], float)
        filled.append(np.interp(np.arange(len(frames)), idx, known))
    out = [{k: float(filled[j][i]) for j, k in enumerate(keys)} for i in range(len(frames))]
    scale = fps / 30
    out = _smooth(out, {"x": 0.8 * scale, "y": 0.8 * scale, "span": 3 * scale, "angle": 2 * scale,
                        "turn_eyes": 2.5 * scale, "turn_nose": 2.5 * scale})
    lost = [f is None for f in frames]
    for f, gone in zip(out, lost):
        f["lost"] = gone
    return out


# ---------------------------------------------------------------- track -> placement

def placements(track: dict, mouth_scale: float = 1.0, profile_at: float = 70.0, turn_source: str = "eyes"):
    """Turn a raw track into per-frame (x, y, width, angle, turn)."""
    out = []
    for f in track["frames"]:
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
            out.append({"x": f["x"], "y": f["y"], "width": f["span"] * SIZE_PER_EYE_SPAN * mouth_scale,
                        "angle": f["angle"] * trust, "turn": t})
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
