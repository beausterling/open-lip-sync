"""Find where the mouth goes on every frame.

face   MediaPipe Face Landmarker (runs locally). Gives the lip line, the head's
       size, tilt and turn, so the mouth follows the face, scales with it and
       switches to the 3/4 and profile drawings as the head turns. Every face is
       found and sorted into people (people.py); one chosen person is followed.
point  For animals, objects and drawings: start from a point you give (--x/--y,
       seen at --at seconds) and follow it both ways with optical flow, pulled
       back onto remembered looks of the subject so it never drifts, and found
       again after cuts.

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

SIZE_PER_EYE_SPAN = 0.95   # sprite width per (3D) outer-eye-corner distance, at --mouth-scale 1
ANALYSIS_WIDTH = 720
DROP = 0.035              # lip line sits this fraction of the sprite width below the real one
DROP_PROFILE = 0.07       # extra drop when side on
LIPS_SMOOTH = 2.5         # how much the lip shape (for the cover) is smoothed over time, in frames at 30 fps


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


def detect_people(src, W: int, H: int, fps: float, n: int, loop: bool = True, progress=None):
    """Every face on every frame, sorted into people (see people.py).
    Returns (people, cuts, n_frames_read)."""
    _need("cv2")
    mp = _need("mediapipe")
    from mediapipe.tasks.python import BaseOptions, vision
    from . import people as ppl

    aw, ah = _analysis_size(W, H)
    sx = W / aw

    def options(mode):
        return vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(face_model())), running_mode=mode,
            num_faces=ppl.MAX_FACES, min_face_detection_confidence=0.35, min_face_presence_confidence=0.35,
            min_tracking_confidence=0.4)

    def cand(pts, img, mirrored):
        f = _face_frame(pts, W, H)
        lp = [(pts[k].x * W, pts[k].y * H) for k in LIPS_OUTER]
        xy = np.array([(p.x * aw, p.y * ah) for p in pts], np.float32)
        if mirrored:
            f = dict(f, x=W - f["x"], angle=-f["angle"], turn_eyes=-f["turn_eyes"], turn_nose=-f["turn_nose"])
            lp = [(W - x, y) for x, y in lp]
            xy[:, 0] = aw - xy[:, 0]
        x0, y0 = xy.min(0) * sx
        x1, y1 = xy.max(0) * sx
        return {"face": f, "lips": lp, "sig": ppl.signature(img, xy),
                "box": [round(float(x0)), round(float(y0)), round(float(x1)), round(float(y1))]}

    cands, thumbs = [], []
    window = max(2, int(round(fps)))      # how many faces were on screen in the last second
    with vision.FaceLandmarker.create_from_options(options(vision.RunningMode.VIDEO)) as lm, \
            vision.FaceLandmarker.create_from_options(options(vision.RunningMode.IMAGE)) as still:
        for i, img in enumerate(media.read_frames(src, aw, ah, fps, n / fps, loop=loop)):
            if i >= n:
                break
            thumbs.append(_thumb(img))
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=img),
                                      int(round(i * 1000 / fps)))
            found = [cand(pts, img, False) for pts in (res.face_landmarks or [])]
            # MediaPipe often finds a profile facing one way but not the other: when a face that
            # was there in the last second is missing, try the mirror image. (Comparing with the
            # previous frame only would give up after one missed frame.)
            if _want_mirror(len(found), cands, window):
                flip = np.ascontiguousarray(img[:, ::-1])
                res2 = still.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=flip))
                for pts in (res2.face_landmarks or []):
                    c = cand(pts, img, True)
                    if all(math.hypot(c["face"]["x"] - o["face"]["x"], c["face"]["y"] - o["face"]["y"])
                           > 0.5 * max(1.0, o["face"]["span"]) for o in found):
                        found.append(c)
            cands.append(found)
            if progress:
                progress(i + 1, n)
    cuts = find_cuts(thumbs)
    tracks = ppl.link(cands, cuts, fps)
    groups = ppl.group(tracks, fps)
    return groups, cuts, len(cands)


def _want_mirror(n_found: int, cands: list, window: int) -> bool:
    """Run the mirror pass when fewer faces were found than were on screen in the last
    `window` frames (or none at all)."""
    recent = max((len(c) for c in cands[-window:]), default=0)
    return n_found < max(1, recent)


def track_face(src, W: int, H: int, fps: float, n: int, loop: bool = True, progress=None,
               person: int | None = None, pick: tuple | None = None) -> dict:
    """Follow one person's face. person = number from `openlipsync people` (1 = most
    screen time, the default); pick = (x px, y px, seconds): the face nearest that spot."""
    from . import people as ppl
    groups, cuts, m = detect_people(src, W, H, fps, n, loop, progress)
    info = ppl.summary(groups, fps, W, H)
    if not groups:
        return {"mode": "face", "fps": fps, "width": W, "height": H, "found": 0, "cuts": cuts,
                "frames": [{"hidden": True, "lost": True, "cut": False}] * m, "lips": [None] * m,
                "people": [], "person": None}
    if pick is not None:
        k = ppl.pick(groups, pick[0], pick[1], int(round(pick[2] * fps)), fps)
    elif person is not None:
        if not 1 <= person <= len(groups):
            raise SystemExit(f"--person {person}: only {len(groups)} people found (run `openlipsync people` to see them)")
        k = person - 1
    else:
        k = 0
    per = ppl.person_frames(groups[k], m)
    frames = [c["face"] if c else None for c in per]
    lips = [c["lips"] if c else None for c in per]
    # a face that jumps in place, size or turn is a cut too (two angles of the
    # same person can look alike to find_cuts)
    cuts = sorted(set(cuts) | set(face_jumps(frames)))
    cuts = [c for j, c in enumerate(cuts) if j == 0 or c - cuts[j - 1] > 3]
    found = sum(f is not None for f in frames)
    filled, lips = _fill_and_smooth(frames, fps, cuts, lips)
    return {"mode": "face", "fps": fps, "width": W, "height": H, "found": found, "cuts": cuts,
            "frames": filled, "lips": lips, "people": info, "person": k + 1}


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

POINT_PATCH = 2.4      # the remembered look of the subject is this many mouth-widths across
POINT_MATCH = 0.5      # how alike (0-1) a spot must look to count as the subject
POINT_FIND = 0.62      # ... to find it again after a cut or after losing it
MAX_LOOKS = 6          # remembered looks (the start, plus new angles as it turns)
POINT_FEAT = 0.5       # motion and size come from features within this fraction of the patch
POINT_SIZE_S = 0.13    # size smoothing, seconds (a head's size changes slowly)


class _Follower:
    """Follows one spot through grayscale frames: optical flow from frame to frame
    for the motion, and matching against remembered looks of the subject so the
    position and size never drift, plus a whole-frame search after a cut or when
    it has been lost."""

    def __init__(self, grays, cuts, width_px, fps):
        self.g, self.cuts, self.fps = grays, set(cuts), fps
        # (big on a close-up: a patch only as big as the mouth follows the jaw, not the head)
        self.base = float(np.clip(POINT_PATCH * width_px, 32, 0.8 * min(grays[0].shape[:2])))
        self.looks = []          # (patch, scale at capture, rot at capture)

    # -- remembered looks
    def remember(self, i, cx, cy, scale, rot):
        cv2 = _need("cv2")
        size = int(round(self.base * scale)) | 1
        if size < 15:
            return
        patch = cv2.getRectSubPix(self.g[i], (size, size), (float(cx), float(cy)))
        self.looks.append((patch, scale, rot))
        if len(self.looks) > MAX_LOOKS:
            del self.looks[1]    # always keep the first look

    def _template(self, look, scale, rot, shrink=1.0):
        cv2 = _need("cv2")
        patch, s0, r0 = look
        f = scale / s0 * shrink
        out = max(9, int(round(patch.shape[0] * f)) | 1)
        c = patch.shape[0] / 2
        m = cv2.getRotationMatrix2D((c, c), -(rot - r0), f)
        m[0, 2] += out / 2 - c
        m[1, 2] += out / 2 - c
        t = cv2.warpAffine(patch, m, (out, out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mask = np.zeros((out, out), np.uint8)
        cv2.circle(mask, (out // 2, out // 2), int(out * 0.46), 255, -1)
        return t, mask

    def match_near(self, i, cx, cy, scale, rot, radius):
        """Best (score, x, y, scale) for any remembered look near (cx, cy)."""
        cv2 = _need("cv2")
        img = self.g[i]
        size = self.base * scale
        shrink = min(1.0, 56.0 / max(1.0, size))
        best = (-1.0, cx, cy, scale)
        looks = [self.looks[0]] + self.looks[-2:] if len(self.looks) > 2 else self.looks
        for look in looks:
            for ds in (0.94, 1.0, 1.06):
                t, mask = self._template(look, scale * ds, rot, shrink)
                half = t.shape[0] / 2 / shrink
                r = int(radius + half) + 1
                # a window that may hang past the frame edge (edge pixels repeated), so every
                # size gets tried; skipping the ones that don't fit made the size creep down
                # whenever the subject was near an edge
                x0, y0 = int(round(cx)) - r, int(round(cy)) - r
                win = cv2.getRectSubPix(img, (2 * r, 2 * r), (x0 + r, y0 + r))
                if shrink < 1:
                    win = cv2.resize(win, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
                if win.shape[0] < t.shape[0] or win.shape[1] < t.shape[1]:
                    continue
                res = cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED, mask=mask)
                res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
                _, score, _, loc = cv2.minMaxLoc(res)
                if score > best[0]:
                    bx = x0 + (loc[0] + t.shape[1] / 2) / shrink
                    by = y0 + (loc[1] + t.shape[0] / 2) / shrink
                    best = (float(score), bx, by, scale * ds)
        return best

    def search(self, i, scale, rot):
        """Look for the subject anywhere in frame i, at a range of sizes."""
        cv2 = _need("cv2")
        img = self.g[i]
        best = (-1.0, 0.0, 0.0, scale, rot)
        for look in self.looks:
            for rel in (0.5, 0.62, 0.77, 0.9, 1.0, 1.12, 1.3, 1.6, 2.0):
              for rr in ((rot, look[2]) if abs(rot - look[2]) > 3 else (rot,)):
                sc = scale * rel
                size = self.base * sc
                shrink = min(1.0, 40.0 / max(1.0, size))
                t, mask = self._template(look, sc, rr, shrink)
                small = cv2.resize(img, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA) if shrink < 1 else img
                # pad by half a template so the subject can be found right at the frame edge
                p = t.shape[0] // 2
                small = cv2.copyMakeBorder(small, p, p, p, p, cv2.BORDER_REPLICATE)
                res = np.nan_to_num(cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED, mask=mask), nan=-1.0)
                _, score, _, loc = cv2.minMaxLoc(res)
                if score > best[0]:
                    best = (float(score), (loc[0] - p + t.shape[1] / 2) / shrink, (loc[1] - p + t.shape[0] / 2) / shrink,
                            sc, rr)
        if best[0] < POINT_FIND - 0.07:
            return None
        # refine at full detail around the rough hit
        fine = self.match_near(i, best[1], best[2], best[3], best[4], radius=self.base * best[3] * 0.25)
        return (fine[0], fine[1], fine[2], fine[3], best[4]) if fine[0] >= POINT_FIND else None

    def features(self, i, cx, cy, scale):
        cv2 = _need("cv2")
        mask = np.zeros_like(self.g[i])
        cv2.circle(mask, (int(cx), int(cy)), max(6, int(self.base * scale * POINT_FEAT)), 255, -1)
        found = cv2.goodFeaturesToTrack(self.g[i], 80, 0.01, 4, mask=mask)
        return found.astype(np.float32) if found is not None else None

    def run(self, start, step, state):
        """Follow from frame `start` (where state is known) in direction step (+1/-1).
        Returns {frame: (x, y, scale, rot) or None if lost}."""
        cv2 = _need("cv2")
        cx, cy, scale, rot = state
        pts = self.features(start, cx, cy, scale)
        out = {}
        lost, bad, since_look = False, 0, 0
        i = start
        while 0 <= i + step < len(self.g):
            j = i + step
            cut = (j in self.cuts) if step > 0 else (i in self.cuts)
            if cut:
                pts, lost = None, True
            score = -1.0
            if not lost:
                inliers = 0
                before = (cx, cy, scale)
                had = len(pts) if pts is not None else 0
                if pts is not None and len(pts) >= 6:
                    nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.g[i], self.g[j], pts, None, winSize=(21, 21), maxLevel=3)
                    ok = st[:, 0] == 1
                    good_old, good_new = pts[ok], nxt[ok]
                    pts = None
                    if len(good_new) >= 6:
                        m, inl = cv2.estimateAffinePartial2D(good_old, good_new, method=cv2.RANSAC,
                                                             ransacReprojThreshold=2.0)
                        if m is not None:
                            a, b = m[0, 0], m[1, 0]
                            cx, cy = m @ np.array([cx, cy, 1.0])
                            scale *= math.hypot(a, b)
                            rot += math.degrees(math.atan2(b, a))
                            keep = inl[:, 0] == 1 if inl is not None else np.ones(len(good_new), bool)
                            inliers = int(keep.sum())
                            pts = good_new[keep].reshape(-1, 1, 2)
                score, mx, my, msc = self.match_near(j, cx, cy, scale, rot, radius=max(6.0, self.base * scale * 0.2))
                size = self.base * before[2]
                jumped = (math.hypot(cx - before[0], cy - before[1]) > 0.5 * size
                          or abs(math.log(max(1e-3, scale / before[2]))) > 0.12
                          or (had >= 12 and inliers < 0.4 * had))
                # a cut find_cuts missed (same subject, new framing), or locked onto the wrong spot:
                # look over the whole frame and move there if it's clearly a better match
                if jumped or score < POINT_MATCH or (j - start) % max(1, int(self.fps // 2)) == 0:
                    hit = self.search(j, scale, rot)
                    if hit and hit[0] > score + (0.0 if jumped else 0.08) and \
                            math.hypot(hit[1] - mx, hit[2] - my) > 0.15 * size:
                        score, cx, cy, scale, rot = hit
                        mx, my, msc = cx, cy, scale
                        pts = None
                        inliers = 6
                if score >= POINT_MATCH:
                    # pull the flow estimate onto the remembered look: no slow drift in place or size
                    w = 0.5 if inliers >= 6 else 0.9
                    cx += w * (mx - cx)
                    cy += w * (my - cy)
                    scale += 0.35 * (msc - scale)
                if inliers < 6 and score < POINT_MATCH:
                    bad += 1
                else:
                    bad = 0
                if bad > max(2, int(0.3 * self.fps)):
                    lost = True
                elif pts is None or len(pts) < 20:
                    pts = self.features(j, cx, cy, scale)
                since_look += 1
                if (not lost and inliers >= 15 and POINT_MATCH <= score < 0.8
                        and since_look > self.fps and len(self.looks) <= MAX_LOOKS):
                    self.remember(j, cx, cy, scale, rot)
                    since_look = 0
            if lost and (cut or abs(j - start) % 3 == 0):
                hit = self.search(j, scale, rot)
                if hit:
                    _, cx, cy, scale, rot = hit
                    pts = self.features(j, cx, cy, scale)
                    lost, bad = False, 0
            out[j] = None if lost else (cx, cy, scale, rot)
            i = j
        return out


def track_point(src, W: int, H: int, fps: float, n: int, x: float, y: float, width: float,
                loop: bool = True, progress=None, at: float = 0.0) -> dict:
    """Follow the spot (x, y) px, seen at `at` seconds, forwards and backwards
    through the whole video. The mouth is hidden while the subject is out of shot."""
    cv2 = _need("cv2")
    aw, ah = _analysis_size(W, H)
    s = aw / W
    grays, thumbs = [], []
    for i, img in enumerate(media.read_frames(src, aw, ah, fps, n / fps, loop=loop)):
        if i >= n:
            break
        grays.append(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
        thumbs.append(_thumb(img))
        if progress:
            progress(i + 1, n)
    m = len(grays)
    if m == 0:
        raise SystemExit("could not read any frames to track")
    cuts = find_cuts(thumbs)
    k0 = int(min(m - 1, max(0, round(at * fps))))
    fol = _Follower(grays, cuts, width * s, fps)
    state = (x * s, y * s, 1.0, 0.0)
    fol.remember(k0, *state)
    track = {k0: state}
    track.update(fol.run(k0, +1, state))
    track.update(fol.run(k0, -1, state))
    frames = []
    for i in range(m):
        t = track.get(i)
        frames.append(None if t is None else
                      {"x": t[0] / s, "y": t[1] / s, "width": width * t[2], "angle": t[3], "turn": 0.0})
    sc = fps / 30
    filled, _ = _fill_and_smooth(frames, fps, cuts, sigmas={"x": 1.0 * sc, "y": 1.0 * sc, "width": POINT_SIZE_S * fps,
                                                              "angle": 2.5 * sc, "turn": 0.5})
    found = sum(f is not None for f in frames)
    return {"mode": "point", "fps": fps, "width": W, "height": H, "found": found, "frames": filled,
            "cuts": cuts, "start": k0}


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


GAP_FILL_S = 1.5   # a face lost for up to this long mid-shot is filled in; longer, the mouth is hidden
GRACE_S = 0.3      # ... except this close to where it was last seen (and at the start/end of a shot)


def _fill_and_smooth(frames: list, fps: float, cuts: list[int] | None = None, lips: list | None = None,
                     sigmas: dict | None = None):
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
    sig = sigmas or {"x": 0.6 * scale, "y": 0.6 * scale, "span": 2.5 * scale, "angle": 1.5 * scale,
                     "turn_eyes": 2.0 * scale, "turn_nose": 2.0 * scale}
    for a, b in zip(bounds, bounds[1:]):
        seg = frames[a:b]
        idx = [i for i, f in enumerate(seg) if f is not None]
        if not idx or keys is None:
            out += [{"hidden": True, "lost": True, "cut": i == 0 and a > 0} for i in range(b - a)]
            continue
        cols = {k: np.interp(np.arange(b - a), idx, [seg[i][k] for i in idx]) for k in keys}
        part = [{k: float(cols[k][i]) for k in keys} for i in range(b - a)]
        # side on, the landmarks are much noisier: smooth those shots harder
        side = float(np.median(np.abs(cols["turn_eyes"]))) if "turn_eyes" in cols else 0.0
        hard = min(1.0, max(0.0, (side - 35) / 30))
        ssig = dict(sig)
        for k2, extra in (("x", 2.4), ("y", 2.4), ("angle", 3.0), ("span", 1.5)):
            if k2 in ssig:
                ssig[k2] = sig[k2] + extra * hard * scale
        part = _smooth(part, ssig)
        away = _away(idx, b - a, fps)
        for i, f in enumerate(part):
            f["lost"] = seg[i] is None
            f["hidden"] = away[i]
            f["cut"] = i == 0 and a > 0
        out += part
        if lips is not None:
            lidx = [i for i in idx if lips[a + i] is not None]
            if lidx:
                arr = np.array([lips[a + i] for i in lidx], float)          # (k, points, 2)
                flat = arr.reshape(len(lidx), -1)
                filled = np.stack([np.interp(np.arange(b - a), lidx, flat[:, j]) for j in range(flat.shape[1])], 1)
                # Pin the outline to the face: express every lip point relative to the
                # (already smooth) face position, size and tilt, smooth those face-relative
                # shapes over time, then put them back on the face. The cover then moves
                # exactly with the head, and only the lip shape itself changes, gently.
                pts = filled.reshape(b - a, -1, 2)
                cx = np.array([f["x"] for f in part]); cy = np.array([f["y"] for f in part])
                sz = np.array([max(1.0, f["span"]) for f in part])
                ang = np.radians([f["angle"] for f in part])
                cos, sin = np.cos(ang)[:, None], np.sin(ang)[:, None]
                dx, dy = pts[..., 0] - cx[:, None], pts[..., 1] - cy[:, None]
                lu = (dx * cos + dy * sin) / sz[:, None]
                lv = (-dx * sin + dy * cos) / sz[:, None]
                lu = np.stack([_gauss(lu[:, j], LIPS_SMOOTH * scale) for j in range(lu.shape[1])], 1)
                lv = np.stack([_gauss(lv[:, j], LIPS_SMOOTH * scale) for j in range(lv.shape[1])], 1)
                gx = cx[:, None] + (lu * cos - lv * sin) * sz[:, None]
                gy = cy[:, None] + (lu * sin + lv * cos) * sz[:, None]
                for i in range(b - a):
                    if not part[i]["hidden"]:
                        out_lips[a + i] = np.stack([gx[i], gy[i]], 1).tolist()
    return out, out_lips


def _away(idx: list[int], n: int, fps: float) -> list[bool]:
    """Frames where the subject is gone (left the frame, hidden behind something)
    for longer than a blink: no mouth there. Short losses are filled in."""
    out = [False] * n
    grace = max(1, int(round(GRACE_S * fps)))
    longest = max(1, int(round(GAP_FILL_S * fps)))
    marks = [-10 ** 9] + idx + [10 ** 9]
    for p, q in zip(marks, marks[1:]):
        lo, hi = max(0, p + 1), min(n, q)
        if hi <= lo:
            continue
        interior = p >= 0 and q < n
        if interior and hi - lo <= longest:
            continue
        for j in range(lo, hi):
            if (p < 0 or j - p > grace) and (q >= n or q - j > grace):
                out[j] = True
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
                # side on, put the cartoon's front edge on the face line the lip cover
                # redraws (just behind the real lips' front edge), so it neither sits
                # inside the cheek nor sticks out into the background
                xs = [q[0] for q in lp]
                front = max(xs) if t > 0 else min(xs)
                front -= math.copysign(0.22 * (max(xs) - min(xs)), t)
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
