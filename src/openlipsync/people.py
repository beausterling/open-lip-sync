"""Several people in one video: find every face on every frame, then sort the
faces into people, so the mouth stays on the one person you picked.

1. Detect up to MAX_FACES faces per frame (MediaPipe, local).
2. Within a shot, link each face to the nearest face of the frame before
   (position and size) into short tracks.
3. Join tracks into people by what they look like (colour of the face and of the
   clothes just below it). Two tracks seen at the same moment are never the same
   person, and tracks on either side of a cut are joined only by looks.
4. Number the people by screen time: person 1 is on screen the most.
"""

from __future__ import annotations

import math

import numpy as np

MAX_FACES = 6
LINK_DIST = 0.7        # a face moves less than this many eye-spans between neighbouring frames
LINK_GAP_S = 0.6       # a face can vanish this long and still continue the same track
SAME_LOOK = 0.42       # Bhattacharyya distance below which two tracks look like the same person
SAME_LOOK_NEAR = 0.6   # ... more lenient for tracks in the same shot that pick up where the other left off
MIN_PERSON_S = 0.3     # people on screen for less than this are ignored (a face in a crowd, a poster glimpse)


def signature(img: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    """Colour fingerprint of a face and the clothes below it (HSV histograms)."""
    import cv2
    h, w = img.shape[:2]
    x0, y0 = pts_xy.min(0)
    x1, y1 = pts_xy.max(0)
    fw, fh = max(4.0, x1 - x0), max(4.0, y1 - y0)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    def hist(ax0, ay0, ax1, ay1):
        ax0, ay0 = int(max(0, ax0)), int(max(0, ay0))
        ax1, ay1 = int(min(w, ax1)), int(min(h, ay1))
        if ax1 - ax0 < 3 or ay1 - ay0 < 3:
            return np.full(16 * 8, 1.0 / 128, np.float32)
        hh = cv2.calcHist([hsv[ay0:ay1, ax0:ax1]], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
        return (hh / max(1e-6, hh.sum())).astype(np.float32)

    face = hist(x0, y0, x1, y1)
    hair = hist(x0, y0 - 0.45 * fh, x1, y0 + 0.1 * fh)
    body = hist(x0 - 0.5 * fw, y1 + 0.35 * fh, x1 + 0.5 * fw, y1 + 1.6 * fh)
    return np.concatenate([face, hair, body])


def look_distance(a: np.ndarray, b: np.ndarray) -> float:
    """0 = same colours, 1 = nothing in common (mean Bhattacharyya over the three parts)."""
    d = 0.0
    for k in range(3):
        p, q = a[k * 128:(k + 1) * 128], b[k * 128:(k + 1) * 128]
        bc = float(np.sum(np.sqrt(np.clip(p, 0, None) * np.clip(q, 0, None))))
        d += math.sqrt(max(0.0, 1.0 - bc))
    return d / 3


class Track:
    def __init__(self, shot: int):
        self.shot = shot
        self.items: dict[int, dict] = {}       # frame -> candidate
        self.sig_sum = None

    def add(self, i: int, c: dict):
        self.items[i] = c
        self.sig_sum = c["sig"].copy() if self.sig_sum is None else self.sig_sum + c["sig"]

    @property
    def last(self) -> int:
        return max(self.items)

    @property
    def first(self) -> int:
        return min(self.items)

    @property
    def sig(self) -> np.ndarray:
        return self.sig_sum / len(self.items)


def link(cands: list[list[dict]], cuts: list[int], fps: float) -> list[Track]:
    """Within each shot, link faces frame to frame into tracks."""
    n = len(cands)
    cutset = set(cuts)
    gap = max(2, int(round(LINK_GAP_S * fps)))
    tracks: list[Track] = []
    active: list[Track] = []
    shot = 0
    for i in range(n):
        if i in cutset:
            shot += 1
            active = []
        active = [t for t in active if i - t.last <= gap]
        pairs = []
        for ti, t in enumerate(active):
            p = t.items[t.last]["face"]
            for ci, c in enumerate(cands[i]):
                f = c["face"]
                d = math.hypot(f["x"] - p["x"], f["y"] - p["y"]) / max(1.0, p["span"])
                ratio = f["span"] / max(1.0, p["span"])
                if d < LINK_DIST * (1 + 0.5 * (i - t.last - 1)) and 0.6 < ratio < 1.6:
                    pairs.append((d + abs(math.log(ratio)), ti, ci))
        used_t, used_c = set(), set()
        for _, ti, ci in sorted(pairs):
            if ti in used_t or ci in used_c:
                continue
            active[ti].add(i, cands[i][ci])
            used_t.add(ti)
            used_c.add(ci)
        for ci, c in enumerate(cands[i]):
            if ci not in used_c:
                t = Track(shot)
                t.add(i, c)
                tracks.append(t)
                active.append(t)
    return tracks


def group(tracks: list[Track], fps: float) -> list[list[Track]]:
    """Join tracks into people by looks; tracks that overlap in time stay apart."""
    people = [[t] for t in tracks if len(t.items) >= 2]

    def frames(p):
        s = set()
        for t in p:
            s |= set(t.items)
        return s

    def sig(p):
        tot = sum(len(t.items) for t in p)
        return sum(t.sig * len(t.items) for t in p) / tot

    fr = [frames(p) for p in people]
    sg = [sig(p) for p in people]
    while True:
        best = None
        for a in range(len(people)):
            for b in range(a + 1, len(people)):
                if fr[a] & fr[b]:
                    continue
                d = look_distance(sg[a], sg[b])
                # same shot and one picks up near where the other left off: probably a brief loss
                limit = SAME_LOOK
                ta = max(people[a], key=lambda t: t.last)
                tb = min(people[b], key=lambda t: t.first)
                if ta.shot == tb.shot or any(x.shot == y.shot for x in people[a] for y in people[b]):
                    pa, pb = _ends(people[a], people[b])
                    if pa is not None:
                        dd = math.hypot(pa["x"] - pb["x"], pa["y"] - pb["y"]) / max(1.0, pa["span"])
                        if dd < 1.5:
                            limit = SAME_LOOK_NEAR
                if d < limit and (best is None or d < best[0]):
                    best = (d, a, b)
        if best is None:
            break
        _, a, b = best
        people[a] += people[b]
        fr[a] |= fr[b]
        sg[a] = sig(people[a])
        del people[b], fr[b], sg[b]
    keep = [p for p in people if sum(len(t.items) for t in p) >= MIN_PERSON_S * fps]
    keep.sort(key=lambda p: (-sum(len(t.items) for t in p), min(t.first for t in p)))
    return keep


def _ends(pa: list[Track], pb: list[Track]):
    """The faces at the closest meeting point (in time) of two people within one shot."""
    best = None
    for x in pa:
        for y in pb:
            if x.shot != y.shot:
                continue
            for (i0, t0), (i1, t1) in (((x.last, x), (y.first, y)), ((y.last, y), (x.first, x))):
                if i1 > i0 and (best is None or i1 - i0 < best[0]):
                    best = (i1 - i0, t0.items[i0]["face"], t1.items[i1]["face"])
    return (None, None) if best is None else (best[1], best[2])


def person_frames(person: list[Track], n: int):
    """Per-frame candidate (or None) for one person."""
    out = [None] * n
    for t in person:
        for i, c in t.items.items():
            out[i] = c
    return out


def summary(people: list[list[Track]], fps: float, W: int, H: int) -> list[dict]:
    res = []
    for k, p in enumerate(people, 1):
        idx = sorted(i for t in p for i in t.items)
        spans, start = [], idx[0]
        for a, b in zip(idx, idx[1:] + [None]):
            if b is None or b - a > max(2, fps * 0.5):
                spans.append((round(start / fps, 2), round(a / fps, 2)))
                if b is not None:
                    start = b
        # the best look at them: big and facing the camera
        best_i, best_c = max(((i, c) for t in p for i, c in t.items.items()),
                             key=lambda ic: ic[1]["face"]["span"] * math.cos(math.radians(min(80, abs(ic[1]["face"]["turn_eyes"])))))
        f = best_c["face"]
        res.append({"person": k, "seconds_on_screen": round(len(idx) / fps, 2), "on_screen": spans,
                    "best_frame": best_i, "best_time": round(best_i / fps, 2),
                    "x": round(f["x"] / W, 3), "y": round(f["y"] / H, 3), "box": best_c["box"]})
    return res


def pick(people: list[list[Track]], x: float, y: float, frame: int, fps: float) -> int:
    """Index of the person whose mouth is nearest (x, y) px at `frame` (or the nearest frame they're on)."""
    best = None
    window = int(round(fps))
    for k, p in enumerate(people):
        items = {i: c for t in p for i, c in t.items.items()}
        near = [i for i in items if abs(i - frame) <= window]
        if not near:
            continue
        i = min(near, key=lambda j: abs(j - frame))
        f = items[i]["face"]
        d = math.hypot(f["x"] - x, f["y"] - y) / max(1.0, f["span"]) + abs(i - frame) / max(1, window)
        if best is None or d < best[0]:
            best = (d, k)
    if best is None:
        raise SystemExit("--pick: no face on screen within a second of --at; check the time with `openlipsync people`")
    return best[1]
