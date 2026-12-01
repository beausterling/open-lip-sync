"""Animate the mouth along a timeline and lay it over video frames."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .mouth import CENTER_Y, SHAPES, MouthPose, MouthStyle, render
from .timing import Timeline


@dataclass
class Place:
    x: float      # centre of the lip line, px
    y: float
    width: float  # mouth sprite width, px
    angle: float = 0.0   # tilt, degrees clockwise
    turn: float = 0.0    # head turn, degrees: + faces frame right, 45 = 3/4, 90 = profile


def _px(v: float, dim: int) -> float:
    """Values up to 1.0 are fractions of the frame, bigger values are pixels."""
    return v * dim if v <= 1.0 else v


class Placement:
    """Fixed placement, or keyframes [{t, x, y, width, angle, turn}] blended linearly."""

    def __init__(self, frame_w: int, frame_h: int, x=0.5, y=0.62, width=0.2, angle=0.0, keys=None, turn=0.0):
        self.w, self.h = frame_w, frame_h
        self.fixed = Place(_px(x, frame_w), _px(y, frame_h), _px(width, frame_w), angle, turn)
        self.keys = None
        if keys:
            data = json.loads(Path(keys).read_text()) if isinstance(keys, (str, Path)) else keys
            self.keys = sorted(data, key=lambda k: k["t"])

    def _key_place(self, k) -> Place:
        f = self.fixed
        return Place(
            _px(k["x"], self.w) if "x" in k else f.x,
            _px(k["y"], self.h) if "y" in k else f.y,
            _px(k["width"], self.w) if "width" in k else f.width,
            k.get("angle", f.angle),
            k.get("turn", f.turn),
        )

    def at(self, t: float) -> Place:
        if not self.keys:
            return self.fixed
        ks = self.keys
        if t <= ks[0]["t"]:
            return self._key_place(ks[0])
        if t >= ks[-1]["t"]:
            return self._key_place(ks[-1])
        for a, b in zip(ks, ks[1:]):
            if a["t"] <= t <= b["t"]:
                u = (t - a["t"]) / max(1e-6, b["t"] - a["t"])
                pa, pb = self._key_place(a), self._key_place(b)
                return Place(*(getattr(pa, n) + (getattr(pb, n) - getattr(pa, n)) * u
                               for n in ("x", "y", "width", "angle", "turn")))
        return self.fixed


def poses(timeline: Timeline, smooth: float = 0.25, open_scale: float = 1.0):
    """One MouthPose per frame. smooth=0 snaps between shapes (pure cartoon),
    higher values ease between them."""
    cur: MouthPose = SHAPES["rest"]
    for shape, amp in zip(timeline.shapes, timeline.amps):
        target = SHAPES.get(shape, SHAPES["rest"])
        if shape not in ("rest", "mbp", "fv"):
            loud = round(min(1.0, amp) * 20) / 20  # quantised so sprites cache well
            target = target.scaled((0.8 + 0.4 * loud) * open_scale)
        k = 1.0 - max(0.0, min(0.9, smooth))
        if shape in ("mbp", "rest"):
            k = max(k, 0.8)
        cur = cur.blend(target, k)
        yield cur


def sprite_for(pose: MouthPose, place: Place, style: MouthStyle) -> tuple[Image.Image, float, float]:
    """Sprite plus the pixel offset of its lip-line centre inside the image."""
    w = max(8, int(round(place.width)))
    img = render(pose, w, style, place.turn)
    ax, ay = w / 2, w * CENTER_Y
    if abs(place.angle) > 0.01:
        pad = w // 2
        big = Image.new("RGBA", (w + 2 * pad, w + 2 * pad), (0, 0, 0, 0))
        big.paste(img, (pad, pad))
        ax, ay = ax + pad, ay + pad
        img = big.rotate(-place.angle, resample=Image.BICUBIC, center=(ax, ay))
    return img, ax, ay


def view_name(turn: float) -> tuple[str, str]:
    """front / 34 / profile, and which way it faces."""
    a = abs(turn)
    view = "front" if a < 22.5 else ("34" if a < 67.5 else "profile")
    return view, ("right" if turn > 0 else "left")


class SpritePack:
    """A folder of your own mouth drawings, one transparent PNG per shape and view:

        ah.png                front
        ah_34_right.png       three-quarter, face turned toward frame right
        ah_34_left.png
        ah_profile_right.png  side profile facing frame right
        ah_profile_left.png

    All the same size with the lip line at the same height. A missing left/right
    view is mirrored from the other side, a missing view falls back to the front
    drawing, and a missing shape falls back to a similar one."""

    FALLBACK = {"mbp": "rest", "fv": "ee", "l": "eh", "oo": "oh", "oh": "ah", "ah": "eh", "eh": "ee", "ee": "rest"}

    def __init__(self, folder: str | Path, lip_line: float = CENTER_Y):
        self.folder = Path(folder)
        self.lip_line = lip_line
        self.images = {p.stem.lower(): Image.open(p).convert("RGBA") for p in self.folder.glob("*.png")}
        if "rest" not in self.images:
            raise SystemExit(f"sprite pack {folder} needs at least rest.png")
        self._cache: dict = {}

    def _pick(self, shape: str, turn: float) -> tuple[str, bool]:
        while shape not in self.images:
            shape = self.FALLBACK.get(shape, "rest")
        view, side = view_name(turn)
        if view != "front":
            other = "left" if side == "right" else "right"
            for name, mirror in ((f"{shape}_{view}_{side}", False), (f"{shape}_{view}_{other}", True),
                                 (f"{shape}_{view}", side == "left")):
                if name in self.images:
                    return name, mirror
        return shape, False

    def get(self, shape: str, place: Place) -> tuple[Image.Image, float, float]:
        name, mirror = self._pick(shape, place.turn)
        key = (name, mirror, int(place.width), round(place.angle, 1))
        if key not in self._cache:
            src = self.images[name]
            if mirror:
                src = src.transpose(Image.FLIP_LEFT_RIGHT)
            w = max(8, int(round(place.width)))
            h = max(1, int(round(src.height * w / src.width)))
            img = src.resize((w, h), Image.LANCZOS)
            ax, ay = w / 2, h * self.lip_line
            if abs(place.angle) > 0.01:
                pad = max(w, h) // 2
                big = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
                big.paste(img, (pad, pad))
                ax, ay = ax + pad, ay + pad
                img = big.rotate(-place.angle, resample=Image.BICUBIC, center=(ax, ay))
            self._cache[key] = (img, ax, ay)
        return self._cache[key]


def cover_mouth(frame: np.ndarray, lips: list, turn: float = 0.0) -> np.ndarray:
    """Hide the real lips.

    Facing the camera: the lip outline, stretched past the corners, is filled with
    a nearby patch of the person's own skin, Poisson-blended so colour and light
    match while stubble and grain stay. The patch sits at a fixed offset from the
    mouth that changes smoothly with the head turn (under the lip, sliding toward
    the near cheek), so the cover moves with the face and never jumps.

    Side on: the lips stick out past the face into the background, so instead the
    area is filled in from its surroundings (background in front, cheek behind),
    which erases the lips from the silhouette. In between, the two are mixed."""
    import cv2
    pts = np.array(lips, np.float32)
    if len(pts) < 12:
        return frame
    axis = pts[10] - pts[0]                      # corner to corner (landmarks 61 -> 291)
    mouth_w = float(np.linalg.norm(axis)) + 1e-6
    # side on, the outline folds over itself (a bow tie): use its outer hull, which has no folds
    pts = cv2.convexHull(pts).reshape(-1, 2).astype(np.float32)
    ref = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])), 1.0)
    if mouth_w < 0.6 * ref:                      # corners nearly on top of each other: use the image axis
        axis = np.array([1.0, 0.0], np.float32)
        mouth_w = ref
    else:
        axis /= mouth_w
    perp = np.array([-axis[1], axis[0]])
    c = pts.mean(0)
    rel = pts - c
    along, across = rel @ axis, rel @ perp
    side_on = min(1.0, max(0.0, (abs(turn) - 45) / 35))   # 0 facing camera .. 1 full profile
    stretch = np.full(len(pts), 1.22)
    across_k = np.full(len(pts), 1.12 + 0.35 * side_on)
    if abs(turn) > 1:
        # side on, the front of the lips is the silhouette: reach past it into the background
        front = rel[:, 0] * np.sign(turn) > 0
        stretch[front] = 1.22 + 0.9 * side_on
    pts = c + np.outer(along * stretch, axis) + np.outer(across * across_k, perp)
    H, W = frame.shape[:2]
    size = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])), mouth_w)
    pad = max(4, int(size * 0.12))
    x0, y0 = np.floor(pts.min(0)).astype(int) - pad
    x1, y1 = np.ceil(pts.max(0)).astype(int) + pad
    if x0 < 1 or y0 < 1 or x1 > W - 1 or y1 > H - 1 or x1 - x0 < 8 or y1 - y0 < 6:
        return frame
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [np.round(pts - [x0, y0]).astype(np.int32)], 255)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=max(1, pad // 3))
    roi = np.ascontiguousarray(frame[y0:y1, x0:x1])
    soft = cv2.GaussianBlur(mask, (0, 0), max(1.0, pad * 0.35)).astype(np.float32)[..., None] / 255.0

    filled = None
    if side_on > 0:
        filled = cv2.inpaint(roi, mask, max(3, pad), cv2.INPAINT_TELEA).astype(np.float32)
    if side_on < 1:
        h = y1 - y0
        lean = math.sin(math.radians(max(-80.0, min(80.0, turn))))
        ox = int(-lean * mouth_w * 0.55)          # toward the near cheek
        oy = int(h * (1.0 - 0.35 * abs(lean)))    # under the lower lip
        sx0, sy0 = x0 + ox, y0 + oy
        cloned = None
        if 1 <= sx0 and sx0 + (x1 - x0) <= W - 1 and 1 <= sy0 and sy0 + h <= H - 1:
            src = np.ascontiguousarray(frame[sy0:sy0 + h, sx0:sx0 + (x1 - x0)])
            try:
                full = cv2.seamlessClone(src, frame, mask, ((x0 + x1) // 2, (y0 + y1) // 2), cv2.NORMAL_CLONE)
                cloned = full[y0:y1, x0:x1].astype(np.float32)
            except cv2.error:
                cloned = None
        if cloned is None:
            cloned = cv2.inpaint(roi, mask, max(3, pad), cv2.INPAINT_TELEA).astype(np.float32)
        filled = cloned if filled is None else cloned * (1 - side_on) + filled * side_on
    frame[y0:y1, x0:x1] = (filled * soft + roi.astype(np.float32) * (1 - soft)).astype(np.uint8)
    return frame


def debug_mark(frame: np.ndarray, place: Place, lost: bool = False) -> np.ndarray:
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    col = (255, 60, 60) if lost else (60, 255, 120)
    r = max(4, place.width * 0.04)
    d.ellipse((place.x - r, place.y - r, place.x + r, place.y + r), outline=col, width=2)
    d.text((place.x + place.width * 0.5, place.y - place.width * 0.3),
           f"turn {place.turn:+.0f}  tilt {place.angle:+.0f}  w {place.width:.0f}" + ("  LOST" if lost else ""),
           fill=col, font_size=max(14, int(place.width * 0.12)))
    return np.asarray(img).copy()


def composite(frame: np.ndarray, sprite: Image.Image, cx: float, cy: float, ax: float, ay: float) -> np.ndarray:
    H, W = frame.shape[:2]
    s = np.asarray(sprite)
    x0, y0 = int(round(cx - ax)), int(round(cy - ay))
    sx0, sy0 = max(0, -x0), max(0, -y0)
    fx0, fy0 = max(0, x0), max(0, y0)
    fx1, fy1 = min(W, x0 + s.shape[1]), min(H, y0 + s.shape[0])
    if fx1 <= fx0 or fy1 <= fy0:
        return frame
    part = s[sy0:sy0 + (fy1 - fy0), sx0:sx0 + (fx1 - fx0)].astype(np.float32)
    a = part[..., 3:4] / 255.0
    region = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    frame[fy0:fy1, fx0:fx1] = (part[..., :3] * a + region * (1 - a)).astype(np.uint8)
    return frame


def composite_rgba(canvas: np.ndarray, sprite: Image.Image, cx: float, cy: float, ax: float, ay: float) -> np.ndarray:
    img = Image.fromarray(canvas, "RGBA")
    img.alpha_composite(sprite, (int(round(cx - ax)), int(round(cy - ay))))
    return np.asarray(img).copy()


def grid_frame(frame: np.ndarray) -> Image.Image:
    """A frame with a labelled 10% grid, to read off --x/--y values."""
    img = Image.fromarray(frame).convert("RGB")
    d = ImageDraw.Draw(img)
    W, H = img.size
    fs = max(14, W // 60)
    for i in range(1, 10):
        x, y = W * i / 10, H * i / 10
        d.line([(x, 0), (x, H)], fill=(255, 0, 255), width=1)
        d.line([(0, y), (W, y)], fill=(255, 0, 255), width=1)
        d.text((x + 3, 3), f"{i / 10:.1f}", fill=(255, 0, 255), font_size=fs)
        d.text((3, y + 3), f"{i / 10:.1f}", fill=(255, 0, 255), font_size=fs)
    return img
