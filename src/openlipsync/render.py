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


class MouthCover:
    """Hides the person's real lips, following their actual outline.

    The mask is the real lip outline from face tracking (pinned to the face and
    smoothed over time in track.py), grown a little past the lips and the corners
    where they meet, with a feathered edge. It has nothing to do with the cartoon
    mouth drawn on top.

    Facing the camera, it's filled with the person's own skin from just under the
    lower lip, sampled at sub-pixel positions and colour-matched to the skin around
    the mouth, so stubble and grain carry through. Side on, the lips stick out into
    the background, so the mask reaches forward a little and is filled in from its
    surroundings instead (background in front, cheek behind). Each frame's fill is
    blended with the previous one, moved along with the lips, so it doesn't flicker."""

    def __init__(self, keep: float = 0.4):
        self.keep = keep
        self.reset()

    def reset(self) -> None:
        self.prev = None          # (fill, x0, y0, cx, cy)

    def apply(self, frame: np.ndarray, lips: list, turn: float = 0.0, angle: float = 0.0) -> np.ndarray:
        import cv2
        pts = np.array(lips, np.float32)
        if len(pts) < 12:
            return frame
        side_on = min(1.0, max(0.0, (abs(turn) - 45) / 35))
        # side on, the outline folds over itself: its outer hull has no folds
        hull = cv2.convexHull(pts).reshape(-1, 2).astype(np.float32) if side_on > 0 else pts
        a = math.radians(angle)
        ax = np.array([math.cos(a), math.sin(a)], np.float32)       # along the mouth
        pp = np.array([-math.sin(a), math.cos(a)], np.float32)      # the face's "down"
        c = (hull.max(0) + hull.min(0)) / 2
        rel = hull - c
        u, v = rel @ ax, rel @ pp
        lip_w = float(np.ptp(u)) + 1e-6
        lip_h = float(np.ptp(v)) + 1e-6
        grow_u = np.full(len(hull), 1.12)          # a little past the corners
        if side_on > 0:
            front = u * math.copysign(1, turn) > 0
            grow_u[front] = 1.12 + 0.4 * side_on   # side on, just past the lips' front edge
        out = c + np.outer(u * grow_u, ax) + np.outer(v * (1.08 - 0.06 * side_on), pp)
        feather = max(1.5, 0.16 * min(lip_h, 0.4 * lip_w))
        H, W = frame.shape[:2]
        x0, y0 = np.floor(out.min(0) - 4 * feather).astype(int)
        x1, y1 = np.ceil(out.max(0) + 4 * feather).astype(int)
        if x0 < 1 or y0 < 1 or x1 > W - 1 or y1 > H - 1 or lip_w < 4:
            self.reset()
            return frame
        w, h = x1 - x0, y1 - y0
        local = np.round((out - [x0, y0]) * 16).astype(np.int32)   # sub-pixel drawing
        core = np.zeros((h, w), np.uint8)
        cv2.fillPoly(core, [local], 255, lineType=cv2.LINE_AA, shift=4)
        # fully solid over the lips; the soft fade happens outside them
        k = int(round(feather * 1.2)) * 2 + 1
        solid = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        alpha = cv2.GaussianBlur(solid, (0, 0), feather * 0.7).astype(np.float32) / 255.0
        alpha = np.maximum(alpha, core.astype(np.float32) / 255.0)[..., None]
        hard = (cv2.dilate(core, np.ones((3, 3), np.uint8), iterations=int(2 * feather) + 1) > 0).astype(np.uint8) * 255
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        lc = (pts.max(0) + pts.min(0)) / 2

        fill = None
        sgn = math.copysign(1, turn)
        # turned away from the camera, background shows past the face's edge. Read its colour
        # well out in front of the lips (past the nose), so the cover never smears skin onto it
        # and pixels that already are background are left alone.
        bg = bgness = None
        if abs(turn) > 25:
            # near the frame edge there may be little room in front: step closer, clamped
            # to the frame, until a plain patch is found
            for k in (1.0, 0.8, 0.6, 0.45):
                far = (max(lip_w, lip_h) * 1.5 + w * 0.5 + 4 * feather) * k
                fc = (x0 + w / 2 + ax[0] * sgn * far, y0 + h / 2 + ax[1] * sgn * far)
                fc = (min(max(fc[0], w / 2 + 1), W - w / 2 - 1), min(max(fc[1], h / 2 + 1), H - h / 2 - 1))
                patch = cv2.getRectSubPix(frame, (w, h), fc).astype(np.float32)
                med = np.median(patch.reshape(-1, 3), 0)
                off = np.abs(patch - med).sum(-1)
                if np.median(off) < 12 and np.mean(off > 30) < 0.25:   # a plain backdrop
                    patch[off > 30] = med
                    bg = cv2.GaussianBlur(patch, (0, 0), max(2.0, 0.5 * h))
                    bgness = np.exp(-(np.abs(roi - bg).sum(-1) / 36.0) ** 2)
                    bgness = cv2.GaussianBlur(bgness, (0, 0), 1.0)[..., None]
                    break
        if side_on > 0:
            # side on: redraw the profile without lips. A straight face line runs down the
            # face's "down" axis, set back a little from the lips' front edge. In front of it is
            # background; behind it is the cheek's own skin and stubble, Poisson-blended in.
            f = (pts @ ax).max() if sgn > 0 else (pts @ ax).min()
            line = f - sgn * 0.22 * lip_w
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            d = ((xx * ax[0] + yy * ax[1]) - line) * sgn          # > 0 is in front of the face
            crop = np.ascontiguousarray(frame[y0:y1, x0:x1])
            hb = hard > 0
            if bg is None:
                bg = cv2.inpaint(crop, ((hb | (d <= 0)) * 255).astype(np.uint8), 5, cv2.INPAINT_TELEA)
                bg = cv2.GaussianBlur(bg.astype(np.float32), (0, 0), max(1.0, 0.3 * lip_h))
            # skin is filled only from skin: not from background, even the bit of backdrop
            # that shows behind the face line above or below lips that stick out a lot
            notskin = (bgness[..., 0] > 0.4) if bgness is not None else np.zeros_like(hb)
            sk = cv2.inpaint(crop, ((hb | (d > 0) | notskin) * 255).astype(np.uint8), 5, cv2.INPAINT_TELEA)
            sk = cv2.GaussianBlur(sk.astype(np.float32), (0, 0), max(1.5, 0.35 * lip_h))
            back = lip_w * 1.5 + 4 * feather      # clear of the lip crease too
            bc = (x0 + w / 2 - ax[0] * sgn * back, y0 + h / 2 - ax[1] * sgn * back)
            skin_mask = (hb & (d <= feather)).astype(np.uint8) * 255
            bx, by, bw, bh = cv2.boundingRect(skin_mask)
            if (w / 2 < bc[0] < W - w / 2 and h / 2 < bc[1] < H - h / 2 and bw > 2 and bh > 2
                    and bx > 0 and by > 0 and bx + bw < w and by + bh < h):
                # the clone's edge on the front side would be lips: give it filled-in skin instead
                dest = np.ascontiguousarray(frame[y0:y1, x0:x1]).copy()
                ahead = (d > feather) | notskin
                dest[ahead] = np.clip(sk[ahead], 0, 255).astype(np.uint8)
                src = cv2.getRectSubPix(frame, (w, h), bc)
                try:
                    sk = cv2.seamlessClone(src, dest, skin_mask, (bx + bw // 2, by + bh // 2),
                                           cv2.NORMAL_CLONE).astype(np.float32)
                except cv2.error:
                    pass
            m = np.clip(d / max(1.0, feather * 0.8) * 0.5 + 0.5, 0, 1)[..., None]
            fill = bg * m + sk * (1 - m)
        if side_on < 1:
            # facing the camera: the skin just under the lower lip (along the face's own "down",
            # nudged toward the near cheek when turned), sampled at a sub-pixel position that moves
            # with the lips, Poisson-blended in so its colour and light match the edges of the
            # mask while its stubble and grain stay
            lean = math.sin(math.radians(max(-80.0, min(80.0, turn))))
            drop = lip_h * 1.2 + 2 * feather
            src_c = (x0 + w / 2 + pp[0] * drop - ax[0] * lean * 0.3 * lip_w,
                     y0 + h / 2 + pp[1] * drop - ax[1] * lean * 0.3 * lip_w)
            skin = None
            if w / 2 < src_c[0] < W - w / 2 and h / 2 < src_c[1] < H - h / 2:
                src = cv2.getRectSubPix(frame, (w, h), src_c)
                bx, by, bw, bh = cv2.boundingRect(hard)
                if bw > 2 and bh > 2:
                    try:
                        # centre chosen so OpenCV puts the mask exactly where it is in the ROI
                        done = cv2.seamlessClone(src, frame, hard, (x0 + bx + bw // 2, y0 + by + bh // 2),
                                                 cv2.NORMAL_CLONE)
                        skin = done[y0:y1, x0:x1].astype(np.float32)
                    except cv2.error:
                        skin = None
            if skin is None:
                base = cv2.inpaint(np.ascontiguousarray(frame[y0:y1, x0:x1]), hard, 5, cv2.INPAINT_TELEA)
                skin = cv2.GaussianBlur(base.astype(np.float32), (0, 0), max(1.0, 0.25 * lip_h))
            fill = skin if fill is None else skin * (1 - side_on) + fill * side_on
        if self.prev is not None and side_on > 0:
            # side on the fill is all filled-in surroundings, which can shimmer: steady it
            pf, px0, py0, pcx, pcy = self.prev
            if abs(lc[0] - pcx) + abs(lc[1] - pcy) < 0.5 * lip_w and pf.shape[2] == 3:
                tx, ty = px0 + (lc[0] - pcx) - x0, py0 + (lc[1] - pcy) - y0
                warped = cv2.warpAffine(pf, np.float32([[1, 0, tx], [0, 1, ty]]), (w, h),
                                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                k = self.keep * side_on
                fill = fill * (1 - k) + warped * k
        self.prev = (fill, x0, y0, float(lc[0]), float(lc[1]))
        if bgness is not None:
            alpha = alpha * (1 - bgness)                 # background needs no cover
        frame[y0:y1, x0:x1] = np.clip(fill * alpha + roi * (1 - alpha), 0, 255).astype(np.uint8)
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
