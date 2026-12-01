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
    """Hides the person's real lips under a clean, soft patch of their own skin tone.

    The patch is shaped from the real lip outline (pinned to the face and smoothed
    over time in track.py), grown past the lips and the corners where they meet, with
    a wide feathered edge. It has nothing to do with the cartoon mouth drawn on top.

    The fill is smooth skin colour, with no stubble or texture: it's filled in from
    the skin around the mouth and blurred, so the cartoon sits on a clean patch.
    Turned away from the camera, the backdrop's colour is read from well in front of
    the face; the patch never paints skin onto it and leaves backdrop pixels alone.
    Side on, the profile is redrawn without lips: backdrop in front of a straight
    face line, skin behind it. Each frame's fill is blended with the previous one,
    moved along with the lips, so it glides instead of flickering."""

    def __init__(self, keep: float = 0.6):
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
        sgn = math.copysign(1, turn)
        # side on, the outline folds over itself: its outer hull has no folds
        hull = cv2.convexHull(pts).reshape(-1, 2).astype(np.float32)
        a = math.radians(angle)
        ax = np.array([math.cos(a), math.sin(a)], np.float32)       # along the mouth
        pp = np.array([-math.sin(a), math.cos(a)], np.float32)      # the face's "down"
        c = (hull.max(0) + hull.min(0)) / 2
        rel = hull - c
        u, v = rel @ ax, rel @ pp
        lip_w = float(np.ptp(u)) + 1e-6
        lip_h = float(np.ptp(v)) + 1e-6
        grow_u = np.full(len(hull), 1.1)          # just past the corners
        if side_on > 0:
            grow_u[u * sgn > 0] = 1.1 + 0.45 * side_on   # side on, past the lips' front edge
        # the margin above and below scales with the mouth's width, not its height, so a
        # wide-open real mouth doesn't balloon the patch up to the nose
        grow_v = min(1.12, max(1.02, 1 + 0.03 * lip_w / lip_h))
        out = c + np.outer(u * grow_u, ax) + np.outer(v * grow_v, pp)
        feather = max(1.5, 0.05 * lip_w)
        H, W = frame.shape[:2]
        x0, y0 = np.floor(out.min(0) - 5 * feather).astype(int)
        x1, y1 = np.ceil(out.max(0) + 5 * feather).astype(int)
        if x0 < 1 or y0 < 1 or x1 > W - 1 or y1 > H - 1 or lip_w < 4:
            self.reset()
            return frame
        w, h = x1 - x0, y1 - y0
        local = np.round((out - [x0, y0]) * 16).astype(np.int32)   # sub-pixel drawing
        core = np.zeros((h, w), np.uint8)
        cv2.fillPoly(core, [local], 255, lineType=cv2.LINE_AA, shift=4)
        # round off the pointed lip corners so the patch is a soft pill, not a lip shape
        core = ((cv2.GaussianBlur(core, (0, 0), max(1.0, 0.1 * lip_w)) > 100) * 255).astype(np.uint8)
        # fully solid over the lips; a wide soft fade outside them
        k = int(round(feather * 0.3)) * 2 + 1
        solid = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        alpha = cv2.GaussianBlur(solid, (0, 0), feather * 0.8).astype(np.float32) / 255.0
        alpha = np.maximum(alpha, core.astype(np.float32) / 255.0)[..., None]
        hb = cv2.dilate(core, np.ones((3, 3), np.uint8), iterations=int(2.5 * feather) + 1) > 0
        crop = np.ascontiguousarray(frame[y0:y1, x0:x1])
        roi = crop.astype(np.float32)
        lc = (pts.max(0) + pts.min(0)) / 2

        # turned away from the camera, backdrop shows past the face's edge. Read its colour
        # well out in front of the lips (past the nose), stepping closer near the frame edge
        bg = bgness = None
        if abs(turn) > 25:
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
        notskin = (bgness[..., 0] > 0.4) if bgness is not None else np.zeros_like(hb)

        # the face line (side on): backdrop in front of it, skin behind
        d = None
        if side_on > 0:
            f = (pts @ ax).max() if sgn > 0 else (pts @ ax).min()
            line = f - sgn * 0.22 * lip_w
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            d = ((xx * ax[0] + yy * ax[1]) - line) * sgn          # > 0 is in front of the face
        # smooth skin colour, filled in only from bare skin around the mouth: the darker
        # half of the pixels around it (stubble, shadow, the lip line) is left out
        unknown = hb | notskin
        lum = roi @ np.float32([0.3, 0.59, 0.11])
        ring = ~unknown
        if ring.sum() > 20:
            unknown = unknown | (lum < np.percentile(lum[ring], 50))
        if d is not None:
            unknown = unknown | (d > 0)
        skin = cv2.inpaint(crop, unknown.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA).astype(np.float32)
        soft = max(2.0, 0.3 * lip_h)
        skin = cv2.GaussianBlur(skin, (0, 0), soft)
        fill = skin
        if d is not None:
            if bg is None:
                bg = cv2.inpaint(crop, ((hb | (d <= 0)) * 255).astype(np.uint8), 7, cv2.INPAINT_TELEA)
                bg = cv2.GaussianBlur(bg.astype(np.float32), (0, 0), max(2.0, 0.5 * lip_h))
            m = np.clip(d / max(1.0, feather * 0.6) * 0.5 + 0.5, 0, 1)[..., None] * side_on
            fill = bg * m + skin * (1 - m)
        if self.prev is not None:
            # glide: blend with the last frame's fill, moved along with the lips
            pf, px0, py0, pcx, pcy = self.prev
            if abs(lc[0] - pcx) + abs(lc[1] - pcy) < 0.5 * lip_w:
                tx, ty = px0 + (lc[0] - pcx) - x0, py0 + (lc[1] - pcy) - y0
                warped = cv2.warpAffine(pf, np.float32([[1, 0, tx], [0, 1, ty]]), (w, h),
                                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                fill = fill * (1 - self.keep) + warped * self.keep
        self.prev = (fill, x0, y0, float(lc[0]), float(lc[1]))
        if bgness is not None:
            alpha = alpha * (1 - bgness)                 # backdrop needs no cover
        frame[y0:y1, x0:x1] = np.clip(fill * alpha + roi * (1 - alpha), 0, 255).astype(np.uint8)
        return frame


class PatchCover:
    """Hides an animal's or object's real mouth (point tracking and still pictures):
    the area under the cartoon is filled in from the fur or surface around it, then
    softened, and blended in with a wide feathered edge. Follows the placement, so
    it moves, scales, tilts and narrows with a turn the same way the cartoon does."""

    WIDE = 0.62      # half-width of the patch, in mouth widths
    TALL = 0.42      # half-height
    DOWN = 0.18      # the patch's centre sits this far below the lip line (real mouths hang low)

    def apply(self, frame: np.ndarray, place: "Place") -> np.ndarray:
        import cv2
        w = float(place.width)
        if w < 6:
            return frame
        H, W = frame.shape[:2]
        side_on = min(1.0, abs(place.turn) / 90.0)
        a = math.radians(place.angle)
        down = self.DOWN * w * (1 - 0.5 * side_on)      # side on, the real mouth is a thin line
        cx = place.x - down * math.sin(a)
        cy = place.y + down * math.cos(a)
        # side on, keep the patch on the head (behind the lips), not out in front of the snout
        cx -= math.copysign(0.3 * w * side_on, place.turn) if place.turn else 0.0
        rx, ry = self.WIDE * w * (1 - 0.35 * side_on), self.TALL * w * (1 - 0.45 * side_on)
        pad = int(max(rx, ry) * 1.6) + 4
        x0, y0 = int(max(0, cx - pad)), int(max(0, cy - pad))
        x1, y1 = int(min(W, cx + pad)), int(min(H, cy + pad))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return frame
        roi = frame[y0:y1, x0:x1]
        # fill from the surroundings at low resolution (fast, and smooth like fur), then soften
        k = max(1.0, w / 40.0)
        small = cv2.resize(roi, (max(4, int((x1 - x0) / k)), max(4, int((y1 - y0) / k))), interpolation=cv2.INTER_AREA)
        hole = np.zeros(small.shape[:2], np.uint8)
        cv2.ellipse(hole, (int((cx - x0) / k), int((cy - y0) / k)), (int(rx * 1.05 / k) + 1, int(ry * 1.05 / k) + 1),
                    place.angle, 0, 360, 255, -1)
        fill = cv2.inpaint(small, hole, 3, cv2.INPAINT_TELEA)
        fill = cv2.GaussianBlur(fill, (0, 0), 1.2)
        fill = cv2.resize(fill, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
        mask = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.ellipse(mask, (int(cx - x0), int(cy - y0)), (int(rx), int(ry)), place.angle, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, (0.1 - 0.03 * side_on) * w))[..., None]
        out = frame.copy()
        out[y0:y1, x0:x1] = (roi * (1 - mask) + fill * mask).astype(np.uint8)
        return out


def parse_turns(spec: str | None) -> list[tuple[float, float]]:
    """'0:0,2.5:45,4:90' -> [(0, 0), (2.5, 45), (4, 90)]: seconds:degrees, + = facing frame right."""
    if not spec:
        return []
    keys = []
    for part in spec.split(","):
        t, d = part.split(":")
        keys.append((float(t), float(d)))
    return sorted(keys)


def turn_at(keys: list[tuple[float, float]], t: float) -> float:
    """Head turn at time t, eased between keyframes (a head turn speeds up and slows down)."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (ta, da), (tb, db) in zip(keys, keys[1:]):
        if t <= tb:
            u = (t - ta) / max(1e-6, tb - ta)
            u = u * u * (3 - 2 * u)
            return da + (db - da) * u
    return keys[-1][1]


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


def _frame_at(path, W: int, H: int, t: float) -> np.ndarray:
    import subprocess
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)] + ([] if t <= 0 else ["-ss", f"{t:.3f}"]) + [
        "-frames:v", "1", "-vf", f"scale={W}:{H}", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    buf = subprocess.run(cmd, capture_output=True).stdout
    if len(buf) < W * H * 3:
        return np.zeros((H, W, 3), np.uint8)
    return np.frombuffer(buf[:W * H * 3], np.uint8).reshape(H, W, 3)


def people_sheet(path, W: int, H: int, people: list[dict], tile: int = 260) -> Image.Image:
    """One tile per person (their best look), with their number and screen time."""
    cols = min(4, len(people))
    rows = (len(people) + cols - 1) // cols
    pad, foot = 12, 54
    sheet = Image.new("RGB", (cols * (tile + pad) + pad, rows * (tile + foot + pad) + pad), (253, 248, 238))
    d = ImageDraw.Draw(sheet)
    for k, p in enumerate(people):
        frame = _frame_at(path, W, H, p["best_time"])
        x0, y0, x1, y1 = p["box"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(x1 - x0, y1 - y0) * 0.95
        crop = Image.fromarray(frame).crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))
        crop = crop.resize((tile, tile), Image.LANCZOS)
        gx, gy = pad + (k % cols) * (tile + pad), pad + (k // cols) * (tile + foot + pad)
        sheet.paste(crop, (gx, gy))
        d.rectangle([gx, gy, gx + tile - 1, gy + tile - 1], outline=(26, 26, 31), width=3)
        d.rounded_rectangle([gx + 8, gy + 8, gx + 64, gy + 64], 12, fill=(255, 210, 63), outline=(26, 26, 31), width=3)
        d.text((gx + 36, gy + 36), str(p["person"]), fill=(26, 26, 31), font_size=36, anchor="mm")
        spans = ", ".join(f"{a:g}-{b:g}s" for a, b in p["on_screen"][:3]) + (" ..." if len(p["on_screen"]) > 3 else "")
        d.text((gx, gy + tile + 6), f"person {p['person']}: {p['seconds_on_screen']:g}s on screen", fill=(26, 26, 31), font_size=17)
        d.text((gx, gy + tile + 28), spans, fill=(110, 103, 98), font_size=15)
    return sheet
