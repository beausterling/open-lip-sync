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
    """Hides the real lips under a soft-edged oval of skin that glides with the face.

    The oval comes from the smoothed track (see track.cover_ovals), so its motion
    is smooth to begin with. Inside it, the colour and light come from filling the
    area in from its surroundings, and the skin texture (stubble, pores) comes from
    a nearby patch under the lip / toward the near cheek, sampled at sub-pixel
    positions so it never steps a whole pixel. Each frame's fill is blended with the
    previous one, moved along with the face, so the inside doesn't flicker. The
    edge is feathered wide. Side on, the lips stick out into the background, so the
    oval reaches further forward and the texture fades out (it's filled from
    background and cheek only)."""

    def __init__(self, keep: float = 0.45):
        self.keep = keep          # share of the previous frame's fill that carries over
        self.reset()

    def reset(self) -> None:
        self.prev = None          # (fill, x0, y0, cx, cy)

    def apply(self, frame: np.ndarray, oval: dict, turn: float = 0.0) -> np.ndarray:
        import cv2
        side_on = min(1.0, max(0.0, (abs(turn) - 45) / 35))
        rx = oval["rx"] * (1.3 + 0.5 * side_on)
        ry = oval["ry"] * (1.35 + 0.4 * side_on) + oval["rx"] * 0.08
        ang = oval["angle"]
        cx = oval["cx"] + (math.copysign(1, turn) * side_on * 0.3 * oval["rx"] if turn else 0.0)
        cy = oval["cy"]
        feather = max(2.0, 0.35 * min(rx, ry))
        H, W = frame.shape[:2]
        reach = max(rx, ry) + 3 * feather
        x0, y0 = int(math.floor(cx - reach)), int(math.floor(cy - reach))
        x1, y1 = int(math.ceil(cx + reach)), int(math.ceil(cy + reach))
        if x0 < 1 or y0 < 1 or x1 > W - 1 or y1 > H - 1 or rx < 3 or ry < 2:
            self.reset()
            return frame
        w, h = x1 - x0, y1 - y0
        S = 16  # sub-pixel drawing: cv2 shift of 4 bits

        def oval_mask(ax_x, ax_y):
            m = np.zeros((h, w), np.uint8)
            cv2.ellipse(m, (int(round((cx - x0) * S)), int(round((cy - y0) * S))),
                        (int(round(ax_x * S)), int(round(ax_y * S))), ang, 0, 360, 255, -1,
                        lineType=cv2.LINE_AA, shift=4)
            return m

        alpha = cv2.GaussianBlur(oval_mask(rx, ry), (0, 0), feather).astype(np.float32)[..., None] / 255.0
        hard = (oval_mask(rx + 1.5 * feather, ry + 1.5 * feather) > 0).astype(np.uint8) * 255
        roi = frame[y0:y1, x0:x1].astype(np.float32)

        fill = None
        if side_on > 0:
            # side on: fill in from the surroundings (background in front, cheek behind)
            base = cv2.inpaint(np.ascontiguousarray(frame[y0:y1, x0:x1]), hard, 5, cv2.INPAINT_TELEA)
            fill = cv2.GaussianBlur(base.astype(np.float32), (0, 0), max(1.0, 0.18 * ry))
        if side_on < 1:
            # facing the camera: the person's own skin from under the lip / toward the near cheek,
            # shifted in colour to match the skin around the mouth (background pixels ignored)
            lean = math.sin(math.radians(max(-80.0, min(80.0, turn))))
            src_c = (cx - lean * oval["rx"] * 1.1 + (w / 2 - (cx - x0)),
                     cy + oval["ry"] * 2.4 * (1 - 0.35 * abs(lean)) + (h / 2 - (cy - y0)))
            if w / 2 < src_c[0] < W - w / 2 and h / 2 < src_c[1] < H - h / 2:
                src = cv2.getRectSubPix(frame, (w, h), src_c).astype(np.float32)
                ring = (cv2.dilate(hard, np.ones((5, 5), np.uint8), iterations=2) > 0) & (hard == 0)
                skin = np.median(src[hard > 0], axis=0)
                d_ring, s_ring = roi[ring], src[ring]
                ok = (np.abs(d_ring - skin).sum(1) < 90) & (np.abs(s_ring - skin).sum(1) < 90)
                if ok.sum() > 20:
                    offset = d_ring[ok].mean(0) - s_ring[ok].mean(0)
                else:
                    offset = np.zeros(3, np.float32)
                skin_fill = src + offset
                fill = skin_fill if fill is None else skin_fill * (1 - side_on) + fill * side_on
        if fill is None:
            base = cv2.inpaint(np.ascontiguousarray(frame[y0:y1, x0:x1]), hard, 5, cv2.INPAINT_TELEA)
            fill = cv2.GaussianBlur(base.astype(np.float32), (0, 0), max(1.0, 0.18 * ry))

        # carry over the previous frame's fill, moved along with the face
        if self.prev is not None:
            pf, px0, py0, pcx, pcy = self.prev
            tx, ty = px0 + (cx - pcx) - x0, py0 + (cy - pcy) - y0
            if abs(cx - pcx) + abs(cy - pcy) < 0.5 * rx:
                warped = cv2.warpAffine(pf, np.float32([[1, 0, tx], [0, 1, ty]]), (w, h),
                                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                fill = fill * (1 - self.keep) + warped * self.keep
        self.prev = (fill, x0, y0, cx, cy)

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
