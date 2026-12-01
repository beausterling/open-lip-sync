"""Animate the mouth along a timeline and lay it over video frames."""

from __future__ import annotations

import json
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
    angle: float = 0.0


def _px(v: float, dim: int) -> float:
    """Values up to 1.0 are fractions of the frame, bigger values are pixels."""
    return v * dim if v <= 1.0 else v


class Placement:
    """Fixed placement, or keyframes [{t, x, y, width, angle}] blended linearly."""

    def __init__(self, frame_w: int, frame_h: int, x=0.5, y=0.62, width=0.2, angle=0.0, keys=None):
        self.w, self.h = frame_w, frame_h
        self.fixed = Place(_px(x, frame_w), _px(y, frame_h), _px(width, frame_w), angle)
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
                               for n in ("x", "y", "width", "angle")))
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
    img = render(pose, w, style)
    ax, ay = w / 2, w * CENTER_Y
    if abs(place.angle) > 0.01:
        pad = w // 2
        big = Image.new("RGBA", (w + 2 * pad, w + 2 * pad), (0, 0, 0, 0))
        big.paste(img, (pad, pad))
        ax, ay = ax + pad, ay + pad
        img = big.rotate(-place.angle, resample=Image.BICUBIC, center=(ax, ay))
    return img, ax, ay


class SpritePack:
    """A folder of your own mouth drawings: rest.png, mbp.png, ee.png, eh.png, ah.png,
    oh.png, oo.png, fv.png, l.png (transparent PNGs, all the same size, lip line at
    the same height). Missing shapes fall back to a similar one."""

    FALLBACK = {"mbp": "rest", "fv": "ee", "l": "eh", "oo": "oh", "oh": "ah", "ah": "eh", "eh": "ee", "ee": "rest"}

    def __init__(self, folder: str | Path, lip_line: float = CENTER_Y):
        self.folder = Path(folder)
        self.lip_line = lip_line
        self.images = {p.stem.lower(): Image.open(p).convert("RGBA") for p in self.folder.glob("*.png")}
        if "rest" not in self.images:
            raise SystemExit(f"sprite pack {folder} needs at least rest.png")
        self._cache: dict = {}

    def get(self, shape: str, place: Place) -> tuple[Image.Image, float, float]:
        while shape not in self.images:
            shape = self.FALLBACK.get(shape, "rest")
        key = (shape, int(place.width), round(place.angle, 1))
        if key not in self._cache:
            src = self.images[shape]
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
