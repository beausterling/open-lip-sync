"""The mouth: a flat black blob with blocky white teeth, drawn in code, no outline.

Every mouth shape is a small set of numbers (how wide, how far the lips part,
how much tooth shows...). The renderer turns those numbers into a sprite, so new
shapes are just new entries in SHAPES, and in-between frames are a simple blend
of two entries.

All sizes are fractions of the sprite width.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math
from functools import lru_cache

from PIL import Image, ImageDraw

SUPERSAMPLE = 4
CENTER_Y = 0.42         # where the line between the lips sits, fraction of height
SPAN = 0.84             # how much of the sprite a full-width mouth covers
LINE = 0.022            # thickness of a closed mouth's line, fraction of sprite width
MARGIN = 0.022          # black border between the teeth and the edge of the mouth
TOOTH_GAP = 0.014       # black gap between neighbouring teeth
TEETH_SPAN = 0.8        # share of the mouth's width the teeth cover
TOP_TEETH, BOTTOM_TEETH = 5, 6
WOBBLE = 0.0035         # hand-drawn unevenness along the edges

# fixed per-tooth unevenness so teeth look hand drawn but stay put between frames
_TOOTH_H = [1.0, 0.86, 1.08, 0.94, 1.0, 0.9, 1.05, 0.92]
_TOOTH_DROP = [0.0, 0.006, -0.003, 0.004, 0.0, -0.004, 0.005, 0.0]


@dataclass(frozen=True)
class MouthPose:
    width: float = 0.6       # 1.0 = full width
    upper: float = 0.0       # how far the top lip lifts above the centre line
    lower: float = 0.0       # how far the bottom lip drops below it
    top_teeth: float = 0.0   # height of the upper teeth
    bottom_teeth: float = 0.0
    tongue: float = 0.0      # 0..1, how much of the opening the tongue fills
    tongue_up: float = 0.0   # 0 = tongue resting low, 1 = tongue tip up behind the teeth
    tongue_x: float = 0.3    # tongue position, -1 left corner .. 1 right corner
    smile: float = 0.02      # corner lift
    tilt: float = 0.0        # lopsidedness: right corner higher (+) or lower (-)
    upper_shape: float = 0.5  # curve exponent: lower = flatter/boxier, higher = pointier
    lower_shape: float = 0.6
    press: float = 1.0       # line thickness multiplier for closed mouths

    def blend(self, other: "MouthPose", t: float) -> "MouthPose":
        if t <= 0:
            return self
        if t >= 1:
            return other
        return MouthPose(**{
            f.name: getattr(self, f.name) + (getattr(other, f.name) - getattr(self, f.name)) * t
            for f in fields(MouthPose)
        })

    def scaled(self, amount: float) -> "MouthPose":
        """Open the mouth a bit more or less (louder syllables open wider)."""
        return replace(self, upper=self.upper * amount, lower=self.lower * amount)

    def key(self) -> tuple:
        return tuple(round(getattr(self, f.name), 3) for f in fields(MouthPose))


# The animation library. Names follow the sound they make; letters in brackets
# are the classic Preston Blair mouth chart letters animators know.
SHAPES: dict[str, MouthPose] = {
    # (X) silence: a thin relaxed line
    "rest": MouthPose(width=0.6, smile=0.03, tilt=0.008),
    # (A) M, B, P: lips pressed, a slightly heavier line
    "mbp": MouthPose(width=0.56, smile=0.0, tilt=0.01, press=1.7),
    # (B) EE, S, T, K, N...: teeth together, lips apart
    "ee": MouthPose(width=0.88, upper=0.072, lower=0.075, top_teeth=0.044, bottom_teeth=0.04,
                    smile=0.03, tilt=0.015, upper_shape=0.25, lower_shape=0.4),
    # (C) EH, AE, schwa: mid open, top teeth
    "eh": MouthPose(width=0.82, upper=0.1, lower=0.17, top_teeth=0.056, tongue=0.0,
                    smile=0.015, tilt=0.02, upper_shape=0.22, lower_shape=0.55),
    # (D) AH: wide open, flat top, deep bottom, tongue showing
    "ah": MouthPose(width=0.86, upper=0.13, lower=0.33, top_teeth=0.062, tongue=0.3, tongue_x=0.35,
                    smile=0.0, tilt=-0.015, upper_shape=0.2, lower_shape=0.85),
    # (E) OH, AW, ER, R: a tall solid oval
    "oh": MouthPose(width=0.5, upper=0.2, lower=0.27, smile=0.0, tilt=0.0,
                    upper_shape=0.5, lower_shape=0.5),
    # (F) OO, W: small solid pucker
    "oo": MouthPose(width=0.3, upper=0.09, lower=0.11, smile=0.0,
                    upper_shape=0.5, lower_shape=0.5),
    # (G) F, V: top teeth resting on the bottom lip
    "fv": MouthPose(width=0.76, upper=0.07, lower=0.05, top_teeth=0.07,
                    smile=0.02, tilt=0.01, upper_shape=0.25, lower_shape=0.45),
    # (H) L, TH: open, tongue tip up
    "l": MouthPose(width=0.8, upper=0.12, lower=0.19, top_teeth=0.05, tongue=0.5, tongue_x=0.0,
                   tongue_up=1.0, smile=0.015, tilt=0.012, upper_shape=0.22, lower_shape=0.6),
}

SHAPE_ORDER = ["rest", "mbp", "ee", "eh", "ah", "oh", "oo", "fv", "l"]


@dataclass(frozen=True)
class MouthStyle:
    mouth: tuple = (17, 17, 17)
    teeth: tuple = (255, 255, 255)
    tongue: tuple = (232, 32, 28)


def _wobble(u: float, phase: float) -> float:
    return (math.sin(5.3 * u + phase) + 0.35 * math.sin(11.7 * u + 2.3 * phase)) / 1.35


def _edges(pose: MouthPose, size: float):
    """Functions giving the top and bottom edge y for a position u in -1..1."""
    cx, cy = size / 2, size * CENTER_Y
    half = size * SPAN / 2 * pose.width
    line = LINE * size * pose.press / 2
    wob = WOBBLE * size * min(1.0, (pose.upper + pose.lower) / 0.12)  # closed lines stay clean

    def common(u):
        return cy - pose.smile * size * u * u - pose.tilt * size * u

    def top(u):
        base = max(0.0, 1 - u * u)
        return (common(u) - pose.upper * size * base ** pose.upper_shape
                - line * (0.3 + 0.7 * base ** 0.5) + wob * _wobble(u, 0.4) * base ** 0.3)

    def bottom(u):
        base = max(0.0, 1 - u * u)
        return (common(u) + pose.lower * size * base ** pose.lower_shape
                + line * (0.3 + 0.7 * base ** 0.5) + wob * _wobble(u, 2.1) * base ** 0.3)

    return cx, half, top, bottom


def _hex(c) -> tuple:
    if isinstance(c, str):
        c = c.lstrip("#")
        return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))
    return tuple(c)


def parse_style(mouth=None, teeth=None, tongue=None) -> MouthStyle:
    s = MouthStyle()
    return MouthStyle(
        mouth=_hex(mouth) if mouth else s.mouth,
        teeth=_hex(teeth) if teeth else s.teeth,
        tongue=_hex(tongue) if tongue else s.tongue,
    )


def _teeth(draw, cx, half, top, bottom, size, height, count, from_top, color):
    """A row of separate blocky teeth hugging the top (or bottom) lip."""
    margin = MARGIN * size
    gap = TOOTH_GAP * size
    span = 2 * half * TEETH_SPAN
    w = (span - gap * (count - 1)) / count
    x = cx - span / 2
    for k in range(count):
        x0, x1 = x, x + w
        x += w + gap
        h = height * size * _TOOTH_H[k % len(_TOOTH_H)]
        drop = _TOOTH_DROP[k % len(_TOOTH_DROP)] * size
        pts_a, pts_b = [], []
        for xx in (x0, (x0 + x1) / 2, x1):
            u = (xx - cx) / half
            t, b = top(u), bottom(u)
            if from_top:
                a = t + margin + drop
                z = min(a + h, b - margin)
            else:
                a = b - margin - drop
                z = max(a - h, t + margin)
            if abs(z - a) < size * 0.014:
                break
            pts_a.append((xx, a))
            pts_b.append((xx, z))
        else:
            draw.polygon(pts_a + pts_b[::-1], fill=color + (255,))


@lru_cache(maxsize=4096)
def _render_cached(key: tuple, width_px: int, style: MouthStyle) -> Image.Image:
    pose = MouthPose(*key)
    size = width_px * SUPERSAMPLE
    cx, half, top, bottom = _edges(pose, size)
    n = 72
    us = [-1 + 2 * i / n for i in range(n + 1)]
    up = [(cx + u * half, top(u)) for u in us]
    lo = [(cx + u * half, bottom(u)) for u in us]
    blob = up + lo[::-1]

    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.polygon(blob, fill=style.mouth + (255,))

    opening = (pose.upper + pose.lower) * size
    if pose.tongue > 0 and opening > size * 0.05:
        blob_mask = Image.new("L", (size, size), 0)
        ImageDraw.Draw(blob_mask).polygon(blob, fill=255)
        tx = cx + pose.tongue_x * half * 0.6
        tw = half * 0.42
        bottom_y = bottom((tx - cx) / half) - MARGIN * size
        if pose.tongue_up > 0.5:
            top_y = top(0) + MARGIN * size + pose.top_teeth * size * 0.6
            box = (tx - tw * 0.45, top_y, tx + tw * 0.45, bottom_y + opening * 0.3)
        else:
            th = opening * pose.tongue
            box = (tx - tw, bottom_y - th, tx + tw, bottom_y + th * 0.6)
        m = Image.new("L", (size, size), 0)
        ImageDraw.Draw(m).ellipse(box, fill=255)
        m = Image.fromarray(_and(m, blob_mask))
        img.paste(Image.new("RGBA", (size, size), style.tongue + (255,)), (0, 0), m)

    open_enough = pose.upper + pose.lower > 0.08  # no white specks on a nearly shut mouth
    if open_enough and pose.top_teeth > 0.005:
        _teeth(draw, cx, half, top, bottom, size, pose.top_teeth, TOP_TEETH, True, style.teeth)
    if open_enough and pose.bottom_teeth > 0.005:
        _teeth(draw, cx, half, top, bottom, size, pose.bottom_teeth, BOTTOM_TEETH, False, style.teeth)

    return img.resize((width_px, width_px), Image.LANCZOS)


def _and(a: Image.Image, b: Image.Image):
    import numpy as np
    return np.minimum(np.asarray(a), np.asarray(b))


def render(pose: MouthPose, width_px: int, style: MouthStyle = MouthStyle()) -> Image.Image:
    """Return an RGBA sprite, width_px square. The lip line sits at CENTER_Y."""
    return _render_cached(pose.key(), int(width_px), style)


def contact_sheet(width_px: int = 220, style: MouthStyle = MouthStyle(), bg=(255, 255, 255)) -> Image.Image:
    """All shapes in one labelled image, for docs and QC."""
    cols = 3
    rows = (len(SHAPE_ORDER) + cols - 1) // cols
    pad = 24
    label_h = 34
    sheet = Image.new("RGB", (cols * (width_px + pad) + pad, rows * (width_px + label_h + pad) + pad), bg)
    draw = ImageDraw.Draw(sheet)
    for i, name in enumerate(SHAPE_ORDER):
        x = pad + (i % cols) * (width_px + pad)
        y = pad + (i // cols) * (width_px + label_h + pad)
        sprite = render(SHAPES[name], width_px, style)
        sheet.paste(sprite, (x, y), sprite)
        draw.text((x + 8, y + width_px + 4), name, fill=(40, 30, 30), font_size=24)
    return sheet
