"""The mouth: a black blob with white teeth, drawn in code.

Every mouth shape is a small set of numbers (how wide, how far the lips part,
how much tooth shows...). The renderer turns those numbers into a sprite, so new
shapes are just new entries in SHAPES, and in-between frames are a simple blend
of two entries.

All sizes are fractions of the sprite width.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from functools import lru_cache

from PIL import Image, ImageDraw

SUPERSAMPLE = 4
STROKE = 0.065          # outline thickness, fraction of sprite width
CENTER_Y = 0.42         # where the line between the lips sits, fraction of height
SPAN = 0.84             # how much of the sprite a full-width mouth covers


@dataclass(frozen=True)
class MouthPose:
    width: float = 0.8       # 1.0 = full width
    upper: float = 0.0       # how far the top lip lifts above the centre line
    lower: float = 0.0       # how far the bottom lip drops below it
    top_teeth: float = 0.0   # thickness of the upper teeth band
    bottom_teeth: float = 0.0
    tongue: float = 0.0      # 0..1, how much of the opening the tongue fills
    tongue_up: float = 0.0   # 0 = tongue resting low, 1 = tongue tip up behind the teeth
    smile: float = 0.02      # corner lift
    upper_shape: float = 0.5  # curve exponent: lower = boxier, higher = pointier
    lower_shape: float = 0.6
    press: float = 1.0       # outline thickness multiplier (pressed lips look thicker)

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
    # (X) silence, lips relaxed
    "rest": MouthPose(width=0.78, smile=0.025),
    # (A) M, B, P: lips pressed shut
    "mbp": MouthPose(width=0.72, smile=0.0, press=1.3),
    # (B) EE, S, T, K, N...: teeth together, lips apart
    "ee": MouthPose(width=0.96, upper=0.075, lower=0.085, top_teeth=0.034, bottom_teeth=0.026,
                    smile=0.045, upper_shape=0.3, lower_shape=0.45),
    # (C) EH, AE, schwa: mid open, top teeth
    "eh": MouthPose(width=0.9, upper=0.12, lower=0.18, top_teeth=0.07, tongue=0.15,
                    smile=0.02, upper_shape=0.35, lower_shape=0.6),
    # (D) AH: wide open, tongue showing
    "ah": MouthPose(width=0.92, upper=0.17, lower=0.33, top_teeth=0.075, tongue=0.4,
                    smile=0.0, upper_shape=0.4, lower_shape=0.7),
    # (E) OH, AW, ER, R: rounded
    "oh": MouthPose(width=0.62, upper=0.19, lower=0.25, top_teeth=0.05, tongue=0.25,
                    smile=-0.01, upper_shape=0.5, lower_shape=0.5),
    # (F) OO, W: small pucker
    "oo": MouthPose(width=0.42, upper=0.1, lower=0.12, smile=-0.01,
                    upper_shape=0.5, lower_shape=0.5),
    # (G) F, V: top teeth resting on the bottom lip
    "fv": MouthPose(width=0.84, upper=0.08, lower=0.035, top_teeth=0.075,
                    smile=0.02, upper_shape=0.3, lower_shape=0.5),
    # (H) L, TH: open, tongue tip up
    "l": MouthPose(width=0.86, upper=0.13, lower=0.2, top_teeth=0.06, tongue=0.55,
                   tongue_up=1.0, smile=0.015, upper_shape=0.35, lower_shape=0.6),
}

SHAPE_ORDER = ["rest", "mbp", "ee", "eh", "ah", "oh", "oo", "fv", "l"]


@dataclass(frozen=True)
class MouthStyle:
    mouth: tuple = (12, 10, 12)
    teeth: tuple = (250, 250, 246)
    tongue: tuple = (196, 62, 78)
    outline: tuple = (12, 10, 12)


def _curve(pose: MouthPose, size: float, n: int = 64):
    """Upper and lower lip edges as lists of (x, y) points, left to right."""
    cx, cy = size / 2, size * CENTER_Y
    half = size * SPAN / 2 * pose.width
    up, lo = [], []
    for i in range(n + 1):
        u = -1 + 2 * i / n
        base = max(0.0, 1 - u * u)
        lift = pose.smile * size * u * u
        x = cx + u * half
        up.append((x, cy - pose.upper * size * base ** pose.upper_shape - lift))
        lo.append((x, cy + pose.lower * size * base ** pose.lower_shape - lift))
    return up, lo


def _hex(c) -> tuple:
    if isinstance(c, str):
        c = c.lstrip("#")
        return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))
    return tuple(c)


def parse_style(mouth=None, teeth=None, tongue=None, outline=None) -> MouthStyle:
    s = MouthStyle()
    return MouthStyle(
        mouth=_hex(mouth) if mouth else s.mouth,
        teeth=_hex(teeth) if teeth else s.teeth,
        tongue=_hex(tongue) if tongue else s.tongue,
        outline=_hex(outline) if outline else (_hex(mouth) if mouth else s.outline),
    )


@lru_cache(maxsize=4096)
def _render_cached(key: tuple, width_px: int, style: MouthStyle) -> Image.Image:
    pose = MouthPose(*key)
    size = width_px * SUPERSAMPLE
    up, lo = _curve(pose, size)
    blob = up + lo[::-1]

    blob_mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(blob_mask).polygon(blob, fill=255)

    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.polygon(blob, fill=style.mouth + (255,))

    def clipped_fill(poly, color):
        m = Image.new("L", (size, size), 0)
        ImageDraw.Draw(m).polygon(poly, fill=255)
        m = Image.fromarray(_and(m, blob_mask))
        img.paste(Image.new("RGBA", (size, size), color + (255,)), (0, 0), m)

    stroke = max(2, int(STROKE * size * pose.press))
    inset = stroke / 2  # the outline covers this much of every edge
    opening = (pose.upper + pose.lower) * size
    if pose.tongue > 0 and opening > 1:
        cx = size / 2
        tw = size * SPAN / 2 * pose.width * 0.62
        th = opening * pose.tongue
        if pose.tongue_up > 0.5:
            # tongue tip raised behind the top teeth (L, TH)
            top_y = min(y for _, y in up) + inset + pose.top_teeth * size * 0.5
            bottom_y = max(y for _, y in lo)
            box = (cx - tw * 0.5, top_y, cx + tw * 0.5, bottom_y + opening * 0.4)
        else:
            bottom_y = max(y for _, y in lo)
            box = (cx - tw, bottom_y - th, cx + tw, bottom_y + th)
        m = Image.new("L", (size, size), 0)
        ImageDraw.Draw(m).ellipse(box, fill=255)
        m = Image.fromarray(_and(m, blob_mask))
        img.paste(Image.new("RGBA", (size, size), style.tongue + (255,)), (0, 0), m)

    if pose.top_teeth > 0:
        t = pose.top_teeth * size + inset
        clipped_fill(up + [(x, y + t) for x, y in up[::-1]], style.teeth)
    if pose.bottom_teeth > 0:
        t = pose.bottom_teeth * size + inset
        clipped_fill(lo + [(x, y - t) for x, y in lo[::-1]], style.teeth)

    # round-jointed outline: a thick line plus a dot at every point
    ring = blob + [blob[0]]
    draw.line(ring, fill=style.outline + (255,), width=stroke)
    r = stroke / 2
    for x, y in ring:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=style.outline + (255,))

    return img.resize((width_px, width_px), Image.LANCZOS)


def _and(a: Image.Image, b: Image.Image):
    import numpy as np
    return np.minimum(np.asarray(a), np.asarray(b))


def render(pose: MouthPose, width_px: int, style: MouthStyle = MouthStyle()) -> Image.Image:
    """Return an RGBA sprite, width_px square. The lip line sits at CENTER_Y."""
    return _render_cached(pose.key(), int(width_px), style)


def contact_sheet(width_px: int = 220, style: MouthStyle = MouthStyle(), bg=(236, 196, 160)) -> Image.Image:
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
