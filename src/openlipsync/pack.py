"""Turn your own mouth art into a sprite pack the lip sync can use.

    openlipsync pack my-mouths/            a folder of images (any names)
    openlipsync pack smile.png             a single picture
    openlipsync pack mouth-loop.mp4        a video of an animated mouth

The result is a folder of transparent PNGs, one per mouth shape and view
(rest.png, ah.png, ah_34_right.png, ...), in the same layout as the built-in
mouths, plus preview.jpg. Pass it to sync with --sprites.

How the art becomes a library:

1. Cut out. A transparent PNG keeps its own alpha. Anything else has its plain
   background removed: the colour around the border is taken as background and
   cleared, but only where it's connected to the edge, so white teeth inside a
   black mouth stay.
2. Measure. Each cut-out mouth gets its width and how open it is (its height,
   measured against the widest mouth).
3. Assign. Files already named after a shape (ah.png, mouth_oo.png) keep that
   shape. Otherwise each of the nine shapes takes the picture or video frame
   whose openness and width best match it: rest is the most closed, ah the most
   open, oo and oh are the narrow round ones, ee the wide flat one. With a single
   picture, every shape is made by stretching or squashing that one drawing.
4. Line up. Every mouth is scaled by the same factor (the widest becomes 74% of
   the canvas), centred, and placed so its top sits just above the lip line at
   42% height, with open mouths dropping downward like a jaw.
5. Turn. Three-quarter and side-profile views are made by squeezing the far side
   of each front drawing and stretching the near side, the same way the built-in
   mouth turns. Left views are mirrored from these at render time.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .mouth import CENTER_Y

SHAPES = ["rest", "mbp", "ee", "eh", "ah", "oh", "oo", "fv", "l"]
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi"}

# where each shape sits among the art: how open it is (0 = the most closed art,
# 1 = the most open) and how wide (1 = the widest art)
TARGET = {"rest": (0.0, 0.8), "mbp": (0.0, 0.75), "fv": (0.2, 0.8), "ee": (0.3, 1.0),
          "eh": (0.55, 0.9), "l": (0.6, 0.85), "ah": (1.0, 0.95), "oh": (0.8, 0.6), "oo": (0.45, 0.45)}
# with one picture: the shape's height/width ratio and width, relative to the picture
SINGLE = {"rest": (0.12, 1.0), "mbp": (0.07, 0.95), "fv": (0.25, 1.0), "ee": (0.35, 1.05),
          "eh": (0.5, 1.0), "l": (0.55, 0.95), "ah": (0.75, 1.0), "oh": (0.9, 0.7), "oo": (0.85, 0.5)}
# three-quarter and profile views: how much the left (near) and right (far) halves are
# stretched, for a face turned toward frame right. Measured from the built-in mouths.
VIEW_WARP = {"34_right": (1.17, 0.56), "profile_right": (0.91, 0.06)}
WIDEST = 0.74


def _load_sources(inputs: list[str], fps: float) -> list[tuple[str, Image.Image]]:
    out = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            out += _load_sources(sorted(str(q) for q in p.iterdir() if q.suffix.lower() in IMAGE_EXT | VIDEO_EXT), fps)
        elif p.suffix.lower() in VIDEO_EXT:
            out += [(f"{p.stem}@{i}", im) for i, im in enumerate(_video_frames(p, fps))]
        elif p.suffix.lower() in IMAGE_EXT:
            out.append((p.stem, Image.open(p).convert("RGBA")))
        else:
            raise SystemExit(f"openlipsync pack: don't know what to do with {item}")
    return out


def _video_frames(path: Path, fps: float, max_side: int = 640) -> list[Image.Image]:
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    w, h = (int(v) for v in probe.stdout.strip().split(",")[:2])
    s = min(1.0, max_side / max(w, h))
    w, h = int(w * s) // 2 * 2, int(h * s) // 2 * 2
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps={fps},scale={w}:{h}",
                          "-f", "rawvideo", "-pix_fmt", "rgba", "-"], capture_output=True).stdout
    n = len(raw) // (w * h * 4)
    arr = np.frombuffer(raw[: n * w * h * 4], np.uint8).reshape(n, h, w, 4)
    return [Image.fromarray(a.copy()) for a in arr]


def cut_out(img: Image.Image, tolerance: float = 40.0) -> Image.Image | None:
    """The mouth on a transparent background, cropped to it (None if nothing's there)."""
    a = np.array(img.convert("RGBA"))
    alpha = a[..., 3].astype(np.float32)
    border = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
    if np.median(border) > 250:               # no transparency: clear the plain background
        rgb = a[..., :3].astype(np.float32)
        edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        bg = np.median(edge, 0)
        dist = np.abs(rgb - bg).sum(-1)
        near = dist < tolerance
        # background = near-bg pixels connected to the border (flood fill by repeated growing)
        region = np.zeros_like(near)
        region[0], region[-1], region[:, 0], region[:, -1] = near[0], near[-1], near[:, 0], near[:, -1]
        while True:
            grown = region.copy()
            grown[1:] |= region[:-1]; grown[:-1] |= region[1:]
            grown[:, 1:] |= region[:, :-1]; grown[:, :-1] |= region[:, 1:]
            grown &= near
            if (grown == region).all():
                break
            region = grown
        soft = np.clip((dist - tolerance * 0.5) / (tolerance * 0.5), 0, 1)   # anti-aliased edge
        alpha = np.where(region, 0, 255).astype(np.float32)
        edge_band = region & (dist > tolerance * 0.5)
        alpha[edge_band] = soft[edge_band] * 255
        a = a.copy()
        a[..., 3] = alpha.astype(np.uint8)
    ys, xs = np.nonzero(a[..., 3] > 24)
    if len(xs) < 20:
        return None
    return Image.fromarray(a).crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


def _named_shape(name: str) -> str | None:
    low = name.lower()
    for token in sorted(SHAPES, key=len, reverse=True):
        parts = low.replace("-", "_").replace(" ", "_").split("_")
        if token in parts or low == token:
            return token
    return None


def assign(cuts: list[tuple[str, Image.Image]]) -> dict[str, tuple[Image.Image, str]]:
    """shape -> (cut-out, where it came from)."""
    named = {}
    for name, im in cuts:
        s = _named_shape(name)
        if s and s not in named:
            named[s] = (im, name)
    if len(cuts) == 1 and not named:
        name, im = cuts[0]
        out = {}
        for s, (ratio, wf) in SINGLE.items():
            w = max(4, int(round(im.width * wf)))
            h = max(3, int(round(im.width * ratio * wf)))
            out[s] = (im.resize((w, h), Image.LANCZOS), f"{name} stretched")
        return out
    # openness = how tall the mouth is, measured against the widest mouth (a round "oh"
    # is tall for its width but not as open as a wide "ah")
    wd = np.array([im.width for _, im in cuts], float)
    op = np.array([im.height for _, im in cuts], float) / wd.max()
    o = (op - op.min()) / max(1e-6, op.max() - op.min())
    wr = wd / wd.max()
    out = dict(named)
    for s, (to, tw) in TARGET.items():
        if s in out:
            continue
        best = int(np.argmin((o - to) ** 2 + 0.5 * (wr - tw) ** 2))
        out[s] = (cuts[best][1], cuts[best][0])
    # a pressed mbp from a plain closed mouth: squash it a little
    if "mbp" not in named and out["mbp"][1] == out["rest"][1]:
        im = out["rest"][0]
        out["mbp"] = (im.resize((im.width, max(3, int(im.height * 0.7))), Image.LANCZOS), out["rest"][1] + " pressed")
    return out


def _place(im: Image.Image, scale: float, size: int, rest_h: float) -> Image.Image:
    w = max(2, int(round(im.width * scale)))
    h = max(2, int(round(im.height * scale)))
    if w > size * 0.98 or h > size * 0.9:                 # never overflow the canvas
        k = min(size * 0.98 / w, size * 0.9 / h)
        w, h = max(2, int(w * k)), max(2, int(h * k))
    im = im.resize((w, h), Image.LANCZOS)
    lip = CENTER_Y * size
    top = lip - (0.27 * h + 0.03 * size)
    top = min(max(0, top), size - h)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.alpha_composite(im, (int(round((size - w) / 2)), int(round(top))))
    return canvas


def turn_view(front: Image.Image, near: float, far: float) -> Image.Image:
    """Squeeze the far (right) half toward the centre and stretch the near (left) half."""
    a = np.array(front).astype(np.float32)
    h, w = a.shape[:2]
    c = w / 2
    xo = np.arange(w, dtype=np.float32) + 0.5
    src = np.where(xo < c, c + (xo - c) / near, c + (xo - c) / max(far, 1e-3)) - 0.5
    valid = (src >= 0) & (src <= w - 1)
    x0 = np.clip(np.floor(src).astype(int), 0, w - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    t = (src - x0)[None, :, None]
    out = a[:, x0] * (1 - t) + a[:, x1] * t
    out[:, ~valid] = 0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def make_pack(inputs: list[str], out_dir: str, size: int = 400, fps: float = 8.0,
              tolerance: float = 40.0, views: bool = True) -> dict[str, str]:
    sources = _load_sources(inputs, fps)
    if not sources:
        raise SystemExit("openlipsync pack: no images or video frames found")
    cuts = [(n, c) for n, im in sources if (c := cut_out(im, tolerance)) is not None]
    if not cuts:
        raise SystemExit("openlipsync pack: couldn't find a mouth in the input (is the background plain?)")
    chosen = assign(cuts)
    widest = max(im.width for im, _ in chosen.values())
    scale = WIDEST * size / widest
    rest_h = chosen["rest"][0].height * scale
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()
    fronts = {}
    for s in SHAPES:
        fronts[s] = _place(chosen[s][0], scale, size, rest_h)
        fronts[s].save(out / f"{s}.png")
        if views:
            for view, (near, far) in VIEW_WARP.items():
                turn_view(fronts[s], near, far).save(out / f"{s}_{view}.png")
    _preview(fronts, out / "preview.jpg", views)
    return {s: chosen[s][1] for s in SHAPES}


def _preview(fronts: dict, path: Path, views: bool, cell: int = 160) -> None:
    rows = [("front", None)] + ([(v, VIEW_WARP[v]) for v in VIEW_WARP] if views else [])
    sheet = Image.new("RGB", (cell * len(SHAPES), cell * len(rows)), (236, 232, 224))
    for r, (_, warp) in enumerate(rows):
        for c, s in enumerate(SHAPES):
            im = fronts[s] if warp is None else turn_view(fronts[s], *warp)
            sheet.paste(im.resize((cell, cell), Image.LANCZOS), (c * cell, r * cell), im.resize((cell, cell), Image.LANCZOS))
    sheet.save(path, quality=90)


def main(args) -> None:
    mapping = make_pack(args.inputs, args.output, args.size, args.fps, args.tolerance, not args.front_only)
    for s, src in mapping.items():
        print(f"  {s:5s} <- {src}", file=sys.stderr)
    print(f"openlipsync: wrote a sprite pack to {args.output}/ (see preview.jpg). "
          f"Use it with: openlipsync sync VIDEO AUDIO --sprites {args.output}", file=sys.stderr)
