"""openlipsync command line."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__, media
from .mouth import contact_sheet, parse_style
from .render import Placement, SpritePack, composite, composite_rgba, grid_frame, poses, sprite_for
from .timing import Timeline, build


def _timeline(args, fps: float) -> Timeline:
    if getattr(args, "timeline", None):
        return Timeline.load(args.timeline, fps)
    tl = build(args.audio, fps, engine=args.engine, model=args.whisper_model,
               language=args.language, lead=args.lead)
    if getattr(args, "save_timeline", None):
        tl.save(args.save_timeline)
    return tl


def _style(args):
    return parse_style(args.mouth_color, args.teeth_color, args.tongue_color, args.outline_color)


def _progress(i: int, n: int, t0: float) -> None:
    if i % 30 == 0 or i == n:
        rate = i / max(1e-6, time.time() - t0)
        print(f"\r  frame {i}/{n}  ({rate:.0f} fps)", end="", file=sys.stderr, flush=True)


def cmd_sync(args) -> None:
    src = args.video
    info = media.probe(src)
    if "width" not in info:
        raise SystemExit(f"{src} has no video or image in it")
    fps = args.fps or (info["fps"] if not media.is_image(src) else 30.0)
    W, H = info["width"], info["height"]
    tl = _timeline(args, fps)
    n = len(tl.shapes)
    place = Placement(W, H, args.x, args.y, args.mouth_width, args.angle, args.keys)
    style = _style(args)
    print(f"openlipsync: {n} frames at {fps:g} fps, engine={tl.engine}, words={len(tl.words)}", file=sys.stderr)
    writer = media.Writer(args.output, W, H, fps, args.audio)
    t0 = time.time()
    frames = media.read_frames(src, W, H, fps, n / fps, loop=not args.no_loop)
    last = None
    pack = SpritePack(args.sprites) if args.sprites else None
    for i, pose in enumerate(poses(tl, args.smooth, args.open)):
        frame = next(frames, None)
        if frame is None:  # source ended (--no-loop): hold the last frame
            frame = last.copy() if last is not None else np.zeros((H, W, 3), np.uint8)
        last = frame
        p = place.at(i / fps)
        sprite, ax, ay = pack.get(tl.shapes[i], p) if pack else sprite_for(pose, p, style)
        writer.write(composite(frame, sprite, p.x, p.y, ax, ay))
        _progress(i + 1, n, t0)
    writer.close()
    print(f"\nopenlipsync: wrote {args.output}", file=sys.stderr)


def cmd_mouth(args) -> None:
    W, H = (int(v) for v in args.size.lower().split("x"))
    fps = args.fps or 30.0
    tl = _timeline(args, fps)
    n = len(tl.shapes)
    style = _style(args)
    place = Placement(W, H, 0.5, 0.5, args.mouth_width, 0.0)
    alpha = args.background in ("transparent", "none")
    out = Path(args.output)
    if alpha and out.suffix.lower() not in (".mov", ".webm"):
        raise SystemExit("transparent output needs a .mov (ProRes 4444) or .webm (VP9) file")
    writer = media.Writer(out, W, H, fps, args.audio, alpha=alpha)
    bg = None if alpha else np.array(parse_style(args.background).mouth, np.uint8)
    t0 = time.time()
    pack = SpritePack(args.sprites) if args.sprites else None
    for i, pose in enumerate(poses(tl, args.smooth, args.open)):
        p = place.at(i / fps)
        sprite, ax, ay = pack.get(tl.shapes[i], p) if pack else sprite_for(pose, p, style)
        if alpha:
            canvas = np.zeros((H, W, 4), np.uint8)
            writer.write(composite_rgba(canvas, sprite, p.x, p.y, ax, ay))
        else:
            canvas = np.empty((H, W, 3), np.uint8)
            canvas[:] = bg
            writer.write(composite(canvas, sprite, p.x, p.y, ax, ay))
        _progress(i + 1, n, t0)
    writer.close()
    print(f"\nopenlipsync: wrote {out}", file=sys.stderr)


def cmd_timeline(args) -> None:
    args.save_timeline = args.output
    args.timeline = None
    tl = _timeline(args, args.fps or 30.0)
    print(f"openlipsync: {len(tl.cues())} cues, {len(tl.words)} words -> {args.output}", file=sys.stderr)


def cmd_library(args) -> None:
    if args.export:
        out = Path(args.export)
        out.mkdir(parents=True, exist_ok=True)
        from .mouth import SHAPES, SHAPE_ORDER, render
        for name in SHAPE_ORDER:
            render(SHAPES[name], args.size, _style(args)).save(out / f"{name}.png")
        print(f"openlipsync: wrote {len(SHAPE_ORDER)} PNGs to {out}/ (edit them and pass --sprites {out})", file=sys.stderr)
        return
    contact_sheet(args.size, _style(args)).save(args.output)
    print(f"openlipsync: wrote {args.output}", file=sys.stderr)


def cmd_frame(args) -> None:
    info = media.probe(args.video)
    W, H = info["width"], info["height"]
    frame = next(media.read_frames(args.video, W, H, 1.0, args.at + 1, loop=False), None)
    if args.at > 0:
        for f in media.read_frames(args.video, W, H, 1.0, args.at + 1, loop=False):
            frame = f
    grid_frame(frame).save(args.output)
    print(f"openlipsync: wrote {args.output} ({W}x{H}). Read --x/--y off the grid.", file=sys.stderr)


def _common_audio(p):
    p.add_argument("--engine", choices=["auto", "whisper", "energy"], default="auto",
                   help="auto = whisper if installed, else energy")
    p.add_argument("--whisper-model", help="ggml model name (base.en, small.en...) or path to a .bin")
    p.add_argument("--language", default="en", help="spoken language for whisper ('auto' to detect)")
    p.add_argument("--lead", type=float, default=0.04,
                   help="show each mouth shape this many seconds before its sound (animators lead by 1-2 frames)")
    p.add_argument("--timeline", help="reuse a timeline JSON instead of analysing the audio")
    p.add_argument("--save-timeline", help="also write the timeline JSON here")
    p.add_argument("--fps", type=float, help="frame rate (default: the video's, or 30)")


def _common_look(p):
    p.add_argument("--smooth", type=float, default=0.25, help="0 = snap between shapes, 0.6 = soft")
    p.add_argument("--open", type=float, default=1.0, help="scale how wide the mouth opens")
    p.add_argument("--mouth-color", help="hex, default near-black")
    p.add_argument("--teeth-color", help="hex, default white")
    p.add_argument("--tongue-color", help="hex")
    p.add_argument("--outline-color", help="hex, default = mouth colour")
    p.add_argument("--sprites", help="folder of your own mouth PNGs named after the shapes (rest.png, ah.png...)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="openlipsync", description="Cartoon-mouth lip sync for any video and any audio.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("sync", help="put a talking mouth on a video or image, driven by new audio")
    p.add_argument("video", help="video or still image")
    p.add_argument("audio", help="the new voice (wav, mp3, m4a...)")
    p.add_argument("-o", "--output", default="lipsync.mp4")
    p.add_argument("--x", type=float, default=0.5, help="mouth centre x (0-1 = fraction of width, >1 = pixels)")
    p.add_argument("--y", type=float, default=0.62, help="mouth centre y (0-1 = fraction of height, >1 = pixels)")
    p.add_argument("--mouth-width", type=float, default=0.2, help="mouth size (fraction of frame width, or pixels)")
    p.add_argument("--angle", type=float, default=0.0, help="tilt in degrees")
    p.add_argument("--keys", help="JSON keyframes [{t, x, y, width, angle}] for a moving mouth")
    p.add_argument("--no-loop", action="store_true", help="hold the last frame instead of looping a short video")
    _common_audio(p)
    _common_look(p)
    p.set_defaults(func=cmd_sync)

    p = sub.add_parser("mouth", help="render just the mouth (transparent .mov/.webm, or a solid colour)")
    p.add_argument("audio")
    p.add_argument("-o", "--output", default="mouth.mov")
    p.add_argument("--size", default="512x512")
    p.add_argument("--mouth-width", type=float, default=0.8)
    p.add_argument("--background", default="transparent", help="'transparent' or a hex colour like 00ff00")
    _common_audio(p)
    _common_look(p)
    p.set_defaults(func=cmd_mouth)

    p = sub.add_parser("timeline", help="analyse audio into a timeline JSON (words + mouth cues)")
    p.add_argument("audio")
    p.add_argument("-o", "--output", default="timeline.json")
    _common_audio(p)
    p.set_defaults(func=cmd_timeline)

    p = sub.add_parser("library", help="draw every mouth shape on one sheet")
    p.add_argument("-o", "--output", default="mouth-library.png")
    p.add_argument("--size", type=int, default=220)
    p.add_argument("--export", help="instead of a sheet, write one PNG per shape into this folder (a sprite pack to edit)")
    _common_look(p)
    p.set_defaults(func=cmd_library)

    p = sub.add_parser("frame", help="grab a frame with a placement grid, to pick --x/--y")
    p.add_argument("video")
    p.add_argument("--at", type=float, default=0.0, help="time in seconds")
    p.add_argument("-o", "--output", default="frame-grid.png")
    p.set_defaults(func=cmd_frame)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
