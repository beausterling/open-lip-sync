"""openlipsync command line."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import __version__, media
from .mouth import contact_sheet, parse_style
from .render import (Place, Placement, SpritePack, composite, composite_rgba, MouthCover, PatchCover, debug_mark,
                     parse_turns, turn_at,
                     grid_frame, poses, sprite_for)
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
    return parse_style(args.mouth_color, args.teeth_color, args.tongue_color)


def _progress(i: int, n: int, t0: float) -> None:
    if i % 30 == 0 or i == n:
        rate = i / max(1e-6, time.time() - t0)
        print(f"\r  frame {i}/{n}  ({rate:.0f} fps)", end="", file=sys.stderr, flush=True)


def _track(args, src, W, H, fps, n):
    """Returns (list of Place per frame or None, raw track or None)."""
    from . import track as trk
    mode = args.track
    if mode == "auto":
        if args.person or args.pick:
            mode = "face"
        else:
            mode = "none" if (args.x is not None or args.y is not None or args.keys) else "face"
    if (args.person or args.pick) and mode != "face":
        raise SystemExit("--person and --pick pick a face; for an animal or object use --track point --x .. --y .. --at ..")
    if args.track_file:
        raw = trk.load(args.track_file)
    elif mode == "none":
        return None, None
    else:
        t0 = time.time()
        label = "face" if mode == "face" else "point"
        prog = lambda i, k: (i % 30 == 0 or i == k) and print(  # noqa: E731
            f"\r  tracking {label} {i}/{k} ({i / max(1e-6, time.time() - t0):.0f} fps)",
            end="", file=sys.stderr, flush=True)
        if mode == "face":
            pick = None
            if args.pick:
                px, py = (float(v) for v in args.pick.split(","))
                pick = (px * W if px <= 1 else px, py * H if py <= 1 else py, args.at)
            raw = trk.track_face(src, W, H, fps, n, loop=not args.no_loop, progress=prog,
                                 person=args.person, pick=pick)
        else:
            x = (args.x if args.x is not None else 0.5)
            y = (args.y if args.y is not None else 0.62)
            x, y = (x * W if x <= 1 else x), (y * H if y <= 1 else y)
            w = args.mouth_width if args.mouth_width is not None else 0.2
            w = w * W if w <= 1 else w
            raw = trk.track_point(src, W, H, fps, n, x, y, w, loop=not args.no_loop, progress=prog, at=args.at)
        print("", file=sys.stderr)
        if args.save_track:
            trk.save(raw, args.save_track)
    if raw["mode"] == "face" and raw["found"] < 0.15 * max(1, len(raw["frames"]) or n):
        if args.track == "face":
            raise SystemExit(f"face tracking found a face in only {raw['found']} frames")
        print(f"openlipsync: no face found ({raw['found']} frames); placing the mouth by --x/--y instead. "
              "For animals and objects try --track point --x .. --y ..", file=sys.stderr)
        return None, None
    if raw["mode"] == "face" and raw.get("people") and len(raw["people"]) > 1:
        print(f"openlipsync: {len(raw['people'])} people found; following person {raw['person']} "
              "(see them all with `openlipsync people`; choose with --person N or --pick X,Y --at T)", file=sys.stderr)
    if raw["mode"] == "point":
        print(f"openlipsync: subject followed on {raw['found']}/{len(raw['frames'])} frames "
              "(the mouth is hidden where it's out of shot)", file=sys.stderr)
    places = [Place(**p) if p else None for p in trk.placements(raw, args.mouth_scale, args.profile_at)]
    if raw.get("cuts"):
        print(f"openlipsync: {len(raw['cuts'])} cuts found; the mouth jumps to the new spot at each one", file=sys.stderr)
    while len(places) < n:
        places.append(places[-1])
    return places, raw


def cmd_sync(args) -> None:
    src = args.video
    info = media.probe(src)
    if "width" not in info:
        raise SystemExit(f"{src} has no video or image in it")
    fps = args.fps or (info["fps"] if not media.is_image(src) else 30.0)
    W, H = info["width"], info["height"]
    tl = _timeline(args, fps)
    n = len(tl.shapes)
    tracked, raw = _track(args, src, W, H, fps, n)
    place = Placement(W, H, args.x if args.x is not None else 0.5, args.y if args.y is not None else 0.62,
                      args.mouth_width if args.mouth_width is not None else 0.2, args.angle, args.keys, args.turn)
    style = _style(args)
    cover = bool(raw and raw["mode"] == "face" and not args.no_cover)
    coverer = MouthCover()
    # an animal or object: soften its real mouth under the cartoon (point tracking by
    # default; a still picture or fixed placement only with --cover)
    patch = PatchCover() if (not args.no_cover and ((raw and raw["mode"] == "point") or args.cover)) else None
    turns = parse_turns(args.turns)
    cut_set = set(raw.get("cuts", [])) if raw else set()
    print(f"openlipsync: {n} frames at {fps:g} fps, engine={tl.engine}, words={len(tl.words)}, "
          f"placement={'tracked ' + raw['mode'] if raw else 'fixed'}", file=sys.stderr)
    audio_out = args.audio
    if args.keep_audio and info.get("has_audio"):
        # keep the video's own sound (e.g. the other character's lines from an earlier run) under the new voice
        import subprocess, tempfile
        audio_out = str(Path(tempfile.mkdtemp(prefix="ols-")) / "mix.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-i", str(args.audio), "-filter_complex",
                        "[0:a][1:a]amix=inputs=2:duration=longest:normalize=0[a]", "-map", "[a]", audio_out], check=True)
    writer = media.Writer(args.output, W, H, fps, audio_out)
    t0 = time.time()
    frames = media.read_frames(src, W, H, fps, n / fps, loop=not args.no_loop)
    last = None
    pack = SpritePack(args.sprites) if args.sprites else None
    for i, pose in enumerate(poses(tl, args.smooth, args.open)):
        frame = next(frames, None)
        if frame is None:  # source ended (--no-loop): hold the last frame
            frame = last.copy() if last is not None else np.zeros((H, W, 3), np.uint8)
        last = frame
        p = tracked[i] if tracked else place.at(i / fps)
        if p is not None and turns:
            p = replace(p, turn=turn_at(turns, i / fps))
        if i in cut_set:
            coverer.reset()
        if cover and i < len(raw["lips"]) and raw["lips"][i]:
            frame = coverer.apply(frame, raw["lips"][i], p.turn if p else 0.0, p.angle if p else 0.0)
        if patch is not None and p is not None:
            frame = patch.apply(frame, p)
        if p is None or args.cover_only:  # no face in this shot (or only checking the cover): no mouth
            writer.write(frame)
            _progress(i + 1, n, t0)
            continue
        sprite, ax, ay = pack.get(tl.shapes[i], p) if pack else sprite_for(pose, p, style)
        out = composite(frame, sprite, p.x, p.y, ax, ay)
        if args.debug:
            lost = bool(raw and i < len(raw["frames"]) and raw["frames"][i].get("lost"))
            out = debug_mark(out, p, lost)
        writer.write(out)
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
        from .mouth import SHAPES, SHAPE_ORDER, VIEWS, render
        count = 0
        for name in SHAPE_ORDER:
            for view, turn in VIEWS.items():
                suffix = "" if view == "front" else f"_{view}"
                render(SHAPES[name], args.size, _style(args), turn).save(out / f"{name}{suffix}.png")
                count += 1
        print(f"openlipsync: wrote {count} PNGs to {out}/ (edit them and pass --sprites {out})", file=sys.stderr)
        return
    contact_sheet(args.size, _style(args), views=not args.front_only).save(args.output)
    print(f"openlipsync: wrote {args.output}", file=sys.stderr)


def cmd_frame(args) -> None:
    info = media.probe(args.video)
    W, H = info["width"], info["height"]
    from .render import _frame_at
    # the exact moment --at refers to (sync counts time the same way)
    frame = _frame_at(args.video, W, H, args.at) if not media.is_image(args.video) else \
        next(media.read_frames(args.video, W, H, 1.0, 1.0, loop=False))
    grid_frame(frame).save(args.output)
    print(f"openlipsync: wrote {args.output} ({W}x{H}). Read --x/--y off the grid.", file=sys.stderr)


def cmd_people(args) -> None:
    from . import track as trk
    from .render import people_sheet
    info = media.probe(args.video)
    if "width" not in info:
        raise SystemExit(f"{args.video} has no video in it")
    W, H = info["width"], info["height"]
    fps = args.fps or (info["fps"] if not media.is_image(args.video) else 30.0)
    dur = info["duration"] if not media.is_image(args.video) else 1.0 / fps
    n = max(1, int(dur * fps))
    t0 = time.time()
    prog = lambda i, k: (i % 30 == 0 or i == k) and print(  # noqa: E731
        f"\r  finding faces {i}/{k} ({i / max(1e-6, time.time() - t0):.0f} fps)", end="", file=sys.stderr, flush=True)
    groups, cuts, m = trk.detect_people(args.video, W, H, fps, n, loop=False, progress=prog)
    print("", file=sys.stderr)
    from . import people as ppl
    info_p = ppl.summary(groups, fps, W, H)
    if not info_p:
        print("openlipsync: no faces found. For animals and objects use --track point (see `openlipsync frame`).",
              file=sys.stderr)
    else:
        people_sheet(args.video, W, H, info_p).save(args.output)
        print(f"openlipsync: {len(info_p)} people -> {args.output}", file=sys.stderr)
    import json
    print(json.dumps({"people": info_p, "cuts_at": [round(c / fps, 2) for c in cuts]}, indent=1))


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
    p.add_argument("--sprites", help="folder of your own mouth PNGs named after the shapes (rest.png, ah.png...)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="openlipsync", description="Cartoon-mouth lip sync for any video and any audio.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("sync", help="put a talking mouth on a video or image, driven by new audio")
    p.add_argument("video", help="video or still image")
    p.add_argument("audio", help="the new voice (wav, mp3, m4a...)")
    p.add_argument("-o", "--output", default="lipsync.mp4")
    p.add_argument("--track", choices=["auto", "face", "point", "none"], default="auto",
                   help="auto = follow a face unless you give --x/--y; point = follow the spot at --x/--y "
                        "(animals, objects, drawings); none = fixed placement")
    p.add_argument("--mouth-scale", type=float, default=1.0, help="with face tracking: mouth size vs the face")
    p.add_argument("--profile-at", type=float, default=70.0,
                   help="with face tracking: measured head turn (deg) that counts as a full profile")
    p.add_argument("--person", type=int, help="with several people: follow person N, numbered by `openlipsync people` "
                   "(default 1 = the one on screen most)")
    p.add_argument("--pick", help="follow the face nearest this spot, X,Y (fractions or pixels), seen at --at seconds")
    p.add_argument("--at", type=float, default=0.0,
                   help="time in seconds that --pick, or --x/--y with --track point, refer to (default 0)")
    p.add_argument("--no-cover", action="store_true", help="keep the real mouth visible (by default it is hidden: lips on a face, a soft patch on an animal)")
    p.add_argument("--save-track", help="write the tracking data to this JSON")
    p.add_argument("--track-file", help="reuse tracking data from --save-track instead of tracking again")
    p.add_argument("--debug", action="store_true", help="draw the tracked point, turn and size on the video")
    p.add_argument("--cover-only", action="store_true", help="render only the lip cover, no cartoon mouth (to check it)")
    p.add_argument("--x", type=float, help="mouth centre x (0-1 = fraction of width, >1 = pixels)")
    p.add_argument("--y", type=float, help="mouth centre y (0-1 = fraction of height, >1 = pixels)")
    p.add_argument("--mouth-width", type=float, help="mouth size (fraction of frame width, or pixels); default 0.2")
    p.add_argument("--angle", type=float, default=0.0, help="tilt in degrees")
    p.add_argument("--turn", type=float, default=0.0,
                   help="fixed head turn in degrees (+ = facing frame right): 45 = 3/4 view, 90 = profile")
    p.add_argument("--keys", help="JSON keyframes [{t, x, y, width, angle, turn}] for a moving mouth")
    p.add_argument("--turns", help="head turn over time for an animal, object or picture, as seconds:degrees, "
                   "e.g. 0:0,3:-45,5:-90 (+ = facing frame right; 45 = 3/4 view, 90 = profile; eased in between)")
    p.add_argument("--cover", action="store_true",
                   help="soften the real mouth under the cartoon in a still picture (point tracking does this by default)")
    p.add_argument("--no-loop", action="store_true", help="hold the last frame instead of looping a short video")
    p.add_argument("--keep-audio", action="store_true",
                   help="mix the video's own sound under the new voice (for a second character in a dialogue)")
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
    p.add_argument("--export", help="instead of a sheet, write one PNG per shape and view into this folder (a sprite pack to edit)")
    p.add_argument("--front-only", action="store_true", help="sheet with only the front view")
    _common_look(p)
    p.set_defaults(func=cmd_library)

    p = sub.add_parser("pack", help="turn your own mouth art (images, one picture, or a video) into a sprite pack")
    p.add_argument("inputs", nargs="+", help="image files, a folder of images, or a video of a mouth")
    p.add_argument("-o", "--output", default="my-mouth", help="folder to write the pack into")
    p.add_argument("--size", type=int, default=400, help="canvas size of each PNG")
    p.add_argument("--fps", type=float, default=8.0, help="frames per second sampled from a video")
    p.add_argument("--tolerance", type=float, default=40.0, help="how far a colour can be from the background and still be cleared")
    p.add_argument("--front-only", action="store_true", help="skip the generated 3/4 and profile views")
    p.set_defaults(func=lambda a: __import__("openlipsync.pack", fromlist=["main"]).main(a))

    p = sub.add_parser("people", help="find everyone in a video and number them, to pick one with --person N")
    p.add_argument("video")
    p.add_argument("-o", "--output", default="people.png", help="contact sheet with each person's number")
    p.add_argument("--fps", type=float, help="frames per second to analyse (default: the video's)")
    p.set_defaults(func=cmd_people)

    p = sub.add_parser("frame", help="grab a frame with a placement grid, to pick --x/--y")
    p.add_argument("video")
    p.add_argument("--at", type=float, default=0.0, help="time in seconds")
    p.add_argument("-o", "--output", default="frame-grid.png")
    p.set_defaults(func=cmd_frame)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
