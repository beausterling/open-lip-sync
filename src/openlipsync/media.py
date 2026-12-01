"""Thin ffmpeg wrappers: probe, read frames, write video with audio."""

from __future__ import annotations

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def need(binary: str) -> str:
    path = shutil.which(binary)
    if not path:
        raise SystemExit(f"openlipsync needs `{binary}` on your PATH (macOS: brew install ffmpeg).")
    return path


def is_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXT


def probe(path: str | Path) -> dict:
    need("ffprobe")
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    info = json.loads(out)
    v = next((s for s in info["streams"] if s.get("codec_type") == "video"), None)
    a = next((s for s in info["streams"] if s.get("codec_type") == "audio"), None)
    res = {"duration": float(info["format"].get("duration") or 0), "has_audio": a is not None}
    if v:
        w, h = int(v["width"]), int(v["height"])
        rot = 0
        for sd in v.get("side_data_list", []) or []:
            rot = int(sd.get("rotation", 0) or 0)
        if abs(rot) in (90, 270):
            w, h = h, w
        fps = float(Fraction(v.get("avg_frame_rate") or "0/1")) if v.get("avg_frame_rate", "0/0") != "0/0" else 0
        res.update(width=w, height=h, fps=fps or 30.0)
    return res


def audio_duration(path: str | Path) -> float:
    return probe(path)["duration"]


def load_audio(path: str | Path, sr: int = 16000) -> np.ndarray:
    need("ffmpeg")
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def write_wav16k(path_in: str | Path, path_out: str | Path) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(path_in), "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(path_out)],
        check=True,
    )


def read_frames(path: str | Path, width: int, height: int, fps: float, duration: float, loop: bool = True):
    """Yield RGB frames (H, W, 3 uint8) for `duration` seconds, looping the source if it's short."""
    cmd = ["ffmpeg", "-v", "error"]
    if is_image(path):
        cmd += ["-loop", "1"]
    elif loop:
        cmd += ["-stream_loop", "-1"]
    cmd += ["-i", str(path), "-t", f"{duration:.3f}", "-r", f"{fps}",
            "-vf", f"scale={width}:{height}", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = width * height * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3).copy()
    finally:
        proc.kill()
        proc.stdout.close()
        proc.wait()


class Writer:
    """Pipe raw frames into ffmpeg and mux the new audio in."""

    def __init__(self, out: str | Path, width: int, height: int, fps: float, audio: str | Path | None,
                 alpha: bool = False, crf: int = 18):
        need("ffmpeg")
        out = Path(out)
        self.alpha = alpha
        pix_in = "rgba" if alpha else "rgb24"
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix_in,
               "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-"]
        if audio:
            cmd += ["-i", str(audio)]
        cmd += ["-map", "0:v"] + (["-map", "1:a"] if audio else [])
        ext = out.suffix.lower()
        if alpha and ext == ".webm":
            cmd += ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "30"]
            acodec = ["-c:a", "libopus"]
        elif alpha:
            cmd += ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"]
            acodec = ["-c:a", "pcm_s16le"]
        else:
            cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart"]
            acodec = ["-c:a", "aac", "-b:a", "192k"]
        if audio:
            cmd += acodec + ["-shortest"]
        cmd.append(str(out))
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise SystemExit("ffmpeg failed while writing the video")
