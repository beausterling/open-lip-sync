"""Audio -> per-frame mouth shapes.

Two engines:
  whisper  transcribe with whisper.cpp (word timestamps, runs locally), turn each
           word into phonemes, spread them across the word's time, map to shapes.
  energy   no transcription: loudness and hiss decide the shape. Works for any
           language, singing, animal noises, gibberish.

The whisper engine also uses loudness: it closes the mouth where whisper thinks a
word is still going but the audio is silent, and fills in shapes where there's
sound but whisper heard no word.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import media
from .phonemes import clean_words, word_shapes

SR = 16000
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "openlipsync"
MODEL_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-{name}.bin"


@dataclass
class Timeline:
    fps: float
    shapes: list[str]          # one shape name per frame
    amps: list[float]          # loudness per frame, 0..1
    words: list[dict]          # [{"word", "start", "end"}]
    engine: str

    @property
    def duration(self) -> float:
        return len(self.shapes) / self.fps

    def cues(self) -> list[dict]:
        out = []
        for i, s in enumerate(self.shapes):
            t = round(i / self.fps, 4)
            if out and out[-1]["shape"] == s:
                out[-1]["end"] = round((i + 1) / self.fps, 4)
            else:
                out.append({"start": t, "end": round((i + 1) / self.fps, 4), "shape": s})
        return out

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "fps": self.fps, "engine": self.engine, "duration": round(self.duration, 4),
            "words": self.words, "cues": self.cues(),
            "amps": [round(a, 3) for a in self.amps],
        }, indent=1))

    @classmethod
    def load(cls, path: str | Path, fps: float | None = None) -> "Timeline":
        d = json.loads(Path(path).read_text())
        src_fps = d["fps"]
        fps = fps or src_fps
        n = int(round(d["duration"] * fps))
        shapes, amps = [], []
        cues, src_amps = d["cues"], d.get("amps") or []
        ci = 0
        for i in range(n):
            t = (i + 0.5) / fps
            while ci < len(cues) - 1 and cues[ci]["end"] <= t:
                ci += 1
            shapes.append(cues[ci]["shape"] if cues else "rest")
            j = min(int(t * src_fps), len(src_amps) - 1)
            amps.append(src_amps[j] if j >= 0 else 0.5)
        return cls(fps=fps, shapes=shapes, amps=amps, words=d.get("words", []), engine=d.get("engine", "file"))


# ---------------------------------------------------------------- audio features

def features(samples: np.ndarray, fps: float, n_frames: int):
    """Per video frame: loudness (0..1), share of hiss (energy above 3 kHz), brightness (Hz)."""
    hop = SR / fps
    win = int(max(hop * 1.5, 512))
    loud = np.zeros(n_frames)
    hiss = np.zeros(n_frames)
    bright = np.zeros(n_frames)
    window = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1 / SR)
    hi = freqs >= 3000
    for i in range(n_frames):
        c = int((i + 0.5) * hop)
        a, b = max(0, c - win // 2), min(len(samples), c + win // 2)
        seg = samples[a:b]
        if len(seg) < 64:
            continue
        loud[i] = float(np.sqrt(np.mean(seg ** 2)))
        seg = np.pad(seg, (0, win - len(seg))) * window
        spec = np.abs(np.fft.rfft(seg)) ** 2
        tot = spec.sum() + 1e-12
        hiss[i] = spec[hi].sum() / tot
        bright[i] = (spec * freqs).sum() / tot
    ref = np.percentile(loud[loud > 0], 95) if np.any(loud > 0) else 1.0
    loud = np.clip(loud / (ref + 1e-9), 0, 1.2)
    return loud, hiss, bright


def energy_shape(loud: float, hiss: float, bright: float) -> str:
    if loud < 0.08:
        return "rest"
    if hiss > 0.45 and loud < 0.7:
        return "ee"
    if loud < 0.28:
        return "ee"
    if loud < 0.55:
        return "oh" if bright < 700 else "eh"
    return "oh" if bright < 600 else "ah"


# ---------------------------------------------------------------- whisper

def find_whisper() -> str | None:
    for name in ("whisper-cli", "whisper-cpp", "whisper"):
        p = shutil.which(name)
        if p and name != "whisper":
            return p
    return None


def resolve_model(model: str | None) -> Path:
    model = model or os.environ.get("OPENLIPSYNC_WHISPER_MODEL") or "base.en"
    p = Path(model).expanduser()
    if p.suffix == ".bin" and p.exists():
        return p
    CACHE.mkdir(parents=True, exist_ok=True)
    target = CACHE / f"ggml-{model}.bin"
    if not target.exists():
        url = MODEL_URL.format(name=model)
        print(f"openlipsync: downloading whisper model {model} (one time) ...", file=sys.stderr)
        tmp = target.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(target)
    return target


def whisper_words(audio: str | Path, model: str | None = None, language: str = "en") -> list[dict]:
    exe = find_whisper()
    if not exe:
        raise RuntimeError("whisper.cpp not found (brew install whisper-cpp)")
    model_path = resolve_model(model)
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        media.write_wav16k(audio, wav)
        out = Path(td) / "w"
        subprocess.run([exe, "-m", str(model_path), "-f", str(wav), "-l", language,
                        "-ml", "1", "-sow", "-oj", "-of", str(out), "-np"],
                       check=True, capture_output=True)
        data = json.loads((out.with_suffix(".json")).read_text(errors="replace"))
    words = []
    for seg in data.get("transcription", []):
        text = seg.get("text", "")
        t0 = seg["offsets"]["from"] / 1000
        t1 = seg["offsets"]["to"] / 1000
        parts = clean_words(text)
        if not parts or t1 <= t0:
            continue
        # a segment occasionally holds more than one word: split its time evenly
        step = (t1 - t0) / len(parts)
        for k, w in enumerate(parts):
            words.append({"word": w, "start": round(t0 + k * step, 3), "end": round(t0 + (k + 1) * step, 3)})
    return words


# ---------------------------------------------------------------- timeline

PRIORITY = {"mbp": 1.8, "fv": 1.4}  # closures are short but must show


def from_words(words: list[dict], fps: float, n_frames: int) -> list[str | None]:
    segs = []
    for w in words:
        parts = word_shapes(w["word"])
        if not parts:
            continue
        total = sum(p[1] for p in parts)
        t = w["start"]
        span = w["end"] - w["start"]
        for shape, wt in parts:
            d = span * wt / total
            segs.append((t, t + d, shape))
            t += d
    frames: list[str | None] = [None] * n_frames
    si = 0
    for i in range(n_frames):
        a, b = i / fps, (i + 1) / fps
        while si < len(segs) and segs[si][1] <= a:
            si += 1
        cover: dict[str, float] = {}
        j = si
        while j < len(segs) and segs[j][0] < b:
            s0, s1, shape = segs[j]
            ov = min(b, s1) - max(a, s0)
            if ov > 0:
                cover[shape] = cover.get(shape, 0) + ov * PRIORITY.get(shape, 1.0)
            j += 1
        if cover:
            frames[i] = max(cover, key=cover.get)
    return frames


def build(audio: str | Path, fps: float, engine: str = "auto", model: str | None = None,
          language: str = "en", lead: float = 0.04) -> Timeline:
    samples = media.load_audio(audio, SR)
    duration = len(samples) / SR
    n = max(1, int(round(duration * fps)))
    loud, hiss, bright = features(samples, fps, n)
    energy = [energy_shape(loud[i], hiss[i], bright[i]) for i in range(n)]

    words: list[dict] = []
    used = "energy"
    if engine in ("auto", "whisper"):
        try:
            words = whisper_words(audio, model, language)
            used = "whisper"
        except Exception as e:
            if engine == "whisper":
                raise
            print(f"openlipsync: whisper unavailable ({e}); using the energy engine", file=sys.stderr)

    if used == "energy":
        shapes = energy
    else:
        shifted = [dict(w, start=w["start"] - lead, end=w["end"] - lead) for w in words]
        frames = from_words(shifted, fps, n)
        shapes = []
        for i in range(n):
            s = frames[i]
            if s is None:
                # sound with no word under it: let loudness drive the mouth
                s = energy[i] if loud[i] > 0.25 else "rest"
            elif loud[i] < 0.05:
                s = "rest" if s not in ("mbp",) else s
            shapes.append(s)
        shapes = _fill_short_gaps(shapes, fps)

    shapes = _despeckle(shapes)
    return Timeline(fps=fps, shapes=shapes, amps=[float(x) for x in loud], words=words, engine=used)


def _fill_short_gaps(shapes: list[str], fps: float, max_gap: float = 0.1) -> list[str]:
    """Between words the mouth shouldn't snap shut for a frame or two."""
    out = list(shapes)
    limit = int(max_gap * fps)
    i = 0
    while i < len(out):
        if out[i] == "rest":
            j = i
            while j < len(out) and out[j] == "rest":
                j += 1
            if 0 < i and j < len(out) and (j - i) <= limit:
                for k in range(i, j):
                    out[k] = "ee" if out[i - 1] not in ("mbp",) else "mbp"
            i = j
        else:
            i += 1
    return out


def _despeckle(shapes: list[str]) -> list[str]:
    out = list(shapes)
    for i in range(1, len(out) - 1):
        if out[i - 1] == out[i + 1] != out[i] and out[i] == "rest":
            out[i] = out[i - 1]
    return out
