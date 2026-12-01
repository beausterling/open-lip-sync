import math
import struct
import wave

import numpy as np

from openlipsync.mouth import SHAPES, render
from openlipsync.phonemes import clean_words, word_shapes
from openlipsync.timing import Timeline, build


def test_words_become_shapes():
    assert clean_words("Hi, I'm 2 cool!") == ["hi", "i'm", "two", "cool"]
    shapes = [s for s, _ in word_shapes("mop")]
    assert shapes[0] == "mbp" and shapes[-1] == "mbp"
    assert word_shapes("zorblax")  # unknown words still get shapes


def test_every_shape_renders():
    for name, pose in SHAPES.items():
        img = np.asarray(render(pose, 120))
        assert img.shape == (120, 120, 4)
        assert img[..., 3].max() == 255, name


def _beeps(path, seconds=2.0, sr=16000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = bytearray()
        for i in range(int(seconds * sr)):
            t = i / sr
            on = int(t * 4) % 2 == 0  # quarter-second beeps
            v = 0.5 * math.sin(2 * math.pi * 220 * t) if on else 0.0
            frames += struct.pack("<h", int(v * 32767))
        w.writeframes(bytes(frames))


def test_energy_engine_opens_and_closes(tmp_path):
    wav = tmp_path / "beeps.wav"
    _beeps(wav)
    tl = build(wav, 30, engine="energy")
    assert len(tl.shapes) == 60
    assert "rest" in tl.shapes and any(s != "rest" for s in tl.shapes)
    tl.save(tmp_path / "t.json")
    again = Timeline.load(tmp_path / "t.json")
    assert again.shapes == tl.shapes
    assert len(Timeline.load(tmp_path / "t.json", fps=24).shapes) == 48
