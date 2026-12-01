from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from openlipsync.pack import SHAPES, cut_out, make_pack


def _mouth(w, h, bg=(255, 255, 255)):
    im = Image.new("RGB", (300, 300), bg)
    d = ImageDraw.Draw(im)
    d.ellipse((150 - w / 2, 150 - h / 2, 150 + w / 2, 150 + h / 2), fill=(10, 10, 10))
    d.rectangle((150 - w / 4, 150 - h / 2 + 15, 150 + w / 4, 150 - h / 2 + 25), fill=(255, 255, 255))  # teeth
    return im


def test_cut_out_keeps_white_teeth_inside_the_mouth():
    cut = cut_out(_mouth(200, 120).convert("RGBA"))
    a = np.array(cut)[..., 3]
    assert cut.width == 201 or abs(cut.width - 200) <= 2
    assert a[a.shape[0] // 2, a.shape[1] // 2] == 255          # mouth kept
    assert a[20, a.shape[1] // 2] == 255                          # teeth (white) kept, not cleared as background


def test_pack_from_a_set_of_images(tmp_path: Path):
    src = tmp_path / "art"
    src.mkdir()
    for i, (w, h) in enumerate([(200, 10), (210, 60), (220, 150), (90, 100), (60, 60)]):
        _mouth(w, h).save(src / f"m{i}.png")
    out = tmp_path / "pack"
    mapping = make_pack([str(src)], str(out), size=200)
    for s in SHAPES:
        assert (out / f"{s}.png").exists() and (out / f"{s}_34_right.png").exists()
    assert mapping["rest"] == "m0" and mapping["ah"] == "m2" and mapping["oo"] in ("m3", "m4")
    assert (out / "preview.jpg").exists()


def test_pack_from_one_picture_and_named_files(tmp_path: Path):
    _mouth(200, 100).save(tmp_path / "smile.png")
    out = tmp_path / "pack"
    make_pack([str(tmp_path / "smile.png")], str(out), size=200, views=False)
    h = {s: np.nonzero(np.array(Image.open(out / f"{s}.png"))[..., 3] > 24)[0] for s in ("rest", "ah")}
    assert np.ptp(h["rest"]) < np.ptp(h["ah"])
    named = tmp_path / "named"
    named.mkdir()
    _mouth(100, 100).save(named / "mouth_oo.png")
    _mouth(200, 10).save(named / "rest.png")
    mapping = make_pack([str(named)], str(tmp_path / "p2"), size=200, views=False)
    assert mapping["oo"] == "mouth_oo" and mapping["rest"] == "rest"
