import numpy as np
from PIL import Image

from openlipsync.mouth import SHAPES, render
from openlipsync.render import Place, SpritePack, view_name
from openlipsync.track import _fill_and_smooth, placements


def _cols(img):
    a = np.asarray(img)[..., 3]
    xs = np.where(a.max(0) > 0)[0]
    return xs.min(), xs.max()


def test_turned_mouth_is_narrower_and_mirrors():
    w = 200
    front = _cols(render(SHAPES["ah"], w))
    right = render(SHAPES["ah"], w, turn=45)
    left = render(SHAPES["ah"], w, turn=-45)
    prof = _cols(render(SHAPES["ah"], w, turn=90))
    assert (prof[1] - prof[0]) < (front[1] - front[0])
    # left and right views are mirror images of each other (within antialiasing)
    diff = np.abs(np.asarray(right, int)[..., 3] - np.asarray(left.transpose(Image.FLIP_LEFT_RIGHT), int)[..., 3])
    assert diff.mean() < 3


def test_view_names():
    assert view_name(0)[0] == "front"
    assert view_name(40) == ("34", "right")
    assert view_name(-80) == ("profile", "left")


def test_sprite_pack_picks_and_mirrors(tmp_path):
    for name in ("rest", "ah", "ah_34_right"):
        Image.new("RGBA", (40, 40), (0, 0, 0, 255)).save(tmp_path / f"{name}.png")
    pack = SpritePack(tmp_path)
    assert pack._pick("ah", 45) == ("ah_34_right", False)
    assert pack._pick("ah", -45) == ("ah_34_right", True)
    assert pack._pick("ah", 90) == ("ah", False)        # no profile drawing: front
    assert pack._pick("oo", 0) == ("ah", False)         # oo -> oh -> ah
    img, ax, ay = pack.get("ah", Place(100, 100, 80, 0, 45))
    assert img.size == (80, 80)


def test_face_track_fills_gaps_and_scales_turn():
    f = {"x": 100.0, "y": 200.0, "span": 100.0, "angle": 0.0, "turn_eyes": 35.0, "turn_nose": 0.0}
    frames = [dict(f), None, None, dict(f, x=130.0, turn_eyes=70.0)]
    out, _ = _fill_and_smooth(frames, 30)
    assert len(out) == 4 and out[1]["lost"] and not out[0]["lost"]
    assert 100 < out[1]["x"] < 130
    places = placements({"mode": "face", "frames": out}, profile_at=70)
    assert places[-1]["turn"] > places[0]["turn"]
    assert all(p["width"] > 0 for p in places)


def test_cuts_split_shots():
    a = {"x": 100.0, "y": 200.0, "span": 100.0, "angle": 0.0, "turn_eyes": 0.0, "turn_nose": 0.0}
    b = dict(a, x=500.0)
    frames = [dict(a)] * 5 + [None, dict(b)] + [dict(b)] * 4
    out, _ = _fill_and_smooth(frames, 30, cuts=[5])
    assert out[4]["x"] == 100.0           # nothing blended across the cut
    assert out[5]["x"] == 500.0 and out[5]["cut"]   # new shot starts at the new spot
    out, _ = _fill_and_smooth([dict(a)] * 3 + [None] * 3, 30, cuts=[3])
    assert out[4]["hidden"]               # a shot with no face gets no mouth


def test_find_cuts():
    from openlipsync.track import find_cuts
    rng = np.random.default_rng(0)
    a, b = rng.uniform(0, 255, (48, 48, 3)), rng.uniform(0, 255, (48, 48, 3))
    thumbs = [a + rng.normal(0, 1, a.shape) for _ in range(10)] + [b + rng.normal(0, 1, b.shape) for _ in range(10)]
    assert find_cuts(thumbs) == [10]
