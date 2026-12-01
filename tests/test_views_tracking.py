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


def _cand(x, y, span=100.0, sig=None):
    f = {"x": x, "y": y, "span": span, "angle": 0.0, "turn_eyes": 0.0, "turn_nose": 0.0}
    return {"face": f, "lips": None, "sig": sig, "box": [0, 0, 1, 1]}


def test_people_stay_apart_and_rejoin_across_a_cut():
    from openlipsync import people as ppl
    a = np.zeros(384, np.float32); a[[5, 133, 261]] = 1      # person A's colours
    b = np.zeros(384, np.float32); b[[70, 200, 330]] = 1     # person B's colours
    fps = 30
    frames = []
    for i in range(30):                                     # shot 1: A left, B right
        frames.append([_cand(300 + i, 400, sig=a), _cand(1500 - i, 420, sig=b)])
    for i in range(30):                                     # shot 2 (cut): they swap sides
        frames.append([_cand(1500, 400, sig=a), _cand(300, 420, sig=b)])
    for i in range(30):                                     # shot 3: only B
        frames.append([_cand(900, 400, sig=b)])
    groups = ppl.group(ppl.link(frames, [30, 60], fps), fps)
    assert len(groups) == 2
    b_person = next(k for k, g in enumerate(groups) if ppl.person_frames(g, 90)[80] is not None)
    per = ppl.person_frames(groups[b_person], 90)
    assert per[0]["face"]["x"] > 1000 and per[40]["face"]["x"] < 1000   # followed B through the swap
    assert ppl.pick(groups, 1500, 400, 0, fps) == b_person                # B starts on the right
    assert ppl.pick(groups, 300, 400, 45, fps) == b_person                # after the swap B is on the left


def test_mouth_hidden_when_subject_leaves():
    from openlipsync.track import _away
    idx = list(range(0, 30)) + list(range(100, 130))      # gone for 70 frames (2.3 s) mid-shot
    away = _away(idx, 160, 30)
    assert not away[35] and away[60] and not away[98]    # a short grace each side, hidden in between
    assert away[150] and not away[131]                   # gone at the end of the shot too
    assert not any(_away(list(range(0, 30)) + list(range(50, 60)), 60, 30))   # a 0.6 s blink is filled in


def test_point_tracker_follows_a_moving_zooming_patch():
    import math
    from openlipsync.track import _Follower
    rng = np.random.default_rng(3)
    import cv2
    tex = cv2.GaussianBlur(rng.uniform(0, 255, (400, 400)).astype(np.float32), (0, 0), 3)
    tex = cv2.normalize(tex, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    grays, truth = [], []
    for i in range(90):
        s, cx, cy = 1.0 + 0.3 * math.sin(i / 20), 200 + 60 * math.sin(i / 15), 150 + 20 * math.cos(i / 11)
        m = cv2.getRotationMatrix2D((200, 200), 0, s)
        m[0, 2] += cx - 200; m[1, 2] += cy - 200
        g = np.full((300, 400), 128, np.uint8)
        patch = cv2.warpAffine(tex, m, (400, 300), borderMode=cv2.BORDER_CONSTANT, borderValue=128)
        circle = np.zeros((300, 400), np.uint8); cv2.circle(circle, (int(cx), int(cy)), int(90 * s), 1, -1)
        g = np.where(circle > 0, patch, g)
        grays.append(g); truth.append((cx, cy, s))
    fol = _Follower(grays, [], 40, 30)
    st = (truth[0][0], truth[0][1], 1.0, 0.0)
    fol.remember(0, *st)
    out = fol.run(0, +1, st)
    errs = [math.hypot(out[i][0] - truth[i][0], out[i][1] - truth[i][1]) for i in range(1, 90) if out.get(i)]
    assert len(errs) == 89 and max(errs) < 6
    assert abs(out[89][2] - truth[89][2]) < 0.08


def test_mirror_pass_keeps_trying_while_a_face_is_missing():
    # a profile the detector misses for several frames in a row must keep getting the
    # mirror retry, not only on the first missed frame (the two-person dialogue bug)
    from openlipsync.track import _want_mirror
    two, one = [{}, {}], [{}]
    cands = [two] * 10
    assert _want_mirror(1, cands, 30)
    cands += [one] * 5                    # five frames in a row with only one face found
    assert _want_mirror(1, cands, 30)
    assert not _want_mirror(2, cands, 30)
    assert not _want_mirror(1, [one] * 40, 30)   # only ever one face: nothing to look for
    assert _want_mirror(0, [], 30)               # nothing found: always try


def test_turn_keyframes_ease_between_views():
    from openlipsync.render import parse_turns, turn_at
    keys = parse_turns("6:0,0:0,7:-40")          # any order
    assert keys == [(0.0, 0.0), (6.0, 0.0), (7.0, -40.0)]
    assert turn_at(keys, 3) == 0 and turn_at(keys, 9) == -40
    assert -40 < turn_at(keys, 6.5) < 0
    assert turn_at(keys, 6.1) > -20 > turn_at(keys, 6.9)   # eased, not linear


def test_patch_cover_hides_a_real_mouth_line():
    import numpy as np
    from openlipsync.render import PatchCover, Place
    img = np.full((200, 200, 3), 190, np.uint8)
    img[118:122, 70:130] = 20                      # the animal's real mouth: a dark line
    out = PatchCover().apply(img, Place(100, 110, 80))
    assert img[120, 100].mean() < 40 and out[120, 100].mean() > 150
    assert (out[5, 5] == img[5, 5]).all()            # far away: untouched
