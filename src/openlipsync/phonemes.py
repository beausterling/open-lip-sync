"""Words -> ARPAbet phonemes -> mouth shapes."""

from __future__ import annotations

import re
from functools import lru_cache

# Each phoneme maps to one or more mouth shapes. Diphthongs (two vowel sounds
# glued together) get two shapes so the mouth changes partway through.
PHONEME_SHAPES: dict[str, list[str]] = {
    # lips closed
    "M": ["mbp"], "B": ["mbp"], "P": ["mbp"],
    # teeth on lip
    "F": ["fv"], "V": ["fv"],
    # tongue up
    "L": ["l"], "TH": ["l"], "DH": ["l"],
    # puckered
    "W": ["oo"], "UW": ["oo"], "UH": ["oo"],
    # rounded
    "AO": ["oh"], "ER": ["oh"], "R": ["oh"],
    # wide open
    "AA": ["ah"],
    # mid open
    "AE": ["eh"], "EH": ["eh"], "AH": ["eh"],
    # teeth together (most consonants and EE)
    "IY": ["ee"], "IH": ["ee"], "Y": ["ee"],
    "S": ["ee"], "Z": ["ee"], "SH": ["ee"], "ZH": ["ee"], "CH": ["ee"], "JH": ["ee"],
    "T": ["ee"], "D": ["ee"], "N": ["ee"], "NG": ["ee"], "K": ["ee"], "G": ["ee"], "HH": ["eh"],
    # diphthongs
    "AY": ["ah", "ee"], "AW": ["ah", "oo"], "OY": ["oh", "ee"], "EY": ["eh", "ee"], "OW": ["oh", "oo"],
}

VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
STOPS = {"P", "B", "T", "D", "K", "G"}

# Relative time each sound takes inside a word.
def weight(ph: str) -> float:
    if ph in VOWELS:
        return 1.7
    if ph in STOPS:
        return 0.75
    return 0.95


_DIGITS = "zero one two three four five six seven eight nine".split()

# Rough spelling rules for words the dictionary doesn't know (names, slang).
_GRAPHEMES = [
    ("tch", ["CH"]), ("sch", ["S", "K"]), ("igh", ["AY"]),
    ("th", ["TH"]), ("sh", ["SH"]), ("ch", ["CH"]), ("ph", ["F"]), ("wh", ["W"]), ("ck", ["K"]),
    ("ng", ["NG"]), ("qu", ["K", "W"]), ("oo", ["UW"]), ("ee", ["IY"]), ("ea", ["IY"]),
    ("ou", ["AW"]), ("ow", ["OW"]), ("ai", ["EY"]), ("ay", ["EY"]), ("oi", ["OY"]), ("oy", ["OY"]),
    ("au", ["AO"]), ("aw", ["AO"]), ("er", ["ER"]), ("ir", ["ER"]), ("ur", ["ER"]), ("ar", ["AA", "R"]),
    ("or", ["AO", "R"]),
    ("a", ["AE"]), ("b", ["B"]), ("c", ["K"]), ("d", ["D"]), ("e", ["EH"]), ("f", ["F"]), ("g", ["G"]),
    ("h", ["HH"]), ("i", ["IH"]), ("j", ["JH"]), ("k", ["K"]), ("l", ["L"]), ("m", ["M"]), ("n", ["N"]),
    ("o", ["AA"]), ("p", ["P"]), ("q", ["K"]), ("r", ["R"]), ("s", ["S"]), ("t", ["T"]), ("u", ["AH"]),
    ("v", ["V"]), ("w", ["W"]), ("x", ["K", "S"]), ("y", ["IY"]), ("z", ["Z"]),
]


@lru_cache(maxsize=1)
def _cmu():
    try:
        import cmudict
        return cmudict.dict()
    except Exception:  # dictionary missing: fall back to spelling rules only
        return {}


def _spell(word: str) -> list[str]:
    w = word.lower()
    if len(w) > 2 and w.endswith("e") and w[-2] not in "aeiou":
        w = w[:-1]  # silent e
    out, i = [], 0
    while i < len(w):
        for g, phs in _GRAPHEMES:
            if w.startswith(g, i):
                out += phs
                i += len(g)
                break
        else:
            i += 1
    return out


def clean_words(text: str) -> list[str]:
    words = []
    for tok in re.findall(r"[A-Za-z']+|\d", text):
        if tok.isdigit():
            words.append(_DIGITS[int(tok)])
        else:
            words.append(tok.lower().strip("'"))
    return [w for w in words if w]


def word_phonemes(word: str) -> list[str]:
    prons = _cmu().get(word.lower())
    if prons:
        return [re.sub(r"\d", "", p) for p in prons[0]]
    return _spell(word)


def word_shapes(word: str) -> list[tuple[str, float]]:
    """(shape, relative weight) pairs for one word."""
    out: list[tuple[str, float]] = []
    for ph in word_phonemes(word):
        shapes = PHONEME_SHAPES.get(ph, ["eh"])
        w = weight(ph)
        if len(shapes) == 2:
            out += [(shapes[0], w * 0.6), (shapes[1], w * 0.4)]
        else:
            out.append((shapes[0], w))
    return out
