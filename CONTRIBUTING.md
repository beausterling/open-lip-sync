# Contributing to open-lip-sync

Thanks for helping. Anything that makes lip sync better, faster or easier is welcome: new mouth styles, better tracking, speed-ups, 3D and live-action experiments, docs and bug fixes.

## Credit

Anyone who contributes valuable code that gets merged earns a permanent mention on the official website, [openlipsync.com](https://openlipsync.com), if they want one. Say in your pull request how you'd like to be credited (name, handle and link), or that you'd rather not be listed.

## Getting set up

```bash
git clone https://github.com/beausterling/open-lip-sync && cd open-lip-sync
uv venv --python 3.12 && uv pip install -e ".[track]" pytest
.venv/bin/pytest -q
```

## Pull requests

- Keep each pull request to one change, and say what it fixes or adds.
- Add or update a test in `tests/` when you change behaviour.
- For anything visual (mouth shapes, the lip cover, tracking), attach a before and after frame or a short clip.
- Everything must run offline on the user's machine. No uploads and no paid APIs in the default path.
- By contributing, you agree that your work is released under the project's MIT license.

## Good first places to look

- `src/openlipsync/mouth.py`: the mouth shapes are a handful of numbers each
- `src/openlipsync/pack.py`: turning people's own art into mouth libraries
- `src/openlipsync/render.py`: the lip cover (`MouthCover`)
- The roadmap in the README
