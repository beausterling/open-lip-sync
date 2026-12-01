# open-lip-sync

Put a talking cartoon mouth on anything. Give it a video (or a single photo or drawing) and any voice file, such as an ElevenLabs line, and it draws a simple 2D mouth over the subject that mouths the words.

The subject can be a person, a dog, a toaster or a doodle. The mouth is a flat black blob with no outline, rounded white teeth, blunt rounded corners and a red tongue: a cross between rough hand-drawn cartoon mouths and classic rubber-hose cartoon mouths. It runs offline on your own machine, and a 10-second clip renders in a few seconds.

![demo](examples/demo-dog.gif)

Full demos with sound: [`examples/demo-dog.mp4`](examples/demo-dog.mp4), [`examples/demo-drawing.mp4`](examples/demo-drawing.mp4)

## Install

```bash
brew install ffmpeg whisper-cpp        # whisper-cpp is optional, but it's what makes the mouth follow the words
git clone https://github.com/beausterling/open-lip-sync && cd open-lip-sync
uv venv && uv pip install -e .         # or: pip install -e .
```

The first run downloads a small Whisper speech model (`base.en`, about 150 MB) into `~/.cache/openlipsync`.

## Quick start

```bash
# 1. find where the mouth goes: writes a frame with a 0.1 grid over it
openlipsync frame my-video.mp4 --at 1.0

# 2. sync: x/y is the centre of the lip line, as fractions of the frame
openlipsync sync my-video.mp4 new-voice.mp3 --x 0.5 --y 0.62 --mouth-width 0.2 -o out.mp4
```

The output is the original video with the new audio and the mouth on top. It runs as long as the audio does. If the video is shorter, it loops (`--no-loop` holds the last frame instead). A still image works the same way as a video.

## Commands

| Command | What it does |
|---|---|
| `sync VIDEO AUDIO` | Overlays the mouth on a video or image, driven by the audio |
| `mouth AUDIO` | Renders only the mouth, on a transparent `.mov` (ProRes 4444) or `.webm`, or on a solid colour (`--background 00ff00`), so you can drop it into any editor |
| `timeline AUDIO` | Analyses the audio into a JSON of words and mouth cues |
| `library` | Draws every mouth shape on one sheet. `--export DIR` writes one PNG per shape instead |
| `frame VIDEO` | Grabs a frame with a placement grid, so you can read off `--x` and `--y` |

Useful options:

- `--x --y --mouth-width --angle`: placement. Values up to 1 are fractions of the frame; bigger values are pixels.
- `--keys keys.json`: a mouth that moves with the head. Pass keyframes `[{"t": 0, "x": 0.5, "y": 0.6}, {"t": 2.5, "x": 0.55, "y": 0.58, "width": 0.22, "angle": 8}]` and placement blends between them.
- `--smooth 0` snaps between shapes for a pure cartoon look. `0.5` is softer. The default is `0.25`.
- `--open 1.2` opens the mouth wider overall.
- `--mouth-color --teeth-color --tongue-color`: hex colours.
- `--sprites DIR`: use your own drawings (see below).
- `--engine energy`: skip transcription (see "How it works").
- `--save-timeline t.json` / `--timeline t.json`: analyse once, then re-render with different placement or colours instantly.
- `--whisper-model small.en` (or a path to a ggml `.bin`, or the `OPENLIPSYNC_WHISPER_MODEL` env var): a bigger model gives better timing. `--language auto` handles other languages.

## The mouth library

![mouth shapes](examples/mouth-library.png)

There are nine shapes, based on the classic animator's mouth chart:

| Shape | Sounds |
|---|---|
| `rest` | silence |
| `mbp` | M, B, P (lips pressed) |
| `ee` | EE, S, T, K, N, most consonants (narrow, top teeth only) |
| `eh` | EH, AE, the "uh" sound |
| `ah` | AH (wide open) |
| `oh` | OH, AW, ER, R (rounded) |
| `oo` | OO, W (pucker) |
| `fv` | F, V (top teeth on the lip) |
| `l` | L, TH (tongue up) |

Each shape is a handful of numbers in [`src/openlipsync/mouth.py`](src/openlipsync/mouth.py): width, how far each lip moves, tooth height, tongue, corner lift, tilt and curve. Edges get a slight fixed wobble so the mouth looks hand drawn without jittering between frames. To add a shape or change the look, edit those numbers. In-between frames are blends of two shapes, and louder syllables open a little wider.

### Your own drawings

```bash
openlipsync library --export my-mouth --size 400   # 9 PNGs to start from
# redraw them in any app, keeping the file names and the lip line at the same height
openlipsync sync clip.mp4 voice.wav --sprites my-mouth
```

Missing shapes fall back to a similar one, so a pack of just `rest`, `ee` and `ah` still works.

## How it works

1. **Words.** whisper.cpp transcribes the audio locally, with a time for every word.
2. **Sounds.** Each word becomes phonemes (the CMU pronouncing dictionary, plus spelling rules for names and slang). The phonemes are spread across the word's time, with vowels held longer than consonants.
3. **Shapes.** Each phoneme maps to one of the nine shapes. For each video frame, the shape that covers most of the frame wins. M, B, P and F, V get priority because they're short but your eye looks for them. Shapes appear 40 ms before their sound, the way animators lead.
4. **Loudness check.** Where whisper says a word is still going but the audio is silent, the mouth closes. Where there's sound but no word (a laugh, a grunt), loudness drives the mouth.
5. **Draw.** The mouth is drawn in code at 4x size and scaled down for clean edges, then laid over each frame and muxed with the new audio by ffmpeg.

`--engine energy` skips steps 1 to 3 and uses only loudness and hiss. It's less accurate but works for any language, singing, animal sounds or gibberish. It also runs if whisper isn't installed.

## Timeline JSON

`timeline` and `--save-timeline` write:

```json
{"fps": 30, "engine": "whisper", "duration": 8.57,
 "words": [{"word": "hi", "start": 0.05, "end": 0.42}],
 "cues":  [{"start": 0.0, "end": 0.1, "shape": "rest"}, {"start": 0.1, "end": 0.2, "shape": "ah"}],
 "amps":  [0.0, 0.12]}
```

Use it to drive mouths in other tools (HyperFrames, Remotion, After Effects, Blender), or pass it back with `--timeline`.

## Roadmap

- Automatic face and mouth tracking for moving people
- Auto-placement on animals and objects with a segmentation model
- More mouth styles (lips, beak, monster) and emotion variants (smile, frown, shout)
- Covering the original mouth with matched skin before the overlay goes on
- A small web app: drop a video and an audio file, click the mouth, download

## License

MIT
