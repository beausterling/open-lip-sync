# open-lip-sync

**Website: [openlipsync.com](https://openlipsync.com)**

Put a talking cartoon mouth on anything. Give it a video (or a single photo or drawing) and any voice file, such as an ElevenLabs line, and it draws a simple 2D mouth over the subject that mouths the words.

The subject can be a person, a dog, a toaster or a doodle. The mouth is a flat black blob with no outline, rounded white teeth, blunt rounded corners and a red tongue: a cross between rough hand-drawn cartoon mouths and classic rubber-hose cartoon mouths. It runs offline on your own machine, and a 10-second clip renders in a few seconds.

![head turns](examples/demo-head-turns.gif) ![dog](examples/demo-dog.gif)

On video it tracks the face and sizes the mouth to it. As the head turns, the mouth switches to its three-quarter and side-profile drawings. Animals, objects and drawings get point tracking instead.

Full demos with sound: [head turns](examples/demo-head-turns.mp4), [dogs turning: front, 3/4 and profile](examples/demo-dog-turns.mp4), [moving dog](examples/demo-dog-tracked.mp4), [still dog](examples/demo-dog.mp4), [drawing](examples/demo-drawing.mp4)

## Install

```bash
brew install ffmpeg whisper-cpp uv     # whisper-cpp is optional, but it's what makes the mouth follow the words
uv tool install --python 3.12 "openlipsync[track] @ git+https://github.com/beausterling/open-lip-sync"
```

`[track]` adds face and point tracking (MediaPipe and OpenCV, which need Python 3.10 to 3.12). Without it, you place the mouth by hand. To work on the code instead, clone the repo and run `uv venv --python 3.12 && uv pip install -e ".[track]"`.

The first run downloads a small Whisper speech model (`base.en`, about 150 MB) and the face model (4 MB) into `~/.cache/openlipsync`.

## Use it from your AI agent

open-lip-sync comes with a skill for Claude Code, Codex, Hermes and other agents that read `SKILL.md` files. Paste this to your agent:

```text
Install the open-lip-sync skill from https://github.com/beausterling/open-lip-sync:
download its skills/open-lip-sync folder into my agent's skills folder
(Claude Code: ~/.claude/skills, Codex: ~/.codex/skills, Hermes: ~/.hermes/skills),
then follow that SKILL.md to install the openlipsync tool and check that it runs.
```

After that, you can ask for "make this video of my dog say this voice line" or "lip sync my clip to this ElevenLabs file", and the agent knows how.

To do it by hand:

```bash
git clone --depth 1 https://github.com/beausterling/open-lip-sync /tmp/ols
cp -r /tmp/ols/skills/open-lip-sync ~/.claude/skills/     # or ~/.codex/skills, ~/.hermes/skills
```

## Quick start

```bash
# a person on camera: the face is found and followed automatically
openlipsync sync talking-head.mp4 new-voice.mp3 -o out.mp4

# a dog, a toy, a drawing: say where its mouth is at one moment (--at, default 0 s); it's followed both ways from there
openlipsync frame pet.mp4 --at 4               # writes a frame with a 0.1 grid, to read x/y off
openlipsync sync pet.mp4 voice.mp3 --track point --x 0.5 --y 0.52 --at 4 --mouth-width 0.13 -o out.mp4

# (an animal's mouth: on its real mouth, just under the nose, and --mouth-width about 1.3 times the nose's width;
#  the real mouth is softened under a blurred patch automatically)

# the animal turns its head: say when, in seconds:degrees (+ = facing frame right, 45 = 3/4, 90 = profile)
openlipsync sync pet.mp4 voice.mp3 --track point --x 0.52 --y 0.7 --at 3 --mouth-width 0.32 --turns 0:0,6:0,7:-40 -o out.mp4

# fixed placement, nothing tracked (good for stills)
openlipsync sync drawing.png voice.mp3 --x 0.5 --y 0.66 --mouth-width 0.3 -o out.mp4

# several people: number everyone, then pick who talks
openlipsync people group.mp4                   # writes people.png with everyone numbered
openlipsync sync group.mp4 voice.mp3 --person 2 -o out.mp4
```

### Several people, or a dialogue

`openlipsync people VIDEO` numbers everyone in the video: person 1 is on screen the most. It writes `people.png` (one tile per person) and prints, as JSON, when each one is on screen. Then:

- `--person N` follows that person.
- `--pick X,Y --at T` follows the face nearest that spot at that second. The spot is in fractions of the frame, read off `openlipsync frame VIDEO --at T`.

The tool tells people apart by where they are from frame to frame and, across cuts, by what they look like (the colours of the face, hair and clothes). The mouth follows the person you picked as they move, through cuts and when people swap places. It disappears while they're off screen. Two faces seen at the same moment are never treated as the same person.

For two characters talking to each other, run once per speaker. The second run goes on the first run's output, with `--keep-audio` so the first voice stays in the mix:

```bash
openlipsync sync clip.mp4 alice.mp3 --person 1 -o step1.mp4
openlipsync sync step1.mp4 bob.mp3 --pick 0.7,0.45 --at 2 --keep-audio -o final.mp4
```

The output is the original video with the new audio and the mouth on top. It runs as long as the audio does. If the video is shorter, it loops (`--no-loop` holds the last frame instead). A still image works the same way as a video.

## Commands

| Command | What it does |
|---|---|
| `sync VIDEO AUDIO` | Overlays the mouth on a video or image, driven by the audio |
| `mouth AUDIO` | Renders only the mouth, on a transparent `.mov` (ProRes 4444) or `.webm`, or on a solid colour (`--background 00ff00`), so you can drop it into any editor |
| `timeline AUDIO` | Analyses the audio into a JSON of words and mouth cues |
| `library` | Draws every mouth shape in every view on one sheet. `--export DIR` writes one PNG per shape and view instead |
| `pack ART -o DIR` | Turns your own mouth art (a folder of images, one picture, or a video) into a mouth library for `--sprites` |
| `people VIDEO` | Finds everyone in a video, numbers them (`people.png`) and prints when each is on screen, for `--person N` |
| `frame VIDEO` | Grabs a frame with a placement grid, so you can read off `--x` and `--y` (`--at` seconds) |

Placement and tracking:

- `--track auto|face|point|none`: `auto` (the default) follows a face, unless you give `--x/--y`.
- `--person N`: with several people, follow person N from `openlipsync people` (default 1, the one on screen the most).
- `--pick X,Y --at T`: follow the face nearest that spot at that second.
- `--at T`: the second that `--pick`, or `--x/--y` with `--track point`, refer to. Tracking runs forwards and backwards from there.
- `--keep-audio`: mix the video's own sound under the new voice (for the second speaker in a dialogue).
- `--mouth-scale 1.2`: with face tracking, makes the mouth bigger or smaller relative to the face.
- `--profile-at 70`: how far the measured head turn must go (in degrees) to count as a full side profile. Lower it if profiles show the 3/4 mouth.
- `--turns 0:0,6:0,7:-40`: for an animal, object or picture, how far it's turned over time, as seconds:degrees (+ = facing frame right, 45 = 3/4 view, 90 = profile). The mouth switches to its 3/4 and profile drawings, eased between the keyframes. Faces measure their own turn.
- `--cover`: soften the real mouth under the cartoon in a still picture. Point tracking does it by default: the area under the cartoon is filled in from the fur around it, softened and blended in with a feathered edge, and it moves, scales and turns with the mouth.
- `--no-cover`: face tracking hides the person's real lips on every frame under a clean, soft patch of their own skin tone. The patch is shaped from their actual lip outline (not the cartoon), rounded off and grown past the corners where the lips meet, with a wide feathered edge. It's pinned to the face and smoothed over time, and shots where the head is side on (where face landmarks are noisier) are smoothed harder, so it glides with the head instead of jittering. The colour comes from the bare skin around the mouth, leaving out stubble and shadow, so there's no texture under the cartoon. Turned away from the camera, the backdrop's colour is read from well in front of the face: the patch never paints skin onto it, and side on it redraws the profile without lips, backdrop in front of a straight face line and skin behind it. This flag turns the cover off (for faces, animals and objects). `--cover-only` renders just the cover, with no cartoon mouth, to check it.
- `--save-track t.json` / `--track-file t.json`: track once, then re-render instantly.
- `--debug`: draws the tracked point, turn, tilt and size on the video. Red means the face was lost there and the position is filled in.
- `--x --y --mouth-width --angle --turn`: manual placement. Values up to 1 are fractions of the frame; bigger values are pixels. `--turn 45` draws a 3/4 mouth and `--turn 90` a profile (negative values face left).
- `--keys keys.json`: hand-made keyframes `[{"t": 0, "x": 0.5, "y": 0.6}, {"t": 2.5, "x": 0.55, "y": 0.58, "width": 0.22, "angle": 8, "turn": 45}]`, blended between.

Mouth:

- `--smooth 0` snaps between shapes for a pure cartoon look. `0.5` is softer. The default is `0.25`.
- `--open 1.2` opens the mouth wider overall.
- `--mouth-color --teeth-color --tongue-color`: hex colours.
- `--sprites DIR`: use your own drawings (see below).
- `--engine energy`: skip transcription (see "How it works").
- `--save-timeline t.json` / `--timeline t.json`: analyse once, then re-render with different placement or colours instantly.
- `--whisper-model small.en` (or a path to a ggml `.bin`, or the `OPENLIPSYNC_WHISPER_MODEL` env var): a bigger model gives better timing. `--language auto` handles other languages.

## The mouth library

![mouth shapes](examples/mouth-library.png)

There are nine shapes, based on the classic animator's mouth chart, each drawn in five views: front, three-quarter left and right, and side profile left and right. "Right" means the face is turned toward the right side of the frame.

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

The views aren't separate drawings. The mouth is wrapped around an imaginary head: as it turns, the far side squashes and then disappears behind the cheek, and the near side stays full size. Any angle in between renders too, so a head turning on camera turns the mouth smoothly. The squash is cheated a little, so a profile mouth stays readable rather than going paper thin.

### Your own mouth art

Have your own mouth or smile? Turn it into a mouth library with one command, then pass it with `--sprites`:

```bash
openlipsync pack my-art/ -o my-mouth            # a folder of images (any names)
openlipsync pack smile.png -o my-mouth          # one picture
openlipsync pack mouth-loop.mp4 -o my-mouth     # a video of an animated mouth
openlipsync sync clip.mp4 voice.wav --sprites my-mouth
```

How it turns your art into a library:

1. **Cut out.** Transparent PNGs keep their alpha. On a plain background, the background colour is cleared, but only where it touches the edge, so white teeth inside a dark mouth stay. Use `--tolerance 60` for an uneven background.
2. **Measure.** Each mouth gets a width and an openness (its height against the widest mouth).
3. **Assign.** Files named after a shape (`ah.png`, `mouth_oo.png`) keep that shape. Every other shape takes the picture or video frame that fits it best: the most closed is `rest`, the most open is `ah`, the narrow round ones are `oo` and `oh`, and the wide flat one is `ee`. With a single picture, every shape is made by stretching or squashing that one drawing.
4. **Line up.** Every mouth is scaled by the same amount, centred, and set on the same lip line. Open mouths drop down like a jaw.
5. **Turn.** The 3/4 and side-profile views are made by squeezing the far side of each front drawing, the way the built-in mouth turns. Left views are mirrored.

It writes `preview.jpg` next to the PNGs. Check it, and if a shape picked the wrong picture, rename that file to the shape's name and run `pack` again.

**Key for your agent.** Paste this, along with your files:

```text
Use open-lip-sync to turn my mouth art into a sprite pack:
1. Put my files in one folder. If you can tell which mouth shape a picture is, name it after
   the shape: rest, mbp, ee, eh, ah, oh, oo, fv, l (see the shape table in the README).
2. If the background isn't plain or transparent, cut the mouth out first.
3. Run: openlipsync pack <folder, picture or video> -o my-mouth
4. Open my-mouth/preview.jpg. If a shape looks wrong, rename the right picture to that
   shape's name and run pack again.
5. Use it: openlipsync sync <video> <audio> --sprites my-mouth -o out.mp4
```

You can also start from the built-in mouths and redraw them:

```bash
openlipsync library --export my-mouth --size 400   # 45 PNGs: 9 shapes x 5 views
```

Files are named `ah.png` (front), `ah_34_right.png`, `ah_34_left.png`, `ah_profile_right.png` and `ah_profile_left.png`. Anything missing falls back: a missing left or right view is mirrored from the other side, a missing view uses the front drawing, and a missing shape uses a similar one. So a pack of just `rest.png`, `ee.png` and `ah.png` still works.

## How it works

1. **Words.** whisper.cpp transcribes the audio locally, with a time for every word.
2. **Sounds.** Each word becomes phonemes (the CMU pronouncing dictionary, plus spelling rules for names and slang). The phonemes are spread across the word's time, with vowels held longer than consonants.
3. **Shapes.** Each phoneme maps to one of the nine shapes. For each video frame, the shape that covers most of the frame wins. M, B, P and F, V get priority because they're short but your eye looks for them. Shapes appear 40 ms before their sound, the way animators lead.
4. **Loudness check.** Where whisper says a word is still going but the audio is silent, the mouth closes. Where there's sound but no word (a laugh, a grunt), loudness drives the mouth.
5. **Place.** Face tracking (MediaPipe's face landmarks, run on a 720-pixel copy of each frame) gives the lip line, the head's tilt and how far it's turned. The mouth's size comes from the 3D distance between the outer eye corners, which stays the same as the head turns. If no face is found, it tries again on a mirrored copy of the frame, because MediaPipe often finds a profile facing one way but not the other. Hard cuts are detected, either from the picture changing all at once or from the face jumping in place, size or angle between two frames. Each shot is then handled on its own: at a cut, the mouth jumps straight to the face in the new shot instead of sliding there, and a shot with no face gets no mouth. Within a shot, frames where the face is lost are filled in from the frames on either side, and everything is smoothed to remove jitter. Side on, the cartoon's front edge sits on the face line the cover redraws, just behind the front of the real lips, and the mouth sits a little lower, because a cartoon mouth opens by dropping its jaw. With several people, every face on every frame is found (up to 6 at once). Faces are linked from frame to frame by position and size into short tracks, and tracks are joined into people by their colours (face, hair, clothes). Tracks seen at the same moment are never joined. If the person you picked is gone for more than 1.5 seconds, the mouth is hidden. Point tracking follows the texture around your starting point with optical flow, so it keeps up with moves, zooms and rotation. It also remembers what the subject looks like (the starting look, plus new angles as it turns) and pulls every frame back onto that look, so the position and size don't drift over a long clip. When the flow jumps or the match gets weak, it searches the whole frame at a range of sizes. That finds the subject again after a cut or after it leaves the shot, and the mouth is hidden while it can't be found. On a 24-second test clip with known motion, cuts and a 3-second cut-away, the mouth stayed within about 1% of a mouth width of the true spot.
6. **Draw.** The mouth is drawn in code at 4x size and scaled down for clean edges, turned to match the head, laid over each frame and muxed with the new audio by ffmpeg.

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

## Vision

open-lip-sync starts with flat cartoon mouths because they're simple, fast and run anywhere. The goal is bigger: open lip sync for every look, from 2D animation to 3D characters to live action, all open source and running on your own machine.

## Roadmap

- Animal face detection, so pets don't need a starting point
- Several speakers in one run (today it's one run per speaker, chained with `--keep-audio`)
- Telling people apart by their face, not only their colours (for look-alikes in matching outfits)
- More mouth styles (lips, beak, monster) and emotion variants (smile, frown, shout)
- 3D: mouth shapes as blendshapes or visemes for 3D characters (Blender, glTF, game engines)
- Live action: photoreal mouths that match the person
- Speed: reuse drawn mouths across frames, a lighter lip cover, and drawing frames on several CPU cores
- A small web app: drop a video and an audio file, click the mouth, download

## Contributing

Pull requests are welcome: new mouth styles, better tracking, speed-ups, 3D and live-action experiments, docs and bug fixes. See [CONTRIBUTING.md](CONTRIBUTING.md).

Anyone who contributes valuable code that gets merged earns a permanent mention on the official website, [openlipsync.com](https://openlipsync.com), if they want one.

## License

MIT

Demo footage: the dogs in `demo-dog-turns.mp4` are from Pexels (videos by Aniya Bourne and Samson Katt).
