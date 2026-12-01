---
name: open-lip-sync
description: Put a talking cartoon mouth on any video, photo or drawing (a person, pet, object or doodle), driven by any voice file such as an ElevenLabs line, using the open-source open-lip-sync tool. It runs offline. Also turns the user's own mouth art (a set of images, one picture or a video) into a reusable mouth library. Handles several people in one video (pick who talks, or make two characters hold a dialogue) and follows animals and objects for the whole clip. Use for "lip sync this", "make it talk", "cartoon mouth", "South Park mouth", "make the guy on the left say this", "make them talk to each other", "open-lip-sync", "openlipsync", or "use my own mouth drawings".
---

# open-lip-sync

The tool is a command-line program called `openlipsync`. Everything runs on the user's machine. Never upload their video, audio or art anywhere.

## 1. Install (once)

Check first: `openlipsync --version`. If that works, skip to step 2.

Needs: `ffmpeg`, and `uv` (or `pipx`). `whisper-cpp` is optional, but it's what makes the mouth follow the actual words.

```bash
# macOS
brew install ffmpeg whisper-cpp uv
# Linux: install ffmpeg and uv with your package manager; whisper.cpp from https://github.com/ggml-org/whisper.cpp

uv tool install --python 3.12 "openlipsync[track] @ git+https://github.com/beausterling/open-lip-sync"
# or: pipx install --python python3.12 "openlipsync[track] @ git+https://github.com/beausterling/open-lip-sync"
openlipsync --version
```

Face tracking (MediaPipe) needs Python 3.10 to 3.12, which is why the command pins 3.12. On first use, a small speech model (~150 MB) and the face model (4 MB) download into `~/.cache/openlipsync`.

To update later, run `uv tool upgrade openlipsync`.

## 2. Make something talk

```bash
# a person on camera: the face is found and followed, and the real lips are hidden
openlipsync sync talking-head.mp4 voice.mp3 -o out.mp4

# an animal, object or drawing: say where its mouth is on the first frame and it's followed
openlipsync frame pet.mp4                     # writes frame-grid.png with a 0.1 grid
openlipsync sync pet.mp4 voice.mp3 --track point --x 0.5 --y 0.52 --mouth-width 0.13 -o out.mp4

# a still picture, nothing tracked
openlipsync sync drawing.png voice.mp3 --x 0.5 --y 0.66 --mouth-width 0.3 -o out.mp4

# just the mouth, on a transparent background, to drop into an editor
openlipsync mouth voice.mp3 -o mouth.mov
```

For the point and still modes, open `frame-grid.png` yourself and read the mouth's x and y off the grid. Values are fractions of the frame.

### Several people: pick who talks

With more than one person in the video, the tool numbers everyone and follows only the person you pick. It keeps following them as they move, through cuts and when they swap places. The mouth disappears while they're off screen and comes back when they return. With no pick, it follows person 1, the one on screen the most.

```bash
openlipsync people clip.mp4          # writes people.png: everyone numbered, and prints when each is on screen
openlipsync sync clip.mp4 voice.mp3 --person 2 -o out.mp4
# or point at them: the face nearest a spot (fractions of the frame) at a given second
openlipsync sync clip.mp4 voice.mp3 --pick 0.72,0.4 --at 3.5 -o out.mp4
```

1. Run `people` and open `people.png` yourself.
2. Match the user's description ("the woman on the left", "the guy in the red cap") to a number.
3. If two people look alike, or you're not sure, show the user `people.png` and ask them which number.

**Two characters talking (a dialogue).** Run once for each speaker. The second run goes on the first run's output, with that speaker's voice and `--keep-audio` so the first voice stays in the mix:

```bash
openlipsync sync clip.mp4 alice.mp3 --person 1 -o step1.mp4
openlipsync sync step1.mp4 bob.mp3 --pick 0.7,0.45 --at 2 --keep-audio -o final.mp4
```

Each voice file should cover the whole video, with silence while the other character speaks. Use `--pick` for the second run: the numbering can shift once the first person has a cartoon mouth.

### Animals and objects: follow them for the whole video

```bash
openlipsync frame pet.mp4 --at 4      # find a moment where the subject is clear, then read x/y off the grid
openlipsync sync pet.mp4 voice.mp3 --track point --x 0.65 --y 0.68 --at 4 --mouth-width 0.12 -o out.mp4
```

Where to put an animal's mouth: on its real mouth, with the top of the cartoon just under the nose. On a short muzzle (a golden retriever face-on) that's right below the nose; on a long one, put it on the real lips, lower down. Make `--mouth-width` about 1.2 to 1.4 times the width of the nose. Much bigger looks like a giant grin; at the nose's width or less it gets lost on a close-up. Check a frame before handing it over. The real mouth is softened under a blurred patch automatically (`--no-cover` turns that off; `--cover` adds it to a still picture).

**When the animal turns its head**, look at a frame every half second and write down when it faces the camera, 3/4 or side on, then pass `--turns` as seconds:degrees (+ = facing frame right, 45 = 3/4, 90 = profile), e.g. `--turns 0:0,6:0,7:-40`. The cartoon switches to its 3/4 and profile drawings to match. For a profile, put `--x` just behind the front of the lips. A cut to a very different angle needs its own run (split the clip at the cut, render each part with its own `--x/--y/--at`, then join them). A black mouth vanishes on a dark muzzle, so prefer a light-faced animal for demos, or change the colour with `--mouth-color`.

- **Both directions:** tracking starts at `--at` and runs forwards and backwards from there.
- **No drift:** the tool remembers what the subject looks like, so the position and size stay locked on it over long clips while it moves, zooms and turns.
- **Off screen and cuts:** the mouth is hidden while the subject is out of shot, and the subject is found again after a cut.
- **When re-finding fails:** if the subject comes back looking very different (for example, from behind), the mouth stays hidden for that shot. Render that part separately with its own `--x/--y --at`.
- **Several animals or objects:** pick the one you want with `--x/--y`. For a dialogue, chain two runs with `--keep-audio`, as above.

Useful options:
- `--mouth-scale 1.2` makes the mouth bigger relative to the face (face mode).
- `--no-cover` keeps the person's real lips visible. By default they're hidden under a soft patch of their own skin tone.
- `--save-track t.json`, then `--track-file t.json`: track once and re-render quickly while you adjust the look.
- `--debug` draws the tracked point, turn and size on the video. Use it when the mouth lands in the wrong place.
- `--engine energy` is for singing, other languages or animal sounds, or when whisper-cpp isn't installed.

Check before you hand it over: grab two or three frames (`ffmpeg -ss 2 -i out.mp4 -frames:v 1 check.png`) and look at them. The mouth should sit on the mouth, and the real lips shouldn't show.

## 3. The user's own mouth art

If the user gives you mouth art, turn it into a sprite pack and pass it with `--sprites`:

```bash
openlipsync pack <their art> -o my-mouth
openlipsync sync video.mp4 voice.mp3 --sprites my-mouth -o out.mp4
```

`<their art>` can be any of:

| They have | Run | What happens |
|---|---|---|
| A set of images (any names) | `openlipsync pack art-folder/` | Each of the 9 shapes takes the closest image: the most closed is `rest`, the most open is `ah`, the narrow round ones are `oo` and `oh`, the wide flat one is `ee` |
| Images already named by shape | same | Files named `rest`, `mbp`, `ee`, `eh`, `ah`, `oh`, `oo`, `fv`, `l` (also `mouth_ah.png` and the like) keep that shape. This gives the most control |
| One picture of a mouth or smile | `openlipsync pack smile.png` | Every shape is made by stretching or squashing that one drawing, so it works but looks simple |
| A video of an animated mouth | `openlipsync pack mouth.mp4` | Frames are sampled (8 per second; change with `--fps`) and the best frame is picked for each shape |

Rules for good results:
- Art should be on a transparent background, or on a plain one-colour background (`--tolerance 60` if the background is a bit uneven). For a busy background, cut the mouth out first.
- One mouth per image, with nothing else in the picture.
- Always open `my-mouth/preview.jpg` and check it. The rows are front, 3/4 and side profile; the columns are rest, mbp, ee, eh, ah, oh, oo, fv, l. If a shape picked the wrong picture, rename that file to the shape's name and run `pack` again.
- The 3/4 and profile views are generated by squeezing the front drawing. If the user has real side-view drawings, add them to the pack folder as `ah_34_right.png`, `ah_profile_right.png` and so on. Left views are mirrored automatically.

The nine shapes, for naming art:

| Shape | Sounds | Looks like |
|---|---|---|
| `rest` | silence | closed, relaxed |
| `mbp` | M, B, P | lips pressed |
| `ee` | EE, S, T, K, N | wide, a little open, top teeth |
| `eh` | EH, AE, "uh" | medium open |
| `ah` | AH | wide open |
| `oh` | OH, AW, R | round, open |
| `oo` | OO, W | small pucker |
| `fv` | F, V | top teeth on the lip |
| `l` | L, TH | open, tongue up |

## Troubleshooting

- "no face found" or the mouth is in the wrong place: try `--track point` with `--x/--y`. Also check `--debug`.
- The mouth is on the wrong person: run `openlipsync people`, then pass `--person N`, or `--pick X,Y --at T`.
- An animal's mouth vanishes partway through: the subject was lost (out of shot, or it changed too much). Start from a clearer moment with `--at`, or render that stretch on its own.
- A profile shows the 3/4 mouth: lower `--profile-at` (default 70).
- The mouth is too big or small: `--mouth-scale`, or `--mouth-width` in point and still modes.
- The mouth is out of time with the voice: install whisper-cpp. Without it the tool falls back to loudness only.
