# astro-bridge

A small local web app that drives a Canon EOS 550D (Rebel T2i) over USB for night-sky
photography on macOS. One Python server owns the camera through gphoto2. A browser page shows
everything as it happens, on the Mac or on a phone over home Wi-Fi.

## Features

- **On-demand live view** with 1x/5x/10x zoom. It turns itself off after 2 minutes to save battery.
- **Star autofocus**: from the lens's infinity stop, a coarse sweep then a fine sweep of the focus motor, scoring each live-view frame by half-flux radius. It then returns to the sharpest point, always approaching from the same side to avoid gear slack. Near/Far nudge buttons are there for manual tweaks. The lens switch must be on AF. Live view only shows the Moon and bright planets; "Autofocus (real shots)" scores real 5 s exposures instead, so it works on ordinary stars (about 5 minutes).
- **Focus meter** that shows the half-flux radius of the brightest stars, with a history graph. Turn the focus ring until the number is lowest.
- **Shot sequences**: any list of ISO × exposure × count steps.
  - Exposures over 30 s use Bulb.
  - Exposures snap to real 550D shutter speeds (there is no 12 s; it is 10 s or 13 s).
  - A sequence stops on its own at 15% battery.
- **Mixed exposure and ISO stacking**: each frame is normalised to the first frame's exposure and weighted by its exposure time. Clipped pixels get zero weight, so short frames fill in the burnt-out cores of bright stars.
- **Live stack**: frames are aligned as they arrive. If the camera is re-aimed, a new stack starts automatically.
- **Meteor detector**: each frame is compared with the median of recent frames. Thin streaks trigger a beep and a red banner, and the frame goes into a gallery.
- **Exposure advice and histogram** after every shot. This includes the sky level and a warning when stars will trail at the current focal length.
- **Lens detection** from each RAW's EXIF, so there is nothing to enter. It sets the plate scale and the longest exposure before stars trail.
- **Star labels**: a blind pair-angle match against a bright-star catalogue labels the stars in the stack.
- **Dark frames**: one click takes a set of darks, builds a master dark, and subtracts it from every later frame.
- **Better RAW decoding**: CoreImage linear output, a gradient-removing asinh stretch and white balance calibrated on the stars.
- **Red night mode** for keeping your eyes adapted to the dark.

## Requirements

- macOS with Xcode command-line tools. `swiftc` builds two small helpers on first run.
- Homebrew packages `gphoto2` and `imagemagick`.
- Python 3 with `numpy`.
- Canon 550D connected by USB, with **Auto power off** disabled. Other Canon EOS bodies should mostly work, but shutter speeds and plate scale assume the 550D's 4.3 µm pixels.

## Run

```bash
python3 -I bridge.py          # this Mac only: http://127.0.0.1:8765
python3 -I bridge.py --lan    # also on your phone (home Wi-Fi); prints a private link with a token
```

macOS's `ptpcamerad` grabs the camera as soon as it is plugged in. The bridge stops it right before each camera command, and macOS restarts it on its own afterwards.

Downloaded RAWs go to `captures/raw/`, with JPEG previews in `captures/`. Meteor frames are copied to `meteors/` and darks are kept in `darks/`. None of these folders is committed.

## Safety

- The server listens only on `127.0.0.1` unless `--lan` is given.
- LAN access needs a random token, stored in `.token`.
- Raw `gphoto2` passthrough (`POST /cmd`) is accepted only from the Mac itself.

## Files

| File | Purpose |
|---|---|
| `bridge.py` | HTTP server, camera control, sequencer, processing queue |
| `astro.py` | RAW decode, stretch, histogram/advice, focus metric, alignment and stacking, meteor detection |
| `solve.py` | Bright-star catalogue and blind star identification |
| `page.html` | The web UI |
| `rawconv.swift`, `exifinfo.swift` | CoreImage RAW → linear TIFF, and ImageIO EXIF reader |

Self-check: `python3 -I astro.py`
