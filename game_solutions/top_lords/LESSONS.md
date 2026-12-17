# Top Lords Breakout: lessons for copying a YouTube guide

Living notes: update after every attempt that teaches something.

## Game mechanics
- Troop moves only left/right on one line; enemies walk down from the top. Fixed level: same enemies, same spots.
- Movement = hold and drag; the troop moves by the finger's delta (~1.0–1.15×), not to the finger's x.
- Arrows fire automatically at enemies/barrels in range in front. Waiting spots matter: stand where arrows hit the right target first.
- Barrels "+N" (right lane) add archers, red "−N" gates remove them. Pickup order matters.
- A single unit shows no green health bar; groups do (bright green, HSV 40–80 / S,V ≥140). Player units wear saturated blue.

## Video → game mapping
- Guide shorts are full phone recordings (e.g. 1178×2560); MEmu is 800×1280 (different aspect): never map screen x 1:1.
- The camera pans with the troop (divider clamps), so screen x ≠ position. Measure the troop relative to the road walls.
- MEmu walls ≈ x 0.25 / 0.76 of width; video walls ≈ 0.15 / 0.87.
- The guide may already move during the ~1 s intro ("Reclaim Territory"); start the clock from the same event in both.

## MEmu input/capture
- Raw /dev/input writes (sendevent) are ignored by MEmu. `input swipe` works but lifts the finger and lags ~0.3 s.
- Use a continuous held touch (scrcpy-server control socket) for precise paths.
- Screenshots: Windows Graphics Capture (~1 ms, works covered, not minimized). ADB screencap is mostly black.

## Attempt log
- L36 Hard, tries 3–6: troop moved but 0 kills; too much movement, wrong pickup order, ~1 s late start.
