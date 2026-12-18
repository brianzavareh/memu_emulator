# Top Lords Breakout: lessons for copying a YouTube guide

Living notes: update after every attempt that teaches something.

## Fast procedure for a new guide video (second video took ~3 min to a first replay)
1. `yt-dlp -f "bv*[ext=mp4]" <url>` (retry on HTTP 403, it resumes).
2. `python guide/guide_track.py video.mp4` (~75 s for 69 s of 1180×2554 video) → `<video>_world.csv`: t, troop x (blue cloth median, green bars if any), road divider x.
3. Find the guide's battle-time 0: correlate enemy/barrel layout (top of road) with a known-aligned run (`guide/align_clock.py`). The new guide's frame 0 was battle 0.
4. Replay: `python guide/replay_held.py N lead gain xoff tshift maxstep pre <world.csv> <t0> <tend> [holdmax holdfrom aim]` (run from repo root, MEmu up, DEFEAT screen showing). Best so far: `N 0.2 0.03 0 -0.1 60 0.4 <csv> 0 60.5 1.0 15 0`.
5. After each run: `guide/side_by_side.py screens/lvl36_runN out.jpg 2 4 6 ...` (env GUIDE, T0V) and `align_clock.py` to check the clock.

## Game mechanics
- Troop moves only left/right on one line; enemies walk down. Fixed level: same enemies, same spots, same times.
- Movement = hold and drag; the troop moves by the finger's delta (~1.07×), not to the finger's x.
- Arrows fire automatically at what's in range in front, barrels included. Barrel number = HP; breaking it adds a unit (barrels "1/3/5" at the start each give one).
- **Critical move (L36):** all three start barrels (1, 3, 5) must be broken before leaving the right lane at ~4.5 s. If barrel "5" survives with 1–2 HP, the troop keeps shooting it, gets 0 kills, and dies at ~15 s (seen in 7 runs).
- The guide's archers break barrels ~0.5 s faster than ours at the same spot and time. Likely the guide account is stronger; that gap grows into half the army by ~30 s (our ceiling ≈ 40–44 s).

## Video → game mapping
- Use road-relative x: world = troop x − divider x (divider = white centre strip at y≈0.5; found in 92–97% of frames). Video → MEmu scale 0.72 (road 0.722 vs 0.51 of screen width). Camera has two pan states (divider ≈0.49 or ≈0.64–0.68).
- After the Try Again tap MEmu shows a "Reclaim the Land" card (saturated blue sky at the top). Battle time 0 = the first frame after it. Touches during the card are ignored; press again once it's gone.
- With that start, the live clock matches the guide within ~0.1 s (layout correlation).

## MEmu input/capture
- **Check the emulator frame rate first.** MEmu here was capped at 20 FPS (`fps` guest property in `MemuHyperv VMs/<vm>/<vm>.memu`; measure with `dumpsys SurfaceFlinger --latency "SurfaceView - <activity>#0"`). Guides are recorded at 60 FPS; at 20 FPS our archers broke barrels ~0.5 s slower. Set MEmu Settings → Frame rate 60.
- Raw /dev/input writes are ignored. `input swipe` lifts the finger, lags ~0.3 s, and gave 0 kills.
- Finger→troop ratio measured from logs = 0.93–1.00 world units per screen width of finger travel (use 0.95, not 1.07). Take the finger origin from the live divider on the first battle frame (0.562 at start, not 0.635).
- The intro card ignores touches (pressing/dragging through it does nothing; tapping it doesn't skip it), but the world already runs under it: barrels march during the card. So the start lag vs a guide (~0.7 s on L36) can't be removed.
- Held finger: Android's built-in `monkey --port 1080` (adb forward tcp:1080) with `touch down/move/up`: ~4 ms per command, no download. Keep its `adb shell` open for the whole run; it exits when the client disconnects.
- Screenshots: Windows Graphics Capture (~10 ms, works covered, not minimized). ADB screencap is mostly black.
- UI: Try Again at (270, 1100) on 800×1280, see `ui.json`.

## Automated: `python -m game_solutions.top_lords.guide.auto <stage> [--difficulty hard] [--video URL]`
Searches YouTube (yt-dlp), keeps titles naming the stage + difficulty, downloads, counts end survivors,
picks the most survivors (newest on ties), builds the plan, replays from Try Again until VICTORY,
saves `timelines/breakout_<stage>_<difficulty>.json` + win log + guide csv. Start on the stage's result
screen (Try Again) or pass `--start x,y` (stage node on the map).

## WON: Nightmare 8 (x2, beat 6.19%) - guide Ok2t7wCZgiM (Brian's pick), move player, try 81043
- **Guide tracker**: a blue tree shadow on the snow looked like the troop (plan said "stay far left"). Rank blue groups
  by real blue pixels, not dilated area. Always check the overlay/move sheet (`moves.png`) before playing.
- **Move player** (`moves.py`, `MOVES=`): the guide as a list of moves (start/end time and spot); finger still between
  moves, one quick correction per hold. Rule layers (aim/dodge/hold/clamp) off. 12 s -> 30 s at once.
- **Finger slack**: the game swallows ~20-50 px (median 27) after a direction change: `BACKLASH=25`.
- **Never leave a spot earlier than the video**: an "arrive earlier" fix must speed the move up, not shift it (a shifted
  dash left the crossbow barrel unbroken).
- **What shows a mistake**: barrel numbers vs the video at the same second (`labels.py`); army area can't see one
  missed barrel; some recordings have no HUD enemy counter. Runs vary: judge from 2 plays.
- Seeking a video costs ~0.5 s per call: read frames in one forward pass (`auto.frames_at`).

## WON: L47 Hard, try 28 overall (x23, beat 76.41%) - guide 0zR04fctXQs (Brian's pick)
- **Find the best guide**: YouTube search missed it. `find_guides` now also scans the Shorts filter and
  guide channels' own Shorts/videos tabs (PIRX Parx posts "Top Lords Breakout: Hard Stage N - 99.x%" for Hard 41-48 + Nightmare).
  Titles must say "Top Lords"; the stage is verified in-video (battle title, or the result screen when the top is cropped).
- **Wall stages**: wall in >= 25% of guide frames (the army hides it late); keep its dominant position, lock the live
  wall after the camera settles (`DIVLOCK`), take the guide's side of the wall (`WALLGUIDE`), no dodge from a box the
  guide stands under (`DODGEGUIDE`), never further out than the guide (`CLAMP`).
- **Dashes**: arrive early in barrel lanes right of the wall (`EARLY=0.25`) and 20 px finger steps: 16 s -> 27-29 s on
  the old guide. Crossbow-hero barrels come from those dashes.
- Results vary a lot run to run (11 s to win with the same plan): run batches, read the per-try summary line.
- Per-try check: `deviation.py <log.csv> <plan_world.csv>` lists guide / target / troop per 0.5 s and the rule that moved it.

## WON: L46 Hard, try 5 (x50 survivors, beat 99.74%), ~30 min from search to win
- Guide oqwo-HZNe8s (only Hard 46 video). Plan from the pipeline, no hand-tuning of the route.
- **No white middle wall on some stages** (46): steer by the road centre between the snow edges
  (`road.road_center`); the wall rule is off. `road.wall_x` decides per stage (guide frames; live check warns).
- **Guide recordings differ in aspect** (46 guide 0.46 wide): scale guide x by road widths (KX 0.737 vs 0.72).
- **Battle start** in a guide = the red enemy counter in the top HUD (splash ends ~0.05 s before).
- **Guide troop tracker**: big armies spread; median of all blue drifts toward soldiers standing on barrels.
  Use the blue group nearest the last x among groups >= 30% of the biggest. Fixing this took 28 s -> win.
- **Box dodge for big armies** (`ARMYW=1`): margin = army half-width and its real front row, not 0.05/0.66.
- Tries: 10 s (old tracker), 12, 28.6, 27.4 s, then win with the group tracker + army-wide dodge.

## WON: L36 Hard, run 118 (x7 survivors)
`guide/replay_held.py` with `timelines/breakout_36_hard.json` settings (env STEP=17 RATIO=1.07 HOLDUNTIL=6 WALL=0.08 DODGE=1 ENDT=42.3, lead 0.1). Not every run wins (late-game variance); retry until it does.

**What finally made it work (apply to every stage):**
1. **The game ignores finger moves faster than ~1,000 px/s** (≈17–20 px per 16 ms frame on 800 px wide). Big jumps or bursts are dropped. Stream the finger at 60 Hz in ≤17 px steps (`streamer()`), re-grip at the screen edge (lift + down at centre; the drag is relative). Max troop speed ≈1.4 world/s. Measure with `guide/measure_input.py` on a new emulator/game.
2. Finger→troop ratio 1.07 (only valid with honoured steps). Input latency ≈0.12 s → lead the plan by 0.1 s.
3. End phase: park pinned against the wall like the guides, no closed-loop correction or dodging (moving near the enemy mass kills soldiers).
4. Wait under the opening barrels until they break (first 6 s only); later waits overshoot (arrows in flight finish them) and hit red signs.
5. Never stand under the white middle wall; keep the side you're on.
6. Pick the guide with the most survivors at the end (L36 guides: 5–7, similar).
7. Tools: `guide/kills.py` (kill counter OCR curve vs guide), `guide/move_lag.py` (per-dash lag), `guide/boxes.py` (live boxes / contact risk), `guide/cursor_track.py`.

## Top rules (Brian, Hard/Nightmare)
1. **Troop level doesn't matter in this mode: only movement timing.** (My earlier "strength gap" guess was wrong.)
2. **A live box (number > 0) that reaches the troop kills the soldiers it touches.** Break every box you take before it reaches the troop line; for skipped boxes, be out of their lane when they arrive. Never walk into a live box.
3. **No wasted arrows:** don't stand under the white middle wall (arrows into it are lost), don't shoot red "-N" signs, and dash across empty stretches between volleys.
4. **Start of stage:** the first arrows matter; be under barrel 1 by the first volley.
5. **Unit types:** regular archers shoot straight; a special soldier fires 8 arrows per attack (2 volleys of 4) at angles; stand a bit right under barrels so its spread hits them.
6. **Avoid contact with the enemy mass** late in the stage: troops die fast when enemies reach them.
7. **Red gates: never touch one worse than -5** (e.g. -80 kills every regular soldier at once); -1..-5 is acceptable. Check side moves: the army's full width must clear the gate when it reaches the troop line.
8. **Fire-holding enemies** throw fire at our soldiers if they live long; killing them earlier is often (not always) worth a detour.
9. **Check the guide's game version first** (sign/barrel values, heroes in the first seconds vs our screen): older recordings differ.
10. **Wall stages: the camera pans with the troop**, so the wall moves on screen (N12 0.49 <-> 0.68). Measure from the wall seen in each frame; scale by wall-to-edge widths per side at the troop depth (KX ~0.72-0.75 for every recording so far).

## L36 Hard script (guide OMsEhe96uI4, battle time)
Stops ≥0.6 s, troop x relative to the road divider in divider-to-wall units (|x|>0.5 = past the measured wall, i.e. pressed against it). Moves between stops take 0.1–0.4 s.
Critical: stop 1 (break barrels 1/3/5 before 4.5 s); stops 6–7 (barrels 11 → 47/56, -300 gate side); 13 (barrel 65 at ~26 s); 19–21 (break 280 then park far right 42.5–53 s while enemies mass left); 23 (dash far left at 55.3 s) and back far right at 56.9 s.

| stop | from s | to s | road x (-0.5 left wall .. +0.5 right wall) | where |
|---|---|---|---|---|
| 1 | 0.3 | 4.5 | +0.44 | far right |
| 2 | 4.7 | 6.4 | -0.26 | left |
| 3 | 6.5 | 7.8 | -0.40 | far left |
| 4 | 7.9 | 10.8 | -0.63 | far left |
| 5 | 11.0 | 13.0 | -0.33 | left |
| 6 | 13.4 | 15.2 | +0.48 | far right |
| 7 | 15.3 | 18.0 | +0.38 | right (barrel lane) |
| 8 | 18.2 | 19.3 | -0.30 | left |
| 9 | 19.4 | 20.4 | -0.48 | far left |
| 10 | 20.5 | 22.7 | -0.57 | far left |
| 11 | 23.1 | 23.8 | -0.22 | left |
| 12 | 24.0 | 24.8 | -0.50 | far left |
| 13 | 25.2 | 26.5 | +0.42 | far right |
| 14 | 27.8 | 29.0 | -0.25 | left |
| 15 | 32.9 | 33.6 | -0.78 | far left |
| 16 | 34.9 | 35.9 | -0.59 | far left |
| 17 | 37.5 | 38.1 | -0.40 | far left |
| 18 | 38.6 | 39.3 | -0.05 | centre |
| 19 | 40.2 | 41.6 | +0.36 | right (barrel lane) |
| 20 | 41.7 | 42.4 | +0.50 | far right |
| 21 | 42.5 | 53.0 | +0.67 | far right |
| 22 | 53.6 | 54.8 | +0.66 | far right |
| 23 | 55.3 | 56.4 | -0.59 | far left |
| 24 | 56.9 | 60.4 | +0.67 | far right |

## Cursor-visible guides (better source)
Videos recorded with a visible mouse cursor (e.g. the official ulBfl7CZSvo) show the real finger: `guide/cursor_track.py video.mp4` → `<video>_cursor.csv` (t, cursor x/y, troop x). Cursor = small white blob below the troop (found ~60% of frames; lost over bright effects). Cursor moving while the troop stays = finger lifted and re-placed.
L36 finding: the player lifts only to regrip after pinning the troop against a wall (4.4, 13–15, 25, 27, 37–38, 47, 56–58 s); it never lifts to make the troop stop mid-road. Holding one finger (our way) is equivalent. Troop/cursor ratio there 1.26 (different screen scale). Its route matches OMsEhe96uI4 except it goes right at 36.5 s (vs 40.2) and stays left after 55 s; copying the earlier right move did not help us (42, 42, 29 s). That video's older version shows an enemy counter (215 at start) under the title.

## Attempt log (L36 Hard)
- Tries 3–6 (`input swipe`): troop moved, 0 kills.
- 7 (held finger, screen-x mapping): 111 kills, died 0:45.
- 8–15 (old guide XgtAtwtzM34, world x): tracking error 0.04; died 12–35 s; start bugs (finger origin, intro-ignored touch).
- 16–17: start detector fired on the intro card → fixed by splash detection.
- 18–33 (new guide OMsEhe96uI4): 0:38, 0:44 best (run 20). ~Half the runs die at 15 s (barrel 5 unbroken). Waiting under the barrel from 3 s stops that but costs a unit (26–35 s). Aiming at the barrel's x was worse (3/3 died at 15 s).
- 34–42 (wait ≤0.7 s under barrel 5 from 3 s): 48, 29, 15, 46, 38, 40 s. Reaching the lane 0.3 s early (37–39): all died at 15 s. Kill gap vs guide ≈ 20 at 32–40 s; barrel "280" left at 2 HP at ~35 s.
- Hard 36 has no pre-battle screen (map tap → battle). Strength gap must come from account upgrades.
- 43–46: longer late barrel wait (2 s) worse (15, 22, 33 s). Measured game FPS = 20 → asked Brian to set MEmu to 60.
- 47–56 at 60 FPS (Brian set MEmu to 60; measured 60): barrel damage pace unchanged, so FPS wasn't the gap. With ratio 0.95 + live start divider: 43, 44, 46 s, no early deaths. Shifting the plan later (−0.4/−0.7 s): worse (27–38 s). Death phase 42–46 s: pressed on the right wall, army too small. Root cause: first barrel breaks at 1.8 s vs 1.0 s in the guide (card delay), which compounds.
- 57–63: retry fix (wait for yellow Try Again; a stray tap had opened the YouTube walkthrough). Barrel wait 1.0 s: 32.5 s. Hybrid "right at 36.5 s": 41.5, 41.9, 29.2 s. Plateau 42–46 s = army strength, not route.
- 64–91: kill-counter OCR (guide/kills.py) shows the gap grows 16–26 s and 30–40 s. Fixes: troop tracker took blue icons on barrel "280" for the troop (now nearest cluster); barrel waits after 6 s overshot into the −300 sign (HOLDUNTIL 6); finger hit the screen edge so dashes stalled (edge regrip after 6 s, MAXS_LATE). guide/move_lag.py: per-dash lag vs guide (was 0.2–0.9 s). Guide's barrels start ~0.9 s closer at its 0 s (SSHIFT). Best still 38–42 s.
- 92–118: wall rule, live-box dodge, input measurements (1,000 px/s cap), 60 Hz 17 px finger stream (55.7 s), end-phase park → run 118 VICTORY.
- Nightmare 2 (guide UJQfvcZH0Gg, ~100 tries, win run 2442): check the guide's game version first (sign values, hero glow); n_ZY6Nxzeek was older. Every reversal left 0.12 s late (finger slack + input lag): shift keys from the 1st reversal 0.12 s earlier. Equal-x keys must merge into one hold or its single fix comes too late. A fresh finger has no backlash. Hold fixes must skip troop reads when the blob merges with a blue gate / splits (area ratio) and when the banner hides the road centre (DIVLOCK on a fixed camera). Fix spots from the measured anchor error over several runs; the 10.5 s crossbow barrel stays ~25% luck, so judge later anchors on the runs that pass it.
