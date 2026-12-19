# Top Lords Breakout: lessons for copying a YouTube guide

Living notes: update after every attempt that teaches something.

## Playbook for any Breakout stage (no video needed)
What every win so far (Hard 36/46/47/48, Nightmare 2/7/8) had in common, as rules the agent (`agent/`) plans with:
1. **Only movement timing matters** (troop level has no effect). The stage is identical every try: same things, same lanes, same times. So learn the stage once, then plan.
2. **Opening decides the run.** Be under the first barrels by the first volley and break all of them before leaving (L36: barrels 1/3/5 by 4.5 s; N2: crossbow barrel by 10.5 s). A start barrel left at 1-2 HP keeps soaking arrows and the run dies at ~15 s.
3. **Red gates: -5 or better is fine, worse never.** A -80 gate kills every regular soldier at once. Shooting a red gate raises it (-20 -> -17), so a small one can be shot down and walked through; a big one is a wall: plan around it. An unread red gate counts as deadly.
4. **Blue gates grow when shot** (+0 -> +52 on N2): stand under a blue gate while nothing better is in range, then walk through it.
5. **Never touch a live barrel**: the soldiers it touches die (Hard/Nightmare). Break it before it reaches the troop line or be out of its lane.
6. **Barrel rewards**: a gold weapon icon on top = a hero (crossbow: 8 angled arrows per attack, stand a bit right of the target so its spread hits); blue soldiers on top = several archers; a bare barrel = one archer.
7. **No wasted arrows**: never stand under the white middle wall, don't stand where only red gates are in range, dash across empty stretches.
8. **Enemies**: shield soldiers, boars and sword soldiers walk down and kill on contact: shoot them before they arrive, never dodge through them, keep away from the enemy mass at the end (park against the side wall like the guides).
   **Fire throwers** (flame in hand) hurt the army from range while alive: kill them early when the soldiers they would burn are worth more than what else is in range (not always: a crossbow barrel can be worth more).
9. **Bosses** (all have a floating health bar with "xN" lives; `agent/perceive.bosses`, `agent/live.boss_threats`):
   - **Gold horseman / poison rider** (end boss of Nightmare 12 "640 x8" and 15 "2,000 x8"; pale-gold armour, red cape, rides down one side):
     throws **green poison straight down its own lane**: a pool about as wide as the boss (+-0.15 screen) lands on the troop line and
     stays ~0.8 s; everything in it dies (N15 guide 32.65 s). Tell: the boss's bar comes within ~0.15 screen of the army.
     Safe spot: **beside it, never in front** (guides shoot it from the side; arrows angle in). Move out ~0.5-1 s before, come back after the pool fades.
   - **Red sword knight** (mini-boss, round shield, "270 x6"; N12 ~28-31 s, N2 "800 x8"): walks into the army and swings a big sword that wipes the
     front rows (our N12 run died at 31.5 s that way; tell: sword raised ~0.2 s before). Kill it before contact or keep out of its column when it arrives.
   - **Barbarian with mace / spiked beast** (Nightmare 14, "840 x5", "4,000 x3"): area hits on the army (red burst); not yet studied.
   The guard (`BOSSGUARD=1`, on by default) keeps the army out of a close boss's lane and off poison pools.
10. **Spike fields** (dark brown floor tiles with grey cones at a road edge, N14/N15; often two back to back): standing on them is
    sometimes needed (guides do). Standing still only wounds the soldiers on the field once; **moving left/right while a field is under
    the army kills them** (Brian). So be in the guide's spot before the field arrives, keep still until it has passed, and never step
    onto a field sideways. Never move off a field to dodge the second one of a pair either: crossing kills the soldiers in between,
    so stand through both where the guide stands. The guard freezes the army while a field is under it (`spike-hold`, no dodging at all) and blocks entering one sideways (`agent/live.on_spikes`, `agent/perceive.spikes`); the simulator charges
    sideways moves on a field as deaths, so the planner gets into place first.
11. **Red gates can be shot past zero**: they then turn blue (N15: -69 -> +2 in ~0.7 s under a big army).
12. **Fire throwers** are red soldiers with an orange flame swirl in hand and a red glow on the ground (N12, ~8-12 s).
13. **Input**: hold one finger, stream <= 17 px per 16 ms frame (faster is ignored), ~0.12 s input lag, ~25 px slack after a direction change; the troop moves ~1.07x the finger.
14. **A winning video prevails over the rules** (Brian): when a successful guide is given, its moves beat every guard rule (spikes, red gates, boss lanes, barrels). Guards act only where we've left the video's path, or for a threat in a lane the video is clear of. Around every spike field the video passes (`landmarks.spike_fields`) only the video's own moves run; on a pad it stands on, the finger is locked.

## Agent: playing without a guide (`python -m game_solutions.top_lords.agent.run <stage> --difficulty nightmare`)
Pure RL would need thousands of one-minute tries. Instead: **map -> simulate -> plan -> play -> learn** (model-based):
- `agent/perceive.py`: one frame -> barrels (HP, reward icon), red/blue gates (value), enemy groups (size, fire), wall. Lane x uses the road edges at the object's own height (perspective).
- `agent/scout.py`: a try's frames -> stage map (`agent/maps/<stage>_<difficulty>.json`): screen speed v(y) fitted from barrels/gates, each sighting -> arrival time at the troop line, sightings clustered per object. Maps from several tries merge.
- `agent/sim.py` + `agent/plan.py`: simulator (damage per soldier, barrel breaks, gate values, contact and fire losses) and a beam search over lane choices every 0.3 s; penalties encode the rules above.
- `agent/live.py`: in the player (`AGENT=` in `replay_held.py`) it re-plans the next 10 s every 1.5 s from what it sees (works on a never-seen stage), and the **red guard** (`REDGUARD=1`, on by default, also for guide moves) steers the army clear of any red gate worse than -5 in the last ~2 s.
- `agent/learn.py`: after each try, replays what we did in the simulator and refits its numbers to the real army size and barrel break times; `agent/knowledge.json` carries them to the next stage.
- Map quality: saved frames are full size in agent mode (OCR on half-size frames misreads gate numbers, e.g. -20 as -28).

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
11. **Spikes: position before, then freeze.** Pads come in pairs back to back; one pad costs health once, the second kills, and a sideways move on or among spikes kills everyone it drags across. What to do at a pair comes from the video: where it stands before the pads arrive and whether it goes onto pad A and stays still. All spike positioning happens before the pads reach the army, at the video's x (`landmarks.spike_holds` marks the video's windows; the plan target is frozen there from 0.4 s before, act 'spikehold'). Once on or entering spikes: no move at all, no hold fixes, kicks or guard dodges (guard `spike-hold`); never dodge the second pad sideways.
12. **Never add movements the video doesn't make**: every move must map to a video move or a real threat the video also avoids. Each try prints direction changes and distance vs the video and flags "TOO MANY MOVES" past 10%. Causes found on N13: hold fixes below a real error (now only > 0.03), the guard dodging a gate we were shooting up, two freezes taking turns, and a freeze that followed the jittery troop reading. A hold or freeze keeps the finger still; never steer by the troop reading while the plan holds. The counter also counts tracker jitter (~0.04 jumps with the finger still), so check the target column before blaming the plan.
13. **Don't dodge a red gate you are shooting up**: the video walks through it once it turns blue (N13 middle gate -48 -> +28). The guard skips a gate whose value rose by 8+ in the last ~2 s.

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
