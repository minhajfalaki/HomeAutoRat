# Handoff, 2027-01-01: picture tool, then the acceptance list

Branch `phase-6-house-standard`. Nothing of phase 6 is committed or pushed. Gates 6a to 6f are approved. Spec: `SPEC_HOUSE_STANDARD.md`. Why things are as they are: `docs/decisions.md`, newest 230 to 240; the next number is 241.

## Next, in this order (owner, 2027-01-01)

1. **Picture tool.** Every failed walk gets a picture sheet by itself; failures that are a movement (a fall, an arm moving a door, stuck) also a short video. Reports begin with the pictures, words only as captions. The owner found the trial sheets clear: `work/pictures/lost_floor.png`, `lost_chairs.png`.
   - Trial code, only for "lost": `work/house_6f/shot.py` (replays one walk, keeps what the camera saw at the last match before "lost") and `work/house_6f/sheet.py` (draws the sheet). Learned there: never copy MjData inside a step, keep `qpos` and the mocap poses and rebuild; the outside view must look from where nothing stands between; say "does not fit the map", not why, until it is counted.
   - It belongs in `tools/`, for any house, used by `tools/nav_eval.py`, `tools/house/room_eval.py` and `tools/scenario_eval.py`. It may read the true state, as it only reports; nothing in `perception/`, `nav/` or `sensors/` may depend on it. Existing: `tools/walk_video.py` (camera videos), `tools/nav_replay.py` (live in the viewer), GIFs of `nav_eval`.
   - Failures to try it on, all replayable: case files and results in `work/house_6f/check3/`. Reference house: terrace 146 (no route at the start, though the access report says reachable, not traced), doors 147/1 (an arm moved the terrace door by 11 cm), furniture 147/1 (lost). Flat: mid_box 147/1 ("blocked"). Falls: robots moved by hand, `work/house_6f/tele.py`.
   - Show the owner the result before going on.
2. **Acceptance list** at the end of the spec. Known obstacle: it says the flat passes the checker; the flat is refused with 49 errors and 52 warnings. They were accepted "for now" in decision 203. To be repaired or decided by the owner.

## Later, as a step of its own, agreed in principle

The false "lost". First try: helped (apartment 11 of 12 instead of 9 of 12) but did not pass its check, so it is **not** in the code; kept as `work/house_6f/lost_fix.patch` (decisions 234 to 239). Direction discussed: match the last few seconds of views together instead of one picture; where a view proves nothing, go on by the robot's own movement until the uncertainty is too large; trust far, dark and plain surfaces less. The map keeps the last word: a robot that was carried away must still notice.

## Rules of the owner

- Stop at every gate and wait. Commit and push only when asked. Never commit `docs/handoff_4d.md`, `tools/detect_scan.py`, `web/remote_hold.png`.
- Before any commit switch the web viewer's files back to the flat: `web/public/parts.json` holds the reference house now.
- No training of the walking policy. Estimator, map and planner never read the true state. No room names or coordinates in `sensors/`, `perception/`, `nav/`. Robot limits never in a house file. The flat keeps working.
- Seeds and the measure of passing go into `docs/decisions.md` before any run; never tune on check seeds; a fix that does not hold on new seeds stays out. Used: 0-5, 10-15, 20-24, 30-49, 50-57, 60-67, 70-73, 77-81, 101, 102, 110-114, 120-124, 130-132, 140-147, 900. Reserved: 200-209. New from 148.
- At most about 3 hours of test runs in total; able to go on after an interruption; no code change while one runs. 16 GB RAM: about 2.1 GB per live walk, at most 3 at once. Look at free memory and disk first (E: 51 GB free).
- No `gh`. The owner merges in the browser: compare link and click-by-click steps, base `main`.
- Results in plain words, with failures, open points and pictures; one clear question when approval is needed.

## Running

`.venv/Scripts/python.exe`; each `tests/test_*.py` runs by itself (17, all pass on 2027-01-01). House: `--house reference`, `--house flat` (default) or a path; the converted apartment is `work/house_6f/t2v`. `docs/decisions.md` has Windows line ends: append with `.venv/Scripts/python.exe work/house_6f/dec.py <textfile>`.
