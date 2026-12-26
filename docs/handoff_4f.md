# Handoff: sub-step 4f (navigate on the estimate, then evaluate)

Work on SPEC_PERCEPTION.md sub-step 4f in e:\Roborat, on branch `phase-4-perception` (4a-4e are approved and merged;
pull first). Read CLAUDE.md, then SPEC_PERCEPTION.md (4f and the acceptance checklist), then the 4e sections of
docs/report.md and docs/decisions.md (decisions 96-106). This is the last sub-step of Phase 4; its gate is the final gate.

## Where 4e left things

- `perception/estimate.py`: `EstimatedPose` is the PoseSource to swap in.
  - `pose()` gives (x, y, yaw) of the navigation centre. `cov()` gives its 3x3 covariance, for the 10 cm / 20 cm
    uncertainty rules.
  - `status()` is 'ok' or 'lost'. 'lost' is sticky until `reset_status()`.
  - It takes every sensor sample through `feed(sample)` and needs a `MapMatcher` (`perception/mapmatch.py`) built on
    `map/reference_cloud.ply`.
  - The PLY is gitignored (decision 106). If it is missing, rebuild it with `tools/build_reference_map.py` (about 1 min).
- **Accuracy on the 5 recorded walks:**
  - Max error 1.9-3.6 cm and max heading error 0.42-0.75 deg (VO + map).
  - All 40 perturbed starts converged within 21 s.
  - Navigation will start from the known spawn pose: give the filter a small start sigma, not the start-up test's
    0.15 m / 7.5 deg.
- **The live wiring to copy:** `tools/lost_test.py` already runs the estimator live and acts on 'lost'.
  - It builds the sensor rig, `EstimatedPose` and `MapMatcher` on `model/scene_bhl_sensors.xml`, feeds samples every
    tick, and stops the robot on 'lost' (`nav.cancel()`, then a zero walk command).
  - Navigation there still runs on the true pose. 4f swaps that.
- **Where navigation picks its pose:**
  - `sim/nav_bridge.py` builds `GroundTruthPose` (`self.pose`); `nav.navigator.Navigator` takes any PoseSource.
  - `tools/nav_eval.py` already swaps one in for `--pose-noise` (`NoisyPose`, 4a). Add the estimate the same way, as one
    config line or flag. Scoring (contacts, success, falls) must keep using the true pose, as it does now.
  - Nothing in `nav/` should need to change for the swap (spec step 1).
- **Navigation knows nothing about 'lost' or 'uncertain' yet.** Add that handling outside `nav/`, or behind the
  PoseSource, if the spec's "Nothing in nav/ changes" is to hold. Ask the owner if it can't.
- **Forward ToF for the safety stop:** `sensors/tof.py`, mount `tof_front` (pelvis height, 15 deg down, 8x8 zones,
  15 Hz; `config/sensors.yaml`).
- **Robustness settings already exist:**
  - Passive projector: `d435i.mode: passive` in `config/sensors.yaml`, with `EstParams.map_modes = ("passive",)`.
    Map matching then uses the sparser passive depth; this was never tested.
  - Clock offset: `clock_offset_s` in `config/sensors.yaml` (the note says 4f runs 0.005), with
    `EstParams.cam_clock_offset_s` for a calibrated clock.
  - The plainest-wall walk: the `plain_walls` route in `tools/odom_walks.py`.
- **Viewer:** `sim/server.py` streams `state` messages to the web viewer (`web/`, Remote mode; see `sim/README.md`). The
  ghost robot, the covariance ellipse and their toggle need the estimate added to `state` and drawn in `web/src`.
- **Open from 4e, still true:**
  - Height is overconfident (about 1-2 cm off).
  - The start-up search is somewhat overconfident.
  - Without VO the error goes over 5 cm.
  - Global relocalisation was not done.

## Check first: how long it takes to run

The full estimator live is slow. In `tools/lost_test.py`, 25-33 s of simulation took 180-260 s of wall time, roughly 0.1x
real time. The time goes to camera rendering, VO and ICP, and the simulation waits for each match. 4b measured 0.25x
real time with the camera in lockstep.

- **The scale:** Phase 3's `nav_eval` (100 pairs plus 20 named cases) took 148 s with 12 workers on the true pose. The
  spec asks for it on the estimate, repeated with 3 noise seeds, plus a full walk through every room and the robustness
  runs. Time one case before planning the rest.
- **Tell the owner the estimate** before starting long runs. Decide with them how many workers the GPU and CPU take, and
  whether any part can run on the recorded-log path instead.
- **Live matching is synchronous:** the simulation waits for each match, so live runs see no ICP latency. That is
  optimistic against the robot, and against `tools/mapmatch_eval.py`'s fixed 0.8 s / 10 s (decision 104). Decide how live
  runs model it, and say so in the report.
- **The 1-minute recording** of a tap-to-go trip on the estimate will be slower than real time. Record at sim speed and
  say in the report what speed the recording plays at.

## Working rules

- Use `.venv\Scripts\python.exe`.
- Never let an estimator read the true pose: `tests/test_perception_no_truth.py` must keep passing.
- No room names or coordinates from this flat in `perception/`, `sensors/` or `nav/`. Routes and cases live in `tools/`.
- Cite every value, or mark it as tuning. The spec's 10 cm / 20 cm and 0.15 m thresholds are given values; cite the spec.
- Record decisions with dates in docs/decisions.md, numbered from 107.
- Don't commit `raw/`, `logs/`, `work/`, `map/*.ply`, `tools/detect_scan.py`, `web/remote_hold.png` or
  `docs/handoff_4d.md`.
- When several processes load the model at once, Windows sometimes fails to open a mesh or texture file ("Error opening
  file", "STL file is empty"). The files are fine; rerun that case with fewer processes.

## Gate evidence (the final gate, in docs/report.md)

- `tools/loc_eval.py`:
  - a full walk through every room, with max error, RMSE and heading error;
  - `nav_eval` with 100 pairs on the estimate, beside the true-pose run (target: at least 95% success, zero contacts
    with walls or furniture, zero falls);
  - each of these repeated with 3 noise seeds.
- The uncertainty rules (half speed above 10 cm, stop and report `uncertain` above 20 cm) and the ToF safety stop, each
  shown working.
- The viewer: a ghost robot at the estimate, a covariance ellipse, and the toggle.
- The robustness runs (passive projector, 5 ms clock offset, plainest walls): report how far each misses the target.
  None may crash or fall.
- A 1-minute recording of a tap-to-go trip using only the estimate.
- The acceptance checklist in SPEC_PERCEPTION.md, every item ticked with its evidence or marked not met.

Stop at the final gate and wait for the owner's approval; commit only when asked. Done when the gate evidence is in
docs/report.md and the owner has been asked to review it.
