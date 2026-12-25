# Handoff: sub-step 4e (correct drift against the known house map)

Work on SPEC_PERCEPTION.md sub-step 4e in e:\Roborat, on branch `phase-4-perception` (4a-4d are approved and merged;
pull first). Read CLAUDE.md, then SPEC_PERCEPTION.md (4e and the acceptance checklist), then the 4d sections of
docs/report.md and docs/decisions.md (decisions 88-95).

## Where 4d left things

- `perception/ekf.py`: error-state EKF (IMU + legs + VO). It already has `pose_fix(stamp, p, R, cov)` for 4e's map pose.
  That input is not tested yet: test it first. It goes through the same late-measurement history as VO (1 s).
- `perception/estimate.py`: `EstimatedPose`, the Phase 3 `PoseSource`. It has a weak height prior
  (`EstParams.height_sigma`, decision 90) that holds height until 4e. Replace or turn it off once the map match gives
  height; with VO the full-pose NEES is overconfident in height only.
- Recorded walks: `logs/walks/*.mcap` (5 walks, re-recorded after the foot-switch fix, decision 94). VO uses only the
  projector-off frames; the projector-on frames (full depth) are unused so far and are the natural input for ICP.
- `tools/fusion_cache.py` caches each walk once (`work/fusion_4d/cache/`); `tools/fusion_eval.py` runs the filter on the
  cache and writes `docs/renders/fusion_4d/`. Extend these, or add a map-correction cache and eval in the same style,
  rather than replaying the MCAPs on every tuning run.
- 4d result to beat: IMU + legs + VO max error 0.05-0.18 m and heading 0.16-0.88 deg/min. The target is within 5 cm and
  2° for the whole of every walk.
- Open3D is not installed in `.venv` (Python 3.11.18). Checking that it installs is spec step 3; fall back to WSL2 only
  if it doesn't.

## Working rules

- Use `.venv\Scripts\python.exe`.
- Tune on the recorded logs.
- Never let an estimator read the true pose: `tests/test_perception_no_truth.py` must keep passing. No room names or
  coordinates from this flat in `perception/`, `sensors/` or `nav/`. The reference map is built from the scene file and
  `model/articulations.yaml` only, leaving out every movable part.
- Cite every value, or mark it as tuning.
- Record decisions with dates in docs/decisions.md, numbered from 96.
- Don't commit `raw/`, `logs/`, `work/`, `tools/detect_scan.py`, `web/remote_hold.png` or `docs/handoff_4d.md`.

## Gate evidence (in docs/report.md)

- The error over all 5 recorded walks with map correction on, beside the 4d numbers.
- Corridor and doorway cases, showing the covariance inflation along the weak directions.
- The startup test, with the start perturbed by up to 0.3 m and 15°.
- The lost-detection test (robot teleported mid-walk, reported as lost, stops).
- The stretch goal (global relocalisation) is optional; say whether it was done.

Stop at the 4e gate and wait for the owner's approval; commit only when asked. Done when the gate evidence is in
docs/report.md and the owner has been asked to review it.
