# Decisions log

## 2026-12-18: Phase 1 start (owner)

1. **Policy.** `policy_humanoid` (22 joints, with arms). `policy_humanoid_legs` stays as a documented fallback only.
2. **Policy rate.** 25 Hz is confirmed; the config (`policy_dt: 0.04`) wins over the spec.
3. **Python.** The whole project moves to Python 3.11, one environment for everything. `work/bhl311` removed.
   (Upstream needs 3.11; the walker needs only numpy and onnxruntime.) `torch`, `omegaconf`, `pyyaml`, `inputs` sit in the
   default `upstream` dependency group, used only by upstream's reference sim2sim.
4. **Fall rule.** Fallen if base height above the lowest foot is below 60% of its standing value, or tilt exceeds 45 deg.
   Implemented with the torso point `imu_2` because the free-joint frame sits at floor level (see `docs/robot_notes.md`).
5. **Observation order.** Upstream's order wins; SPEC_NAV listed contents, not order. Noted in `docs/policy_contract.md`.
6. **Git.** One branch per phase, merged into `main` when the owner approves that phase's gate; Phase 0 and Phase 1
   never share a commit. `main` did not exist: all Step 1 branches (1a, 1b+1c, 1c2, 1d) were already ancestors of
   `1d4c81f`, so `main` was created there with nothing to merge. Phase 0 was committed on `phase-0-python-backend`
   (spec files and code as separate commits) and fast-forwarded into `main`; `phase-1-bhl-walking` was created from `main`.
7. **Upstream vendoring.** `third_party/Berkeley-Humanoid-Lite` is a real git submodule (HTTPS), pinned to a commit
   (hash in `docs/policy_contract.md`). Its nested submodules use SSH in upstream's own `.gitmodules`; we do not edit
   upstream, so `tools/bhl/setup_upstream.py` fetches them over HTTPS.
8. **Reproducible mirror.** `work/bhl_run` is rebuilt by `tools/bhl/setup_upstream.py`; `work/` is gitignored.
9. **Step 2.** Base pinned and every joint swept; results in `docs/robot_notes.md`.
10. **Keyboard walk.** The owner runs it in the viewer and reports back. `robot/walker.py` is not started until the owner
    approves `docs/policy_contract.md`.
