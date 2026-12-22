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

## 2026-12-20: contract approved, safe-envelope sweep (owner)

11. **`docs/policy_contract.md` approved**, including the finding that full-scale commands fall. `robot/walker.py` may start.
12. **Safe command envelope.** Walker clamp limits come from a measured grid sweep (`tools/bhl/envelope_sweep.py`), not from the
    trained range. Owner keyboard test: S+Q (vx -1, wz +1) fell; headless repro confirmed.
13. **Clamp from the sweep.** Fully safe box |vx| 0.5, |vy| 0.25, |wz| 1.5 (constant commands). Walker clamps to 80% of it:
    vx +-0.4, vy +-0.2, wz +-1.2. Phase 3's 0.3 m/s top speed fits inside. Revisit if the 60 s random test falls.
14. **Walker (step 5) written.** `robot/walker.py`: numpy + onnxruntime + pyyaml, one loop. `walk/stop/state/reset`, clamp
    vx 0.4 / vy 0.2 / wz 1.2, rate limit 0.8 / 0.8 / 2.5 per second. 60 s random-command test (command every 3 s) passes on
    10/10 seeds (`tools/bhl/walk_test.py`), max tilt 14.5 deg, min torso height 0.617 m. Parity test (step 6) is next.
15. **Parity test (step 6) passes.** `tools/bhl/parity_test.py`, 1000 recorded upstream ticks, max difference 0. The pipeline lives in
    `robot.walker.PolicyRunner` (no MuJoCo), which `Walker` uses, so the tested code is the shipped code.
16. **Spawn height and viewer.** `Walker.reset()` places the robot with feet 1 mm above the spawn floor height instead of upstream's base z = 0 (a
    4 cm drop). Re-tested: 10/10 seeds pass, parity unchanged. `tools/bhl/walk_viewer.py` lets the owner watch the walker (keyboard in the terminal).
    Known, not explained: one parallel launch of 5 test processes failed once opening a mesh file (`imu_2_visual.stl`); not reproducible in 9 further loads.
    Known: `state().vel_*` is the base frame origin, which is rigid with the torso at floor level, so it carries a lever-arm term when the torso
    pitches (up to about 1 m/s for 0.2 s after reset). Phase 3 should use a torso/centre-of-mass point for speed if it matters.

17. (2026-12-21) Viewer feedback: A/D leaned without stepping. Two causes. (a) Policy dead zone: constant vy 0.1-0.2 gives zero displacement; vy 0.3 walks (0.22-0.24 m/s). Walker vy clamp raised 0.2 -> 0.3 (vy 0.35 survived 17/18, 0.4 15/18, so 0.3 is the largest fully clean value tested). (b) Holding a key auto-repeats the character and the tap-toggle keyboard switched the axis off/on; repeats within 0.6 s are now ignored. walk_test seeds 0-4 still pass.

18. (2026-12-21) Viewer feedback: W 'jerks, sometimes walks'. Found two policy quirks, measured headless: (a) after standing >= ~1 s, a command that RAMPS up (rate limit 0.8/s) never starts walking (vx 0.4 -> 0.0 m/s); a step from zero does. Walker now lets an axis leaving zero jump to its target. (b) After ~1 s standing, pure vy 0.3 and wz +-1.2 also stay at 0.0 even with a step. A 0.3 s forward kick (vx 0.4) when leaving idle breaks it out (costs ~0.1 m forward). Both are command-layer workarounds in robot/walker.py (KICK_*), no policy or model change. walk_test seeds 0-5 pass, parity still PASS 0.0.

19. (2026-12-21) Phase 1 step 9, browser. Looked at mjswan first: its README says only 'mujoco wasm + onnxruntime + three.js, client-only' and gives no runtime details (its docs page rate-limited the fetch), so the design follows the same stack and the notes from projects built on it: onnxruntime-web runs on the main thread (we keep inference async and cheap: 3.6 ms per tick in Node), and the single-thread wasm build needs no COOP/COEP headers. New: web/walk.html + web/src/walk/{walker,robot_view,controls,main}.js, web/scripts/sync-bhl.mjs, tools/bhl/export_web_config.py. Robot assets stay CC BY-SA in web/public/bhl/ (gitignored copy) with LICENCE + ATTRIBUTION.md.
20. (2026-12-21) Parity finding: onnxruntime-web (wasm) and native onnxruntime give different float results for the SAME observation, max 3e-5 on actions (8e-6 to 3e-5 on targets), so the spec's 1e-5 cannot hold across the two runtimes. Observation builder parity is exact (max 1.2e-7, limit 1e-6); targets with upstream's own previous action differ by at most 3.05e-5 (limit set to 5e-5); free-running chain drifts to 3e-3 because the previous action feeds back. Python vs upstream is still 0.0. The behavioural test is the 60 s walk: JS walker, 6 seeds, no fall.
