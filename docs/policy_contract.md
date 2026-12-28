# Policy contract: Berkeley Humanoid Lite

Status: **draft awaiting owner approval (SPEC_NAV Phase 1, step 4).** `robot/walker.py` is not started and will not be until this is approved.

Every value below comes from the upstream repo at the pinned commits (config YAML, `rl_controller.py`,
`environments/mujoco.py`, training `env_cfg.py`) or from running the shipped ONNX files. Nothing is from memory.
Upstream repo: `third_party/Berkeley-Humanoid-Lite` (pinned hashes in section 0).

## 0. Decisions (owner, 2026-12-18; full log in `docs/decisions.md`)

1. **Policy: `policy_humanoid`** (22 joints, arms and legs, 75 observations). `policy_humanoid_legs` (12 leg actions,
   45 observations, arms held at 0) was a documented fallback; since 2026-12-27 `Walker` runs both (section 12,
   SPEC_CHANGING_HOME 5b), with `policy_humanoid_legs` (arms held tucked) the default since the 5b gate. Where they differ it is noted in the sections below.
   `configs/policy_latest.yaml` named in the spec does not exist in upstream.
2. **Policy rate: 25 Hz** (`policy_dt: 0.04` in both humanoid configs). The config wins over the spec.
3. **Python 3.11 for the whole project**, one environment (`uv sync`). Upstream's reference sim2sim runs in the same env.
4. **Fall rule:** fallen if (torso height above the lowest foot) < 60% of its standing value, or tilt > 45 deg.
   Measured standing value and the threshold are in `docs/robot_notes.md` section 3: **0.627 m, threshold 0.376 m**,
   torso = rigid body `imu_2`, lowest foot = lowest corner of the two foot box geoms. (The base frame origin sits at
   floor level, so the free joint's own z, about -0.04 m when standing, cannot be used.)
5. **Observation order: upstream's wins** (command, angular velocity, projected gravity, joint position, joint velocity,
   previous action). SPEC_NAV listed the contents in a different order; it listed contents, not order. See section 6.

Upstream pins (full hashes, recorded 2026-12-18; our repo pins the first via a git submodule):

| repo | commit |
|---|---|
| `Berkeley-Humanoid-Lite` (`third_party/Berkeley-Humanoid-Lite`) | `984741a3623c93b0583ccfdc479f1f8b1c4d900e` |
| `source/berkeley_humanoid_lite_assets` (CC BY-SA 4.0), pinned by the above | `fc90fedd008b1e56a22e3c5221548d6b24f49707` (tag `v2025.09.03-1-gfc90fed`) |
| `source/berkeley_humanoid_lite_lowlevel`, pinned by the above | `652777cc7c49884e7cd7ddfada758dc1979bf627` |

Upstream's own `.gitmodules` uses SSH URLs for the two nested repos; we do not edit upstream, so
`tools/bhl/setup_upstream.py` fetches them over HTTPS with a command-level URL rewrite.

**Things that differ from the spec's description of upstream**
- Upstream does not run as shipped: the MJCF path in `MujocoEnv` and the MJCF's `meshdir="assets"` / `merged/*.stl`
  do not match the repo layout, and `play_mujoco.py` has no UDP or threads (one loop plus the gamepad thread).
  No upstream file is edited. `tools/bhl/setup_upstream.py` builds a gitignored mirror at `work/bhl_run`;
  `tools/bhl/play_keyboard.py` swaps in a keyboard reader and runs their script unchanged.
- Status: headless runs of upstream's own classes walk (10 s at vx = 0.5: 5.3 m humanoid, 4.1 m legs, tilt < 8 deg).
  **The keyboard walk in the viewer is for the owner to run and report.**

## 1. Files and format

| item | value |
|---|---|
| policy file | `checkpoints/policy_humanoid.onnx` (ONNX already; no export needed for this one) |
| input | name `obs`, shape `[1, 75]`, float32 |
| output | name `actions`, shape `[1, 22]` |
| legs variant | `policy_humanoid_legs.onnx`: `obs [1,45]`, `actions [1,12]` |
| history | `history_length: 0` (no stacking; the buffer is just the current observation) |

Upstream `OnnxPolicy` tries input name `obs`, and falls back to `onnx::Gemm_0` if that fails. Ours uses `obs`.

## 2. Timing

| item | value | source |
|---|---|---|
| policy rate | **25 Hz** (`policy_dt` 0.04 s) | config |
| physics timestep | **0.0005 s** (2 kHz), set by the script over the MJCF's own 0.002 | config `physics_dt`, `mujoco.py` |
| physics substeps per policy tick | 80 (`policy_dt / physics_dt`) | `mujoco.py` |
| PD evaluation | every physics step (`_apply_actions` inside the substep loop), using the held target | `mujoco.py` |
| `control_dt` 0.004, `cutoff_freq` 1000 | real-robot low-level loop; **not used** by sim2sim | config |
| training | decimation 8 at 0.005 s = 0.04 s | `env_cfg.py` |

`_apply_actions` has a comment about EMA filtering, but no filter is implemented. Torque is only clipped.

## 3. PD control and limits

Torque = `kp·(target − q) + kd·(−qd)`, clipped to `±effort_limit`, written to `data.ctrl` (actuators are pure
torque, gear 1, `ctrlrange` 0 so MuJoCo does not clamp).

| joints (config order) | kp | kd | effort limit (N·m) |
|---|---|---|---|
| 0–9 arms | 10 | 2 | 4 |
| 10–21 legs | 20 | 2 | 6 |

Training actuators (`berkeley_humanoid_lite.py`) match: legs stiffness 20 / damping 2 / effort 6, arms 10 / 2 / 4.
Training armature differs by joint (0.002–0.007). The MJCF carries its own `armature` (0.005 seen on the
first leg joints) and `frictionloss` 0.1. These were not compared joint by joint yet.

## 4. Joint order (identical in config, ONNX I/O, MJCF `qpos[7:]`, actuators, sensors)

```
 0 arm_left_shoulder_pitch    5 arm_right_shoulder_pitch   10 leg_left_hip_roll      16 leg_right_hip_roll
 1 arm_left_shoulder_roll     6 arm_right_shoulder_roll    11 leg_left_hip_yaw       17 leg_right_hip_yaw
 2 arm_left_shoulder_yaw      7 arm_right_shoulder_yaw     12 leg_left_hip_pitch     18 leg_right_hip_pitch
 3 arm_left_elbow_pitch       8 arm_right_elbow_pitch      13 leg_left_knee_pitch    19 leg_right_knee_pitch
 4 arm_left_elbow_roll        9 arm_right_elbow_roll       14 leg_left_ankle_pitch   20 leg_right_ankle_pitch
                                                           15 leg_left_ankle_roll    21 leg_right_ankle_roll
```
(each name ends in `_joint`). MJCF: free joint `base_freejoint` then these 22; `nq 29, nv 28, nu 22`.
Sensor block: 22 joint pos, 22 joint vel, 22 torque, then `imu_quat`, `imu_gyro`, `imu_acc`, `frame_pos`, `frame_vel`.
Legs variant: `action_indices = [10..21]`; the other 10 joints get target 0 from the PD loop (kp 10 holds the arms at 0).

## 5. Default joint positions (rad)

Arms all 0. Legs, each side: hip_roll 0, hip_yaw 0, hip_pitch **−0.2**, knee_pitch **0.4**, ankle_pitch **−0.3**, ankle_roll 0.
Upstream reset sets `qpos[0:3] = default_base_position = [0,0,0]` (about 4 cm above the floor, so the robot drops and bounces for ~0.2 s). **`Walker.reset()` deviates deliberately:** it lowers the base until the lowest foot corner is 1 mm above the spawn floor height. Upstream reset sets `qpos[0:3] = default_base_position = [0,0,0]`, quat `[1,0,0,0]`, `qpos[7:] = defaults`, `qvel = 0`.

## 6. Observation (75 floats; legs variant 45), in this order

Built in `RlController.update` (the buffer is shifted by `num_observations` each tick; with no history this is just the new vector):

| slice | size | content | scaling |
|---|---|---|---|
| 0:3 | 3 | velocity command `[vx, vy, wz]` | none (see 7) |
| 3:6 | 3 | base angular velocity, **body frame**, from `imu_gyro` | none |
| 6:9 | 3 | projected gravity = `quat_rotate_inverse(imu_quat, [0,0,-1])` | none (unit vector) |
| 9:31 | 22 | joint position − default | none |
| 31:53 | 22 | joint velocity (rad/s) | none |
| 53:75 | 22 | previous action (**raw policy output**, before ×0.25 and offset) | none |

Notes: SPEC_NAV lists the command last; upstream puts it **first**, and upstream's order is the contract (decision 5). The base quaternion is `imu_quat` (w,x,y,z).
First tick uses `prev_actions = 0`. No clipping of observations. Training adds noise (gyro ±0.3, gravity ±0.05,
joint pos ±0.05, joint vel ±2.0); deploy adds none.

## 7. Command

- Training ranges: **vx ∈ [−1.0, 1.0] m/s, vy ∈ [−0.5, 0.5] m/s, wz ∈ [−1.5, 1.5] rad/s**.
- In sim2sim the gamepad gives axes in [−1, 1] used directly as m/s and rad/s, except `vy × 0.5`.
  So the deploy yaw range is ±1 (inside the trained ±1.5), vx ±1, vy ±0.5.
- Axis signs (gamepad): `vx = −LeftStickY/32768`, `vy = −RightStickX/32768`, `wz = −LeftStickX/32768`, i.e. all
  positive for forward / left / counter-clockwise as the policy expects.
- **The trained range is not a safe range** (owner keyboard test + headless repro, 2026-12-20, `policy_humanoid`, 20 s
  constant command): (vx,vy,wz) = (-1,0,1), (-1,0,0) and (1,0,1) **fall**; (-0.5,0,0.5), (-0.5,0,1), (-0.3,0,0.3), (0,0,1)
  and forward 0.5 stay up (tilt <= 17 deg). `walker.py` must therefore clamp to a measured safe envelope, not to the
  training box. **Measured** (`tools/bhl/envelope_sweep.py`, `docs/envelope_sweep.csv`; 9 vx x 5 vy x 7 wz = 315 constant
  commands, 12 s each, flat floor): 187/315 survive. Every combination inside **|vx| <= 0.5, |vy| <= 0.25, |wz| <= 1.5**
  survives; vx = +-1.0 falls in all 45 cases; |vy| = 0.5 falls in 38 of 63 (and in 13+ of every vx/wz mix beyond |vx| 0.5).
  Walker clamp: **vx +-0.4 m/s, vy +-0.3 m/s, wz +-1.2 rad/s** (vx, wz = 80% of the box; vy raised from 0.2 to 0.3 on 2026-12-21 because the policy only steps sideways for |vy| >= ~0.3: below that it leans in place; 0.3 survived 18/18 corner mixes at vx +-0.4, wz +-1.2; margin because only constant commands
  were swept; transitions are covered by the 60 s random-command test).
- The `command_velocity` in each config is a fixed **leftover** from the real-robot loop and is overwritten in
  sim2sim by the live command. Ignore it.

## 8. Action

`target = clip(a, −10000, 10000) · 0.25 + default_joint_positions` (clip is a no-op for the humanoid configs;
`policy_video` uses ±200). Target is held for the 80 physics substeps. `prev_actions` stores the clipped raw `a`.
Legs variant: `default_joint_positions[10:]` is used, the 12 targets go to joints 10–21.

## 9. Joint limits (MJCF, rad), same order as section 4

arms L: [−1.57,0.79] [−0.26,1.31] [−0.79,0.79] [0,1.57] [−0.79,0.79] · arms R: [−0.79,1.57] [−1.31,0.26] [−0.79,0.79] [−1.57,0] [−0.79,0.79]
leg L: [−0.17,1.57] [−0.98,0.59] [−1.9,0.98] [0,2.44] [−0.79,0.79] [−0.26,0.26] ·
leg R: [−1.57,0.17] [−0.59,0.98] [−1.9,0.98] [0,2.44] [−0.79,0.79] [−0.26,0.26]
(Left/right ranges are mirrored, so check sign conventions before copying values between sides.)

## 10. Physics and friction facts relevant to later phases

- Robot mass 16.33 kg (MJCF sum).
- Floor friction in upstream scene: `1 0.005 0.0001`. Training randomises static/dynamic friction in **[0.4, 1.2]**
  (Phase 2, step 6 should match this range's centre or the scene's value, to be decided then).
- Standing still under the policy: steady tilt about 7 deg (the default leg pose leans the base forward), see `docs/robot_notes.md`.

## 11. Not yet verified (will be in the parity test)

- Exact float behaviour of `quat_rotate_inverse` (torch vs numpy versions exist upstream; I will use numpy as in
  `rl_controller.py`).
- (Answered 2026-12-27 for the legs policy: they agree. Parity is exact over 1000 ticks, section 12.)
- Whether the torch `_get_observations` path and the numpy `update` path agree on the joint-vel/pos ordering when
  `action_indices` is not the identity (legs variant).

## 12. The legs policy, `policy_humanoid_legs` (SPEC_CHANGING_HOME 5b, 2026-12-27)

Everything not listed here is the same as for `policy_humanoid`: the two config files differ only in `policy_checkpoint_path`,
`num_observations`, `num_actions`, `action_indices` and the unused `command_velocity`.

| item | value | source |
|---|---|---|
| policy file | `checkpoints/policy_humanoid_legs.onnx`: `obs [1, 45]` float32 -> `actions [1, 12]` | `configs/policy_humanoid_legs.yaml`, the ONNX file |
| joints it observes and drives | 10-21 of section 4, in that order (left leg, then right leg) | config `action_indices` |
| rates | policy 25 Hz, physics 2 kHz, PD every physics step | config `policy_dt`, `physics_dt`; `mujoco.py` |
| gains, torque limits | legs kp 20, kd 2, 6 N m; arms kp 10, kd 2, 4 N m | config `joint_kp`, `joint_kd`, `effort_limits` |
| default pose, legs | hip pitch -0.2, knee 0.4, ankle pitch -0.3, the rest 0 | config `default_joint_positions[10:]`; `rl_controller.py` |
| action | `target[10:22] = clip(a) * 0.25 + default[10:22]` | config `action_scale`; `rl_controller.py` |
| the other 10 joints | upstream: target 0, by the same PD | `mujoco.py`, `_apply_actions` |

Observation (45 floats), built in `rl_controller.py`, `update`; joint readings are picked by `action_indices` in `mujoco.py`,
`_get_observations`:

| slice | size | content |
|---|---|---|
| 0:3 | 3 | command `[vx, vy, wz]` |
| 3:6 | 3 | base angular velocity, body frame |
| 6:9 | 3 | projected gravity |
| 9:21 | 12 | leg joint positions - default |
| 21:33 | 12 | leg joint velocities |
| 33:45 | 12 | previous action (raw policy output, legs) |

The policy never sees the arm joints. Upstream ships no training configuration for it (its two tasks are the 22-joint humanoid
and the armless biped), so the arm pose it was trained with is not known; upstream's own simulator holds the arms at 0.

**Arm pose: ours, not upstream's.** `config/robot.yaml`, robot `legs_tucked`, holds the arms tucked (left side; the right is mirrored):
shoulder pitch -0.2, roll -0.25, yaw 0.75, elbow pitch 0.9, elbow roll 0 rad.

- The spec asks for no arm part beyond the hips' width (+-0.15 m). **This robot cannot do that:** the shoulder housings alone reach
  +-0.21 m, and the shoulder roll stops at -0.26 rad, with the upper arm vertical and its outside at +-0.22 m.
- Many poses reach that width. This one keeps 4 cm from the torso and stays out of the view of all three ToF sensors and the camera;
  forearms raised higher in front would cover up to a third of a side ToF's view.

**Parity:** `tools/bhl/parity_test.py`, 1000 recorded ticks of upstream's own pipeline per policy: largest difference 0 for both.

**Commands it follows** (`tools/robot_trial.py response`, and constant commands held for 8 s):

| | `policy_humanoid` | `policy_humanoid_legs`, arms tucked |
|---|---|---|
| slowest forward walk, once moving | 0.2 m/s | **0.3 m/s**; at 0.25 it stops |
| slowest reliable turn on the spot | 0.8 rad/s (0.7 only to the left) | **1.0 rad/s** |

With the arms at 0 instead of tucked the walking limit is the same (0.3 m/s), and 0.8 rad/s works from most starts instead of some;
the limits come mainly from the policy, not the arm pose. The walker's 0.3 s start-up kick was tuned for
`policy_humanoid`; from a stand the legs policy needs 0.35 m/s or more after it, or a kick of 0.6 s for 0.3 m/s.
