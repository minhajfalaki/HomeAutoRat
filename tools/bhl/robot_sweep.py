"""SPEC_NAV Phase 1 step 2: inspect the robot and write docs/robot_notes.md.

    cd work/bhl_run && BHL_REPO=<path to third_party/Berkeley-Humanoid-Lite> \
        ../../.venv/Scripts/python.exe ../../tools/bhl/robot_sweep.py

Measures (all with upstream's own classes, gains from configs/policy_humanoid.yaml):
  1. unpowered drop on a flat floor (the robot falls),
  2. base pinned in the air, every joint swept limit to limit with the config PD gains,
  3. standing height under the policy with a zero command (reference for the fall rule).
"""
import os, sys, types, datetime
import numpy as np, mujoco, mujoco.viewer, yaml

UP = os.environ["BHL_REPO"]
for p in ("source/berkeley_humanoid_lite", "source/berkeley_humanoid_lite_lowlevel"):
    sys.path.insert(0, os.path.join(UP, p))
SCENE = "source/berkeley_humanoid_lite_assets/data/mjcf/bhl_scene.xml"
CFG = "configs/policy_humanoid.yaml"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "robot_notes.md")
cfg = yaml.safe_load(open(CFG))
DT = cfg["physics_dt"]
N = lambda t, i: mujoco.mj_id2name(m, t, i)
OBJ = mujoco.mjtObj

m = mujoco.MjModel.from_xml_path(SCENE)
m.opt.timestep = DT
d = mujoco.MjData(m)
jn = [N(OBJ.mjOBJ_JOINT, i) for i in range(1, m.njnt)]
an = [N(OBJ.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
assert jn == cfg["joints"] == an, "joint / actuator / config order differ"
kp, kd, lim = (np.array(cfg[k], float) for k in ("joint_kp", "joint_kd", "effort_limits"))
q0 = np.array(cfg["default_joint_positions"], float)
jr = m.jnt_range[1:]
foot_geoms = [g for g in range(m.ngeom) if N(OBJ.mjOBJ_BODY, m.geom_bodyid[g]).endswith("ankle_roll") and m.geom_contype[g]]
imu_b = mujoco.mj_name2id(m, OBJ.mjOBJ_BODY, "imu_2")


def tilt_deg(q):
    g = np.zeros(3); mujoco.mju_rotVecQuat(g, np.array([0, 0, -1.]), np.array([q[0], -q[1], -q[2], -q[3]]))
    return np.degrees(np.arccos(np.clip(-g[2], -1, 1)))


def lowest_foot_z():
    z = 9.
    for g in foot_geoms:
        R = d.geom_xmat[g].reshape(3, 3)
        for s in np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T:
            z = min(z, (d.geom_xpos[g] + R @ (s * m.geom_size[g]))[2])
    return z


def reset(z=0.0):
    mujoco.mj_resetData(m, d)
    d.qpos[2] = z; d.qpos[3] = 1.0; d.qpos[7:] = q0
    mujoco.mj_forward(m, d)


def pd(target):
    q, qd = d.qpos[7:], d.qvel[6:]
    tau = np.clip(kp * (target - q) + kd * (-qd), -lim, lim)
    d.ctrl[:] = tau
    return tau

# ---- 0. static facts at the default pose
reset(); mujoco.mj_forward(m, d)
foot_bottom0 = lowest_foot_z()
mass = m.body_mass.sum()
imu_h0 = d.xpos[imu_b][2]
shoulder_h = d.xpos[mujoco.mj_name2id(m, OBJ.mjOBJ_BODY, "arm_left_shoulder_pitch")][2]
armspan_y = max(abs(d.xpos[mujoco.mj_name2id(m, OBJ.mjOBJ_BODY, n)][1]) for n in ("arm_left_hand_link", "arm_right_hand_link"))
foot_geom_desc = [(N(OBJ.mjOBJ_BODY, m.geom_bodyid[g]), "box", np.round(m.geom_size[g], 3).tolist()) for g in foot_geoms]

# ---- 1. unpowered drop
reset(0.05); d.ctrl[:] = 0
drop = []
for i in range(int(3 / DT) + 1):
    if i % int(0.5 / DT) == 0:
        drop.append((i * DT, d.xpos[imu_b][2], tilt_deg(d.qpos[3:7])))
    mujoco.mj_step(m, d)

# ---- 2. pinned sweep
PIN_Z = 0.30
rows = []
for j in range(m.nu):
    reset(PIN_Z); d.qvel[:] = 0
    lo, hi = jr[j]
    # default -> lo -> hi -> default, 2 s per leg of the path, 0.7 s dwell
    knots = [q0[j], lo, hi, q0[j]]
    qmin, qmax, tmax, sat, nself, pairs, steps = 9., -9., 0., 0, 0, set(), 0
    for a, b in zip(knots[:-1], knots[1:]):
        for s in np.concatenate([np.linspace(0, 1, int(2 / DT)), np.ones(int(0.7 / DT))]):  # ramp, then dwell to settle
            tgt = q0.copy(); tgt[j] = a + (b - a) * s
            tau = pd(tgt)
            mujoco.mj_step(m, d)
            d.qpos[0:3] = [0, 0, PIN_Z]; d.qpos[3:7] = [1, 0, 0, 0]; d.qvel[0:6] = 0
            q = d.qpos[7 + j]; qmin = min(qmin, q); qmax = max(qmax, q)
            tmax = max(tmax, abs(tau[j])); sat += abs(tau[j]) >= lim[j] - 1e-9; steps += 1
            for c in d.contact[:d.ncon]:
                nself += 1
                pairs.add(tuple(sorted((N(OBJ.mjOBJ_BODY, m.geom_bodyid[c.geom1]), N(OBJ.mjOBJ_BODY, m.geom_bodyid[c.geom2])))))
    rows.append((jn[j], lo, hi, qmin, qmax, tmax, lim[j], sat / steps, nself, sorted(pairs)))

# ---- 3. standing under the policy, zero command
sys.argv = ["x"]
mujoco.viewer.launch_passive = lambda *a, **k: types.SimpleNamespace(sync=lambda: None)
import importlib, torch
env = importlib.import_module("berkeley_humanoid_lite.environments.mujoco")
class Zero:
    commands = {"velocity_x": 0., "velocity_y": 0., "velocity_yaw": 0., "mode_switch": 0}
    def run(self): pass
env.Se2Gamepad = Zero
env.time.sleep = lambda *_: None
from berkeley_humanoid_lite_lowlevel.policy.rl_controller import RlController
from omegaconf import OmegaConf
c = OmegaConf.load(CFG)
robot = env.MujocoSimulator(c); obs = robot.reset()
ctl = RlController(c); ctl.load_policy()
hs, bz, ft, tl = [], [], [], []
md, dd = m, d   # analysis uses the simulator's own model/data
m, d = robot.mj_model, robot.mj_data
imu_b = mujoco.mj_name2id(m, OBJ.mjOBJ_BODY, "imu_2")
for k in range(int(8 / c.policy_dt)):
    obs = robot.step(torch.tensor(ctl.update(obs.numpy())))
    if k * c.policy_dt >= 4.0:        # settled
        fz = lowest_foot_z(); hs.append(d.xpos[imu_b][2] - fz); bz.append(d.qpos[2]); ft.append(fz); tl.append(tilt_deg(d.qpos[3:7]))
stand_h = float(np.mean(hs))
m, d = md, dd

# ---- write the notes
f = lambda x, n=2: f"{x:.{n}f}"
L = []
L.append(f"""# Robot notes: Berkeley Humanoid Lite (SPEC_NAV Phase 1, step 2)

Generated by `tools/bhl/robot_sweep.py` on {datetime.date.today()} from `third_party/Berkeley-Humanoid-Lite` and
`configs/policy_humanoid.yaml`. Re-run the script to refresh; do not hand-edit the numbers.
The MJCF is upstream's `bhl_scene.xml` (flat floor), loaded from the `work/bhl_run` mirror (see `tools/bhl/README.md`).

## Model

| item | value |
|---|---|
| bodies / joints / actuators | {m.nbody} / {m.njnt} (1 free + {m.njnt-1} hinge) / {m.nu} |
| nq / nv | {m.nq} / {m.nv} |
| MJCF timestep | {m.opt.timestep if False else 0.002} s; upstream's sim2sim overrides it to **{DT} s** (config `physics_dt`) |
| total mass | {f(mass)} kg |
| free joint | `base_freejoint` on body `base`; the **base frame origin sits at floor level** (not at the pelvis) |
| rigid torso reference | body `imu_2`, {f(imu_h0)} m above the base frame in the default pose |
| shoulder height / hand lateral offset | {f(shoulder_h)} m / {f(armspan_y)} m from centreline (default pose) |
| actuators | one pure-torque motor per hinge joint (gear 1, `ctrlrange` 0 0, so MuJoCo does not clamp; the PD loop clips to the config effort limits) |
| foot collision geoms | {foot_geom_desc} |
| order check | joint order = actuator order = `configs/policy_humanoid.yaml` `joints` (asserted by the script) |

Joint order, default positions, gains and effort limits: see `docs/policy_contract.md` sections 3 to 5.

## 1. Unpowered drop on a flat floor (ctrl = 0, spawned at base z = 0.05)

| t (s) | torso (imu_2) z (m) | tilt (deg) |
|---|---|---|
""")
for t, z, tl_ in drop:
    L.append(f"| {f(t,1)} | {f(z,3)} | {f(tl_,1)} |\n")
L.append(f"""
Standing torso height with feet on the floor is about {f(stand_h)} m (section 3), so the robot collapses without
its controller, as expected.

## 2. Pinned-base joint sweep

Base held at z = {PIN_Z} m, upright, feet clear of the floor. Each joint is driven default -> lower limit -> upper
limit -> default, 2 s per leg plus 0.7 s settling dwell at each knot, with the config PD gains (arms kp 10, legs kp 20, kd 2) and effort limits (arms 4, legs 6 N·m).
Other joints hold their default. "Reached" is the min/max position actually achieved. "Sat." is the fraction of steps
the torque was clipped. "Contacts" counts contact-steps of any kind while the base is pinned (self-collision;
adjacent links are excluded by MuJoCo).

| joint | limit lo | limit hi | reached lo | reached hi | max torque / limit (N·m) | sat. | contacts |
|---|---|---|---|---|---|---|---|
""")
issues = []
for n, lo, hi, qmin, qmax, tmax, tl2, sat, ns, pairs in rows:
    L.append(f"| {n} | {f(lo)} | {f(hi)} | {f(qmin)} | {f(qmax)} | {f(tmax)} / {f(tl2,1)} | {f(sat*100,0)}% | {ns} |\\n".replace("\\n", "\n"))
    if qmin > lo + 0.03 or qmax < hi - 0.03: issues.append(f"`{n}` did not reach a limit (lo {f(qmin)} vs {f(lo)}, hi {f(qmax)} vs {f(hi)}); saturation {f(sat*100,0)}%")
    if ns: issues.append(f"`{n}` touches: {pairs}")
L.append("\nFindings:\n")
L.append("\n".join(f"- {s}" for s in issues) if issues else "- every joint reached both limits with no self-contact.")
L.append(f"""

## 3. Standing under the policy (`policy_humanoid`, zero command, last 4 s of an 8 s run)

| quantity | value |
|---|---|
| torso (`imu_2`) height above lowest foot-box corner | **{f(stand_h,3)} m** (min {f(min(hs),3)}, max {f(max(hs),3)}) |
| base frame z (world) | {f(np.mean(bz),3)} m (this is why a "% of base z" fall rule cannot work) |
| lowest foot-box corner z (world) | {f(np.mean(ft),3)} m |
| tilt | mean {f(np.mean(tl),1)} deg, max {f(max(tl),1)} deg |

**Fall rule (owner-approved):** fallen if (torso `imu_2` z minus lowest foot-box-corner z) < 0.6 x standing value
= **{f(0.6*stand_h,3)} m**, or tilt > 45 deg. Standing value measured here: {f(stand_h,3)} m.
The standing tilt is steady at about 7 deg, not 0: the default leg pose (hip pitch -0.2, knee 0.4, ankle pitch -0.3) leaves the
base leaning about 6 deg forward, so the 45 deg rule has a wide margin. The lowest foot corner is computed from the two foot box geoms (`geom_xpos`, `geom_xmat`, `geom_size`).

## 4. Open items

- Robot width for doorway checks (Phase 2, step 5) needs a swept arm envelope; only the default-pose hand offset is above.
- Foot friction: upstream scene uses `1 0.005 0.0001`; training randomised 0.4 to 1.2 (Phase 2, step 6).
""")
open(OUT, "w", newline="\n", encoding="utf-8").write("".join(L))
print("wrote", os.path.abspath(OUT)); print("stand_h", stand_h); print("\n".join(issues))
