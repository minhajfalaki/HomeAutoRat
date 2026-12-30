"""perception/doors.py and its use by the map (SPEC_CHANGING_HOME 5c):
  - neither the map nor the door layer reads the simulator's door angles: with every door of the real scene moved, both stay as they were until a
    sensor frame shows it, and the layer holds no reference to the simulator;
  - the fit finds a moved door, keeps the value when the door is hidden, and its sigma grows out of view.

    .venv/Scripts/python.exe tests/test_doors.py       (or pytest)
"""
import gc
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from perception.doors import DoorLayer, DoorModel, DoorParams

K = np.array([[380.0, 0, 320], [0, 380.0, 240], [0, 0, 1]]); SHAPE = (480, 640)
R_WC = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]])          # camera looks along world +x, y to its left
CAM = np.array([0.0, 0.0, 1.0])
SCENE = {}


def model(**kw) -> DoorModel:
    """A 0.8 m wide leaf, hinged at (2.0, 0.4), closed across the view; it opens towards the camera."""
    return DoorModel("leaf", "hinge", np.array([2.0, 0.4, 0.0]), np.array([0.0, 0, 1]), (-math.radians(110), 0.0),
                     np.array([[2.0, 0.0, 1.0]]), np.eye(3)[None], np.array([[0.02, 0.4, 1.0]]), **kw)


def layer(**kw) -> DoorLayer:
    y, z = np.meshgrid(np.arange(-3, 3, 0.02), np.arange(0, 3, 0.02))
    return DoorLayer([model(**kw)], np.stack([np.full(y.size, 3.0), y.ravel(), z.ravel()], 1))


def image(L: DoorLayer, q: float, rng, hide: float | None = None) -> np.ndarray:
    """Depth of the leaf at q in front of a wall at 3 m, with stereo-like noise; hide: a flat board at this distance in front of everything."""
    d = layer().doors["leaf"]; v, u = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    D = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1).reshape(-1, 3) @ R_WC.T
    i = int(np.abs(d.qs - q).argmin())
    class One:
        qs, half, rot, cen = d.qs[i:i + 1], d.half, d.rot[i:i + 1], d.cen[i:i + 1]
    z = np.minimum(L._leaf_depth(One, CAM.astype(np.float32), D.astype(np.float32))[0], 3.0)
    if hide:
        z = np.minimum(z, hide)
    return (z + rng.normal(0, 0.005, z.shape) * z * z).reshape(SHAPE).astype(np.float32)


def see(L, q, t0=0.0, n=8, **kw):
    rng = np.random.default_rng(1); hits = []
    for i in range(n):
        hits += L.update(t0 + 0.2 * i, image(L, q, rng, **kw), K, R_WC, CAM)
    return hits


# ---- the fit ----------------------------------------------------------------------------------------------------------------------
def test_finds_a_moved_door():
    for deg in (-20, -50, -80):
        L = layer(q_init=0.0); assert see(L, math.radians(deg))
        s = L.state("leaf"); assert abs(math.degrees(s.q) - deg) < 5, (deg, math.degrees(s.q)); assert s.support > 0


def test_hidden_door_keeps_its_value():
    L = layer(q_init=0.0); see(L, math.radians(-50)); q = L.state("leaf").q
    assert not see(L, 0.0, t0=5.0, hide=0.6)                      # the door has closed behind a board: nothing says so
    assert L.state("leaf").q == q and abs(L.q_map()["leaf"] - q) < math.radians(2)


def test_a_sliver_past_something_in_front_gives_no_value():
    """The toilet door behind another door: a few stray pixels at that one's edge turned a wide open door to 49 deg."""
    for gate, moved in ((0.0, True), (DoorParams().min_shown, False)):
        L = layer(q_init=0.0); L.k.min_shown = gate; rng = np.random.default_rng(1)
        for i in range(8):
            z = image(L, math.radians(-50), rng); z[:, :336] = 0.6              # all but a strip of the leaf (columns 248-352) is hidden
            L.update(0.2 * i, z, K, R_WC, CAM)
        assert (abs(L.state("leaf").q) > math.radians(10)) == moved, (gate, math.degrees(L.state("leaf").q))


def test_sigma_grows_out_of_view():
    L = layer(q_init=0.0); see(L, math.radians(-50)); t = L.state("leaf").t_seen
    a, b, c = (L.state("leaf", t + dt) for dt in (0, 30, 300))
    assert a.sigma < b.sigma < c.sigma and a.q == b.q == c.q


def test_a_door_moved_later_is_picked_up():
    L = layer(q_init=0.0); see(L, math.radians(-50)); see(L, math.radians(-15), t0=60.0, n=15)
    assert abs(math.degrees(L.state("leaf").q) + 15) < 5


def test_noisy_wall_is_not_a_door():
    """The door stands open, out of the picture; 3 m ahead, just behind where the closed leaf would be, is a wall that stereo reads 15 cm short
    (1.6 sigma there). The value must stay. Without `explain_sig` the wall is taken for the closed leaf."""
    y, z = np.meshgrid(np.arange(-3, 3, 0.02), np.arange(0, 3, 0.02)); wall = np.stack([np.full(y.size, 2.2), y.ravel(), z.ravel()], 1); got = {}
    for sig in (DoorParams().explain_sig, 0.0):
        L = DoorLayer([model(q_init=-math.radians(100))], wall, DoorParams(explain_sig=sig)); rng = np.random.default_rng(3)
        for i in range(10):
            L.update(0.2 * i, (2.85 + rng.normal(0, 0.02, SHAPE)).astype(np.float32), K, R_WC, CAM - [0.8, 0, 0])
        got[sig] = abs(math.degrees(L.state("leaf").q) + 100)
    assert got[DoorParams().explain_sig] < 5 and got[0.0] > 30, got


def test_own_body_is_masked():
    L = layer(q_init=0.0)
    assert not [h for i in range(5) for h in L.update(0.2 * i, np.full(SHAPE, 0.5, np.float32), K, R_WC, CAM, own=lambda P: np.ones(len(P), bool))]
    assert L.state("leaf").t_seen is None


def test_untracked_door_stays():
    L = layer(q_init=-0.3, tracked=False); see(L, math.radians(-80)); assert L.q_map() == {"leaf": -0.3}


# ---- no truth, on the real scene -----------------------------------------------------------------------------------------------------
def scene():
    if not SCENE:
        import door_eval
        SCENE["w"] = door_eval.world()
    return SCENE["w"]


def _map(sn):
    occ = sn.map.current()[1]
    return {k: v.copy() for k, v in vars(occ).items() if isinstance(v, np.ndarray)}


def _same(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f") for k in a)


def test_map_and_layer_ignore_the_true_angles():
    import mujoco
    from sim.scene import reset_scene
    NE, m, d, w, sn = scene(); reset_scene(m, d); mujoco.mj_forward(m, d); sn.new_start()
    before, q0 = _map(sn), dict(sn.door_layer.q_map()); assert before
    rng = np.random.default_rng(5)
    for j in sn.house_joints:                                      # every door, drawer and slider somewhere else, for real
        d.qpos[m.jnt_qposadr[j]] = rng.uniform(*m.jnt_range[j])
    mujoco.mj_forward(m, d)
    assert _same(before, _map(sn)) and sn.door_layer.q_map() == q0
    sn.new_start(); assert _same(before, _map(sn)) and sn.door_layer.q_map() == q0
    # the comparison is sharp: the same change told to the layer does change the map
    x = next(x for x in sn.door_layer.models if x.tracked and x.kind == "hinge")
    sn.door_layer.tell(x.name, x.q_range[0] if abs(x.q_init - x.q_range[0]) > 0.5 else x.q_range[1])
    assert not _same(before, _map(sn))
    reset_scene(m, d); sn.new_start()


def test_layer_holds_no_simulator():
    import mujoco
    sn = scene()[4]; todo, done = [sn.door_layer], set()
    while todo:
        o = todo.pop()
        if id(o) in done or isinstance(o, (type, type(sys), type(test_layer_holds_no_simulator))):
            continue
        done.add(id(o)); assert not isinstance(o, (mujoco.MjModel, mujoco.MjData)), "the door layer can reach the simulator"
        if isinstance(o, np.ndarray):
            todo += [o.base] if o.base is not None else []
        else:
            todo += [r for r in gc.get_referents(o) if not isinstance(r, (str, int, float))]
    assert len(done) > 50


if __name__ == "__main__":
    bad = 0
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            try:
                f(); print("ok  ", n)
            except AssertionError as e:
                bad += 1; print("FAIL", n, e)
    sys.exit(1 if bad else 0)
