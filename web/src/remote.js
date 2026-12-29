// Remote physics source: a Python MuJoCo server (sim/server.py) steps the scene; this page only applies the poses it streams.
// Exposes the same interface as sim.js (parts, byName, bodyPose, q, frac, setCtrl, spawn, timestep) so scene/interact/hud are unchanged.
// Protocol: first text message {type:'hello', bodies, parts, spawn, robot, ...}; then binary Float32 frames
//   [simTime, 7 floats per body (x y z qw qx qy qz), one qpos per part]; with a robot also text {type:'state', ...} (~5 Hz)
//   and the navigation messages nav / nav_path / nav_grid (handed to sim.onNav, set by nav.js); with --sensors also sensors / cam
//   (handed to sim.onSensors, set by sensors.js).
// Commands go back as JSON (walk / stop / reset / set_part / goal / nav_grid).

export function connectRemote(url, onStatus = () => {}) {
  return new Promise((resolve) => {
    let sim = null, closedByUs = false;
    const stat = { state: 'connecting', url };
    const setState = (s) => { stat.state = s; onStatus(s); };
    const waiters = [];

    function open() {
      setState('connecting');
      const ws = new WebSocket(url);
      ws.binaryType = 'arraybuffer';
      ws.onmessage = (ev) => {
        if (typeof ev.data === 'string') {
          const msg = JSON.parse(ev.data);
          if (msg.type === 'state') { if (sim) sim.robotState = msg; return; }
          if (msg.type === 'boxes') { if (sim) { sim.boxes = msg.boxes; sim.onBoxes?.(msg.boxes); } return; }
          if (typeof msg.type === 'string' && msg.type.startsWith('nav')) { if (sim) sim.onNav?.(msg); return; }   // navigation (nav.js)
          if (msg.type === 'sensors' || msg.type === 'cam') { if (sim) sim.onSensors?.(msg); return; }           // sensors (sensors.js)
          if (msg.type !== 'hello') return;
          if (!sim) sim = build(msg, ws, stat);
          else sim._rebind(ws);
          setState('connected');
        } else if (sim) sim._frame(new Float32Array(ev.data));
        else return;
        if (sim && sim._ready()) while (waiters.length) waiters.shift()(sim);
      };
      ws.onclose = () => { if (closedByUs) return; setState('disconnected'); setTimeout(open, 1000); };
      ws.onerror = () => ws.close();
    }
    open();
    // resolves once hello + the first frame have arrived
    const ready = new Promise((r) => waiters.push(r));
    ready.then(resolve);
    window.addEventListener('beforeunload', () => { closedByUs = true; });
  });
}

function build(hello, ws0, stat) {
  let ws = ws0;
  const nb = hello.bodies.length, np = hello.parts.length;
  const bodyIndex = new Map(hello.bodies.map((n, i) => [n, i]));
  const pose0 = Float32Array.from(hello.pose0);    // rest pose of every body, sent in hello (the GLB offsets are defined against it)
  let cur = null, rest = true, got = false, simTime = 0, frames = 0;

  const parts = hello.parts.map((h, i) => {
    const body = bodyIndex.get(h.name);
    if (body === undefined) throw new Error(`part ${h.name}: no body of that name in the stream`);
    return { ...h, body, qi: i, ctrl: 0, lastDir: -1 };
  });
  const byName = new Map(parts.map((p) => [p.name, p]));
  const send = (o) => { if (ws.readyState === 1) ws.send(JSON.stringify(o)); };

  const sim = {
    parts, byName, spawn: hello.spawn, timestep: hello.timestep, remote: true, url: stat.url,
    robot: hello.robot ?? null, boxes: hello.boxes ?? [], robotState: null, onNav: null, onSensors: null,
    get status() { return stat.state; },
    time: () => simTime,
    get frames() { return frames; },
    q: (p) => (cur ? cur[1 + 7 * nb + p.qi] : 0),
    frac: (p) => { const r = p.hi - p.lo; return r < 1e-9 ? 0 : (sim.q(p) - p.lo) / r; },
    setCtrl(p, v) { p.ctrl = Math.min(p.cHi, Math.max(p.cLo, v)); send({ type: 'set_part', name: p.name, value: p.ctrl }); },
    /** body world pose in MuJoCo frame [x,y,z,w,x,y,z]. While `rest` is true (scene set-up) this is the model's rest pose, as the GLB offsets need */
    bodyPose(p) {
      const i = p.body, src = rest || !cur ? pose0 : cur, o = rest || !cur ? 7 * i : 1 + 7 * i;
      return [src[o], src[o + 1], src[o + 2], src[o + 3], src[o + 4], src[o + 5], src[o + 6]];
    },
    endSetup() { rest = false; },
    /** current world pose of any streamed body by name (MuJoCo frame), or null before the first frame */
    poseByName(name) {
      const i = bodyIndex.get(name); if (i === undefined || !cur) return null; const o = 1 + 7 * i;
      return [cur[o], cur[o + 1], cur[o + 2], cur[o + 3], cur[o + 4], cur[o + 5], cur[o + 6]];
    },
    settled: () => true,       // the page never steps in remote mode
    step() {}, forward() {}, ncon: () => 0,
    send,                      // walk / goal / stop / reset commands
    _rebind(w) { ws = w; for (const p of parts) { p.ctrl = 0; } },
    _frame(f) {
      if (f.length !== 1 + 7 * nb + np) return;
      got = true;
      cur = f; simTime = f[0]; frames++;
    },
    _ready: () => got,
  };
  return sim;
}
