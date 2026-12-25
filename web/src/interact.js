// Press-and-hold logic. The page only ever moves a part by changing its actuator target (ctrl); physics does the rest.
//   direction at press: closed -> open, open -> close, part-way -> opposite of that part's last movement
//   while held: ctrl moves at (range / T_full) per second and is clamped to the joint range every frame
//   release: the part stops where it is (ctrl := current joint value), unless ctrl already sits on a limit
export function createInteraction({ canvas, sim, view, config, partsMeta, hud }) {
  const eps = config.fullFraction;
  const tFull = (p) => config.tFull[partsMeta[p.name]?.cls ?? 'door'] ?? config.tFull.door;
  const rate = (p) => (p.cHi - p.cLo) / tFull(p);

  let active = null;            // { part, dir, pointerId, t0 }
  const finishing = new Map();  // part -> dir, running to a limit after a tap (tapCompletes)
  let closingAll = false;
  let hovered = null, lastPressed = null;
  let pendingHover = null;

  const atLimit = (p) => p.ctrl <= p.cLo + 1e-9 || p.ctrl >= p.cHi - 1e-9;
  const stopHere = (p) => sim.setCtrl(p, sim.q(p));

  function begin(part, e) {
    stopAllOthers(part);
    const f = sim.frac(part);
    const dir = f <= eps ? +1 : f >= 1 - eps ? -1 : -part.lastDir;
    part.lastDir = dir;
    stopHere(part);                       // start from where the part really is
    active = { part, dir, pointerId: e.pointerId, t0: performance.now() };
    lastPressed = part;
    view.setHighlight('press', part);
  }
  function stopAllOthers(except) {
    closingAll = false; finishing.clear();
    for (const p of sim.parts) if (p !== except && !atLimit(p)) stopHere(p);
  }
  function release(e) {
    if (!active || (e && e.pointerId !== undefined && e.pointerId !== active.pointerId)) return;
    const { part, dir, t0 } = active; active = null;
    view.setHighlight('press', null);
    canvas.releasePointerCapture?.(e?.pointerId);
    view.controls.enabled = true;
    if (config.tapCompletes && performance.now() - t0 < config.tapMaxMs) finishing.set(part, dir);
    else if (!atLimit(part)) stopHere(part);
  }

  // window-level capture: runs before OrbitControls' own pointerdown on the canvas, so we can disable it first
  window.addEventListener('pointerdown', (e) => {
    if (e.target !== canvas) return;
    if (active) return;                                           // one part at a time
    if (!e.isPrimary) return;                                     // single finger only
    if (e.pointerType === 'mouse' && e.button !== 0) return;      // left button only
    const part = view.pick(e.clientX, e.clientY);
    if (!part) return;                                            // empty/static: let OrbitControls orbit
    view.controls.enabled = false;                                // before OrbitControls' own pointerdown runs
    try { canvas.setPointerCapture(e.pointerId); } catch {}
    begin(part, e);
    e.preventDefault();
  }, { capture: true });
  for (const t of ['pointerup', 'pointercancel', 'lostpointercapture']) canvas.addEventListener(t, release);
  window.addEventListener('blur', () => release({}));
  document.addEventListener('visibilitychange', () => { if (document.hidden) release({}); });
  canvas.addEventListener('pointermove', (e) => {
    if (e.pointerType !== 'mouse' || active) return;
    pendingHover = [e.clientX, e.clientY];
  });
  canvas.addEventListener('pointerleave', () => { pendingHover = null; hovered = null; view.setHighlight('hover', null); });
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('selectstart', (e) => e.preventDefault());

  document.getElementById('closeAll').addEventListener('click', () => {
    if (active) return;
    finishing.clear(); closingAll = true;
    for (const p of sim.parts) p.lastDir = -1;
  });

  /** call once per frame before stepping physics */
  function update(dt) {
    if (pendingHover && !active) {
      const p = view.pick(...pendingHover); pendingHover = null;
      if (p !== hovered) { hovered = p; view.setHighlight('hover', p); }
    }
    if (active) {
      const { part, dir } = active;
      sim.setCtrl(part, part.ctrl + dir * rate(part) * dt);
    }
    for (const [p, d] of [...finishing]) {
      sim.setCtrl(p, p.ctrl + d * rate(p) * dt);
      if (atLimit(p)) finishing.delete(p);
    }
    if (closingAll) {
      let any = false;
      for (const p of sim.parts) { if (p.ctrl > p.cLo + 1e-9) { sim.setCtrl(p, p.ctrl - rate(p) * dt); any = true; } }
      if (!any) closingAll = false;
    }
    hud.update(active?.part ?? hovered ?? lastPressed, !!active);
  }
  return { update, get active() { return active; }, get closingAll() { return closingAll; } };
}
