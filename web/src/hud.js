// One HUD: part name, joint value and range, % open; plus the FPS counter.
export function createHud(sim) {
  const el = document.getElementById('hud');
  const name = el.querySelector('.name'), val = el.querySelector('.val'), bar = el.querySelector('.bar i'), state = el.querySelector('.state');
  const fpsEl = document.getElementById('fps');
  const simEl = document.getElementById('simstat');
  let frames = 0, t0 = performance.now(), fps = 0, simT0 = sim.time(), rtf = 0;
  const fmt = (p, v) => (p.type === 'hinge' ? `${(v * 180 / Math.PI).toFixed(1)}°` : `${v.toFixed(3)} m`);
  return {
    get fps() { return fps; },
    update(part, pressed) {
      if (!part) { el.classList.add('idle'); return; }
      el.classList.remove('idle');
      const f = sim.frac(part), blocked = part.hi - part.lo < 1e-3 * (part.type === 'hinge' ? 1 : 0.1);
      name.textContent = part.name;
      val.textContent = blocked ? 'blocked (range ≈ 0)'
        : `${fmt(part, sim.q(part))}  of  ${fmt(part, part.lo)} – ${fmt(part, part.hi)}  ·  ${Math.max(0, Math.min(100, f * 100)).toFixed(0)}% open`;
      bar.style.width = `${Math.max(0, Math.min(100, f * 100))}%`;
      state.textContent = pressed ? 'holding' : '';
    },
    tick() {
      frames++; const now = performance.now();
      if (now - t0 >= 500) { fps = frames * 1000 / (now - t0); fpsEl.textContent = `${fps.toFixed(0)} fps`; 
        const st = sim.time(); rtf = (st - simT0) / ((now - t0) / 1000); simT0 = st;
        const dot = sim.status === 'connected' || sim.status === 'local' ? '#31e07a' : '#ff6b6b';
        simEl.innerHTML = `<span style="color:${dot}">\u25cf</span> ${sim.remote ? sim.status : 'local WASM'} \u00b7 t = ${st.toFixed(1)} s \u00b7 ${rtf.toFixed(2)}\u00d7 real time`;
        frames = 0; t0 = now; }
    },
  };
}
