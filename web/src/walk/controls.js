// Command input for the walker: keyboard (hold to walk, release to stop that axis) and two on-screen sticks for phones.
// Output is normalised axes in [-1, 1]: x forward, y left, w turn left. The caller scales them by the walker's command limits.
const KEYS = { w: ['x', 1], s: ['x', -1], a: ['y', 1], d: ['y', -1], q: ['w', 1], e: ['w', -1] };

export function createControls({ onReset, onStop }) {
  const held = new Set(), stick = { l: [0, 0], r: [0, 0] };
  addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k in KEYS) { held.add(k); e.preventDefault(); }
    else if (k === ' ') { held.clear(); onStop(); e.preventDefault(); }
    else if (k === 'r') onReset();
  });
  addEventListener('keyup', (e) => held.delete(e.key.toLowerCase()));
  addEventListener('blur', () => held.clear());

  function bindStick(el, out) {
    const knob = el.querySelector('i'); let id = null;
    const set = (ev) => {
      const r = el.getBoundingClientRect(), R = r.width / 2;
      let dx = (ev.clientX - (r.left + R)) / R, dy = (ev.clientY - (r.top + R)) / R; const m = Math.hypot(dx, dy);
      if (m > 1) { dx /= m; dy /= m; }
      out[0] = dx; out[1] = dy; knob.style.transform = `translate(${dx * R * 0.65}px, ${dy * R * 0.65}px)`;
    };
    el.addEventListener('pointerdown', (ev) => { id = ev.pointerId; el.setPointerCapture(id); set(ev); });
    el.addEventListener('pointermove', (ev) => { if (ev.pointerId === id) set(ev); });
    const end = (ev) => { if (ev.pointerId !== id) return; id = null; out[0] = out[1] = 0; knob.style.transform = ''; };
    el.addEventListener('pointerup', end); el.addEventListener('pointercancel', end);
  }
  bindStick(document.getElementById('stickL'), stick.l); bindStick(document.getElementById('stickR'), stick.r);
  if (matchMedia('(pointer: coarse)').matches) document.body.classList.add('touch');

  const dead = (v) => (Math.abs(v) < 0.15 ? 0 : v);
  return {
    /** current normalised command {x, y, w} */
    axes() {
      let x = 0, y = 0, w = 0;
      for (const k of held) { const [a, v] = KEYS[k]; if (a === 'x') x += v; else if (a === 'y') y += v; else w += v; }
      x += -dead(stick.l[1]); y += -dead(stick.l[0]); w += -dead(stick.r[0]);   // up = forward, left = +y, left on the turn stick = turn left
      const c = (v) => Math.max(-1, Math.min(1, v));
      return { x: c(x), y: c(y), w: c(w) };
    },
    clear() { held.clear(); },
  };
}
