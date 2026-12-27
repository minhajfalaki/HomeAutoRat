// The estimate beside the real robot (SPEC_PERCEPTION 4f step 4). Python mode with --pose estimate only: a see-through ghost
// robot where the estimator thinks the robot is, the position covariance as an ellipse on the floor, and one toggle for both.
// Data: state.est (sim/server.py). The ghost is the robot's own pose moved by the planar difference between the estimated and
// the true navigation centre, taken at the same instant.
import * as THREE from 'three';

const $ = (id) => document.getElementById(id);
export const ELLIPSE_SIGMAS = 3;      // the ellipse drawn (at 1 sigma, a centimetre or two, it hides under the robot)

export function createEstimate({ sim, view, makeMeshes }) {
  const F = view.F, D = new THREE.Matrix4(), A = new THREE.Matrix4();
  const ghost = makeMeshes();
  ghost.group.name = 'ghost'; ghost.group.visible = false;
  const mat = new THREE.MeshBasicMaterial({ color: 0xffa726, transparent: true, opacity: 0.35, depthWrite: false });
  ghost.group.traverse((o) => { if (o.isMesh) { o.material = mat; o.renderOrder = 11; } });
  view.scene.add(ghost.group);

  const frame = new THREE.Group(); frame.matrixAutoUpdate = false; frame.matrix.copy(F); view.scene.add(frame);
  const pts = Array.from({ length: 65 }, (_, i) => new THREE.Vector3(Math.cos(i * Math.PI / 32), Math.sin(i * Math.PI / 32), 0));
  const ellipse = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineBasicMaterial({ color: 0xffa726, depthTest: false, depthWrite: false, transparent: true }));
  ellipse.renderOrder = 15; ellipse.visible = false; frame.add(ellipse);

  let last = null, show = true;
  const box = $('est_show');
  box.onchange = () => { show = box.checked; };
  return {
    ghost: ghost.group, ellipse,
    get data() { return last; }, get show() { return show; },
    /** every frame, after the robot's meshes were posed */
    draw() {
      const e = sim.robotState?.est;
      if (!e) { ghost.group.visible = ellipse.visible = false; return; }
      if (e !== last) {
        last = e;
        document.body.classList.add('estimate');
        const [x, y, yaw] = e.pose, [tx, ty, tyaw] = e.true;
        D.makeTranslation(x, y, 0).multiply(A.makeRotationZ(yaw - tyaw)).multiply(A.makeTranslation(-tx, -ty, 0));
        ghost.group.matrix.multiplyMatrices(F, D); ghost.group.matrixWorldNeedsUpdate = true;
        const [a, b, c] = e.cov, mean = (a + c) / 2, r = Math.hypot((a - c) / 2, b);
        ellipse.position.set(x, y, 0.02);
        ellipse.rotation.z = 0.5 * Math.atan2(2 * b, a - c);
        ellipse.scale.set(ELLIPSE_SIGMAS * Math.sqrt(Math.max(mean + r, 0)), ELLIPSE_SIGMAS * Math.sqrt(Math.max(mean - r, 0)), 1);
        const err = Math.hypot(x - tx, y - ty);
        $('rest').textContent = `estimate: ${e.status} · sigma ${(100 * e.sigma).toFixed(1)} cm · off ${(100 * err).toFixed(1)} cm`;
      }
      ghost.sync();
      ghost.group.visible = ellipse.visible = show;
    },
  };
}
