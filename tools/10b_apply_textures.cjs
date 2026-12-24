// Step 10b: apply work/tex/plan.json (tools/10_textures.py) to the articulated GLB.
// usage: NODE_PATH=work/gt_node/node_modules node tools/10b_apply_textures.cjs in.glb work/tex/plan.json out.glb
// Per planned material: baseColorTexture = the plan's PNG (sampler REPEAT, UV0), baseColorFactor = the plan's factor, and UV0
// rewritten on every primitive that uses it:
//   box   world-space box projection in metres (manifest frame: X = x - x0, Y = y0 - z, Z = y, closed pose), size_m per repeat;
//         the dominant axis of each vertex normal picks the plane; on vertical faces v runs down the image as Z rises (image up = up)
//   keep  the primitive's own UV0 times `scale` ([u, v] or one number)
// Geometry, node names, transforms, the lightmap (UV1, emissive) and every other material are left as they are.
const fs = require("fs");
const { NodeIO } = require("@gltf-transform/core");
const { ALL_EXTENSIONS } = require("@gltf-transform/extensions");
(async () => {
  const [inp, planPath, out] = process.argv.slice(2);
  const plan = JSON.parse(fs.readFileSync(planPath, "utf8"));
  const { x0, y0 } = plan.frame;
  const io = new NodeIO().registerExtensions(ALL_EXTENSIONS);
  const doc = await io.read(inp);
  const root = doc.getRoot(); const buffer = root.listBuffers()[0];
  const byName = new Map(root.listMaterials().map((m) => [m.getName(), m]));
  const texCache = new Map(); const stats = {};
  const P = new Map();
  for (const e of plan.materials) {
    const m = byName.get(e.material);
    if (!m) throw new Error("material not in GLB: " + e.material);
    if (!texCache.has(e.image)) {
      const name = e.image.split(/[\\/]/).pop().replace(/\.png$/, "");
      texCache.set(e.image, doc.createTexture(name).setImage(new Uint8Array(fs.readFileSync(e.image))).setMimeType("image/png").setURI(name + ".png"));
    }
    m.setBaseColorTexture(texCache.get(e.image)).setBaseColorFactor(e.factor);
    const ti = m.getBaseColorTextureInfo(); ti.setTexCoord(0); ti.setWrapS(10497); ti.setWrapT(10497);
    P.set(m, e); stats[e.material] = 0;
  }
  // primitives -> the nodes that draw them (a mesh shared by two nodes cannot get one world-space projection)
  const users = new Map();
  for (const n of root.listNodes()) { const me = n.getMesh(); if (me) { if (!users.has(me)) users.set(me, []); users.get(me).push(n); } }
  for (const [me, ns] of users) {
    for (const prim of me.listPrimitives()) {
      const e = P.get(prim.getMaterial()); if (!e) continue;
      if (ns.length > 1 && e.uv === "box") throw new Error("mesh used by several nodes: " + me.getName());
      const pos = prim.getAttribute("POSITION"); const n = pos.getCount();
      const uv = new Float32Array(2 * n);
      if (e.uv === "keep") {
        const old = prim.getAttribute("TEXCOORD_0"); if (!old) throw new Error("no UV0 to keep on " + me.getName());
        const [su, sv] = Array.isArray(e.scale) ? e.scale : [e.scale, e.scale];
        const a = [0, 0]; for (let i = 0; i < n; i++) { old.getElement(i, a); uv[2 * i] = a[0] * su; uv[2 * i + 1] = a[1] * sv; }
      } else {
        const W = ns[0].getWorldMatrix(); const nrm = prim.getAttribute("NORMAL"); const s = e.size_m;
        const p = [0, 0, 0], q = [0, 0, 1];
        for (let i = 0; i < n; i++) {
          pos.getElement(i, p); if (nrm) nrm.getElement(i, q);
          const wx = W[0] * p[0] + W[4] * p[1] + W[8] * p[2] + W[12], wy = W[1] * p[0] + W[5] * p[1] + W[9] * p[2] + W[13], wz = W[2] * p[0] + W[6] * p[1] + W[10] * p[2] + W[14];
          const nx = W[0] * q[0] + W[4] * q[1] + W[8] * q[2], ny = W[1] * q[0] + W[5] * q[1] + W[9] * q[2], nz = W[2] * q[0] + W[6] * q[1] + W[10] * q[2];
          const X = wx - x0, Y = y0 - wz, Z = wy; const aX = Math.abs(nx), aY = Math.abs(nz), aZ = Math.abs(ny);   // manifest-frame normal (nx, -nz, ny)
          let u, v;
          if (aZ >= aX && aZ >= aY) { u = X / s; v = -Y / s; }
          else if (aX >= aY) { u = Y / s; v = -Z / s; }
          else { u = X / s; v = -Z / s; }
          uv[2 * i] = u; uv[2 * i + 1] = v;
        }
      }
      prim.setAttribute("TEXCOORD_0", doc.createAccessor().setType("VEC2").setArray(uv).setBuffer(buffer));
      stats[e.material] += 1;
    }
  }
  const none = Object.entries(stats).filter(([, c]) => c === 0).map(([k]) => k);
  await io.write(out, doc);
  console.log(`textured ${Object.keys(stats).length} materials on ${Object.values(stats).reduce((a, b) => a + b, 0)} primitives, ${texCache.size} images` + (none.length ? `; on no primitive: ${none}` : ""));
})();
