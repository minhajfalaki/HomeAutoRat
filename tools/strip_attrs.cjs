// Also drops TEXCOORD_n that no texture of the primitive's material reads.
// Keep COLOR_0 only on primitives whose material has no emissive lightmap (those carry baked vertex lighting in the source); drop all other COLOR_n.
// usage: NODE_PATH=work/gt_node/node_modules node tools/strip_attrs.cjs in.glb out.glb
const { NodeIO } = require("@gltf-transform/core");
(async () => {
  const io = new NodeIO(); const doc = await io.read(process.argv[2]);
  let kept = 0, dropped = 0, uvDropped = 0;
  for (const mesh of doc.getRoot().listMeshes()) for (const prim of mesh.listPrimitives()) {
    const mat = prim.getMaterial(); const lit = mat && mat.getEmissiveTexture();
    const used = new Set();
    if (mat) for (const [tex, info] of [[mat.getBaseColorTexture(), mat.getBaseColorTextureInfo()], [mat.getEmissiveTexture(), mat.getEmissiveTextureInfo()], [mat.getNormalTexture(), mat.getNormalTextureInfo()],
      [mat.getOcclusionTexture(), mat.getOcclusionTextureInfo()], [mat.getMetallicRoughnessTexture(), mat.getMetallicRoughnessTextureInfo()]]) if (tex && info) used.add("TEXCOORD_" + info.getTexCoord());
    for (const sem of prim.listSemantics().filter(s => s.startsWith("TEXCOORD_") && !used.has(s))) { prim.setAttribute(sem, null); uvDropped++; }
    for (const sem of prim.listSemantics().filter(s => s.startsWith("COLOR_"))) {
      if (sem === "COLOR_0" && !lit) { kept++; continue; }
      prim.setAttribute(sem, null); dropped++;
    }
  }
  await io.write(process.argv[3], doc); console.log(`COLOR attributes kept ${kept}, dropped ${dropped}; unused TEXCOORD sets dropped ${uvDropped}`);
})();
