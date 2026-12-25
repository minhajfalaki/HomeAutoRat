// Compress: quantize attributes + meshopt. Movable parts (node name matches MOVABLE_RE) keep float positions and a node origin at their
// joint, so the web page and MJCF can drive them directly. Static geometry is quantized (its node transform absorbs the dequantisation).
// usage: NODE_PATH=work/gt_node/node_modules node tools/meshopt_keep_origins.cjs in.glb out.glb
const { NodeIO } = require("@gltf-transform/core");
const { ALL_EXTENSIONS, EXTMeshoptCompression } = require("@gltf-transform/extensions");
const { quantize, reorder } = require("@gltf-transform/functions");
const { MeshoptEncoder, MeshoptDecoder } = require("meshoptimizer");
const MOVABLE = new RegExp(process.env.MOVABLE_RE || "_leaf$|^balcony_slider_");
(async () => {
  await MeshoptEncoder.ready; await MeshoptDecoder.ready;
  const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ "meshopt.encoder": MeshoptEncoder, "meshopt.decoder": MeshoptDecoder });
  const doc = await io.read(process.argv[2]);
  const movable = doc.getRoot().listNodes().filter(n => MOVABLE.test(n.getName()) && n.getMesh());
  const origin = new Map(movable.map(n => [n, n.getTranslation().slice()]));
  await doc.transform(reorder({ encoder: MeshoptEncoder }), quantize({ quantizeNormal: 8, quantizeTexcoord: 12, quantizeColor: 8, quantizePosition: 14 }));
  for (const n of movable) {
    const P0 = origin.get(n), T = n.getTranslation(), s = n.getScale()[0];
    if (n.getRotation().some((v, i) => Math.abs(v - [0, 0, 0, 1][i]) > 1e-6)) throw new Error("rotation on " + n.getName() + " " + JSON.stringify(n.getRotation()) + " mesh users " + n.getMesh().listParents().length);
    for (const prim of n.getMesh().listPrimitives()) {
      const acc = prim.getAttribute("POSITION"), a = acc.getArray(), out = new Float32Array(a.length);
      const norm = acc.getNormalized(), div = a instanceof Int16Array ? 32767 : a instanceof Uint16Array ? 65535 : 1;
      for (let i = 0; i < a.length; i++) out[i] = T[i % 3] - P0[i % 3] + s * (norm ? a[i] / div : a[i]);
      acc.setNormalized(false).setArray(out);
    }
    n.setTranslation(P0).setScale([1, 1, 1]);
  }
  doc.createExtension(EXTMeshoptCompression).setRequired(true).setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.QUANTIZE });
  await io.write(process.argv[3], doc); console.log("written", process.argv[3], "movable nodes restored:", movable.length);
})();
