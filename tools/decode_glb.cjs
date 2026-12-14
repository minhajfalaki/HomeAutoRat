// Decode a meshopt/webp GLB back to plain GLB for checking. usage: node tools/decode_glb.cjs in.glb out.glb
const { NodeIO } = require("@gltf-transform/core"); const { ALL_EXTENSIONS, EXTMeshoptCompression } = require("@gltf-transform/extensions");
const { dequantize } = require("@gltf-transform/functions"); const { MeshoptDecoder, MeshoptEncoder } = require("meshoptimizer");
(async () => { await MeshoptDecoder.ready;
  const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ "meshopt.decoder": MeshoptDecoder });
  const doc = await io.read(process.argv[2]); await doc.transform(dequantize());
  for (const e of doc.getRoot().listExtensionsUsed()) if (e.extensionName === "EXT_meshopt_compression") e.dispose();
  await io.write(process.argv[3], doc); console.log("decoded"); })();
