/* Web Worker: runs the repo's ONNX models (FP32 + INT8 QDQ) with ONNX Runtime Web (WebAssembly, SIMD). */
importScripts("vendor/ort.wasm.min.js");
ort.env.wasm.wasmPaths = new URL("vendor/", self.location.href).href;
ort.env.wasm.numThreads = 1; // GitHub Pages has no cross-origin isolation -> single-threaded SIMD
const sessions = {};
const SHAPES = { video: [3, 96, 96], audio: [1, 40, 32] };
async function load() {
  const t0 = performance.now();
  for (const mod of ["video", "audio"]) for (const p of ["int8", "fp32"])
    sessions[mod + "_" + p] = await ort.InferenceSession.create(`models/${mod}_${p}.onnx`, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  // warm-up
  for (const k in sessions) { const m = k.split("_")[0]; await sessions[k].run({ input: new ort.Tensor("float32", new Float32Array(SHAPES[m].reduce((a, b) => a * b)), [1, ...SHAPES[m]]) }); }
  postMessage({ type: "ready", ms: performance.now() - t0 });
}
onmessage = async (e) => {
  const { id, mod, prec, data, n } = e.data;
  try {
    const s = sessions[mod + "_" + prec];
    const t0 = performance.now();
    const r = await s.run({ input: new ort.Tensor("float32", data, [n, ...SHAPES[mod]]) });
    const ms = performance.now() - t0;
    const probs = new Float32Array(r[s.outputNames[0]].data);
    postMessage({ type: "result", id, mod, prec, n, ms, probs }, [probs.buffer]);
  } catch (err) { postMessage({ type: "error", id, message: String(err) }); }
};
load().catch((err) => postMessage({ type: "error", message: "model load failed: " + err }));
