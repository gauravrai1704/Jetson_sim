// Validates the JS edge pipeline against the real ONNX models (onnxruntime-node).
// node site/validate-port.js [models_dir]  -> prints JSON {video:{fp32,int8,agreement}, audio:{...}}
const ort = require("onnxruntime-node");
const S = require("./edge-sim.js");
const dir = process.argv[2] || require("path").join(__dirname, "..", "models");
(async () => {
  const out = {};
  // video: 8 clips/class x 24 frames, windows every 3 frames from t>=4
  const vx = [], vy = [];
  for (let c = 0; c < 5; c++) for (let k = 0; k < 8; k++) {
    const sc = new S.VideoScene(c, 990000 + c * 1000 + k), smalls = [];
    for (let t = 0; t < 24; t++) smalls.push(S.downscale(sc.next()));
    for (let t = 4; t < 24; t += 3) { const d = new Float32Array(3 * 96 * 96); S.videoTensor(smalls[t], smalls[t - 1], smalls[t - 4], d); vx.push(d); vy.push(c); }
  }
  const ax = [], ay = [];
  for (let c = 0; c < 5; c++) for (let k = 0; k < 20; k++) { const d = new Float32Array(40 * 32); S.logmel(S.makeAudio(c, 880000 + c * 1000 + k), d); ax.push(d); ay.push(c); }
  for (const [mod, X, y, shp] of [["video", vx, vy, [3, 96, 96]], ["audio", ax, ay, [1, 40, 32]]]) {
    const preds = {};
    for (const p of ["fp32", "int8"]) {
      const s = await ort.InferenceSession.create(`${dir}/${mod}_${p}.onnx`);
      const sz = shp.reduce((a, b) => a * b), pr = [];
      for (let i = 0; i < X.length; i += 32) {
        const b = X.slice(i, i + 32), buf = new Float32Array(b.length * sz);
        b.forEach((v, j) => buf.set(v, j * sz));
        const r = await s.run({ input: new ort.Tensor("float32", buf, [b.length, ...shp]) });
        const P = r[s.outputNames[0]].data;
        for (let j = 0; j < b.length; j++) { let m = 0; for (let c = 1; c < 5; c++) if (P[j * 5 + c] > P[j * 5 + m]) m = c; pr.push(m); }
      }
      preds[p] = pr;
    }
    const acc = (p) => p.filter((v, i) => v === y[i]).length / y.length;
    out[mod] = { n: y.length, fp32: acc(preds.fp32), int8: acc(preds.int8), agreement: preds.fp32.filter((v, i) => v === preds.int8[i]).length / y.length };
    const cm = Array.from({ length: 5 }, () => Array(5).fill(0)); preds.int8.forEach((v, i) => cm[y[i]][v]++); out[mod].confusion_int8 = cm;
  }
  console.log(JSON.stringify(out));
})();
