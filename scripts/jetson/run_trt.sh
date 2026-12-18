#!/usr/bin/env bash
# Run ON a Jetson (JetPack 6.x). Builds TensorRT engines from this repo's ONNX models and
# measures FP32 / FP16 / INT8 throughput + latency for several stream batch sizes, while
# logging tegrastats (power, temps, GPU/EMC load). Output feeds calibrate_from_trt.py.
#
#   ./scripts/jetson/run_trt.sh                # all precisions, batch 1 4 8 16
#   BATCHES="1 8" ./scripts/jetson/run_trt.sh
#   sudo nvpmodel -m 0 && sudo jetson_clocks   # recommended: max power mode, fixed clocks
set -euo pipefail
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
MODELS=${MODELS:-models}
OUT=${OUT:-results/jetson_$(hostname)_$(date +%Y%m%d-%H%M%S)}
BATCHES=${BATCHES:-"1 4 8 16"}
mkdir -p "$OUT"
command -v "$TRTEXEC" >/dev/null || { echo "trtexec not found (install TensorRT / JetPack)"; exit 1; }
cat /etc/nv_tegra_release > "$OUT/l4t.txt" 2>/dev/null || true
(nvpmodel -q 2>/dev/null || true) > "$OUT/nvpmodel.txt"
tegrastats --interval 500 --logfile "$OUT/tegrastats.log" & TS=$!
trap 'kill $TS 2>/dev/null || true' EXIT

for MOD in video audio; do
  if [ "$MOD" = video ]; then SHAPE="3x96x96"; else SHAPE="1x40x32"; fi
  for B in $BATCHES; do
    # FP32 and FP16 from the FP32 graph; INT8 from the QDQ graph (explicit quantization, no calibrator needed)
    for PREC in fp32 fp16 int8; do
      SRC="$MODELS/${MOD}_fp32.onnx"; FLAGS="--noTF32"
      [ "$PREC" = fp16 ] && FLAGS="--fp16"
      [ "$PREC" = int8 ] && { SRC="$MODELS/${MOD}_int8.onnx"; FLAGS="--int8 --fp16"; }
      TAG="${MOD}_${PREC}_b${B}"
      echo "== $TAG"
      "$TRTEXEC" --onnx="$SRC" $FLAGS --shapes=input:${B}x${SHAPE} --minShapes=input:1x${SHAPE} \
        --optShapes=input:${B}x${SHAPE} --maxShapes=input:32x${SHAPE} --saveEngine="$OUT/$TAG.engine" \
        --useCudaGraph --warmUp=500 --duration=10 --exportTimes="$OUT/$TAG.times.json" \
        --exportProfile="$OUT/$TAG.profile.json" > "$OUT/$TAG.log" 2>&1 || echo "  failed (see $OUT/$TAG.log)"
      grep -E "Throughput|Latency: min" "$OUT/$TAG.log" | sed 's/^/  /' || true
    done
  done
done
# Optional: run the DLA (Orin NX / AGX only) for the INT8 video model
if "$TRTEXEC" --help 2>&1 | grep -q useDLACore; then
  "$TRTEXEC" --onnx="$MODELS/video_int8.onnx" --int8 --fp16 --useDLACore=0 --allowGPUFallback \
    --shapes=input:8x3x96x96 --duration=10 > "$OUT/video_int8_dla_b8.log" 2>&1 || true
fi
echo "results in $OUT ; next: python3 scripts/jetson/calibrate_from_trt.py $OUT"
