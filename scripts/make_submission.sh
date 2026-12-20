#!/usr/bin/env bash
# Build GIZ2027_Gaurav_Rai_ChV.zip: full source tree (git HEAD) + rendered report/slides at the top level.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=GIZ2027_Gaurav_Rai_ChV
OUT=submission
TMP=$(mktemp -d)
mkdir -p "$OUT" "$TMP/$NAME"
git archive --format=tar HEAD | tar -x -C "$TMP/$NAME" --exclude="$OUT"
rm -rf "$TMP/$NAME/$OUT"
cp overleaf/report.pdf "$TMP/$NAME/01_Technical_Report.pdf"
cp overleaf/slides.pdf "$TMP/$NAME/02_Slides.pdf"
cp overleaf/slides.pptx "$TMP/$NAME/02_Slides.pptx"
cp docs/DEMO_SCRIPT.md "$TMP/$NAME/03_Demo_Run_Sheet.md"
cp docs/handbook/handbook.pdf "$TMP/$NAME/04_Technical_Handbook.pdf"
cp overleaf/architecture.pdf "$TMP/$NAME/05_Architecture_and_Verification_Tests.pdf"
cat > "$TMP/$NAME/00_START_HERE.txt" <<TXT
GIZ AI Innovation Challenge 2027 - Challenge V: Edge AI for Situation Analysis
Jetson Quantized Stream Profiler & Bandwidth Sim - Gaurav Rai

01_Technical_Report.pdf   4-page technical report (capability matrix, failure fallbacks)
02_Slides.pdf / .pptx     7 slides (LaTeX sources for report and slides in overleaf/)
03_Demo_Run_Sheet.md      10-minute live demo script
04_Technical_Handbook.pdf in-depth handbook: concepts, design, all results, Q&A (LaTeX source in docs/handbook/)
05_Architecture_and_Verification_Tests.pdf  edge-to-server sensor-fusion architecture diagram, design choices, all 48 tests
web/index.html            interactive Jetson sizing + bandwidth/cost calculator (open in any browser, works offline)
README.md                 quick start; results; deliverables map

Run:   pip install -r requirements.txt
       python -m pytest -q             (48 verification tests)
       python -m jetson_sim bench      (FP32 vs INT8 benchmark)
       python -m jetson_sim demo       (live edge->server demo, http://127.0.0.1:8765/#live)
Website (live in-browser edge node, calculator): https://gauravrai1704.github.io/Jetson_sim/
Source: https://github.com/gauravrai1704/Jetson_sim
The core benchmark data is synthetic. The real-data track (python -m jetson_sim real) downloads public datasets
on demand; none are redistributed (see docs/DATASETS.md). No personal data, confidential information or credentials
are included.
TXT
rm -f "$OUT/$NAME.zip"
(cd "$TMP" && zip -qr9 "$OLDPWD/$OUT/$NAME.zip" "$NAME")
rm -rf "$TMP"
ls -la "$OUT/$NAME.zip"
