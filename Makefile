PY ?= python3
.PHONY: install models bench quick demo live serve size test figures report all submission

install:      ; $(PY) -m pip install -r requirements.txt
models:       ; $(PY) -m jetson_sim build
bench:        ; $(PY) -m jetson_sim bench
quick:        ; $(PY) -m jetson_sim bench --quick
demo:         ; $(PY) -m jetson_sim demo --speed 0
live:         ; $(PY) -m jetson_sim demo --speed 1 --keep-serving
serve:        ; $(PY) -m jetson_sim serve
size:         ; $(PY) -m jetson_sim size --streams 12 --model yolov8n_640
test:         ; $(PY) -m pytest -q
figures:      ; $(PY) -m jetson_sim figures
report:       ; node scripts/render_pdf.js
all:          ; $(PY) -m jetson_sim all && $(PY) -m pytest -q
submission:   ; bash scripts/make_submission.sh
