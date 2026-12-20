# Overleaf sources: report and slides

| File | What it is | Output |
|---|---|---|
| `report.tex` | 4-page technical report (capability matrix, failure fallbacks, real-data results) | `report.pdf` |
| `slides.tex` | 7 Beamer slides, 16:9 | `slides.pdf` |
| `slides.pptx` | The same 7 slides as PowerPoint, speaker notes included | built by `python scripts/overleaf_pptx.py` |
| `architecture.tex` | Edge-to-server sensor-fusion architecture diagram, design choices, and the 48 verification tests | `architecture.pdf` |
| `figures/` | Result figures, copied from `docs/figures/` | |

## Open in Overleaf

1. Zip this folder (or use the prepared upload zip).
2. Overleaf → **New Project → Upload Project** → choose the zip.
3. Menu → **Main document**: `report.tex` (or `slides.tex`, `architecture.tex`). Compiler: **pdfLaTeX**.
4. Recompile. Both documents use only standard TeX Live packages.

## Build locally

```
cd overleaf && latexmk -pdf report.tex slides.tex architecture.tex
python scripts/overleaf_pptx.py
```

Every number in these documents comes from `results/` (benchmark, demo and real-data JSON files).
