#!/usr/bin/env python3
"""slides/slide_*.png (rendered by render_pdf.js) -> slides/slides.pptx (16:9, one full-bleed image per slide + notes)."""
import glob
import os

from pptx import Presentation
from pptx.util import Emu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTES = [
    "Hook: ship what happened, not what the camera saw. Four numbers: INT8 accuracy cost, uplink reduction, payback, tests.",
    "Walk the architecture left to right. Raw baseline at the bottom: 26 Mbit/s, 8.4 TB/month, a cloud GPU.",
    "Fresh process per config. INT8 costs 1.2 pts with 97% agreement. Calibration ablation and layer sensitivity. Robustness 20% -> 72%.",
    "Sizing: FP32 is compute-bound; INT8 moves the bottleneck to NVDEC. Cheapest tier that fits. All assumptions cited and editable.",
    "Bandwidth and cost: ~17,000x less uplink; payback in days; sensitivity on link price (fibre, 5G, LAN).",
    "Real public data, five datasets. Two published baselines beaten. Machine faults: 0.821 AUC vs 0.735 for the official DCASE 2020 baseline, on all 6 machine types, with no neural network, measured on a second test sample never used for any choice. ESC-50: 85% at INT8 vs 81% for human listeners; plain INT8 had collapsed to chance, and mixed precision fixed it. Honest: these are the official baselines, not the state of the art, and MVTec (PatchCore with a 6x larger backbone) is not beaten.",
    "Reliability: each failure has a detector, a fallback and a test. Then switch to the live demo.",
]


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)
    files = sorted(glob.glob(os.path.join(ROOT, "slides", "slide_*.png")), key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))
    for i, f in enumerate(files):
        s = prs.slides.add_slide(prs.slide_layouts[6])
        s.shapes.add_picture(f, 0, 0, width=prs.slide_width, height=prs.slide_height)
        if i < len(NOTES):
            s.notes_slide.notes_text_frame.text = NOTES[i]
    out = os.path.join(ROOT, "slides", "slides.pptx")
    prs.save(out)
    print(f"{out} ({len(files)} slides)")


if __name__ == "__main__":
    main()
