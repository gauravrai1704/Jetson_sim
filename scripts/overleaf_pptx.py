"""Build overleaf/slides.pptx from the compiled Beamer PDF, with the speaker script as notes.

Usage: python scripts/overleaf_pptx.py   (needs pdftoppm and python-pptx)
"""
import pathlib, re, subprocess, tempfile
from pptx import Presentation
from pptx.util import Emu

ROOT = pathlib.Path(__file__).resolve().parents[1] / "overleaf"


def notes_from_script():
    tex = (ROOT / "script.tex").read_text()
    out = []
    for block in re.findall(r"\\begin\{say\}(.*?)\\end\{say\}", tex, re.S):
        t = block.replace("{,}", ",").replace("\\$", "$")
        t = re.sub(r"\\act\{[^}]*\}", "", t)
        t = re.sub(r"\\(textbf|emph|textit|texttt)\{([^}]*)\}", r"\2", t)
        t = t.replace("\\%", "%").replace("\\euro", "EUR ").replace("~", " ")
        t = t.replace("``", '"').replace("''", '"').replace("\\,", " ")
        t = re.sub(r"\$[^$]*\$", "", t)
        t = re.sub(r"[ \t]+", " ", t)
        out.append("\n".join(l.strip() for l in t.strip().splitlines()))
    return out


def main():
    notes = notes_from_script()
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)  # 16:9
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["pdftoppm", "-r", "200", "-png", str(ROOT / "slides.pdf"), f"{d}/s"], check=True)
        for i, img in enumerate(sorted(pathlib.Path(d).glob("s-*.png"))):
            s = prs.slides.add_slide(prs.slide_layouts[6])
            s.shapes.add_picture(str(img), 0, 0, prs.slide_width, prs.slide_height)
            if i < len(notes):
                s.notes_slide.notes_text_frame.text = notes[i]
    prs.save(ROOT / "slides.pptx")
    print(f"slides.pptx: {len(prs.slides)} slides, {len(notes)} with notes")


if __name__ == "__main__":
    main()
