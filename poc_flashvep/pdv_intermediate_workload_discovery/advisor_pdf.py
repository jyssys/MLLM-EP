"""Render the English motivation summary as one vector PDF page."""

import argparse
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


def plain(s):
    return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s).replace("**", "").replace("`", "")


def render(source, out):
    matplotlib.rcParams["pdf.fonttype"] = 42
    fig = plt.figure(figsize=(8.27, 11.69), dpi=72)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    left, right = .084, .916
    y = .948
    width = fig.bbox.width * (right-left)

    def text(s, size, bold=False):
        nonlocal y
        font = FontProperties(family="DejaVu Sans", size=size, weight="bold" if bold else "normal")
        line = ""
        for word in s.split():
            next_line = f"{line} {word}" if line else word
            length, _, _ = renderer.get_text_width_height_descent(next_line,font,False)
            if line and length > width:
                fig.text(left,y,line,fontproperties=font,va="top",color="#172b3e")
                y -= (size + 2.8) / fig.bbox.height
                line = word
            else:
                line = next_line
        if line:
            fig.text(left,y,line,fontproperties=font,va="top",color="#172b3e")
            y -= (size + 2.8) / fig.bbox.height

    for paragraph in re.split(r"\n\s*\n",source.read_text().strip()):
        if paragraph.startswith("# "):
            text(plain(paragraph[2:]),21,True)
            y -= .010
        elif paragraph.startswith("## "):
            text(plain(paragraph[3:]),12,True)
            y -= .005
        else:
            text(plain(paragraph),9.7)
            y -= .006
    if y < .055:
        raise ValueError(f"The English advisor summary exceeds one page (bottom position {y:.3f}).")
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("xb") as stream:
        fig.savefig(stream,format="pdf",metadata={"Title":"When does Verification placement matter?"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    a = parser.parse_args()
    render(a.source,a.out)


if __name__=="__main__":
    main()
