from __future__ import annotations

from copy import deepcopy
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pypdf import PdfReader, PdfWriter


ROOT = Path(__file__).resolve().parent
BULK_PATH = ROOT / "bulk_partition.pdf"

# Trim the top legend strip but keep the full diagram.
CROP = (31.5, 31.5, 564.0, 585.0)


def make_overlay(width: float, height: float):
    fig = plt.figure(figsize=(width / 48.0, height / 48.0), dpi=72)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()

    labels = [
        ("A", 0.15, 0.4),
        ("B", 0.315, 0.4),
        ("C", 0.48, 0.4),
        ("D", 0.645, 0.4),
    ]
    for text, x, y in labels:
        fig.text(
            x,
            y,
            text,
            fontsize=30,
            family="sans-serif",
            ha="center",
            va="center",
            color="black",
        )

    buf = BytesIO()
    fig.savefig(buf, format="pdf", transparent=True)
    plt.close(fig)
    buf.seek(0)
    return PdfReader(buf).pages[0]


def main() -> None:
    reader = PdfReader(str(BULK_PATH))
    page = deepcopy(reader.pages[0])
    left, bottom, right, top = CROP
    page.cropbox.lower_left = (left, bottom)
    page.cropbox.upper_right = (right, top)
    page.mediabox.lower_left = (left, bottom)
    page.mediabox.upper_right = (right, top)

    overlay = make_overlay(float(page.cropbox.width), float(page.cropbox.height))
    page.merge_page(overlay)

    writer = PdfWriter()
    writer.add_page(page)
    with BULK_PATH.open("wb") as f:
        writer.write(f)


if __name__ == "__main__":
    main()
