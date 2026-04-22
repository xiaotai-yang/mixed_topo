from __future__ import annotations

from copy import deepcopy
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pypdf import PageObject, PdfReader, PdfWriter, Transformation


ROOT = Path(__file__).resolve().parent.parent
BULK_PATH = ROOT / "figures" / "final" / "bulk_partition.pdf"
ANALYSIS_PATH = ROOT / "TNR_uniform_scan" / "analysis_bulk_cmi_vs_p.pdf"
OUTPUT_PATH = ROOT / "figures" / "final" / "final_figure.pdf"

# Crop boxes in PDF points, inferred from rendered page content bounds.
BULK_CROP = (31.5, 31.5, 564.0, 613.5)
ANALYSIS_CROP = (6.5, 7.0, 803.0, 303.5)


def cropped_page(path: Path, crop: tuple[float, float, float, float]):
    reader = PdfReader(str(path))
    page = deepcopy(reader.pages[0])
    left, bottom, right, top = crop
    page.cropbox.lower_left = (left, bottom)
    page.cropbox.upper_right = (right, top)
    page.mediabox.lower_left = (left, bottom)
    page.mediabox.upper_right = (right, top)
    return page


def make_overlay(
    width: float,
    height: float,
    labels: list[tuple[str, float, float]],
    *,
    transparent: bool,
) -> PageObject:
    fig = plt.figure(figsize=(width / 72.0, height / 72.0), dpi=72)
    if transparent:
        fig.patch.set_alpha(0)
    else:
        fig.patch.set_alpha(1)
        fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()

    for text, x, y in labels:
        fig.text(
            x / width,
            y / height,
            text,
            fontsize=16,
            family="serif",
            ha="left",
            va="bottom",
        )

    buf = BytesIO()
    fig.savefig(buf, format="pdf", transparent=transparent)
    plt.close(fig)
    buf.seek(0)
    return PdfReader(buf).pages[0]


def main() -> None:
    bulk_page = cropped_page(BULK_PATH, BULK_CROP)
    analysis_page = cropped_page(ANALYSIS_PATH, ANALYSIS_CROP)

    bulk_w = float(bulk_page.cropbox.width)
    bulk_h = float(bulk_page.cropbox.height)
    analysis_w = float(analysis_page.cropbox.width)
    analysis_h = float(analysis_page.cropbox.height)

    target_h = analysis_h
    bulk_scale = target_h / bulk_h
    bulk_scaled_w = bulk_w * bulk_scale

    left_margin = 14.0
    right_margin = 14.0
    top_margin = 24.0
    bottom_margin = 10.0
    gap = 12.0

    page_w = left_margin + bulk_scaled_w + gap + analysis_w + right_margin
    page_h = bottom_margin + target_h + top_margin

    bulk_x = left_margin
    bulk_y = bottom_margin
    analysis_x = bulk_x + bulk_scaled_w + gap
    analysis_y = bottom_margin

    output_page = PageObject.create_blank_page(width=page_w, height=page_h)
    background = make_overlay(page_w, page_h, [], transparent=False)
    output_page.merge_page(background)
    output_page.merge_transformed_page(
        bulk_page,
        Transformation().scale(bulk_scale).translate(bulk_x, bulk_y),
    )
    output_page.merge_transformed_page(
        analysis_page,
        Transformation().translate(analysis_x, analysis_y),
    )

    label_y = page_h - 30.0
    labels = [
        ("(a)", 6.0, label_y),
        ("(b)", analysis_x + 6.0, label_y),
        ("(c)", analysis_x + 0.28 * analysis_w, label_y),
        ("(d)", analysis_x + 0.52 * analysis_w, label_y),
    ]
    overlay = make_overlay(page_w, page_h, labels, transparent=True)
    output_page.merge_page(overlay)

    writer = PdfWriter()
    writer.add_page(output_page)
    with OUTPUT_PATH.open("wb") as f:
        writer.write(f)


if __name__ == "__main__":
    main()
