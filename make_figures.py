"""Reproduce the three numerical figures used in the manuscript.

The public entry point is :func:`make_figures`.  It reads the compact,
post-processed arrays in ``data/figure_data.npz`` and writes publication-ready
PDFs without rerunning the original tensor-network or Monte Carlo simulations.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.ticker import FormatStrFormatter


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = ROOT / "data" / "figure_data.npz"
DEFAULT_OUTPUT_DIR = ROOT / "figures"

COLORS = {
    "blue": "#1f77b4",
    "orange": "#ff7f0e",
    "green": "#2ca02c",
    "red": "#d62728",
    "purple": "#9467bd",
    "brown": "#8c564b",
    "pink": "#e377c2",
    "gray": "#7f7f7f",
}


def _set_plot_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Latin Modern Roman", "Computer Modern Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.linewidth": 1.2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "legend.fontsize": 8,
        }
    )


def _draw_break_marks(left: plt.Axes, right: plt.Axes) -> None:
    left.spines["right"].set_visible(False)
    right.spines["left"].set_visible(False)
    left.tick_params(labelright=False)
    right.tick_params(labelleft=False)

    size = 0.015
    kwargs = {"color": "black", "clip_on": False, "linewidth": 1.2}
    left.plot(
        (1 - size, 1 + size),
        (-size, +size),
        transform=left.transAxes,
        **kwargs,
    )
    left.plot(
        (1 - size, 1 + size),
        (1 - size, 1 + size),
        transform=left.transAxes,
        **kwargs,
    )
    right.plot(
        (-size, +size),
        (-size, +size),
        transform=right.transAxes,
        **kwargs,
    )
    right.plot(
        (-size, +size),
        (1 - size, 1 + size),
        transform=right.transAxes,
        **kwargs,
    )


def _add_broken_axis_plot(
    figure: plt.Figure,
    slot,
    *,
    p: np.ndarray,
    radii: np.ndarray,
    means: np.ndarray,
    sems: np.ndarray,
    title: str,
    ylabel: str,
    ylim: tuple[float, float],
    legend: bool,
    panel_label: str,
) -> tuple[plt.Axes, plt.Axes]:
    subgrid = GridSpecFromSubplotSpec(
        1,
        2,
        subplot_spec=slot,
        width_ratios=(8, 1),
        wspace=0.05,
    )
    left = figure.add_subplot(subgrid[0, 0])
    right = figure.add_subplot(subgrid[0, 1], sharey=left)
    marker_styles = ("o", "s", "D", "^")

    for index, (radius, marker) in enumerate(zip(radii, marker_styles)):
        left_mask = p <= 0.2
        right_mask = p > 0.2
        style = {
            "color": list(COLORS.values())[index],
            "marker": marker,
            "markersize": 2.8,
            "linewidth": 1.15,
            "capsize": 1.5,
        }
        left.errorbar(
            p[left_mask],
            means[index, left_mask],
            yerr=sems[index, left_mask],
            label=rf"$r={radius}$",
            **style,
        )
        right.errorbar(
            p[right_mask],
            means[index, right_mask],
            yerr=sems[index, right_mask],
            **style,
        )

    left.set_xlim(0.0, 0.2)
    right.set_xlim(0.2, 0.5)
    left.set_ylim(*ylim)
    left.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20])
    right.set_xticks([0.50])
    formatter = FormatStrFormatter("%.2f")
    left.xaxis.set_major_formatter(formatter)
    right.xaxis.set_major_formatter(formatter)
    left.grid(True, color="#b0b0b0", linewidth=0.45)
    right.grid(True, color="#b0b0b0", linewidth=0.45)
    left.set_title(title, pad=4)
    left.set_xlabel(r"error rate $p$")
    left.set_ylabel(ylabel, rotation=0)
    left.yaxis.set_label_coords(-0.12, 0.88)
    _draw_break_marks(left, right)

    if legend:
        left.legend(
            loc="lower right",
            frameon=True,
            framealpha=1.0,
            borderpad=0.5,
            handlelength=2.1,
        )
    left.text(
        -0.25,
        1.06,
        panel_label,
        transform=left.transAxes,
        fontsize=12,
        ha="left",
        va="bottom",
    )
    return left, right


def _nearest_p_index(p: np.ndarray, target: float) -> int:
    index = int(np.argmin(np.abs(p - target)))
    if not np.isclose(p[index], target):
        raise ValueError(f"Required p={target} is absent from the prepared data")
    return index


def _add_decay_panels(
    figure: plt.Figure,
    slot,
    *,
    p: np.ndarray,
    radii: np.ndarray,
    p0_mean: np.ndarray,
    m1_mean: np.ndarray,
    low_probabilities: tuple[float, ...],
    high_probabilities: tuple[float, ...],
    subtract_m1_plateau: bool,
    panel_label: str,
) -> None:
    subgrid = GridSpecFromSubplotSpec(
        2,
        2,
        subplot_spec=slot,
        wspace=0.17,
        hspace=0.18,
    )
    axes = np.array(
        [
            [figure.add_subplot(subgrid[0, 0]), figure.add_subplot(subgrid[0, 1])],
            [figure.add_subplot(subgrid[1, 0]), figure.add_subplot(subgrid[1, 1])],
        ]
    )
    low_colors = [
        COLORS["blue"],
        COLORS["orange"],
        COLORS["green"],
        COLORS["red"],
    ]
    high_colors = [
        COLORS["purple"],
        COLORS["brown"],
        COLORS["pink"],
        COLORS["gray"],
    ]

    for probability, color in zip(low_probabilities, low_colors):
        p_index = _nearest_p_index(p, probability)
        axes[0, 0].plot(
            radii,
            p0_mean[:, p_index],
            "o-",
            color=color,
            linewidth=1.2,
            markersize=3.3,
            label=rf"$p={probability:.2f}$",
        )
        axes[0, 1].plot(
            radii,
            m1_mean[:, p_index],
            "o-",
            color=color,
            linewidth=1.2,
            markersize=3.3,
            label=rf"$p={probability:.2f}$",
        )

    for probability, color in zip(high_probabilities, high_colors):
        p_index = _nearest_p_index(p, probability)
        axes[1, 0].plot(
            radii,
            p0_mean[:, p_index],
            "o-",
            color=color,
            linewidth=1.2,
            markersize=3.3,
            label=rf"$p={probability:.2f}$",
        )
        m1_values = m1_mean[:, p_index] - (1.0 if subtract_m1_plateau else 0.0)
        axes[1, 1].plot(
            radii,
            m1_values,
            "o-",
            color=color,
            linewidth=1.2,
            markersize=3.3,
            label=rf"$p={probability:.2f}$",
        )

    for row in range(2):
        for column in range(2):
            axis = axes[row, column]
            axis.set_yscale("log")
            axis.grid(True, which="both", color="#b0b0b0", linewidth=0.4)
            axis.set_xticks(radii)
            axis.tick_params(axis="x", labelsize=7)
            if row == 0:
                axis.tick_params(labelbottom=False)
            else:
                axis.set_xlabel(r"$r$")
            if column == 1:
                axis.tick_params(labelleft=False)

    axes[0, 0].set_title(r"Violation of $\mathbf{P0}$", fontsize=9.5, pad=3)
    axes[0, 1].set_title(r"Violation of $\mathbf{M1}$", fontsize=9.5, pad=3)
    axes[0, 0].text(
        0.19,
        0.14,
        r"$\delta_0$",
        transform=axes[0, 0].transAxes,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )
    axes[0, 1].text(
        0.19,
        0.14,
        r"$\delta_1$",
        transform=axes[0, 1].transAxes,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )
    axes[1, 0].text(
        0.19,
        0.14,
        r"$\delta_0$",
        transform=axes[1, 0].transAxes,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )
    bottom_right_label = r"$\delta_1-1$" if subtract_m1_plateau else r"$\delta_1$"
    axes[1, 1].text(
        0.19,
        0.14,
        bottom_right_label,
        transform=axes[1, 1].transAxes,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )
    axes[0, 1].legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        handlelength=2.0,
    )
    axes[1, 1].legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        handlelength=2.0,
    )
    axes[0, 0].text(
        -0.36,
        1.15,
        panel_label,
        transform=axes[0, 0].transAxes,
        fontsize=12,
        ha="left",
        va="bottom",
    )


def _draw_lattice(
    axis: plt.Axes,
    *,
    background: str,
    grid_color: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    axis.set_facecolor(background)
    for x in np.arange(np.floor(xlim[0]), np.ceil(xlim[1]) + 1):
        axis.plot([x, x], [ylim[0], ylim[1]], color=grid_color, linewidth=0.45, zorder=0)
    for y in np.arange(np.floor(ylim[0]), np.ceil(ylim[1]) + 1):
        axis.plot([xlim[0], xlim[1]], [y, y], color=grid_color, linewidth=0.45, zorder=0)
    axis.set_xlim(*xlim)
    axis.set_ylim(*ylim)
    axis.set_aspect("equal")
    axis.set_axis_off()


def _draw_boundary_partition(axis: plt.Axes) -> None:
    axis.add_patch(
        patches.Rectangle((0, 5.4), 12, 6.6, facecolor="#e5e5e5", edgecolor="none")
    )
    axis.add_patch(
        patches.Rectangle((0, 0), 12, 5.4, facecolor="#fff6d9", edgecolor="none")
    )
    for x in np.arange(0, 13):
        axis.plot([x, x], [0, 12], color="#b8b8b8", linewidth=0.42, zorder=0)
        axis.plot([x, x], [0, 5.4], color="#ff7f0e", linewidth=0.42, zorder=1)
    for y in np.arange(0, 13):
        color = "#ff7f0e" if y <= 5 else "#b8b8b8"
        axis.plot([0, 12], [y, y], color=color, linewidth=0.42, zorder=1)

    axis.add_patch(patches.Rectangle((2.2, 1.8), 7.8, 8.2, fill=False, linewidth=1.05))
    axis.add_patch(patches.Rectangle((4.5, 1.8), 2.8, 6.6, fill=False, linewidth=1.05))
    axis.add_patch(patches.Rectangle((4.5, 7.5), 2.8, 2.5, fill=False, linewidth=1.05))
    axis.plot([4.5, 7.3], [5.4, 5.4], color="black", linewidth=1.05)

    labels = {
        "A": (9.05, 4.7),
        "B": (8.0, 4.7),
        "C": (5.9, 4.7),
        "D": (5.9, 8.5),
    }
    for label, position in labels.items():
        axis.text(*position, rf"${label}$", fontsize=18, ha="center", va="center")

    arrow = {"arrowstyle": "<->", "color": "#0057b8", "linewidth": 1.0}
    axis.annotate("", xy=(2.0, 10.8), xytext=(4.45, 10.8), arrowprops=arrow)
    axis.annotate("", xy=(4.5, 10.8), xytext=(7.3, 10.8), arrowprops=arrow)
    axis.annotate("", xy=(7.35, 10.8), xytext=(10.0, 10.8), arrowprops=arrow)
    axis.text(3.2, 11.15, r"$r$", fontsize=13)
    axis.text(5.45, 11.15, r"$r+1$", fontsize=13)
    axis.text(8.45, 11.15, r"$r$", fontsize=13)
    axis.annotate("", xy=(1.2, 1.8), xytext=(1.2, 10.0), arrowprops=arrow)
    axis.text(0.55, 6.0, r"$2r$", fontsize=12, rotation=90, va="center")
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 12)
    axis.set_aspect("equal")
    axis.set_axis_off()
    axis.text(
        -0.13,
        1.05,
        "(a)",
        transform=axis.transAxes,
        fontsize=12,
        ha="left",
        va="bottom",
    )


def _draw_uniform_partition(axis: plt.Axes) -> None:
    _draw_lattice(
        axis,
        background="#fff6d9",
        grid_color="#ff7f0e",
        xlim=(0, 13),
        ylim=(0, 13),
    )
    axis.add_patch(patches.Rectangle((2.6, 2.0), 8.0, 8.0, fill=False, linewidth=1.15))
    axis.add_patch(patches.Rectangle((5.0, 4.0), 3.2, 3.2, fill=False, linewidth=1.15))
    axis.plot([8.2, 10.6], [7.2, 7.2], color="black", linewidth=1.15)
    axis.plot([8.2, 8.2], [4.0, 7.2], color="black", linewidth=1.15)

    axis.text(3.7, 5.5, r"$A$", fontsize=19, ha="center")
    axis.text(5.9, 5.5, r"$B$", fontsize=19, ha="center")
    axis.text(7.6, 5.5, r"$C$", fontsize=19, ha="center")
    axis.text(9.4, 5.5, r"$D$", fontsize=19, ha="center")

    arrow = {"arrowstyle": "<->", "color": "#0057b8", "linewidth": 1.0}
    axis.annotate("", xy=(2.6, 11.7), xytext=(5.0, 11.7), arrowprops=arrow)
    axis.annotate("", xy=(5.0, 11.7), xytext=(7.4, 11.7), arrowprops=arrow)
    axis.annotate("", xy=(7.4, 11.7), xytext=(8.2, 11.7), arrowprops=arrow)
    axis.annotate("", xy=(8.2, 11.7), xytext=(10.6, 11.7), arrowprops=arrow)
    axis.text(3.7, 12.1, r"$r$", fontsize=13)
    axis.text(5.9, 12.1, r"$r$", fontsize=13)
    axis.text(7.8, 12.1, r"$r+1$", fontsize=11, ha="center")
    axis.text(9.5, 12.1, r"$r$", fontsize=13, ha="center")
    axis.text(
        -0.13,
        1.05,
        "(a)",
        transform=axis.transAxes,
        fontsize=12,
        ha="left",
        va="bottom",
    )


def _save_composite(
    output_path: Path,
    *,
    schematic: Callable[[plt.Axes], None],
    p: np.ndarray,
    radii: np.ndarray,
    p0_mean: np.ndarray,
    p0_sem: np.ndarray,
    m1_mean: np.ndarray,
    m1_sem: np.ndarray,
    p0_ylim: tuple[float, float],
    m1_ylim: tuple[float, float],
    low_probabilities: tuple[float, ...],
    high_probabilities: tuple[float, ...],
    subtract_m1_plateau: bool,
    figsize: tuple[float, float],
) -> None:
    figure = plt.figure(figsize=figsize, layout="constrained")
    outer = figure.add_gridspec(
        1,
        4,
        width_ratios=(1.12, 1.0, 1.0, 1.33),
        wspace=0.18,
    )
    schematic_axis = figure.add_subplot(outer[0, 0])
    schematic(schematic_axis)
    _add_broken_axis_plot(
        figure,
        outer[0, 1],
        p=p,
        radii=radii,
        means=p0_mean,
        sems=p0_sem,
        title=r"Violation of $\mathbf{P0}$",
        ylabel=r"$\delta_0$",
        ylim=p0_ylim,
        legend=False,
        panel_label="(b)",
    )
    _add_broken_axis_plot(
        figure,
        outer[0, 2],
        p=p,
        radii=radii,
        means=m1_mean,
        sems=m1_sem,
        title=r"Violation of $\mathbf{M1}$",
        ylabel=r"$\delta_1$",
        ylim=m1_ylim,
        legend=True,
        panel_label="(c)",
    )
    _add_decay_panels(
        figure,
        outer[0, 3],
        p=p,
        radii=radii,
        p0_mean=p0_mean,
        m1_mean=m1_mean,
        low_probabilities=low_probabilities,
        high_probabilities=high_probabilities,
        subtract_m1_plateau=subtract_m1_plateau,
        panel_label="(d)",
    )
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def _save_fragile_figure(output_path: Path, data: np.lib.npyio.NpzFile) -> None:
    p = data["fragile_p"]
    radii = data["fragile_r"]
    curves = data["fragile_M1_renyi2"]
    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=(4.12, 3.12),
        sharey=True,
        gridspec_kw={"width_ratios": (1, 4), "wspace": 0.05},
        layout="constrained",
    )
    left_mask = p <= 0.39
    right_mask = p > 0.39
    for radius, curve in zip(radii, curves):
        left.plot(p[left_mask], curve[left_mask], "o-", markersize=3.4, linewidth=1.2)
        right.plot(
            p[right_mask],
            curve[right_mask],
            "o-",
            markersize=3.4,
            linewidth=1.2,
            label=rf"$r={radius}$",
        )

    left.set_xlim(0.0, 0.39)
    right.set_xlim(0.39, 0.50)
    left.set_ylim(0.0, 1.0)
    left.set_xticks([0.25])
    right.set_xticks([0.40, 0.45, 0.50])
    left.set_ylabel(r"(Rényi-2) $\mathbf{M1}$ violation")
    right.set_xlabel(r"$p$")
    left.grid(True, color="#b0b0b0", linewidth=0.5)
    right.grid(True, color="#b0b0b0", linewidth=0.5)
    _draw_break_marks(left, right)
    right.legend(
        loc="upper left",
        bbox_to_anchor=(0.16, 0.98),
        frameon=True,
        framealpha=1.0,
    )
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def make_figures(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    data_path: str | Path = DEFAULT_DATA_PATH,
) -> list[Path]:
    """Generate all three manuscript figures from the prepared arrays.

    Parameters
    ----------
    output_dir:
        Directory in which the PDF files are written.
    data_path:
        Path to the compact ``.npz`` file distributed with this repository.

    Returns
    -------
    list[pathlib.Path]
        Paths to the generated PDFs, in boundary, uniform, fragile order.
    """

    _set_plot_style()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = Path(data_path)

    outputs = [
        output_dir / "final_figure.pdf",
        output_dir / "uniform_final_v3.pdf",
        output_dir / "M1violation_fragile.pdf",
    ]

    with np.load(data_path) as data:
        _save_composite(
            outputs[0],
            schematic=_draw_boundary_partition,
            p=data["boundary_p"],
            radii=data["boundary_r"],
            p0_mean=data["boundary_P0_mean"],
            p0_sem=data["boundary_P0_sem"],
            m1_mean=data["boundary_M1_mean"],
            m1_sem=data["boundary_M1_sem"],
            p0_ylim=(0.0, 0.62),
            m1_ylim=(0.0, 1.19),
            low_probabilities=(0.02, 0.03, 0.04, 0.05),
            high_probabilities=(0.15, 0.16, 0.18, 0.20),
            subtract_m1_plateau=True,
            figsize=(11.0, 3.0),
        )

        uniform_p = np.concatenate(([0.0], data["uniform_p"], [0.5]))
        zero_endpoint = np.zeros((len(data["uniform_r"]), 1))
        uniform_p0 = np.concatenate(
            (zero_endpoint, data["uniform_P0_mean"], zero_endpoint), axis=1
        )
        uniform_p0_sem = np.concatenate(
            (zero_endpoint, data["uniform_P0_sem"], zero_endpoint), axis=1
        )
        uniform_m1 = np.concatenate(
            (zero_endpoint, data["uniform_M1_mean"], zero_endpoint), axis=1
        )
        uniform_m1_sem = np.concatenate(
            (zero_endpoint, data["uniform_M1_sem"], zero_endpoint), axis=1
        )
        _save_composite(
            outputs[1],
            schematic=_draw_uniform_partition,
            p=uniform_p,
            radii=data["uniform_r"],
            p0_mean=uniform_p0,
            p0_sem=uniform_p0_sem,
            m1_mean=uniform_m1,
            m1_sem=uniform_m1_sem,
            p0_ylim=(0.0, 0.49),
            m1_ylim=(0.0, 0.49),
            low_probabilities=(0.02, 0.03, 0.04, 0.05),
            high_probabilities=(0.14, 0.15, 0.16, 0.18),
            subtract_m1_plateau=False,
            figsize=(11.0, 3.1),
        )
        _save_fragile_figure(outputs[2], data)

    return outputs


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the three manuscript figures from prepared data."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Prepared NPZ data file (default: {DEFAULT_DATA_PATH})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = _parse_args()
    for generated_path in make_figures(arguments.output_dir, arguments.data):
        print(generated_path)
