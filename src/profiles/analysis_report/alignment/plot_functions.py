"""Compose editable SVGs at their final physical sizes."""

from dataclasses import dataclass
from io import StringIO
import re

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np

from ..sequencing_statistics.coverage_fit import (
    count_bin_probabilities,
    covered_depth_density_curve,
    covered_depth_window_density_curve,
)
from ..sequencing_statistics.original_plot_fit import original_law


STYLE = {
    "font.family": ["sans-serif", "DejaVu Sans"],
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.monospace": ["Consolas", "Liberation Mono", "DejaVu Sans Mono"],
    "font.size": 6,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "axes.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "legend.fontsize": 6,
    "legend.frameon": False,
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
    "svg.hashsalt": "DNATerra",
}
BASES = "ATCG"
EVENTS = ("substitution", "insertion", "deletion")
EVENT_LABELS = ("Substitution", "Insertion", "Deletion")
IDS_COLORS = ("black", "#2070b5", "#E68036", "#2E9128")
IDS_STYLES = ("-", "--", "-.", ":")
OBSERVED = "#B39DDB"
FITTED = "#6A3D9A"
SPECTRUM = "YlOrRd"
DATA_LEFT_MARGIN = 10
DATA_RIGHT_MARGIN = 2.6
BASE_COLORBAR_TICK_SPACE = 6.5
# Insets for labels within a panel are specified in points.
AXIS_LABEL_PAD = 2
GROUP_TITLE_PAD = 2.5
MODEL_LABELS = {"lognormal": "Lognormal", "nbinom": "Negative binomial"}
FONT_SHORTHAND = re.compile(
    r'(<(?:text|tspan)\b[^>]*?\s)style="font: (?:(\d+) )?'
    r'(\d+(?:\.\d+)?)px ([^;"]+)(?:; ([^"]+))?"'
)


@dataclass(frozen=True)
class Slot:
    """A figure rectangle, measured from the bottom left in millimetres."""

    x: float
    y: float
    width: float
    height: float

    def rect(self, fig):
        width, height = fig.get_size_inches() * 25.4
        return [self.x / width, self.y / height, self.width / width, self.height / height]

    def axes(self, fig, *, left=0, right=0, bottom=0, top=0):
        area = Slot(self.x + left, self.y + bottom,
                    self.width - left - right, self.height - bottom - top)
        return fig.add_axes(area.rect(fig))

    def title(self, fig, label, *, top_offset=0.8, size=8):
        width, height = fig.get_size_inches() * 25.4
        fig.text(self.x / width, (self.y + self.height - top_offset) / height, label,
                 fontsize=size, fontweight="bold", va="top")


@dataclass(frozen=True)
class SamplePlots:
    depth: np.ndarray
    fit: dict
    position: tuple | None
    position_observed: np.ndarray | None
    base: tuple | None
    context: tuple | None
    reference_count: int


def new_figure(width, height):
    return plt.figure(figsize=(width / 25.4, height / 25.4), facecolor="white")


def expand_font_style(match):
    tag, weight, size, family, properties = match.groups()
    family = family.replace("'", "")
    style = f' style="{properties}"' if properties else ""
    return (f'{tag}font-size="{size}" font-family="{family}" '
            f'font-weight="{weight or "400"}"{style}')


def save_svg(fig, output, *, png_dpi=None):
    # Older SVG importers support font attributes more consistently than CSS shorthand.
    try:
        with StringIO() as buffer:
            fig.savefig(buffer, format="svg", facecolor="white", bbox_inches=None,
                        metadata={"Date": None})
            output.write_text(FONT_SHORTHAND.sub(expand_font_style, buffer.getvalue()),
                              encoding="utf-8")
        if png_dpi is not None:
            fig.savefig(output.with_suffix(".png"), dpi=png_dpi,
                        facecolor="white", bbox_inches=None)
    finally:
        plt.close(fig)


def nice_ticks(axis, maximum=4, *, integer=False):
    axis.set_major_locator(ticker.MaxNLocator(maximum, integer=integer, min_n_ticks=2))
    axis.set_major_formatter(ticker.EngFormatter(sep="", places=None))


def numeric_axes(ax, compact):
    nice_ticks(ax.xaxis, 3 if compact else 5, integer=True)
    nice_ticks(ax.yaxis, 3 if compact else 4)


def model_label(name):
    return MODEL_LABELS.get(name, name.capitalize())


def group_title(ax, title, *, x=0.5):
    ax.annotate(title, (x, 1), xycoords="axes fraction",
                xytext=(0, GROUP_TITLE_PAD), textcoords="offset points",
                ha="center", va="bottom", size=mpl.rcParams["axes.titlesize"])


def profile_legend(ax, *, ncol, **kwargs):
    offset = mpl.transforms.ScaledTranslation(0, 2 / 72, ax.figure.dpi_scale_trans)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), bbox_transform=ax.transAxes + offset,
              ncol=ncol, handlelength=1.4, handletextpad=0.35, columnspacing=0.65,
              borderaxespad=0, **kwargs)


def add_profile_axes(fig, slot):
    ax = slot.axes(fig, left=DATA_LEFT_MARGIN, right=DATA_RIGHT_MARGIN,
                   bottom=6.5, top=4.5)
    for tip, tail in (((1, 0), (-5, 0)), ((0, 1), (0, -5))):
        arrow = ax.annotate(
            "", xy=tip, xycoords="axes fraction", xytext=tail, textcoords="offset points",
            arrowprops={
                "arrowstyle": "->", "mutation_scale": 7,
                "color": mpl.rcParams["axes.edgecolor"], "lw": mpl.rcParams["axes.linewidth"],
                "shrinkA": 0, "shrinkB": 0,
            },
            annotation_clip=False,
        )
        arrow.arrow_patch.set_clip_on(False)
    return ax


def draw_depth(fig, slot, sample):
    ax = add_profile_axes(fig, slot)
    ax.set_xlabel("Read count per covered reference strand", labelpad=AXIS_LABEL_PAD)
    ax.set_ylabel("Probability density", labelpad=AXIS_LABEL_PAD)
    numeric_axes(ax, False)
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:.3g}"))

    positive = sample.depth[sample.depth > 0]
    if not positive.size:
        ax.set_xlim(0.5, 1.5)
        ax.text(0.5, 0.5, "No covered reference strands", transform=ax.transAxes,
                ha="center", va="center")
        return

    name = sample.fit["selected_model"]
    discrete = name in {"poisson", "nbinom", "uniform"}
    high = int(positive.max())
    bin_count = min(high, 4096 if discrete else 50)
    edges = np.rint(np.linspace(1, high + 1, bin_count + 1)).astype(np.int64)
    frequency, _ = np.histogram(positive, bins=edges)
    widths = np.diff(edges)
    observed = ax.bar(edges[:-1], frequency / (positive.size * widths),
                      width=widths, align="edge", color=OBSERVED, alpha=0.4,
                      edgecolor="white", linewidth=0.35, label="Observed")

    handles = [observed]
    if name is not None:
        parameters = sample.fit["covered_depth_fit"]["models"][name]["parameters"]
        label = f"{model_label(name)} fit"
        if discrete:
            density = count_bin_probabilities(name, parameters, edges) / widths
            handles.append(ax.stairs(density, edges, baseline=None, color=FITTED,
                                     linewidth=0.8, label=f"{label} (binned)"))
        else:
            curve = covered_depth_density_curve(name, parameters, edges[0], edges[-1])
            if curve is None:
                curve = covered_depth_window_density_curve(name, parameters, edges)
                label += " (bin average)"
            handles.extend(ax.plot(*curve, color=FITTED, linewidth=0.8, label=label))
    profile_legend(ax, ncol=2, handles=handles)
    right = ax.get_xlim()[1]
    ticks = ax.xaxis.get_major_locator().tick_values(0, right)
    ax.xaxis.set_major_locator(ticker.FixedLocator(ticks[(ticks >= 0) & (ticks <= right)]))
    ax.set_xlim(-0.05 * right, right)
    ax.set_ylim(bottom=0)


def draw_position(fig, slot, sample):
    ax = add_profile_axes(fig, slot)
    positions = np.arange(1, sample.position_observed.size + 1)
    covered = sample.position_observed
    rates = 1000 * np.asarray((np.sum(sample.position, axis=0), *sample.position))
    for index, (values, label, color, line_style) in enumerate(
        zip(rates, ("Total", *EVENT_LABELS), IDS_COLORS, IDS_STYLES, strict=True)
    ):
        ax.plot(positions, np.where(covered, values, np.nan), color=color,
                linestyle=line_style, linewidth=1 if index == 0 else 0.8, label=label)
    if positions.size:
        ax.set_xlim(0.5, positions[-1] + 0.5)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Reference sequence position", labelpad=AXIS_LABEL_PAD)
    ax.set_ylabel("Error rate (10⁻³ nt⁻¹)", labelpad=AXIS_LABEL_PAD)
    numeric_axes(ax, False)
    profile_legend(ax, ncol=4)


def colorbar(fig, bounds, image, *, empty=False, max_intervals=3):
    scale = fig.colorbar(image, cax=bounds.axes(fig))
    scale.locator = (ticker.FixedLocator([0]) if empty else
                     ticker.MaxNLocator(max_intervals, integer=True))
    scale.formatter = ticker.EngFormatter(sep="")
    scale.update_ticks()
    scale.ax.tick_params(pad=1.2, length=1.5)
    scale.outline.set_linewidth(0.5)


def box_matrix(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)


def draw_matrix(ax, counts, maximum, *, square=False):
    rows, columns = counts.shape
    artist = ax.pcolormesh(np.arange(columns + 1) - 0.5, np.arange(rows + 1) - 0.5,
                          counts, cmap=SPECTRUM, vmin=0, vmax=maximum,
                          shading="flat", antialiased=False)
    ax.invert_yaxis()
    if square:
        ax.set_aspect("equal")
    return artist


def draw_base(fig, slot, sample):
    blocks = (
        sample.base[0],
        np.asarray(sample.base[1]).reshape(-1, 1),
        np.asarray(sample.base[2]).reshape(-1, 1),
    )
    bar_width = 1.7
    bar_gap = 1.4
    scale_width = bar_width + bar_gap + BASE_COLORBAR_TICK_SPACE
    minimum_panel_gap = 7
    available_width = slot.width - DATA_LEFT_MARGIN - DATA_RIGHT_MARGIN - 3 * scale_width
    size = min((available_width - 2 * minimum_panel_gap) / 6,
               (slot.height - 11) / 4, 6.25)
    panel_gap = (available_width - 6 * size) / 2
    left = slot.x + DATA_LEFT_MARGIN
    bottom = slot.y + (slot.height - size * 4) / 2 + 0.5
    for index, (block, title) in enumerate(zip(blocks, EVENT_LABELS, strict=True)):
        width = block.shape[1] * size
        ax = Slot(left, bottom, width, 4 * size).axes(fig)
        max_count = int(block.max())
        image = draw_matrix(ax, block, max(1, max_count), square=True)
        box_matrix(ax)
        group_title(ax, title)
        ax.set_yticks(range(4), list(BASES))
        ax.set_xticks(range(4) if index == 0 else [], list(BASES) if index == 0 else [])
        ax.tick_params(length=1.4)
        if index == 0:
            ax.set_xlabel("Replacement base", labelpad=AXIS_LABEL_PAD)
        ax.set_ylabel(("Replaced base", "Inserted base", "Deleted base")[index],
                      labelpad=AXIS_LABEL_PAD)
        scale_bounds = Slot(left + width + bar_gap, bottom, bar_width, 4 * size)
        colorbar(fig, scale_bounds, image, empty=max_count == 0)
        left += width + scale_width + panel_gap


def context_prefixes():
    return [a + b + c for a in BASES for b in BASES for c in BASES]


def event_labels(index):
    if index == 0:
        return [f"{r}→{b}" for r in BASES for b in BASES]
    if index == 1:
        return [f"{r}→{r}{b}" for r in BASES for b in BASES]
    return [f"{deleted}{following}→{following}"
            for deleted in BASES for following in BASES]


CONTEXT_HORIZONTAL_MARGINS = (11, 12)


def context_matrix_size(width, height, *, bottom, top):
    left, right = CONTEXT_HORIZONTAL_MARGINS
    rows = len(BASES) ** 3
    columns = len(EVENTS) * len(BASES) ** 2
    cell_size = min((width - left - right) / columns,
                    (height - bottom - top) / rows)
    return columns * cell_size, rows * cell_size


def draw_context_detail(fig, slot, sample, *, bottom=7.5, top=5.5, matrix_left=None):
    counts = np.column_stack([values.reshape(64, 16) for values in sample.context])
    left, right = CONTEXT_HORIZONTAL_MARGINS
    matrix_width, matrix_height = context_matrix_size(
        slot.width, slot.height, bottom=bottom, top=top
    )
    width = matrix_width + left + right
    height = matrix_height + bottom + top
    x = slot.x + (slot.width - width) / 2
    if matrix_left is not None:
        x = matrix_left - left
    slot = Slot(x, slot.y + (slot.height - height) / 2, width, height)
    ax = slot.axes(fig, left=left, right=right, bottom=bottom, top=top)
    max_count = int(counts.max())
    image = draw_matrix(ax, counts, max(1, max_count), square=True)
    box_matrix(ax)
    labels = [label for event in range(3) for label in event_labels(event)]
    ax.set_xticks(range(len(labels)), labels, rotation=90, size=5.2, rotation_mode="anchor",
                  fontfamily="monospace", ha="right", va="center")
    ax.set_yticks(range(64), context_prefixes(), size=5.2,
                  fontfamily="monospace", ha="right", va="center")
    ax.tick_params(length=1.4, pad=1.3)
    ax.set_ylabel("Upstream reference triplet", labelpad=AXIS_LABEL_PAD)
    for index, name in enumerate(EVENT_LABELS):
        if index:
            ax.axvline(index * 16 - 0.5, color="black", linewidth=0.45)
        group_title(ax, name, x=(index + 0.5) / len(EVENT_LABELS))
    scale_bounds = Slot(slot.x + slot.width - right + 2.7, slot.y + bottom,
                        2, slot.height - bottom - top)
    colorbar(fig, scale_bounds, image, empty=max_count == 0, max_intervals=5)


def draw_qq(sample, output, *, dpi=None):
    fig = new_figure(148, 132)
    left, bottom, size = 16.5, 12, 31
    column_pitch, row_pitch = 46.5, 41.5
    depths = np.sort(sample.depth[sample.depth > 0])
    diagnostics = sample.fit["positive_depth_diagnostics"]
    models = diagnostics["models"]
    if depths.size:
        indices = np.unique(np.linspace(0, depths.size - 1, min(300, depths.size), dtype=int))
        percentiles = (indices + 1) / (depths.size + 1)
        observed = depths[indices]
    for index, model in enumerate(diagnostics["model_order"]):
        record = models[model]
        row, column = divmod(index, 3)
        slot = Slot(left + column * column_pitch, bottom + (2 - row) * row_pitch,
                    size, size)
        ax = slot.axes(fig)
        group_title(ax, model_label(model))
        if record["status"] == "ok" and depths.size:
            expected = original_law(model, record["parameters"]).ppf(percentiles)
            lower = min(0.0, np.min(observed), np.min(expected))
            upper = max(1.0, np.max(observed), np.max(expected))
            margin = (upper - lower) * 0.04
            span = (lower - margin if lower < 0 else 0, upper + margin)
            ax.plot(span, span, color=FITTED, linestyle="--", linewidth=0.8)
            ax.scatter(expected, observed, s=4, color=OBSERVED, linewidths=0)
            ax.set(xlim=span, ylim=span, aspect="equal")
        else:
            ax.text(0.5, 0.5, "Fit unavailable", transform=ax.transAxes,
                    ha="center", va="center")
        numeric_axes(ax, True)
    width, height = fig.get_size_inches() * 25.4
    label_size = mpl.rcParams["axes.labelsize"]
    fig.text((left + column_pitch + size / 2) / width, 4.5 / height,
             "Fitted quantile", size=label_size, ha="center", va="center")
    fig.text(3.5 / width, (bottom + row_pitch + size / 2) / height,
             "Observed quantile", size=label_size, ha="center", va="center", rotation=90)
    if dpi is None:
        save_svg(fig, output)
    else:
        try:
            fig.savefig(output.with_suffix(".tif"), dpi=dpi, facecolor="white",
                        bbox_inches=None, pil_kwargs={"compression": "tiff_adobe_deflate"})
        finally:
            plt.close(fig)


PANELS = (
    ("read_coverage_depth_count", draw_depth, 89, 42.4),
    ("per_position error rate", draw_position, 89, 42.4),
    ("error_bias", draw_base, 89, 36),
    ("error_bias_kmer", draw_context_detail, 115, 134),
)
# Height, gap below, and panel letter inset from the top, in millimetres.
COLUMN_SECTIONS = (
    (33, 2, 1.3),
    (33, 1.7, 1.3),
    (34, 0.65, 2.15),
    (134, 0, 2.1),
)


def draw_column(sample, output, *, png_dpi=None):
    width, margin = 122, 1.5
    height = 2 * margin + sum(panel_height + gap for panel_height, gap, _ in COLUMN_SECTIONS)
    fig = new_figure(width, height)
    top = height - margin
    profile_x, letter_x = 6.5, 2.5
    matrix_left = profile_x + DATA_LEFT_MARGIN
    context_width = width - 2 * margin
    context_height = COLUMN_SECTIONS[-1][0]
    context_bottom, context_top = 8, 5
    matrix_width, _ = context_matrix_size(
        context_width, context_height, bottom=context_bottom, top=context_top
    )
    # a/b's axes and c's final colorbar all end at the right edge of d's matrix.
    profile_width = DATA_LEFT_MARGIN + matrix_width + DATA_RIGHT_MARGIN
    for letter, (_, draw, _, _), (panel_height, gap, letter_inset) in zip(
        "abcd", PANELS, COLUMN_SECTIONS, strict=True
    ):
        bottom = top - panel_height
        Slot(letter_x, bottom, width - 2 * letter_x, panel_height).title(
            fig, letter, top_offset=letter_inset
        )
        if letter == "d":
            slot = Slot(margin, bottom, context_width, panel_height)
            draw(fig, slot, sample, bottom=context_bottom, top=context_top, matrix_left=matrix_left)
        else:
            panel_width = profile_width
            if letter == "c":
                panel_width += BASE_COLORBAR_TICK_SPACE
            draw(fig, Slot(profile_x, bottom, panel_width, panel_height), sample)
        top = bottom - gap
    save_svg(fig, output, png_dpi=png_dpi)


def draw_panels(sample, sample_id, output, *, dpi=None):
    """Draw the available noise panels and return their SVG paths."""
    paths = []
    with mpl.rc_context(STYLE):
        for name, draw, width, height in PANELS:
            if draw is draw_position and sample.position is None:
                continue
            if draw is draw_base and sample.base is None:
                continue
            if draw is draw_context_detail and sample.context is None:
                continue
            fig = new_figure(width, height)
            # Small coverage densities need room for longer decimal ticks.
            left = 4 if draw is draw_depth else 2
            draw(fig, Slot(left, 2, width - left - 2, height - 4), sample)
            path = output / f"{name}_{sample_id}.svg"
            save_svg(fig, path, png_dpi=dpi)
            paths.append(path)
    return paths


def draw_sample(sample, sample_id, output, *, include_qq=True, dpi=None):
    draw_panels(sample, sample_id, output, dpi=dpi)
    with mpl.rc_context(STYLE):
        if include_qq:
            draw_qq(sample, output / f"qq_plots_{sample_id}.svg", dpi=dpi)
        draw_column(sample, output / f"noise_profiles_column_{sample_id}.svg", png_dpi=dpi)
