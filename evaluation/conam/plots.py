"""Optional vector redraws of the quantitative figures from recomputed values."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

INK, BLUE, TEAL, RUST = "#152f49", "#215bad", "#007467", "#a54526"


def layer_chart(data: dict) -> Figure:
    fig = Figure(figsize=(9, 2.6), layout="constrained")
    story, swaps = fig.subplots(1, 2, width_ratios=[1, 1.35])
    story.set_title("(a) Where is Sandra?")
    swaps.set_title("(b) Answer switches by swapped layer group")

    def grid(ax, values, cols, rows, colors):
        ax.axis("off")
        table = ax.table(
            cellText=values,
            colLabels=cols,
            rowLabels=rows,
            cellColours=colors,
            cellLoc="center",
            bbox=[0.21, 0.1, 0.78, 0.84],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        for cell in table.get_celld().values():
            cell.set_edgecolor("white")
            if cell.get_facecolor() == mpl.colors.to_rgba(TEAL):
                cell.get_text().set_color("white")

    a, b, c, d = data["Sandra"]
    grid(
        story,
        [[a, b], [c, d]],
        ["Story A", "Story B"],
        ["Before", "After"],
        [["#e2edfb", "#d5f3ec"], ["#d5f3ec", "#e2edfb"]],
    )
    vals = [data["Ruler"], data["Babilong"]]
    colors = [[TEAL if cell.split("/")[0] != "0" else "#e7eff8" for cell in row] for row in vals]
    grid(swaps, vals, ["1–7", "8–14", "15–21", "22–28"], ["RULER", "QA1"], colors)
    return fig


def address_chart(data: dict) -> Figure:
    fig = Figure(figsize=(12, 4.08), layout="constrained")
    gap, bars, facts = fig.subplots(1, 3)
    points = data["points"]
    for ax, title, xlabel in zip(
        (gap, bars, facts),
        ("(a) Key–value distance", "(b) Limited to 12 tokens", "(c) Competing facts"),
        ("Tokens between key and value", "Restricted side", "Facts per passage"),
        strict=True,
    ):
        ax.set(xlabel=xlabel, ylim=(0, 106), yticks=[0, 25, 50, 75, 100])
        ax.set_title(title, pad=29)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dae4ef")
        ax.spines[["top", "right", "left"]].set_visible(False)
    gap.set_ylabel("Exact retrieval (%)")
    gaps = [8, 16, 22, 34, 52]
    for width, marker, color, style in (
        ("12", "o", BLUE, "-"),
        ("32", "D", RUST, ":"),
        ("64", "s", "#804c9b", "--"),
        ("12+64", "^", TEAL, "-"),
    ):
        gap.plot(
            gaps,
            [points[f"a/{width}/{n}"][2] for n in gaps],
            marker=marker,
            color=color,
            linestyle=style,
            label=width,
            markerfacecolor="white" if width == "12" else color,
        )
    gap.set_xticks(gaps)
    gap.legend(
        ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False, fontsize=9, columnspacing=1
    )
    for distance, offset, color in ((16, -0.19, "#486e93"), (34, 0.19, "#a9cbe3")):
        rows = np.array(
            [points[f"b/{condition}/{distance}"] for condition in ("wide", "write12", "read12", "both12")]
        )
        y = rows[:, 2]
        bars.bar(
            np.arange(4) + offset,
            y,
            width=0.36,
            label=f"{distance}-token gap",
            color=color,
            yerr=[y - rows[:, 3], rows[:, 4] - y],
            error_kw={"capsize": 3, "ecolor": INK, "elinewidth": 1.1},
        )
    bars.set_xticks(range(4), ["Neither", "Write", "Read", "Both"])
    bars.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False, fontsize=9)
    for width, marker, color in (("12", "o", BLUE), ("12+64", "^", TEAL)):
        counts = [1, 4, 8]
        rows = [points[f"c/{width}/{n}"] for n in counts]
        facts.plot(
            counts, [r[2] for r in rows], marker=marker, color=color, label=f"{width} tokens", clip_on=False
        )
        for n, (right, total, y, *_) in zip(counts, rows, strict=True):
            if n == 1 and width == "12":
                continue
            facts.annotate(
                f"{right}/{total}",
                (n, y),
                xytext=(35 if n == 1 else (10 if n == 4 else -8), -19 if y > 75 else 12),
                textcoords="offset points",
                ha="center",
                color=color,
            )
    facts.set_xticks(counts)
    facts.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, fontsize=9)
    return fig


def strength_chart(data: dict) -> Figure:
    fig = Figure(figsize=(12, 3.9), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=(1.15, 1))
    axes = left.subplots(1, 4, sharey=True)
    left.suptitle("(a) Write strength on the first token of tight-trailer", fontsize=11, weight="bold")
    cmap = LinearSegmentedColormap.from_list(
        "strength",
        [(0, "#e1ebf4"), (2 / 12, "#9bc7df"), (4 / 12, "#599ec6"), (8 / 12, "#216396"), (1, "#0f3057")],
    )
    for ax, arm, label in zip(
        axes,
        ("original", "native", "mass", "profile"),
        ("Original", "Rephrased", "Match total", "Average"),
        strict=True,
    ):
        image = ax.imshow(data["eta"][arm], vmin=0, vmax=12, cmap=cmap, interpolation="nearest")
        ax.set(
            title=label, xticks=range(4), xticklabels=range(1, 5), yticks=range(7), yticklabels=range(15, 22)
        )
        ax.set_xlabel(f"Total {data['totals_eta'][arm]}\n{data['predictions'][arm]}", fontsize=9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Layer")
    left.colorbar(
        image, ax=axes, location="bottom", shrink=0.65, aspect=36, label="Write strength across heads 1–4"
    )
    bars = right.subplots()
    bars.set_title("(b) Exact matches across 128 questions")
    names = [
        "Original",
        "Rephrased",
        "Match total",
        "Layer totals",
        "Head totals",
        "First token, layers 15–21",
        "Redistribute",
        "Average",
    ]
    for i, arm in enumerate(("original", "native", "mass", "layer", "head", "first", "down", "profile")):
        n = data["correct"][arm]
        bars.barh(
            i, n, color=[BLUE, RUST, RUST, "#67829b", "#67829b", "#67829b", "#67829b", TEAL][i], height=0.59
        )
        bars.text(n + 3, i, f"{n}  ({data['percent'][arm]}%)", va="center", fontsize=9)
    bars.set(yticks=range(len(names)), yticklabels=names, xlim=(0, 170), xticks=[])
    bars.invert_yaxis()
    bars.spines[:].set_visible(False)
    bars.tick_params(length=0)
    return fig


def render(figures: dict, output: Path) -> None:
    with mpl.rc_context(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "pdf.fonttype": 42,
        }
    ):
        for key, chart in (
            ("transplant", layer_chart),
            ("addressing", address_chart),
            ("strengths", strength_chart),
        ):
            fig = chart(figures[key])
            fig.savefig(output / f"{key}.pdf")
            fig.savefig(output / f"{key}.png", dpi=145)
