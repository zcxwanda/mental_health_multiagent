#!/usr/bin/env python3
"""Draw the resistant-client workflow as publication-ready vector artwork."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


INK = "#20252B"
MUTED = "#5F6B76"
ARROW = "#66717D"
STAGES = [
    (0.3, 1.0, 3.0, 5.8, "1  Inputs", "#EAF2FB", "#3978B8"),
    (3.55, 1.0, 3.5, 5.8, "2  Resistance control", "#FFF3DD", "#C47A13"),
    (7.3, 1.0, 3.5, 5.8, "3  Assessment dialogue", "#E9F7F2", "#218B72"),
    (11.05, 1.0, 4.25, 5.8, "4  Diagnosis and outputs", "#F4ECFA", "#8154A8"),
]


def box(ax, x, y, w, h, title, subtitle="", edge="#66717D", fill="#FFFFFF"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.025,rounding_size=0.06",
        linewidth=1.15, edgecolor=edge, facecolor=fill,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * (0.61 if subtitle else 0.5), title,
            ha="center", va="center", fontsize=9.2, color=INK, fontweight="semibold")
    if subtitle:
        ax.text(x + w / 2, y + h * 0.30, subtitle,
                ha="center", va="center", fontsize=7.3, color=MUTED)
    return patch


def arrow(ax, start, end, label="", dashed=False, bend=0.0, color=ARROW):
    patch = FancyArrowPatch(
        start, end,
        arrowstyle="-|>", mutation_scale=11,
        linewidth=1.15, color=color,
        linestyle="--" if dashed else "-",
        connectionstyle=f"arc3,rad={bend}",
        shrinkA=2, shrinkB=2,
    )
    ax.add_patch(patch)
    if label:
        mx = (start[0] + end[0]) / 2
        my = (start[1] + end[1]) / 2 + (0.13 if bend >= 0 else -0.13)
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.2, color=MUTED,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8))


def routed_arrow(ax, points, dashed=False, color=ARROW):
    style = "--" if dashed else "-"
    for start, end in zip(points[:-2], points[1:-1]):
        ax.plot([start[0], end[0]], [start[1], end[1]], color=color, linewidth=1.15, linestyle=style)
    arrow(ax, points[-2], points[-1], dashed=dashed, color=color)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/thesis_workflow"),
        help="Directory for the PDF, SVG, and PNG workflow figures.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(15.8, 6.1))
    ax.set_xlim(0, 15.6)
    ax.set_ylim(0.45, 7.05)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    for x, y, w, h, title, fill, edge in STAGES:
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.03,rounding_size=0.16",
            linewidth=1.4, edgecolor=edge, facecolor=fill,
        ))
        ax.text(x + 0.22, y + h - 0.34, title, ha="left", va="center",
                fontsize=11.2, color=edge, fontweight="bold")

    # Inputs
    box(ax, 0.65, 4.92, 2.3, 0.82, "Clinical profile", "symptoms + background", edge="#3978B8")
    box(ax, 0.65, 3.34, 2.3, 1.02, "Resistance configuration", "subcategory + intensity", edge="#3978B8")
    box(ax, 0.65, 1.72, 2.3, 0.72, "DSM-5 questionnaire", edge="#3978B8")

    # Resistance control
    box(ax, 3.88, 5.05, 2.84, 0.82, "Eligibility check", "truth map for reframing", edge="#C47A13")
    box(ax, 3.88, 3.72, 2.84, 0.9, "Turn-level activation", "target rate + history + cooldown", edge="#C47A13")
    box(ax, 3.88, 2.28, 2.84, 0.95, "Resistance instruction", "included only when activated", edge="#C47A13")
    arrow(ax, (5.30, 5.05), (5.30, 4.62))
    arrow(ax, (5.30, 3.72), (5.30, 3.23))
    arrow(ax, (2.95, 3.85), (3.88, 5.45), bend=-0.10)
    arrow(ax, (2.95, 3.85), (3.88, 4.12), bend=0.08)

    # Dialogue
    box(ax, 7.65, 5.08, 2.8, 0.82, "Patient prompt", "profile + dialogue + active instruction", edge="#218B72")
    box(ax, 7.93, 3.58, 2.24, 0.82, "Patient agent", edge="#218B72")
    box(ax, 7.93, 1.78, 2.24, 0.82, "Assistant agent", edge="#218B72")
    arrow(ax, (9.05, 5.08), (9.05, 4.40))
    arrow(ax, (8.72, 2.60), (8.72, 3.58), "question")
    arrow(ax, (9.38, 3.58), (9.38, 2.60), "response")
    arrow(ax, (6.72, 2.76), (7.65, 5.49), bend=-0.12)
    routed_arrow(ax, [(2.95, 5.33), (3.25, 6.04), (7.35, 6.04), (7.65, 5.49)])
    routed_arrow(ax, [(2.95, 2.08), (3.25, 1.30), (7.68, 1.30), (8.45, 1.78)])

    # Diagnosis and outputs
    box(ax, 11.25, 5.16, 1.85, 0.72, "Dialogue", "transcript", edge="#8154A8")
    box(ax, 13.33, 5.16, 1.62, 0.72, "APA DSM-5", "documents", edge="#8154A8")
    box(ax, 13.33, 3.93, 1.62, 0.72, "Retriever", edge="#8154A8")
    box(ax, 11.25, 3.77, 1.85, 1.02, "Diagnostic agent", "dialogue + evidence", edge="#8154A8")
    box(ax, 11.25, 2.33, 3.70, 0.86, "Clinical observation + diagnosis", edge="#8154A8")
    box(ax, 11.25, 1.28, 3.70, 0.66, "Saved conversation log", "dialogue + metadata + diagnostic output", edge="#8154A8")

    arrow(ax, (10.17, 3.99), (11.25, 5.54), bend=-0.08)
    arrow(ax, (10.17, 2.19), (11.25, 5.34), bend=-0.16)
    arrow(ax, (12.18, 5.16), (12.18, 4.79))
    arrow(ax, (14.14, 5.16), (14.14, 4.65))
    arrow(ax, (13.33, 4.29), (13.10, 4.29))
    arrow(ax, (12.18, 3.77), (12.18, 3.19))
    arrow(ax, (13.10, 2.33), (13.10, 1.94))
    routed_arrow(ax, [(6.72, 4.12), (6.88, 0.78), (13.17, 0.78), (13.17, 1.28)], dashed=True)

    ax.text(7.85, 0.67,
            "Solid arrows: generation and diagnosis inputs     Dashed arrow: metadata saved for evaluation only",
            ha="center", va="center", fontsize=7.7, color=MUTED)

    for suffix in ("pdf", "svg", "png"):
        fig.savefig(
            args.output_dir / f"resistant_client_workflow.{suffix}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
