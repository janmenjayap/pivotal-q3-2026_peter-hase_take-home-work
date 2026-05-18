"""
Generates the six figures.

Figures
-------
01_depth2_tree.png                 Running example: depth-2 decision tree on a loan-approval task.
02_decision_boundary_comparison.png  Axis-aligned step boundary vs linear vs smooth (sigmoid).
03_q1_pillars.png                  Four-pillar test pipeline for Q1.
04_pdp_shapes.png                  Partial-dependence-plot fingerprints (step vs smooth).
05_q2_training_pipeline.png        Five-stage training pipeline for Q2.
06_faithfulness_failure_modes.png  "Two-circuits" failure and how mechanistic alignment closes it.

Re-run with: python3 make_figures.py
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
os.makedirs(HERE, exist_ok=True)

# --- shared style ---------------------------------------------------------

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "figure.dpi": 140,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)

NAVY = "#22336b"
TEAL = "#1f8a8a"
AMBER = "#d99016"
CRIMSON = "#b3303a"
SLATE = "#4a5567"
PALE = "#f5f3ee"

# =========================================================================
# Figure 1 — the running depth-2 tree example
# =========================================================================


def draw_node(ax, xy, text, *, color=NAVY, w=2.4, h=0.9, text_color="white"):
    box = FancyBboxPatch(
        (xy[0] - w / 2, xy[1] - h / 2),
        w,
        h,
        boxstyle="round,pad=0.04,rounding_size=0.18",
        linewidth=1.2,
        edgecolor=color,
        facecolor=color,
    )
    ax.add_patch(box)
    ax.text(xy[0], xy[1], text, ha="center", va="center", color=text_color, fontsize=10, fontweight="bold")


def draw_leaf(ax, xy, text, *, color, w=2.0, h=0.7):
    box = FancyBboxPatch(
        (xy[0] - w / 2, xy[1] - h / 2),
        w,
        h,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        linewidth=1.4,
        edgecolor=color,
        facecolor=PALE,
    )
    ax.add_patch(box)
    ax.text(xy[0], xy[1], text, ha="center", va="center", color=color, fontsize=10, fontweight="bold")


def draw_edge(ax, p1, p2, label, *, dy_offset=0.15):
    ax.annotate(
        "",
        xy=(p2[0], p2[1] + 0.45),
        xytext=(p1[0], p1[1] - 0.45),
        arrowprops=dict(arrowstyle="-", color=SLATE, lw=1.4),
    )
    mid = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + dy_offset)
    ax.text(
        mid[0],
        mid[1],
        label,
        fontsize=9,
        ha="center",
        va="center",
        color=SLATE,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none"),
    )


def figure_1_tree():
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.2, 6.4)
    ax.axis("off")

    root = (6.0, 5.4)
    left = (2.6, 3.2)
    right = (9.4, 3.2)
    ll, lr = (1.0, 1.1), (3.6, 1.1)
    rl, rr = (7.8, 1.1), (10.6, 1.1)

    draw_node(ax, root, r"$X_A \leq \tau_A\,?$", color=NAVY, w=2.6, h=0.95)
    draw_node(ax, left, r"$X_B \leq \tau_B\,?$", color=TEAL, w=2.6, h=0.95)
    draw_node(ax, right, r"$X_C \leq \tau_C\,?$", color=TEAL, w=2.6, h=0.95)

    draw_leaf(ax, ll, r"$\hat y = c_1$", color=CRIMSON, w=1.9, h=0.75)
    draw_leaf(ax, lr, r"$\hat y = c_2$", color="#2a8a4a", w=1.9, h=0.75)
    draw_leaf(ax, rl, r"$\hat y = c_3$", color=CRIMSON, w=1.9, h=0.75)
    draw_leaf(ax, rr, r"$\hat y = c_4$", color="#2a8a4a", w=1.9, h=0.75)

    draw_edge(ax, root, left, "T")
    draw_edge(ax, root, right, "F")
    draw_edge(ax, left, ll, "T", dy_offset=0.1)
    draw_edge(ax, left, lr, "F", dy_offset=0.1)
    draw_edge(ax, right, rl, "T", dy_offset=0.1)
    draw_edge(ax, right, rr, "F", dy_offset=0.1)

    ax.set_title(
        "Generic depth-2 decision tree",
        loc="left",
        pad=14,
        fontsize=13,
    )

    annotation_lines = [
        "\u2022  1 root + 2 internal children + 4 leaves; 3 axis-aligned predicates "
        r"$\{X_{i_k} \leq \tau_k\}_{k=1}^{3}$",
        "\u2022  Each prediction depends on at most 2 features (root + one child).",
        "\u2022  Up to 2 root\u2013child interactions ("
        r"$X_A\!\times\!X_B$, $X_A\!\times\!X_C$) if $X_B \neq X_C$;  "
        r"1 if oblivious ($X_B = X_C$).",
        "\u2022  No child\u2013child or higher-order interactions; "
        r"$c_j \in \{0,1\}$ for binary classification.",
    ]
    ax.text(
        0.0,
        -0.05,
        "\n".join(annotation_lines),
        fontsize=9.2,
        color=SLATE,
        ha="left",
        va="top",
        linespacing=1.55,
    )
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(HERE / "01_depth2_tree.png")
    plt.close(fig)


# =========================================================================
# Figure 2 — decision boundary contrast (tree vs linear vs smooth)
# =========================================================================


def figure_2_boundary():
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.7), constrained_layout=True)

    x = np.linspace(0, 1, 400)
    y = np.linspace(0, 1, 400)
    X, Y = np.meshgrid(x, y)

    # depth-2 tree-like step function (simplified to 2D for visualization):
    # root: X > 0.5 ; right child: Y > 0.4 ; left child: Y > 0.7
    tree = np.where(
        X > 0.5,
        (Y > 0.4).astype(float),
        (Y > 0.7).astype(float),
    )

    linear = (1.6 * X + 0.9 * Y > 1.1).astype(float)

    z = 8 * (X - 0.5) + 6 * (Y - 0.5) + 4 * (X - 0.5) * (Y - 0.5)
    smooth = 1.0 / (1.0 + np.exp(-z))
    smooth_hard = (smooth > 0.5).astype(float)

    titles = [
        "(a) Depth-2 tree — axis-aligned step",
        "(b) Linear classifier — oblique line",
        "(c) Smooth MLP — curved boundary",
    ]
    fields = [tree, linear, smooth_hard]
    softs = [None, None, smooth]

    for ax, title, field, soft in zip(axes, titles, fields, softs):
        if soft is not None:
            ax.contourf(X, Y, soft, levels=20, cmap="RdYlGn", alpha=0.55)
            ax.contour(X, Y, soft, levels=[0.5], colors="black", linewidths=2.0)
        else:
            ax.contourf(X, Y, field, levels=[-0.5, 0.5, 1.5], colors=["#f6c5c5", "#c8e8c8"], alpha=0.9)
            ax.contour(X, Y, field, levels=[0.5], colors="black", linewidths=2.0)
        ax.set_title(title)
        ax.set_xlabel("feature 1 (e.g. credit_score, normalised)")
        ax.set_ylabel("feature 2 (e.g. income, normalised)")
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_yticks([0, 0.5, 1.0])
        for s in ax.spines.values():
            s.set_color(SLATE)

    fig.suptitle(
        "Decision-boundary fingerprints — only (a) is consistent with a depth-2 tree",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )
    fig.savefig(HERE / "02_decision_boundary_comparison.png")
    plt.close(fig)


# =========================================================================
# Figure 3 — Q1 four-pillar pipeline
# =========================================================================


def figure_3_pillars():
    fig, ax = plt.subplots(figsize=(13.5, 4.8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis("off")

    pillars = [
        ("1. Fidelity fit", "Best depth-2 tree T;\nagreement\nwith f_LLM \u2265 0.98", NAVY),
        ("2. Sparsity of\ndependence", "Per-instance\nactive support \u2264 2\n(SHAP / counterfactual)", TEAL),
        ("3. Interaction\nstructure", "One nonzero H_ij;\nstep-shaped\nALE / PDP plots", AMBER),
        ("4. Mechanistic\nevidence", "Linear probes for\npredicates; causal\nactivation patching", CRIMSON),
    ]

    width = 2.8
    y = 3.0
    x_centers = [2.0, 5.4, 8.8, 12.2]
    for cx, (title, body, color) in zip(x_centers, pillars):
        box = FancyBboxPatch(
            (cx - width / 2, y - 1.6),
            width,
            3.2,
            boxstyle="round,pad=0.05,rounding_size=0.22",
            linewidth=1.5,
            edgecolor=color,
            facecolor="white",
        )
        ax.add_patch(box)
        ax.text(cx, y + 1.05, title, ha="center", va="center", color=color, fontsize=11, fontweight="bold")
        ax.text(cx, y - 0.35, body, ha="center", va="center", color=SLATE, fontsize=9.2)

    for cx_a, cx_b in zip(x_centers[:-1], x_centers[1:]):
        ax.annotate(
            "",
            xy=(cx_b - width / 2 - 0.05, y),
            xytext=(cx_a + width / 2 + 0.05, y),
            arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.8, mutation_scale=14),
        )

    ax.text(
        7.0,
        5.4,
        "Q1 — four-pillar test for the depth-2 tree hypothesis",
        ha="center",
        fontsize=13,
        fontweight="bold",
    )
    ax.text(
        7.0,
        0.7,
        "behavioral   \u2192   structural   \u2192   mechanistic    (each rules out the others' failure modes)",
        ha="center",
        fontsize=10,
        color=SLATE,
        style="italic",
    )
    fig.savefig(HERE / "03_q1_pillars.png")
    plt.close(fig)


# =========================================================================
# Figure 4 — PDP fingerprints (step vs smooth)
# =========================================================================


def figure_4_pdp():
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.7), constrained_layout=True)

    x = np.linspace(300, 850, 400)
    step = np.where(x > 700, 0.85, 0.20)
    smooth = 0.20 + 0.65 / (1 + np.exp(-(x - 700) / 35))

    axes[0].plot(x, step, color=NAVY, lw=2.3, label="tree-implied PDP")
    axes[0].plot(x, smooth, color=CRIMSON, lw=2.0, ls="--", label="smooth model PDP")
    axes[0].axvline(700, color=SLATE, lw=1.0, ls=":")
    axes[0].text(704, 0.05, "  threshold (τ = 700)", color=SLATE, fontsize=9)
    axes[0].set_title("(a) PDP for credit_score (on-tree, root feature)")
    axes[0].set_xlabel("credit_score")
    axes[0].set_ylabel("P(approve | feature = x)")
    axes[0].set_ylim(0, 1)
    axes[0].legend(loc="upper left", frameon=False)

    x2 = np.linspace(0, 20, 400)
    off_tree_flat = np.full_like(x2, 0.55)
    off_tree_smooth = 0.30 + 0.45 / (1 + np.exp(-(x2 - 10) / 3))

    axes[1].plot(x2, off_tree_flat, color=NAVY, lw=2.3, label="tree-implied PDP (flat)")
    axes[1].plot(x2, off_tree_smooth, color=CRIMSON, lw=2.0, ls="--", label="smooth model PDP")
    axes[1].set_title("(b) PDP for employment_years (OFF-tree feature)")
    axes[1].set_xlabel("employment_years")
    axes[1].set_ylabel("P(approve | feature = x)")
    axes[1].set_ylim(0, 1)
    axes[1].legend(loc="lower right", frameon=False)

    for ax in axes:
        for s in ax.spines.values():
            s.set_color(SLATE)

    fig.suptitle(
        "Partial-dependence fingerprints — step on on-tree features, flat on off-tree features",
        fontsize=12,
        fontweight="bold",
        y=1.05,
    )
    fig.savefig(HERE / "04_pdp_shapes.png")
    plt.close(fig)


# =========================================================================
# Figure 5 — Q2 five-stage training pipeline
# =========================================================================


def figure_5_pipeline():
    fig, ax = plt.subplots(figsize=(12.0, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    stages = [
        ("Stage 0\nData", "tree-grounded\ntraces + paraphrases\n+ counterfactuals", NAVY),
        ("Stage 1\nSFT warmstart", "next-token CE on\n(x, CoT*, y);\ngate on token-agreement", TEAL),
        ("Stage 2\nFaithfulness\nlosses", "causal-CoT  +  mention-\nfeature  +  biasing-probe\n(DPO / aux-loss)", AMBER),
        ("Stage 3\nProcess\nsupervision", "per-split step rewards\nover the 3 internal\ndecisions (PRM)", "#7b3aa0"),
        ("Stage 4\nMechanistic\nalignment", "probe(p_k) active iff\nCoT verbalises p_k;\noptional patching reg.", CRIMSON),
        ("Stage 5\nEvaluation", "7-point suite\n(all required to pass)", SLATE),
    ]

    width = 1.7
    y = 2.7
    x_centers = np.linspace(1.0, 11.0, len(stages))
    for cx, (title, body, color) in zip(x_centers, stages):
        box = FancyBboxPatch(
            (cx - width / 2, y - 1.6),
            width,
            3.2,
            boxstyle="round,pad=0.05,rounding_size=0.18",
            linewidth=1.5,
            edgecolor=color,
            facecolor="white",
        )
        ax.add_patch(box)
        ax.text(cx, y + 1.05, title, ha="center", va="center", color=color, fontsize=10, fontweight="bold")
        ax.text(cx, y - 0.4, body, ha="center", va="center", color=SLATE, fontsize=8.4)

    for cx_a, cx_b in zip(x_centers[:-1], x_centers[1:]):
        ax.annotate(
            "",
            xy=(cx_b - width / 2 - 0.04, y),
            xytext=(cx_a + width / 2 + 0.04, y),
            arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.6, mutation_scale=12),
        )

    ax.text(
        6.0,
        5.4,
        "Q2 — staged training pipeline for tree-faithful CoT",
        ha="center",
        fontsize=13,
        fontweight="bold",
    )
    ax.text(
        6.0,
        0.55,
        "form \u2192 behavior \u2192 structure \u2192 mechanism   (each stage adds a constraint the previous cannot enforce)",
        ha="center",
        fontsize=10,
        color=SLATE,
        style="italic",
    )
    fig.savefig(HERE / "05_q2_training_pipeline.png")
    plt.close(fig)


# =========================================================================
# Figure 6 — two-circuits failure mode + mechanistic alignment fix
# =========================================================================


def figure_6_failure_modes():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)

    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")

    # --- Left: failure mode -------------------------------------------------
    ax = axes[0]
    ax.set_title("(a) Two-circuits failure — plausible CoT, hidden circuit", loc="center")

    draw_node(ax, (1.6, 4.6), "Input x", color=SLATE, w=2.2, h=0.7)
    draw_node(ax, (5.0, 4.6), "Verbal CoT circuit\n(says the tree)", color=TEAL, w=3.0, h=1.2)
    draw_node(ax, (5.0, 2.0), "Decision circuit\n(uses something else)", color=CRIMSON, w=3.2, h=1.2)
    draw_node(ax, (8.6, 3.3), "Answer y", color=NAVY, w=1.6, h=0.7)

    ax.annotate("", xy=(3.6, 4.6), xytext=(2.7, 4.6), arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.4))
    ax.annotate("", xy=(3.6, 2.0), xytext=(2.7, 4.45), arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.4))
    ax.annotate("", xy=(7.8, 3.4), xytext=(6.4, 2.0), arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=2.0))
    ax.annotate(
        "",
        xy=(7.9, 3.55),
        xytext=(6.5, 4.55),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.3, ls=(0, (4, 3))),
    )
    ax.text(6.7, 4.2, "no causal effect\non answer", color=SLATE, fontsize=8.5, style="italic")
    ax.text(6.7, 2.55, "actually drives\nthe answer", color=CRIMSON, fontsize=8.5, style="italic")

    # --- Right: aligned model -----------------------------------------------
    ax = axes[1]
    ax.set_title("(b) After mechanistic alignment — CoT \u21D4 used circuit", loc="center")

    draw_node(ax, (1.6, 3.3), "Input x", color=SLATE, w=2.2, h=0.7)
    draw_node(ax, (5.2, 3.3), "Verbal CoT  =  Decision circuit\n(probes p_k align with tokens)", color=NAVY, w=4.6, h=1.4)
    draw_node(ax, (9.0, 3.3), "Answer y", color=NAVY, w=1.4, h=0.7)

    ax.annotate("", xy=(2.85, 3.3), xytext=(2.7, 3.3), arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.4))
    ax.annotate("", xy=(8.3, 3.3), xytext=(7.55, 3.3), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=2.0))

    # probe annotations
    for cx, label in zip([3.8, 5.2, 6.6], ["probe p\u2081", "probe p\u2082", "probe p\u2083"]):
        ax.plot([cx, cx], [4.05, 4.45], color=AMBER, lw=1.3)
        ax.scatter([cx], [4.55], s=55, color=AMBER, zorder=3)
        ax.text(cx, 4.85, label, ha="center", fontsize=8.4, color=AMBER)
    ax.text(
        5.2,
        5.5,
        "auxiliary loss: probe(p_k) active iff CoT token verbalises p_k",
        ha="center",
        fontsize=8.6,
        color=AMBER,
        style="italic",
    )

    legend_elems = [
        Line2D([0], [0], color=TEAL, lw=2, label="verbal pathway"),
        Line2D([0], [0], color=CRIMSON, lw=2, label="causal pathway"),
        Line2D([0], [0], color=AMBER, lw=2, label="probe \u2194 token tie"),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(
        "CoT faithfulness — failure mode mechanistic alignment is designed to eliminate",
        fontsize=12,
        fontweight="bold",
        y=1.04,
    )
    fig.savefig(HERE / "06_faithfulness_failure_modes.png")
    plt.close(fig)


# =========================================================================

if __name__ == "__main__":
    figure_1_tree()
    figure_2_boundary()
    figure_3_pillars()
    figure_4_pdp()
    figure_5_pipeline()
    figure_6_failure_modes()
    print("Wrote 6 figures to", HERE)
