from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"

COLORS = {
    "ink": "#0F172A",
    "muted": "#475569",
    "line": "#CBD5E1",
    "blue": "#2563EB",
    "blue_bg": "#DBEAFE",
    "green": "#15803D",
    "green_bg": "#DCFCE7",
    "red": "#DC2626",
    "red_bg": "#FEE2E2",
    "purple": "#7C3AED",
    "purple_bg": "#EDE9FE",
    "orange": "#D97706",
    "orange_bg": "#FEF3C7",
    "slate_bg": "#F8FAFC",
}


def setup(width: float = 14.5, height: float = 8.2):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def text(ax, x, y, value, fs=10, weight="regular", color=None, ha="center"):
    ax.text(
        x,
        y,
        value,
        ha=ha,
        va="center",
        fontsize=fs,
        weight=weight,
        color=color or COLORS["ink"],
        linespacing=1.25,
        family="DejaVu Sans",
    )


def box(ax, x, y, w, h, value, fc, ec, fs=9.5, weight="regular", lw=1.2):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)
    text(ax, x + w / 2, y + h / 2, value, fs=fs, weight=weight)
    return patch


def module_box(ax, x, y, w, h, heading, body, fc, ec, head_fs=9.2, body_fs=7.7, lw=1.2):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)
    text(ax, x + w / 2, y + h * 0.68, heading, fs=head_fs, weight="bold")
    text(ax, x + w / 2, y + h * 0.34, body, fs=body_fs, color=COLORS["muted"])
    return patch


def arrow(ax, x1, y1, x2, y2, color=None, lw=1.35, rad=0.0):
    patch = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=lw,
        color=color or COLORS["muted"],
        shrinkA=5,
        shrinkB=5,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(patch)
    return patch


def title(ax, value, subtitle=None):
    text(ax, 0.5, 0.955, value, fs=17.5, weight="bold")
    if subtitle:
        text(ax, 0.5, 0.915, subtitle, fs=10.5, color=COLORS["muted"])


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, format="pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path)


def figure_overview():
    fig, ax = setup()
    title(
        ax,
        "G-TRACE KGFM and Local Builder",
        "A gastric cancer cascade knowledge graph resource with local, review-oriented graph expansion",
    )

    y = 0.61
    xs = [0.06, 0.26, 0.47, 0.68]
    labels = [
        ("Curated evidence", "Literature\nDatasets\nEvidence tables", COLORS["slate_bg"], COLORS["muted"]),
        ("G-TRACE KG", "Gene\nCell\nDisease stage\nPathway", COLORS["blue_bg"], COLORS["blue"]),
        ("Shared standards", "Schema\nDictionaries\nRelation types", COLORS["purple_bg"], COLORS["purple"]),
        ("Local extension", "Private tables\nCandidate edges\nReview outputs", COLORS["orange_bg"], COLORS["orange"]),
    ]
    for i, (heading, body, fc, ec) in enumerate(labels):
        x = xs[i]
        module_box(ax, x, y, 0.16, 0.18, heading, body, fc, ec, head_fs=9.5, body_fs=7.8)
        if i:
            arrow(ax, xs[i - 1] + 0.16, y + 0.09, x, y + 0.09)

    box(ax, 0.16, 0.24, 0.18, 0.12, "Prior graph\nread-only reference", COLORS["blue_bg"], COLORS["blue"], 9.5, "bold")
    box(ax, 0.42, 0.24, 0.18, 0.12, "KGFM-light\nreview scoring", COLORS["green_bg"], COLORS["green"], 9.5, "bold")
    box(ax, 0.68, 0.24, 0.18, 0.12, "Local KG release\nTSV | Neo4j | GraphML", COLORS["green_bg"], COLORS["green"], 9.5, "bold")
    arrow(ax, 0.25, 0.61, 0.25, 0.36, COLORS["blue"], rad=0.05)
    arrow(ax, 0.76, 0.61, 0.51, 0.36, COLORS["orange"], rad=-0.15)
    arrow(ax, 0.34, 0.30, 0.42, 0.30, COLORS["green"])
    arrow(ax, 0.60, 0.30, 0.68, 0.30, COLORS["green"])

    text(ax, 0.5, 0.12, "Model scores are used to prioritize curator review, not to automatically assert biological facts.", fs=10.5, weight="bold", color=COLORS["muted"])
    save(fig, "fig1_gtrace_overview.pdf")


def figure_local_builder():
    fig, ax = setup()
    title(ax, "Privacy-preserving local knowledge graph construction")

    box(ax, 0.04, 0.18, 0.92, 0.66, "", "#FFFFFF", COLORS["orange"], lw=1.4)
    text(ax, 0.50, 0.815, "User-managed local workspace", fs=12.5, weight="bold", color=COLORS["orange"])

    steps = [
        ("Private TSV inputs", "Gene\nCell\nDiseaseStage\nEvidence\nCandidateEdge", COLORS["orange_bg"], COLORS["orange"]),
        ("Validate + normalize", "Schema checks\nEntity mapping\nEvidence fields", COLORS["purple_bg"], COLORS["purple"]),
        ("Build candidates", "Typed edges\nLocal context\nSupport edges", COLORS["blue_bg"], COLORS["blue"]),
        ("KGFM-light score", "kgfm_score\nkgfm_rank\nfeature summary", COLORS["green_bg"], COLORS["green"]),
        ("Human review", "Approve\nReject\nRevise", COLORS["slate_bg"], COLORS["muted"]),
        ("Local outputs", "review_queue\nlocal_release\nNeo4j\nGraphML", COLORS["green_bg"], COLORS["green"]),
    ]
    x0 = 0.07
    w = 0.13
    gap = 0.025
    for i, (head, body, fc, ec) in enumerate(steps):
        x = x0 + i * (w + gap)
        module_box(ax, x, 0.52, w, 0.16, head, body, fc, ec, head_fs=8.0, body_fs=6.8)
        if i:
            arrow(ax, x - gap, 0.60, x, 0.60)

    module_box(ax, 0.22, 0.30, 0.24, 0.11, "Public G-TRACE prior", "schema + dictionaries + graph", COLORS["blue_bg"], COLORS["blue"], head_fs=9.0, body_fs=7.4)
    module_box(ax, 0.56, 0.30, 0.24, 0.11, "Privacy-preserving design", "no external service required for scoring", COLORS["orange_bg"], COLORS["orange"], head_fs=9.0, body_fs=7.4)
    arrow(ax, 0.34, 0.41, 0.30, 0.52, COLORS["blue"])
    arrow(ax, 0.34, 0.41, 0.61, 0.52, COLORS["blue"], rad=-0.08)
    arrow(ax, 0.68, 0.41, 0.76, 0.52, COLORS["orange"])

    text(ax, 0.50, 0.12, "Private inputs are processed in a local project workspace; exported graphs remain user-controlled.", fs=10.5, color=COLORS["muted"])
    save(fig, "fig2_local_builder_workflow.pdf")


def figure_kgfm():
    fig, ax = setup()
    title(ax, "KGFM-light scoring module", "Lightweight KGFM-inspired candidate edge prioritization")

    box(ax, 0.39, 0.62, 0.22, 0.10, "Candidate triple\nhead - relation - tail", "#FFFFFF", COLORS["blue"], 10.5, "bold")

    streams = [
        (0.08, 0.70, "Relation context", "Relation graph\nRelation text\nRelation vocabulary", COLORS["purple_bg"], COLORS["purple"]),
        (0.08, 0.40, "Local context", "Head neighborhood\nTail neighborhood\nup to 3 hops", COLORS["blue_bg"], COLORS["blue"]),
        (0.74, 0.70, "Support context", "Relation-specific\npositive support\nnegative support", COLORS["green_bg"], COLORS["green"]),
        (0.74, 0.40, "Evidence features", "Source type\nEvidence confidence\nDisease and cell context", COLORS["orange_bg"], COLORS["orange"]),
    ]
    for x, y, head, body, fc, ec in streams:
        module_box(ax, x, y, 0.18, 0.13, head, body, fc, ec, head_fs=8.7, body_fs=7.0)
        arrow(ax, x + (0.18 if x < 0.5 else 0), y + 0.065, 0.50, 0.58 if y > 0.55 else 0.46, ec)

    module_box(ax, 0.38, 0.42, 0.24, 0.10, "Attention fusion", "structural + semantic + numeric", COLORS["slate_bg"], COLORS["muted"], head_fs=9.5, body_fs=7.2)
    arrow(ax, 0.50, 0.62, 0.50, 0.52, COLORS["blue"])
    box(ax, 0.40, 0.26, 0.20, 0.08, "Neural scorer", "#FFFFFF", COLORS["green"], 10.5, "bold")
    arrow(ax, 0.50, 0.42, 0.50, 0.34, COLORS["muted"])
    box(ax, 0.37, 0.11, 0.26, 0.08, "kgfm_score + kgfm_rank", COLORS["green_bg"], COLORS["green"], 10.5, "bold")
    arrow(ax, 0.50, 0.26, 0.50, 0.19, COLORS["green"])
    text(ax, 0.50, 0.055, "Output is a review-priority signal, not an automatic biological assertion.", fs=10.5, weight="bold", color=COLORS["muted"])
    save(fig, "fig3_kgfm_light_architecture.pdf")


def figure_training_eval():
    fig, ax = setup()
    title(ax, "Training and evaluation design for KGFM-light")

    for x, label_value in [(0.18, "Training inputs"), (0.50, "Learning protocol"), (0.82, "Evaluation")]:
        text(ax, x, 0.84, label_value, fs=12, weight="bold", color=COLORS["ink"])

    sources = [
        ("G-TRACE release edges", "positive triples", COLORS["blue_bg"], COLORS["blue"]),
        ("Rejected archive", "hard negatives", COLORS["red_bg"], COLORS["red"]),
        ("TRRUST + Reactome", "public KG pretraining", COLORS["purple_bg"], COLORS["purple"]),
        ("Candidate edges", "unlabeled review targets", COLORS["slate_bg"], COLORS["muted"]),
    ]
    for i, (head, body, fc, ec) in enumerate(sources):
        y = 0.68 - i * 0.13
        module_box(ax, 0.07, y, 0.22, 0.075, head, body, fc, ec, head_fs=8.0, body_fs=6.7)
        arrow(ax, 0.29, y + 0.038, 0.40, 0.55, ec, rad=0.06)

    protocol = [
        ("Public KG pretraining", COLORS["purple_bg"], COLORS["purple"]),
        ("G-TRACE fine-tuning", COLORS["green_bg"], COLORS["green"]),
        ("Entity holdout", COLORS["orange_bg"], COLORS["orange"]),
        ("Strict relation holdout", COLORS["orange_bg"], COLORS["orange"]),
    ]
    for i, (head, fc, ec) in enumerate(protocol):
        y = 0.68 - i * 0.13
        box(ax, 0.39, y, 0.22, 0.075, head, fc, ec, 8.7, "bold")
        if i:
            arrow(ax, 0.50, y + 0.105, 0.50, y + 0.075, COLORS["muted"])

    metrics = [
        ("MRR", "ranking quality"),
        ("Hits@10", "top-k recovery"),
        ("Confidence baseline", "evidence-only comparator"),
        ("Raw neural score", "model posterior"),
        ("Domain-calibrated score", "review-priority score"),
    ]
    for i, (head, body) in enumerate(metrics):
        y = 0.71 - i * 0.11
        module_box(ax, 0.72, y, 0.20, 0.065, head, body, "#FFFFFF", COLORS["muted"], head_fs=7.8, body_fs=6.2)
        arrow(ax, 0.61, 0.52, 0.72, y + 0.033, COLORS["muted"], rad=-0.05)

    box(ax, 0.23, 0.11, 0.54, 0.09, "Prototype interpretation\nordinary test ranking improved; strict relation transfer remains below the confidence baseline", COLORS["slate_bg"], COLORS["muted"], 9.2, "bold")
    save(fig, "figS1_training_evaluation_design.pdf")


def figure_outputs():
    fig, ax = setup()
    title(ax, "G-TRACE Local Builder outputs")

    box(ax, 0.06, 0.70, 0.28, 0.10, "local_builder/projects/my_project/", COLORS["slate_bg"], COLORS["muted"], 10.5, "bold")
    box(ax, 0.12, 0.49, 0.16, 0.10, "work/\nnormalized inputs\nscoring candidates", COLORS["blue_bg"], COLORS["blue"], 8.5, "bold")
    box(ax, 0.46, 0.70, 0.18, 0.10, "outputs/", COLORS["green_bg"], COLORS["green"], 10.5, "bold")
    arrow(ax, 0.34, 0.75, 0.46, 0.75)
    arrow(ax, 0.20, 0.70, 0.20, 0.59)

    outputs = [
        (0.38, 0.51, "kgfm_scores.tsv\nmodel scores"),
        (0.58, 0.51, "review_queue.tsv\ncuration queue"),
        (0.26, 0.29, "local_release/\nlocal KG TSVs"),
        (0.49, 0.29, "neo4j/\nnodes.tsv\nrelations.tsv"),
        (0.72, 0.29, "graphml/\nlocal_graph.graphml"),
    ]
    for x, y, label_value in outputs:
        box(ax, x, y, 0.17, 0.10, label_value, "#FFFFFF", COLORS["green"], 8.4, "bold")
        arrow(ax, 0.55, 0.70, x + 0.085, y + 0.10, COLORS["green"], rad=0.05)

    box(ax, 0.20, 0.10, 0.60, 0.09, "Designed for user-controlled local graph construction and audit-ready exports", COLORS["orange_bg"], COLORS["orange"], 10, "bold")
    save(fig, "figS2_local_outputs_structure.pdf")


def main():
    figure_overview()
    figure_local_builder()
    figure_kgfm()
    figure_training_eval()
    figure_outputs()


if __name__ == "__main__":
    main()
