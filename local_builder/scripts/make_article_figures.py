from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"

COLORS = {
    "blue": "#3B82F6",
    "green": "#22A06B",
    "red": "#EF4444",
    "purple": "#8B5CF6",
    "orange": "#F59E0B",
    "gray": "#64748B",
    "light_blue": "#DBEAFE",
    "light_green": "#DCFCE7",
    "light_red": "#FEE2E2",
    "light_purple": "#EDE9FE",
    "light_orange": "#FEF3C7",
    "light_gray": "#F1F5F9",
}


def setup(width: float = 13.5, height: float = 7.6):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fc, ec=None, fs=10, weight="regular", radius=0.018):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        linewidth=1.2,
        edgecolor=ec or COLORS["gray"],
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        weight=weight,
        color="#0F172A",
        linespacing=1.2,
    )
    return patch


def label(ax, x, y, text, fs=10, weight="regular", color="#0F172A", ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, weight=weight, color=color, linespacing=1.2)


def arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.4, style="-|>"):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=style,
        mutation_scale=13,
        linewidth=lw,
        color=color,
        shrinkA=4,
        shrinkB=4,
    )
    ax.add_patch(arr)
    return arr


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, format="pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path)


def figure_overview():
    fig, ax = setup()
    label(ax, 0.5, 0.95, "G-TRACE: Gastric Cancer Cascade Knowledge Graph and Local Builder", fs=17, weight="bold")

    box(ax, 0.04, 0.67, 0.18, 0.14, "Public literature\nand curated evidence", COLORS["light_gray"], COLORS["gray"], 10, "bold")
    box(ax, 0.28, 0.61, 0.25, 0.25, "G-TRACE gastric cascade\nknowledge graph", "#FFFFFF", COLORS["blue"], 12, "bold")
    box(ax, 0.60, 0.67, 0.15, 0.14, "Shared schema\nand dictionaries", COLORS["light_purple"], COLORS["purple"], 10, "bold")
    box(ax, 0.80, 0.67, 0.16, 0.14, "Private local\ndata", COLORS["light_orange"], COLORS["orange"], 10, "bold")
    box(ax, 0.80, 0.22, 0.16, 0.15, "Local Builder\noutputs", COLORS["light_green"], COLORS["green"], 10, "bold")

    arrow(ax, 0.22, 0.74, 0.28, 0.74)
    arrow(ax, 0.53, 0.74, 0.60, 0.74)
    arrow(ax, 0.75, 0.74, 0.80, 0.74)
    arrow(ax, 0.88, 0.67, 0.88, 0.37)

    nodes = [
        (0.34, 0.78, "Gene", COLORS["light_blue"], COLORS["blue"]),
        (0.47, 0.77, "Cell", COLORS["light_green"], COLORS["green"]),
        (0.34, 0.66, "Disease\nStage", COLORS["light_red"], COLORS["red"]),
        (0.47, 0.65, "Pathway", COLORS["light_purple"], COLORS["purple"]),
        (0.405, 0.715, "Evidence\nPublication\nDataset", COLORS["light_gray"], COLORS["gray"]),
    ]
    for x, y, t, fc, ec in nodes:
        box(ax, x - 0.05, y - 0.035, 0.10, 0.07, t, fc, ec, 8.5)
    for i, (x1, y1, *_rest) in enumerate(nodes):
        for x2, y2, *_ in nodes[i + 1 :]:
            arrow(ax, x1, y1, x2, y2, color="#CBD5E1", lw=0.8, style="-")

    box(ax, 0.07, 0.23, 0.12, 0.08, "No private\ndata uploaded", "#FFFFFF", COLORS["orange"], 9, "bold")
    arrow(ax, 0.80, 0.30, 0.19, 0.27, color=COLORS["orange"], lw=1.2, style="-")

    steps = [
        (0.26, "Private TSV\ninputs"),
        (0.40, "Normalize"),
        (0.54, "Candidate\nedges"),
        (0.68, "KGFM-light\nscore"),
        (0.82, "Review queue\nlocal release"),
    ]
    for x, t in steps:
        box(ax, x - 0.055, 0.40, 0.11, 0.075, t, "#FFFFFF", COLORS["green"], 8.5)
    for (x1, _), (x2, _) in zip(steps, steps[1:]):
        arrow(ax, x1 + 0.055, 0.437, x2 - 0.055, 0.437, color=COLORS["green"], lw=1.2)
    arrow(ax, 0.675, 0.67, 0.675, 0.475, color=COLORS["purple"])
    save(fig, "fig1_gtrace_overview.pdf")


def figure_local_builder():
    fig, ax = setup()
    label(ax, 0.5, 0.95, "Privacy-preserving local knowledge graph construction", fs=17, weight="bold")
    box(ax, 0.03, 0.14, 0.94, 0.70, "Runs locally on the user's machine", "#FFFFFF", COLORS["orange"], 12, "bold", 0.012)
    label(ax, 0.50, 0.79, "Private data remain local", fs=11, weight="bold", color=COLORS["orange"])

    box(ax, 0.07, 0.58, 0.14, 0.14, "Private user data\nGene.tsv\nCell.tsv\nEvidence.tsv\nCandidateEdge.tsv", COLORS["light_orange"], COLORS["orange"], 8.5)
    box(ax, 0.24, 0.58, 0.14, 0.14, "Validation and\nnormalization\nG-TRACE schema\nentity mapping", COLORS["light_purple"], COLORS["purple"], 8.5)
    box(ax, 0.41, 0.58, 0.14, 0.14, "Candidate graph\nconstruction\nGene-Cell\nPathway-Stage", COLORS["light_blue"], COLORS["blue"], 8.5)
    box(ax, 0.58, 0.58, 0.14, 0.14, "KGFM-light\nscoring\nkgfm_score\nkgfm_rank", COLORS["light_green"], COLORS["green"], 8.5)
    box(ax, 0.75, 0.58, 0.14, 0.14, "Human review\nqueue\napprove\nreject\nrevise", "#FFFFFF", COLORS["gray"], 8.5)
    box(ax, 0.75, 0.28, 0.14, 0.14, "Local outputs\nlocal_release\nGraphML\nNeo4j import", COLORS["light_green"], COLORS["green"], 8.5)
    for x in [0.21, 0.38, 0.55, 0.72]:
        arrow(ax, x, 0.65, x + 0.03, 0.65)
    arrow(ax, 0.82, 0.58, 0.82, 0.42)

    box(ax, 0.30, 0.30, 0.22, 0.10, "Read-only input:\nG-TRACE public prior graph and schema", COLORS["light_gray"], COLORS["gray"], 9.5, "bold")
    arrow(ax, 0.41, 0.40, 0.31, 0.58, color=COLORS["gray"])
    arrow(ax, 0.41, 0.40, 0.65, 0.58, color=COLORS["gray"])
    save(fig, "fig2_local_builder_workflow.pdf")


def figure_kgfm():
    fig, ax = setup()
    label(ax, 0.5, 0.95, "KGFM-light scoring module for candidate edge prioritization", fs=17, weight="bold")
    box(ax, 0.39, 0.66, 0.22, 0.10, "Candidate triple\n(head entity, relation, tail entity)", "#FFFFFF", COLORS["blue"], 10.5, "bold")

    modules = [
        (0.07, 0.73, "Relation graph\ncontext", COLORS["light_purple"], COLORS["purple"]),
        (0.07, 0.47, "Local 3-hop\nsubgraph context", COLORS["light_blue"], COLORS["blue"]),
        (0.76, 0.73, "Global support\n20 positive\n60 negative", COLORS["light_green"], COLORS["green"]),
        (0.76, 0.47, "Evidence and\nconfidence\nfeatures", COLORS["light_orange"], COLORS["orange"]),
    ]
    for x, y, t, fc, ec in modules:
        box(ax, x, y, 0.17, 0.13, t, fc, ec, 9.5, "bold")
        arrow(ax, x + (0.17 if x < 0.5 else 0), y + 0.065, 0.50, 0.66 if y > 0.6 else 0.55, color=ec)

    box(ax, 0.38, 0.44, 0.24, 0.10, "Attention fusion\nstructural + semantic + numeric", COLORS["light_gray"], COLORS["gray"], 10, "bold")
    arrow(ax, 0.50, 0.66, 0.50, 0.54, color=COLORS["blue"])
    box(ax, 0.40, 0.28, 0.20, 0.09, "Neural scorer", "#FFFFFF", COLORS["green"], 11, "bold")
    arrow(ax, 0.50, 0.44, 0.50, 0.37, color=COLORS["gray"])
    box(ax, 0.37, 0.13, 0.26, 0.09, "kgfm_score + kgfm_rank\nreview priority", COLORS["light_green"], COLORS["green"], 10.5, "bold")
    arrow(ax, 0.50, 0.28, 0.50, 0.22, color=COLORS["green"])
    label(ax, 0.5, 0.055, "Scores prioritize human review; they do not automatically assert biological facts.", fs=10.5, weight="bold", color=COLORS["gray"])
    save(fig, "fig3_kgfm_light_architecture.pdf")


def figure_training_eval():
    fig, ax = setup()
    label(ax, 0.5, 0.95, "Training and evaluation design for KGFM-light", fs=17, weight="bold")
    left = [
        ("G-TRACE release edges\npositive triples", COLORS["light_blue"], COLORS["blue"]),
        ("Candidate edges\nunlabeled candidates", COLORS["light_gray"], COLORS["gray"]),
        ("Rejected archive\nhard negatives", COLORS["light_red"], COLORS["red"]),
        ("TRRUST + Reactome\npublic KG pretraining", COLORS["light_purple"], COLORS["purple"]),
    ]
    for i, (t, fc, ec) in enumerate(left):
        y = 0.74 - i * 0.16
        box(ax, 0.06, y, 0.22, 0.10, t, fc, ec, 9.2, "bold")
        arrow(ax, 0.28, y + 0.05, 0.39, 0.54, color=ec)
    box(ax, 0.39, 0.61, 0.22, 0.10, "Pretraining\npositive + negative triples", COLORS["light_purple"], COLORS["purple"], 9.2, "bold")
    box(ax, 0.39, 0.45, 0.22, 0.10, "Fine-tuning\nconfidence-matched negatives", COLORS["light_green"], COLORS["green"], 9.2, "bold")
    box(ax, 0.39, 0.29, 0.22, 0.10, "Holdout splits\nentity-holdout\nstrict relation-holdout", COLORS["light_orange"], COLORS["orange"], 9.2, "bold")
    arrow(ax, 0.50, 0.61, 0.50, 0.55)
    arrow(ax, 0.50, 0.45, 0.50, 0.39)
    right = [
        ("MRR", 0.74),
        ("Hits@10", 0.62),
        ("confidence baseline", 0.50),
        ("raw neural score", 0.38),
        ("domain-calibrated score", 0.26),
    ]
    for t, y in right:
        box(ax, 0.72, y, 0.18, 0.075, t, "#FFFFFF", COLORS["gray"], 9.0, "bold")
        arrow(ax, 0.61, 0.50, 0.72, y + 0.037, color=COLORS["gray"])
    box(ax, 0.25, 0.08, 0.50, 0.09, "Prototype result: ordinary test ranking improved;\nstrict relation-holdout is not yet above confidence baseline.", COLORS["light_gray"], COLORS["gray"], 10, "bold")
    save(fig, "figS1_training_evaluation_design.pdf")


def figure_outputs():
    fig, ax = setup()
    label(ax, 0.5, 0.95, "G-TRACE Local Builder outputs", fs=17, weight="bold")
    box(ax, 0.09, 0.70, 0.25, 0.10, "local_builder/projects/my_project/", COLORS["light_gray"], COLORS["gray"], 10.5, "bold")
    box(ax, 0.15, 0.50, 0.16, 0.09, "work/\nnormalized inputs\nscoring candidates", "#FFFFFF", COLORS["blue"], 9.2)
    box(ax, 0.48, 0.70, 0.18, 0.09, "outputs/", COLORS["light_green"], COLORS["green"], 10.5, "bold")
    arrow(ax, 0.34, 0.75, 0.48, 0.75)
    arrow(ax, 0.23, 0.70, 0.23, 0.59)

    outs = [
        (0.42, 0.53, "kgfm_scores.tsv"),
        (0.62, 0.53, "review_queue.tsv"),
        (0.32, 0.35, "local_release/\ngene_cell_edges.tsv\ngene_disease_stage_edges.tsv\npathway_gene_edges.tsv\nevidence.tsv"),
        (0.57, 0.35, "neo4j/\nnodes.tsv\nrelations.tsv"),
        (0.77, 0.35, "graphml/\nlocal_graph.graphml"),
    ]
    for x, y, t in outs:
        box(ax, x, y, 0.17, 0.12 if "\n" in t else 0.08, t, "#FFFFFF", COLORS["green"], 8.5)
        arrow(ax, 0.57, 0.70, x + 0.085, y + 0.12, color=COLORS["green"])
    box(ax, 0.22, 0.10, 0.56, 0.09, "Does not modify the public G-TRACE release, web service,\nor private user data outside the project folder.", COLORS["light_orange"], COLORS["orange"], 10, "bold")
    save(fig, "figS2_local_outputs_structure.pdf")


def main():
    figure_overview()
    figure_local_builder()
    figure_kgfm()
    figure_training_eval()
    figure_outputs()


if __name__ == "__main__":
    main()
