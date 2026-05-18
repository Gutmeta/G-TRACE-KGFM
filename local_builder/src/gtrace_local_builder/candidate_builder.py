from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .normalizer import CANDIDATE_FIELDS
from .tsv import read_tsv, write_tsv


@dataclass
class CandidateBuildSummary:
    rows: int
    source: str


def build_candidates(work: Path) -> CandidateBuildSummary:
    """Materialize the normalized candidate set used by scoring.

    The v0 builder expects candidate extraction to happen before handoff to the
    private local builder. This command deliberately stays conservative: it
    copies normalized candidates into a stable scoring input and leaves
    biological assertion decisions to review/export.
    """

    source = work / "candidate_edges.tsv"
    rows = read_tsv(source)
    row_count = write_tsv(work / "scoring_candidates.tsv", rows, CANDIDATE_FIELDS)
    return CandidateBuildSummary(rows=row_count, source=str(source))

