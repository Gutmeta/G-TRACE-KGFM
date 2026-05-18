from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable


def read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_header(path: Path) -> list[str]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        return next(reader, [])


def write_tsv(path: Path, rows: Iterable[dict[str, str]], fieldnames: list[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})
            row_count += 1
    return row_count


def copy_tsv_shape(src: Path, dst: Path, fallback_fields: list[str]) -> int:
    rows = read_tsv(src)
    fieldnames = read_header(src) or fallback_fields
    return write_tsv(dst, rows, fieldnames)


def split_pipe(value: str) -> list[str]:
    return [item for item in (value or "").split("|") if item]


def join_pipe(values: Iterable[str]) -> str:
    return "|".join(value for value in values if value)


def safe_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: str, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def normalize_text(value: str) -> str:
    return (value or "").casefold().strip()

