"""Build an aggregated training table from the Telstra Network Disruptions CSV files.

Run from the repository root:
    python ML/preprocessing.py
The script uses only Python's standard library.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "raw" / "telstra"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "processed_dataset.csv"
DEFAULT_TEST_OUTPUT = ROOT / "data" / "processed" / "processed_test.csv"
FEATURE_COLUMNS_PATH = ROOT / "data" / "processed" / "feature_columns.json"
ID_COLUMNS = ("id", "location", "fault_severity")

TABLE_FILES = {
    "train": ("train.csv",),
    "event_type": ("event_type.csv",),
    "log_feature": ("log_feature.csv",),
    "resource_type": ("resource_type.csv",),
    "severity_type": ("severity_type.csv",),
}


def _find_table(data_dir: Path, stem: str) -> Path | None:
    for candidate in (data_dir / f"{stem}.csv", data_dir / f"{stem}.csv.zip"):
        if candidate.is_file():
            return candidate
    return None


def _read_rows(path: Path) -> list[dict[str, str]]:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(members) != 1:
                raise ValueError(f"Expected one CSV in {path}, found {members}")
            with archive.open(members[0]) as stream:
                return list(csv.DictReader(line.decode("utf-8-sig") for line in stream))
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _safe_category(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9]+", "_", value.strip()).strip("_").lower()
    return value or "unknown"


def _aggregate(
    rows: Iterable[dict[str, str]],
    category_column: str,
    prefix: str,
    include_volume: bool = False,
) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        record_id = row.get("id", "").strip()
        category = row.get(category_column, "").strip()
        if not record_id:
            continue
        counts[record_id][f"{prefix}__record_count"] += 1
        counts[record_id][f"{prefix}__{_safe_category(category)}__count"] += 1
        if include_volume:
            try:
                volume = int(row.get("volume", "0") or 0)
            except ValueError:
                volume = 0
            counts[record_id][f"{prefix}__volume_sum"] += volume
    return {record_id: dict(values) for record_id, values in counts.items()}


def build_dataset(data_dir: Path = DEFAULT_DATA_DIR, split: str = "train") -> list[dict[str, str | int]]:
    """Return one row per id of `split` ("train" or "test"), with aggregated event/log/resource/severity features.

    The feature columns are identical for both splits (built from all child-table ids),
    so processed_test.csv can be fed to the model trained on processed_dataset.csv.
    """
    has_target = split == "train"
    train_path = _find_table(data_dir, split)
    if train_path is None:
        raise FileNotFoundError(f"Could not find {split}.csv or {split}.csv.zip in {data_dir}")

    train_rows = _read_rows(train_path)
    if not train_rows:
        raise ValueError(f"Training table is empty: {train_path}")
    required = {"id", "fault_severity"} if has_target else {"id"}
    if not required.issubset(train_rows[0]):
        raise ValueError(f"{split}.csv must contain columns {sorted(required)}")

    aggregates: dict[str, dict[str, dict[str, int]]] = {}
    for table, category_column, prefix, include_volume in (
        ("event_type", "event_type", "event", False),
        ("log_feature", "log_feature", "log", True),
        ("resource_type", "resource_type", "resource", False),
        ("severity_type", "severity_type", "severity_type", False),
    ):
        path = _find_table(data_dir, table)
        aggregates[table] = (
            _aggregate(_read_rows(path), category_column, prefix, include_volume)
            if path
            else {}
        )

    # Missing child-table categories mean zero observations, not unknown values.
    feature_columns = sorted({
        column
        for table_rows in aggregates.values()
        for values in table_rows.values()
        for column in values
    })
    output: list[dict[str, str | int]] = []
    seen: set[str] = set()
    for row in train_rows:
        record_id = row.get("id", "").strip()
        if not record_id:
            continue
        if record_id in seen:
            raise ValueError(f"Duplicate id in {split} table: {record_id}")
        seen.add(record_id)
        result: dict[str, str | int] = {"id": record_id}
        if row.get("location", "").strip():
            result["location"] = row["location"].strip()
        if has_target:
            try:
                result["fault_severity"] = int(row["fault_severity"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid fault_severity for id {record_id}") from exc
        observed: dict[str, int] = {}
        for table in TABLE_FILES:
            if table == "train":
                continue
            observed.update(aggregates[table].get(record_id, {}))
        result.update({column: observed.get(column, 0) for column in feature_columns})
        output.append(result)
    return output


def write_dataset(rows: list[dict[str, str | int]], output_path: Path = DEFAULT_OUTPUT) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = sorted({key for row in rows for key in row})
    # Keep identifiers and target at the front for easy downstream use.
    columns = [column for column in ("id", "location", "fault_severity") if column in columns] + [
        column for column in columns if column not in {"id", "location", "fault_severity"}
    ]
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--test-output", type=Path, default=DEFAULT_TEST_OUTPUT)
    args = parser.parse_args()

    rows = build_dataset(args.data_dir, "train")
    write_dataset(rows, args.output)
    class_counts = Counter(str(row["fault_severity"]) for row in rows)
    print(f"Wrote {len(rows)} rows and {len(rows[0]) if rows else 0} columns to {args.output}")
    print(f"fault_severity counts: {dict(sorted(class_counts.items()))}")

    # Same feature columns for the unlabeled test set (needed for prediction-time consistency).
    if _find_table(args.data_dir, "test") is not None:
        test_rows = build_dataset(args.data_dir, "test")
        write_dataset(test_rows, args.test_output)
        print(f"Wrote {len(test_rows)} rows to {args.test_output}")

    feature_columns = [c for c in rows[0] if c not in {"id", "fault_severity"}]
    FEATURE_COLUMNS_PATH.parent.mkdir(parents=True, exist_ok=True)
    FEATURE_COLUMNS_PATH.write_text(json.dumps(feature_columns, indent=2), encoding="utf-8")
    print(f"Saved {len(feature_columns)} feature names to {FEATURE_COLUMNS_PATH}")


if __name__ == "__main__":
    main()