from __future__ import annotations

import glob
import re
from pathlib import Path
from typing import Iterable

import pandas as pd

from sdrf_hybrid.schema import ID_COLUMNS, SubmissionSchema, load_submission_schema


def normalize_column_name(column_name: str) -> str:
    lowered = column_name.lower().strip()
    lowered = re.sub(r"^(characteristics|comment|factorvalue|factor value)\[(.*)\]$", r"\2", lowered)
    lowered = re.sub(r"\.\d+$", "", lowered)
    return lowered


def build_target_map(columns: Iterable[str]) -> dict[str, list[str]]:
    target_map: dict[str, list[str]] = {}
    for column_name in columns:
        normalized = normalize_column_name(column_name)
        target_map.setdefault(normalized, []).append(column_name)
    return target_map


def infer_raw_file(row: pd.Series) -> str | None:
    if "comment[data file]" in row and pd.notna(row["comment[data file]"]):
        return str(row["comment[data file]"]).strip()
    if "comment[file uri]" in row and pd.notna(row["comment[file uri]"]):
        return str(row["comment[file uri]"]).strip().split("/")[-1]
    if "comment[file url]" in row and pd.notna(row["comment[file url]"]):
        return str(row["comment[file url]"]).strip().split("/")[-1]
    return None


def map_training_tsv(
    tsv_path: str | Path,
    submission_schema: SubmissionSchema,
) -> pd.DataFrame:
    tsv_path = Path(tsv_path)
    pxd = tsv_path.stem.split("_")[0]
    source_df = pd.read_csv(tsv_path, sep="\t", dtype=str)
    target_map = build_target_map(submission_schema.target_columns)
    mapped_rows: list[dict[str, str]] = []

    for _, row in source_df.iterrows():
        mapped_row = {column: "Not Applicable" for column in submission_schema.all_columns}
        mapped_row["PXD"] = pxd
        mapped_row["Usage"] = "Text Span"

        raw_file = infer_raw_file(row)
        if raw_file:
            mapped_row["Raw Data File"] = raw_file

        filled_targets: set[str] = set()
        for source_column, value in row.items():
            if pd.isna(value):
                continue

            normalized = normalize_column_name(source_column)
            if normalized not in target_map:
                continue

            for target_column in target_map[normalized]:
                if target_column in filled_targets:
                    continue
                mapped_row[target_column] = str(value)
                filled_targets.add(target_column)
                break

        mapped_rows.append(mapped_row)

    return pd.DataFrame(mapped_rows, columns=submission_schema.all_columns)


def convert_training_sdrfs_dir(
    training_sdrf_dir: str | Path,
    sample_submission_path: str | Path,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    submission_schema = load_submission_schema(sample_submission_path)
    dataframes: list[pd.DataFrame] = []
    pattern = str(Path(training_sdrf_dir) / "*.tsv")
    for tsv_path in sorted(glob.glob(pattern)):
        dataframes.append(map_training_tsv(tsv_path, submission_schema))

    if dataframes:
        solution_df = pd.concat(dataframes, ignore_index=True)
    else:
        solution_df = pd.DataFrame(columns=submission_schema.all_columns)

    if "ID" in solution_df.columns:
        solution_df["ID"] = range(1, len(solution_df) + 1)

    solution_df = solution_df[[*ID_COLUMNS, *submission_schema.target_columns]]

    if output_path is not None:
        solution_df.to_csv(output_path, index=False)
    return solution_df
