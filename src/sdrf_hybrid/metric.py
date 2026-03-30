from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import f1_score, precision_score, recall_score


class EvaluationError(Exception):
    pass


@dataclass(frozen=True)
class ScoreResult:
    detailed_metrics: pd.DataFrame
    score: float


def _strip_nt_surface(value: str) -> str:
    text = str(value).strip()
    if "NT=" not in text:
        return text

    parts = [part for part in text.split(";") if "NT=" in part]
    if not parts:
        return text
    return parts[0].replace("NT=", "").strip()


def _string_similarity(left: str, right: str) -> float:
    return difflib.SequenceMatcher(None, left or "", right or "").ratio()


def _prepare_dataframe(df: pd.DataFrame, row_id_column_name: str | None) -> pd.DataFrame:
    prepared = df.copy()
    if row_id_column_name and row_id_column_name in prepared.columns:
        prepared = prepared.drop(columns=[row_id_column_name])
    if "PXD" not in prepared.columns:
        raise EvaluationError("Both solution and submission must include a 'PXD' column.")
    return prepared


def _load_grouped_values(sdrf_df: pd.DataFrame) -> Dict[str, Dict[str, List[str]]]:
    grouped: Dict[str, Dict[str, List[str]]] = {}
    for pxd, pxd_df in sdrf_df.groupby("PXD"):
        grouped[pxd] = {}
        for column_name in pxd_df.columns:
            unique_values = pd.Series(pxd_df[column_name]).dropna().astype(str).unique().tolist()
            if unique_values == ["Not Applicable"]:
                continue
            grouped[pxd][column_name] = [_strip_nt_surface(value) for value in unique_values]
    return grouped


def harmonize_and_evaluate(
    solution_values: Dict[str, Dict[str, List[str]]],
    submission_values: Dict[str, Dict[str, List[str]]],
    threshold: float = 0.80,
    complete_absence: float = float("nan"),
) -> Tuple[Dict[str, Dict[str, List[int]]], Dict[str, Dict[str, List[int]]], pd.DataFrame]:
    metrics = {
        "pxd": [],
        "AnnotationType": [],
        "precision": [],
        "recall": [],
        "f1": [],
        "jacc": [],
    }

    harmonized_solution: Dict[str, Dict[str, List[int]]] = {}
    harmonized_submission: Dict[str, Dict[str, List[int]]] = {}

    for pxd in sorted(set(solution_values) & set(submission_values)):
        harmonized_solution[pxd] = {}
        harmonized_submission[pxd] = {}
        common_columns = set(solution_values[pxd]) & set(submission_values[pxd])
        for column_name in sorted(common_columns):
            solution_column_values = list(dict.fromkeys(solution_values[pxd][column_name]))
            submission_column_values = list(dict.fromkeys(submission_values[pxd][column_name]))
            all_values = solution_column_values + [
                value for value in submission_column_values if value not in solution_column_values
            ]

            if len(solution_column_values) == 0 and len(submission_column_values) == 0:
                harmonic_solution: List[int] = []
                harmonic_submission: List[int] = []
            elif len(all_values) == 1:
                cluster_map = {all_values[0]: 0}
                harmonic_solution = [cluster_map[value] for value in solution_column_values]
                harmonic_submission = [cluster_map[value] for value in submission_column_values]
            else:
                matrix_size = len(all_values)
                distance_matrix = np.zeros((matrix_size, matrix_size), dtype=float)
                for left_index in range(matrix_size):
                    for right_index in range(left_index + 1, matrix_size):
                        similarity = _string_similarity(all_values[left_index], all_values[right_index])
                        distance = 1.0 - similarity
                        distance_matrix[left_index, right_index] = distance
                        distance_matrix[right_index, left_index] = distance

                clusterer = AgglomerativeClustering(
                    n_clusters=None,
                    metric="precomputed",
                    linkage="average",
                    distance_threshold=1.0 - threshold,
                )
                labels = clusterer.fit_predict(distance_matrix)
                cluster_map = {value: int(labels[index]) for index, value in enumerate(all_values)}
                harmonic_solution = [cluster_map[value] for value in solution_column_values]
                harmonic_submission = [cluster_map[value] for value in submission_column_values]

            harmonized_solution[pxd][column_name] = harmonic_solution
            harmonized_submission[pxd][column_name] = harmonic_submission

            unique_cluster_ids = sorted(set(harmonic_solution) | set(harmonic_submission))
            if not unique_cluster_ids:
                precision = recall = f1 = complete_absence
                jaccard = 1.0
            else:
                y_true = [1 if cluster_id in harmonic_solution else 0 for cluster_id in unique_cluster_ids]
                y_pred = [1 if cluster_id in harmonic_submission else 0 for cluster_id in unique_cluster_ids]
                precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
                recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
                f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
                solution_set = set(harmonic_solution)
                submission_set = set(harmonic_submission)
                if not solution_set and not submission_set:
                    jaccard = 1.0
                else:
                    jaccard = len(solution_set & submission_set) / len(solution_set | submission_set)

            metrics["pxd"].append(pxd)
            metrics["AnnotationType"].append(column_name)
            metrics["precision"].append(precision)
            metrics["recall"].append(recall)
            metrics["f1"].append(f1)
            metrics["jacc"].append(jaccard)

    return harmonized_solution, harmonized_submission, pd.DataFrame(metrics)


def score_frames(
    solution_df: pd.DataFrame,
    submission_df: pd.DataFrame,
    row_id_column_name: str = "ID",
    threshold: float = 0.80,
) -> ScoreResult:
    prepared_solution = _prepare_dataframe(solution_df, row_id_column_name)
    prepared_submission = _prepare_dataframe(submission_df, row_id_column_name)
    grouped_solution = _load_grouped_values(prepared_solution)
    grouped_submission = _load_grouped_values(prepared_submission)
    _, _, detailed_metrics = harmonize_and_evaluate(
        grouped_solution,
        grouped_submission,
        threshold=threshold,
    )
    valid_scores = detailed_metrics["f1"].dropna()
    final_score = float(valid_scores.mean()) if not valid_scores.empty else 0.0
    return ScoreResult(detailed_metrics=detailed_metrics, score=final_score)


def score_csv_files(
    solution_path: str | Path,
    submission_path: str | Path,
    output_metrics_path: str | Path | None = None,
    row_id_column_name: str = "ID",
    threshold: float = 0.80,
) -> ScoreResult:
    solution_df = pd.read_csv(solution_path)
    submission_df = pd.read_csv(submission_path)
    result = score_frames(
        solution_df=solution_df,
        submission_df=submission_df,
        row_id_column_name=row_id_column_name,
        threshold=threshold,
    )
    if output_metrics_path is not None:
        result.detailed_metrics.to_csv(output_metrics_path, index=False)
    return result
