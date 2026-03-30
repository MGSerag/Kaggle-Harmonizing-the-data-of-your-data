from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from sdrf_hybrid.filename_tokens import parse_filename_tokens
from sdrf_hybrid.lookup import DEFAULT_ONTOLOGY_ALIASES, save_lookup_corpus
from sdrf_hybrid.schema import base_column_name, load_submission_schema
from sdrf_hybrid.tsv_mapping import convert_training_sdrfs_dir


def _meaningful_values(series: pd.Series) -> list[str]:
    values = series.dropna().astype(str).tolist()
    return [
        value.strip()
        for value in values
        if value.strip() and value.strip() not in {"Not Applicable", "not available", "nan", "None"}
    ]


def _fetch_pride_project(session: requests.Session, pxd: str, timeout: int = 12) -> dict[str, list[str]]:
    output: dict[str, list[str]] = defaultdict(list)
    try:
        response = session.get(f"https://www.ebi.ac.uk/pride/ws/archive/v2/projects/{pxd}", timeout=timeout)
        if response.status_code != 200:
            return {}
        payload = response.json()
    except Exception:
        return {}

    for organism in payload.get("organisms", []):
        name = str(organism.get("name", "")).strip()
        if name:
            output["Characteristics[Organism]"].append(name)
    for tissue in payload.get("organisms_part", []) or payload.get("tissues", []):
        name = str(tissue.get("name", "")).strip()
        if name:
            output["Characteristics[OrganismPart]"].append(name)
    for disease in payload.get("diseases", []):
        name = str(disease.get("name", "")).strip()
        if name and name.lower() not in {"normal", "none"}:
            output["Characteristics[Disease]"].append(name)
    for instrument in payload.get("instruments", []):
        name = str(instrument.get("name", "")).strip()
        if name:
            output["Comment[Instrument]"].append(name)
    for quant_method in payload.get("quantification_methods", []):
        name = str(quant_method.get("name", "")).strip()
        if name:
            output["Characteristics[Label]"].append(name)
    return {column: list(dict.fromkeys(values)) for column, values in output.items() if values}


def _fetch_proteomexchange_project(session: requests.Session, pxd: str, timeout: int = 12) -> dict[str, list[str]]:
    output: dict[str, list[str]] = defaultdict(list)
    try:
        response = session.get(
            f"https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID={pxd}&outputMode=XML&test=no",
            timeout=timeout,
        )
        if response.status_code != 200:
            return {}
        xml_text = response.text
    except Exception:
        return {}

    for match in re.finditer(r'<cvParam[^>]+name="([^"]+)"', xml_text):
        name = match.group(1).strip()
        if "orbitrap" in name.lower() or "tof" in name.lower() or "timstof" in name.lower():
            output["Comment[Instrument]"].append(name)
    return {column: list(dict.fromkeys(values)) for column, values in output.items() if values}


def build_lookup_corpus(
    training_sdrf_dir: str | Path,
    sample_submission_path: str | Path,
    output_dir: str | Path,
    prefill_remote: bool = False,
) -> dict[str, Any]:
    schema = load_submission_schema(sample_submission_path)
    solution_df = convert_training_sdrfs_dir(training_sdrf_dir, sample_submission_path)

    column_vocab: dict[str, Counter[str]] = defaultdict(Counter)
    column_modes: dict[str, str] = {}
    column_fill_counts: Counter[str] = Counter()
    per_pxd_gold: dict[str, dict[str, list[str]]] = {}
    co_occurrence: dict[str, Counter[str]] = defaultdict(Counter)
    filename_patterns: dict[str, Counter[str]] = defaultdict(Counter)

    unique_pxds = sorted(solution_df["PXD"].dropna().astype(str).unique().tolist())
    total_pxds = max(len(unique_pxds), 1)

    for pxd, pxd_df in solution_df.groupby("PXD"):
        per_pxd_gold[pxd] = {}
        for column_name in schema.target_columns:
            values = list(dict.fromkeys(_meaningful_values(pxd_df[column_name])))
            if values:
                per_pxd_gold[pxd][column_name] = values
                column_fill_counts[column_name] += 1
                for value in values:
                    column_vocab[base_column_name(column_name)][value] += 1

        organism_values = per_pxd_gold[pxd].get("Characteristics[Organism]", [])
        tissue_values = per_pxd_gold[pxd].get("Characteristics[OrganismPart]", [])
        instrument_values = per_pxd_gold[pxd].get("Comment[Instrument]", [])
        fragmentation_values = per_pxd_gold[pxd].get("Comment[FragmentationMethod]", [])
        label_values = per_pxd_gold[pxd].get("Characteristics[Label]", [])
        modification_values = per_pxd_gold[pxd].get("Characteristics[Modification]", [])

        for organism in organism_values:
            for tissue in tissue_values:
                co_occurrence["organism__tissue"][f"{organism}|||{tissue}"] += 1
        for instrument in instrument_values:
            for fragmentation in fragmentation_values:
                co_occurrence["instrument__fragmentation"][f"{instrument}|||{fragmentation}"] += 1
        for label in label_values:
            for modification in modification_values:
                co_occurrence["label__modification"][f"{label}|||{modification}"] += 1

        raw_files = pxd_df["Raw Data File"].dropna().astype(str).tolist()
        parsed_tokens = parse_filename_tokens(raw_files)
        for column_name, values in parsed_tokens.items():
            for value in values:
                if value:
                    filename_patterns[column_name][str(value)] += 1

    for column_name, counter in column_vocab.items():
        if counter:
            column_modes[column_name] = counter.most_common(1)[0][0]

    column_fill_rates = {
        column_name: column_fill_counts[column_name] / total_pxds for column_name in schema.target_columns
    }

    pride_cache: dict[str, dict[str, list[str]]] = {}
    if prefill_remote:
        session = requests.Session()
        session.headers.update({"User-Agent": "sdrf-hybrid-corpus/1.0"})
        for pxd in unique_pxds:
            merged_metadata: dict[str, list[str]] = defaultdict(list)
            for source_payload in (
                _fetch_pride_project(session, pxd),
                _fetch_proteomexchange_project(session, pxd),
            ):
                for column_name, values in source_payload.items():
                    for value in values:
                        if value not in merged_metadata[column_name]:
                            merged_metadata[column_name].append(value)
            if merged_metadata:
                pride_cache[pxd] = dict(merged_metadata)

    corpus: dict[str, Any] = {
        "column_vocab": {column: dict(counter) for column, counter in column_vocab.items()},
        "column_modes": column_modes,
        "per_pxd_gold": per_pxd_gold,
        "filename_patterns": {column: dict(counter) for column, counter in filename_patterns.items()},
        "ontology_aliases": DEFAULT_ONTOLOGY_ALIASES,
        "pride_cache": pride_cache,
        "column_fill_rates": column_fill_rates,
        "co_occurrence": {name: dict(counter) for name, counter in co_occurrence.items()},
    }
    save_lookup_corpus(output_dir, corpus)
    return corpus
